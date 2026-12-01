"""Business logic: auth, complaints, duplicates, risk, root-cause reports, recommendations."""
import hashlib
import hmac
import json
import os
import random
import re
import uuid
from collections import Counter
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

import ai_engine as ai
import config
import security as sec
from llm import OfflineProvider, RootCauseOut, get_provider
from models import (AuditLog, Complaint, ComplaintEmbedding, ComplaintHistory, Department,
                    ModelPrediction, Recommendation, RootCauseReport, User)


def now():
    return datetime.utcnow()


# --------------------------------------------------------------------------- validation
class RegisterIn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    name: str = Field(min_length=2, max_length=80)
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    password: str = Field(min_length=8, max_length=128)

    @field_validator("name", mode="before")
    @classmethod
    def _clean_name(cls, value):
        return sec.clean_text(value, 80)

    @field_validator("password")
    @classmethod
    def _strong_password(cls, value):
        issues = sec.password_issues(value)
        if issues:
            raise ValueError("Password: " + ", ".join(issues))
        return value


class ComplaintIn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    title: str = Field(min_length=5, max_length=120)
    description: str = Field(min_length=15, max_length=2000)
    department_id: int
    location: str = Field(min_length=2, max_length=100)

    @field_validator("title", "description", "location", mode="before")
    @classmethod
    def _clean_text(cls, value):
        return sec.clean_text(value, 2000)


# --------------------------------------------------------------------------- auth & audit
def hash_password(pw: str, salt: Optional[bytes] = None) -> str:
    salt = salt or os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 120_000)
    return salt.hex() + "$" + dk.hex()


def verify_password(pw: str, stored: str) -> bool:
    salt_hex = stored.split("$")[0]
    return hmac.compare_digest(hash_password(pw, bytes.fromhex(salt_hex)), stored)


def _actor(db, user_id, *roles):
    """Require an active user with one of the specified roles."""
    user = db.get(User, user_id) if user_id else None
    if not user or not user.active or user.role not in roles:
        raise PermissionError("You do not have permission to do this.")
    return user


def audit(db, user_id, action, details=""):
    db.add(AuditLog(user_id=user_id, action=action, details=details))


def create_user(db, name, email, password, role="citizen", department_id=None, actor_id=None):
    """Public sign-up creates citizens only; privileged accounts require an admin."""
    if role not in ("citizen", "officer", "admin"):
        raise ValueError("Invalid role.")
    if role != "citizen":
        _actor(db, actor_id, "admin")
    return _create_user(db, name, email, password, role, department_id)


def _create_user(db, name, email, password, role="citizen", department_id=None):
    data = RegisterIn(name=name, email=email.lower(), password=password)
    if db.query(User).filter(User.email == data.email).first():
        raise ValueError("Email already registered.")
    u = User(name=data.name, email=data.email, password_hash=hash_password(password),
             role=role, department_id=department_id)
    db.add(u)
    db.flush()
    audit(db, u.id, "user_created", f"{role}:{data.email}")
    return u


_DUMMY_HASH = hash_password("DummyPassword123")


def authenticate(db, email, password):
    email = sec.clean_text(email, 120).lower()
    wait = sec.LIMITER.locked_for(email)
    if wait:
        raise PermissionError(f"Too many failed attempts. Try again in {wait} seconds.")
    u = db.query(User).filter(User.email == email, User.active.is_(True)).first()
    ok = verify_password(password, u.password_hash if u else _DUMMY_HASH)
    if u and ok:
        sec.LIMITER.reset(email)
        audit(db, u.id, "login")
        return {"id": u.id, "name": u.name, "role": u.role, "department_id": u.department_id}
    sec.LIMITER.fail(email)
    audit(db, None, "login_failed", email[:80])
    return None


def seed_defaults(db):
    if db.query(Department).count() == 0:
        for n in config.DEFAULT_DEPARTMENTS:
            db.add(Department(name=n))
        db.flush()
    if db.query(User).count() == 0:
        _create_user(db, "Administrator", "admin@grievanceiq.local",
                     os.getenv("ADMIN_PASSWORD", "Admin@123"), "admin")
        _create_user(db, "Demo Student", "student@grievanceiq.local", "Student@123", "citizen")
        for d in db.query(Department).all():
            slug = re.sub(r"[^a-z]", "", d.name.split()[0].lower())
            _create_user(db, f"{d.name} Officer", f"officer.{slug}@grievanceiq.local",
                         "Officer@123", "officer", d.id)


# --------------------------------------------------------------------------- embeddings & duplicates
def _load_embeddings(db, exclude_id=None):
    rows = db.query(ComplaintEmbedding).all()
    ids, vecs = [], []
    for r in rows:
        if r.complaint_id == exclude_id:
            continue
        ids.append(r.complaint_id)
        vecs.append(json.loads(r.vector))
    if not vecs:
        return [], np.zeros((0, 1))
    dim = Counter(len(v) for v in vecs).most_common(1)[0][0]   # ignore vectors from a different model
    keep = [i for i, v in enumerate(vecs) if len(v) == dim]
    return [ids[i] for i in keep], np.array([vecs[i] for i in keep])


def similar_to(db, vec, exclude_id=None, top_k=5, min_score=0.5):
    ids, mat = _load_embeddings(db, exclude_id)
    if len(ids) == 0 or mat.shape[1] != len(vec):
        return []
    return ai.top_similar(np.array(vec), ids, mat, top_k, min_score)


def similar_for_complaint(db, complaint_id, top_k=5):
    emb = db.get(ComplaintEmbedding, complaint_id)
    return similar_to(db, json.loads(emb.vector), exclude_id=complaint_id, top_k=top_k) if emb else []


def set_duplicate_decision(db, complaint_id, user_id, confirmed: bool):
    _actor(db, user_id, "admin")
    c = db.get(Complaint, complaint_id)
    c.duplicate_status = "Confirmed" if confirmed else "Rejected"
    audit(db, user_id, "duplicate_" + ("confirmed" if confirmed else "rejected"),
          f"#{complaint_id} ~ #{c.duplicate_of_id} score={c.duplicate_score}")


# --------------------------------------------------------------------------- complaints
def submit_complaint(db, user_id, data: ComplaintIn, image_bytes=None, image_name=None, created_at=None):
    _actor(db, user_id, "citizen")
    text = f"{data.title}. {data.description}"
    category, conf = ai.classify(text)
    sig = ai.analyze_signals(text)
    vec = ai.embed([text])[0]
    matches = similar_to(db, vec)

    image_path = None
    if image_bytes:
        safe_bytes, ext = sec.validate_image(image_bytes)
        image_path = str(config.UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}")
        with open(image_path, "wb") as fh:
            fh.write(safe_bytes)

    officer = (db.query(User).filter(User.role == "officer", User.department_id == data.department_id,
                                     User.active.is_(True)).first())
    c = Complaint(user_id=user_id, department_id=data.department_id, title=data.title,
                  description=data.description, location=data.location, category=category,
                  category_confidence=round(conf, 3), priority=sig["priority"], urgency=sig["urgency"],
                  sentiment=sig["sentiment"], frustration=sig["frustration"], safety_flag=sig["safety"],
                  image_path=image_path, assigned_officer_id=officer.id if officer else None,
                  status="Assigned" if officer else "Submitted", created_at=created_at or now())
    if matches and matches[0]["score"] >= config.SIM_RELATED:
        c.duplicate_of_id = matches[0]["id"]
        c.duplicate_score = matches[0]["score"]
        # Only a SUGGESTION. Nothing is merged until an administrator confirms.
        c.duplicate_status = "Suggested" if matches[0]["score"] >= config.SIM_DUPLICATE else "Related"
    db.add(c)
    db.flush()
    db.add(ComplaintEmbedding(complaint_id=c.id, vector=json.dumps(vec.tolist()),
                              model_name=ai.embedding_model_name()))
    db.add(ComplaintHistory(complaint_id=c.id, old_status=None, new_status=c.status,
                            note="Complaint registered", changed_by=user_id, created_at=c.created_at))
    audit(db, user_id, "complaint_submitted", f"#{c.id} {category}")
    return {"id": c.id, "category": category, "confidence": conf, "signals": sig,
            "matches": matches, "duplicate_status": c.duplicate_status}


def update_complaint(db, complaint_id, user_id, new_status, notes=None, findings=None):
    actor = _actor(db, user_id, "officer", "admin")
    c = db.get(Complaint, complaint_id)
    if actor.role == "officer" and c.department_id != actor.department_id:
        raise PermissionError("This complaint belongs to another department.")
    if new_status not in config.STATUSES:
        raise ValueError("Invalid status.")
    notes = sec.clean_text(notes, 2000) or None
    findings = sec.clean_text(findings, 2000) or None
    old = c.status
    c.status = new_status
    if notes:
        c.resolution_notes = notes
    if findings:
        c.investigation_findings = findings
    if new_status in config.CLOSED:
        c.resolved_at = c.resolved_at or now()
    else:
        c.resolved_at, c.recurred = None, None   # re-opened
    db.add(ComplaintHistory(complaint_id=c.id, old_status=old, new_status=new_status,
                            note=notes or findings, changed_by=user_id))
    audit(db, user_id, "complaint_updated", f"#{c.id} {old}->{new_status}")


def complaints_df(db, department_id=None, user_id=None) -> pd.DataFrame:
    q = db.query(Complaint)
    if department_id:
        q = q.filter(Complaint.department_id == department_id)
    if user_id:
        q = q.filter(Complaint.user_id == user_id)
    rows = []
    for c in q.order_by(Complaint.id.desc()).all():
        rows.append({"id": c.id, "title": c.title, "category": c.category,
                     "department": c.department.name, "department_id": c.department_id,
                     "location": c.location, "status": c.status, "priority": c.priority,
                     "urgency": c.urgency, "safety": c.safety_flag, "sentiment": c.sentiment,
                     "duplicate": c.duplicate_status, "created_at": c.created_at,
                     "resolved_at": c.resolved_at,
                     "res_hours": ((c.resolved_at - c.created_at).total_seconds() / 3600
                                   if c.resolved_at else None)})
    cols = ["id", "title", "category", "department", "department_id", "location", "status", "priority",
            "urgency", "safety", "sentiment", "duplicate", "created_at", "resolved_at", "res_hours"]
    return pd.DataFrame(rows, columns=cols)


# --------------------------------------------------------------------------- risk
_RF = {"model": None, "info": None}
FEATURES = ai.FEATURE_KEYS


def compute_features(db, dept_id, location, as_of=None) -> dict:
    as_of = as_of or now()
    rows = db.query(Complaint).filter(Complaint.department_id == dept_id, Complaint.location == location,
                                      Complaint.created_at <= as_of).all()
    d7, d30 = as_of - timedelta(days=7), as_of - timedelta(days=30)
    res = [(r.resolved_at - r.created_at).total_seconds() / 3600 for r in rows
           if r.resolved_at and r.resolved_at <= as_of]
    cats = Counter(r.category for r in rows if r.created_at >= d30)
    dept_hist = db.query(Complaint).filter(Complaint.department_id == dept_id,
                                           Complaint.created_at <= as_of,
                                           Complaint.created_at >= as_of - timedelta(days=90)).count()
    return {"c7": sum(r.created_at >= d7 for r in rows), "c30": sum(r.created_at >= d30 for r in rows),
            "unresolved": sum(r.status not in config.CLOSED for r in rows),
            "avg_res_h": float(np.mean(res)) if res else 0.0,
            "repeats": sum(n - 1 for n in cats.values() if n > 1), "dept_hist": dept_hist}


def refresh_recurrence_labels(db):
    """Label resolved complaints: did the same dept/location/category recur within 30 days?"""
    pending = db.query(Complaint).filter(Complaint.resolved_at.isnot(None), Complaint.recurred.is_(None)).all()
    for c in pending:
        later = db.query(Complaint).filter(
            Complaint.department_id == c.department_id, Complaint.location == c.location,
            Complaint.category == c.category, Complaint.id != c.id,
            Complaint.duplicate_status != "Confirmed",
            Complaint.created_at > c.resolved_at,
            Complaint.created_at <= c.resolved_at + timedelta(days=30)).first()
        if later:
            c.recurred = True
        elif now() > c.resolved_at + timedelta(days=30):
            c.recurred = False


def train_rf(db):
    refresh_recurrence_labels(db)
    X, y = [], []
    for c in db.query(Complaint).filter(Complaint.recurred.isnot(None)).all():
        f = compute_features(db, c.department_id, c.location, as_of=c.created_at)
        X.append([f[k] for k in FEATURES])
        y.append(int(c.recurred))
    model, info = ai.train_rf(np.array(X), y) if X else (None, {"trained": False, "message": "No labelled outcomes yet."})
    _RF["model"], _RF["info"] = model, info
    return info


def risk_for(db, dept_id, location) -> dict:
    f = compute_features(db, dept_id, location)
    r = ai.rule_risk(f)
    rf = None
    if _RF["model"] is not None:
        rf = float(_RF["model"].predict_proba([[f[k] for k in FEATURES]])[0][1])
    return {**r, "features": f, "rf_estimate": rf}


def save_prediction(db, dept_id, location, risk):
    db.add(ModelPrediction(department_id=dept_id, location=location, risk_score=risk["score"],
                           risk_level=risk["level"], rf_estimate=risk["rf_estimate"],
                           factors=json.dumps(risk["factors"]),
                           model_type="rule-based+RF" if risk["rf_estimate"] is not None else "rule-based"))


def hotspots_df(db, days=90, department_id=None) -> pd.DataFrame:
    since = now() - timedelta(days=days)
    q = db.query(Complaint.department_id, Complaint.location).filter(Complaint.created_at >= since)
    if department_id:
        q = q.filter(Complaint.department_id == department_id)
    names = {d.id: d.name for d in db.query(Department).all()}
    out = []
    for dept_id, loc in q.distinct().all():
        r = risk_for(db, dept_id, loc)
        out.append({"department": names[dept_id], "department_id": dept_id, "location": loc,
                    "risk_score": r["score"], "level": r["level"], "rf_estimate": r["rf_estimate"],
                    "c7": r["features"]["c7"], "c30": r["features"]["c30"],
                    "unresolved": r["features"]["unresolved"], "factors": r["factors"], "action": r["action"]})
    df = pd.DataFrame(out, columns=["department", "department_id", "location", "risk_score", "level",
                                    "rf_estimate", "c7", "c30", "unresolved", "factors", "action"])
    return df.sort_values("risk_score", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- root-cause reports
def generate_reports(db, user_id, days=60, max_reports=5):
    _actor(db, user_id, "officer", "admin")
    since = now() - timedelta(days=days)
    existing = {tuple(sorted(json.loads(r.complaint_ids))) for r in db.query(RootCauseReport).all()}
    provider, made, errors = get_provider(), 0, []
    ids_all, mat_all = _load_embeddings(db)
    emb = {cid: mat_all[i] for i, cid in enumerate(ids_all)}
    for dept in db.query(Department).all():
        rows = [c for c in db.query(Complaint).filter(Complaint.department_id == dept.id,
                                                      Complaint.created_at >= since).all() if c.id in emb]
        if len(rows) < config.MIN_CLUSTER:
            continue
        labels = ai.cluster(np.array([emb[c.id] for c in rows]))
        for lab in sorted(set(labels) - {-1}):
            group = [c for c, l in zip(rows, labels) if l == lab]
            ids = tuple(sorted(c.id for c in group))
            if len(group) < config.MIN_CLUSTER or ids in existing or made >= max_reports:
                continue
            facts = {"department": dept.name, "first": str(min(c.created_at for c in group).date()),
                     "last": str(max(c.created_at for c in group).date()),
                     "complaints": [{"id": c.id, "date": str(c.created_at.date()), "location": c.location,
                                     "category": c.category, "status": c.status, "text": c.description[:300],
                                     "officer_findings": c.investigation_findings,
                                     "resolution_notes": c.resolution_notes} for c in group]}
            try:
                raw = provider.analyze_cluster(facts)
                used = provider.name
            except Exception as e:                      # API/network/JSON error -> safe offline fallback
                raw, used = OfflineProvider().analyze_cluster(facts), "offline"
                errors.append(str(e)[:120])
            rep = RootCauseOut.model_validate(raw)
            valid = [i for i in rep.supporting_complaint_ids if i in ids]   # drop any invented IDs
            rep.supporting_complaint_ids = valid or list(ids)
            if not valid:
                rep.confidence = "Low"
            loc = Counter(c.location for c in group).most_common(1)[0][0]
            data = rep.model_dump()
            data["generated_by"] = used
            db.add(RootCauseReport(department_id=dept.id, location=loc,
                                   complaint_ids=json.dumps(list(ids)), report_json=json.dumps(data)))
            existing.add(ids)
            made += 1
    audit(db, user_id, "reports_generated", f"{made} new")
    return made, errors


def review_report(db, report_id, user_id, verified: bool, note=""):
    actor = _actor(db, user_id, "officer", "admin")
    note = sec.clean_text(note, 1000)
    r = db.get(RootCauseReport, report_id)
    if actor.role == "officer" and r.department_id != actor.department_id:
        raise PermissionError("This report belongs to another department.")
    r.status, r.reviewed_by, r.review_note = ("Verified" if verified else "Rejected"), user_id, note
    audit(db, user_id, "report_reviewed", f"#{report_id} {r.status}")


# --------------------------------------------------------------------------- recommendations
def _add_rec(db, dept_id, location, category, action, source, report_id=None):
    dup = db.query(Recommendation).filter(Recommendation.department_id == dept_id,
                                          Recommendation.location == location,
                                          Recommendation.action == action,
                                          Recommendation.status.in_(["Proposed", "Accepted"])).first()
    if dup:
        return False
    db.add(Recommendation(department_id=dept_id, location=location, category=category,
                          action=action, source=source, report_id=report_id))
    return True


def generate_recommendations(db, user_id):
    """Rule-based: 2+ complaints of one category at one place in 30 days -> preventive action."""
    _actor(db, user_id, "officer", "admin")
    since, made = now() - timedelta(days=30), 0
    groups = {}
    for c in db.query(Complaint).filter(Complaint.created_at >= since).all():
        groups.setdefault((c.department_id, c.location, c.category), []).append(c)
    for (dept, loc, cat), cs in groups.items():
        if len(cs) >= 2:
            text = " ".join(c.title + " " + c.description for c in cs)
            made += _add_rec(db, dept, loc, cat, ai.recommend_action(cat, text, loc),
                             f"Pattern: {len(cs)} complaints / 30 days")
    audit(db, user_id, "recommendations_generated", f"{made} new")
    return made


def recommend_from_report(db, report_id, user_id):
    actor = _actor(db, user_id, "officer", "admin")
    r = db.get(RootCauseReport, report_id)
    if actor.role == "officer" and r.department_id != actor.department_id:
        raise PermissionError("This report belongs to another department.")
    if r.status != "Verified":
        raise ValueError("Verify the report before turning it into an action.")
    data = json.loads(r.report_json)
    action = data.get("preventive_action") or "Schedule a preventive inspection."
    return _add_rec(db, r.department_id, r.location, None, action, f"AI report #{r.id} (verified)", r.id)


def update_recommendation(db, rec_id, user_id, status=None, assigned_to=None, note=None):
    actor = _actor(db, user_id, "officer", "admin")
    if status and status not in ("Proposed", "Accepted", "Rejected", "Completed"):
        raise ValueError("Invalid status.")
    r = db.get(Recommendation, rec_id)
    if actor.role == "officer" and r.department_id != actor.department_id:
        raise PermissionError("This recommendation belongs to another department.")
    note = sec.clean_text(note, 1000) or None
    if status:
        r.status = status
    if assigned_to is not None:
        r.assigned_to = assigned_to or None
    if note:
        r.note = note
    audit(db, user_id, "recommendation_updated", f"#{rec_id} {status or ''}")


# --------------------------------------------------------------------------- demo data
_DEMO = [
    ("Electrical", "Hostel Block A", ["The ceiling fan in room {n} of Hostel Block A stopped working",
                                      "Fan not rotating and making noise in hostel A room {n}",
                                      "Fan regulator is dead in Block A room {n}, very hot"]),
    ("Water Supply", "Library Building", ["Water leaking from the pipe near the library washroom",
                                          "Tap leakage and water on the floor of library washroom",
                                          "Pipe joint dripping water near library ground floor"]),
    ("Sanitation", "Main Canteen", ["Garbage not cleared near canteen for two days",
                                    "Dustbins overflowing outside the main canteen, bad smell",
                                    "Canteen area is dirty and nobody is cleaning it"]),
    ("Transport", "Main Gate", ["College bus arrives late again at the main gate",
                                "Morning bus delayed by 30 minutes every day",
                                "Bus is always late and we miss first lecture"]),
    ("IT Services", "Computer Lab 2", ["WiFi is not working in computer lab 2",
                                       "Internet very slow in lab 2, cannot submit assignments",
                                       "Network down in computer lab 2 again"]),
    ("Civil & Infrastructure", "Admin Block", ["Broken window glass in admin block corridor",
                                               "Ceiling plaster falling near admin block stairs, unsafe"]),
]


def load_demo_data(db, user_id, n=60, seed=7):
    _actor(db, user_id, "admin")
    rnd = random.Random(seed)
    student = db.query(User).filter(User.role == "citizen").first()
    depts = {d.name: d.id for d in db.query(Department).all()}
    weights = [5, 4, 4, 4, 3, 1]
    for _ in range(n):
        dept, loc, texts = rnd.choices(_DEMO, weights=weights)[0]
        txt = rnd.choice(texts).format(n=rnd.randint(101, 140))
        days_ago = rnd.uniform(0, 58)
        created = now() - timedelta(days=days_ago, hours=rnd.uniform(0, 12))
        data = ComplaintIn(title=txt[:80] if len(txt) >= 5 else "Complaint", description=txt + ". Please fix it soon.",
                           department_id=depts[dept], location=loc)
        res = submit_complaint(db, student.id, data, created_at=created)
        if days_ago > 6 and rnd.random() < 0.75:
            c = db.get(Complaint, res["id"])
            c.status, c.resolved_at = "Resolved", created + timedelta(hours=rnd.uniform(8, 120))
            c.resolution_notes = "Issue attended and fixed by maintenance team."
    audit(db, user_id, "demo_data_loaded", str(n))