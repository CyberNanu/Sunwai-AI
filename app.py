"""GrievanceIQ - Streamlit UI.  Run:  streamlit run app.py"""
import html
import json
import os
import time

import pandas as pd
import plotly.express as px
import streamlit as st
from pydantic import ValidationError

import ai_engine as ai
import config
import security as sec
import services as svc
from llm import get_provider
from models import (AuditLog, Complaint, Department, ModelPrediction, Recommendation,
                    RootCauseReport, User, init_db, session_scope)

st.set_page_config(page_title="GrievanceIQ", page_icon="🧭", layout="wide")

CSS = """
<style>
.block-container{padding-top:1.5rem;max-width:1300px}
[data-testid=stSidebar]{background:linear-gradient(180deg,#0a1130,#0d1a3f);border-right:1px solid #1e2c5a}
.gq-brand{font-size:1.5rem;font-weight:800;color:#fff;letter-spacing:.3px}
.gq-brand span{color:#3b82f6}
.gq-tag{color:#8da2d6;font-size:.75rem;margin-bottom:1rem}
.gq-card{background:linear-gradient(145deg,#13204a,#0f1a3c);border:1px solid #223468;border-radius:14px;
  padding:16px 18px;box-shadow:0 4px 18px rgba(0,0,0,.25);height:100%}
.gq-label{color:#8da2d6;font-size:.78rem;text-transform:uppercase;letter-spacing:.8px}
.gq-value{color:#fff;font-size:1.9rem;font-weight:700;line-height:1.2}
.gq-sub{color:#6f86c4;font-size:.75rem}
.gq-badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.75rem;font-weight:600}
.b-green{background:#0f3d2c;color:#4ade80}.b-amber{background:#463a0f;color:#fbbf24}
.b-red{background:#4a1620;color:#f87171}.b-blue{background:#12305f;color:#60a5fa}.b-grey{background:#232c4a;color:#a5b4d8}
.gq-box{background:#0f1a3c;border:1px solid #223468;border-radius:10px;padding:12px 14px;margin-bottom:8px}
h1,h2,h3{color:#fff}
.gq-sub,.gq-tag{color:#a9bbe8}
:focus-visible{outline:3px solid #93c5fd!important;outline-offset:2px}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
"""
BADGES = {"Low": "b-green", "Medium": "b-amber", "High": "b-red", "Resolved": "b-green", "Closed": "b-grey",
          "Submitted": "b-blue", "Assigned": "b-blue", "In Progress": "b-amber", "Verified": "b-green",
          "Rejected": "b-red", "Pending Review": "b-amber", "Proposed": "b-blue", "Accepted": "b-green",
          "Completed": "b-grey"}


def badge(text):
    return f"<span class='gq-badge {BADGES.get(text, 'b-grey')}'>{html.escape(str(text))}</span>"


def card(label, value, sub=""):
    st.markdown(f"<div class='gq-card'><div class='gq-label'>{label}</div>"
                f"<div class='gq-value'>{value}</div><div class='gq-sub'>{sub}</div></div>",
                unsafe_allow_html=True)


def style(fig, h=320):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=h, margin=dict(l=10, r=10, t=40, b=10))
    return fig


@st.cache_resource
def bootstrap():
    init_db()
    with session_scope() as db:
        svc.seed_defaults(db)
    return True


def me():
    return st.session_state["user"]


def guard(*roles):
    """Server-side page guard (in addition to hiding links in the sidebar)."""
    if me()["role"] not in roles:
        st.error("You do not have access to this page.")
        st.stop()


def dept_scope():
    """Officers only see their own department; admins see everything."""
    return me()["department_id"] if me()["role"] == "officer" else None


# =========================================================================== auth
def login_screen():
    st.markdown("<div class='gq-brand'>Grievance<span>IQ</span></div>"
                "<div class='gq-tag'>Don't just resolve complaints. Prevent them from happening again.</div>",
                unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        t1, t2 = st.tabs(["Login", "Register (Citizen / Student)"])
        with t1:
            with st.form("login"):
                email = st.text_input("Email")
                pw = st.text_input("Password", type="password")
                if st.form_submit_button("Login", use_container_width=True):
                    try:
                        with session_scope() as db:
                            user = svc.authenticate(db, email, pw)
                    except PermissionError as e:       # too many failed attempts
                        st.error(str(e))
                        user = None
                    else:
                        if user:
                            st.session_state["user"] = user
                            st.session_state["last_active"] = time.time()
                            st.rerun()
                        st.error("Invalid email or password.")
            st.caption("Demo: admin@grievanceiq.local / Admin@123 · student@grievanceiq.local / Student@123 · "
                       "officer.electrical@grievanceiq.local / Officer@123")
        with t2:
            with st.form("register"):
                name = st.text_input("Full name")
                email = st.text_input("Email", key="reg_email")
                pw = st.text_input("Password (min 6 chars)", type="password", key="reg_pw")
                if st.form_submit_button("Create account", use_container_width=True):
                    try:
                        with session_scope() as db:
                            svc.create_user(db, name, email, pw, "citizen")
                        st.success("Account created. Please log in.")
                    except (ValidationError, ValueError) as e:
                        st.error("Check your details. The password needs 8+ characters with upper and lower case letters and a number."
                                 if isinstance(e, ValidationError) else str(e))


# =========================================================================== citizen pages
def page_submit():
    st.title("📝 Submit a Complaint")
    with session_scope() as db:
        depts = {d.name: d.id for d in db.query(Department).order_by(Department.name).all()}
    with st.form("complaint", clear_on_submit=True):
        title = st.text_input("Title", placeholder="e.g. Ceiling fan not working")
        desc = st.text_area("Describe the problem", height=140)
        c1, c2 = st.columns(2)
        dept = c1.selectbox("Department", list(depts))
        loc = c2.text_input("Location", placeholder="e.g. Hostel Block A")
        img = st.file_uploader("Supporting image (optional)", type=["png", "jpg", "jpeg"],
                               help="PNG or JPEG, up to 3 MB")
        go = st.form_submit_button("Submit complaint", use_container_width=True)
    if go:
        try:
            data = svc.ComplaintIn(title=title, description=desc, department_id=depts[dept], location=loc)
        except ValidationError:
            st.error("Title needs 5+ characters, description 15+, and location is required.")
            return
        try:
            with st.spinner("Analysing complaint..."):
                with session_scope() as db:
                    res = svc.submit_complaint(db, me()["id"], data, img.getvalue() if img else None,
                                               img.name if img else None)
        except ValueError as e:      # e.g. invalid or oversized image
            st.error(str(e))
            return
        st.success(f"Complaint #{res['id']} registered.")
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"**Category:** {res['category']}")
        c2.markdown(f"**Priority:** {badge(res['signals']['priority'])}", unsafe_allow_html=True)
        c3.markdown(f"**Urgency:** {badge(res['signals']['urgency'])}", unsafe_allow_html=True)
        if res["matches"] and res["duplicate_status"] != "None":
            st.info("Similar issues have already been reported. Your complaint is still registered "
                    "separately and has been flagged for review.")
        if res["signals"]["safety"]:
            st.warning("Possible safety concern detected. It has been flagged as high priority.")


def page_mine():
    st.title("📂 My Complaints")
    with session_scope() as db:
        df = svc.complaints_df(db, user_id=me()["id"])
    if df.empty:
        st.info("You have not submitted any complaints yet.")
        return
    st.dataframe(df[["id", "title", "category", "department", "location", "status", "priority", "created_at"]],
                 hide_index=True, use_container_width=True)
    cid = st.selectbox("Track complaint", df["id"].tolist(), format_func=lambda i: f"#{i} - "
                       f"{df.loc[df.id == i, 'title'].iloc[0]}")
    with session_scope() as db:
        c = db.get(Complaint, cid)
        if c.user_id != me()["id"]:          # ownership check (prevents viewing others' complaints)
            st.error("You do not have access to this complaint.")
            return
        st.markdown(f"**Status:** {badge(c.status)}", unsafe_allow_html=True)
        for h in c.history:
            st.markdown(f"<div class='gq-box'>{h.created_at:%d %b %Y %H:%M} · "
                        f"{html.escape(h.old_status or '—')} → <b>{html.escape(h.new_status)}</b>"
                        f"{' · ' + html.escape(h.note) if h.note else ''}</div>", unsafe_allow_html=True)
        if c.resolution_notes:
            st.success(f"Resolution: {c.resolution_notes}")
        if c.image_path and os.path.exists(c.image_path):
            st.image(c.image_path, width=300, caption=f"Photo attached to complaint #{c.id}")


# =========================================================================== dashboard
def page_dashboard():
    st.title("📊 Dashboard" if me()["role"] == "admin" else "📊 Department Overview")
    with session_scope() as db:
        svc.refresh_recurrence_labels(db)
        df = svc.complaints_df(db, department_id=dept_scope())
        hot = svc.hotspots_df(db, department_id=dept_scope())
        pending = db.query(RootCauseReport).filter(RootCauseReport.status == "Pending Review").count()
    if df.empty:
        st.info("No complaints yet." + (" Use **Users & Departments → Load demo data** to explore." if me()["role"] == "admin" else ""))
        return
    open_n = int((~df.status.isin(config.CLOSED)).sum())
    avg = df.res_hours.mean()
    cols = st.columns(5)
    with cols[0]: card("Total complaints", len(df), "all time")
    with cols[1]: card("Open", open_n, f"{open_n / len(df):.0%} of total")
    with cols[2]: card("Avg resolution", f"{avg:.0f} h" if pd.notna(avg) else "—", "resolved cases")
    with cols[3]: card("High-risk hotspots", int((hot.level == "High").sum()) if not hot.empty else 0, "dept + location")
    with cols[4]: card("Reports to review", pending, "AI root-cause")
    st.write("")
    a, b = st.columns(2)
    cat = df.category.value_counts().reset_index()
    a.plotly_chart(style(px.bar(cat, x="category", y="count", title="Complaints by category",
                                color_discrete_sequence=["#3b82f6"])), use_container_width=True)
    b.plotly_chart(style(px.pie(df, names="status", hole=.55, title="Status distribution",
                                color_discrete_sequence=px.colors.sequential.Blues_r)), use_container_width=True)
    c, d = st.columns(2)
    trend = df.set_index("created_at").resample("W").size().reset_index(name="complaints")
    c.plotly_chart(style(px.line(trend, x="created_at", y="complaints", markers=True, title="Weekly trend",
                                 color_discrete_sequence=["#60a5fa"])), use_container_width=True)
    perf = df.groupby("department").agg(avg_hours=("res_hours", "mean"), total=("id", "count")).reset_index()
    d.plotly_chart(style(px.bar(perf, x="department", y="avg_hours", title="Avg resolution time (hours) by department",
                                color="total", color_continuous_scale="Blues")), use_container_width=True)
    with st.expander("Text alternative for the charts"):
        st.write("Complaints by category")
        st.dataframe(cat, hide_index=True)
        st.write("Status distribution")
        st.dataframe(df.status.value_counts().reset_index(), hide_index=True)
        st.write("Weekly trend")
        st.dataframe(trend, hide_index=True)
        st.write("Average resolution hours by department")
        st.dataframe(perf, hide_index=True)
    if not hot.empty:
        top = hot.head(8)
        fig = px.bar(top, x="risk_score", y="location", orientation="h", color="level",
                     title="Top repeat-complaint hotspots (risk index)",
                     color_discrete_map={"High": "#f87171", "Medium": "#fbbf24", "Low": "#4ade80"})
        st.plotly_chart(style(fig, 340), use_container_width=True)


# =========================================================================== cases
def page_cases():
    st.title("🗂️ Complaints" if me()["role"] == "admin" else "🗂️ Assigned Cases")
    with session_scope() as db:
        df = svc.complaints_df(db, department_id=dept_scope())
    if df.empty:
        st.info("No complaints found.")
        return
    f1, f2, f3 = st.columns(3)
    status = f1.multiselect("Status", config.STATUSES)
    cat = f2.multiselect("Category", config.CATEGORIES)
    prio = f3.multiselect("Priority", ["High", "Medium", "Low"])
    v = df
    if status: v = v[v.status.isin(status)]
    if cat: v = v[v.category.isin(cat)]
    if prio: v = v[v.priority.isin(prio)]
    st.dataframe(v[["id", "title", "category", "department", "location", "status", "priority",
                    "safety", "duplicate", "created_at"]], hide_index=True, use_container_width=True)
    if v.empty:
        return
    cid = st.selectbox("Open case", v["id"].tolist(),
                       format_func=lambda i: f"#{i} - {v.loc[v.id == i, 'title'].iloc[0]}")
    with session_scope() as db:
        c = db.get(Complaint, cid)
        left, right = st.columns([3, 2])
        with left:
            st.subheader(f"#{c.id} {c.title}")
            st.write(c.description)
            st.markdown(f"{badge(c.status)} {badge(c.priority)} &nbsp; 📍 {html.escape(c.location)} · "
                        f"🏢 {html.escape(c.department.name)}", unsafe_allow_html=True)
            if c.image_path and os.path.exists(c.image_path):
                st.image(c.image_path, width=280, caption=f"Photo attached to complaint #{c.id}")
        with right:
            st.markdown("**AI analysis** (assistive signals only)")
            st.markdown(f"- Category: **{c.category}** ({c.category_confidence:.0%} confidence)\n"
                        f"- Sentiment: {c.sentiment} · Frustration: {'Yes' if c.frustration else 'No'}\n"
                        f"- Urgency: {c.urgency} · Safety concern: {'⚠️ Yes' if c.safety_flag else 'No'}")
            r = svc.risk_for(db, c.department_id, c.location)
            st.markdown(f"**Repeat risk here:** {badge(r['level'])} (index {r['score']}/100)", unsafe_allow_html=True)
            st.caption(r["action"])
        sims = svc.similar_for_complaint(db, c.id)
        st.markdown("**Similar complaints** (similarity ≠ proof of duplicate)")
        if sims:
            st.dataframe(pd.DataFrame([{"id": s["id"], "similarity": s["score"],
                                        "title": db.get(Complaint, s["id"]).title,
                                        "status": db.get(Complaint, s["id"]).status} for s in sims]),
                         hide_index=True, use_container_width=True)
        else:
            st.caption("None found.")
        with st.form(f"upd{c.id}"):
            ns = st.selectbox("Status", config.STATUSES, index=config.STATUSES.index(c.status))
            findings = st.text_area("Investigation findings (facts you verified on site)", c.investigation_findings or "")
            notes = st.text_area("Resolution notes", c.resolution_notes or "")
            if st.form_submit_button("Save update"):
                svc.update_complaint(db, c.id, me()["id"], ns, notes or None, findings or None)
                st.success("Updated.")


# =========================================================================== duplicates (admin)
def page_duplicates():
    guard("admin")
    st.title("🔁 Duplicate Review")
    st.caption("The system only *suggests* matches. Confirming links the complaints for analysis; "
               "nothing is merged or deleted.")
    with session_scope() as db:
        rows = db.query(Complaint).filter(Complaint.duplicate_status.in_(["Suggested", "Related"])) \
            .order_by(Complaint.duplicate_score.desc()).limit(50).all()
        if not rows:
            st.info("No pending duplicate suggestions.")
        for c in rows:
            o = db.get(Complaint, c.duplicate_of_id)
            with st.expander(f"#{c.id} ↔ #{o.id} · similarity {c.duplicate_score:.2f} · {c.duplicate_status}"):
                a, b = st.columns(2)
                a.markdown(f"**#{c.id}** ({c.location})\n\n{c.description}")
                b.markdown(f"**#{o.id}** ({o.location})\n\n{o.description}")
                x, y = st.columns(2)
                if x.button("✅ Confirm duplicate", key=f"cd{c.id}"):
                    svc.set_duplicate_decision(db, c.id, me()["id"], True)
                    st.rerun()
                if y.button("❌ Not a duplicate", key=f"nd{c.id}"):
                    svc.set_duplicate_decision(db, c.id, me()["id"], False)
                    st.rerun()


# =========================================================================== root-cause reports
def page_reports():
    st.title("🧠 Root-Cause Reports")
    prov = get_provider()
    st.caption(f"AI provider: **{prov.name}**" + ("" if prov.name != "offline" else
               " (set GEMINI_API_KEY in .env for AI hypotheses; offline mode reports facts only)"))
    if st.button("Analyse recent complaint groups"):
        with st.spinner("Clustering complaints and generating reports..."):
            with session_scope() as db:
                n, errs = svc.generate_reports(db, me()["id"])
        st.success(f"{n} new report(s) generated.")
        if errs:
            st.warning("AI provider error, fell back to offline mode: " + errs[0])
    with session_scope() as db:
        q = db.query(RootCauseReport).order_by(RootCauseReport.id.desc())
        if dept_scope():
            q = q.filter(RootCauseReport.department_id == dept_scope())
        reps = q.all()
        names = {d.id: d.name for d in db.query(Department).all()}
        if not reps:
            st.info("No reports yet. Groups need at least "
                    f"{config.MIN_CLUSTER} similar complaints.")
        for r in reps:
            d = json.loads(r.report_json)
            with st.expander(f"Report #{r.id} · {names.get(r.department_id, '')} · {r.location} · {r.status}"):
                st.markdown(f"{badge(r.status)} Confidence: {badge(d['confidence'])} · generated by {d.get('generated_by')}",
                            unsafe_allow_html=True)
                st.markdown(f"**Pattern:** {d['pattern']}")
                a, b = st.columns(2)
                a.markdown("**✅ Verified facts**\n" + "\n".join(f"- {x}" for x in d["verified_facts"]))
                b.markdown("**🧪 AI hypotheses (unverified)**\n" +
                           "\n".join(f"- {x}" for x in (d["ai_hypotheses"] or ["None offered"])))
                st.markdown(f"**Possible root cause (hypothesis):** {d['possible_root_cause']}")
                st.markdown("**Evidence**\n" + "\n".join(f"- {x}" for x in d["evidence"]))
                st.markdown("**Missing information**\n" + "\n".join(f"- {x}" for x in d["missing_information"]))
                st.markdown(f"**Suggested investigation:** {d['suggested_investigation']}  \n"
                            f"**Corrective action:** {d['corrective_action']}  \n"
                            f"**Preventive action:** {d['preventive_action']}  \n"
                            f"**Supporting complaints:** {', '.join('#' + str(i) for i in d['supporting_complaint_ids'])}")
                note = st.text_input("Review note", r.review_note or "", key=f"rn{r.id}")
                x, y, z = st.columns(3)
                if x.button("✅ Verify", key=f"v{r.id}"):
                    svc.review_report(db, r.id, me()["id"], True, note); st.rerun()
                if y.button("❌ Reject", key=f"r{r.id}"):
                    svc.review_report(db, r.id, me()["id"], False, note); st.rerun()
                if z.button("➕ Create preventive action", key=f"a{r.id}"):
                    try:
                        st.success("Action proposed." if svc.recommend_from_report(db, r.id, me()["id"])
                                   else "An open action already exists.")
                    except ValueError as e:
                        st.error(str(e))


# =========================================================================== recommendations
def page_recs():
    st.title("✅ Preventive Actions")
    if st.button("Generate from recurring patterns"):
        with session_scope() as db:
            n = svc.generate_recommendations(db, me()["id"])
        st.success(f"{n} new recommendation(s).")
    with session_scope() as db:
        q = db.query(Recommendation).order_by(Recommendation.id.desc())
        if dept_scope():
            q = q.filter(Recommendation.department_id == dept_scope())
        recs = q.all()
        officers = {u.id: u.name for u in db.query(User).filter(User.role == "officer").all()}
        dn = {d.id: d.name for d in db.query(Department).all()}
        if not recs:
            st.info("No recommendations yet.")
        for r in recs:
            with st.container(border=True):
                st.markdown(f"{badge(r.status)} **{html.escape(r.action)}**", unsafe_allow_html=True)
                st.caption(f"{dn.get(r.department_id, '')} · {r.location} · source: {r.source} · "
                           f"assigned: {officers.get(r.assigned_to, 'unassigned')}")
                c1, c2, c3, c4 = st.columns([1, 1, 2, 1])
                if c1.button("Accept", key=f"ac{r.id}"):
                    svc.update_recommendation(db, r.id, me()["id"], "Accepted"); st.rerun()
                if c2.button("Reject", key=f"rj{r.id}"):
                    svc.update_recommendation(db, r.id, me()["id"], "Rejected"); st.rerun()
                pick = c3.selectbox("Assign to", [0] + list(officers), key=f"as{r.id}", label_visibility="collapsed",
                                    format_func=lambda i: "Assign to..." if i == 0 else officers[i])
                if pick and pick != r.assigned_to:
                    svc.update_recommendation(db, r.id, me()["id"], assigned_to=pick); st.rerun()
                if c4.button("Complete", key=f"cp{r.id}"):
                    svc.update_recommendation(db, r.id, me()["id"], "Completed"); st.rerun()


# =========================================================================== risk
def page_risk():
    st.title("⚠️ Repeat-Complaint Risk")
    st.caption("The score is a transparent **heuristic index (0-100)**, not a probability. "
               "A Random Forest is trained only when enough labelled outcomes exist.")
    with session_scope() as db:
        svc.refresh_recurrence_labels(db)
        hot = svc.hotspots_df(db, department_id=dept_scope())
    if me()["role"] == "admin":
        if st.button("Train / re-train Random Forest"):
            with session_scope() as db:
                info = svc.train_rf(db)
            (st.success if info["trained"] else st.info)(info["message"])
    if svc._RF["info"] and svc._RF["info"].get("trained"):
        st.json(svc._RF["info"]["importance"], expanded=False)
    if hot.empty:
        st.info("No recent complaints to score.")
        return
    show = hot.drop(columns=["department_id", "factors", "action"]).copy()
    st.dataframe(show, hide_index=True, use_container_width=True)
    i = st.selectbox("Explain", hot.index, format_func=lambda i: f"{hot.loc[i, 'department']} · {hot.loc[i, 'location']}")
    row = hot.loc[i]
    st.markdown(f"### {badge(row['level'])} index {row['risk_score']}/100", unsafe_allow_html=True)
    if pd.notna(row["rf_estimate"]):
        st.caption(f"Random Forest estimate: {row['rf_estimate']:.0%} "
                   f"(model output, CV accuracy {svc._RF['info']['cv_accuracy']:.0%})")
    st.markdown("**Contributing factors**\n" + "\n".join(f"- {f}" for f in row["factors"]))
    st.info(f"Recommended: {row['action']}")
    if st.button("Save this prediction"):
        with session_scope() as db:
            svc.save_prediction(db, int(row["department_id"]), row["location"], svc.risk_for(db, int(row["department_id"]), row["location"]))
        st.success("Saved.")
    with session_scope() as db:
        hist = db.query(ModelPrediction).order_by(ModelPrediction.id.desc()).limit(15).all()
        if hist:
            st.markdown("**Recent saved predictions**")
            st.dataframe(pd.DataFrame([{"when": h.created_at, "location": h.location, "score": h.risk_score,
                                        "level": h.risk_level, "model": h.model_type} for h in hist]),
                         hide_index=True, use_container_width=True)


# =========================================================================== admin
def page_admin():
    guard("admin")
    st.title("👥 Users & Departments")
    with session_scope() as db:
        depts = {d.id: d.name for d in db.query(Department).order_by(Department.name).all()}
        users = db.query(User).order_by(User.id).all()
        st.dataframe(pd.DataFrame([{"id": u.id, "name": u.name, "email": u.email, "role": u.role,
                                    "department": depts.get(u.department_id, "—"), "active": u.active}
                                   for u in users]), hide_index=True, use_container_width=True)
        t1, t2, t3 = st.tabs(["Add user", "Departments", "Demo data"])
        with t1, st.form("newuser", clear_on_submit=True):
            n, e, p = st.text_input("Name"), st.text_input("Email"), st.text_input("Password", type="password")
            role = st.selectbox("Role", ["officer", "admin", "citizen"])
            dep = st.selectbox("Department (officers)", list(depts), format_func=lambda i: depts[i])
            if st.form_submit_button("Create user"):
                try:
                    svc.create_user(db, n, e, p, role, dep if role == "officer" else None, actor_id=me()["id"])
                    st.success("User created.")
                except (ValidationError, ValueError) as ex:
                    st.error("Invalid details." if isinstance(ex, ValidationError) else str(ex))
        with t1:
            uid = st.selectbox("Activate / deactivate user", [u.id for u in users],
                               format_func=lambda i: next(u.email for u in users if u.id == i))
            if st.button("Toggle active"):
                u = db.get(User, uid)
                u.active = not u.active
                svc.audit(db, me()["id"], "user_toggled", f"{u.email} -> {u.active}")
                st.rerun()
        with t2, st.form("newdept", clear_on_submit=True):
            name = st.text_input("New department name")
            if st.form_submit_button("Add department") and name.strip():
                if db.query(Department).filter(Department.name == name.strip()).first():
                    st.error("Already exists.")
                else:
                    db.add(Department(name=name.strip())); st.success("Added.")
        with t3:
            st.write("Creates ~60 realistic complaints (fans, leaks, garbage, bus delays, WiFi) over 60 days.")
            if st.button("Load demo data"):
                with st.spinner("Generating (first run downloads the embedding model)..."):
                    svc.load_demo_data(db, me()["id"])
                st.success("Demo data loaded. Open the Dashboard.")


def page_audit():
    guard("admin")
    st.title("🧾 Audit Log")
    with session_scope() as db:
        rows = db.query(AuditLog).order_by(AuditLog.id.desc()).limit(300).all()
        st.dataframe(pd.DataFrame([{"time": r.created_at, "user_id": r.user_id, "action": r.action,
                                    "details": r.details} for r in rows]), hide_index=True, use_container_width=True)


# =========================================================================== main
PAGES = {
    "citizen": {"📝 Submit Complaint": page_submit, "📂 My Complaints": page_mine},
    "officer": {"📊 Overview": page_dashboard, "🗂️ Cases": page_cases, "🧠 Root-Cause Reports": page_reports,
                "✅ Preventive Actions": page_recs, "⚠️ Repeat Risk": page_risk},
    "admin": {"📊 Dashboard": page_dashboard, "🗂️ All Complaints": page_cases, "🔁 Duplicate Review": page_duplicates,
              "🧠 Root-Cause Reports": page_reports, "✅ Preventive Actions": page_recs,
              "⚠️ Repeat Risk": page_risk, "👥 Users & Departments": page_admin, "🧾 Audit Log": page_audit},
}

bootstrap()
st.markdown(CSS, unsafe_allow_html=True)
if "user" in st.session_state:                       # auto-logout after inactivity
    if time.time() - st.session_state.get("last_active", 0) > sec.SESSION_TIMEOUT:
        st.session_state.clear()
        st.warning("You were signed out after 30 minutes of inactivity. Please log in again.")
    else:
        st.session_state["last_active"] = time.time()
if "user" not in st.session_state:
    login_screen()
    st.stop()

with st.sidebar:
    st.markdown("<div class='gq-brand'>Grievance<span>IQ</span></div>"
                "<div class='gq-tag'>Root-cause intelligence</div>", unsafe_allow_html=True)
    st.markdown(f"**{html.escape(me()['name'])}**  \n{badge(me()['role'].title())}", unsafe_allow_html=True)
    choice = st.radio("Navigate", list(PAGES[me()["role"]]), label_visibility="collapsed")
    st.divider()
    st.caption(f"Embeddings: {ai.embedding_model_name()} · LLM: {get_provider().name}")
    if st.button("Logout", use_container_width=True):
        st.session_state.clear()
        st.rerun()

try:
    PAGES[me()["role"]][choice]()
except PermissionError as e:
    st.error(str(e))