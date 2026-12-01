"""Pure AI/ML functions (no database access): classification, embeddings, similarity,
sentiment/urgency, clustering, risk scoring and the preventive playbook."""
import re
from collections import Counter
from functools import lru_cache

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

import config

# --------------------------------------------------------------------------- embeddings
@lru_cache(maxsize=1)
def _encoder():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    except Exception:
        return None  # offline / not installed -> hashing fallback


def embedding_model_name() -> str:
    return "all-MiniLM-L6-v2" if _encoder() is not None else "hashing-fallback"


def embed(texts):
    """Return L2-normalised embeddings (n, d). Uses MiniLM; falls back to hashing if unavailable."""
    texts = list(texts)
    enc = _encoder()
    if not texts:
        dimensions = enc.get_sentence_embedding_dimension() if enc is not None else 384
        return np.empty((0, dimensions), dtype=float)
    if enc is not None:
        return np.asarray(enc.encode(texts, normalize_embeddings=True))
    hv = HashingVectorizer(n_features=384, alternate_sign=False, norm="l2",
                           ngram_range=(1, 2), stop_words="english")
    return hv.transform(texts).toarray()


def top_similar(vec, ids, matrix, top_k=5, min_score=0.5):
    """Cosine similarity of one vector against a matrix. Returns [{'id', 'score'}]."""
    if len(ids) == 0:
        return []
    sims = cosine_similarity([vec], matrix)[0]
    order = np.argsort(-sims)[:top_k]
    return [{"id": int(ids[i]), "score": round(float(sims[i]), 3)}
            for i in order if sims[i] >= min_score]


def cluster(matrix, eps=0.45, min_samples=2):
    """DBSCAN on cosine distance. Label -1 = noise (no group)."""
    if len(matrix) < min_samples:
        return np.full(len(matrix), -1)
    return DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit_predict(matrix)


# --------------------------------------------------------------------------- classification
_SEED = {
    "Electricity": ["ceiling fan not working in room", "power cut for hours in hostel",
                    "light bulb fused in corridor", "electric socket sparking",
                    "short circuit in lab", "voltage fluctuation damaging equipment",
                    "tube light flickering", "no electricity in classroom"],
    "Water Supply": ["water leakage from pipe", "no water supply in washroom",
                     "tap is broken and leaking", "drinking water cooler not working",
                     "dirty water coming from tap", "low water pressure on upper floor",
                     "water tank overflowing", "water purifier not functioning"],
    "Sanitation": ["garbage not cleared for days", "washroom is very dirty",
                   "bad smell from drainage", "dustbins overflowing",
                   "toilets not cleaned", "sewage overflow near canteen",
                   "mosquito breeding in stagnant water", "cleaning staff not coming"],
    "Infrastructure": ["broken window glass in classroom", "cracks in wall of building",
                       "road has potholes", "broken bench in corridor",
                       "door lock damaged", "roof damaged and ceiling plaster falling",
                       "stairs railing loose", "damaged flooring tiles"],
    "Transport": ["bus arrives late every day", "bus skipped our stop",
                  "overcrowded bus", "bus driver driving rashly",
                  "no bus in the evening", "bus breakdown on the way",
                  "shuttle service irregular", "parking area congestion"],
    "Internet / IT": ["wifi not working in hostel", "internet very slow in library",
                      "computer lab systems not booting", "student portal login not working",
                      "projector software error", "email account blocked",
                      "lan port dead in lab", "server down during exam registration"],
    "Academic": ["exam result not declared", "attendance wrongly marked",
                 "timetable clash between classes", "faculty not taking lectures",
                 "syllabus not completed", "assignment grading unfair",
                 "course books unavailable in library", "revaluation request pending"],
}


@lru_cache(maxsize=1)
def _classifier():
    X, y = [], []
    for label, sents in _SEED.items():
        X += sents
        y += [label] * len(sents)
    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), stop_words="english"),
                        LogisticRegression(C=5, max_iter=1000))
    clf.fit(X, y)
    return clf


def classify(text: str):
    """Return (category, confidence). Low confidence -> 'Other'."""
    clf = _classifier()
    proba = clf.predict_proba([text])[0]
    i = int(np.argmax(proba))
    if proba[i] < 0.25:
        return "Other", float(proba[i])
    return str(clf.classes_[i]), float(proba[i])


# --------------------------------------------------------------------------- sentiment / urgency
_NEG = r"\b(worst|terrible|horrible|bad|pathetic|useless|disgusting|unacceptable|angry|frustrat\w*|irritat\w*|poor|ignored|annoy\w*|fed up|nobody|never)\b"
_FRUST = r"\b(again|still|repeatedly|many times|third time|no response|yet again|every day|for days|for weeks|fed up|ignored)\b"
_URG = r"\b(urgent\w*|immediately|asap|emergency|right now|critical|serious)\b"
_SAFE = r"\b(spark\w*|shock\w*|fire|smoke|short circuit|exposed wire|electrocut\w*|collaps\w*|crack\w*|falling|injur\w*|accident|gas leak|flood\w*|snake|harass\w*|unsafe|danger\w*|sewage)\b"


def analyze_signals(text: str) -> dict:
    """Transparent lexicon-based signals. They ASSIST triage; they are not the sole basis for priority."""
    t = text.lower()
    neg = len(re.findall(_NEG, t))
    urg = len(re.findall(_URG, t))
    safety = bool(re.search(_SAFE, t))
    frustration = bool(re.search(_FRUST, t))
    urgency = "High" if (safety or urg >= 2) else "Medium" if urg == 1 else "Low"
    sentiment = "Negative" if (neg >= 1 or frustration) else "Neutral"
    priority = "High" if (safety or urgency == "High") else "Medium" if (urgency == "Medium" or frustration) else "Low"
    return {"sentiment": sentiment, "frustration": frustration, "urgency": urgency,
            "safety": safety, "priority": priority}


# --------------------------------------------------------------------------- risk
FEATURE_KEYS = ["c7", "c30", "unresolved", "avg_res_h", "repeats", "dept_hist"]


def rule_risk(f: dict) -> dict:
    """Transparent additive index (0-100). It is a heuristic index, NOT a probability."""
    parts = {
        "Complaints in last 7 days": min(f["c7"] * 10, 30),
        "Complaints in last 30 days": min(f["c30"] * 2.5, 20),
        "Previous unresolved complaints": min(f["unresolved"] * 8, 20),
        "Slow average resolution": min(f["avg_res_h"] / 72 * 10, 10),
        "Repeated issue pattern": min(f["repeats"] * 5, 15),
        "Department history (90 days)": min(f["dept_hist"] * 0.5, 5),
    }
    score = round(sum(parts.values()), 1)
    level = "High" if score >= 60 else "Medium" if score >= 30 else "Low"
    factors = [f"{k}: +{v:.1f} pts" for k, v in parts.items() if v > 0]
    action = {"High": "Schedule a preventive inspection now and assign an owner for the recurring issue.",
              "Medium": "Review recent complaints for this location and plan a preventive check.",
              "Low": "Continue routine monitoring."}[level]
    return {"score": score, "level": level, "factors": factors, "action": action}


def train_rf(X, y):
    """Train Random Forest only when enough labelled outcomes exist. Returns (model|None, info)."""
    y = np.array(y)
    if len(y) < config.RF_MIN_SAMPLES or len(set(y.tolist())) < 2:
        return None, {"trained": False, "message":
                      f"Need at least {config.RF_MIN_SAMPLES} labelled outcomes with both classes "
                      f"(have {len(y)}). Using the rule-based score only."}
    cv = min(5, min(Counter(y.tolist()).values()))
    if cv < 2:
        return None, {"trained": False, "message": "Too few examples of the minority class to validate."}
    model = RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=42)
    acc = float(cross_val_score(model, X, y, cv=cv, scoring="accuracy").mean())
    model.fit(X, y)
    imp = dict(zip(FEATURE_KEYS, [round(float(v), 3) for v in model.feature_importances_]))
    return model, {"trained": True, "n": len(y), "cv_accuracy": round(acc, 3), "cv_folds": cv,
                   "importance": imp,
                   "message": f"Random Forest trained on {len(y)} outcomes; {cv}-fold CV accuracy {acc:.0%}."}


# --------------------------------------------------------------------------- preventive playbook
_KEYWORD_PLAYBOOK = [
    (r"\bfan", "Preventive electrical inspection of fans, regulators and wiring at {loc}."),
    (r"\bleak|\bpipe|\btap\b", "Plumbing maintenance inspection (pipes, joints, taps) at {loc}."),
    (r"\bbus|\bshuttle", "Transport scheduling review (timings, route load, spare vehicles) for {loc}."),
    (r"\bwifi|\binternet|\bnetwork", "Network health check and access-point audit at {loc}."),
    (r"\bgarbage|\bdustbin|\bclean", "Cleaning schedule and waste-collection frequency review at {loc}."),
]
_CATEGORY_PLAYBOOK = {
    "Electricity": "Preventive electrical inspection at {loc}.",
    "Water Supply": "Plumbing and water-supply maintenance inspection at {loc}.",
    "Sanitation": "Cleaning schedule review at {loc}.",
    "Infrastructure": "Structural and maintenance audit at {loc}.",
    "Transport": "Transport scheduling review for {loc}.",
    "Internet / IT": "Network and systems health check at {loc}.",
    "Academic": "Process review with the academic office for {loc}.",
    "Other": "Manual pattern review by the department head for {loc}.",
}


def recommend_action(category: str, text: str, location: str) -> str:
    t = text.lower()
    for pattern, action in _KEYWORD_PLAYBOOK:
        if re.search(pattern, t):
            return action.format(loc=location)
    return _CATEGORY_PLAYBOOK.get(category, _CATEGORY_PLAYBOOK["Other"]).format(loc=location)