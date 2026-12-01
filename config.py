"""Central configuration. Values come from .env (python-dotenv) with safe defaults."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'grievanceiq.db'}")
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")

CATEGORIES = ["Electricity", "Water Supply", "Sanitation", "Infrastructure",
              "Transport", "Internet / IT", "Academic", "Other"]
STATUSES = ["Submitted", "Assigned", "In Progress", "Resolved", "Closed"]
CLOSED = ("Resolved", "Closed")

DEFAULT_DEPARTMENTS = ["Electrical", "Water Supply", "Sanitation", "Civil & Infrastructure",
                       "Transport", "IT Services", "Academic Affairs", "General Administration"]

SIM_RELATED = 0.60      # cosine similarity: "related" complaint
SIM_DUPLICATE = 0.80    # cosine similarity: "possible duplicate" (still needs admin confirmation)
MIN_CLUSTER = 3         # min complaints to form a root-cause group
RF_MIN_SAMPLES = 30     # labelled outcomes needed before Random Forest is trained