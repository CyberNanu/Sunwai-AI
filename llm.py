"""LLM provider layer. Add a new provider by subclassing LLMProvider and registering it in get_provider()."""
import json
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import List, Literal

from pydantic import BaseModel, Field

import config


class RootCauseOut(BaseModel):
    """Schema every provider's answer must satisfy."""
    pattern: str
    possible_root_cause: str
    supporting_complaint_ids: List[int] = Field(default_factory=list)
    affected_department: str = ""
    affected_location: str = ""
    verified_facts: List[str] = Field(default_factory=list)   # directly from the data
    ai_hypotheses: List[str] = Field(default_factory=list)    # NOT verified
    evidence: List[str] = Field(default_factory=list)
    missing_information: List[str] = Field(default_factory=list)
    suggested_investigation: str = ""
    corrective_action: str = ""
    preventive_action: str = ""
    confidence: Literal["Low", "Medium", "High"] = "Low"


PROMPT = """You are a careful root-cause analyst for a grievance system.
Analyse ONLY the complaint data below. Rules:
- Never invent facts, IDs, locations, equipment or causes. Use only what is in the data.
- Put only directly observable statements in "verified_facts" (counts, dates, locations, officer findings).
- Put every inference in "ai_hypotheses" and phrase it as a hypothesis, not a fact.
- "supporting_complaint_ids" must be a subset of the IDs provided.
- If evidence is weak, say so in "missing_information" and set confidence to "Low".
- Return ONLY JSON with these keys: pattern, possible_root_cause, supporting_complaint_ids,
  affected_department, affected_location, verified_facts, ai_hypotheses, evidence,
  missing_information, suggested_investigation, corrective_action, preventive_action,
  confidence (Low|Medium|High).

DATA:
{data}
"""


class LLMProvider(ABC):
    name = "base"

    @abstractmethod
    def analyze_cluster(self, facts: dict) -> dict:
        ...


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, api_key: str, model: str):
        from google import genai
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def analyze_cluster(self, facts: dict) -> dict:
        resp = self.client.models.generate_content(
            model=self.model,
            contents=PROMPT.format(data=json.dumps(facts, default=str, indent=1)),
            config={"response_mime_type": "application/json", "temperature": 0.2})
        text = re.sub(r"^```(?:json)?|```$", "", resp.text.strip(), flags=re.M).strip()
        return json.loads(text)


class OfflineProvider(LLMProvider):
    """Used when no API key is set. Reports facts only and refuses to guess a root cause."""
    name = "offline"

    def analyze_cluster(self, facts: dict) -> dict:
        cs = facts["complaints"]
        cats = Counter(c["category"] for c in cs).most_common(1)[0][0]
        locs = Counter(c["location"] for c in cs).most_common(1)[0][0]
        return {
            "pattern": f"{len(cs)} semantically similar '{cats}' complaints, most often at {locs}.",
            "possible_root_cause": "Not determined - no AI provider configured. Investigation required.",
            "supporting_complaint_ids": [c["id"] for c in cs],
            "affected_department": facts["department"], "affected_location": locs,
            "verified_facts": [f"{len(cs)} related complaints between {facts['first']} and {facts['last']}.",
                               f"{sum(c['status'] not in config.CLOSED for c in cs)} still unresolved."],
            "ai_hypotheses": [],
            "evidence": [f"Complaint #{c['id']}: {c['text'][:90]}" for c in cs[:4]],
            "missing_information": ["Asset/equipment details", "Maintenance history", "Officer inspection findings"],
            "suggested_investigation": "Inspect the affected location and check maintenance records.",
            "corrective_action": "Fix individual faults reported in the linked complaints.",
            "preventive_action": "Schedule a preventive inspection of the affected area.",
            "confidence": "Low"}


def get_provider() -> LLMProvider:
    if config.LLM_PROVIDER == "gemini" and config.GEMINI_API_KEY:
        try:
            return GeminiProvider(config.GEMINI_API_KEY, config.GEMINI_MODEL)
        except Exception:
            pass
    return OfflineProvider()