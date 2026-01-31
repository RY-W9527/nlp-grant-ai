#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Feature extraction (General / Training / Sites & Support) from JSON with structure:
{
  "APPLICATION DETAILS": {
    "Scientific Abstract": "...",
    "Plain English Summary": "...",
    "Changes from Previous Stage": "...",
    "Working with People and Communities Summary": "..."
  }
}

Usage:
  python extract_gts_features.py --input IC00494_after.json --output g_t_s_features.json --use-llm
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import requests



# -----------------------------
# 0) Schema helpers
# -----------------------------

@dataclass
class EvidenceItem:
    quote: str
    section: str
    span_hint: str = ""

    def to_dict(self) -> Dict[str, str]:
        return {"quote": self.quote, "section": self.section, "span_hint": self.span_hint}


def make_field(value: Any = None, evidence: Optional[List[EvidenceItem]] = None) -> Dict[str, Any]:
    return {"value": value, "evidence": [e.to_dict() for e in (evidence or [])]}


def is_positive(value: Any) -> bool:
    if value is True:
        return True
    if isinstance(value, int) and value > 0:
        return True
    if isinstance(value, float) and value > 0:
        return True
    if isinstance(value, str) and value.strip() != "":
        return True
    return False


def enforce_evidence_if_positive(field: Dict[str, Any], feature_name: str) -> Dict[str, Any]:
    """If positive value but no evidence, downgrade to null/0/false."""
    value = field.get("value", None)
    evidence = field.get("evidence", [])

    if is_positive(value) and len(evidence) == 0:
        # downgrade
        if isinstance(value, bool):
            field["value"] = None
        elif isinstance(value, (int, float)):
            field["value"] = 0
        else:
            field["value"] = None
    return field


# -----------------------------
# 1) Section routing (Primary + Fallback)
# -----------------------------

SECTION_PRIORITY: Dict[str, List[str]] = {
    # General
    "why_this_award_explicit": ["Plain English Summary", "Changes from Previous Stage"],
    "why_now_justified": ["Changes from Previous Stage", "Plain English Summary"],
    "career_impact_described": ["Plain English Summary", "Changes from Previous Stage", "Scientific Abstract"],
    "career_trajectory_clear": ["Plain English Summary", "Scientific Abstract", "Changes from Previous Stage"],
    "partnership_development_mentioned": ["Working with People and Communities Summary", "Plain English Summary", "Scientific Abstract"],

    # Training
    "training_plan_present": ["Changes from Previous Stage", "Scientific Abstract", "Plain English Summary"],
    "training_timeline_present": ["Changes from Previous Stage", "Scientific Abstract"],
    "skill_gaps_identified": ["Changes from Previous Stage", "Plain English Summary"],
    "training_linked_to_project_tasks": ["Scientific Abstract", "Changes from Previous Stage"],
    "training_linked_to_career_goals": ["Plain English Summary", "Changes from Previous Stage"],
    "training_activity_count": ["Changes from Previous Stage", "Scientific Abstract", "Plain English Summary"],

    # Sites & support
    "org_track_record_mentioned": ["Scientific Abstract", "Working with People and Communities Summary", "Changes from Previous Stage"],
    "supervisory_roles_defined": ["Scientific Abstract", "Changes from Previous Stage"],
    "supervision_framework_structured": ["Changes from Previous Stage", "Scientific Abstract"],
    "infrastructure_resources_described": ["Scientific Abstract", "Working with People and Communities Summary"],
    "inclusive_supportive_culture_mentioned": ["Working with People and Communities Summary", "Plain English Summary"],
}


# -----------------------------
# 2) Lightweight rule extractors (fast + robust)
#    We do rules where we can confidently detect signals.
# -----------------------------

# Basic patterns (keep conservative; we want precision, not recall)
P_TRAINING = re.compile(r"\b(training|workshop|course|mentoring|mentor|secondment|placement|capacity[- ]building)\b", re.I)
P_TIMELINE = re.compile(r"\b(year\s*\d+|month\s*\d+|months?|weeks?|phase\s*\d+|timeline|sequenc|staged)\b", re.I)
P_SKILL_GAP = re.compile(r"\b(gap|lack|need to develop|training need|skills? need|limited experience)\b", re.I)

P_AWARD_WHY = re.compile(r"\b(award|fellowship|career development|this funding|this support)\b", re.I)
P_WHY_NOW = re.compile(r"\b(why now|now is the right time|at this stage|transition|next step)\b", re.I)

P_CAREER = re.compile(r"\b(career|trajectory|long[- ]term|future|programme|independ(en|ent)ce|next step)\b", re.I)
P_CAREER_IMPACT = re.compile(r"\b(will enable me to|will allow me to|position me to|help me to)\b", re.I)

P_PARTNERSHIP = re.compile(r"\b(partner(ship)?|collaborat(e|ion)|NHS|public health|social care|charit(y|ies)|industry)\b", re.I)

P_TRACK_RECORD = re.compile(r"\b(track record|previous (work|studies|projects)|fund(ed|ing)|award(s)?|publication(s)?|expertise)\b", re.I)
P_SUPERVISOR = re.compile(r"\b(supervisor|supervision|mentor|mentorship|PI|co-PI)\b", re.I)
P_MEETINGS = re.compile(r"\b(weekly|monthly|fortnightly|meeting(s)?|supervision committee)\b", re.I)
P_INFRA = re.compile(r"\b(facilit(y|ies)|infrastructure|resource(s)?|platform|data access|site(s)?|clinic(s)?|laborator(y|ies))\b", re.I)
P_INCLUSIVE = re.compile(r"\b(inclusive|equity|diversity|accessib(le|ility)|underrepresented|supportive environment|integrity)\b", re.I)


def find_best_quote(text: str, pattern: re.Pattern, max_len: int = 240) -> Optional[str]:
    """Return a short verbatim quote around the first match."""
    m = pattern.search(text)
    if not m:
        return None
    start = max(0, m.start() - 80)
    end = min(len(text), m.end() + 120)
    quote = text[start:end].strip()

    # shrink if too long
    if len(quote) > max_len:
        quote = quote[:max_len].rstrip() + "…"
    return quote


def count_training_activities(text: str) -> int:
    """
    Conservative count: count distinct activity keywords occurrences (dedup by keyword),
    not every match, to avoid overcounting.
    """
    keywords = ["course", "workshop", "mentoring", "mentor", "secondment", "placement", "training"]
    hits = set()
    lower = text.lower()
    for kw in keywords:
        if kw in lower:
            hits.add(kw)
    # Don't count generic "training" if we already have at least one specific activity
    if "training" in hits and len(hits) > 1:
        hits.remove("training")
    return len(hits)


# -----------------------------
# 3) Optional LLM extractor interface
#    Plug in your actual client (OpenAI / local model / etc.)
# -----------------------------

class LLMClient:
    def extract_feature(self, feature_name: str, grant_text: str, sections_used: List[str]) -> Dict[str, Any]:
        """
        Return dict: {"value": ..., "evidence": [{"quote":..., "section":..., "span_hint":...}, ...]}
        IMPORTANT: quote must be verbatim substring of the given section texts.
        """
        raise NotImplementedError("Wire your LLM client here.")

class OllamaClient(LLMClient):
    def __init__(self, model: str = "llama3.1:8b", base_url: str = "http://127.0.0.1:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def chat(self, prompt: str) -> str:
        """
        Calls Ollama /api/chat and returns assistant content.
        We force JSON-only output by setting format="json".
        """
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You must output valid JSON only. No markdown."},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "format": "json"
        }
        r = requests.post(url, json=payload, timeout=120)
        r.raise_for_status()
        data = r.json()
        return data["message"]["content"]

    def extract_feature(self, feature_name: str, grant_text: str, sections_used: List[str]) -> Dict[str, Any]:
        # NOTE: we need the actual section texts; easiest is to pass them in externally.
        # We'll assume grant_text is already the merged GRANT_TEXT (from llm_prompt).
        raw = self.chat(grant_text)

        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            # Hard fallback: try to locate a JSON object in the response
            m = re.search(r"\{.*\}", raw, re.S)
            obj = json.loads(m.group(0)) if m else {"value": None, "evidence": []}

        # Normalize
        if "value" not in obj:
            obj["value"] = None
        if "evidence" not in obj or not isinstance(obj["evidence"], list):
            obj["evidence"] = []
        return obj



def llm_prompt(feature_name: str, section_texts: Dict[str, str]) -> str:
    """
    Strict prompt (anti-criteria-copy; evidence required).
    You can reuse for OpenAI/chat models etc.
    """
    # NOTE: We only pass GRANT_TEXT; criteria not included to prevent copying.
    # Feature definition is embedded as short instruction.
    feature_def = {
        "why_this_award_explicit": "Does the text explicitly explain why this is an award/fellowship (career-development) need, not just a regular project grant? Return true/false.",
        "why_now_justified": "Does the text justify why now (timing/career stage/transition)? Return true/false.",
        "career_impact_described": "Does the text describe the impact of securing the award on the applicant's career (not project impact)? Return true/false.",
        "career_trajectory_clear": "Does the text state a clear long-term research vision / career trajectory? Return true/false.",
        "partnership_development_mentioned": "Does the text mention developing partnerships (e.g., NHS/public health/social care/charity/industry)? Return true/false.",

        "training_plan_present": "Is there a concrete training plan described (activities or training content), beyond a vague statement? Return true/false.",
        "training_timeline_present": "Is there an explicit timeline/sequencing for training (years/months/phases)? Return true/false.",
        "skill_gaps_identified": "Does the text explicitly identify personal skill gaps/training needs? Return true/false.",
        "training_linked_to_project_tasks": "Does the text link training to specific project tasks/methods (training enables doing X in the project)? Return true/false.",
        "training_linked_to_career_goals": "Does the text link training to long-term career goals/trajectory? Return true/false.",

        "org_track_record_mentioned": "Does the text mention organisational/partner track record (publications, prior projects, awards, funding success, expertise)? Return true/false.",
        "supervisory_roles_defined": "Does the text define supervisor/mentor roles and responsibilities (not just names)? Return true/false.",
        "supervision_framework_structured": "Does the text describe a structured supervision framework (frequency/format/committee/accountability)? Return true/false.",
        "infrastructure_resources_described": "Does the text describe facilities/infrastructure/resources/sites supporting the work? Return true/false.",
        "inclusive_supportive_culture_mentioned": "Does the text mention inclusive/supportive culture, DEI policies/practices, accessibility, or research integrity? Return true/false.",
    }.get(feature_name, "Return true/false based on the text.")

    merged = "\n\n".join([f"[{sec}]\n{txt}" for sec, txt in section_texts.items() if txt.strip()])

    return f"""You are an information extraction system.
You MUST use ONLY the provided GRANT_TEXT. Do NOT invent or infer.
If you answer true or provide a non-zero number, you MUST include at least one verbatim quote as evidence.

Task: {feature_def}

Return JSON ONLY in this format:
{{
  "value": true|false,
  "evidence": [
    {{"quote": "...", "section": "...", "span_hint": "..."}}
  ]
}}

GRANT_TEXT:
{merged}
"""


# -----------------------------
# 4) Orchestrator
# -----------------------------

def load_application_details(path: str) -> Dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    details = data.get("APPLICATION DETAILS", {})
    if not isinstance(details, dict):
        raise ValueError("Invalid JSON: 'APPLICATION DETAILS' must be a dict.")
    # Normalize keys exactly as expected
    return {k: (v or "") for k, v in details.items()}


def get_section_texts(details: Dict[str, str], sections: List[str]) -> Dict[str, str]:
    return {sec: details.get(sec, "") for sec in sections if details.get(sec, "").strip()}


def rule_extract_boolean(feature: str, section_texts: Dict[str, str]) -> Dict[str, Any]:
    """
    Conservative rule-based extractor: returns value + 0-1 evidence.
    If uncertain, returns null.
    """
    # Combine texts for detection but keep evidence per section
    for sec, txt in section_texts.items():
        if feature == "why_this_award_explicit":
            # need both: award-like mention AND a justification phrase (keep conservative)
            if P_AWARD_WHY.search(txt) and re.search(r"\b(right next step|needed|necessary|will enable)\b", txt, re.I):
                q = find_best_quote(txt, P_AWARD_WHY)
                return make_field(True, [EvidenceItem(q or txt[:200], sec, "rule:award+justification")])
            continue

        if feature == "why_now_justified":
            if P_WHY_NOW.search(txt) or re.search(r"\b(at this stage|at this point|now)\b", txt, re.I):
                q = find_best_quote(txt, P_WHY_NOW) or find_best_quote(txt, re.compile(r"\b(at this stage|now)\b", re.I))
                return make_field(True, [EvidenceItem(q or txt[:200], sec, "rule:timing")])
            continue

        if feature == "career_impact_described":
            if P_CAREER.search(txt) and P_CAREER_IMPACT.search(txt):
                q = find_best_quote(txt, P_CAREER_IMPACT) or find_best_quote(txt, P_CAREER)
                return make_field(True, [EvidenceItem(q or txt[:200], sec, "rule:career+enable")])
            continue

        if feature == "career_trajectory_clear":
            if re.search(r"\b(long[- ]term|future research|research programme|trajectory)\b", txt, re.I):
                q = find_best_quote(txt, re.compile(r"\b(long[- ]term|trajectory|research programme)\b", re.I))
                return make_field(True, [EvidenceItem(q or txt[:200], sec, "rule:trajectory")])
            continue

        if feature == "partnership_development_mentioned":
            if P_PARTNERSHIP.search(txt) and re.search(r"\b(develop|build|strengthen|expand)\b", txt, re.I):
                q = find_best_quote(txt, P_PARTNERSHIP)
                return make_field(True, [EvidenceItem(q or txt[:200], sec, "rule:partnership+verb")])
            continue

        if feature == "training_plan_present":
            if P_TRAINING.search(txt):
                q = find_best_quote(txt, P_TRAINING)
                return make_field(True, [EvidenceItem(q or txt[:200], sec, "rule:training")])
            continue

        if feature == "training_timeline_present":
            if P_TIMELINE.search(txt):
                q = find_best_quote(txt, P_TIMELINE)
                return make_field(True, [EvidenceItem(q or txt[:200], sec, "rule:timeline")])
            continue

        if feature == "skill_gaps_identified":
            if P_SKILL_GAP.search(txt):
                q = find_best_quote(txt, P_SKILL_GAP)
                return make_field(True, [EvidenceItem(q or txt[:200], sec, "rule:skill_gap")])
            continue

        if feature == "training_linked_to_project_tasks":
            # Heuristic: training keyword + method/task keyword
            if P_TRAINING.search(txt) and re.search(r"\b(analysis|evaluate|trial|randomi|intervention|method|WP\d+)\b", txt, re.I):
                q = find_best_quote(txt, P_TRAINING)
                return make_field(True, [EvidenceItem(q or txt[:200], sec, "rule:training+task")])
            continue

        if feature == "training_linked_to_career_goals":
            if P_TRAINING.search(txt) and P_CAREER.search(txt):
                q = find_best_quote(txt, P_TRAINING)
                return make_field(True, [EvidenceItem(q or txt[:200], sec, "rule:training+career")])
            continue

        if feature == "org_track_record_mentioned":
            if P_TRACK_RECORD.search(txt):
                q = find_best_quote(txt, P_TRACK_RECORD)
                return make_field(True, [EvidenceItem(q or txt[:200], sec, "rule:track_record")])
            continue

        if feature == "supervisory_roles_defined":
            # Require role verbs near supervisor terms
            if P_SUPERVISOR.search(txt) and re.search(r"\b(will|role|responsibilit|support|guide|mentor)\b", txt, re.I):
                q = find_best_quote(txt, P_SUPERVISOR)
                return make_field(True, [EvidenceItem(q or txt[:200], sec, "rule:supervisor+role")])
            continue

        if feature == "supervision_framework_structured":
            if P_SUPERVISOR.search(txt) and P_MEETINGS.search(txt):
                q = find_best_quote(txt, P_MEETINGS)
                return make_field(True, [EvidenceItem(q or txt[:200], sec, "rule:meetings")])
            continue

        if feature == "infrastructure_resources_described":
            if P_INFRA.search(txt):
                q = find_best_quote(txt, P_INFRA)
                return make_field(True, [EvidenceItem(q or txt[:200], sec, "rule:infrastructure")])
            continue

        if feature == "inclusive_supportive_culture_mentioned":
            if P_INCLUSIVE.search(txt):
                q = find_best_quote(txt, P_INCLUSIVE)
                return make_field(True, [EvidenceItem(q or txt[:200], sec, "rule:inclusive")])
            continue

    # If no rule hit, return null (unknown)
    return make_field(None, [])


def extract_training_activity_count(section_texts: Dict[str, str]) -> Dict[str, Any]:
    # count across all routed sections but attach evidence from the section with the most signals
    best_sec = None
    best_count = 0
    best_txt = ""

    for sec, txt in section_texts.items():
        c = count_training_activities(txt)
        if c > best_count:
            best_count = c
            best_sec = sec
            best_txt = txt

    if best_count <= 0:
        return make_field(0, [])

    # Evidence: grab a snippet containing at least one activity word
    q = find_best_quote(best_txt, P_TRAINING) or best_txt[:200]
    return make_field(best_count, [EvidenceItem(q, best_sec or "", "rule:activity_count")])


def extract_feature(
    feature_name: str,
    details: Dict[str, str],
    use_llm: bool = False,
    llm: Optional[LLMClient] = None,
) -> Dict[str, Any]:
    sections = SECTION_PRIORITY[feature_name]
    section_texts = get_section_texts(details, sections)

    # Special: count feature
    if feature_name == "training_activity_count":
        field = extract_training_activity_count(section_texts)
        return enforce_evidence_if_positive(field, feature_name)

    # 1) Try rules
    field = rule_extract_boolean(feature_name, section_texts)
    field = enforce_evidence_if_positive(field, feature_name)

    # 2) If rules found something, done
    if field["value"] is True or (field["value"] is False and field["evidence"]):
        return field

    # 3) Optionally call LLM when rule did not find evidence
    if use_llm:
        if llm is None:
            raise ValueError("--use-llm set but no LLM client provided.")
        # You can pass multiple sections to LLM (primary+fallback) to reduce misses
        prompt = llm_prompt(feature_name, section_texts)
        res = llm.extract_feature(feature_name, prompt, sections)

        # enforce
        if "value" not in res:
            res["value"] = None
        if "evidence" not in res:
            res["evidence"] = []
        return enforce_evidence_if_positive(res, feature_name)

    return field


def build_output(details: Dict[str, str], use_llm: bool = False, llm: Optional[LLMClient] = None) -> Dict[str, Any]:
    # feature lists (high-priority minimal set)
    general_feats = [
        "why_this_award_explicit",
        "why_now_justified",
        "career_impact_described",
        "career_trajectory_clear",
        "partnership_development_mentioned",
    ]
    training_feats = [
        "training_plan_present",
        "training_timeline_present",
        "skill_gaps_identified",
        "training_linked_to_project_tasks",
        "training_linked_to_career_goals",
        "training_activity_count",
    ]
    sites_feats = [
        "org_track_record_mentioned",
        "supervisory_roles_defined",
        "supervision_framework_structured",
        "infrastructure_resources_described",
        "inclusive_supportive_culture_mentioned",
    ]

    out = {
        "schema_version": "v0.1",
        "module": "general_training_sites_support",
        "input_sections_present": [k for k, v in details.items() if (v or "").strip()],
        "features": {"general": {}, "training_and_development": {}, "sites_and_support": {}},
        "extraction_rules": {
            "evidence_required_if_positive": True,
            "evidence_must_be_verbatim": True,
            "max_evidence_per_field": 2,
            "section_routing": SECTION_PRIORITY,
        },
    }

    for f in general_feats:
        out["features"]["general"][f] = extract_feature(f, details, use_llm=use_llm, llm=llm)

    for f in training_feats:
        out["features"]["training_and_development"][f] = extract_feature(f, details, use_llm=use_llm, llm=llm)

    for f in sites_feats:
        out["features"]["sites_and_support"][f] = extract_feature(f, details, use_llm=use_llm, llm=llm)

    return out


# -----------------------------
# 5) CLI
# -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to input JSON (e.g., IC00494_after.json)")
    ap.add_argument("--output", required=True, help="Path to output JSON")
    ap.add_argument("--use-llm", action="store_true", help="Enable LLM fallback (requires wiring LLMClient)")
    args = ap.parse_args()

    details = load_application_details(args.input)

    # If you want to use LLM: implement a concrete LLMClient and pass it here
    llm_client = OllamaClient(model="llama3.1:8b")

    result = build_output(details, use_llm=args.use_llm, llm=llm_client)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"Wrote: {args.output}")


if __name__ == "__main__":
    main()
