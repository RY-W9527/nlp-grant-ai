# pipeline_research_experience.py
"""
Input:  a Narrative-CV JSON in YOUR current format:
{
  "doc_type": "...",
  "modules_found": 5,
  "modules": [{"module_id":1,"title":"...","text":"..."}, ...]
}

Output: a score JSON focused on the criterion:
"Relevant Research Experience and Training"

Design goals:
- local, small compute (rules/regex, no heavy models)
- explainable features + evidence sentences
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any


# -----------------------------
# Keyword banks (edit as needed)
# -----------------------------

STUDY_TRIAL_TERMS = [
    "clinical trial", "trial", "early-phase", "first-in-patients", "first-in-patient",
    "phase", "placebo", "randomi", "protocol", "recruitment", "regulatory", "governance",
    "ethics", "consent", "intervention", "administr", "treatment"
]

RESEARCH_VERBS = [
    "designed", "conducted", "investigated", "integrat", "analys", "measured",
    "administer", "profiled", "assessed", "collected", "coordinat", "developed",
    "validated", "implemented", "optimised", "refined", "led", "oversaw"
]

# Methods grouped into categories -> diversity signal
METHOD_CATEGORIES: Dict[str, List[str]] = {
    "trial_design_delivery": ["clinical trial", "trial", "protocol", "randomi", "placebo", "recruitment", "governance", "regulatory"],
    "imaging": ["neuroimaging", "mri", "fmri", "pet", "scan"],
    "psychometrics": ["psychometric", "questionnaire", "scale", "survey", "assessment"],
    "physiology_endocrine": ["physiological", "endocrine", "hormonal", "hormone", "profil", "biomarker", "assay"],
    "data_management_analysis": ["data management", "quality control", "statistic", "quantitative", "model", "analysis", "dataset"],
    "patient_public": ["ppie", "patient and public", "advisory group", "stakeholder", "engagement", "patient-centred", "patient-centered"],
    "translation_impact": ["translational", "guidance", "nice", "nhs", "patient care", "practice-changing", "implementation"],
}

# Training / formal credential signals
TRAINING_TERMS = [
    "mres", "msc", "mphil", "phd", "fellowship", "training fellowship", "lectureship",
    "scholarship", "distinction", "dean", "prize", "award", "certificate", "course",
    "academic clinical", "nihr", "mrc-funded", "competitive"
]

# Alignment skill buckets (can mirror what your call/proposal expects)
ALIGNMENT_SKILLS: Dict[str, List[str]] = {
    "trial_leadership_and_delivery": ["led", "clinical trial", "trial", "study design", "protocol", "regulatory", "recruitment", "governance"],
    "measurement_and_assessment": ["neuroimaging", "psychometric", "assessment", "physiological", "endocrine", "profil"],
    "patient_involvement": ["ppie", "patient and public", "advisory group", "patient-centred", "engagement"],
    "translation_and_impact": ["translational", "nice", "nhs", "guidance", "patient care", "practice-changing"],
    "team_science_and_collaboration": ["multidisciplinary", "collaboration", "international", "working relationships", "team"],
}


# -----------------------------
# Helpers
# -----------------------------

def safe_lower(s: str) -> str:
    return (s or "").lower()

def count_terms(text: str, terms: List[str]) -> int:
    """
    Count occurrences of each term (substring match) with basic word boundary where sensible.
    For short stems like 'analys' we allow substring.
    """
    t = safe_lower(text)
    total = 0
    for term in terms:
        term_l = term.lower()
        # If term looks like a stem (ends without word chars or is very short), do substring.
        if len(term_l) <= 6 or term_l.endswith(("i", "at", "ed", "ing")) or term_l in ["analys", "profil", "administer"]:
            total += t.count(term_l)
        else:
            # word-ish boundary (best effort)
            pattern = r"\b" + re.escape(term_l) + r"\b"
            total += len(re.findall(pattern, t))
    return total

def split_sentences(text: str) -> List[str]:
    """
    Lightweight sentence splitter.
    """
    text = (text or "").strip()
    if not text:
        return []
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)
    # Split on ., ?, ! with a space after; keep it simple
    parts = re.split(r"(?<=[\.\!\?])\s+", text)
    return [p.strip() for p in parts if p.strip()]

def top_evidence_sentences(modules: List[Dict[str, Any]], keyword_bank: List[str], k: int = 3) -> List[Dict[str, Any]]:
    """
    Return top-k evidence sentences with highest keyword hits.
    Output items include module_id and sentence.
    """
    scored: List[Tuple[int, int, str]] = []  # (hits, module_id, sentence)
    for m in modules:
        mid = m.get("module_id")
        for s in split_sentences(m.get("text", "")):
            hits = count_terms(s, keyword_bank)
            if hits > 0:
                scored.append((hits, int(mid) if mid is not None else -1, s))
    scored.sort(key=lambda x: (x[0], -len(x[2])), reverse=True)
    out = []
    for hits, mid, sent in scored[:k]:
        out.append({"module_id": mid, "hits": hits, "sentence": sent})
    return out

def extract_years(text: str) -> List[int]:
    years = re.findall(r"(?:19|20)\d{2}", text or "")
    return [int(y) for y in years]

def year_span_years(text: str) -> int:
    ys = extract_years(text)
    if not ys:
        return 0
    return max(0, max(ys) - min(ys))

def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))

def norm_cap(x: float, cap: float) -> float:
    """
    Normalize x by cap (linear), capped at 1.
    """
    if cap <= 0:
        return 0.0
    return clamp01(x / cap)

def weighted_sum(items: List[Tuple[float, float]]) -> float:
    """
    items: [(value, weight), ...]
    """
    s = 0.0
    w = 0.0
    for v, wt in items:
        s += v * wt
        w += wt
    return s / w if w > 0 else 0.0


# -----------------------------
# Core scoring
# -----------------------------

@dataclass
class CriterionResult:
    criterion: str
    subscores: Dict[str, float]
    overall_score_0_100: float
    features: Dict[str, Any]
    evidence: Dict[str, List[Dict[str, Any]]]


def score_relevant_research_experience(cv: Dict[str, Any]) -> CriterionResult:
    modules = cv.get("modules", []) or []

    # Concatenate texts
    full_text = "\n".join([m.get("text", "") for m in modules])
    module15_text = "\n".join([m.get("text", "") for m in modules if m.get("module_id") in (1, 5)])

    # Core counts
    num_studies_trials = count_terms(full_text, STUDY_TRIAL_TERMS)
    num_research_verbs = count_terms(full_text, RESEARCH_VERBS)
    num_training_terms = count_terms(full_text, TRAINING_TERMS)

    # Degree/credential boolean (simple)
    has_degree_mentions = any(t in safe_lower(full_text) for t in ["phd", "mres", "msc", "mphil"])
    # Fellowship/award-ish count (rough)
    fellowship_award_terms = ["fellowship", "award", "scholarship", "prize", "distinction", "lectureship"]
    num_fellowships_awards = count_terms(full_text, fellowship_award_terms)

    # Methods diversity
    methods_hits_by_cat: Dict[str, int] = {}
    for cat, terms in METHOD_CATEGORIES.items():
        methods_hits_by_cat[cat] = count_terms(full_text, terms)
    methods_diversity = sum(1 for v in methods_hits_by_cat.values() if v > 0)
    methods_total_hits = sum(methods_hits_by_cat.values())

    # Alignment coverage/strength
    align_hits_by_skill: Dict[str, int] = {}
    for sk, terms in ALIGNMENT_SKILLS.items():
        align_hits_by_skill[sk] = count_terms(full_text, terms)
    alignment_coverage = (sum(1 for v in align_hits_by_skill.values() if v > 0) / max(1, len(ALIGNMENT_SKILLS)))
    alignment_strength = sum(align_hits_by_skill.values())

    # Training span
    training_span = year_span_years(full_text)

    # Extra density signal in key modules (1 & 5)
    m15_trials = count_terms(module15_text, STUDY_TRIAL_TERMS)
    m15_methods = sum(count_terms(module15_text, terms) for terms in METHOD_CATEGORIES.values())
    m15_density = (m15_trials + m15_methods) / max(1, len(module15_text.split()))

    # -----------------------------
    # Subscores (0-1)
    # -----------------------------
    # Experience/methods: trials + verbs + diversity
    experience_score = weighted_sum([
        (norm_cap(num_studies_trials, 10), 0.40),
        (norm_cap(methods_diversity, 6), 0.30),
        (norm_cap(num_research_verbs, 20), 0.30),
    ])

    # Training: degree mention + awards/fellowships + time span + training term density proxy
    training_score = weighted_sum([
        (1.0 if has_degree_mentions else 0.0, 0.25),
        (norm_cap(num_fellowships_awards, 8), 0.35),
        (norm_cap(training_span, 10), 0.25),
        (norm_cap(num_training_terms, 25), 0.15),
    ])

    # Alignment: coverage + strength + signal density in modules 1&5
    alignment_score = weighted_sum([
        (alignment_coverage, 0.45),
        (norm_cap(alignment_strength, 25), 0.35),
        (norm_cap(m15_density, 0.015), 0.20),  # cap tuned to typical narrative CV density
    ])

    # Overall (0-100)
    overall01 = weighted_sum([
        (experience_score, 0.45),
        (training_score, 0.25),
        (alignment_score, 0.30),
    ])
    overall_0_100 = round(overall01 * 100.0, 2)

    # Evidence sentences
    evidence = {
        "experience_methods": top_evidence_sentences(modules, STUDY_TRIAL_TERMS + RESEARCH_VERBS, k=3),
        "training": top_evidence_sentences(modules, TRAINING_TERMS, k=3),
        "alignment": top_evidence_sentences(modules, sum(ALIGNMENT_SKILLS.values(), []), k=3),
    }

    features = {
        "num_studies_trials": num_studies_trials,
        "num_research_verbs": num_research_verbs,
        "methods_diversity": methods_diversity,
        "methods_total_hits": methods_total_hits,
        "methods_hits_by_category": methods_hits_by_cat,
        "has_degree_mentions": has_degree_mentions,
        "num_training_terms": num_training_terms,
        "num_fellowships_awards": num_fellowships_awards,
        "training_time_span_years": training_span,
        "alignment_coverage": round(alignment_coverage, 3),
        "alignment_strength": alignment_strength,
        "alignment_hits_by_skill": align_hits_by_skill,
        "module15_density": round(m15_density, 6),
    }

    subscores = {
        "experience_methods_0_1": round(experience_score, 4),
        "training_0_1": round(training_score, 4),
        "alignment_0_1": round(alignment_score, 4),
    }

    return CriterionResult(
        criterion="Relevant Research Experience and Training",
        subscores=subscores,
        overall_score_0_100=overall_0_100,
        features=features,
        evidence=evidence,
    )


def build_output_json(cv: Dict[str, Any], result: CriterionResult) -> Dict[str, Any]:
    return {
        "doc_type": cv.get("doc_type"),
        "modules_found": cv.get("modules_found", len(cv.get("modules", []) or [])),
        "criterion_scored": result.criterion,
        "scores": {
            **result.subscores,
            "overall_score_0_100": result.overall_score_0_100,
        },
        "features": result.features,
        # "evidence": result.evidence,
        # # Optional: keep original modules untouched for traceability
        # "modules": cv.get("modules", []),
    }


# -----------------------------
# CLI
# -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_json", required=True, help="Path to input narrative CV JSON")
    ap.add_argument("--out_json", required=True, help="Path to output score JSON")
    args = ap.parse_args()

    with open(args.in_json, "r", encoding="utf-8") as f:
        cv = json.load(f)

    result = score_relevant_research_experience(cv)
    out = build_output_json(cv, result)

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"Wrote: {args.out_json}")
    print(f"Overall score: {result.overall_score_0_100}/100")


if __name__ == "__main__":
    main()
