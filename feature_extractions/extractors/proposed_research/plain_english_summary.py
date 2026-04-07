from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from pydantic import BaseModel, Field

from feature_extractions.clients.ollama_client import OllamaClient, extract_json_object
from feature_extractions.verification.item_verification import (
    get_verification_flags,
    make_claim_verifier,
    make_disagreement_critic,
    run_item_verification,
)
from feature_extractions.utils.text_utils import (
    format_map,
    get_section,
    make_id_map,
    split_sentences,
)
from feature_extractions.utils.validate_utils import sanitize_evidence_ids


class CriteriaItemOut(BaseModel):
    name: str
    exists: str  # "positive" | "negative"
    quality_score_0to10: float = 0.0
    rubric_subscores_0to2: Dict[str, float] = Field(default_factory=dict)
    evidence_ids: List[str] = Field(default_factory=list)


def _load_item() -> Dict[str, Any]:
    criteria_path = Path(__file__).resolve().parents[2] / "criteria_points.json"
    data = json.loads(criteria_path.read_text(encoding="utf-8"))
    items = data.get("Proposed research", [])
    for item in items:
        if item.get("name") == "Quality of the Plain English Summary":
            return item
    return {}


def _build_prompt(item: Dict[str, Any], pes_map: Dict[str, str]) -> str:
    pes_max = len(pes_map)
    schema = {
        "name": "criteria item name (exactly as provided)",
        "exists": "positive|negative",
        "quality_score_0to10": "number 0..10",
        "rubric_subscores_0to2": {
            "relevance": "number 0..2",
            "specificity": "number 0..2",
            "evidence_strength": "number 0..2",
            "implementation_quality": "number 0..2",
            "resourcing_alignment": "number 0..2",
        },
        "evidence_ids": ["PES_###"],
    }
    return f"""
Return ONLY valid JSON.

Task:
Decide if the Plain English Summary meets the criteria item below.
- exists: "positive" if the criteria is met; otherwise "negative"
- quality_score_0to10: numeric score using the rubric below
- rubric_subscores_0to2: include all 5 sub-scores; total should approximately match quality_score_0to10
- evidence_ids: 0–6 IDs that best support the decision (empty if negative)

Rubric (each 0..2, total 0..10):
1) relevance
2) specificity
3) evidence_strength
4) implementation_quality
5) resourcing_alignment

Scoring rules:
- If exists is "negative": set quality_score_0to10=0 and all sub-scores=0.
- If evidence_ids is empty: quality_score_0to10 must be <=2.
- Keep scores conservative and evidence-grounded.

Rules:
- Use ONLY the provided IDs (do not invent).
- Prefer fewer, higher-quality evidence IDs.
- If unsure, set exists="negative", quality_score_0to10=0, and all sub-scores=0.

CRITERIA ITEM:
{json.dumps({"name": item.get("name"), "definition": item.get("definition"), "signals": item.get("signals")}, indent=2)}

VALID ID RANGES (do not invent):
- PES_001..PES_{pes_max:03d}

JSON SCHEMA:
{json.dumps(schema, indent=2)}

PES SENTENCES:
{format_map(pes_map, max_items=80)}
""".strip()


def extract(doc: Dict[str, Any], client: OllamaClient) -> Dict[str, Any]:
    item = _load_item()
    pes = get_section(doc, ["APPLICATION DETAILS", "Plain English Summary"], "")
    verification_flags = get_verification_flags(client)
    claim_verifier = make_claim_verifier(client)
    disagreement_critic = make_disagreement_critic(client)

    pes_map = make_id_map("PES", split_sentences(pes), max_items=80)

    prompt = _build_prompt(item, pes_map)
    raw = client.generate(prompt, num_predict=700)
    data = json.loads(extract_json_object(raw))
    out = CriteriaItemOut.model_validate(data)

    valid_ids = set(pes_map)
    cleaned_ids, _bad = sanitize_evidence_ids({"x": out.evidence_ids}, valid_ids)
    ev_ids = cleaned_ids.get("x", [])

    evidence = []
    for sid in ev_ids:
        quote = pes_map.get(sid, "")
        if quote:
            evidence.append({"section": "PES", "id": sid, "quote": quote})

    exists = out.exists if out.exists in {"positive", "negative"} else "negative"
    def _clamp(v: Any, lo: float, hi: float) -> float:
        try:
            x = float(v)
        except Exception:
            return lo
        if x < lo:
            return lo
        if x > hi:
            return hi
        return x

    def _normalize_subscores(raw_subscores: Dict[str, Any], exists_flag: str) -> Dict[str, float]:
        keys = [
            "relevance",
            "specificity",
            "evidence_strength",
            "implementation_quality",
            "resourcing_alignment",
        ]
        out_subscores: Dict[str, float] = {}
        for k in keys:
            out_subscores[k] = _clamp(raw_subscores.get(k, 0.0), 0.0, 2.0)
        if exists_flag != "positive":
            return {k: 0.0 for k in keys}
        return out_subscores

    sub = _normalize_subscores(out.rubric_subscores_0to2, exists)
    score = _clamp(out.quality_score_0to10, 0.0, 10.0)
    if exists != "positive":
        score = 0.0
    if not ev_ids and score > 2.0:
        score = 2.0
    verified_score = score
    verification = {}
    if verification_flags.enabled:
        verified_score, verification = run_item_verification(
            item_name=str(item.get("name") or out.name or "Quality of the Plain English Summary"),
            exists=exists,
            raw_score_0to10=score,
            subscores_0to2=sub,
            evidence_ids=ev_ids,
            evidence=evidence,
            flags=verification_flags,
            verifier=claim_verifier,
            disagreement_critic=disagreement_critic,
        )
    quality = "good" if (exists == "positive" and verified_score >= 7.0) else ("bad" if exists == "positive" else "unknown")

    overall = {
        "exists_points": 1 if exists == "positive" else 0,
        "quality_points": 1 if (exists == "positive" and quality == "good") else 0,
        "quality_score_sum_0to10": round(verified_score, 2),
        "quality_score_avg_0to10": round(verified_score, 2) if exists == "positive" else 0.0,
        "total_items": 1,
        "positive_items": 1 if exists == "positive" else 0,
        "good_items": 1 if (exists == "positive" and quality == "good") else 0,
        "verification_enabled": bool(verification_flags.enabled),
    }

    criteria_item = {
        "name": item.get("name"),
        "exists": exists,
        "quality": quality,
        "quality_score_0to10": round(verified_score, 2),
        "rubric_subscores_0to2": sub,
        "evidence_ids": ev_ids,
        "evidence": evidence,
    }
    if verification_flags.enabled:
        criteria_item["raw_quality_score_0to10"] = round(score, 2)
        criteria_item["quality_score_source"] = "verified"
        criteria_item["verification"] = verification

    return {
        "proposed_research": {
            "criteria": [criteria_item],
            "overall": overall,
        }
    }
