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
    items = data.get("Application Form", [])
    for item in items:
        if item.get("name") == "Use of Formatting, Headings, and Subheadings":
            return item
    return {}


def _flatten_sections(doc: Dict[str, Any]) -> List[str]:
    """
    Build labeled sentence units like:
      "SECTION: APPLICATION DETAILS > Plain English Summary | SENTENCE: ..."
    This gives the LLM evidence to judge formatting and structure.
    """
    units: List[str] = []

    def walk(prefix: List[str], node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(prefix + [k], v)
        elif isinstance(node, str):
            header = " > ".join(prefix)
            for s in split_sentences(node):
                units.append(f"SECTION: {header} | SENTENCE: {s}")

    walk([], doc)
    return units


def _build_prompt(item: Dict[str, Any], sec_map: Dict[str, str]) -> str:
    sec_max = len(sec_map)
    schema = {
        "items": [
            {
                "name": "criteria item name",
                "exists": "positive|negative",
                "quality_score_0to10": "number 0..10",
                "rubric_subscores_0to2": {
                    "relevance": "number 0..2",
                    "specificity": "number 0..2",
                    "evidence_strength": "number 0..2",
                    "implementation_quality": "number 0..2",
                    "resourcing_alignment": "number 0..2",
                },
                "evidence_ids": ["SEC_###"],
            }
        ]
    }
    return f"""
Return ONLY valid JSON. Do not include any extra keys or text.

Task:
Decide if the application uses formatting/headings/subheadings effectively and return a list of results.
- If you find any evidence at all, return at least 1 item.
- If you find no evidence, return an empty list.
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

CRITERIA ITEM (use this name if possible):
{json.dumps({"name": item.get("name"), "definition": item.get("definition"), "signals": item.get("signals")}, indent=2)}

VALID ID RANGES (do not invent):
- SEC_001..SEC_{sec_max:03d}

JSON SCHEMA:
{json.dumps(schema, indent=2)}

SECTION SENTENCES (truncated):
{format_map(sec_map, max_items=120)}
""".strip()


def extract(doc: Dict[str, Any], client: OllamaClient) -> Dict[str, Any]:
    item = _load_item()
    units = _flatten_sections(doc)
    sec_map = make_id_map("SEC", units, max_items=120)
    verification_flags = get_verification_flags(client)
    claim_verifier = make_claim_verifier(client)
    disagreement_critic = make_disagreement_critic(client)

    prompt = _build_prompt(item, sec_map)
    try:
        raw = client.generate(prompt, num_predict=700)
        data = json.loads(extract_json_object(raw))
        items_raw_list = []
        if isinstance(data, dict):
            items_field = data.get("items")
        else:
            items_field = data
        if isinstance(items_field, list):
            items_raw_list = [it for it in items_field if isinstance(it, dict)]
        elif isinstance(items_field, dict):
            items_raw_list = [
                {"name": k, **v} for k, v in items_field.items() if isinstance(v, dict)
            ]
    except Exception:
        items_raw_list = []

    valid_ids = set(sec_map)
    items_out = []
    positive = 0
    good = 0
    quality_score_sum = 0.0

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

    def _normalize_subscores(raw_subscores: Dict[str, Any], exists: str) -> Dict[str, float]:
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
        if exists != "positive":
            return {k: 0.0 for k in keys}
        return out_subscores

    for raw_item in items_raw_list:
        try:
            it = CriteriaItemOut.model_validate(raw_item)
        except Exception:
            continue

        cleaned_ids, _bad = sanitize_evidence_ids({"x": it.evidence_ids[:6]}, valid_ids)
        ev_ids = cleaned_ids.get("x", [])

        evidence = []
        for sid in ev_ids:
            quote = sec_map.get(sid, "")
            if quote:
                evidence.append({"section": "DOCUMENT", "id": sid, "quote": quote})

        exists = it.exists if it.exists in {"positive", "negative"} else "negative"
        sub = _normalize_subscores(it.rubric_subscores_0to2, exists)
        score = _clamp(it.quality_score_0to10, 0.0, 10.0)
        if exists != "positive":
            score = 0.0
        if not ev_ids and score > 2.0:
            score = 2.0

        verified_score = score
        verification = {}
        if verification_flags.enabled:
            verified_score, verification = run_item_verification(
                item_name=it.name,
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
        if exists == "positive":
            positive += 1
            quality_score_sum += verified_score
            if quality == "good":
                good += 1

        out_item = {
            "name": it.name,
            "exists": exists,
            "quality": quality,
            "quality_score_0to10": round(verified_score, 2),
            "rubric_subscores_0to2": sub,
            "evidence_ids": ev_ids,
            "evidence": evidence,
        }
        if verification_flags.enabled:
            out_item["raw_quality_score_0to10"] = round(score, 2)
            out_item["quality_score_source"] = "verified"
            out_item["verification"] = verification

        items_out.append(out_item)

    overall = {
        "exists_points": positive,
        "quality_points": good,
        "quality_score_sum_0to10": round(quality_score_sum, 2),
        "quality_score_avg_0to10": round((quality_score_sum / positive), 2) if positive else 0.0,
        "total_items": len(items_out),
        "positive_items": positive,
        "good_items": good,
        "verification_enabled": bool(verification_flags.enabled),
    }

    return {
        "application_form": {
            "criteria": items_out,
            "overall": overall,
        }
    }
