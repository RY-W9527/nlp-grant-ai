from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from pydantic import BaseModel, Field

from feature_extractions.clients.ollama_client import OllamaClient, extract_json_object
from feature_extractions.utils.text_utils import (
    format_map,
    get_section,
    make_id_map,
    split_sentences,
)
from feature_extractions.utils.validate_utils import sanitize_evidence_ids


class WPCCItemOut(BaseModel):
    name: str
    exists: str  # "positive" | "negative"
    quality_score_0to10: float = 0.0
    rubric_subscores_0to2: Dict[str, float] = Field(default_factory=dict)
    evidence_ids: List[str] = Field(default_factory=list)


def _load_wpcc_criteria() -> List[Dict[str, Any]]:
    criteria_path = Path(__file__).resolve().parents[2] / "criteria_points.json"
    data = json.loads(criteria_path.read_text(encoding="utf-8"))
    return data.get("Working with people and communities", [])


def _build_prompt(
    criteria: List[Dict[str, Any]],
    wpcc_map: Dict[str, str],
    pes_map: Dict[str, str],
    bud_map: Dict[str, str],
) -> str:
    wpcc_max = len(wpcc_map)
    pes_max = len(pes_map)
    bud_max = len(bud_map)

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
                "evidence_ids": ["WPCC_### or PES_### or BUD_###"],
            }
        ]
    }

    return f"""
Return ONLY valid JSON.

Task:
From the criteria list below, return ONLY the items you find evidence for.
- If you find any evidence at all, return at least 3 items.
- If you find no evidence, return an empty list.
- exists: "positive" if the input shows this item; otherwise "negative"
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

CRITERIA ITEMS (use these names if possible):
{json.dumps([{"name": c.get("name"), "definition": c.get("definition"), "signals": c.get("signals")} for c in criteria], indent=2)}

VALID ID RANGES (do not invent):
- WPCC_001..WPCC_{wpcc_max:03d}
- PES_001..PES_{pes_max:03d}
- BUD_001..BUD_{bud_max:03d}

JSON SCHEMA:
{json.dumps(schema, indent=2)}

WPCC SENTENCES:
{format_map(wpcc_map, max_items=80)}

PES SENTENCES:
{format_map(pes_map, max_items=60)}

BUDGET SENTENCES:
{format_map(bud_map, max_items=80)}
""".strip()


def extract(doc: Dict[str, Any], client: OllamaClient) -> Dict[str, Any]:
    criteria = _load_wpcc_criteria()

    wpcc = get_section(doc, ["APPLICATION DETAILS", "Working with People and Communities Summary"], "")
    pes = get_section(doc, ["APPLICATION DETAILS", "Plain English Summary"], "")
    bud = (doc.get("SUMMARY BUDGET") or "").strip()

    wpcc_map = make_id_map("WPCC", split_sentences(wpcc), max_items=80)
    pes_map = make_id_map("PES", split_sentences(pes), max_items=60)
    bud_map = make_id_map("BUD", split_sentences(bud), max_items=80)

    prompt = _build_prompt(criteria, wpcc_map, pes_map, bud_map)
    try:
        raw = client.generate(prompt, num_predict=900)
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

    valid_ids = set(wpcc_map) | set(pes_map) | set(bud_map)

    def id_to_quote(sid: str) -> Tuple[str, str]:
        if sid.startswith("WPCC_"):
            return ("WPCC", wpcc_map.get(sid, ""))
        if sid.startswith("PES_"):
            return ("PES", pes_map.get(sid, ""))
        if sid.startswith("BUD_"):
            return ("BUDGET", bud_map.get(sid, ""))
        return ("UNKNOWN", "")

    items_out = []
    total = len(items_raw_list)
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
            item = WPCCItemOut.model_validate(raw_item)
        except Exception:
            continue

        cleaned_ids, _bad = sanitize_evidence_ids({"x": item.evidence_ids[:6]}, valid_ids)
        ev_ids = cleaned_ids.get("x", [])

        evidence = []
        for sid in ev_ids:
            sec, quote = id_to_quote(sid)
            if quote:
                evidence.append({"section": sec, "id": sid, "quote": quote})

        exists = item.exists if item.exists in {"positive", "negative"} else "negative"
        sub = _normalize_subscores(item.rubric_subscores_0to2, exists)
        score = _clamp(item.quality_score_0to10, 0.0, 10.0)
        if exists != "positive":
            score = 0.0
        if not ev_ids and score > 2.0:
            score = 2.0
        quality = "good" if (exists == "positive" and score >= 7.0) else ("bad" if exists == "positive" else "unknown")

        if exists == "positive":
            positive += 1
            quality_score_sum += score
            if quality == "good":
                good += 1

        items_out.append(
            {
                "name": item.name,
                "exists": exists,
                "quality": quality,
                "quality_score_0to10": round(score, 2),
                "rubric_subscores_0to2": sub,
                "evidence_ids": ev_ids,
                "evidence": evidence,
            }
        )

    overall = {
        "exists_points": positive,
        "quality_points": good,
        "quality_score_sum_0to10": round(quality_score_sum, 2),
        "quality_score_avg_0to10": round((quality_score_sum / positive), 2) if positive else 0.0,
        "total_items": total,
        "positive_items": positive,
        "good_items": good,
    }

    return {
        "wpcc": {
            "criteria": items_out,
            "overall": overall,
        }
    }
