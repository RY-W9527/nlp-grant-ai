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
    quality: str  # "good" | "bad" | "unknown"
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
                "quality": "good|bad|unknown",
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
- quality: if exists is positive, rate "good" or "bad"; if exists is negative, set "unknown"
- evidence_ids: 0–6 IDs that best support the decision (empty if negative)

Rules:
- Use ONLY the provided IDs (do not invent).
- Prefer fewer, higher-quality evidence IDs.
- If unsure, set exists="negative" and quality="unknown".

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
        quality = item.quality if item.quality in {"good", "bad", "unknown"} else "unknown"
        if exists == "positive":
            positive += 1
            if quality == "good":
                good += 1
        else:
            quality = "unknown"

        items_out.append(
            {
                "name": item.name,
                "exists": exists,
                "quality": quality,
                "evidence_ids": ev_ids,
                "evidence": evidence,
            }
        )

    overall = {
        "exists_points": positive,
        "quality_points": good,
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
