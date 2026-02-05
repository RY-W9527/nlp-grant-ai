from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from pydantic import BaseModel, Field

from feature_extractions.clients.ollama_client import OllamaClient, extract_json_object
from feature_extractions.utils.text_utils import (
    format_map,
    make_id_map,
    split_sentences,
)
from feature_extractions.utils.validate_utils import sanitize_evidence_ids


class GeneralItemOut(BaseModel):
    name: str
    exists: str  # "positive" | "negative"
    quality: str  # "good" | "bad" | "unknown"
    evidence_ids: List[str] = Field(default_factory=list)


def _load_general_items() -> List[Dict[str, Any]]:
    criteria_path = Path(__file__).resolve().parents[2] / "criteria_points.json"
    data = json.loads(criteria_path.read_text(encoding="utf-8"))
    general = data.get("General", {})

    items: List[Dict[str, Any]] = []

    common = general.get("common_characteristics_of_good_applications") or []
    if common:
        items.append(
            {
                "name": "Common characteristics of good applications",
                "definition": "Good applications have common characteristics.",
                "signals": common,
            }
        )

    why = general.get("tell_us_why_you_need_this_award") or []
    if why:
        items.append(
            {
                "name": "Tell us why you need this award",
                "definition": "Explain why this award is the right next step in your career.",
                "signals": why,
            }
        )

    applicant = general.get("Applicant") or []
    for item in applicant:
        if isinstance(item, dict) and item.get("name"):
            items.append(item)

    return items


def _flatten_sections(doc: Dict[str, Any]) -> List[str]:
    """
    Build labeled sentence units from key top-level sections.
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

    # Focus on common sections if present; fallback to whole doc.
    for key in [
        "SUMMARY INFORMATION",
        "LEAD APPLICANT & RESEARCH TEAM",
        "APPLICATION DETAILS",
    ]:
        if key in doc:
            walk([key], doc.get(key))

    if not units:
        walk([], doc)

    return units


def _build_prompt(items: List[Dict[str, Any]], sec_map: Dict[str, str]) -> str:
    sec_max = len(sec_map)
    schema = {
        "items": [
            {
                "name": "criteria item name",
                "exists": "positive|negative",
                "quality": "good|bad|unknown",
                "evidence_ids": ["SEC_###"],
            }
        ]
    }

    return f"""
Return ONLY valid JSON. Do not include any extra keys or text.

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
{json.dumps([{"name": c.get("name"), "definition": c.get("definition"), "signals": c.get("signals")} for c in items], indent=2)}

VALID ID RANGES (do not invent):
- SEC_001..SEC_{sec_max:03d}

JSON SCHEMA:
{json.dumps(schema, indent=2)}

SECTION SENTENCES (truncated):
{format_map(sec_map, max_items=120)}
""".strip()


def extract(doc: Dict[str, Any], client: OllamaClient) -> Dict[str, Any]:
    items = _load_general_items()
    units = _flatten_sections(doc)
    sec_map = make_id_map("SEC", units, max_items=120)

    prompt = _build_prompt(items, sec_map)
    try:
        raw = client.generate(prompt, num_predict=800)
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
    total = len(items_raw_list)
    positive = 0
    good = 0

    for raw_item in items_raw_list:
        try:
            item = GeneralItemOut.model_validate(raw_item)
        except Exception:
            continue

        cleaned_ids, _bad = sanitize_evidence_ids({"x": item.evidence_ids[:6]}, valid_ids)
        ev_ids = cleaned_ids.get("x", [])

        evidence = []
        for sid in ev_ids:
            quote = sec_map.get(sid, "")
            if quote:
                evidence.append({"section": "DOCUMENT", "id": sid, "quote": quote})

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
        "general": {
            "criteria": items_out,
            "overall": overall,
        }
    }
