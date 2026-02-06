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


class CriteriaItemOut(BaseModel):
    name: str
    exists: str  # "positive" | "negative"
    quality: str  # "good" | "bad" | "unknown"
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
                "quality": "good|bad|unknown",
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
- quality: if exists is positive, rate "good" or "bad"; if exists is negative, set "unknown"
- evidence_ids: 0–6 IDs that best support the decision (empty if negative)

Rules:
- Use ONLY the provided IDs (do not invent).
- Prefer fewer, higher-quality evidence IDs.
- If unsure, set exists="negative" and quality="unknown".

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
        quality = it.quality if it.quality in {"good", "bad", "unknown"} else "unknown"
        if exists == "positive":
            positive += 1
            if quality == "good":
                good += 1
        else:
            quality = "unknown"

        items_out.append(
            {
                "name": it.name,
                "exists": exists,
                "quality": quality,
                "evidence_ids": ev_ids,
                "evidence": evidence,
            }
        )

    overall = {
        "exists_points": positive,
        "quality_points": good,
        "total_items": len(items_out),
        "positive_items": positive,
        "good_items": good,
    }

    return {
        "application_form": {
            "criteria": items_out,
            "overall": overall,
        }
    }
