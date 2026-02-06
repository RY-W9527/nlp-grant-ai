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


class CriteriaItemOut(BaseModel):
    name: str
    exists: str  # "positive" | "negative"
    quality: str  # "good" | "bad" | "unknown"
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
        "quality": "good|bad|unknown",
        "evidence_ids": ["PES_###"],
    }
    return f"""
Return ONLY valid JSON.

Task:
Decide if the Plain English Summary meets the criteria item below.
- exists: "positive" if the criteria is met; otherwise "negative"
- quality: if exists is positive, rate "good" or "bad"; if exists is negative, set "unknown"
- evidence_ids: 0–6 IDs that best support the decision (empty if negative)

Rules:
- Use ONLY the provided IDs (do not invent).
- Prefer fewer, higher-quality evidence IDs.
- If unsure, set exists="negative" and quality="unknown".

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
    quality = out.quality if out.quality in {"good", "bad", "unknown"} else "unknown"
    if exists != "positive":
        quality = "unknown"

    overall = {
        "exists_score": 1.0 if exists == "positive" else 0.0,
        "quality_score": 1.0 if (exists == "positive" and quality == "good") else 0.0,
    }

    return {
        "proposed_research": {
            "criteria": [
                {
                    "name": item.get("name"),
                    "exists": exists,
                    "quality": quality,
                    "evidence_ids": ev_ids,
                    "evidence": evidence,
                }
            ],
            "overall": overall,
        }
    }
