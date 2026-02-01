from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

from pydantic import BaseModel, Field, confloat

from feature_extractions.clients.ollama_client import OllamaClient, extract_json_object
from feature_extractions.utils.text_utils import (
    format_map,
    get_section,
    make_id_map,
    split_sentences,
)
from feature_extractions.utils.validate_utils import sanitize_evidence_ids


class UnderservedOutIDs(BaseModel):
    signal_flags: Dict[str, bool]
    evidence_ids: Dict[str, List[str]] = Field(default_factory=dict)
    groups_mentioned: List[str] = Field(default_factory=list)
    confidence_0to1: confloat(ge=0.0, le=1.0)


def _truncate_evidence_ids(evidence_ids: Dict[str, List[str]], max_per_signal: int = 8) -> Dict[str, List[str]]:
    return {k: (v or [])[:max_per_signal] for k, v in (evidence_ids or {}).items()}


def _build_prompt(wpcc_map: Dict[str, str], pes_map: Dict[str, str]) -> str:
    wpcc_max = len(wpcc_map)
    pes_max = len(pes_map)

    schema = {
        "signal_flags": {
            "mentions_specific_demographic_groups": "boolean",
            "targeted_recruitment_strategies": "boolean",
            "barriers_and_mitigation_strategies": "boolean",
        },
        "evidence_ids": {
            "mentions_specific_demographic_groups": ["WPCC_### or PES_###"],
            "targeted_recruitment_strategies": ["WPCC_### or PES_###"],
            "barriers_and_mitigation_strategies": ["WPCC_### or PES_###"],
        },
        "groups_mentioned": ["string"],
        "confidence_0to1": "number 0..1",
    }

    return f"""
Return ONLY valid JSON.

Rubric item: Representation of Seldom Heard / Underserved Groups.

Signals:
1) Mentions of specific groups / inequality axes (e.g., ethnicity, disability, age, gender, location, deprivation).
2) Targeted recruitment strategies.
3) Barriers to participation and mitigation strategies.

Rules:
- DO NOT write quotes. Only select evidence IDs.
- VALID ID RANGES (do not invent IDs):
  - WPCC_001..WPCC_{wpcc_max:03d}
  - PES_001..PES_{pes_max:03d}
- For each signal: 0–8 evidence IDs.
- If absent: flag=false and empty list.

JSON SCHEMA:
{json.dumps(schema, indent=2)}

WPCC SENTENCES:
{format_map(wpcc_map, max_items=80)}

PES SENTENCES:
{format_map(pes_map, max_items=60)}
""".strip()


def extract(doc: Dict[str, Any], client: OllamaClient) -> Dict[str, Any]:
    wpcc = get_section(doc, ["APPLICATION DETAILS", "Working with People and Communities Summary"], "")
    pes = get_section(doc, ["APPLICATION DETAILS", "Plain English Summary"], "")

    wpcc_map = make_id_map("WPCC", split_sentences(wpcc), max_items=80)
    pes_map = make_id_map("PES", split_sentences(pes), max_items=60)

    prompt = _build_prompt(wpcc_map, pes_map)
    raw = client.generate(prompt, num_predict=800)
    data = json.loads(extract_json_object(raw))
    out_ids = UnderservedOutIDs.model_validate(data)

    truncated = _truncate_evidence_ids(out_ids.evidence_ids, max_per_signal=8)

    valid_ids = set(wpcc_map) | set(pes_map)
    cleaned_ids, _bad = sanitize_evidence_ids(truncated, valid_ids)

    def id_to_quote(sid: str) -> Tuple[str, str]:
        if sid.startswith("WPCC_"):
            return ("WPCC", wpcc_map.get(sid, ""))
        if sid.startswith("PES_"):
            return ("PES", pes_map.get(sid, ""))
        return ("UNKNOWN", "")

    evidence = []
    for sig, ids in cleaned_ids.items():
        for sid in ids:
            sec, quote = id_to_quote(sid)
            if quote:
                evidence.append({"signal": sig, "id": sid, "section": sec, "quote": quote})

    # Group under wpcc for clean schema, and omit bad_ids in output
    return {
        "wpcc": {
            "underserved_groups": {
                "signal_flags": out_ids.signal_flags,
                "groups_mentioned": out_ids.groups_mentioned,
                "confidence_0to1": out_ids.confidence_0to1,
                "evidence_ids": cleaned_ids,
                "evidence": evidence,
            }
        }
    }

