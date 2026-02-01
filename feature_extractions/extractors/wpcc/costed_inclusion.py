from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

from pydantic import BaseModel, Field, confloat

from feature_extractions.clients.ollama_client import OllamaClient, extract_json_object
from feature_extractions.utils.text_utils import (
    filter_units,
    filter_with_context,
    format_map,
    get_section,
    make_id_map,
    split_sentences,
)
from feature_extractions.utils.validate_utils import sanitize_evidence_ids


class CostedInclusionOutIDs(BaseModel):
    signal_flags: Dict[str, bool]
    evidence_ids: Dict[str, List[str]] = Field(default_factory=dict)
    extracted_cost_items: List[str] = Field(default_factory=list)
    confidence_0to1: confloat(ge=0.0, le=1.0)


INCLUSION_KEYWORDS = [
    "ppi", "patient", "public", "lived experience", "co-design", "codesign", "co design",
    "community", "advisory", "inclusion", "equity", "underserved", "marginalised", "marginalized",
    "seldom heard", "translation", "interpreter", "interpreting", "accessible", "accessibility",
    "travel", "subsistence", "voucher", "payment", "incentive", "participant", "childcare",
    "carer", "support", "outreach", "recruitment", "engagement", "training", "workshop",
    "co-production", "coproduction",
]


def _truncate_evidence_ids(evidence_ids: Dict[str, List[str]], max_per_signal: int = 8) -> Dict[str, List[str]]:
    return {k: (v or [])[:max_per_signal] for k, v in (evidence_ids or {}).items()}


def _build_budget_map(doc: Dict[str, Any]) -> Dict[str, str]:
    budget_text = (doc.get("SUMMARY BUDGET") or "").strip()
    units = split_sentences(budget_text)

    rel = filter_units(units, INCLUSION_KEYWORDS, max_items=80)
    if len(rel) < 5:
        rel = filter_with_context(units, INCLUSION_KEYWORDS, window=2, max_items=120)

    # If still empty, fall back to first N sentences so IDs exist
    if not rel:
        rel = units[:40]

    return make_id_map("BUD", rel, max_items=120)


def _build_prompt(bud_map: Dict[str, str], wpcc_map: Dict[str, str], pes_map: Dict[str, str]) -> str:
    bud_max = len(bud_map)
    wpcc_max = len(wpcc_map)
    pes_max = len(pes_map)

    schema = {
        "signal_flags": {
            "explicit_budget_lines_for_inclusion": "boolean",
            "staff_time_materials_or_training_for_inclusion": "boolean",
            "alignment_inclusion_plan_and_resources": "boolean",
        },
        "evidence_ids": {
            "explicit_budget_lines_for_inclusion": ["BUD_### or WPCC_### or PES_###"],
            "staff_time_materials_or_training_for_inclusion": ["BUD_### or WPCC_### or PES_###"],
            "alignment_inclusion_plan_and_resources": ["BUD_### or WPCC_### or PES_###"],
        },
        "extracted_cost_items": ["string"],
        "confidence_0to1": "number 0..1",
    }

    return f"""
Return ONLY valid JSON.

Rubric item: Costed and Resourced Plan for Research Inclusion.

Signals:
1) Explicit budget items for inclusion (PPI, outreach, recruitment support, translation, accessibility).
2) Staff time / materials / training dedicated to inclusion.
3) Alignment between inclusion plan and allocated resources.

Rules:
- DO NOT write quotes. Only select evidence IDs.
- If unsure, use fewer IDs (empty list allowed).
- For each signal: choose 0–6 IDs (prefer fewer, higher-quality IDs).
- extracted_cost_items: up to 10 short items (no amounts needed).

VALID ID RANGES (do not invent IDs):
- BUD_001..BUD_{bud_max:03d}
- WPCC_001..WPCC_{wpcc_max:03d}
- PES_001..PES_{pes_max:03d}

JSON SCHEMA:
{json.dumps(schema, indent=2)}

BUDGET UNITS:
{format_map(bud_map, max_items=120)}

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
    bud_map = _build_budget_map(doc)

    prompt = _build_prompt(bud_map, wpcc_map, pes_map)
    raw = client.generate(prompt, num_predict=900)
    data = json.loads(extract_json_object(raw))
    out_ids = CostedInclusionOutIDs.model_validate(data)

    truncated = _truncate_evidence_ids(out_ids.evidence_ids, max_per_signal=8)

    valid_ids = set(bud_map) | set(wpcc_map) | set(pes_map)
    cleaned_ids, _bad = sanitize_evidence_ids(truncated, valid_ids)

    def id_to_quote(sid: str) -> Tuple[str, str]:
        if sid.startswith("BUD_"):
            return ("BUDGET", bud_map.get(sid, ""))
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
            "costed_inclusion_plan": {
                "signal_flags": out_ids.signal_flags,
                "extracted_cost_items": out_ids.extracted_cost_items,
                "confidence_0to1": out_ids.confidence_0to1,
                "evidence_ids": cleaned_ids,
                "evidence": evidence,
                "bud_max": len(bud_map),
            }
        }
    }
