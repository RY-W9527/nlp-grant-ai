from __future__ import annotations

import json
from typing import Any, Dict, List

from pydantic import BaseModel, Field, conint, confloat

from feature_extractions.clients.ollama_client import OllamaClient, extract_json_object
from feature_extractions.utils.text_utils import get_section


class LivedExperienceOut(BaseModel):
    signal_flags: Dict[str, bool]
    signal_counts: Dict[str, conint(ge=0)]
    evidence_spans: List[Dict[str, str]] = Field(default_factory=list)  # {section, quote}
    confidence_0to1: confloat(ge=0.0, le=1.0)


def _build_prompt(wpcc: str, pes: str) -> str:
    schema = {
        "signal_flags": {
            "consultation_or_codesign": "boolean",
            "design_changed_due_to_lived_experience": "boolean",
            "advisory_group_or_ppi_group": "boolean",
        },
        "signal_counts": {
            "consultation_or_codesign": "int >= 0",
            "design_changed_due_to_lived_experience": "int >= 0",
            "advisory_group_or_ppi_group": "int >= 0",
        },
        "evidence_spans": [{"section": "WPCC|PES", "quote": "short exact quote"}],
        "confidence_0to1": "number 0..1",
    }

    return f"""
Return ONLY valid JSON (no markdown, no extra text).

Rubric item: Integration of lived experience in research design.

Signals:
1) consultation or co-design activities
2) explicit examples of changes made because of lived experience
3) patient/community advisory group or PPI group references

Rules:
- Use EXACT substrings from the inputs (no ellipses).
- evidence_spans: 0–8 items total.
- Each quote under 30 words.
- section must be "WPCC" or "PES".
- If a signal is absent: set flag=false, count=0, and provide no evidence for it.

JSON SCHEMA:
{json.dumps(schema, indent=2)}

WPCC:
{wpcc}

PES:
{pes}
""".strip()


def extract(doc: Dict[str, Any], client: OllamaClient) -> Dict[str, Any]:
    wpcc = get_section(doc, ["APPLICATION DETAILS", "Working with People and Communities Summary"], "")
    pes = get_section(doc, ["APPLICATION DETAILS", "Plain English Summary"], "")

    prompt = _build_prompt(wpcc, pes)
    raw = client.generate(prompt, num_predict=650)
    data = json.loads(extract_json_object(raw))

    out = LivedExperienceOut.model_validate(data).model_dump()

    # Group under wpcc for clean schema
    return {"wpcc": {"integration_lived_experience": out}}

