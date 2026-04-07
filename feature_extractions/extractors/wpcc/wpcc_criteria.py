from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

from pydantic import BaseModel, Field

from feature_extractions.clients.ollama_client import OllamaClient, extract_json_object
from feature_extractions.utils.text_utils import (
    format_map,
    get_section,
    make_id_map,
    split_sentences,
)
from feature_extractions.utils.validate_utils import sanitize_evidence_ids
from feature_extractions.verification.ablation import run_evidence_ablation
from feature_extractions.verification.flags import VerificationFlags
from feature_extractions.verification.ladder import build_threshold_ladder
from feature_extractions.verification.policy import (
    resolve_disagreement,
    should_trigger_disagreement_gate,
)
from feature_extractions.verification.types import (
    AtomicClaim,
    ClaimVerificationResult,
    ThresholdLadderResult,
)
from feature_extractions.verification.verifier import (
    ClaimVerifier,
    DisagreementCritic,
    LLMClaimVerifier,
    LLMDisagreementCritic,
    NoopClaimVerifier,
    NoopDisagreementCritic,
    verify_claims,
)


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


def _get_verification_flags(client: Any) -> VerificationFlags:
    flags = getattr(client, "verification_flags", None)
    if isinstance(flags, VerificationFlags):
        return flags
    return VerificationFlags()


def _make_claim_verifier(client: Any) -> ClaimVerifier:
    gen = getattr(client, "generate", None)
    if callable(gen):
        try:
            return LLMClaimVerifier(
                lambda prompt: gen(prompt, num_predict=450),
                max_evidence_ids=6,
            )
        except Exception:
            pass
    return NoopClaimVerifier()


def _make_disagreement_critic(client: Any) -> DisagreementCritic:
    critic_client = getattr(client, "disagreement_client", None)
    gen = getattr(critic_client, "generate", None) if critic_client is not None else None
    if not callable(gen):
        gen = getattr(client, "generate", None)
    if callable(gen):
        try:
            return LLMDisagreementCritic(
                lambda prompt: gen(prompt, num_predict=380),
                max_claims=4,
                max_evidence=8,
            )
        except Exception:
            pass
    return NoopDisagreementCritic()


def _quality_band(score_0to10: float) -> str:
    if score_0to10 >= 8.0:
        return "high"
    if score_0to10 >= 6.0:
        return "moderate"
    if score_0to10 > 0.0:
        return "low"
    return "none"


def _build_atomic_claims(
    *,
    item_name: str,
    exists: str,
    raw_score_0to10: float,
    subscores_0to2: Dict[str, float],
    evidence_ids: List[str],
    max_claims: int,
) -> List[AtomicClaim]:
    claims: List[AtomicClaim] = []
    max_claims = max(1, int(max_claims))

    if exists == "positive":
        claims.append(
            AtomicClaim(
                claim_id="c1",
                text=f"The application provides evidence for '{item_name}'.",
                evidence_ids=list(evidence_ids),
            )
        )
    else:
        claims.append(
            AtomicClaim(
                claim_id="c1",
                text=f"The application does not provide sufficient evidence for '{item_name}'.",
                evidence_ids=list(evidence_ids),
            )
        )

    if len(claims) < max_claims and exists == "positive":
        band = _quality_band(raw_score_0to10)
        claims.append(
            AtomicClaim(
                claim_id="c2",
                text=f"Support quality for '{item_name}' is {band}.",
                evidence_ids=list(evidence_ids[:3]),
            )
        )

    if len(claims) < max_claims and exists == "positive" and isinstance(subscores_0to2, dict):
        best_key = None
        best_val = -1.0
        for k, v in subscores_0to2.items():
            if isinstance(v, (int, float)) and float(v) > best_val:
                best_key = str(k)
                best_val = float(v)
        if best_key is not None:
            claims.append(
                AtomicClaim(
                    claim_id="c3",
                    text=(
                        f"The strongest rubric component for '{item_name}' is "
                        f"{best_key.replace('_', ' ')}."
                    ),
                    evidence_ids=list(evidence_ids[:2]),
                )
            )

    return claims[:max_claims]


def _summarize_claim_results(
    claims: Sequence[AtomicClaim],
    results: Mapping[str, ClaimVerificationResult],
) -> Dict[str, int]:
    verdict_counts = {
        "supported": 0,
        "unsupported": 0,
        "contradicted": 0,
        "insufficient_evidence": 0,
        "error": 0,
    }
    for c in claims:
        r = results.get(c.claim_id)
        if r is None:
            verdict_counts["error"] += 1
            continue
        verdict_counts[r.verdict] = verdict_counts.get(r.verdict, 0) + 1
    verdict_counts["total_claims"] = len(claims)
    return verdict_counts


def _adjust_score_from_claims(
    raw_score_0to10: float,
    *,
    exists: str,
    claims: Sequence[AtomicClaim],
    claim_results: Mapping[str, ClaimVerificationResult],
) -> float:
    score = max(0.0, min(10.0, float(raw_score_0to10)))
    if exists != "positive":
        return 0.0
    if not claims:
        return score

    counts = _summarize_claim_results(claims, claim_results)
    supported = counts["supported"]
    unsupported = counts["unsupported"]
    contradicted = counts["contradicted"]
    insufficient = counts["insufficient_evidence"]
    total = max(1, counts["total_claims"] - counts["error"])

    if contradicted > 0:
        score = min(score, 2.0)
    if supported == 0:
        score = 0.0

    unsupported_ratio = unsupported / float(total)
    if unsupported_ratio >= 0.67:
        score = max(0.0, score - 3.0)
    elif unsupported_ratio >= 0.34:
        score = max(0.0, score - 2.0)
    elif unsupported_ratio > 0.0:
        score = max(0.0, score - 1.0)

    if insufficient > 0 and score > 0.0:
        score = max(0.0, score - 0.5 * min(2, insufficient))

    return round(score, 2)


def _build_ladder_from_claims(
    *,
    score_0to10: float,
    claims: Sequence[AtomicClaim],
    claim_results: Mapping[str, ClaimVerificationResult],
    thresholds: Sequence[int],
) -> ThresholdLadderResult:
    supported_ids = [
        c.claim_id
        for c in claims
        if claim_results.get(c.claim_id) is not None
        and claim_results[c.claim_id].verdict == "supported"
    ]
    contradicted = any(
        (claim_results.get(c.claim_id) is not None and claim_results[c.claim_id].verdict == "contradicted")
        for c in claims
    )
    total_claims = max(1, len(claims))

    pass_map: Dict[int, bool] = {}
    supporting_claim_ids: Dict[int, List[str]] = {}
    blocking_reasons: Dict[int, str] = {}

    ordered_thresholds = sorted(set(int(t) for t in thresholds if 0 <= int(t) <= 10))
    for t in ordered_thresholds:
        required_support = 1 if t <= 4 else (2 if t <= 8 else 3)
        required_support = min(required_support, total_claims)

        enough_score = float(score_0to10) >= float(t)
        enough_support = len(supported_ids) >= required_support
        contradiction_ok = not (contradicted and t > 2)
        passed = bool(enough_score and enough_support and contradiction_ok)
        pass_map[t] = passed
        if passed:
            supporting_claim_ids[t] = list(supported_ids[:required_support])
        else:
            reasons: List[str] = []
            if not enough_score:
                reasons.append("score_below_threshold")
            if not enough_support:
                reasons.append("insufficient_supported_claims")
            if not contradiction_ok:
                reasons.append("contradiction_detected")
            blocking_reasons[t] = ",".join(reasons)

    return build_threshold_ladder(
        ordered_thresholds,
        pass_map,
        supporting_claim_ids=supporting_claim_ids,
        blocking_reasons=blocking_reasons,
    )


def _nearest_threshold_margin(score_0to10: float, thresholds: Sequence[int]) -> float:
    vals = [float(int(t)) for t in thresholds if 0 <= int(t) <= 10]
    if not vals:
        return 10.0
    return min(abs(float(score_0to10) - t) for t in vals)


def _evidence_map(evidence: List[Dict[str, str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for ev in evidence:
        if not isinstance(ev, dict):
            continue
        sid = ev.get("id")
        quote = ev.get("quote")
        if isinstance(sid, str) and sid and isinstance(quote, str) and quote.strip():
            out[sid] = quote
    return out


def _run_verification(
    *,
    item_name: str,
    exists: str,
    raw_score_0to10: float,
    subscores_0to2: Dict[str, float],
    evidence_ids: List[str],
    evidence: List[Dict[str, str]],
    flags: VerificationFlags,
    verifier: ClaimVerifier,
    disagreement_critic: DisagreementCritic,
) -> Tuple[float, Dict[str, Any]]:
    if not flags.enabled:
        return raw_score_0to10, {}

    claims = _build_atomic_claims(
        item_name=item_name,
        exists=exists,
        raw_score_0to10=raw_score_0to10,
        subscores_0to2=subscores_0to2,
        evidence_ids=evidence_ids,
        max_claims=flags.max_claims,
    )
    evidence_by_id = _evidence_map(evidence)
    claim_results = verify_claims(verifier, claims, evidence_by_id)

    adjusted_score = _adjust_score_from_claims(
        raw_score_0to10,
        exists=exists,
        claims=claims,
        claim_results=claim_results,
    )
    ladder = _build_ladder_from_claims(
        score_0to10=adjusted_score,
        claims=claims,
        claim_results=claim_results,
        thresholds=flags.thresholds,
    )
    final_score = float(ladder.highest_passed_score)

    ablation_obj = None
    if flags.run_ablation and evidence_ids:
        def _rerun(masked_ids: Set[str]) -> ThresholdLadderResult:
            masked_evidence = {k: v for k, v in evidence_by_id.items() if k not in masked_ids}
            masked_claim_results = verify_claims(verifier, claims, masked_evidence)
            masked_adjusted_score = _adjust_score_from_claims(
                raw_score_0to10,
                exists=exists,
                claims=claims,
                claim_results=masked_claim_results,
            )
            return _build_ladder_from_claims(
                score_0to10=masked_adjusted_score,
                claims=claims,
                claim_results=masked_claim_results,
                thresholds=flags.thresholds,
            )

        ablation_obj = run_evidence_ablation(evidence_ids, ladder, _rerun)

    stability = ablation_obj.stability_after_ablation if ablation_obj is not None else None
    boundary_margin = _nearest_threshold_margin(final_score, flags.thresholds)
    should_run_disagree, reasons = should_trigger_disagreement_gate(
        flags=flags,
        score_0to10=final_score,
        evidence_count=len(evidence_ids),
        stability_after_ablation=stability,
        threshold_boundary_margin=boundary_margin,
    )

    if should_run_disagree:
        critic_result = disagreement_critic.review_ladder(
            criterion_name=item_name,
            claims=claims,
            primary_ladder=ladder,
            evidence_by_id=evidence_by_id,
        )
        policy_input_score = final_score
        if (
            critic_result.critic_verdict == "disagree"
            and isinstance(critic_result.suggested_max_score_0to10, (int, float))
        ):
            policy_input_score = min(policy_input_score, float(critic_result.suggested_max_score_0to10))

        reason_parts = list(reasons)
        if critic_result.reason:
            reason_parts.append(f"critic:{critic_result.reason}")
        disagreement = resolve_disagreement(
            primary_score_0to10=policy_input_score,
            critic_verdict=critic_result.critic_verdict,
            flags=flags,
            reason=";".join(reason_parts),
        )
        final_score = policy_input_score
        if isinstance(disagreement.adjusted_score, (int, float)):
            final_score = float(disagreement.adjusted_score)
        disagreement.confidence_0to1 = critic_result.confidence_0to1
        disagreement.suggested_max_score_0to10 = critic_result.suggested_max_score_0to10
    else:
        disagreement = resolve_disagreement(
            primary_score_0to10=final_score,
            critic_verdict="not_triggered",
            flags=flags,
            reason="",
        )

    claim_result_list = []
    for c in claims:
        r = claim_results.get(c.claim_id)
        if r is not None:
            claim_result_list.append(r.to_dict())

    verification_payload: Dict[str, Any] = {
        "enabled": True,
        "thresholds": list(flags.thresholds),
        "claims": [c.to_dict() for c in claims],
        "claim_verification": claim_result_list,
        "summary": _summarize_claim_results(claims, claim_results),
        "adjusted_score_pre_ladder_0to10": adjusted_score,
        "threshold_ladder": ladder.to_dict(),
        "ablation": ablation_obj.to_dict() if ablation_obj is not None else {},
        "disagreement_gate": disagreement.to_dict(),
    }
    return round(max(0.0, min(10.0, final_score)), 2), verification_payload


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
    verification_flags = _get_verification_flags(client)
    claim_verifier = _make_claim_verifier(client)
    disagreement_critic = _make_disagreement_critic(client)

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
        verified_score = score
        verification = {}
        if verification_flags.enabled:
            verified_score, verification = _run_verification(
                item_name=item.name,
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
            "name": item.name,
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
        "total_items": total,
        "positive_items": positive,
        "good_items": good,
        "verification_enabled": bool(verification_flags.enabled),
    }

    return {
        "wpcc": {
            "criteria": items_out,
            "overall": overall,
        }
    }
