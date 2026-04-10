from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

from feature_extractions.verification.ablation import run_evidence_ablation
from feature_extractions.verification.flags import VerificationFlags
from feature_extractions.verification.ladder import build_threshold_ladder, score_to_ladder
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


def get_verification_flags(client: Any) -> VerificationFlags:
    flags = getattr(client, "verification_flags", None)
    if isinstance(flags, VerificationFlags):
        return flags
    return VerificationFlags()


def make_claim_verifier(client: Any) -> ClaimVerifier:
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


def make_disagreement_critic(client: Any) -> DisagreementCritic:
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


def summarize_claim_results(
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

    counts = summarize_claim_results(claims, claim_results)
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


def _clamp_score_0to10(v: float) -> float:
    return max(0.0, min(10.0, float(v)))


def _balanced_risk_assessment(
    *,
    exists: str,
    raw_score_0to10: float,
    subscores_0to2: Dict[str, float],
    evidence_ids: List[str],
    thresholds: Sequence[int],
) -> Tuple[str, List[str]]:
    """
    Lightweight routing heuristic for balanced mode.
    Returns: (risk_level, reasons)
      risk_level in {"low", "medium", "high"}
    """
    if exists != "positive":
        return "low", ["negative_item"]

    reasons: List[str] = []
    score = _clamp_score_0to10(raw_score_0to10)
    ev_count = len(evidence_ids)
    margin = _nearest_threshold_margin(score, thresholds)
    threshold_vals = [float(int(t)) for t in thresholds if 0 <= int(t) <= 10]
    is_exact_threshold = any(abs(score - t) < 1e-6 for t in threshold_vals)

    if ev_count == 0:
        reasons.append("no_evidence_ids")
    elif ev_count == 1 and score >= 6.0:
        reasons.append("single_evidence_for_mid_high_score")
    elif ev_count <= 2 and score >= 8.0:
        reasons.append("thin_evidence_for_high_score")

    if margin <= 0.35 and not is_exact_threshold:
        reasons.append("near_threshold_boundary")

    if isinstance(subscores_0to2, dict) and subscores_0to2:
        sub_sum = 0.0
        for val in subscores_0to2.values():
            if isinstance(val, (int, float)):
                sub_sum += max(0.0, min(2.0, float(val)))
        if abs(sub_sum - score) >= 2.5:
            reasons.append("score_subscore_mismatch")

    if any(r in {"no_evidence_ids", "thin_evidence_for_high_score"} for r in reasons):
        return "high", reasons
    if reasons:
        return "medium", reasons
    return "low", reasons


def run_item_verification(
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

    mode = str(getattr(flags, "mode", "balanced") or "balanced").strip().lower()
    if mode not in {"fast", "balanced", "strict"}:
        mode = "balanced"

    claims = _build_atomic_claims(
        item_name=item_name,
        exists=exists,
        raw_score_0to10=raw_score_0to10,
        subscores_0to2=subscores_0to2,
        evidence_ids=evidence_ids,
        max_claims=flags.max_claims,
    )
    evidence_by_id = _evidence_map(evidence)

    risk_level = "high"
    risk_reasons: List[str] = []
    if mode == "balanced":
        risk_level, risk_reasons = _balanced_risk_assessment(
            exists=exists,
            raw_score_0to10=raw_score_0to10,
            subscores_0to2=subscores_0to2,
            evidence_ids=evidence_ids,
            thresholds=flags.thresholds,
        )
    elif mode == "fast":
        risk_level, risk_reasons = ("low", ["fast_mode"])

    should_verify = (mode == "strict") or (mode == "balanced" and risk_level != "low")
    if not should_verify:
        base_score = _clamp_score_0to10(raw_score_0to10 if exists == "positive" else 0.0)
        base_ladder = score_to_ladder(base_score, flags.thresholds)
        base_final = float(base_ladder.highest_passed_score)
        disagreement = resolve_disagreement(
            primary_score_0to10=base_final,
            critic_verdict="not_triggered",
            flags=flags,
            reason="",
        )
        payload: Dict[str, Any] = {
            "enabled": True,
            "mode": mode,
            "thresholds": list(flags.thresholds),
            "claims": [c.to_dict() for c in claims],
            "claim_verification": [],
            "summary": {
                "supported": 0,
                "unsupported": 0,
                "contradicted": 0,
                "insufficient_evidence": 0,
                "error": 0,
                "total_claims": len(claims),
            },
            "adjusted_score_pre_ladder_0to10": round(base_score, 2),
            "threshold_ladder": base_ladder.to_dict(),
            "ablation": {},
            "disagreement_gate": disagreement.to_dict(),
            "routing": {
                "should_verify": False,
                "risk_level": risk_level,
                "risk_reasons": risk_reasons,
            },
        }
        return round(max(0.0, min(10.0, base_final)), 2), payload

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
    if flags.run_disagreement and mode == "balanced" and risk_level != "low":
        # Balanced mode default: all risky verified items get critic review.
        if "balanced_risky_case" not in reasons:
            reasons = list(reasons) + ["balanced_risky_case"]
        should_run_disagree = True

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
        "mode": mode,
        "thresholds": list(flags.thresholds),
        "claims": [c.to_dict() for c in claims],
        "claim_verification": claim_result_list,
        "summary": summarize_claim_results(claims, claim_results),
        "adjusted_score_pre_ladder_0to10": adjusted_score,
        "threshold_ladder": ladder.to_dict(),
        "ablation": ablation_obj.to_dict() if ablation_obj is not None else {},
        "disagreement_gate": disagreement.to_dict(),
        "routing": {
            "should_verify": True,
            "risk_level": risk_level if mode == "balanced" else "n/a",
            "risk_reasons": risk_reasons if mode == "balanced" else [],
        },
    }
    return round(max(0.0, min(10.0, final_score)), 2), verification_payload
