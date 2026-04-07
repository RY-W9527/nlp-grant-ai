from __future__ import annotations

from typing import List, Optional, Tuple

from feature_extractions.verification.flags import VerificationFlags
from feature_extractions.verification.types import CriticVerdict, DisagreementResult


def should_trigger_disagreement_gate(
    *,
    flags: VerificationFlags,
    score_0to10: float,
    evidence_count: int,
    stability_after_ablation: Optional[float] = None,
    threshold_boundary_margin: Optional[float] = None,
) -> Tuple[bool, List[str]]:
    """
    Decide whether to run a secondary critic model for targeted disagreement checks.
    """
    if not (flags.enabled and flags.run_disagreement):
        return False, []

    reasons: List[str] = []
    score = max(0.0, min(10.0, float(score_0to10)))
    ev = max(0, int(evidence_count))

    if score >= flags.disagreement_high_score_min and ev <= flags.disagreement_low_evidence_max:
        reasons.append("high_score_low_evidence")

    if stability_after_ablation is not None and stability_after_ablation < flags.disagreement_min_stability:
        reasons.append("low_ablation_stability")

    if threshold_boundary_margin is not None and threshold_boundary_margin <= flags.disagreement_boundary_margin:
        reasons.append("near_threshold_boundary")

    return bool(reasons), reasons


def resolve_disagreement(
    *,
    primary_score_0to10: float,
    critic_verdict: CriticVerdict,
    flags: VerificationFlags,
    reason: str = "",
) -> DisagreementResult:
    score = max(0.0, min(10.0, float(primary_score_0to10)))
    verdict = critic_verdict
    if verdict == "not_triggered":
        return DisagreementResult(
            triggered=False,
            critic_verdict=verdict,
            reason=reason,
            resolution="no_change",
            adjusted_score=score,
            manual_review=False,
        )

    if verdict == "agree":
        return DisagreementResult(
            triggered=True,
            critic_verdict=verdict,
            reason=reason,
            resolution="no_change",
            adjusted_score=score,
            manual_review=False,
        )

    # Handle unresolved critic output explicitly ("unknown").
    if verdict == "unknown":
        if flags.unresolved_action == "cap":
            capped = min(score, flags.unresolved_cap_score)
            return DisagreementResult(
                triggered=True,
                critic_verdict="unknown",
                reason=reason,
                resolution="score_capped",
                adjusted_score=capped,
                manual_review=True,
            )
        return DisagreementResult(
            triggered=True,
            critic_verdict="unknown",
            reason=reason,
            resolution="flag_only",
            adjusted_score=score,
            manual_review=True,
        )

    # verdict == "disagree"
    return DisagreementResult(
        triggered=True,
        critic_verdict="disagree",
        reason=reason,
        resolution="no_change",
        adjusted_score=score,
        manual_review=True,
    )
