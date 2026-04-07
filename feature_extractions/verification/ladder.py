from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

from feature_extractions.verification.types import ThresholdDecision, ThresholdLadderResult


def normalize_thresholds(thresholds: Sequence[int]) -> List[int]:
    out = [int(t) for t in thresholds if 0 <= int(t) <= 10]
    return sorted(set(out))


def compute_highest_passed(pass_map: Mapping[int, bool], thresholds: Sequence[int]) -> float:
    """
    Enforce monotonic ladder behavior:
    - if a level fails, higher levels are treated as not passed for final score.
    """
    ordered = normalize_thresholds(thresholds)
    highest = 0.0
    for t in ordered:
        if bool(pass_map.get(t, False)):
            highest = float(t)
        else:
            break
    return highest


def build_threshold_ladder(
    thresholds: Sequence[int],
    pass_map: Mapping[int, bool],
    *,
    supporting_claim_ids: Mapping[int, Sequence[str]] | None = None,
    blocking_reasons: Mapping[int, str] | None = None,
) -> ThresholdLadderResult:
    ordered = normalize_thresholds(thresholds)
    supporting_claim_ids = supporting_claim_ids or {}
    blocking_reasons = blocking_reasons or {}

    decisions: List[ThresholdDecision] = []
    monotonic_open = True
    for t in ordered:
        passed_raw = bool(pass_map.get(t, False))
        passed = passed_raw if monotonic_open else False
        if not passed:
            monotonic_open = False

        decisions.append(
            ThresholdDecision(
                threshold=t,
                passed=passed,
                supporting_claim_ids=list(supporting_claim_ids.get(t, [])),
                blocking_reason=str(blocking_reasons.get(t, "")),
            )
        )

    highest = compute_highest_passed({d.threshold: d.passed for d in decisions}, ordered)
    return ThresholdLadderResult(decisions=decisions, highest_passed_score=highest)


def score_to_ladder(score_0to10: float, thresholds: Sequence[int]) -> ThresholdLadderResult:
    s = max(0.0, min(10.0, float(score_0to10)))
    ordered = normalize_thresholds(thresholds)
    pass_map: Dict[int, bool] = {t: (s >= float(t)) for t in ordered}
    return build_threshold_ladder(ordered, pass_map)

