from __future__ import annotations

from typing import Callable, Iterable, List, Set

from feature_extractions.verification.types import (
    AblationDelta,
    AblationResult,
    ThresholdLadderResult,
)

# Input: a set of masked evidence IDs; output: rerun ladder result.
AblationRerunFn = Callable[[Set[str]], ThresholdLadderResult]


def _stable_unique(seq: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for x in seq:
        if not x or x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def _clip01(v: float) -> float:
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def run_evidence_ablation(
    evidence_ids: Iterable[str],
    baseline: ThresholdLadderResult,
    rerun_fn: AblationRerunFn,
) -> AblationResult:
    ids = _stable_unique(evidence_ids)
    if not ids:
        return AblationResult(
            critical_evidence_ids=[],
            decorative_evidence_ids=[],
            stability_after_ablation=0.0,
            deltas=[],
        )

    base_score = max(0.0, float(baseline.highest_passed_score))
    base_map = baseline.pass_map()
    max_band = max([d.threshold for d in baseline.decisions], default=10)
    max_band = max(1, int(max_band))

    deltas: List[AblationDelta] = []
    critical: List[str] = []
    decorative: List[str] = []
    drops: List[float] = []

    for eid in ids:
        rerun = rerun_fn({eid})
        after_score = max(0.0, float(rerun.highest_passed_score))
        drop = max(0.0, base_score - after_score)
        drops.append(drop)

        rerun_map = rerun.pass_map()
        dropped_thresholds = [
            t
            for t, passed in base_map.items()
            if passed and not bool(rerun_map.get(t, False))
        ]
        deltas.append(
            AblationDelta(
                masked_evidence_id=eid,
                score_before=base_score,
                score_after=after_score,
                dropped_thresholds=sorted(dropped_thresholds),
            )
        )

        if drop > 0.0:
            critical.append(eid)
        else:
            decorative.append(eid)

    avg_drop = (sum(drops) / len(drops)) if drops else 0.0
    stability = _clip01(1.0 - (avg_drop / float(max_band)))

    return AblationResult(
        critical_evidence_ids=critical,
        decorative_evidence_ids=decorative,
        stability_after_ablation=round(stability, 4),
        deltas=deltas,
    )

