from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple


DEFAULT_THRESHOLDS: Tuple[int, ...] = (2, 4, 6, 8, 10)


def parse_thresholds_csv(raw: str, fallback: Tuple[int, ...] = DEFAULT_THRESHOLDS) -> Tuple[int, ...]:
    vals = []
    for part in (raw or "").split(","):
        p = part.strip()
        if not p:
            continue
        try:
            v = int(p)
        except ValueError:
            continue
        if 0 <= v <= 10:
            vals.append(v)

    uniq_sorted = sorted(set(vals))
    if not uniq_sorted:
        return fallback
    return tuple(uniq_sorted)


def _clamp_float(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@dataclass(frozen=True)
class VerificationFlags:
    enabled: bool = True
    mode: str = "balanced"  # "fast" | "balanced" | "strict"
    thresholds: Tuple[int, ...] = DEFAULT_THRESHOLDS
    max_claims: int = 3
    run_ablation: bool = False
    run_disagreement: bool = False
    disagreement_high_score_min: float = 6.0
    disagreement_low_evidence_max: int = 2
    disagreement_min_stability: float = 0.7
    disagreement_boundary_margin: float = 0.5
    unresolved_action: str = "flag_only"  # "flag_only" | "cap"
    unresolved_cap_score: float = 4.0

    @classmethod
    def from_namespace(cls, args: Any) -> "VerificationFlags":
        mode = str(getattr(args, "verification_mode", "balanced")).strip().lower() or "balanced"
        if mode not in {"fast", "balanced", "strict"}:
            mode = "balanced"
        raw_run_disagreement = getattr(args, "verify_run_disagreement", None)
        if raw_run_disagreement is None:
            # Auto policy: enable critic gate by default in balanced mode.
            run_disagreement = (mode == "balanced")
        else:
            run_disagreement = bool(raw_run_disagreement)
        thresholds = parse_thresholds_csv(
            getattr(args, "verify_thresholds", ""),
            fallback=DEFAULT_THRESHOLDS,
        )
        max_claims = max(1, int(getattr(args, "verify_max_claims", 3)))
        unresolved_action = str(getattr(args, "verify_unresolved_action", "flag_only")).strip() or "flag_only"
        if unresolved_action not in {"flag_only", "cap"}:
            unresolved_action = "flag_only"

        return cls(
            enabled=bool(getattr(args, "verify_enabled", True)),
            mode=mode,
            thresholds=thresholds,
            max_claims=max_claims,
            run_ablation=bool(getattr(args, "verify_run_ablation", False)),
            run_disagreement=run_disagreement,
            disagreement_high_score_min=_clamp_float(
                float(getattr(args, "verify_disagreement_high_score_min", 6.0)),
                0.0,
                10.0,
            ),
            disagreement_low_evidence_max=max(
                0,
                int(getattr(args, "verify_disagreement_low_evidence_max", 2)),
            ),
            disagreement_min_stability=_clamp_float(
                float(getattr(args, "verify_disagreement_min_stability", 0.7)),
                0.0,
                1.0,
            ),
            disagreement_boundary_margin=max(
                0.0,
                float(getattr(args, "verify_disagreement_boundary_margin", 0.5)),
            ),
            unresolved_action=unresolved_action,
            unresolved_cap_score=_clamp_float(
                float(getattr(args, "verify_unresolved_cap_score", 4.0)),
                0.0,
                10.0,
            ),
        )

    def to_dict(self) -> Dict[str, object]:
        out = asdict(self)
        out["thresholds"] = list(self.thresholds)
        return out
