from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Literal

ClaimVerdict = Literal[
    "supported",
    "unsupported",
    "contradicted",
    "insufficient_evidence",
    "error",
]
CriticVerdict = Literal["agree", "disagree", "unknown", "not_triggered"]


@dataclass
class AtomicClaim:
    claim_id: str
    text: str
    evidence_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class ClaimVerificationResult:
    claim_id: str
    verdict: ClaimVerdict
    confidence_0to1: float = 0.0
    used_evidence_ids: List[str] = field(default_factory=list)
    rationale: str = ""

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class ThresholdDecision:
    threshold: int
    passed: bool
    supporting_claim_ids: List[str] = field(default_factory=list)
    blocking_reason: str = ""

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class ThresholdLadderResult:
    decisions: List[ThresholdDecision] = field(default_factory=list)
    highest_passed_score: float = 0.0

    def pass_map(self) -> Dict[int, bool]:
        return {d.threshold: bool(d.passed) for d in self.decisions}

    def to_dict(self) -> Dict[str, object]:
        return {
            "decisions": [d.to_dict() for d in self.decisions],
            "highest_passed_score": self.highest_passed_score,
        }


@dataclass
class AblationDelta:
    masked_evidence_id: str
    score_before: float
    score_after: float
    dropped_thresholds: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class AblationResult:
    critical_evidence_ids: List[str] = field(default_factory=list)
    decorative_evidence_ids: List[str] = field(default_factory=list)
    stability_after_ablation: float = 0.0
    deltas: List[AblationDelta] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "critical_evidence_ids": list(self.critical_evidence_ids),
            "decorative_evidence_ids": list(self.decorative_evidence_ids),
            "stability_after_ablation": self.stability_after_ablation,
            "deltas": [d.to_dict() for d in self.deltas],
        }


@dataclass
class DisagreementResult:
    triggered: bool = False
    critic_verdict: CriticVerdict = "not_triggered"
    reason: str = ""
    resolution: str = "not_run"
    adjusted_score: float | None = None
    manual_review: bool = False
    confidence_0to1: float = 0.0
    suggested_max_score_0to10: float | None = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)
