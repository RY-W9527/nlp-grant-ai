from __future__ import annotations

import json
from typing import Callable, Dict, Mapping, Protocol, Sequence

from feature_extractions.verification.types import (
    AtomicClaim,
    ClaimVerdict,
    ClaimVerificationResult,
    DisagreementResult,
    ThresholdLadderResult,
)


class ClaimVerifier(Protocol):
    """
    Interface for claim-level verification.
    Implementations can be LLM-based or deterministic.
    """

    def verify_claim(
        self,
        claim: AtomicClaim,
        evidence_by_id: Mapping[str, str],
    ) -> ClaimVerificationResult:
        ...


class DisagreementCritic(Protocol):
    """
    Interface for a secondary model that can challenge primary decisions.
    """

    def review_ladder(
        self,
        *,
        criterion_name: str,
        claims: Sequence[AtomicClaim],
        primary_ladder: ThresholdLadderResult,
        evidence_by_id: Mapping[str, str],
    ) -> DisagreementResult:
        ...


def _extract_json_object(raw: str) -> str:
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in verifier output")
    return raw[start : end + 1]


def _clamp_01(v: float) -> float:
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def _clamp_score_0to10(v: float) -> float:
    if v < 0.0:
        return 0.0
    if v > 10.0:
        return 10.0
    return v


def _short_text(s: str, max_chars: int = 420) -> str:
    t = (s or "").strip()
    if len(t) <= max_chars:
        return t
    return t[: max_chars - 3].rstrip() + "..."


class LLMClaimVerifier:
    """
    Real claim-level verifier that uses an LLM generation function.
    The model receives one claim + cited evidence and must return a strict JSON verdict.
    """

    def __init__(
        self,
        generate_fn: Callable[[str], str],
        *,
        max_evidence_ids: int = 6,
        max_rationale_chars: int = 280,
    ):
        self.generate_fn = generate_fn
        self.max_evidence_ids = max(1, int(max_evidence_ids))
        self.max_rationale_chars = max(80, int(max_rationale_chars))

    def _candidate_ids_for_claim(
        self,
        claim: AtomicClaim,
        evidence_by_id: Mapping[str, str],
    ) -> list[str]:
        valid_evidence_ids = [
            eid
            for eid in claim.evidence_ids
            if isinstance(evidence_by_id.get(eid), str)
            and evidence_by_id.get(eid, "").strip()
        ]
        if not valid_evidence_ids:
            # Fallback for claims that forgot to bind IDs: allow small context.
            valid_evidence_ids = [
                eid
                for eid, txt in evidence_by_id.items()
                if isinstance(txt, str) and txt.strip()
            ][: self.max_evidence_ids]
        return valid_evidence_ids[: self.max_evidence_ids]

    def _build_prompt(
        self,
        claim: AtomicClaim,
        candidate_ids: Sequence[str],
        evidence_by_id: Mapping[str, str],
    ) -> str:
        schema = {
            "verdict": "supported|unsupported|contradicted|insufficient_evidence",
            "confidence_0to1": "number 0..1",
            "used_evidence_ids": ["ID from provided evidence only"],
            "rationale": "short text (<= 2 sentences)",
        }
        evidence_lines = [
            f"{eid}: {_short_text(str(evidence_by_id.get(eid, '')).strip())}" for eid in candidate_ids
        ]
        evidence_blob = "\n".join(evidence_lines)
        return f"""
Return ONLY valid JSON.

Task:
Decide whether the CLAIM is supported by the EVIDENCE.

Rules:
- Use only the evidence provided below.
- If evidence directly conflicts with the claim, verdict = "contradicted".
- If evidence is weak/indirect, use "unsupported" or "insufficient_evidence".
- used_evidence_ids must be a subset of provided IDs.
- Keep rationale concise and evidence-grounded.

JSON SCHEMA:
{json.dumps(schema, indent=2)}

CLAIM:
{claim.text}

EVIDENCE:
{evidence_blob}
""".strip()

    def _build_batch_prompt(
        self,
        claims: Sequence[AtomicClaim],
        candidate_ids_by_claim: Mapping[str, Sequence[str]],
        evidence_by_id: Mapping[str, str],
    ) -> str:
        schema = {
            "results": [
                {
                    "claim_id": "claim id from input",
                    "verdict": "supported|unsupported|contradicted|insufficient_evidence",
                    "confidence_0to1": "number 0..1",
                    "used_evidence_ids": ["ID from provided evidence only"],
                    "rationale": "short text (<= 2 sentences)",
                }
            ]
        }

        claim_rows = []
        evidence_pool: list[str] = []
        seen_ids = set()
        for c in claims:
            ids = [
                eid
                for eid in candidate_ids_by_claim.get(c.claim_id, [])
                if isinstance(evidence_by_id.get(eid), str) and evidence_by_id.get(eid, "").strip()
            ]
            claim_rows.append(
                {
                    "claim_id": c.claim_id,
                    "claim": c.text,
                    "candidate_evidence_ids": ids,
                }
            )
            for eid in ids:
                if eid in seen_ids:
                    continue
                seen_ids.add(eid)
                evidence_pool.append(eid)

        evidence_lines = [
            f"{eid}: {_short_text(str(evidence_by_id.get(eid, '')).strip())}" for eid in evidence_pool
        ]
        evidence_blob = "\n".join(evidence_lines)

        return f"""
Return ONLY valid JSON.

Task:
For each claim, decide whether it is supported by the provided evidence.

Rules:
- Return exactly one result per claim_id.
- Use only provided evidence IDs.
- If evidence directly conflicts with the claim, verdict = "contradicted".
- If evidence is weak/indirect, use "unsupported" or "insufficient_evidence".
- used_evidence_ids for each claim must be a subset of that claim's candidate_evidence_ids.
- Keep rationale concise and evidence-grounded.

JSON SCHEMA:
{json.dumps(schema, indent=2)}

CLAIMS:
{json.dumps(claim_rows, ensure_ascii=False, indent=2)}

EVIDENCE:
{evidence_blob}
""".strip()

    def _coerce_result(
        self,
        *,
        claim_id: str,
        payload: Mapping[str, object],
        candidate_ids: Sequence[str],
    ) -> ClaimVerificationResult:
        verdict_raw = str(payload.get("verdict", "")).strip().lower()
        verdict: ClaimVerdict
        if verdict_raw in {
            "supported",
            "unsupported",
            "contradicted",
            "insufficient_evidence",
            "error",
        }:
            verdict = verdict_raw  # type: ignore[assignment]
        else:
            verdict = "error"

        conf = payload.get("confidence_0to1", 0.0)
        try:
            confidence = _clamp_01(float(conf))
        except Exception:
            confidence = 0.0

        used_ids_raw = payload.get("used_evidence_ids", [])
        used_ids: list[str] = []
        if isinstance(used_ids_raw, list):
            for x in used_ids_raw:
                if isinstance(x, str) and x in candidate_ids:
                    used_ids.append(x)
        used_ids = list(dict.fromkeys(used_ids))

        rationale = str(payload.get("rationale", "")).strip()
        if len(rationale) > self.max_rationale_chars:
            rationale = rationale[: self.max_rationale_chars].rstrip()

        if verdict == "supported" and not used_ids:
            # Guardrail: require at least one cited support for "supported".
            verdict = "unsupported"
            rationale = (rationale + " " if rationale else "") + "missing_used_evidence_ids_for_supported"

        if verdict == "error":
            confidence = 0.0
            used_ids = []
            if not rationale:
                rationale = "invalid_verdict_or_payload"

        return ClaimVerificationResult(
            claim_id=claim_id,
            verdict=verdict,
            confidence_0to1=confidence,
            used_evidence_ids=used_ids,
            rationale=rationale,
        )

    def verify_claim(
        self,
        claim: AtomicClaim,
        evidence_by_id: Mapping[str, str],
    ) -> ClaimVerificationResult:
        valid_evidence_ids = self._candidate_ids_for_claim(claim, evidence_by_id)

        if not valid_evidence_ids:
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                verdict="insufficient_evidence",
                confidence_0to1=0.0,
                used_evidence_ids=[],
                rationale="no_evidence_available",
            )

        candidate_ids = valid_evidence_ids[: self.max_evidence_ids]
        prompt = self._build_prompt(claim, candidate_ids, evidence_by_id)
        try:
            raw = self.generate_fn(prompt)
            data = json.loads(_extract_json_object(raw))
            if not isinstance(data, dict):
                raise ValueError("verifier response payload must be a JSON object")
            return self._coerce_result(
                claim_id=claim.claim_id,
                payload=data,
                candidate_ids=candidate_ids,
            )
        except Exception as e:
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                verdict="error",
                confidence_0to1=0.0,
                used_evidence_ids=[],
                rationale=f"verifier_error:{type(e).__name__}",
            )

    def verify_claims_batch(
        self,
        claims: Sequence[AtomicClaim],
        evidence_by_id: Mapping[str, str],
    ) -> Dict[str, ClaimVerificationResult]:
        results: Dict[str, ClaimVerificationResult] = {}
        if not claims:
            return results

        active_claims: list[AtomicClaim] = []
        candidate_ids_by_claim: Dict[str, list[str]] = {}
        for claim in claims:
            candidate_ids = self._candidate_ids_for_claim(claim, evidence_by_id)
            if candidate_ids:
                active_claims.append(claim)
                candidate_ids_by_claim[claim.claim_id] = list(candidate_ids)
            else:
                results[claim.claim_id] = ClaimVerificationResult(
                    claim_id=claim.claim_id,
                    verdict="insufficient_evidence",
                    confidence_0to1=0.0,
                    used_evidence_ids=[],
                    rationale="no_evidence_available",
                )

        if not active_claims:
            return results

        try:
            prompt = self._build_batch_prompt(active_claims, candidate_ids_by_claim, evidence_by_id)
            raw = self.generate_fn(prompt)
            payload = json.loads(_extract_json_object(raw))
            rows = payload.get("results") if isinstance(payload, dict) else None
            if not isinstance(rows, list):
                raise ValueError("batch verifier payload must contain a 'results' list")

            for row in rows:
                if not isinstance(row, dict):
                    continue
                claim_id = row.get("claim_id")
                if not isinstance(claim_id, str):
                    continue
                if claim_id not in candidate_ids_by_claim:
                    continue
                results[claim_id] = self._coerce_result(
                    claim_id=claim_id,
                    payload=row,
                    candidate_ids=candidate_ids_by_claim[claim_id],
                )

            for claim in active_claims:
                if claim.claim_id in results:
                    continue
                results[claim.claim_id] = ClaimVerificationResult(
                    claim_id=claim.claim_id,
                    verdict="error",
                    confidence_0to1=0.0,
                    used_evidence_ids=[],
                    rationale="batch_missing_claim_result",
                )
        except Exception:
            # Safe fallback when batch parsing fails: preserve correctness.
            for claim in active_claims:
                results[claim.claim_id] = self.verify_claim(claim, evidence_by_id)

        return results


class LLMDisagreementCritic:
    """
    Secondary critic model for disagreement gating.
    Reviews primary ladder decisions and can challenge over-scoring.
    """

    def __init__(
        self,
        generate_fn: Callable[[str], str],
        *,
        max_claims: int = 4,
        max_evidence: int = 8,
        max_reason_chars: int = 320,
    ):
        self.generate_fn = generate_fn
        self.max_claims = max(1, int(max_claims))
        self.max_evidence = max(1, int(max_evidence))
        self.max_reason_chars = max(120, int(max_reason_chars))

    def _build_prompt(
        self,
        *,
        criterion_name: str,
        claims: Sequence[AtomicClaim],
        primary_ladder: ThresholdLadderResult,
        evidence_by_id: Mapping[str, str],
    ) -> str:
        schema = {
            "critic_verdict": "agree|disagree|unknown",
            "confidence_0to1": "number 0..1",
            "reason": "short text",
            "suggested_max_score_0to10": "number 0..10 or null",
        }
        claim_lines = []
        for c in claims[: self.max_claims]:
            claim_lines.append(f"- {c.claim_id}: {_short_text(c.text, max_chars=220)} | evidence_ids={c.evidence_ids}")
        claims_blob = "\n".join(claim_lines) if claim_lines else "- none"

        ev_lines = []
        for i, (eid, quote) in enumerate(evidence_by_id.items()):
            if i >= self.max_evidence:
                break
            ev_lines.append(f"{eid}: {_short_text(str(quote), max_chars=220)}")
        ev_blob = "\n".join(ev_lines) if ev_lines else "none"

        ladder_blob = json.dumps(primary_ladder.to_dict(), ensure_ascii=False, indent=2)

        return f"""
Return ONLY valid JSON.

Task:
You are a skeptical reviewer. Decide whether the PRIMARY SCORE LADDER is justified by the claims and evidence.

Rules:
- critic_verdict="agree" if the ladder appears justified.
- critic_verdict="disagree" if the ladder seems too high or weakly supported.
- critic_verdict="unknown" if evidence is insufficient to judge.
- suggested_max_score_0to10 should only be set when disagree.

JSON SCHEMA:
{json.dumps(schema, ensure_ascii=False, indent=2)}

CRITERION:
{criterion_name}

CLAIMS:
{claims_blob}

EVIDENCE:
{ev_blob}

PRIMARY SCORE LADDER:
{ladder_blob}
""".strip()

    def review_ladder(
        self,
        *,
        criterion_name: str,
        claims: Sequence[AtomicClaim],
        primary_ladder: ThresholdLadderResult,
        evidence_by_id: Mapping[str, str],
    ) -> DisagreementResult:
        prompt = self._build_prompt(
            criterion_name=criterion_name,
            claims=claims,
            primary_ladder=primary_ladder,
            evidence_by_id=evidence_by_id,
        )
        try:
            raw = self.generate_fn(prompt)
            data = json.loads(_extract_json_object(raw))
            verdict_raw = str(data.get("critic_verdict", "")).strip().lower()
            if verdict_raw not in {"agree", "disagree", "unknown"}:
                verdict_raw = "unknown"

            try:
                confidence = _clamp_01(float(data.get("confidence_0to1", 0.0)))
            except Exception:
                confidence = 0.0

            reason = _short_text(str(data.get("reason", "")).strip(), max_chars=self.max_reason_chars)
            suggested = data.get("suggested_max_score_0to10", None)
            suggested_score = None
            if isinstance(suggested, (int, float)):
                suggested_score = _clamp_score_0to10(float(suggested))

            if verdict_raw != "disagree":
                suggested_score = None

            return DisagreementResult(
                triggered=True,
                critic_verdict=verdict_raw,  # type: ignore[arg-type]
                reason=reason,
                resolution="critic_reviewed",
                adjusted_score=primary_ladder.highest_passed_score,
                manual_review=(verdict_raw == "unknown"),
                confidence_0to1=confidence,
                suggested_max_score_0to10=suggested_score,
            )
        except Exception as e:
            return DisagreementResult(
                triggered=True,
                critic_verdict="unknown",
                reason=f"critic_error:{type(e).__name__}",
                resolution="critic_error",
                adjusted_score=primary_ladder.highest_passed_score,
                manual_review=True,
                confidence_0to1=0.0,
                suggested_max_score_0to10=None,
            )


class NoopClaimVerifier:
    """
    Deterministic fallback used during rollout.
    Marks a claim as supported when at least one cited evidence sentence is present.
    """

    def verify_claim(
        self,
        claim: AtomicClaim,
        evidence_by_id: Mapping[str, str],
    ) -> ClaimVerificationResult:
        matched = [
            eid
            for eid in claim.evidence_ids
            if isinstance(evidence_by_id.get(eid), str)
            and evidence_by_id.get(eid, "").strip()
        ]
        verdict: ClaimVerdict = "supported" if matched else "unsupported"
        confidence = 0.5 if matched else 0.0
        rationale = "noop_verifier: evidence_id present" if matched else "noop_verifier: no usable evidence"
        return ClaimVerificationResult(
            claim_id=claim.claim_id,
            verdict=verdict,
            confidence_0to1=confidence,
            used_evidence_ids=matched,
            rationale=rationale,
        )

    def verify_claims_batch(
        self,
        claims: Sequence[AtomicClaim],
        evidence_by_id: Mapping[str, str],
    ) -> Dict[str, ClaimVerificationResult]:
        return {c.claim_id: self.verify_claim(c, evidence_by_id) for c in claims}


class NoopDisagreementCritic:
    """
    Default critic for staged rollout: does not override the primary model.
    """

    def review_ladder(
        self,
        *,
        criterion_name: str,
        claims: Sequence[AtomicClaim],
        primary_ladder: ThresholdLadderResult,
        evidence_by_id: Mapping[str, str],
    ) -> DisagreementResult:
        _ = (criterion_name, claims, primary_ladder, evidence_by_id)
        return DisagreementResult(
            triggered=False,
            critic_verdict="not_triggered",
            reason="noop_critic",
            resolution="not_run",
            adjusted_score=primary_ladder.highest_passed_score,
            manual_review=False,
            confidence_0to1=0.0,
            suggested_max_score_0to10=None,
        )


def verify_claims(
    verifier: ClaimVerifier,
    claims: Sequence[AtomicClaim],
    evidence_by_id: Mapping[str, str],
) -> Dict[str, ClaimVerificationResult]:
    batch_fn = getattr(verifier, "verify_claims_batch", None)
    if callable(batch_fn):
        try:
            batch_out = batch_fn(claims, evidence_by_id)
            if isinstance(batch_out, dict):
                out: Dict[str, ClaimVerificationResult] = {}
                for c in claims:
                    res = batch_out.get(c.claim_id)
                    if isinstance(res, ClaimVerificationResult):
                        out[c.claim_id] = res
                    else:
                        out[c.claim_id] = verifier.verify_claim(c, evidence_by_id)
                return out
        except Exception:
            pass
    return {c.claim_id: verifier.verify_claim(c, evidence_by_id) for c in claims}
