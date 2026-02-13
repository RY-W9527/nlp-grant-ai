#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Extract features from many *after.features.json files into a single CSV.

Example:
  python extract_ic_features_to_csv.py \
    --input_dir "/features_out/filtered_jsons" \
    --output_csv "ic_features.csv" \
    --pattern "IC*_after.features.json" \
    --target-evidence-per-item 2 \
    --weight-coverage 0.5 \
    --weight-quality 0.4 \
    --weight-evidence 0.1

Notes:
- funding_result will be the LAST column.
- Missing fields are filled with NaN (empty in CSV).
- Supports files where ORCID team_metrics are missing/empty by falling back to len(applicants).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def _safe_get(d: Dict[str, Any], path: List[str], default=None):
    cur: Any = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _iter_all_criteria(doc: Dict[str, Any]):
    features = doc.get("features", {})
    if not isinstance(features, dict):
        return
    for _, module in features.items():
        if not isinstance(module, dict):
            continue
        criteria = module.get("criteria")
        if isinstance(criteria, list):
            for c in criteria:
                if isinstance(c, dict):
                    yield c


def _count_expected_items(doc: Dict[str, Any]) -> int:
    """Sum of lengths of criteria arrays across all feature modules."""
    features = doc.get("features", {})
    if not isinstance(features, dict):
        return 0
    total = 0
    for _, module in features.items():
        if isinstance(module, dict):
            criteria = module.get("criteria")
            if isinstance(criteria, list):
                total += len(criteria)
    return total


def _count_evidence(doc: Dict[str, Any]) -> int:
    """Sum of evidence list lengths across all criteria."""
    cnt = 0
    for c in _iter_all_criteria(doc):
        ev = c.get("evidence")
        if isinstance(ev, list):
            cnt += len(ev)
    return cnt


def _to_float(x) -> float:
    try:
        if x is None:
            return float("nan")
        return float(x)
    except Exception:
        return float("nan")


def extract_one(
    doc: Dict[str, Any],
    filename: str,
    target_evidence_per_item: float,
    w_cov: float,
    w_qual: float,
    w_evid: float,
) -> Dict[str, Any]:
    """
    Return a flat feature dict for one json document.
    funding_result is included here but we will force it to be LAST column later.
    """
    out: Dict[str, Any] = {}

    # Helpful identifiers
    out["doc_id"] = doc.get("doc_id", Path(filename).stem)
    out["source_file"] = os.path.basename(filename)

    # funding_result (will move to last column later)
    out["funding_result"] = doc.get("funding_result", None)

    # ---------------- overall ----------------
    overall = doc.get("overall", {})
    if not isinstance(overall, dict):
        overall = {}

    exists_points = overall.get("exists_points", None)
    quality_points = overall.get("quality_points", None)
    total_items = overall.get("total_items", None)
    positive_items = overall.get("positive_items", None)
    good_items = overall.get("good_items", None)

    out["overall__exists_points"] = exists_points
    out["overall__quality_points"] = quality_points
    out["overall__total_items"] = total_items
    out["overall__positive_items"] = positive_items
    out["overall__good_items"] = good_items

    expected_items = _count_expected_items(doc)
    out["overall__expected_items"] = expected_items

    evidence_count = _count_evidence(doc)
    out["overall__evidence_count"] = evidence_count

    out["overall__target_evidence_per_item"] = target_evidence_per_item

    exp = expected_items if expected_items and expected_items > 0 else None
    pos = positive_items if isinstance(positive_items, (int, float)) else None
    good = good_items if isinstance(good_items, (int, float)) else None

    # Coverage score
    if exp and pos is not None:
        out["overall__coverage_score_0to100"] = 100.0 * (pos / exp)
    else:
        out["overall__coverage_score_0to100"] = float("nan")

    # Quality score
    if exp and good is not None:
        out["overall__quality_score_0to100"] = 100.0 * (good / exp)
    else:
        out["overall__quality_score_0to100"] = float("nan")

    # Evidence score (capped at 100)
    if exp:
        target_total = exp * target_evidence_per_item
        if target_total > 0:
            out["overall__evidence_score_0to100"] = min(
                100.0, 100.0 * (evidence_count / target_total)
            )
        else:
            out["overall__evidence_score_0to100"] = float("nan")
    else:
        out["overall__evidence_score_0to100"] = float("nan")

    # Quality sum/avg on 0-10 scale
    # Convention: each "good item" = 10 points; avg uses expected_items as denominator.
    if good is not None:
        out["overall__quality_score_sum_0to10"] = 10.0 * _to_float(good)
    else:
        out["overall__quality_score_sum_0to10"] = float("nan")

    if exp and good is not None:
        out["overall__quality_score_avg_0to10"] = (10.0 * _to_float(good)) / exp
    else:
        out["overall__quality_score_avg_0to10"] = float("nan")

    # Final score (weighted blend)
    cov = _to_float(out["overall__coverage_score_0to100"])
    qual = _to_float(out["overall__quality_score_0to100"])
    evid = _to_float(out["overall__evidence_score_0to100"])

    if not (math.isnan(cov) or math.isnan(qual) or math.isnan(evid)):
        out["overall__final_score_0to100"] = w_cov * cov + w_qual * qual + w_evid * evid
    else:
        out["overall__final_score_0to100"] = float("nan")

    # ---------------- ORCID ----------------
    orcid = _safe_get(doc, ["features", "orcid"], default={})
    if not isinstance(orcid, dict):
        orcid = {}

    team_metrics = orcid.get("team_metrics", {})
    if not isinstance(team_metrics, dict):
        team_metrics = {}

    applicants = orcid.get("applicants", [])
    if not isinstance(applicants, list):
        applicants = []

    # team_size: prefer team_metrics.team_size, else fallback to len(applicants)
    team_size = team_metrics.get("team_size", None)
    if team_size is None:
        team_size = len(applicants)
    out["orcid__team_size"] = team_size

    # Common ORCID metrics (may be absent -> NaN)
    out["orcid__avg_citations"] = team_metrics.get(
        "avg_citations", team_metrics.get("avg_citations_per_year", None)
    )
    out["orcid__avg_h_index"] = team_metrics.get("avg_h_index", None)
    out["orcid__avg_works_total"] = team_metrics.get(
        "avg_works_total", team_metrics.get("total_publications", None)
    )

    # Optional fields you listed earlier (may not exist)
    out["orcid__avg_citations_recent_5y"] = team_metrics.get("avg_citations_recent_5y", None)
    out["orcid__avg_career_years"] = team_metrics.get("avg_career_years", None)
    out["orcid__avg_works_recent_5y"] = team_metrics.get("avg_works_recent_5y", None)
    out["orcid__avg_pub_score_recency"] = team_metrics.get("avg_pub_score_recency", None)
    out["orcid__avg_funder_prestige_score"] = team_metrics.get("avg_funder_prestige_score", None)
    out["orcid__avg_societal_focus_ratio"] = team_metrics.get("avg_societal_focus_ratio", None)

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="Folder containing *after.features.json files")
    ap.add_argument("--output_csv", required=True, help="Output CSV path")
    ap.add_argument("--pattern", default="IC*_after.features.json", help="Glob pattern inside input_dir")

    ap.add_argument("--target-evidence-per-item", type=float, default=2.0)
    ap.add_argument("--weight-coverage", type=float, default=0.4)
    ap.add_argument("--weight-quality", type=float, default=0.4)
    ap.add_argument("--weight-evidence", type=float, default=0.2)

    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    pattern = str(input_dir / args.pattern)
    files = sorted(glob.glob(pattern))

    if not files:
        raise SystemExit(f"No files matched pattern: {pattern}")

    target_evidence_per_item = float(args.target_evidence_per_item)
    w_cov = float(args.weight_coverage)
    w_qual = float(args.weight_quality)
    w_evid = float(args.weight_evidence)

    weight_sum = w_cov + w_qual + w_evid
    if abs(weight_sum - 1.0) > 1e-6:
        print(f"[Warning] Weights sum to {weight_sum:.6f} (expected 1.0). "
              f"Final score will use provided weights as-is.")

    rows: List[Dict[str, Any]] = []
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            doc = json.load(f)

        rows.append(
            extract_one(
                doc,
                fp,
                target_evidence_per_item=target_evidence_per_item,
                w_cov=w_cov,
                w_qual=w_qual,
                w_evid=w_evid,
            )
        )

    df = pd.DataFrame(rows)

    # Ensure funding_result is LAST column
    if "funding_result" in df.columns:
        cols = [c for c in df.columns if c != "funding_result"] + ["funding_result"]
        df = df[cols]

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")

    print(f"[OK] Wrote {len(df)} rows, {len(df.columns)} columns to: {out_path}")


if __name__ == "__main__":
    main()
