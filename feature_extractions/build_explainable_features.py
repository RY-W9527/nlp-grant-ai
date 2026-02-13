from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build explainable tabular features from feature extraction JSON outputs."
    )
    ap.add_argument(
        "--features-dir",
        default="data/features_out",
        help="Directory containing *.features.json files",
    )
    ap.add_argument(
        "--glob",
        default="*.features.json",
        help="Glob pattern for feature files inside --features-dir",
    )
    ap.add_argument(
        "--labels",
        default="data/grant_labels.json",
        help="Optional label mapping JSON (e.g. IC00458 -> 1). Empty string disables labels.",
    )
    ap.add_argument(
        "--output-csv",
        default="data/explainable_features.csv",
        help="Output CSV path",
    )
    ap.add_argument(
        "--output-json",
        default="",
        help="Optional output JSON path for the full row objects",
    )
    return ap.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def slugify(text: str) -> str:
    s = (text or "").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "unknown"


def extract_doc_key(doc_id: str) -> str:
    m = re.search(r"(IC\d+)", doc_id or "")
    return m.group(1) if m else doc_id


def _criterion_evidence_count(item: Dict[str, Any]) -> int:
    evidence = item.get("evidence")
    return len(evidence) if isinstance(evidence, list) else 0


def _criterion_evidence_sections(item: Dict[str, Any]) -> List[str]:
    evidence = item.get("evidence")
    if not isinstance(evidence, list):
        return []
    out: List[str] = []
    for ev in evidence:
        if isinstance(ev, dict):
            sec = ev.get("section")
            if isinstance(sec, str) and sec.strip():
                out.append(sec.strip())
    return out


def _summarize_feature_group(group_name: str, group_obj: Dict[str, Any], row: Dict[str, Any]) -> None:
    criteria = group_obj.get("criteria")
    if not isinstance(criteria, list):
        return

    items = 0
    positive = 0
    good = 0
    evidence_total = 0
    quality_score_sum = 0.0
    quality_score_count = 0
    criteria_with_evidence = 0
    high_quality_positive = 0
    low_quality_positive = 0
    missing_evidence_positive = 0
    evidence_sections = set()
    rubric_keys = [
        "relevance",
        "specificity",
        "evidence_strength",
        "implementation_quality",
        "resourcing_alignment",
    ]
    rubric_sum = {k: 0.0 for k in rubric_keys}
    rubric_count = {k: 0 for k in rubric_keys}

    for it in criteria:
        if not isinstance(it, dict):
            continue
        items += 1
        exists = it.get("exists")
        quality = it.get("quality")
        ev_count = _criterion_evidence_count(it)
        evidence_total += ev_count
        if ev_count > 0:
            criteria_with_evidence += 1
        for sec in _criterion_evidence_sections(it):
            evidence_sections.add(sec)
        q_score = it.get("quality_score_0to10")
        if isinstance(q_score, (int, float)):
            q_score = float(q_score)
            if q_score < 0:
                q_score = 0.0
            if q_score > 10:
                q_score = 10.0
            quality_score_sum += q_score
            quality_score_count += 1

        if exists == "positive":
            positive += 1
            if ev_count == 0:
                missing_evidence_positive += 1
            if isinstance(q_score, (int, float)):
                if q_score >= 8.0:
                    high_quality_positive += 1
                if q_score < 5.0:
                    low_quality_positive += 1
        if exists == "positive" and quality == "good":
            good += 1

        subs = it.get("rubric_subscores_0to2")
        if isinstance(subs, dict):
            for k in rubric_keys:
                v = subs.get(k)
                if isinstance(v, (int, float)):
                    vv = float(v)
                    if vv < 0:
                        vv = 0.0
                    if vv > 2:
                        vv = 2.0
                    rubric_sum[k] += vv
                    rubric_count[k] += 1

        cname = it.get("name")
        if isinstance(cname, str) and cname.strip():
            cslug = slugify(cname)
            row[f"{group_name}__{cslug}__exists"] = 1 if exists == "positive" else 0
            row[f"{group_name}__{cslug}__good"] = 1 if (exists == "positive" and quality == "good") else 0
            row[f"{group_name}__{cslug}__evidence_count"] = ev_count
            if isinstance(q_score, (int, float)):
                row[f"{group_name}__{cslug}__quality_score_0to10"] = round(float(q_score), 4)
            if isinstance(subs, dict):
                for k in rubric_keys:
                    v = subs.get(k)
                    if isinstance(v, (int, float)):
                        row[f"{group_name}__{cslug}__rubric_{k}_0to2"] = round(float(v), 4)

    row[f"{group_name}__items"] = items
    row[f"{group_name}__positive"] = positive
    row[f"{group_name}__good"] = good
    row[f"{group_name}__evidence_count"] = evidence_total
    row[f"{group_name}__positive_ratio"] = round((positive / items), 6) if items else 0.0
    row[f"{group_name}__good_ratio"] = round((good / positive), 6) if positive else 0.0
    row[f"{group_name}__quality_score_sum_0to10"] = round(quality_score_sum, 6)
    row[f"{group_name}__quality_score_avg_0to10"] = (
        round((quality_score_sum / quality_score_count), 6) if quality_score_count else 0.0
    )
    row[f"{group_name}__criteria_with_evidence"] = criteria_with_evidence
    row[f"{group_name}__criteria_with_evidence_ratio"] = round((criteria_with_evidence / items), 6) if items else 0.0
    row[f"{group_name}__evidence_per_item"] = round((evidence_total / items), 6) if items else 0.0
    row[f"{group_name}__evidence_per_positive"] = round((evidence_total / positive), 6) if positive else 0.0
    row[f"{group_name}__high_quality_positive"] = high_quality_positive
    row[f"{group_name}__low_quality_positive"] = low_quality_positive
    row[f"{group_name}__low_quality_positive_ratio"] = round((low_quality_positive / positive), 6) if positive else 0.0
    row[f"{group_name}__missing_evidence_positive"] = missing_evidence_positive
    row[f"{group_name}__evidence_section_diversity"] = len(evidence_sections)
    for k in rubric_keys:
        row[f"{group_name}__rubric_{k}_avg_0to2"] = (
            round((rubric_sum[k] / rubric_count[k]), 6) if rubric_count[k] else 0.0
        )

    # Prefer persisted section-level scoring metadata when present.
    group_overall = group_obj.get("overall")
    if isinstance(group_overall, dict):
        for key in [
            "expected_items",
            "evidence_count",
            "target_evidence_per_item",
            "coverage_score_0to100",
            "quality_score_0to100",
            "evidence_score_0to100",
            "final_score_0to100",
        ]:
            val = group_overall.get(key)
            if isinstance(val, (int, float)):
                row[f"{group_name}__{key}"] = val


def _add_orcid_metrics(features: Dict[str, Any], row: Dict[str, Any]) -> None:
    orcid = features.get("orcid")
    if not isinstance(orcid, dict):
        return
    team_metrics = orcid.get("team_metrics")
    if not isinstance(team_metrics, dict):
        return

    for k, v in team_metrics.items():
        if isinstance(v, (int, float)):
            row[f"orcid__{slugify(k)}"] = v


def build_rows(feature_files: Iterable[Path], labels: Optional[Dict[str, int]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for fp in feature_files:
        doc = load_json(fp)
        doc_id = str(doc.get("doc_id", fp.stem))
        doc_key = extract_doc_key(doc_id)

        row: Dict[str, Any] = {
            "doc_id": doc_id,
            "doc_key": doc_key,
            "source_file": str(fp),
        }

        if labels is not None and doc_key in labels:
            row["label"] = int(labels[doc_key])

        overall = doc.get("overall")
        if isinstance(overall, dict):
            for key in [
                "exists_points",
                "quality_points",
                "quality_score_sum_0to10",
                "quality_score_avg_0to10",
                "total_items",
                "expected_items",
                "positive_items",
                "good_items",
                "evidence_count",
                "target_evidence_per_item",
                "coverage_score_0to100",
                "quality_score_0to100",
                "evidence_score_0to100",
                "final_score_0to100",
            ]:
                val = overall.get(key)
                if isinstance(val, (int, float)):
                    row[f"overall__{key}"] = val
            pos = overall.get("positive_items")
            evid = overall.get("evidence_count")
            cov = overall.get("coverage_score_0to100")
            qual = overall.get("quality_score_0to100")
            if isinstance(pos, (int, float)) and isinstance(evid, (int, float)) and float(pos) > 0:
                row["overall__evidence_per_positive"] = round(float(evid) / float(pos), 6)
            if isinstance(cov, (int, float)) and isinstance(qual, (int, float)):
                row["overall__quality_coverage_gap_0to100"] = round(float(qual) - float(cov), 6)

        features = doc.get("features")
        if isinstance(features, dict):
            for gname, gobj in features.items():
                if isinstance(gobj, dict):
                    _summarize_feature_group(gname, gobj, row)
            _add_orcid_metrics(features, row)

        rows.append(row)

    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    first_cols = [
        "doc_id",
        "doc_key",
        "label",
        "overall__exists_points",
        "overall__quality_points",
        "overall__quality_score_sum_0to10",
        "overall__quality_score_avg_0to10",
        "overall__total_items",
        "overall__expected_items",
        "overall__positive_items",
        "overall__good_items",
        "overall__evidence_count",
        "overall__target_evidence_per_item",
        "overall__coverage_score_0to100",
        "overall__quality_score_0to100",
        "overall__evidence_score_0to100",
        "overall__final_score_0to100",
        "overall__evidence_per_positive",
        "overall__quality_coverage_gap_0to100",
        "source_file",
    ]
    all_cols = set()
    for r in rows:
        all_cols.update(r.keys())

    ordered = [c for c in first_cols if c in all_cols]
    ordered.extend(sorted(c for c in all_cols if c not in ordered))

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ordered)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main() -> int:
    args = parse_args()

    features_dir = Path(args.features_dir).resolve()
    if not features_dir.exists():
        raise SystemExit(f"features directory not found: {features_dir}")

    files = sorted(features_dir.glob(args.glob))
    if not files:
        raise SystemExit(f"no files matched {args.glob} in {features_dir}")

    labels: Optional[Dict[str, int]] = None
    labels_arg = (args.labels or "").strip()
    if labels_arg:
        labels_path = Path(labels_arg).resolve()
        if labels_path.exists():
            raw = load_json(labels_path)
            if isinstance(raw, dict):
                labels = {
                    str(k): int(v)
                    for k, v in raw.items()
                    if isinstance(v, (int, float)) and int(v) in (0, 1)
                }

    rows = build_rows(files, labels)
    if not rows:
        raise SystemExit("no rows generated")

    out_csv = Path(args.output_csv).resolve()
    write_csv(out_csv, rows)
    print(f"Wrote CSV: {out_csv} ({len(rows)} rows)")

    if args.output_json.strip():
        out_json = Path(args.output_json).resolve()
        write_json(out_json, rows)
        print(f"Wrote JSON: {out_json}")

    labeled = sum(1 for r in rows if "label" in r)
    print(f"Labeled rows: {labeled}/{len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
