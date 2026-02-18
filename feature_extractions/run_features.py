from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, List

from feature_extractions.pipeline import list_available_extractors, run_pipeline

try:
    from ORCID.orcid_features import (
        fetch_orcid_profile,
        compute_features,
        openalex_cited_by_for_dois,
    )
    ORCID_AVAILABLE = True
except Exception:
    ORCID_AVAILABLE = False


def get_applicant_orcids(doc: Dict[str, Any]) -> List[Dict[str, str]]:
    """Extract applicant names and ORCID IDs from the input JSON."""
    applicants: List[Dict[str, str]] = []
    team = doc.get("LEAD APPLICANT & RESEARCH TEAM", {})

    lead = team.get("Lead Applicant", {})
    if isinstance(lead, dict) and lead.get("ORCID"):
        applicants.append(
            {
                "role": "Lead",
                "name": lead.get("Full Name", "Unknown"),
                "orcid": lead["ORCID"],
            }
        )

    co_apps = team.get("Co-Applicants", [])
    if isinstance(co_apps, list):
        for co in co_apps:
            if isinstance(co, dict) and co.get("ORCID"):
                applicants.append(
                    {
                        "role": "Co-App",
                        "name": co.get("Full Name", "Unknown"),
                        "orcid": co["ORCID"],
                    }
                )

    return applicants


def calculate_team_metrics(
    applicants: List[Dict[str, str]],
    *,
    orcid_max_works: int = 120,
    orcid_max_dois: int = 60,
    orcid_workers: int = 3,
    openalex_workers: int = 8,
    openalex_sleep: float = 0.0,
) -> Dict[str, Any]:
    """Calculate academic features for all members and compute team mean scores."""
    if not applicants or not ORCID_AVAILABLE:
        return {}

    all_stats = []
    max_works = max(1, int(orcid_max_works))
    max_dois = max(0, int(orcid_max_dois))
    applicant_workers = max(1, int(orcid_workers))
    doi_workers = max(1, int(openalex_workers))
    doi_sleep = max(0.0, float(openalex_sleep))

    def _calc_one(app: Dict[str, str]) -> Optional[Dict[str, float]]:
        try:
            profile = fetch_orcid_profile(app["orcid"], max_works=max_works)
            dois = [w["doi"] for w in profile.get("works", []) if w.get("doi")]
            dois = list(dict.fromkeys(dois))
            if max_dois > 0:
                dois = dois[:max_dois]
                doi2citedby = (
                    openalex_cited_by_for_dois(
                        dois,
                        sleep_s=doi_sleep,
                        max_workers=doi_workers,
                    )
                    if dois
                    else None
                )
            else:
                doi2citedby = None
            f = compute_features(profile, doi2citedby=doi2citedby)
            return {
                "citations": f["impact"]["citations_total"] or 0,
                "citations_recent_5y": f["impact"]["citations_recent_5y"] or 0,
                "h_index": f["impact"]["h_index"] or 0,
                "career_years": f["career"]["career_years"] or 1,
                "works_total": f["outputs"]["works_total"] or 0,
                "recent_5y": f["outputs"]["works_recent_5y"] or 0,
                "pub_score": f["outputs"]["pub_score_recency"] or 0,
                "funder_score": f["recognition"]["funder_score_sum"] or 0,
                "societal_ratio": f["societal"]["societal_focus_ratio"] or 0,
            }
        except Exception:
            return None

    if applicant_workers > 1 and len(applicants) > 1:
        with ThreadPoolExecutor(max_workers=min(applicant_workers, len(applicants))) as ex:
            futs = [ex.submit(_calc_one, app) for app in applicants]
            for fut in as_completed(futs):
                res = fut.result()
                if isinstance(res, dict):
                    all_stats.append(res)
    else:
        for app in applicants:
            res = _calc_one(app)
            if isinstance(res, dict):
                all_stats.append(res)

    if not all_stats:
        return {}

    n = len(all_stats)
    return {
        "team_size": n,
        "avg_citations": round(sum(s["citations"] for s in all_stats) / n, 2),
        "avg_citations_recent_5y": round(sum(s["citations_recent_5y"] for s in all_stats) / n, 2),
        "avg_h_index": round(sum(s["h_index"] for s in all_stats) / n, 2),
        "avg_career_years": round(sum(s["career_years"] for s in all_stats) / n, 2),
        "avg_works_total": round(sum(s["works_total"] for s in all_stats) / n, 2),
        "avg_works_recent_5y": round(sum(s["recent_5y"] for s in all_stats) / n, 2),
        "avg_pub_score_recency": round(sum(s["pub_score"] for s in all_stats) / n, 2),
        "avg_funder_prestige_score": round(sum(s["funder_score"] for s in all_stats) / n, 2),
        "avg_societal_focus_ratio": round(sum(s["societal_ratio"] for s in all_stats) / n, 4),
    }


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _param_count_from_name(name: str) -> Optional[float]:
    """
    Extract parameter count from model name like '7b', '13b', '70b'.
    Supports '2.7b' and '8x7b' (interpreted as 8 * 7b).
    Returns count in billions as float, or None if not found.
    """
    m = re.search(r"(\d+)\s*[xX]\s*(\d+(?:\.\d+)?)\s*[bB]\b", name)
    if m:
        try:
            return float(m.group(1)) * float(m.group(2))
        except ValueError:
            return None

    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", name)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def _select_largest_model(tags_payload: Dict[str, Any]) -> Optional[str]:
    """
    Choose the model with the highest parameter count.
    Preference order:
      1) Parsed count from model name (e.g., 7b, 13b, 70b)
      2) Fallback to 'size' (bytes) if present
    """
    models = tags_payload.get("models") or []
    if not models:
        return None

    best_name = None
    best_params = -1.0
    best_size = -1

    for m in models:
        name = m.get("name") or ""
        params = _param_count_from_name(name)
        size = m.get("size", -1)

        if params is not None:
            if params > best_params:
                best_params = params
                best_name = name
        else:
            # Only use size if no param count is found
            if best_params < 0 and isinstance(size, int) and size > best_size:
                best_size = size
                best_name = name

    return best_name


def get_client_or_none(
    model: str,
    host: str,
    cache_dir: Optional[str],
    *,
    num_predict: int,
    timeout_sec: int,
) -> Any:
    """
    Tries to import your Ollama client module.
    If it doesn't exist yet (or deps missing), returns None.
    """
    try:
        from feature_extractions.clients.ollama_client import OllamaClient, OllamaConfig  # type: ignore
    except Exception:
        return None

    cfg = OllamaConfig(
        host=host,
        model=model,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        repeat_penalty=1.0,
        num_predict=max(1, int(num_predict)),
        timeout_sec=max(1, int(timeout_sec)),
    )
    client = OllamaClient(cfg, cache_dir=cache_dir)

    tags = client.list_models()
    models = tags.get("models") or []
    model_names = {m.get("name") for m in models if m.get("name")}

    selected = None
    if not model or model.strip().upper() == "AUTO":
        selected = _select_largest_model(tags)
        if not selected:
            raise RuntimeError("AUTO model selection failed: no local models found via /api/tags.")
    else:
        # If the named model is not available locally, fall back to largest.
        if model not in model_names:
            selected = _select_largest_model(tags)
            if not selected:
                raise RuntimeError(
                    f"Requested model '{model}' not found and no local models are available to fall back to."
                )

    if selected:
        client = OllamaClient(
            OllamaConfig(
                host=host,
                model=selected,
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                repeat_penalty=1.0,
<<<<<<< Updated upstream
                num_predict=4096,
=======
                num_predict=max(1, int(num_predict)),
                timeout_sec=max(1, int(timeout_sec)),
>>>>>>> Stashed changes
            ),
            cache_dir=cache_dir,
        )
    return client


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()

    # Make input/output optional at parse-time; we enforce them only when needed.
    ap.add_argument("--input", default="", help="Input JSON file OR directory of *.json")
    ap.add_argument("--output", default="", help="Output directory")

    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--model", default="AUTO")
    ap.add_argument("--cache-dir", default="", help="Optional cache dir for LLM responses")
    ap.add_argument(
<<<<<<< Updated upstream
=======
        "--num-predict",
        type=int,
        default=5000,
        help="Minimum token budget per LLM response; extractor-level limits below this are raised",
    )
    ap.add_argument(
        "--llm-timeout-sec",
        type=int,
        default=300,
        help="Timeout (seconds) per Ollama generation request",
    )
    ap.add_argument("--skip-orcid", action="store_true", help="Skip ORCID/OpenAlex enrichment for faster runs")
    ap.add_argument("--orcid-max-works", type=int, default=120, help="Max ORCID works fetched per applicant")
    ap.add_argument("--orcid-max-dois", type=int, default=60, help="Max DOIs per applicant for OpenAlex lookup; 0 disables citation lookup")
    ap.add_argument("--orcid-workers", type=int, default=3, help="Parallel workers across ORCID applicants")
    ap.add_argument("--openalex-workers", type=int, default=8, help="Parallel workers for OpenAlex DOI lookups")
    ap.add_argument("--openalex-sleep", type=float, default=0.0, help="Optional delay between OpenAlex requests")
    ap.add_argument(
>>>>>>> Stashed changes
        "--target-evidence-per-item",
        type=float,
        default=2.0,
        help="Target evidence items per criterion for evidence score normalization",
    )
    ap.add_argument("--weight-coverage", type=float, default=0.5)
    ap.add_argument("--weight-quality", type=float, default=0.4)
    ap.add_argument("--weight-evidence", type=float, default=0.1)
    ap.add_argument(
        "--enabled",
        default="",
        help="Comma-separated extractor names to run (default: all registered)",
    )
    ap.add_argument("--fail-fast", action="store_true")
    ap.add_argument("--list", action="store_true", help="List importable extractors and exit")

    return ap.parse_args()


def _safe_div(num: float, den: float) -> float:
    return (num / den) if den > 0 else 0.0


def _criterion_evidence_count(item: Dict[str, Any]) -> int:
    evidence = item.get("evidence")
    if isinstance(evidence, list):
        return len(evidence)
    evidence_ids = item.get("evidence_ids")
    if isinstance(evidence_ids, list):
        return len(evidence_ids)
    return 0


def _score_criteria_items(
    items: List[Dict[str, Any]],
    *,
    target_evidence_per_item: float,
    w_coverage: float,
    w_quality: float,
    w_evidence: float,
) -> Dict[str, Any]:
    expected_items = len(items)
    positive_items = sum(1 for it in items if it.get("exists") == "positive")
    good_items = sum(1 for it in items if it.get("exists") == "positive" and it.get("quality") == "good")

    quality_score_sum = 0.0
    for it in items:
        if it.get("exists") != "positive":
            continue
        val = it.get("quality_score_0to10")
        if isinstance(val, (int, float)):
            quality_score_sum += max(0.0, min(10.0, float(val)))

    evidence_count = sum(_criterion_evidence_count(it) for it in items)

    coverage_score_0to100 = 100.0 * _safe_div(float(positive_items), float(expected_items))
    quality_score_0to100 = 100.0 * _safe_div(quality_score_sum, float(positive_items) * 10.0)
    evidence_den = float(expected_items) * max(target_evidence_per_item, 0.0)
    evidence_score_0to100 = 100.0 * min(1.0, _safe_div(float(evidence_count), evidence_den)) if evidence_den > 0 else 0.0
    final_score_0to100 = (
        w_coverage * coverage_score_0to100
        + w_quality * quality_score_0to100
        + w_evidence * evidence_score_0to100
    )

    return {
        "exists_points": positive_items,
        "quality_points": good_items,
        "quality_score_sum_0to10": round(quality_score_sum, 2),
        "quality_score_avg_0to10": round(_safe_div(quality_score_sum, float(positive_items)), 2),
        "total_items": expected_items,
        "expected_items": expected_items,
        "positive_items": positive_items,
        "good_items": good_items,
        "evidence_count": evidence_count,
        "target_evidence_per_item": target_evidence_per_item,
        "coverage_score_0to100": round(coverage_score_0to100, 2),
        "quality_score_0to100": round(quality_score_0to100, 2),
        "evidence_score_0to100": round(evidence_score_0to100, 2),
        "final_score_0to100": round(final_score_0to100, 2),
    }


def main() -> int:
    args = parse_args()

    # Handle --list without requiring input/output
    if args.list:
        print("Importable extractors:", list_available_extractors())
        return 0

    # Now enforce required args for normal runs
    if not args.input or not args.output:
        raise SystemExit("Error: --input and --output are required unless you use --list")

    in_path = Path(args.input).resolve()
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    enabled = [x.strip() for x in args.enabled.split(",") if x.strip()] or None
    cache_dir = args.cache_dir.strip() or None
    target_evidence_per_item = max(0.0, float(args.target_evidence_per_item))
    w_coverage = float(args.weight_coverage)
    w_quality = float(args.weight_quality)
    w_evidence = float(args.weight_evidence)
<<<<<<< Updated upstream

    w_sum = w_coverage + w_quality + w_evidence
    if w_sum <= 0:
        raise SystemExit("Error: score weights must sum to > 0")
    # Normalize so users can pass either fractions or raw ratios.
    w_coverage, w_quality, w_evidence = (
        w_coverage / w_sum,
        w_quality / w_sum,
        w_evidence / w_sum,
    )
=======
>>>>>>> Stashed changes

    w_sum = w_coverage + w_quality + w_evidence
    if w_sum <= 0:
        raise SystemExit("Error: score weights must sum to > 0")
    # Normalize so users can pass either fractions or raw ratios.
    w_coverage, w_quality, w_evidence = (
        w_coverage / w_sum,
        w_quality / w_sum,
        w_evidence / w_sum,
    )

    client = get_client_or_none(
        args.model,
        args.host,
        cache_dir,
        num_predict=args.num_predict,
        timeout_sec=args.llm_timeout_sec,
    )
    resolved_model = getattr(client, "cfg", None).model if client else args.model

    # Collect input files
    if in_path.is_dir():
        files = sorted(in_path.glob("*.json"))
    else:
        files = [in_path]

    if not files:
        print("No input JSON files found.")
        return 1

    for fp in files:
        doc_id = fp.stem
        try:
            doc = load_json(fp)
            if args.skip_orcid:
                applicants = []
                orcid_team = {}
            else:
                applicants = get_applicant_orcids(doc)
                orcid_team = calculate_team_metrics(
                    applicants,
                    orcid_max_works=args.orcid_max_works,
                    orcid_max_dois=args.orcid_max_dois,
                    orcid_workers=args.orcid_workers,
                    openalex_workers=args.openalex_workers,
                    openalex_sleep=args.openalex_sleep,
                )

            features, errors = run_pipeline(
                doc,
                client=client,
                enabled=enabled,
                fail_fast=args.fail_fast,
            )

            all_items: List[Dict[str, Any]] = []
            for gname, gobj in features.items():
                if not isinstance(gobj, dict):
                    continue
                crit = gobj.get("criteria")
                if not isinstance(crit, list):
                    continue
                items = [it for it in crit if isinstance(it, dict)]
                all_items.extend(items)

                group_scoring = _score_criteria_items(
                    items,
                    target_evidence_per_item=target_evidence_per_item,
                    w_coverage=w_coverage,
                    w_quality=w_quality,
                    w_evidence=w_evidence,
                )
                existing_overall = gobj.get("overall")
                if not isinstance(existing_overall, dict):
                    existing_overall = {}
                existing_overall.update(group_scoring)
                existing_overall["weights"] = {
                    "coverage": round(w_coverage, 6),
                    "quality": round(w_quality, 6),
                    "evidence": round(w_evidence, 6),
                }
                gobj["overall"] = existing_overall

            overall = _score_criteria_items(
                all_items,
                target_evidence_per_item=target_evidence_per_item,
                w_coverage=w_coverage,
                w_quality=w_quality,
                w_evidence=w_evidence,
            )
            overall["weights"] = {
                "coverage": round(w_coverage, 6),
                "quality": round(w_quality, 6),
                "evidence": round(w_evidence, 6),
            }

            features["orcid"] = {
                "available": ORCID_AVAILABLE,
                "enabled": (not args.skip_orcid) and ORCID_AVAILABLE,
                "applicants": applicants,
                "team_metrics": orcid_team,
            }

            out = {
                "doc_id": doc_id,
                "source": {"input_json": str(fp)},
                "run_info": {
                    "ran_at_utc": utc_now_iso(),
                    "host": args.host,
                    "model": resolved_model,
                    "llm": {
                        "num_predict_floor": args.num_predict,
                        "timeout_sec": args.llm_timeout_sec,
                    },
                    "enabled": enabled or "ALL_REGISTERED",
                    "scoring": {
                        "target_evidence_per_item": target_evidence_per_item,
                        "weights": overall["weights"],
                    },
<<<<<<< Updated upstream
=======
                    "orcid": {
                        "skip_orcid": args.skip_orcid,
                        "orcid_max_works": args.orcid_max_works,
                        "orcid_max_dois": args.orcid_max_dois,
                        "orcid_workers": args.orcid_workers,
                        "openalex_workers": args.openalex_workers,
                        "openalex_sleep": args.openalex_sleep,
                    },
>>>>>>> Stashed changes
                },
                "overall": overall,
                "features": features,
                "errors": errors,
            }

            out_path = out_dir / f"{doc_id}.features.json"
            write_json(out_path, out)
            print("Wrote:", out_path)

        except Exception as e:
            err_path = out_dir / f"{doc_id}.ERROR.json"
            write_json(
                err_path,
                {
                    "doc_id": doc_id,
                    "source": {"input_json": str(fp)},
                    "run_info": {"ran_at_utc": utc_now_iso(), "model": resolved_model},
                    "error": str(e),
                },
            )
            print("ERROR on", fp.name, "-> wrote", err_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
