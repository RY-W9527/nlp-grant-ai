from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, List

from feature_extractions.pipeline import list_available_extractors, run_pipeline
from feature_extractions.verification.flags import VerificationFlags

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
            def _get(d, *keys):
                cur = d
                for k in keys:
                    if not isinstance(cur, dict) or k not in cur:
                        return None
                    cur = cur[k]
                return cur

            def _num(x):
                if x is None:
                    return None
                try:
                    return float(x)
                except Exception:
                    return None

            return {
                "citations": _num(_get(f, "impact", "citations_total")),
                "citations_recent_5y": _num(_get(f, "impact", "citations_recent_5y")),
                "h_index": _num(_get(f, "impact", "h_index")),
                "career_years": _num(_get(f, "career", "career_years")),
                "works_total": _num(_get(f, "outputs", "works_total")),
                "recent_5y": _num(_get(f, "outputs", "works_recent_5y")),
                "pub_score": _num(_get(f, "outputs", "pub_score_recency")),
                "funder_score": _num(_get(f, "recognition", "funder_score_sum")),
                "societal_ratio": _num(_get(f, "societal", "societal_focus_ratio")),
            }

        except Exception as e:
            return {"_error": repr(e)}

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
    def mean_ignore_none(values):
        vals = [v for v in values if v is not None]
        return (sum(vals) / len(vals)) if vals else None

    def coverage(values):
        return round(sum(v is not None for v in values) / len(values), 4) if values else 0.0
    
    citations_list = [s["citations"] for s in all_stats]
    career_years_list = [s["career_years"] for s in all_stats]
    citations_recent_5y_list = [s["citations_recent_5y"] for s in all_stats]
    h_index_list = [s["h_index"] for s in all_stats]
    works_total_list = [s["works_total"] for s in all_stats]
    recent_5y_list = [s["recent_5y"] for s in all_stats]
    pub_score_list = [s["pub_score"] for s in all_stats]
    funder_score_list = [s["funder_score"] for s in all_stats]
    societal_ratio_list = [s["societal_ratio"] for s in all_stats]

    return {
        "team_size": n,
        "avg_citations": None if mean_ignore_none(citations_list) is None else round(mean_ignore_none(citations_list), 2),
        "citations_coverage": coverage(citations_list),
        "avg_citations_recent_5y": round(mean_ignore_none(citations_recent_5y_list), 2),
        "citations_recent_5y_coverage": coverage(citations_recent_5y_list),
        "avg_h_index": round(mean_ignore_none(h_index_list), 2),
        "h_index_coverage": coverage(h_index_list),
        "avg_career_years": round(mean_ignore_none(career_years_list), 2),
        "career_years_coverage": coverage(career_years_list),
        "avg_works_total": round(mean_ignore_none(works_total_list), 2),
        "works_total_coverage": coverage(works_total_list),
        "avg_works_recent_5y": round(mean_ignore_none(recent_5y_list), 2),
        "works_recent_5y_coverage": coverage(recent_5y_list),
        "avg_pub_score_recency": round(mean_ignore_none(pub_score_list), 2),
        "pub_score_recency_coverage": coverage(pub_score_list),
        "avg_funder_prestige_score": round(mean_ignore_none(funder_score_list), 2),
        "funder_prestige_score_coverage": coverage(funder_score_list),
        "avg_societal_focus_ratio": round(mean_ignore_none(societal_ratio_list), 4),
        "societal_focus_ratio_coverage": coverage(societal_ratio_list),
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


def _select_largest_model_excluding(
    tags_payload: Dict[str, Any],
    excluded_names: set[str],
) -> Optional[str]:
    models = tags_payload.get("models") or []
    if not models:
        return None

    best_name = None
    best_params = -1.0
    best_size = -1

    for m in models:
        name = m.get("name") or ""
        if not name or name in excluded_names:
            continue
        params = _param_count_from_name(name)
        size = m.get("size", -1)
        if params is not None:
            if params > best_params:
                best_params = params
                best_name = name
        else:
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
                num_predict=max(1, int(num_predict)),
                timeout_sec=max(1, int(timeout_sec)),
            ),
            cache_dir=cache_dir,
        )
    return client


def get_disagreement_client_or_none(
    *,
    primary_client: Any,
    critic_model: str,
    critic_host: str,
    cache_dir: Optional[str],
    num_predict: int,
    timeout_sec: int,
) -> Any:
    """
    Build a separate client for disagreement critic.
    - AUTO_SECONDARY: try largest model excluding primary model.
    - AUTO / empty: largest model.
    - explicit model: use it if present else fallback largest.
    Returns None if client module unavailable.
    """
    try:
        from feature_extractions.clients.ollama_client import OllamaClient, OllamaConfig  # type: ignore
    except Exception:
        return None

    host = (critic_host or "").strip() or getattr(getattr(primary_client, "cfg", None), "host", "")
    if not host:
        host = "http://localhost:11434"

    selector_client = OllamaClient(
        OllamaConfig(
            host=host,
            model="AUTO",
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            repeat_penalty=1.0,
            num_predict=max(1, int(num_predict)),
            timeout_sec=max(1, int(timeout_sec)),
        ),
        cache_dir=cache_dir,
    )
    tags = selector_client.list_models()
    models = tags.get("models") or []
    model_names = {m.get("name") for m in models if m.get("name")}
    primary_name = str(getattr(getattr(primary_client, "cfg", None), "model", "") or "")

    requested = (critic_model or "").strip()
    selected = None
    if not requested or requested.upper() == "AUTO":
        selected = _select_largest_model(tags)
    elif requested.upper() == "AUTO_SECONDARY":
        excluded = {primary_name} if primary_name else set()
        selected = _select_largest_model_excluding(tags, excluded)
        if not selected:
            selected = _select_largest_model(tags)
    else:
        if requested in model_names:
            selected = requested
        else:
            selected = _select_largest_model(tags)

    if not selected:
        return None

    return OllamaClient(
        OllamaConfig(
            host=host,
            model=selected,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            repeat_penalty=1.0,
            num_predict=max(1, int(num_predict)),
            timeout_sec=max(1, int(timeout_sec)),
        ),
        cache_dir=cache_dir,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()

    # Make input/output optional at parse-time; we enforce them only when needed.
    ap.add_argument("--input", default="", help="Input JSON file OR directory of *.json")
    ap.add_argument("--output", default="", help="Output directory")

    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--model", default="AUTO")
    ap.add_argument("--cache-dir", default="", help="Optional cache dir for LLM responses")
    ap.add_argument(
        "--num-predict",
        type=int,
        default=10000,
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
        "--target-evidence-per-item",
        type=float,
        default=2.0,
        help="Target evidence items per criterion for evidence score normalization",
    )
    ap.add_argument("--weight-coverage", type=float, default=0.5)
    ap.add_argument("--weight-quality", type=float, default=0.4)
    ap.add_argument("--weight-evidence", type=float, default=0.1)
    ap.add_argument(
        "--verify-enabled",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable verification stack (default: on). Use --no-verify-enabled to disable.",
    )
    ap.add_argument(
        "--verification-mode",
        default="balanced",
        choices=["fast", "balanced", "strict"],
        help="Verification strategy: fast (minimal checks), balanced (risk-based), strict (verify all).",
    )
    ap.add_argument(
        "--verify-thresholds",
        default="2,4,6,8,10",
        help="Comma-separated threshold ladder values in 0..10 (e.g., 2,4,6,8,10).",
    )
    ap.add_argument(
        "--verify-max-claims",
        type=int,
        default=3,
        help="Max number of atomic claims per criterion during verification.",
    )
    ap.add_argument(
        "--verify-run-ablation",
        action="store_true",
        help="Run evidence ablation checks for verified criteria.",
    )
    ap.add_argument(
        "--verify-run-disagreement",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Run disagreement gate with a secondary critic model on risky cases. "
            "Default is auto (on in balanced mode, off otherwise)."
        ),
    )
    ap.add_argument(
        "--verify-disagreement-high-score-min",
        type=float,
        default=6.0,
        help="Minimum score to consider disagreement gating (risk heuristic).",
    )
    ap.add_argument(
        "--verify-disagreement-low-evidence-max",
        type=int,
        default=2,
        help="Maximum evidence count considered low for disagreement gating.",
    )
    ap.add_argument(
        "--verify-disagreement-min-stability",
        type=float,
        default=0.7,
        help="Trigger disagreement gating if ablation stability falls below this value.",
    )
    ap.add_argument(
        "--verify-disagreement-boundary-margin",
        type=float,
        default=0.5,
        help="Trigger disagreement gating for near-threshold cases within this margin.",
    )
    ap.add_argument(
        "--verify-unresolved-action",
        default="flag_only",
        choices=["flag_only", "cap"],
        help="Policy when disagreement is unresolved.",
    )
    ap.add_argument(
        "--verify-unresolved-cap-score",
        type=float,
        default=4.0,
        help="Cap score when --verify-unresolved-action=cap.",
    )
    ap.add_argument(
        "--critic-model",
        default="AUTO_SECONDARY",
        help="Disagreement critic model name, AUTO, or AUTO_SECONDARY.",
    )
    ap.add_argument(
        "--critic-host",
        default="",
        help="Optional host for disagreement critic (default: same as --host).",
    )
    ap.add_argument(
        "--critic-num-predict",
        type=int,
        default=2000,
        help="Token budget floor for disagreement critic generation.",
    )
    ap.add_argument(
        "--critic-timeout-sec",
        type=int,
        default=240,
        help="Timeout (seconds) for disagreement critic requests.",
    )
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

    w_sum = w_coverage + w_quality + w_evidence
    if w_sum <= 0:
        raise SystemExit("Error: score weights must sum to > 0")
    # Normalize so users can pass either fractions or raw ratios.
    w_coverage, w_quality, w_evidence = (
        w_coverage / w_sum,
        w_quality / w_sum,
        w_evidence / w_sum,
    )
    verification_flags = VerificationFlags.from_namespace(args)

    client = get_client_or_none(
        args.model,
        args.host,
        cache_dir,
        num_predict=args.num_predict,
        timeout_sec=args.llm_timeout_sec,
    )
    if client is not None:
        try:
            setattr(client, "verification_flags", verification_flags)
        except Exception:
            pass

    critic_client = None
    if client is not None and verification_flags.enabled and verification_flags.run_disagreement:
        try:
            critic_client = get_disagreement_client_or_none(
                primary_client=client,
                critic_model=args.critic_model,
                critic_host=args.critic_host,
                cache_dir=cache_dir,
                num_predict=args.critic_num_predict,
                timeout_sec=args.critic_timeout_sec,
            )
        except Exception:
            critic_client = None

    if client is not None:
        try:
            setattr(client, "disagreement_client", critic_client)
        except Exception:
            pass

    resolved_model = getattr(client, "cfg", None).model if client else args.model
    resolved_critic_model = (
        getattr(getattr(critic_client, "cfg", None), "model", None)
        if critic_client is not None
        else None
    )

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
            def _orcid_task() -> tuple[List[Dict[str, str]], Dict[str, Any]]:
                if args.skip_orcid:
                    return [], {}
                task_applicants = get_applicant_orcids(doc)
                task_orcid_team = calculate_team_metrics(
                    task_applicants,
                    orcid_max_works=args.orcid_max_works,
                    orcid_max_dois=args.orcid_max_dois,
                    orcid_workers=args.orcid_workers,
                    openalex_workers=args.openalex_workers,
                    openalex_sleep=args.openalex_sleep,
                )
                return task_applicants, task_orcid_team

            def _feature_task() -> tuple[Dict[str, Any], List[Dict[str, str]]]:
                return run_pipeline(
                    doc,
                    client=client,
                    enabled=enabled,
                    fail_fast=args.fail_fast,
                )

            # ORCID enrichment and feature extraction are independent and can run in parallel.
            with ThreadPoolExecutor(max_workers=2) as ex:
                fut_orcid = ex.submit(_orcid_task)
                fut_features = ex.submit(_feature_task)
                applicants, orcid_team = fut_orcid.result()
                features, errors = fut_features.result()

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
                    "verification": verification_flags.to_dict(),
                    "critic": {
                        "requested_model": args.critic_model,
                        "requested_host": args.critic_host or args.host,
                        "resolved_model": resolved_critic_model,
                        "enabled": bool(verification_flags.enabled and verification_flags.run_disagreement),
                        "num_predict_floor": args.critic_num_predict,
                        "timeout_sec": args.critic_timeout_sec,
                    },
                    "orcid": {
                        "skip_orcid": args.skip_orcid,
                        "orcid_max_works": args.orcid_max_works,
                        "orcid_max_dois": args.orcid_max_dois,
                        "orcid_workers": args.orcid_workers,
                        "openalex_workers": args.openalex_workers,
                        "openalex_sleep": args.openalex_sleep,
                    },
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
