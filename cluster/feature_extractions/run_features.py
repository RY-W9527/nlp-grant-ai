from __future__ import annotations

import argparse
import json
import re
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


def calculate_team_metrics(applicants: List[Dict[str, str]]) -> Dict[str, Any]:
    """Calculate academic features for all members and compute team mean scores."""
    if not applicants or not ORCID_AVAILABLE:
        return {}

    all_stats = []
    for app in applicants:
        try:
            profile = fetch_orcid_profile(app["orcid"])
            dois = [w["doi"] for w in profile.get("works", []) if w.get("doi")]
            dois = list(dict.fromkeys(dois))
            doi2citedby = openalex_cited_by_for_dois(dois) if dois else None
            f = compute_features(profile, doi2citedby=doi2citedby)
            all_stats.append(
                {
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
            )
        except Exception:
            continue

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


def get_client_or_none(model: str, host: str, cache_dir: Optional[str]) -> Any:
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
        num_predict=900,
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
                num_predict=900,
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
        "--enabled",
        default="",
        help="Comma-separated extractor names to run (default: all registered)",
    )
    ap.add_argument("--fail-fast", action="store_true")
    ap.add_argument("--list", action="store_true", help="List importable extractors and exit")

    return ap.parse_args()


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

    client = get_client_or_none(args.model, args.host, cache_dir)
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
            applicants = get_applicant_orcids(doc)
            orcid_team = calculate_team_metrics(applicants)

            features, errors = run_pipeline(
                doc,
                client=client,
                enabled=enabled,
                fail_fast=args.fail_fast,
            )

            # Compute global overall scores across all criteria lists in features.
            def _collect_criteria_items(node: Any) -> List[Dict[str, Any]]:
                items: List[Dict[str, Any]] = []
                if isinstance(node, dict):
                    crit = node.get("criteria")
                    if isinstance(crit, list):
                        for it in crit:
                            if isinstance(it, dict):
                                items.append(it)
                    for v in node.values():
                        items.extend(_collect_criteria_items(v))
                elif isinstance(node, list):
                    for v in node:
                        items.extend(_collect_criteria_items(v))
                return items

            all_items = _collect_criteria_items(features)
            total = len(all_items)
            positive = sum(1 for it in all_items if it.get("exists") == "positive")
            good = sum(1 for it in all_items if it.get("quality") == "good" and it.get("exists") == "positive")

            overall = {
                "exists_points": positive,
                "quality_points": good,
                "total_items": total,
                "positive_items": positive,
                "good_items": good,
            }

            features["orcid"] = {
                "available": ORCID_AVAILABLE,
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
                    "enabled": enabled or "ALL_REGISTERED",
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
