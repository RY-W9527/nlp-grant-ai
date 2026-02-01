from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from feature_extractions.pipeline import list_available_extractors, run_pipeline


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def get_client_or_none(model: str, host: str, cache_dir: Optional[str]) -> Any:
    """
    Tries to import your Ollama client module.
    If it doesn't exist yet (or deps missing), returns None.
    """
    try:
        from feature_extractions.clients.ollama_client import OllamaClient, OllamaConfig  # type: ignore

        cfg = OllamaConfig(
            host=host,
            model=model,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            repeat_penalty=1.0,
            num_predict=900,
        )
        return OllamaClient(cfg, cache_dir=cache_dir)
    except Exception:
        return None


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()

    # Make input/output optional at parse-time; we enforce them only when needed.
    ap.add_argument("--input", default="", help="Input JSON file OR directory of *.json")
    ap.add_argument("--output", default="", help="Output directory")

    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--model", default="gemma3:12b")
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

            features, errors = run_pipeline(
                doc,
                client=client,
                enabled=enabled,
                fail_fast=args.fail_fast,
            )

            out = {
                "doc_id": doc_id,
                "source": {"input_json": str(fp)},
                "run_info": {
                    "ran_at_utc": utc_now_iso(),
                    "host": args.host,
                    "model": args.model,
                    "enabled": enabled or "ALL_REGISTERED",
                },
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
                    "run_info": {"ran_at_utc": utc_now_iso(), "model": args.model},
                    "error": str(e),
                },
            )
            print("ERROR on", fp.name, "-> wrote", err_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
