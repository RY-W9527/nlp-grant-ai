"""
Generate synthetic grant application feature data using LLM.

Reads real labeled examples from filtered_jsons in rotating batches,
uses LLM to generate 30 funded + 30 rejected synthetic results.

Strategy:
  - funded (9 real): each round feed 1 example, rotate through all 9
  - rejected (20 real): each round feed 3 examples, rotate through all 20
"""

import argparse
import json
import re
from pathlib import Path
from datetime import datetime, timezone

from feature_extractions.clients.ollama_client import OllamaClient, OllamaConfig

FEATURE_CATEGORIES = [
    "wpcc", "proposed_research", "application_form",
    "general", "training_development", "sites_support",
]


def load_examples(input_dir: Path) -> dict:
    """Load and split examples by funding_result."""
    examples = {0: [], 1: []}
    for fp in sorted(input_dir.glob("*.json")):
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            label = data.get("funding_result")
            if label in [0, 1]:
                examples[label].append(data)
        except Exception as e:
            print(f"Skip {fp.name}: {e}")
    return examples


def condense(example: dict) -> dict:
    """Condense an example for prompt (keep structure, shorten evidence)."""
    features = example.get("features", {})
    out = {}
    for cat, content in features.items():
        if cat == "orcid":
            out["orcid"] = {
                "available": content.get("available", True),
                "applicants": content.get("applicants", []),
                "team_metrics": content.get("team_metrics", {}),
            }
            continue
        if not isinstance(content, dict):
            continue
        out[cat] = {
            "criteria": [
                {
                    "name": c.get("name"),
                    "exists": c.get("exists"),
                    "quality": c.get("quality"),
                    "evidence_ids": c.get("evidence_ids", []),
                }
                for c in content.get("criteria", [])
            ],
            "overall": content.get("overall", {}),
        }
    return {
        "doc_id": example.get("doc_id"),
        "funding_result": example.get("funding_result"),
        "overall": example.get("overall", {}),
        "features": out,
    }


def full_example_for_prompt(example: dict) -> dict:
    """Return a full example for the prompt (as format reference)."""
    return {
        "doc_id": example.get("doc_id"),
        "funding_result": example.get("funding_result"),
        "overall": example.get("overall", {}),
        "features": example.get("features", {}),
        "errors": example.get("errors", []),
    }


def build_prompt_batch(batch: list, label: int) -> str:
    """Build prompt from a batch of real examples."""
    label_desc = "FUNDED (funding_result=1)" if label == 1 else "REJECTED (funding_result=0)"

    examples_text = ""
    for idx, ex in enumerate(batch, 1):
        if idx == 1:
            # First example: full format (uncondensed) as format reference
            full = full_example_for_prompt(ex)
            examples_text += f"\n--- REAL EXAMPLE {idx} [FULL FORMAT REFERENCE] (doc_id: {ex.get('doc_id', '?')}) ---\n"
            examples_text += json.dumps(full, indent=2)
        else:
            # Remaining examples: condensed (no evidence quotes) for pattern diversity
            condensed = condense(ex)
            examples_text += f"\n--- REAL EXAMPLE {idx} [condensed] (doc_id: {ex.get('doc_id', '?')}) ---\n"
            examples_text += json.dumps(condensed, indent=2)
        examples_text += "\n"

    return f"""You are a data augmentation tool for NIHR grant application analysis. Below are {len(batch)} real feature extraction result(s) from applications that were {label_desc}. Study the EXACT JSON structure from Example 1 (full format reference), then generate ONE NEW realistic example with funding_result={label}.

{examples_text}

RULES:
1. Output MUST follow the EXACT same JSON structure as Example 1 above
2. Output funding_result={label}
3. Required top-level keys: "doc_id", "funding_result", "overall", "features", "errors"
4. Required feature categories: "wpcc", "proposed_research", "application_form", "general", "training_development", "sites_support", "orcid"
5. Each category (except orcid) must have:
   - "criteria": list of criterion objects
   - "overall": dict with "exists_points", "quality_points", "total_items", "positive_items", "good_items"
6. Each criterion must have ALL these fields:
   - "name": string
   - "exists": "positive" or "negative"
   - "quality": "good", "bad", or "unknown"
   - "evidence_ids": list of strings (e.g. ["SEC_001", "WPCC_010"])
   - "evidence": list of objects, each with "section" (str), "id" (str), "quote" (str)
   - If exists="negative", evidence_ids and evidence should be empty lists
7. "proposed_research" overall additionally has "exists_score" and "quality_score" (float 0.0-1.0)
8. "orcid" must have: "available" (bool), "applicants" (list of {{"role": str, "name": str, "orcid": str}}), "team_metrics" (dict with numeric values like team_size, avg_citations, avg_h_index, etc.)
9. For label=1: mostly positive+good criteria, high overall scores, rich evidence
10. For label=0: more negative criteria, lower scores, weaker or missing evidence
11. Generate a DIFFERENT research topic from the examples (e.g. mental health, cancer, diabetes, stroke, maternal health, dementia, cardiovascular, respiratory, etc.)
12. "errors" should be an empty list: []
13. Top-level "overall" aggregates all category stats (sum of exists_points, quality_points, total_items, positive_items, good_items across all categories except orcid)
14. Output ONLY valid JSON, nothing else

{{"doc_id": "SYNTH_...", "funding_result": {label}, "overall": {{...}}, "features": {{...}}, "errors": []}}"""


def parse_json(text: str) -> dict:
    """Extract JSON object from LLM response."""
    match = re.search(r'\{[\s\S]*\}', text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return None


def validate_and_fix(data: dict, label: int) -> dict:
    """Validate and fix generated data to match real data structure exactly."""
    data.setdefault("overall", {})
    data.setdefault("features", {})
    data.setdefault("errors", [])

    features = data["features"]

    # Ensure all non-orcid categories exist with correct structure
    for cat in FEATURE_CATEGORIES:
        features.setdefault(cat, {"criteria": [], "overall": {}})
        cat_data = features[cat]
        cat_data.setdefault("criteria", [])
        cat_data.setdefault("overall", {})

        # Fix each criterion
        for c in cat_data["criteria"]:
            c.setdefault("name", "")
            c.setdefault("exists", "negative")
            c.setdefault("quality", "unknown")
            c.setdefault("evidence_ids", [])
            c.setdefault("evidence", [])
            # Ensure evidence entries have correct structure
            for ev in c["evidence"]:
                ev.setdefault("section", "DOCUMENT")
                ev.setdefault("id", "")
                ev.setdefault("quote", "")
            # If negative, clear evidence
            if c["exists"] == "negative":
                c["evidence_ids"] = []
                c["evidence"] = []
                c["quality"] = "unknown"

        # Recompute category overall from criteria
        criteria = cat_data["criteria"]
        positive = sum(1 for c in criteria if c.get("exists") == "positive")
        good = sum(1 for c in criteria if c.get("quality") == "good")
        total = len(criteria)

        cat_data["overall"]["total_items"] = total
        cat_data["overall"]["positive_items"] = positive
        cat_data["overall"]["good_items"] = good
        cat_data["overall"]["exists_points"] = positive
        cat_data["overall"]["quality_points"] = good

        # proposed_research has extra score fields
        if cat == "proposed_research":
            cat_data["overall"]["exists_score"] = 1.0 if total == 0 else round(positive / total, 2)
            cat_data["overall"]["quality_score"] = 1.0 if total == 0 else round(good / total, 2)

    # Ensure orcid structure
    features.setdefault("orcid", {})
    orcid = features["orcid"]
    orcid.setdefault("available", True)
    orcid.setdefault("applicants", [])
    orcid.setdefault("team_metrics", {})
    for app in orcid["applicants"]:
        app.setdefault("role", "Lead")
        app.setdefault("name", "")
        app.setdefault("orcid", "")

    # Recompute top-level overall as aggregation of all categories
    agg = {"exists_points": 0, "quality_points": 0, "total_items": 0, "positive_items": 0, "good_items": 0}
    for cat in FEATURE_CATEGORIES:
        cat_overall = features[cat].get("overall", {})
        for key in agg:
            agg[key] += cat_overall.get(key, 0)
    data["overall"] = agg

    return data


def generate_one(client: OllamaClient, batch: list, label: int, doc_id: str) -> dict:
    """Generate one synthetic example from a batch of real examples."""
    prompt = build_prompt_batch(batch, label)
    response = client.generate(prompt)
    parsed = parse_json(response)

    if parsed is None:
        raise ValueError("Failed to parse LLM JSON response")

    # Set metadata
    parsed["doc_id"] = doc_id
    parsed["funding_result"] = label
    parsed["source"] = {"generated": True, "template_count": len(batch)}
    parsed["run_info"] = {
        "ran_at_utc": datetime.now(timezone.utc).isoformat(),
        "type": "synthetic",
    }

    # Validate and fix structure to match real data
    parsed = validate_and_fix(parsed, label)

    return parsed


def get_rotating_batch(pool: list, index: int, batch_size: int) -> list:
    """Get a batch of examples by rotating through the pool."""
    n = len(pool)
    batch = []
    for j in range(batch_size):
        batch.append(pool[(index * batch_size + j) % n])
    return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to filtered_jsons directory")
    ap.add_argument("--output", required=True, help="Output directory")
    ap.add_argument("--target", type=int, default=30, help="Target count per class")
    ap.add_argument("--batch-funded", type=int, default=1, help="Examples per prompt for funded")
    ap.add_argument("--batch-rejected", type=int, default=3, help="Examples per prompt for rejected")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--model", default="qwen2.5:14b")
    ap.add_argument("--cache-dir", default="")
    args = ap.parse_args()

    in_dir = Path(args.input).resolve()
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load real examples as templates
    examples = load_examples(in_dir)
    print(f"Templates: {len(examples[0])} rejected, {len(examples[1])} funded")
    print(f"Batch size: funded={args.batch_funded}, rejected={args.batch_rejected}")
    print(f"Will generate: {args.target} rejected + {args.target} funded = {args.target * 2} total")

    # Init client
    cfg = OllamaConfig(
        host=args.host,
        model=args.model,
        temperature=0.7,
        top_p=0.9,
        top_k=40,
        repeat_penalty=1.1,
        num_predict=4096,
    )
    client = OllamaClient(cfg, cache_dir=args.cache_dir or None)

    batch_sizes = {0: args.batch_rejected, 1: args.batch_funded}

    # Generate synthetic
    for label in [0, 1]:
        tag = "funded" if label == 1 else "rejected"
        pool = examples[label]
        bs = batch_sizes[label]

        if not pool:
            print(f"No templates for {tag}, skipping")
            continue

        print(f"\n=== Generating {args.target} {tag} (batch_size={bs}, pool={len(pool)}) ===")

        for i in range(args.target):
            doc_id = f"SYNTH_{tag}_{i+1:03d}"
            batch = get_rotating_batch(pool, i, bs)
            template_ids = [ex.get("doc_id", "?") for ex in batch]

            print(f"[{i+1}/{args.target}] {doc_id}  <- templates: {template_ids}")
            try:
                result = generate_one(client, batch, label, doc_id)
                fp = out_dir / f"{doc_id}.features.json"
                fp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"  OK -> {fp.name}")
            except Exception as e:
                print(f"  FAILED: {e}")

    # Summary
    counts = {0: 0, 1: 0}
    for fp in out_dir.glob("*.json"):
        try:
            d = json.loads(fp.read_text())
            r = d.get("funding_result")
            if r in [0, 1]:
                counts[r] += 1
        except Exception:
            pass
    print(f"\nDone: {counts[0]} rejected + {counts[1]} funded = {sum(counts.values())} total")


if __name__ == "__main__":
    main()
