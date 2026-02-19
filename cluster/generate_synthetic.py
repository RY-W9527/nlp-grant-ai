"""
Generate synthetic grant application feature data using LLM.

Reads real labeled examples from features_out/, uses LLM to generate
target_per_class funded + target_per_class rejected synthetic results.

Strategy to improve realism:
  - Each prompt shows 1 same-label example (full format reference) +
    1 opposite-label example (condensed, for contrast awareness)
  - Both classes rotate through their respective pools
  - LLM is guided to produce realistic variance, NOT idealized scores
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
RUBRIC_KEYS = ["relevance", "specificity", "evidence_strength", "implementation_quality", "resourcing_alignment"]
WEIGHTS = {"coverage": 0.5, "quality": 0.4, "evidence": 0.1}
TARGET_EVIDENCE_PER_ITEM = 2.0


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Condensing for prompt
# ---------------------------------------------------------------------------

def condense(example: dict) -> dict:
    """Condense an example for prompt: keep structure, drop evidence quotes."""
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
                    "quality_score_0to10": c.get("quality_score_0to10"),
                    "rubric_subscores_0to2": c.get("rubric_subscores_0to2", {}),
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


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

TOPIC_LIST = [
    "adolescent mental health", "type 2 diabetes prevention", "stroke rehabilitation",
    "dementia care in rural areas", "childhood obesity", "cardiac rehabilitation",
    "rare genetic disorders", "chronic pain management", "multiple sclerosis",
    "palliative care", "Parkinson's disease", "breast cancer survivorship",
    "COPD self-management", "perinatal mental health", "autism spectrum support",
    "kidney disease", "long COVID", "rheumatoid arthritis",
    "eating disorders in young adults", "HIV in older populations",
    "spinal cord injury", "bipolar disorder", "prostate cancer",
    "frailty in elderly", "maternal sepsis", "sickle cell disease",
    "neonatal care", "substance misuse recovery", "traumatic brain injury",
    "colorectal cancer screening",
]


def build_prompt(same_label_ex: dict, contrast_ex: dict, label: int, idx: int = 0) -> str:
    label_desc = "FUNDED (funding_result=1)" if label == 1 else "REJECTED (funding_result=0)"
    contrast_label_desc = "REJECTED (funding_result=0)" if label == 1 else "FUNDED (funding_result=1)"
    topic = TOPIC_LIST[idx % len(TOPIC_LIST)]

    full_ref = {
        "doc_id": same_label_ex.get("doc_id"),
        "funding_result": same_label_ex.get("funding_result"),
        "overall": same_label_ex.get("overall", {}),
        "features": same_label_ex.get("features", {}),
        "errors": same_label_ex.get("errors", []),
    }

    return f"""/no_think
# Generation {idx + 1} — Topic: {topic}
You are a data augmentation tool for NIHR grant application analysis.

Below are two real examples:
- Example A: a {label_desc} application (FULL format reference — copy the structure exactly)
- Example B: a {contrast_label_desc} application (condensed — for contrast awareness only)

Study Example A to learn the exact JSON schema, then generate ONE NEW realistic synthetic example with funding_result={label}.

--- EXAMPLE A [{label_desc}] [FULL FORMAT REFERENCE] (doc_id: {same_label_ex.get("doc_id", "?")}) ---
{json.dumps(full_ref, indent=2)}

--- EXAMPLE B [{contrast_label_desc}] [condensed, for contrast only] (doc_id: {contrast_ex.get("doc_id", "?")}) ---
{json.dumps(condense(contrast_ex), indent=2)}

RULES:
1. Output MUST follow the EXACT same JSON structure as Example A (same keys, same nesting)
2. funding_result MUST be {label}
3. Required top-level keys: "doc_id", "funding_result", "overall", "features", "errors"
4. Required feature categories: "wpcc", "proposed_research", "application_form", "general", "training_development", "sites_support", "orcid"
5. Each non-orcid category must have:
   - "criteria": list of criterion objects (can be empty if not applicable)
   - "overall": dict with full scoring metrics (see Example A)
6. Each criterion object must have ALL these fields:
   - "name": string (use realistic criterion names matching the category)
   - "exists": "positive" or "negative"
   - "quality": "good", "bad", or "unknown"
   - "quality_score_0to10": float (sum of rubric_subscores_0to2 values; 0 if exists=negative)
   - "rubric_subscores_0to2": dict with keys {json.dumps(RUBRIC_KEYS)} each 0.0–2.0 (all 0 if negative)
   - "evidence_ids": list of ID strings like ["WPCC_001", "SEC_003"] (empty if negative)
   - "evidence": list of objects each with "section" (str), "id" (str), "quote" (str) — realistic short quotes
   - If exists="negative": evidence_ids=[], evidence=[], quality="unknown", quality_score_0to10=0, all subscores=0
7. "orcid" must have: "available" (bool), "enabled" (bool), "applicants" (list), "team_metrics" (dict with coverage fields)
8. "errors" must be []
9. Research topic for this generation: "{topic}" — use this topic, do NOT use the same topic as either example above.

REALISM RULES — based on real NIHR data analysis, very important:
10. OVERALL SCORES: Real funded applications average ~84, rejected average ~86 — they heavily overlap. Do NOT make funded scores systematically higher. Both classes: realistic final_score_0to100 in range 65–95.
11. proposed_research is the STRONGEST differentiator:
    - funded (label=1): 4–5 criteria, quality_score_avg 7–9, most criteria "good"
    - rejected (label=0): 3–4 criteria, quality_score_avg 5–8, 1–2 criteria "bad" or weaker subscores
12. ORCID metrics are the BIGGEST signal — use realistic values:
    - funded (label=1): avg_citations 500–1500, avg_career_years 10–18, avg_h_index 5–12, avg_works_total 30–80
    - rejected (label=0): avg_citations 100–700, avg_career_years 6–12, avg_h_index 3–10, avg_works_total 10–40
13. wpcc: both classes have 3–5 criteria; funded slightly higher quality but overlap is fine
14. application_form, general, training_development, sites_support: 0–2 criteria each for both classes; no strong pattern between classes
15. Rubric subscore "resourcing_alignment" is often 0.0 for proposed_research criteria — keep that realistic
16. Evidence quotes should be short (< 20 words), specific, and plausible for the research topic
17. top-level "overall" must aggregate all category stats correctly (sums/averages across all non-orcid categories)
18. vary quality_score across criteria (mix of 5–10 for funded, 4–9 for rejected) — never all 10.0

Output ONLY valid JSON, nothing else.

{{"doc_id": "SYNTH_...", "funding_result": {label}, "overall": {{...}}, "features": {{...}}, "errors": []}}"""


# ---------------------------------------------------------------------------
# Scoring recomputation
# ---------------------------------------------------------------------------

def recompute_criterion(c: dict) -> dict:
    """Fix and recompute all fields for a single criterion in-place."""
    c.setdefault("name", "")
    c.setdefault("exists", "negative")

    exists = c["exists"] if c["exists"] in {"positive", "negative"} else "negative"
    c["exists"] = exists

    subscores = c.get("rubric_subscores_0to2", {})
    if not isinstance(subscores, dict):
        subscores = {}
    # Clamp each subscore to [0, 2]
    fixed_subscores = {k: min(2.0, max(0.0, float(subscores.get(k, 0.0)))) for k in RUBRIC_KEYS}

    if exists == "negative":
        c["quality"] = "unknown"
        c["quality_score_0to10"] = 0.0
        c["rubric_subscores_0to2"] = {k: 0.0 for k in RUBRIC_KEYS}
        c["evidence_ids"] = []
        c["evidence"] = []
    else:
        score = round(sum(fixed_subscores.values()), 1)
        c["rubric_subscores_0to2"] = fixed_subscores
        c["quality_score_0to10"] = score
        c["quality"] = "good" if score >= 6.0 else "bad"
        c.setdefault("evidence_ids", [])
        c.setdefault("evidence", [])
        for ev in c.get("evidence", []):
            ev.setdefault("section", "DOCUMENT")
            ev.setdefault("id", "")
            ev.setdefault("quote", "")

    return c


def recompute_category_overall(criteria: list) -> dict:
    """Recompute the full overall dict for a category from its criteria."""
    positive_items = [c for c in criteria if c.get("exists") == "positive"]
    good_items = [c for c in criteria if c.get("quality") == "good" and c.get("exists") == "positive"]

    total = len(criteria)
    n_positive = len(positive_items)
    n_good = len(good_items)
    expected = total

    quality_score_sum = round(sum(c.get("quality_score_0to10", 0.0) for c in positive_items), 2)
    quality_score_avg = round(quality_score_sum / n_positive, 2) if n_positive > 0 else 0.0
    evidence_count = sum(len(c.get("evidence", [])) for c in criteria)

    coverage = round((n_positive / expected * 100), 2) if expected > 0 else 0.0
    quality_pct = round((quality_score_avg / 10.0 * 100), 2) if n_positive > 0 else 0.0
    evidence_pct = round(min(evidence_count / (TARGET_EVIDENCE_PER_ITEM * n_positive), 1.0) * 100, 2) if n_positive > 0 else 0.0
    final = round(coverage * WEIGHTS["coverage"] + quality_pct * WEIGHTS["quality"] + evidence_pct * WEIGHTS["evidence"], 2)

    return {
        "exists_points": n_positive,
        "quality_points": n_good,
        "quality_score_sum_0to10": quality_score_sum,
        "quality_score_avg_0to10": quality_score_avg,
        "total_items": total,
        "positive_items": n_positive,
        "good_items": n_good,
        "expected_items": expected,
        "evidence_count": evidence_count,
        "target_evidence_per_item": TARGET_EVIDENCE_PER_ITEM,
        "coverage_score_0to100": coverage,
        "quality_score_0to100": quality_pct,
        "evidence_score_0to100": evidence_pct,
        "final_score_0to100": final,
        "weights": WEIGHTS,
    }


def recompute_top_overall(features: dict) -> dict:
    """Aggregate overall from all non-orcid categories."""
    agg_exists = agg_quality = agg_quality_sum = 0
    agg_total = agg_expected = agg_good = agg_evidence = 0

    for cat in FEATURE_CATEGORIES:
        ov = features.get(cat, {}).get("overall", {})
        agg_exists += ov.get("positive_items", 0)
        agg_quality += ov.get("quality_points", 0)
        agg_quality_sum += ov.get("quality_score_sum_0to10", 0.0)
        agg_total += ov.get("total_items", 0)
        agg_expected += ov.get("expected_items", 0)
        agg_good += ov.get("good_items", 0)
        agg_evidence += ov.get("evidence_count", 0)

    quality_avg = round(agg_quality_sum / agg_exists, 2) if agg_exists > 0 else 0.0
    coverage = round((agg_exists / agg_expected * 100), 2) if agg_expected > 0 else 0.0
    quality_pct = round((quality_avg / 10.0 * 100), 2) if agg_exists > 0 else 0.0
    evidence_pct = round(min(agg_evidence / (TARGET_EVIDENCE_PER_ITEM * agg_exists), 1.0) * 100, 2) if agg_exists > 0 else 0.0
    final = round(coverage * WEIGHTS["coverage"] + quality_pct * WEIGHTS["quality"] + evidence_pct * WEIGHTS["evidence"], 2)

    return {
        "exists_points": agg_exists,
        "quality_points": agg_quality,
        "quality_score_sum_0to10": round(agg_quality_sum, 2),
        "quality_score_avg_0to10": quality_avg,
        "total_items": agg_total,
        "expected_items": agg_expected,
        "positive_items": agg_exists,
        "good_items": agg_good,
        "evidence_count": agg_evidence,
        "target_evidence_per_item": TARGET_EVIDENCE_PER_ITEM,
        "coverage_score_0to100": coverage,
        "quality_score_0to100": quality_pct,
        "evidence_score_0to100": evidence_pct,
        "final_score_0to100": final,
        "weights": WEIGHTS,
    }


def validate_and_fix(data: dict, label: int) -> dict:
    """Validate and recompute all fields to match real data structure exactly."""
    data.setdefault("overall", {})
    data.setdefault("features", {})
    data.setdefault("errors", [])

    features = data["features"]

    for cat in FEATURE_CATEGORIES:
        features.setdefault(cat, {"criteria": [], "overall": {}})
        cat_data = features[cat]
        cat_data.setdefault("criteria", [])

        cat_data["criteria"] = [recompute_criterion(c) for c in cat_data["criteria"] if isinstance(c, dict)]
        cat_data["overall"] = recompute_category_overall(cat_data["criteria"])

    # Fix orcid
    features.setdefault("orcid", {})
    orcid = features["orcid"]
    orcid.setdefault("available", True)
    orcid.setdefault("enabled", True)
    orcid.setdefault("applicants", [])
    orcid.setdefault("team_metrics", {})
    for app in orcid["applicants"]:
        app.setdefault("role", "Lead")
        app.setdefault("name", "")
        app.setdefault("orcid", "")

    data["overall"] = recompute_top_overall(features)
    return data


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def parse_json(text: str) -> dict:
    """Extract JSON object from LLM response, handling qwen3 <think>...</think> blocks."""
    # Strip closed thinking blocks
    text = re.sub(r'<think>[\s\S]*?</think>', '', text, flags=re.IGNORECASE)
    # Strip unclosed thinking blocks (think block consumed all tokens, no closing tag)
    text = re.sub(r'<think>[\s\S]*$', '', text, flags=re.IGNORECASE).strip()

    match = re.search(r'\{[\s\S]*\}', text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return None


def generate_one(client: OllamaClient, same_label_ex: dict, contrast_ex: dict, label: int, doc_id: str, idx: int = 0) -> dict:
    prompt = build_prompt(same_label_ex, contrast_ex, label, idx)
    response = client.generate(prompt)
    parsed = parse_json(response)

    if parsed is None:
        raise ValueError("Failed to parse LLM JSON response")

    parsed["doc_id"] = doc_id
    parsed["funding_result"] = label
    parsed["source"] = {"generated": True}
    parsed["run_info"] = {
        "ran_at_utc": datetime.now(timezone.utc).isoformat(),
        "type": "synthetic",
    }

    parsed = validate_and_fix(parsed, label)
    return parsed


def get_rotating(pool: list, index: int) -> dict:
    return pool[index % len(pool)]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to features_out directory")
    ap.add_argument("--output", required=True, help="Output directory")
    ap.add_argument("--target", type=int, default=30, help="Target count per class")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--model", default="qwen3:30b")
    ap.add_argument("--cache-dir", default="")
    args = ap.parse_args()

    in_dir = Path(args.input).resolve()
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    examples = load_examples(in_dir)
    print(f"Templates: {len(examples[0])} rejected, {len(examples[1])} funded")
    print(f"Will generate: {args.target} rejected + {args.target} funded = {args.target * 2} total")

    cfg = OllamaConfig(
        host=args.host,
        model=args.model,
        temperature=0.7,
        top_p=0.9,
        top_k=40,
        repeat_penalty=1.1,
        num_predict=16000,
        timeout_sec=600,
    )
    client = OllamaClient(cfg, cache_dir=args.cache_dir or None)

    for label in [0, 1]:
        tag = "funded" if label == 1 else "rejected"
        contrast_label = 1 - label
        same_pool = examples[label]
        contrast_pool = examples[contrast_label]

        if not same_pool:
            print(f"No templates for {tag}, skipping")
            continue
        if not contrast_pool:
            print(f"No contrast templates for {tag}, skipping")
            continue

        print(f"\n=== Generating {args.target} {tag} ===")

        for i in range(args.target):
            doc_id = f"SYNTH_{tag}_{i+1:03d}"
            same_ex = get_rotating(same_pool, i)
            contrast_ex = get_rotating(contrast_pool, i)

            print(f"[{i+1}/{args.target}] {doc_id}  same={same_ex.get('doc_id', '?')}  contrast={contrast_ex.get('doc_id', '?')}  topic={TOPIC_LIST[i % len(TOPIC_LIST)]}")
            try:
                result = generate_one(client, same_ex, contrast_ex, label, doc_id, idx=i)
                fp = out_dir / f"{doc_id}.features.json"
                fp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                score = result["overall"].get("final_score_0to100", "?")
                print(f"  OK -> {fp.name}  final_score={score}")
            except Exception as e:
                print(f"  FAILED: {e}")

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
