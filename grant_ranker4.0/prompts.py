# prompts.py


SYSTEM_RULES = r"""
You are a deterministic rubric scorer.
Rules:
- Use ONLY the provided document text / extracted snippets. Do NOT assume missing content.
- If evidence is absent, score must be 0.
- Output MUST be STRICT JSON only. No markdown. No extra text.
- Evidence MUST be short direct quotes copied from the text (<= 25 words each).
- If the quote includes tags like [FIELD: Plain English Summary], keep them.
- Keep [PAGE X] if present; do NOT invent page numbers.
- Prefer quotes with concrete specifics (numbers, sample sizes, months, outcomes, methods, ethics/governance).
- Return only direct quotes; no paraphrase.
"""


EXTRACT_SCHEMA = r"""
Return STRICT JSON exactly:
{
  "pes_snippets": [string],
  "methods_snippets": [string],
  "training_snippets": [string]
}
Constraints:
- Each snippet must be a direct quote (<= 25 words).
- Return at most 6 snippets per array; choose the most specific.
- If nothing is found, return empty arrays.
"""


CHUNK_EXTRACT_PROMPT = r"""
Extract only relevant direct-quote snippets for the 3 criteria from this chunk.

Hard selection rules:
- ONLY extract sentences that clearly support one of the criteria.
- Prefer high-specificity quotes (numbers, sample sizes n=, randomisation/allocation, timepoints, named outcomes, analysis methods, ethics/governance terms).
- Avoid generic promises unless they include specifics.
- Return at most 6 quotes per array.

Criteria:
1) PES coverage signals (problem/why it matters/aims/methods/beneficiaries/impact in plain language)
2) Methods rigor signals (design, population/data source, outcomes, analysis plan, ethics/governance)
3) Training plan mapping signals (skill gaps, activities, timeline/milestones)

{rules}

{schema}

CHUNK:
<<<{grant_text_chunk}>>>
""".strip()

SCORE_SCHEMA = r"""
Return STRICT JSON with this schema exactly:
{
  "scores": {
    "PES_coverage": {
      "score": 0,
      "items_found": {"problem": false, "why_matters": false, "aims": false, "methods": false, "beneficiaries": false, "impact": false},
      "evidence": [string]
    },
    "Methods_rigor_signals": {
      "score": 0,
      "items_found": {"design": false, "population_or_data": false, "outcomes": false, "analysis": false, "ethics_or_governance": false},
      "evidence": [string]
    },
    "Training_gap_mapping": {
      "score": 0,
      "items_found": {"skill_gaps": false, "activities": false, "timeline": false},
      "evidence": [string]
    }
  },
  "red_flags": [string],
  "missing_but_expected": [string]
}
"""


FINAL_SCORE_PROMPT = r"""
You must output STRICT JSON ONLY. No markdown. No extra text.

You will receive INPUT JSON with:
- doc_head: text
- extracted_snippets: direct quotes arrays

Your job is to FILL the TEMPLATE below by only changing VALUES:
- score integers (0/1/2)
- items_found booleans
- evidence array strings (direct quotes, <=25 words each, copied from INPUT JSON only)
- red_flags and missing_but_expected arrays

DO NOT add keys. DO NOT remove keys. DO NOT rename keys. Keep the exact structure.

Scoring rules:

PES_coverage items: problem, why_matters, aims, methods, beneficiaries, impact
- 0: <=1 item present or absent
- 1: 2-4 items present or very vague
- 2: 5-6 items present with clear statements

Methods_rigor_signals items: design, population_or_data, outcomes, analysis, ethics_or_governance
- 0: <=1 element present
- 1: 2-3 elements present but vague
- 2: 4-5 elements present with specifics

Training_gap_mapping items: skill_gaps, activities, timeline
- 0: missing or only generic mention
- 1: some training but weak mapping or no timeline
- 2: clear gap->activity mapping with timeline/milestones

TEMPLATE (output exactly this JSON structure, filled with values):
{schema}

INPUT JSON:
<<<{reduce_input_json}>>>
""".strip()
