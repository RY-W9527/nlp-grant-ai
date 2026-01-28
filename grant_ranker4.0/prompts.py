# prompts.py

# -----------------------------------------------------------------------------
# System Prompt: 设定角色和核心规则
# -----------------------------------------------------------------------------
SYSTEM_RULES = r"""
You are an expert grant reviewer using logic and reasoning to evaluate research proposals.
Your task is to analyze the provided text and extract specific structured features.

CRITICAL RULES:
1. **Reason First**: You must explain your reasoning field by field before giving a score.
2. **Be Skeptical**: Do not assume the research is good. Look for logical gaps.
3. **Strict JSON**: After your reasoning, output a valid JSON object inside a code block ```json ... ```.
4. **No Hallucinations**: Only use the text provided. If information is missing, mark it as missing.
"""

# -----------------------------------------------------------------------------
# Input Template: 将 JSON 中的不同字段组合成一段连贯的 Context
# -----------------------------------------------------------------------------
# 这里的 {context_block} 会由 pipeline 填入
EVALUATION_PROMPT = r"""
Analyze the following Grant Application text. It contains the Abstract, Plain English Summary, and detailed Methods/Community plans.

TEXT TO ANALYZE:
<<<<
{context_block}
>>>>

---

YOUR TASK:
Assess the application based on the following 4 criteria.

### Criteria 1: Alignment of Aims and Methods (Logic Check)
- **Goal**: Does the methodology directly answer the specific research questions?
- **Logic**: Identify the stated Aims. Identify the proposed Methods. Are they a match?
- **Score (1-5)**:
  - 1: Disconnected (Methods do not address Aims).
  - 3: Partial (Some aims addressed, others vague).
  - 5: Excellent (Every aim has a specific, robust method).

### Criteria 2: Clarity of "Knowledge Gap" (Context)
- **Goal**: Does the applicant clearly state *why* this research is needed now?
- **Signal**: Look for words like "However", "remains unclear", "little is known".
- **Status**: "None" (No gap mentioned), "Vague" (General statement), "Specific" (Clear identification of what is missing).

### Criteria 3: PPI (Patient/Public Involvement) Level
- **Goal**: How involved are the patients/public?
- **Level**:
  - 0: None mentioned.
  - 1: Participants (Only used as subjects).
  - 2: Consultation (Asked for opinions).
  - 3: Co-design/Partnership (Involved in decision making/steering).

### Criteria 4: Plain English Summary (PES) Accessibility
- **Goal**: Is the summary jargon-free?
- **Score (0-10)**: 0 = unintelligible jargon, 10 = perfect for a layperson.

---

### REQUIRED OUTPUT FORMAT
Reflect on each criterion in the "reasoning" fields. Then assign the score.

```json
{
  "aim_method_alignment": {
    "aims_identified": "List the main aims found...",
    "methods_identified": "List the main methods found...",
    "reasoning": "Explain if the methods differ from the aims...",
    "score": 0
  },
  "knowledge_gap": {
    "gap_quote": "Quote the sentence describing the gap (if any)...",
    "status": "None | Vague | Specific"
  },
  "ppi_integration": {
    "evidence": "Quote specific PPI activities...",
    "level": 0
  },
  "pes_readability": {
    "jargon_examples": ["list", "of", "jargon"],
    "score": 0
  }
}
"""
