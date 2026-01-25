# pipeline.py
import argparse
import json
import re
from typing import List, Dict, Any, Optional

import requests
from pypdf import PdfReader
from tqdm import tqdm
from pathlib import Path

from prompts import (
    SYSTEM_RULES,
    EXTRACT_SCHEMA,
    CHUNK_EXTRACT_PROMPT,
    SCORE_SCHEMA,
    FINAL_SCORE_PROMPT,
)

OLLAMA_URL = "http://localhost:11434/api/generate"


JSON_REPAIR_PROMPT = (
    "You are a JSON repair tool.\n"
    "Task: Convert the INPUT into STRICT JSON only.\n"
    "Rules:\n"
    "- Output MUST be valid JSON (no markdown, no commentary).\n"
    "- Preserve keys and values if possible.\n"
    "- If multiple JSON objects exist, return the one that best matches expected keys.\n"
    "- If you cannot recover, output {}.\n"
    "Expected keys are either:\n"
    "- pes_snippets, methods_snippets, training_snippets\n"
    "- scores, red_flags, missing_but_expected\n"
    "\n"
    "INPUT:\n"
    "<<<__BAD_TEXT__>>>\n"
)

# -----------------------------
# Input loaders
# -----------------------------
def extract_pdf_text(pdf_path: str) -> str:
    # guard: detect JSON mistakenly passed as PDF
    with open(pdf_path, "rb") as f:
        head = f.read(16).lstrip()
    if head.startswith(b"{") or head.startswith(b"["):
        raise RuntimeError(
            f"File does NOT look like a PDF. It starts with {head[:10]!r}. "
            f"You likely passed a JSON file to --pdf.\n"
            f"Use: --json {pdf_path}"
        )
    if not head.startswith(b"%PDF"):
        raise RuntimeError(
            f"File does NOT look like a PDF (missing %PDF header). First bytes: {head[:10]!r}\n"
            f"Path: {pdf_path}"
        )

    reader = PdfReader(pdf_path)
    parts = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if text:
            parts.append(f"\n\n[PAGE {i+1}]\n{text}")
    return "\n".join(parts).strip()



def extract_json_text(json_path: str) -> str:
    """
    Expecting structure like:
    {
      "APPLICATION DETAILS": {
        "Scientific Abstract": "...",
        "Plain English Summary": "...",
        ...
      }
    }
    We will convert it into clean tagged text:
    [FIELD: Scientific Abstract]
    ...
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Robustly locate application details
    details = None
    if isinstance(data, dict):
        if "APPLICATION DETAILS" in data and isinstance(data["APPLICATION DETAILS"], dict):
            details = data["APPLICATION DETAILS"]
        else:
            # fallback: find first dict that contains likely keys
            for v in data.values():
                if isinstance(v, dict) and any(k in v for k in ["Scientific Abstract", "Plain English Summary"]):
                    details = v
                    break
    if details is None:
        raise RuntimeError("JSON format not recognized: cannot find APPLICATION DETAILS block.")

    # Stable field ordering (important for determinism)
    preferred_order = [
        "Scientific Abstract",
        "Plain English Summary",
        "Changes from Previous Stage",
        "Working with People and Communities Summary",
    ]
    # Add any other fields (sorted) after preferred ones
    remaining = sorted([k for k in details.keys() if k not in preferred_order])
    fields = [k for k in preferred_order if k in details] + remaining

    parts = []
    for k in fields:
        v = details.get(k, "")
        if not isinstance(v, str):
            continue
        txt = v.strip()
        if not txt:
            continue
        txt = re.sub(r"[ \t]+", " ", txt)
        txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
        parts.append(f"\n\n[FIELD: {k}]\n{txt}")

    out = "\n".join(parts).strip()
    if not out:
        raise RuntimeError("JSON loaded but produced empty text (fields missing or empty).")
    return out


def load_text_file(path: Optional[str]) -> str:
    if not path:
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


# -----------------------------
# Chunking + LLM calls
# -----------------------------
def stable_chunk(text: str, max_chars: int = 12000, overlap: int = 600) -> List[str]:
    """
    Deterministic character chunking.
    JSON text is usually clean -> can use larger max_chars to reduce chunk count.
    """
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        chunks.append(text[start:end])
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks


def ollama_generate(
    model: str,
    prompt: str,
    *,
    seed: int = 42,
    temperature: float = 0.0,
    top_k: int = 1,
    top_p: float = 1.0,
    repeat_penalty: float = 1.0,
    num_ctx: int = 4096,
    num_predict: int = 900,
    timeout: int = 600,
) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "seed": seed,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "repeat_penalty": repeat_penalty,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
    }
    r = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    return (data.get("response") or "").strip()


def _try_parse_json(text: str) -> Optional[Dict[str, Any]]:
    text = (text or "").strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    return None


def _extract_json_candidates(text: str) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    cands = []
    m_long = re.search(r"\{.*\}", text, flags=re.S)
    if m_long:
        cands.append(m_long.group(0))
    cands.extend(re.findall(r"\{.*?\}", text, flags=re.S))
    seen = set()
    out = []
    for c in cands:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def safe_parse_json(
    s: str,
    *,
    model: Optional[str] = None,
    seed: int = 42,
    expect_keys: Optional[List[str]] = None,
    save_raw_path: Optional[str] = None,
) -> Dict[str, Any]:
    s = (s or "").strip()

    # if save_raw_path:
    #     with open(save_raw_path, "a", encoding="utf-8") as f:
    #         f.write("\n\n==== RAW RESPONSE ====\n")
    #         f.write(s)

    obj = _try_parse_json(s)
    if obj is not None:
        return obj

    best: Optional[Dict[str, Any]] = None
    for cand in _extract_json_candidates(s):
        obj2 = _try_parse_json(cand)
        if obj2 is None:
            continue
        if not expect_keys:
            return obj2
        if all(k in obj2 for k in expect_keys):
            return obj2
        if any(k in obj2 for k in expect_keys):
            best = obj2
    if best is not None:
        return best

    if model:
        repair_prompt = JSON_REPAIR_PROMPT.replace("<<<__BAD_TEXT__>>>", f"<<<{s[:12000]}>>>")
        repaired = ollama_generate(
            model,
            repair_prompt,
            seed=seed,
            temperature=0.0,
            top_k=1,
            top_p=1.0,
            repeat_penalty=1.0,
            num_predict=700,
        )

        obj3 = _try_parse_json(repaired)
        if obj3 is not None:
            return obj3

        for cand in _extract_json_candidates(repaired):
            obj4 = _try_parse_json(cand)
            if obj4 is None:
                continue
            if not expect_keys:
                return obj4
            if all(k in obj4 for k in expect_keys):
                return obj4
            if any(k in obj4 for k in expect_keys):
                best = obj4
        if best is not None:
            return best

    return {}


def dedup_sort_quotes(xs: List[str], limit: int = 40) -> List[str]:
    cleaned = []
    for x in xs:
        if not isinstance(x, str):
            continue
        t = " ".join(x.strip().split())
        if t:
            cleaned.append(t)
    uniq = sorted(set(cleaned))
    return uniq[:limit]


def validate_scores_schema(obj: Dict[str, Any]) -> bool:
    try:
        scores = obj["scores"]
        need = ["PES_coverage", "Methods_rigor_signals", "Training_gap_mapping"]
        for k in need:
            if k not in scores:
                return False
            node = scores[k]
            if "score" not in node or "items_found" not in node or "evidence" not in node:
                return False
            if not isinstance(node["score"], int) or node["score"] not in (0, 1, 2):
                return False
            if not isinstance(node["items_found"], dict) or not isinstance(node["evidence"], list):
                return False

        pes_keys = {"problem", "why_matters", "aims", "methods", "beneficiaries", "impact"}
        meth_keys = {"design", "population_or_data", "outcomes", "analysis", "ethics_or_governance"}
        tr_keys = {"skill_gaps", "activities", "timeline"}

        if set(scores["PES_coverage"]["items_found"].keys()) != pes_keys:
            return False
        if set(scores["Methods_rigor_signals"]["items_found"].keys()) != meth_keys:
            return False
        if set(scores["Training_gap_mapping"]["items_found"].keys()) != tr_keys:
            return False

        if "red_flags" not in obj or "missing_but_expected" not in obj:
            return False
        if not isinstance(obj["red_flags"], list) or not isinstance(obj["missing_but_expected"], list):
            return False
        return True
    except Exception:
        return False




def build_deterministic_final(extracted: Dict[str, List[str]]) -> Dict[str, Any]:
    """
    Deterministic scoring based ONLY on extracted direct-quote snippets.
    This avoids LLM inconsistencies in the reduce stage.
    """
    pes = extracted.get("pes_snippets", []) or []
    meth = extracted.get("methods_snippets", []) or []
    tr = extracted.get("training_snippets", []) or []

    def any_kw(snips: List[str], kws: List[str]) -> bool:
        txt = " ".join(snips).lower()
        return any(k in txt for k in kws)

    def pick(snips: List[str], kws: List[str]) -> Optional[str]:
        for s in snips:
            ls = s.lower()
            if any(k in ls for k in kws):
                return s
        return None

    # --- Items found (heuristic, deterministic) ---
    pes_items = {
        "problem": any_kw(pes, ["problem", "affects", "burden", "domestic abuse", "abuse", "disease", "condition", "barrier", "risk", "harm", "stigma"]),
        "why_matters": any_kw(pes, ["important", "harder", "less likely", "not always", "profound", "worse", "unsafe", "gap", "inequ", "stigma", "barrier"]),
        "aims": any_kw(pes, ["aim", "aims", "objective", "to assess", "to evaluate", "to test", "to adapt", "research question"]),
        "methods": any_kw(pes, ["we will", "study", "trial", "random", "interview", "focus group", "analysis", "work stream", "mixed-method", "programme of research"]),
        "beneficiaries": any_kw(pes, ["patients", "women", "people", "participants", "clinicians", "gps", "nhs", "public", "community", "policy", "guidance"]),
        "impact": any_kw(pes, ["will improve", "inform", "guidance", "training", "benefit", "reduce", "increase", "support", "impact", "apply for further funding"]),
    }

    meth_items = {
        "design": any_kw(meth, ["random", "trial", "rct", "cohort", "case-control", "matched", "mixed-method", "interview", "focus group", "pilot"]),
        "population_or_data": any_kw(meth, ["participants", "women", "people", "patients", "dataset", "data", "records", "cprd", "hes", "ons", "opensafely", "ukhs", "uksha", "surveillance", "primary care"]),
        "outcomes": any_kw(meth, ["outcome", "measure", "rates of", "primary outcome", "secondary outcome", "follow-up", "baseline", "months", "screening", "vaccin", "depression", "stress", "quality of life"]),
        "analysis": any_kw(meth, ["regression", "odds ratio", "estimate", "adjusted", "impute", "thematic", "analysis", "model", "quantitative", "qualitative", "statistical"]),
        "ethics_or_governance": any_kw(meth, ["ethics", "ethical", "consent", "governance", "approval", "irb", "data protection", "confidential", "gdpr"]),
    }

    tr_items = {
        "skill_gaps": any_kw(tr, ["training need", "training needs", "skill gap", "lack experience", "develop skills", "capacity building"]),
        "activities": any_kw(tr, ["training", "course", "workshop", "mentoring", "supervision", "co-authorship", "research skills"]),
        "timeline": any_kw(tr, ["month", "months", "year", "timeline", "milestone", "by the end", "weeks"]),
    }

    # --- Score calculation (purely from items_found counts) ---
    pes_true = sum(bool(v) for v in pes_items.values())
    if pes_true <= 1:
        pes_score = 0
    elif pes_true <= 4:
        pes_score = 1
    else:
        pes_score = 2

    meth_true = sum(bool(v) for v in meth_items.values())
    if meth_true <= 1:
        meth_score = 0
    elif meth_true <= 3:
        meth_score = 1
    else:
        meth_score = 2

    # Training: require some mapping signal (skill gaps) for non-zero score
    if (not tr_items["skill_gaps"]) and (not tr_items["activities"]) and (not tr_items["timeline"]):
        tr_score = 0
    elif tr_items["skill_gaps"] and tr_items["activities"] and tr_items["timeline"]:
        tr_score = 2
    elif tr_items["activities"] or tr_items["timeline"] or tr_items["skill_gaps"]:
        tr_score = 1
    else:
        tr_score = 0

    # --- Evidence selection (<=5 quotes each, from extracted snippets only) ---
    pes_evidence = []
    for k, kws in [
        ("problem", ["affects", "problem", "barrier", "risk", "harm", "stigma", "abuse", "disease", "condition"]),
        ("why_matters", ["less likely", "not always", "barrier", "stigma", "gap", "inequ", "unsafe", "profound"]),
        ("aims", ["aim", "objective", "to assess", "to evaluate", "to test", "to adapt"]),
        ("methods", ["random", "trial", "interview", "focus group", "analysis", "work stream", "mixed-method", "programme"]),
        ("beneficiaries", ["women", "people", "patients", "nhs", "gps", "clinicians", "public", "community", "policy"]),
        ("impact", ["inform", "guidance", "training", "benefit", "improve", "support", "impact"]),
    ]:
        if pes_items[k]:
            q = pick(pes, kws)
            if q and q not in pes_evidence:
                pes_evidence.append(q)
            if len(pes_evidence) >= 5:
                break
    if not pes_evidence:
        pes_evidence = pes[:5]

    meth_evidence = []
    for k, kws in [
        ("design", ["trial", "rct", "cohort", "case-control", "matched", "pilot", "random"]),
        ("population_or_data", ["cprd", "hes", "ons", "opensafely", "dataset", "records", "primary care", "data"]),
        ("outcomes", ["outcome", "baseline", "follow-up", "months", "measure", "screening", "vaccin", "depression", "quality of life"]),
        ("analysis", ["regression", "odds ratio", "estimate", "adjusted", "impute", "thematic", "analysis", "statistical"]),
        ("ethics_or_governance", ["ethics", "consent", "governance", "approval", "gdpr", "data protection"]),
    ]:
        if meth_items[k]:
            q = pick(meth, kws)
            if q and q not in meth_evidence:
                meth_evidence.append(q)
            if len(meth_evidence) >= 5:
                break
    if not meth_evidence:
        meth_evidence = meth[:5]

    tr_evidence = []
    for k, kws in [
        ("skill_gaps", ["training need", "training needs", "skill gap", "lack experience", "develop skills"]),
        ("activities", ["training", "course", "workshop", "mentoring", "supervision", "co-authorship", "research skills"]),
        ("timeline", ["timeline", "milestone", "month", "months", "year", "weeks"]),
    ]:
        if tr_items[k]:
            q = pick(tr, kws)
            if q and q not in tr_evidence:
                tr_evidence.append(q)
            if len(tr_evidence) >= 5:
                break
    if not tr_evidence:
        tr_evidence = tr[:5]

    # --- Deterministic red flags / missing ---
    red_flags = []
    missing = []
    if not meth_items["ethics_or_governance"]:
        missing.append("Ethics/governance not evidenced")
    if meth_items["design"] and (not meth_items["outcomes"]):
        red_flags.append("Design mentioned without outcomes")
    if meth_items["design"] and (not meth_items["analysis"]):
        missing.append("Analysis plan not evidenced")
    if tr_items["activities"] and (not tr_items["skill_gaps"]):
        red_flags.append("Training activities without identified skill gaps")

    return {
        "scores": {
            "PES_coverage": {"score": pes_score, "items_found": pes_items, "evidence": pes_evidence},
            "Methods_rigor_signals": {"score": meth_score, "items_found": meth_items, "evidence": meth_evidence},
            "Training_gap_mapping": {"score": tr_score, "items_found": tr_items, "evidence": tr_evidence},
        },
        "red_flags": red_flags,
        "missing_but_expected": missing,
    }


def run_extract_per_chunk(model: str, chunks: List[str], seed: int) -> Dict[str, List[str]]:
    collected = {"pes_snippets": [], "methods_snippets": [], "training_snippets": []}

    for ch in tqdm(chunks, desc="Extracting snippets"):
        prompt = CHUNK_EXTRACT_PROMPT.format(
            rules=SYSTEM_RULES,
            schema=EXTRACT_SCHEMA,
            grant_text_chunk=ch,
        )
        resp = ollama_generate(
            model,
            prompt,
            seed=seed,
            temperature=0.0,
            top_k=1,
            top_p=1.0,
            repeat_penalty=1.0,
            num_predict=700,
        )

        data = safe_parse_json(
            resp,
            model=model,
            seed=seed,
            expect_keys=["pes_snippets", "methods_snippets", "training_snippets"],
            save_raw_path=None,
        )

        for k in collected:
            vals = data.get(k, [])
            if isinstance(vals, list):
                collected[k].extend(vals)

    for k in collected:
        collected[k] = dedup_sort_quotes(collected[k], limit=50)

    return collected


def run_final_score(model: str, doc_text: str, extracted: Dict[str, List[str]], seed: int) -> Dict[str, Any]:
    # Deterministic: score based ONLY on extracted snippets (LLM reduce step removed for stability)
    return build_deterministic_final(extracted)

    reduce_input = {
        "doc_head": doc_text[:4000],  # JSON更干净，head不用太长，减少模型跑偏/卡顿
        "extracted_snippets": extracted,
    }

    base_prompt = FINAL_SCORE_PROMPT.format(
        schema=SCORE_SCHEMA,
        reduce_input_json=json.dumps(reduce_input, ensure_ascii=False),
    )

    prompt = base_prompt
    for _ in range(3):
        resp = ollama_generate(
            model,
            prompt,
            seed=seed,
            temperature=0.0,
            top_k=1,
            top_p=1.0,
            repeat_penalty=1.0,
            num_predict=1600,
        )
        result = safe_parse_json(
            resp,
            model=model,
            seed=seed,
            expect_keys=["scores", "red_flags", "missing_but_expected"],
            save_raw_path=None,
        )

        if validate_scores_schema(result):
            return result

        prompt = (
            "Your previous output did NOT match the required JSON schema.\n"
            "You must output ONLY the TEMPLATE JSON with EXACT keys.\n"
            "Do NOT add or rename any keys.\n\n"
            + base_prompt
        )

    # fallback (never fails, deterministic)
    def has_any(snips: List[str], keywords: List[str]) -> bool:
        txt = " ".join(snips).lower()
        return any(k.lower() in txt for k in keywords)

    pes = extracted.get("pes_snippets", [])
    meth = extracted.get("methods_snippets", [])
    tr = extracted.get("training_snippets", [])

    pes_items = {
        "problem": has_any(pes, ["problem", "barrier", "abuse", "risk", "harm", "stigma", "ageist"]),
        "why_matters": has_any(pes, ["important", "harder", "needs", "profound", "well-being", "safety"]),
        "aims": has_any(pes, ["aim", "aims", "objective", "we will", "this project", "this research"]),
        "methods": has_any(pes + meth, ["work stream", "focus group", "interview", "pilot", "rct", "random"]),
        "beneficiaries": has_any(pes, ["older women", "women", "survivors", "families", "support services", "nhs"]),
        "impact": has_any(pes, ["improve", "benefit", "foundation", "evidence", "future", "policy", "practice"]),
    }
    pes_count = sum(bool(v) for v in pes_items.values())
    pes_score = 0 if pes_count <= 1 else (1 if pes_count <= 4 else 2)

    meth_items = {
        "design": has_any(meth, ["mixed-methods", "focus groups", "interviews", "pilot rct", "randomly allocating"]),
        "population_or_data": has_any(meth, ["older women", "survivors", "practitioners", "clinicians", "n ="]),
        "outcomes": has_any(meth, ["outcomes", "recruitment", "retention", "engagement", "psychological distress"]),
        "analysis": has_any(meth, ["measure", "assess", "economic evaluation", "quality of life", "interviews"]),
        "ethics_or_governance": has_any(meth, ["ethic", "consent", "governance", "approval"]),
    }
    meth_count = sum(bool(v) for v in meth_items.values())
    meth_score = 0 if meth_count <= 1 else (1 if meth_count <= 3 else 2)

    tr_items = {
        "skill_gaps": has_any(tr, ["skill", "gap", "training need", "development"]),
        "activities": has_any(tr, ["training", "programme", "workshop", "mentoring", "supervision"]),
        "timeline": has_any(tr, ["timeline", "year", "months", "milestone", "gantt"]),
    }
    tr_count = sum(bool(v) for v in tr_items.values())
    tr_score = 0 if tr_count == 0 else (1 if tr_count <= 2 else 2)

    def pick_evidence(snips: List[str], limit: int = 6) -> List[str]:
        uniq = sorted(set(" ".join(s.split()) for s in snips if isinstance(s, str) and s.strip()))
        return uniq[:limit]

    return {
        "scores": {
            "PES_coverage": {"score": pes_score, "items_found": pes_items, "evidence": pick_evidence(pes, 6)},
            "Methods_rigor_signals": {"score": meth_score, "items_found": meth_items, "evidence": pick_evidence(meth, 6)},
            "Training_gap_mapping": {"score": tr_score, "items_found": tr_items, "evidence": pick_evidence(tr, 6)},
        },
        "red_flags": ["Model failed schema after retries; used deterministic fallback scoring."],
        "missing_but_expected": [],
    }


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pdf", default=None, help="Path to grant PDF")
    src.add_argument("--json", dest="json_path", default=None, help="Path to grant JSON (preferred)")

    ap.add_argument("--call", default=None, help="Path to call text file (optional)")
    ap.add_argument("--model", default="deepseek-r1:8b", help="Ollama model name")
    ap.add_argument("--out", default=None, help="Output JSON path (optional). If omitted, auto-name from input.")
    ap.add_argument("--max_chars", type=int, default=12000, help="Chunk size (chars)")
    ap.add_argument("--overlap", type=int, default=600, help="Chunk overlap (chars)")
    ap.add_argument("--seed", type=int, default=42, help="Seed for deterministic decoding")
    args = ap.parse_args()

    call_text = load_text_file(args.call)  # reserved for future use
    _ = call_text

    if args.pdf:
        doc_text = extract_pdf_text(args.pdf)
        src_path = args.pdf
        src_type = "pdf"
    else:
        doc_text = extract_json_text(args.json_path)
        src_path = args.json_path
        src_type = "json"
        
    if args.out is None:
        in_path = Path(src_path)
        out_dir = Path("outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        args.out = str(out_dir / (in_path.stem + "_llm.json"))

    chunks = stable_chunk(doc_text, max_chars=args.max_chars, overlap=args.overlap)

    extracted = run_extract_per_chunk(args.model, chunks, seed=args.seed)
    final_json = run_final_score(args.model, doc_text, extracted, seed=args.seed)

    final_json["meta"] = {
        "model": args.model,
        "source_type": src_type,
        "source_path": src_path,
        "call": args.call,
        "num_chunks": len(chunks),
        "max_chars": args.max_chars,
        "overlap": args.overlap,
        "seed": args.seed,
        "decoding": {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0},
    }
    final_json["debug_extracted_snippets"] = extracted

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(final_json, f, ensure_ascii=False, indent=2)

    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
