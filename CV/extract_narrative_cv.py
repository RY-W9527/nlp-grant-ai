import re
import json
import argparse
from typing import Dict, List, Tuple, Optional

import pdfplumber


START_ANCHOR_RE = re.compile(r"Narrative\s+CV\s+for\s+Personal\s+Career\s+Development\s+Awards", re.I)
MODULE_HEADER_RE = re.compile(
    r"Module\s+(\d+)\s*[-–—:]\s*([A-Za-z0-9][^\n]{3,120})",
    re.I
)



def normalize_text(t: str) -> str:
    # 统一换行
    t = t.replace("\r\n", "\n").replace("\r", "\n")

    # 去连字符断行：transla-\ntion -> translation
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)

    # 把单换行（行内换行）合并成空格，但保留段落空行
    # 先把“非空行的换行”替换为空格
    t = re.sub(r"(?<!\n)\n(?!\n)", " ", t)

    # 多空格收敛
    t = re.sub(r"[ \t]+", " ", t)

    # 段落间多空行收敛
    t = re.sub(r"\n{3,}", "\n\n", t)

    return t.strip()


def extract_pages_text(pdf_path: str) -> List[str]:
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            txt = page.extract_text() or ""
            pages.append(txt)
    return pages


def drop_repeated_headers_footers(pages: List[str]) -> List[str]:
    """
    简单策略：如果某一行在很多页重复出现，就当做页眉页脚删掉。
    """
    # 统计每页前2行、后2行
    freq = {}
    for p in pages:
        lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
        candidates = lines[:2] + lines[-2:]
        for c in candidates:
            freq[c] = freq.get(c, 0) + 1

    threshold = max(2, int(len(pages) * 0.6))  # 超过60%页出现就认为是重复头脚
    to_drop = {line for line, n in freq.items() if n >= threshold}

    cleaned = []
    for p in pages:
        lines = p.splitlines()
        new_lines = []
        for ln in lines:
            if ln.strip() in to_drop:
                continue
            new_lines.append(ln)
        cleaned.append("\n".join(new_lines))
    return cleaned


def find_start_index(full_text: str) -> int:
    m = START_ANCHOR_RE.search(full_text)
    return m.start() if m else 0

import re
from typing import List, Dict

MODULE_START_RE = re.compile(r"Module\s+(\d+)\s*[-–—:]\s*", re.I)

def _clean_noise(s: str) -> str:
    # 去掉常见页码/孤立数字行
    s = re.sub(r"(?m)^\s*Page\s+\d+\s+of\s+\d+\s*$", "", s)
    s = re.sub(r"(?m)^\s*\d+\s*$", "", s)
    # 压缩空白
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def split_into_modules(text: str) -> List[Dict]:
    matches = list(MODULE_START_RE.finditer(text))
    if not matches:
        return []

    modules = []
    for i, m in enumerate(matches):
        module_id = int(m.group(1))
        chunk_start = m.end()
        chunk_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

        
        if module_id == 5:
            stop_re = re.compile(r"\bBACKGROUND\b", flags=re.IGNORECASE)
            stop_m = stop_re.search(text, pos=chunk_start)
            if stop_m:
                chunk_end = min(chunk_end, stop_m.start())

        chunk = text[chunk_start:chunk_end].strip()

        # 关键：标题通常以 ** 结束（NIHR 模板里很常见）
        if "**" in chunk:
            title_part, body_part = chunk.split("**", 1)
            title = _clean_noise(title_part)
            body = _clean_noise(body_part)
        else:
            # fallback：用换行/句号等做一个保守切分
            # 先试换行
            if "\n" in chunk:
                title, body = chunk.split("\n", 1)
            else:
                # 再试第一个句号
                dot = chunk.find(".")
                if 0 < dot < 180:
                    title, body = chunk[:dot+1], chunk[dot+1:]
                else:
                    title, body = chunk[:120], chunk[120:]
            title, body = _clean_noise(title), _clean_noise(body)

        modules.append({
            "module_id": module_id,
            "title": title,
            "text": body
        })

    return modules


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pages = extract_pages_text(args.pdf)
    pages = drop_repeated_headers_footers(pages)

    full = "\n\n".join(pages)
    full = normalize_text(full)


    # 只截取从 Narrative CV anchor 开始的部分（如果没找到就从头）
    start_idx = find_start_index(full)
    cv_text = full[start_idx:].strip()

    modules = split_into_modules(cv_text)

    result = {
        "doc_type": "Narrative CV for Personal Career Development Awards",
        "modules_found": len(modules),
        "modules": modules,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"[OK] wrote: {args.out} (modules={len(modules)})")


if __name__ == "__main__":
    main()
