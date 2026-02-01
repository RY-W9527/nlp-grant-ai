from __future__ import annotations

import re
from typing import Dict, List


def get_section(doc: dict, path: List[str], default: str = "") -> str:
    """
    Safely traverse nested dict keys and return a string section.
    Example:
        get_section(doc, ["APPLICATION DETAILS", "Plain English Summary"])
    """
    cur = doc
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur if isinstance(cur, str) else default


def split_sentences(text: str) -> List[str]:
    """
    Lightweight, stable sentence splitter (no external NLP deps).
    - Splits on ., !, ? followed by whitespace OR newlines
    - Filters out tiny fragments
    """
    text = (text or "").strip()
    if not text:
        return []

    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    sents: List[str] = []
    for p in parts:
        p = p.strip()
        if len(p) >= 25:
            sents.append(p)
    return sents


def make_id_map(prefix: str, items: List[str], max_items: int = 80) -> Dict[str, str]:
    """
    Create stable IDs like PREFIX_001, PREFIX_002...
    """
    items = items[:max_items]
    return {f"{prefix}_{i:03d}": s for i, s in enumerate(items, start=1)}


def format_map(m: Dict[str, str], max_items: int = 80) -> str:
    """
    Format an ID->text map into prompt-friendly lines:
    ID: text
    """
    items = list(m.items())[:max_items]
    return "\n".join([f"{k}: {v}" for k, v in items])


def filter_units(units: List[str], keywords: List[str], max_items: int = 80) -> List[str]:
    """
    Keep units (sentences/chunks) that contain any keyword.
    """
    out: List[str] = []
    for u in units:
        ul = u.lower()
        if any(k in ul for k in keywords):
            out.append(u)
        if len(out) >= max_items:
            break
    return out


def filter_with_context(
    units: List[str],
    keywords: List[str],
    window: int = 2,
    max_items: int = 120,
) -> List[str]:
    """
    Collect keyword-hit units plus +/- window context around each hit.
    Deduplicates while preserving order.
    """
    hits: List[str] = []
    for i, u in enumerate(units):
        ul = u.lower()
        if any(k in ul for k in keywords):
            hits.extend(units[max(0, i - window) : min(len(units), i + window + 1)])

    seen = set()
    out: List[str] = []
    for u in hits:
        if u not in seen:
            seen.add(u)
            out.append(u)
        if len(out) >= max_items:
            break
    return out

