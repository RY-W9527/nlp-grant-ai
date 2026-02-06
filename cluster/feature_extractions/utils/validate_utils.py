from __future__ import annotations

from typing import Dict, List, Set, Tuple


def sanitize_evidence_ids(
    evidence_ids: Dict[str, List[str]],
    valid_ids: Set[str],
) -> Tuple[Dict[str, List[str]], List[Tuple[str, str]]]:
    """
    Remove invalid IDs from evidence_ids.

    Returns:
      cleaned_evidence_ids, bad_pairs

    bad_pairs are tuples: (signal_name, invalid_id)
    """
    cleaned: Dict[str, List[str]] = {}
    bad: List[Tuple[str, str]] = []

    for sig, ids in (evidence_ids or {}).items():
        kept: List[str] = []
        for sid in (ids or []):
            if sid in valid_ids:
                kept.append(sid)
            else:
                bad.append((sig, sid))
        cleaned[sig] = kept

    return cleaned, bad
