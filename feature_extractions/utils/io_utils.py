from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Union


PathLike = Union[str, Path]


def load_json(path: PathLike) -> Dict[str, Any]:
    """Load a UTF-8 JSON file into a dict."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: PathLike, obj: Dict[str, Any], *, indent: int = 2) -> None:
    """Write dict to UTF-8 JSON file, creating parent dirs."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


def iter_json_files(input_path: PathLike) -> List[Path]:
    """
    If input_path is a file: return [file]
    If directory: return sorted list of *.json
    """
    p = Path(input_path).resolve()
    if p.is_dir():
        return sorted(p.glob("*.json"))
    return [p]
