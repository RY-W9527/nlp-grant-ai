from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class ExtractorSpec:
    """
    Registry entry for one feature extractor.

    module: Python module path that should define `extract(doc, client=...) -> dict`
    attr: callable name inside that module, default 'extract'
    """
    name: str
    module: str
    attr: str = "extract"


# Default registry: update/extend as you add extractors.
# These module paths assume you will later create:
# feature_extractions/extractors/wpcc/{lived_experience,underserved_groups,costed_inclusion}.py
DEFAULT_EXTRACTORS: List[ExtractorSpec] = [
    ExtractorSpec(
        name="wpcc_criteria",
        module="feature_extractions.extractors.wpcc.wpcc_criteria",
    ),
    ExtractorSpec(
        name="proposed_research_pes_quality",
        module="feature_extractions.extractors.proposed_research.plain_english_summary",
    ),
    ExtractorSpec(
        name="proposed_research_criteria",
        module="feature_extractions.extractors.proposed_research.proposed_research_criteria",
    ),
    ExtractorSpec(
        name="application_form_formatting",
        module="feature_extractions.extractors.application_form.formatting_headings",
    ),
    ExtractorSpec(
        name="general_criteria",
        module="feature_extractions.extractors.general.general_criteria",
    ),
    ExtractorSpec(
        name="training_development_criteria",
        module="feature_extractions.extractors.training_development.training_criteria",
    ),
    ExtractorSpec(
        name="sites_support_criteria",
        module="feature_extractions.extractors.sites_support.sites_support_criteria",
    ),
]


def _deep_merge(dst: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deep-merge src into dst (modifies dst), preferring src on conflicts.
    Dict + Dict -> recurse
    Otherwise -> overwrite
    """
    for k, v in src.items():
        # Multiple extractors can contribute criteria to the same group
        # (e.g., proposed_research_pes_quality + proposed_research_criteria).
        if k == "criteria" and k in dst and isinstance(dst[k], list) and isinstance(v, list):
            dst[k] = list(dst[k]) + list(v)
            continue
        if (
            k in dst
            and isinstance(dst[k], dict)
            and isinstance(v, dict)
        ):
            _deep_merge(dst[k], v)
        else:
            dst[k] = v
    return dst


def _load_extractor_callable(spec: ExtractorSpec) -> Callable[..., Dict[str, Any]]:
    mod = importlib.import_module(spec.module)
    fn = getattr(mod, spec.attr, None)
    if fn is None or not callable(fn):
        raise AttributeError(f"Module '{spec.module}' has no callable '{spec.attr}'")
    return fn


def list_available_extractors(
    specs: Optional[Iterable[ExtractorSpec]] = None,
) -> List[str]:
    """
    Return extractor names that can be imported successfully.
    """
    specs = list(specs) if specs is not None else DEFAULT_EXTRACTORS
    available: List[str] = []
    for s in specs:
        try:
            _load_extractor_callable(s)
            available.append(s.name)
        except Exception:
            pass
    return available


def run_pipeline(
    doc: Dict[str, Any],
    *,
    client: Any = None,
    enabled: Optional[Iterable[str]] = None,
    specs: Optional[Iterable[ExtractorSpec]] = None,
    fail_fast: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    """
    Run selected extractors and merge outputs into one dict.

    Returns:
      (features_dict, errors_list)

    Extractor contract (recommended):
      def extract(doc: dict, client=...) -> dict:
          return {"wpcc": {...}} or {"some_feature": {...}}
    """
    specs = list(specs) if specs is not None else DEFAULT_EXTRACTORS
    enabled_set = set(enabled) if enabled is not None else {s.name for s in specs}

    out: Dict[str, Any] = {}
    errors: List[Dict[str, str]] = []

    for spec in specs:
        if spec.name not in enabled_set:
            continue

        try:
            fn = _load_extractor_callable(spec)

            # Support both styles: extract(doc, client) OR extract(doc, client=client)
            try:
                res = fn(doc, client)  # type: ignore[misc]
            except TypeError:
                res = fn(doc, client=client)  # type: ignore[misc]

            if res is None:
                res = {}

            if not isinstance(res, dict):
                raise TypeError(
                    f"Extractor '{spec.name}' returned {type(res).__name__}, expected dict"
                )

            _deep_merge(out, res)

        except Exception as e:
            errors.append(
                {
                    "extractor": spec.name,
                    "module": spec.module,
                    "error": str(e),
                }
            )
            if fail_fast:
                break

    return out, errors
