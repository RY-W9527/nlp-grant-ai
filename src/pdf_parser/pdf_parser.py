from dataclasses import dataclass
from typing import List, Optional, Dict, Set
import pdfplumber
import re
import os
import json


TARGET_HEADINGS = [
    "Scientific Abstract",
    "Plain English Summary",
    "Changes from Previous Stage",
    "Working with People and Communities Summary"
]


def normalize_heading(s: str) -> str:
    """
    Minimal normalization:
    - strip whitespace
    - remove trailing colon
    - collapse internal whitespace
    """
    if s is None:
        return ""

    s = s.strip()
    s = re.sub(r"\s*:\s*$", "", s)     # remove trailing colon
    s = re.sub(r"\s+", " ", s)         # collapse whitespace
    return s


@dataclass
class Line:
    text: str
    page: int                # 0-index page number
    x0: float
    top: float
    x1: float
    bottom: float
    page_height: float


def extract_lines_pdfplumber(
    pdf_path: str,
    y_tolerance: float = 3.0,
    x_tolerance: float = 1.0,
    keep_empty: bool = False,
) -> List[Line]:
    """
    Extract lines from a text-based PDF using pdfplumber.
    Returns a list of Line objects sorted by (page, top, x0).

    y_tolerance controls how strictly words are grouped into the same line.
    """
    lines_out: List[Line] = []

    with pdfplumber.open(pdf_path) as pdf:
        for pno, page in enumerate(pdf.pages):
            # extract_words gives word-level boxes;
            # use tolerances for grouping words
            words = page.extract_words(
                x_tolerance=x_tolerance,
                y_tolerance=y_tolerance,
                keep_blank_chars=False,
                use_text_flow=True,
            )

            if not words:
                continue

            # Group words into lines by proximity of "top"
            # We'll quantize top into buckets using y_tolerance
            buckets: Dict[int, List[dict]] = {}
            for w in words:
                key = int(round(w["top"] / y_tolerance))
                buckets.setdefault(key, []).append(w)

            for _, ws in sorted(buckets.items(), key=lambda kv: kv[0]):
                # Sort words left->right
                ws_sorted = sorted(ws, key=lambda w: w["x0"])
                text = " ".join(w["text"] for w in ws_sorted).strip()

                if not text and not keep_empty:
                    continue

                x0 = min(w["x0"] for w in ws_sorted)
                top = min(w["top"] for w in ws_sorted)
                x1 = max(w["x1"] for w in ws_sorted)
                bottom = max(w["bottom"] for w in ws_sorted)

                lines_out.append(Line(text=text, page=pno, x0=x0, top=top,
                                      x1=x1, bottom=bottom,
                                      page_height=float(page.height)))

    # Final stable sort
    lines_out.sort(key=lambda line: (line.page, line.top, line.x0))
    return lines_out


def filter_by_fixed_y(
    lines,
    header_y: float = 79.0,
    footer_y: float = 791.0,
):
    out = []
    for ln in lines:
        if ln.bottom < header_y:
            continue  # header
        if ln.top > footer_y:
            continue  # footer
        out.append(ln)
    return out


def split_sections_by_headings(
    lines: List[Line],
    target_headings: List[str],
    join_with: str = "\n",
    keep_heading_line: bool = False,
) -> Dict[str, str]:
    """
    Split lines into sections using exact heading matches
    (line.text == heading after minimal normalization).

    Parameters
    ----------
    lines:
        Output from extract_lines_pdfplumber(), sorted by (page, top, x0).
    target_headings:
        The small headings you want to extract, e.g. ["Scientific Abstract",
          "Plain English Summary", ...]
    join_with:
        How to join multiple lines into a section string.
    keep_heading_line:
        If True, include the heading line itself as the first line of the
        section content.

    Returns
    -------
    Dict[str, str]
        Mapping: heading -> extracted section text
        ("" if heading present but no content).
        Headings that never appear are omitted.
    """
    # Normalize target headings once and preserve order
    normalized_targets = [normalize_heading(h) for h in target_headings]
    heading_set: Set[str] = set(normalized_targets)

    # Initialize output with all headings set to None (missing by default)
    collected: Dict[str, Optional[List[str]]] = {
        h: None for h in normalized_targets
    }

    current_heading: Optional[str] = None

    for ln in lines:
        text_norm = normalize_heading(ln.text)

        # If this line is a heading we care about, start collecting for it
        if text_norm in heading_set:
            current_heading = text_norm
            collected[current_heading] = []
            if keep_heading_line:
                collected[current_heading].append(ln.text)
            continue

        # If currently inside a section, collect text
        if current_heading is not None:
            if ln.text.strip():
                collected[current_heading].append(ln.text)

    # Finalize output:
    # - None stays None (heading never appeared)
    # - [] becomes "" (appeared but empty)
    # - list[str] becomes joined string
    out: Dict[str, Optional[str]] = {}
    for h, parts in collected.items():
        if parts is None:
            out[h] = None
        else:
            out[h] = join_with.join(parts).strip()

    return out


def is_big_box_heading(line: Line) -> bool:
    text = line.text.strip()

    # 1. Must be all uppercase (non-letter characters ignored implicitly)
    if not text or not text.upper() == text:
        return False

    # 2. Line height must match the grey box title height
    line_height = line.bottom - line.top
    if line_height < 12.3 or line_height > 12.5:
        # threshold can be tuned based on samples
        return False

    return True


def find_big_box_ranges(lines: list[Line]) -> list[int]:
    """
    Return the line indices (in order) corresponding to all grey-box headings.
    """
    idxs = []
    for i, ln in enumerate(lines):
        if is_big_box_heading(ln):
            idxs.append(i)
    return idxs


def slice_application_details(lines: list[Line]) -> list[Line]:
    big_boxes = find_big_box_ranges(lines)

    # Find the index (in `lines`) corresponding
    #  to the APPLICATION DETAILS grey box
    app_idx_in_lines = None
    for idx in big_boxes:
        if lines[idx].text.strip() == "APPLICATION DETAILS":
            app_idx_in_lines = idx
            break

    if app_idx_in_lines is None:
        raise ValueError("Cannot find big box heading: APPLICATION DETAILS")

    # Find its position in the big_boxes list and use the next
    # grey box as the end boundary
    try:
        pos = big_boxes.index(app_idx_in_lines)
    except ValueError:
        # This should never happen (app_idx_in_lines comes from big_boxes)
        raise ValueError("Internal error:" +
                         " APPLICATION DETAILS index not in big_boxes")

    if pos + 1 >= len(big_boxes):
        raise ValueError("APPLICATION DETAILS is the last big box;" +
                         " cannot find the next one")

    start = app_idx_in_lines + 1
    end = big_boxes[pos + 1]

    return lines[start:end]


def extract_application_detail_sections(
    pdf_path: str,
    target_headings: list[str] = TARGET_HEADINGS,
) -> dict[str, str]:
    """
    Extract specified sections from the
    'APPLICATION DETAILS' block of a NIHR PDF.

    The extraction pipeline is:
    1. Extract all lines from the PDF.
    2. Remove header and footer lines using fixed y-coordinate thresholds.
    3. Slice the lines to keep only the content between the
       'APPLICATION DETAILS' grey box and the next grey box.
    4. Split the remaining lines by small section headings.

    Parameters
    ----------
    pdf_path:
        Path to the PDF file.
    target_headings:
        List of small section headings to extract
        (e.g. 'Scientific Abstract', 'Plain English Summary').

    Returns
    -------
    dict[str, str]
        Mapping from section heading to extracted text.
        Sections that do not appear in the document are omitted.
        Sections that appear but have no content map to an empty string.
    """
    # Step 1: extract all lines from the PDF
    lines = extract_lines_pdfplumber(pdf_path)

    # Step 2: remove header and footer using fixed geometry
    lines = filter_by_fixed_y(lines)

    # Step 3: keep only the APPLICATION DETAILS block
    app_lines = slice_application_details(lines)

    # Step 4: split by small headings within APPLICATION DETAILS
    sections = split_sections_by_headings(
        app_lines,
        target_headings=target_headings,
    )

    return sections


def pdf_path_to_json_path(pdf_path: str,
                          json_dir_name: str = "json_data") -> str:
    """
    Convert a PDF path to a JSON path under a `json_data` subdirectory.

    Example:
        D:\\msc_AI\\SWE_group_project\\data\\IC00494_after.pdf
        ->
        D:\\msc_AI\\SWE_group_project\\data\\json_data\\IC00494_after.json
    """
    pdf_dir = os.path.dirname(pdf_path)
    pdf_base = os.path.splitext(os.path.basename(pdf_path))[0]

    json_dir = os.path.join(pdf_dir, json_dir_name)
    os.makedirs(json_dir, exist_ok=True)

    return os.path.join(json_dir, pdf_base + ".json")


def build_application_details_json(sections: dict[str, str]) -> dict:
    return {
        "APPLICATION DETAILS": sections
    }


def save_json(data: dict, json_path: str, indent: int = 2) -> None:
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def extract_and_save_application_details(
    pdf_path: str,
    target_headings: list[str] = TARGET_HEADINGS,
) -> str:
    """
    Extract APPLICATION DETAILS sections from a PDF and
    save them as a JSON file under a `json_data` subdirectory next to the PDF.
    """
    # Step 1: extract sections
    sections = extract_application_detail_sections(
        pdf_path=pdf_path,
        target_headings=target_headings,
    )

    # Step 2: wrap JSON structure
    json_data = build_application_details_json(sections)

    # Step 3: determine JSON output path (json_data folder)
    json_path = pdf_path_to_json_path(pdf_path)

    # Step 4: save
    save_json(json_data, json_path)

    return json_path
