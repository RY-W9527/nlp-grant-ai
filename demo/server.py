import os
import sys
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas

from src.pdf_parser.pdf_parser import extract_and_save_all_big_boxes
from feature_extractions import run_features as run_features_module

ROOT_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = ROOT_DIR / "public"
PROJECT_ROOT = ROOT_DIR.parent
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
CHECKLIST_DIR = SAMPLES_DIR / "checklist_pdfs"



app = FastAPI()
app.mount("/static", StaticFiles(directory=PUBLIC_DIR), name="static")


def _mark_x(pdf: canvas.Canvas, left: float, top: float, box_size: float) -> None:
    pdf.line(left + 2, top - box_size + 2, left + box_size - 2, top - 2)
    pdf.line(left + box_size - 2, top - box_size + 2, left + 2, top - 2)


def _draw_choice_boxes(
    pdf: canvas.Canvas,
    x: float,
    y: float,
    labels: list[str],
    selected_index: int,
) -> float:
    box_size = 12
    label_gap = 12
    item_gap = 56
    top = y + 4
    for idx, label in enumerate(labels):
        left = x + idx * item_gap
        pdf.rect(left, top - box_size, box_size, box_size)
        pdf.setFont("Helvetica", 9)
        pdf.drawString(left + box_size + 5, top - 10, label)
        if idx == selected_index:
            _mark_x(pdf, left, top, box_size)
    return y - 20


def _normalize_quality(label: Any) -> str:
    if not isinstance(label, str):
        return "low"
    value = label.strip().lower()
    if value in {"good", "strong"}:
        return "good"
    if value in {"medium", "fair", "average"}:
        return "medium"
    return "low"


def _build_checklist_pdf(features_json: dict[str, Any], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(output_path), pagesize=A4)
    page_w, page_h = A4
    margin_x = 40
    min_bottom = 40
    y = page_h - 44

    def ensure_space(required_height: float) -> None:
        nonlocal y
        if y - required_height < min_bottom:
            pdf.showPage()
            y = page_h - 44

    doc_id = str(features_json.get("doc_id") or "unknown")
    pdf.setTitle(f"{doc_id} Checklist")
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(margin_x, y, f"Checklist Report: {doc_id}")
    y -= 24

    pdf.setFont("Helvetica", 10)
    pdf.drawString(margin_x, y, "Format: exists checkbox, quality (low/medium/good), evidence count (0-5).")
    y -= 20

    features = features_json.get("features")
    if not isinstance(features, dict):
        features = {}

    for section_key, section_data in features.items():
        ensure_space(36)
        pdf.setFont("Helvetica-Bold", 13)
        pdf.drawString(margin_x, y, str(section_key))
        y -= 18

        criteria = []
        if isinstance(section_data, dict):
            raw_criteria = section_data.get("criteria")
            if isinstance(raw_criteria, list):
                criteria = raw_criteria

        if section_key == "orcid" and isinstance(section_data, dict):
            team_metrics = section_data.get("team_metrics")
            if isinstance(team_metrics, dict) and team_metrics:
                label_map = {
                    "team_size": "Team Size",
                    "avg_citations": "Avg Citations",
                    "avg_citations_recent_5y": "Avg Citations (Recent 5y)",
                    "avg_h_index": "Avg H-Index",
                    "avg_career_years": "Avg Career Years",
                    "avg_works_total": "Avg Works Total",
                    "avg_works_recent_5y": "Avg Works (Recent 5y)",
                    "avg_pub_score_recency": "Avg Publication Recency Score",
                    "avg_funder_prestige_score": "Avg Funder Prestige Score",
                    "avg_societal_focus_ratio": "Avg Societal Focus Ratio",
                }
                for key, value in team_metrics.items():
                    ensure_space(22)
                    label = label_map.get(key, key.replace("_", " ").title())
                    pdf.setFont("Helvetica", 10)
                    pdf.drawString(margin_x + 8, y, f"- {label}: {value}")
                    y -= 14
                y -= 6
                continue

        if not criteria:
            ensure_space(18)
            pdf.setFont("Helvetica-Oblique", 10)
            pdf.drawString(margin_x + 8, y, "No checklist items")
            y -= 16
            continue

        for idx, criterion in enumerate(criteria, start=1):
            if not isinstance(criterion, dict):
                continue
            name = str(criterion.get("name") or f"Item {idx}")
            exists_label = str(criterion.get("exists") or "N/A")
            quality_label = str(criterion.get("quality") or "N/A")
            evidence = criterion.get("evidence")
            if not isinstance(evidence, list):
                evidence = []
            evidence_count = min(5, len(evidence))

            wrapped_name = simpleSplit(f"{idx}. {name}", "Helvetica", 10, page_w - (margin_x * 2))
            quote_lines = []
            for item in evidence:
                if not isinstance(item, dict):
                    continue
                q = str(item.get("quote") or "").strip()
                if not q:
                    continue
                item_id = str(item.get("id") or "")
                prefix = f"- [{item_id}] " if item_id else "- "
                quote_lines.extend(simpleSplit(prefix + q, "Helvetica", 9, page_w - (margin_x * 2) - 16))
            if not quote_lines:
                quote_lines = ["- No evidence quote"]

            needed = 16 + (len(wrapped_name) * 12) + 18 + 18 + 18 + 14 + (len(quote_lines) * 11) + 8
            ensure_space(needed)

            pdf.setFont("Helvetica", 10)
            for line in wrapped_name:
                pdf.drawString(margin_x + 8, y, line)
                y -= 12

            exists_positive = exists_label.strip().lower() in {"positive", "yes", "true", "strong"}
            pdf.setFont("Helvetica", 10)
            pdf.drawString(margin_x + 12, y, "exists:")
            y = _draw_choice_boxes(
                pdf,
                margin_x + 60,
                y,
                labels=["yes"],
                selected_index=0 if exists_positive else -1,
            )

            quality_key = _normalize_quality(quality_label)
            quality_labels = ["low", "medium", "good"]
            pdf.setFont("Helvetica", 10)
            pdf.drawString(margin_x + 12, y, "quality:")
            y = _draw_choice_boxes(
                pdf,
                margin_x + 60,
                y,
                labels=quality_labels,
                selected_index=quality_labels.index(quality_key),
            )

            evidence_labels = [str(i) for i in range(6)]
            pdf.setFont("Helvetica", 10)
            pdf.drawString(margin_x + 12, y, "evidence count:")
            y = _draw_choice_boxes(
                pdf,
                margin_x + 100,
                y,
                labels=evidence_labels,
                selected_index=evidence_count,
            )

            pdf.setFont("Helvetica", 9)
            pdf.drawString(margin_x + 12, y, "evidence quotes:")
            y -= 12
            for line in quote_lines:
                pdf.drawString(margin_x + 18, y, line)
                y -= 11
            y -= 4
        y -= 4

    pdf.save()
    return output_path


def _extract_features_json(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Invalid payload type")
    nested = payload.get("features_json")
    if isinstance(nested, dict):
        return nested
    return payload


@app.get("/")
def serve_index():
    return FileResponse(
        PUBLIC_DIR / "index.html",
        headers={"Cache-Control": "no-store, max-age=0"},
    )

@app.get("/result")
def serve_result():
    return FileResponse(
        PUBLIC_DIR / "result.html",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.post("/upload")
async def upload_pdf(pdf: UploadFile = File(...)):
    file_bytes = await pdf.read()
    filename = Path(pdf.filename or "unknown.pdf").name

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    saved_pdf_path = SAMPLES_DIR / filename
    saved_pdf_path.write_bytes(file_bytes)
    try:
        json_path = extract_and_save_all_big_boxes(pdf_path=str(saved_pdf_path))

        output_dir = Path(os.getenv("FEATURE_OUTPUT_DIR", SAMPLES_DIR / "features_out"))
        cache_dir = Path(os.getenv("FEATURE_CACHE_DIR", SAMPLES_DIR / ".llm_cache"))
        model = os.getenv("FEATURE_MODEL", "llama3.2:3b")
        argv_backup = sys.argv
        try:
            sys.argv = [
                "run_features.py",
                "--input",
                str(json_path),
                "--output",
                str(output_dir),
                "--cache-dir",
                str(cache_dir),
                "--model",
                model,
            ]
            exit_code = run_features_module.main()
        finally:
            sys.argv = argv_backup

        features_out = output_dir / f"{Path(json_path).stem}.features.json"
        features_json = None
        if features_out.exists():
            features_json = json.loads(features_out.read_text(encoding="utf-8"))

        checklist_pdf_path = None
        checklist_pdf_download_url = None
        checklist_pdf_error = None
        if features_json:
            checklist_name = f"{Path(filename).stem}.checklist.pdf"
            checklist_path = CHECKLIST_DIR / checklist_name
            try:
                _build_checklist_pdf(features_json, checklist_path)
                checklist_pdf_path = str(checklist_path)
                checklist_pdf_download_url = f"/download/checklist/{checklist_name}"
            except Exception as checklist_exc:
                checklist_pdf_error = str(checklist_exc)

        response = {
            "message": "Upload successful",
            "filename": filename,
            "size": len(file_bytes),
            "pdf_path": str(saved_pdf_path),
            "json_path": str(json_path),
            "features_output": str(features_out),
            "features_exit_code": exit_code,
            "features_json": features_json,
            "checklist_pdf_path": checklist_pdf_path,
            "checklist_pdf_download_url": checklist_pdf_download_url,
            "checklist_pdf_error": checklist_pdf_error,
        }
        return JSONResponse(content=response)
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={
                "message": "Processing failed",
                "filename": filename,
                "error": str(exc),
            },
        )


@app.post("/export-checklist-pdf")
def export_checklist_pdf(payload: dict[str, Any]):
    try:
        features_json = _extract_features_json(payload)
    except ValueError as exc:
        return JSONResponse(
            status_code=400,
            content={"message": "Invalid request body", "error": str(exc)},
        )

    doc_id = str(features_json.get("doc_id") or "checklist")
    safe_doc_id = Path(doc_id).name.replace(" ", "_")
    checklist_name = f"{safe_doc_id}.checklist.pdf"
    checklist_path = CHECKLIST_DIR / checklist_name
    try:
        _build_checklist_pdf(features_json, checklist_path)
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"message": "Checklist export failed", "error": str(exc)},
        )
    return FileResponse(
        checklist_path,
        media_type="application/pdf",
        filename=checklist_name,
    )


@app.get("/download/checklist/{pdf_name}")
def download_checklist_pdf(pdf_name: str):
    safe_name = Path(pdf_name).name
    pdf_path = CHECKLIST_DIR / safe_name
    if not pdf_path.exists():
        return JSONResponse(
            status_code=404,
            content={"message": "Checklist PDF not found", "filename": safe_name},
        )
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=safe_name,
    )


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    # No reload in batch environments (Slurm)
    uvicorn.run(app, host=host, port=port, reload=False)
