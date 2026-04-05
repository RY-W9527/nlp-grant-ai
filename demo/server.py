import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Any
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas

from src.all_type_parser.all_type_parser import parse_and_save as parse_pdf_to_json
from feature_extractions import run_features as run_features_module
from src.feature_eng.nlp_feature import extract_nlp_features

ROOT_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = ROOT_DIR / "public"
PROJECT_ROOT = ROOT_DIR.parent
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
CHECKLIST_DIR = SAMPLES_DIR / "checklist_pdfs"

# In-memory job store for upload progress
JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = Lock()

app = FastAPI()
app.mount("/static", StaticFiles(directory=PUBLIC_DIR), name="static")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _initial_steps() -> list[dict[str, Any]]:
    return [
        {"key": "upload", "title": "Upload file", "status": "done", "progress": 10},
        {"key": "parse_pdf", "title": "Parse PDF", "status": "pending", "progress": 0},
        {"key": "run_nlp", "title": "Run NLP feature extraction", "status": "pending", "progress": 0},
        {"key": "prepare_features", "title": "Prepare feature extraction", "status": "pending", "progress": 0},
        {"key": "run_orcid", "title": "Run ORCID extraction", "status": "pending", "progress": 0},
        {"key": "run_non_orcid", "title": "Run non-ORCID extraction", "status": "pending", "progress": 0},
        {"key": "load_features", "title": "Load feature output", "status": "pending", "progress": 0},
        {"key": "build_checklist", "title": "Generate checklist", "status": "pending", "progress": 0},
        {"key": "finish", "title": "Complete", "status": "pending", "progress": 0},
    ]


def _set_job_status(
    job_id: str,
    *,
    status: str | None = None,
    phase: str | None = None,
    detail: str | None = None,
    progress: int | None = None,
    step_key: str | None = None,
    step_status: str | None = None,
    error: str | None = None,
) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        if status is not None:
            job["status"] = status
        if phase is not None:
            job["phase"] = phase
        if detail is not None:
            job["detail"] = detail
        if progress is not None:
            job["progress"] = int(max(0, min(100, progress)))
        if error is not None:
            job["error"] = error
        if step_key and step_status:
            for step in job["steps"]:
                if step["key"] == step_key:
                    step["status"] = step_status
                    if progress is not None:
                        step["progress"] = job["progress"]
                    break
        job["updated_at"] = _now_iso()


def _mark_step_done(job_id: str, step_key: str, progress: int) -> None:
    _set_job_status(job_id, step_key=step_key, step_status="done", progress=progress)


def _mark_step_skipped(job_id: str, step_key: str, progress: int) -> None:
    _set_job_status(job_id, step_key=step_key, step_status="skipped", progress=progress)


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


def _run_upload_pipeline(job_id: str, filename: str, file_size: int, saved_pdf_path: Path) -> None:
    try:
        _set_job_status(
            job_id,
            status="running",
            phase="parse_pdf",
            detail="Parsing PDF structure",
            progress=20,
            step_key="parse_pdf",
            step_status="running",
        )
        json_path = parse_pdf_to_json(str(saved_pdf_path))
        _mark_step_done(job_id, "parse_pdf", 35)

        _set_job_status(
            job_id,
            phase="run_nlp",
            detail="Running NLP feature extraction",
            progress=38,
            step_key="run_nlp",
            step_status="running",
        )
        nlp_features = {}
        try:
            parsed_data = json.loads(Path(json_path).read_text(encoding="utf-8"))
            nlp_features = extract_nlp_features(parsed_data)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            nlp_features = {"error": f"NLP feature extraction failed: {exc}"}
        _mark_step_done(job_id, "run_nlp", 45)

        _set_job_status(
            job_id,
            phase="prepare_features",
            detail="Preparing feature extraction job",
            progress=52,
            step_key="prepare_features",
            step_status="running",
        )

        output_dir = Path(os.getenv("FEATURE_OUTPUT_DIR", SAMPLES_DIR / "features_out"))
        cache_dir = Path(os.getenv("FEATURE_CACHE_DIR", SAMPLES_DIR / ".llm_cache"))
        model = os.getenv("FEATURE_MODEL", "llama3.2:3b")
        _mark_step_done(job_id, "prepare_features", 58)

        def _run_non_orcid_features() -> tuple[int, Path]:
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
                    "--skip-orcid",
                ]
                exit_code_local = run_features_module.main()
            finally:
                sys.argv = argv_backup
            features_out_local = output_dir / f"{Path(json_path).stem}.features.json"
            return exit_code_local, features_out_local

        def _run_orcid_enrichment() -> dict[str, Any]:
            try:
                doc = run_features_module.load_json(Path(json_path))
                applicants = run_features_module.get_applicant_orcids(doc)
            except Exception:
                return {
                    "available": False,
                    "enabled": False,
                    "applicants": [],
                    "team_metrics": {},
                }
            orcid_available = bool(getattr(run_features_module, "ORCID_AVAILABLE", False))
            if not orcid_available:
                return {
                    "available": False,
                    "enabled": False,
                    "applicants": applicants,
                    "team_metrics": {},
                }

            try:
                team_metrics = run_features_module.calculate_team_metrics(
                    applicants,
                    orcid_max_works=int(os.getenv("ORCID_MAX_WORKS", "120")),
                    orcid_max_dois=int(os.getenv("ORCID_MAX_DOIS", "60")),
                    orcid_workers=int(os.getenv("ORCID_WORKERS", "3")),
                    openalex_workers=int(os.getenv("OPENALEX_WORKERS", "8")),
                    openalex_sleep=float(os.getenv("OPENALEX_SLEEP", "0.0")),
                )
            except Exception:
                team_metrics = {}
            return {
                "available": True,
                "enabled": True,
                "applicants": applicants,
                "team_metrics": team_metrics,
            }

        _set_job_status(
            job_id,
            phase="run_parallel_extraction",
            detail="Running ORCID and non-ORCID extraction in parallel",
            progress=62,
            step_key="run_orcid",
            step_status="running",
        )
        _set_job_status(
            job_id,
            step_key="run_non_orcid",
            step_status="running",
            progress=62,
        )

        orcid_block: dict[str, Any] = {}
        exit_code = 1
        features_out = output_dir / f"{Path(json_path).stem}.features.json"
        with ThreadPoolExecutor(max_workers=2) as ex:
            fut_orcid = ex.submit(_run_orcid_enrichment)
            fut_non_orcid = ex.submit(_run_non_orcid_features)
            orcid_done = False
            non_orcid_done = False
            while not (orcid_done and non_orcid_done):
                if not orcid_done and fut_orcid.done():
                    orcid_block = fut_orcid.result()
                    orcid_done = True
                    _mark_step_done(job_id, "run_orcid", 74 if not non_orcid_done else 86)
                if not non_orcid_done and fut_non_orcid.done():
                    exit_code, features_out = fut_non_orcid.result()
                    non_orcid_done = True
                    _mark_step_done(job_id, "run_non_orcid", 82 if not orcid_done else 88)
                if not (orcid_done and non_orcid_done):
                    time.sleep(0.2)

        _set_job_status(
            job_id,
            phase="load_features",
            detail="Loading and merging extracted feature outputs",
            progress=89,
            step_key="load_features",
            step_status="running",
        )

        if exit_code != 0:
            raise RuntimeError(f"Non-ORCID feature extraction failed with exit code {exit_code}")
        if not features_out.exists():
            raise FileNotFoundError(f"Feature output not found: {features_out}")

        features_json = None
        if features_out.exists():
            features_json = json.loads(features_out.read_text(encoding="utf-8"))
            if isinstance(features_json, dict):
                features_obj = features_json.get("features")
                if not isinstance(features_obj, dict):
                    features_obj = {}
                features_obj["orcid"] = orcid_block
                features_json["features"] = features_obj
                features_out.write_text(
                    json.dumps(features_json, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        _mark_step_done(job_id, "load_features", 90)

        _set_job_status(
            job_id,
            phase="build_checklist",
            detail="Generating checklist PDF",
            progress=92,
            step_key="build_checklist",
            step_status="running",
        )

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
                _mark_step_done(job_id, "build_checklist", 95)
            except Exception as checklist_exc:
                checklist_pdf_error = str(checklist_exc)
                _set_job_status(
                    job_id,
                    detail="Checklist generation failed, but feature extraction succeeded",
                    progress=95,
                    step_key="build_checklist",
                    step_status="error",
                )
        else:
            _mark_step_skipped(job_id, "build_checklist", 95)

        response = {
            "message": "Upload successful",
            "filename": filename,
            "size": file_size,
            "pdf_path": str(saved_pdf_path),
            "json_path": str(json_path),
            "features_output": str(features_out),
            "features_exit_code": exit_code,
            "features_json": features_json,
            "checklist_pdf_path": checklist_pdf_path,
            "checklist_pdf_download_url": checklist_pdf_download_url,
            "checklist_pdf_error": checklist_pdf_error,
            "nlp_features": nlp_features,
        }

        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job is not None:
                job["result"] = response

        _set_job_status(
            job_id,
            status="done",
            phase="finish",
            detail="Completed",
            progress=100,
            step_key="finish",
            step_status="done",
        )
    except Exception as exc:
        _set_job_status(
            job_id,
            status="error",
            phase="failed",
            detail="Processing failed",
            error=str(exc),
        )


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
async def upload_pdf(background_tasks: BackgroundTasks, pdf: UploadFile = File(...)):
    file_bytes = await pdf.read()
    filename = Path(pdf.filename or "unknown.pdf").name

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    saved_pdf_path = SAMPLES_DIR / filename
    saved_pdf_path.write_bytes(file_bytes)

    job_id = str(uuid4())
    now = _now_iso()
    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "phase": "queued",
            "detail": "Job created, waiting to start",
            "progress": 10,
            "filename": filename,
            "size": len(file_bytes),
            "created_at": now,
            "updated_at": now,
            "steps": _initial_steps(),
            "result": None,
            "error": None,
        }

    background_tasks.add_task(
        _run_upload_pipeline,
        job_id,
        filename,
        len(file_bytes),
        saved_pdf_path,
    )

    return JSONResponse(
        status_code=202,
        content={
            "message": "Upload accepted",
            "job_id": job_id,
            "filename": filename,
            "size": len(file_bytes),
        },
    )


@app.get("/progress/{job_id}")
def get_progress(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return JSONResponse(
                status_code=404,
                content={"message": "Job not found", "job_id": job_id},
            )
        payload = {
            "job_id": job["job_id"],
            "status": job["status"],
            "phase": job["phase"],
            "detail": job["detail"],
            "progress": job["progress"],
            "filename": job["filename"],
            "size": job["size"],
            "created_at": job["created_at"],
            "updated_at": job["updated_at"],
            "steps": job["steps"],
            "error": job["error"],
        }
    return JSONResponse(content=payload)


@app.get("/result/{job_id}")
def get_result(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return JSONResponse(
                status_code=404,
                content={"message": "Job not found", "job_id": job_id},
            )
        if job["status"] == "error":
            return JSONResponse(
                status_code=500,
                content={
                    "message": "Processing failed",
                    "job_id": job_id,
                    "error": job["error"] or "Unknown error",
                },
            )
        if job["status"] != "done" or job["result"] is None:
            return JSONResponse(
                status_code=409,
                content={
                    "message": "Job not finished",
                    "job_id": job_id,
                    "status": job["status"],
                    "progress": job["progress"],
                },
            )
        result = job["result"]
    return JSONResponse(content=result)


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
