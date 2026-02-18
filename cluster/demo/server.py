import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from src.pdf_parser.pdf_parser import extract_and_save_all_big_boxes
from feature_extractions import run_features as run_features_module

ROOT_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = ROOT_DIR / "public"
PROJECT_ROOT = ROOT_DIR.parent
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"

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
        {"key": "prepare_features", "title": "Prepare feature extraction", "status": "pending", "progress": 0},
        {"key": "run_orcid", "title": "Run ORCID extraction", "status": "pending", "progress": 0},
        {"key": "run_non_orcid", "title": "Run non-ORCID extraction", "status": "pending", "progress": 0},
        {"key": "load_features", "title": "Load feature output", "status": "pending", "progress": 0},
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
        json_path = extract_and_save_all_big_boxes(pdf_path=str(saved_pdf_path))
        _mark_step_done(job_id, "parse_pdf", 45)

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
        # Speed-oriented defaults; override with env vars on cluster if needed.
        orcid_workers = os.getenv("ORCID_WORKERS", "6")
        openalex_workers = os.getenv("OPENALEX_WORKERS", "16")
        orcid_max_works = os.getenv("ORCID_MAX_WORKS", "80")
        orcid_max_dois = os.getenv("ORCID_MAX_DOIS", "25")
        openalex_sleep = os.getenv("OPENALEX_SLEEP", "0.0")
        _mark_step_done(job_id, "prepare_features", 58)

        _set_job_status(
            job_id,
            phase="run_parallel_extraction",
            detail="Running ORCID and non-ORCID extraction",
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
                "--orcid-workers",
                str(orcid_workers),
                "--openalex-workers",
                str(openalex_workers),
                "--orcid-max-works",
                str(orcid_max_works),
                "--orcid-max-dois",
                str(orcid_max_dois),
                "--openalex-sleep",
                str(openalex_sleep),
            ]
            exit_code = run_features_module.main()
        finally:
            sys.argv = argv_backup
        _mark_step_done(job_id, "run_orcid", 82)
        _mark_step_done(job_id, "run_non_orcid", 86)

        features_out = output_dir / f"{Path(json_path).stem}.features.json"

        _set_job_status(
            job_id,
            phase="load_features",
            detail="Loading and merging extracted feature outputs",
            progress=88,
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
        _mark_step_done(job_id, "load_features", 93)

        response = {
            "message": "Upload successful",
            "filename": filename,
            "size": file_size,
            "pdf_path": str(saved_pdf_path),
            "json_path": str(json_path),
            "features_output": str(features_out),
            "features_exit_code": exit_code,
            "features_json": features_json,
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
    return FileResponse(PUBLIC_DIR / "index.html")


@app.get("/result")
def serve_result():
    return FileResponse(PUBLIC_DIR / "result.html")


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


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    # No reload in batch environments (Slurm)
    uvicorn.run("demo.server:app", host=host, port=port, reload=False)
