from pathlib import Path
import os
import sys
import json

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import json

from src.pdf_parser.pdf_parser import extract_and_save_all_big_boxes
from feature_extractions import run_features as run_features_module

ROOT_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = ROOT_DIR / "public"
PROJECT_ROOT = ROOT_DIR.parent
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"



app = FastAPI()
app.mount("/static", StaticFiles(directory=PUBLIC_DIR), name="static")


@app.get("/")
def serve_index():
    return FileResponse(PUBLIC_DIR / "index.html")

@app.get("/result")
def serve_result():
    return FileResponse(PUBLIC_DIR / "result.html")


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

        response = {
            "message": "Upload successful",
            "filename": filename,
            "size": len(file_bytes),
            "pdf_path": str(saved_pdf_path),
            "json_path": str(json_path),
            "features_output": str(features_out),
            "features_exit_code": exit_code,
            "features_json": features_json,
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

if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    # No reload in batch environments (Slurm)
    uvicorn.run("demo.server:app", host=host, port=port, reload=False)
