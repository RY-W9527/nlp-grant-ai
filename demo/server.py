from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = ROOT_DIR / "public"
import uvicorn



app = FastAPI()
app.mount("/static", StaticFiles(directory=PUBLIC_DIR), name="static")


@app.get("/")
def serve_index():
    return FileResponse(PUBLIC_DIR / "index.html")


@app.post("/upload")
async def upload_pdf(pdf: UploadFile = File(...)):
    file_bytes = await pdf.read()
    response = {
        "message": "Upload successful",
        "filename": pdf.filename or "unknown.pdf",
        "size": len(file_bytes),
        "note": "Sample response from the backend",
    }
    return JSONResponse(content=response)

if __name__ == "__main__":

    uvicorn.run("demo.server:app", host="127.0.0.1", port=8000, reload=True)