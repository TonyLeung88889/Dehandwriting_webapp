"""
FastAPI Backend for ExamClean AI (Vision-to-Code Dehandwriting Web App).
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

from backend.pipeline_engine import MODELS, rerender_html_to_pdf, run_dehandwriting_job

APP_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_HTML = APP_ROOT / "frontend" / "index.html"
JOBS_DIR = APP_ROOT / "jobs_data"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_GCP_PROJECT = os.environ.get("GCP_PROJECT_ID", "dehandwriting-515403")
DEFAULT_DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-ai/deepseek-v4.1-flash-1017-maas")


def resolve_default_checkpoint() -> Path | None:
    env_ckpt = os.environ.get("UNET_CHECKPOINT", "").strip()
    candidates = [
        Path(env_ckpt) if env_ckpt else None,
        APP_ROOT / "models" / "best_seg_unet_v6.pt",
        APP_ROOT / "models" / "best_seg_unet.pt",
    ]
    for c in candidates:
        if c is not None and c.exists():
            return c
    return None


app = FastAPI(title="ExamClean AI — Vision-to-Code Dehandwriting Web App", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job store (sufficient for single-user / Mac mini / Colab deployment)
JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


class RerenderRequest(BaseModel):
    html: str


@app.get("/", response_class=HTMLResponse)
def serve_index() -> HTMLResponse:
    if not FRONTEND_HTML.exists():
        raise HTTPException(status_code=500, detail="frontend/index.html not found")
    return HTMLResponse(FRONTEND_HTML.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    ckpt = resolve_default_checkpoint()
    return {
        "status": "ok",
        "device": MODELS.detect_device_name(),
        "default_gcp_project": DEFAULT_GCP_PROJECT,
        "default_model": DEFAULT_DEEPSEEK_MODEL,
        "unet_checkpoint": ckpt.name if ckpt else None,
    }


@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    pages: str = Form(""),
    dpi: int = Form(300),
    use_critic: bool = Form(True),
    use_unet: bool = Form(True),
    gcp_project: str = Form(DEFAULT_GCP_PROJECT),
    workers: int = Form(4),
) -> dict[str, Any]:
    filename = file.filename or "upload.pdf"
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".png", ".jpg", ".jpeg"}:
        raise HTTPException(status_code=400, detail="僅支援 PDF、PNG 或 JPG 檔案。")

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    orig_path = job_dir / f"original{suffix}"
    with orig_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    out_pdf = job_dir / "reconstructed.pdf"
    out_html = job_dir / "reconstructed.html"
    out_audit = job_dir / "reconstructed.audit.json"

    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "filename": filename,
            "orig_suffix": suffix,
            "status": "queued",
            "stage": "queued",
            "progress": 0,
            "logs": [f"已上傳 {filename}，排隊開始處理..."],
            "created_at": time.time(),
            "error": None,
            "summary": None,
        }

    def _progress_cb(stage: str, done: int, total: int, msg: str) -> None:
        pct = int(round(100 * done / max(1, total)))
        with JOBS_LOCK:
            job = JOBS[job_id]
            job["stage"] = stage
            job["progress"] = max(job["progress"], min(100, pct))
            job["logs"].append(msg)
            if len(job["logs"]) > 200:
                job["logs"] = job["logs"][-200:]

    def _worker() -> None:
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "running"
        try:
            ckpt = resolve_default_checkpoint() if use_unet else None
            summary = run_dehandwriting_job(
                input_path=orig_path,
                out_pdf=out_pdf,
                out_html=out_html,
                out_audit=out_audit,
                gcp_project=gcp_project.strip() or DEFAULT_GCP_PROJECT,
                deepseek_model=DEFAULT_DEEPSEEK_MODEL,
                checkpoint_path=ckpt,
                use_unet=bool(use_unet and ckpt is not None),
                use_critic=use_critic,
                dpi=max(150, min(300, int(dpi))),
                pages_spec=pages.strip(),
                workers=max(1, min(6, int(workers))),
                progress_cb=_progress_cb,
            )
            with JOBS_LOCK:
                JOBS[job_id]["status"] = "done"
                JOBS[job_id]["progress"] = 100
                JOBS[job_id]["summary"] = summary
        except Exception as exc:
            with JOBS_LOCK:
                JOBS[job_id]["status"] = "error"
                JOBS[job_id]["error"] = str(exc)
                JOBS[job_id]["logs"].append(f"[ERROR] {exc}")

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="找不到任務 ID")
        data = dict(job)
    data["urls"] = {
        "original": f"/api/jobs/{job_id}/original",
        "result_pdf": f"/api/jobs/{job_id}/result.pdf",
        "result_html": f"/api/jobs/{job_id}/result.html",
    }
    return data


@app.get("/api/jobs/{job_id}/original")
def get_original_file(job_id: str) -> FileResponse:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Not found")
    path = JOBS_DIR / job_id / f"original{job['orig_suffix']}"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Original file missing")
    media = "application/pdf" if job["orig_suffix"] == ".pdf" else "image/png"
    return FileResponse(path, media_type=media)


@app.get("/api/jobs/{job_id}/result.pdf")
def get_result_pdf(job_id: str, download: bool = False) -> FileResponse:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Not found")
    path = JOBS_DIR / job_id / "reconstructed.pdf"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Result PDF not ready")
    stem = Path(job["filename"]).stem
    if download:
        return FileResponse(path, media_type="application/pdf", filename=f"{stem}_clean.pdf")
    return FileResponse(path, media_type="application/pdf")


@app.get("/api/jobs/{job_id}/result.html")
def get_result_html(job_id: str, download: bool = False) -> FileResponse:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Not found")
    path = JOBS_DIR / job_id / "reconstructed.html"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Result HTML not ready")
    stem = Path(job["filename"]).stem
    if download:
        return FileResponse(path, media_type="text/html; charset=utf-8", filename=f"{stem}_clean.html")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@app.post("/api/jobs/{job_id}/rerender")
def rerender_job(job_id: str, req: RerenderRequest) -> JSONResponse:
    with JOBS_LOCK:
        if job_id not in JOBS:
            raise HTTPException(status_code=404, detail="Not found")
    job_dir = JOBS_DIR / job_id
    out_html = job_dir / "reconstructed.html"
    out_pdf = job_dir / "reconstructed.pdf"
    out_html.write_text(req.html, encoding="utf-8")
    rerender_html_to_pdf(req.html, out_pdf)
    return JSONResponse({"status": "ok", "ts": int(time.time() * 1000)})
