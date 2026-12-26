"""
app.py
======
Simple single-page web application for MoveCheck-TUG clinical testing.

Run locally:
    python app.py

Deploy with Docker (e.g. Hugging Face Spaces / Railway / Render):
    uvicorn app:app --host 0.0.0.0 --port 7860
"""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from movecheck.pipeline import TUGPipeline

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
CONFIG_PATH = ROOT_DIR / "configs" / "default_config.yaml"
MODEL_PATH = ROOT_DIR / "models" / "pose_landmarker_full.task"
JOBS_ROOT = Path(tempfile.gettempdir()) / "movecheck_tug_web_jobs"
JOBS_ROOT.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_UPLOAD_BYTES = int(os.environ.get("MOVECHECK_MAX_UPLOAD_MB", "250")) * 1024 * 1024
JOB_TTL_SECONDS = int(os.environ.get("MOVECHECK_JOB_TTL_SEC", "3600"))

app = FastAPI(title="MoveCheck-TUG", version="0.1.0")

_pipeline_lock = threading.Lock()
_pipeline_instance: Optional[TUGPipeline] = None


def _get_pipeline() -> TUGPipeline:
    """Lazily initializes and reuses the MoveCheck-TUG pipeline."""
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = TUGPipeline(
            config_path=CONFIG_PATH if CONFIG_PATH.is_file() else None,
            model_path=MODEL_PATH,
        )
    return _pipeline_instance


def _sanitize_filename(filename: str) -> str:
    """Strips directory components and unsafe characters from an uploaded filename."""
    base = Path(filename or "trial.mp4").name
    cleaned = re.sub(r"[^A-Za-z0-9._ -]+", "_", base).strip(" .")
    return cleaned or "trial.mp4"


def _cleanup_old_jobs() -> None:
    """Removes temporary job folders older than JOB_TTL_SECONDS."""
    now = time.time()
    for entry in JOBS_ROOT.iterdir():
        if not entry.is_dir():
            continue
        try:
            if (now - entry.stat().st_mtime) > JOB_TTL_SECONDS:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            pass


def _transcode_h264(video_path: Path) -> bool:
    """Converts OpenCV mp4v output to browser-playable H.264 if ffmpeg is available."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not video_path.is_file():
        return False

    tmp_out = video_path.with_suffix(".h264.mp4")
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_out),
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
        if proc.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 0:
            tmp_out.replace(video_path)
            return True
    except (OSError, subprocess.SubprocessError):
        pass
    finally:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
    return False


def _resolve_job_output_dir(job_id: str) -> Path:
    """Validates job_id and locates its trial output directory."""
    if not re.fullmatch(r"[0-9a-f]{12}", job_id):
        raise HTTPException(status_code=404, detail="Job not found.")
    out_root = JOBS_ROOT / job_id / "outputs"
    if not out_root.is_dir():
        raise HTTPException(status_code=404, detail="Job outputs not found or expired.")
    subdirs = [p for p in out_root.iterdir() if p.is_dir()]
    if not subdirs:
        raise HTTPException(status_code=404, detail="No output files found for this job.")
    return subdirs[0]


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serves the single-page web interface."""
    html_path = WEB_DIR / "index.html"
    if not html_path.is_file():
        raise HTTPException(status_code=500, detail="Web UI file missing.")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> Dict[str, Any]:
    """Basic readiness endpoint for local checks and cloud health probes."""
    return {
        "status": "ok",
        "model_present": MODEL_PATH.is_file(),
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
    }


@app.post("/analyze")
def analyze_video(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Processes an uploaded TUG video and returns clinical metrics + output file URLs."""
    _cleanup_old_jobs()

    safe_name = _sanitize_filename(file.filename or "trial.mp4")
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}.",
        )

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_ROOT / job_id
    input_dir = job_dir / "input"
    output_dir = job_dir / "outputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    upload_path = input_dir / safe_name
    written = 0
    try:
        with upload_path.open("wb") as out_f:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Video exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.",
                    )
                out_f.write(chunk)
    except HTTPException:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {exc}") from exc
    finally:
        file.file.close()

    if written == 0:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        with _pipeline_lock:
            pipeline = _get_pipeline()
            result = pipeline.process_video(
                video_path=upload_path,
                save_overlay=True,
                save_csv=True,
                save_frame_data=True,
                save_json=True,
                save_report=True,
                output_dir=output_dir,
                verbose=False,
            )
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=422, detail=f"Video analysis failed: {exc}") from exc
    finally:
        # Remove raw uploaded input once processing finishes to save disk space
        shutil.rmtree(input_dir, ignore_errors=True)

    stem = upload_path.stem
    trial_dir = output_dir / stem
    annotated_path = trial_dir / f"{stem}_annotated.mp4"
    h264_ready = _transcode_h264(annotated_path)

    files: List[Dict[str, Any]] = []
    if trial_dir.is_dir():
        for artifact in sorted(trial_dir.iterdir()):
            if artifact.is_file():
                files.append(
                    {
                        "name": artifact.name,
                        "url": f"/download/{job_id}/{artifact.name}",
                        "size_bytes": artifact.stat().st_size,
                    }
                )

    metrics = result.as_dict()
    video_name = f"{stem}_annotated.mp4"
    report_name = f"{stem}_report.html"

    return {
        "job_id": job_id,
        "folder_name": stem,
        "tracking_valid": bool(result.tracking_valid),
        "tracking_status": metrics.get("tracking_status", "VALID"),
        "h264_ready": h264_ready,
        "metrics": metrics,
        "files": files,
        "video_url": f"/download/{job_id}/{video_name}" if annotated_path.is_file() else None,
        "report_url": f"/download/{job_id}/{report_name}" if (trial_dir / report_name).is_file() else None,
        "zip_url": f"/download/{job_id}/all.zip",
    }


@app.get("/download/{job_id}/all.zip")
def download_zip(job_id: str) -> StreamingResponse:
    """Streams all generated artifacts for a job as a single ZIP archive."""
    trial_dir = _resolve_job_output_dir(job_id)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for artifact in sorted(trial_dir.iterdir()):
            if artifact.is_file():
                zf.write(artifact, arcname=f"{trial_dir.name}/{artifact.name}")
    buf.seek(0)
    zip_filename = f"{trial_dir.name}_outputs.zip"
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{zip_filename}"'},
    )


@app.get("/download/{job_id}/{filename}")
def download_file(job_id: str, filename: str) -> FileResponse:
    """Serves a single generated output artifact safely from the job folder."""
    trial_dir = _resolve_job_output_dir(job_id)
    if Path(filename).name != filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    target = trial_dir / filename
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Output file not found.")
    return FileResponse(path=target)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "7860"))
    print(f"\nMoveCheck-TUG Web App running at: http://localhost:{port}\n")
    uvicorn.run("app:app", host="0.0.0.0", port=port)
