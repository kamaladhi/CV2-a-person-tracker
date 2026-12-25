"""FastAPI application exposing /health, /track, /track/{job_id}, and /track/{job_id}/video."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from service.config import (
    DATA_TMP_DIR,
    DETECTOR_CONF_THRESHOLD,
    DETECTOR_INPUT_SIZE,
    DETECTOR_NMS_IOU,
    ENABLE_CMC,
    MAX_UPLOAD_BYTES,
    MODEL_PATH,
    TRACKER_VERSION,
)
from service.detector import YOLO11ONNXDetector
from service.jobs import JobManager, JobState
from service.validation import ValidationError, probe_video, validate_filename_and_size

_detector: YOLO11ONNXDetector | None = None
_jobs: JobManager | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _detector, _jobs
    DATA_TMP_DIR.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists():
        _detector = YOLO11ONNXDetector(
            model_path=MODEL_PATH,
            input_size=DETECTOR_INPUT_SIZE,
            conf_threshold=DETECTOR_CONF_THRESHOLD,
            nms_iou=DETECTOR_NMS_IOU,
        )
    else:
        _detector = None
    _jobs = JobManager(_detector)
    yield
    if _jobs is not None:
        _jobs.shutdown()


app = FastAPI(title="RSKD CV-2 Tracking Service", version=TRACKER_VERSION, lifespan=lifespan)


def _error_response(code: str, detail: str, status_code: int) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": code, "detail": detail})


@app.get("/health")
def health() -> dict:
    ready = _detector is not None and _jobs is not None
    return {
        "status": "ready" if ready else "not_ready",
        "tracker_version": TRACKER_VERSION,
        "model_loaded": _detector is not None,
        "cmc_enabled": ENABLE_CMC,
    }


@app.post("/track", status_code=202)
async def create_track_job(file: UploadFile = File(...)):
    if _jobs is None or _detector is None:
        return _error_response("service_not_ready", "Detector model is not loaded.", 503)

    job_id = uuid.uuid4().hex
    job_dir = DATA_TMP_DIR / job_id
    try:
        ext = validate_filename_and_size(file.filename, size_bytes=1)
        job_dir.mkdir(parents=True, exist_ok=True)
        input_path = job_dir / f"input{ext}"

        total_bytes = 0
        with input_path.open("wb") as out:
            while chunk := await file.read(1 << 20):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    out.close()
                    input_path.unlink(missing_ok=True)
                    raise ValidationError(
                        "file_too_large",
                        f"Uploaded file exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
                        status_code=413,
                    )
                out.write(chunk)

        validate_filename_and_size(file.filename, size_bytes=total_bytes)
        meta = probe_video(input_path)
    except ValidationError as exc:
        if job_dir.exists():
            for p in job_dir.iterdir():
                p.unlink(missing_ok=True)
            job_dir.rmdir()
        return _error_response(exc.code, exc.detail, exc.status_code)
    finally:
        await file.close()

    output_path = job_dir / "output.mp4"
    job = JobState(
        job_id=job_id,
        input_path=input_path,
        output_path=output_path,
        meta=meta,
    )
    _jobs.submit(job)
    return {"job_id": job_id, "status": "queued"}


@app.get("/track/{job_id}")
def get_track_job(job_id: str):
    if _jobs is None:
        return _error_response("service_not_ready", "Tracking service is initializing.", 503)
    job = _jobs.get(job_id)
    if job is None:
        return _error_response("job_not_found", f"No job found with ID '{job_id}'.", 404)
    return job.to_dict()


@app.get("/track/{job_id}/video")
def get_track_video(job_id: str):
    if _jobs is None:
        return _error_response("service_not_ready", "Tracking service is initializing.", 503)
    job = _jobs.get(job_id)
    if job is None:
        return _error_response("job_not_found", f"No job found with ID '{job_id}'.", 404)
    if job.status != "completed":
        return _error_response(
            "video_not_ready",
            f"Job '{job_id}' is currently '{job.status}'.",
            409,
        )
    if not Path(job.output_path).exists():
        return _error_response("video_missing", "Annotated output video is missing.", 404)
    return FileResponse(
        path=str(job.output_path),
        media_type="video/mp4",
        filename=f"tracked_{job_id[:8]}.mp4",
    )
