"""Single-worker background job manager so long clips never block the API."""

from __future__ import annotations

import queue
import threading
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from service.detector import YOLO11ONNXDetector
from service.pipeline import process_video
from service.validation import ValidationError, VideoMeta


@dataclass
class JobState:
    job_id: str
    input_path: Path
    output_path: Path
    meta: VideoMeta
    status: str = "queued"  # queued | processing | completed | failed
    progress: float = 0.0
    message: str = "Queued for processing"
    error: str | None = None
    result: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "status": self.status,
            "progress": round(self.progress, 3),
            "message": self.message,
        }
        if self.status == "completed":
            payload["video_url"] = f"/track/{self.job_id}/video"
            payload.update(self.result)
        elif self.status == "failed":
            payload["error"] = self.error or "processing_failed"
        return payload


class JobManager:
    """Thread-safe job store processed sequentially by one background worker."""

    def __init__(self, detector: YOLO11ONNXDetector | None) -> None:
        self.detector = detector
        self._jobs: dict[str, JobState] = {}
        self._lock = threading.Lock()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._worker = threading.Thread(target=self._run_loop, name="tracker-worker", daemon=True)
        self._worker.start()

    def submit(self, job: JobState) -> None:
        with self._lock:
            self._jobs[job.job_id] = job
        self._queue.put(job.job_id)

    def get(self, job_id: str) -> JobState | None:
        with self._lock:
            return self._jobs.get(job_id)

    def shutdown(self) -> None:
        self._queue.put(None)
        self._worker.join(timeout=5)

    def _update(self, job_id: str, **kwargs: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            for k, v in kwargs.items():
                setattr(job, k, v)

    def _run_loop(self) -> None:
        while True:
            job_id = self._queue.get()
            if job_id is None:
                break
            job = self.get(job_id)
            if job is None:
                continue

            if self.detector is None:
                self._update(
                    job_id,
                    status="failed",
                    progress=0.0,
                    error="model_not_loaded",
                    message="Detector model is not loaded on the server.",
                )
                continue

            self._update(job_id, status="processing", progress=0.02, message="Starting tracking...")

            def _progress(frac: float, msg: str) -> None:
                self._update(job_id, progress=frac, message=msg)

            try:
                result = process_video(
                    input_path=job.input_path,
                    output_path=job.output_path,
                    meta=job.meta,
                    detector=self.detector,
                    progress_cb=_progress,
                )
                self._update(
                    job_id,
                    status="completed",
                    progress=1.0,
                    message="Tracking complete",
                    result=result,
                )
            except ValidationError as exc:
                self._update(
                    job_id,
                    status="failed",
                    progress=0.0,
                    error=exc.code,
                    message=exc.detail,
                )
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                self._update(
                    job_id,
                    status="failed",
                    progress=0.0,
                    error="processing_failed",
                    message=f"Internal processing error: {exc}",
                )
            finally:
                # Remove raw uploaded clip once finished to save disk space.
                try:
                    job.input_path.unlink(missing_ok=True)
                except OSError:
                    pass
