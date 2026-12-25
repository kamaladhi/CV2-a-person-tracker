"""Upload and video validation backed by ffprobe."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from service.config import ALLOWED_EXTENSIONS, MAX_DURATION_SECONDS, MAX_UPLOAD_BYTES


class ValidationError(ValueError):
    """Structured client-facing validation error."""

    def __init__(self, code: str, detail: str, status_code: int = 400) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.status_code = status_code


@dataclass
class VideoMeta:
    width: int
    height: int
    fps: float
    duration_sec: float
    nb_frames: int | None


def validate_filename_and_size(filename: str | None, size_bytes: int) -> str:
    if not filename:
        raise ValidationError("missing_filename", "Uploaded file must have a filename.")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ValidationError(
            "unsupported_file_type",
            f"Unsupported file extension '{ext or '(none)'}'. Allowed: {allowed}.",
        )
    if size_bytes <= 0:
        raise ValidationError("empty_file", "Uploaded file is empty.")
    if size_bytes > MAX_UPLOAD_BYTES:
        mb = MAX_UPLOAD_BYTES / (1024 * 1024)
        raise ValidationError(
            "file_too_large",
            f"Uploaded file exceeds the {mb:.0f} MB limit.",
            status_code=413,
        )
    return ext


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(rate_str)
    except ValueError:
        return 0.0


def probe_video(path: Path, max_duration: float = MAX_DURATION_SECONDS) -> VideoMeta:
    """Validate readability, video stream presence, and duration via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
    except FileNotFoundError as exc:
        raise ValidationError(
            "server_missing_ffprobe",
            "Server is missing ffprobe required to validate video files.",
            status_code=500,
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ValidationError("corrupt_video", "Timed out inspecting uploaded video.") from exc

    if proc.returncode != 0:
        raise ValidationError(
            "corrupt_video",
            "Uploaded file is corrupt or not a readable video.",
        )

    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ValidationError("corrupt_video", "Could not parse video metadata.") from exc

    video_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    if not video_streams:
        raise ValidationError(
            "no_video_stream",
            "Uploaded file contains no video stream (audio-only or invalid media).",
        )

    vs = video_streams[0]
    width = int(vs.get("width") or 0)
    height = int(vs.get("height") or 0)
    if width <= 0 or height <= 0:
        raise ValidationError("invalid_dimensions", "Video has invalid frame dimensions.")

    fps = _parse_fps(vs.get("avg_frame_rate")) or _parse_fps(vs.get("r_frame_rate")) or 30.0
    if fps <= 0.1 or fps > 240.0:
        fps = 30.0

    raw_dur = vs.get("duration") or info.get("format", {}).get("duration")
    nb_frames_raw = vs.get("nb_frames")
    nb_frames = int(nb_frames_raw) if nb_frames_raw and str(nb_frames_raw).isdigit() else None

    if raw_dur is not None:
        try:
            duration = float(raw_dur)
        except ValueError:
            duration = 0.0
    elif nb_frames is not None and fps > 0:
        duration = nb_frames / fps
    else:
        duration = 0.0

    if nb_frames == 0:
        raise ValidationError("empty_video", "Video contains zero readable frames.")
    if duration <= 0.0:
        # Allow short containers missing header duration; pipeline checks frame count.
        duration = 0.0
    if duration > max_duration + 0.25:
        raise ValidationError(
            "clip_too_long",
            f"Clip is {duration:.1f} s long. Maximum allowed duration is {max_duration:.0f} s.",
        )

    return VideoMeta(
        width=width,
        height=height,
        fps=fps,
        duration_sec=duration,
        nb_frames=nb_frames,
    )
