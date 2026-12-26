"""Streaming video processing pipeline: decode -> detect -> track -> draw -> H.264."""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from service.config import ENABLE_CMC, MAX_DURATION_SECONDS, MAX_FRAME_WIDTH, TRACKER_CONFIG_PATH
from service.detector import YOLO11ONNXDetector
from service.validation import ValidationError, VideoMeta
from tracker import TrackConfig, Tracker
from tracker.cmc import AffineCMC


def _color_for_id(track_id: int) -> tuple[int, int, int]:
    """Deterministic vivid BGR color per track ID."""
    hue = (track_id * 47) % 180
    hsv = np.uint8([[[hue, 220, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def load_tracker_params() -> tuple[TrackConfig, dict]:
    """Load frozen MOT17-tuned tracker/CMC config if present, else sane defaults."""
    if TRACKER_CONFIG_PATH.exists():
        raw = json.loads(TRACKER_CONFIG_PATH.read_text(encoding="utf-8"))
        cfg = TrackConfig(**raw.get("tracker", {}))
        cmc_kwargs = raw.get("cmc", {})
        # For live YOLO11n inference, detector.py already applies DETECTOR_CONF_THRESHOLD.
        cfg.det_conf_threshold = 0.0
        return cfg, cmc_kwargs
    return TrackConfig(iou_threshold=0.3, min_hits=3, max_lost_seconds=2.5, det_conf_threshold=0.0), {}


def _target_dimensions(orig_w: int, orig_h: int, max_width: int = MAX_FRAME_WIDTH) -> tuple[int, int]:
    w, h = orig_w, orig_h
    if max_width > 0 and w > max_width:
        scale = max_width / float(w)
        w = max_width
        h = int(round(h * scale))
    # libx264 + yuv420p require even width and height.
    w = max(w - (w % 2), 2)
    h = max(h - (h % 2), 2)
    return w, h


def _open_ffmpeg_encoder(output_path: Path, width: int, height: int, fps: float) -> subprocess.Popen:
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.4f}",
        "-i",
        "-",
        "-an",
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
        str(output_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def process_video(
    input_path: Path,
    output_path: Path,
    meta: VideoMeta,
    detector: YOLO11ONNXDetector,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict:
    """Run full streaming tracking pipeline and return result metadata."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValidationError("corrupt_video", "OpenCV could not open the uploaded video.")

    fps = meta.fps if meta.fps > 0 else 30.0
    dt = 1.0 / fps
    max_frames = int(round((MAX_DURATION_SECONDS + 0.5) * fps))
    est_total = meta.nb_frames or max(int(round(meta.duration_sec * fps)), 1)

    t_start = time.perf_counter()
    ok_first, first_frame = cap.read()
    if not ok_first or first_frame is None:
        cap.release()
        raise ValidationError("empty_video", "Video contained zero decodable frames.")

    # Use decoded frame shape (not raw ffprobe metadata) so rotated portrait
    # phone clips keep their true aspect ratio.
    out_w, out_h = _target_dimensions(first_frame.shape[1], first_frame.shape[0])

    track_cfg, cmc_kwargs = load_tracker_params()
    cmc = AffineCMC(scale_x=1.0, scale_y=1.0, **cmc_kwargs) if ENABLE_CMC else None
    tracker = Tracker(config=track_cfg, cmc=cmc)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    proc = _open_ffmpeg_encoder(output_path, out_w, out_h, fps)

    track_summaries: dict[int, dict] = {}
    t_decode = 0.0
    t_detect = 0.0
    t_track = 0.0
    t_encode = 0.0

    frame_idx = 0
    pending_frame: np.ndarray | None = first_frame
    try:
        while True:
            t0 = time.perf_counter()
            if pending_frame is not None:
                frame = pending_frame
                pending_frame = None
            else:
                ok, frame = cap.read()
                if not ok:
                    break
            if frame.shape[1] != out_w or frame.shape[0] != out_h:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            t1 = time.perf_counter()
            t_decode += t1 - t0

            if frame_idx >= max_frames:
                raise ValidationError(
                    "clip_too_long",
                    f"Clip exceeded the {MAX_DURATION_SECONDS:.0f} s maximum duration.",
                )

            dets = detector.detect(frame)
            t2 = time.perf_counter()
            t_detect += t2 - t1

            outputs = tracker.update(dets, dt=dt, frame=frame)
            t3 = time.perf_counter()
            t_track += t3 - t2

            timestamp = frame_idx * dt
            for trk in outputs:
                x1, y1, x2, y2 = [int(round(v)) for v in trk.box]
                color = _color_for_id(trk.track_id)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"ID {trk.track_id}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                ty = max(y1 - 6, th + 4)
                cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), color, -1)
                cv2.putText(
                    frame,
                    label,
                    (x1 + 3, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (15, 15, 15),
                    2,
                    cv2.LINE_AA,
                )

                rec = track_summaries.get(trk.track_id)
                if rec is None:
                    track_summaries[trk.track_id] = {
                        "id": trk.track_id,
                        "first_seen_sec": round(timestamp, 2),
                        "last_seen_sec": round(timestamp, 2),
                        "first_frame": frame_idx,
                        "last_frame": frame_idx,
                        "num_hits": 1,
                    }
                else:
                    rec["last_seen_sec"] = round(timestamp, 2)
                    rec["last_frame"] = frame_idx
                    rec["num_hits"] += 1

            assert proc.stdin is not None
            proc.stdin.write(frame.tobytes())
            t4 = time.perf_counter()
            t_encode += t4 - t3

            frame_idx += 1
            if progress_cb and (frame_idx == 1 or frame_idx % 5 == 0):
                frac = min(frame_idx / max(est_total, 1), 0.98)
                progress_cb(frac, f"Processed frame {frame_idx}/{est_total}")
    except BaseException:
        if proc.stdin:
            proc.stdin.close()
        proc.kill()
        proc.wait()
        cap.release()
        output_path.unlink(missing_ok=True)
        raise

    cap.release()
    assert proc.stdin is not None
    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc}: {stderr_out.strip()}")
    if frame_idx == 0:
        raise ValidationError("empty_video", "Video contained zero decodable frames.")

    total_s = time.perf_counter() - t_start
    denom = max(frame_idx, 1)
    tracks = sorted(track_summaries.values(), key=lambda r: (r["first_frame"], r["id"]))
    return {
        "fps": round(fps, 3),
        "frames": frame_idx,
        "duration_sec": round(frame_idx / fps, 2),
        "width": out_w,
        "height": out_h,
        "tracks": tracks,
        "timings_ms": {
            "decode_per_frame": round((t_decode * 1000.0) / denom, 2),
            "detect_per_frame": round((t_detect * 1000.0) / denom, 2),
            "track_per_frame": round((t_track * 1000.0) / denom, 2),
            "draw_encode_per_frame": round((t_encode * 1000.0) / denom, 2),
            "total_per_frame": round((total_s * 1000.0) / denom, 2),
            "total_seconds": round(total_s, 2),
        },
        "cmc_enabled": cmc is not None,
        "cmc_fallbacks": cmc.fallback_count if cmc is not None else 0,
    }
