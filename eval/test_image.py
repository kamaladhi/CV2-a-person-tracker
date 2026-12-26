"""Quick standalone check to run YOLO11n-ONNX person detection on any single image.

Useful during live testing/review when checking how the detector handles a
random photo (separate from the video-only POST /track API, which intentionally
rejects non-video uploads with HTTP 400).

Usage:
    python eval/test_image.py path/to/image.jpg
    python eval/test_image.py path/to/image.jpg --out tmp_detected.png --conf 0.35
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from service.config import DETECTOR_CONF_THRESHOLD, DETECTOR_INPUT_SIZE, DETECTOR_NMS_IOU, MODEL_PATH  # noqa: E402
from service.detector import YOLO11ONNXDetector  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Test YOLO11n-ONNX person detector on a single image.")
    parser.add_argument("image", type=Path, help="Path to an input image (.jpg, .png, .webp, etc.).")
    parser.add_argument("--out", type=Path, default=None, help="Output annotated image path.")
    parser.add_argument("--conf", type=float, default=DETECTOR_CONF_THRESHOLD, help="Confidence threshold.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path to yolo11n.onnx.")
    args = parser.parse_args()

    if not args.image.exists():
        raise FileNotFoundError(f"Image not found: {args.image}")
    img = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {args.image}")

    detector = YOLO11ONNXDetector(
        model_path=args.model,
        input_size=DETECTOR_INPUT_SIZE,
        conf_threshold=args.conf,
        nms_iou=DETECTOR_NMS_IOU,
    )

    t0 = time.perf_counter()
    dets = detector.detect(img)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"Image: {args.image} ({img.shape[1]}x{img.shape[0]})")
    print(f"Detected {len(dets)} person(s) in {elapsed_ms:.1f} ms (CPU ONNX Runtime, conf >= {args.conf})")
    for i, (x1, y1, x2, y2, score) in enumerate(dets, start=1):
        print(f"  {i:2d}. box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]  conf={score:.3f}")
        p1, p2 = (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))
        cv2.rectangle(img, p1, p2, (0, 220, 0), 2)
        label = f"person {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(p1[1] - 6, th + 4)
        cv2.rectangle(img, (p1[0], ty - th - 4), (p1[0] + tw + 6, ty + 2), (0, 220, 0), -1)
        cv2.putText(img, label, (p1[0] + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2)

    out_path = args.out or args.image.with_name(f"{args.image.stem}_detected.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    print(f"Saved annotated image -> {out_path}")


if __name__ == "__main__":
    main()
