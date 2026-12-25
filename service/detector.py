"""CPU-only YOLO11n person detector running on ONNX Runtime.

No PyTorch or Ultralytics dependency is needed at runtime.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

PERSON_CLASS_ID = 0


def letterbox(
    image: np.ndarray,
    new_size: int = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, float, float]:
    """Resize with unchanged aspect ratio and pad to square ``(new_size, new_size)``."""
    h, w = image.shape[:2]
    scale = min(new_size / w, new_size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)

    pad_w = (new_size - nw) / 2.0
    pad_h = (new_size - nh) / 2.0
    left = int(round(pad_w - 0.1))
    right = int(round(pad_w + 0.1))
    top = int(round(pad_h - 0.1))
    bottom = int(round(pad_h + 0.1))

    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, scale, float(left), float(top)


class YOLO11ONNXDetector:
    """Minimal ONNX Runtime wrapper for pretrained YOLO11n (COCO person class)."""

    def __init__(
        self,
        model_path: Path,
        input_size: int = 640,
        conf_threshold: float = 0.35,
        nms_iou: float = 0.45,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {model_path}")
        self.model_path = model_path
        self.input_size = int(input_size)
        self.conf_threshold = float(conf_threshold)
        self.nms_iou = float(nms_iou)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return ``(N, 5)`` float64 array ``[x1, y1, x2, y2, score]`` for class person."""
        orig_h, orig_w = frame_bgr.shape[:2]
        padded, scale, pad_x, pad_y = letterbox(frame_bgr, self.input_size)

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        outputs = self.session.run(None, {self.input_name: blob})[0]
        preds = np.squeeze(outputs, axis=0)
        # YOLO11 exports (84, 8400): transpose to (8400, 84).
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        person_scores = preds[:, 4 + PERSON_CLASS_ID]
        keep = person_scores >= self.conf_threshold
        if not np.any(keep):
            return np.zeros((0, 5), dtype=np.float64)

        boxes_cxcywh = preds[keep, :4]
        scores = person_scores[keep]

        # Convert center xywh (letterbox space) -> top-left xywh (original frame space).
        x1 = (boxes_cxcywh[:, 0] - 0.5 * boxes_cxcywh[:, 2] - pad_x) / scale
        y1 = (boxes_cxcywh[:, 1] - 0.5 * boxes_cxcywh[:, 3] - pad_y) / scale
        x2 = (boxes_cxcywh[:, 0] + 0.5 * boxes_cxcywh[:, 2] - pad_x) / scale
        y2 = (boxes_cxcywh[:, 1] + 0.5 * boxes_cxcywh[:, 3] - pad_y) / scale

        x1 = np.clip(x1, 0.0, orig_w)
        y1 = np.clip(y1, 0.0, orig_h)
        x2 = np.clip(x2, 0.0, orig_w)
        y2 = np.clip(y2, 0.0, orig_h)

        bw = x2 - x1
        bh = y2 - y1
        nms_boxes = np.stack([x1, y1, bw, bh], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            scores.astype(float).tolist(),
            score_threshold=self.conf_threshold,
            nms_threshold=self.nms_iou,
        )
        if len(indices) == 0:
            return np.zeros((0, 5), dtype=np.float64)

        idx = np.asarray(indices).reshape(-1)
        return np.stack([x1[idx], y1[idx], x2[idx], y2[idx], scores[idx]], axis=1).astype(np.float64)
