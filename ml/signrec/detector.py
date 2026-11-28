from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from signrec.config import CONTRACT, MODELS_DIR, load_interpreter


@dataclass(frozen=True)
class Detection:
    """Box corners normalized to 0..1 relative to the original frame."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float


def letterbox(image: np.ndarray, size: int, pad_value: int) -> tuple[np.ndarray, float, int, int]:
    """Resize keeping aspect ratio and pad to a square. Returns (canvas, scale, pad_x, pad_y)."""
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    new_w, new_h = round(w * scale), round(h * scale)
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return canvas, scale, pad_x, pad_y


def decode_yolov8(output: np.ndarray, score_threshold: float) -> np.ndarray:
    """(4 + num_classes, N) -> (K, 5) rows of x1, y1, x2, y2, score."""
    scores = output[4:].max(axis=0)
    keep = scores > score_threshold
    cx, cy, w, h = output[:4, keep]
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, scores[keep]], axis=1)


def decode_yolov10(output: np.ndarray, score_threshold: float) -> np.ndarray:
    """(N, 6) rows of x1, y1, x2, y2, score, class -> (K, 5). The head is end-to-end, so no NMS."""
    return output[output[:, 4] > score_threshold, :5]


def nms(boxes: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Returns indices of kept boxes, ordered by descending score."""
    order = boxes[:, 4].argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(best)
        ix1 = np.maximum(boxes[best, 0], boxes[rest, 0])
        iy1 = np.maximum(boxes[best, 1], boxes[rest, 1])
        ix2 = np.minimum(boxes[best, 2], boxes[rest, 2])
        iy2 = np.minimum(boxes[best, 3], boxes[rest, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        iou = inter / (areas[best] + areas[rest] - inter)
        order = rest[iou < iou_threshold]
    return np.array(keep, dtype=int)


class SignDetector:
    def __init__(self, model_path: Path | None = None, config: dict = CONTRACT["detector"]):
        self.config = config
        self.interpreter = load_interpreter(model_path or MODELS_DIR / config["file"])
        self._input = self.interpreter.get_input_details()[0]
        self._output = self.interpreter.get_output_details()[0]
        self.input_size = int(self._input["shape"][1])

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        cfg, inp = self.config, self.config["input"]
        h, w = image_bgr.shape[:2]
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB) if inp["channel_order"] == "RGB" else image_bgr
        canvas, scale, pad_x, pad_y = letterbox(image, self.input_size, inp["letterbox_pad_value"])

        self.interpreter.set_tensor(self._input["index"], canvas[None].astype(np.float32) / 255.0)
        self.interpreter.invoke()
        raw = self.interpreter.get_tensor(self._output["index"])[0]

        if cfg["output"]["format"] == "yolov8":
            boxes = decode_yolov8(raw, cfg["score_threshold"])
            boxes = boxes[nms(boxes, cfg["nms_iou_threshold"])]
        else:
            boxes = decode_yolov10(raw, cfg["score_threshold"])
            boxes = boxes[boxes[:, 4].argsort()[::-1]]

        s = self.input_size
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] * s - pad_x) / (scale * w)
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] * s - pad_y) / (scale * h)
        boxes[:, :4] = boxes[:, :4].clip(0.0, 1.0)
        return [Detection(*(float(v) for v in b)) for b in boxes]
