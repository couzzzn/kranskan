import math
import time
from dataclasses import dataclass

import numpy as np

from signrec.classifier import SignClassifier
from signrec.detector import SignDetector


@dataclass(frozen=True)
class RecognizedSign:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 normalized to the frame
    detection_score: float
    class_id: int
    label: str
    class_score: float


@dataclass(frozen=True)
class FrameResult:
    signs: list[RecognizedSign]
    detect_ms: float
    classify_ms: float

    @property
    def total_ms(self) -> float:
        return self.detect_ms + self.classify_ms


class SignRecognizer:
    def __init__(self, detector: SignDetector | None = None, classifier: SignClassifier | None = None):
        self.detector = detector or SignDetector()
        self.classifier = classifier or SignClassifier()

    def recognize(self, image_bgr: np.ndarray) -> FrameResult:
        h, w = image_bgr.shape[:2]
        t0 = time.perf_counter()
        detections = self.detector.detect(image_bgr)
        t1 = time.perf_counter()

        signs = []
        for d in detections:
            x1, y1 = min(int(d.x1 * w), w - 1), min(int(d.y1 * h), h - 1)
            x2, y2 = max(math.ceil(d.x2 * w), x1 + 1), max(math.ceil(d.y2 * h), y1 + 1)
            c = self.classifier.classify(image_bgr[y1:y2, x1:x2])
            signs.append(RecognizedSign((d.x1, d.y1, d.x2, d.y2), d.score, c.class_id, c.label, c.score))
        t2 = time.perf_counter()

        return FrameResult(signs, (t1 - t0) * 1000, (t2 - t1) * 1000)
