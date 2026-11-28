import numpy as np
import pytest

from signrec.detector import decode_yolov8, decode_yolov10, letterbox, nms
from tests.synthetic import SCENE_SIGNS, road_scene


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def test_letterbox_keeps_aspect_ratio_and_centers():
    image = np.zeros((720, 1280, 3), np.uint8)
    canvas, scale, pad_x, pad_y = letterbox(image, 640, 114)
    assert canvas.shape == (640, 640, 3)
    assert scale == pytest.approx(0.5)
    assert (pad_x, pad_y) == (0, 140)
    assert canvas[0, 0, 0] == 114 and canvas[320, 320, 0] == 0


def test_decode_yolov8():
    out = np.zeros((5, 4), np.float32)
    out[:, 1] = [0.5, 0.5, 0.2, 0.4, 0.9]
    out[:, 2] = [0.1, 0.1, 0.1, 0.1, 0.1]  # below threshold
    boxes = decode_yolov8(out, 0.25)
    np.testing.assert_allclose(boxes, [[0.4, 0.3, 0.6, 0.7, 0.9]], rtol=1e-6)


def test_decode_yolov10():
    out = np.array([[0.1, 0.1, 0.3, 0.3, 0.8, 0], [0.5, 0.5, 0.6, 0.6, 0.1, 0]], np.float32)
    np.testing.assert_allclose(decode_yolov10(out, 0.25), [[0.1, 0.1, 0.3, 0.3, 0.8]])


def test_nms_suppresses_overlaps_and_keeps_separate_boxes():
    boxes = np.array([
        [0.10, 0.10, 0.30, 0.30, 0.80],
        [0.11, 0.11, 0.31, 0.31, 0.90],  # overlaps the first, higher score
        [0.60, 0.60, 0.80, 0.80, 0.70],
    ], np.float32)
    assert nms(boxes, 0.25).tolist() == [1, 2]


def test_nms_empty():
    assert nms(np.zeros((0, 5), np.float32), 0.25).size == 0


def test_blank_frame_has_no_detections(detector):
    assert detector.detect(np.full((720, 1280, 3), 128, np.uint8)) == []


def test_detects_signs_in_scene(detector):
    detections = detector.detect(road_scene())
    assert len(detections) == len(SCENE_SIGNS)
    for expected in SCENE_SIGNS.values():
        best = max(iou((d.x1, d.y1, d.x2, d.y2), expected) for d in detections)
        assert best > 0.6
