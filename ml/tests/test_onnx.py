"""The ONNX models (used by the web app) must behave like the TFLite originals."""
import cv2
import numpy as np
import onnxruntime as ort
import pytest

from signrec.config import CONTRACT, MODELS_DIR, load_interpreter
from signrec.detector import decode_yolov8, letterbox, nms
from tests.synthetic import no_entry_sign, road_scene, stop_sign

PAIRS = [
    ("detector", "file", "file_onnx"),
    ("classifier", "file", "file_onnx"),
    ("classifier", "file_int8", "file_int8_onnx"),
]


def run_tflite(name: str, x: np.ndarray) -> np.ndarray:
    interpreter = load_interpreter(MODELS_DIR / name)
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], x)
    interpreter.invoke()
    return interpreter.get_tensor(interpreter.get_output_details()[0]["index"])


def run_onnx(name: str, x: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(str(MODELS_DIR / name), providers=["CPUExecutionProvider"])
    return session.run(None, {session.get_inputs()[0].name: x})[0]


def detector_input() -> np.ndarray:
    rgb = cv2.cvtColor(road_scene(), cv2.COLOR_BGR2RGB)
    canvas, *_ = letterbox(rgb, 640, CONTRACT["detector"]["input"]["letterbox_pad_value"])
    return canvas[None].astype(np.float32) / 255.0


def classifier_input(make, int8: bool) -> np.ndarray:
    spec = CONTRACT["classifier"]["input"]
    image = make() if spec["channel_order"] == "BGR" else cv2.cvtColor(make(), cv2.COLOR_BGR2RGB)
    _, h, w, _ = spec["shape"]
    x = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)[None].astype(np.float32) / 255.0
    if not int8:
        return x
    q = CONTRACT["classifier"]["int8"]["input"]
    return np.clip(np.round(x / q["scale"] + q["zero_point"]), -128, 127).astype(np.int8)


@pytest.mark.parametrize("key, tflite_key, onnx_key", PAIRS)
def test_onnx_signature_matches_contract(key, tflite_key, onnx_key):
    cfg = CONTRACT[key]
    session = ort.InferenceSession(str(MODELS_DIR / cfg[onnx_key]), providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape == cfg["input"]["shape"]
    assert session.get_outputs()[0].shape == cfg["output"]["shape"]
    expected_dtype = "int8" if "int8" in onnx_key else cfg["input"]["dtype"]
    assert session.get_inputs()[0].type == f"tensor({'float' if expected_dtype == 'float32' else expected_dtype})"


def test_detector_onnx_matches_tflite():
    x = detector_input()
    a, b = run_tflite(CONTRACT["detector"]["file"], x)[0], run_onnx(CONTRACT["detector"]["file_onnx"], x)[0]
    # The detector is INT8 internally; runtimes round slightly differently. Same tolerances as the app parity test.
    np.testing.assert_allclose(b, a, atol=0.02)

    det = CONTRACT["detector"]
    boxes_a = decode_yolov8(a, det["score_threshold"])
    boxes_b = decode_yolov8(b, det["score_threshold"])
    kept_a = boxes_a[nms(boxes_a, det["nms_iou_threshold"])]
    kept_b = boxes_b[nms(boxes_b, det["nms_iou_threshold"])]
    assert len(kept_a) == len(kept_b)
    np.testing.assert_allclose(kept_b[:, :4], kept_a[:, :4], atol=0.01)
    np.testing.assert_allclose(kept_b[:, 4], kept_a[:, 4], atol=0.02)


@pytest.mark.parametrize("make", [stop_sign, no_entry_sign])
@pytest.mark.parametrize("tflite_key, onnx_key", [("file", "file_onnx"), ("file_int8", "file_int8_onnx")])
def test_classifier_onnx_matches_tflite(make, tflite_key, onnx_key):
    cfg = CONTRACT["classifier"]
    x = classifier_input(make, int8=tflite_key == "file_int8")
    a, b = run_tflite(cfg[tflite_key], x), run_onnx(cfg[onnx_key], x)
    assert a.argmax() == b.argmax()
    # INT8 runtimes round differently; allow the same 0.05 score tolerance as the web INT8 parity test.
    int8_steps = 0.05 / cfg["int8"]["output"]["scale"]
    np.testing.assert_allclose(b.astype(np.float32), a.astype(np.float32),
                               atol=1e-3 if x.dtype == np.float32 else int8_steps)
