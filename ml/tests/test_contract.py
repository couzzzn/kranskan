"""The model files must match model_contract.json, which the mobile app relies on."""
import numpy as np
import pytest

from signrec.config import CONTRACT, MODELS_DIR, load_interpreter


@pytest.mark.parametrize("key, file_key", [
    ("detector", "file"),
    ("classifier", "file"),
    ("classifier", "file_int8"),
])
def test_model_tensors_match_contract(key, file_key):
    cfg = CONTRACT[key]
    interpreter = load_interpreter(MODELS_DIR / cfg[file_key])
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    assert list(inp["shape"]) == cfg["input"]["shape"]
    assert list(out["shape"]) == cfg["output"]["shape"]
    if file_key == "file":
        assert inp["dtype"] == np.dtype(cfg["input"]["dtype"])


def test_labels_match_classifier_output():
    labels = (MODELS_DIR / CONTRACT["classifier"]["labels_file"]).read_text(encoding="utf-8").split("\n")
    labels = [label for label in labels if label.strip()]
    assert len(labels) == CONTRACT["classifier"]["output"]["shape"][-1]
    assert len(set(labels)) == len(labels)


def test_detector_output_rows_match_classes():
    det = CONTRACT["detector"]
    assert det["output"]["shape"][1] == 4 + len(det["classes"])
