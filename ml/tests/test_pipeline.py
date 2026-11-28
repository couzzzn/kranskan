import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.synthetic import SCENE_SIGNS, road_scene

ML_ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ML_ROOT / "samples" / "synthetic_scene.png"
SAMPLE_EXPECTED = ML_ROOT / "samples" / "synthetic_scene.expected.json"


def test_recognizes_all_signs_in_scene(recognizer):
    result = recognizer.recognize(road_scene())
    assert sorted(s.label for s in result.signs) == sorted(SCENE_SIGNS)
    for s in result.signs:
        x1, y1, x2, y2 = s.box
        assert 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1
    assert result.detect_ms > 0 and result.total_ms >= result.detect_ms


def test_empty_frame(recognizer):
    result = recognizer.recognize(np.full((480, 640, 3), 30, np.uint8))
    assert result.signs == []


def test_cli_matches_expected_sample_output():
    """The sample + expected JSON is the parity reference for the mobile implementation."""
    proc = subprocess.run([sys.executable, "-m", "signrec", str(SAMPLE)], cwd=ML_ROOT,
                          capture_output=True, text=True, check=True)
    actual = json.loads(proc.stdout)["signs"]
    expected = json.loads(SAMPLE_EXPECTED.read_text(encoding="utf-8"))["signs"]

    assert [s["label"] for s in actual] == [s["label"] for s in expected]
    for a, e in zip(actual, expected):
        assert a["box"] == pytest.approx(e["box"], abs=1e-3)
        assert a["detection_score"] == pytest.approx(e["detection_score"], abs=1e-3)
        assert a["class_score"] == pytest.approx(e["class_score"], abs=1e-3)
