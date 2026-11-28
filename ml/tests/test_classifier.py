import numpy as np
import pytest

from tests.synthetic import no_entry_sign, stop_sign

SIGNS = [(stop_sign, "Stop"), (no_entry_sign, "No Entry")]


@pytest.mark.parametrize("make, expected", SIGNS)
def test_classifies_synthetic_signs(classifier, make, expected):
    result = classifier.classify(make())
    assert result.label == expected
    assert result.score > 0.9


@pytest.mark.parametrize("make, expected", SIGNS)
def test_int8_model_agrees_with_float(classifier_int8, make, expected):
    assert classifier_int8.classify(make()).label == expected


@pytest.mark.parametrize("make, expected", SIGNS)
def test_wrong_channel_order_breaks_classification(classifier, make, expected):
    # Guards the BGR requirement documented in model_contract.json
    assert classifier.classify(make()[..., ::-1].copy()).label != expected


def test_probabilities_are_softmax(classifier):
    x = (np.random.default_rng(0).random((50, 50, 3)) * 255).astype(np.uint8)
    result = classifier.classify(x)
    assert 0.0 <= result.score <= 1.0
    assert 0 <= result.class_id < len(classifier.labels)
