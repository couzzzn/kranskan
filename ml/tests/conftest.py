import pytest

from signrec import SignClassifier, SignDetector, SignRecognizer


@pytest.fixture(scope="session")
def detector() -> SignDetector:
    return SignDetector()


@pytest.fixture(scope="session")
def classifier() -> SignClassifier:
    return SignClassifier()


@pytest.fixture(scope="session")
def classifier_int8() -> SignClassifier:
    return SignClassifier(int8=True)


@pytest.fixture(scope="session")
def recognizer(detector, classifier) -> SignRecognizer:
    return SignRecognizer(detector, classifier)
