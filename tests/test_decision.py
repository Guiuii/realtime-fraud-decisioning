from math import nextafter
from pathlib import Path

import pytest

from fraud.decision import DecisionThresholds, decide, load_thresholds


@pytest.fixture
def thresholds() -> DecisionThresholds:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "thresholds.yaml"
    return load_thresholds(config_path)


def test_review_boundary(thresholds):
    assert decide(nextafter(thresholds.review, 0.0), thresholds) == "approve"
    assert decide(thresholds.review, thresholds) == "review"


def test_decline_boundary(thresholds):
    assert decide(nextafter(thresholds.decline, 0.0), thresholds) == "review"
    assert decide(thresholds.decline, thresholds) == "decline"


@pytest.mark.parametrize("probability", [-0.01, 1.01, float("nan")])
def test_invalid_probability(probability, thresholds):
    with pytest.raises(ValueError, match="raw_probability"):
        decide(probability, thresholds)


def test_reversed_thresholds():
    with pytest.raises(ValueError, match="Thresholds"):
        DecisionThresholds(review=0.9, decline=0.2)
