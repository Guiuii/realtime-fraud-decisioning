from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml


@dataclass(frozen=True)
class DecisionThresholds:
    review: float
    decline: float

    def __post_init__(self) -> None:
        if not 0 <= self.review < self.decline <= 1:
            raise ValueError("Thresholds must satisfy 0 <= review < decline <= 1.")


def load_thresholds(path: str | Path) -> DecisionThresholds:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return DecisionThresholds(
        review=config["review"]["threshold"],
        decline=config["decline"]["threshold"],
    )


def decide(
    raw_probability: float,
    thresholds: DecisionThresholds,
) -> Literal["approve", "review", "decline"]:
    if not 0 <= raw_probability <= 1:
        raise ValueError("raw_probability must be between 0 and 1.")

    if raw_probability >= thresholds.decline:
        return "decline"
    if raw_probability >= thresholds.review:
        return "review"
    return "approve"
