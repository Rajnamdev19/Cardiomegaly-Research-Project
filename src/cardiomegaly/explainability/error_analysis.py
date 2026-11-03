"""Deterministic TP/TN/FP/FN summaries without fabricated examples."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

from cardiomegaly.evaluation.predictions import PredictionRecord

PredictionGroup = Literal["TP", "TN", "FP", "FN"]
PREDICTION_GROUPS: tuple[PredictionGroup, ...] = ("TP", "TN", "FP", "FN")


@dataclass(frozen=True)
class ErrorGroupSummary:
    """Count and optional deterministic representative for a prediction group."""

    group: PredictionGroup
    count: int
    available: bool
    representative_image_id: str | None


def summarize_error_groups(
    records: list[PredictionRecord],
    *,
    seed: int = 42,
) -> tuple[ErrorGroupSummary, ...]:
    """Summarize all four groups; absent groups have no representative."""
    grouped: dict[PredictionGroup, list[PredictionRecord]] = {
        group: [] for group in PREDICTION_GROUPS
    }
    for record in records:
        if record.prediction_group not in grouped:
            raise ValueError(f"Unknown prediction group: {record.prediction_group}")
        expected_group = _expected_group(record.true_label, record.predicted_label)
        if record.prediction_group != expected_group:
            raise ValueError(
                f"Prediction group {record.prediction_group} conflicts with labels"
            )
        grouped[record.prediction_group].append(record)

    generator = random.Random(seed)
    summaries = []
    for group in PREDICTION_GROUPS:
        candidates = sorted(grouped[group], key=lambda record: record.image_id)
        representative = generator.choice(candidates) if candidates else None
        summaries.append(
            ErrorGroupSummary(
                group=group,
                count=len(candidates),
                available=bool(candidates),
                representative_image_id=(
                    None if representative is None else representative.image_id
                ),
            )
        )
    return tuple(summaries)


def _expected_group(true_label: int, predicted_label: int) -> PredictionGroup:
    if true_label not in (0, 1) or predicted_label not in (0, 1):
        raise ValueError("true and predicted labels must be binary")
    if true_label == 1:
        return "TP" if predicted_label == 1 else "FN"
    return "FP" if predicted_label == 1 else "TN"
