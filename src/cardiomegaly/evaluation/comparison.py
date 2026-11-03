"""Six-condition comparison tables with missing results left explicitly blank."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from cardiomegaly.evaluation.metrics import ClassificationMetrics

ARCHITECTURES = ("resnet18", "efficientnet_b0", "mobilenet_v2")
AUGMENTATION_CONDITIONS = (False, True)
COMPARISON_COLUMNS = (
    "architecture",
    "augmentation",
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "roc_auc",
    "average_precision",
)


@dataclass(frozen=True)
class ComparisonRow:
    """One architecture/augmentation row; unmeasured values remain None."""

    architecture: str
    augmentation: str
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    specificity: float | None = None
    f1: float | None = None
    roc_auc: float | None = None
    average_precision: float | None = None


def comparison_table(
    results: dict[tuple[str, bool], ClassificationMetrics],
) -> list[ComparisonRow]:
    """Build the fixed six-condition table without fabricating absent results."""
    invalid = set(results) - {
        (architecture, flip)
        for architecture in ARCHITECTURES
        for flip in AUGMENTATION_CONDITIONS
    }
    if invalid:
        raise ValueError(f"Unsupported experiment conditions: {sorted(invalid)}")
    rows: list[ComparisonRow] = []
    for architecture in ARCHITECTURES:
        for flip in AUGMENTATION_CONDITIONS:
            metrics = results.get((architecture, flip))
            rows.append(
                ComparisonRow(
                    architecture=architecture,
                    augmentation="horizontal_flip" if flip else "no_flip",
                    accuracy=None if metrics is None else metrics.accuracy,
                    precision=None if metrics is None else metrics.precision,
                    recall=None if metrics is None else metrics.recall,
                    specificity=None if metrics is None else metrics.specificity,
                    f1=None if metrics is None else metrics.f1,
                    roc_auc=None if metrics is None else metrics.roc_auc,
                    average_precision=(
                        None if metrics is None else metrics.average_precision
                    ),
                )
            )
    return rows


def export_comparison_csv(rows: list[ComparisonRow], output_path: Path) -> Path:
    """Write all six comparison rows, keeping unavailable metrics empty."""
    if len(rows) != 6:
        raise ValueError("Comparison export requires exactly six experiment rows")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=COMPARISON_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    name: ("" if (value := getattr(row, name)) is None else value)
                    for name in COMPARISON_COLUMNS
                }
            )
    return destination
