"""Freeze a manually reviewed ROI with an explicit approval flag."""

from __future__ import annotations

import argparse
import csv
from datetime import date
from pathlib import Path

from cardiomegaly.explainability.roi import (
    freeze_roi_configuration,
    load_configured_roi,
    save_roi_configuration,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Freeze a candidate ROI only after human review."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.toml"))
    parser.add_argument("--review-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-date", type=date.fromisoformat, required=True)
    parser.add_argument(
        "--approve",
        action="store_true",
        required=True,
        help="Confirm that the reviewer inspected and approved the ROI.",
    )
    args = parser.parse_args()

    configuration = load_configured_roi(args.config)
    with args.review_manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("ROI review manifest contains no reviewed image IDs")
    if any(row.get("roi_status") != "PROVISIONAL" for row in rows):
        raise ValueError("ROI review manifest is not marked PROVISIONAL")
    hashes = {row.get("roi_configuration_sha256") for row in rows}
    if hashes != {configuration.configuration_sha256}:
        raise ValueError("Review manifest does not match the current ROI config")
    reviewed_ids = tuple(row["image_id"] for row in rows)
    frozen = freeze_roi_configuration(
        configuration,
        reviewed_image_ids=reviewed_ids,
        review_date=args.review_date.isoformat(),
        approved=args.approve,
    )
    path = save_roi_configuration(frozen, args.output)
    print(f"Frozen ROI configuration: {path}")
    print(f"Configuration SHA-256: {frozen.configuration_sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
