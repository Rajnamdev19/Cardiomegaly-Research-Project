"""Prepare provisional cardiac-ROI review sheets from development images only."""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

from cardiomegaly.data.configuration import load_data_pipeline_config
from cardiomegaly.explainability.roi import load_configured_roi
from cardiomegaly.explainability.roi_review import create_roi_review_artifacts


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sample train/validation images for provisional ROI review."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.toml"))
    parser.add_argument("--output-directory", type=Path)
    args = parser.parse_args()

    data_config = load_data_pipeline_config(args.config)
    roi_configuration = load_configured_roi(args.config)
    with args.config.open("rb") as stream:
        settings = tomllib.load(stream)["explainability"]
    sample_count = int(settings["roi_review_sample_count"])
    seed = int(settings["roi_review_seed"])
    output_directory = args.output_directory
    if output_directory is None:
        output_directory = (
            data_config.project_root
            / "results"
            / "car"
            / "roi_review"
            / f"candidate_{roi_configuration.configuration_sha256[:12]}"
        )
    artifacts = create_roi_review_artifacts(
        split_manifest_path=data_config.split_manifest_path,
        dataset_root=data_config.dataset_root,
        output_directory=output_directory,
        roi_configuration=roi_configuration,
        sample_count=sample_count,
        seed=seed,
    )
    print(f"Review manifest: {artifacts.review_manifest_path}")
    print(f"False-label contact sheet: {artifacts.false_contact_sheet_path}")
    print(f"True-label contact sheet: {artifacts.true_contact_sheet_path}")
    print(f"Candidate ROI config: {artifacts.roi_configuration_path}")
    print("ROI remains PROVISIONAL; contact-sheet generation is not approval.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
