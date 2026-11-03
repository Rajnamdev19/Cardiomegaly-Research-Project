"""Prepare, but do not approve, the final provisional cardiac ROI review package."""

from __future__ import annotations

import argparse
from pathlib import Path

from cardiomegaly.data.configuration import load_data_pipeline_config
from cardiomegaly.explainability.roi_human_review import (
    create_final_roi_review_package,
)

_REVIEW_MANIFEST_SHA256 = (
    "da63f02c8528ad809afe1c90f03af31cf9e2472187c51f60220974f925ecbffe"
)
_CANDIDATE_CONFIGURATION_SHA256 = (
    "536a5a4987b1d02a89a3161748233b21ab68d9f469d501ae96964d924381927d"
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare the final human review package from the existing 40-image "
            "training review manifest. Does not approve or freeze the ROI."
        )
    )
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.toml"))
    parser.add_argument(
        "--review-manifest",
        type=Path,
        default=Path(
            "results/car/roi_review/candidate_8f542b6a550b/review_manifest.csv"
        ),
    )
    parser.add_argument(
        "--candidate-configuration",
        type=Path,
        default=Path(
            "results/car/roi_review/candidate_8f542b6a550b/"
            "second_review/narrow_candidate_1.json"
        ),
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("results/car/roi_review/final_human_review"),
    )
    parser.add_argument(
        "--review-document",
        type=Path,
        default=Path("docs/roi_human_review.md"),
    )
    args = parser.parse_args()

    data_config = load_data_pipeline_config(args.config)
    package = create_final_roi_review_package(
        review_manifest_path=args.review_manifest,
        candidate_configuration_path=args.candidate_configuration,
        dataset_root=data_config.dataset_root,
        output_directory=args.output_directory,
        expected_manifest_sha256=_REVIEW_MANIFEST_SHA256,
        expected_candidate_sha256=_CANDIDATE_CONFIGURATION_SHA256,
        human_review_document_path=args.review_document,
    )
    print(f"Human review document: {package.output_directory / 'human_review.md'}")
    print(f"False-label contact sheet: {package.false_contact_sheet_path}")
    print(f"True-label contact sheet: {package.true_contact_sheet_path}")
    print(f"Geometry summary: {package.geometry_summary_path}")
    print(f"SHA-256 verification: {package.sha256_report_path}")
    print("ROI remains PROVISIONAL; no approval or freeze was performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
