"""Create a second development-only visual review of provisional ROI options."""

from __future__ import annotations

import argparse
from pathlib import Path

from cardiomegaly.data.configuration import load_data_pipeline_config
from cardiomegaly.explainability.roi import load_configured_roi
from cardiomegaly.explainability.roi_comparison import (
    create_roi_comparison_package,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare provisional ellipses using only an existing development "
            "ROI review manifest."
        )
    )
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.toml"))
    parser.add_argument("--review-manifest", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path)
    args = parser.parse_args()

    data_config = load_data_pipeline_config(args.config)
    candidate = load_configured_roi(args.config)
    output_directory = args.output_directory
    if output_directory is None:
        output_directory = args.review_manifest.parent / "second_review"
    package = create_roi_comparison_package(
        review_manifest_path=args.review_manifest,
        dataset_root=data_config.dataset_root,
        output_directory=output_directory,
        existing_candidate=candidate,
    )
    print(f"Geometry JSON report: {package.geometry_report_path}")
    print(f"Geometry Markdown report: {package.markdown_report_path}")
    print(f"False-label contact sheet: {package.false_contact_sheet_path}")
    print(f"True-label contact sheet: {package.true_contact_sheet_path}")
    print(f"Individual comparisons: {package.individual_images_directory}")
    print("All candidates remain PROVISIONAL; no ROI was approved or frozen.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
