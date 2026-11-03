"""Lock six completed experiments to their audit and split manifests."""

from __future__ import annotations

import argparse
from pathlib import Path

from cardiomegaly.evaluation.provenance import create_experiment_lock


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, action="append", required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--image-manifest", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("results/experiment_lock.json")
    )
    args = parser.parse_args()
    path = create_experiment_lock(
        experiment_directories=args.experiment_dir,
        dataset_audit_manifest_path=args.audit_report,
        image_manifest_path=args.image_manifest,
        split_manifest_path=args.split_manifest,
        output_path=args.output,
    )
    print(f"Experiment lock: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
