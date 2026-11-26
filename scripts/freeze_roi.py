"""Freeze Narrow Candidate 1 with a researcher-attested verbal approval record."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from cardiomegaly.explainability.roi import (
    assert_narrow_candidate_1,
    create_researcher_reported_verbal_approval,
    freeze_roi_configuration,
    load_roi_approval_record,
    load_roi_configuration,
    save_roi_approval_record,
    save_roi_configuration,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_APPROVAL = (
    ROOT
    / "results"
    / "car"
    / "roi_review"
    / "final_human_review"
    / "researcher_reported_verbal_approval.json"
)
DEFAULT_FROZEN_CONFIG = (
    ROOT
    / "results"
    / "car"
    / "roi_review"
    / "final_human_review"
    / "frozen_narrow_candidate_1.json"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate-config",
        type=Path,
        default=(
            ROOT
            / "results"
            / "car"
            / "roi_review"
            / "final_human_review"
            / "candidate_configuration.json"
        ),
    )
    parser.add_argument("--approval-record", type=Path, default=DEFAULT_APPROVAL)
    parser.add_argument("--output", type=Path, default=DEFAULT_FROZEN_CONFIG)
    parser.add_argument(
        "--record-entry-date",
        type=date.fromisoformat,
        default=date.today(),
        help="Date this record is entered; it is not the review date.",
    )
    parser.add_argument(
        "--approve-researcher-reported-verbal-confirmation",
        action="store_true",
        required=True,
        help="Confirm the researcher's report of the reviewer's verbal approval.",
    )
    args = parser.parse_args()

    candidate = load_roi_configuration(args.candidate_config)
    if candidate.status != "PROVISIONAL":
        raise ValueError("Only the retained provisional candidate may be frozen")
    assert_narrow_candidate_1(candidate)

    if args.approval_record.exists():
        approval = load_roi_approval_record(args.approval_record)
    else:
        approval = create_researcher_reported_verbal_approval(
            candidate,
            record_entry_date=args.record_entry_date.isoformat(),
        )
        save_roi_approval_record(approval, args.approval_record)

    frozen = freeze_roi_configuration(
        candidate,
        approval_record=approval,
        approval_record_reference=str(
            args.approval_record.resolve().relative_to(ROOT).as_posix()
        ),
        expected_geometry_sha256=approval.approved_geometry_sha256,
        expected_configuration_sha256=approval.approved_configuration_sha256,
    )
    path = save_roi_configuration(frozen, args.output)
    print(f"Frozen ROI configuration: {path}")
    print(f"Geometry SHA-256: {frozen.geometry_sha256}")
    print(f"Configuration SHA-256: {frozen.configuration_sha256}")
    print(f"Approval record SHA-256: {approval.approval_record_sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
