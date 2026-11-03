"""Request explicit local approval for final test evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from cardiomegaly.evaluation.provenance import (
    APPROVAL_PHRASE,
    authorize_final_test,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-lock", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/final_test_authorization.json"),
    )
    args = parser.parse_args()
    print(
        "Final test evaluation is irreversible for this experiment lock. "
        "This writes an unsigned local workflow authorization."
    )
    response = input(f"Type exactly '{APPROVAL_PHRASE}' to proceed: ")
    path = authorize_final_test(
        lock_path=args.experiment_lock,
        authorization_path=args.output,
        approval_phrase=response,
    )
    print(f"Final test authorization: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
