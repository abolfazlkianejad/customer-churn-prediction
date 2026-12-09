"""Explicitly re-score the locked decision policy on the preserved test split."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from smartpredict.core.exceptions import SmartPredictError
from smartpredict.core.logging import configure_logging, get_logger
from smartpredict.evaluation.final_report import refresh_final_test_report

logger = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for final-report re-scoring."""
    parser = argparse.ArgumentParser(
        prog="python scripts/refresh_final_report.py",
        description="Re-score a saved bundle at its locked validation threshold.",
    )
    parser.add_argument("--data-config")
    parser.add_argument("--train-config")
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--reports-dir", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the existing report after backing it up.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the explicit final-report audit."""
    args = build_parser().parse_args(argv)
    configure_logging()
    try:
        report = refresh_final_test_report(
            data_config=args.data_config,
            train_config=args.train_config,
            models_dir=args.models_dir,
            reports_dir=args.reports_dir,
            overwrite=args.overwrite,
        )
    except SmartPredictError as exc:
        logger.error("Final report refresh failed: %s", exc)
        return 1
    print(
        "threshold="
        f"{report['decision_policy']['decision_threshold']} "
        f"test_roc_auc={report['test']['metrics']['roc_auc']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
