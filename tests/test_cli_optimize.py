"""Regression tests for the optimization command-line interface."""

from __future__ import annotations

import subprocess
import sys

from smartpredict.core.paths import PROJECT_ROOT


def test_optimize_module_help_runs_in_a_fresh_interpreter() -> None:
    """``python -m smartpredict.cli.optimize --help`` must not hit an import cycle.

    The check runs in a fresh interpreter because the original failure was a
    package-level circular import that only appears when this module is the
    first ``smartpredict`` module imported.
    """
    result = subprocess.run(
        [sys.executable, "-B", "-m", "smartpredict.cli.optimize", "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()
