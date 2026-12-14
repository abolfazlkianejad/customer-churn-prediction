"""Regression tests for C8 validation fixes and utilities."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.c8_validation as c8v  # noqa: E402

from smartpredict.c6_features import FEATURE_GROUPS as C6_GROUPS  # noqa: E402
from smartpredict.c6_features import C6Preprocessor  # noqa: E402
from smartpredict.c7_features import ALL_C7_GROUPS, C7Preprocessor  # noqa: E402


def test_logistic_params_are_valid_and_separate_from_xgb() -> None:
    """C8 helper function."""
    params = c8v.load_params()
    model = c8v.build_model("logistic", params["logistic"])
    assert model.max_iter == params["logistic"]["max_iter"]
    with pytest.raises(TypeError):
        c8v.build_model("logistic", params["production"])


def test_preprocessors_are_not_assumed_equivalent() -> None:
    """C8 helper function."""
    frame = c8v.load_data()[0].head(120)
    production = c8v.ProductionPreprocessor().fit(frame)
    c6 = C6Preprocessor(groups=tuple(C6_GROUPS)).fit(frame)
    c7 = C7Preprocessor(groups=ALL_C7_GROUPS).fit(frame)
    counts = (
        len(production.get_feature_names_out()),
        len(c6.get_feature_names_out()),
        len(c7.get_feature_names_out()),
    )
    assert counts[0] < counts[1] < counts[2]


def test_oof_signature_depends_on_preprocessor_identity() -> None:
    """C8 helper function."""
    dataset_sha = "abc"
    base = {
        "m": {
            "kind": "xgb",
            "preprocessor_name": "production_column_transformer",
            "params": {},
            "threshold": 0.5,
        }
    }
    changed = {
        "m": {
            "kind": "xgb",
            "preprocessor_name": "C7Preprocessor",
            "params": {},
            "threshold": 0.5,
        }
    }
    assert c8v.oof_signature(base, dataset_sha) != c8v.oof_signature(
        changed, dataset_sha
    )


def test_segment_report_skips_small_groups() -> None:
    """C8 helper function."""
    frame = c8v.load_data()[0].head(10).copy()
    frame["Contract"] = "Month-to-month"
    result = c8v.segment_report(
        frame,
        c8v.load_data()[1][:10],
        c8v.load_data()[1][:10].astype(float) / 10.0,
        0.5,
        "Contract",
    )
    assert result == {}


def test_candidate_bundle_has_no_fabricated_test_metrics() -> None:
    """C8 helper function."""
    path = (
        ROOT
        / "artifacts"
        / "c8"
        / "candidate_bundle"
        / "reports"
        / "final_test_report.json"
    )
    if not path.is_file():
        pytest.skip("C8 candidate bundle has not been generated yet")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["test"]["evaluated"] is False
    assert payload["test"]["metrics"] == {}
