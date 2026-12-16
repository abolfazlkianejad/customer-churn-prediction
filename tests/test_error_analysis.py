"""Unit tests for diagnostic error analysis in scripts/error_analysis.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from smartpredict.config.loader import load_dataset_spec, load_training_config
from smartpredict.core.exceptions import DataError
from smartpredict.core.paths import PROJECT_ROOT
from smartpredict.data.pipeline import run_data_pipeline
from smartpredict.models.pipeline import run_training_workflow


def _load_error_analysis_module() -> Any:
    """Import scripts/error_analysis.py dynamically for testing."""
    script_path = PROJECT_ROOT / "scripts" / "error_analysis.py"
    spec = importlib.util.spec_from_file_location(
        "smartpredict_error_analysis", script_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_error_analysis_uses_validated_bundle_without_raw_joblib_load() -> None:
    """The error analysis script delegates artifact loading to the validator."""
    source = (PROJECT_ROOT / "scripts" / "error_analysis.py").read_text(
        encoding="utf-8"
    )
    assert "joblib.load" not in source
    assert "load_validated_bundle" in source


def test_error_analysis_exports_fp_fn_report_and_diagnostics(
    fast_training_configs: dict[str, Path],
    tmp_path: Path,
) -> None:
    """Diagnostic analysis identifies FP/FN rows and writes structured JSON."""
    module = _load_error_analysis_module()
    result = run_training_workflow(
        data_config=fast_training_configs["data_config"],
        train_config=fast_training_configs["train_config"],
        models_dir=fast_training_configs["models_dir"],
        reports_dir=fast_training_configs["reports_dir"],
        plots_dir=fast_training_configs["plots_dir"],
        decision_threshold=0.46,
        overwrite=True,
    )
    test_csv = tmp_path / "locked_test.csv"
    result.split.test.to_csv(test_csv, index=False)
    output_json = tmp_path / "artifacts" / "reports" / "error_analysis.json"

    report = module.run_error_analysis(
        test_data=test_csv,
        models_dir=fast_training_configs["models_dir"],
        reports_dir=fast_training_configs["reports_dir"],
        output_path=output_json,
    )

    assert output_json.is_file()
    loaded = json.loads(output_json.read_text(encoding="utf-8"))
    assert loaded == report
    assert loaded["diagnostic_only"] is True
    assert loaded["governance"]["test_used_for_tuning"] is False
    assert loaded["governance"]["test_used_for_threshold_selection"] is False
    assert loaded["model"]["decision_threshold"] == pytest.approx(0.46)

    summary = loaded["summary"]
    assert summary["false_positives_count"] == len(loaded["false_positives"])
    assert summary["false_negatives_count"] == len(loaded["false_negatives"])
    assert summary["total_errors"] == (
        summary["false_positives_count"] + summary["false_negatives_count"]
    )
    for bucket_name, expected_actual, expected_pred in (
        ("false_positives", 0, 1),
        ("false_negatives", 1, 0),
    ):
        for item in loaded[bucket_name]:
            assert item["customer_id"]
            assert item["actual_label"] == expected_actual
            assert item["predicted_label"] == expected_pred
            assert 0.0 <= item["predicted_probability"] <= 1.0
            assert "avg_monthly_charge" in item["diagnostic_features"]
            assert "active_services_count" in item["diagnostic_features"]


def test_error_analysis_handles_zero_errors_edge_case(
    fast_training_configs: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When all records match predicted labels, FP/FN lists are cleanly empty."""
    module = _load_error_analysis_module()
    result = run_training_workflow(
        data_config=fast_training_configs["data_config"],
        train_config=fast_training_configs["train_config"],
        models_dir=fast_training_configs["models_dir"],
        reports_dir=fast_training_configs["reports_dir"],
        plots_dir=fast_training_configs["plots_dir"],
        overwrite=True,
    )
    bundle = module.load_validated_bundle(
        models_dir=fast_training_configs["models_dir"],
        reports_dir=fast_training_configs["reports_dir"],
    )
    test_frame = result.split.test.head(4).copy()
    labels = np.array([1, 0, 1, 0])
    test_frame[bundle.spec.target_column] = [
        bundle.spec.positive_label if val == 1 else bundle.spec.negative_label
        for val in labels
    ]

    class _ExactResult:
        """Minimal stub matching PredictionResult for zero-error testing."""

        labels = np.array([1, 0, 1, 0])
        probabilities = np.array([0.9, 0.1, 0.8, 0.2])

    monkeypatch.setattr(
        module, "predict_from_raw", lambda *args, **kwargs: _ExactResult()
    )

    report = module.build_error_analysis_report(bundle, test_frame)
    assert report["summary"]["false_positives_count"] == 0
    assert report["summary"]["false_negatives_count"] == 0
    assert report["false_positives"] == []
    assert report["false_negatives"] == []


def test_error_analysis_rejects_empty_or_unlabeled_test_frame(
    fast_training_configs: dict[str, Path],
) -> None:
    """Empty datasets or missing target columns fail explicitly."""
    module = _load_error_analysis_module()
    result = run_training_workflow(
        data_config=fast_training_configs["data_config"],
        train_config=fast_training_configs["train_config"],
        models_dir=fast_training_configs["models_dir"],
        reports_dir=fast_training_configs["reports_dir"],
        plots_dir=fast_training_configs["plots_dir"],
        overwrite=True,
    )
    bundle = module.load_validated_bundle(
        models_dir=fast_training_configs["models_dir"],
        reports_dir=fast_training_configs["reports_dir"],
    )

    with pytest.raises(DataError, match="at least one test record"):
        module.build_error_analysis_report(
            bundle, pd.DataFrame(columns=list(bundle.spec.expected_columns))
        )

    unlabeled = result.split.test.drop(columns=[bundle.spec.target_column])
    with pytest.raises(DataError, match="missing required target column"):
        module.build_error_analysis_report(bundle, unlabeled)


def test_error_analysis_uses_persisted_test_split_and_refuses_silent_resplit(
    fast_training_configs: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default execution requires persisted test.csv and blocks silent resplits."""
    module = _load_error_analysis_module()
    processed_dir = tmp_path / "processed"
    data_reports_dir = tmp_path / "data_reports"
    run_data_pipeline(
        data_config=fast_training_configs["data_config"],
        train_config=fast_training_configs["train_config"],
        output_dir=processed_dir,
        reports_dir=data_reports_dir,
    )
    run_training_workflow(
        data_config=fast_training_configs["data_config"],
        train_config=fast_training_configs["train_config"],
        models_dir=fast_training_configs["models_dir"],
        reports_dir=fast_training_configs["reports_dir"],
        plots_dir=fast_training_configs["plots_dir"],
        decision_threshold=0.46,
        overwrite=True,
    )

    orig_load = module.load_validated_bundle

    def _patched_bundle(**kwargs: Any) -> Any:
        """Override bundle spec/config to use temporary test split directories."""
        bundle = orig_load(**kwargs)
        spec = load_dataset_spec(fast_training_configs["data_config"])
        cfg = load_training_config(
            fast_training_configs["data_config"],
            fast_training_configs["train_config"],
        )
        opt = replace(cfg.optimization, data_directory=processed_dir)
        return replace(bundle, spec=spec, config=replace(cfg, optimization=opt))

    monkeypatch.setattr(module, "load_validated_bundle", _patched_bundle)

    output_json = tmp_path / "reports" / "persisted_ea.json"
    report = module.run_error_analysis(
        models_dir=fast_training_configs["models_dir"],
        reports_dir=fast_training_configs["reports_dir"],
        output_path=output_json,
    )
    assert report["dataset"]["source"] == "persisted_test_split"
    assert report["dataset"]["is_persisted_locked_split"] is True
    assert report["dataset"]["reconstructed"] is False
    assert report["governance"]["persisted_test_split_verified"] is True
    assert report["governance"]["reconstructed_from_raw"] is False

    # Mismatched persisted test row count must fail loudly
    test_csv = processed_dir / "test.csv"
    corrupted = pd.read_csv(test_csv).head(3)
    corrupted.to_csv(test_csv, index=False)
    with pytest.raises(DataError, match="does not match the evaluated bundle"):
        module.run_error_analysis(
            models_dir=fast_training_configs["models_dir"],
            reports_dir=fast_training_configs["reports_dir"],
            output_path=output_json,
        )

    # Removing persisted test.csv must fail by default even though raw CSV exists
    test_csv.unlink()
    with pytest.raises(DataError, match="--allow-reconstructed-split"):
        module.run_error_analysis(
            models_dir=fast_training_configs["models_dir"],
            reports_dir=fast_training_configs["reports_dir"],
            output_path=output_json,
        )

    # Explicit opt-in reconstructs and clearly labels as non-identical
    recon_json = tmp_path / "reports" / "reconstructed_ea.json"
    reconstructed = module.run_error_analysis(
        allow_reconstructed_split=True,
        models_dir=fast_training_configs["models_dir"],
        reports_dir=fast_training_configs["reports_dir"],
        output_path=recon_json,
    )
    assert reconstructed["dataset"]["source"] == "reconstructed_raw_stratified_split"
    assert reconstructed["dataset"]["is_persisted_locked_split"] is False
    assert reconstructed["dataset"]["reconstructed"] is True
    assert (
        "NOT guaranteed identical"
        in reconstructed["dataset"]["reconstruction_warning"]
    )
    assert reconstructed["governance"]["persisted_test_split_verified"] is False
    assert reconstructed["governance"]["reconstructed_from_raw"] is True
    assert "split_integrity_notice" in reconstructed["governance"]


def test_error_analysis_fp_fn_classification_and_id_safety(
    fast_training_configs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TP/TN/FP/FN counts and missing customer IDs are classified accurately."""
    module = _load_error_analysis_module()
    result = run_training_workflow(
        data_config=fast_training_configs["data_config"],
        train_config=fast_training_configs["train_config"],
        models_dir=fast_training_configs["models_dir"],
        reports_dir=fast_training_configs["reports_dir"],
        plots_dir=fast_training_configs["plots_dir"],
        overwrite=True,
    )
    bundle = module.load_validated_bundle(
        models_dir=fast_training_configs["models_dir"],
        reports_dir=fast_training_configs["reports_dir"],
    )
    test_frame = result.split.test.head(4).copy()
    test_frame[bundle.spec.target_column] = ["Yes", "No", "Yes", "No"]
    test_frame[bundle.spec.id_column] = ["ID-TP", "ID-FP", "ID-FN", None]

    class _ControlledResult:
        """Deterministic inference stub covering TP, FP, FN, TN."""

        labels = np.array([1, 1, 0, 0])
        probabilities = np.array([0.85, 0.72, 0.25, 0.15])

    monkeypatch.setattr(
        module, "predict_from_raw", lambda *args, **kwargs: _ControlledResult()
    )

    report = module.build_error_analysis_report(bundle, test_frame)
    summary = report["summary"]
    assert summary["true_positives_count"] == 1
    assert summary["false_positives_count"] == 1
    assert summary["false_negatives_count"] == 1
    assert summary["true_negatives_count"] == 1
    assert summary["false_positive_customer_ids"] == ["ID-FP"]
    assert summary["false_negative_customer_ids"] == ["ID-FN"]
