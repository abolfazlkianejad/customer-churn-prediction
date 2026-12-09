"""Regression tests for the explicit model-artifact contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from smartpredict.core.exceptions import ArtifactError
from smartpredict.models.contract import (
    ARTIFACT_BUNDLE_SCHEMA_VERSION,
    build_integrity_payload,
    build_runtime_contract,
    compute_checksums,
    runtime_versions,
    validate_metadata_schema,
    validate_runtime_compatibility,
    verify_bundle_integrity,
)


def _paths(models_dir: Path, reports_dir: Path) -> dict[str, Path]:
    """Return the five bundle paths covered by the contract."""
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    return {
        "best_model": models_dir / "best_model.joblib",
        "preprocessor": models_dir / "preprocessing_pipeline.joblib",
        "metadata": models_dir / "model_metadata.json",
        "comparison": reports_dir / "model_comparison.json",
        "final_test": reports_dir / "final_test_report.json",
    }


def test_runtime_contract_records_exact_critical_versions() -> None:
    """A new bundle records the exact serialization-sensitive environment."""
    contract = build_runtime_contract()

    assert contract["schema_version"] == ARTIFACT_BUNDLE_SCHEMA_VERSION
    assert contract["python_major_minor"]
    assert contract["critical_versions"] == runtime_versions()
    assert set(contract["critical_versions"]) >= {
        "numpy",
        "pandas",
        "scikit-learn",
        "joblib",
        "xgboost",
    }


def test_runtime_mismatch_is_rejected_before_loading() -> None:
    """Any critical version mismatch fails with actionable remediation text."""
    contract = build_runtime_contract()
    contract["critical_versions"]["numpy"] = "0.0.0"
    metadata = {"runtime_contract": contract, "software_versions": contract}

    with pytest.raises(ArtifactError, match="compatibility check failed") as exc:
        validate_runtime_compatibility(metadata, runtime=runtime_versions())

    assert "numpy" in str(exc.value)
    assert "requirements-runtime.txt" in str(exc.value)


def test_missing_critical_versions_are_rejected() -> None:
    """A legacy metadata file without pinned versions is never loaded blindly."""
    metadata = {"software_versions": {"python": "3.13.4"}}

    with pytest.raises(ArtifactError, match="missing critical versions"):
        validate_runtime_compatibility(metadata, runtime=runtime_versions())


def test_checksums_detect_a_modified_bundle_file(tmp_path: Path) -> None:
    """Changing any checksummed component invalidates the bundle."""
    paths = _paths(tmp_path / "models", tmp_path / "reports")
    for label, path in paths.items():
        path.write_text(label, encoding="utf-8")
    metadata = {"artifact_integrity": build_integrity_payload(paths)}
    paths["comparison"].write_text("tampered", encoding="utf-8")

    with pytest.raises(ArtifactError, match="checksum mismatch.*comparison"):
        verify_bundle_integrity(paths, metadata)


def test_incomplete_bundle_is_rejected(tmp_path: Path) -> None:
    """A missing bundle component is reported before deserialization."""
    paths = _paths(tmp_path / "models", tmp_path / "reports")
    for label, path in paths.items():
        path.write_text(label, encoding="utf-8")
    metadata = {"artifact_integrity": build_integrity_payload(paths)}
    paths["preprocessor"].unlink()

    with pytest.raises(ArtifactError, match="missing components: preprocessor"):
        verify_bundle_integrity(paths, metadata)


def test_unreadable_bundle_component_is_reported_as_artifact_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unreadable file is normalized instead of leaking a raw OSError."""
    paths = _paths(tmp_path / "models", tmp_path / "reports")
    for label, path in paths.items():
        path.write_text(label, encoding="utf-8")
    target = paths["comparison"]
    original_open = Path.open

    def deny_target(self: Path, *args: Any, **kwargs: Any) -> Any:
        """Raise a permission error only for the selected component."""
        if self == target:
            raise PermissionError("denied by test")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_target)

    with pytest.raises(
        ArtifactError, match="Could not read bundle component 'comparison'"
    ) as exc:
        compute_checksums(paths)

    assert "PermissionError" in str(exc.value)
    assert isinstance(exc.value.__cause__, PermissionError)


def test_checksums_compare_case_insensitively(tmp_path: Path) -> None:
    """Recorded hexadecimal checksums match regardless of letter case."""
    paths = _paths(tmp_path / "models", tmp_path / "reports")
    for label, path in paths.items():
        path.write_text(label, encoding="utf-8")
    integrity = build_integrity_payload(paths)
    integrity["files"] = {
        label: digest.upper() for label, digest in integrity["files"].items()
    }

    verify_bundle_integrity(paths, {"artifact_integrity": integrity})


def test_metadata_schema_requires_every_contract_section() -> None:
    """The versioned metadata contract cannot be partially satisfied."""
    metadata: dict[str, Any] = {
        "schema_version": "2.0",
        "artifact_bundle_schema_version": ARTIFACT_BUNDLE_SCHEMA_VERSION,
        "model": {},
        "features": {},
        "software_versions": {},
        "runtime_contract": {},
        "artifact_integrity": {},
        "decision_threshold": {},
    }
    validate_metadata_schema(metadata)

    del metadata["runtime_contract"]
    with pytest.raises(ArtifactError, match="runtime_contract"):
        validate_metadata_schema(metadata)

    metadata["runtime_contract"] = {}
    metadata["schema_version"] = "9.9"
    with pytest.raises(ArtifactError, match="Unsupported artifact metadata"):
        validate_metadata_schema(metadata)
