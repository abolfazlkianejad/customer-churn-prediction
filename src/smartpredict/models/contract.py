"""Explicit contract and integrity checks for saved model bundles.

A bundle is a versioned set of files, not just a pickled estimator. The checks
in this module fail before deserialization when the runtime cannot safely load
the saved objects, or when metadata and files disagree.
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from platform import python_version
from typing import Any

from smartpredict.core.exceptions import ArtifactError

ARTIFACT_BUNDLE_SCHEMA_VERSION = "2.0"
ARTIFACT_METADATA_SCHEMA_VERSION = "2.0"
SUPPORTED_ARTIFACT_SCHEMA_VERSIONS = frozenset({"1.0", "2.0"})
CRITICAL_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scikit-learn",
    "joblib",
    "xgboost",
)
BUNDLE_FILE_LABELS: tuple[str, ...] = (
    "best_model",
    "preprocessor",
    "metadata",
    "comparison",
    "final_test",
)
CHECKSUMMED_LABELS: tuple[str, ...] = (
    "best_model",
    "preprocessor",
    "comparison",
    "final_test",
)
REQUIRED_METADATA_SECTIONS: tuple[str, ...] = (
    "schema_version",
    "model",
    "features",
    "software_versions",
    "runtime_contract",
    "artifact_integrity",
    "decision_threshold",
)


def _installed_version(package: str) -> str:
    """Return the installed version of one distribution."""
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def runtime_versions() -> dict[str, str]:
    """Return exact versions of all critical serialization dependencies."""
    return {package: _installed_version(package) for package in CRITICAL_PACKAGES}


def build_runtime_contract() -> dict[str, Any]:
    """Describe the runtime that produced a new artifact bundle."""
    return {
        "schema_version": ARTIFACT_BUNDLE_SCHEMA_VERSION,
        "python": python_version(),
        "python_major_minor": f"{sys.version_info.major}.{sys.version_info.minor}",
        "critical_versions": runtime_versions(),
        "compatibility_rule": (
            "Exact critical package versions and the Python major/minor version "
            "must match before serialized artifacts are loaded."
        ),
    }


def _version_map(metadata: Mapping[str, Any]) -> dict[str, str]:
    """Resolve recorded versions from the current or legacy metadata layout."""
    contract = metadata.get("runtime_contract")
    if isinstance(contract, Mapping):
        recorded = contract.get("critical_versions")
        if isinstance(recorded, Mapping):
            return {str(key): str(value) for key, value in recorded.items()}
    legacy = metadata.get("software_versions")
    if isinstance(legacy, Mapping):
        return {str(key): str(value) for key, value in legacy.items()}
    msg = (
        "Artifact metadata does not record critical dependency versions. "
        "Rebuild the bundle with a supported training CLI or add an explicitly "
        "validated version contract; the bundle will not be loaded blindly."
    )
    raise ArtifactError(msg)


def validate_runtime_compatibility(
    metadata: Mapping[str, Any],
    *,
    runtime: Mapping[str, str] | None = None,
    python_major_minor: str | None = None,
) -> dict[str, str]:
    """Reject artifact/runtime combinations that are not explicitly supported.

    Args:
        metadata: Deserialized artifact metadata.
        runtime: Optional runtime version override, mainly useful in tests.
        python_major_minor: Optional Python major/minor override for tests and
            deployment configuration checks. The serving runtime always uses
            the active interpreter.

    Returns:
        Mapping of validated critical versions.

    Raises:
        ArtifactError: If versions are missing or incompatible.

    """
    recorded = _version_map(metadata)
    current = dict(runtime) if runtime is not None else runtime_versions()
    missing = [name for name in CRITICAL_PACKAGES if not recorded.get(name)]
    if missing:
        msg = (
            "Artifact metadata is missing critical versions: "
            + ", ".join(missing)
            + ". Install the pinned runtime and retrain with explicit --overwrite."
        )
        raise ArtifactError(msg)

    mismatches = [
        f"{name}: trained={recorded[name]} runtime={current.get(name, 'unknown')}"
        for name in CRITICAL_PACKAGES
        if recorded[name] != current.get(name)
    ]
    contract = metadata.get("runtime_contract")
    if isinstance(contract, Mapping):
        expected_python = str(contract.get("python_major_minor") or "")
        actual_python = python_major_minor or (
            f"{sys.version_info.major}.{sys.version_info.minor}"
        )
        if expected_python and expected_python != actual_python:
            mismatches.insert(
                0, f"python: trained={expected_python} runtime={actual_python}"
            )

    if mismatches:
        msg = (
            "Artifact/runtime compatibility check failed ("
            + "; ".join(mismatches)
            + "). Install the exact pinned runtime with "
            "'pip install -r requirements-runtime.txt' and restart. If the "
            "bundle was trained on a different stack, retrain it explicitly "
            "with --overwrite; do not suppress this check."
        )
        raise ArtifactError(msg)
    return {name: recorded[name] for name in CRITICAL_PACKAGES}


def compute_checksums(paths: Mapping[str, Path]) -> dict[str, str]:
    """Calculate SHA-256 digests for selected bundle files.

    The recorded digests are a self-reported integrity and drift check. They
    detect accidental or post-training modification of the bundle files, but
    they are not a signature and do not establish authenticity against an
    attacker who can rewrite both the files and the metadata.
    """
    digests: dict[str, str] = {}
    for label in CHECKSUMMED_LABELS:
        path = paths.get(label)
        if path is None or not path.is_file():
            msg = f"Cannot checksum missing bundle component '{label}'."
            raise ArtifactError(msg)
        digest = hashlib.sha256()
        try:
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
        except OSError as exc:
            msg = (
                f"Could not read bundle component '{label}' for integrity "
                f"verification: {type(exc).__name__}."
            )
            raise ArtifactError(msg) from exc
        digests[label] = digest.hexdigest()
    return digests


def build_integrity_payload(paths: Mapping[str, Path]) -> dict[str, Any]:
    """Create the integrity section embedded in artifact metadata."""
    return {
        "schema_version": ARTIFACT_BUNDLE_SCHEMA_VERSION,
        "algorithm": "sha256",
        "generated_at": datetime.now(tz=UTC).isoformat(),
        "files": compute_checksums(paths),
    }


def verify_bundle_integrity(
    paths: Mapping[str, Path], metadata: Mapping[str, Any]
) -> None:
    """Verify required files and their recorded checksums before loading.

    Args:
        paths: Resolved bundle paths.
        metadata: Deserialized artifact metadata.

    Raises:
        ArtifactError: If a component is missing, unrecorded, or modified.

    """
    missing = [
        label
        for label in BUNDLE_FILE_LABELS
        if paths.get(label) is None or not paths[label].is_file()
    ]
    if missing:
        msg = "Incomplete model bundle; missing components: " + ", ".join(missing)
        raise ArtifactError(msg)

    integrity = metadata.get("artifact_integrity")
    if not isinstance(integrity, Mapping) or integrity.get("algorithm") != "sha256":
        msg = (
            "Artifact metadata has no SHA-256 integrity record. Rebuild the "
            "bundle with the supported training CLI before serving it."
        )
        raise ArtifactError(msg)
    recorded = integrity.get("files")
    if not isinstance(recorded, Mapping):
        msg = "Artifact integrity record is missing file checksums."
        raise ArtifactError(msg)
    expected_labels = set(CHECKSUMMED_LABELS)
    actual_labels = set(recorded)
    if expected_labels != actual_labels:
        msg = "Artifact integrity record does not cover the required bundle files."
        raise ArtifactError(msg)
    mismatches = []
    for label, digest in compute_checksums(paths).items():
        if str(recorded.get(label)).lower() != digest.lower():
            mismatches.append(label)
    if mismatches:
        msg = (
            "Artifact checksum mismatch for: "
            + ", ".join(sorted(mismatches))
            + ". The bundle is incomplete or was modified after training; "
            "rebuild it explicitly rather than loading it."
        )
        raise ArtifactError(msg)


def validate_metadata_schema(metadata: Mapping[str, Any]) -> None:
    """Validate the high-level artifact bundle contract.

    Args:
        metadata: Deserialized artifact metadata.

    Raises:
        ArtifactError: If required sections are absent or inconsistent.

    """
    schema_version = str(metadata.get("schema_version", ""))
    if schema_version not in SUPPORTED_ARTIFACT_SCHEMA_VERSIONS:
        msg = f"Unsupported artifact metadata schema version: {schema_version!r}."
        raise ArtifactError(msg)
    contract_version = str(metadata.get("artifact_bundle_schema_version", ""))
    if contract_version != ARTIFACT_BUNDLE_SCHEMA_VERSION:
        msg = (
            "Artifact bundle contract version is missing or unsupported; "
            f"expected {ARTIFACT_BUNDLE_SCHEMA_VERSION}."
        )
        raise ArtifactError(msg)
    missing = [name for name in REQUIRED_METADATA_SECTIONS if name not in metadata]
    if missing:
        msg = "Artifact metadata is missing required sections: " + ", ".join(missing)
        raise ArtifactError(msg)
