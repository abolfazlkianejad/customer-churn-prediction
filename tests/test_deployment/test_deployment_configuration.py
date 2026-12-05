"""Static and behavioral regression tests for C1 and C2 deployment fixes."""

from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

from smartpredict.api.dependencies import load_model_artifacts
from smartpredict.core.exceptions import ArtifactError
from smartpredict.core.paths import PROJECT_ROOT
from smartpredict.models.contract import (
    BUNDLE_FILE_LABELS,
    build_runtime_contract,
    runtime_versions,
    validate_runtime_compatibility,
)


def _arg_value(dockerfile: str, name: str) -> str:
    """Return one Dockerfile ARG default value."""
    match = re.search(rf"^ARG {re.escape(name)}=(.*)$", dockerfile, re.MULTILINE)
    if match is None:
        msg = f"Dockerfile is missing ARG {name}."
        raise AssertionError(msg)
    return match.group(1).strip()


def _compose_config() -> dict[str, Any]:
    """Load the Compose file without interpolating environment variables."""
    config = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(
        encoding="utf-8"
    ))
    if not isinstance(config, dict):
        msg = "docker-compose.yml must contain a mapping."
        raise AssertionError(msg)
    return config


def _mount_map(config: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """Map container targets to host sources and mount modes."""
    service = config.get("services", {}).get("api", {})
    mounted: dict[str, tuple[str, str]] = {}
    for volume in service.get("volumes", []):
        source, target, mode = str(volume).rsplit(":", 2)
        mounted[target] = (source, mode)
    return mounted


def test_matching_python_major_minor_is_accepted() -> None:
    """A runtime with the recorded Python major/minor loads the contract."""
    contract = build_runtime_contract()
    metadata = {"runtime_contract": contract, "software_versions": contract}
    actual = f"{sys.version_info.major}.{sys.version_info.minor}"

    validated = validate_runtime_compatibility(
        metadata, runtime=runtime_versions(), python_major_minor=actual
    )

    assert validated == runtime_versions()


def test_incompatible_python_major_minor_is_rejected() -> None:
    """An old serving interpreter fails before any pickle is deserialized."""
    contract = build_runtime_contract()
    metadata = {"runtime_contract": contract, "software_versions": contract}
    actual = f"{sys.version_info.major}.{sys.version_info.minor}"
    incompatible = "3.11" if actual != "3.11" else "3.12"

    with pytest.raises(ArtifactError, match="compatibility check failed") as exc:
        validate_runtime_compatibility(
            metadata, runtime=runtime_versions(), python_major_minor=incompatible
        )

    assert "python: trained=" in str(exc.value)
    assert incompatible in str(exc.value)


def test_docker_runtime_matches_artifact_python_contract() -> None:
    """The image is a pinned Python 3.13 runtime matching the saved bundle."""
    metadata = json.loads(
        (PROJECT_ROOT / "artifacts/models/model_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    declared = _arg_value(dockerfile, "PYTHON_MAJOR_MINOR")
    image = _arg_value(dockerfile, "PYTHON_IMAGE")

    assert declared == metadata["runtime_contract"]["python_major_minor"]
    assert declared == "3.13"
    assert "python" in image
    assert "@sha256:" in image
    assert "3.11" not in image


def test_compose_mounts_every_artifact_component_read_only() -> None:
    """Compose supplies both bundle directories with read-only bind mounts."""
    config = _compose_config()
    mounts = _mount_map(config)
    environment = config["services"]["api"]["environment"]

    expected = {
        "/app/artifacts/models": "${SMARTPREDICT_HOST_MODELS_DIR:-./artifacts/models}",
        "/app/artifacts/reports": (
            "${SMARTPREDICT_HOST_REPORTS_DIR:-./artifacts/reports}"
        ),
    }
    for target, source in expected.items():
        assert target in mounts
        assert mounts[target][0] == source
        assert mounts[target][1] == "ro"
    assert environment["SMARTPREDICT_MODELS_DIR"] == "/app/artifacts/models"
    assert environment["SMARTPREDICT_REPORTS_DIR"] == "/app/artifacts/reports"
    assert ":?" in str(environment["SMARTPREDICT_API_KEY"])
    assert "SMARTPREDICT_API_KEY" in str(environment["SMARTPREDICT_API_KEY"])
    assert environment["SMARTPREDICT_ALLOW_UNAUTHENTICATED"] == "false"


def test_bundle_labels_cover_models_and_reports() -> None:
    """The five-component contract spans both mounted directories."""
    assert BUNDLE_FILE_LABELS == (
        "best_model",
        "preprocessor",
        "metadata",
        "comparison",
        "final_test",
    )


def test_correctly_mounted_reports_allow_successful_validation(
    deployment_models_dir: Path, deployment_reports_dir: Path
) -> None:
    """A complete two-directory bundle passes the production loader."""
    artifacts = load_model_artifacts(
        models_dir=deployment_models_dir, reports_dir=deployment_reports_dir
    )

    assert artifacts.selected_model == "xgboost"
    assert (deployment_reports_dir / "model_comparison.json").is_file()
    assert (deployment_reports_dir / "final_test_report.json").is_file()


def test_missing_reports_fail_before_deserialization(
    deployment_models_dir: Path, deployment_reports_dir: Path
) -> None:
    """Mounting only the models directory produces an explicit bundle error."""
    (deployment_reports_dir / "model_comparison.json").unlink()
    (deployment_reports_dir / "final_test_report.json").unlink()

    with pytest.raises(ArtifactError, match="missing components") as exc:
        load_model_artifacts(
            models_dir=deployment_models_dir, reports_dir=deployment_reports_dir
        )

    message = str(exc.value)
    assert "comparison" in message
    assert "final_test" in message


def test_dockerignore_keeps_runtime_secrets_and_dev_artifacts_out_of_context() -> None:
    """Build context exclusions prevent secrets, data, and dev files from leaking."""
    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
    required_patterns = (
        ".git",
        ".env",
        ".env.*",
        "!.env.example",
        "/data",
        "tests",
        "notebooks",
        "artifacts",
        "requirements-dev.txt",
    )
    for pattern in required_patterns:
        assert pattern in dockerignore.splitlines()


def test_dockerfile_uses_declared_runtime_entrypoints_and_healthcheck() -> None:
    """Container startup and health probes use the supported CLI/module paths."""
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert 'CMD ["python", "-m", "smartpredict.cli.serve"]' in dockerfile
    assert (
        'CMD ["python", "-m", "smartpredict.deployment.healthcheck"]' in dockerfile
    )
    assert "HEALTHCHECK" in dockerfile


def _package_name(requirement: str) -> str:
    """Return a normalized distribution name for one requirement line."""
    match = re.match(r"([A-Za-z0-9_.-]+)", requirement.strip())
    if match is None:
        msg = f"Unrecognized requirement line: {requirement!r}"
        raise AssertionError(msg)
    return match.group(1).lower().replace("_", "-")


def _requirement_lines(path: Path) -> list[str]:
    """Return non-comment, non-include requirement lines."""
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("-r "):
            continue
        lines.append(line)
    return lines


def _requirement_map(path: Path) -> dict[str, str]:
    """Map normalized package names to exact pinned versions."""
    pinned: dict[str, str] = {}
    for line in _requirement_lines(path):
        name = _package_name(line)
        if "==" not in line:
            continue
        pinned[name] = line.split("==", 1)[1].split()[0]
    return pinned


def test_dependency_manifests_are_consistent() -> None:
    """pyproject, runtime pins, dev tools, and the reduced image set agree."""
    pyproject = tomllib.loads(
        (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    project = pyproject["project"]

    declared_runtime = {_package_name(item) for item in project["dependencies"]}
    pinned_runtime = {
        _package_name(line)
        for line in _requirement_lines(PROJECT_ROOT / "requirements.txt")
    }
    assert declared_runtime == pinned_runtime

    declared_dev = {
        _package_name(item) for item in project["optional-dependencies"]["dev"]
    }
    pinned_dev = {
        _package_name(line)
        for line in _requirement_lines(PROJECT_ROOT / "requirements-dev.txt")
    }
    assert declared_dev == pinned_dev

    dev_text = (PROJECT_ROOT / "requirements-dev.txt").read_text(encoding="utf-8")
    assert "-r requirements.txt" in dev_text.splitlines()

    # The image keeps an intentionally reduced, CPU-only serving set. It is a
    # subset of the full runtime pins plus transitive dependencies, it excludes
    # the training/explainability stack and dev tooling, and overlapping pins
    # must match exactly.
    image_requirements = PROJECT_ROOT / "requirements-runtime.txt"
    image_names = {
        _package_name(line) for line in _requirement_lines(image_requirements)
    }
    serving_names = {
        "fastapi",
        "joblib",
        "numpy",
        "pandas",
        "pydantic",
        "pydantic-settings",
        "pyyaml",
        "scikit-learn",
        "uvicorn",
        "xgboost",
    }
    assert serving_names <= image_names
    assert image_names.isdisjoint(
        {
            "matplotlib",
            "seaborn",
            "shap",
            "optuna",
            "pytest",
            "pytest-cov",
            "httpx",
            "ruff",
            "mypy",
            "nvidia-nccl-cu12",
        }
    )
    full_pins = _requirement_map(PROJECT_ROOT / "requirements.txt")
    image_pins = _requirement_map(image_requirements)
    for name, version in image_pins.items():
        if name in full_pins:
            assert full_pins[name] == version
