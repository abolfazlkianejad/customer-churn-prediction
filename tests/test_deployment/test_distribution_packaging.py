"""Regression checks for the actual setuptools distribution and Docker context."""

from __future__ import annotations

import importlib
import inspect
import zipfile
from pathlib import Path
from typing import Any

import pytest
from setuptools.build_meta import build_wheel

from smartpredict.core.paths import PROJECT_ROOT


def test_actual_wheel_contains_all_smartpredict_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Build a real wheel; fail if any source module is omitted again."""
    output = tmp_path / "wheels"
    output.mkdir()
    monkeypatch.chdir(PROJECT_ROOT)
    source_root = PROJECT_ROOT / "src" / "smartpredict"
    source_modules = {
        f"smartpredict/{path.relative_to(source_root).as_posix()}"
        for path in source_root.rglob("*.py")
        if "__pycache__" not in path.parts
    }

    # This module is imported by tracked smartpredict.api.app but must also be
    # present as real source; wheel build success alone is not enough.
    assert (source_root / "api" / "errors.py").is_file()
    assert "smartpredict/api/errors.py" in source_modules

    wheel_name = build_wheel(str(output))
    wheel_path = output / wheel_name
    assert wheel_path.is_file()

    with zipfile.ZipFile(wheel_path) as archive:
        names = set(archive.namelist())
        assert "smartpredict/api/errors.py" in names
        missing = sorted(source_modules - names)
        assert not missing
        metadata_name = next(
            name for name in names if name.endswith(".dist-info/METADATA")
        )
        metadata = archive.read(metadata_name).decode("utf-8")

    assert "Name: smartpredict" in metadata
    assert "Version: 0.1.0" in metadata
    assert "Requires-Python: >=3.13" in metadata


def test_cached_artifacts_signature_matches_app_call_sites(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent app/dependency drift on model, report, and config directories."""
    app_module = importlib.import_module("smartpredict.api.app")
    dependencies = importlib.import_module("smartpredict.api.dependencies")
    parameters = inspect.signature(dependencies._cached_artifacts).parameters

    assert list(parameters) == ["models_dir", "reports_dir", "configs_dir"]
    assert parameters["models_dir"].default is inspect.Parameter.empty
    assert parameters["reports_dir"].default is None
    assert parameters["configs_dir"].default is None
    assert app_module._cached_artifacts is dependencies._cached_artifacts
    assert inspect.getfile(inspect.unwrap(dependencies._cached_artifacts)).endswith(
        "smartpredict/api/dependencies.py"
    ) or inspect.getfile(inspect.unwrap(dependencies._cached_artifacts)).endswith(
        "smartpredict\\api\\dependencies.py"
    )

    captured: dict[str, object] = {}
    sentinel = object()

    def fake_load_model_artifacts(**kwargs: object) -> Any:
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(dependencies, "load_model_artifacts", fake_load_model_artifacts)
    dependencies._cached_artifacts.cache_clear()
    try:
        result = dependencies._cached_artifacts("models", "reports", "configs")
    finally:
        dependencies._cached_artifacts.cache_clear()

    assert result is sentinel
    assert captured["models_dir"] == Path("models")


def test_dockerignore_does_not_exclude_smartpredict_data_or_required_bundle() -> None:
    """Only root raw/generated directories are excluded from Docker context."""
    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
    lines = {line.strip() for line in dockerignore.splitlines()}

    assert "/data" in lines
    assert "data" not in lines
    assert not any(line.startswith("src/smartpredict/data") for line in lines)
    assert not any(line.startswith("deployment/bundle") for line in lines)

    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY src ./src" in dockerfile
    assert "COPY deployment/bundle/models ./deployment/bundle/models" in dockerfile
    assert "COPY deployment/bundle/reports ./deployment/bundle/reports" in dockerfile
