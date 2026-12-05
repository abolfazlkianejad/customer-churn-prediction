"""Regression checks for the actual setuptools distribution and Docker context."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from setuptools.build_meta import build_wheel

from smartpredict.core.paths import PROJECT_ROOT

REQUIRED_PACKAGE_MODULES = (
    "smartpredict/__init__.py",
    "smartpredict/data/__init__.py",
    "smartpredict/data/schema.py",
    "smartpredict/data/loader.py",
    "smartpredict/data/validation.py",
    "smartpredict/data/splitter.py",
    "smartpredict/data/pipeline.py",
    "smartpredict/models/inference.py",
    "smartpredict/api/app.py",
)


def test_actual_wheel_contains_all_smartpredict_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Build a real wheel; fail if smartpredict.data is omitted again."""
    output = tmp_path / "wheels"
    output.mkdir()
    monkeypatch.chdir(PROJECT_ROOT)

    wheel_name = build_wheel(str(output))
    wheel_path = output / wheel_name
    assert wheel_path.is_file()

    with zipfile.ZipFile(wheel_path) as archive:
        names = set(archive.namelist())
        missing = sorted(set(REQUIRED_PACKAGE_MODULES) - names)
        assert not missing
        metadata_name = next(
            name for name in names if name.endswith(".dist-info/METADATA")
        )
        metadata = archive.read(metadata_name).decode("utf-8")

    assert "Name: smartpredict" in metadata
    assert "Version: 0.1.0" in metadata
    assert "Requires-Python: >=3.13" in metadata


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
