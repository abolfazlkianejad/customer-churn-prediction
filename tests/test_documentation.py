"""Static documentation hygiene checks for release-facing claims."""

from __future__ import annotations

import re
from pathlib import Path

from smartpredict.core.paths import PROJECT_ROOT

_REPORT_REFERENCE = re.compile(r"(?<![\w/])(reports/[\w./-]+\.md)")
_MARKDOWN_LINK = re.compile(r"(?<!!)\[([^\]]*)\]\(([^)]+)\)")
_IMAGE_LINK = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_EXTERNAL_PREFIXES = ("http://", "https://", "mailto:")


def _documentation_files() -> list[Path]:
    """Return README, docs Markdown, and every report document."""
    return [
        PROJECT_ROOT / "README.md",
        *sorted((PROJECT_ROOT / "docs").rglob("*.md")),
        *sorted((PROJECT_ROOT / "reports").rglob("*.md")),
    ]


def _local_target(raw_target: str) -> Path | None:
    """Return the local path for a relative reference, or None if external."""
    target = raw_target.strip()
    if target.startswith((*_EXTERNAL_PREFIXES, "#")):
        return None
    path_part = target.split("#", 1)[0].split("?", 1)[0]
    if not path_part:
        return None
    return Path(path_part)


def test_every_referenced_report_exists() -> None:
    """No README, docs, or report points at a missing report document."""
    missing: list[str] = []
    for document in _documentation_files():
        text = document.read_text(encoding="utf-8")
        for reference in sorted(set(_REPORT_REFERENCE.findall(text))):
            if not (PROJECT_ROOT / reference).is_file():
                missing.append(f"{document.relative_to(PROJECT_ROOT)} -> {reference}")

    assert not missing, "Missing report documents: " + ", ".join(missing)


def test_local_markdown_links_resolve() -> None:
    """Relative Markdown links in documentation point at real files."""
    missing: list[str] = []
    for document in _documentation_files():
        text = document.read_text(encoding="utf-8")
        for _, raw_target in _MARKDOWN_LINK.findall(text):
            local = _local_target(raw_target)
            if local is None:
                continue
            if not (document.parent / local).resolve().exists():
                missing.append(
                    f"{document.relative_to(PROJECT_ROOT)} -> {raw_target.strip()}"
                )

    assert not missing, "Unresolved local links: " + ", ".join(missing)


def test_local_image_references_resolve() -> None:
    """Relative image references in documentation point at real files."""
    missing: list[str] = []
    for document in _documentation_files():
        text = document.read_text(encoding="utf-8")
        for _, raw_target in _IMAGE_LINK.findall(text):
            local = _local_target(raw_target)
            if local is None:
                continue
            if not (document.parent / local).resolve().exists():
                missing.append(
                    f"{document.relative_to(PROJECT_ROOT)} -> {raw_target.strip()}"
                )

    assert not missing, "Missing local images: " + ", ".join(missing)


def test_documentation_files_include_docs_directory() -> None:
    """The docs/ Markdown files are covered by link and report checks."""
    included = {path.resolve() for path in _documentation_files()}
    expected = {path.resolve() for path in (PROJECT_ROOT / "docs").rglob("*.md")}

    assert expected, "No docs Markdown files found."
    assert expected <= included, "docs Markdown files are omitted from audits."


def test_documented_authentication_default_is_secure() -> None:
    """The example environment and README both advertise the secure default."""
    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

    assert "SMARTPREDICT_ALLOW_UNAUTHENTICATED=false" in env_example
    assert (
        "| `SMARTPREDICT_ALLOW_UNAUTHENTICATED` | `false` |"
        in readme
    )
