"""Reproducible stratified train/validation/test splitting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from smartpredict.config.schema import DatasetSpec
from smartpredict.core.exceptions import DataError
from smartpredict.core.logging import get_logger
from smartpredict.core.paths import ensure_directory

logger = get_logger(__name__)


@dataclass(frozen=True)
class SplitMetadata:
    """Audit trail for one dataset split."""

    strategy: str
    seed: int
    ratios: dict[str, float]
    n_total: int
    sizes: dict[str, int]
    class_counts: dict[str, dict[str, int]]
    indices: dict[str, tuple[int, ...]]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the split metadata."""
        return {
            "strategy": self.strategy,
            "seed": self.seed,
            "ratios": dict(self.ratios),
            "n_total": self.n_total,
            "sizes": dict(self.sizes),
            "class_counts": {
                name: dict(counts) for name, counts in self.class_counts.items()
            },
            "indices": {name: list(index) for name, index in self.indices.items()},
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class SplitResult:
    """Three disjoint datasets produced by one split operation."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    metadata: SplitMetadata


def stratified_split(
    frame: pd.DataFrame, spec: DatasetSpec, *, seed: int | None = None
) -> SplitResult:
    """Split a validated dataset while preserving target class proportions.

    The split uses original row indices only; no transformation is fitted here.
    Test rows are separated before any preprocessing statistics are computed.

    Args:
        frame: Validated dataframe containing the configured target column.
        spec: Dataset specification with ratios, strategy, and labels.
        seed: Optional seed override; defaults to the configured split seed.

    Returns:
        Disjoint train, validation, and test dataframes with split metadata.

    Raises:
        DataError: If stratification is impossible or the split ratios fail.

    """
    if spec.split.strategy.value != "stratified":
        msg = f"Unsupported split strategy: {spec.split.strategy!r}"
        raise DataError(msg)

    active_seed = spec.split.seed if seed is None else seed
    target = frame[spec.target_column].astype("string").str.strip()
    labels = (target == spec.positive_label).astype(int)
    counts = labels.value_counts()
    if len(counts) != 2 or int(counts.min()) < 2:
        msg = (
            "Stratified splitting requires at least two rows in each target class; "
            f"got {labels.value_counts().to_dict()}"
        )
        raise DataError(msg)

    holdout_ratio = spec.split.validation + spec.split.test
    try:
        train, holdout = train_test_split(
            frame,
            test_size=holdout_ratio,
            random_state=active_seed,
            stratify=labels,
            shuffle=True,
        )
        holdout_labels = (holdout[spec.target_column] == spec.positive_label).astype(
            int
        )
        validation, test = train_test_split(
            holdout,
            test_size=spec.split.test / holdout_ratio,
            random_state=active_seed,
            stratify=holdout_labels,
            shuffle=True,
        )
    except ValueError as exc:
        msg = f"Could not produce the configured split: {exc}"
        raise DataError(msg) from exc

    indices = {
        "train": tuple(int(index) for index in train.index),
        "validation": tuple(int(index) for index in validation.index),
        "test": tuple(int(index) for index in test.index),
    }
    index_sets = {name: set(values) for name, values in indices.items()}
    if (
        index_sets["train"] & index_sets["validation"]
        or index_sets["train"] & index_sets["test"]
        or index_sets["validation"] & index_sets["test"]
    ):
        msg = "Split produced overlapping row indices."
        raise DataError(msg)

    splits = {"train": train, "validation": validation, "test": test}
    class_counts = {}
    for name, subset in splits.items():
        subset_labels = subset[spec.target_column].astype("string").str.strip()
        class_counts[name] = {
            "positive": int((subset_labels == spec.positive_label).sum()),
            "negative": int((subset_labels == spec.negative_label).sum()),
        }

    metadata = SplitMetadata(
        strategy=spec.split.strategy.value,
        seed=active_seed,
        ratios={
            "train": spec.split.train,
            "validation": spec.split.validation,
            "test": spec.split.test,
        },
        n_total=int(frame.shape[0]),
        sizes={name: int(subset.shape[0]) for name, subset in splits.items()},
        class_counts=class_counts,
        indices=indices,
        created_at=datetime.now(tz=UTC).isoformat(),
    )
    logger.info("Split sizes: %s", metadata.sizes)
    return SplitResult(
        train=train, validation=validation, test=test, metadata=metadata
    )


def save_split_metadata(metadata: SplitMetadata, path: str | Path) -> Path:
    """Persist split metadata as JSON.

    Args:
        metadata: Metadata to persist.
        path: Destination file path.

    Returns:
        Path of the written file.

    """
    destination = Path(path)
    ensure_directory(destination.parent)
    destination.write_text(
        json.dumps(metadata.to_dict(), indent=2), encoding="utf-8"
    )
    return destination
