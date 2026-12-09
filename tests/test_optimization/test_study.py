"""Synthetic tests for Optuna study lifecycle and failure handling."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import optuna
import pytest

from smartpredict.config.schema import TrainingConfig
from smartpredict.core.exceptions import OptimizationError
from smartpredict.optimization import study as study_module
from smartpredict.optimization.study import (
    close_optuna_storage,
    create_or_load_study,
    run_optimization,
    study_report,
)


def _study_config(
    training_config: TrainingConfig, directory: Path, name: str, n_trials: int
) -> TrainingConfig:
    """Return a fast study-only configuration using synthetic artifacts."""
    optimization = replace(
        training_config.optimization,
        n_trials=n_trials,
        timeout_seconds=None,
        output_dir=directory,
        study_name=name,
        seed=42,
        resume=False,
    )
    return replace(training_config, optimization=optimization)


def _quadratic(trial: Any) -> float:
    """Return a deterministic maximization objective for synthetic trials."""
    value = trial.suggest_float("value", -5.0, 5.0)
    return -((value - 2.0) ** 2)


def test_study_creation_persistence_and_resume(
    training_config: TrainingConfig, tmp_path: Path
) -> None:
    """A SQLite study is created, persisted, and safely resumed."""
    config = _study_config(training_config, tmp_path, "creation_test", 4)
    study, created, storage_path = create_or_load_study(config.optimization)
    assert created is True
    assert storage_path.is_file()

    result = run_optimization(
        study,
        _quadratic,
        config.optimization,
        storage_path=storage_path,
        created=created,
        resumed=False,
    )
    assert result.completed_trials == 4
    result.close()

    resumed, created_again, _ = create_or_load_study(
        config.optimization, resume=True
    )
    assert created_again is False
    assert len(resumed.trials) == 4
    close_optuna_storage(resumed)

    with pytest.raises(OptimizationError, match="--resume"):
        create_or_load_study(config.optimization, resume=False)


def test_studies_are_reproducible_with_same_seed(
    training_config: TrainingConfig, tmp_path: Path
) -> None:
    """Two seeded studies propose identical synthetic parameter sequences."""
    sequences: list[list[dict[str, Any]]] = []
    best_values: list[float | None] = []
    for index in range(2):
        directory = tmp_path / f"run_{index}"
        config = _study_config(training_config, directory, "repro_test", 5)
        study, created, storage_path = create_or_load_study(config.optimization)
        result = run_optimization(
            study,
            _quadratic,
            config.optimization,
            storage_path=storage_path,
            created=created,
            resumed=False,
        )
        sequences.append([dict(trial.params) for trial in study.trials])
        best_values.append(result.best_value)
        result.close()

    assert sequences[0] == sequences[1]
    assert best_values[0] == best_values[1]


def test_failed_trials_do_not_abort_study(
    training_config: TrainingConfig, tmp_path: Path
) -> None:
    """Caught trial exceptions are counted while successful trials complete."""

    def flaky_objective(trial: Any) -> float:
        """Fail every other synthetic trial."""
        value = trial.suggest_float("value", -5.0, 5.0)
        if trial.number % 2 == 0:
            msg = "synthetic trial failure"
            raise ValueError(msg)
        return -((value - 2.0) ** 2)

    config = _study_config(training_config, tmp_path, "failure_test", 4)
    study, created, storage_path = create_or_load_study(config.optimization)
    result = run_optimization(
        study,
        flaky_objective,
        config.optimization,
        storage_path=storage_path,
        created=created,
        resumed=False,
    )

    assert result.completed_trials == 2
    assert result.failed_trials == 2
    assert result.total_trials == 4
    assert result.best_trial is not None
    result.close()


def test_study_reports_bounded_search_without_claiming_pruning(
    training_config: TrainingConfig, tmp_path: Path
) -> None:
    """The report is honest about the pruner, trial budget, and test access."""
    config = _study_config(training_config, tmp_path, "honest_report", 3)
    study, created, storage_path = create_or_load_study(config.optimization)

    assert isinstance(study.pruner, optuna.pruners.NopPruner)

    result = run_optimization(
        study,
        _quadratic,
        config.optimization,
        storage_path=storage_path,
        created=created,
        resumed=False,
    )
    report = study_report(
        result,
        config.optimization,
        baseline_params={},
        optimized_params=result.best_params,
    )

    assert report["budget"]["configured_trials"] == 3
    assert report["budget"]["pruned_trials"] == 0
    assert report["data_access"]["test_split"] is None
    assert "not evidence of a global optimum" in report["interpretation"]["claim_limit"]
    result.close()


def test_all_failed_trials_raise_domain_error(
    training_config: TrainingConfig, tmp_path: Path
) -> None:
    """A study with no completed trial fails explicitly instead of silently."""

    def always_fails(trial: Any) -> float:
        """Force every synthetic trial to fail."""
        trial.suggest_float("value", -1.0, 1.0)
        msg = "synthetic failure"
        raise ValueError(msg)

    config = _study_config(training_config, tmp_path, "all_failed_test", 2)
    study, created, storage_path = create_or_load_study(config.optimization)
    with pytest.raises(OptimizationError, match="without any completed trial"):
        run_optimization(
            study,
            always_fails,
            config.optimization,
            storage_path=storage_path,
            created=created,
            resumed=False,
        )


def test_result_close_disposes_session_and_engine_exactly_once(
    training_config: TrainingConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repeated result close cannot double-close Optuna's RDB backend."""
    config = _study_config(training_config, tmp_path, "idempotent_close", 1)
    study, created, storage_path = create_or_load_study(config.optimization)
    result = run_optimization(
        study,
        _quadratic,
        config.optimization,
        storage_path=storage_path,
        created=created,
        resumed=False,
    )
    backend = study._storage._backend
    calls = {"remove_session": 0, "engine_dispose": 0}
    original_remove_session = backend.scoped_session.remove
    original_dispose = backend.engine.dispose

    def tracked_remove_session() -> None:
        calls["remove_session"] += 1
        original_remove_session()

    def tracked_dispose(*args: Any, **kwargs: Any) -> None:
        calls["engine_dispose"] += 1
        original_dispose(*args, **kwargs)

    monkeypatch.setattr(backend.scoped_session, "remove", tracked_remove_session)
    monkeypatch.setattr(backend.engine, "dispose", tracked_dispose)

    result.close()
    result.close()

    assert calls == {"remove_session": 1, "engine_dispose": 1}


def test_optimize_exception_closes_storage_exactly_once(
    training_config: TrainingConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unexpected optimizer exception propagates after one cleanup attempt."""
    config = _study_config(training_config, tmp_path, "exception_close", 1)
    study, created, storage_path = create_or_load_study(config.optimization)
    close_calls = 0
    original_close = study_module.close_optuna_storage

    def tracked_close(candidate: Any) -> None:
        nonlocal close_calls
        close_calls += 1
        original_close(candidate)

    def fail_optimize(*args: Any, **kwargs: Any) -> None:
        msg = "synthetic optimizer failure"
        raise RuntimeError(msg)

    monkeypatch.setattr(study_module, "close_optuna_storage", tracked_close)
    monkeypatch.setattr(study, "optimize", fail_optimize)

    with pytest.raises(OptimizationError, match="stopped unexpectedly"):
        run_optimization(
            study,
            _quadratic,
            config.optimization,
            storage_path=storage_path,
            created=created,
            resumed=False,
        )

    assert close_calls == 1


def test_repeated_runs_do_not_accumulate_checked_out_connections(
    training_config: TrainingConfig, tmp_path: Path
) -> None:
    """Repeated real SQLite runs return to zero checked-out connections."""
    checked_out_after_close: list[int] = []
    for index in range(3):
        config = _study_config(
            training_config, tmp_path / f"repeat_{index}", "repeated_close", 1
        )
        study, created, storage_path = create_or_load_study(config.optimization)
        result = run_optimization(
            study,
            _quadratic,
            config.optimization,
            storage_path=storage_path,
            created=created,
            resumed=False,
        )
        result.close()
        backend = study._storage._backend
        checked_out = backend.engine.pool.checkedout
        checked_out_after_close.append(checked_out() if callable(checked_out) else 0)

    assert checked_out_after_close == [0, 0, 0]
