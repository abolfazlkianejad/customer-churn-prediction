"""Synthetic tests for YAML-driven Optuna search spaces."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from smartpredict.config.schema import (
    SearchSpaceParameter,
    SearchSpaceType,
    SupportedModel,
    TrainingConfig,
)
from smartpredict.core.exceptions import OptimizationError
from smartpredict.optimization.search_space import (
    describe_search_space,
    merge_parameters,
    suggest_parameters,
    validate_search_space,
)


def test_configured_xgboost_space_is_valid(training_config: TrainingConfig) -> None:
    """The shipped XGBoost space contains only approved parameters."""
    space = training_config.optimization.search_space[SupportedModel.XGBOOST.value]
    validate_search_space(SupportedModel.XGBOOST, space)

    assert set(space) == {
        "n_estimators",
        "max_depth",
        "learning_rate",
        "subsample",
        "colsample_bytree",
        "min_child_weight",
        "gamma",
        "reg_alpha",
        "reg_lambda",
        "scale_pos_weight",
    }
    described = describe_search_space(space)
    assert described["learning_rate"]["log"] is True
    assert described["scale_pos_weight"] == {
        "type": "float",
        "low": 1.0,
        "high": 4.0,
        "step": 0.25,
        "log": False,
        "choices": [],
    }


def test_unknown_parameter_is_rejected(training_config: TrainingConfig) -> None:
    """Unsupported parameters never reach an Optuna trial."""
    space = dict(
        training_config.optimization.search_space[SupportedModel.XGBOOST.value]
    )
    space["objective"] = SearchSpaceParameter(
        type=SearchSpaceType.CATEGORICAL, choices=("binary:logistic",)
    )

    with pytest.raises(OptimizationError, match="Unsupported optimization parameters"):
        validate_search_space(SupportedModel.XGBOOST, space)


def test_suggest_parameters_uses_configured_distributions() -> None:
    """Suggestion types and bounds come from typed YAML definitions."""
    space = {
        "n_estimators": SearchSpaceParameter(
            type=SearchSpaceType.INTEGER, low=10, high=100, step=10
        ),
        "learning_rate": SearchSpaceParameter(
            type=SearchSpaceType.FLOAT, low=0.01, high=0.2, log=True
        ),
        "booster": SearchSpaceParameter(
            type=SearchSpaceType.CATEGORICAL, choices=("gbtree", "dart")
        ),
    }
    trial = Mock()
    trial.suggest_int.return_value = 50
    trial.suggest_float.return_value = 0.05
    trial.suggest_categorical.return_value = "gbtree"

    suggested = suggest_parameters(trial, space)

    assert suggested == {
        "booster": "gbtree",
        "learning_rate": 0.05,
        "n_estimators": 50,
    }
    trial.suggest_int.assert_called_once_with("n_estimators", 10, 100, step=10)
    trial.suggest_float.assert_called_once_with(
        "learning_rate", low=0.01, high=0.2, log=True
    )
    trial.suggest_categorical.assert_called_once_with("booster", ["gbtree", "dart"])


def test_scale_pos_weight_suggestion_respects_step_and_bounds(
    training_config: TrainingConfig,
) -> None:
    """scale_pos_weight is sampled as float [1.0, 4.0] with step 0.25."""
    full_space = training_config.optimization.search_space[
        SupportedModel.XGBOOST.value
    ]
    space = {"scale_pos_weight": full_space["scale_pos_weight"]}
    validate_search_space(SupportedModel.XGBOOST, space)

    trial = Mock()
    trial.suggest_float.return_value = 2.25

    suggested = suggest_parameters(trial, space)

    assert suggested == {"scale_pos_weight": 2.25}
    trial.suggest_float.assert_called_once_with(
        "scale_pos_weight", low=1.0, high=4.0, step=0.25
    )


def test_merge_parameters_keeps_fixed_baseline_settings() -> None:
    """Only suggested parameters override the deployed baseline settings."""
    merged = merge_parameters(
        {"objective": "binary:logistic", "max_depth": 4},
        {"max_depth": 6, "learning_rate": 0.05, "scale_pos_weight": 2.5},
    )

    assert merged == {
        "objective": "binary:logistic",
        "max_depth": 6,
        "learning_rate": 0.05,
        "scale_pos_weight": 2.5,
    }
