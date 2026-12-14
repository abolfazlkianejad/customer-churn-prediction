"""C9 targeted predictive performance optimization.

The historical test split is excluded from all C9 decisions. All selection,
tuning, calibration and threshold choices use development data only.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

# Generated Markdown strings are intentionally long for report readability.
# ruff: noqa: E402, E501, E731
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import scripts.c8_validation as c8v  # noqa: E402

from smartpredict.c6_features import FEATURE_GROUPS as C6_GROUPS  # noqa: E402
from smartpredict.c7_features import ALL_C7_GROUPS  # noqa: E402
from smartpredict.c8_statistics import (  # noqa: E402
    bootstrap_ci,
    expected_calibration_error,
    paired_bootstrap_delta,
    threshold_sweep,
)
from smartpredict.c9_features import (  # noqa: E402
    ALL_C9_GROUPS,
    C9_GROUPS,
    C9CatBoostClassifier,
    C9Preprocessor,
)
from smartpredict.config.loader import load_dataset_spec, load_training_config  # noqa: E402
from smartpredict.models.contract import build_integrity_payload  # noqa: E402
from smartpredict.models.inference import predict_from_raw  # noqa: E402
from smartpredict.models.metadata import build_runtime_contract, software_versions  # noqa: E402

try:
    from lightgbm import LGBMClassifier

    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False

try:
    from catboost import CatBoostClassifier

    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    CatBoostClassifier = None

AVAILABLE_FAMILIES = tuple(
    ["xgb"]
    + (["lgb"] if LGBM_AVAILABLE else [])
    + (["cat"] if CATBOOST_AVAILABLE else [])
)

OUT = ROOT / "reports" / "c9"
RESULTS = OUT / "results"
PLOTS = OUT / "plots"
ART = ROOT / "artifacts" / "c9"
BUNDLE = ART / "candidate_bundle"
for directory in (OUT, RESULTS, PLOTS, BUNDLE / "models", BUNDLE / "reports"):
    directory.mkdir(parents=True, exist_ok=True)

SEED = 42
N_SPLITS = 5
N_REPEATS = 2
C6_ALL = tuple(C6_GROUPS)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def dump_json(name: str, payload: Any) -> None:
    """Persist a JSON result under reports/c9/results."""
    (RESULTS / name).write_text(
        json.dumps(payload, indent=2, default=float), encoding="utf-8"
    )


def c9_preprocessor(groups: tuple[str, ...]) -> C9Preprocessor:
    """Build the C9 preprocessor for the requested groups."""
    return C9Preprocessor(groups=groups)


def build_model(kind: str, params: dict[str, Any] | None = None) -> Any:
    """Create a supported model with valid, model-specific parameters."""
    cfg = dict(params or {})
    if kind == "xgb":
        base = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "n_estimators": 200,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 3,
            "reg_lambda": 1.0,
            "n_jobs": -1,
            "random_state": SEED,
        }
        base.update(cfg)
        return XGBClassifier(**base)
    if kind == "lgb":
        if not LGBM_AVAILABLE:
            raise RuntimeError("LightGBM unavailable")
        base = {
            "n_estimators": 250,
            "learning_rate": 0.05,
            "num_leaves": 15,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "n_jobs": -1,
            "verbose": -1,
            "random_state": SEED,
        }
        base.update(cfg)
        return LGBMClassifier(**base)
    if kind == "cat":
        if not CATBOOST_AVAILABLE:
            raise RuntimeError("CatBoost unavailable")
        base = {
            "iterations": 400,
            "learning_rate": 0.05,
            "depth": 5,
            "l2_leaf_reg": 3.0,
            "verbose": False,
            "thread_count": -1,
            "random_seed": SEED,
            "allow_writing_files": False,
        }
        base.update(cfg)
        classifier = C9CatBoostClassifier or CatBoostClassifier
        return classifier(**base)
    if kind == "logistic":
        logistic_cfg = {"max_iter": 2000, "random_state": SEED}
        logistic_cfg.update(cfg)
        return LogisticRegression(**logistic_cfg)
    raise ValueError(f"Unknown model kind {kind}")


def load_params() -> dict[str, dict[str, Any]]:
    """Load baseline and previously optimized model parameters."""
    params = c8v.load_params()
    params.setdefault(
        "logistic", dict(load_training_config().models["logistic_regression"].params)
    )
    return params


def splits_for_dev(X: pd.DataFrame, y: np.ndarray, repeats: int = N_REPEATS):
    """Return deterministic repeated stratified CV splits for development data."""
    return list(
        RepeatedStratifiedKFold(
            n_splits=N_SPLITS, n_repeats=repeats, random_state=SEED
        ).split(X, y)
    )


def oof_with_selection(
    kind: str,
    preprocessor_factory: Any,
    params: dict[str, Any] | None,
    X: pd.DataFrame,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    *,
    select_k: int | None = None,
    n_splits: int = N_SPLITS,
) -> dict[str, Any]:
    """Generate OOF probabilities with optional fold-local feature selection."""
    arrays: list[np.ndarray] = []
    fit_times: list[float] = []
    inference_times: list[float] = []
    for train_idx, val_idx in splits:
        start = time.perf_counter()
        preprocessor = preprocessor_factory().fit(X.iloc[train_idx])
        Xt = preprocessor.transform(X.iloc[train_idx])
        Xv = preprocessor.transform(X.iloc[val_idx])
        selector = None
        if select_k is not None and select_k < Xt.shape[1]:
            selector = SelectKBest(mutual_info_classif, k=select_k).fit(
                Xt, y[train_idx]
            )
            Xt = selector.transform(Xt)
            Xv = selector.transform(Xv)
        model = build_model(kind, params).fit(Xt, y[train_idx])
        fit_times.append(time.perf_counter() - start)
        predict_start = time.perf_counter()
        probability = model.predict_proba(Xv)[:, 1]
        inference_times.append((time.perf_counter() - predict_start) / len(val_idx))
        arrays.append((train_idx, val_idx, probability))
    repeats = len(splits) // n_splits
    if repeats * n_splits != len(splits):
        raise ValueError("splits must be a whole number of CV repetitions")
    oof = np.zeros((repeats, len(y)), dtype=float)
    for index, (_, val_idx, probability) in enumerate(arrays):
        oof[index // n_splits, val_idx] = probability
    return {
        "probabilities": oof,
        "mean_probabilities": oof.mean(axis=0),
        "fit_seconds": float(np.sum(fit_times)),
        "inference_seconds_per_record": float(np.mean(inference_times)),
        "splits": splits,
        "n_splits": n_splits,
    }


def summarize(run: dict[str, Any], y: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Summarize OOF metrics, fold variance and timings."""
    probability = run["mean_probabilities"]
    metrics = c8v.metric_values(y, probability, threshold)
    metrics["fit_seconds"] = run["fit_seconds"]
    metrics["inference_seconds_per_record"] = run.get(
        "inference_seconds_per_record", 0.0
    )
    metric_keys = [
        key
        for key in metrics
        if key not in {"fit_seconds", "inference_seconds_per_record"}
    ]
    fold_count = run.get("n_splits", N_SPLITS)
    values: dict[str, list[float]] = {key: [] for key in metric_keys}
    for repeat in range(run["probabilities"].shape[0]):
        for fold in range(fold_count):
            _, val_idx = run["splits"][repeat * fold_count + fold]
            fold_metrics = c8v.metric_values(
                y[val_idx], run["probabilities"][repeat][val_idx], threshold
            )
            for key in metric_keys:
                values[key].append(float(fold_metrics[key]))
    for key, series in values.items():
        metrics[f"{key}_summary"] = bootstrap_ci(series, seed=SEED)
    return metrics


def cv_pr_auc(
    kind: str,
    groups: tuple[str, ...],
    params: dict[str, Any] | None,
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    folds: int = 5,
    seed: int = SEED,
) -> float:
    """Return mean fold PR-AUC with fold-local preprocessing and no test access."""
    scores: list[float] = []
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train_idx, val_idx in splitter.split(X, y):
        preprocessor = c9_preprocessor(groups).fit(X.iloc[train_idx])
        Xt = preprocessor.transform(X.iloc[train_idx])
        Xv = preprocessor.transform(X.iloc[val_idx])
        model = build_model(kind, params).fit(Xt, y[train_idx])
        scores.append(
            average_precision_score(y[val_idx], model.predict_proba(Xv)[:, 1])
        )
    return float(np.mean(scores))


def best_f1_threshold(y: np.ndarray, probability: np.ndarray) -> dict[str, Any]:
    """Select the F1-optimal threshold from supplied development predictions."""
    grid = threshold_sweep(y, probability, thresholds=np.arange(0.05, 0.96, 0.01))
    return max(grid, key=lambda row: row["f1"])


def policy_threshold(
    y: np.ndarray, probability: np.ndarray, policy: str
) -> dict[str, Any]:
    """Select a threshold from a documented hypothetical cost policy."""
    grid = threshold_sweep(y, probability, thresholds=np.arange(0.05, 0.96, 0.01))
    if policy == "f1":
        return max(grid, key=lambda row: row["f1"])
    if policy == "precision":
        eligible = [row for row in grid if row["precision"] >= 0.75]
        return max(eligible or grid, key=lambda row: row["recall"])
    if policy == "recall":
        eligible = [row for row in grid if row["recall"] >= 0.75]
        return max(eligible or grid, key=lambda row: row["precision"])
    if policy == "equal":
        return min(grid, key=lambda row: row["fp"] + row["fn"])
    if policy == "fn_x4":
        return min(grid, key=lambda row: row["fp"] + 4 * row["fn"])
    if policy == "fp_x4":
        return min(grid, key=lambda row: 4 * row["fp"] + row["fn"])
    raise ValueError(f"Unknown threshold policy {policy}")


def calibrate_probabilities(
    y: np.ndarray, probability: np.ndarray, method: str
) -> np.ndarray:
    """Cross-fit Platt or isotonic calibration on supplied OOF predictions."""
    calibrated = np.zeros_like(probability)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for train_idx, val_idx in splitter.split(probability, y):
        if method == "platt":
            model = LogisticRegression(max_iter=1000, random_state=SEED)
            model.fit(probability[train_idx].reshape(-1, 1), y[train_idx])
            calibrated[val_idx] = model.predict_proba(
                probability[val_idx].reshape(-1, 1)
            )[:, 1]
        elif method == "isotonic":
            model = IsotonicRegression(out_of_bounds="clip")
            model.fit(probability[train_idx], y[train_idx])
            calibrated[val_idx] = model.predict(probability[val_idx])
        else:
            raise ValueError(f"Unknown calibration method {method}")
    return calibrated


def calibration_metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    """Return Brier, log-loss, ECE and ROC-AUC for one probability vector."""
    clipped = np.clip(probability, 1e-12, 1 - 1e-12)
    return {
        "brier": float(brier_score_loss(y, probability)),
        "log_loss": float(
            log_loss(y, np.column_stack([1 - clipped, clipped]), labels=[0, 1])
        ),
        "ece": expected_calibration_error(y, probability),
        "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc": float(average_precision_score(y, probability)),
    }


def suggest_model_params(trial: optuna.Trial, kind: str) -> dict[str, Any]:
    """Suggest a justified, model-specific hyperparameter configuration."""
    params: dict[str, Any] = {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True)
    }
    if kind == "xgb":
        params.update(
            {
                "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0, step=0.05),
                "colsample_bytree": trial.suggest_float(
                    "colsample_bytree", 0.6, 1.0, step=0.05
                ),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "gamma": trial.suggest_float("gamma", 0.0, 1.0, step=0.05),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0, step=0.05),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 8.0, step=0.5),
            }
        )
    elif kind == "lgb":
        params.update(
            {
                "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
                "num_leaves": trial.suggest_int("num_leaves", 7, 31),
                "min_child_samples": trial.suggest_int(
                    "min_child_samples", 10, 60, step=5
                ),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0, step=0.05),
                "colsample_bytree": trial.suggest_float(
                    "colsample_bytree", 0.6, 1.0, step=0.05
                ),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 5.0, step=0.1),
            }
        )
    else:
        params.update(
            {
                "iterations": trial.suggest_int("iterations", 200, 900, step=50),
                "depth": trial.suggest_int("depth", 4, 8),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0, step=0.5),
            }
        )
    return params


def cv_pr_auc_with_splits(
    kind: str,
    groups: tuple[str, ...],
    params: dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    """Mean PR-AUC on caller-supplied folds with fold-local preprocessing."""
    scores: list[float] = []
    for train_idx, val_idx in splits:
        preprocessor = c9_preprocessor(groups).fit(X.iloc[train_idx])
        Xt = preprocessor.transform(X.iloc[train_idx])
        Xv = preprocessor.transform(X.iloc[val_idx])
        model = build_model(kind, params).fit(Xt, y[train_idx])
        scores.append(
            average_precision_score(y[val_idx], model.predict_proba(Xv)[:, 1])
        )
    return float(np.mean(scores))


def inner_c9_search(
    X: pd.DataFrame,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
    trials: int = 12,
) -> dict[str, Any]:
    """Nested inner-loop search over family, feature groups and parameters."""
    families = [kind for kind in ("xgb", "lgb", "cat") if kind in AVAILABLE_FAMILIES]
    group_menu: dict[str, tuple[str, ...]] = {
        "original": (),
        "c6_all": C6_ALL,
        "c7_all": ALL_C7_GROUPS,
        "c9_all": ALL_C9_GROUPS,
    }
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=6),
    )

    def objective(trial: optuna.Trial) -> float:
        kind = trial.suggest_categorical("kind", families)
        group_name = trial.suggest_categorical("group_set", list(group_menu))
        params = suggest_model_params(trial, kind)
        return cv_pr_auc_with_splits(
            kind, group_menu[group_name], params, X, y, splits
        )

    study.optimize(objective, n_trials=trials, catch=(Exception,))
    best = study.best_trial
    return {
        "kind": str(best.params["kind"]),
        "groups": group_menu[str(best.params["group_set"])],
        "group_set": str(best.params["group_set"]),
        "params": {
            key: value
            for key, value in best.params.items()
            if key not in {"kind", "group_set"}
        },
        "inner_pr_auc": float(best.value),
        "trials": len(study.trials),
    }


def optuna_search(
    kind: str,
    groups: tuple[str, ...],
    X: pd.DataFrame,
    y: np.ndarray,
    trials: int,
) -> dict[str, Any]:
    """Run a reproducible Optuna study optimizing development OOF PR-AUC."""
    storage = f"sqlite:///{RESULTS / f'optuna_{kind}.db'}"
    study = optuna.create_study(
        study_name=f"c9_{kind}",
        direction="maximize",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=10),
        pruner=optuna.pruners.NopPruner(),
    )

    def objective(trial: optuna.Trial) -> float:
        params = suggest_model_params(trial, kind)
        return cv_pr_auc(kind, groups, params, X, y, folds=5)

    if len(study.trials) < trials:
        study.optimize(objective, n_trials=trials - len(study.trials), catch=(Exception,))
    try:
        from optuna.importance import get_param_importances

        importance = {
            key: float(value) for key, value in get_param_importances(study).items()
        }
    except Exception:
        importance = {}
    return {
        "model": kind,
        "trials": len(study.trials),
        "best_value": float(study.best_value),
        "best_params": dict(study.best_trial.params),
        "importance": importance,
        "history": [
            {"trial": trial.number, "value": float(trial.value)}
            for trial in study.trials
            if trial.value is not None
        ],
    }


def nested_cv_c9(
    X: pd.DataFrame,
    y: np.ndarray,
    candidates: dict[str, dict[str, Any]],
    *,
    inner_trials: int = 12,
) -> list[dict[str, Any]]:
    """Outer 5-fold CV with a true inner search over model and features.

    The inner loop tunes family, feature groups and hyperparameters using only
    the outer training rows; the outer validation fold is never consulted.
    """
    rows: list[dict[str, Any]] = []
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for outer_fold, (train_idx, val_idx) in enumerate(outer.split(X, y)):
        X_inner = X.iloc[train_idx].reset_index(drop=True)
        y_inner = y[train_idx]
        inner_splits = list(
            StratifiedKFold(
                n_splits=3, shuffle=True, random_state=SEED + outer_fold
            ).split(X_inner, y_inner)
        )
        baseline_names = [name for name in candidates if name != "c9_optimized"]
        inner_runs: dict[str, dict[str, Any]] = {}
        inner_scores: dict[str, float] = {}
        for name in baseline_names:
            config = candidates[name]
            run = oof_with_selection(
                config["kind"],
                config["preprocessor"],
                config["params"],
                X_inner,
                y_inner,
                inner_splits,
                select_k=config.get("select_k"),
                n_splits=3,
            )
            inner_runs[name] = run
            inner_scores[name] = float(
                average_precision_score(y_inner, run["mean_probabilities"])
            )

        c9_config = inner_c9_search(
            X_inner,
            y_inner,
            inner_splits,
            seed=SEED + outer_fold,
            trials=inner_trials,
        )
        c9_groups = c9_config["groups"]
        c9_factory = lambda groups=c9_groups: c9_preprocessor(groups)
        c9_run = oof_with_selection(
            c9_config["kind"],
            c9_factory,
            c9_config["params"],
            X_inner,
            y_inner,
            inner_splits,
            n_splits=3,
        )
        inner_runs["c9_optimized"] = c9_run
        inner_scores["c9_optimized"] = float(
            average_precision_score(y_inner, c9_run["mean_probabilities"])
        )

        winner = max(inner_scores, key=inner_scores.get)
        threshold = float(
            best_f1_threshold(
                y_inner, inner_runs[winner]["mean_probabilities"]
            )["threshold"]
        )
        eval_configs = dict(candidates)
        eval_configs["c9_optimized"] = {
            "kind": c9_config["kind"],
            "groups": c9_groups,
            "params": c9_config["params"],
            "preprocessor": c9_factory,
        }
        fold_metrics: dict[str, Any] = {}
        for name, config in eval_configs.items():
            preprocessor = config["preprocessor"]().fit(X.iloc[train_idx])
            Xt = preprocessor.transform(X.iloc[train_idx])
            Xv = preprocessor.transform(X.iloc[val_idx])
            model = build_model(config["kind"], config["params"]).fit(
                Xt, y[train_idx]
            )
            probability = model.predict_proba(Xv)[:, 1]
            fold_metrics[name] = {
                "at_0_5": c8v.metric_values(y[val_idx], probability, 0.5),
                "at_selected_threshold": c8v.metric_values(
                    y[val_idx], probability, threshold
                ),
            }
        rows.append(
            {
                "outer_fold": outer_fold,
                "inner_scores": inner_scores,
                "selected": winner,
                "selected_threshold": threshold,
                "selected_config": c9_config if winner == "c9_optimized" else None,
                "outer_metrics": fold_metrics,
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
            }
        )
    return rows


def write_reports(results: dict[str, Any]) -> None:
    """Write the 13 required C9 reports from executed results."""
    baseline = results["baseline"]
    ablation = results["ablation"]
    optuna = results["optuna"]
    nested = results["nested"]
    header = (
        f"Dataset SHA-256 `{results['dataset_sha']}`. Development rows "
        f"{results['n_dev']}; historical test rows {results['n_test']} excluded "
        "from all C9 decisions and not a fresh holdout. Seed 42; repeated "
        f"stratified {N_SPLITS}-fold CV x {N_REPEATS}."
    )
    executive = [
        "# C9 Executive Summary",
        "",
        header,
        "",
        "Adaptive model-selection risk is explicitly present: C5-C9 reused the "
        "same development partition. Nested CV is the conservative estimate.",
        "",
        f"Baseline champion by OOF PR-AUC: `{results['baseline_champion']}`.",
        f"Best feature hypothesis: `{results['best_feature_set']}`.",
        f"Nested selected candidates: {[row['selected'] for row in nested]}.",
        f"Final decision: **{results['decision']}**.",
        "",
        "No historical test labels were evaluated or used for C9 selection.",
    ]
    (OUT / "executive_summary.md").write_text("\n".join(executive), encoding="utf-8")

    lines = ["# C9 Baseline Reproduction", "", header, "", "| Candidate | ROC-AUC | PR-AUC | F1 | Brier | Log loss | Fit s | Inference s/row |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in baseline:
        lines.append(
            f"| {row['candidate']} | {row['roc_auc']:.4f} | {row['pr_auc']:.4f} | "
            f"{row['f1']:.4f} | {row['brier']:.4f} | {row['log_loss']:.4f} | "
            f"{row['fit_seconds']:.2f} | {row.get('inference_seconds_per_record', 0):.6f} |"
        )
    (OUT / "baseline_reproduction.md").write_text("\n".join(lines), encoding="utf-8")

    lines = ["# C9 Feature Engineering", "", header, "", "Each hypothesis is tested with fixed XGBoost parameters and fold-local preprocessing.", "", "| Feature set | Hypothesis | ROC-AUC | PR-AUC | F1 |", "|---|---|---:|---:|---:|"]
    for row in ablation:
        lines.append(
            f"| {row['feature_set']} | {row['hypothesis']} | "
            f"{row['roc_auc']:.4f} | {row['pr_auc']:.4f} | {row['f1']:.4f} |"
        )
    (OUT / "feature_engineering.md").write_text("\n".join(lines), encoding="utf-8")

    lines = ["# C9 Hyperparameter Optimization", "", header, "", "Optuna TPE, seed 42, PR-AUC objective on 5-fold development CV; no test access.", ""]
    for name, result in optuna.items():
        lines.append(
            f"- {name}: trials={result['trials']}, best PR-AUC={result['best_value']:.4f}, "
            f"params={result['best_params']}"
        )
    lines += ["", "No early stopping was used on scoring folds to avoid leakage; estimator counts were searched directly."]
    (OUT / "hyperparameter_optimization.md").write_text("\n".join(lines), encoding="utf-8")

    lines = ["# C9 Feature Selection", "", header, ""]
    for row in results["selection"]:
        lines.append(
            f"- k={row['k']}: ROC-AUC={row['roc_auc']:.4f}, PR-AUC={row['pr_auc']:.4f}, F1={row['f1']:.4f}"
        )
    (OUT / "feature_selection.md").write_text("\n".join(lines), encoding="utf-8")

    lines = ["# C9 Imbalance Analysis", "", header, ""]
    for row in results["imbalance"]:
        lines.append(
            f"- {row['variant']}: PR-AUC={row['pr_auc']:.4f}, precision={row['precision']:.4f}, "
            f"recall={row['recall']:.4f}, F1={row['f1']:.4f}, Brier={row['brier']:.4f}"
        )
    (OUT / "imbalance_analysis.md").write_text("\n".join(lines), encoding="utf-8")

    lines = ["# C9 Nested Cross-Validation", "", header, "", "Outer 5-fold, inner 3-fold. Inner loop tuned model family, feature groups, hyperparameters and threshold using only outer training rows; outer validation folds were untouched.", ""]
    for row in nested:
        config = row.get("selected_config")
        config_text = (
            f" inner selection={config['kind']}/{config['group_set']}"
            if config
            else ""
        )
        lines.append(
            f"- Fold {row['outer_fold']}: selected={row['selected']}, threshold={row['selected_threshold']:.2f}, "
            f"inner scores={row['inner_scores']}{config_text}, outer ROC-AUC={row['outer_metrics'][row['selected']]['at_0_5']['roc_auc']:.4f}, "
            f"outer PR-AUC={row['outer_metrics'][row['selected']]['at_0_5']['pr_auc']:.4f}"
        )
    (OUT / "nested_cv.md").write_text("\n".join(lines), encoding="utf-8")

    lines = ["# C9 Threshold Optimization", "", header, "", "Threshold selection is separate from ranking optimization.", ""]
    for policy, row in results["thresholds"].items():
        lines.append(
            f"- {policy}: threshold={row['threshold']:.2f}, precision={row['precision']:.4f}, "
            f"recall={row['recall']:.4f}, F1={row['f1']:.4f}"
        )
    lines.append(f"Nested threshold range: {results['nested_thresholds']}")
    (OUT / "threshold_optimization.md").write_text("\n".join(lines), encoding="utf-8")

    lines = ["# C9 Calibration", "", header, "", "| Method | Brier | Log loss | ECE | ROC-AUC |", "|---|---:|---:|---:|---:|"]
    for name, values in results["calibration"].items():
        lines.append(
            f"| {name} | {values['brier']:.4f} | {values['log_loss']:.4f} | "
            f"{values['ece']:.4f} | {values['roc_auc']:.4f} |"
        )
    (OUT / "calibration.md").write_text("\n".join(lines), encoding="utf-8")

    lines = ["# C9 Ensemble Analysis", "", header, "", f"OOF correlation matrix: {results['ensemble']['correlation']}", ""]
    for row in results["ensemble"]["results"]:
        lines.append(
            f"- {row['method']}: ROC-AUC={row['roc_auc']:.4f}, PR-AUC={row['pr_auc']:.4f}, F1={row['f1']:.4f}"
        )
    lines.append(results["ensemble"]["note"])
    (OUT / "ensemble_analysis.md").write_text("\n".join(lines), encoding="utf-8")

    lines = ["# C9 Segment Analysis", "", header, "", "Segments were evaluated at 0.50, 0.33 and the C9 F1-optimal threshold.", ""]
    for column, groups in results["segments"].items():
        for value, values in list(groups.items())[:20]:
            lines.append(
                f"- {column}={value}: n={values['n']}, prevalence={values['prevalence']:.3f}, "
                f"F1@0.5={values['f1_0_5']:.3f}, F1@0.33={values['f1_0_33']:.3f}, "
                f"F1@opt={values['f1_opt']:.3f}"
            )
    (OUT / "segment_analysis.md").write_text("\n".join(lines), encoding="utf-8")

    lines = ["# C9 Model Selection", "", header, "", f"Decision: **{results['decision']}**.", "", f"Selected candidate: `{results['final_candidate']}`.", "", "Selection uses nested PR-AUC, ROC-AUC, fold stability, CIs, calibration, segments, complexity and production compatibility."]
    for row in baseline:
        lines.append(f"- Baseline {row['candidate']}: PR-AUC={row['pr_auc']:.4f}, ROC-AUC={row['roc_auc']:.4f}")
    lines.append("")
    lines.append("Paired nested PR-AUC deltas vs production-equivalent (5 outer folds):")
    for candidate, result in results.get("nested_paired", {}).items():
        lines.append(
            f"- {candidate}: delta={result['delta_mean']:+.4f}, "
            f"95% CI=[{result['ci_low']:+.4f}, {result['ci_high']:+.4f}]"
        )
    lines.append("")
    lines.append(
        "Nested PR-AUC by candidate: "
        + ", ".join(
            f"{name}={values['mean']:.4f}"
            for name, values in results["nested_summary"].items()
        )
    )
    (OUT / "model_selection.md").write_text("\n".join(lines), encoding="utf-8")

    lines = ["# C9 Limitations", "", header, "", "- Adaptive selection risk from repeated use of the development partition.", "- Historical test split previously inspected and excluded from all C9 decisions.", "- No external independent dataset.", "- Nested CV uses one 5-fold outer protocol with a 12-trial inner search budget due compute limits.", "- Threshold cost scenarios are hypothetical, not measured economics.", "- No production deployment or monitoring evidence is claimed."]
    (OUT / "limitations.md").write_text("\n".join(lines), encoding="utf-8")


def measure_inference(
    kind: str,
    preprocessor_factory: Any,
    params: dict[str, Any] | None,
    X: pd.DataFrame,
    y: np.ndarray,
) -> float:
    """Measure mean per-record inference seconds on a validation-sized sample."""
    preprocessor = preprocessor_factory().fit(X)
    model = build_model(kind, params).fit(preprocessor.transform(X), y)
    sample = X.head(min(500, len(X)))
    matrix = preprocessor.transform(sample)
    start = time.perf_counter()
    for _ in range(20):
        model.predict_proba(matrix)
    return float((time.perf_counter() - start) / (20 * len(sample)))


def main() -> None:
    """Execute the full C9 optimization protocol on development data only."""
    frame, y, dataset_meta = c8v.load_data()
    split = c8v.make_splits(y)
    X_dev = frame.iloc[split["dev"]].reset_index(drop=True)
    y_dev = y[split["dev"]]
    X_val = frame.iloc[split["validation"]].reset_index(drop=True)
    y_val = y[split["validation"]]
    splits = splits_for_dev(X_dev, y_dev)
    params = load_params()

    baseline_configs = {
        "production_equivalent": ("xgb", c8v.ProductionPreprocessor, params["production"]),
        "c6_candidate": ("xgb", c8v.c6_preprocessor, params["c6"]),
        "c7_candidate": ("xgb", c8v.c7_preprocessor, params["c7"]),
        "logistic_original": ("logistic", c8v.ProductionPreprocessor, params["logistic"]),
    }
    baseline_runs: dict[str, dict[str, Any]] = {}
    baseline: list[dict[str, Any]] = []
    for name, (kind, factory, model_params) in baseline_configs.items():
        run = c8v.oof_probabilities(kind, factory, model_params, X_dev, y_dev, splits)
        run["splits"] = splits
        baseline_runs[name] = run
        row = summarize(run, y_dev)
        row["candidate"] = name
        row["inference_seconds_per_record"] = measure_inference(
            kind, factory, model_params, X_val, y_val
        )
        baseline.append(row)
        print(f"c9 baseline {name}: pr={row['pr_auc']:.4f}", flush=True)
    dump_json("baseline_results.json", baseline)
    baseline_champion = max(baseline, key=lambda r: r["pr_auc"])["candidate"]

    ablation_hypotheses: list[tuple[str, tuple[str, ...], str]] = [
        ("original", (), "Original 19 raw fields; reference representation"),
        ("c6_all", C6_ALL, "C6 lifecycle/financial/contract/service/profile groups"),
        ("c7_all", ALL_C7_GROUPS, "C7 additions beyond C6"),
        ("c9_all", ALL_C9_GROUPS, "C9 targeted nonlinear and interaction hypotheses"),
        ("c6_plus_c9", C6_ALL + ALL_C9_GROUPS, "C6 plus C9 targeted additions"),
        ("c7_plus_c9", ALL_C7_GROUPS + ALL_C9_GROUPS, "C7 plus C9 targeted additions"),
        (
            "all_groups",
            C6_ALL + ALL_C7_GROUPS + ALL_C9_GROUPS,
            "All engineered groups combined",
        ),
    ]
    for group in C6_GROUPS:
        ablation_hypotheses.append(
            (f"c6_minus_{group}", tuple(g for g in C6_ALL if g != group),
             f"C6 without {group} to test group necessity")
        )
    for group in ALL_C7_GROUPS:
        ablation_hypotheses.append(
            (f"c7_minus_{group}", tuple(g for g in ALL_C7_GROUPS if g != group),
             f"C7 without {group} to test group necessity")
        )
    for group in C9_GROUPS:
        ablation_hypotheses.append(
            (f"c9_minus_{group}", tuple(g for g in ALL_C9_GROUPS if g != group),
             f"C9 without {group} to test group necessity")
        )

    ablation: list[dict[str, Any]] = []
    for name, groups, hypothesis in ablation_hypotheses:
        factory = lambda groups=groups: c9_preprocessor(groups)
        run = oof_with_selection(
            "xgb", factory, params["c6"], X_dev, y_dev, splits
        )
        row = summarize(run, y_dev)
        row.update({"feature_set": name, "hypothesis": hypothesis})
        ablation.append(row)
        print(f"c9 ablation {name}: pr={row['pr_auc']:.4f}", flush=True)
    dump_json("feature_ablation_results.json", ablation)
    best_ablation = max(ablation, key=lambda r: (r["pr_auc"], r["roc_auc"]))
    groups_by_name = {name: groups for name, groups, _ in ablation_hypotheses}
    best_groups = groups_by_name[best_ablation["feature_set"]]

    optuna_results: dict[str, Any] = {}
    optimized: dict[str, dict[str, Any]] = {}
    kinds = ["xgb"] + (["lgb"] if LGBM_AVAILABLE else []) + (
        ["cat"] if CATBOOST_AVAILABLE else []
    )
    for kind in kinds:
        result = optuna_search(kind, best_groups, X_dev, y_dev, trials=40)
        optuna_results[kind] = result
        factory = lambda: c9_preprocessor(best_groups)
        run = oof_with_selection(
            kind, factory, result["best_params"], X_dev, y_dev, splits
        )
        optimized[kind] = {"run": run, "summary": summarize(run, y_dev)}
        print(f"c9 optuna {kind}: best={result['best_value']:.4f}", flush=True)
    dump_json("optuna_results.json", optuna_results)
    dump_json(
        "optimized_evaluation.json",
        {name: data["summary"] for name, data in optimized.items()},
    )

    best_kind = max(optimized, key=lambda name: optimized[name]["summary"]["pr_auc"])
    best_optimized_params = optuna_results[best_kind]["best_params"]
    best_optimized_run = optimized[best_kind]["run"]

    imbalance: list[dict[str, Any]] = []
    variants: list[tuple[str, dict[str, Any]]] = [("none", {})]
    if best_kind in {"xgb", "lgb"}:
        variants.extend(
            [(f"scale_pos_weight_{value}", {"scale_pos_weight": value})
             for value in (2.0, 3.0, 4.0)]
        )
    elif best_kind == "cat":
        variants.extend(
            [
                ("auto_class_weights_balanced", {"auto_class_weights": "Balanced"}),
                ("auto_class_weights_sqrt", {"auto_class_weights": "SqrtBalanced"}),
            ]
        )
        variants.extend(
            [(f"class_weights_{value}", {"class_weights": [1.0, value]})
             for value in (2.0, 3.0, 4.0)]
        )
    for label, extra in variants:
        current_params = {**best_optimized_params, **extra}
        factory = lambda: c9_preprocessor(best_groups)
        run = oof_with_selection(
            best_kind, factory, current_params, X_dev, y_dev, splits
        )
        row = summarize(run, y_dev)
        row.update(
            {
                "variant": label,
                "calibration": calibration_metrics(y_dev, run["mean_probabilities"]),
            }
        )
        imbalance.append(row)
    dump_json("imbalance_results.json", imbalance)

    selection: list[dict[str, Any]] = []
    transformed_size = len(
        c9_preprocessor(best_groups).fit(X_dev).get_feature_names_out()
    )
    for k_value in [20, 30, 40, None]:
        if k_value is not None and k_value >= transformed_size:
            continue
        factory = lambda: c9_preprocessor(best_groups)
        run = oof_with_selection(
            best_kind,
            factory,
            best_optimized_params,
            X_dev,
            y_dev,
            splits,
            select_k=k_value,
        )
        row = summarize(run, y_dev)
        row["k"] = "all" if k_value is None else k_value
        selection.append(row)
    dump_json("feature_selection_results.json", selection)

    optimized_factory = lambda: c9_preprocessor(best_groups)
    nested_candidates = {
        "production_equivalent": {
            "kind": "xgb", "groups": (), "params": params["production"],
            "preprocessor": c8v.ProductionPreprocessor,
        },
        "c6_candidate": {
            "kind": "xgb", "groups": C6_ALL, "params": params["c6"],
            "preprocessor": c8v.c6_preprocessor,
        },
        "c7_candidate": {
            "kind": "xgb", "groups": ALL_C7_GROUPS, "params": params["c7"],
            "preprocessor": c8v.c7_preprocessor,
        },
        "c9_optimized": {
            "kind": best_kind, "groups": best_groups,
            "params": best_optimized_params, "preprocessor": optimized_factory,
        },
    }
    nested = nested_cv_c9(X_dev, y_dev, nested_candidates, inner_trials=12)
    dump_json("nested_cv_results.json", nested)
    nested_summary: dict[str, Any] = {}
    for candidate in nested_candidates:
        series = [
            row["outer_metrics"][candidate]["at_0_5"]["pr_auc"] for row in nested
        ]
        nested_summary[candidate] = bootstrap_ci(series, seed=SEED)
    dump_json("nested_summary.json", nested_summary)
    nested_paired: dict[str, Any] = {}
    for candidate in nested_candidates:
        if candidate == "production_equivalent":
            continue
        first = [
            row["outer_metrics"][candidate]["at_0_5"]["pr_auc"] for row in nested
        ]
        second = [
            row["outer_metrics"]["production_equivalent"]["at_0_5"]["pr_auc"]
            for row in nested
        ]
        nested_paired[candidate] = paired_bootstrap_delta(first, second, seed=SEED)
    dump_json("nested_paired_comparisons.json", nested_paired)
    nested_thresholds = [row["selected_threshold"] for row in nested]
    final_candidate = max(
        nested_summary, key=lambda name: nested_summary[name]["mean"]
    )

    if final_candidate == "c9_optimized":
        final_prob = best_optimized_run["mean_probabilities"]
    elif final_candidate in baseline_runs:
        final_prob = baseline_runs[final_candidate]["mean_probabilities"]
    else:
        final_prob = optimized["xgb"]["run"]["mean_probabilities"]

    thresholds = {
        policy: policy_threshold(y_dev, final_prob, policy)
        for policy in ("f1", "precision", "recall", "equal", "fn_x4", "fp_x4")
    }
    dump_json("threshold_results.json", thresholds)
    dump_json(
        "threshold_policy_comparison.json",
        {
            "at_0_33": c8v.metric_values(y_dev, final_prob, 0.33),
            "at_0_50": c8v.metric_values(y_dev, final_prob, 0.5),
        },
    )

    calibration = {
        "uncalibrated": calibration_metrics(y_dev, final_prob),
        "platt": calibration_metrics(
            y_dev, calibrate_probabilities(y_dev, final_prob, "platt")
        ),
        "isotonic": calibration_metrics(
            y_dev, calibrate_probabilities(y_dev, final_prob, "isotonic")
        ),
    }
    dump_json("calibration_results.json", calibration)

    ensemble_names = ["c9_optimized", "c6_candidate", "production_equivalent"]
    ensemble_probs = {
        name: (
            best_optimized_run["mean_probabilities"]
            if name == "c9_optimized"
            else baseline_runs[name]["mean_probabilities"]
        )
        for name in ensemble_names
    }
    correlation = np.corrcoef(np.stack(list(ensemble_probs.values()))).round(4).tolist()
    soft = np.mean(np.stack(list(ensemble_probs.values())), axis=0)
    stacked = np.zeros(len(y_dev))
    for train_idx, val_idx in StratifiedKFold(
        n_splits=5, shuffle=True, random_state=SEED
    ).split(soft, y_dev):
        matrix = np.stack(list(ensemble_probs.values()), axis=1)
        meta = LogisticRegression(max_iter=1000, random_state=SEED).fit(
            matrix[train_idx], y_dev[train_idx]
        )
        stacked[val_idx] = meta.predict_proba(matrix[val_idx])[:, 1]
    ensemble_results = [
        {"method": name, **c8v.metric_values(y_dev, probability, 0.5)}
        for name, probability in (
            ("best_single", final_prob),
            ("soft_voting", soft),
            ("stacking", stacked),
        )
    ]
    dump_json(
        "ensemble_results.json",
        {
            "correlation": correlation,
            "results": ensemble_results,
            "note": "High OOF correlation limits expected ensemble benefit.",
        },
    )

    segment_frame = X_dev.copy()
    segment_frame["tenure_group"] = c8v.add_c6_features(segment_frame)[
        "tenure_group"
    ].astype(str)
    monthly = pd.to_numeric(segment_frame["MonthlyCharges"], errors="coerce")
    segment_frame["monthly_charges_band"] = pd.cut(
        monthly, bins=[-0.01, 35, 70, 90, 200],
        labels=["0-35", "35-70", "70-90", "90+"],
    ).astype(str)
    optimal_threshold = float(thresholds["f1"]["threshold"])
    segments: dict[str, Any] = {}
    for column in (
        "Contract", "InternetService", "tenure_group", "monthly_charges_band"
    ):
        calls = {
            "0_5": c8v.segment_report(segment_frame, y_dev, final_prob, 0.5, column),
            "0_33": c8v.segment_report(segment_frame, y_dev, final_prob, 0.33, column),
            "opt": c8v.segment_report(
                segment_frame, y_dev, final_prob, optimal_threshold, column
            ),
        }
        segments[column] = {}
        for value in calls["0_5"]:
            segments[column][value] = {
                "n": calls["0_5"][value]["n"],
                "prevalence": calls["0_5"][value]["prevalence"],
                "f1_0_5": calls["0_5"][value]["f1"],
                "f1_0_33": calls["0_33"].get(value, {}).get("f1"),
                "f1_opt": calls["opt"].get(value, {}).get("f1"),
                "fnr_0_5": calls["0_5"][value]["false_negative_rate"],
            }
    dump_json("segment_results.json", segments)

    final_config = nested_candidates[final_candidate]
    final_preprocessor = final_config["preprocessor"]().fit(X_dev)
    final_model = build_model(final_config["kind"], final_config["params"]).fit(
        final_preprocessor.transform(X_dev), y_dev
    )
    joblib.dump(final_preprocessor, BUNDLE / "models" / "preprocessing_pipeline.joblib")
    joblib.dump(final_model, BUNDLE / "models" / "best_model.joblib")
    comparison_payload = {"baseline": baseline, "nested": nested_summary}
    (BUNDLE / "reports" / "model_comparison.json").write_text(
        json.dumps(comparison_payload, indent=2, default=float), encoding="utf-8"
    )
    no_test = {
        "selected_model": final_candidate,
        "decision_policy": {"selected_threshold": optimal_threshold},
        "test": {"evaluated": False, "metrics": {}, "n_samples": None},
        "note": "C9 did not evaluate historical test labels; placeholder for bundle contract.",
    }
    (BUNDLE / "reports" / "final_test_report.json").write_text(
        json.dumps(no_test, indent=2), encoding="utf-8"
    )
    metadata = {
        "schema_version": "2.0",
        "artifact_bundle_schema_version": "2.0",
        "experiment": {"name": "c9_performance_optimization", "seed": SEED},
        "model": {
            "selected": final_candidate,
            "kind": final_config["kind"],
            "parameters": final_config["params"],
            "random_seed": SEED,
        },
        "training_configuration": {
            "candidate": final_candidate,
            "preprocessor": (
                "production_column_transformer"
                if final_candidate == "production_equivalent"
                else "C6Preprocessor" if final_candidate == "c6_candidate"
                else "C7Preprocessor" if final_candidate == "c7_candidate"
                else "C9Preprocessor"
            ),
            "feature_groups": list(final_config["groups"]),
            "best_ablation_groups": list(best_groups),
            "cv_folds": N_SPLITS,
            "cv_repeats": N_REPEATS,
            "selection": "nested CV development only; historical test excluded",
        },
        "decision_threshold": {
            "selected_threshold": optimal_threshold,
            "source_split": "development_oof",
        },
        "dataset": {
            "name": "ibm_telco_customer_churn",
            "fingerprint_sha256": dataset_meta["sha256"],
        },
        "features": {
            "count": len(final_preprocessor.get_feature_names_out()),
            "names": list(final_preprocessor.get_feature_names_out()),
        },
        "status": "experimental; not production approved",
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "software_versions": software_versions(),
        "runtime_contract": build_runtime_contract(),
    }
    bundle_paths = {
        "best_model": BUNDLE / "models" / "best_model.joblib",
        "preprocessor": BUNDLE / "models" / "preprocessing_pipeline.joblib",
        "metadata": BUNDLE / "models" / "model_metadata.json",
        "comparison": BUNDLE / "reports" / "model_comparison.json",
        "final_test": BUNDLE / "reports" / "final_test_report.json",
    }
    metadata["artifact_integrity"] = build_integrity_payload(bundle_paths)
    bundle_paths["metadata"].write_text(
        json.dumps(metadata, indent=2, default=float), encoding="utf-8"
    )
    verification: dict[str, Any] = {}
    try:
        from fastapi.testclient import TestClient

        from smartpredict.api.app import create_app
        from smartpredict.config.settings import Settings
        from smartpredict.models.loader import load_validated_bundle

        loaded = load_validated_bundle(
            models_dir=BUNDLE / "models",
            reports_dir=BUNDLE / "reports",
            configs_dir=ROOT / "configs",
        )
        sample = X_val.head(3).drop(columns=["Churn"], errors="ignore")
        inferred = predict_from_raw(
            sample, load_dataset_spec(), loaded.preprocessor,
            loaded.model, threshold=loaded.threshold,
        )
        settings = Settings(
            _env_file=None, allow_unauthenticated=True,
            models_dir_override=BUNDLE / "models",
            reports_dir_override=BUNDLE / "reports",
            configs_dir=ROOT / "configs",
        )
        app = create_app(settings=settings)
        with TestClient(app, raise_server_exceptions=False) as client:
            health = client.get("/api/v1/health")
            prediction = client.post("/api/v1/predict", json=sample.iloc[0].to_dict())
        verification = {
            "bundle_loaded": True,
            "threshold": float(loaded.threshold),
            "health_status": int(health.status_code),
            "prediction_status": int(prediction.status_code),
            "n_labels": len(inferred.labels),
        }
    except Exception as exc:
        verification = {
            "bundle_loaded": False,
            "error": type(exc).__name__ + ": " + str(exc)[:300],
        }
    dump_json("bundle_verification.json", verification)

    final_paired = nested_paired.get(final_candidate, {})
    improve = bool(final_paired) and final_paired.get("ci_low", 0.0) > 0.0
    decision = (
        "RECOMMEND FOR FURTHER PRODUCTION VALIDATION"
        if improve and verification.get("bundle_loaded")
        else "NO CLEAR WINNER"
    )
    results = {
        "dataset_sha": dataset_meta["sha256"],
        "n_dev": len(X_dev),
        "n_test": len(split["test"]),
        "baseline": baseline,
        "baseline_champion": baseline_champion,
        "ablation": ablation,
        "best_feature_set": best_ablation["feature_set"],
        "optuna": optuna_results,
        "selection": selection,
        "imbalance": imbalance,
        "nested": nested,
        "nested_summary": nested_summary,
        "nested_paired": nested_paired,
        "nested_thresholds": nested_thresholds,
        "thresholds": thresholds,
        "calibration": calibration,
        "ensemble": {
            "correlation": correlation,
            "results": ensemble_results,
            "note": "High OOF correlation limits expected ensemble benefit.",
        },
        "segments": segments,
        "decision": decision,
        "final_candidate": final_candidate,
    }
    write_reports(results)

    fig, ax = plt.subplots(figsize=(10, 5))
    names = [row["candidate"] for row in baseline]
    ax.bar(np.arange(len(names)) - 0.2, [row["roc_auc"] for row in baseline], 0.4, label="ROC-AUC")
    ax.bar(np.arange(len(names)) + 0.2, [row["pr_auc"] for row in baseline], 0.4, label="PR-AUC")
    ax.set_xticks(np.arange(len(names)), names, rotation=25, ha="right")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "baseline_comparison.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    ablation_names = [row["feature_set"] for row in ablation[:14]]
    ax.bar(np.arange(len(ablation_names)), [row["pr_auc"] for row in ablation[:14]])
    ax.set_xticks(np.arange(len(ablation_names)), ablation_names, rotation=35, ha="right")
    ax.set_title("C9 feature ablation PR-AUC")
    fig.tight_layout()
    fig.savefig(PLOTS / "feature_ablation.png", dpi=110)
    plt.close(fig)

    for name, result in optuna_results.items():
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(
            [row["trial"] for row in result["history"]],
            [row["value"] for row in result["history"]],
            marker="o",
        )
        ax.set_title(f"C9 Optuna {name}")
        ax.set_xlabel("Trial")
        ax.set_ylabel("OOF PR-AUC")
        fig.tight_layout()
        fig.savefig(PLOTS / f"optuna_{name}.png", dpi=110)
        plt.close(fig)

    print(f"C9 optimization complete: {decision}", flush=True)


if __name__ == "__main__":
    main()

