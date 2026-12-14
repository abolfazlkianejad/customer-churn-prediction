"""C7 advanced benchmarking and reliability experiments.

All model selection uses development data only. The historical test split is
used once at the end for confirmation and is never treated as a fresh holdout.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from scipy import stats
from scipy.special import expit
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import optuna  # noqa: E402
from optuna.importance import get_param_importances  # noqa: E402

from smartpredict.c7_features import (  # noqa: E402
    ALL_C7_GROUPS,
    C7Preprocessor,
    add_c7_features,
    feature_columns_c7,
)
from smartpredict.config.loader import load_dataset_spec  # noqa: E402
from smartpredict.models.contract import build_integrity_payload  # noqa: E402
from smartpredict.models.inference import predict_from_raw  # noqa: E402
from smartpredict.models.metadata import (  # noqa: E402
    build_runtime_contract,
    software_versions,
)

OUT = ROOT / "reports" / "c7"
ART = ROOT / "artifacts" / "c7"
PLOTS = OUT / "plots"
OPTUNA_DIR = OUT / "optuna"
BUNDLE = ART / "candidate_bundle"
for directory in (
    OUT,
    PLOTS,
    OPTUNA_DIR,
    BUNDLE / "models",
    BUNDLE / "reports",
):
    directory.mkdir(parents=True, exist_ok=True)

SEED = 42
N_SPLITS = 5
N_REPEATS = 2
TRIALS = 20

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def dump_json(name: str, payload: Any) -> Path:
    """C7 helper function."""
    path = OUT / name
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    return path


def metric_values(
    y: np.ndarray, prob: np.ndarray, threshold: float = 0.5
) -> dict[str, Any]:
    """C7 helper function."""
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    clipped = np.clip(prob, 1e-12, 1 - 1e-12)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "roc_auc": float(roc_auc_score(y, prob)),
        "pr_auc": float(average_precision_score(y, prob)),
        "brier": float(brier_score_loss(y, prob)),
        "log_loss": float(
            log_loss(y, np.column_stack([1 - clipped, clipped]), labels=[0, 1])
        ),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def ci(values: list[float] | np.ndarray) -> dict[str, float]:
    """C7 helper function."""
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    half = (
        float(stats.t.ppf(0.975, len(arr) - 1) * sd / np.sqrt(len(arr)))
        if len(arr) > 1
        else 0.0
    )
    return {"mean": mean, "std": sd, "ci_low": mean - half, "ci_high": mean + half}


def load_data() -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """C7 helper function."""
    path = ROOT / "data" / "raw" / "telco_customer_churn.csv"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column in ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"):
        frame[column] = pd.to_numeric(frame[column].str.strip(), errors="coerce")
    y = (frame["Churn"].str.strip() == "Yes").astype(int).to_numpy()
    return (
        frame,
        y,
        {"sha256": digest, "rows": int(len(frame)), "columns": int(frame.shape[1])},
    )


def make_splits(y: np.ndarray) -> dict[str, np.ndarray]:
    """C7 helper function."""
    idx = np.arange(len(y))
    train, holdout = train_test_split(
        idx, test_size=0.30, random_state=SEED, stratify=y, shuffle=True
    )
    validation, test = train_test_split(
        holdout,
        test_size=0.15 / 0.30,
        random_state=SEED,
        stratify=y[holdout],
        shuffle=True,
    )
    saved = json.loads(
        (ROOT / "artifacts" / "reports" / "split_metadata.json").read_text()
    )
    expected = {
        k: set(map(int, saved["indices"][k])) for k in ("train", "validation", "test")
    }
    assert expected["train"] == set(train)
    assert expected["validation"] == set(validation)
    assert expected["test"] == set(test)
    return {
        "train": train,
        "validation": validation,
        "test": test,
        "dev": np.concatenate([train, validation]),
    }


def build_model(name: str, params: dict[str, Any] | None = None) -> Any:
    """C7 helper function."""
    cfg = dict(params or {})
    common = {"random_state": SEED}
    if name == "logistic":
        return LogisticRegression(max_iter=2000, **{**common, **cfg})
    if name == "ridge":
        return RidgeClassifier(alpha=1.0, **cfg)
    if name == "linear_svm":
        return LinearSVC(C=1.0, max_iter=5000, **{**common, **cfg})
    if name == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=5, **{**common, **cfg}
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, n_jobs=-1, **{**common, **cfg}
        )
    if name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=2, n_jobs=-1, **{**common, **cfg}
        )
    if name == "hist_gb":
        return HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.06,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            **{**common, **cfg},
        )
    if name == "xgboost":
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
            **common,
        }
        base.update(cfg)
        return XGBClassifier(**base)
    if name == "lightgbm":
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
            **common,
        }
        base.update(cfg)
        return LGBMClassifier(**base)
    if name == "catboost":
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
        return CatBoostClassifier(**base)
    if name == "svc_rbf":
        return SVC(probability=True, C=1.0, gamma="scale", **common, **cfg)
    raise ValueError(f"Unknown model {name}")


def probabilities(model: Any, features: Any) -> np.ndarray:
    """C7 helper function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    return expit(model.decision_function(features))


def resample_frame(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: tuple[str, ...],
    strategy: str,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """C7 helper function."""
    if (
        strategy == "none"
        or strategy == "class_weight"
        or strategy == "scale_pos_weight"
    ):
        return X, y
    prepared = add_c7_features(X)
    numeric, categorical = feature_columns_c7(groups)
    prepared = prepared[[*numeric, *categorical]]
    for column in numeric:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
        prepared[column] = prepared[column].fillna(prepared[column].median())
    for column in categorical:
        prepared[column] = prepared[column].astype(object).fillna("Missing")
    if strategy == "over":
        sampler: Any = RandomOverSampler(random_state=seed)
    elif strategy == "under":
        sampler = RandomUnderSampler(random_state=seed)
    elif strategy == "smotenc":
        cat_idx = [prepared.columns.get_loc(name) for name in categorical]
        sampler = SMOTENC(
            categorical_features=cat_idx, random_state=seed, sampling_strategy="auto"
        )
    else:
        raise ValueError(strategy)
    resampled, target = sampler.fit_resample(prepared, y)
    return resampled, target


def fit_predict_fold(
    name: str,
    groups: tuple[str, ...],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    params: dict[str, Any] | None,
    strategy: str,
    native_cat: bool,
    fold_seed: int,
) -> np.ndarray:
    """C7 helper function."""
    X_train, y_train = resample_frame(X_train, y_train, groups, strategy, fold_seed)
    if native_cat and name == "catboost":
        prepared = add_c7_features(X_train)
        prepared_val = add_c7_features(X_val)
        numeric, categorical = feature_columns_c7(groups)
        for column in numeric:
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
            prepared_val[column] = pd.to_numeric(prepared_val[column], errors="coerce")
            fill = prepared[column].median()
            prepared[column] = prepared[column].fillna(fill)
            prepared_val[column] = prepared_val[column].fillna(fill)
        for column in categorical:
            prepared[column] = prepared[column].astype("string").fillna("Missing")
            prepared_val[column] = (
                prepared_val[column].astype("string").fillna("Missing")
            )
        columns = [*numeric, *categorical]
        model = build_model(name, params)
        model.fit(prepared[columns], y_train, cat_features=categorical)
        return probabilities(model, prepared_val[columns])
    preprocessor = C7Preprocessor(groups=groups)
    Xt = preprocessor.fit_transform(X_train)
    Xv = preprocessor.transform(X_val)
    model_params = dict(params or {})
    if strategy == "class_weight" and name in {
        "logistic",
        "random_forest",
        "extra_trees",
        "decision_tree",
        "linear_svm",
    }:
        model_params["class_weight"] = "balanced"
    if strategy == "scale_pos_weight" and name in {"xgboost", "lightgbm"}:
        model_params["scale_pos_weight"] = float(
            (y_train == 0).sum() / max(1, (y_train == 1).sum())
        )
    model = build_model(name, model_params)
    model.fit(Xt, y_train)
    return probabilities(model, Xv)


def oof_predictions(
    name: str,
    groups: tuple[str, ...],
    X: pd.DataFrame,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    params: dict[str, Any] | None = None,
    strategy: str = "none",
    native_cat: bool = False,
) -> dict[str, Any]:
    """C7 helper function."""
    repeats = len(splits) // N_SPLITS
    probs: list[np.ndarray] = []
    fold_metrics: list[dict[str, Any]] = []
    durations: list[float] = []
    for repeat in range(repeats):
        oof = np.zeros(len(y), dtype=float)
        for fold in range(N_SPLITS):
            tr, val = splits[repeat * N_SPLITS + fold]
            start = time.perf_counter()
            prob = fit_predict_fold(
                name,
                groups,
                X.iloc[tr],
                y[tr],
                X.iloc[val],
                params,
                strategy,
                native_cat,
                SEED + repeat * N_SPLITS + fold,
            )
            durations.append(time.perf_counter() - start)
            oof[val] = prob
            fold_metrics.append(metric_values(y[val], prob))
        probs.append(oof)
    array = np.asarray(probs)
    return {
        "probabilities": array,
        "mean_probabilities": array.mean(axis=0),
        "fold_metrics": fold_metrics,
        "fit_seconds": float(np.sum(durations)),
    }


def summarize_run(
    run: dict[str, Any], y: np.ndarray, threshold: float = 0.5
) -> dict[str, Any]:
    """C7 helper function."""
    result = metric_values(y, run["mean_probabilities"], threshold)
    result["fit_seconds"] = run["fit_seconds"]
    for key in (
        "roc_auc",
        "pr_auc",
        "f1",
        "precision",
        "recall",
        "brier",
        "log_loss",
        "balanced_accuracy",
        "mcc",
    ):
        result[f"{key}_cv"] = ci([fold[key] for fold in run["fold_metrics"]])
    return result


def plot_comparison(rows: list[dict[str, Any]], filename: str) -> None:
    """C7 helper function."""
    names = [r.get("model", r.get("feature_set", "")) for r in rows]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - 0.2, [r["roc_auc"] for r in rows], 0.4, label="ROC-AUC")
    ax.bar(x + 0.2, [r["pr_auc"] for r in rows], 0.4, label="PR-AUC")
    ax.set_xticks(x, names, rotation=30, ha="right")
    ax.set_ylim(0.5, 1.0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / filename, dpi=110)
    plt.close(fig)


def plot_curves(
    probabilities: dict[str, np.ndarray], y: np.ndarray, filename: str
) -> None:
    """C7 helper function."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for label, prob in probabilities.items():
        fpr, tpr, _ = roc_curve(y, prob)
        precision, recall, _ = precision_recall_curve(y, prob)
        axes[0].plot(fpr, tpr, label=label)
        axes[1].plot(recall, precision, label=label)
    axes[0].plot([0, 1], [0, 1], "k--")
    axes[0].set_title("OOF ROC")
    axes[1].set_title("OOF PR")
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOTS / filename, dpi=110)
    plt.close(fig)


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """C7 helper function."""
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for index in range(bins):
        mask = (p >= edges[index]) & (
            p < edges[index + 1] if index < bins - 1 else p <= edges[index + 1]
        )
        if mask.any():
            total += mask.mean() * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(total)


def reliability_bins(
    y: np.ndarray, p: np.ndarray, bins: int = 10
) -> dict[str, list[float]]:
    """C7 helper function."""
    edges = np.linspace(0, 1, bins + 1)
    predicted, observed = [], []
    for index in range(bins):
        mask = (p >= edges[index]) & (
            p < edges[index + 1] if index < bins - 1 else p <= edges[index + 1]
        )
        if mask.any():
            predicted.append(float(p[mask].mean()))
            observed.append(float(y[mask].mean()))
    return {"mean_predicted": predicted, "observed": observed}


def calibrate_oof(y: np.ndarray, p: np.ndarray, method: str) -> np.ndarray:
    """C7 helper function."""
    calibrated = np.zeros_like(p)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, val in splitter.split(p, y):
        if method == "platt":
            model = LogisticRegression(max_iter=1000, random_state=SEED)
            model.fit(p[tr].reshape(-1, 1), y[tr])
            calibrated[val] = model.predict_proba(p[val].reshape(-1, 1))[:, 1]
        else:
            model = IsotonicRegression(out_of_bounds="clip")
            model.fit(p[tr], y[tr])
            calibrated[val] = model.predict(p[val])
    return calibrated


def main() -> None:
    """C7 helper function."""
    frame, y, dataset_meta = load_data()
    split = make_splits(y)
    X_dev = frame.iloc[split["dev"]].reset_index(drop=True)
    y_dev = y[split["dev"]]
    X_test = frame.iloc[split["test"]].reset_index(drop=True)
    y_test = y[split["test"]]
    splits = list(
        RepeatedStratifiedKFold(
            n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED
        ).split(X_dev, y_dev)
    )

    # Benchmark.
    model_names = [
        "logistic",
        "ridge",
        "linear_svm",
        "decision_tree",
        "random_forest",
        "extra_trees",
        "hist_gb",
        "xgboost",
        "lightgbm",
        "catboost",
        "svc_rbf",
    ]
    runs: dict[str, dict[str, Any]] = {}
    benchmark: list[dict[str, Any]] = []
    for name in model_names:
        start = time.perf_counter()
        run = oof_predictions(name, ALL_C7_GROUPS, X_dev, y_dev, splits)
        runs[name] = run
        row = summarize_run(run, y_dev)
        row["model"] = name
        row["wall_seconds"] = time.perf_counter() - start
        row["model_bytes"] = 0
        benchmark.append(row)
        print(
            f"c7 benchmark {name}: roc={row['roc_auc']:.4f} pr={row['pr_auc']:.4f}",
            flush=True,
        )
    native_run = oof_predictions(
        "catboost", ALL_C7_GROUPS, X_dev, y_dev, splits, native_cat=True
    )
    native_row = summarize_run(native_run, y_dev)
    native_row.update(
        {
            "model": "catboost_native",
            "wall_seconds": native_run["fit_seconds"],
            "model_bytes": 0,
        }
    )
    benchmark.append(native_row)
    dump_json("c7_model_benchmark.json", benchmark)
    plot_comparison(benchmark, "c7_model_comparison.png")
    top_names = [
        r["model"]
        for r in sorted(benchmark, key=lambda r: r["pr_auc"], reverse=True)[:3]
    ]
    plot_curves(
        {
            name: runs.get(name, native_run)["mean_probabilities"]
            for name in top_names
            if name in runs
        },
        y_dev,
        "c7_roc_pr.png",
    )

    # Imbalance strategies on top 2 distinct algorithms.
    imbalance_rows: list[dict[str, Any]] = []
    for name in top_names[:2]:
        if name == "catboost_native":
            continue
        for strategy in (
            "none",
            "class_weight",
            "scale_pos_weight",
            "over",
            "under",
            "smotenc",
        ):
            try:
                run = oof_predictions(
                    name,
                    ALL_C7_GROUPS,
                    X_dev,
                    y_dev,
                    splits[:N_SPLITS],
                    strategy=strategy,
                )
                row = summarize_run(run, y_dev)
                row.update({"model": name, "strategy": strategy})
                imbalance_rows.append(row)
            except Exception as exc:
                imbalance_rows.append(
                    {
                        "model": name,
                        "strategy": strategy,
                        "error": type(exc).__name__ + ": " + str(exc)[:200],
                    }
                )
    dump_json("c7_imbalance_results.json", imbalance_rows)

    # Optuna for promising algorithms.
    optuna_results: dict[str, Any] = {}
    for model_name in ("xgboost", "lightgbm", "catboost"):
        if model_name not in [
            r["model"]
            for r in sorted(benchmark, key=lambda r: r["pr_auc"], reverse=True)[:5]
        ]:
            continue
        storage = f"sqlite:///{OPTUNA_DIR / f'c7_{model_name}.db'}"

        def objective(trial: optuna.Trial, model_name: str = model_name) -> float:
            """C7 helper function."""
            params: dict[str, Any] = {
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.01, 0.2, log=True
                ),
                "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            }
            if model_name == "xgboost":
                params.update(
                    {
                        "max_depth": trial.suggest_int("max_depth", 3, 8),
                        "subsample": trial.suggest_float(
                            "subsample", 0.6, 1.0, step=0.05
                        ),
                        "colsample_bytree": trial.suggest_float(
                            "colsample_bytree", 0.6, 1.0, step=0.05
                        ),
                        "min_child_weight": trial.suggest_int(
                            "min_child_weight", 1, 10
                        ),
                        "reg_lambda": trial.suggest_float(
                            "reg_lambda", 0.5, 8.0, step=0.5
                        ),
                    }
                )
            elif model_name == "lightgbm":
                params.update(
                    {
                        "num_leaves": trial.suggest_int("num_leaves", 7, 31),
                        "min_child_samples": trial.suggest_int(
                            "min_child_samples", 10, 60, step=5
                        ),
                        "reg_lambda": trial.suggest_float(
                            "reg_lambda", 0.1, 5.0, step=0.1
                        ),
                    }
                )
            else:
                params.update(
                    {
                        "depth": trial.suggest_int("depth", 4, 8),
                        "l2_leaf_reg": trial.suggest_float(
                            "l2_leaf_reg", 1.0, 10.0, step=0.5
                        ),
                    }
                )
            run = oof_predictions(
                model_name,
                ALL_C7_GROUPS,
                X_dev,
                y_dev,
                splits[:N_SPLITS],
                params=params,
            )
            return metric_values(y_dev, run["mean_probabilities"])["pr_auc"]

        study = optuna.create_study(
            study_name=f"c7_{model_name}",
            direction="maximize",
            storage=storage,
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=8),
            pruner=optuna.pruners.NopPruner(),
        )
        if len(study.trials) < TRIALS:
            study.optimize(
                objective, n_trials=TRIALS - len(study.trials), catch=(Exception,)
            )
        try:
            importance = {k: float(v) for k, v in get_param_importances(study).items()}
        except Exception:
            importance = {}
        optuna_results[model_name] = {
            "trials": len(study.trials),
            "best_value": float(study.best_value),
            "best_params": dict(study.best_trial.params),
            "importance": importance,
            "history": [
                {"trial": t.number, "value": float(t.value)}
                for t in study.trials
                if t.value is not None
            ],
        }
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(
            [h["trial"] for h in optuna_results[model_name]["history"]],
            [h["value"] for h in optuna_results[model_name]["history"]],
            marker="o",
        )
        ax.set_title(f"C7 Optuna {model_name}")
        ax.set_xlabel("Trial")
        ax.set_ylabel("OOF PR-AUC")
        fig.tight_layout()
        fig.savefig(PLOTS / f"c7_optuna_{model_name}.png", dpi=110)
        plt.close(fig)
    dump_json("c7_optimization_results.json", optuna_results)

    # Evaluate optimized candidates fully.
    optimized_runs: dict[str, dict[str, Any]] = {}
    for name, result in optuna_results.items():
        run = oof_predictions(
            name, ALL_C7_GROUPS, X_dev, y_dev, splits, params=result["best_params"]
        )
        optimized_runs[name] = run
        row = summarize_run(run, y_dev)
        row["model"] = name + "_optuna"
        benchmark.append(row)
    dump_json("c7_model_benchmark.json", benchmark)

    best_name = max(
        optimized_runs,
        key=lambda name: metric_values(
            y_dev, optimized_runs[name]["mean_probabilities"]
        )["pr_auc"],
    )
    best_params = optuna_results[best_name]["best_params"]
    best_probs = optimized_runs[best_name]["mean_probabilities"]

    # Threshold analysis on development OOF.
    grid = []
    for threshold in np.arange(0.05, 0.96, 0.01):
        row = metric_values(y_dev, best_probs, float(threshold))
        row["expected_cost_fp1_fn4"] = (
            row["confusion"]["fp"] + 4 * row["confusion"]["fn"]
        ) / len(y_dev)
        grid.append(row)
    selected = max(grid, key=lambda r: r["f1"])
    dump_json(
        "c7_threshold_results.json",
        {
            "source": "development OOF",
            "rule": "maximum F1",
            "selected_threshold": float(selected["threshold"]),
            "grid": grid,
        },
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        [r["threshold"] for r in grid],
        [r["precision"] for r in grid],
        label="Precision",
    )
    ax.plot([r["threshold"] for r in grid], [r["recall"] for r in grid], label="Recall")
    ax.plot([r["threshold"] for r in grid], [r["f1"] for r in grid], label="F1")
    ax.axvline(selected["threshold"], color="k", linestyle="--")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "c7_threshold.png", dpi=110)
    plt.close(fig)

    # Calibration.
    calibration: dict[str, Any] = {}
    for label, prob in (
        ("uncalibrated", best_probs),
        ("platt", calibrate_oof(y_dev, best_probs, "platt")),
        ("isotonic", calibrate_oof(y_dev, best_probs, "isotonic")),
    ):
        clipped = np.clip(prob, 1e-12, 1 - 1e-12)
        calibration[label] = {
            "brier": float(brier_score_loss(y_dev, prob)),
            "log_loss": float(
                log_loss(y_dev, np.column_stack([1 - clipped, clipped]), labels=[0, 1])
            ),
            "ece": ece(y_dev, prob),
            **reliability_bins(y_dev, prob),
        }
    dump_json("c7_calibration_results.json", calibration)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--")
    for label, values in calibration.items():
        ax.plot(values["mean_predicted"], values["observed"], marker="o", label=label)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "c7_calibration.png", dpi=110)
    plt.close(fig)

    # Feature ablation and fold-local selection.
    ablation_rows: list[dict[str, Any]] = []
    variants: dict[str, tuple[str, ...]] = {
        "original": (),
        "c6_all": tuple(k for k in ALL_C7_GROUPS if k != "c7_interactions"),
        "c7_all": ALL_C7_GROUPS,
        "c7_interactions": ("c7_interactions",),
        "collapse_no_internet": ALL_C7_GROUPS,
    }
    for label, groups in variants.items():
        run = oof_predictions(
            best_name, groups, X_dev, y_dev, splits[:N_SPLITS], params=best_params
        )
        row = summarize_run(run, y_dev)
        row["feature_set"] = label
        ablation_rows.append(row)
    dump_json("c7_feature_ablation_report.json", ablation_rows)
    plot_comparison(ablation_rows, "c7_feature_ablation.png")

    # Ensembles from OOF base predictions.
    ranked = [name for name in top_names + [best_name] if name in runs]
    if best_name not in ranked:
        ranked.append(best_name)
    stacked = np.stack([runs[name]["mean_probabilities"] for name in ranked], axis=1)
    weights = np.asarray(
        [
            max(next(r["pr_auc"] for r in benchmark if r.get("model") == name), 1e-6)
            for name in ranked
        ]
    )
    weights = weights / weights.sum()
    soft = stacked.mean(axis=1)
    weighted = stacked @ weights
    meta_oof = np.zeros(len(y_dev))
    for tr, val in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(
        stacked, y_dev
    ):
        meta_model = LogisticRegression(max_iter=1000, random_state=SEED)
        meta_model.fit(stacked[tr], y_dev[tr])
        meta_oof[val] = meta_model.predict_proba(stacked[val])[:, 1]
    ensemble_rows = []
    for label, prob in (
        ("best_single", best_probs),
        ("soft_voting", soft),
        ("weighted", weighted),
        ("stacking", meta_oof),
    ):
        row = metric_values(y_dev, prob, float(selected["threshold"]))
        row["ensemble"] = label
        ensemble_rows.append(row)
    dump_json("c7_ensemble_results.json", {"members": ranked, "results": ensemble_rows})

    # Error analysis and segment performance.
    pred = (best_probs >= float(selected["threshold"])).astype(int)
    errors = {
        "false_positives": int(((pred == 1) & (y_dev == 0)).sum()),
        "false_negatives": int(((pred == 0) & (y_dev == 1)).sum()),
        "high_confidence_wrong": int(
            (
                ((best_probs > 0.9) & (y_dev == 0))
                | ((best_probs < 0.1) & (y_dev == 1))
            ).sum()
        ),
    }
    segments: dict[str, dict[str, Any]] = {}
    engineered = add_c7_features(X_dev)
    for column in (
        "Contract",
        "tenure_group",
        "PaymentMethod",
        "InternetService",
        "OnlineSecurity",
        "TechSupport",
    ):
        values = engineered[column].astype(str)
        segments[column] = {}
        for value, mask in values.groupby(values).groups.items():
            idx = np.asarray(list(mask), dtype=int)
            if len(idx) < 30:
                continue
            segments[column][str(value)] = {
                "n": int(len(idx)),
                "churn_rate": float(y_dev[idx].mean()),
                "roc_auc": float(roc_auc_score(y_dev[idx], best_probs[idx]))
                if len(np.unique(y_dev[idx])) == 2
                else None,
                "f1": float(f1_score(y_dev[idx], pred[idx], zero_division=0)),
            }
    dump_json("c7_error_analysis.json", {"summary": errors, "segments": segments})

    # Final candidate: fit on development, single historical test confirmation.
    preprocessor = C7Preprocessor(groups=ALL_C7_GROUPS).fit(X_dev)
    Xt_dev = preprocessor.transform(X_dev)
    Xt_test = preprocessor.transform(X_test)
    model = build_model(best_name, best_params).fit(Xt_dev, y_dev)
    test_prob = probabilities(model, Xt_test)
    test_metrics = metric_values(y_test, test_prob, float(selected["threshold"]))
    production = json.loads(
        (ROOT / "artifacts" / "reports" / "final_test_report.json").read_text()
    )["test"]["metrics"]
    c6 = json.loads(
        (ROOT / "reports" / "optimization" / "c6_final_comparison.json").read_text()
    )["candidate"]
    comparison = {
        "production": production,
        "c6_candidate": c6,
        "c7_candidate": {
            k: v for k, v in test_metrics.items() if k not in {"confusion", "threshold"}
        },
        "c7_threshold": float(selected["threshold"]),
        "dataset_sha256": dataset_meta["sha256"],
        "selected_model": best_name,
        "best_params": best_params,
        "feature_groups": list(ALL_C7_GROUPS),
        "scale_numeric": True,
        "collapse_no_internet": False,
        "seed": SEED,
        "cv_folds": N_SPLITS,
        "cv_repeats": N_REPEATS,
        "test_disclosure": (
            "historical test set previously inspected; used once for confirmation"
        ),
    }
    dump_json("c7_final_comparison.json", comparison)

    # Bundle with full configuration and integrity.
    joblib.dump(preprocessor, BUNDLE / "models" / "preprocessing_pipeline.joblib")
    joblib.dump(model, BUNDLE / "models" / "best_model.joblib")
    (BUNDLE / "reports" / "model_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )
    final_test_payload = {
        "selected_model": best_name,
        "decision_policy": {
            "decision_threshold": float(selected["threshold"]),
            "source_split": "development_oof",
        },
        "test": {
            "metrics": {
                k: v
                for k, v in test_metrics.items()
                if k not in {"confusion", "threshold"}
            },
            "confusion_matrix": np.array(list(test_metrics["confusion"].values()))
            .reshape(2, 2)
            .tolist(),
            "n_samples": int(len(y_test)),
        },
        "note": "C7 confirmation on historically inspected test split.",
    }
    (BUNDLE / "reports" / "final_test_report.json").write_text(
        json.dumps(final_test_payload, indent=2), encoding="utf-8"
    )
    metadata = {
        "schema_version": "2.0",
        "artifact_bundle_schema_version": "2.0",
        "experiment": {"name": "c7_advanced_benchmark", "seed": SEED},
        "model": {
            "selected": best_name,
            "parameters": best_params,
            "random_seed": SEED,
        },
        "training_configuration": {
            "feature_groups": list(ALL_C7_GROUPS),
            "scale_numeric": True,
            "collapse_no_internet": False,
            "cv_folds": N_SPLITS,
            "cv_repeats": N_REPEATS,
            "optuna_trials": TRIALS,
            "objective": "OOF PR-AUC on development data",
        },
        "final_test": {
            "decision_threshold": float(selected["threshold"]),
            "metrics": final_test_payload["test"]["metrics"],
        },
        "decision_threshold": {
            "selected_threshold": float(selected["threshold"]),
            "baseline_threshold": 0.46,
            "source_split": "development_oof",
        },
        "dataset": {
            "name": "ibm_telco_customer_churn",
            "fingerprint_sha256": dataset_meta["sha256"],
            "dimensions": {
                "rows": dataset_meta["rows"],
                "columns": dataset_meta["columns"],
            },
        },
        "features": {
            "count": len(preprocessor.get_feature_names_out()),
            "names": list(preprocessor.get_feature_names_out()),
        },
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "software_versions": software_versions(),
        "runtime_contract": build_runtime_contract(),
    }
    paths = {
        "best_model": BUNDLE / "models" / "best_model.joblib",
        "preprocessor": BUNDLE / "models" / "preprocessing_pipeline.joblib",
        "metadata": BUNDLE / "models" / "model_metadata.json",
        "comparison": BUNDLE / "reports" / "model_comparison.json",
        "final_test": BUNDLE / "reports" / "final_test_report.json",
    }
    metadata["artifact_integrity"] = build_integrity_payload(paths)
    paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    verification: dict[str, Any] = {}
    try:
        from fastapi.testclient import TestClient

        from smartpredict.api.app import create_app
        from smartpredict.config.settings import Settings
        from smartpredict.models.loader import load_validated_bundle

        bundle = load_validated_bundle(
            models_dir=BUNDLE / "models",
            reports_dir=BUNDLE / "reports",
            configs_dir=ROOT / "configs",
        )
        sample = X_test.head(3).drop(columns=["Churn"], errors="ignore")
        inference = predict_from_raw(
            sample,
            load_dataset_spec(),
            bundle.preprocessor,
            bundle.model,
            threshold=bundle.threshold,
        )
        settings = Settings(
            _env_file=None,
            allow_unauthenticated=True,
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
            "threshold": float(bundle.threshold),
            "labels": inference.labels.tolist(),
            "health_status": int(health.status_code),
            "prediction_status": int(prediction.status_code),
        }
    except Exception as exc:
        verification = {
            "bundle_loaded": False,
            "error": type(exc).__name__ + ": " + str(exc)[:300],
        }
    dump_json("c7_bundle_verification.json", verification)

    # Explainability on development holdout.
    fit_idx, hold_idx = train_test_split(
        np.arange(len(X_dev)), test_size=0.25, random_state=SEED, stratify=y_dev
    )
    sample = X_dev.iloc[hold_idx].head(200)
    sample_t = preprocessor.transform(sample)
    explainer = shap.TreeExplainer(model)
    try:
        shap.summary_plot(
            explainer.shap_values(sample_t),
            sample_t,
            feature_names=list(preprocessor.get_feature_names_out()),
            show=False,
            max_display=20,
        )
        plt.gcf().savefig(PLOTS / "c7_shap.png", dpi=110, bbox_inches="tight")
        plt.close("all")
    except Exception as exc:
        (OUT / "c7_shap_warning.txt").write_text(str(exc), encoding="utf-8")

    # Narrative final report.
    prod = production
    c7c = comparison["c7_candidate"]
    folds = optimized_runs[best_name]["fold_metrics"]
    roc_ci = ci([fold["roc_auc"] for fold in folds])
    pr_ci = ci([fold["pr_auc"] for fold in folds])
    lines = [
        "# C7 Final Report",
        "",
        f"Dataset fingerprint: `{dataset_meta['sha256']}`. "
        f"Development rows: {len(X_dev)}; historical test rows: {len(y_test)}.",
        f"Selected model: `{best_name}` with threshold {selected['threshold']:.2f}.",
        "",
        "## Comparison (historical test, single confirmation)",
        "",
        "| Metric | Production | C6 candidate | C7 candidate |",
        "|---|---:|---:|---:|",
    ]
    for label, key in (
        ("accuracy", "accuracy"),
        ("precision", "precision"),
        ("recall", "recall"),
        ("f1", "f1"),
        ("roc_auc", "roc_auc"),
        ("pr_auc", "average_precision"),
        ("brier", "brier_score"),
        ("log_loss", "log_loss"),
    ):
        c7_value = c7c.get(
            key, c7c.get("pr_auc") if key == "average_precision" else float("nan")
        )
        prod_value = prod.get(key, float("nan"))
        c6_value = c6.get(
            key, c6.get("pr_auc") if key == "average_precision" else float("nan")
        )
        lines.append(
            f"| {label} | {prod_value:.6f} | {c6_value:.6f} | {c7_value:.6f} |"
        )
    lines += [
        "",
        "All test values above are historical, previously inspected evidence; "
        "no external independent evaluation exists.",
        f"OOF development ROC-AUC CI: {roc_ci}",
        f"OOF development PR-AUC CI: {pr_ci}",
        f"Bundle verification: {verification}",
        "Reproduce with `python -B scripts/c7_experiments.py` using seed 42.",
    ]
    (OUT / "c7_final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("C7 experiments complete", flush=True)


if __name__ == "__main__":
    main()
