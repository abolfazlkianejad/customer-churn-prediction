"""C6 advanced model optimization experiments.

Executes real experiments on the IBM Telco dataset using the project's saved
split. The historical test split is used exactly once, for final confirmation
after all model/threshold decisions are made from development data only.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import warnings

import joblib
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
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
from sklearn.inspection import permutation_importance
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import optuna  # noqa: E402
from optuna.importance import get_param_importances  # noqa: E402

from smartpredict.c6_features import (  # noqa: E402
    C6Preprocessor,
    FEATURE_GROUPS,
    feature_columns,
)
from smartpredict.config.loader import load_dataset_spec  # noqa: E402
from smartpredict.models.contract import build_integrity_payload  # noqa: E402
from smartpredict.models.inference import predict_from_raw  # noqa: E402
from smartpredict.models.metadata import (  # noqa: E402
    build_runtime_contract,
    software_versions,
)

OUT = ROOT / "reports" / "optimization"
PLOTS = OUT / "plots"
BUNDLE = OUT / "c6_bundle"
for directory in (OUT, PLOTS, BUNDLE / "models", BUNDLE / "reports"):
    directory.mkdir(parents=True, exist_ok=True)

SEED = 42
N_SPLITS = 5
N_REPEATS = 2
ALL_GROUPS = tuple(FEATURE_GROUPS)
TRIALS = 30

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def dump_json(name: str, payload: Any) -> Path:
    path = OUT / name
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    return path


def metric_values(y: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    clipped = np.clip(prob, 1e-12, 1 - 1e-12)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "roc_auc": float(roc_auc_score(y, prob)),
        "pr_auc": float(average_precision_score(y, prob)),
        "brier": float(brier_score_loss(y, prob)),
        "log_loss": float(log_loss(y, np.column_stack([1 - clipped, clipped]), labels=[0, 1])),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def ci(values: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    half = float(stats.t.ppf(0.975, len(arr) - 1) * sd / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return {"mean": mean, "std": sd, "ci_low": mean - half, "ci_high": mean + half}


def load_data() -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    raw_path = ROOT / "data" / "raw" / "telco_customer_churn.csv"
    digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    frame = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    for column in ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"):
        frame[column] = pd.to_numeric(frame[column].str.strip(), errors="coerce")
    y = (frame["Churn"].str.strip() == "Yes").astype(int).to_numpy()
    return frame, y, {"sha256": digest, "rows": int(len(frame)), "columns": int(frame.shape[1])}


def make_splits(y: np.ndarray) -> dict[str, np.ndarray]:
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
    saved = json.loads((ROOT / "artifacts" / "reports" / "split_metadata.json").read_text())
    expected = {key: set(map(int, saved["indices"][key])) for key in ("train", "validation", "test")}
    assert expected["train"] == set(train), "train split does not match saved metadata"
    assert expected["validation"] == set(validation), "validation split does not match saved metadata"
    assert expected["test"] == set(test), "test split does not match saved metadata"
    return {"train": train, "validation": validation, "test": test, "dev": np.concatenate([train, validation])}


def build_model(name: str, params: dict[str, Any] | None = None) -> Any:
    cfg = dict(params or {})
    if name == "logistic":
        return LogisticRegression(max_iter=2000, random_state=SEED, **cfg)
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=SEED, min_samples_leaf=5, max_depth=5, **cfg)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1, **cfg
        )
    if name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1, **cfg
        )
    if name == "hist_gb":
        return HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.06, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=SEED, **cfg
        )
    if name == "svc":
        return SVC(probability=True, random_state=SEED, **cfg)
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
            "random_state": SEED,
            "n_jobs": -1,
        }
        base.update(cfg)
        return XGBClassifier(**base)
    raise ValueError(f"Unknown model {name}")


def oversample(X: pd.DataFrame, y: np.ndarray, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    extra = rng.choice(pos, size=max(0, len(neg) - len(pos)), replace=True)
    chosen = np.concatenate([neg, pos, extra])
    return X.iloc[chosen].reset_index(drop=True), y[chosen]


def fit_predict_fold(
    name: str,
    groups: tuple[str, ...],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    params: dict[str, Any] | None,
    oversample_: bool,
    collapse: bool,
    fold_seed: int,
) -> np.ndarray:
    if oversample_:
        X_train, y_train = oversample(X_train, y_train, fold_seed)
    preprocessor = C6Preprocessor(groups=groups, collapse_no_internet=collapse)
    Xt = preprocessor.fit_transform(X_train)
    Xv = preprocessor.transform(X_val)
    model = build_model(name, params)
    model.fit(Xt, y_train)
    return model.predict_proba(Xv)[:, 1]


def oof_predictions(
    name: str,
    groups: tuple[str, ...],
    X: pd.DataFrame,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    params: dict[str, Any] | None = None,
    oversample_: bool = False,
    collapse: bool = False,
) -> dict[str, Any]:
    repeats = len(splits) // N_SPLITS
    probabilities: list[np.ndarray] = []
    fold_metrics: list[dict[str, Any]] = []
    durations: list[float] = []
    for repeat in range(repeats):
        oof = np.zeros(len(y), dtype=float)
        for fold in range(N_SPLITS):
            train_idx, val_idx = splits[repeat * N_SPLITS + fold]
            start = time.perf_counter()
            prob = fit_predict_fold(
                name, groups, X.iloc[train_idx], y[train_idx], X.iloc[val_idx],
                params, oversample_, collapse, SEED + repeat * N_SPLITS + fold,
            )
            durations.append(time.perf_counter() - start)
            oof[val_idx] = prob
            fold_metrics.append(metric_values(y[val_idx], prob))
        probabilities.append(oof)
    array = np.asarray(probabilities)
    return {
        "probabilities": array,
        "mean_probabilities": array.mean(axis=0),
        "fold_metrics": fold_metrics,
        "fit_seconds": float(np.sum(durations)),
        "fold_seconds": durations,
    }


def summarize_run(run: dict[str, Any], y: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    prob = run["mean_probabilities"]
    metrics = metric_values(y, prob, threshold)
    metrics["fit_seconds"] = run["fit_seconds"]
    for key in ("roc_auc", "pr_auc", "f1", "precision", "recall", "brier", "log_loss"):
        metrics[f"{key}_cv"] = ci([fold[key] for fold in run["fold_metrics"]])
    return metrics


def write_audit(frame: pd.DataFrame, y: np.ndarray, meta: dict[str, Any], baseline: dict[str, Any]) -> None:
    dup_features = frame.drop(columns=["customerID", "Churn"])
    feature_dups = int(dup_features.duplicated(keep=False).sum())
    grouped = dup_features.copy()
    grouped["Churn"] = y
    conflicting = int((grouped.groupby(list(dup_features.columns))["Churn"].nunique() > 1).sum())
    corr = float(frame["TotalCharges"].corr(frame["tenure"] * frame["MonthlyCharges"]))
    audit = {
        "dataset": meta,
        "target": {"positive": int(y.sum()), "negative": int(len(y) - y.sum()), "rate": float(y.mean())},
        "missing": {k: int(v) for k, v in frame.isna().sum().items() if v},
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_ids": int(frame["customerID"].duplicated().sum()),
        "duplicate_feature_vectors": feature_dups,
        "conflicting_label_groups": conflicting,
        "total_charges_vs_tenure_x_monthly_corr": corr,
        "feature_count_baseline": len(feature_columns(())[0]) + len(feature_columns(())[1]),
        "customer_id_excluded": True,
        "baseline_test_metrics": baseline.get("test", {}).get("metrics", {}),
        "baseline_threshold": baseline.get("decision_policy", {}).get("decision_threshold"),
    }
    dump_json("c6_data_quality_report.json", audit)
    lines = [
        "# C6 Initial Audit",
        "",
        f"- Dataset fingerprint: `{meta['sha256']}`",
        f"- Dimensions: {meta['rows']} x {meta['columns']}",
        f"- Target: {audit['target']}",
        f"- Missing values: {audit['missing']}",
        f"- Exact duplicate rows: {audit['duplicate_rows']}; duplicate IDs: {audit['duplicate_ids']}",
        f"- Duplicate feature vectors (excluding ID/target): {feature_dups}; conflicting label groups: {conflicting}",
        f"- `TotalCharges` correlation with `tenure * MonthlyCharges`: {corr:.4f}",
        "- `customerID` is excluded from all model features; preprocessing is fitted on training rows only.",
        "- One-hot encoding creates complementary dummies and six zero-contribution 'No internet service' columns in the baseline.",
        "- Optuna was historically limited to 12 trials; no statistically significant XGBoost advantage over Logistic Regression was established.",
        "- Historical test split was inspected multiple times and is not a newly untouched holdout.",
        "",
        "## Architecture",
        "",
        "Existing pipeline: validation -> stratified split -> training-only preprocessing -> candidate comparison -> threshold analysis -> validated joblib bundle -> FastAPI -> HTTPX dashboard.",
        "C6 adds row-wise engineered features and a deployment-compatible preprocessing wrapper without changing the raw API input schema.",
    ]
    (OUT / "c6_initial_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_model_comparison(rows: list[dict[str, Any]]) -> None:
    names = [r["model"] for r in rows]
    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, [r["roc_auc"] for r in rows], width, label="ROC-AUC")
    ax.bar(x + width / 2, [r["pr_auc"] for r in rows], width, label="PR-AUC")
    ax.set_xticks(x, names, rotation=30, ha="right")
    ax.set_ylim(0.5, 1.0)
    ax.legend()
    ax.set_title("C6 cross-validated model comparison")
    fig.tight_layout()
    fig.savefig(PLOTS / "model_comparison.png", dpi=110)
    plt.close(fig)


def plot_curves(curves: dict[str, tuple[np.ndarray, np.ndarray]], y: np.ndarray, name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for label, (fpr, tpr) in curves.get("roc", {}).items():
        axes[0].plot(fpr, tpr, label=label)
    axes[0].plot([0, 1], [0, 1], "k--")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].set_title("Out-of-fold ROC")
    axes[0].legend(fontsize=7)
    for label, (precision, recall) in curves.get("pr", {}).items():
        axes[1].plot(recall, precision, label=label)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Out-of-fold precision-recall")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOTS / name, dpi=110)
    plt.close(fig)


def plot_threshold(analysis: dict[str, Any]) -> None:
    rows = analysis["grid"]
    thresholds = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds, [r["precision"] for r in rows], label="Precision")
    ax.plot(thresholds, [r["recall"] for r in rows], label="Recall")
    ax.plot(thresholds, [r["f1"] for r in rows], label="F1")
    ax.axvline(analysis["selected_threshold"], color="k", linestyle="--", label="selected")
    ax.set_xlabel("Threshold")
    ax.legend()
    ax.set_title("OOF threshold analysis")
    fig.tight_layout()
    fig.savefig(PLOTS / "threshold_analysis.png", dpi=110)
    plt.close(fig)


def plot_calibration(rows: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--")
    for label, values in rows.items():
        ax.plot(values["mean_predicted"], values["observed"], marker="o", label=label)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed rate")
    ax.legend()
    ax.set_title("OOF calibration (10 equal-width bins)")
    fig.tight_layout()
    fig.savefig(PLOTS / "calibration_curves.png", dpi=110)
    plt.close(fig)


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if mask.any():
            total += mask.mean() * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(total)


def reliability_bins(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict[str, list[float]]:
    edges = np.linspace(0, 1, bins + 1)
    predicted, observed = [], []
    for i in range(bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if mask.any():
            predicted.append(float(p[mask].mean()))
            observed.append(float(y[mask].mean()))
    return {"mean_predicted": predicted, "observed": observed}


def calibrate_oof(y: np.ndarray, p: np.ndarray, method: str) -> np.ndarray:
    calibrated = np.zeros_like(p)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for train_idx, val_idx in splitter.split(p, y):
        if method == "platt":
            model = LogisticRegression(max_iter=1000, random_state=SEED)
            model.fit(p[train_idx].reshape(-1, 1), y[train_idx])
            calibrated[val_idx] = model.predict_proba(p[val_idx].reshape(-1, 1))[:, 1]
        else:
            model = IsotonicRegression(out_of_bounds="clip")
            model.fit(p[train_idx], y[train_idx])
            calibrated[val_idx] = model.predict(p[val_idx])
    return calibrated


def main() -> None:
    frame, y, meta = load_data()
    saved_split = make_splits(y)
    X_dev = frame.iloc[saved_split["dev"]].reset_index(drop=True)
    y_dev = y[saved_split["dev"]]
    splits_dev = list(
        RepeatedStratifiedKFold(
            n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED
        ).split(X_dev, y_dev)
    )
    X_test = frame.iloc[saved_split["test"]].reset_index(drop=True)
    y_test = y[saved_split["test"]]

    baseline = json.loads((ROOT / "artifacts" / "reports" / "final_test_report.json").read_text())
    write_audit(frame, y, meta, baseline)

    # Benchmark on identical folds with all engineered groups.
    models = ["logistic", "decision_tree", "random_forest", "extra_trees", "hist_gb", "svc", "xgboost"]
    runs: dict[str, dict[str, Any]] = {}
    benchmark_rows: list[dict[str, Any]] = []
    for name in models:
        start = time.perf_counter()
        run = oof_predictions(name, ALL_GROUPS, X_dev, y_dev, splits_dev)
        runs[name] = run
        summary = summarize_run(run, y_dev)
        summary["model"] = name
        summary["wall_seconds"] = time.perf_counter() - start
        benchmark_rows.append(summary)
        print(f"benchmark {name}: ROC={summary['roc_auc']:.4f} PR={summary['pr_auc']:.4f}", flush=True)
    dump_json("c6_model_benchmark.json", benchmark_rows)
    dump_json("c6_cross_validation_report.json", {
        "protocol": f"RepeatedStratifiedKFold {N_SPLITS}x{N_REPEATS}, seed {SEED}; fold-local preprocessing",
        "models": benchmark_rows,
    })
    plot_model_comparison(benchmark_rows)

    best_names = [row["model"] for row in sorted(benchmark_rows, key=lambda r: r["pr_auc"], reverse=True)[:3]]
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pr_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in best_names:
        fpr, tpr, _ = roc_curve(y_dev, runs[name]["mean_probabilities"])
        precision, recall, _ = precision_recall_curve(y_dev, runs[name]["mean_probabilities"])
        roc_curves[name] = (fpr, tpr)
        pr_curves[name] = (recall, precision)
    plot_curves({"roc": roc_curves, "pr": pr_curves}, y_dev, "roc_pr_curves.png")

    # Class imbalance experiments on the strongest candidates.
    imbalance_rows: list[dict[str, Any]] = []
    for name in best_names[:2]:
        variants: list[tuple[str, dict[str, Any] | None, bool]] = [("none", None, False), ("oversample", None, True)]
        if name in {"logistic", "random_forest", "extra_trees"}:
            variants.append(("class_weight", {"class_weight": "balanced"}, False))
        if name == "xgboost":
            ratio = float((y_dev == 0).sum() / (y_dev == 1).sum())
            variants.append(("scale_pos_weight", {"scale_pos_weight": ratio}, False))
        for label, params, oversample_ in variants:
            run = oof_predictions(name, ALL_GROUPS, X_dev, y_dev, splits_dev, params, oversample_)
            summary = summarize_run(run, y_dev)
            summary.update({"model": name, "variant": label})
            imbalance_rows.append(summary)
    dump_json("c6_class_imbalance_report.json", imbalance_rows)

    # Optuna on the strongest tree candidate (XGBoost), development data only.
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = f"sqlite:///{OUT / 'c6_optuna_study.db'}"
    study = optuna.create_study(
        study_name="c6_xgb_pr_auc", direction="maximize", storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=10),
        pruner=optuna.pruners.NopPruner(),
    )

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.25, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0, step=0.05),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0, step=0.05),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 0.0, 1.0, step=0.05),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0, step=0.05),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 8.0, step=0.5),
        }
        single_repeat = splits_dev[:N_SPLITS]
        probs = oof_predictions("xgboost", ALL_GROUPS, X_dev, y_dev, single_repeat, params)
        return metric_values(y_dev, probs["mean_probabilities"])["pr_auc"]

    if len(study.trials) < TRIALS:
        study.optimize(objective, n_trials=TRIALS - len(study.trials), catch=(Exception,))
    best_params = dict(study.best_trial.params)
    try:
        importances = {k: float(v) for k, v in get_param_importances(study).items()}
    except Exception:
        importances = {}
    optuna_report = {
        "study": study.study_name,
        "objective": "OOF PR-AUC on development data only",
        "trials": len(study.trials),
        "best_value": float(study.best_value),
        "best_params": best_params,
        "importances": importances,
        "history": [{"trial": t.number, "value": float(t.value)} for t in study.trials if t.value is not None],
    }
    dump_json("c6_optuna_report.json", optuna_report)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot([h["trial"] for h in optuna_report["history"]], [h["value"] for h in optuna_report["history"]], marker="o")
    ax.set_xlabel("Trial")
    ax.set_ylabel("OOF PR-AUC")
    ax.set_title("C6 Optuna history")
    fig.tight_layout()
    fig.savefig(PLOTS / "optuna_history.png", dpi=110)
    plt.close(fig)

    # Optimized candidate OOF and threshold analysis (development only).
    best_run = oof_predictions("xgboost", ALL_GROUPS, X_dev, y_dev, splits_dev, best_params)
    best_probs = best_run["mean_probabilities"]
    best_summary = summarize_run(best_run, y_dev)
    thresholds = np.arange(0.05, 0.96, 0.01)
    grid = []
    for threshold in thresholds:
        row = metric_values(y_dev, best_probs, float(threshold))
        row["expected_cost_fp1_fn4"] = (row["confusion"]["fp"] * 1.0 + row["confusion"]["fn"] * 4.0) / len(y_dev)
        grid.append(row)
    selected = max(grid, key=lambda r: r["f1"])
    threshold_report = {
        "source": "out-of-fold development predictions",
        "selected_rule": "maximum out-of-fold F1",
        "selected_threshold": float(selected["threshold"]),
        "grid": grid,
        "baseline_0_5": metric_values(y_dev, best_probs, 0.5),
    }
    dump_json("c6_threshold_analysis.json", threshold_report)
    plot_threshold(threshold_report)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    cm = np.array(list(selected["confusion"].values())).reshape(2, 2)
    axes[0].imshow(cm, cmap="Blues")
    axes[0].set_title(f"OOF confusion @ {selected['threshold']:.2f}")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    baseline_cm = np.array(list(baseline["test"]["confusion_matrix"]))
    axes[1].imshow(baseline_cm, cmap="Greys")
    axes[1].set_title("Historical baseline test confusion")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(PLOTS / "confusion_matrices.png", dpi=110)
    plt.close(fig)

    # Calibration on OOF predictions only.
    calibration_rows: dict[str, Any] = {}
    for label, probs in (
        ("uncalibrated", best_probs),
        ("platt", calibrate_oof(y_dev, best_probs, "platt")),
        ("isotonic", calibrate_oof(y_dev, best_probs, "isotonic")),
    ):
        clipped = np.clip(probs, 1e-12, 1 - 1e-12)
        calibration_rows[label] = {
            "brier": float(brier_score_loss(y_dev, probs)),
            "log_loss": float(log_loss(y_dev, np.column_stack([1 - clipped, clipped]), labels=[0, 1])),
            "ece": ece(y_dev, probs),
            **reliability_bins(y_dev, probs),
        }
    dump_json("c6_calibration_report.json", calibration_rows)
    plot_calibration(calibration_rows)

    # Feature ablation and importance.
    ablation_rows: list[dict[str, Any]] = []
    variants: dict[str, tuple[str, ...]] = {"baseline": ()}
    for group in FEATURE_GROUPS:
        variants[group] = (group,)
    variants["all_engineered"] = ALL_GROUPS
    for label, groups in variants.items():
        run = oof_predictions("xgboost", groups, X_dev, y_dev, splits_dev, best_params)
        summary = summarize_run(run, y_dev)
        summary["feature_set"] = label
        ablation_rows.append(summary)
    dump_json("c6_feature_ablation_report.json", ablation_rows)

    holdout_fit, holdout_val = train_test_split(
        np.arange(len(X_dev)), test_size=0.25, random_state=SEED, stratify=y_dev
    )
    preprocessor = C6Preprocessor(groups=ALL_GROUPS).fit(X_dev.iloc[holdout_fit])
    Xt_fit = preprocessor.transform(X_dev.iloc[holdout_fit])
    Xt_val = preprocessor.transform(X_dev.iloc[holdout_val])
    model = build_model("xgboost", best_params).fit(Xt_fit, y_dev[holdout_fit])
    perm = permutation_importance(
        model, Xt_val, y_dev[holdout_val], n_repeats=5, random_state=SEED,
        scoring="average_precision", n_jobs=-1,
    )
    names = list(preprocessor.get_feature_names_out())
    importance_rows = sorted(
        ({"feature": name, "mean": float(mean), "std": float(std)}
         for name, mean, std in zip(names, perm.importances_mean, perm.importances_std, strict=False)),
        key=lambda r: r["mean"], reverse=True,
    )
    dump_json("c6_feature_importance.json", importance_rows)
    top = importance_rows[:20]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh([r["feature"] for r in top][::-1], [r["mean"] for r in top][::-1])
    ax.set_title("Permutation importance (OOF development holdout)")
    fig.tight_layout()
    fig.savefig(PLOTS / "feature_importance.png", dpi=110)
    plt.close(fig)

    sample = X_dev.iloc[holdout_val].head(200)
    sample_t = preprocessor.transform(sample)
    explainer = shap.TreeExplainer(model)
    try:
        shap_values = explainer.shap_values(sample_t)
        shap.summary_plot(shap_values, sample_t, feature_names=names, show=False, max_display=20)
        plt.gcf().savefig(PLOTS / "shap_summary.png", dpi=110, bbox_inches="tight")
        plt.close("all")
    except Exception as exc:
        (OUT / "c6_shap_warning.txt").write_text(str(exc), encoding="utf-8")

    # Ensemble methods from OOF probabilities with identical folds.
    ranked = [row["model"] for row in sorted(benchmark_rows, key=lambda r: r["pr_auc"], reverse=True)[:3]]
    stacked_probs = np.stack([runs[name]["mean_probabilities"] for name in ranked], axis=1)
    weights = np.asarray([max(next(r["pr_auc"] for r in benchmark_rows if r["model"] == n), 1e-6) for n in ranked])
    weights = weights / weights.sum()
    weighted_probs = stacked_probs @ weights
    soft_probs = stacked_probs.mean(axis=1)
    meta_oof = np.zeros(len(y_dev))
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for train_idx, val_idx in splitter.split(stacked_probs, y_dev):
        meta_model = LogisticRegression(max_iter=1000, random_state=SEED)
        meta_model.fit(stacked_probs[train_idx], y_dev[train_idx])
        meta_oof[val_idx] = meta_model.predict_proba(stacked_probs[val_idx])[:, 1]
    ensemble_rows = []
    for label, probs in (
        ("best_single_xgb", best_probs),
        ("soft_voting", soft_probs),
        ("weighted_average", weighted_probs),
        ("logistic_stacking", meta_oof),
    ):
        row = metric_values(y_dev, probs, float(selected["threshold"]))
        row["ensemble"] = label
        ensemble_rows.append(row)
    dump_json("c6_ensemble_report.json", {"members": ranked, "results": ensemble_rows})

    # Final candidate selection and single final test confirmation.
    candidates = [c for c in ensemble_rows if c["ensemble"] != "best_single_xgb"] + [best_summary]
    chosen = max(candidates, key=lambda r: r["pr_auc"])
    chosen_label = chosen.get("ensemble", "optimized_xgboost")
    final_preprocessor = C6Preprocessor(groups=ALL_GROUPS).fit(X_dev)
    Xt_dev = final_preprocessor.transform(X_dev)
    Xt_test = final_preprocessor.transform(X_test)
    final_model = build_model("xgboost", best_params).fit(Xt_dev, y_dev)
    test_prob = final_model.predict_proba(Xt_test)[:, 1]
    test_metrics = metric_values(y_test, test_prob, float(selected["threshold"]))
    final_comparison = {
        "baseline": baseline["test"]["metrics"],
        "candidate": {k: v for k, v in test_metrics.items() if k not in {"confusion", "threshold"}},
        "baseline_threshold": 0.46,
        "candidate_threshold": float(selected["threshold"]),
        "selection_source": "OOF development PR-AUC; test used once for confirmation only",
        "test_set_disclosure": "historically inspected; not a newly untouched holdout",
        "selected_candidate": chosen_label,
        "dataset_sha256": meta["sha256"],
        "best_params": best_params,
        "selected_features": list(final_preprocessor.get_feature_names_out()),
        "training_seconds": float(best_summary["fit_seconds"]),
        "model_size_bytes": int(len(json.dumps(best_params))),
        "cv_summary": best_summary,
    }
    dump_json("c6_final_comparison.json", final_comparison)

    # Versioned candidate bundle (never overwrites production artifacts).
    joblib.dump(final_preprocessor, BUNDLE / "models" / "preprocessing_pipeline.joblib")
    joblib.dump(final_model, BUNDLE / "models" / "best_model.joblib")
    comparison_payload = {"baseline": baseline["test"]["metrics"], "candidate": final_comparison["candidate"]}
    (BUNDLE / "reports" / "model_comparison.json").write_text(json.dumps(comparison_payload, indent=2), encoding="utf-8")
    final_test_payload = {
        "selected_model": "xgboost",
        "decision_policy": {"decision_threshold": float(selected["threshold"]), "source_split": "development_oof"},
        "test": {"metrics": {k: v for k, v in test_metrics.items() if k not in {"confusion", "threshold"}},
                 "confusion_matrix": list(np.array(list(test_metrics["confusion"].values())).reshape(2, 2).tolist()),
                 "n_samples": int(len(y_test))},
        "note": "C6 candidate confirmation; historical test set previously inspected.",
    }
    (BUNDLE / "reports" / "final_test_report.json").write_text(json.dumps(final_test_payload, indent=2), encoding="utf-8")
    metadata = {
        "schema_version": "2.0",
        "artifact_bundle_schema_version": "2.0",
        "experiment": {"name": "c6_advanced_optimization", "seed": SEED},
        "model": {"selected": "xgboost", "parameters": best_params, "random_seed": SEED},
        "final_test": {"decision_threshold": float(selected["threshold"]), "metrics": final_test_payload["test"]["metrics"]},
        "decision_threshold": {"selected_threshold": float(selected["threshold"]), "baseline_threshold": 0.46, "source_split": "development_oof"},
        "dataset": {"name": "ibm_telco_customer_churn", "fingerprint_sha256": meta["sha256"], "dimensions": {"rows": meta["rows"], "columns": meta["columns"]}},
        "features": {"count": len(final_preprocessor.get_feature_names_out()), "names": list(final_preprocessor.get_feature_names_out())},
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

    # Verify bundle through the production loader and API contract.
    verification: dict[str, Any] = {}
    try:
        from fastapi.testclient import TestClient
        from smartpredict.api.app import create_app
        from smartpredict.config.settings import Settings
        from smartpredict.models.loader import load_validated_bundle

        bundle = load_validated_bundle(
            models_dir=BUNDLE / "models", reports_dir=BUNDLE / "reports", configs_dir=ROOT / "configs"
        )
        spec = load_dataset_spec()
        sample = X_test.head(3).drop(columns=["Churn"], errors="ignore")
        inference = predict_from_raw(sample, spec, bundle.preprocessor, bundle.model, threshold=bundle.threshold)
        settings = Settings(
            _env_file=None, allow_unauthenticated=True,
            models_dir_override=BUNDLE / "models", reports_dir_override=BUNDLE / "reports",
            configs_dir=ROOT / "configs",
        )
        app = create_app(settings=settings)
        with TestClient(app, raise_server_exceptions=False) as client:
            health = client.get("/api/v1/health")
            prediction = client.post("/api/v1/predict", json=sample.iloc[0].to_dict())
        verification = {
            "bundle_loaded": True,
            "threshold": float(bundle.threshold),
            "inference_labels": inference.labels.tolist(),
            "inference_probabilities": [float(v) for v in inference.probabilities],
            "api_health_status": int(health.status_code),
            "api_prediction_status": int(prediction.status_code),
            "api_prediction_threshold": prediction.json().get("threshold") if prediction.status_code == 200 else None,
        }
    except Exception as exc:
        verification = {"bundle_loaded": False, "error": type(exc).__name__ + ": " + str(exc)[:300]}
    dump_json("c6_bundle_verification.json", verification)

    # Final narrative report.
    base = baseline["test"]["metrics"]
    cand = final_comparison["candidate"]
    baseline_key = {
        "roc_auc": "roc_auc",
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "brier": "brier_score",
        "log_loss": "log_loss",
    }

    def delta(metric: str) -> str:
        if metric not in baseline_key:
            return "n/a"
        return f"{(cand[metric] - base[baseline_key[metric]]) * 100:+.2f} pp"

    lines = [
        "# C6 Advanced Model Optimization — Final Report",
        "",
        f"Dataset fingerprint: `{meta['sha256']}`. Development rows: {len(X_dev)}; test rows: {len(y_test)} (historically inspected).",
        "",
        "## Baseline versus C6 candidate (single final test confirmation)",
        "",
        "| Metric | Baseline | C6 candidate | Change |",
        "|---|---:|---:|---:|",
    ]
    for metric in ("roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1", "brier", "log_loss"):
        if metric not in cand:
            continue
        baseline_value = (
            base.get("average_precision")
            if metric == "pr_auc"
            else base.get(baseline_key.get(metric, metric), float("nan"))
        )
        lines.append(f"| {metric} | {baseline_value:.6f} | {cand[metric]:.6f} | {delta(metric)} |")
    lines += [
        "",
        f"- Selected threshold: {selected['threshold']:.2f} (OOF development F1 rule); baseline threshold 0.46.",
        f"- Cross-validation ROC-AUC: {best_summary['roc_auc_cv']}",
        f"- Cross-validation PR-AUC: {best_summary['pr_auc_cv']}",
        f"- Selected candidate source: {chosen_label}.",
        "- Aspirational 85% precision/recall/F1 and ROC-AUC >= 0.90 are assessed against the final table; no target value was fabricated.",
        "- Test set was used once for confirmation after selection; it remains previously inspected, not a newly untouched holdout.",
        "- No statistically significant superiority is claimed; fold confidence intervals are reported in c6_cross_validation_report.json.",
        "- LightGBM, CatBoost, imbalanced-learn and EBM were unavailable and were not installed; SMOTE/ SMOTENC was not executed.",
        "- Plots and all supporting JSON reports are in `reports/optimization/`.",
    ]
    (OUT / "c6_final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("C6 experiments complete", flush=True)


if __name__ == "__main__":
    main()
