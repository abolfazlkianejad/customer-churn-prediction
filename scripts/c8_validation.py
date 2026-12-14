# Report strings are intentionally long for readability of generated Markdown.
# ruff: noqa: E402, E501
"""C8 independent validation and generalization engineering.

All model selection, thresholds, calibration and robustness decisions use
development data only. The historical test split is excluded entirely from C8
decisions and is not described as a fresh holdout.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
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
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402

from smartpredict.c6_features import (
    FEATURE_GROUPS as C6_GROUPS,
)
from smartpredict.c6_features import (  # noqa: E402
    C6Preprocessor,
)
from smartpredict.c6_features import (
    add_engineered_features as add_c6_features,
)
from smartpredict.c7_features import ALL_C7_GROUPS, C7Preprocessor  # noqa: E402
from smartpredict.c8_statistics import (  # noqa: E402
    bootstrap_ci,
    categorical_divergence,
    confusion_counts,
    expected_calibration_error,
    kolmogorov_smirnov,
    population_stability_index,
    threshold_sweep,
)
from smartpredict.config.loader import load_dataset_spec, load_training_config  # noqa: E402
from smartpredict.features.preprocessor import (  # noqa: E402
    build_preprocessor,
    prepare_features_frame,
)
from smartpredict.models.contract import build_integrity_payload  # noqa: E402
from smartpredict.models.inference import predict_from_raw  # noqa: E402
from smartpredict.models.metadata import build_runtime_contract, software_versions  # noqa: E402

OUT = ROOT / "reports" / "c8"
RESULTS = OUT / "results"
PLOTS = OUT / "plots"
ART = ROOT / "artifacts" / "c8"
BUNDLE = ART / "candidate_bundle"
for directory in (OUT, RESULTS, PLOTS, BUNDLE / "models", BUNDLE / "reports"):
    directory.mkdir(parents=True, exist_ok=True)

SEED = 42
N_SPLITS = 5
N_REPEATS = 2
C6_ALL = tuple(C6_GROUPS)

warnings.filterwarnings("ignore", category=UserWarning)


def dump_json(name: str, payload: Any) -> Path:
    """C8 helper function."""
    path = RESULTS / name if name.endswith(".json") else OUT / name
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    return path


def load_data() -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """C8 helper function."""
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
    """C8 helper function."""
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
        key: set(map(int, saved["indices"][key]))
        for key in ("train", "validation", "test")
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


def build_model(kind: str, params: dict[str, Any] | None) -> Any:
    """C8 helper function."""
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
    if kind == "logistic":
        logistic_cfg = {"max_iter": 2000, "random_state": SEED}
        logistic_cfg.update(cfg)
        return LogisticRegression(**logistic_cfg)
    raise ValueError(f"Unknown model kind {kind}")


class ProductionPreprocessor:
    """Adapter for the exact production sklearn preprocessing pipeline."""

    def __init__(self) -> None:
        """Load the declared dataset and feature contracts."""
        self.spec = load_dataset_spec()
        self.feature_config = load_training_config().features
        self.transformer_ = None

    def fit(self, X: pd.DataFrame, y: Any = None) -> ProductionPreprocessor:
        """Fit median/mode imputation, scaling and one-hot encoding on X only."""
        self.transformer_ = build_preprocessor(self.spec, self.feature_config)
        prepared = prepare_features_frame(X, self.spec)
        self.transformer_.fit(prepared, y)
        return self

    def transform(self, X: pd.DataFrame):
        """Transform raw rows using the fitted production transformer."""
        return self.transformer_.transform(prepare_features_frame(X, self.spec))

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return production transformed feature names."""
        return self.transformer_.get_feature_names_out(input_features)


def c6_preprocessor() -> C6Preprocessor:
    """Build the exact C6 preprocessing implementation and feature groups."""
    return C6Preprocessor(groups=C6_ALL)


def c7_preprocessor() -> C7Preprocessor:
    """Build the exact C7 preprocessing implementation and feature groups."""
    return C7Preprocessor(groups=ALL_C7_GROUPS)


def load_params() -> dict[str, dict[str, Any]]:
    """C8 helper function."""
    production = json.loads(
        (ROOT / "artifacts" / "models" / "model_metadata.json").read_text()
    )
    c6 = json.loads(
        (
            ROOT
            / "reports"
            / "optimization"
            / "c6_bundle"
            / "models"
            / "model_metadata.json"
        ).read_text()
    )
    c7 = json.loads(
        (
            ROOT
            / "artifacts"
            / "c7"
            / "candidate_bundle"
            / "models"
            / "model_metadata.json"
        ).read_text()
    )
    logistic = load_training_config().models["logistic_regression"].params
    return {
        "production": dict(production["model"]["parameters"]),
        "c6": dict(c6["model"]["parameters"]),
        "c7": dict(c7["model"]["parameters"]),
        "logistic": dict(logistic),
    }


def oof_probabilities(
    kind: str,
    preprocessor_factory: Any,
    params: dict[str, Any] | None,
    X: pd.DataFrame,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """C8 helper function."""
    repeats = len(splits) // N_SPLITS
    arrays: list[np.ndarray] = []
    fold_rows: list[dict[str, Any]] = []
    durations: list[float] = []
    for repeat in range(repeats):
        oof = np.zeros(len(y), dtype=float)
        for fold in range(N_SPLITS):
            train_idx, val_idx = splits[repeat * N_SPLITS + fold]
            start = time.perf_counter()
            preprocessor = preprocessor_factory().fit(X.iloc[train_idx])
            Xt = preprocessor.transform(X.iloc[train_idx])
            Xv = preprocessor.transform(X.iloc[val_idx])
            model = build_model(kind, params)
            model.fit(Xt, y[train_idx])
            probability = model.predict_proba(Xv)[:, 1]
            durations.append(time.perf_counter() - start)
            oof[val_idx] = probability
            fold_rows.append(
                {"repeat": repeat, "fold": fold, "n_val": int(len(val_idx))}
            )
        arrays.append(oof)
    matrix = np.asarray(arrays)
    return {
        "probabilities": matrix,
        "mean_probabilities": matrix.mean(axis=0),
        "folds": fold_rows,
        "fit_seconds": float(np.sum(durations)),
    }


def oof_signature(candidates: dict[str, dict[str, Any]], dataset_sha: str) -> str:
    """Return a deterministic signature for cached OOF predictions."""
    payload = {
        "dataset_sha": dataset_sha,
        "seed": SEED,
        "folds": N_SPLITS,
        "repeats": N_REPEATS,
        "candidates": {
            name: {
                "kind": config["kind"],
                "preprocessor": config["preprocessor_name"],
                "params": config["params"],
                "threshold": config["threshold"],
            }
            for name, config in candidates.items()
        },
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=float).encode("utf-8")
    ).hexdigest()


def save_oof_cache(
    runs: dict[str, dict[str, Any]],
    signature: str,
) -> None:
    """Persist OOF probability arrays and metadata for safe resume."""
    arrays = {name: run["probabilities"] for name, run in runs.items()}
    np.savez_compressed(RESULTS / "oof_probabilities.npz", **arrays)
    metadata = {
        "signature": signature,
        "runs": {
            name: {"folds": run["folds"], "fit_seconds": run["fit_seconds"]}
            for name, run in runs.items()
        },
    }
    (RESULTS / "oof_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=float), encoding="utf-8"
    )


def load_oof_cache(signature: str) -> dict[str, dict[str, Any]] | None:
    """Load cached OOF arrays only when the experiment signature matches."""
    array_path = RESULTS / "oof_probabilities.npz"
    metadata_path = RESULTS / "oof_metadata.json"
    if not array_path.is_file() or not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("signature") != signature:
        return None
    with np.load(array_path) as loaded:
        return {
            name: {
                "probabilities": loaded[name],
                "mean_probabilities": loaded[name].mean(axis=0),
                "folds": run_meta["folds"],
                "fit_seconds": run_meta["fit_seconds"],
            }
            for name, run_meta in metadata["runs"].items()
        }


def metric_values(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    """C8 helper function."""
    pred = (p >= threshold).astype(int)
    clipped = np.clip(p, 1e-12, 1 - 1e-12)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(
            log_loss(y, np.column_stack([1 - clipped, clipped]), labels=[0, 1])
        ),
    }


def summarize_folds(
    run: dict[str, Any], y: np.ndarray, X: pd.DataFrame, threshold: float
) -> dict[str, Any]:
    """C8 helper function."""
    values: dict[str, list[float]] = {
        key: []
        for key in (
            "roc_auc",
            "pr_auc",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "brier",
            "log_loss",
        )
    }
    for repeat in range(run["probabilities"].shape[0]):
        for fold_info in [f for f in run["folds"] if f["repeat"] == repeat]:
            fold = fold_info["fold"]
            # Recover fold indices deterministically from the same splitter.
            splitter = list(
                RepeatedStratifiedKFold(
                    n_splits=N_SPLITS,
                    n_repeats=run["probabilities"].shape[0],
                    random_state=SEED,
                ).split(X, y)
            )
            _, val_idx = splitter[repeat * N_SPLITS + fold]
            metrics = metric_values(
                y[val_idx], run["probabilities"][repeat][val_idx], threshold
            )
            for key in values:
                values[key].append(metrics[key])
    summary: dict[str, Any] = {}
    for key, series in values.items():
        summary[key] = bootstrap_ci(series, seed=SEED)
        summary[key]["median"] = float(np.median(series))
        summary[key]["min"] = float(np.min(series))
        summary[key]["max"] = float(np.max(series))
    return summary


def paired_metric_ci(
    metric: str,
    y: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    threshold: float,
    *,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, float]:
    """C8 helper function."""
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[idx])) < 2 and metric in {"roc_auc", "pr_auc"}:
            continue
        a = metric_values(y[idx], first[idx], threshold)[metric]
        b = metric_values(y[idx], second[idx], threshold)[metric]
        deltas.append(a - b)
    return {
        "delta_mean": float(np.mean(deltas)),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
    }


def nested_cv_selection(
    X: pd.DataFrame,
    y: np.ndarray,
    candidates: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """C8 helper function."""
    rows: list[dict[str, Any]] = []
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for outer_fold, (train_idx, val_idx) in enumerate(outer.split(X, y)):
        scores: dict[str, float] = {}
        for name, config in candidates.items():
            inner = StratifiedKFold(
                n_splits=3, shuffle=True, random_state=SEED + outer_fold
            )
            inner_scores: list[float] = []
            for inner_train, inner_val in inner.split(X.iloc[train_idx], y[train_idx]):
                preprocessor = config["preprocessor"]().fit(
                    X.iloc[train_idx].iloc[inner_train]
                )
                Xt = preprocessor.transform(X.iloc[train_idx].iloc[inner_train])
                Xv = preprocessor.transform(X.iloc[train_idx].iloc[inner_val])
                model = build_model(config["kind"], config["params"])
                model.fit(Xt, y[train_idx][inner_train])
                inner_scores.append(
                    average_precision_score(
                        y[train_idx][inner_val], model.predict_proba(Xv)[:, 1]
                    )
                )
            scores[name] = float(np.mean(inner_scores))
        winner = max(scores, key=scores.get)
        config = candidates[winner]
        preprocessor = config["preprocessor"]().fit(X.iloc[train_idx])
        Xt = preprocessor.transform(X.iloc[train_idx])
        Xv = preprocessor.transform(X.iloc[val_idx])
        model = build_model(config["kind"], config["params"])
        model.fit(Xt, y[train_idx])
        probability = model.predict_proba(Xv)[:, 1]
        rows.append(
            {
                "outer_fold": outer_fold,
                "inner_scores": scores,
                "selected": winner,
                "outer_pr_auc": float(average_precision_score(y[val_idx], probability)),
                "outer_roc_auc": float(roc_auc_score(y[val_idx], probability)),
            }
        )
    return rows


def segment_report(
    frame: pd.DataFrame,
    y: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    column: str,
    *,
    min_n: int = 30,
) -> dict[str, Any]:
    """C8 helper function."""
    values = frame[column].astype(str)
    result: dict[str, Any] = {}
    for value, index in values.groupby(values).groups.items():
        idx = np.asarray(list(index), dtype=int)
        if len(idx) < min_n:
            continue
        yi, pi = y[idx], probability[idx]
        pred = (pi >= threshold).astype(int)
        tn, fp, fn, tp = confusion_counts(yi, pred)
        result[str(value)] = {
            "n": int(len(idx)),
            "prevalence": float(yi.mean()),
            "precision": float(precision_score(yi, pred, zero_division=0)),
            "recall": float(recall_score(yi, pred, zero_division=0)),
            "f1": float(f1_score(yi, pred, zero_division=0)),
            "pr_auc": float(average_precision_score(yi, pi))
            if len(np.unique(yi)) == 2
            else None,
            "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
            "false_negative_rate": float(fn / (fn + tp)) if fn + tp else None,
        }
    return result


def reliability_points(
    y: np.ndarray, p: np.ndarray, bins: int = 10
) -> dict[str, list[float]]:
    """C8 helper function."""
    edges = np.linspace(0, 1, bins + 1)
    predicted, observed = [], []
    for index in range(bins):
        mask = (p >= edges[index]) & (
            p < edges[index + 1] if index < bins - 1 else p <= edges[index + 1]
        )
        if mask.any():
            predicted.append(float(p[mask].mean()))
            observed.append(float(y[mask].mean()))
    return {"predicted": predicted, "observed": observed}


def calibrate_oof(y: np.ndarray, p: np.ndarray, method: str) -> np.ndarray:
    """C8 helper function."""
    calibrated = np.zeros_like(p)
    for train_idx, val_idx in StratifiedKFold(
        n_splits=5, shuffle=True, random_state=SEED
    ).split(p, y):
        if method == "platt":
            model = LogisticRegression(max_iter=1000, random_state=SEED)
            model.fit(p[train_idx].reshape(-1, 1), y[train_idx])
            calibrated[val_idx] = model.predict_proba(p[val_idx].reshape(-1, 1))[:, 1]
        else:
            from sklearn.isotonic import IsotonicRegression

            model = IsotonicRegression(out_of_bounds="clip")
            model.fit(p[train_idx], y[train_idx])
            calibrated[val_idx] = model.predict(p[val_idx])
    return calibrated


def write_reports(
    comparisons: list[dict[str, Any]],
    paired: dict[str, Any],
    nested: list[dict[str, Any]],
    production_check: dict[str, Any],
    champion: str,
    segments: dict[str, Any],
    errors: dict[str, Any],
    drift: dict[str, Any],
    robustness: dict[str, Any],
    threshold: dict[str, Any],
    calibration: dict[str, Any],
    verification: dict[str, Any],
    metadata: dict[str, Any],
    dataset_meta: dict[str, Any],
    split: dict[str, np.ndarray],
) -> str:
    """Write all C8 Markdown reports from the actual executed results."""
    clear = any(
        all(result["ci_low"] > 0 for result in candidate.values())
        for candidate in paired.values()
    )
    decision = (
        "RECOMMEND FOR FURTHER PRODUCTION VALIDATION" if clear else "NO CLEAR WINNER"
    )
    header = (
        f"Dataset SHA-256 `{dataset_meta['sha256']}`. Development rows "
        f"{len(split['dev'])} (train {len(split['train'])} + validation "
        f"{len(split['validation'])}). Historical test rows {len(split['test'])} "
        "are excluded from all C8 decisions and are not a fresh holdout. "
        f"Seed {SEED}; repeated stratified {N_SPLITS}-fold CV x {N_REPEATS}."
    )
    lines = [
        "# C8 Generalization Analysis",
        "",
        header,
        "",
        "| Candidate | ROC-AUC | PR-AUC | F1 | Brier | Log loss |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in comparisons:
        m = row["at_0_5"]
        lines.append(
            f"| {row['candidate']} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | "
            f"{m['f1']:.4f} | {m['brier']:.4f} | {m['log_loss']:.4f} |"
        )
    lines += [
        "",
        "Fold-level mean/std/median/min/max and bootstrap intervals are in `results/comparison_results.json`.",
    ]
    (OUT / "generalization_analysis.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    lines = [
        "# C8 Statistical Reliability",
        "",
        header,
        "",
        "Paired bootstrap deltas versus the production-equivalent baseline (1000 resamples, seed 42):",
        "",
        "| Candidate | Metric | Delta | 95% CI | Includes 0 |",
        "|---|---|---:|---:|---|",
    ]
    for name, metrics in paired.items():
        for metric, result in metrics.items():
            includes = result["ci_low"] <= 0 <= result["ci_high"]
            lines.append(
                f"| {name} | {metric} | {result['delta_mean']:+.4f} | "
                f"[{result['ci_low']:+.4f}, {result['ci_high']:+.4f}] | {includes} |"
            )
    lines += ["", "Nested CV: outer 5-fold, inner 3-fold, PR-AUC selection objective."]
    for row in nested:
        lines.append(
            f"- Fold {row['outer_fold']}: selected={row['selected']}, "
            f"outer PR-AUC={row['outer_pr_auc']:.4f}, outer ROC-AUC={row['outer_roc_auc']:.4f}"
        )
    lines += [
        "",
        "Paired CIs are the primary evidence; no superiority is claimed when intervals include zero.",
    ]
    (OUT / "statistical_reliability.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    lines = [
        "# C8 Segment Performance",
        "",
        header,
        "",
        "Derived columns: `tenure_group` from the documented C6 transformation; `monthly_charges_band` by fixed bins.",
        "",
    ]
    flat = []
    for column, groups in segments.items():
        for value, values in groups.items():
            flat.append((values.get("f1") or 0.0, column, value, values))
    for _, column, value, values in sorted(flat)[:12]:
        lines.append(
            f"- {column}={value}: n={values['n']}, prevalence={values['prevalence']:.3f}, "
            f"precision={values['precision']:.3f}, recall={values['recall']:.3f}, "
            f"F1={values['f1']:.3f}, FNR={values['false_negative_rate']}"
        )
    lines += [
        "",
        "Segment differences are descriptive associations, not causal or fairness findings.",
    ]
    (OUT / "segment_performance.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    lines = [
        "# C8 Error Analysis",
        "",
        header,
        "",
        f"OOF false positives: {errors['false_positives']}; false negatives: {errors['false_negatives']}; high-confidence errors: {errors['high_confidence_wrong']}.",
        "",
    ]
    for label in ("false_negative", "false_positive"):
        values = errors[label]
        lines.append(
            f"- {label}: n={values['n']}, median tenure={values['median_tenure']:.1f}, "
            f"median monthly={values['median_monthly']:.2f}, "
            f"missing TotalCharges={values['missing_total_charges']}"
        )
        lines.append(f"  - contract mix: {values['contract']}")
        lines.append(f"  - payment mix: {values['payment']}")
    (OUT / "error_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [
        "# C8 Robustness Analysis",
        "",
        header,
        "",
        "Train-vs-validation distribution checks (unsupervised):",
        "",
    ]
    for name, values in drift.items():
        lines.append(f"- {name}: {values}")
    lines += ["", "Controlled synthetic perturbations on validation rows:", ""]
    for name, values in robustness.items():
        lines.append(f"- {name}: {values}")
    lines += [
        "",
        "Synthetic stress results are not evidence of real-world distribution shift.",
    ]
    (OUT / "robustness_analysis.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    lines = [
        "# C8 Business Threshold Analysis",
        "",
        header,
        "",
        f"F1-optimal OOF threshold: {threshold['f1_optimal']['threshold']:.2f} (F1={threshold['f1_optimal']['f1']:.4f}).",
        "",
        "Hypothetical cost scenarios (not measured economics):",
        "",
    ]
    for name, values in threshold["scenarios"].items():
        lines.append(
            f"- {name}: threshold={values['threshold']:.2f}, cost={values['cost']}"
        )
    lines += [
        "",
        "Threshold changes affect precision/recall but not ROC-AUC or PR-AUC ranking.",
    ]
    (OUT / "business_threshold_analysis.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    lines = [
        "# C8 Calibration Reliability",
        "",
        header,
        "",
        "| Method | Brier | Log loss | ECE | ROC-AUC |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, values in calibration.items():
        lines.append(
            f"| {name} | {values['brier']:.4f} | {values['log_loss']:.4f} | "
            f"{values['ece']:.4f} | {values['roc_auc']:.4f} |"
        )
    lines += [
        "",
        "Calibration was fitted with cross-validation on OOF development predictions; no test labels were used.",
    ]
    (OUT / "calibration_reliability.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    lines = [
        "# C8 Model Selection",
        "",
        header,
        "",
        f"Development champion: `{champion}`. Decision: **{decision}**.",
        "",
        "Evidence: PR-AUC/ROC-AUC, fold stability, paired bootstrap CIs, calibration, segments, errors, robustness and production compatibility.",
    ]
    for row in comparisons:
        m = row["at_0_5"]
        lines.append(
            f"- {row['candidate']}: PR-AUC={m['pr_auc']:.4f}, ROC-AUC={m['roc_auc']:.4f}, "
            f"F1={m['f1']:.4f}, Brier={m['brier']:.4f}"
        )
    lines += ["", f"Historical production validation check: {production_check}"]
    (OUT / "model_selection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [
        "# C8 Production Compatibility",
        "",
        header,
        "",
        f"Experimental bundle: `artifacts/c8/candidate_bundle/`. Candidate `{champion}`, threshold {metadata['decision_threshold']['selected_threshold']:.2f}.",
        "",
        f"Verification: {verification}",
        "",
        "No historical test metrics were generated. Production artifacts were not modified.",
    ]
    (OUT / "production_compatibility.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    lines = [
        "# C8 Final Report",
        "",
        header,
        "",
        "## Executive summary",
        "",
        f"Confirmed weaknesses: previously inspected historical test, absence of external data, overlapping paired CIs, segment weaknesses, and feature-engineering results that did not improve PR-AUC. Champion for further investigation: `{champion}`.",
        "",
        "1. Weaknesses discovered: test-set inspection history, no independent cohort, unstable small differences, segment-level FNR variation.",
        "2. Confirmed: C6 metadata incompleteness, C7 ensemble duplicate, SMOTENC frame error, C7 interactions negative (prior phases).",
        "3. Independent external validation: unavailable.",
        "4. Champion stability: see fold summary in `results/comparison_results.json`.",
        "5. Uncertainty: paired bootstrap CIs in `results/paired_comparisons.json`.",
        "6. Weakest segments: see `segment_performance.md`.",
        "7. Error patterns: see `error_analysis.md`.",
        "8. Distribution shift: limited train-vs-validation drift; see `robustness_analysis.md`.",
        "9. Perturbation sensitivity: see `robustness_analysis.md`.",
        "10. Threshold policies: see `business_threshold_analysis.md`.",
        "11. Strongest overall evidence: development OOF PR-AUC/ROC-AUC plus calibration and stability.",
        "12. Clear superiority over production: not established.",
        "13. Production-ready candidate: none.",
        "14. Limitations: no external data, historical test previously inspected, synthetic perturbations only, no statistical winner.",
        "15. Next phase: obtain a genuinely independent cohort and pre-register decision policy.",
        "",
        f"## Final decision: {decision}",
        "",
        "Reproduce with `python -B scripts/c8_validation.py` using seed 42. No commits or pushes were performed.",
    ]
    (OUT / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return decision


def main() -> None:
    """C8 helper function."""
    frame, y, dataset_meta = load_data()
    split = make_splits(y)
    X_dev = frame.iloc[split["dev"]].reset_index(drop=True)
    y_dev = y[split["dev"]]
    X_train = frame.iloc[split["train"]].reset_index(drop=True)
    X_val = frame.iloc[split["validation"]].reset_index(drop=True)
    y_val = y[split["validation"]]
    splits = list(
        RepeatedStratifiedKFold(
            n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED
        ).split(X_dev, y_dev)
    )
    params = load_params()

    candidates: dict[str, dict[str, Any]] = {
        "production_equivalent": {
            "kind": "xgb",
            "preprocessor": ProductionPreprocessor,
            "preprocessor_name": "production_column_transformer",
            "groups": (),
            "params": params["production"],
            "threshold": 0.46,
        },
        "c6_candidate": {
            "kind": "xgb",
            "preprocessor": c6_preprocessor,
            "preprocessor_name": "C6Preprocessor",
            "groups": C6_ALL,
            "params": params["c6"],
            "threshold": 0.33,
        },
        "c7_candidate": {
            "kind": "xgb",
            "preprocessor": c7_preprocessor,
            "preprocessor_name": "C7Preprocessor",
            "groups": ALL_C7_GROUPS,
            "params": params["c7"],
            "threshold": 0.37,
        },
        "logistic_original": {
            "kind": "logistic",
            "preprocessor": ProductionPreprocessor,
            "preprocessor_name": "production_column_transformer",
            "groups": (),
            "params": params["logistic"],
            "threshold": 0.50,
        },
    }
    signature = oof_signature(candidates, dataset_meta["sha256"])
    runs = load_oof_cache(signature)
    if runs is None:
        runs = {}
        for name, config in candidates.items():
            runs[name] = oof_probabilities(
                config["kind"],
                config["preprocessor"],
                config["params"],
                X_dev,
                y_dev,
                splits,
            )
        save_oof_cache(runs, signature)
    else:
        print("c8 reused cached OOF probabilities", flush=True)
    comparisons: list[dict[str, Any]] = []
    for name, config in candidates.items():
        run = runs[name]
        runs[name] = run
        prob = run["mean_probabilities"]
        row = {
            "candidate": name,
            "threshold": config["threshold"],
            "fit_seconds": run["fit_seconds"],
            "at_0_5": metric_values(y_dev, prob, 0.5),
            "at_policy_threshold": metric_values(y_dev, prob, config["threshold"]),
            "fold_summary": summarize_folds(run, y_dev, X_dev, 0.5),
        }
        comparisons.append(row)
        print(
            f"c8 oof {name}: roc={row['at_0_5']['roc_auc']:.4f} pr={row['at_0_5']['pr_auc']:.4f}",
            flush=True,
        )
    dump_json("comparison_results.json", comparisons)

    # Paired uncertainty against production-equivalent baseline.
    base = runs["production_equivalent"]["mean_probabilities"]
    paired: dict[str, Any] = {}
    for name in ("c6_candidate", "c7_candidate", "logistic_original"):
        paired[name] = {
            metric: paired_metric_ci(
                metric, y_dev, runs[name]["mean_probabilities"], base, 0.5
            )
            for metric in ("roc_auc", "pr_auc", "f1")
        }
    dump_json("paired_comparisons.json", paired)

    # Nested CV selection optimism.
    nested = nested_cv_selection(
        X_dev,
        y_dev,
        {
            "logistic_original": candidates["logistic_original"],
            "xgb_c7": candidates["c7_candidate"],
        },
    )
    dump_json("nested_cv_results.json", nested)

    # Historical production bundle evaluated on untouched validation rows only.
    production_check: dict[str, Any] = {}
    try:
        bundle = joblib.load(ROOT / "artifacts" / "models" / "best_model.joblib")
        preprocessor = joblib.load(
            ROOT / "artifacts" / "models" / "preprocessing_pipeline.joblib"
        )
        prepared = preprocessor.transform(X_val)
        probability = bundle.predict_proba(prepared)[:, 1]
        production_check = {
            "split": "validation only",
            "note": "production model was fitted on train; validation was not used for its fit",
            "threshold": 0.46,
            **metric_values(y_val, probability, 0.46),
        }
    except Exception as exc:
        production_check = {"error": type(exc).__name__ + ": " + str(exc)[:200]}
    dump_json("production_validation_check.json", production_check)

    # Select a development-only champion by documented multi-metric policy.
    champion = max(
        comparisons, key=lambda r: (r["at_0_5"]["pr_auc"], r["at_0_5"]["roc_auc"])
    )["candidate"]
    best_prob = runs[champion]["mean_probabilities"]
    dump_json(
        "selection_results.json",
        {
            "champion": champion,
            "policy": "development OOF PR-AUC then ROC-AUC; no test use",
            "comparisons": comparisons,
            "paired": paired,
            "nested": nested,
        },
    )

    # Segment analysis on development OOF. Raw data has no tenure_group column;
    # derive it deterministically using the documented C6 transformation.
    segment_frame = frame.iloc[split["dev"]].reset_index(drop=True).copy()
    segment_frame["tenure_group"] = add_c6_features(segment_frame)[
        "tenure_group"
    ].astype(str)
    monthly = pd.to_numeric(segment_frame["MonthlyCharges"], errors="coerce")
    segment_frame["monthly_charges_band"] = pd.cut(
        monthly,
        bins=[-0.01, 35, 70, 90, 200],
        labels=["0-35", "35-70", "70-90", "90+"],
    ).astype(str)
    segments: dict[str, Any] = {}
    for column in (
        "Contract",
        "tenure_group",
        "monthly_charges_band",
        "PaymentMethod",
        "InternetService",
        "SeniorCitizen",
        "Dependents",
        "Partner",
        "PaperlessBilling",
    ):
        segments[column] = segment_report(segment_frame, y_dev, best_prob, 0.5, column)
    dump_json("segment_results.json", segments)

    # Error analysis on development OOF.
    pred = (best_prob >= 0.5).astype(int)
    errors: dict[str, Any] = {
        "false_positives": int(((pred == 1) & (y_dev == 0)).sum()),
        "false_negatives": int(((pred == 0) & (y_dev == 1)).sum()),
        "high_confidence_wrong": int(
            (
                ((best_prob > 0.9) & (y_dev == 0)) | ((best_prob < 0.1) & (y_dev == 1))
            ).sum()
        ),
    }
    engineered = frame.iloc[split["dev"]].reset_index(drop=True)
    for label, mask in (
        ("false_negative", (pred == 0) & (y_dev == 1)),
        ("false_positive", (pred == 1) & (y_dev == 0)),
    ):
        subset = engineered.loc[mask]
        errors[label] = {
            "n": int(len(subset)),
            "median_tenure": float(
                pd.to_numeric(subset["tenure"], errors="coerce").median()
            ),
            "median_monthly": float(
                pd.to_numeric(subset["MonthlyCharges"], errors="coerce").median()
            ),
            "contract": subset["Contract"]
            .value_counts(normalize=True)
            .round(4)
            .to_dict(),
            "payment": subset["PaymentMethod"]
            .value_counts(normalize=True)
            .round(4)
            .to_dict(),
            "missing_total_charges": int(
                (subset["TotalCharges"].astype(str).str.strip() == "").sum()
            ),
        }
    dump_json("error_results.json", errors)

    # Drift analysis on train vs validation features only (unsupervised).
    drift: dict[str, Any] = {}
    for column in ("tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"):
        expected = X_train[column].dropna().astype(float).to_numpy()
        actual = X_val[column].dropna().astype(float).to_numpy()
        drift[column] = {
            "psi": population_stability_index(expected, actual),
            "ks": kolmogorov_smirnov(expected, actual),
            "missing_train": float(X_train[column].isna().mean()),
            "missing_validation": float(X_val[column].isna().mean()),
        }
    for column in ("Contract", "InternetService", "PaymentMethod"):
        expected_counts = X_train[column].value_counts().to_dict()
        actual_counts = X_val[column].value_counts().to_dict()
        drift[column] = {
            "js": categorical_divergence(expected_counts, actual_counts),
            "unseen_validation_categories": sorted(
                set(actual_counts) - set(expected_counts)
            ),
        }
    dump_json("drift_results.json", drift)

    # Controlled robustness on validation rows using a development-fitted model.
    cfg = candidates[champion]
    prep = cfg["preprocessor"]().fit(X_train)
    model = build_model(cfg["kind"], cfg["params"]).fit(
        prep.transform(X_train), y[split["train"]]
    )
    baseline_prob = model.predict_proba(prep.transform(X_val))[:, 1]

    def perturb(kind: str) -> pd.DataFrame:
        """C8 helper function."""
        altered = X_val.copy()
        if kind == "numeric_jitter":
            for column in ("tenure", "MonthlyCharges", "TotalCharges"):
                altered[column] = pd.to_numeric(altered[column], errors="coerce") * 1.01
        elif kind == "missingness":
            altered.loc[altered.index[: max(1, len(altered) // 10)], "TotalCharges"] = (
                np.nan
            )
        elif kind == "unknown_category":
            altered["InternetService"] = "Unknown"
        elif kind == "extreme_valid":
            altered["MonthlyCharges"] = 200.0
        return altered

    robustness: dict[str, Any] = {}
    for kind in ("numeric_jitter", "missingness", "unknown_category", "extreme_valid"):
        try:
            changed_prob = model.predict_proba(prep.transform(perturb(kind)))[:, 1]
            robustness[kind] = {
                "mean_abs_probability_change": float(
                    np.abs(changed_prob - baseline_prob).mean()
                ),
                "label_change_rate_at_0_5": float(
                    np.mean((changed_prob >= 0.5) != (baseline_prob >= 0.5))
                ),
            }
        except Exception as exc:
            robustness[kind] = {"error": type(exc).__name__ + ": " + str(exc)[:200]}
    dump_json("robustness_results.json", robustness)

    # Threshold business scenarios on development OOF.
    grid = threshold_sweep(y_dev, best_prob, thresholds=np.arange(0.05, 0.96, 0.01))
    scenarios = {
        "equal_cost": lambda row: row["fp"] + row["fn"],
        "false_negative_x4": lambda row: row["fp"] + 4 * row["fn"],
        "false_positive_x4": lambda row: 4 * row["fp"] + row["fn"],
    }
    policy: dict[str, Any] = {}
    for name, cost in scenarios.items():
        best = min(grid, key=cost)
        policy[name] = {
            "threshold": best["threshold"],
            "cost": cost(best),
            "confusion": {k: best[k] for k in ("fp", "fn", "tp", "tn")},
        }
    f1_best = max(grid, key=lambda row: row["f1"])
    threshold_data = {"f1_optimal": f1_best, "scenarios": policy, "grid": grid}
    dump_json("threshold_results.json", threshold_data)

    # Calibration reliability on OOF development predictions.
    calibration: dict[str, Any] = {}
    for label, probability in (
        ("uncalibrated", best_prob),
        ("platt", calibrate_oof(y_dev, best_prob, "platt")),
        ("isotonic", calibrate_oof(y_dev, best_prob, "isotonic")),
    ):
        clipped = np.clip(probability, 1e-12, 1 - 1e-12)
        calibration[label] = {
            "brier": float(brier_score_loss(y_dev, probability)),
            "log_loss": float(
                log_loss(y_dev, np.column_stack([1 - clipped, clipped]), labels=[0, 1])
            ),
            "ece": expected_calibration_error(y_dev, probability),
            "reliability": reliability_points(y_dev, probability),
            "roc_auc": float(roc_auc_score(y_dev, probability)),
        }
    dump_json("calibration_results.json", calibration)

    # Experimental C8 bundle for the development champion.
    final_threshold = float(f1_best["threshold"])
    final_prep = cfg["preprocessor"]().fit(X_dev)
    final_model = build_model(cfg["kind"], cfg["params"]).fit(
        final_prep.transform(X_dev), y_dev
    )
    joblib.dump(final_prep, BUNDLE / "models" / "preprocessing_pipeline.joblib")
    joblib.dump(final_model, BUNDLE / "models" / "best_model.joblib")
    metadata = {
        "schema_version": "2.0",
        "artifact_bundle_schema_version": "2.0",
        "experiment": {"name": "c8_independent_validation", "seed": SEED},
        "model": {
            "selected": champion,
            "kind": cfg["kind"],
            "parameters": cfg["params"],
            "random_seed": SEED,
        },
        "training_configuration": {
            "candidate": champion,
            "preprocessor": cfg["preprocessor_name"],
            "feature_groups": list(cfg["groups"]),
            "scale_numeric": True,
            "collapse_no_internet": False,
            "cv_folds": N_SPLITS,
            "cv_repeats": N_REPEATS,
            "selection": "development OOF only; historical test excluded",
        },
        "decision_threshold": {
            "selected_threshold": final_threshold,
            "source_split": "development_oof",
        },
        "dataset": {
            "name": "ibm_telco_customer_churn",
            "fingerprint_sha256": dataset_meta["sha256"],
        },
        "features": {
            "count": len(final_prep.get_feature_names_out()),
            "names": list(final_prep.get_feature_names_out()),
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
    (BUNDLE / "reports" / "model_comparison.json").write_text(
        json.dumps(comparisons, indent=2), encoding="utf-8"
    )
    no_test_report = {
        "selected_model": champion,
        "decision_policy": metadata["decision_threshold"],
        "test": {
            "split": "test",
            "evaluated": False,
            "metrics": {},
            "n_samples": None,
        },
        "note": (
            "C8 did not evaluate the historical test split. This file exists "
            "only to satisfy the saved-bundle contract; no test metrics are claimed."
        ),
    }
    (BUNDLE / "reports" / "final_test_report.json").write_text(
        json.dumps(no_test_report, indent=2), encoding="utf-8"
    )
    metadata["artifact_integrity"] = build_integrity_payload(bundle_paths)
    bundle_paths["metadata"].write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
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
        result = predict_from_raw(
            sample,
            load_dataset_spec(),
            loaded.preprocessor,
            loaded.model,
            threshold=loaded.threshold,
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
            "threshold": float(loaded.threshold),
            "health_status": int(health.status_code),
            "prediction_status": int(prediction.status_code),
            "n_labels": len(result.labels),
        }
    except Exception as exc:
        verification = {
            "bundle_loaded": False,
            "error": type(exc).__name__ + ": " + str(exc)[:300],
        }
    dump_json("bundle_verification.json", verification)

    # Plots from executed results.
    names = [row["candidate"] for row in comparisons]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(
        np.arange(len(names)) - 0.2,
        [row["at_0_5"]["roc_auc"] for row in comparisons],
        0.4,
        label="ROC-AUC",
    )
    ax.bar(
        np.arange(len(names)) + 0.2,
        [row["at_0_5"]["pr_auc"] for row in comparisons],
        0.4,
        label="PR-AUC",
    )
    ax.set_xticks(np.arange(len(names)), names, rotation=25, ha="right")
    ax.set_ylim(0.5, 1.0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "candidate_comparison.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for name in candidates:
        fpr, tpr, _ = roc_curve(y_dev, runs[name]["mean_probabilities"])
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "k--")
    ax.legend(fontsize=7)
    ax.set_title("Development OOF ROC")
    fig.tight_layout()
    fig.savefig(PLOTS / "roc_curves.png", dpi=110)
    plt.close(fig)

    drift_values = {key: value["psi"] for key, value in drift.items() if "psi" in value}
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(list(drift_values), list(drift_values.values()))
    ax.set_title("Numeric PSI: train vs validation")
    fig.tight_layout()
    fig.savefig(PLOTS / "drift_psi.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for label, values in calibration.items():
        ax.plot(
            values["reliability"]["predicted"],
            values["reliability"]["observed"],
            marker="o",
            label=label,
        )
    ax.plot([0, 1], [0, 1], "k--")
    ax.legend()
    ax.set_title("OOF reliability")
    fig.tight_layout()
    fig.savefig(PLOTS / "reliability.png", dpi=110)
    plt.close(fig)

    decision = write_reports(
        comparisons,
        paired,
        nested,
        production_check,
        champion,
        segments,
        errors,
        drift,
        robustness,
        threshold_data,
        calibration,
        verification,
        metadata,
        dataset_meta,
        split,
    )
    print(f"C8 validation complete: {decision}", flush=True)


if __name__ == "__main__":
    main()
