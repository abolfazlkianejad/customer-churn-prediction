"""Simple charts built only from actual API responses."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
import streamlit as st


def render_evaluation_metrics(metrics: Mapping[str, Any]) -> None:
    """Render available metrics; missing values are not fabricated."""
    ordered = [
        ("roc_auc", "ROC-AUC"),
        ("average_precision", "Average precision"),
        ("f1", "F1"),
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("brier_score", "Brier score"),
        ("log_loss", "Log loss"),
    ]
    available = [
        (key, label)
        for key, label in ordered
        if isinstance(metrics.get(key), (int, float))
    ]
    if not available:
        st.info("No evaluation metrics are available from the API.")
        return

    columns = st.columns(len(available))
    for column, (key, label) in zip(columns, available, strict=True):
        value = float(metrics[key])  # type: ignore[arg-type]
        column.metric(label, f"{value:.4f}")

    chart_data = pd.DataFrame(
        {
            "metric": [label for _, label in available],
            "value": [float(metrics[k]) for k, _ in available],
        }
    )
    st.bar_chart(chart_data, x="metric", y="value", horizontal=True)


def render_batch_distribution(labels: list[int], probabilities: list[float]) -> None:
    """Render batch outputs from successful chunks only."""
    if labels:
        counts = (
            pd.Series(labels)
            .value_counts()
            .rename_axis("label")
            .reset_index(name="count")
        )
        counts["prediction"] = counts["label"].map({0: "No Churn", 1: "Churn"})
        st.bar_chart(counts, x="prediction", y="count")
    else:
        st.info("No successful predictions to chart.")

    if probabilities:
        bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        binned = pd.cut(
            pd.Series(probabilities),
            bins=bins,
            include_lowest=True,
        )
        histogram = (
            binned.value_counts(sort=False)
            .rename_axis("probability_bin")
            .reset_index(name="count")
        )
        histogram["probability_bin"] = histogram["probability_bin"].astype(str)
        st.caption("Churn probability distribution for successful records only.")
        st.bar_chart(histogram, x="probability_bin", y="count")
