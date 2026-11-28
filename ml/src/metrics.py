"""Classification metric helpers producing Slide-ready evaluation reports."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    id2label: dict[int, str],
) -> dict[str, Any]:
    """Compute Accuracy, Macro/Per-class Precision, Recall, F1, and Confusion Matrix."""
    labels = sorted(id2label.keys())
    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_arr, r_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    per_class: dict[str, dict[str, float | int]] = {}
    for idx, label_id in enumerate(labels):
        name = id2label[label_id]
        per_class[name] = {
            "precision": round(float(p_arr[idx]), 4),
            "recall": round(float(r_arr[idx]), 4),
            "f1": round(float(f1_arr[idx]), 4),
            "support": int(sup_arr[idx]),
        }

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "labels": [id2label[i] for i in labels],
        "per_class": per_class,
        "confusion_matrix": cm,
    }
