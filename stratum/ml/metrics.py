"""The metrics reported for a fitted model, whether it is scored during training or on new data."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true, y_pred, y_score=None, class_labels=None, positive_label=None) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(class_labels) if class_labels is not None else list(pd.unique(y_true))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {
            str(label): {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        },
    }
    if y_score is not None:
        y_score = np.asarray(y_score)
        try:
            if y_score.ndim != 2 or y_score.shape[1] != len(labels):
                return metrics
            if len(labels) == 2:
                column = 1 if positive_label is None else labels.index(positive_label)
                positive, y_score = labels[column], y_score[:, column]
                metrics["positive_class"] = str(positive)
                binary_true = (y_true == positive).astype(int)
                metrics["pr_auc"] = float(average_precision_score(binary_true, y_score))
                metrics["brier_score"] = float(brier_score_loss(binary_true, y_score))
                try:
                    metrics["roc_auc"] = float(roc_auc_score(binary_true, y_score))
                except ValueError:
                    pass
            elif len(labels) > 2:
                one_hot = np.column_stack([y_true == label for label in labels]).astype(float)
                metrics["brier_score"] = float(np.mean(np.sum((y_score - one_hot) ** 2, axis=1)))
                try:
                    metrics["roc_auc_ovr_weighted"] = float(
                        roc_auc_score(y_true, y_score, labels=labels, multi_class="ovr", average="weighted")
                    )
                except ValueError:
                    pass
        except ValueError:
            pass
    return metrics


def regression_metrics(y_true, y_pred) -> dict:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
    }
