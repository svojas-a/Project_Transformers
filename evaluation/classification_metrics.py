
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)


def calculate_classification_metrics(
    y_true,
    y_pred,
    label_names=None,
):
    """
    Calculate sequence-classification metrics.

    Returns accuracy, macro/weighted precision, recall,
    F1, and confusion matrix.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError("Prediction and label shapes do not match.")

    if y_true.size == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    precision_macro, recall_macro, f1_macro, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )
    )

    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0,
        )
    )

    labels = (
        list(range(len(label_names)))
        if label_names is not None
        else sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_macro),
        "macro_recall": float(recall_macro),
        "macro_f1": float(f1_macro),
        "weighted_precision": float(precision_weighted),
        "weighted_recall": float(recall_weighted),
        "weighted_f1": float(f1_weighted),
        "confusion_matrix": matrix.tolist(),
        "label_names": label_names,
        "num_examples": int(y_true.size),
    }
