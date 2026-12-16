
from seqeval.metrics import (
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)


def calculate_token_metrics(
    y_true,
    y_pred,
):
    """
    Calculate token-level accuracy and entity-level
    precision, recall and F1.

    Inputs:
        y_true: List of gold BIO tag sequences.
        y_pred: List of predicted BIO tag sequences.
    """

    if len(y_true) != len(y_pred):
        raise ValueError("Gold and predicted sequence counts differ.")

    if not y_true:
        raise ValueError("Cannot evaluate empty sequences.")

    for gold, predicted in zip(y_true, y_pred):
        if len(gold) != len(predicted):
            raise ValueError("Gold and predicted sequence lengths differ.")

    correct_tokens = sum(
        gold_tag == pred_tag
        for gold, predicted in zip(y_true, y_pred)
        for gold_tag, pred_tag in zip(gold, predicted)
    )

    total_tokens = sum(len(sequence) for sequence in y_true)

    return {
        "token_accuracy": (
            correct_tokens / total_tokens if total_tokens else 0.0
        ),
        "entity_precision": float(precision_score(
            y_true, y_pred, zero_division=0
        )),
        "entity_recall": float(recall_score(
            y_true, y_pred, zero_division=0
        )),
        "entity_f1": float(f1_score(
            y_true, y_pred, zero_division=0
        )),
        "num_sentences": len(y_true),
        "num_tokens": total_tokens,
        "classification_report": classification_report(
            y_true, y_pred, zero_division=0
        ),
    }
