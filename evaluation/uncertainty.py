"""Confidence summaries for sequence- and token-classification logits."""

import numpy as np


def summarize_logits(logits, token_mask=None):
    """Return max probability, top-two logit margin, and entropy per example.

    For token classification, scores are averaged over the supplied valid-token
    mask so the result remains aligned with sentence-level screening labels.
    """
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim not in (2, 3) or values.shape[-1] < 2:
        raise ValueError("logits must have shape [N, C] or [N, T, C], C >= 2.")
    if not np.isfinite(values).all():
        raise ValueError("logits contain NaN or infinite values.")

    if values.ndim == 2:
        if token_mask is not None:
            raise ValueError("token_mask is only valid for token logits.")
        values = values[:, None, :]
        mask = np.ones(values.shape[:2], dtype=bool)
    else:
        if token_mask is None:
            raise ValueError("token_mask is required for token logits.")
        mask = np.asarray(token_mask, dtype=bool)
        if mask.shape != values.shape[:2]:
            raise ValueError("token_mask shape does not match token logits.")
        if not mask.any(axis=1).all():
            raise ValueError("Every example must contain a valid token.")

    shifted = values - values.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    probabilities = exponentials / exponentials.sum(axis=-1, keepdims=True)
    sorted_logits = np.sort(values, axis=-1)
    token_scores = {
        "max_softmax": probabilities.max(axis=-1),
        "logit_margin": sorted_logits[..., -1] - sorted_logits[..., -2],
        "entropy": -np.sum(
            probabilities * np.log(np.maximum(probabilities, 1e-300)),
            axis=-1,
        ),
    }

    denominator = mask.sum(axis=1)
    return {
        name: (score * mask).sum(axis=1) / denominator
        for name, score in token_scores.items()
    }
