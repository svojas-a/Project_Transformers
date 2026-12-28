import numpy as np
import pytest

from evaluation.uncertainty import summarize_logits


def test_sequence_confidence_summaries_match_expected_values():
    logits = np.array(
        [
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
        ]
    )

    scores = summarize_logits(logits)

    assert scores["max_softmax"].shape == (2,)
    assert scores["max_softmax"][0] == pytest.approx(scores["max_softmax"][1])
    np.testing.assert_allclose(scores["logit_margin"], 2.0)
    assert np.all(scores["entropy"] > 0)


def test_token_confidence_averages_only_valid_positions():
    logits = np.array(
        [
            [
                [4.0, 0.0],
                [0.0, 4.0],
                [100.0, -100.0],
            ]
        ]
    )

    scores = summarize_logits(
        logits,
        token_mask=np.array([[True, True, False]]),
    )
    valid_only = summarize_logits(logits[:, :2, :], np.ones((1, 2), dtype=bool))

    for metric in scores:
        np.testing.assert_allclose(scores[metric], valid_only[metric])


@pytest.mark.parametrize(
    ("logits", "mask", "message"),
    [
        (np.ones((2, 1)), None, "C >= 2"),
        (np.array([[np.nan, 0.0]]), None, "NaN"),
        (np.ones((1, 2, 2)), None, "token_mask is required"),
        (np.ones((1, 2, 2)), np.array([[True]]), "shape"),
        (np.ones((1, 2, 2)), np.array([[False, False]]), "valid token"),
    ],
)
def test_confidence_summaries_reject_invalid_logits_or_masks(logits, mask, message):
    with pytest.raises(ValueError, match=message):
        summarize_logits(logits, token_mask=mask)
