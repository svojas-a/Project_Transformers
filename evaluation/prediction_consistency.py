
import numpy as np
from itertools import combinations


def calculate_prediction_consistency(predictions_by_seed):
    """
    Measure prediction agreement across fine-tuning seeds.

    predictions_by_seed:
        Dictionary such as:
        {
            42: [0, 1, 0, 1],
            43: [0, 1, 1, 1],
            44: [0, 1, 0, 1],
        }

    Supports classification predictions and aligned
    token-classification predictions.
    """

    if len(predictions_by_seed) < 2:
        raise ValueError("At least two seeds are required.")

    seeds = list(predictions_by_seed.keys())

    predictions = [
        np.asarray(predictions_by_seed[seed])
        for seed in seeds
    ]

    reference_shape = predictions[0].shape

    if any(pred.shape != reference_shape for pred in predictions):
        raise ValueError(
            "All seeds must have predictions with identical shapes."
        )

    if predictions[0].size == 0:
        raise ValueError("Prediction arrays cannot be empty.")

    pairwise_agreements = []

    for seed_a, seed_b in combinations(range(len(seeds)), 2):
        agreement = np.mean(
            predictions[seed_a] == predictions[seed_b]
        )
        pairwise_agreements.append(float(agreement))

    stacked = np.stack(predictions, axis=0)

    # Agreement across every seed at each prediction position.
    unanimous = np.all(
        stacked == stacked[0],
        axis=0,
    )

    return {
        "seeds": seeds,
        "num_seeds": len(seeds),
        "num_predictions": int(predictions[0].size),
        "mean_pairwise_agreement": float(
            np.mean(pairwise_agreements)
        ),
        "pairwise_agreements": pairwise_agreements,
        "unanimous_agreement": float(np.mean(unanimous)),
    }
