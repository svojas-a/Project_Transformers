
import numpy as np

from representations.representation_geometry import (
    calculate_geometry_metrics
)


def analyze_hidden_states(hidden_states):
    """
    Analyze representations across all model stages.

    Input:
        [num_samples, num_stages, hidden_dimension]

    Returns:
        One metrics dictionary per stage.
    """
    hidden_states = np.asarray(hidden_states)

    if hidden_states.ndim != 3:
        raise ValueError(
            "Expected [samples, stages, hidden_dimension]."
        )

    num_samples, num_stages, hidden_dim = hidden_states.shape

    if num_samples < 2:
        raise ValueError("At least two samples are required.")

    results = []

    for stage in range(num_stages):
        stage_representations = hidden_states[:, stage, :]

        metrics = calculate_geometry_metrics(
            stage_representations
        )

        metrics["stage"] = stage

        if stage == 0:
            metrics["stage_name"] = "embedding"
        else:
            metrics["stage_name"] = f"layer_{stage}"

        results.append(metrics)

        print(
            f"{metrics['stage_name']:>10} | "
            f"ER: {metrics['effective_rank']:.3f} | "
            f"Stable rank: {metrics['stable_rank']:.3f} | "
            f"PR: {metrics['participation_ratio']:.3f} | "
            f"Anisotropy: {metrics['anisotropy']:.5f}"
        )

    return results
