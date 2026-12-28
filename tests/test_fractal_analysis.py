import numpy as np
import pytest

from representations.fractal_analysis import (
    calculate_local_intrinsic_dimension,
    calculate_projected_box_counting_dimension,
    mean_pool_token_representations,
)


def test_box_counting_dimension_distinguishes_line_and_cloud():
    rng = np.random.default_rng(42)
    line = np.column_stack(
        (np.linspace(0, 1, 512), np.zeros(512))
    )
    cloud = rng.uniform(size=(512, 2))

    line_result = calculate_projected_box_counting_dimension(line)
    cloud_result = calculate_projected_box_counting_dimension(cloud)

    assert line_result["fit_status"] == "estimated"
    assert cloud_result["fit_status"] == "estimated"
    assert line_result["box_counting_dimension"] < 1.3
    assert cloud_result["box_counting_dimension"] > 1.5


def test_constant_point_cloud_is_not_given_a_dimension():
    result = calculate_projected_box_counting_dimension(
        np.ones((20, 4))
    )

    assert result["fit_status"] == "no_variation"
    assert np.isnan(result["box_counting_dimension"])


def test_local_dimension_returns_one_value_per_sample():
    rng = np.random.default_rng(7)
    points = rng.normal(size=(100, 4))

    estimates = calculate_local_intrinsic_dimension(points, k=10)

    assert estimates.shape == (100,)
    assert np.isfinite(estimates).all()
    assert np.all(estimates > 0)


def test_local_dimension_handles_repeated_points_as_unavailable():
    points = np.zeros((12, 3))

    estimates = calculate_local_intrinsic_dimension(points, k=5)

    assert np.isnan(estimates).all()


def test_mean_pool_token_representations_uses_sequence_offsets():
    hidden_states = np.arange(3 * 2 * 2, dtype=float).reshape(3, 2, 2)

    pooled = mean_pool_token_representations(
        hidden_states,
        np.array([0, 2, 3]),
    )

    assert pooled.shape == (2, 2, 2)
    np.testing.assert_allclose(pooled[0], hidden_states[:2].mean(axis=0))
    np.testing.assert_allclose(pooled[1], hidden_states[2])


def test_mean_pool_rejects_empty_sequences():
    with pytest.raises(ValueError, match="at least one token"):
        mean_pool_token_representations(
            np.ones((2, 2, 2)),
            np.array([0, 0, 2]),
        )
