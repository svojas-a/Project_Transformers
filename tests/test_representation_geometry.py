
import numpy as np

from representations.representation_geometry import (
    calculate_effective_rank,
    calculate_stable_rank,
    calculate_participation_ratio,
    calculate_geometry_metrics
)


def test_rank_one_representation():
    # All variation occurs along one direction.
    X = np.arange(100, dtype=float).reshape(-1, 1)
    X = np.hstack([X, X * 2, X * 3])

    metrics = calculate_geometry_metrics(X)

    assert np.isclose(metrics["effective_rank"], 1.0, atol=1e-6)
    assert np.isclose(metrics["stable_rank"], 1.0, atol=1e-6)
    assert np.isclose(metrics["participation_ratio"], 1.0, atol=1e-6)


def test_equal_singular_values():
    # A centered matrix with two equal nonzero singular values.
    X = np.array([
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1]
    ], dtype=float)

    metrics = calculate_geometry_metrics(X)

    assert np.isclose(metrics["effective_rank"], 2.0)
    assert np.isclose(metrics["stable_rank"], 2.0)
    assert np.isclose(metrics["participation_ratio"], 2.0)


def test_explained_variance():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, 10))

    metrics = calculate_geometry_metrics(X)

    cumulative = metrics["cumulative_explained_variance"]

    assert np.all(np.diff(cumulative) >= -1e-10)
    assert np.isclose(cumulative[-1], 1.0)


def test_geometry_output():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, 20))

    metrics = calculate_geometry_metrics(X)

    required_keys = [
        "effective_rank",
        "variance_effective_rank",
        "stable_rank",
        "participation_ratio",
        "anisotropy",
        "singular_values"
    ]

    for key in required_keys:
        assert key in metrics

    assert np.isfinite(metrics["effective_rank"])
    assert np.isfinite(metrics["stable_rank"])
    assert np.isfinite(metrics["participation_ratio"])


def test_rank_functions():
    singular_values = np.array([10.0, 0.0, 0.0])

    assert np.isclose(
        calculate_effective_rank(singular_values), 1.0
    )

    assert np.isclose(
        calculate_stable_rank(singular_values), 1.0
    )

    assert np.isclose(
        calculate_participation_ratio(singular_values), 1.0
    )
