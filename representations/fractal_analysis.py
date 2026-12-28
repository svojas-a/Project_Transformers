"""Finite-sample dimension estimates for hidden-representation point clouds."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def _validate_point_cloud(representations):
    points = np.asarray(representations, dtype=np.float64)

    if points.ndim != 2:
        raise ValueError("Expected a 2D matrix: [samples, features].")
    if points.shape[0] < 4:
        raise ValueError("At least four samples are required.")
    if points.shape[1] < 1:
        raise ValueError("At least one feature is required.")
    if not np.isfinite(points).all():
        raise ValueError("Representations contain NaN or infinite values.")

    return points


def mean_pool_token_representations(hidden_states, offsets):
    """Mean-pool token-level states to one representation per sequence."""
    hidden_states = np.asarray(hidden_states)
    offsets = np.asarray(offsets, dtype=np.int64)

    if hidden_states.ndim != 3:
        raise ValueError(
            "Expected hidden states with shape [tokens, layers, features]."
        )
    if offsets.ndim != 1 or len(offsets) < 2:
        raise ValueError("Offsets must contain one boundary per sequence.")
    if offsets[0] != 0 or offsets[-1] != hidden_states.shape[0]:
        raise ValueError("Offsets must start at zero and end at token count.")
    if np.any(np.diff(offsets) <= 0):
        raise ValueError("Every sequence must contain at least one token.")
    if not np.isfinite(hidden_states).all():
        raise ValueError("Hidden states contain NaN or infinite values.")

    pooled = [
        hidden_states[start:end].mean(axis=0)
        for start, end in zip(offsets[:-1], offsets[1:])
    ]
    return np.stack(pooled, axis=0)


def calculate_projected_box_counting_dimension(
    representations,
    max_power=8,
    minimum_occupied_boxes=4,
    maximum_occupancy_fraction=0.8,
    random_state=42,
):
    """Estimate a 2D-PCA-projected box-counting slope and its fit diagnostics.

    The returned slope describes the sampled 2D projection, not the intrinsic
    dimension of the original high-dimensional representation space.
    """
    points = _validate_point_cloud(representations)
    if max_power < 3:
        raise ValueError("max_power must be at least 3.")
    if minimum_occupied_boxes < 2:
        raise ValueError("minimum_occupied_boxes must be at least 2.")
    if not 0 < maximum_occupancy_fraction <= 1:
        raise ValueError("maximum_occupancy_fraction must be in (0, 1].")
    input_spans = np.ptp(points, axis=0)
    if not np.any(input_spans > max(float(input_spans.max()), 1.0) * 1e-12):
        return {
            "box_counting_dimension": np.nan,
            "r_squared": np.nan,
            "num_scales": 0,
            "num_points": len(points),
            "pca_2d_variance_ratio": 0.0,
            "fit_status": "no_variation",
            "scale_counts": [],
        }

    component_count = min(2, points.shape[0], points.shape[1])
    pca = PCA(
        n_components=component_count,
        svd_solver="randomized",
        random_state=random_state,
    )
    coordinates = pca.fit_transform(points)

    if component_count == 1:
        coordinates = np.column_stack(
            (coordinates[:, 0], np.zeros(len(coordinates)))
        )

    spans = np.ptp(coordinates, axis=0)
    active_axes = spans > max(float(spans.max()), 1.0) * 1e-12
    if not active_axes.any():
        return {
            "box_counting_dimension": np.nan,
            "r_squared": np.nan,
            "num_scales": 0,
            "num_points": len(points),
            "pca_2d_variance_ratio": 0.0,
            "fit_status": "no_variation",
            "scale_counts": [],
        }

    normalized = np.zeros_like(coordinates)
    normalized[:, active_axes] = (
        coordinates[:, active_axes] - coordinates[:, active_axes].min(axis=0)
    ) / spans[active_axes]

    maximum_occupied = int(
        np.floor(maximum_occupancy_fraction * len(points))
    )
    scale_counts = []
    fit_scales = []
    fit_counts = []

    for power in range(1, max_power + 1):
        grid_size = 2**power
        indices = np.minimum(
            (normalized * grid_size).astype(np.int64),
            grid_size - 1,
        )
        occupied = int(np.unique(indices, axis=0).shape[0])
        used_for_fit = (
            minimum_occupied_boxes <= occupied <= maximum_occupied
        )
        scale_counts.append({
            "grid_size": grid_size,
            "occupied_boxes": occupied,
            "used_for_fit": used_for_fit,
        })
        if used_for_fit:
            fit_scales.append(float(np.log(grid_size)))
            fit_counts.append(float(np.log(occupied)))

    variance_ratio = float(np.sum(pca.explained_variance_ratio_))

    if len(fit_scales) < 3:
        return {
            "box_counting_dimension": np.nan,
            "r_squared": np.nan,
            "num_scales": len(fit_scales),
            "num_points": len(points),
            "pca_2d_variance_ratio": variance_ratio,
            "fit_status": "insufficient_scaling_scales",
            "scale_counts": scale_counts,
        }

    slope, intercept = np.polyfit(fit_scales, fit_counts, deg=1)
    fitted = slope * np.asarray(fit_scales) + intercept
    residual_sum = float(np.sum((np.asarray(fit_counts) - fitted) ** 2))
    total_sum = float(
        np.sum((np.asarray(fit_counts) - np.mean(fit_counts)) ** 2)
    )
    r_squared = (
        1.0 - residual_sum / total_sum
        if total_sum > 0
        else np.nan
    )
    is_valid_slope = np.isfinite(slope) and 0 <= slope <= 2

    return {
        "box_counting_dimension": float(slope) if is_valid_slope else np.nan,
        "r_squared": float(r_squared),
        "num_scales": len(fit_scales),
        "num_points": len(points),
        "pca_2d_variance_ratio": variance_ratio,
        "fit_status": "estimated" if is_valid_slope else "slope_out_of_range",
        "scale_counts": scale_counts,
    }


def calculate_local_intrinsic_dimension(
    representations,
    k=10,
    reference_points=None,
    exclude_self=None,
):
    """Estimate local dimension from k-neighbor distance ratios.

    With reference_points omitted, points are estimated leave-one-out against
    the same sample. Supplying reference_points estimates query points against
    that reference cloud, which supports leakage-free held-out evaluation.
    """
    points = _validate_point_cloud(representations)
    if k < 2:
        raise ValueError("k must be at least 2.")
    references = (
        points
        if reference_points is None
        else _validate_point_cloud(reference_points)
    )
    if exclude_self is None:
        exclude_self = reference_points is None
    if exclude_self and len(points) != len(references):
        raise ValueError("Self-exclusion requires aligned query and reference rows.")
    if k >= len(references) - int(exclude_self):
        raise ValueError("k must be smaller than the number of samples.")

    neighbors = NearestNeighbors(
        n_neighbors=k + int(exclude_self),
        metric="euclidean",
    ).fit(references)
    distances, indices = neighbors.kneighbors(points)
    local_dimensions = np.full(len(points), np.nan, dtype=np.float64)

    for row_index, (row_distances, row_indices) in enumerate(
        zip(distances, indices)
    ):
        if exclude_self:
            non_self = row_indices != row_index
            neighbor_distances = row_distances[non_self][:k]
        else:
            neighbor_distances = row_distances[:k]
        if len(neighbor_distances) < k or np.any(neighbor_distances <= 0):
            continue

        radius_k = neighbor_distances[-1]
        log_ratios = np.log(radius_k / neighbor_distances[:-1])
        denominator = float(np.sum(log_ratios))
        if denominator > 0 and np.isfinite(denominator):
            local_dimensions[row_index] = (k - 1) / denominator

    return local_dimensions
