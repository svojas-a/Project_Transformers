
import numpy as np


def _validate_matrix(X):
    X = np.asarray(X, dtype=np.float64)

    if X.ndim != 2:
        raise ValueError("Expected a 2D matrix: [samples, hidden_dimensions].")

    if X.shape[0] < 2:
        raise ValueError("At least two samples are required.")

    if X.shape[1] < 1:
        raise ValueError("At least one feature is required.")

    if not np.isfinite(X).all():
        raise ValueError("Input contains NaN or infinite values.")

    return X


def calculate_singular_values(X):
    """
    Calculate singular values after centering each feature.

    X shape: [number_of_samples, hidden_dimensions]
    """
    X = _validate_matrix(X)
    X_centered = X - X.mean(axis=0, keepdims=True)

    singular_values = np.linalg.svd(
        X_centered,
        compute_uv=False
    )

    return singular_values


def calculate_effective_rank(singular_values):
    """
    Entropy-based effective rank using normalized singular values.
    """
    s = np.asarray(singular_values, dtype=np.float64)
    s = s[s > 0]

    if len(s) == 0:
        return 0.0

    probabilities = s / s.sum()
    entropy = -np.sum(probabilities * np.log(probabilities))

    return float(np.exp(entropy))


def calculate_variance_effective_rank(singular_values):
    """
    Entropy-based effective rank using normalized variance
    contributions (squared singular values).
    """
    s = np.asarray(singular_values, dtype=np.float64)
    eigenvalues = s ** 2
    eigenvalues = eigenvalues[eigenvalues > 0]

    if len(eigenvalues) == 0:
        return 0.0

    probabilities = eigenvalues / eigenvalues.sum()
    entropy = -np.sum(probabilities * np.log(probabilities))

    return float(np.exp(entropy))


def calculate_stable_rank(singular_values):
    """
    Stable rank = sum(sigma_i^2) / max(sigma_i^2).
    """
    s = np.asarray(singular_values, dtype=np.float64)

    if len(s) == 0 or np.max(s) == 0:
        return 0.0

    return float(np.sum(s ** 2) / np.max(s ** 2))


def calculate_participation_ratio(singular_values):
    """
    Participation ratio = (sum(lambda_i))^2 / sum(lambda_i^2),
    where lambda_i = sigma_i^2.
    """
    s = np.asarray(singular_values, dtype=np.float64)
    eigenvalues = s ** 2

    denominator = np.sum(eigenvalues ** 2)

    if denominator == 0:
        return 0.0

    return float(
        np.sum(eigenvalues) ** 2 / denominator
    )


def calculate_explained_variance(singular_values):
    """
    Return individual and cumulative explained variance ratios.
    """
    s = np.asarray(singular_values, dtype=np.float64)
    variance = s ** 2
    total_variance = variance.sum()

    if total_variance == 0:
        ratios = np.zeros_like(variance)
    else:
        ratios = variance / total_variance

    cumulative = np.cumsum(ratios)

    return ratios, cumulative


def calculate_anisotropy(X):
    """
    Mean pairwise cosine similarity between distinct examples.

    Uses normalized, uncentered representations.
    Excludes zero-norm vectors.
    """
    X = _validate_matrix(X)

    norms = np.linalg.norm(X, axis=1)
    valid = norms > 1e-12

    X = X[valid]
    norms = norms[valid]

    n = len(X)

    if n < 2:
        return float("nan")

    normalized = X / norms[:, None]

    # Exact mean pairwise cosine, without constructing an NxN matrix.
    vector_sum = normalized.sum(axis=0)

    total_pairwise_similarity = (
        np.dot(vector_sum, vector_sum) - n
    )

    return float(
        total_pairwise_similarity / (n * (n - 1))
    )


def calculate_geometry_metrics(X):
    """
    Calculate all primary representation geometry metrics.

    Returns a dictionary containing scalar metrics and
    the singular-value spectrum.
    """
    X = _validate_matrix(X)

    singular_values = calculate_singular_values(X)

    explained, cumulative = calculate_explained_variance(
        singular_values
    )

    return {
        "effective_rank": calculate_effective_rank(singular_values),
        "variance_effective_rank": calculate_variance_effective_rank(
            singular_values
        ),
        "stable_rank": calculate_stable_rank(singular_values),
        "participation_ratio": calculate_participation_ratio(
            singular_values
        ),
        "anisotropy": calculate_anisotropy(X),
        "explained_variance": explained,
        "cumulative_explained_variance": cumulative,
        "singular_values": singular_values,
        "num_samples": X.shape[0],
        "hidden_dimension": X.shape[1]
    }
