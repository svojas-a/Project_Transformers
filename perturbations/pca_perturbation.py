
import numpy as np
import torch


def load_pca_directions(
    pca_path,
    direction_type="dominant",
    device=None,
):
    """
    Load selected PCA directions from an M6.2 PCA artifact.

    Args:
        pca_path: Path to the saved PCA .npz file.
        direction_type: "dominant" or "low_variance".
        device: Optional PyTorch device.

    Returns:
        Tensor of shape [num_directions, hidden_dim].
        Each row is a principal direction.
    """

    if direction_type not in ("dominant", "low_variance"):
        raise ValueError(
            "direction_type must be 'dominant' or 'low_variance'"
        )

    with np.load(pca_path, allow_pickle=False) as data:
        required = [
            "components",
            "dominant_indices",
            "low_variance_indices",
            "status",
        ]

        for key in required:
            if key not in data:
                raise ValueError(f"Missing PCA artifact field: {key}")

        status = str(data["status"].item())

        if status != "fitted":
            raise ValueError(
                f"PCA artifact is not fitted. Status: {status}"
            )

        components = data["components"]
        indices_key = (
            "dominant_indices"
            if direction_type == "dominant"
            else "low_variance_indices"
        )

        indices = data[indices_key]

    if components.ndim != 2:
        raise ValueError("PCA components must be a 2D array")

    if components.shape[0] != components.shape[1]:
        raise ValueError("Expected square PCA component matrix")

    if not np.isfinite(components).all():
        raise ValueError("PCA components contain non-finite values")

    if indices.ndim != 1 or len(indices) == 0:
        raise ValueError("PCA direction indices must be non-empty")

    if np.any(indices < 0) or np.any(indices >= components.shape[0]):
        raise ValueError("PCA direction indices are out of bounds")

    # Components are stored row-wise in the M6.2 artifact.
    selected = components[indices].copy()

    directions = torch.as_tensor(
        selected,
        dtype=torch.float32,
        device=device,
    )

    return directions


def _validate_reference(reference, relative_scale, attention_mask):
    if not isinstance(reference, torch.Tensor):
        raise TypeError("reference must be a PyTorch tensor")

    if reference.ndim != 3:
        raise ValueError(
            "Expected [batch, sequence, hidden_dim] tensor"
        )

    if not reference.is_floating_point():
        raise TypeError("reference must have a floating-point dtype")

    if not torch.isfinite(reference).all():
        raise ValueError("reference contains non-finite values")

    if relative_scale <= 0:
        raise ValueError("relative_scale must be positive")

    batch_size, sequence_length, _ = reference.shape

    if attention_mask is not None:
        if attention_mask.shape != (batch_size, sequence_length):
            raise ValueError("attention_mask has an incompatible shape")


def _apply_direction(
    reference,
    direction,
    relative_scale,
    attention_mask=None,
):
    """
    Apply one shared hidden-space direction to every token,
    while matching each token's perturbation norm.
    """

    reference_float = reference.float()

    direction = direction.to(
        device=reference.device,
        dtype=torch.float32,
    )

    direction_norm = torch.linalg.vector_norm(direction)

    if direction_norm <= 1e-12:
        raise ValueError("Direction must have non-zero norm")

    unit_direction = direction / direction_norm

    reference_norm = torch.linalg.vector_norm(
        reference_float,
        dim=-1,
        keepdim=True,
    )

    perturbation = (
        relative_scale
        * reference_norm
        * unit_direction.view(1, 1, -1)
    )

    if attention_mask is not None:
        mask = attention_mask.to(
            device=reference.device,
            dtype=torch.bool,
        ).unsqueeze(-1)

        perturbation = perturbation * mask

    return perturbation.to(dtype=reference.dtype)


def generate_pca_perturbation(
    reference,
    direction,
    relative_scale,
    attention_mask=None,
):
    """
    Generate a norm-matched perturbation along one PCA direction.

    Args:
        reference: [batch, sequence, hidden_dim] tensor.
        direction: One PCA direction [hidden_dim].
        relative_scale: Relative perturbation magnitude.
        attention_mask: Optional [batch, sequence] mask.

    Returns:
        Perturbation with the same shape and dtype as reference.
    """

    _validate_reference(
        reference,
        relative_scale,
        attention_mask,
    )

    if not isinstance(direction, torch.Tensor):
        direction = torch.as_tensor(direction)

    if direction.ndim != 1:
        raise ValueError("direction must have shape [hidden_dim]")

    if direction.shape[0] != reference.shape[-1]:
        raise ValueError("Direction hidden dimension does not match reference")

    if not torch.isfinite(direction).all():
        raise ValueError("Direction contains non-finite values")

    return _apply_direction(
        reference,
        direction,
        relative_scale,
        attention_mask,
    )


def generate_random_direction_perturbation(
    reference,
    relative_scale,
    attention_mask=None,
    generator=None,
):
    """
    Generate a norm-matched perturbation along one shared
    random hidden-space direction.

    This is the direction-level random control for M6.3.
    It is distinct from M5.1's independent per-token random noise.
    """

    _validate_reference(
        reference,
        relative_scale,
        attention_mask,
    )

    hidden_dim = reference.shape[-1]

    direction = torch.randn(
        hidden_dim,
        device=reference.device,
        dtype=torch.float32,
        generator=generator,
    )

    return _apply_direction(
        reference,
        direction,
        relative_scale,
        attention_mask,
    )
