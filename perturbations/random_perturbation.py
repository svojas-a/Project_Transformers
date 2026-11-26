
import torch


def generate_random_perturbation(
    reference,
    relative_scale,
    attention_mask=None,
    generator=None,
):
    """
    Generate norm-matched random perturbations for token representations.

    Args:
        reference: Tensor of shape [batch, sequence_length, hidden_dim].
        relative_scale: Relative perturbation magnitude.
        attention_mask: Optional [batch, sequence_length] mask.
        generator: Optional PyTorch random generator.

    Returns:
        Perturbation tensor with the same shape and dtype as reference.
    """

    if not isinstance(reference, torch.Tensor):
        raise TypeError("reference must be a PyTorch tensor")

    if reference.ndim != 3:
        raise ValueError("Expected [batch, sequence, hidden_dim] tensor")

    if not reference.is_floating_point():
        raise TypeError("reference must have a floating-point dtype")

    if relative_scale <= 0:
        raise ValueError("relative_scale must be positive")

    batch_size, sequence_length, hidden_dim = reference.shape

    # Generate random directions in float32 for numerical stability.
    noise = torch.randn(
        reference.shape,
        device=reference.device,
        dtype=torch.float32,
        generator=generator,
    )

    # Normalize each token's random direction.
    noise_norm = torch.linalg.vector_norm(
        noise, dim=-1, keepdim=True
    ).clamp_min(1e-12)

    unit_noise = noise / noise_norm

    # Match perturbation magnitude to each token's representation norm.
    reference_float = reference.float()

    reference_norm = torch.linalg.vector_norm(
        reference_float, dim=-1, keepdim=True
    )

    perturbation = (
        relative_scale * reference_norm * unit_noise
    )

    # Exclude padding positions.
    if attention_mask is not None:
        if attention_mask.shape != (batch_size, sequence_length):
            raise ValueError("attention_mask has an incompatible shape")

        mask = attention_mask.to(
            device=reference.device,
            dtype=torch.bool,
        ).unsqueeze(-1)

        perturbation = perturbation * mask

    return perturbation.to(dtype=reference.dtype)
