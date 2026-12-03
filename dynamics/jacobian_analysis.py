
import torch


def _get_layer_output(layer, hidden, extended_mask):
    """
    Handle DistilBERT layer outputs across Transformers versions.
    Some versions return a tensor; others return a tuple.
    """
    output = layer(hidden, attention_mask=extended_mask)

    if isinstance(output, (tuple, list)):
        output = output[0]

    if not isinstance(output, torch.Tensor):
        raise TypeError("Transformer layer did not return a tensor.")

    return output


def build_directional_tangent(
    hidden_state,
    direction,
    analysis_mask,
    epsilon=1e-12,
):
    """
    Construct a norm-matched tangent for Jacobian analysis.

    hidden_state:  [batch, sequence, hidden]
    direction:     [hidden] or [batch, sequence, hidden]
    analysis_mask: [batch, sequence]

    The same hidden-space direction is applied at every analyzed token.
    """
    if hidden_state.ndim != 3:
        raise ValueError("hidden_state must have shape [batch, sequence, hidden].")

    batch_size, sequence_length, hidden_dim = hidden_state.shape

    if analysis_mask.shape != (batch_size, sequence_length):
        raise ValueError("analysis_mask must match hidden_state batch and sequence dimensions.")

    if direction.ndim == 1:
        if direction.shape[0] != hidden_dim:
            raise ValueError("Direction dimension does not match hidden dimension.")
        direction = direction.view(1, 1, hidden_dim).expand(
            batch_size, sequence_length, hidden_dim
        )

    elif direction.ndim == 3:
        if direction.shape != hidden_state.shape:
            raise ValueError("A 3D direction must match hidden_state shape.")

    else:
        raise ValueError("direction must have shape [hidden] or [batch, sequence, hidden].")

    if not torch.isfinite(direction).all():
        raise ValueError("Direction contains non-finite values.")

    mask = analysis_mask.to(
        device=hidden_state.device,
        dtype=torch.bool,
    )

    if not mask.any(dim=1).all():
        raise ValueError("Every example must contain an analyzed token.")

    direction = direction.to(
        device=hidden_state.device,
        dtype=hidden_state.dtype,
    )

    direction_norm = torch.linalg.vector_norm(
        direction.float(), dim=-1, keepdim=True
    )

    if (direction_norm[mask] <= epsilon).any():
        raise ValueError("Direction has zero norm at an analyzed token.")

    unit_direction = direction / direction_norm.to(direction.dtype).clamp_min(epsilon)

    hidden_norm = torch.linalg.vector_norm(
        hidden_state.float(), dim=-1, keepdim=True
    ).to(hidden_state.dtype)

    tangent = unit_direction * hidden_norm

    return tangent * mask.unsqueeze(-1).to(tangent.dtype)


def analyze_layer_jacobian(
    model,
    hidden_state,
    attention_mask,
    direction,
    layer_index,
    analysis_mask=None,
    finite_difference_scale=1e-3,
    epsilon=1e-12,
):
    """
    Analyze local directional sensitivity of one DistilBERT Transformer block.

    layer_index:
        0 = first Transformer block
        5 = sixth Transformer block

    Returns:
        Baseline block output
        JVP
        Directional gain per example
        Finite-difference gain per example
        Relative JVP / finite-difference discrepancy

    Gradients are enabled internally for JVP computation.
    """
    if not hasattr(model, "transformer"):
        raise TypeError("Expected a DistilBERT base encoder model.")

    if not isinstance(layer_index, int) or not 0 <= layer_index < 6:
        raise ValueError("layer_index must be an integer from 0 to 5.")

    if model.training:
        raise ValueError("Model must be in eval() mode for deterministic analysis.")

    if hidden_state.ndim != 3:
        raise ValueError("hidden_state must have shape [batch, sequence, hidden].")

    if attention_mask.shape != hidden_state.shape[:2]:
        raise ValueError("attention_mask must match hidden_state batch and sequence dimensions.")

    if not torch.isfinite(hidden_state).all():
        raise ValueError("hidden_state contains non-finite values.")

    if finite_difference_scale <= 0:
        raise ValueError("finite_difference_scale must be positive.")

    if analysis_mask is None:
        analysis_mask = attention_mask.bool()
    else:
        if analysis_mask.shape != attention_mask.shape:
            raise ValueError("analysis_mask must match attention_mask.")
        analysis_mask = analysis_mask.bool() & attention_mask.bool()

    if not analysis_mask.any(dim=1).all():
        raise ValueError("Every example must contain an analyzed token.")

    layer = model.transformer.layer[layer_index]

    hidden = hidden_state.detach()

    tangent = build_directional_tangent(
        hidden_state=hidden,
        direction=direction,
        analysis_mask=analysis_mask,
        epsilon=epsilon,
    ).detach()

    extended_mask = attention_mask.to(
        device=hidden.device,
        dtype=torch.bool,
    )[:, None, None, :]

    def block_forward(value):
        return _get_layer_output(layer, value, extended_mask)

    # JVP computes both F(h) and J(h)v.
    with torch.enable_grad():
        baseline_output, jvp_output = torch.autograd.functional.jvp(
            block_forward,
            hidden,
            tangent,
            create_graph=False,
            strict=False,
        )

        # Finite-difference approximation for numerical validation.
        perturbed_output = block_forward(
            hidden + finite_difference_scale * tangent
        )

    mask = analysis_mask.to(device=hidden.device)

    input_norm = torch.linalg.vector_norm(
        tangent.float(), dim=-1
    )

    jvp_norm = torch.linalg.vector_norm(
        jvp_output.float(), dim=-1
    )

    finite_difference = (
        perturbed_output.float() - baseline_output.float()
    ) / finite_difference_scale

    finite_difference_norm = torch.linalg.vector_norm(
        finite_difference, dim=-1
    )

    # Aggregate only analyzed token positions.
    input_norm_per_example = torch.sqrt(
        ((input_norm ** 2) * mask).sum(dim=1)
    )

    jvp_norm_per_example = torch.sqrt(
        ((jvp_norm ** 2) * mask).sum(dim=1)
    )

    fd_norm_per_example = torch.sqrt(
        ((finite_difference_norm ** 2) * mask).sum(dim=1)
    )

    directional_gain = (
        jvp_norm_per_example
        / input_norm_per_example.clamp_min(epsilon)
    )

    finite_difference_gain = (
        fd_norm_per_example
        / input_norm_per_example.clamp_min(epsilon)
    )

    discrepancy = (
        torch.abs(directional_gain - finite_difference_gain)
        / directional_gain.abs().clamp_min(epsilon)
    )

    return {
        "layer_index": layer_index,
        "layer_name": f"layer_{layer_index + 1}",
        "baseline_output": baseline_output.detach(),
        "jvp_output": jvp_output.detach(),
        "tangent": tangent.detach(),
        "directional_gain": directional_gain.detach().cpu(),
        "finite_difference_gain": finite_difference_gain.detach().cpu(),
        "relative_discrepancy": discrepancy.detach().cpu(),
        "mean_directional_gain": directional_gain.mean().item(),
        "mean_finite_difference_gain": finite_difference_gain.mean().item(),
        "mean_relative_discrepancy": discrepancy.mean().item(),
    }
