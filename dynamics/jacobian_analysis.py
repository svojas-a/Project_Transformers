
import torch


def _get_layer_output(layer, hidden, extended_mask):
    output = layer(hidden, attn_mask=extended_mask)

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
    if hidden_state.ndim != 3:
        raise ValueError("hidden_state must have shape [batch, sequence, hidden].")

    batch_size, sequence_length, hidden_dim = hidden_state.shape

    if analysis_mask.shape != (batch_size, sequence_length):
        raise ValueError("analysis_mask shape mismatch.")

    if direction.ndim == 1:
        if direction.shape[0] != hidden_dim:
            raise ValueError("Direction dimension mismatch.")

        direction = direction.view(1, 1, hidden_dim).expand(
            batch_size, sequence_length, hidden_dim
        )

    elif direction.ndim == 3:
        if direction.shape != hidden_state.shape:
            raise ValueError("3D direction shape mismatch.")
    else:
        raise ValueError("Direction must be [hidden] or [batch, sequence, hidden].")

    direction = direction.to(
        device=hidden_state.device,
        dtype=hidden_state.dtype,
    )

    mask = analysis_mask.to(
        device=hidden_state.device,
        dtype=torch.bool,
    )

    direction_norm = torch.linalg.vector_norm(
        direction.float(), dim=-1, keepdim=True
    )

    if (direction_norm[mask] <= epsilon).any():
        raise ValueError("Direction has zero norm at an analyzed token.")

    unit_direction = direction / direction_norm.to(
        direction.dtype
    ).clamp_min(epsilon)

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
    if not hasattr(model, "transformer"):
        raise TypeError("Expected a DistilBERT base encoder model.")

    if not isinstance(layer_index, int) or not 0 <= layer_index < 6:
        raise ValueError("layer_index must be from 0 to 5.")

    if model.training:
        raise ValueError("Model must be in eval() mode.")

    if hidden_state.ndim != 3:
        raise ValueError("hidden_state must be 3D.")

    if attention_mask.shape != hidden_state.shape[:2]:
        raise ValueError("Attention mask shape mismatch.")

    if finite_difference_scale <= 0:
        raise ValueError("finite_difference_scale must be positive.")

    if analysis_mask is None:
        analysis_mask = attention_mask.bool()
    else:
        analysis_mask = (
            analysis_mask.bool() & attention_mask.bool()
        )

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

    # Preserve the original JVP and finite-difference calculations.
    with torch.enable_grad():
        baseline_output, jvp_output = torch.autograd.functional.jvp(
            block_forward,
            hidden,
            tangent,
            create_graph=False,
            strict=False,
        )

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

    fd_norm = torch.linalg.vector_norm(
        finite_difference, dim=-1
    )

    input_norm_per_example = torch.sqrt(
        ((input_norm.square()) * mask).sum(dim=1)
    )

    hidden_norm = torch.linalg.vector_norm(
        hidden.float(), dim=-1
    )
    output_norm = torch.linalg.vector_norm(
        baseline_output.float(), dim=-1
    )
    hidden_norm_per_example = torch.sqrt(
        ((hidden_norm.square()) * mask).sum(dim=1)
    )
    output_norm_per_example = torch.sqrt(
        ((output_norm.square()) * mask).sum(dim=1)
    )

    jvp_norm_per_example = torch.sqrt(
        ((jvp_norm.square()) * mask).sum(dim=1)
    )

    fd_norm_per_example = torch.sqrt(
        ((fd_norm.square()) * mask).sum(dim=1)
    )

    directional_gain = (
        jvp_norm_per_example
        / input_norm_per_example.clamp_min(epsilon)
    )
    relative_gain = (
        directional_gain
        * hidden_norm_per_example
        / output_norm_per_example.clamp_min(epsilon)
    )

    finite_difference_gain = (
        fd_norm_per_example
        / input_norm_per_example.clamp_min(epsilon)
    )

    discrepancy = (
        (directional_gain - finite_difference_gain).abs()
        / directional_gain.abs().clamp_min(epsilon)
    )

    # Keep results on the current device.
    # The runner can transfer them together when saving a batch.
    return {
        "layer_index": layer_index,
        "layer_name": f"layer_{layer_index + 1}",
        "directional_gain": directional_gain.detach(),
        "input_activation_norm": hidden_norm_per_example.detach(),
        "output_activation_norm": output_norm_per_example.detach(),
        "relative_gain": relative_gain.detach(),
        "finite_difference_gain": finite_difference_gain.detach(),
        "relative_discrepancy": discrepancy.detach(),
    }
