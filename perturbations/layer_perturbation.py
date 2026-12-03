
import torch


def forward_with_layer_perturbation(
    model,
    input_ids,
    attention_mask,
    perturbation,
    injection_stage,
):
    """
    Inject a perturbation at a selected DistilBERT stage.

    Stages:
        0: After embeddings
        1-6: After the corresponding Transformer layer

    Returns:
        Tuple of seven hidden states.
        States before injection are unchanged.
        The injection-stage state includes the perturbation.
    """

    if not hasattr(model, "embeddings") or not hasattr(model, "transformer"):
        raise TypeError("Expected a DistilBERT base encoder model")

    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape [batch, sequence]")

    if attention_mask.shape != input_ids.shape:
        raise ValueError("attention_mask shape must match input_ids")

    if not isinstance(perturbation, torch.Tensor):
        raise TypeError("perturbation must be a PyTorch tensor")

    if perturbation.ndim != 3:
        raise ValueError(
            "perturbation must have shape [batch, sequence, hidden]"
        )

    if not torch.isfinite(perturbation).all():
        raise ValueError("Perturbation contains non-finite values")

    if not isinstance(injection_stage, int) or not 0 <= injection_stage <= 6:
        raise ValueError("injection_stage must be an integer from 0 to 6")

    # Compute embeddings once.
    hidden = model.embeddings(input_ids)

    if perturbation.shape != hidden.shape:
        raise ValueError(
            f"Perturbation shape {perturbation.shape} "
            f"does not match hidden-state shape {hidden.shape}"
        )

    perturbation = perturbation.to(
        device=hidden.device,
        dtype=hidden.dtype,
    )

    extended_mask = attention_mask.to(
        device=hidden.device,
        dtype=torch.bool,
    )[:, None, None, :]

    hidden_states = []

    # Injection at stage 0: embedding output.
    if injection_stage == 0:
        hidden = hidden + perturbation

    hidden_states.append(hidden)

    # Execute Transformer layers.
    for layer_index, layer in enumerate(model.transformer.layer, start=1):

        hidden = layer(
            hidden,
            attention_mask=extended_mask,
        )

        # Inject after the selected Transformer layer.
        if injection_stage == layer_index:
            hidden = hidden + perturbation

        hidden_states.append(hidden)

    if len(hidden_states) != 7:
        raise RuntimeError("Expected exactly seven hidden states")

    return tuple(hidden_states)
