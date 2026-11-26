
import torch


def forward_with_embedding_perturbation(
    model,
    input_ids,
    attention_mask,
    perturbation,
):
    """
    Inject perturbation after DistilBERT embeddings
    and collect embedding + six transformer-layer states.
    """

    if not hasattr(model, "embeddings") or not hasattr(model, "transformer"):
        raise TypeError("Expected a DistilBERT base encoder model")

    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape [batch, sequence]")

    if attention_mask.shape != input_ids.shape:
        raise ValueError("attention_mask shape must match input_ids")

    if not torch.isfinite(perturbation).all():
        raise ValueError("Perturbation contains non-finite values")

    # Calculate embeddings exactly once.
    embeddings = model.embeddings(input_ids)

    if perturbation.shape != embeddings.shape:
        raise ValueError(
            f"Perturbation shape {perturbation.shape} "
            f"does not match embedding shape {embeddings.shape}"
        )

    perturbed_embeddings = embeddings + perturbation.to(
        device=embeddings.device,
        dtype=embeddings.dtype,
    )

    # SDPA-compatible mask:
    # [batch, 1, 1, sequence], True means token is allowed.
    extended_mask = attention_mask.to(
        device=embeddings.device,
        dtype=torch.bool,
    )[:, None, None, :]

    # Save embedding output as hidden state 0.
    hidden_states = [perturbed_embeddings]

    hidden = perturbed_embeddings

    # Execute all six transformer blocks.
    for layer in model.transformer.layer:
        hidden = layer(
            hidden,
            attention_mask=extended_mask,
        )
        hidden_states.append(hidden)

    if len(hidden_states) != 7:
        raise RuntimeError("Expected seven hidden states")

    return tuple(hidden_states)
