
import torch


STAGE_NAMES = [
    "embedding",
    "layer_1",
    "layer_2",
    "layer_3",
    "layer_4",
    "layer_5",
    "layer_6",
]


def measure_perturbation_propagation(
    original_hidden_states,
    perturbed_hidden_states,
    attention_mask,
    epsilon=1e-12,
):
    """
    Measure perturbation propagation across DistilBERT's seven hidden states.

    Inputs:
        original_hidden_states: sequence of 7 tensors [batch, seq, hidden]
        perturbed_hidden_states: sequence of 7 tensors [batch, seq, hidden]
        attention_mask: [batch, seq], where 1 marks valid tokens

    Returns:
        Dictionary containing per-example metrics and stage-level summaries.

    Relative differences are calculated per token, then averaged over
    valid tokens in each example. Padding is excluded.
    """
    if len(original_hidden_states) != 7 or len(perturbed_hidden_states) != 7:
        raise ValueError("Expected exactly 7 hidden states for DistilBERT.")

    if attention_mask.ndim != 2:
        raise ValueError("attention_mask must have shape [batch, seq].")

    valid_mask = attention_mask.bool()

    if not valid_mask.any(dim=1).all():
        raise ValueError("Every example must contain at least one valid token.")

    batch_size, seq_len = attention_mask.shape

    for original, perturbed in zip(
        original_hidden_states, perturbed_hidden_states
    ):
        if original.shape != perturbed.shape:
            raise ValueError("Original and perturbed states must have matching shapes.")
        if original.ndim != 3:
            raise ValueError("Hidden states must have shape [batch, seq, hidden].")
        if original.shape[:2] != (batch_size, seq_len):
            raise ValueError("Hidden-state dimensions must match attention_mask.")
        if not torch.isfinite(original).all() or not torch.isfinite(perturbed).all():
            raise ValueError("Hidden states contain non-finite values.")

    per_example = {
        "absolute_difference": [],
        "relative_difference": [],
        "cosine_similarity": [],
    }

    for original, perturbed in zip(
        original_hidden_states, perturbed_hidden_states
    ):
        original = original.float()
        perturbed = perturbed.float()

        difference = perturbed - original

        absolute = torch.linalg.vector_norm(difference, dim=-1)
        original_norm = torch.linalg.vector_norm(original, dim=-1)

        relative = absolute / (original_norm + epsilon)

        cosine = torch.nn.functional.cosine_similarity(
            original, perturbed, dim=-1, eps=epsilon
        )

        # Average valid tokens separately for each example.
        mask = valid_mask.to(device=original.device)
        counts = mask.sum(dim=1)

        absolute_mean = (absolute * mask).sum(dim=1) / counts
        relative_mean = (relative * mask).sum(dim=1) / counts
        cosine_mean = (cosine * mask).sum(dim=1) / counts

        per_example["absolute_difference"].append(
            absolute_mean.detach().cpu()
        )
        per_example["relative_difference"].append(
            relative_mean.detach().cpu()
        )
        per_example["cosine_similarity"].append(
            cosine_mean.detach().cpu()
        )

    absolute = torch.stack(per_example["absolute_difference"], dim=1)
    relative = torch.stack(per_example["relative_difference"], dim=1)
    cosine = torch.stack(per_example["cosine_similarity"], dim=1)

    baseline = relative[:, 0:1]

    amplification = relative / baseline.clamp_min(epsilon)

    incremental_gain = torch.full_like(relative, float("nan"))
    incremental_gain[:, 1:] = (
        relative[:, 1:] / relative[:, :-1].clamp_min(epsilon)
    )

    finite_depth_growth = torch.full_like(relative, float("nan"))
    for layer in range(1, 7):
        ratio = relative[:, layer] / baseline[:, 0].clamp_min(epsilon)
        finite_depth_growth[:, layer] = torch.log(
            ratio.clamp_min(epsilon)
        ) / layer

    results = {
        "stage_names": STAGE_NAMES,
        "per_example": {
            "absolute_difference": absolute,
            "relative_difference": relative,
            "amplification": amplification,
            "incremental_gain": incremental_gain,
            "finite_depth_growth": finite_depth_growth,
            "cosine_similarity": cosine,
        },
        "summary": [],
    }

    for stage_index, stage_name in enumerate(STAGE_NAMES):
        results["summary"].append({
            "stage": stage_index,
            "stage_name": stage_name,
            "mean_absolute_difference": absolute[:, stage_index].mean().item(),
            "mean_relative_difference": relative[:, stage_index].mean().item(),
            "mean_amplification": amplification[:, stage_index].mean().item(),
            "mean_incremental_gain": (
                incremental_gain[:, stage_index].mean().item()
                if stage_index > 0 else None
            ),
            "mean_finite_depth_growth": (
                finite_depth_growth[:, stage_index].mean().item()
                if stage_index > 0 else None
            ),
            "mean_cosine_similarity": cosine[:, stage_index].mean().item(),
        })

    return results
