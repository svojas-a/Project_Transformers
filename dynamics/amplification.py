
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
    analysis_mask=None,
    reference_stage=0,
):
    """
    Measure perturbation propagation across seven DistilBERT stages.

    reference_stage:
        Stage at which perturbation is injected.
        Amplification is normalized relative to this stage.
    """

    if len(original_hidden_states) != 7:
        raise ValueError("Expected exactly 7 original hidden states.")

    if len(perturbed_hidden_states) != 7:
        raise ValueError("Expected exactly 7 perturbed hidden states.")

    if attention_mask.ndim != 2:
        raise ValueError("attention_mask must have shape [batch, sequence].")

    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")

    if not isinstance(reference_stage, int) or not 0 <= reference_stage <= 6:
        raise ValueError("reference_stage must be an integer from 0 to 6.")

    batch_size, seq_len = attention_mask.shape

    valid_mask = attention_mask.bool()

    if analysis_mask is not None:
        if analysis_mask.shape != attention_mask.shape:
            raise ValueError("analysis_mask must match attention_mask shape.")

        valid_mask = valid_mask & analysis_mask.bool()

    if not valid_mask.any(dim=1).all():
        raise ValueError(
            "Every example must contain at least one analyzed token."
        )

    for original, perturbed in zip(
        original_hidden_states,
        perturbed_hidden_states,
    ):
        if original.shape != perturbed.shape:
            raise ValueError(
                "Original and perturbed hidden-state shapes must match."
            )

        if original.ndim != 3:
            raise ValueError(
                "Hidden states must have shape [batch, sequence, hidden]."
            )

        if original.shape[:2] != (batch_size, seq_len):
            raise ValueError(
                "Hidden-state dimensions must match attention_mask."
            )

        if not torch.isfinite(original).all():
            raise ValueError("Original hidden states contain non-finite values.")

        if not torch.isfinite(perturbed).all():
            raise ValueError("Perturbed hidden states contain non-finite values.")

    per_token = {
        "absolute_difference": [],
        "relative_difference": [],
        "cosine_similarity": [],
    }

    per_example = {
        "absolute_difference": [],
        "relative_difference": [],
        "cosine_similarity": [],
    }

    for original, perturbed in zip(
        original_hidden_states,
        perturbed_hidden_states,
    ):
        original = original.float()
        perturbed = perturbed.float()

        difference = perturbed - original

        absolute = torch.linalg.vector_norm(difference, dim=-1)

        original_norm = torch.linalg.vector_norm(original, dim=-1)

        relative = absolute / (original_norm + epsilon)

        cosine = torch.nn.functional.cosine_similarity(
            original,
            perturbed,
            dim=-1,
            eps=epsilon,
        )

        mask = valid_mask.to(device=original.device)
        counts = mask.sum(dim=1).clamp_min(1)

        per_token["absolute_difference"].append(absolute.detach().cpu())
        per_token["relative_difference"].append(relative.detach().cpu())
        per_token["cosine_similarity"].append(cosine.detach().cpu())

        per_example["absolute_difference"].append(
            ((absolute * mask).sum(dim=1) / counts).detach().cpu()
        )

        per_example["relative_difference"].append(
            ((relative * mask).sum(dim=1) / counts).detach().cpu()
        )

        per_example["cosine_similarity"].append(
            ((cosine * mask).sum(dim=1) / counts).detach().cpu()
        )

    absolute = torch.stack(
        per_example["absolute_difference"], dim=1
    )

    relative = torch.stack(
        per_example["relative_difference"], dim=1
    )

    cosine = torch.stack(
        per_example["cosine_similarity"], dim=1
    )

    # Use the injection stage as the reference, not always stage 0.
    baseline = relative[:, reference_stage:reference_stage + 1]

    amplification = torch.full_like(relative, float("nan"))

    amplification[:, reference_stage:] = (
        relative[:, reference_stage:]
        / baseline.clamp_min(epsilon)
    )

    # Incremental gain is meaningful only from the injection stage onward.
    incremental_gain = torch.full_like(relative, float("nan"))

    for stage in range(reference_stage + 1, 7):
        incremental_gain[:, stage] = (
            relative[:, stage]
            / relative[:, stage - 1].clamp_min(epsilon)
        )

    # Finite-depth growth measured from the injection stage.
    finite_depth_growth = torch.full_like(relative, float("nan"))

    for stage in range(reference_stage, 7):
        depth = stage - reference_stage

        if depth == 0:
            finite_depth_growth[:, stage] = 0.0
        else:
            ratio = (
                relative[:, stage]
                / baseline[:, 0].clamp_min(epsilon)
            )

            finite_depth_growth[:, stage] = (
                torch.log(ratio.clamp_min(epsilon)) / depth
            )

    summary = {
        "absolute_difference": absolute.mean(dim=0),
        "relative_difference": relative.mean(dim=0),
        "amplification": torch.nanmean(amplification, dim=0),
        "incremental_gain": torch.nanmean(incremental_gain, dim=0),
        "finite_depth_growth": torch.nanmean(
            finite_depth_growth, dim=0
        ),
        "cosine_similarity": cosine.mean(dim=0),
    }

    return {
        "stage_names": STAGE_NAMES,
        "reference_stage": reference_stage,
        "analysis_mask": valid_mask.detach().cpu(),
        "summary": summary,
        "per_example": {
            "absolute_difference": absolute,
            "relative_difference": relative,
            "amplification": amplification,
            "incremental_gain": incremental_gain,
            "finite_depth_growth": finite_depth_growth,
            "cosine_similarity": cosine,
        },
        "per_token": {
            key: torch.stack(values, dim=1)
            for key, values in per_token.items()
        },
    }
