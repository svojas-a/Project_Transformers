
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding

from models.load_pretrained import load_pretrained_model
from data.load_datasets import load_and_tokenize

from perturbations.pca_perturbation import (
    load_pca_directions,
    generate_pca_perturbation,
)

from perturbations.layer_perturbation import (
    forward_with_layer_perturbation,
)

from dynamics.amplification import (
    measure_perturbation_propagation,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATASETS = ["sst2", "mnli", "conll2003"]

MAX_SAMPLES = 16
MAX_LENGTH = 128
BATCH_SIZE = 4

PERTURBATION_SCALE = 1e-3
NUM_DIRECTIONS = 10
RANDOM_SEED = 42

PCA_DIR = Path("results/processed/pca")

OUTPUT_DIR = Path(
    "results/processed/pca_perturbation_pilot"
)


# --------------------------------------------------
# DATA LOADER
# --------------------------------------------------

def create_dataloader(samples, tokenizer, batch_size, dataset_name):

    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        return_tensors="pt",
    )

    def collate_with_indices(indices):

        features = []
        original_labels = []

        for index in indices:

            features.append({
                "input_ids": samples[index]["input_ids"],
                "attention_mask": samples[index]["attention_mask"],
            })

            if dataset_name == "conll2003":
                original_labels.append(
                    list(samples[index]["labels"])
                )
            else:
                original_labels.append(
                    int(samples[index]["label"])
                )

        batch = collator(features)

        batch["example_index"] = torch.tensor(
            indices,
            dtype=torch.long,
        )

        if dataset_name == "conll2003":

            max_length = batch["input_ids"].shape[1]
            padded_labels = []

            for label_sequence in original_labels:

                padding_length = max_length - len(label_sequence)

                if padding_length < 0:
                    raise ValueError(
                        "CoNLL label sequence exceeds input length."
                    )

                if tokenizer.padding_side == "right":
                    padded = (
                        label_sequence + [-100] * padding_length
                    )
                else:
                    padded = (
                        [-100] * padding_length + label_sequence
                    )

                padded_labels.append(padded)

            batch["labels"] = torch.tensor(
                padded_labels,
                dtype=torch.long,
            )

        else:
            batch["labels"] = torch.tensor(
                original_labels,
                dtype=torch.long,
            )

        return batch

    return DataLoader(
        range(len(samples)),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_with_indices,
    )


# --------------------------------------------------
# ANALYSIS MASK
# --------------------------------------------------

def create_analysis_mask(dataset_name, batch):

    attention_mask = batch["attention_mask"]

    if dataset_name in ["sst2", "mnli"]:

        analysis_mask = torch.zeros_like(
            attention_mask,
            dtype=torch.bool,
        )

        analysis_mask[:, 0] = True

    elif dataset_name == "conll2003":

        # First subtokens only. Special tokens, continuation
        # subtokens and padding have label -100.
        analysis_mask = batch["labels"] != -100

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    return analysis_mask & attention_mask.bool()


# --------------------------------------------------
# RANDOM DIRECTION GENERATION
# --------------------------------------------------

def generate_random_directions(
    hidden_dim,
    count,
    device,
    generator,
):
    """
    Generate independent shared hidden-space directions.

    Each direction is reused across all batches for one
    experiment replicate.
    """

    directions = torch.randn(
        count,
        hidden_dim,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )

    return directions


# --------------------------------------------------
# DIRECTION LOADING
# --------------------------------------------------

def get_experiment_directions(
    dataset_name,
    stage_index,
    hidden_dim,
    device,
    generator,
):
    """
    Return dominant, low-variance and random directions.

    PCA directions are loaded from the artifact corresponding
    to the injection stage.
    """

    pca_path = (
        PCA_DIR
        / dataset_name
        / f"{[
            'embedding',
            'layer_1',
            'layer_2',
            'layer_3',
            'layer_4',
            'layer_5',
            'layer_6',
        ][stage_index]}_pca.npz"
    )

    if not pca_path.exists():
        raise FileNotFoundError(
            f"Missing PCA artifact: {pca_path}"
        )

    dominant = load_pca_directions(
        pca_path,
        direction_type="dominant",
        device=device,
    )

    low_variance = load_pca_directions(
        pca_path,
        direction_type="low_variance",
        device=device,
    )

    if dominant.shape[0] < NUM_DIRECTIONS:
        raise ValueError("Insufficient dominant PCA directions")

    if low_variance.shape[0] < NUM_DIRECTIONS:
        raise ValueError("Insufficient low-variance PCA directions")

    if dominant.shape[1] != hidden_dim:
        raise ValueError("Dominant PCA hidden dimension mismatch")

    if low_variance.shape[1] != hidden_dim:
        raise ValueError("Low-variance PCA hidden dimension mismatch")

    random_directions = generate_random_directions(
        hidden_dim=hidden_dim,
        count=NUM_DIRECTIONS,
        device=device,
        generator=generator,
    )

    return {
        "dominant": dominant[:NUM_DIRECTIONS],
        "low_variance": low_variance[:NUM_DIRECTIONS],
        "random": random_directions,
    }


# --------------------------------------------------
# METRIC RECORDING
# --------------------------------------------------

def record_experiment_metrics(
    metrics,
    dataset_name,
    example_indices,
    labels,
    analysis_mask,
    direction_type,
    direction_index,
    injection_stage,
    per_example_records,
    per_token_records,
):

    example_metrics = metrics["per_example"]

    absolute = example_metrics["absolute_difference"].numpy()
    relative = example_metrics["relative_difference"].numpy()
    amplification = example_metrics["amplification"].numpy()
    incremental = example_metrics["incremental_gain"].numpy()
    growth = example_metrics["finite_depth_growth"].numpy()
    cosine = example_metrics["cosine_similarity"].numpy()

    stage_names = metrics["stage_names"]

    for local_index, example_index in enumerate(example_indices):

        for stage_index, stage_name in enumerate(stage_names):

            record = {
                "dataset": dataset_name,
                "example_index": example_index,
                "direction_type": direction_type,
                "direction_index": direction_index,
                "injection_stage": injection_stage,
                "injection_stage_name": stage_names[injection_stage],
                "stage": stage_index,
                "stage_name": stage_name,

                "absolute_difference": float(
                    absolute[local_index, stage_index]
                ),

                "relative_difference": float(
                    relative[local_index, stage_index]
                ),

                "amplification": float(
                    amplification[local_index, stage_index]
                ),

                "incremental_gain": float(
                    incremental[local_index, stage_index]
                ),

                "finite_depth_growth": float(
                    growth[local_index, stage_index]
                ),

                "cosine_similarity": float(
                    cosine[local_index, stage_index]
                ),
            }

            if dataset_name != "conll2003":
                record["task_label"] = int(labels[local_index])

            per_example_records.append(record)

    # --------------------------------------------------
    # Per-token records
    # --------------------------------------------------

    token_metrics = metrics["per_token"]

    token_absolute = token_metrics["absolute_difference"].numpy()
    token_relative = token_metrics["relative_difference"].numpy()
    token_cosine = token_metrics["cosine_similarity"].numpy()

    mask_array = analysis_mask.detach().cpu().numpy()
    labels_array = labels.detach().cpu().numpy()

    for local_index, example_index in enumerate(example_indices):

        selected_positions = mask_array[local_index].nonzero()[0]

        for token_position in selected_positions:

            for stage_index, stage_name in enumerate(stage_names):

                record = {
                    "dataset": dataset_name,
                    "example_index": example_index,
                    "token_position": int(token_position),
                    "direction_type": direction_type,
                    "direction_index": direction_index,
                    "injection_stage": injection_stage,
                    "injection_stage_name": stage_names[injection_stage],
                    "stage": stage_index,
                    "stage_name": stage_name,

                    "absolute_difference": float(
                        token_absolute[
                            local_index,
                            stage_index,
                            token_position,
                        ]
                    ),

                    "relative_difference": float(
                        token_relative[
                            local_index,
                            stage_index,
                            token_position,
                        ]
                    ),

                    "cosine_similarity": float(
                        token_cosine[
                            local_index,
                            stage_index,
                            token_position,
                        ]
                    ),
                }

                if dataset_name == "conll2003":
                    record["token_label"] = int(
                        labels_array[local_index, token_position]
                    )
                else:
                    record["task_label"] = int(labels_array[local_index])

                per_token_records.append(record)


# --------------------------------------------------
# DATASET PROCESSING
# --------------------------------------------------

def process_dataset(
    dataset_name,
    tokenizer,
    model,
    device,
):

    print("\n" + "=" * 70)
    print(f"M6.5 PCA PERTURBATION PILOT: {dataset_name.upper()}")
    print("=" * 70)

    result = load_and_tokenize(
        dataset_name=dataset_name,
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
        max_samples=MAX_SAMPLES,
    )

    if dataset_name == "conll2003":
        tokenized_dataset, label_names = result
    else:
        tokenized_dataset = result
        label_names = None

    samples = tokenized_dataset["train"]

    dataloader = create_dataloader(
        samples=samples,
        tokenizer=tokenizer,
        batch_size=BATCH_SIZE,
        dataset_name=dataset_name,
    )

    generator = torch.Generator(device=device)
    generator.manual_seed(RANDOM_SEED)

    per_example_records = []
    per_token_records = []

    skipped_stages = []

    # --------------------------------------------------
    # Iterate over injection stages
    # --------------------------------------------------

    for injection_stage in range(7):

        stage_name = [
            "embedding",
            "layer_1",
            "layer_2",
            "layer_3",
            "layer_4",
            "layer_5",
            "layer_6",
        ][injection_stage]

        pca_path = (
            PCA_DIR / dataset_name / f"{stage_name}_pca.npz"
        )

        # SST2/MNLI CLS embedding population has zero variance.
        if not pca_path.exists():
            raise FileNotFoundError(pca_path)

        with __import__("numpy").load(
            pca_path,
            allow_pickle=False,
        ) as pca_data:
            pca_status = str(pca_data["status"].item())

        if pca_status != "fitted":
            print(
                f"Skipping {dataset_name}/{stage_name}: "
                f"PCA status is {pca_status}"
            )

            skipped_stages.append({
                "stage": injection_stage,
                "stage_name": stage_name,
                "reason": pca_status,
            })

            continue

        print(f"\nInjection stage: {stage_name}")

        directions = get_experiment_directions(
            dataset_name=dataset_name,
            stage_index=injection_stage,
            hidden_dim=768,
            device=device,
            generator=generator,
        )

        # --------------------------------------------------
        # Iterate over batches
        # --------------------------------------------------

        for batch_number, batch in enumerate(dataloader):

            print(
                f"  Batch {batch_number + 1}/{len(dataloader)}"
            )

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            analysis_mask = create_analysis_mask(
                dataset_name,
                batch,
            ).to(device)

            # Perturb only positions represented in PCA calibration.
            perturbation_mask = (
                attention_mask.bool() & analysis_mask
            )

            labels = batch["labels"]

            example_indices = batch["example_index"].tolist()

            with torch.no_grad():

                # Baseline forward pass.
                baseline_output = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                )

                baseline_states = baseline_output.hidden_states

                reference = baseline_states[injection_stage]

                # --------------------------------------------------
                # Dominant, low-variance and random directions
                # --------------------------------------------------

                for direction_type, direction_set in directions.items():

                    for direction_index, direction in enumerate(direction_set):

                        perturbation = generate_pca_perturbation(
                            reference=reference,
                            direction=direction,
                            relative_scale=PERTURBATION_SCALE,
                            attention_mask=perturbation_mask,
                        )

                        perturbed_states = forward_with_layer_perturbation(
                            model=model,
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            perturbation=perturbation,
                            injection_stage=injection_stage,
                        )

                        metrics = measure_perturbation_propagation(
                            original_hidden_states=baseline_states,
                            perturbed_hidden_states=perturbed_states,
                            attention_mask=attention_mask,
                            analysis_mask=analysis_mask,
                            reference_stage=injection_stage,
                        )

                        record_experiment_metrics(
                            metrics=metrics,
                            dataset_name=dataset_name,
                            example_indices=example_indices,
                            labels=labels,
                            analysis_mask=analysis_mask,
                            direction_type=direction_type,
                            direction_index=direction_index,
                            injection_stage=injection_stage,
                            per_example_records=per_example_records,
                            per_token_records=per_token_records,
                        )

    # --------------------------------------------------
    # Build DataFrames
    # --------------------------------------------------

    per_example_df = pd.DataFrame(per_example_records)
    per_token_df = pd.DataFrame(per_token_records)

    if per_example_df.empty:
        raise RuntimeError(
            f"No experiments completed for {dataset_name}"
        )

    summary_df = (
        per_example_df
        .groupby(
            [
                "dataset",
                "direction_type",
                "injection_stage",
                "injection_stage_name",
                "stage",
                "stage_name",
            ],
            as_index=False,
        )
        .agg(
            num_examples=("example_index", "nunique"),
            num_observations=("example_index", "count"),

            mean_absolute_difference=(
                "absolute_difference", "mean"
            ),

            mean_relative_difference=(
                "relative_difference", "mean"
            ),

            mean_amplification=(
                "amplification", "mean"
            ),

            std_amplification=(
                "amplification", "std"
            ),

            mean_incremental_gain=(
                "incremental_gain", "mean"
            ),

            mean_finite_depth_growth=(
                "finite_depth_growth", "mean"
            ),

            mean_cosine_similarity=(
                "cosine_similarity", "mean"
            ),
        )
    )

    # --------------------------------------------------
    # Save outputs
    # --------------------------------------------------

    dataset_output = OUTPUT_DIR / dataset_name
    dataset_output.mkdir(parents=True, exist_ok=True)

    per_example_df.to_csv(
        dataset_output / "per_example_metrics.csv",
        index=False,
    )

    per_token_df.to_csv(
        dataset_output / "per_token_metrics.csv",
        index=False,
    )

    summary_df.to_csv(
        dataset_output / "stage_summary.csv",
        index=False,
    )

    metadata = {
        "dataset": dataset_name,
        "split": "train",
        "num_examples": len(samples),
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "perturbation_scale": PERTURBATION_SCALE,
        "num_directions_per_type": NUM_DIRECTIONS,
        "random_seed": RANDOM_SEED,
        "model": "distilbert-base-uncased",
        "injection_stages": 7,
        "direction_types": [
            "dominant",
            "low_variance",
            "random",
        ],
        "representation": {
            "sst2": "CLS only",
            "mnli": "CLS only",
            "conll2003": "First subtokens only",
        }[dataset_name],
        "perturbation_method": (
            "Norm-matched shared hidden-space directions; "
            "PCA components from corresponding injection stage"
        ),
        "skipped_stages": skipped_stages,
        "saved_outputs": [
            "per_example_metrics.csv",
            "per_token_metrics.csv",
            "stage_summary.csv",
            "metadata.json",
        ],
    }

    with open(
        dataset_output / "metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\nStage summary:")
    print(summary_df.to_string(index=False))

    print(f"\nSaved results to: {dataset_output}")

    return summary_df


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    tokenizer, model, device = load_pretrained_model()
    model.eval()

    all_summaries = []

    for dataset_name in DATASETS:

        summary = process_dataset(
            dataset_name=dataset_name,
            tokenizer=tokenizer,
            model=model,
            device=device,
        )

        all_summaries.append(summary)

    combined_summary = pd.concat(
        all_summaries,
        ignore_index=True,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    combined_summary.to_csv(
        OUTPUT_DIR / "cross_dataset_summary.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("M6.5 PCA PERTURBATION PILOT COMPLETED")
    print("=" * 70)

    print(combined_summary.to_string(index=False))


if __name__ == "__main__":
    main()
