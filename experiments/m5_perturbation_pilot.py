
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding

from models.load_pretrained import load_pretrained_model
from data.load_datasets import load_and_tokenize

from perturbations.random_perturbation import (
    generate_random_perturbation,
)

from perturbations.input_perturbation import (
    forward_with_embedding_perturbation,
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
RANDOM_SEED = 42

OUTPUT_DIR = Path(
    "results/processed/perturbation_pilot"
)


# --------------------------------------------------
# DATA LOADER
# --------------------------------------------------


def create_dataloader(
    samples,
    tokenizer,
    batch_size,
    dataset_name,
):
    """
    Create batches while preserving example indices and labels.

    All task labels are returned under batch["labels"].
    CoNLL token labels are padded with -100 to match input length.
    """

    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        return_tensors="pt",
    )

    def collate_with_indices(indices):
        features = []
        original_labels = []

        for index in indices:
            features.append(
                {
                    "input_ids": samples[index]["input_ids"],
                    "attention_mask": samples[index]["attention_mask"],
                }
            )

            if dataset_name == "conll2003":
                original_labels.append(
                    list(samples[index]["labels"])
                )
            else:
                original_labels.append(
                    int(samples[index]["label"])
                )

        batch = collator(features)
        batch["example_index"] = torch.tensor(indices, dtype=torch.long)

        if dataset_name == "conll2003":
            max_length = batch["input_ids"].shape[1]
            padded_labels = []

            for label_sequence in original_labels:
                padding_length = max_length - len(label_sequence)

                if padding_length < 0:
                    raise ValueError(
                        "CoNLL label sequence is longer than its tokenized input."
                    )

                if tokenizer.padding_side == "right":
                    padded = label_sequence + [-100] * padding_length
                else:
                    padded = [-100] * padding_length + label_sequence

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

def create_analysis_mask(
    dataset_name,
    batch,
):
    """
    Select the positions used for perturbation analysis.

    SST-2:
        CLS position only.

    MNLI:
        CLS position only.

    CoNLL-2003:
        First subtokens only.
        Special tokens, padding and continuation subtokens
        are excluded using labels != -100.
    """

    attention_mask = batch["attention_mask"]

    if dataset_name in ["sst2", "mnli"]:

        analysis_mask = torch.zeros_like(
            attention_mask,
            dtype=torch.bool,
        )

        analysis_mask[:, 0] = True

    elif dataset_name == "conll2003":

        labels = batch["labels"]

        analysis_mask = labels != -100

    else:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}"
        )

    return analysis_mask & attention_mask.bool()


# --------------------------------------------------
# BATCH EXECUTION
# --------------------------------------------------

def run_batch(
    model,
    batch,
    device,
    generator,
    dataset_name,
):
    """
    Run baseline and perturbed forward passes,
    then calculate propagation metrics.
    """

    input_ids = batch["input_ids"].to(device)

    attention_mask = batch["attention_mask"].to(device)

    analysis_mask = create_analysis_mask(
        dataset_name,
        batch,
    ).to(device)

    with torch.no_grad():

        # Baseline forward pass.
        baseline_output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        baseline_states = baseline_output.hidden_states

        # Obtain embeddings before Transformer layers.
        embeddings = model.embeddings(input_ids)

        # Generate random perturbation.
        perturbation = generate_random_perturbation(
            reference=embeddings,
            relative_scale=PERTURBATION_SCALE,
            attention_mask=attention_mask,
            generator=generator,
        )

        # Perturbed forward pass.
        perturbed_states = forward_with_embedding_perturbation(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            perturbation=perturbation,
        )

        # Measure propagation only at selected positions.
        metrics = measure_perturbation_propagation(
            original_hidden_states=baseline_states,
            perturbed_hidden_states=perturbed_states,
            attention_mask=attention_mask,
            analysis_mask=analysis_mask,
        )

    return metrics


# --------------------------------------------------
# DATASET PROCESSING
# --------------------------------------------------

def process_dataset(
    dataset_name,
    tokenizer,
    model,
    device,
):

    print("\n" + "=" * 60)
    print(f"PERTURBATION PILOT: {dataset_name.upper()}")
    print("=" * 60)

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

    # --------------------------------------------------
    # Process batches
    # --------------------------------------------------

    for batch_number, batch in enumerate(dataloader):

        print(
            f"Processing batch {batch_number + 1}/"
            f"{len(dataloader)}"
        )

        example_indices = batch["example_index"].tolist()

        metrics = run_batch(
            model=model,
            batch=batch,
            device=device,
            generator=generator,
            dataset_name=dataset_name,
        )

        # Move masks and labels to CPU for record creation.
        analysis_mask = metrics["analysis_mask"].numpy()

        # create_dataloader() normalizes every task's labels to "labels".
        labels = batch["labels"].numpy()

        # --------------------------------------------------
        # Per-example metrics
        # --------------------------------------------------

        per_example = metrics["per_example"]

        absolute = per_example["absolute_difference"].numpy()
        relative = per_example["relative_difference"].numpy()
        amplification = per_example["amplification"].numpy()
        incremental = per_example["incremental_gain"].numpy()
        growth = per_example["finite_depth_growth"].numpy()
        cosine = per_example["cosine_similarity"].numpy()

        for local_index, example_index in enumerate(example_indices):

            for stage_index, stage_name in enumerate(
                metrics["stage_names"]
            ):

                record = {
                    "dataset": dataset_name,
                    "split": "train",
                    "example_index": example_index,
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
                    record["task_label"] = int(
                        labels[local_index]
                    )

                per_example_records.append(record)

        # --------------------------------------------------
        # Per-token metrics
        # --------------------------------------------------

        per_token = metrics["per_token"]

        token_absolute = per_token[
            "absolute_difference"
        ].numpy()

        token_relative = per_token[
            "relative_difference"
        ].numpy()

        token_cosine = per_token[
            "cosine_similarity"
        ].numpy()

        for local_index, example_index in enumerate(example_indices):

            selected_positions = (
                analysis_mask[local_index].nonzero()[0]
            )

            for token_position in selected_positions:

                if dataset_name == "conll2003":
                    token_label = int(
                        labels[local_index, token_position]
                    )
                else:
                    token_label = None

                for stage_index, stage_name in enumerate(
                    metrics["stage_names"]
                ):

                    record = {
                        "dataset": dataset_name,
                        "split": "train",
                        "example_index": example_index,
                        "token_position": int(token_position),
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
                        record["token_label"] = token_label
                    else:
                        record["task_label"] = int(
                            labels[local_index]
                        )

                    per_token_records.append(record)

    # --------------------------------------------------
    # Convert records to DataFrames
    # --------------------------------------------------

    per_example_df = pd.DataFrame(
        per_example_records
    )

    per_token_df = pd.DataFrame(
        per_token_records
    )

    # --------------------------------------------------
    # Stage-level summary
    # --------------------------------------------------

    summary_df = (
        per_example_df
        .groupby(
            ["dataset", "stage", "stage_name"],
            as_index=False,
        )
        .agg(
            num_examples=("example_index", "nunique"),

            mean_absolute_difference=(
                "absolute_difference", "mean"
            ),

            std_absolute_difference=(
                "absolute_difference", "std"
            ),

            mean_relative_difference=(
                "relative_difference", "mean"
            ),

            std_relative_difference=(
                "relative_difference", "std"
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

    dataset_output.mkdir(
        parents=True,
        exist_ok=True,
    )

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

    # --------------------------------------------------
    # Metadata
    # --------------------------------------------------

    representation_description = {
        "sst2": "CLS representation only",
        "mnli": "CLS representation only",
        "conll2003": (
            "First-subtoken representations only; "
            "special tokens, padding and continuation subtokens excluded"
        ),
    }

    metadata = {
        "dataset": dataset_name,
        "split": "train",

        "num_examples": len(samples),

        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,

        "perturbation_scale": PERTURBATION_SCALE,
        "random_seed": RANDOM_SEED,

        "model": "distilbert-base-uncased",

        "num_stages": 7,

        "label_names": label_names,

        "representation": representation_description[
            dataset_name
        ],

        "perturbation_method": (
            "Random Gaussian perturbation applied "
            "after the embedding module"
        ),

        "metric_population": (
            "Selected positions defined by analysis_mask"
        ),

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

        json.dump(
            metadata,
            file,
            indent=4,
        )

    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    print("\nStage summary:")

    print(
        summary_df.to_string(index=False)
    )

    print("\nSaved outputs:")

    print(f"  {dataset_output / 'per_example_metrics.csv'}")
    print(f"  {dataset_output / 'per_token_metrics.csv'}")
    print(f"  {dataset_output / 'stage_summary.csv'}")
    print(f"  {dataset_output / 'metadata.json'}")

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

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined_summary.to_csv(
        OUTPUT_DIR / "cross_dataset_summary.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("M5.5 CROSS-DATASET PILOT COMPLETED")
    print("=" * 60)

    print(
        combined_summary.to_string(index=False)
    )


if __name__ == "__main__":
    main()
