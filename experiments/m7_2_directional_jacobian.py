
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models.load_pretrained import load_pretrained_model
from data.load_datasets import load_and_tokenize

from dynamics.jacobian_analysis import analyze_layer_jacobian
from perturbations.pca_perturbation import load_pca_directions

from experiments.m6_5_pca_perturbation_pilot import (
    create_dataloader,
    create_analysis_mask,
    generate_random_directions,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATASETS = ["sst2", "mnli", "conll2003"]

# Initial benchmark configuration.
# Change to 256 only after validating runtime and memory.
MAX_SAMPLES = 256

MAX_LENGTH = 128
BATCH_SIZE = 4

NUM_DIRECTIONS = 20

RANDOM_SEED = 42

FINITE_DIFFERENCE_SCALE = 1e-3

PCA_DIR = Path("results/processed/pca")

# Separate output directory: original M7.2 results remain untouched.
OUTPUT_DIR = Path(
    "results/processed/jacobian_analysis_scaleup_256"
)

CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

STAGE_NAMES = [
    "embedding",
    "layer_1",
    "layer_2",
    "layer_3",
    "layer_4",
    "layer_5",
    "layer_6",
]

DIRECTION_TYPES = [
    "dominant",
    "low_variance",
    "random",
]


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

def set_random_seeds(seed):

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_torch_generator(device, seed):

    generator = torch.Generator(device=device)

    generator.manual_seed(seed)

    return generator


# --------------------------------------------------
# CHECKPOINT CONFIGURATION VALIDATION
# --------------------------------------------------

def prepare_dataset_checkpoint(dataset_name):

    checkpoint_dir = CHECKPOINT_DIR / dataset_name

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    config_path = checkpoint_dir / "run_config.json"

    expected_config = {
        "experiment": "M7.3 directional Jacobian scale-up",
        "dataset": dataset_name,
        "max_samples": MAX_SAMPLES,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "num_directions": NUM_DIRECTIONS,
        "random_seed": RANDOM_SEED,
        "finite_difference_scale": FINITE_DIFFERENCE_SCALE,
        "model": "distilbert-base-uncased",
        "direction_types": DIRECTION_TYPES,
    }

    if config_path.exists():

        with open(
            config_path,
            "r",
            encoding="utf-8",
        ) as file:

            existing_config = json.load(file)

        if existing_config != expected_config:

            raise ValueError(
                f"\nCheckpoint configuration mismatch for {dataset_name}.\n"
                f"Existing: {existing_config}\n"
                f"Expected: {expected_config}\n"
                "Do not mix different experiment configurations. "
                "Use a new OUTPUT_DIR."
            )

    else:

        with open(
            config_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                expected_config,
                file,
                indent=4,
            )

    return checkpoint_dir


# --------------------------------------------------
# CHECKPOINT HELPERS
# --------------------------------------------------

def get_batch_checkpoint_path(
    dataset_checkpoint_dir,
    layer_name,
    batch_number,
):

    layer_checkpoint_dir = (
        dataset_checkpoint_dir / layer_name
    )

    layer_checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    return (
        layer_checkpoint_dir
        / f"batch_{batch_number:05d}.csv"
    )


def save_batch_checkpoint(
    records,
    checkpoint_path,
):

    if not records:
        raise ValueError(
            "Cannot save an empty batch checkpoint."
        )

    batch_df = pd.DataFrame(records)

    temporary_path = checkpoint_path.with_suffix(".tmp")

    batch_df.to_csv(
        temporary_path,
        index=False,
    )

    # Atomic replacement: incomplete temporary files are not
    # treated as completed checkpoints.
    temporary_path.replace(checkpoint_path)


def load_completed_checkpoints(dataset_checkpoint_dir):

    checkpoint_files = sorted(
        dataset_checkpoint_dir.glob(
            "layer_*/batch_*.csv"
        )
    )

    if not checkpoint_files:
        return pd.DataFrame()

    frames = []

    for checkpoint_path in checkpoint_files:

        try:

            frame = pd.read_csv(checkpoint_path)

            if frame.empty:
                raise ValueError("Empty checkpoint.")

            frames.append(frame)

        except Exception as error:

            raise RuntimeError(
                f"Could not read checkpoint: {checkpoint_path}"
            ) from error

    results_df = pd.concat(
        frames,
        ignore_index=True,
    )

    required_columns = {
        "dataset",
        "example_index",
        "direction_type",
        "direction_index",
        "layer_index",
        "layer_name",
        "pca_stage",
        "num_analysis_tokens",
        "directional_gain",
        "finite_difference_gain",
        "relative_discrepancy",
    }

    missing = required_columns - set(results_df.columns)

    if missing:

        raise ValueError(
            f"Checkpoint results are missing columns: {sorted(missing)}"
        )

    if not np.isfinite(
        results_df[
            [
                "directional_gain",
                "finite_difference_gain",
                "relative_discrepancy",
            ]
        ].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Non-finite metrics found in checkpoint results."
        )

    # Ensure there are no accidental duplicate observations.
    results_df = results_df.drop_duplicates(
        subset=[
            "dataset",
            "example_index",
            "direction_type",
            "direction_index",
            "layer_index",
        ]
    )

    return results_df


# --------------------------------------------------
# PCA ARTIFACT STATUS
# --------------------------------------------------

def get_pca_status(dataset_name, stage_index):

    stage_name = STAGE_NAMES[stage_index]

    pca_path = (
        PCA_DIR
        / dataset_name
        / f"{stage_name}_pca.npz"
    )

    if not pca_path.exists():

        raise FileNotFoundError(
            f"Missing PCA artifact: {pca_path}"
        )

    with np.load(
        pca_path,
        allow_pickle=False,
    ) as data:

        status = str(data["status"].item())

    return status, pca_path


# --------------------------------------------------
# DIRECTION GENERATION
# --------------------------------------------------

def get_direction_sets(
    dataset_name,
    stage_index,
    hidden_dim,
    device,
    generator,
):

    status, pca_path = get_pca_status(
        dataset_name,
        stage_index,
    )

    if status != "fitted":

        print(
            f"Skipping {dataset_name}/{STAGE_NAMES[stage_index]}: "
            f"PCA status = {status}"
        )

        return None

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

        raise ValueError(
            f"Insufficient dominant directions for "
            f"{dataset_name}/{STAGE_NAMES[stage_index]}."
        )

    if low_variance.shape[0] < NUM_DIRECTIONS:

        raise ValueError(
            f"Insufficient low-variance directions for "
            f"{dataset_name}/{STAGE_NAMES[stage_index]}."
        )

    if dominant.shape[1] != hidden_dim:

        raise ValueError(
            "Dominant direction dimension mismatch."
        )

    if low_variance.shape[1] != hidden_dim:

        raise ValueError(
            "Low-variance direction dimension mismatch."
        )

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
# DATASET PROCESSING
# --------------------------------------------------

def process_dataset(
    dataset_name,
    tokenizer,
    model,
    device,
):

    print("\n" + "=" * 75)

    print(
        f"M7.3 DIRECTIONAL JACOBIAN SCALE-UP: "
        f"{dataset_name.upper()}"
    )

    print("=" * 75)

    dataset_checkpoint_dir = prepare_dataset_checkpoint(
        dataset_name
    )

    # --------------------------------------------------
    # LOAD DATASET
    # --------------------------------------------------

    result = load_and_tokenize(
        dataset_name=dataset_name,
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
        max_samples=MAX_SAMPLES,
    )

    if dataset_name == "conll2003":

        tokenized_dataset, _ = result

    else:

        tokenized_dataset = result

    samples = tokenized_dataset["train"]

    actual_sample_count = len(samples)

    print(
        f"Requested examples: {MAX_SAMPLES}"
    )

    print(
        f"Actual examples: {actual_sample_count}"
    )

    if actual_sample_count == 0:

        raise RuntimeError(
            f"No training examples loaded for {dataset_name}."
        )

    dataloader = create_dataloader(
        samples=samples,
        tokenizer=tokenizer,
        batch_size=BATCH_SIZE,
        dataset_name=dataset_name,
    )

    print(
        f"Number of batches: {len(dataloader)}"
    )

    # --------------------------------------------------
    # REPRODUCIBLE DIRECTION GENERATION
    # --------------------------------------------------

    # Each dataset gets its own generator.
    # Directions are regenerated identically when resuming
    # the same experiment configuration.

    dataset_seed = RANDOM_SEED + DATASETS.index(dataset_name)

    generator = create_torch_generator(
        device=device,
        seed=dataset_seed,
    )

    skipped_layers = []

    completed_layers = []

    # --------------------------------------------------
    # PROCESS TRANSFORMER LAYERS
    # --------------------------------------------------

    for layer_index in range(6):

        # PCA stage is the INPUT to this Transformer block.
        pca_stage = layer_index

        layer_name = f"layer_{layer_index + 1}"

        print("\n" + "-" * 65)

        print(
            f"Analysing {layer_name}"
        )

        # --------------------------------------------------
        # LOAD PCA DIRECTIONS
        # --------------------------------------------------

        directions = get_direction_sets(
            dataset_name=dataset_name,
            stage_index=pca_stage,
            hidden_dim=model.config.hidden_size,
            device=device,
            generator=generator,
        )

        if directions is None:

            skipped_layers.append({
                "layer": layer_index + 1,
                "layer_name": layer_name,
                "pca_stage": STAGE_NAMES[pca_stage],
                "reason": "PCA artifact not fitted",
            })

            continue

        # --------------------------------------------------
        # PROCESS BATCHES
        # --------------------------------------------------

        layer_completed_batches = 0

        for batch_number, batch in enumerate(dataloader):

            checkpoint_path = get_batch_checkpoint_path(
                dataset_checkpoint_dir=dataset_checkpoint_dir,
                layer_name=layer_name,
                batch_number=batch_number,
            )

            # Resume from completed batches.
            if checkpoint_path.exists():

                print(
                    f"  Batch {batch_number + 1}/{len(dataloader)} "
                    "- already completed."
                )

                layer_completed_batches += 1

                continue

            print(
                f"  Batch {batch_number + 1}/{len(dataloader)}"
            )

            input_ids = batch["input_ids"].to(device)

            attention_mask = batch["attention_mask"].to(device)

            analysis_mask = create_analysis_mask(
                dataset_name,
                batch,
            ).to(device)

            labels = batch["labels"]

            example_indices = (
                batch["example_index"].tolist()
            )

            # --------------------------------------------------
            # BASELINE FORWARD PASS
            # --------------------------------------------------

            with torch.no_grad():

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                )

                hidden_states = outputs.hidden_states

            # Input to current Transformer block.
            block_input = hidden_states[
                layer_index
            ].detach()

            batch_records = []

            # --------------------------------------------------
            # EVALUATE DIRECTION CATEGORIES
            # --------------------------------------------------

            for direction_type, direction_set in directions.items():

                for direction_index, direction in enumerate(
                    direction_set
                ):

                    result_metrics = analyze_layer_jacobian(
                        model=model,
                        hidden_state=block_input,
                        attention_mask=attention_mask,
                        direction=direction,
                        layer_index=layer_index,
                        analysis_mask=analysis_mask,
                        finite_difference_scale=FINITE_DIFFERENCE_SCALE,
                    )

                    gains = (
                        result_metrics["directional_gain"]
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    fd_gains = (
                        result_metrics["finite_difference_gain"]
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    discrepancies = (
                        result_metrics["relative_discrepancy"]
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    num_tokens = (
                        analysis_mask.sum(dim=1)
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    for local_index, example_index in enumerate(
                        example_indices
                    ):

                        record = {
                            "dataset": dataset_name,
                            "example_index": example_index,
                            "direction_type": direction_type,
                            "direction_index": direction_index,
                            "layer_index": layer_index,
                            "layer_name": layer_name,
                            "pca_stage": STAGE_NAMES[pca_stage],
                            "num_analysis_tokens": int(
                                num_tokens[local_index]
                            ),
                            "directional_gain": float(
                                gains[local_index]
                            ),
                            "finite_difference_gain": float(
                                fd_gains[local_index]
                            ),
                            "relative_discrepancy": float(
                                discrepancies[local_index]
                            ),
                        }

                        if dataset_name != "conll2003":

                            record["task_label"] = int(
                                labels[local_index]
                            )

                        batch_records.append(record)

                    # Release intermediate metric tensors.
                    del result_metrics

            # --------------------------------------------------
            # SAVE COMPLETED BATCH
            # --------------------------------------------------

            save_batch_checkpoint(
                records=batch_records,
                checkpoint_path=checkpoint_path,
            )

            layer_completed_batches += 1

            print(
                f"  Saved checkpoint: {checkpoint_path.name}"
            )

            # Release batch-specific tensors.
            del outputs
            del hidden_states
            del block_input
            del batch_records

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        completed_layers.append({
            "layer": layer_index + 1,
            "layer_name": layer_name,
            "completed_batches": layer_completed_batches,
            "total_batches": len(dataloader),
        })

        print(
            f"Completed {layer_name}: "
            f"{layer_completed_batches}/{len(dataloader)} batches."
        )

    # --------------------------------------------------
    # RECONSTRUCT RESULTS FROM CHECKPOINTS
    # --------------------------------------------------

    print("\nReconstructing dataset results from checkpoints...")

    results_df = load_completed_checkpoints(
        dataset_checkpoint_dir
    )

    if results_df.empty:

        raise RuntimeError(
            f"No Jacobian experiments completed for {dataset_name}."
        )

    # --------------------------------------------------
    # VALIDATE EXPECTED OBSERVATIONS
    # --------------------------------------------------

    expected_direction_count = NUM_DIRECTIONS

    for layer_index in range(6):

        layer_name = f"layer_{layer_index + 1}"

        layer_results = results_df[
            results_df["layer_index"] == layer_index
        ]

        if layer_results.empty:
            continue

        for direction_type in DIRECTION_TYPES:

            category_results = layer_results[
                layer_results["direction_type"] == direction_type
            ]

            if category_results.empty:

                raise RuntimeError(
                    f"Missing {direction_type} results "
                    f"for {dataset_name}/{layer_name}."
                )

            direction_indices = sorted(
                category_results["direction_index"].unique()
            )

            if len(direction_indices) != expected_direction_count:

                raise RuntimeError(
                    f"Expected {expected_direction_count} directions "
                    f"for {dataset_name}/{layer_name}/{direction_type}, "
                    f"found {len(direction_indices)}."
                )

    # --------------------------------------------------
    # DIRECTIONAL SUMMARY
    # --------------------------------------------------

    summary_df = (
        results_df
        .groupby(
            [
                "dataset",
                "direction_type",
                "layer_index",
                "layer_name",
                "pca_stage",
            ],
            as_index=False,
        )
        .agg(
            num_examples=("example_index", "nunique"),
            num_observations=("directional_gain", "count"),
            mean_directional_gain=("directional_gain", "mean"),
            std_directional_gain=("directional_gain", "std"),
            mean_fd_gain=("finite_difference_gain", "mean"),
            mean_discrepancy=("relative_discrepancy", "mean"),
            max_discrepancy=("relative_discrepancy", "max"),
        )
    )

    # --------------------------------------------------
    # SAVE FINAL DATASET RESULTS
    # --------------------------------------------------

    dataset_output = OUTPUT_DIR / dataset_name

    dataset_output.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        dataset_output / "per_direction_metrics.csv",
        index=False,
    )

    summary_df.to_csv(
        dataset_output / "directional_summary.csv",
        index=False,
    )

    metadata = {
        "experiment": "M7.3 directional Jacobian scale-up",
        "dataset": dataset_name,
        "split": "train",
        "model": "distilbert-base-uncased",
        "max_samples_requested": MAX_SAMPLES,
        "actual_samples_loaded": actual_sample_count,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "num_directions_per_type": NUM_DIRECTIONS,
        "random_seed": RANDOM_SEED,
        "dataset_random_seed": dataset_seed,
        "finite_difference_scale": FINITE_DIFFERENCE_SCALE,
        "direction_types": DIRECTION_TYPES,
        "layers_analysed": 6,
        "pca_calibration": (
            "PCA stage matches the input representation "
            "of the corresponding Transformer block."
        ),
        "analysis_population": {
            "sst2": "CLS",
            "mnli": "CLS",
            "conll2003": "First subtokens",
        }[dataset_name],
        "completed_layers": completed_layers,
        "skipped_layers": skipped_layers,
        "checkpointing": {
            "enabled": True,
            "granularity": "One CSV per completed batch and layer",
            "checkpoint_directory": str(dataset_checkpoint_dir),
            "resumable": True,
        },
        "outputs": [
            "per_direction_metrics.csv",
            "directional_summary.csv",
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
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 75)

    print(
        f"DIRECTIONAL SUMMARY: {dataset_name.upper()}"
    )

    print("=" * 75)

    print(
        summary_df.to_string(index=False)
    )

    print(
        f"\nSaved results to: {dataset_output}"
    )

    return summary_df


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    set_random_seeds(RANDOM_SEED)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 75)

    print("M7.3 DIRECTIONAL JACOBIAN SCALE-UP")

    print("=" * 75)

    print(f"Datasets: {DATASETS}")
    print(f"Examples per dataset: {MAX_SAMPLES}")
    print(f"Directions per category: {NUM_DIRECTIONS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Output directory: {OUTPUT_DIR}")

    # --------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------

    tokenizer, model, device = load_pretrained_model()

    model.eval()

    print(f"\nDevice: {device}")

    print(
        f"Hidden size: {model.config.hidden_size}"
    )

    print(
        f"Transformer layers: {model.config.num_hidden_layers}"
    )

    if torch.cuda.is_available():

        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    else:

        print(
            "CUDA unavailable. Running on CPU."
        )

    all_summaries = []

    # --------------------------------------------------
    # PROCESS DATASETS
    # --------------------------------------------------

    for dataset_name in DATASETS:

        summary = process_dataset(
            dataset_name=dataset_name,
            tokenizer=tokenizer,
            model=model,
            device=device,
        )

        all_summaries.append(summary)

    # --------------------------------------------------
    # CROSS-DATASET SUMMARY
    # --------------------------------------------------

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

    # --------------------------------------------------
    # FINAL METADATA
    # --------------------------------------------------

    final_metadata = {
        "experiment": "M7.3 directional Jacobian scale-up",
        "datasets": DATASETS,
        "max_samples_requested": MAX_SAMPLES,
        "num_directions_per_type": NUM_DIRECTIONS,
        "direction_types": DIRECTION_TYPES,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "random_seed": RANDOM_SEED,
        "finite_difference_scale": FINITE_DIFFERENCE_SCALE,
        "model": "distilbert-base-uncased",
        "device": str(device),
        "checkpointing_enabled": True,
        "output_directory": str(OUTPUT_DIR),
        "outputs": [
            "cross_dataset_summary.csv",
            "per_direction_metrics.csv",
            "directional_summary.csv",
            "metadata.json",
        ],
    }

    with open(
        OUTPUT_DIR / "metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            final_metadata,
            file,
            indent=4,
        )

    # --------------------------------------------------
    # COMPLETION
    # --------------------------------------------------

    print("\n" + "=" * 75)

    print("M7.3 SCALE-UP EXPERIMENT COMPLETED")

    print("=" * 75)

    print(
        combined_summary.to_string(index=False)
    )

    print(
        f"\nAll results saved to: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
