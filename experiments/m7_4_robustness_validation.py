import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models.load_pretrained import load_pretrained_model
from data.load_datasets import load_and_tokenize
from dynamics.jacobian_analysis import build_directional_tangent
from perturbations.pca_perturbation import load_pca_directions

from experiments.m6_5_pca_perturbation_pilot import (
    create_dataloader,
    create_analysis_mask,
    generate_random_directions,
)


# ==================================================
# CONFIGURATION
# ==================================================

DATASETS = ["sst2", "mnli", "conll2003"]

MAX_SAMPLES = 256
MAX_LENGTH = 128
BATCH_SIZE = 4

NUM_DIRECTIONS = 20
RANDOM_SEED = 42

# Actual perturbation magnitudes, not the M7.3
# finite-difference validation step.
PERTURBATION_SCALES = [1e-4, 1e-3, 1e-2, 5e-2]

PCA_DIR = Path("results/processed/pca")

OUTPUT_DIR = Path(
    "results/processed/jacobian_robustness_m7_4"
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


# ==================================================
# REPRODUCIBILITY
# ==================================================

def set_seeds(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_generator(device, seed):
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


# ==================================================
# DIRECTION LOADING
# ==================================================

def get_directions(
    dataset_name,
    stage_index,
    hidden_dim,
    device,
    generator,
):

    stage_name = STAGE_NAMES[stage_index]

    pca_path = (
        PCA_DIR
        / dataset_name
        / f"{stage_name}_pca.npz"
    )

    if not pca_path.exists():
        raise FileNotFoundError(pca_path)

    with np.load(pca_path, allow_pickle=False) as data:
        status = str(data["status"].item())

    if status != "fitted":
        print(f"Skipping {stage_name}: PCA status={status}")
        return None

    dominant = load_pca_directions(
        pca_path,
        "dominant",
        device,
    )

    low_variance = load_pca_directions(
        pca_path,
        "low_variance",
        device,
    )

    if dominant.shape[0] < NUM_DIRECTIONS:
        raise ValueError("Insufficient dominant PCA directions")

    if low_variance.shape[0] < NUM_DIRECTIONS:
        raise ValueError("Insufficient low-variance PCA directions")

    if dominant.shape[1] != hidden_dim:
        raise ValueError("Dominant PCA dimension mismatch")

    if low_variance.shape[1] != hidden_dim:
        raise ValueError("Low-variance PCA dimension mismatch")

    random = generate_random_directions(
        hidden_dim=hidden_dim,
        count=NUM_DIRECTIONS,
        device=device,
        generator=generator,
    )

    return {
        "dominant": dominant[:NUM_DIRECTIONS],
        "low_variance": low_variance[:NUM_DIRECTIONS],
        "random": random,
    }


# ==================================================
# TRANSFORMER BLOCK
# ==================================================


def run_layer(layer, hidden, attention_mask):

    extended_mask = attention_mask.bool()[:, None, None, :]

    output = layer(
        hidden,
        attn_mask=extended_mask,
    )

    if isinstance(output, (tuple, list)):
        output = output[0]

    return output


# ==================================================
# GAIN CALCULATION
# ==================================================

def calculate_gain(
    output_delta,
    input_delta,
    analysis_mask,
):

    mask = analysis_mask.bool()

    output_norm = torch.linalg.vector_norm(
        output_delta.float(),
        dim=-1,
    )

    input_norm = torch.linalg.vector_norm(
        input_delta.float(),
        dim=-1,
    )

    output_norm = torch.sqrt(
        ((output_norm ** 2) * mask).sum(dim=1)
    )

    input_norm = torch.sqrt(
        ((input_norm ** 2) * mask).sum(dim=1)
    )

    return output_norm / input_norm.clamp_min(1e-12)


# ==================================================
# CHECKPOINTS
# ==================================================

def get_checkpoint(dataset, layer, batch_number):

    folder = (
        CHECKPOINT_DIR
        / dataset
        / layer
    )

    folder.mkdir(parents=True, exist_ok=True)

    return folder / f"batch_{batch_number:04d}.csv"


def validate_config(dataset):

    folder = CHECKPOINT_DIR / dataset
    folder.mkdir(parents=True, exist_ok=True)

    config_path = folder / "run_config.json"

    expected = {
        "experiment": "M7.4 robustness validation",
        "dataset": dataset,
        "max_samples": MAX_SAMPLES,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "num_directions": NUM_DIRECTIONS,
        "perturbation_scales": PERTURBATION_SCALES,
        "random_seed": RANDOM_SEED,
        "direction_types": DIRECTION_TYPES,
    }

    if config_path.exists():

        with open(config_path, encoding="utf-8") as file:
            existing = json.load(file)

        if existing != expected:
            raise ValueError(
                "Checkpoint configuration mismatch. "
                "Use a separate output directory."
            )

    else:

        with open(config_path, "w", encoding="utf-8") as file:
            json.dump(expected, file, indent=4)


# ==================================================
# DATASET PROCESSING
# ==================================================

def process_dataset(
    dataset_name,
    tokenizer,
    model,
    device,
):

    print("\n" + "=" * 70)
    print(f"M7.4: {dataset_name.upper()}")
    print("=" * 70)

    validate_config(dataset_name)

    loaded = load_and_tokenize(
        dataset_name=dataset_name,
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
        max_samples=MAX_SAMPLES,
    )

    if dataset_name == "conll2003":
        tokenized_dataset, _ = loaded
    else:
        tokenized_dataset = loaded

    samples = tokenized_dataset["train"]

    if len(samples) == 0:
        raise RuntimeError("No training examples loaded.")

    dataloader = create_dataloader(
        samples=samples,
        tokenizer=tokenizer,
        batch_size=BATCH_SIZE,
        dataset_name=dataset_name,
    )

    generator = create_generator(
        device,
        RANDOM_SEED + DATASETS.index(dataset_name),
    )

    completed_layers = []
    skipped_layers = []

    for layer_index in range(6):

        layer_name = f"layer_{layer_index + 1}"

        print(f"\nAnalysing {layer_name}")

        directions = get_directions(
            dataset_name,
            layer_index,
            model.config.hidden_size,
            device,
            generator,
        )

        if directions is None:

            skipped_layers.append(layer_name)
            continue

        layer = model.transformer.layer[layer_index]

        for batch_number, batch in enumerate(dataloader):

            save_path = get_checkpoint(
                dataset_name,
                layer_name,
                batch_number,
            )

            if save_path.exists():
                print(f"Batch {batch_number + 1}: checkpoint exists")
                continue

            print(f"Batch {batch_number + 1}/{len(dataloader)}")

            input_ids = batch["input_ids"].to(device)

            attention_mask = batch["attention_mask"].to(device)

            analysis_mask = create_analysis_mask(
                dataset_name,
                batch,
            ).to(device)

            example_indices = batch["example_index"].tolist()

            with torch.no_grad():

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                )

                hidden = outputs.hidden_states[layer_index].detach()

            with torch.no_grad():
                baseline = run_layer(
                    layer,
                    hidden,
                    attention_mask,
                ).detach()

            records = []

            for direction_type, direction_set in directions.items():

                for direction_index, direction in enumerate(direction_set):

                    tangent = build_directional_tangent(
                        hidden_state=hidden,
                        direction=direction,
                        analysis_mask=analysis_mask,
                    ).detach()

                    # Local first-order Jacobian prediction.
                    with torch.enable_grad():

                        _, jvp = torch.autograd.functional.jvp(
                            lambda value: run_layer(
                                layer,
                                value,
                                attention_mask,
                            ),
                            hidden,
                            tangent,
                            create_graph=False,
                            strict=False,
                        )

                    local_gain = calculate_gain(
                        jvp,
                        tangent,
                        analysis_mask,
                    ).detach().cpu().numpy()

                    for scale in PERTURBATION_SCALES:

                        input_delta = scale * tangent

                        with torch.no_grad():

                            perturbed = run_layer(
                                layer,
                                hidden + input_delta,
                                attention_mask,
                            )

                            output_delta = perturbed - baseline

                        actual_gain = calculate_gain(
                            output_delta,
                            input_delta,
                            analysis_mask,
                        ).detach().cpu().numpy()

                        deviation = (
                            np.abs(actual_gain - local_gain)
                            / np.maximum(np.abs(local_gain), 1e-12)
                        )

                        for i, example_index in enumerate(example_indices):

                            records.append({

                                "dataset": dataset_name,

                                "example_index": int(example_index),

                                "layer_index": layer_index,

                                "layer_name": layer_name,

                                "pca_stage": STAGE_NAMES[layer_index],

                                "direction_type": direction_type,

                                "direction_index": direction_index,

                                "perturbation_scale": scale,

                                "local_jacobian_gain": float(local_gain[i]),

                                "actual_perturbation_gain": float(actual_gain[i]),

                                "relative_nonlinear_deviation": float(deviation[i]),

                                "num_analysis_tokens": int(
                                    analysis_mask[i].sum().item()
                                ),
                            })

            pd.DataFrame(records).to_csv(
                save_path,
                index=False,
            )

        # Consolidate this layer's batch checkpoints.
        layer_folder = (
            CHECKPOINT_DIR
            / dataset_name
            / layer_name
        )

        checkpoint_files = sorted(
            layer_folder.glob("batch_*.csv")
        )

        if checkpoint_files:

            layer_df = pd.concat(
                [pd.read_csv(path) for path in checkpoint_files],
                ignore_index=True,
            )

            layer_df = layer_df.drop_duplicates(
                subset=[
                    "dataset",
                    "example_index",
                    "layer_index",
                    "direction_type",
                    "direction_index",
                    "perturbation_scale",
                ]
            )

            output_folder = OUTPUT_DIR / dataset_name
            output_folder.mkdir(parents=True, exist_ok=True)

            layer_df.to_csv(
                output_folder / f"{layer_name}_per_direction.csv",
                index=False,
            )

            completed_layers.append(layer_name)

    # ==================================================
    # DATASET SUMMARY
    # ==================================================

    output_folder = OUTPUT_DIR / dataset_name
    output_folder.mkdir(parents=True, exist_ok=True)

    layer_files = sorted(
        output_folder.glob("layer_*_per_direction.csv")
    )

    if not layer_files:
        raise RuntimeError(f"No results produced for {dataset_name}")

    results = pd.concat(
        [pd.read_csv(path) for path in layer_files],
        ignore_index=True,
    )

    numeric_columns = [
        "local_jacobian_gain",
        "actual_perturbation_gain",
        "relative_nonlinear_deviation",
    ]

    if not np.isfinite(
        results[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite metrics found.")

    summary = (
        results.groupby(
            [
                "dataset",
                "layer_index",
                "layer_name",
                "direction_type",
                "perturbation_scale",
            ],
            as_index=False,
        )
        .agg(
            num_examples=("example_index", "nunique"),
            num_observations=("actual_perturbation_gain", "count"),
            mean_local_jacobian_gain=("local_jacobian_gain", "mean"),
            mean_actual_gain=("actual_perturbation_gain", "mean"),
            std_actual_gain=("actual_perturbation_gain", "std"),
            mean_nonlinear_deviation=(
                "relative_nonlinear_deviation",
                "mean",
            ),
            median_nonlinear_deviation=(
                "relative_nonlinear_deviation",
                "median",
            ),
            max_nonlinear_deviation=(
                "relative_nonlinear_deviation",
                "max",
            ),
        )
    )

    results.to_csv(
        output_folder / "per_direction_metrics.csv",
        index=False,
    )

    summary.to_csv(
        output_folder / "robustness_summary.csv",
        index=False,
    )

    metadata = {

        "experiment": "M7.4 robustness validation",

        "dataset": dataset_name,

        "split": "train",

        "model": "distilbert-base-uncased",

        "requested_samples": MAX_SAMPLES,

        "actual_samples": len(samples),

        "num_directions_per_type": NUM_DIRECTIONS,

        "perturbation_scales": PERTURBATION_SCALES,

        "direction_types": DIRECTION_TYPES,

        "completed_layers": completed_layers,

        "skipped_layers": skipped_layers,

        "analysis_population": {
            "sst2": "CLS",
            "mnli": "CLS",
            "conll2003": "First subtokens",
        }[dataset_name],

        "metric": (
            "Actual block output-change gain compared with "
            "the local Jacobian JVP gain."
        ),
    }

    with open(
        output_folder / "metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(metadata, file, indent=4)

    print(f"\nSaved results to {output_folder}")

    print(summary.to_string(index=False))

    return summary


# ==================================================
# MAIN
# ==================================================

def main():

    set_seeds(RANDOM_SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer, model, device = load_pretrained_model()

    model.eval()

    print("M7.4 PERTURBATION-MAGNITUDE ROBUSTNESS VALIDATION")

    print(f"Device: {device}")

    print(f"Perturbation scales: {PERTURBATION_SCALES}")

    all_summaries = []

    for dataset_name in DATASETS:

        summary = process_dataset(
            dataset_name,
            tokenizer,
            model,
            device,
        )

        all_summaries.append(summary)

    combined = pd.concat(
        all_summaries,
        ignore_index=True,
    )

    combined.to_csv(
        OUTPUT_DIR / "cross_dataset_robustness_summary.csv",
        index=False,
    )

    print("\nM7.4 COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
