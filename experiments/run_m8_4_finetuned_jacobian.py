
"""
M8.4 - Pretrained vs Fine-tuned Jacobian Sensitivity

Compares local directional sensitivity across:
    - Pretrained DistilBERT
    - Fine-tuned SST-2, MNLI and CoNLL-2003 models

Uses:
    - Same validation sample selection as M8.2
    - Pretrained PCA directions
    - Shared random control directions
    - JVP and finite-difference sensitivity
    - Resumable batch checkpoints

Run from project root:
    python -m experiments.run_m8_4_finetuned_jacobian
"""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from transformers import AutoModel, AutoTokenizer

from models.load_finetuned import load_finetuned_model

from representations.run_m8_extraction import prepare_dataset

from dynamics.jacobian_analysis import analyze_layer_jacobian

from perturbations.pca_perturbation import load_pca_directions

from experiments.m6_5_pca_perturbation_pilot import (
    create_dataloader,
    create_analysis_mask,
    generate_random_directions,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

MODEL_NAME = "distilbert-base-uncased"

DATASETS = ["sst2", "mnli", "conll2003"]

DEFAULT_SEEDS = [42, 43, 44]

MAX_LENGTHS = {
    "sst2": 128,
    "mnli": 256,
    "conll2003": 256,
}

# MNLI uses validation_matched as the primary split.
SPLITS = {
    "sst2": "validation",
    "mnli": "validation_matched",
    "conll2003": "validation",
}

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

PCA_DIR = Path("results/processed/pca")

BASE_OUTPUT_DIR = Path(
    "results/processed/m8_jacobian_sensitivity"
)

RANDOM_SEED = 42

FINITE_DIFFERENCE_SCALE = 1e-3


# ==========================================================
# REPRODUCIBILITY
# ==========================================================

def set_random_seeds(seed):

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_generator(device, seed):

    generator = torch.Generator(device=device)

    generator.manual_seed(seed)

    return generator


def clear_device_cache(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


# ==========================================================
# RUN CONFIGURATION
# ==========================================================

def prepare_output_directory(args):

    output_dir = (
        args.output_root
        / f"sample_{args.max_samples}_dirs_{args.num_directions}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = {
        "experiment": "M8.4 pretrained vs fine-tuned Jacobian sensitivity",
        "model": MODEL_NAME,
        "max_samples": args.max_samples,
        "num_directions_per_category": args.num_directions,
        "batch_size": args.batch_size,
        "sample_seed": args.sample_seed,
        "random_seed": RANDOM_SEED,
        "finite_difference_scale": FINITE_DIFFERENCE_SCALE,
        "direction_types": DIRECTION_TYPES,
        "layers": 6,
        "split_policy": (
            {dataset: args.split for dataset in args.datasets}
            if args.split
            else SPLITS
        ),
        "max_lengths": MAX_LENGTHS,
        "pca_basis": "Pretrained M6 PCA artifacts",
    }
    if args.split:
        config["split_override"] = args.split
    if args.relative_gain:
        config["relative_gain_metrics"] = True

    config_path = output_dir / "run_config.json"

    if config_path.exists():

        with open(config_path, "r", encoding="utf-8") as file:
            existing = json.load(file)

        if existing != config:

            raise ValueError(
                "Existing run configuration does not match. "
                "Use a separate output directory or matching settings."
            )

    else:

        with open(config_path, "w", encoding="utf-8") as file:
            json.dump(config, file, indent=4)

    return output_dir


# ==========================================================
# PCA AND RANDOM DIRECTION GENERATION
# ==========================================================

def get_direction_sets(
    dataset_name,
    layer_index,
    hidden_dim,
    device,
    num_directions,
):

    stage_name = STAGE_NAMES[layer_index]

    pca_path = (
        PCA_DIR
        / dataset_name
        / f"{stage_name}_pca.npz"
    )

    if not pca_path.exists():
        raise FileNotFoundError(pca_path)

    with np.load(pca_path, allow_pickle=False) as data:
        pca_status = str(data["status"].item())

    directions = {}

    if pca_status == "fitted":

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

        if dominant.shape[0] < num_directions:
            raise ValueError("Insufficient dominant PCA directions.")

        if low_variance.shape[0] < num_directions:
            raise ValueError("Insufficient low-variance PCA directions.")

        if dominant.shape[1] != hidden_dim:
            raise ValueError("Dominant PCA hidden dimension mismatch.")

        if low_variance.shape[1] != hidden_dim:
            raise ValueError("Low-variance PCA hidden dimension mismatch.")

        directions["dominant"] = dominant[:num_directions]

        directions["low_variance"] = low_variance[:num_directions]

    else:

        print(
            f"  PCA unavailable for {dataset_name}/{stage_name}: "
            f"{pca_status}"
        )

    # The same random directions are reused for every model variant.
    # The seed is fixed for each dataset and layer.

    dataset_index = DATASETS.index(dataset_name)

    direction_seed = (
        RANDOM_SEED
        + dataset_index * 1000
        + layer_index
    )

    generator = create_generator(
        device,
        direction_seed,
    )

    directions["random"] = generate_random_directions(
        hidden_dim=hidden_dim,
        count=num_directions,
        device=device,
        generator=generator,
    )

    return directions, pca_status


# ==========================================================
# CHECKPOINT HELPERS
# ==========================================================

def get_checkpoint_path(
    checkpoint_root,
    layer_index,
    batch_number,
):

    layer_dir = (
        checkpoint_root
        / f"layer_{layer_index + 1}"
    )

    layer_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    return (
        layer_dir
        / f"batch_{batch_number:05d}.csv"
    )


def save_checkpoint(records, checkpoint_path):

    if not records:
        raise ValueError("Cannot save an empty checkpoint.")

    frame = pd.DataFrame(records)

    temporary_path = checkpoint_path.with_suffix(".tmp")

    frame.to_csv(
        temporary_path,
        index=False,
    )

    temporary_path.replace(checkpoint_path)


def load_checkpoints(checkpoint_root):

    files = sorted(
        checkpoint_root.glob("layer_*/batch_*.csv")
    )

    if not files:
        return pd.DataFrame()

    frames = []

    for path in files:

        frame = pd.read_csv(path)

        if frame.empty:
            raise RuntimeError(f"Empty checkpoint: {path}")

        frames.append(frame)

    results = pd.concat(
        frames,
        ignore_index=True,
    )

    if not np.isfinite(
        results[
            [
                "directional_gain",
                "finite_difference_gain",
                "relative_discrepancy",
            ]
        ].to_numpy(dtype=float)
    ).all():

        raise ValueError("Non-finite Jacobian metrics found.")

    relative_columns = {
        "input_activation_norm",
        "output_activation_norm",
        "relative_gain",
    }
    if relative_columns.intersection(results.columns):
        if not relative_columns.issubset(results.columns):
            raise ValueError("Relative-gain checkpoint columns are incomplete.")
        if not np.isfinite(
            results[list(relative_columns)].to_numpy(dtype=float)
        ).all():
            raise ValueError("Non-finite relative-gain metrics found.")

    return results


# ==========================================================
# SUMMARY
# ==========================================================

def create_summary(results):

    summary = (
        results
        .groupby(
            [
                "dataset",
                "model_variant",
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
            mean_finite_difference_gain=(
                "finite_difference_gain",
                "mean",
            ),
            mean_relative_discrepancy=(
                "relative_discrepancy",
                "mean",
            ),
            max_relative_discrepancy=(
                "relative_discrepancy",
                "max",
            ),
        )
    )

    if "relative_gain" in results:
        relative_summary = (
            results
            .groupby(
                [
                    "dataset",
                    "model_variant",
                    "direction_type",
                    "layer_index",
                    "layer_name",
                    "pca_stage",
                ],
                as_index=False,
            )
            .agg(
                mean_input_activation_norm=("input_activation_norm", "mean"),
                mean_output_activation_norm=("output_activation_norm", "mean"),
                mean_relative_gain=("relative_gain", "mean"),
            )
        )
        summary = summary.merge(
            relative_summary,
            on=[
                "dataset",
                "model_variant",
                "direction_type",
                "layer_index",
                "layer_name",
                "pca_stage",
            ],
            validate="one_to_one",
        )

    return summary


# ==========================================================
# MODEL PROCESSING
# ==========================================================

def process_model(
    dataset_name,
    split_name,
    model_variant,
    forward_model,
    encoder,
    samples,
    tokenizer,
    direction_sets_by_layer,
    pca_status_by_layer,
    device,
    args,
    output_dir,
):

    started_at = time.perf_counter()
    print("\n" + "=" * 75)
    print(f"M8.4: {dataset_name.upper()} | {model_variant}")
    print("=" * 75)

    forward_model.eval()
    encoder.eval()

    checkpoint_root = (
        output_dir
        / "checkpoints"
        / dataset_name
        / model_variant
    )

    checkpoint_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_output_dir = (
        output_dir
        / dataset_name
        / model_variant
    )

    model_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataloader = create_dataloader(
        samples=samples,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        dataset_name=dataset_name,
    )

    print(f"Split: {split_name}")
    print(f"Samples: {len(samples)}")
    print(f"Batches: {len(dataloader)}")
    print(f"Device: {device}")

    completed_layers = []

    # ------------------------------------------------------
    # SIX TRANSFORMER LAYERS
    # ------------------------------------------------------

    for layer_index in range(6):

        layer_name = f"layer_{layer_index + 1}"

        pca_stage = STAGE_NAMES[layer_index]

        directions = direction_sets_by_layer[layer_index]

        print("\n" + "-" * 65)
        print(f"Processing {layer_name}")
        print(f"Directions: {list(directions.keys())}")

        completed_batches = 0

        for batch_number, batch in enumerate(dataloader):

            checkpoint_path = get_checkpoint_path(
                checkpoint_root,
                layer_index,
                batch_number,
            )

            if checkpoint_path.exists():

                print(
                    f"Batch {batch_number + 1}/{len(dataloader)} "
                    "- already completed."
                )

                completed_batches += 1
                continue

            print(
                f"Batch {batch_number + 1}/{len(dataloader)}"
            )

            input_ids = batch["input_ids"].to(device)

            attention_mask = batch["attention_mask"].to(device)

            analysis_mask = create_analysis_mask(
                dataset_name,
                batch,
            ).to(device)

            labels = batch["labels"]

            # The M6.5 dataloader provides selected-sample
            # positions. Recover original dataset indices.
            local_indices = batch["example_index"].tolist()

            if "example_index" in samples.column_names:

                example_indices = [
                    int(samples[index]["example_index"])
                    for index in local_indices
                ]

            else:

                example_indices = local_indices

            # --------------------------------------------------
            # BASELINE FORWARD PASS
            # --------------------------------------------------

            with torch.no_grad():

                outputs = forward_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                )

                hidden_states = outputs.hidden_states

            if hidden_states is None or len(hidden_states) != 7:
                raise RuntimeError(
                    "Expected embedding output plus six hidden states."
                )

            block_input = hidden_states[layer_index].detach()

            batch_records = []

            # --------------------------------------------------
            # DIRECTIONAL JACOBIAN ANALYSIS
            # --------------------------------------------------

            for direction_type, direction_set in directions.items():

                for direction_index, direction in enumerate(
                    direction_set
                ):

                    metrics = analyze_layer_jacobian(
                        model=encoder,
                        hidden_state=block_input,
                        attention_mask=attention_mask,
                        direction=direction,
                        layer_index=layer_index,
                        analysis_mask=analysis_mask,
                        finite_difference_scale=FINITE_DIFFERENCE_SCALE,
                    )

                    gains = (
                        metrics["directional_gain"]
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    fd_gains = (
                        metrics["finite_difference_gain"]
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    discrepancies = (
                        metrics["relative_discrepancy"]
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    if args.relative_gain:
                        input_norms = (
                            metrics["input_activation_norm"]
                            .detach()
                            .cpu()
                            .numpy()
                        )
                        output_norms = (
                            metrics["output_activation_norm"]
                            .detach()
                            .cpu()
                            .numpy()
                        )
                        relative_gains = (
                            metrics["relative_gain"]
                            .detach()
                            .cpu()
                            .numpy()
                        )

                    token_counts = (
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
                            "split": split_name,
                            "model_variant": model_variant,
                            "example_index": example_index,
                            "sample_index": local_indices[local_index],
                            "direction_type": direction_type,
                            "direction_index": direction_index,
                            "layer_index": layer_index,
                            "layer_name": layer_name,
                            "pca_stage": pca_stage,
                            "pca_status": pca_status_by_layer[layer_index],
                            "num_analysis_tokens": int(
                                token_counts[local_index]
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

                        if args.relative_gain:
                            record.update({
                                "input_activation_norm": float(
                                    input_norms[local_index]
                                ),
                                "output_activation_norm": float(
                                    output_norms[local_index]
                                ),
                                "relative_gain": float(
                                    relative_gains[local_index]
                                ),
                            })

                        if dataset_name != "conll2003":
                            record["task_label"] = int(
                                labels[local_index]
                            )

                        batch_records.append(record)

                    del metrics

            # --------------------------------------------------
            # SAVE CHECKPOINT
            # --------------------------------------------------

            save_checkpoint(
                batch_records,
                checkpoint_path,
            )

            completed_batches += 1

            print(
                f"Saved: {checkpoint_path.name}"
            )

            del outputs
            del hidden_states
            del block_input
            del batch_records

            clear_device_cache(device)

        completed_layers.append({
            "layer": layer_name,
            "completed_batches": completed_batches,
            "total_batches": len(dataloader),
        })

    # ------------------------------------------------------
    # RECONSTRUCT RESULTS
    # ------------------------------------------------------

    print("\nReconstructing results from checkpoints...")

    results = load_checkpoints(checkpoint_root)

    if results.empty:
        raise RuntimeError("No M8.4 results were produced.")
    if args.relative_gain and "relative_gain" not in results:
        raise RuntimeError(
            "Relative-gain extraction was requested, but checkpoint rows "
            "do not contain relative-gain metrics. Use a fresh output root."
        )

    # ------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------

    for layer_index in range(6):

        layer_results = results[
            results["layer_index"] == layer_index
        ]

        if layer_results.empty:
            raise RuntimeError(
                f"No observations for {dataset_name}/{layer_index + 1}"
            )

        expected_categories = set(
            direction_sets_by_layer[layer_index].keys()
        )

        actual_categories = set(
            layer_results["direction_type"].unique()
        )

        if actual_categories != expected_categories:
            raise RuntimeError(
                f"Direction category mismatch in {layer_name}: "
                f"{actual_categories} vs {expected_categories}"
            )

        for category in expected_categories:

            category_results = layer_results[
                layer_results["direction_type"] == category
            ]

            found_directions = category_results[
                "direction_index"
            ].nunique()

            if found_directions != args.num_directions:
                raise RuntimeError(
                    f"Expected {args.num_directions} directions for "
                    f"{layer_name}/{category}; found {found_directions}."
                )

    # ------------------------------------------------------
    # SAVE RESULTS
    # ------------------------------------------------------

    summary = create_summary(results)

    results.to_csv(
        model_output_dir / "per_direction_metrics.csv",
        index=False,
    )

    summary.to_csv(
        model_output_dir / "directional_summary.csv",
        index=False,
    )

    metadata = {
        "experiment": "M8.4 pretrained vs fine-tuned Jacobian sensitivity",
        "dataset": dataset_name,
        "split": split_name,
        "model_variant": model_variant,
        "max_samples": len(samples),
        "sample_seed": args.sample_seed,
        "elapsed_seconds": float(time.perf_counter() - started_at),
        "batch_size": args.batch_size,
        "num_directions_per_category": args.num_directions,
        "relative_gain_metrics": bool(args.relative_gain),
        "finite_difference_scale": FINITE_DIFFERENCE_SCALE,
        "direction_types_available": {
            STAGE_NAMES[index]: list(
                direction_sets_by_layer[index].keys()
            )
            for index in range(6)
        },
        "pca_status_by_layer": {
            STAGE_NAMES[index]: pca_status_by_layer[index]
            for index in range(6)
        },
        "completed_layers": completed_layers,
        "analysis_population": (
            "CLS token"
            if dataset_name in ["sst2", "mnli"]
            else "First subtokens"
        ),
        "checkpointing": {
            "enabled": True,
            "granularity": "One CSV per batch and Transformer layer",
            "checkpoint_directory": str(checkpoint_root),
        },
    }

    with open(
        model_output_dir / "metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(metadata, file, indent=4)

    print("\nModel processing completed.")
    print(summary.to_string(index=False))

    return summary


# ==========================================================
# DATASET PROCESSING
# ==========================================================

def process_dataset(
    dataset_name,
    tokenizer,
    device,
    args,
    output_dir,
):

    print("\n" + "#" * 75)
    print(f"STARTING M8.4: {dataset_name.upper()}")
    print("#" * 75)

    # Same sample-selection procedure used in M8.2.
    split_name = args.split or SPLITS[dataset_name]
    tokenized_splits, label_names = prepare_dataset(
        dataset_name=dataset_name,
        tokenizer=tokenizer,
        max_samples=args.max_samples,
        sample_seed=args.sample_seed,
        splits=[split_name] if args.split else None,
    )

    samples = tokenized_splits[split_name]

    if len(samples) == 0:
        raise RuntimeError(f"No validation samples for {dataset_name}.")

    print(f"Selected split: {split_name}")
    print(f"Selected examples: {len(samples)}")

    # ------------------------------------------------------
    # LOAD FIXED DIRECTION SETS ONCE
    # ------------------------------------------------------

    hidden_dim = 768

    direction_sets_by_layer = {}
    pca_status_by_layer = {}

    for layer_index in range(6):

        directions, status = get_direction_sets(
            dataset_name=dataset_name,
            layer_index=layer_index,
            hidden_dim=hidden_dim,
            device=device,
            num_directions=args.num_directions,
        )

        direction_sets_by_layer[layer_index] = directions

        pca_status_by_layer[layer_index] = status

    all_summaries = []

    # ------------------------------------------------------
    # PRETRAINED BASELINE
    # ------------------------------------------------------

    print("\nLoading pretrained DistilBERT...")

    pretrained_model = AutoModel.from_pretrained(
        MODEL_NAME,
        output_hidden_states=True,
        attn_implementation="eager",
    )

    pretrained_model.to(device)
    pretrained_model.eval()

    pretrained_summary = process_model(
        dataset_name=dataset_name,
        split_name=split_name,
        model_variant="pretrained",
        forward_model=pretrained_model,
        encoder=pretrained_model,
        samples=samples,
        tokenizer=tokenizer,
        direction_sets_by_layer=direction_sets_by_layer,
        pca_status_by_layer=pca_status_by_layer,
        device=device,
        args=args,
        output_dir=output_dir,
    )

    all_summaries.append(pretrained_summary)

    del pretrained_model
    gc.collect()

    clear_device_cache(device)

    # ------------------------------------------------------
    # FINE-TUNED CHECKPOINTS
    # ------------------------------------------------------

    for seed in args.seeds:

        model_variant = f"seed_{seed}"

        print(
            f"\nLoading fine-tuned model: "
            f"{dataset_name}, seed {seed}"
        )

        _, task_model, _ = load_finetuned_model(
            dataset_name=dataset_name,
            seed=seed,
            device=device,
        )

        task_model.to(device)
        task_model.eval()

        if not hasattr(task_model, "distilbert"):
            raise TypeError(
                "Fine-tuned task model has no DistilBERT encoder."
            )

        encoder = task_model.distilbert

        encoder.eval()

        summary = process_model(
            dataset_name=dataset_name,
            split_name=split_name,
            model_variant=model_variant,
            forward_model=task_model,
            encoder=encoder,
            samples=samples,
            tokenizer=tokenizer,
            direction_sets_by_layer=direction_sets_by_layer,
            pca_status_by_layer=pca_status_by_layer,
            device=device,
            args=args,
            output_dir=output_dir,
        )

        all_summaries.append(summary)

        del encoder
        del task_model

        gc.collect()

        clear_device_cache(device)

    # ------------------------------------------------------
    # COMBINED DATASET SUMMARY
    # ------------------------------------------------------

    combined = pd.concat(
        all_summaries,
        ignore_index=True,
    )

    dataset_output = output_dir / dataset_name

    dataset_output.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined.to_csv(
        dataset_output / "combined_model_summary.csv",
        index=False,
    )

    print("\nCombined model summary:")
    print(combined.to_string(index=False))

    return combined


# ==========================================================
# MAIN
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description="M8.4 fine-tuned Jacobian sensitivity analysis"
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=DATASETS,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--num-directions",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--split",
        default=None,
        help="Override the default split for the selected dataset(s).",
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=BASE_OUTPUT_DIR,
        help="Root directory for this experiment's outputs.",
    )

    parser.add_argument(
        "--relative-gain",
        action="store_true",
        help="Save activation norms and scale-normalized relative gains.",
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "mps", "cpu"],
        default="auto",
    )

    args = parser.parse_args()

    if args.max_samples < 1:
        raise ValueError("--max-samples must be positive.")

    if args.num_directions < 1:
        raise ValueError("--num-directions must be positive.")

    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    if (
        args.device == "mps"
        and not torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS requested but unavailable.")

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    set_random_seeds(RANDOM_SEED)

    output_dir = prepare_output_directory(args)

    print("\n" + "=" * 75)
    print("M8.4 | PRETRAINED VS FINE-TUNED JACOBIAN SENSITIVITY")
    print("=" * 75)

    print(f"Datasets: {args.datasets}")
    print(f"Seeds: {args.seeds}")
    print(f"Maximum samples: {args.max_samples}")
    print(f"Directions per category: {args.num_directions}")
    print(f"Batch size: {args.batch_size}")
    print(f"Sample seed: {args.sample_seed}")
    print(f"Device: {device}")
    print(f"Output: {output_dir}")

    if device.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )
    elif device.type == "mps":
        print("GPU: Apple Metal Performance Shaders")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    all_summaries = []

    for dataset_name in args.datasets:

        summary = process_dataset(
            dataset_name=dataset_name,
            tokenizer=tokenizer,
            device=device,
            args=args,
            output_dir=output_dir,
        )

        all_summaries.append(summary)

    # ------------------------------------------------------
    # CROSS-DATASET SUMMARY
    # ------------------------------------------------------

    combined_summary = pd.concat(
        all_summaries,
        ignore_index=True,
    )

    combined_summary.to_csv(
        output_dir / "cross_dataset_summary.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("M8.4 PILOT COMPLETED")
    print("=" * 75)

    print(combined_summary.to_string(index=False))

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
