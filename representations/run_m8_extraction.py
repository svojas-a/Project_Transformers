
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from data.load_datasets import (
    load_raw_dataset,
    tokenize_sequence_dataset,
    tokenize_conll_dataset,
)
from models.load_pretrained import load_pretrained_model
from models.load_finetuned import load_finetuned_model
from representations.extract_hidden_states import (
    extract_sequence_representations,
    extract_token_representations,
)
from utils.paths import PROCESSED_RESULTS_DIR


MODEL_NAME = "distilbert-base-uncased"

SEEDS = [42, 43, 44]

DATASET_SETTINGS = {
    "sst2": {
        "splits": ["validation"],
        "task_type": "sequence_classification",
        "max_length": 128,
    },
    "mnli": {
        "splits": [
            "validation_matched",
            "validation_mismatched",
        ],
        "task_type": "sequence_classification",
        "max_length": 256,
    },
    "conll2003": {
        "splits": ["validation"],
        "task_type": "token_classification",
        "max_length": 256,
    },
}

STAGES = [
    "embedding",
    "layer_1",
    "layer_2",
    "layer_3",
    "layer_4",
    "layer_5",
    "layer_6",
]


def select_fixed_samples(
    dataset,
    max_samples,
    sample_seed,
):
    """Select reproducible examples and preserve original indices."""

    dataset = dataset.add_column(
        "example_index",
        list(range(len(dataset))),
    )

    dataset = dataset.shuffle(
        seed=sample_seed
    )

    dataset = dataset.select(
        range(min(max_samples, len(dataset)))
    )

    return dataset


def prepare_dataset(
    dataset_name,
    tokenizer,
    max_samples,
    sample_seed,
    splits=None,
):
    """Load and tokenize the configured or explicitly selected splits."""

    settings = DATASET_SETTINGS[dataset_name]

    raw_dataset = load_raw_dataset(dataset_name)
    split_names = settings["splits"] if splits is None else list(splits)
    if not split_names:
        raise ValueError("At least one dataset split must be selected.")
    missing_splits = set(split_names) - set(raw_dataset)
    if missing_splits:
        raise ValueError(
            f"Dataset {dataset_name} is missing splits: "
            f"{sorted(missing_splits)}"
        )

    selected_splits = {}

    for split_name in split_names:
        selected_splits[split_name] = select_fixed_samples(
            raw_dataset[split_name],
            max_samples,
            sample_seed,
        )

    if dataset_name == "conll2003":
        tokenized, label_names = tokenize_conll_dataset(
            selected_splits,
            tokenizer,
            max_length=settings["max_length"],
        )
    else:
        tokenized = tokenize_sequence_dataset(
            selected_splits,
            tokenizer,
            dataset_name,
            max_length=settings["max_length"],
        )

        label_feature = raw_dataset[
            split_names[0]
        ].features["label"]

        label_names = getattr(
            label_feature,
            "names",
            None,
        )

    return tokenized, label_names


def save_results(
    results,
    dataset_name,
    model_key,
    split_name,
    task_type,
    model,
    label_names,
    sample_count,
    sample_seed,
    max_length,
):
    """Save one model's representations and metadata."""

    output_dir = (
        PROCESSED_RESULTS_DIR
        / "m8_representations"
        / f"sample_{sample_count}"
        / dataset_name
        / model_key
        / split_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    npz_path = output_dir / "representations.npz"
    json_path = output_dir / "metadata.json"

    np.savez_compressed(
        npz_path,
        **results,
    )

    metadata = {
        "dataset": dataset_name,
        "split": split_name,
        "model": MODEL_NAME,
        "model_variant": model_key,
        "task_type": task_type,
        "seed": (
            int(model_key.replace("seed_", ""))
            if model_key.startswith("seed_")
            else None
        ),
        "hidden_size": model.config.hidden_size,
        "num_transformer_layers": model.config.num_hidden_layers,
        "num_hidden_states": len(STAGES),
        "representation_stages": STAGES,
        "representation_shape": list(
            results["hidden_states"].shape
        ),
        "num_examples": sample_count,
        "num_representation_vectors": int(
            results["hidden_states"].shape[0]
        ),
        "sample_seed": sample_seed,
        "max_length": max_length,
        "label_names": label_names,
        "representation_method": (
            "CLS" if task_type == "sequence_classification"
            else "first_subtoken"
        ),
    }

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    print(f"Saved: {npz_path}")
    print(f"Shape: {results['hidden_states'].shape}")


def extract_model(
    dataset_name,
    model_key,
    model,
    tokenizer,
    tokenized_splits,
    label_names,
    device,
    sample_count,
    sample_seed,
    batch_size,
):
    """Extract all required validation splits for one model."""

    settings = DATASET_SETTINGS[dataset_name]
    task_type = settings["task_type"]

    model.eval()

    for split_name, dataset in tokenized_splits.items():

        print(
            f"\nExtracting {dataset_name} | "
            f"{model_key} | {split_name}"
        )

        if task_type == "sequence_classification":
            results = extract_sequence_representations(
                dataset,
                tokenizer,
                model,
                device,
                batch_size=batch_size,
            )
        else:
            results = extract_token_representations(
                dataset,
                tokenizer,
                model,
                device,
                batch_size=batch_size,
            )

        # Preserve original dataset indices after sampling.
        results["example_indices"] = np.asarray(
            dataset["example_index"],
            dtype=np.int64,
        )

        save_results(
            results=results,
            dataset_name=dataset_name,
            model_key=model_key,
            split_name=split_name,
            task_type=task_type,
            model=model,
            label_names=label_names,
            sample_count=sample_count,
            sample_seed=sample_seed,
            max_length=settings["max_length"],
        )

        del results
        gc.collect()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=["all", "sst2", "mnli", "conll2003"],
        default="all",
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=SEEDS,
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=500,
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
        "--device",
        choices=["auto", "cuda", "mps", "cpu"],
        default="auto",
    )

    args = parser.parse_args()

    if args.max_samples < 1 or args.batch_size < 1:
        raise ValueError(
            "max-samples and batch-size must be positive."
        )

    if any(seed not in SEEDS for seed in args.seeds):
        raise ValueError(
            f"Supported seeds are {SEEDS}."
        )

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable.")

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    datasets_to_run = (
        list(DATASET_SETTINGS.keys())
        if args.dataset == "all"
        else [args.dataset]
    )

    print("\n" + "=" * 65)
    print("M8.2 | HIDDEN REPRESENTATION EXTRACTION")
    print("=" * 65)
    print(f"Datasets: {datasets_to_run}")
    print(f"Seeds: {args.seeds}")
    print(f"Maximum examples per split: {args.max_samples}")
    print(f"Batch size: {args.batch_size}")
    print(f"Sample seed: {args.sample_seed}")
    print(f"Device: {device}")

    # Use the same base tokenizer for all models.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    prepared_datasets = {}

    for dataset_name in datasets_to_run:
        print(f"\nPreparing dataset: {dataset_name}")

        tokenized, label_names = prepare_dataset(
            dataset_name,
            tokenizer,
            args.max_samples,
            args.sample_seed,
        )

        prepared_datasets[dataset_name] = (
            tokenized,
            label_names,
        )

    # Load pretrained model and extract baseline representations.
    _, pretrained_model, pretrained_device = (
        load_pretrained_model()
    )

    pretrained_model.to(device)

    for dataset_name in datasets_to_run:
        tokenized, label_names = prepared_datasets[
            dataset_name
        ]

        extract_model(
            dataset_name=dataset_name,
            model_key="pretrained",
            model=pretrained_model,
            tokenizer=tokenizer,
            tokenized_splits=tokenized,
            label_names=label_names,
            device=device,
            sample_count=args.max_samples,
            sample_seed=args.sample_seed,
            batch_size=args.batch_size,
        )

    del pretrained_model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Extract all fine-tuned checkpoints.
    for dataset_name in datasets_to_run:

        tokenized, label_names = prepared_datasets[
            dataset_name
        ]

        for seed in args.seeds:

            print(
                f"\nLoading {dataset_name}, seed {seed}"
            )

            _, model, model_device = load_finetuned_model(
                dataset_name=dataset_name,
                seed=seed,
                device=device,
            )

            extract_model(
                dataset_name=dataset_name,
                model_key=f"seed_{seed}",
                model=model,
                tokenizer=tokenizer,
                tokenized_splits=tokenized,
                label_names=label_names,
                device=device,
                sample_count=args.max_samples,
                sample_seed=args.sample_seed,
                batch_size=args.batch_size,
            )

            del model
            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\n" + "=" * 65)
    print("M8.2 EXTRACTION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
