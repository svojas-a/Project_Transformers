import json
from pathlib import Path

import numpy as np

from data.load_datasets import load_and_tokenize
from models.load_pretrained import load_pretrained_model
from representations.extract_hidden_states import (
    extract_sequence_representations,
    extract_token_representations,
)

# --------------------------------------------------
# M6.1 CONFIGURATION
# --------------------------------------------------

DATASETS = ["sst2", "mnli", "conll2003"]

# Calibration examples are drawn only from the training split.
# Increase this for the final experiment after the pilot is validated.
CALIBRATION_SAMPLES = 1000
MAX_LENGTH = 128
BATCH_SIZE = 16

OUTPUT_DIR = Path("results/raw/pca_calibration")
RANDOM_SEED = 42


def save_calibration(results, dataset_name, model, label_names=None):
    """Save calibration representations and provenance metadata."""
    dataset_dir = OUTPUT_DIR / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    npz_path = dataset_dir / "train_calibration.npz"
    metadata_path = dataset_dir / "train_calibration.json"

    # Explicitly store float32 representations for consistent downstream PCA.
    arrays = dict(results)
    arrays["hidden_states"] = np.asarray(
        arrays["hidden_states"], dtype=np.float32
    )
    np.savez_compressed(npz_path, **arrays)

    metadata = {
        "experiment": "M6.1 PCA calibration extraction",
        "dataset": dataset_name,
        "split": "train",
        "num_examples_requested": CALIBRATION_SAMPLES,
        "num_examples_extracted": int(
            len(results["example_indices"])
        ),
        "representation_shape": list(
            results["hidden_states"].shape
        ),
        "representation_stages": [
            "embedding",
            "layer_1",
            "layer_2",
            "layer_3",
            "layer_4",
            "layer_5",
            "layer_6",
        ],
        "model": "distilbert-base-uncased",
        "hidden_size": int(model.config.hidden_size),
        "num_transformer_layers": int(model.config.num_hidden_layers),
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "random_seed": RANDOM_SEED,
        "calibration_policy": (
            "Training split only. Validation/test examples must not be "
            "used to fit PCA components."
        ),
        "representation_population": (
            "CLS vector per example"
            if dataset_name in ("sst2", "mnli")
            else (
                "First-subtoken word vectors; special tokens, padding, "
                "and continuation subtokens excluded. Sentence offsets "
                "preserve sentence grouping."
            )
        ),
        "label_names": label_names,
        "saved_arrays": list(arrays.keys()),
    }

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print(f"Saved calibration data: {npz_path}")
    print(f"Saved metadata:         {metadata_path}")
    print(f"Hidden-state shape:     {results['hidden_states'].shape}")


def process_dataset(dataset_name, tokenizer, model, device):
    print("\n" + "=" * 65)
    print(f"M6.1 PCA CALIBRATION EXTRACTION: {dataset_name.upper()}")
    print("=" * 65)

    loaded = load_and_tokenize(
        dataset_name=dataset_name,
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
        max_samples=CALIBRATION_SAMPLES,
    )

    if dataset_name == "conll2003":
        tokenized_dataset, label_names = loaded
    else:
        tokenized_dataset = loaded
        label_names = None

    if "train" not in tokenized_dataset:
        raise KeyError(
            f"{dataset_name}: tokenized dataset has no 'train' split."
        )

    calibration_split = tokenized_dataset["train"]

    if len(calibration_split) == 0:
        raise ValueError(
            f"{dataset_name}: training calibration split is empty."
        )

    if dataset_name == "conll2003":
        results = extract_token_representations(
            dataset=calibration_split,
            tokenizer=tokenizer,
            model=model,
            device=device,
            batch_size=BATCH_SIZE,
        )
    else:
        results = extract_sequence_representations(
            dataset=calibration_split,
            tokenizer=tokenizer,
            model=model,
            device=device,
            batch_size=BATCH_SIZE,
        )

    hidden_states = results["hidden_states"]

    if hidden_states.ndim != 3:
        raise ValueError(
            f"{dataset_name}: expected [samples, 7, hidden_size], "
            f"got {hidden_states.shape}."
        )

    if hidden_states.shape[1] != 7:
        raise ValueError(
            f"{dataset_name}: expected 7 representation stages, "
            f"got {hidden_states.shape[1]}."
        )

    if hidden_states.shape[2] != model.config.hidden_size:
        raise ValueError(
            f"{dataset_name}: hidden dimension does not match model config."
        )

    if not np.isfinite(hidden_states).all():
        raise ValueError(
            f"{dataset_name}: extracted representations contain NaN or Inf."
        )

    save_calibration(
        results=results,
        dataset_name=dataset_name,
        model=model,
        label_names=label_names,
    )


def main():
    print("Starting M6.1: PCA calibration data extraction")
    print(f"Calibration examples per dataset: {CALIBRATION_SAMPLES}")
    print("Calibration split: train only")
    print(f"Output directory: {OUTPUT_DIR}")

    tokenizer, model, device = load_pretrained_model()
    model.eval()

    print(f"Device: {device}")
    print(f"Model: {model.config._name_or_path}")

    for dataset_name in DATASETS:
        process_dataset(
            dataset_name=dataset_name,
            tokenizer=tokenizer,
            model=model,
            device=device,
        )

    print("\n" + "=" * 65)
    print("M6.1 CALIBRATION EXTRACTION COMPLETED")
    print("=" * 65)
    print(f"Outputs saved under: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
