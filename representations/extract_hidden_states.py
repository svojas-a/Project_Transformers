
import json
from pathlib import Path

import numpy as np
import torch

from utils.paths import RAW_RESULTS_DIR


def extract_sequence_representations(
    dataset,
    tokenizer,
    model,
    device,
    batch_size=4
):
    """
    Extract CLS representations for sequence-classification tasks.

    Output shape:
        [num_examples, 7, 768]
    """
    all_representations = []
    all_labels = []
    example_indices = []

    for start in range(0, len(dataset), batch_size):
        end = min(start + batch_size, len(dataset))
        batch_samples = dataset.select(range(start, end))

        features = [
            {
                "input_ids": sample["input_ids"],
                "attention_mask": sample["attention_mask"]
            }
            for sample in batch_samples
        ]

        batch = tokenizer.pad(
            features,
            padding=True,
            return_tensors="pt"
        )

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        with torch.inference_mode():
            outputs = model(**batch)

        # Each hidden state: [batch, sequence_length, hidden_size]
        # Stack CLS vectors from embedding output + six layers.
        representations = torch.stack(
            [hidden[:, 0, :] for hidden in outputs.hidden_states],
            dim=1
        )

        all_representations.append(
            representations.cpu().numpy().astype(np.float32)
        )

        all_labels.extend(batch_samples["label"])
        example_indices.extend(range(start, end))

    return {
        "hidden_states": np.concatenate(all_representations, axis=0),
        "labels": np.asarray(all_labels, dtype=np.int64),
        "example_indices": np.asarray(example_indices, dtype=np.int64)
    }


def extract_token_representations(
    dataset,
    tokenizer,
    model,
    device,
    batch_size=4
):
    """
    Extract first-subtoken representations for CoNLL-2003.

    Positions with label -100 are excluded. These include
    special tokens, padding, and continuation subtokens.

    Output shape:
        [total_valid_words, 7, 768]
    """
    all_representations = []
    all_labels = []

    # offsets[i]: starting position of sentence i
    # offsets[i+1]: ending position of sentence i
    offsets = [0]

    example_indices = []

    for start in range(0, len(dataset), batch_size):
        end = min(start + batch_size, len(dataset))
        batch_samples = dataset.select(range(start, end))

        features = [
            {
                "input_ids": sample["input_ids"],
                "attention_mask": sample["attention_mask"]
            }
            for sample in batch_samples
        ]

        batch = tokenizer.pad(
            features,
            padding=True,
            return_tensors="pt"
        )

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        # Pad the aligned labels with -100.
        labels_batch = torch.full(
            batch["input_ids"].shape,
            fill_value=-100,
            dtype=torch.long,
            device=device
        )

        for i, sample in enumerate(batch_samples):
            sample_labels = torch.tensor(
                sample["labels"],
                dtype=torch.long,
                device=device
            )

            labels_batch[i, :len(sample_labels)] = sample_labels

        with torch.inference_mode():
            outputs = model(**batch)

        for i in range(len(batch_samples)):
            valid_positions = labels_batch[i] != -100

            valid_labels = labels_batch[i][valid_positions]

            # [valid_words, 7, hidden_size]
            representations = torch.stack(
                [
                    hidden[i, valid_positions, :]
                    for hidden in outputs.hidden_states
                ],
                dim=1
            )

            all_representations.append(
                representations.cpu().numpy().astype(np.float32)
            )

            all_labels.extend(
                valid_labels.cpu().numpy().tolist()
            )

            offsets.append(offsets[-1] + len(valid_labels))
            example_indices.append(start + i)

    if all_representations:
        representations = np.concatenate(
            all_representations,
            axis=0
        )
    else:
        representations = np.empty(
            (0, len(outputs.hidden_states), model.config.hidden_size),
            dtype=np.float32
        )

    return {
        "hidden_states": representations,
        "labels": np.asarray(all_labels, dtype=np.int64),
        "offsets": np.asarray(offsets, dtype=np.int64),
        "example_indices": np.asarray(example_indices, dtype=np.int64)
    }


def save_extraction(
    results,
    dataset_name,
    split_name,
    task_type,
    model,
    label_names=None
):
    """
    Save representations as compressed NumPy data and
    experiment metadata as JSON.
    """
    output_dir = RAW_RESULTS_DIR / "representations"
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{dataset_name}_{split_name}_pretrained"

    npz_path = output_dir / f"{filename}.npz"
    metadata_path = output_dir / f"{filename}.json"

    np.savez_compressed(npz_path, **results)

    metadata = {
        "dataset": dataset_name,
        "split": split_name,
        "task_type": task_type,
        "model": "distilbert-base-uncased",
        "hidden_size": model.config.hidden_size,
        "num_transformer_layers": model.config.num_hidden_layers,
        "num_hidden_states": model.config.num_hidden_layers + 1,
        "representation_stages": [
            "embedding",
            "layer_1",
            "layer_2",
            "layer_3",
            "layer_4",
            "layer_5",
            "layer_6"
        ],
        "representation_shape": list(
            results["hidden_states"].shape
        ),
        "num_labels": len(results["labels"]),
        "label_names": label_names
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print(f"Saved representations: {npz_path}")
    print(f"Saved metadata: {metadata_path}")

    return npz_path, metadata_path
