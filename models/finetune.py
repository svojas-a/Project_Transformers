
"""
M8.1 — Fine-tune DistilBERT on SST-2, MNLI and CoNLL-2003.

Uses:
    data/load_datasets.py
    configs/model_config.yaml
    configs/dataset_config.yaml
    configs/experiment_config.yaml

Outputs:
    results/processed/m8_finetuning/
        checkpoints/
        training_history/
        metadata/

Run from the project root:
    python -m models.finetune --dataset sst2
    python -m models.finetune --dataset mnli
    python -m models.finetune --dataset conll2003
    python -m models.finetune --dataset all
"""

import argparse
import json
import random
from pathlib import Path

import torch
import yaml

from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    get_linear_schedule_with_warmup,
)

from data.load_datasets import load_and_tokenize


# ---------------------------------------------------------
# PROJECT PATHS AND DEFAULTS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_CONFIG_PATH = PROJECT_ROOT / "configs" / "model_config.yaml"
DATASET_CONFIG_PATH = PROJECT_ROOT / "configs" / "dataset_config.yaml"
EXPERIMENT_CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment_config.yaml"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "processed"
    / "m8_finetuning"
)

MODEL_NAME = "distilbert-base-uncased"

DATASETS = ["sst2", "mnli", "conll2003"]

DEFAULT_EPOCHS = 3
DEFAULT_BATCH_SIZE = 8
DEFAULT_LEARNING_RATE = 2e-5
DEFAULT_WEIGHT_DECAY = 0.01


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

def load_yaml(path):
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_project_configs():
    return {
        "model": load_yaml(MODEL_CONFIG_PATH),
        "dataset": load_yaml(DATASET_CONFIG_PATH),
        "experiment": load_yaml(EXPERIMENT_CONFIG_PATH),
    }


# ---------------------------------------------------------
# REPRODUCIBILITY
# ---------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(device_option="auto"):
    if device_option == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        return torch.device("cuda")

    if device_option == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable.")
        return torch.device("mps")

    if device_option == "cpu":
        return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------
# LABEL INFORMATION
# ---------------------------------------------------------

def get_classification_label_names(dataset):
    """
    Retrieve label names from the Hugging Face ClassLabel feature.
    """
    feature = dataset["train"].features["label"]

    if hasattr(feature, "names") and feature.names:
        return list(feature.names)

    raise ValueError(
        "Could not retrieve classification label names "
        "from the training dataset."
    )


def get_conll_label_names(dataset):
    return list(dataset["train"].features["labels"].feature.names)


# ---------------------------------------------------------
# BATCH COLLATION
# ---------------------------------------------------------

def create_collator(tokenizer, task_type):
    """
    Dynamically pad inputs.

    Sequence classification:
        Labels are padded as a one-dimensional tensor.

    Token classification:
        Token labels are padded with -100.
    """

    def collate_batch(features):

        labels = [feature["labels"] for feature in features]

        model_features = []

        for feature in features:
            model_features.append({
                key: feature[key]
                for key in tokenizer.model_input_names
                if key in feature
            })

        batch = tokenizer.pad(
            model_features,
            padding=True,
            return_tensors="pt",
        )

        if task_type == "token_classification":

            padded_length = batch["input_ids"].shape[1]

            padded_labels = []

            for label_sequence in labels:
                padding_length = padded_length - len(label_sequence)

                padded_labels.append(
                    label_sequence + [-100] * padding_length
                )

            batch["labels"] = torch.tensor(
                padded_labels,
                dtype=torch.long,
            )

        else:
            batch["labels"] = torch.tensor(
                labels,
                dtype=torch.long,
            )

        return batch

    return collate_batch


# ---------------------------------------------------------
# MODEL INITIALIZATION
# ---------------------------------------------------------

def initialize_model(
    dataset_name,
    label_names,
    seed,
    device,
):
    """
    Initialize a fresh pretrained DistilBERT model
    with the appropriate task-specific head.
    """

    set_seed(seed)

    if dataset_name == "conll2003":

        label2id = {
            label: index
            for index, label in enumerate(label_names)
        }

        id2label = {
            index: label
            for index, label in enumerate(label_names)
        }

        model = AutoModelForTokenClassification.from_pretrained(
            MODEL_NAME,
            num_labels=len(label_names),
            label2id=label2id,
            id2label=id2label,
        )

    else:

        label2id = {
            label: index
            for index, label in enumerate(label_names)
        }

        id2label = {
            index: label
            for index, label in enumerate(label_names)
        }

        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME,
            num_labels=len(label_names),
            label2id=label2id,
            id2label=id2label,
        )

    model.to(device)

    return model


# ---------------------------------------------------------
# ENTITY EXTRACTION FOR CoNLL-2003
# ---------------------------------------------------------

def extract_entities(tag_sequence):
    """
    Extract BIO entity spans.

    Returns:
        Set of (entity_type, start_position, end_position)
    """

    entities = set()

    current_type = None
    start_position = None

    def close_entity(end_position):
        nonlocal current_type, start_position

        if current_type is not None:
            entities.add(
                (
                    current_type,
                    start_position,
                    end_position - 1,
                )
            )

        current_type = None
        start_position = None

    for index, tag in enumerate(tag_sequence):

        if tag == "O":
            close_entity(index)
            continue

        if "-" not in tag:
            close_entity(index)
            continue

        prefix, entity_type = tag.split("-", 1)

        if prefix == "B":
            close_entity(index)
            current_type = entity_type
            start_position = index

        elif prefix == "I":

            if current_type != entity_type:
                close_entity(index)
                current_type = entity_type
                start_position = index

        else:
            close_entity(index)

    close_entity(len(tag_sequence))

    return entities


# ---------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------

def evaluate_sequence_classification(
    model,
    dataloader,
    device,
):
    model.eval()

    total_loss = 0.0
    total_examples = 0
    correct = 0

    with torch.no_grad():

        for batch in dataloader:

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs = model(**batch)

            labels = batch["labels"]
            predictions = outputs.logits.argmax(dim=-1)

            batch_size = labels.shape[0]

            total_loss += outputs.loss.item() * batch_size
            total_examples += batch_size

            correct += (
                predictions == labels
            ).sum().item()

    return {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": correct / max(total_examples, 1),
        "examples": total_examples,
    }


def evaluate_token_classification(
    model,
    dataloader,
    device,
    label_names,
):
    model.eval()

    total_loss = 0.0
    total_batches = 0

    correct_tokens = 0
    total_tokens = 0

    entity_true_positive = 0
    entity_false_positive = 0
    entity_false_negative = 0

    with torch.no_grad():

        for batch in dataloader:

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs = model(**batch)

            predictions = outputs.logits.argmax(dim=-1)
            labels = batch["labels"]

            total_loss += outputs.loss.item()
            total_batches += 1

            for prediction, target in zip(predictions, labels):

                valid_mask = target != -100

                predicted_ids = prediction[valid_mask].tolist()
                target_ids = target[valid_mask].tolist()

                correct_tokens += sum(
                    predicted == actual
                    for predicted, actual in zip(
                        predicted_ids,
                        target_ids,
                    )
                )

                total_tokens += len(target_ids)

                predicted_tags = [
                    label_names[index]
                    for index in predicted_ids
                ]

                actual_tags = [
                    label_names[index]
                    for index in target_ids
                ]

                predicted_entities = extract_entities(
                    predicted_tags
                )

                actual_entities = extract_entities(
                    actual_tags
                )

                entity_true_positive += len(
                    predicted_entities & actual_entities
                )

                entity_false_positive += len(
                    predicted_entities - actual_entities
                )

                entity_false_negative += len(
                    actual_entities - predicted_entities
                )

    precision = (
        entity_true_positive
        / max(
            entity_true_positive + entity_false_positive,
            1,
        )
    )

    recall = (
        entity_true_positive
        / max(
            entity_true_positive + entity_false_negative,
            1,
        )
    )

    entity_f1 = (
        2 * precision * recall
        / max(precision + recall, 1e-12)
    )

    return {
        "loss": total_loss / max(total_batches, 1),
        "token_accuracy": (
            correct_tokens / max(total_tokens, 1)
        ),
        "entity_precision": precision,
        "entity_recall": recall,
        "entity_f1": entity_f1,
        "tokens": total_tokens,
    }


# ---------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------

def evaluate_model(
    model,
    tokenized_dataset,
    dataset_name,
    tokenizer,
    device,
    label_names,
    batch_size,
):
    """
    Evaluate on the appropriate validation split(s).
    """

    if dataset_name == "mnli":
        validation_splits = [
            "validation_matched",
            "validation_mismatched",
        ]

    else:
        validation_splits = ["validation"]

    task_type = (
        "token_classification"
        if dataset_name == "conll2003"
        else "sequence_classification"
    )

    collator = create_collator(tokenizer, task_type)

    results = {}

    for split_name in validation_splits:

        if split_name not in tokenized_dataset:
            raise ValueError(
                f"Missing validation split: {split_name}"
            )

        validation_loader = DataLoader(
            tokenized_dataset[split_name],
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=0,
        )

        if dataset_name == "conll2003":

            metrics = evaluate_token_classification(
                model,
                validation_loader,
                device,
                label_names,
            )

        else:

            metrics = evaluate_sequence_classification(
                model,
                validation_loader,
                device,
            )

        results[split_name] = metrics

    return results


# ---------------------------------------------------------
# TRAINING
# ---------------------------------------------------------

def train_one_run(
    dataset_name,
    tokenized_dataset,
    tokenizer,
    label_names,
    seed,
    epochs,
    batch_size,
    learning_rate,
    weight_decay,
    warmup_ratio,
    device,
):
    """
    Fine-tune one dataset using one random seed.
    """

    print("\n" + "=" * 65)
    print(f"M8.1 | Dataset: {dataset_name} | Seed: {seed}")
    print("=" * 65)

    set_seed(seed)

    task_type = (
        "token_classification"
        if dataset_name == "conll2003"
        else "sequence_classification"
    )

    model = initialize_model(
        dataset_name,
        label_names,
        seed,
        device,
    )

    collator = create_collator(tokenizer, task_type)

    train_loader = DataLoader(
        tokenized_dataset["train"],
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=(device.type == "cuda"),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    total_training_steps = len(train_loader) * epochs

    warmup_steps = int(
        total_training_steps * warmup_ratio
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )

    checkpoint_dir = (
        OUTPUT_DIR
        / "checkpoints"
        / dataset_name
        / f"seed_{seed}"
    )

    history_dir = OUTPUT_DIR / "training_history"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)

    history = []

    best_score = float("-inf")
    best_epoch = None

    for epoch in range(epochs):

        model.train()

        total_train_loss = 0.0
        total_batches = 0

        print(
            f"\nEpoch {epoch + 1}/{epochs}"
        )

        for batch_index, batch in enumerate(train_loader):

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            optimizer.zero_grad(set_to_none=True)

            outputs = model(**batch)

            loss = outputs.loss

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()
            scheduler.step()

            total_train_loss += loss.item()
            total_batches += 1

            if (batch_index + 1) % 100 == 0:
                print(
                    f"  Batch {batch_index + 1}/"
                    f"{len(train_loader)} | "
                    f"Loss: {loss.item():.4f}"
                )

        train_loss = (
            total_train_loss / max(total_batches, 1)
        )

        validation_results = evaluate_model(
            model,
            tokenized_dataset,
            dataset_name,
            tokenizer,
            device,
            label_names,
            batch_size,
        )

        if dataset_name == "conll2003":

            validation_metrics = validation_results["validation"]

            selection_score = validation_metrics["entity_f1"]

        elif dataset_name == "mnli":

            validation_metrics = validation_results[
                "validation_matched"
            ]

            selection_score = validation_metrics["accuracy"]

        else:

            validation_metrics = validation_results["validation"]

            selection_score = validation_metrics["accuracy"]

        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation": validation_results,
        }

        history.append(epoch_record)

        print(f"Training loss: {train_loss:.4f}")

        for split_name, metrics in validation_results.items():

            print(f"\n{split_name}:")

            for metric_name, metric_value in metrics.items():

                if isinstance(metric_value, float):
                    print(
                        f"  {metric_name}: {metric_value:.4f}"
                    )

                else:
                    print(
                        f"  {metric_name}: {metric_value}"
                    )

        if selection_score > best_score:

            best_score = selection_score
            best_epoch = epoch + 1

            model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)

            print(
                f"\nBest checkpoint saved: {checkpoint_dir}"
            )

    # Save complete training history.

    history_path = (
        history_dir
        / f"{dataset_name}_seed_{seed}.json"
    )

    with open(history_path, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    # Save run metadata.

    metadata = {
        "dataset": dataset_name,
        "model_name": MODEL_NAME,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "best_epoch": best_epoch,
        "best_validation_score": best_score,
        "selection_metric": (
            "entity_f1"
            if dataset_name == "conll2003"
            else "matched_accuracy"
            if dataset_name == "mnli"
            else "accuracy"
        ),
        "label_names": label_names,
        "checkpoint": str(checkpoint_dir),
        "history": str(history_path),
        "device": str(device),
    }

    metadata_dir = OUTPUT_DIR / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = (
        metadata_dir
        / f"{dataset_name}_seed_{seed}.json"
    )

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nRun completed.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation score: {best_score:.4f}")
    print(f"Checkpoint: {checkpoint_dir}")

    del model
    del optimizer
    del scheduler

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metadata


# ---------------------------------------------------------
# DATASET PIPELINE
# ---------------------------------------------------------

def run_dataset(
    dataset_name,
    configs,
    seeds,
    epochs,
    batch_size,
    learning_rate,
    weight_decay,
    warmup_ratio,
    max_samples,
    device,
):
    print("\n" + "#" * 70)
    print(f"STARTING M8.1: {dataset_name.upper()}")
    print("#" * 70)

    dataset_settings = configs["dataset"]["datasets"][dataset_name]

    max_length = dataset_settings["max_length"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print(f"Loading dataset: {dataset_name}")
    print(f"Maximum sequence length: {max_length}")

    # Use the same sampled examples across seeds.
    base_seed = configs["experiment"]["experiment"]["seed"]

    loaded = load_and_tokenize(
        dataset_name=dataset_name,
        tokenizer=tokenizer,
        max_length=max_length,
        max_samples=max_samples,
        seed=base_seed,
    )

    if dataset_name == "conll2003":

        tokenized_dataset, label_names = loaded

    else:

        tokenized_dataset = loaded

        # Convert Hugging Face's "label" column to "labels".
        # Preserve the ClassLabel feature and its label names.
        for split_name in tokenized_dataset:

        
            if "label" in tokenized_dataset[split_name].column_names:

                tokenized_dataset[split_name] = (
                    tokenized_dataset[split_name].rename_column(
                        "label",
                        "labels",
                    )
                )

        label_names = (
        tokenized_dataset["train"].features["labels"].names
    )

        if not label_names:
            raise ValueError("Could not determine classification labels.")

    print(f"Labels: {label_names}")

    print(
        f"Training examples: "
        f"{len(tokenized_dataset['train'])}"
    )

    completed_runs = []

    for seed in seeds:

        metadata = train_one_run(
            dataset_name=dataset_name,
            tokenized_dataset=tokenized_dataset,
            tokenizer=tokenizer,
            label_names=label_names,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            warmup_ratio=warmup_ratio,
            device=device,
        )

        completed_runs.append(metadata)

    return completed_runs


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="M8.1 DistilBERT fine-tuning experiments"
    )

    parser.add_argument(
        "--dataset",
        choices=DATASETS + ["all"],
        default="sst2",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=DEFAULT_WEIGHT_DECAY,
    )

    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional reproducible sample limit per split.",
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")

    if args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("Invalid learning rate or weight decay.")

    if not 0 <= args.warmup_ratio < 1:
        parser.error("Warmup ratio must be in [0, 1).")

    if args.max_samples is not None and args.max_samples < 1:
        parser.error("max-samples must be positive.")

    configs = load_project_configs()

    base_seed = configs["experiment"]["experiment"]["seed"]

    seeds = (
        args.seeds
        if args.seeds is not None
        else [base_seed, base_seed + 1, base_seed + 2]
    )

    device = get_device(args.device)

    selected_datasets = (
        DATASETS
        if args.dataset == "all"
        else [args.dataset]
    )

    print("\nM8.1 FINE-TUNING EXPERIMENT")
    print("-" * 50)
    print(f"Model: {MODEL_NAME}")
    print(f"Datasets: {selected_datasets}")
    print(f"Seeds: {seeds}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Device: {device}")
    print(f"Output: {OUTPUT_DIR}")

    all_results = []

    for dataset_name in selected_datasets:

        results = run_dataset(
            dataset_name=dataset_name,
            configs=configs,
            seeds=seeds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            max_samples=args.max_samples,
            device=device,
        )

        all_results.extend(results)

    summary_dir = OUTPUT_DIR / "metadata"
    summary_dir.mkdir(parents=True, exist_ok=True)

    summary_path = summary_dir / "m8_1_summary.json"

    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as file:
            existing_results = json.load(file)
        if not isinstance(existing_results, list):
            raise ValueError(
                f"Expected a list of run metadata in {summary_path}."
            )
        new_keys = {
            (result["dataset"], int(result["seed"]))
            for result in all_results
        }
        existing_results = [
            result
            for result in existing_results
            if (result["dataset"], int(result["seed"])) not in new_keys
        ]
        all_results = existing_results + all_results

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4)

    print("\n" + "=" * 65)
    print("M8.1 EXPERIMENTS COMPLETED")
    print("=" * 65)
    print(f"Total runs in summary: {len(all_results)}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
