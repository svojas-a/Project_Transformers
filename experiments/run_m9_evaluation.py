import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
import gc
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.load_finetuned import load_finetuned_model
from representations.run_m8_extraction import prepare_dataset

from evaluation.classification_metrics import (
    calculate_classification_metrics,
)
from evaluation.token_metrics import calculate_token_metrics
from evaluation.prediction_consistency import (
    calculate_prediction_consistency,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    ROOT_DIR
    / "results"
    / "processed"
    / "m9_evaluation"
    / "sample_500"
)

DATASETS = ["sst2", "mnli", "conll2003"]
SEEDS = [42, 43, 44]

MAX_SAMPLES = 500
SAMPLE_SEED = 42
BATCH_SIZE = 4

SPLITS = {
    "sst2": ["validation"],
    "mnli": [
        "validation_matched",
        "validation_mismatched",
    ],
    "conll2003": ["validation"],
}


# --------------------------------------------------
# UTILITIES
# --------------------------------------------------

def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def create_evaluation_collator(tokenizer, task_type):

    def collate(features):

        model_features = [
            {
                key: feature[key]
                for key in tokenizer.model_input_names
                if key in feature
            }
            for feature in features
        ]

        batch = tokenizer.pad(
            model_features,
            padding=True,
            return_tensors="pt",
        )

        if task_type == "token_classification":

            max_length = batch["input_ids"].shape[1]

            labels = [
                feature["labels"]
                + [-100] * (
                    max_length - len(feature["labels"])
                )
                for feature in features
            ]

        else:

            labels = [
                feature["label"]
                for feature in features
            ]

        return {
            "inputs": batch,
            "labels": torch.tensor(labels, dtype=torch.long),
            "example_indices": [
                feature["example_index"]
                for feature in features
            ],
        }

    return collate


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate_split(
    model,
    dataset,
    tokenizer,
    device,
    label_names,
    dataset_name,
):

    task_type = (
        "token_classification"
        if dataset_name == "conll2003"
        else "sequence_classification"
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=create_evaluation_collator(
            tokenizer,
            task_type,
        ),
        num_workers=0,
    )

    all_predictions = []
    all_gold = []
    all_indices = []

    model.eval()

    for batch in loader:

        inputs = {
            key: value.to(device)
            for key, value in batch["inputs"].items()
        }

        labels = batch["labels"]

        with torch.inference_mode():
            outputs = model(**inputs)

        predictions = outputs.logits.argmax(dim=-1)

        if task_type == "sequence_classification":

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_gold.extend(labels.tolist())

        else:

            predictions = predictions.cpu()
            labels = labels.cpu()

            for predicted, actual in zip(
                predictions,
                labels,
            ):

                valid_mask = actual != -100

                predicted_ids = predicted[valid_mask].tolist()
                actual_ids = actual[valid_mask].tolist()

                predicted_tags = [
                    label_names[index]
                    for index in predicted_ids
                ]

                actual_tags = [
                    label_names[index]
                    for index in actual_ids
                ]

                all_predictions.append(predicted_tags)
                all_gold.append(actual_tags)

        all_indices.extend(batch["example_indices"])

    if task_type == "sequence_classification":

        metrics = calculate_classification_metrics(
            all_gold,
            all_predictions,
            label_names=label_names,
        )

    else:

        metrics = calculate_token_metrics(
            all_gold,
            all_predictions,
        )

    return {
        "metrics": metrics,
        "predictions": all_predictions,
        "gold": all_gold,
        "example_indices": all_indices,
    }


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_metric_rows = []
    all_consistency = {}

    for dataset_name in DATASETS:

        print("\n" + "=" * 65)
        print(f"M9 EVALUATION: {dataset_name.upper()}")
        print("=" * 65)

        # Load seed 42 first to obtain the tokenizer
        # and prepare the common validation samples.

        tokenizer, first_model, device = load_finetuned_model(
            dataset_name,
            SEEDS[0],
        )

        tokenized_dataset, label_names = prepare_dataset(
            dataset_name=dataset_name,
            tokenizer=tokenizer,
            max_samples=MAX_SAMPLES,
            sample_seed=SAMPLE_SEED,
        )

        dataset_predictions = {
            split: {}
            for split in SPLITS[dataset_name]
        }

        dataset_gold = {}

        for seed in SEEDS:

            print(f"\nEvaluating {dataset_name} | seed {seed}")

            if seed == SEEDS[0]:
                model = first_model
            else:
                _, model, _ = load_finetuned_model(
                    dataset_name,
                    seed,
                    device=device,
                )

            for split_name in SPLITS[dataset_name]:

                print(f"  Split: {split_name}")

                result = evaluate_split(
                    model=model,
                    dataset=tokenized_dataset[split_name],
                    tokenizer=tokenizer,
                    device=device,
                    label_names=label_names,
                    dataset_name=dataset_name,
                )

                metrics = result["metrics"]

                dataset_predictions[split_name][seed] = (
                    result["predictions"]
                )

                # Verify identical gold labels across seeds.

                if seed == SEEDS[0]:
                    dataset_gold[split_name] = result["gold"]

                elif result["gold"] != dataset_gold[split_name]:
                    raise ValueError(
                        f"Gold labels differ across seeds: "
                        f"{dataset_name}/{split_name}"
                    )

                metric_record = {
                    "dataset": dataset_name,
                    "seed": seed,
                    "split": split_name,
                }

                for key, value in metrics.items():
                    if isinstance(value, (int, float)):
                        metric_record[key] = value

                all_metric_rows.append(metric_record)

                # Save complete metrics and predictions.

                output_path = (
                    OUTPUT_DIR
                    / dataset_name
                    / f"seed_{seed}"
                    / split_name
                )

                save_json(
                    metrics,
                    output_path / "metrics.json",
                )

                save_json(
                    {
                        "dataset": dataset_name,
                        "seed": seed,
                        "split": split_name,
                        "example_indices": result["example_indices"],
                        "gold": result["gold"],
                        "predictions": result["predictions"],
                    },
                    output_path / "predictions.json",
                )

                for key, value in metrics.items():
                    if isinstance(value, (int, float)):
                        print(f"    {key}: {value:.4f}")

            del model

            if seed == SEEDS[0]:
                first_model = None

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # --------------------------------------------------
        # PREDICTION CONSISTENCY
        # --------------------------------------------------

        print(f"\nPrediction consistency: {dataset_name}")

        for split_name in SPLITS[dataset_name]:

            predictions_by_seed = (
                dataset_predictions[split_name]
            )

            if dataset_name == "conll2003":

                # Flatten aligned word-level predictions.
                predictions_by_seed = {
                    seed: [
                        tag
                        for sentence in predictions
                        for tag in sentence
                    ]
                    for seed, predictions
                    in predictions_by_seed.items()
                }

            consistency = calculate_prediction_consistency(
                predictions_by_seed
            )

            all_consistency[
                f"{dataset_name}_{split_name}"
            ] = consistency

            print(
                f"  Mean pairwise agreement: "
                f"{consistency['mean_pairwise_agreement']:.4f}"
            )

            print(
                f"  Unanimous agreement: "
                f"{consistency['unanimous_agreement']:.4f}"
            )

        del tokenized_dataset
        gc.collect()

    # --------------------------------------------------
    # SAVE AGGREGATED RESULTS
    # --------------------------------------------------

    csv_path = OUTPUT_DIR / "metrics_per_seed.csv"

    if all_metric_rows:

        fieldnames = sorted({
            key
            for row in all_metric_rows
            for key in row
        })

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()
            writer.writerows(all_metric_rows)

    save_json(
        all_consistency,
        OUTPUT_DIR / "prediction_consistency.json",
    )

    save_json(
        {
            "datasets": DATASETS,
            "seeds": SEEDS,
            "max_samples": MAX_SAMPLES,
            "sample_seed": SAMPLE_SEED,
            "batch_size": BATCH_SIZE,
            "splits": SPLITS,
            "completed_metric_rows": len(all_metric_rows),
        },
        OUTPUT_DIR / "run_summary.json",
    )

    print("\n" + "=" * 65)
    print("M9 EVALUATION COMPLETED")
    print("=" * 65)
    print(f"Metric rows: {len(all_metric_rows)}")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
