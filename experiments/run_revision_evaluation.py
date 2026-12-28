"""Extract seed predictions and cheap confidence scores on calibration/test splits."""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from evaluation.uncertainty import summarize_logits
from models.load_finetuned import load_finetuned_model
from representations.run_m8_extraction import prepare_dataset


ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT_DIR / "results" / "processed" / "revision_evaluation"
DATASETS = ("sst2", "mnli", "conll2003")
CALIBRATION_SPLITS = {
    "sst2": "validation",
    "mnli": "validation_matched",
    "conll2003": "validation",
}
TEST_SPLITS = {
    "sst2": "test",
    "mnli": "validation_mismatched",
    "conll2003": "test",
}


def _collate(tokenizer, dataset_name):
    task_is_token = dataset_name == "conll2003"

    def collate(examples):
        model_features = [
            {key: example[key] for key in tokenizer.model_input_names if key in example}
            for example in examples
        ]
        inputs = tokenizer.pad(
            model_features,
            padding=True,
            return_tensors="pt",
        )
        if task_is_token:
            length = inputs["input_ids"].shape[1]
            labels = [
                example["labels"] + [-100] * (length - len(example["labels"]))
                for example in examples
            ]
        else:
            labels = [example["label"] for example in examples]

        return {
            "inputs": inputs,
            "labels": torch.tensor(labels, dtype=torch.long),
            "example_indices": [int(example["example_index"]) for example in examples],
        }

    return collate


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def evaluate_model(
    model,
    dataset,
    tokenizer,
    device,
    dataset_name,
    label_names,
    batch_size,
):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate(tokenizer, dataset_name),
        num_workers=0,
    )
    is_token_task = dataset_name == "conll2003"
    all_predictions = []
    confidence_rows = []
    example_indices = []

    model.eval()
    _synchronize(device)
    started_at = time.perf_counter()
    for batch in loader:
        inputs = {key: value.to(device) for key, value in batch["inputs"].items()}
        labels = batch["labels"]
        with torch.inference_mode():
            logits = model(**inputs).logits
        logits_np = logits.detach().float().cpu().numpy()

        if is_token_task:
            valid_mask = (labels != -100).numpy()
            scores = summarize_logits(logits_np, token_mask=valid_mask)
            predictions = logits.argmax(dim=-1).detach().cpu().numpy()
            for row, valid in zip(predictions, valid_mask):
                all_predictions.append(
                    [label_names[int(label)] for label in row[valid]]
                )
        else:
            scores = summarize_logits(logits_np)
            all_predictions.extend(logits.argmax(dim=-1).detach().cpu().tolist())

        for offset, example_index in enumerate(batch["example_indices"]):
            confidence_rows.append(
                {
                    "example_index": int(example_index),
                    "max_softmax": float(scores["max_softmax"][offset]),
                    "logit_margin": float(scores["logit_margin"][offset]),
                    "entropy": float(scores["entropy"][offset]),
                }
            )
        example_indices.extend(batch["example_indices"])

    _synchronize(device)
    elapsed_seconds = time.perf_counter() - started_at
    if len(all_predictions) != len(dataset):
        raise RuntimeError("Not every selected example received a prediction.")
    if len(set(example_indices)) != len(example_indices):
        raise ValueError("Selected dataset contains duplicate example indices.")

    return {
        "predictions": all_predictions,
        "example_indices": example_indices,
        "confidence": pd.DataFrame(confidence_rows),
        "elapsed_seconds": float(elapsed_seconds),
    }


def _save_model_split(
    result,
    output_dir,
    dataset_name,
    split_name,
    seed,
    device,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    result["confidence"].to_csv(output_dir / "confidence.csv", index=False)
    with (output_dir / "predictions.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "dataset": dataset_name,
                "split": split_name,
                "seed": seed,
                "example_indices": result["example_indices"],
                "predictions": result["predictions"],
            },
            file,
            indent=2,
        )
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "dataset": dataset_name,
                "split": split_name,
                "seed": seed,
                "n_examples": len(result["example_indices"]),
                "device": str(device),
                "forward_elapsed_seconds": result["elapsed_seconds"],
                "forward_seconds_per_example": (
                    result["elapsed_seconds"] / len(result["example_indices"])
                ),
            },
            file,
            indent=2,
        )


def run(
    datasets,
    seeds,
    max_samples,
    sample_seed,
    batch_size,
    device_name,
    output_root,
):
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError("Provide at least two unique seeds.")
    if max_samples < 1 or batch_size < 1:
        raise ValueError("max_samples and batch_size must be positive.")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if device_name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable.")
    if device_name == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_name)

    summaries = []
    for dataset_name in datasets:
        calibration_split = CALIBRATION_SPLITS[dataset_name]
        test_split = TEST_SPLITS[dataset_name]
        print(f"\n{dataset_name}: preparing {calibration_split} and {test_split}")
        tokenizer, first_model, model_device = load_finetuned_model(
            dataset_name,
            seeds[0],
            device=device,
        )
        if model_device != device:
            raise RuntimeError(f"Loaded model on {model_device}, expected {device}.")

        tokenized_splits, label_names = prepare_dataset(
            dataset_name=dataset_name,
            tokenizer=tokenizer,
            max_samples=max_samples,
            sample_seed=sample_seed,
            splits=[calibration_split, test_split],
        )

        for seed in seeds:
            if seed == seeds[0]:
                model = first_model
            else:
                _, model, _ = load_finetuned_model(
                    dataset_name,
                    seed,
                    device=device,
                )

            for split_name in (calibration_split, test_split):
                print(
                    f"Evaluating {dataset_name}/{split_name}/seed_{seed} "
                    f"({len(tokenized_splits[split_name])} examples)"
                )
                result = evaluate_model(
                    model=model,
                    dataset=tokenized_splits[split_name],
                    tokenizer=tokenizer,
                    device=device,
                    dataset_name=dataset_name,
                    label_names=label_names,
                    batch_size=batch_size,
                )
                output_dir = output_root / dataset_name / split_name / f"seed_{seed}"
                _save_model_split(
                    result,
                    output_dir,
                    dataset_name,
                    split_name,
                    seed,
                    device,
                )
                summaries.append(
                    {
                        "dataset": dataset_name,
                        "split": split_name,
                        "seed": seed,
                        "n_examples": len(result["example_indices"]),
                        "forward_elapsed_seconds": result["elapsed_seconds"],
                        "forward_seconds_per_example": (
                            result["elapsed_seconds"] / len(result["example_indices"])
                        ),
                    }
                )
                del result

            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            elif device.type == "mps":
                torch.mps.empty_cache()

        del tokenized_splits, first_model
        gc.collect()

    summary = pd.DataFrame(summaries)
    output_root.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_root / "run_summary.csv", index=False)
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Extract predictions and confidence baselines for the revision."
    )
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "mps", "cpu"],
        default="auto",
    )
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()

    summary = run(
        datasets=args.datasets,
        seeds=args.seeds,
        max_samples=args.max_samples,
        sample_seed=args.sample_seed,
        batch_size=args.batch_size,
        device_name=args.device,
        output_root=args.output_root,
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
