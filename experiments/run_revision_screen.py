"""Fit on calibration splits and evaluate frozen seed-instability screens."""

import argparse
import json
from pathlib import Path

import pandas as pd

from statistics.chaos_prediction import build_single_model_sensitivity_features
from statistics.revision_screening import (
    build_disagreement_targets,
    fit_frozen_screens,
    summarize_seed_count_stability,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
CALIBRATION_SENSITIVITY_ROOT = (
    ROOT_DIR
    / "results"
    / "processed"
    / "m8_jacobian_sensitivity"
    / "sample_500_dirs_20"
)
TEST_SENSITIVITY_ROOT = (
    ROOT_DIR / "results" / "processed" / "revision_jacobian" / "sample_500_dirs_20"
)
EVALUATION_ROOT = ROOT_DIR / "results" / "processed" / "revision_evaluation"
OUTPUT_ROOT = ROOT_DIR / "results" / "processed" / "revision_screen"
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
SEEDS = (42, 43, 44, 45, 46)
CONFIDENCE_COLUMNS = ("max_softmax", "logit_margin", "entropy")


def _read_predictions(dataset, split, evaluation_root):
    maps = {}
    for seed in SEEDS:
        path = evaluation_root / dataset / split / f"seed_{seed}" / "predictions.json"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing prediction output for seed {seed}: {path}"
            )
        with path.open(encoding="utf-8") as file:
            result = json.load(file)
        indices = result.get("example_indices")
        predictions = result.get("predictions")
        if not isinstance(indices, list) or not isinstance(predictions, list):
            raise ValueError(f"Malformed prediction output: {path}")
        if len(indices) != len(predictions) or len(set(indices)) != len(indices):
            raise ValueError(f"Prediction indices are invalid: {path}")
        maps[f"seed_{seed}"] = dict(zip(indices, predictions))
    return maps


def _read_sensitivity(path):
    if not path.exists():
        raise FileNotFoundError(path)
    metrics = pd.read_csv(path)
    return build_single_model_sensitivity_features(
        metrics,
        model_variant="seed_42",
    )


def _read_confidence(dataset, split, evaluation_root):
    path = evaluation_root / dataset / split / "seed_42" / "confidence.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    required = {"example_index", *CONFIDENCE_COLUMNS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if frame["example_index"].duplicated().any():
        raise ValueError(f"Duplicate confidence rows in {path}")
    return frame.set_index("example_index").loc[:, CONFIDENCE_COLUMNS].sort_index()


def _merge_features(sensitivity, confidence, target, split):
    expected = target.index
    if set(sensitivity.index) != set(expected):
        raise ValueError(f"{split} sensitivity indices do not match seed predictions.")
    if set(confidence.index) != set(expected):
        raise ValueError(f"{split} confidence indices do not match seed predictions.")
    features = pd.concat(
        [
            sensitivity.reindex(expected),
            confidence.reindex(expected),
        ],
        axis=1,
    )
    if features.isna().any().any():
        raise ValueError(f"{split} contains missing feature values.")
    features.index = pd.Index(
        [f"{split}:{index}" for index in features.index],
        name="example_index",
    )
    prefixed_target = target.copy()
    prefixed_target.index = features.index
    return features, prefixed_target


def _read_runtime(dataset, split, evaluation_root, test_sensitivity_root):
    confidence_metadata = (
        evaluation_root / dataset / split / "seed_42" / "metadata.json"
    )
    sensitivity_metadata = test_sensitivity_root / dataset / "seed_42" / "metadata.json"
    if not confidence_metadata.exists() or not sensitivity_metadata.exists():
        raise FileNotFoundError(
            "Runtime metadata is missing for confidence or sensitivity extraction."
        )
    confidence = json.loads(confidence_metadata.read_text(encoding="utf-8"))
    sensitivity = json.loads(sensitivity_metadata.read_text(encoding="utf-8"))
    confidence_time = confidence["forward_seconds_per_example"]
    sensitivity_time = sensitivity["elapsed_seconds"] / sensitivity["max_samples"]
    return {
        "dataset": dataset,
        "split": split,
        "confidence_forward_ms_per_example": confidence_time * 1000,
        "sensitivity_extraction_ms_per_example": sensitivity_time * 1000,
        "sensitivity_to_confidence_time_ratio": (
            sensitivity_time / confidence_time if confidence_time > 0 else float("inf")
        ),
    }


def run(
    datasets,
    calibration_sensitivity_root=CALIBRATION_SENSITIVITY_ROOT,
    test_sensitivity_root=TEST_SENSITIVITY_ROOT,
    evaluation_root=EVALUATION_ROOT,
    output_root=OUTPUT_ROOT,
    n_bootstrap=2000,
):
    metric_frames = []
    prediction_frames = []
    difference_frames = []
    seed_count_frames = []
    runtime_rows = []
    summary_rows = []

    for dataset in datasets:
        calibration_split = CALIBRATION_SPLITS[dataset]
        test_split = TEST_SPLITS[dataset]
        calibration_dir = (
            calibration_sensitivity_root
            / dataset
            / "seed_42"
            / "per_direction_metrics.csv"
        )
        test_dir = (
            test_sensitivity_root / dataset / "seed_42" / "per_direction_metrics.csv"
        )
        calibration_sensitivity = _read_sensitivity(calibration_dir)
        test_sensitivity = _read_sensitivity(test_dir)
        calibration_confidence = _read_confidence(
            dataset,
            calibration_split,
            evaluation_root,
        )
        test_confidence = _read_confidence(
            dataset,
            test_split,
            evaluation_root,
        )
        calibration_predictions = _read_predictions(
            dataset,
            calibration_split,
            evaluation_root,
        )
        test_predictions = _read_predictions(
            dataset,
            test_split,
            evaluation_root,
        )
        calibration_target = build_disagreement_targets(calibration_predictions)
        test_target = build_disagreement_targets(test_predictions)

        calibration_features, calibration_target = _merge_features(
            calibration_sensitivity,
            calibration_confidence,
            calibration_target,
            calibration_split,
        )
        test_features, test_target = _merge_features(
            test_sensitivity,
            test_confidence,
            test_target,
            test_split,
        )

        sensitivity_columns = list(calibration_sensitivity.columns)
        feature_sets = {
            "sensitivity_only": sensitivity_columns,
            "confidence_only": list(CONFIDENCE_COLUMNS),
            "confidence_plus_sensitivity": (
                sensitivity_columns + list(CONFIDENCE_COLUMNS)
            ),
        }
        metrics, predictions, differences = fit_frozen_screens(
            calibration_features,
            calibration_target,
            test_features,
            test_target,
            feature_sets,
            n_bootstrap=n_bootstrap,
        )
        metrics.insert(0, "dataset", dataset)
        predictions.insert(0, "dataset", dataset)
        differences.insert(0, "dataset", dataset)
        metric_frames.append(metrics)
        prediction_frames.append(predictions)
        difference_frames.append(differences)

        seed_count = summarize_seed_count_stability(test_predictions)
        seed_count.insert(0, "dataset", dataset)
        seed_count.insert(1, "split", test_split)
        seed_count_frames.append(seed_count)
        runtime_rows.append(
            _read_runtime(
                dataset,
                test_split,
                evaluation_root,
                test_sensitivity_root,
            )
        )
        summary_rows.append(
            {
                "dataset": dataset,
                "calibration_split": calibration_split,
                "test_split": test_split,
                "n_calibration": len(calibration_target),
                "n_test": len(test_target),
                "calibration_unstable_rate": float(calibration_target.mean()),
                "test_unstable_rate": float(test_target.mean()),
                "n_seeds": len(SEEDS),
                "primary_sensitivity_model": "seed_42",
            }
        )

    output_root.mkdir(parents=True, exist_ok=True)
    pd.concat(metric_frames, ignore_index=True).to_csv(
        output_root / "heldout_screen_metrics.csv",
        index=False,
    )
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        output_root / "heldout_screen_predictions.csv",
        index=False,
    )
    pd.concat(difference_frames, ignore_index=True).to_csv(
        output_root / "paired_metric_differences.csv",
        index=False,
    )
    pd.concat(seed_count_frames, ignore_index=True).to_csv(
        output_root / "seed_count_stability.csv",
        index=False,
    )
    pd.DataFrame(runtime_rows).to_csv(
        output_root / "feature_runtime.csv",
        index=False,
    )
    with (output_root / "run_summary.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "calibration_splits": CALIBRATION_SPLITS,
                "heldout_splits": TEST_SPLITS,
                "seeds": list(SEEDS),
                "n_bootstrap": n_bootstrap,
                "predictor": (
                    "Class-balanced logistic regression, C=0.1; imputation and "
                    "standardization fit only on calibration examples."
                ),
                "metrics": summary_rows,
            },
            file,
            indent=2,
        )

    return pd.concat(metric_frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate frozen single-model screening predictors."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=tuple(CALIBRATION_SPLITS),
        default=list(CALIBRATION_SPLITS),
    )
    parser.add_argument(
        "--calibration-sensitivity-root",
        type=Path,
        default=CALIBRATION_SENSITIVITY_ROOT,
    )
    parser.add_argument(
        "--test-sensitivity-root",
        type=Path,
        default=TEST_SENSITIVITY_ROOT,
    )
    parser.add_argument("--evaluation-root", type=Path, default=EVALUATION_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    args = parser.parse_args()

    metrics = run(
        datasets=args.datasets,
        calibration_sensitivity_root=args.calibration_sensitivity_root,
        test_sensitivity_root=args.test_sensitivity_root,
        evaluation_root=args.evaluation_root,
        output_root=args.output_root,
        n_bootstrap=args.n_bootstrap,
    )
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
