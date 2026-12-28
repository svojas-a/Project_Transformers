"""Frozen calibration/test evaluation for single-model instability screens."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_disagreement_targets(predictions_by_seed):
    """Build non-unanimity labels from aligned per-seed prediction maps."""
    if len(predictions_by_seed) < 2:
        raise ValueError("At least two seed prediction maps are required.")

    seed_names = sorted(predictions_by_seed)
    index_sets = [set(predictions_by_seed[seed]) for seed in seed_names]
    if any(indices != index_sets[0] for indices in index_sets[1:]):
        raise ValueError("Seed prediction maps have misaligned example indices.")
    if not index_sets[0]:
        raise ValueError("Prediction maps are empty.")

    example_indices = sorted(index_sets[0])
    target = []
    for example_index in example_indices:
        predictions = [predictions_by_seed[seed][example_index] for seed in seed_names]
        target.append(int(any(value != predictions[0] for value in predictions[1:])))

    return pd.Series(
        target,
        index=pd.Index(example_indices, name="example_index"),
        name="output_disagreement",
        dtype=int,
    )


def summarize_seed_count_stability(predictions_by_seed):
    """Describe disagreement prevalence and set overlap for every seed count."""
    if len(predictions_by_seed) < 2:
        raise ValueError("At least two seed prediction maps are required.")
    seed_names = sorted(predictions_by_seed)
    target_all = build_disagreement_targets(predictions_by_seed)
    rows = []

    for count in range(2, len(seed_names) + 1):
        rates = []
        jaccards = []
        for selected_seeds in combinations(seed_names, count):
            selected = {seed: predictions_by_seed[seed] for seed in selected_seeds}
            target = build_disagreement_targets(selected)
            positive = set(target.index[target == 1])
            all_positive = set(target_all.index[target_all == 1])
            union = positive | all_positive
            rates.append(float(target.mean()))
            jaccards.append(len(positive & all_positive) / len(union) if union else 1.0)

        rows.append(
            {
                "n_seeds": count,
                "n_seed_subsets": len(rates),
                "mean_unstable_rate": float(np.mean(rates)),
                "min_unstable_rate": float(np.min(rates)),
                "max_unstable_rate": float(np.max(rates)),
                "mean_jaccard_vs_all_seeds": float(np.mean(jaccards)),
            }
        )

    return pd.DataFrame(rows)


def _validate_binary_target(target, name):
    values = np.asarray(target, dtype=int)
    if values.ndim != 1 or not np.isin(values, [0, 1]).all():
        raise ValueError(f"{name} must be a one-dimensional binary target.")
    if np.unique(values).size != 2:
        raise ValueError(f"{name} must contain both classes.")
    return values


def _metric_values(target, probability):
    predicted = probability >= 0.5
    return {
        "accuracy": float(accuracy_score(target, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(target, predicted)),
        "precision": float(precision_score(target, predicted, zero_division=0)),
        "recall": float(recall_score(target, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(target, probability)),
        "average_precision": float(average_precision_score(target, probability)),
    }


def _bootstrap_metric_intervals(
    target,
    probabilities,
    n_bootstrap,
    random_state,
):
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100.")
    rng = np.random.default_rng(random_state)
    samples = {"roc_auc": [], "average_precision": []}
    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(target), size=len(target))
        sample_target = target[indices]
        if np.unique(sample_target).size != 2:
            continue
        sample_probability = probabilities[indices]
        samples["roc_auc"].append(roc_auc_score(sample_target, sample_probability))
        samples["average_precision"].append(
            average_precision_score(sample_target, sample_probability)
        )
    if min(map(len, samples.values())) < 100:
        raise RuntimeError("Too few valid bootstrap replicates.")
    return {
        metric: (
            float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5)),
        )
        for metric, values in samples.items()
    }


def _review_metrics(target, probability, capacity=0.2):
    if not 0 < capacity <= 1:
        raise ValueError("capacity must be in (0, 1].")
    count = max(1, int(np.ceil(len(target) * capacity)))
    selected = np.argsort(-probability, kind="stable")[:count]
    captured = int(target[selected].sum())
    positives = int(target.sum())
    return {
        "review_capacity": float(capacity),
        "reviewed_examples": int(count),
        "reviewed_fraction": float(count / len(target)),
        "captured_unstable": captured,
        "capture_rate": float(captured / positives) if positives else 0.0,
        "precision_at_capacity": float(captured / count),
    }


def fit_frozen_screens(
    calibration_features,
    calibration_target,
    test_features,
    test_target,
    feature_sets,
    n_bootstrap=2000,
    random_state=42,
):
    """Fit each predictor on calibration examples and score untouched test data."""
    if calibration_features.index.has_duplicates:
        raise ValueError("Calibration feature indices must be unique.")
    if test_features.index.has_duplicates:
        raise ValueError("Test feature indices must be unique.")
    if calibration_features.index.intersection(test_features.index).size:
        raise ValueError("Calibration and test example indices must be disjoint.")
    if not calibration_features.index.equals(calibration_target.index):
        raise ValueError("Calibration feature and target indices do not match.")
    if not test_features.index.equals(test_target.index):
        raise ValueError("Test feature and target indices do not match.")

    train_y = _validate_binary_target(
        calibration_target.to_numpy(),
        "calibration_target",
    )
    test_y = _validate_binary_target(
        test_target.to_numpy(),
        "test_target",
    )
    metric_rows = []
    prediction_rows = []
    probability_by_method = {}

    for method, columns in feature_sets.items():
        if not columns:
            raise ValueError(f"{method} has no features.")
        missing = set(columns) - set(calibration_features.columns)
        missing.update(set(columns) - set(test_features.columns))
        if missing:
            raise ValueError(f"{method} is missing features: {sorted(missing)}")

        train = calibration_features.loc[:, columns].replace(
            [np.inf, -np.inf],
            np.nan,
        )
        test = test_features.loc[:, columns].replace(
            [np.inf, -np.inf],
            np.nan,
        )
        if not np.isfinite(train.to_numpy(dtype=float)).any():
            raise ValueError(f"{method} has no finite calibration features.")

        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                C=0.1,
                max_iter=1000,
                random_state=random_state,
            ),
        )
        model.fit(train, train_y)
        probability = model.predict_proba(test)[:, 1]
        if not np.isfinite(probability).all():
            raise RuntimeError(f"{method} produced non-finite probabilities.")
        probability_by_method[method] = probability

        metrics = _metric_values(test_y, probability)
        intervals = _bootstrap_metric_intervals(
            test_y,
            probability,
            n_bootstrap,
            random_state,
        )
        metric_rows.append(
            {
                "method": method,
                "n_calibration": len(train_y),
                "n_test": len(test_y),
                "positive_rate": float(test_y.mean()),
                **metrics,
                "roc_auc_ci_lower": intervals["roc_auc"][0],
                "roc_auc_ci_upper": intervals["roc_auc"][1],
                "average_precision_ci_lower": intervals["average_precision"][0],
                "average_precision_ci_upper": intervals["average_precision"][1],
                **_review_metrics(test_y, probability),
            }
        )
        prediction_rows.extend(
            {
                "example_index": str(example_index),
                "method": method,
                "output_disagreement": int(actual),
                "predicted_probability": float(score),
                "predicted_unstable": bool(score >= 0.5),
            }
            for example_index, actual, score in zip(
                test_features.index,
                test_y,
                probability,
            )
        )

    metric_frame = pd.DataFrame(metric_rows)
    prediction_frame = pd.DataFrame(prediction_rows)
    comparison_rows = []
    methods = list(probability_by_method)
    for baseline_index, baseline in enumerate(methods):
        for comparison in methods[baseline_index + 1 :]:
            rng = np.random.default_rng(random_state)
            bootstrap_values = {"roc_auc": [], "average_precision": []}
            point = {
                "roc_auc": (
                    roc_auc_score(test_y, probability_by_method[comparison])
                    - roc_auc_score(test_y, probability_by_method[baseline])
                ),
                "average_precision": (
                    average_precision_score(
                        test_y,
                        probability_by_method[comparison],
                    )
                    - average_precision_score(
                        test_y,
                        probability_by_method[baseline],
                    )
                ),
            }
            for _ in range(n_bootstrap):
                indices = rng.integers(0, len(test_y), size=len(test_y))
                sample_y = test_y[indices]
                if np.unique(sample_y).size != 2:
                    continue
                for metric, scorer in (
                    ("roc_auc", roc_auc_score),
                    ("average_precision", average_precision_score),
                ):
                    scores = {
                        name: scorer(sample_y, values[indices])
                        for name, values in probability_by_method.items()
                    }
                    bootstrap_values[metric].append(
                        scores[comparison] - scores[baseline]
                    )
            for metric, values in bootstrap_values.items():
                if len(values) < 100:
                    raise RuntimeError(
                        f"Too few valid paired bootstrap replicates for {metric}."
                    )
                comparison_rows.append(
                    {
                        "baseline_method": baseline,
                        "comparison_method": comparison,
                        "metric": metric,
                        "difference": float(point[metric]),
                        "ci_lower": float(np.percentile(values, 2.5)),
                        "ci_upper": float(np.percentile(values, 97.5)),
                        "n_bootstrap": len(values),
                    }
                )

    return (
        metric_frame,
        prediction_frame,
        pd.DataFrame(comparison_rows),
    )
