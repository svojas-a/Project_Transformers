"""Exploratory prediction utilities for sensitivity and seed instability."""

import numpy as np
import pandas as pd
from representations.fractal_analysis import (
    calculate_local_intrinsic_dimension,
)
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
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FINE_TUNED_VARIANTS = ("seed_42", "seed_43", "seed_44")


def build_sensitivity_features(per_direction_metrics):
    """Aggregate direction gains across directions and fine-tuning seeds."""
    required = {
        "model_variant",
        "example_index",
        "direction_type",
        "direction_index",
        "layer_index",
        "directional_gain",
    }
    missing = required - set(per_direction_metrics.columns)
    if missing:
        raise ValueError(f"Missing sensitivity columns: {sorted(missing)}")

    frame = per_direction_metrics[
        per_direction_metrics["model_variant"].isin(FINE_TUNED_VARIANTS)
    ].copy()
    if set(frame["model_variant"].unique()) != set(FINE_TUNED_VARIANTS):
        raise ValueError("Sensitivity data must contain all three fine-tuned seeds.")
    if not np.isfinite(frame["directional_gain"].to_numpy(dtype=float)).all():
        raise ValueError("Directional gains contain NaN or infinite values.")

    direction_key = [
        "model_variant",
        "example_index",
        "direction_type",
        "layer_index",
        "direction_index",
    ]
    if frame.duplicated(direction_key).any():
        raise ValueError("Sensitivity data contains duplicate direction rows.")

    per_seed = frame.groupby(
        [
            "model_variant",
            "example_index",
            "layer_index",
            "direction_type",
        ],
        as_index=False,
    ).agg(
        gain_mean=("directional_gain", "mean"),
        gain_direction_std=(
            "directional_gain",
            lambda values: values.std(ddof=0),
        ),
    )

    per_example = per_seed.groupby(
        ["example_index", "layer_index", "direction_type"],
        as_index=False,
    ).agg(
        sensitivity_mean=("gain_mean", "mean"),
        sensitivity_seed_std=(
            "gain_mean",
            lambda values: values.std(ddof=0),
        ),
        direction_spread_mean=("gain_direction_std", "mean"),
    )

    wide = per_example.pivot(
        index="example_index",
        columns=["layer_index", "direction_type"],
        values=[
            "sensitivity_mean",
            "sensitivity_seed_std",
            "direction_spread_mean",
        ],
    )
    wide.columns = [
        f"{metric}_layer_{int(layer)}_{direction}"
        for metric, layer, direction in wide.columns
    ]
    wide = wide.sort_index(axis=1)
    if wide.isna().any().any():
        raise ValueError("Sensitivity features are incomplete for some examples.")

    return wide


def build_single_model_sensitivity_features(
    per_direction_metrics,
    model_variant="seed_42",
):
    """Aggregate directional gains for one model without seed-derived features."""
    required = {
        "model_variant",
        "example_index",
        "direction_type",
        "direction_index",
        "layer_index",
        "directional_gain",
    }
    missing = required - set(per_direction_metrics.columns)
    if missing:
        raise ValueError(f"Missing sensitivity columns: {sorted(missing)}")
    if not model_variant:
        raise ValueError("model_variant must be non-empty.")

    frame = per_direction_metrics[
        per_direction_metrics["model_variant"] == model_variant
    ].copy()
    if frame.empty:
        raise ValueError(f"No sensitivity rows for {model_variant}.")
    if not np.isfinite(frame["directional_gain"].to_numpy(dtype=float)).all():
        raise ValueError("Directional gains contain NaN or infinite values.")

    direction_key = [
        "model_variant",
        "example_index",
        "direction_type",
        "layer_index",
        "direction_index",
    ]
    if frame.duplicated(direction_key).any():
        raise ValueError("Sensitivity data contains duplicate direction rows.")

    per_example = frame.groupby(
        ["example_index", "layer_index", "direction_type"],
        as_index=False,
    ).agg(sensitivity_mean=("directional_gain", "mean"))
    wide = per_example.pivot(
        index="example_index",
        columns=["layer_index", "direction_type"],
        values="sensitivity_mean",
    )
    wide.columns = [
        f"sensitivity_mean_layer_{int(layer)}_{direction}"
        for layer, direction in wide.columns
    ]
    wide = wide.sort_index(axis=1)
    if wide.isna().any().any():
        raise ValueError("Single-model sensitivity features are incomplete.")

    return wide


def build_local_dimension_features(local_dimensions):
    """Summarize per-example local dimension estimates across fine-tuned seeds."""
    required = {
        "model_variant",
        "example_index",
        "layer_index",
        "local_intrinsic_dimension",
    }
    missing = required - set(local_dimensions.columns)
    if missing:
        raise ValueError(f"Missing local-dimension columns: {sorted(missing)}")

    frame = local_dimensions[
        local_dimensions["model_variant"].isin(FINE_TUNED_VARIANTS)
    ].copy()
    per_example = frame.groupby(["example_index", "layer_index"], as_index=False).agg(
        local_dimension_mean=("local_intrinsic_dimension", "mean"),
        local_dimension_seed_std=(
            "local_intrinsic_dimension",
            lambda values: values.std(ddof=0),
        ),
    )
    wide = per_example.pivot(
        index="example_index",
        columns="layer_index",
        values=["local_dimension_mean", "local_dimension_seed_std"],
    )
    wide.columns = [f"{metric}_layer_{int(layer)}" for metric, layer in wide.columns]
    wide = wide.dropna(axis=1, how="all").sort_index(axis=1)
    values = wide.to_numpy(dtype=float)
    if wide.empty or not np.isfinite(values).any():
        raise ValueError("No finite local-dimension features are available.")

    return wide


def build_fold_local_dimension_features(
    representation_clouds,
    train_example_indices,
    test_example_indices,
    k=10,
):
    """Build local-dimension features using training examples as references."""
    train_indices = pd.Index(train_example_indices, name="example_index")
    test_indices = pd.Index(test_example_indices, name="example_index")
    if train_indices.has_duplicates or test_indices.has_duplicates:
        raise ValueError("Fold example indices must be unique.")

    train_columns = {}
    test_columns = {}
    for model_variant in FINE_TUNED_VARIANTS:
        if model_variant not in representation_clouds:
            raise ValueError(f"Missing representation cloud for {model_variant}.")
        layer_clouds = representation_clouds[model_variant]
        for layer_index, cloud in layer_clouds.items():
            if not isinstance(cloud, pd.DataFrame):
                raise TypeError("Representation clouds must be DataFrames.")
            if not set(train_indices).issubset(cloud.index):
                raise ValueError("Training indices are missing from a cloud.")
            if not set(test_indices).issubset(cloud.index):
                raise ValueError("Test indices are missing from a cloud.")

            reference = cloud.loc[train_indices].to_numpy(dtype=float)
            train_dimensions = calculate_local_intrinsic_dimension(
                reference,
                k=k,
                reference_points=reference,
                exclude_self=True,
            )
            test_dimensions = calculate_local_intrinsic_dimension(
                cloud.loc[test_indices].to_numpy(dtype=float),
                k=k,
                reference_points=reference,
                exclude_self=False,
            )
            train_columns.setdefault(layer_index, []).append(train_dimensions)
            test_columns.setdefault(layer_index, []).append(test_dimensions)

    train_features = {}
    test_features = {}
    for layer_index in sorted(train_columns):
        train_values = np.stack(train_columns[layer_index], axis=0)
        test_values = np.stack(test_columns[layer_index], axis=0)
        if not np.isfinite(train_values).any():
            continue

        for name, values, index, destination in (
            ("mean", train_values, train_indices, train_features),
            ("std", train_values, train_indices, train_features),
            ("mean", test_values, test_indices, test_features),
            ("std", test_values, test_indices, test_features),
        ):
            finite = np.isfinite(values)
            counts = finite.sum(axis=0)
            totals = np.where(finite, values, 0).sum(axis=0)
            means = np.divide(
                totals,
                counts,
                out=np.full(values.shape[1], np.nan),
                where=counts > 0,
            )
            if name == "mean":
                summary = means
            else:
                squared = np.where(finite, (values - means) ** 2, 0).sum(axis=0)
                summary = np.sqrt(
                    np.divide(
                        squared,
                        counts,
                        out=np.full(values.shape[1], np.nan),
                        where=counts > 0,
                    )
                )
            destination[f"local_dimension_{name}_layer_{layer_index}"] = pd.Series(
                summary, index=index
            )

    return (
        pd.DataFrame(train_features, index=train_indices),
        pd.DataFrame(test_features, index=test_indices),
    )


def _calculate_metrics(target, probability, method, n_examples):
    predicted = probability >= 0.5
    return {
        "method": method,
        "n_examples": int(n_examples),
        "positive_rate": float(np.mean(target)),
        "accuracy": float(accuracy_score(target, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(target, predicted)),
        "precision": float(precision_score(target, predicted, zero_division=0)),
        "recall": float(recall_score(target, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(target, probability)),
        "average_precision": float(average_precision_score(target, probability)),
    }


def cross_validate_fragility_predictors(
    features,
    targets,
    feature_sets,
    n_splits=5,
    random_state=42,
    fold_feature_provider=None,
    additional_feature_method=None,
):
    """Create stratified out-of-fold predictions for each feature ablation."""
    if "output_disagreement" not in targets.columns:
        raise ValueError("Targets must contain output_disagreement.")
    target_series = targets.set_index("example_index")["output_disagreement"]
    if target_series.index.has_duplicates:
        raise ValueError("Targets contain duplicate example indices.")
    if set(features.index) != set(target_series.index):
        raise ValueError("Feature and target example indices do not match.")

    target_series = target_series.loc[features.index].astype(int)
    target = target_series.to_numpy()
    class_counts = np.bincount(target, minlength=2)
    if np.min(class_counts) < n_splits:
        raise ValueError("Each class must contain at least n_splits examples.")
    if additional_feature_method is not None:
        if additional_feature_method not in feature_sets:
            raise ValueError("Additional-feature method is not in feature_sets.")
        if fold_feature_provider is None:
            raise ValueError("An additional-feature provider is required.")

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    fold_indices = list(splitter.split(features, target))
    output_rows = []
    metric_rows = []
    majority_probabilities = np.full(len(target), np.nan, dtype=np.float64)

    for train_indices, test_indices in fold_indices:
        majority_probabilities[test_indices] = float(
            np.mean(target[train_indices]) >= 0.5
        )

    for method, columns in feature_sets.items():
        missing = set(columns) - set(features.columns)
        if missing:
            raise ValueError(f"{method} is missing features: {sorted(missing)}")

        probabilities = np.full(len(features), np.nan, dtype=np.float64)

        for train_indices, test_indices in fold_indices:
            train_ids = features.index[train_indices]
            test_ids = features.index[test_indices]
            train_matrix = features.iloc[train_indices][columns].copy()
            test_matrix = features.iloc[test_indices][columns].copy()

            if method == additional_feature_method:
                extra_train, extra_test = fold_feature_provider(
                    train_ids,
                    test_ids,
                )
                if not extra_train.index.equals(train_ids):
                    extra_train = extra_train.reindex(train_ids)
                if not extra_test.index.equals(test_ids):
                    extra_test = extra_test.reindex(test_ids)
                if not np.isfinite(extra_train.to_numpy(dtype=float)).any():
                    raise ValueError(
                        "Additional training features contain no finite values."
                    )
                train_matrix = pd.concat(
                    [train_matrix, extra_train],
                    axis=1,
                )
                test_matrix = pd.concat(
                    [test_matrix, extra_test],
                    axis=1,
                )

            train_matrix = train_matrix.replace(
                [np.inf, -np.inf],
                np.nan,
            )
            test_matrix = test_matrix.replace(
                [np.inf, -np.inf],
                np.nan,
            )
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
            model.fit(train_matrix, target[train_indices])
            probabilities[test_indices] = model.predict_proba(test_matrix)[:, 1]

        if not np.isfinite(probabilities).all():
            raise RuntimeError(f"{method} did not predict every example.")
        metric_rows.append(
            _calculate_metrics(target, probabilities, method, len(target))
        )
        output_rows.extend(
            {
                "example_index": int(example_index),
                "method": method,
                "output_disagreement": int(actual),
                "predicted_probability": float(probability),
                "predicted_unstable": bool(probability >= 0.5),
            }
            for example_index, actual, probability in zip(
                features.index, target, probabilities
            )
        )

    metric_rows.append(
        _calculate_metrics(
            target,
            majority_probabilities,
            "majority_baseline",
            len(target),
        )
    )
    output_rows.extend(
        {
            "example_index": int(example_index),
            "method": "majority_baseline",
            "output_disagreement": int(actual),
            "predicted_probability": float(probability),
            "predicted_unstable": bool(probability >= 0.5),
        }
        for example_index, actual, probability in zip(
            features.index, target, majority_probabilities
        )
    )

    return pd.DataFrame(metric_rows), pd.DataFrame(output_rows)


def bootstrap_prediction_metric_differences(
    predictions,
    baseline_method,
    comparison_method,
    n_bootstrap=2000,
    random_state=42,
):
    """Paired example bootstrap for the added-feature model's metric change."""
    required = {
        "example_index",
        "method",
        "output_disagreement",
        "predicted_probability",
    }
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100.")

    selected = predictions[
        predictions["method"].isin([baseline_method, comparison_method])
    ]
    if selected.duplicated(["example_index", "method"]).any():
        raise ValueError("Predictions contain duplicate example/method rows.")
    probability_table = selected.pivot(
        index="example_index",
        columns="method",
        values="predicted_probability",
    )
    target_table = selected.groupby("example_index")["output_disagreement"].nunique()
    if (
        set(probability_table.columns) != {baseline_method, comparison_method}
        or not target_table.eq(1).all()
    ):
        raise ValueError("Methods must have aligned predictions and targets.")

    targets = (
        selected.drop_duplicates("example_index")
        .set_index("example_index")
        .loc[probability_table.index, "output_disagreement"]
        .to_numpy(dtype=int)
    )
    probabilities = probability_table[[baseline_method, comparison_method]].to_numpy(
        dtype=float
    )
    if not np.isfinite(probabilities).all():
        raise ValueError("Predicted probabilities must be finite.")

    point_estimates = {
        "roc_auc": (
            roc_auc_score(targets, probabilities[:, 1])
            - roc_auc_score(targets, probabilities[:, 0])
        ),
        "average_precision": (
            average_precision_score(targets, probabilities[:, 1])
            - average_precision_score(targets, probabilities[:, 0])
        ),
    }
    rng = np.random.default_rng(random_state)
    bootstrap_values = {metric: [] for metric in point_estimates}

    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(targets), size=len(targets))
        sample_target = targets[indices]
        if np.unique(sample_target).size < 2:
            continue
        sample_probabilities = probabilities[indices]
        bootstrap_values["roc_auc"].append(
            roc_auc_score(sample_target, sample_probabilities[:, 1])
            - roc_auc_score(sample_target, sample_probabilities[:, 0])
        )
        bootstrap_values["average_precision"].append(
            average_precision_score(sample_target, sample_probabilities[:, 1])
            - average_precision_score(sample_target, sample_probabilities[:, 0])
        )

    return pd.DataFrame(
        [
            {
                "metric": metric,
                "baseline_method": baseline_method,
                "comparison_method": comparison_method,
                "difference": float(estimate),
                "ci_lower": float(np.percentile(bootstrap_values[metric], 2.5)),
                "ci_upper": float(np.percentile(bootstrap_values[metric], 97.5)),
                "n_bootstrap": len(bootstrap_values[metric]),
            }
            for metric, estimate in point_estimates.items()
        ]
    )
