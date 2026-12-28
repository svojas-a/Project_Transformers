"""M11: projected fractal analysis and exploratory fragility prediction."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from representations.fractal_analysis import (
    calculate_local_intrinsic_dimension,
    calculate_projected_box_counting_dimension,
    mean_pool_token_representations,
)
from statistics.chaos_prediction import (
    FINE_TUNED_VARIANTS,
    bootstrap_prediction_metric_differences,
    build_fold_local_dimension_features,
    build_sensitivity_features,
    cross_validate_fragility_predictors,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
REPRESENTATION_DIR = (
    ROOT_DIR / "results" / "processed" / "m8_representations" / "sample_500"
)
JACOBIAN_DIR = (
    ROOT_DIR
    / "results"
    / "processed"
    / "m8_jacobian_sensitivity"
    / "sample_500_dirs_20"
)
PREDICTION_DIR = (
    ROOT_DIR / "results" / "processed" / "m9_evaluation" / "sample_500"
)
OUTPUT_DIR = (
    ROOT_DIR / "results" / "processed" / "m11_fractal_chaos_prediction"
)
FIGURE_DIR = ROOT_DIR / "results" / "figures" / "fractal_chaos_prediction"

REPRESENTATION_SPLITS = {
    "sst2": ("validation",),
    "mnli": ("validation_matched", "validation_mismatched"),
    "conll2003": ("validation",),
}
PREDICTION_SPLITS = {
    "sst2": "validation",
    "mnli": "validation_matched",
    "conll2003": "validation",
}
MODEL_VARIANTS = ("pretrained", *FINE_TUNED_VARIANTS)
LAYER_NAMES = (
    "embedding",
    "layer_1",
    "layer_2",
    "layer_3",
    "layer_4",
    "layer_5",
    "layer_6",
)
LOCAL_DIMENSION_K = 10
CV_FOLDS = 5


def _load_representations(path):
    with np.load(path, allow_pickle=False) as archive:
        hidden_states = archive["hidden_states"]
        example_indices = archive["example_indices"].astype(np.int64)
        if "offsets" in archive.files:
            hidden_states = mean_pool_token_representations(
                hidden_states,
                archive["offsets"],
            )

    if hidden_states.ndim != 3:
        raise ValueError(f"Unexpected hidden-state shape in {path}.")
    if len(hidden_states) != len(example_indices):
        raise ValueError(f"Example indices do not align with {path}.")

    return example_indices, hidden_states


def _load_prediction_targets(dataset, split):
    predictions_by_seed = {}
    for seed in FINE_TUNED_VARIANTS:
        path = PREDICTION_DIR / dataset / seed / split / "predictions.json"
        if not path.exists():
            raise FileNotFoundError(path)
        result = json.loads(path.read_text(encoding="utf-8"))
        indices = result["example_indices"]
        predictions = result["predictions"]
        if len(indices) != len(predictions):
            raise ValueError(f"Prediction and index counts differ in {path}.")
        if len(set(indices)) != len(indices):
            raise ValueError(f"Duplicate example indices in {path}.")
        predictions_by_seed[seed] = dict(zip(indices, predictions))

    index_sets = [set(values) for values in predictions_by_seed.values()]
    if any(indices != index_sets[0] for indices in index_sets[1:]):
        raise ValueError("Fine-tuned prediction files have misaligned examples.")

    example_indices = sorted(index_sets[0])
    reference = predictions_by_seed[FINE_TUNED_VARIANTS[0]]
    targets = [
        int(any(predictions_by_seed[seed][index] != reference[index]
                for seed in FINE_TUNED_VARIANTS[1:]))
        for index in example_indices
    ]
    return pd.DataFrame({
        "example_index": example_indices,
        "output_disagreement": targets,
    })


def _collect_representation_metrics():
    box_rows = []
    scale_rows = []
    local_rows = []
    expected_examples = {}
    prediction_clouds = {}

    for dataset, splits in REPRESENTATION_SPLITS.items():
        for split in splits:
            for model_variant in MODEL_VARIANTS:
                path = (
                    REPRESENTATION_DIR
                    / dataset
                    / model_variant
                    / split
                    / "representations.npz"
                )
                if not path.exists():
                    raise FileNotFoundError(path)
                example_indices, hidden_states = _load_representations(path)
                expected_examples[(dataset, split, model_variant)] = set(
                    example_indices.tolist()
                )
                if (
                    split == PREDICTION_SPLITS.get(dataset)
                    and model_variant in FINE_TUNED_VARIANTS
                ):
                    prediction_clouds[
                        (dataset, split, model_variant)
                    ] = (example_indices, hidden_states)

                for layer_index, layer_name in enumerate(LAYER_NAMES):
                    points = hidden_states[:, layer_index, :]
                    estimate = calculate_projected_box_counting_dimension(
                        points
                    )
                    box_rows.append({
                        "dataset": dataset,
                        "split": split,
                        "model_variant": model_variant,
                        "layer_index": layer_index,
                        "layer_name": layer_name,
                        "box_counting_dimension": estimate[
                            "box_counting_dimension"
                        ],
                        "r_squared": estimate["r_squared"],
                        "num_scales": estimate["num_scales"],
                        "num_points": estimate["num_points"],
                        "pca_2d_variance_ratio": estimate[
                            "pca_2d_variance_ratio"
                        ],
                        "fit_status": estimate["fit_status"],
                    })
                    scale_rows.extend({
                        "dataset": dataset,
                        "split": split,
                        "model_variant": model_variant,
                        "layer_index": layer_index,
                        "grid_size": scale["grid_size"],
                        "occupied_boxes": scale["occupied_boxes"],
                        "used_for_fit": scale["used_for_fit"],
                    } for scale in estimate["scale_counts"])

                    local_dimensions = calculate_local_intrinsic_dimension(
                        points,
                        k=LOCAL_DIMENSION_K,
                    )
                    local_rows.extend({
                        "dataset": dataset,
                        "split": split,
                        "model_variant": model_variant,
                        "example_index": int(example_index),
                        "layer_index": layer_index,
                        "local_intrinsic_dimension": float(dimension),
                    } for example_index, dimension in zip(
                        example_indices,
                        local_dimensions,
                    ))

    return (
        pd.DataFrame(box_rows),
        pd.DataFrame(scale_rows),
        pd.DataFrame(local_rows),
        expected_examples,
        prediction_clouds,
    )


def _collect_prediction_results(
    local_rows,
    expected_examples,
    prediction_clouds,
):
    metric_frames = []
    prediction_frames = []
    difference_frames = []
    task_summaries = []

    for dataset, split in PREDICTION_SPLITS.items():
        targets = _load_prediction_targets(dataset, split)
        target_indices = set(targets["example_index"].tolist())
        local_subset = local_rows[
            (local_rows["dataset"] == dataset)
            & (local_rows["split"] == split)
        ]
        variant_indices = [
            expected_examples[(dataset, split, variant)]
            for variant in FINE_TUNED_VARIANTS
        ]
        if any(indices != target_indices for indices in variant_indices):
            raise ValueError(
                f"Representation and prediction indices differ for {dataset}/{split}."
            )

        sensitivity_frames = []
        for model_variant in FINE_TUNED_VARIANTS:
            path = (
                JACOBIAN_DIR
                / dataset
                / model_variant
                / "per_direction_metrics.csv"
            )
            if not path.exists():
                raise FileNotFoundError(path)
            frame = pd.read_csv(path)
            frame = frame[frame["split"] == split]
            sensitivity_frames.append(frame)

        sensitivity = pd.concat(sensitivity_frames, ignore_index=True)
        sensitivity_features = build_sensitivity_features(sensitivity)
        if set(sensitivity_features.index) != target_indices:
            raise ValueError(
                f"Sensitivity and prediction indices differ for {dataset}/{split}."
            )
        if set(local_subset["example_index"].unique()) != target_indices:
            raise ValueError(
                f"Local-dimension rows do not cover {dataset}/{split}."
            )

        model_clouds = {}
        for model_variant in FINE_TUNED_VARIANTS:
            example_indices, hidden_states = prediction_clouds[
                (dataset, split, model_variant)
            ]
            model_clouds[model_variant] = {
                layer_index: pd.DataFrame(
                    hidden_states[:, layer_index, :],
                    index=pd.Index(example_indices, name="example_index"),
                )
                for layer_index in range(hidden_states.shape[1])
            }

        def dimension_feature_provider(train_indices, test_indices):
            return build_fold_local_dimension_features(
                model_clouds,
                train_indices,
                test_indices,
                k=LOCAL_DIMENSION_K,
            )

        sensitivity_columns = list(sensitivity_features.columns)
        local_columns = 2 * (len(LAYER_NAMES) - 1)
        metrics, predictions = cross_validate_fragility_predictors(
            sensitivity_features,
            targets,
            {
                "sensitivity_only": sensitivity_columns,
                "sensitivity_plus_local_dimension": sensitivity_columns,
            },
            n_splits=CV_FOLDS,
            fold_feature_provider=dimension_feature_provider,
            additional_feature_method="sensitivity_plus_local_dimension",
        )

        metrics.insert(0, "split", split)
        metrics.insert(0, "dataset", dataset)
        predictions.insert(0, "split", split)
        predictions.insert(0, "dataset", dataset)
        differences = bootstrap_prediction_metric_differences(
            predictions,
            baseline_method="sensitivity_only",
            comparison_method="sensitivity_plus_local_dimension",
        )
        differences.insert(0, "split", split)
        differences.insert(0, "dataset", dataset)
        metric_frames.append(metrics)
        prediction_frames.append(predictions)
        difference_frames.append(differences)
        task_summaries.append({
            "dataset": dataset,
            "split": split,
            "num_examples": len(targets),
            "num_unstable": int(targets["output_disagreement"].sum()),
            "unstable_rate": float(targets["output_disagreement"].mean()),
            "sensitivity_feature_count": len(sensitivity_columns),
            "local_dimension_feature_count": local_columns,
        })

    return (
        pd.concat(metric_frames, ignore_index=True),
        pd.concat(prediction_frames, ignore_index=True),
        pd.concat(difference_frames, ignore_index=True),
        task_summaries,
    )


def _calculate_fractal_sensitivity_associations(box_metrics):
    rows = []
    for dataset, split in PREDICTION_SPLITS.items():
        dataset_box = box_metrics[
            (box_metrics["dataset"] == dataset)
            & (box_metrics["split"] == split)
        ]
        sensitivity_frames = []
        for model_variant in MODEL_VARIANTS:
            path = (
                JACOBIAN_DIR
                / dataset
                / model_variant
                / "directional_summary.csv"
            )
            if not path.exists():
                raise FileNotFoundError(path)
            frame = pd.read_csv(path)
            frame["layer_index"] = frame["layer_index"] + 1
            sensitivity_frames.append(frame)

        sensitivity = pd.concat(sensitivity_frames, ignore_index=True)
        joined = sensitivity.merge(
            dataset_box,
            on=["model_variant", "layer_index"],
            how="inner",
            validate="many_to_one",
        )
        for direction_type, group in joined.groupby("direction_type"):
            valid = group[
                ["box_counting_dimension", "mean_directional_gain"]
            ].dropna()
            rho = np.nan
            if (
                len(valid) >= 3
                and valid["box_counting_dimension"].nunique() > 1
                and valid["mean_directional_gain"].nunique() > 1
            ):
                rho = float(spearmanr(
                    valid["box_counting_dimension"],
                    valid["mean_directional_gain"],
                ).statistic)
            rows.append({
                "dataset": dataset,
                "split": split,
                "direction_type": direction_type,
                "n_model_layer_observations": len(valid),
                "spearman_rho": rho,
            })

    return pd.DataFrame(rows)


def _plot_box_counting(box_metrics):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    axes = axes.ravel()
    panels = [
        ("sst2", "validation", "SST-2"),
        ("mnli", "validation_matched", "MNLI matched"),
        ("mnli", "validation_mismatched", "MNLI mismatched"),
        ("conll2003", "validation", "CoNLL-2003"),
    ]
    layer_positions = np.arange(len(LAYER_NAMES))

    for axis, (dataset, split, title) in zip(axes, panels):
        data = box_metrics[
            (box_metrics["dataset"] == dataset)
            & (box_metrics["split"] == split)
        ]
        pretrained = data[data["model_variant"] == "pretrained"].set_index(
            "layer_index"
        )
        axis.plot(
            layer_positions,
            pretrained.reindex(layer_positions)[
                "box_counting_dimension"
            ],
            marker="o",
            label="Pretrained",
            color="#4C78A8",
        )

        fine_tuned = data[
            data["model_variant"].isin(FINE_TUNED_VARIANTS)
        ].groupby("layer_index")["box_counting_dimension"]
        mean = fine_tuned.mean().reindex(layer_positions)
        standard_deviation = fine_tuned.std(ddof=0).reindex(layer_positions)
        axis.errorbar(
            layer_positions,
            mean,
            yerr=standard_deviation,
            marker="o",
            capsize=3,
            label="Fine-tuned mean ± seed SD",
            color="#F58518",
        )
        axis.set_title(title)
        axis.set_xticks(layer_positions, LAYER_NAMES, rotation=35, ha="right")
        axis.set_ylim(0, 2)
        axis.grid(alpha=0.25)

    axes[0].set_ylabel("2D PCA-projected box-counting slope")
    axes[2].set_ylabel("2D PCA-projected box-counting slope")
    axes[0].legend()
    figure.suptitle(
        "Projected box-counting estimates by representation stage"
    )
    figure.tight_layout()
    figure.savefig(
        FIGURE_DIR / "fractal_box_counting_dimension.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def _plot_prediction_metrics(metrics):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    method_order = [
        "majority_baseline",
        "sensitivity_only",
        "sensitivity_plus_local_dimension",
    ]
    task_order = [
        ("sst2", "validation", "SST-2"),
        ("mnli", "validation_matched", "MNLI matched"),
        ("conll2003", "validation", "CoNLL-2003"),
    ]
    colors = ["#9D9D9D", "#4C78A8", "#F58518"]
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))

    for axis, metric, title, lower_limit in [
        (axes[0], "roc_auc", "ROC-AUC", 0.4),
        (axes[1], "average_precision", "Average precision", 0.0),
    ]:
        x_positions = np.arange(len(task_order))
        width = 0.24
        for method_index, (method, color) in enumerate(
            zip(method_order, colors)
        ):
            values = []
            for dataset, split, _ in task_order:
                row = metrics[
                    (metrics["dataset"] == dataset)
                    & (metrics["split"] == split)
                    & (metrics["method"] == method)
                ]
                if len(row) != 1:
                    raise ValueError(
                        f"Expected one metric row for {dataset}/{split}/{method}."
                    )
                values.append(float(row.iloc[0][metric]))
            axis.bar(
                x_positions + (method_index - 1) * width,
                values,
                width,
                label=method.replace("_", " "),
                color=color,
            )

        axis.set_title(title)
        axis.set_xticks(
            x_positions,
            [label for _, _, label in task_order],
            rotation=15,
        )
        axis.set_ylim(lower_limit, 1.0)
        axis.grid(axis="y", alpha=0.25)
        axis.set_ylabel(title)

    axes[0].legend()
    figure.suptitle(
        "Held-out prediction of fine-tuned seed disagreement"
    )
    figure.tight_layout()
    figure.savefig(
        FIGURE_DIR / "fragility_prediction_metrics.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    (
        box_metrics,
        scale_metrics,
        local_rows,
        expected_examples,
        prediction_clouds,
    ) = (
        _collect_representation_metrics()
    )
    fractal_sensitivity_associations = (
        _calculate_fractal_sensitivity_associations(box_metrics)
    )
    (
        prediction_metrics,
        oof_predictions,
        feature_increment,
        task_summaries,
    ) = (
        _collect_prediction_results(
            local_rows,
            expected_examples,
            prediction_clouds,
        )
    )

    box_metrics.to_csv(OUTPUT_DIR / "box_counting_dimension.csv", index=False)
    scale_metrics.to_csv(OUTPUT_DIR / "box_counting_scales.csv", index=False)
    local_rows.to_csv(OUTPUT_DIR / "local_intrinsic_dimensions.csv", index=False)
    fractal_sensitivity_associations.to_csv(
        OUTPUT_DIR / "fractal_sensitivity_associations.csv",
        index=False,
    )
    prediction_metrics.to_csv(
        OUTPUT_DIR / "fragility_prediction_metrics.csv",
        index=False,
    )
    oof_predictions.to_csv(
        OUTPUT_DIR / "fragility_oof_predictions.csv",
        index=False,
    )
    feature_increment.to_csv(
        OUTPUT_DIR / "local_dimension_increment.csv",
        index=False,
    )
    _plot_box_counting(box_metrics)
    _plot_prediction_metrics(prediction_metrics)

    estimated = box_metrics[box_metrics["fit_status"] == "estimated"]
    summary = {
        "experiment": "M11 projected fractal and chaos-pattern prediction",
        "representation_input": str(REPRESENTATION_DIR.relative_to(ROOT_DIR)),
        "sensitivity_input": str(JACOBIAN_DIR.relative_to(ROOT_DIR)),
        "prediction_input": str(PREDICTION_DIR.relative_to(ROOT_DIR)),
        "output_directory": str(OUTPUT_DIR.relative_to(ROOT_DIR)),
        "figure_directory": str(FIGURE_DIR.relative_to(ROOT_DIR)),
        "box_counting_method": {
            "projection": "two-component PCA per representation layer",
            "scales": "dyadic grid sizes; retain counts from 4 to 80% of samples",
            "minimum_fit_scales": 3,
            "interpretation": (
                "Finite-sample slope in a 2D projection, not intrinsic "
                "high-dimensional fractal dimension."
            ),
            "estimated_rows": int(len(estimated)),
            "not_estimable_rows": int(len(box_metrics) - len(estimated)),
        },
        "token_classification_pooling": (
            "Mean-pool first-subtoken states within each sentence so each "
            "task contributes one representation per example."
        ),
        "local_dimension_method": (
            f"Levina-Bickel k-neighbor distance-ratio estimate with k={LOCAL_DIMENSION_K}."
        ),
        "prediction_target": (
            "Any example-level prediction disagreement among fine-tuned seeds "
            "42, 43, and 44."
        ),
        "prediction_interpretation": (
            "Seed disagreement is an instability proxy. It is not a direct "
            "measurement of prediction flips under activation perturbations."
        ),
        "prediction_evaluation": {
            "method": "Stratified five-fold out-of-fold evaluation by example",
            "classifier": (
                "Standardized, median-imputed, class-balanced logistic "
                "regression; fixed C=0.1 with no hyperparameter search."
            ),
            "local_dimension_validation": (
                "For each fold, training dimensions use leave-one-out "
                "training neighbors and held-out dimensions use training-only "
                "reference neighbors."
            ),
            "mnli_mismatched_excluded": (
                "No example-aligned Jacobian sensitivity table exists for "
                "validation_mismatched."
            ),
        },
        "tasks": task_summaries,
        "fractal_sensitivity_associations": (
            fractal_sensitivity_associations.to_dict(orient="records")
        ),
        "association_interpretation": (
            "Exploratory Spearman associations pool repeated model/layer "
            "observations and are not independent-replicate inference."
        ),
        "prediction_metrics": prediction_metrics.to_dict(orient="records"),
        "local_dimension_increment": feature_increment.to_dict(orient="records"),
        "increment_uncertainty": (
            "Paired 2,000-resample example bootstrap over out-of-fold "
            "probabilities; intervals do not include model-fit or split "
            "uncertainty."
        ),
    }
    with open(OUTPUT_DIR / "run_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)

    print("M11 fractal and chaos-pattern analysis completed.")
    print("Output:", OUTPUT_DIR)
    print("Figures:", FIGURE_DIR)
    print("\nBox-counting fits by dataset/model:")
    print(
        estimated.groupby(["dataset", "split", "model_variant"])
        .size()
        .to_string()
    )
    print("\nPrediction metrics:")
    print(
        prediction_metrics[
            [
                "dataset",
                "split",
                "method",
                "positive_rate",
                "roc_auc",
                "average_precision",
                "balanced_accuracy",
            ]
        ].to_string(index=False)
    )
    print("\nFractal-sensitivity associations:")
    print(fractal_sensitivity_associations.to_string(index=False))


if __name__ == "__main__":
    main()
