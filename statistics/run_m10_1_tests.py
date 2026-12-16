
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

INPUT_FILE = Path(
    "results/processed/m10_statistics/m10_1_example_level_gains.csv"
)
OUTPUT_DIR = Path("results/processed/m10_statistics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BOOTSTRAP_ITERATIONS = 5000
PERMUTATION_ITERATIONS = 5000
RANDOM_SEED = 42
BATCH_SIZE = 500

KEYS = [
    "dataset",
    "example_index",
    "layer_index",
    "direction_type"
]

DATASETS = ["sst2", "mnli", "conll2003"]
SEEDS = ["seed_42", "seed_43", "seed_44"]
DIRECTIONS = ["dominant", "low_variance", "random"]


def stable_rng(label):
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:4], "little") + RANDOM_SEED
    return np.random.default_rng(seed)


def bootstrap_ci(differences, rng):
    n = len(differences)
    means = []

    remaining = BOOTSTRAP_ITERATIONS

    while remaining > 0:
        batch = min(BATCH_SIZE, remaining)

        indices = rng.integers(
            0, n,
            size=(batch, n)
        )

        means.extend(
            differences[indices].mean(axis=1)
        )

        remaining -= batch

    return np.percentile(means, [2.5, 97.5])


def sign_flip_test(differences, rng):
    observed = abs(differences.mean())
    n = len(differences)

    extreme = 0
    completed = 0

    while completed < PERMUTATION_ITERATIONS:
        batch = min(
            BATCH_SIZE,
            PERMUTATION_ITERATIONS - completed
        )

        signs = rng.choice(
            [-1.0, 1.0],
            size=(batch, n)
        )

        permuted = np.abs(
            (signs * differences).mean(axis=1)
        )

        extreme += int(
            np.sum(permuted >= observed - 1e-15)
        )

        completed += batch

    return (
        extreme + 1
    ) / (
        PERMUTATION_ITERATIONS + 1
    )


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)

    if not np.isfinite(p_values).all():
        raise ValueError("Non-finite p-values found.")

    n = len(p_values)
    order = np.argsort(p_values)

    adjusted = np.empty(n)
    running_max = 0.0

    for rank, index in enumerate(order):
        candidate = (n - rank) * p_values[index]

        running_max = max(
            running_max,
            candidate
        )

        adjusted[index] = min(
            running_max,
            1.0
        )

    return adjusted


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    data = pd.read_csv(INPUT_FILE)

    required = KEYS + [
        "model_variant",
        "mean_directional_gain",
        "direction_count"
    ]

    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if not np.isfinite(
        data["mean_directional_gain"]
    ).all():
        raise ValueError(
            "Non-finite gain values found."
        )

    if not (
        data["direction_count"] == 20
    ).all():
        raise ValueError(
            "Expected exactly 20 directions per example group."
        )

    results = []
    paired_rows = []

    skipped_comparisons = []

    total_expected = 150

    for dataset in DATASETS:

        dataset_data = data[
            data["dataset"] == dataset
        ]

        baseline = dataset_data[
            dataset_data["model_variant"] == "pretrained"
        ]

        for model in SEEDS:

            fine_tuned = dataset_data[
                dataset_data["model_variant"] == model
            ]

            for layer in sorted(
                dataset_data["layer_index"].unique()
            ):

                for direction in DIRECTIONS:

                    base_group = baseline[
                        (baseline["layer_index"] == layer)
                        & (baseline["direction_type"] == direction)
                    ][KEYS + ["mean_directional_gain"]]

                    ft_group = fine_tuned[
                        (fine_tuned["layer_index"] == layer)
                        & (fine_tuned["direction_type"] == direction)
                    ][KEYS + ["mean_directional_gain"]]

                    paired = ft_group.merge(
                        base_group,
                        on=KEYS,
                        how="inner",
                        suffixes=(
                            "_finetuned",
                            "_pretrained"
                        ),
                        validate="one_to_one"
                    )

                    # Skip unavailable PCA direction comparisons.
                    if len(paired) == 0:

                        skipped_comparisons.append({
                            "dataset": dataset,
                            "model_variant": model,
                            "layer_index": int(layer),
                            "direction_type": direction
                        })

                        print(
                            "Skipping unavailable comparison:",
                            dataset,
                            model,
                            layer,
                            direction
                        )

                        continue

                    if len(paired) != 500:
                        raise ValueError(
                            f"Expected 500 pairs for "
                            f"{dataset}, {model}, "
                            f"layer {layer}, {direction}; "
                            f"got {len(paired)}"
                        )

                    differences = (
                        paired[
                            "mean_directional_gain_finetuned"
                        ].to_numpy()
                        -
                        paired[
                            "mean_directional_gain_pretrained"
                        ].to_numpy()
                    )

                    if not np.isfinite(differences).all():
                        raise ValueError(
                            "Non-finite paired differences found."
                        )

                    label = (
                        f"{dataset}_{model}_{layer}_{direction}"
                    )

                    rng = stable_rng(label)

                    mean_difference = float(
                        differences.mean()
                    )

                    ci_low, ci_high = bootstrap_ci(
                        differences,
                        rng
                    )

                    permutation_p = sign_flip_test(
                        differences,
                        rng
                    )

                    try:
                        wilcoxon_p = float(
                            wilcoxon(
                                differences,
                                alternative="two-sided",
                                zero_method="wilcox",
                                method="auto"
                            ).pvalue
                        )

                    except ValueError:

                        wilcoxon_p = (
                            1.0
                            if np.allclose(differences, 0)
                            else np.nan
                        )

                    sd_difference = float(
                        differences.std(ddof=1)
                    )

                    effect_size = (
                        mean_difference / sd_difference
                        if sd_difference > 0
                        else np.nan
                    )

                    results.append({

                        "dataset": dataset,

                        "model_variant": model,

                        "layer_index": int(layer),

                        "layer_name": f"layer_{int(layer) + 1}",

                        "direction_type": direction,

                        "n_pairs": len(differences),

                        "mean_pretrained_gain": float(
                            paired[
                                "mean_directional_gain_pretrained"
                            ].mean()
                        ),

                        "mean_finetuned_gain": float(
                            paired[
                                "mean_directional_gain_finetuned"
                            ].mean()
                        ),

                        "mean_paired_difference": mean_difference,

                        "ci_95_lower": float(ci_low),

                        "ci_95_upper": float(ci_high),

                        "permutation_p": permutation_p,

                        "wilcoxon_p": wilcoxon_p,

                        "cohens_dz": effect_size
                    })

                    paired["difference_finetuned_minus_pretrained"] = (
                        differences
                    )

                    paired["model_variant"] = model

                    paired_rows.append(paired)

                    print(
                        f"Completed {len(results):3d}/"
                        f"{total_expected}: "
                        f"{dataset}, {model}, "
                        f"layer {layer}, {direction}"
                    )

    results_df = pd.DataFrame(results)

    if len(results_df) != total_expected:
        raise RuntimeError(
            f"Expected {total_expected} comparisons, "
            f"got {len(results_df)}"
        )

    # Holm correction across all 150 comparisons,
    # separately for each statistical test family.
    results_df["permutation_p_holm"] = holm_adjust(
        results_df["permutation_p"]
    )

    results_df["wilcoxon_p_holm"] = holm_adjust(
        results_df["wilcoxon_p"].fillna(1.0)
    )

    results_df[
        "permutation_significant_holm_005"
    ] = (
        results_df["permutation_p_holm"] < 0.05
    )

    results_df[
        "wilcoxon_significant_holm_005"
    ] = (
        results_df["wilcoxon_p_holm"] < 0.05
    )

    results_path = (
        OUTPUT_DIR / "m10_1_paired_test_results.csv"
    )

    paired_path = (
        OUTPUT_DIR / "m10_1_paired_example_differences.csv"
    )

    metadata_path = (
        OUTPUT_DIR / "m10_1_metadata.json"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    pd.concat(
        paired_rows,
        ignore_index=True
    ).to_csv(
        paired_path,
        index=False
    )

    metadata = {

        "analysis": (
            "M10.1 pretrained versus fine-tuned Jacobian gain"
        ),

        "input": str(INPUT_FILE),

        "comparisons": len(results_df),

        "skipped_comparisons": len(skipped_comparisons),

        "expected_comparisons": total_expected,

        "datasets": DATASETS,

        "fine_tuning_seeds": SEEDS,

        "direction_types": DIRECTIONS,

        "bootstrap_iterations": BOOTSTRAP_ITERATIONS,

        "permutation_iterations": PERMUTATION_ITERATIONS,

        "random_seed": RANDOM_SEED,

        "confidence_level": 0.95,

        "multiple_testing_correction": (
            "Holm-Bonferroni across 150 comparisons, "
            "separately for permutation and Wilcoxon tests"
        ),

        "pairing_unit": "example",

        "aggregation": (
            "Mean of 20 directions within each example, "
            "layer and direction type"
        ),

        "difference_definition": (
            "Fine-tuned minus pretrained"
        ),

        "skipped_comparison_details": skipped_comparisons,

        "limitations": [
            "500 validation examples per dataset",
            "Three fine-tuning seeds",
            "CoNLL-2003 training used a 5000-example subset",
            "Sign-flip test assumes exchangeability under the null",
            "Comparisons across layers and direction types are dependent",
            "Results are not full-validation benchmark estimates"
        ],

        "outputs": {
            "paired_test_results": str(results_path),
            "paired_example_differences": str(paired_path),
            "metadata": str(metadata_path)
        }
    }

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=2
        )

    print("\n" + "=" * 55)
    print("M10.1 STATISTICAL ANALYSIS COMPLETE")
    print("=" * 55)

    print("Comparisons:", len(results_df))

    print(
        "Skipped unavailable comparisons:",
        len(skipped_comparisons)
    )

    print(
        "Paired example rows:",
        len(results_df) * 500
    )

    print(
        "Permutation tests significant after Holm:",
        int(
            results_df[
                "permutation_significant_holm_005"
            ].sum()
        )
    )

    print(
        "Wilcoxon tests significant after Holm:",
        int(
            results_df[
                "wilcoxon_significant_holm_005"
            ].sum()
        )
    )

    print("\nOutput files:")

    print(results_path)
    print(paired_path)
    print(metadata_path)


if __name__ == "__main__":
    main()
