
from pathlib import Path
import hashlib
import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_DIR = Path("results/processed/jacobian_analysis_scaleup_256")
OUTPUT_DIR = Path("results/processed/jacobian_statistics_scaleup_256")

DATASETS = ["sst2", "mnli", "conll2003"]

DIRECTION_TYPES = [
    "dominant",
    "low_variance",
    "random",
]

COMPARISONS = [
    ("dominant", "low_variance"),
    ("dominant", "random"),
    ("random", "low_variance"),
]

BOOTSTRAP_ITERATIONS = 10000
PERMUTATION_ITERATIONS = 100000

RANDOM_SEED = 42
CONFIDENCE_LEVEL = 0.95

# Exact sign-flip enumeration is feasible up to this sample size.
EXACT_PERMUTATION_MAX_N = 16

# Numerical tolerance for permutation comparisons.
PERMUTATION_TOLERANCE = 1e-12


# --------------------------------------------------
# REPRODUCIBLE RNG
# --------------------------------------------------

def make_rng(*parts):
    """
    Create a deterministic RNG for a specific comparison.

    This prevents results from depending on the order in which
    datasets or comparisons happen to be processed.
    """

    key = "|".join(str(part) for part in parts)

    digest = hashlib.sha256(
        key.encode("utf-8")
    ).digest()

    seed = int.from_bytes(
        digest[:8],
        byteorder="little",
    )

    return np.random.default_rng(seed)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_dataset_results(dataset_name):

    path = INPUT_DIR / dataset_name / "per_direction_metrics.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Missing results file: {path}"
        )

    df = pd.read_csv(path)

    required_columns = {
        "dataset",
        "example_index",
        "direction_type",
        "layer_index",
        "layer_name",
        "directional_gain",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{dataset_name}: Missing columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError(
            f"{dataset_name}: Results file is empty."
        )

    if not np.isfinite(df["directional_gain"]).all():
        raise ValueError(
            f"{dataset_name}: Non-finite directional gains found."
        )

    unknown_directions = (
        set(df["direction_type"].unique())
        - set(DIRECTION_TYPES)
    )

    if unknown_directions:
        raise ValueError(
            f"{dataset_name}: Unknown direction categories: "
            f"{sorted(unknown_directions)}"
        )

    return df


# --------------------------------------------------
# AGGREGATE DIRECTIONS WITHIN EACH EXAMPLE
# --------------------------------------------------

def aggregate_example_gains(df):

    """
    Each example contributes one mean gain per direction category
    and layer.

    Multiple directions belonging to the same example are averaged
    before statistical comparisons.

    This avoids treating directions from one example as independent
    observations.
    """

    grouped = (
        df.groupby(
            [
                "dataset",
                "example_index",
                "layer_index",
                "layer_name",
                "direction_type",
            ],
            as_index=False,
        )
        .agg(
            mean_directional_gain=("directional_gain", "mean"),
            num_directions=("directional_gain", "count"),
        )
    )

    return grouped


# --------------------------------------------------
# PAIRED BOOTSTRAP
# --------------------------------------------------

def bootstrap_mean_difference(
    differences,
    rng,
    iterations=BOOTSTRAP_ITERATIONS,
):

    differences = np.asarray(
        differences,
        dtype=float,
    )

    if differences.ndim != 1 or len(differences) == 0:
        raise ValueError(
            "Expected a non-empty 1D difference array."
        )

    if not np.isfinite(differences).all():
        raise ValueError(
            "Differences contain non-finite values."
        )

    n = len(differences)

    if n < 2:
        return float("nan"), float("nan")

    bootstrap_means = np.empty(iterations)

    for iteration in range(iterations):

        sampled = rng.choice(
            differences,
            size=n,
            replace=True,
        )

        bootstrap_means[iteration] = sampled.mean()

    alpha = 1.0 - CONFIDENCE_LEVEL

    lower = np.quantile(
        bootstrap_means,
        alpha / 2,
    )

    upper = np.quantile(
        bootstrap_means,
        1 - alpha / 2,
    )

    return float(lower), float(upper)


# --------------------------------------------------
# PAIRED SIGN-FLIP PERMUTATION TEST
# --------------------------------------------------

def paired_permutation_test(
    differences,
    rng,
):

    """
    Two-sided paired sign-flip permutation test.

    Test statistic:
        absolute mean paired difference.

    For n <= EXACT_PERMUTATION_MAX_N:
        Enumerates all 2^n possible sign assignments.

    For larger n:
        Uses Monte Carlo sign assignments with plus-one correction.

    The sign-flip test assumes that paired differences are
    exchangeable under the null (commonly justified by symmetry
    around zero).
    """

    differences = np.asarray(
        differences,
        dtype=float,
    )

    n = len(differences)

    if n == 0:
        return float("nan"), "not_run"

    observed = abs(float(np.mean(differences)))

    if n <= EXACT_PERMUTATION_MAX_N:

        extreme_count = 0
        total = 0

        for signs in itertools.product(
            [-1.0, 1.0],
            repeat=n,
        ):

            permuted = differences * np.asarray(signs)

            statistic = abs(float(np.mean(permuted)))

            if statistic >= observed - PERMUTATION_TOLERANCE:
                extreme_count += 1

            total += 1

        p_value = extreme_count / total

        return float(p_value), "exact_sign_flip"

    # Monte Carlo sign-flip test for larger sample sizes.
    extreme_count = 0
    completed = 0
    batch_size = 10000

    while completed < PERMUTATION_ITERATIONS:

        current_batch = min(
            batch_size,
            PERMUTATION_ITERATIONS - completed,
        )

        signs = rng.choice(
            [-1.0, 1.0],
            size=(current_batch, n),
        )

        permuted_means = np.mean(
            signs * differences[np.newaxis, :],
            axis=1,
        )

        extreme_count += int(
            np.sum(
                np.abs(permuted_means)
                >= observed - PERMUTATION_TOLERANCE
            )
        )

        completed += current_batch

    # Plus-one correction prevents a zero Monte Carlo p-value.
    p_value = (
        extreme_count + 1
    ) / (
        PERMUTATION_ITERATIONS + 1
    )

    return float(p_value), "monte_carlo_sign_flip"


# --------------------------------------------------
# WILCOXON SIGNED-RANK TEST
# --------------------------------------------------

def paired_wilcoxon_test(differences):

    """
    Two-sided Wilcoxon signed-rank test.

    Zero differences are excluded using zero_method='wilcox'.
    """

    differences = np.asarray(
        differences,
        dtype=float,
    )

    if len(differences) == 0:
        return float("nan")

    if np.allclose(differences, 0.0):
        return 1.0

    try:

        result = wilcoxon(
            differences,
            alternative="two-sided",
            zero_method="wilcox",
            method="auto",
        )

        return float(result.pvalue)

    except ValueError:
        return float("nan")


# --------------------------------------------------
# HOLM-BONFERRONI CORRECTION
# --------------------------------------------------

def holm_bonferroni(p_values):

    """
    Holm step-down adjusted p-values.

    NaN values remain NaN and are excluded from the correction
    family.
    """

    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    adjusted = np.full(
        len(p_values),
        np.nan,
        dtype=float,
    )

    valid_indices = np.where(
        np.isfinite(p_values)
    )[0]

    if len(valid_indices) == 0:
        return adjusted

    valid_p = p_values[valid_indices]

    if np.any((valid_p < 0) | (valid_p > 1)):
        raise ValueError(
            "P-values must lie between 0 and 1."
        )

    order = np.argsort(valid_p)

    sorted_p = valid_p[order]

    m = len(sorted_p)

    adjusted_sorted = np.empty(m)

    running_max = 0.0

    for rank, p_value in enumerate(sorted_p):

        multiplier = m - rank

        candidate = multiplier * p_value

        running_max = max(
            running_max,
            candidate,
        )

        adjusted_sorted[rank] = min(
            running_max,
            1.0,
        )

    adjusted_valid = np.empty(m)

    adjusted_valid[order] = adjusted_sorted

    adjusted[valid_indices] = adjusted_valid

    return adjusted


# --------------------------------------------------
# PAIRED COMPARISON
# --------------------------------------------------

def compare_directions(
    pivot,
    dataset_name,
    layer_index,
    layer_name,
    direction_a,
    direction_b,
):

    if direction_a not in pivot.columns:
        return None

    if direction_b not in pivot.columns:
        return None

    # Retain examples with both measurements.
    paired = pivot[
        [direction_a, direction_b]
    ].dropna()

    if paired.empty:
        return None

    # Positive difference means direction_a has higher gain.
    differences = (
        paired[direction_a] - paired[direction_b]
    ).to_numpy(dtype=float)

    n = len(differences)

    mean_difference = float(
        differences.mean()
    )

    median_difference = float(
        np.median(differences)
    )

    std_difference = (
        float(np.std(differences, ddof=1))
        if n >= 2
        else float("nan")
    )

    if n >= 2 and std_difference > 0:
        cohens_dz = mean_difference / std_difference
    else:
        cohens_dz = float("nan")

    # Independent deterministic RNG for this comparison.
    comparison_key = (
        dataset_name,
        layer_index,
        direction_a,
        direction_b,
    )

    bootstrap_rng = make_rng(
        RANDOM_SEED,
        "bootstrap",
        *comparison_key,
    )

    permutation_rng = make_rng(
        RANDOM_SEED,
        "permutation",
        *comparison_key,
    )

    ci_lower, ci_upper = bootstrap_mean_difference(
        differences,
        bootstrap_rng,
    )

    permutation_p, permutation_method = paired_permutation_test(
        differences,
        permutation_rng,
    )

    wilcoxon_p = paired_wilcoxon_test(
        differences
    )

    return {
        "dataset": dataset_name,
        "layer_index": layer_index,
        "layer_name": layer_name,
        "comparison": f"{direction_a}_vs_{direction_b}",
        "direction_a": direction_a,
        "direction_b": direction_b,
        "num_paired_examples": n,
        "mean_gain_a": float(paired[direction_a].mean()),
        "mean_gain_b": float(paired[direction_b].mean()),
        "mean_paired_difference": mean_difference,
        "median_paired_difference": median_difference,
        "std_paired_difference": std_difference,
        "cohens_dz": cohens_dz,
        "bootstrap_ci_lower": ci_lower,
        "bootstrap_ci_upper": ci_upper,
        "proportion_positive_differences": float(
            np.mean(differences > 0)
        ),
        "permutation_p_value": permutation_p,
        "permutation_method": permutation_method,
        "wilcoxon_p_value": wilcoxon_p,
    }


# --------------------------------------------------
# DATASET ANALYSIS
# --------------------------------------------------

def analyze_dataset(dataset_name):

    print("\n" + "=" * 70)
    print(f"PAIRED JACOBIAN ANALYSIS: {dataset_name.upper()}")
    print("=" * 70)

    raw_df = load_dataset_results(dataset_name)

    aggregated = aggregate_example_gains(raw_df)

    comparison_records = []
    paired_records = []
    descriptive_records = []

    for layer_index in sorted(
        aggregated["layer_index"].unique()
    ):

        layer_data = aggregated[
            aggregated["layer_index"] == layer_index
        ]

        layer_name = layer_data["layer_name"].iloc[0]

        pivot = layer_data.pivot(
            index="example_index",
            columns="direction_type",
            values="mean_directional_gain",
        )

        # Descriptive statistics after averaging directions
        # within each example.
        for direction_type in DIRECTION_TYPES:

            if direction_type not in pivot.columns:
                continue

            values = pivot[direction_type].dropna()

            descriptive_records.append({
                "dataset": dataset_name,
                "layer_index": layer_index,
                "layer_name": layer_name,
                "direction_type": direction_type,
                "num_examples": len(values),
                "mean_gain": float(values.mean()),
                "std_gain": (
                    float(values.std(ddof=1))
                    if len(values) >= 2
                    else float("nan")
                ),
            })

        # Save paired example-level differences.
        for direction_a, direction_b in COMPARISONS:

            if (
                direction_a not in pivot.columns
                or direction_b not in pivot.columns
            ):
                continue

            paired = pivot[
                [direction_a, direction_b]
            ].dropna()

            for example_index, values in paired.iterrows():

                paired_records.append({
                    "dataset": dataset_name,
                    "example_index": example_index,
                    "layer_index": layer_index,
                    "layer_name": layer_name,
                    "comparison": (
                        f"{direction_a}_vs_{direction_b}"
                    ),
                    "direction_a_gain": float(
                        values[direction_a]
                    ),
                    "direction_b_gain": float(
                        values[direction_b]
                    ),
                    "paired_difference": float(
                        values[direction_a]
                        - values[direction_b]
                    ),
                })

            result = compare_directions(
                pivot=pivot,
                dataset_name=dataset_name,
                layer_index=layer_index,
                layer_name=layer_name,
                direction_a=direction_a,
                direction_b=direction_b,
            )

            if result is not None:
                comparison_records.append(result)

    return (
        pd.DataFrame(comparison_records),
        pd.DataFrame(paired_records),
        pd.DataFrame(descriptive_records),
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_comparisons = []
    all_paired = []
    all_descriptives = []

    for dataset_name in DATASETS:

        comparison_df, paired_df, descriptive_df = analyze_dataset(
            dataset_name
        )

        if not comparison_df.empty:
            all_comparisons.append(comparison_df)

        if not paired_df.empty:
            all_paired.append(paired_df)

        if not descriptive_df.empty:
            all_descriptives.append(descriptive_df)

    if not all_comparisons:
        raise RuntimeError(
            "No paired comparisons were generated."
        )

    combined_comparisons = pd.concat(
        all_comparisons,
        ignore_index=True,
    )

    combined_paired = pd.concat(
        all_paired,
        ignore_index=True,
    )

    combined_descriptives = pd.concat(
        all_descriptives,
        ignore_index=True,
    )

    # --------------------------------------------------
    # MULTIPLE COMPARISON CORRECTION
    # --------------------------------------------------

    # Primary family: all permutation tests across datasets,
    # layers and direction comparisons.
    combined_comparisons[
        "permutation_p_holm"
    ] = holm_bonferroni(
        combined_comparisons[
            "permutation_p_value"
        ].to_numpy()
    )

    # Sensitivity family: all Wilcoxon tests across the same
    # comparisons, corrected separately.
    combined_comparisons[
        "wilcoxon_p_holm"
    ] = holm_bonferroni(
        combined_comparisons[
            "wilcoxon_p_value"
        ].to_numpy()
    )

    # --------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------

    combined_comparisons.to_csv(
        OUTPUT_DIR / "paired_comparisons.csv",
        index=False,
    )

    combined_paired.to_csv(
        OUTPUT_DIR / "paired_example_differences.csv",
        index=False,
    )

    combined_descriptives.to_csv(
        OUTPUT_DIR / "direction_descriptives.csv",
        index=False,
    )

    metadata = {
        "analysis": "Paired directional Jacobian analysis",
        "input_directory": str(INPUT_DIR),
        "datasets": DATASETS,
        "direction_categories": DIRECTION_TYPES,
        "comparisons": [
            f"{a}_vs_{b}" for a, b in COMPARISONS
        ],
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
        "permutation_iterations": PERMUTATION_ITERATIONS,
        "exact_permutation_max_n": EXACT_PERMUTATION_MAX_N,
        "confidence_level": CONFIDENCE_LEVEL,
        "random_seed": RANDOM_SEED,
        "aggregation": (
            "Average direction gains within each example, "
            "then perform paired comparisons across examples."
        ),
        "primary_test": (
            "Two-sided paired sign-flip permutation test "
            "using absolute mean paired difference."
        ),
        "permutation_method": (
            "Exact enumeration for n <= 16; Monte Carlo "
            "sign-flip test with plus-one correction for n > 16."
        ),
        "permutation_assumption": (
            "Paired differences are exchangeable under the null; "
            "sign-flipping is justified under a symmetric null."
        ),
        "secondary_test": (
            "Two-sided Wilcoxon signed-rank test; "
            "zero_method='wilcox'."
        ),
        "multiple_testing": {
            "method": "Holm-Bonferroni",
            "permutation_family": (
                "All available permutation comparisons across "
                "datasets, layers and direction pairs."
            ),
            "wilcoxon_family": (
                "All available Wilcoxon comparisons across "
                "datasets, layers and direction pairs."
            ),
        },
        "bootstrap": (
            "Paired example-level percentile bootstrap; "
            "10,000 resamples."
        ),
        "effect_size": "Cohen's dz",
        "outputs": [
            "paired_comparisons.csv",
            "paired_example_differences.csv",
            "direction_descriptives.csv",
            "metadata.json",
        ],
        "limitations": [
            "Small pilot sample sizes make inferential results exploratory.",
            "Bootstrap intervals may be unstable with very small samples.",
            "CoNLL observations are sentence-level aggregates "
            "of analyzed token positions.",
            "The sign-flip permutation test relies on an exchangeability "
            "or symmetry assumption under the null.",
            "Holm correction controls family-wise error within each "
            "specified test family.",
            "Direction-level observations are averaged within examples "
            "before inferential testing.",
        ],
    }

    with open(
        OUTPUT_DIR / "metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("PAIRED JACOBIAN ANALYSIS COMPLETED")
    print("=" * 70)

    display_columns = [
        "dataset",
        "layer_name",
        "comparison",
        "num_paired_examples",
        "mean_paired_difference",
        "bootstrap_ci_lower",
        "bootstrap_ci_upper",
        "permutation_p_value",
        "permutation_p_holm",
        "wilcoxon_p_value",
        "wilcoxon_p_holm",
    ]

    print(
        combined_comparisons[
            display_columns
        ].to_string(index=False)
    )

    print(f"\nSaved results to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
