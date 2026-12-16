
"""
M10.2: Geometry-Jacobian Correlation Analysis

Inputs:
    results/processed/m8_5_comparison/sample_500/combined_geometry_jacobian.csv

Outputs:
    results/processed/m10_statistics/m10_2_geometry_jacobian_correlations.csv
    results/processed/m10_statistics/m10_2_metadata.json

Correlations are exploratory. Observations share stages and fine-tuning
seeds, so p-values must not be interpreted as independent-replicate
confirmatory evidence.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "results"
    / "processed"
    / "m8_5_comparison"
    / "sample_500"
    / "combined_geometry_jacobian.csv"
)

OUTPUT_DIR = ROOT / "results" / "processed" / "m10_statistics"

GEOMETRY_METRICS = [
    "effective_rank",
    "variance_effective_rank",
    "stable_rank",
    "participation_ratio",
    "anisotropy",
]

JACOBIAN_METRICS = [
    "mean_directional_gain",
    "mean_finite_difference_gain",
    "mean_relative_discrepancy",
]

GEOMETRY_DELTA_METRICS = [
    f"delta_{metric}" for metric in GEOMETRY_METRICS
]

JACOBIAN_DELTA_METRICS = [
    f"delta_{metric}" for metric in JACOBIAN_METRICS
]

KEY_COLUMNS = [
    "dataset",
    "model_variant",
    "direction_type",
    "layer_index",
]


def calculate_correlations(
    df,
    geometry_columns,
    jacobian_columns,
    analysis_type,
):
    """Calculate Pearson and Spearman correlations for metric pairs."""

    results = []

    for dataset in sorted(df["dataset"].unique()):
        dataset_df = df[df["dataset"] == dataset]

        for direction in sorted(dataset_df["direction_type"].unique()):
            group = dataset_df[
                dataset_df["direction_type"] == direction
            ]

            for geometry_metric in geometry_columns:
                for jacobian_metric in jacobian_columns:

                    pair = group[
                        [geometry_metric, jacobian_metric]
                    ].copy()

                    pair[geometry_metric] = pd.to_numeric(
                        pair[geometry_metric],
                        errors="coerce",
                    )

                    pair[jacobian_metric] = pd.to_numeric(
                        pair[jacobian_metric],
                        errors="coerce",
                    )

                    pair = pair.replace(
                        [np.inf, -np.inf],
                        np.nan,
                    ).dropna()

                    n = len(pair)

                    result = {
                        "analysis_type": analysis_type,
                        "dataset": dataset,
                        "direction_type": direction,
                        "geometry_metric": geometry_metric,
                        "jacobian_metric": jacobian_metric,
                        "n": n,
                        "pearson_r": np.nan,
                        "pearson_p": np.nan,
                        "spearman_rho": np.nan,
                        "spearman_p": np.nan,
                    }

                    # Require at least 3 observations and variation
                    # in both variables.
                    if (
                        n >= 3
                        and pair[geometry_metric].nunique() > 1
                        and pair[jacobian_metric].nunique() > 1
                    ):
                        pearson = pearsonr(
                            pair[geometry_metric],
                            pair[jacobian_metric],
                        )

                        spearman = spearmanr(
                            pair[geometry_metric],
                            pair[jacobian_metric],
                        )

                        result.update({
                            "pearson_r": float(pearson.statistic),
                            "pearson_p": float(pearson.pvalue),
                            "spearman_rho": float(spearman.statistic),
                            "spearman_p": float(spearman.pvalue),
                        })

                    results.append(result)

    return results


def main():

    print("=" * 65)
    print("M10.2 GEOMETRY-JACOBIAN CORRELATION ANALYSIS")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    print(f"\nInput rows: {len(df)}")
    print(f"Datasets: {sorted(df['dataset'].unique())}")
    print(
        "Model variants:",
        sorted(df["model_variant"].unique()),
    )
    print(
        "Direction types:",
        sorted(df["direction_type"].unique()),
    )

    # Check required columns.
    required_columns = (
        KEY_COLUMNS
        + GEOMETRY_METRICS
        + JACOBIAN_METRICS
        + GEOMETRY_DELTA_METRICS
        + JACOBIAN_DELTA_METRICS
    )

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Each dataset/model/direction/layer combination should be unique.
    duplicate_count = int(
        df.duplicated(subset=KEY_COLUMNS).sum()
    )

    if duplicate_count:
        raise ValueError(
            f"Found {duplicate_count} duplicate comparison rows."
        )

    print("\nDuplicate key rows: 0")

    # ---------------------------------------------------------
    # 1. Absolute geometry vs. absolute Jacobian correlations
    # ---------------------------------------------------------

    print("\nCalculating absolute-value correlations...")

    absolute_results = calculate_correlations(
        df=df,
        geometry_columns=GEOMETRY_METRICS,
        jacobian_columns=JACOBIAN_METRICS,
        analysis_type="absolute",
    )

    # ---------------------------------------------------------
    # 2. Fine-tuned minus pretrained delta correlations
    # ---------------------------------------------------------

    print("Calculating pretrained-relative delta correlations...")

    finetuned = df[
        df["model_variant"].str.startswith("seed_")
    ].copy()

    delta_results = calculate_correlations(
        df=finetuned,
        geometry_columns=GEOMETRY_DELTA_METRICS,
        jacobian_columns=JACOBIAN_DELTA_METRICS,
        analysis_type="pretrained_relative_delta",
    )

    # ---------------------------------------------------------
    # 3. Combine and save results
    # ---------------------------------------------------------

    results = absolute_results + delta_results

    results_df = pd.DataFrame(results)

    output_csv = (
        OUTPUT_DIR
        / "m10_2_geometry_jacobian_correlations.csv"
    )

    results_df.to_csv(output_csv, index=False)

    # ---------------------------------------------------------
    # 4. Save metadata and methodological limitations
    # ---------------------------------------------------------

    metadata = {
        "experiment": "M10.2 Geometry-Jacobian Correlation Analysis",
        "input_file": str(INPUT_FILE.relative_to(ROOT)),
        "output_file": str(output_csv.relative_to(ROOT)),
        "input_rows": int(len(df)),
        "unique_datasets": sorted(
            df["dataset"].unique().tolist()
        ),
        "model_variants": sorted(
            df["model_variant"].unique().tolist()
        ),
        "direction_types": sorted(
            df["direction_type"].unique().tolist()
        ),
        "geometry_metrics": GEOMETRY_METRICS,
        "jacobian_metrics": JACOBIAN_METRICS,
        "correlation_methods": [
            "Pearson",
            "Spearman",
        ],
        "analysis_types": [
            "absolute",
            "pretrained_relative_delta",
        ],
        "absolute_correlation_rows": len(absolute_results),
        "delta_correlation_rows": len(delta_results),
        "total_correlation_rows": len(results_df),
        "duplicate_key_rows": duplicate_count,
        "delta_definition": (
            "Fine-tuned metric minus pretrained metric"
        ),
        "limitations": [
            "Only 500 validation examples were used in the underlying experiment.",
            "Geometry metrics are repeated across direction types at the same stage.",
            "Correlations are calculated separately by direction type to avoid "
            "counting those repeated geometry values as separate direction observations.",
            "Observations across layers and fine-tuning seeds are dependent.",
            "Correlation p-values are nominal and are not corrected for multiple testing.",
            "Three fine-tuning seeds do not establish population-level seed uncertainty.",
            "Correlations indicate association, not causation.",
            "Absolute and delta correlations answer different questions.",
        ],
    }

    metadata_file = (
        OUTPUT_DIR / "m10_2_metadata.json"
    )

    with open(metadata_file, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    # ---------------------------------------------------------
    # 5. Display a compact summary
    # ---------------------------------------------------------

    print("\n" + "=" * 65)
    print("M10.2 ANALYSIS COMPLETE")
    print("=" * 65)

    print(f"Absolute correlation rows: {len(absolute_results)}")
    print(f"Delta correlation rows: {len(delta_results)}")
    print(f"Total correlation rows: {len(results_df)}")

    valid = results_df.dropna(subset=["pearson_r"])

    print(f"Valid Pearson correlations: {len(valid)}")

    print("\nSample results:")
    print(
        results_df[
            [
                "analysis_type",
                "dataset",
                "direction_type",
                "geometry_metric",
                "jacobian_metric",
                "n",
                "pearson_r",
                "spearman_rho",
            ]
        ].head(10).to_string(index=False)
    )

    print("\nOutput files:")
    print(output_csv)
    print(metadata_file)


if __name__ == "__main__":
    main()
