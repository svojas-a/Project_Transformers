
"""
M10.2 Additional Analysis: Layer- and Seed-Controlled Regression

Research question:
Does the association between representation geometry and
Jacobian sensitivity remain after controlling for layer and seed?

Dataset: CoNLL-2003
Direction: low_variance

Predictor:
    delta_variance_effective_rank

Outcome:
    delta_mean_directional_gain

Model:
    OLS with layer and seed fixed effects.

Input:
    results/processed/m8_5_comparison/sample_500/combined_geometry_jacobian.csv

Outputs:
    results/processed/m10_statistics/
        m10_2_layer_control_results.csv
        m10_2_layer_control_metadata.json
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr, t


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "results" / "processed" /
    "m8_5_comparison" / "sample_500" /
    "combined_geometry_jacobian.csv"
)

OUTPUT_DIR = ROOT / "results" / "processed" / "m10_statistics"

DATASET = "conll2003"
DIRECTION = "low_variance"

X_COLUMN = "delta_variance_effective_rank"
Y_COLUMN = "delta_mean_directional_gain"


def fit_fixed_effects_regression(df):
    """
    Fit OLS:
        y ~ x + layer fixed effects + seed fixed effects

    Returns the coefficient and conventional OLS uncertainty estimates.
    """

    # Numeric predictor and outcome.
    x = df[X_COLUMN].to_numpy(dtype=float)
    y = df[Y_COLUMN].to_numpy(dtype=float)

    # Create layer and seed indicator variables.
    layer_dummies = pd.get_dummies(
        df["layer_index"].astype(str),
        prefix="layer",
        drop_first=True,
        dtype=float,
    )

    seed_dummies = pd.get_dummies(
        df["model_variant"].astype(str),
        prefix="seed",
        drop_first=True,
        dtype=float,
    )

    # Design matrix: intercept, predictor, layer effects, seed effects.
    design = pd.DataFrame({
        "intercept": np.ones(len(df)),
        "geometry_predictor": x,
    })

    design = pd.concat(
        [design, layer_dummies, seed_dummies],
        axis=1,
    )

    X = design.to_numpy(dtype=float)

    # Check matrix rank.
    rank = np.linalg.matrix_rank(X)

    if rank < X.shape[1]:
        raise ValueError(
            "Regression design matrix is rank deficient."
        )

    n, p = X.shape
    degrees_freedom = n - p

    if degrees_freedom <= 0:
        raise ValueError(
            "Insufficient residual degrees of freedom."
        )

    # OLS estimation.
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

    residuals = y - X @ beta
    residual_sum_squares = float(residuals @ residuals)

    residual_variance = (
        residual_sum_squares / degrees_freedom
    )

    covariance = (
        residual_variance *
        np.linalg.inv(X.T @ X)
    )

    standard_errors = np.sqrt(np.diag(covariance))

    predictor_index = list(design.columns).index(
        "geometry_predictor"
    )

    coefficient = float(beta[predictor_index])
    standard_error = float(standard_errors[predictor_index])

    if standard_error == 0:
        raise ValueError(
            "Predictor standard error is zero."
        )

    t_statistic = coefficient / standard_error

    p_value = float(
        2 * t.sf(abs(t_statistic), degrees_freedom)
    )

    critical_value = float(
        t.ppf(0.975, degrees_freedom)
    )

    ci_lower = coefficient - critical_value * standard_error
    ci_upper = coefficient + critical_value * standard_error

    total_sum_squares = float(
        np.sum((y - np.mean(y)) ** 2)
    )

    r_squared = (
        1 - residual_sum_squares / total_sum_squares
        if total_sum_squares > 0
        else np.nan
    )

    return {
        "n": n,
        "parameters": p,
        "residual_degrees_freedom": degrees_freedom,
        "coefficient": coefficient,
        "standard_error": standard_error,
        "t_statistic": float(t_statistic),
        "p_value": p_value,
        "ci_95_lower": float(ci_lower),
        "ci_95_upper": float(ci_upper),
        "r_squared": float(r_squared),
        "residual_sum_squares": residual_sum_squares,
    }


def seed_correlations(df):

    results = []

    for seed, group in df.groupby("model_variant"):

        group = group.sort_values("layer_index")

        x = group[X_COLUMN].to_numpy(dtype=float)
        y = group[Y_COLUMN].to_numpy(dtype=float)

        pearson = pearsonr(x, y)
        spearman = spearmanr(x, y)

        results.append({
            "model_variant": seed,
            "n_layers": len(group),
            "pearson_r": float(pearson.statistic),
            "pearson_p": float(pearson.pvalue),
            "spearman_rho": float(spearman.statistic),
            "spearman_p": float(spearman.pvalue),
        })

    return results


def main():

    print("=" * 65)
    print("M10.2 LAYER- AND SEED-CONTROLLED ANALYSIS")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    # Select fine-tuned CoNLL low-variance observations.
    df = df[
        (df["dataset"] == DATASET) &
        (df["direction_type"] == DIRECTION) &
        (df["model_variant"].str.startswith("seed_"))
    ].copy()

    required = [
        "model_variant",
        "layer_index",
        X_COLUMN,
        Y_COLUMN,
    ]

    if df[required].isna().any().any():
        raise ValueError("Missing values in analysis columns.")

    df[X_COLUMN] = pd.to_numeric(df[X_COLUMN])
    df[Y_COLUMN] = pd.to_numeric(df[Y_COLUMN])

    df = df.sort_values(
        ["model_variant", "layer_index"]
    ).reset_index(drop=True)

    # Validate expected experimental design.
    expected_seeds = {"seed_42", "seed_43", "seed_44"}
    observed_seeds = set(df["model_variant"].unique())

    if observed_seeds != expected_seeds:
        raise ValueError(
            f"Unexpected seeds: {observed_seeds}"
        )

    if len(df) != 18:
        raise ValueError(
            f"Expected 18 observations, found {len(df)}"
        )

    if df.duplicated(
        subset=["model_variant", "layer_index"]
    ).any():
        raise ValueError("Duplicate seed-layer observations.")

    if df.groupby("model_variant")["layer_index"].nunique().ne(6).any():
        raise ValueError("Each seed must contain six layers.")

    print(f"\nDataset: {DATASET}")
    print(f"Direction: {DIRECTION}")
    print(f"Observations: {len(df)}")
    print(f"Seeds: {sorted(observed_seeds)}")
    print(f"Layers per seed: 6")

    # ------------------------------------------------------
    # 1. Naive pooled correlation
    # ------------------------------------------------------

    naive_pearson = pearsonr(
        df[X_COLUMN],
        df[Y_COLUMN],
    )

    naive_spearman = spearmanr(
        df[X_COLUMN],
        df[Y_COLUMN],
    )

    print("\n1. POOLED CORRELATION")
    print(f"Pearson r: {naive_pearson.statistic:.4f}")
    print(f"Pearson p: {naive_pearson.pvalue:.6g}")
    print(f"Spearman rho: {naive_spearman.statistic:.4f}")

    # ------------------------------------------------------
    # 2. Fixed-effects regression
    # ------------------------------------------------------

    regression = fit_fixed_effects_regression(df)

    print("\n2. LAYER- AND SEED-CONTROLLED REGRESSION")
    print(
        "Geometry coefficient:",
        f"{regression['coefficient']:.6f}",
    )
    print(
        "Standard error:",
        f"{regression['standard_error']:.6f}",
    )
    print(
        "95% confidence interval:",
        f"[{regression['ci_95_lower']:.6f}, "
        f"{regression['ci_95_upper']:.6f}]",
    )
    print(
        "Nominal p-value:",
        f"{regression['p_value']:.6g}",
    )
    print(
        "Residual degrees of freedom:",
        regression["residual_degrees_freedom"],
    )
    print(
        "R-squared:",
        f"{regression['r_squared']:.4f}",
    )

    # ------------------------------------------------------
    # 3. Seed-wise descriptive correlations
    # ------------------------------------------------------

    seed_results = seed_correlations(df)

    print("\n3. SEED-WISE CORRELATIONS")

    for result in seed_results:
        print(f"\n{result['model_variant']}")
        print(f"Pearson r: {result['pearson_r']:.4f}")
        print(f"Pearson p: {result['pearson_p']:.6g}")
        print(f"Spearman rho: {result['spearman_rho']:.4f}")

    # ------------------------------------------------------
    # 4. Save results
    # ------------------------------------------------------

    output_rows = [{
        "analysis": "pooled_pearson",
        "coefficient": float(naive_pearson.statistic),
        "p_value": float(naive_pearson.pvalue),
        "n": len(df),
    }, {
        "analysis": "pooled_spearman",
        "coefficient": float(naive_spearman.statistic),
        "p_value": float(naive_spearman.pvalue),
        "n": len(df),
    }, {
        "analysis": "layer_seed_fixed_effects_ols",
        "coefficient": regression["coefficient"],
        "standard_error": regression["standard_error"],
        "ci_95_lower": regression["ci_95_lower"],
        "ci_95_upper": regression["ci_95_upper"],
        "p_value": regression["p_value"],
        "n": regression["n"],
        "residual_degrees_freedom": (
            regression["residual_degrees_freedom"]
        ),
        "r_squared": regression["r_squared"],
    }]

    for result in seed_results:
        output_rows.append({
            "analysis": f"seed_wise_{result['model_variant']}",
            "coefficient": result["pearson_r"],
            "p_value": result["pearson_p"],
            "n": result["n_layers"],
        })

    results_df = pd.DataFrame(output_rows)

    output_csv = (
        OUTPUT_DIR / "m10_2_layer_control_results.csv"
    )

    results_df.to_csv(output_csv, index=False)

    metadata = {
        "experiment": "M10.2 layer- and seed-controlled analysis",
        "dataset": DATASET,
        "direction_type": DIRECTION,
        "predictor": X_COLUMN,
        "outcome": Y_COLUMN,
        "model": "OLS with layer and seed fixed effects",
        "observations": len(df),
        "seeds": sorted(observed_seeds),
        "layers_per_seed": 6,
        "regression": regression,
        "limitations": [
            "Only 18 observations are available.",
            "Only three fine-tuning seeds are available.",
            "Only six layers are available per seed.",
            "Conventional OLS p-values rely on regression assumptions.",
            "Seed-wise correlations have only six observations each.",
            "The analysis is exploratory, not confirmatory.",
            "The fixed-effects coefficient measures association after "
            "accounting for layer and seed indicators; it does not establish causation.",
        ],
        "output_file": str(output_csv.relative_to(ROOT)),
    }

    metadata_file = (
        OUTPUT_DIR / "m10_2_layer_control_metadata.json"
    )

    with open(metadata_file, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 65)
    print("LAYER-CONTROLLED ANALYSIS COMPLETE")
    print("=" * 65)
    print(f"\nSaved: {output_csv}")
    print(f"Saved: {metadata_file}")


if __name__ == "__main__":
    main()
