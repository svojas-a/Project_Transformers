
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT
    / "results/processed/m8_5_comparison/sample_500"
    / "combined_geometry_jacobian.csv"
)

OUTPUT_DIR = ROOT / "results/processed/m10_statistics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = OUTPUT_DIR / "m10_2_residual_diagnostic.csv"

# Load data
df = pd.read_csv(INPUT)

# Select CoNLL fine-tuned models and low-variance directions
df = df[
    (df["dataset"] == "conll2003")
    & (df["direction_type"] == "low_variance")
    & (df["model_variant"].isin(["seed_42", "seed_43", "seed_44"]))
].copy()

x_col = "delta_variance_effective_rank"
y_col = "delta_mean_directional_gain"

df = df.dropna(
    subset=[x_col, y_col, "layer_index", "model_variant"]
)

# Ensure numeric values
df[x_col] = pd.to_numeric(df[x_col])
df[y_col] = pd.to_numeric(df[y_col])
df["layer_index"] = df["layer_index"].astype(str)

print("Selected observations:", len(df))
print("Seeds:", sorted(df["model_variant"].unique()))
print("Layers:", sorted(df["layer_index"].unique()))

if len(df) != 18:
    raise ValueError(
        f"Expected 18 observations (3 seeds x 6 layers), got {len(df)}"
    )

# Build fixed-effects design matrix for layer and seed
design = pd.get_dummies(
    df[["layer_index", "model_variant"]],
    columns=["layer_index", "model_variant"],
    drop_first=True,
    dtype=float,
)

X = np.column_stack([
    np.ones(len(df)),
    design.to_numpy(dtype=float),
])

# Remove layer and seed effects from both variables
def residualize(values, design_matrix):
    coefficients = np.linalg.lstsq(
        design_matrix, values, rcond=None
    )[0]
    return values - design_matrix @ coefficients

x_residual = residualize(df[x_col].to_numpy(), X)
y_residual = residualize(df[y_col].to_numpy(), X)

# Partial association after controlling for layer and seed
pearson_r, pearson_p = pearsonr(x_residual, y_residual)
spearman_rho, spearman_p = spearmanr(x_residual, y_residual)

# Save residuals for inspection
df["geometry_residual"] = x_residual
df["jacobian_gain_residual"] = y_residual

df.to_csv(OUTPUT, index=False)

print("\nM10.2 RESIDUAL DIAGNOSTIC")
print("-------------------------")
print(f"Pearson partial correlation: {pearson_r:.6f}")
print(f"Pearson p-value (nominal):   {pearson_p:.6f}")
print(f"Spearman residual rho:       {spearman_rho:.6f}")
print(f"Spearman p-value (nominal):  {spearman_p:.6f}")
print(f"\nSaved residuals to: {OUTPUT}")

print(
    "\nInterpretation: These correlations measure the association "
    "remaining after removing layer and seed fixed effects. "
    "Treat p-values as exploratory because the sample is small."
)
