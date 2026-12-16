
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT
    / "results/processed/m9_evaluation/sample_500"
    / "metrics_per_seed.csv"
)

OUTPUT_DIR = ROOT / "results/processed/m10_statistics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "m10_3_seed_uncertainty.csv"
OUTPUT_JSON = OUTPUT_DIR / "m10_3_metadata.json"

METRICS = [
    "accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "weighted_f1",
    "weighted_precision",
    "weighted_recall",
    "entity_f1",
    "entity_precision",
    "entity_recall",
    "token_accuracy",
]

df = pd.read_csv(INPUT)

required = {"dataset", "split", "seed"}
missing = required - set(df.columns)

if missing:
    raise ValueError(f"Missing required columns: {missing}")

results = []

for (dataset, split), group in df.groupby(
    ["dataset", "split"], sort=True
):
    seeds = sorted(group["seed"].dropna().astype(int).tolist())

    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError(
            f"{dataset}/{split}: expected 3 unique seeds, got {seeds}"
        )

    for metric in METRICS:
        if metric not in group.columns:
            continue

        values = pd.to_numeric(
            group[metric], errors="coerce"
        ).dropna().to_numpy(dtype=float)

        if len(values) == 0:
            continue

        n = len(values)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if n > 1 else float("nan")
        minimum = float(np.min(values))
        maximum = float(np.max(values))

        if n >= 2:
            standard_error = std / np.sqrt(n)
            critical_value = float(t.ppf(0.975, df=n - 1))
            ci_lower = mean - critical_value * standard_error
            ci_upper = mean + critical_value * standard_error
        else:
            standard_error = float("nan")
            ci_lower = float("nan")
            ci_upper = float("nan")

        results.append({
            "dataset": dataset,
            "split": split,
            "metric": metric,
            "n_seeds": n,
            "seed_values": ";".join(
                f"{v:.6f}" for v in values
            ),
            "mean": mean,
            "std": std,
            "standard_error": standard_error,
            "minimum": minimum,
            "maximum": maximum,
            "range": maximum - minimum,
            "ci95_lower": ci_lower,
            "ci95_upper": ci_upper,
        })

summary = pd.DataFrame(results)

if summary.empty:
    raise ValueError("No valid evaluation metrics found.")

summary.to_csv(OUTPUT_CSV, index=False)

metadata = {
    "analysis": "M10.3 functional evaluation seed uncertainty",
    "input": str(INPUT.relative_to(ROOT)),
    "output": str(OUTPUT_CSV.relative_to(ROOT)),
    "datasets": sorted(df["dataset"].dropna().unique().tolist()),
    "splits": sorted(df["split"].dropna().unique().tolist()),
    "seeds": sorted(df["seed"].dropna().astype(int).unique().tolist()),
    "input_rows": int(len(df)),
    "summary_rows": int(len(summary)),
    "confidence_interval": "Exploratory 95% t-interval across seeds",
    "limitations": [
        "Only three fine-tuning seeds are available per dataset and split.",
        "Confidence intervals are highly uncertain with two degrees of freedom.",
        "Seeds are training-run replications, not independent validation datasets.",
        "Metrics use 500 validation examples or sentences.",
        "CoNLL-2003 training used a 5000-example subset.",
        "Results are descriptive and should not be treated as definitive "
        "population-level uncertainty estimates."
    ]
}

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("\nM10.3 SEED UNCERTAINTY ANALYSIS COMPLETE")
print("---------------------------------------")
print("Input rows:", len(df))
print("Summary rows:", len(summary))
print("Datasets:", sorted(df["dataset"].unique()))
print("Splits:", sorted(df["split"].unique()))
print("\nSaved:")
print(OUTPUT_CSV)
print(OUTPUT_JSON)

print("\nPRIMARY METRICS")
print(summary[
    summary["metric"].isin(["accuracy", "macro_f1", "entity_f1"])
][[
    "dataset", "split", "metric", "mean", "std",
    "minimum", "maximum", "ci95_lower", "ci95_upper"
]].to_string(index=False))
