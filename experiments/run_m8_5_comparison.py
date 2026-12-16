
from pathlib import Path
import json

import numpy as np
import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

GEOMETRY_DIR = Path("results/processed/m8_geometry/sample_500")
JACOBIAN_DIR = Path(
    "results/processed/m8_jacobian_sensitivity/sample_500_dirs_20"
)

OUTPUT_DIR = Path("results/processed/m8_5_comparison/sample_500")

DATASETS = ["sst2", "mnli", "conll2003"]
MODELS = ["pretrained", "seed_42", "seed_43", "seed_44"]

EXPECTED_SPLITS = {
    "sst2": "validation",
    "mnli": "validation_matched",
    "conll2003": "validation",
}

GEOMETRY_METRICS = [
    "effective_rank",
    "variance_effective_rank",
    "stable_rank",
    "participation_ratio",
    "anisotropy",
]

JACOBIAN_METRICS = [
    "mean_directional_gain",
    "std_directional_gain",
    "mean_finite_difference_gain",
    "mean_relative_discrepancy",
    "max_relative_discrepancy",
]


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def save_csv(df, filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / filename, index=False)
    print(f"Saved: {filename} ({len(df)} rows)")


def add_baseline_deltas(df, keys, metrics, model_column):
    baseline = df[df[model_column] == "pretrained"][
        keys + metrics
    ].copy()

    baseline = baseline.rename(
        columns={m: f"{m}_pretrained" for m in metrics}
    )

    result = df.merge(
        baseline,
        on=keys,
        how="left",
        validate="many_to_one",
    )

    if result[[f"{m}_pretrained" for m in metrics]].isna().any().any():
        raise ValueError("Some rows have no matching pretrained baseline.")

    for metric in metrics:
        result[f"delta_{metric}"] = (
            result[metric] - result[f"{metric}_pretrained"]
        )

    return result


def seed_statistics(df, keys, metrics):
    fine_tuned = df[df["model_variant"] != "pretrained"].copy()

    grouped = fine_tuned.groupby(keys)[metrics].agg(
        ["mean", "std"]
    )

    grouped.columns = [
        f"{metric}_{stat}"
        for metric, stat in grouped.columns
    ]

    return grouped.reset_index()


# --------------------------------------------------
# Load and validate geometry metrics
# --------------------------------------------------

print("\nLoading geometry metrics...")

geometry_path = GEOMETRY_DIR / "geometry_metrics.csv"

if not geometry_path.exists():
    raise FileNotFoundError(geometry_path)

geometry = pd.read_csv(geometry_path)

required_geometry = {
    "dataset", "model", "split", "stage_name",
    *GEOMETRY_METRICS,
}

missing = required_geometry - set(geometry.columns)

if missing:
    raise ValueError(f"Missing geometry columns: {sorted(missing)}")

geometry = geometry.rename(columns={"model": "model_variant"})

geometry = geometry[
    geometry.apply(
        lambda row: row["split"] == EXPECTED_SPLITS[row["dataset"]],
        axis=1,
    )
].copy()

if geometry.empty:
    raise ValueError("No geometry rows remain after split filtering.")

if geometry.duplicated(
    ["dataset", "model_variant", "stage_name"]
).any():
    raise ValueError("Duplicate geometry dataset/model/stage rows.")

print("Geometry rows after split filtering:", len(geometry))


# --------------------------------------------------
# Load all Jacobian summaries
# --------------------------------------------------

print("\nLoading Jacobian summaries...")

summary_files = sorted(
    JACOBIAN_DIR.glob("*/*/directional_summary.csv")
)

if len(summary_files) != 12:
    raise ValueError(
        f"Expected 12 Jacobian summaries, found {len(summary_files)}"
    )

jacobian_frames = []

for path in summary_files:
    df = pd.read_csv(path)

    expected_dataset = path.parent.parent.name
    expected_model = path.parent.name

    if not (df["dataset"] == expected_dataset).all():
        raise ValueError(f"Dataset mismatch in {path}")

    if not (df["model_variant"] == expected_model).all():
        raise ValueError(f"Model mismatch in {path}")

    jacobian_frames.append(df)

jacobian = pd.concat(jacobian_frames, ignore_index=True)

required_jacobian = {
    "dataset", "model_variant", "direction_type",
    "layer_name", "pca_stage", *JACOBIAN_METRICS,
}

missing = required_jacobian - set(jacobian.columns)

if missing:
    raise ValueError(f"Missing Jacobian columns: {sorted(missing)}")

if len(jacobian) != 200:
    raise ValueError(
        f"Expected 200 Jacobian summary rows, found {len(jacobian)}"
    )

print("Jacobian summary rows:", len(jacobian))


# --------------------------------------------------
# Validate model and dataset coverage
# --------------------------------------------------

for dataset in DATASETS:
    for model in MODELS:
        g = geometry[
            (geometry["dataset"] == dataset)
            & (geometry["model_variant"] == model)
        ]

        j = jacobian[
            (jacobian["dataset"] == dataset)
            & (jacobian["model_variant"] == model)
        ]

        if g.empty:
            raise ValueError(f"Missing geometry: {dataset}/{model}")

        if j.empty:
            raise ValueError(f"Missing Jacobian: {dataset}/{model}")

print("All datasets and model variants are present.")


# --------------------------------------------------
# Geometry comparison against pretrained
# --------------------------------------------------

print("\nComparing representation geometry...")

geometry_keys = [
    "dataset",
    "stage_name",
]

geometry_comparison = add_baseline_deltas(
    geometry,
    geometry_keys,
    GEOMETRY_METRICS,
    "model_variant",
)

save_csv(
    geometry_comparison,
    "geometry_pretrained_comparison.csv",
)

geometry_seed_summary = seed_statistics(
    geometry_comparison,
    geometry_keys,
    GEOMETRY_METRICS
    + [f"delta_{m}" for m in GEOMETRY_METRICS],
)

save_csv(
    geometry_seed_summary,
    "geometry_seed_summary.csv",
)


# --------------------------------------------------
# Jacobian comparison against pretrained
# --------------------------------------------------

print("\nComparing Jacobian sensitivity...")

jacobian_keys = [
    "dataset",
    "pca_stage",
    "layer_name",
    "direction_type",
]

jacobian_comparison = add_baseline_deltas(
    jacobian,
    jacobian_keys,
    JACOBIAN_METRICS,
    "model_variant",
)

save_csv(
    jacobian_comparison,
    "jacobian_pretrained_comparison.csv",
)

jacobian_seed_summary = seed_statistics(
    jacobian_comparison,
    jacobian_keys,
    JACOBIAN_METRICS
    + [f"delta_{m}" for m in JACOBIAN_METRICS],
)

save_csv(
    jacobian_seed_summary,
    "jacobian_seed_summary.csv",
)


# --------------------------------------------------
# Combined geometry and Jacobian analysis
# --------------------------------------------------

print("\nCombining geometry and Jacobian results...")

geometry_for_merge = geometry_comparison.rename(
    columns={"stage_name": "pca_stage"}
)

combined = jacobian_comparison.merge(
    geometry_for_merge,
    on=["dataset", "model_variant", "pca_stage"],
    how="left",
    validate="many_to_one",
    suffixes=("", "_geometry"),
)

if combined[GEOMETRY_METRICS].isna().any().any():
    missing_rows = combined[
        combined[GEOMETRY_METRICS].isna().any(axis=1)
    ]

    raise ValueError(
        f"Geometry merge failed for {len(missing_rows)} Jacobian rows."
    )

save_csv(
    combined,
    "combined_geometry_jacobian.csv",
)


# --------------------------------------------------
# Run summary
# --------------------------------------------------

summary = {
    "experiment": "M8.5 pretrained vs fine-tuned comparison",
    "geometry_input": str(geometry_path),
    "jacobian_input": str(JACOBIAN_DIR),
    "output_directory": str(OUTPUT_DIR),
    "datasets": DATASETS,
    "models": MODELS,
    "selected_splits": EXPECTED_SPLITS,
    "geometry_rows": len(geometry),
    "jacobian_summary_rows": len(jacobian),
    "combined_rows": len(combined),
    "seed_count": 3,
    "geometry_join": "stage_name = pca_stage",
    "jacobian_comparison": "Fine-tuned seeds compared against pretrained baseline",
    "interpretation_note": (
        "Seed standard deviations describe variation across three fine-tuning "
        "runs. They are descriptive and are not significance tests."
    ),
}

with open(OUTPUT_DIR / "run_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("\nM8.5 comparison completed.")
print("Output directory:", OUTPUT_DIR)
print("Combined rows:", len(combined))
