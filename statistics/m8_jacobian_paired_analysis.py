from pathlib import Path
import pandas as pd
import numpy as np

INPUT_DIR = Path("results/processed/m8_jacobian_sensitivity/sample_500_dirs_20")
OUTPUT_DIR = Path("results/processed/m10_statistics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

USECOLS = [
    "dataset", "model_variant", "example_index",
    "direction_type", "direction_index",
    "layer_index", "layer_name", "directional_gain"
]

files = sorted(INPUT_DIR.rglob("per_direction_metrics.csv"))
if len(files) != 12:
    raise RuntimeError(f"Expected 12 files, found {len(files)}")

raw = pd.concat(
    [pd.read_csv(f, usecols=USECOLS) for f in files],
    ignore_index=True
)

if not np.isfinite(raw["directional_gain"]).all():
    raise ValueError("Missing or non-finite directional gains detected.")

group_cols = [
    "dataset", "model_variant", "example_index",
    "layer_index", "layer_name", "direction_type"
]

example_level = (
    raw.groupby(group_cols, as_index=False)
    .agg(
        mean_directional_gain=("directional_gain", "mean"),
        direction_count=("direction_index", "nunique")
    )
)

if not (example_level["direction_count"] == 20).all():
    raise ValueError("Some example groups do not contain exactly 20 directions.")

output_file = OUTPUT_DIR / "m10_1_example_level_gains.csv"
example_level.to_csv(output_file, index=False)

print("M10.1 aggregation completed.")
print("Raw observations:", len(raw))
print("Example-level rows:", len(example_level))
print("Output:", output_file)
print("\nRows by dataset and model:")
print(example_level.groupby(["dataset", "model_variant"]).size())
print("\nDirection counts:")
print(example_level["direction_count"].value_counts().to_dict())
