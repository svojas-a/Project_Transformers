
from pathlib import Path

import numpy as np

from representations.dimensional_collapse import analyze_hidden_states
from visualization.collapse_plots import (
    save_geometry_metrics,
    plot_geometry_metrics,
)


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "results" / "raw" / "representations"
METRICS_DIR = ROOT / "results" / "processed" / "geometry"
FIGURES_DIR = ROOT / "results" / "figures" / "geometry"

DATASETS = [
    "sst2",
    "mnli",
    "conll2003",
]


def main():
    for dataset in DATASETS:
        print("\n" + "=" * 60)
        print(f"VISUALIZATION: {dataset.upper()}")
        print("=" * 60)

        input_path = INPUT_DIR / f"{dataset}_train_pretrained.npz"

        if not input_path.exists():
            raise FileNotFoundError(f"Missing file: {input_path}")

        data = np.load(input_path)
        hidden_states = data["hidden_states"]

        metrics = analyze_hidden_states(hidden_states)

        save_geometry_metrics(
            metrics,
            dataset,
            METRICS_DIR,
        )

        plot_geometry_metrics(
            metrics,
            dataset,
            FIGURES_DIR,
        )

        print(f"\n{dataset}: visualization passed!")


if __name__ == "__main__":
    main()
