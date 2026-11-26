
from pathlib import Path

import csv
import matplotlib.pyplot as plt
import numpy as np


METRIC_NAMES = [
    "effective_rank",
    "variance_effective_rank",
    "stable_rank",
    "participation_ratio",
    "anisotropy",
]



def save_geometry_metrics(metrics, dataset_name, output_dir):
    from pathlib import Path
    import csv

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scalar_keys = [
        "stage",
        "stage_name",
        "num_samples",
        "hidden_dimension",
        *METRIC_NAMES,
    ]

    csv_path = output_dir / f"{dataset_name}_geometry.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=scalar_keys)
        writer.writeheader()

        for row in metrics:
            output_row = {
                "stage": row["stage"],
                "stage_name": row["stage_name"],
                "num_samples": row["num_samples"],
                "hidden_dimension": row["hidden_dimension"],
            }

            for key in METRIC_NAMES:
                output_row[key] = row[key]

            writer.writerow(output_row)

    spectrum_path = output_dir / f"{dataset_name}_spectra.csv"

    with open(spectrum_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "stage",
            "singular_value_index",
            "singular_value",
        ])

        for row in metrics:
            for i, value in enumerate(row["singular_values"]):
                writer.writerow([
                    row["stage_name"],
                    i + 1,
                    float(value),
                ])

    print(f"Saved metrics: {csv_path}")
    print(f"Saved spectra: {spectrum_path}")


def plot_geometry_metrics(metrics, dataset_name, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stages = [row["stage_name"] for row in metrics]

    # Plot each scalar metric separately
    for metric in METRIC_NAMES:
        values = [row[metric] for row in metrics]

        plt.figure(figsize=(9, 5))
        plt.plot(stages, values, marker="o", linewidth=2)

        plt.xlabel("Model stage")
        plt.ylabel(metric.replace("_", " ").title())
        plt.title(f"{dataset_name.upper()} - {metric.replace('_', ' ').title()}")
        plt.xticks(rotation=30)
        plt.grid(True, alpha=0.3)
        if metric == "anisotropy":
            plt.ylim(0, 1)
        plt.tight_layout()

        path = output_dir / f"{dataset_name}_{metric}.png"
        plt.savefig(path, dpi=300)
        plt.close()

        print(f"Saved plot: {path}")

    # Plot singular-value spectra
    plt.figure(figsize=(9, 5))

    for row in metrics:
        singular_values = np.asarray(row["singular_values"])
        normalized = singular_values / (singular_values.sum() + 1e-12)

        plt.plot(
            np.arange(1, len(normalized) + 1),
            normalized,
            label=row["stage_name"],
        )

    plt.xlabel("Singular value index")
    plt.ylabel("Normalized singular value")
    plt.title(f"{dataset_name.upper()} - Singular Value Spectrum")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    path = output_dir / f"{dataset_name}_singular_spectrum.png"
    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Saved plot: {path}")
