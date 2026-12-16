import csv
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

from representations.representation_geometry import (
    calculate_geometry_metrics
)


ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    ROOT / "results" / "processed" /
    "m8_representations" / "sample_500"
)

OUTPUT_DIR = (
    ROOT / "results" / "processed" /
    "m8_geometry" / "sample_500"
)

METRICS_FILE = OUTPUT_DIR / "geometry_metrics.csv"
SPECTRA_FILE = OUTPUT_DIR / "singular_value_spectra.csv"
SUMMARY_FILE = OUTPUT_DIR / "run_summary.json"


def stage_name(stage):
    return "embedding" if stage == 0 else f"layer_{stage}"


def analyze_file(npz_path):
    metadata_path = npz_path.parent / "metadata.json"

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Missing metadata: {metadata_path}"
        )

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    with np.load(npz_path) as data:
        hidden_states = data["hidden_states"]

    if hidden_states.ndim != 3:
        raise ValueError(
            f"Invalid representation shape: {hidden_states.shape}"
        )

    if not np.isfinite(hidden_states).all():
        raise ValueError(
            f"NaN or infinite representations: {npz_path}"
        )

    dataset = npz_path.parents[2].name
    model = npz_path.parents[1].name
    split = npz_path.parents[0].name

    num_vectors, num_stages, hidden_dim = hidden_states.shape

    metric_rows = []
    spectrum_rows = []

    print(
        f"\nAnalyzing {dataset} | {model} | {split}"
        f" | shape={hidden_states.shape}"
    )

    for stage in range(num_stages):
        representations = hidden_states[:, stage, :]

        metrics = calculate_geometry_metrics(representations)

        metric_rows.append({
            "dataset": dataset,
            "model": model,
            "split": split,
            "stage": stage,
            "stage_name": stage_name(stage),
            "num_representation_vectors": num_vectors,
            "hidden_dimension": hidden_dim,
            "effective_rank": metrics["effective_rank"],
            "variance_effective_rank": metrics["variance_effective_rank"],
            "stable_rank": metrics["stable_rank"],
            "participation_ratio": metrics["participation_ratio"],
            "anisotropy": metrics["anisotropy"],
        })

        explained = metrics["explained_variance"]
        cumulative = metrics["cumulative_explained_variance"]
        singular_values = metrics["singular_values"]

        for i, singular_value in enumerate(singular_values):
            spectrum_rows.append({
                "dataset": dataset,
                "model": model,
                "split": split,
                "stage": stage,
                "stage_name": stage_name(stage),
                "singular_value_index": i + 1,
                "singular_value": float(singular_value),
                "explained_variance": float(explained[i]),
                "cumulative_explained_variance": float(cumulative[i]),
            })

        print(
            f"{stage_name(stage):>10} | "
            f"ER: {metrics['effective_rank']:.3f} | "
            f"Stable: {metrics['stable_rank']:.3f} | "
            f"PR: {metrics['participation_ratio']:.3f} | "
            f"Anisotropy: {metrics['anisotropy']:.5f}"
        )

    return metric_rows, spectrum_rows, {
        "dataset": dataset,
        "model": model,
        "split": split,
        "representation_shape": list(hidden_states.shape),
        "num_stages": num_stages,
        "num_representation_vectors": num_vectors,
        "hidden_dimension": hidden_dim,
        "metadata": metadata,
    }


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write to {path}")

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    print("=" * 65)
    print("M8.3 | REPRESENTATION GEOMETRY ANALYSIS")
    print("=" * 65)

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Representation directory not found: {INPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    representation_files = sorted(
        INPUT_DIR.rglob("representations.npz")
    )

    if len(representation_files) != 16:
        raise RuntimeError(
            f"Expected 16 representation files, "
            f"found {len(representation_files)}."
        )

    all_metric_rows = []
    all_spectrum_rows = []
    processed_files = []

    for npz_path in representation_files:
        metric_rows, spectrum_rows, file_info = analyze_file(npz_path)

        all_metric_rows.extend(metric_rows)
        all_spectrum_rows.extend(spectrum_rows)
        processed_files.append(file_info)

    write_csv(METRICS_FILE, all_metric_rows)
    write_csv(SPECTRA_FILE, all_spectrum_rows)

    summary = {
        "experiment": "M8.3 Representation Geometry Analysis",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_directory": str(INPUT_DIR),
        "output_directory": str(OUTPUT_DIR),
        "number_of_files": len(processed_files),
        "number_of_metric_rows": len(all_metric_rows),
        "number_of_spectrum_rows": len(all_spectrum_rows),
        "metrics": [
            "effective_rank",
            "variance_effective_rank",
            "stable_rank",
            "participation_ratio",
            "anisotropy",
        ],
        "centering": {
            "rank_metrics": "Feature-wise centered representations",
            "anisotropy": "Uncentered representations",
        },
        "files": processed_files,
    }

    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 65)
    print("M8.3 GEOMETRY ANALYSIS COMPLETED")
    print("=" * 65)
    print(f"Files processed: {len(processed_files)}")
    print(f"Metric rows: {len(all_metric_rows)}")
    print(f"Spectrum rows: {len(all_spectrum_rows)}")
    print(f"\nMetrics: {METRICS_FILE}")
    print(f"Spectra: {SPECTRA_FILE}")
    print(f"Summary: {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
