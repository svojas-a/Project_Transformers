import json
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------
# M6.2 CONFIGURATION
# --------------------------------------------------

DATASETS = ["sst2", "mnli", "conll2003"]

INPUT_DIR = Path("results/raw/pca_calibration")
OUTPUT_DIR = Path("results/processed/pca")

NUM_DOMINANT_DIRECTIONS = 20
NUM_LOW_VARIANCE_DIRECTIONS = 20

# Numerical rank threshold relative to the largest singular value.
# Components below this threshold are treated as numerically null.
RANK_TOLERANCE = 1e-10

STAGE_NAMES = [
    "embedding",
    "layer_1",
    "layer_2",
    "layer_3",
    "layer_4",
    "layer_5",
    "layer_6",
]


def validate_hidden_states(hidden_states, dataset_name):
    """Validate the calibration array before PCA."""
    hidden_states = np.asarray(hidden_states)

    if hidden_states.ndim != 3:
        raise ValueError(
            f"{dataset_name}: expected hidden_states with shape "
            f"[samples, 7, hidden_size], got {hidden_states.shape}."
        )

    if hidden_states.shape[1] != 7:
        raise ValueError(
            f"{dataset_name}: expected 7 stages, got {hidden_states.shape[1]}."
        )

    if hidden_states.shape[0] < 2:
        raise ValueError(
            f"{dataset_name}: PCA requires at least 2 calibration samples."
        )

    if not np.isfinite(hidden_states).all():
        raise ValueError(
            f"{dataset_name}: hidden_states contains NaN or Inf."
        )

    return hidden_states.astype(np.float64, copy=False)


def fit_stage_pca(X, dataset_name, stage_name):
    """
    Fit centered PCA using SVD.

    A constant population has zero centered variance and no valid PCA
    directions. In that case, return an explicit rank-0 result so the
    remaining stages can still be analyzed.
    """
    X = np.asarray(X, dtype=np.float64)

    if X.ndim != 2:
        raise ValueError("PCA input must be a 2D matrix.")

    n_samples, hidden_dim = X.shape

    if n_samples < 2:
        raise ValueError("PCA requires at least two samples.")

    mean = X.mean(axis=0)
    X_centered = X - mean

    # Handle constant representations (e.g. the CLS embedding vector
    # before contextualization in SST-2/MNLI).
    centered_norm = float(np.linalg.norm(X_centered))
    if centered_norm <= np.finfo(np.float64).eps:
        return {
            "mean": mean,
            "components": np.empty((0, hidden_dim), dtype=np.float64),
            "singular_values": np.empty(0, dtype=np.float64),
            "explained_variance": np.empty(0, dtype=np.float64),
            "explained_variance_ratio": np.empty(0, dtype=np.float64),
            "cumulative_explained_variance": np.empty(0, dtype=np.float64),
            "numerical_rank": 0,
            "orthogonality_error": float("nan"),
            "top_k": 0,
            "top_k_variance": float("nan"),
            "num_samples": n_samples,
            "hidden_dimension": hidden_dim,
            "status": "skipped_zero_variance",
        }

    # Economy SVD: X_centered = U @ diag(S) @ Vt
    _, singular_values, components = np.linalg.svd(
        X_centered,
        full_matrices=False,
    )

    if singular_values.size == 0 or singular_values[0] <= 0:
        raise ValueError(
            f"{dataset_name}/{stage_name}: SVD returned no nonzero variance."
        )

    eigenvalues = (singular_values ** 2) / (n_samples - 1)
    total_variance = eigenvalues.sum()

    if total_variance <= 0 or not np.isfinite(total_variance):
        raise ValueError(
            f"{dataset_name}/{stage_name}: invalid total variance."
        )

    explained_variance_ratio = eigenvalues / total_variance
    cumulative_explained_variance = np.cumsum(
        explained_variance_ratio
    )

    numerical_rank = int(
        np.sum(
            singular_values
            > singular_values[0] * RANK_TOLERANCE
        )
    )

    if numerical_rank == 0:
        return {
            "mean": mean,
            "components": np.empty((0, hidden_dim), dtype=np.float64),
            "singular_values": np.empty(0, dtype=np.float64),
            "explained_variance": np.empty(0, dtype=np.float64),
            "explained_variance_ratio": np.empty(0, dtype=np.float64),
            "cumulative_explained_variance": np.empty(0, dtype=np.float64),
            "numerical_rank": 0,
            "orthogonality_error": float("nan"),
            "top_k": 0,
            "top_k_variance": float("nan"),
            "num_samples": n_samples,
            "hidden_dimension": hidden_dim,
            "status": "skipped_zero_numerical_rank",
        }

    # Check orthogonality over all numerically non-null components.
    valid_components = components[:numerical_rank]
    orthogonality_matrix = valid_components @ valid_components.T
    identity = np.eye(numerical_rank)
    orthogonality_error = float(
        np.max(np.abs(orthogonality_matrix - identity))
    )

    top_k = min(NUM_DOMINANT_DIRECTIONS, numerical_rank)
    top_k_variance = float(
        explained_variance_ratio[:top_k].sum()
    )

    return {
        "mean": mean,
        "components": components,
        "singular_values": singular_values,
        "explained_variance": eigenvalues,
        "explained_variance_ratio": explained_variance_ratio,
        "cumulative_explained_variance": cumulative_explained_variance,
        "numerical_rank": numerical_rank,
        "orthogonality_error": orthogonality_error,
        "top_k": top_k,
        "top_k_variance": top_k_variance,
        "num_samples": n_samples,
        "hidden_dimension": hidden_dim,
        "status": "fitted",
    }

def save_stage_pca(dataset_name, stage_index, stage_name, pca):
    """Save PCA quantities, including explicit rank-0 skipped stages."""
    dataset_dir = OUTPUT_DIR / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    stage_path = dataset_dir / f"{stage_name}_pca.npz"

    numerical_rank = pca["numerical_rank"]
    components = pca["components"][:numerical_rank]
    singular_values = pca["singular_values"][:numerical_rank]
    explained_variance = pca["explained_variance"][:numerical_rank]
    explained_ratio = pca["explained_variance_ratio"][:numerical_rank]
    cumulative_ratio = pca["cumulative_explained_variance"][:numerical_rank]

    # Keep dominant and low-variance direction sets disjoint.
    directions_per_group = min(
        NUM_DOMINANT_DIRECTIONS,
        NUM_LOW_VARIANCE_DIRECTIONS,
        numerical_rank // 2,
    )

    dominant_indices = np.arange(directions_per_group, dtype=np.int64)
    if directions_per_group:
        low_start = numerical_rank - directions_per_group
        low_variance_indices = np.arange(
            low_start, numerical_rank, dtype=np.int64
        )
    else:
        low_variance_indices = np.empty(0, dtype=np.int64)

    np.savez_compressed(
        stage_path,
        mean=pca["mean"].astype(np.float32),
        components=components.astype(np.float32),
        singular_values=singular_values.astype(np.float64),
        explained_variance=explained_variance.astype(np.float64),
        explained_variance_ratio=explained_ratio.astype(np.float64),
        cumulative_explained_variance=cumulative_ratio.astype(np.float64),
        dominant_indices=dominant_indices,
        low_variance_indices=low_variance_indices,
        stage_index=np.asarray(stage_index),
        stage_name=np.asarray(stage_name),
        numerical_rank=np.asarray(numerical_rank),
        status=np.asarray(pca["status"]),
    )

    return {
        "dataset": dataset_name,
        "stage": stage_index,
        "stage_name": stage_name,
        "num_samples": pca["num_samples"],
        "hidden_dimension": pca["hidden_dimension"],
        "numerical_rank": numerical_rank,
        "dominant_direction_count": len(dominant_indices),
        "low_variance_direction_count": len(low_variance_indices),
        "top_10_explained_variance": pca["top_k_variance"],
        "orthogonality_max_abs_error": pca["orthogonality_error"],
        "status": pca["status"],
        "pca_file": str(stage_path),
    }

def process_dataset(dataset_name):
    input_path = INPUT_DIR / dataset_name / "train_calibration.npz"
    metadata_path = INPUT_DIR / dataset_name / "train_calibration.json"

    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing calibration file: {input_path}"
        )

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Missing calibration metadata: {metadata_path}"
        )

    print("\n" + "=" * 65)
    print(f"M6.2 PCA FITTING: {dataset_name.upper()}")
    print("=" * 65)

    with np.load(input_path, allow_pickle=False) as data:
        if "hidden_states" not in data.files:
            raise KeyError(
                f"{input_path} does not contain 'hidden_states'. "
                f"Available keys: {data.files}"
            )
        hidden_states = data["hidden_states"]

    hidden_states = validate_hidden_states(
        hidden_states,
        dataset_name,
    )

    with metadata_path.open("r", encoding="utf-8") as file:
        calibration_metadata = json.load(file)

    if int(calibration_metadata.get("num_examples_extracted", -1)) != (
        hidden_states.shape[0]
    ) and dataset_name != "conll2003":
        raise ValueError(
            f"{dataset_name}: metadata example count does not match "
            "the number of extracted CLS vectors."
        )

    stage_records = []

    for stage_index, stage_name in enumerate(STAGE_NAMES):
        print(
            f"Fitting {stage_name}: "
            f"{hidden_states.shape[0]} samples x "
            f"{hidden_states.shape[2]} dimensions"
        )

        X = hidden_states[:, stage_index, :]

        pca = fit_stage_pca(
            X,
            dataset_name,
            stage_name,
        )

        record = save_stage_pca(
            dataset_name,
            stage_index,
            stage_name,
            pca,
        )
        stage_records.append(record)

        print(
            f"  Numerical rank: {pca['numerical_rank']}/"
            f"{pca['hidden_dimension']}"
        )
        if pca["status"] == "fitted":
            print(
                f"  Top-{pca['top_k']} variance captured: "
                f"{pca['top_k_variance']:.6f}"
            )
            print(
                f"  Orthogonality max error: "
                f"{pca['orthogonality_error']:.3e}"
            )
        else:
            print(
                "  PCA skipped: this stage has zero centered variance; "
                "no data-supported principal directions exist."
            )

    summary = pd.DataFrame(stage_records)

    dataset_output = OUTPUT_DIR / dataset_name
    dataset_output.mkdir(parents=True, exist_ok=True)

    summary_path = dataset_output / "pca_validation_summary.csv"
    summary.to_csv(summary_path, index=False)

    output_metadata = {
        "experiment": "M6.2 PCA computation and validation",
        "dataset": dataset_name,
        "source_split": "train calibration only",
        "source_file": str(input_path),
        "num_calibration_vectors": int(hidden_states.shape[0]),
        "hidden_dimension": int(hidden_states.shape[2]),
        "num_stages": len(STAGE_NAMES),
        "stage_names": STAGE_NAMES,
        "method": "Feature-centered economy SVD",
        "rank_tolerance_relative_to_largest_singular_value": (
            RANK_TOLERANCE
        ),
        "dominant_direction_definition": (
            f"First {NUM_DOMINANT_DIRECTIONS} non-null PCs by descending "
            "explained variance"
        ),
        "low_variance_direction_definition": (
            "Last numerically non-null PCs; dominant and low-variance "
            "sets are kept disjoint and may contain fewer than the "
            "configured count when numerical rank is small."
        ),
        "caution": (
            "Low-variance PCs can be dominated by estimation noise. "
            "Their stability must be assessed before final scientific "
            "interpretation."
        ),
    }

    with (dataset_output / "pca_metadata.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(output_metadata, file, indent=4)

    print(f"\nSaved validation summary: {summary_path}")
    return summary


def main():
    all_summaries = []

    for dataset_name in DATASETS:
        all_summaries.append(
            process_dataset(dataset_name)
        )

    combined = pd.concat(
        all_summaries,
        ignore_index=True,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    combined_path = OUTPUT_DIR / "cross_dataset_pca_summary.csv"
    combined.to_csv(combined_path, index=False)

    print("\n" + "=" * 65)
    print("M6.2 PCA COMPUTATION AND VALIDATION COMPLETED")
    print("=" * 65)
    print(combined.to_string(index=False))
    print(f"\nCombined summary: {combined_path}")


if __name__ == "__main__":
    main()
