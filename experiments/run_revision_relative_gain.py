"""Reassess depth effects and unstable-input gains on held-out splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from statistics.revision_screening import build_disagreement_targets


ROOT_DIR = Path(__file__).resolve().parents[1]
SENSITIVITY_ROOT = (
    ROOT_DIR / "results" / "processed" / "revision_jacobian" / "sample_500_dirs_20"
)
EVALUATION_ROOT = ROOT_DIR / "results" / "processed" / "revision_evaluation"
OUTPUT_PATH = (
    ROOT_DIR / "results" / "processed" / "revision_screen" / "relative_gain_p1_p3.csv"
)
NORM_OUTPUT_PATH = OUTPUT_PATH.parent / "activation_norms.csv"
SPLITS = {
    "sst2": "test",
    "mnli": "validation_mismatched",
    "conll2003": "test",
}
SEEDS = (42, 43, 44, 45, 46)
METRICS = ("directional_gain", "relative_gain")


def _read_target(dataset, split, evaluation_root):
    maps = {}
    for seed in SEEDS:
        path = evaluation_root / dataset / split / f"seed_{seed}" / "predictions.json"
        if not path.exists():
            raise FileNotFoundError(path)
        result = json.loads(path.read_text(encoding="utf-8"))
        indices = result.get("example_indices")
        predictions = result.get("predictions")
        if (
            not isinstance(indices, list)
            or not isinstance(predictions, list)
            or len(indices) != len(predictions)
            or len(set(indices)) != len(indices)
        ):
            raise ValueError(f"Malformed or misaligned predictions in {path}")
        maps[f"seed_{seed}"] = dict(zip(indices, predictions))
    return build_disagreement_targets(maps)


def _mean_ci(values, n_bootstrap, rng):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError("Cannot bootstrap an empty sample.")
    samples = np.empty(n_bootstrap, dtype=float)
    for index in range(n_bootstrap):
        samples[index] = rng.choice(values, size=values.size, replace=True).mean()
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def _analyze_p1(frame, dataset, split, n_bootstrap, random_state):
    common = ["example_index", "layer_index", "direction_type"]
    rows = []
    rng = np.random.default_rng(random_state)
    grouped = (
        frame[frame["model_variant"].isin(["pretrained", "seed_42"])]
        .groupby(
            common + ["model_variant"],
            as_index=False,
        )[list(METRICS)]
        .mean()
    )

    for (layer, direction_type), group in grouped.groupby(
        ["layer_index", "direction_type"],
        sort=True,
    ):
        wide = group.pivot(
            index="example_index",
            columns="model_variant",
            values=list(METRICS),
        ).dropna()
        if not {"pretrained", "seed_42"}.issubset(wide.columns.get_level_values(1)):
            continue
        for metric in METRICS:
            baseline = wide[(metric, "pretrained")].to_numpy(dtype=float)
            tuned = wide[(metric, "seed_42")].to_numpy(dtype=float)
            delta = tuned - baseline
            lower, upper = _mean_ci(delta, n_bootstrap, rng)
            rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "analysis": "P1_pretrained_vs_finetuned",
                    "layer_index": int(layer),
                    "direction_type": direction_type,
                    "metric": metric,
                    "n_examples": int(len(delta)),
                    "mean_pretrained": float(np.mean(baseline)),
                    "mean_seed_42": float(np.mean(tuned)),
                    "mean_difference": float(np.mean(delta)),
                    "difference_ci_lower": lower,
                    "difference_ci_upper": upper,
                }
            )
    return rows


def _analyze_p3(frame, target, dataset, split, n_bootstrap, random_state):
    fine_tuned = frame[frame["model_variant"] == "seed_42"]
    grouped = (
        fine_tuned.groupby(
            ["example_index", "layer_index"],
            as_index=False,
        )[list(METRICS)]
        .mean()
        .set_index("example_index")
    )
    if set(grouped.index) != set(target.index):
        raise ValueError("Held-out sensitivity and prediction indices differ.")
    grouped["unstable"] = target.loc[grouped.index].astype(int)
    rows = []
    rng = np.random.default_rng(random_state)

    for layer, group in grouped.groupby("layer_index", sort=True):
        unstable = group[group["unstable"] == 1]
        stable = group[group["unstable"] == 0]
        if len(unstable) < 2 or len(stable) < 2:
            raise ValueError(
                f"{dataset}/{split}/layer_{layer}: at least two examples "
                "per target class are required."
            )
        for metric in METRICS:
            unstable_values = unstable[metric].to_numpy(dtype=float)
            stable_values = stable[metric].to_numpy(dtype=float)
            differences = np.empty(n_bootstrap, dtype=float)
            for index in range(n_bootstrap):
                differences[index] = (
                    rng.choice(
                        unstable_values,
                        size=unstable_values.size,
                        replace=True,
                    ).mean()
                    - rng.choice(
                        stable_values,
                        size=stable_values.size,
                        replace=True,
                    ).mean()
                )
            pooled_variance = (
                (len(unstable_values) - 1) * np.var(unstable_values, ddof=1)
                + (len(stable_values) - 1) * np.var(stable_values, ddof=1)
            ) / (len(unstable_values) + len(stable_values) - 2)
            delta = float(unstable_values.mean() - stable_values.mean())
            rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "analysis": "P3_unstable_vs_stable",
                    "layer_index": int(layer),
                    "direction_type": "all",
                    "metric": metric,
                    "n_unstable": int(len(unstable_values)),
                    "n_stable": int(len(stable_values)),
                    "mean_unstable": float(unstable_values.mean()),
                    "mean_stable": float(stable_values.mean()),
                    "mean_difference": delta,
                    "difference_ci_lower": float(np.percentile(differences, 2.5)),
                    "difference_ci_upper": float(np.percentile(differences, 97.5)),
                    "standardized_difference": (
                        delta / np.sqrt(pooled_variance)
                        if pooled_variance > 0
                        else float("nan")
                    ),
                }
            )
    return rows


def _summarize_activation_norms(frame, dataset, split):
    norms = frame.groupby(
        ["model_variant", "layer_index"],
        as_index=False,
    ).agg(
        n_examples=("example_index", "nunique"),
        n_direction_observations=("input_activation_norm", "count"),
        mean_input_activation_norm=("input_activation_norm", "mean"),
        sd_input_activation_norm=("input_activation_norm", "std"),
        mean_output_activation_norm=("output_activation_norm", "mean"),
        sd_output_activation_norm=("output_activation_norm", "std"),
    )
    norms.insert(0, "dataset", dataset)
    norms.insert(1, "split", split)
    return norms


def run(
    datasets=tuple(SPLITS),
    sensitivity_root=SENSITIVITY_ROOT,
    evaluation_root=EVALUATION_ROOT,
    output_path=OUTPUT_PATH,
    n_bootstrap=2000,
    random_state=42,
):
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100.")
    rows = []
    norm_frames = []
    for dataset in datasets:
        split = SPLITS[dataset]
        path = sensitivity_root / dataset / "seed_42" / "per_direction_metrics.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        needed = {
            "model_variant",
            "example_index",
            "layer_index",
            "direction_type",
            *METRICS,
            "input_activation_norm",
            "output_activation_norm",
        }
        missing = needed - set(frame.columns)
        if missing:
            raise ValueError(f"{path} lacks relative-gain columns: {sorted(missing)}")
        if frame["split"].nunique() != 1 or frame["split"].iloc[0] != split:
            raise ValueError(f"{path} does not contain the expected {split} split.")
        if not np.isfinite(frame[list(METRICS)].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite gain values in {path}")

        target = _read_target(dataset, split, evaluation_root)
        rows.extend(
            _analyze_p1(
                frame,
                dataset,
                split,
                n_bootstrap,
                random_state,
            )
        )
        rows.extend(
            _analyze_p3(
                frame,
                target,
                dataset,
                split,
                n_bootstrap,
                random_state,
            )
        )
        norm_frames.append(_summarize_activation_norms(frame, dataset, split))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(output_path, index=False)
    pd.concat(norm_frames, ignore_index=True).to_csv(
        output_path.parent / NORM_OUTPUT_PATH.name,
        index=False,
    )
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Bootstrap held-out P1 and P3 gain comparisons."
    )
    parser.add_argument(
        "--datasets", nargs="+", choices=tuple(SPLITS), default=list(SPLITS)
    )
    parser.add_argument("--sensitivity-root", type=Path, default=SENSITIVITY_ROOT)
    parser.add_argument("--evaluation-root", type=Path, default=EVALUATION_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    results = run(
        datasets=args.datasets,
        sensitivity_root=args.sensitivity_root,
        evaluation_root=args.evaluation_root,
        output_path=args.output,
        n_bootstrap=args.n_bootstrap,
        random_state=args.random_state,
    )
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
