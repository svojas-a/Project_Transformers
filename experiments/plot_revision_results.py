"""Create the four figures used by the revised main article."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULT_ROOT = ROOT_DIR / "results" / "processed" / "revision_screen"
OUTPUT_DIR = ROOT_DIR / "overleaf"
TASKS = ("sst2", "mnli", "conll2003")
METHODS = (
    "sensitivity_only",
    "confidence_only",
    "confidence_plus_sensitivity",
)
METHOD_LABELS = {
    "sensitivity_only": "Sensitivity",
    "confidence_only": "Confidence",
    "confidence_plus_sensitivity": "Combined",
}
COLORS = {
    "sensitivity_only": "#1f77b4",
    "confidence_only": "#ff7f0e",
    "confidence_plus_sensitivity": "#2ca02c",
}


def _read_csv(path, required_columns):
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    missing = set(required_columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{path} lacks columns: {sorted(missing)}")
    return frame


def plot_screen_performance(result_root, output_dir):
    metrics = _read_csv(
        result_root / "heldout_screen_metrics.csv",
        {
            "dataset",
            "method",
            "roc_auc",
            "roc_auc_ci_lower",
            "roc_auc_ci_upper",
        },
    )
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for axis, dataset in zip(axes, TASKS):
        subset = metrics[metrics["dataset"] == dataset].set_index("method")
        subset = subset.loc[list(METHODS)]
        if len(subset) != len(METHODS):
            raise ValueError(f"Missing predictor metrics for {dataset}.")
        x = np.arange(len(METHODS))
        y = subset["roc_auc"].to_numpy()
        errors = np.vstack(
            [
                y - subset["roc_auc_ci_lower"].to_numpy(),
                subset["roc_auc_ci_upper"].to_numpy() - y,
            ]
        )
        axis.errorbar(
            x,
            y,
            yerr=errors,
            fmt="o",
            capsize=3,
            color="#1f4e79",
        )
        axis.set_xticks(x, ["Gain", "Confidence", "Combined"], rotation=20)
        axis.set_title(dataset.upper())
        axis.set_ylim(0.4, 1.0)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Held-out AUROC (95% bootstrap CI)")
    figure.tight_layout()
    figure.savefig(output_dir / "screen_performance.pdf", bbox_inches="tight")
    plt.close(figure)


def plot_review_budget(result_root, output_dir):
    metrics = _read_csv(
        result_root / "heldout_screen_metrics.csv",
        {
            "dataset",
            "method",
            "reviewed_fraction",
            "capture_rate",
            "precision_at_capacity",
        },
    )
    figure, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), sharex=True)
    x = np.arange(len(TASKS))
    width = 0.24
    for method_index, method in enumerate(METHODS):
        values = (
            metrics[metrics["method"] == method].set_index("dataset").reindex(TASKS)
        )
        if values["capture_rate"].isna().any():
            raise ValueError(f"Missing review metrics for {method}.")
        offset = (method_index - 1) * width
        axes[0].bar(
            x + offset,
            values["capture_rate"],
            width,
            color=COLORS[method],
            label=METHOD_LABELS[method],
        )
        axes[1].bar(
            x + offset,
            values["precision_at_capacity"],
            width,
            color=COLORS[method],
        )
    axes[0].set_ylabel("Unstable examples captured")
    axes[1].set_ylabel("Unstable fraction of reviewed examples")
    for axis in axes:
        axis.set_xticks(x, [task.upper() for task in TASKS])
        axis.set_ylim(0, 1)
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle("Top 20% of examples ranked by predicted instability")
    figure.tight_layout()
    figure.savefig(output_dir / "screen_review_budget.pdf", bbox_inches="tight")
    plt.close(figure)


def plot_relative_gain(result_root, output_dir):
    frame = _read_csv(
        result_root / "relative_gain_p1_p3.csv",
        {
            "dataset",
            "analysis",
            "layer_index",
            "direction_type",
            "metric",
            "mean_difference",
            "difference_ci_lower",
            "difference_ci_upper",
        },
    )
    frame = frame[
        (frame["analysis"] == "P1_pretrained_vs_finetuned")
        & (frame["metric"] == "relative_gain")
        & (frame["direction_type"] == "random")
    ]
    figure, axes = plt.subplots(1, 3, figsize=(9.5, 3.1), sharey=True)
    for axis, dataset in zip(axes, TASKS):
        subset = frame[frame["dataset"] == dataset].sort_values("layer_index")
        if subset.empty:
            raise ValueError(f"Missing P1 relative gains for {dataset}.")
        x = subset["layer_index"].to_numpy() + 1
        axis.errorbar(
            x,
            subset["mean_difference"],
            yerr=np.vstack(
                [
                    subset["mean_difference"] - subset["difference_ci_lower"],
                    subset["difference_ci_upper"] - subset["mean_difference"],
                ]
            ),
            marker="o",
            capsize=2,
            color="#6a3d9a",
        )
        axis.axhline(0, color="black", linewidth=0.8, alpha=0.5)
        axis.set_title(dataset.upper())
        axis.set_xticks(range(1, 7))
        axis.set_xlabel("Transformer block")
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel(
        "Fine-tuned − pretrained relative gain\n(95% paired bootstrap CI)"
    )
    figure.tight_layout()
    figure.savefig(output_dir / "relative_gain_depth.pdf", bbox_inches="tight")
    plt.close(figure)


def plot_unstable_gain(result_root, output_dir):
    frame = _read_csv(
        result_root / "relative_gain_p1_p3.csv",
        {
            "dataset",
            "analysis",
            "layer_index",
            "metric",
            "mean_difference",
            "difference_ci_lower",
            "difference_ci_upper",
        },
    )
    frame = frame[
        (frame["analysis"] == "P3_unstable_vs_stable")
        & (frame["metric"] == "relative_gain")
    ]
    figure, axes = plt.subplots(1, 3, figsize=(9.5, 3.1), sharey=True)
    for axis, dataset in zip(axes, TASKS):
        subset = frame[frame["dataset"] == dataset].sort_values("layer_index")
        if subset.empty:
            raise ValueError(f"Missing P3 relative gains for {dataset}.")
        x = subset["layer_index"].to_numpy() + 1
        y = subset["mean_difference"].to_numpy()
        axis.errorbar(
            x,
            y,
            yerr=np.vstack(
                [
                    y - subset["difference_ci_lower"].to_numpy(),
                    subset["difference_ci_upper"].to_numpy() - y,
                ]
            ),
            marker="o",
            capsize=2,
            color="#d95f02",
        )
        axis.axhline(0, color="black", linewidth=0.8, alpha=0.5)
        axis.set_title(dataset.upper())
        axis.set_xticks(range(1, 7))
        axis.set_xlabel("Transformer block")
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Unstable − stable relative gain\n(95% stratified bootstrap CI)")
    figure.tight_layout()
    figure.savefig(output_dir / "unstable_relative_gain.pdf", bbox_inches="tight")
    plt.close(figure)


def _format_interval(estimate, lower, upper):
    return f"{estimate:.3f} [{lower:.3f}, {upper:.3f}]"


def write_result_tables(result_root, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = _read_csv(
        result_root / "heldout_screen_metrics.csv",
        {
            "dataset",
            "method",
            "roc_auc",
            "roc_auc_ci_lower",
            "roc_auc_ci_upper",
            "average_precision",
            "average_precision_ci_lower",
            "average_precision_ci_upper",
            "capture_rate",
            "precision_at_capacity",
        },
    )
    relative = _read_csv(
        result_root / "relative_gain_p1_p3.csv",
        {
            "dataset",
            "analysis",
            "layer_index",
            "direction_type",
            "metric",
            "mean_difference",
            "difference_ci_lower",
            "difference_ci_upper",
        },
    )
    runtime = _read_csv(
        result_root / "feature_runtime.csv",
        {
            "dataset",
            "confidence_forward_ms_per_example",
            "sensitivity_extraction_ms_per_example",
        },
    )

    lines = [
        r"\begin{table*}",
        r"\caption{Held-out prediction of five-seed disagreement. Values are point estimates with 95\% example-bootstrap intervals.}",
        r"\label{tab:screen}",
        r"\centering",
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"Task & Features & AUROC & Average precision\\",
        r"\colrule",
    ]
    for dataset in TASKS:
        subset = metrics[metrics["dataset"] == dataset].set_index("method")
        for method in METHODS:
            if method not in subset.index:
                raise ValueError(f"Missing {dataset}/{method} screening result.")
            row = subset.loc[method]
            lines.append(
                f"{dataset.upper()} & {METHOD_LABELS[method]} & "
                f"{_format_interval(row.roc_auc, row.roc_auc_ci_lower, row.roc_auc_ci_upper)} & "
                f"{_format_interval(row.average_precision, row.average_precision_ci_lower, row.average_precision_ci_upper)}\\\\"
            )
    lines.extend(
        [
            r"\botrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
            r"\begin{table*}",
            r"\caption{Examples captured and precision at a 20\% review capacity on held-out splits.}",
            r"\label{tab:review}",
            r"\centering",
            r"\begin{tabular}{lccc}",
            r"\toprule",
            r"Task & Sensitivity (capture/precision) & Confidence (capture/precision) & Combined (capture/precision)\\",
            r"\colrule",
        ]
    )
    for dataset in TASKS:
        subset = metrics[metrics["dataset"] == dataset].set_index("method")
        values = []
        for method in METHODS:
            row = subset.loc[method]
            values.append(f"{row.capture_rate:.3f}/{row.precision_at_capacity:.3f}")
        lines.append(f"{dataset.upper()} & " + " & ".join(values) + r"\\")
    lines.extend(
        [
            r"\botrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
            r"\begin{table*}",
            r"\caption{Relative-gain differences at block 6 and feature-extraction cost.}",
            r"\label{tab:gains-cost}",
            r"\centering",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"Task & P1: tuned $-$ pretrained & P3: unstable $-$ stable & Confidence (ms/example) & Sensitivity (ms/example)\\",
            r"\colrule",
        ]
    )
    for dataset in TASKS:
        p1 = relative[
            (relative["dataset"] == dataset)
            & (relative["analysis"] == "P1_pretrained_vs_finetuned")
            & (relative["layer_index"] == 5)
            & (relative["direction_type"] == "random")
            & (relative["metric"] == "relative_gain")
        ]
        p3 = relative[
            (relative["dataset"] == dataset)
            & (relative["analysis"] == "P3_unstable_vs_stable")
            & (relative["layer_index"] == 5)
            & (relative["metric"] == "relative_gain")
        ]
        timing = runtime[runtime["dataset"] == dataset]
        if len(p1) != 1 or len(p3) != 1 or len(timing) != 1:
            raise ValueError(f"Missing block-6 gain or runtime result for {dataset}.")
        p1_row = p1.iloc[0]
        p3_row = p3.iloc[0]
        time_row = timing.iloc[0]
        lines.append(
            f"{dataset.upper()} & "
            f"{_format_interval(p1_row.mean_difference, p1_row.difference_ci_lower, p1_row.difference_ci_upper)} & "
            f"{_format_interval(p3_row.mean_difference, p3_row.difference_ci_lower, p3_row.difference_ci_upper)} & "
            f"{time_row.confidence_forward_ms_per_example:.2f} & "
            f"{time_row.sensitivity_extraction_ms_per_example:.2f}\\\\"
        )
    lines.extend(
        [
            r"\botrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ]
    )
    (output_dir / "revision_results_tables.tex").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    norms = _read_csv(
        result_root / "activation_norms.csv",
        {
            "dataset",
            "model_variant",
            "layer_index",
            "mean_input_activation_norm",
            "sd_input_activation_norm",
            "mean_output_activation_norm",
            "sd_output_activation_norm",
        },
    )
    norm_lines = [
        r"\begin{table*}",
        r"\caption{Mean block input and output activation norms on held-out examples. Standard deviations are across example-direction observations.}",
        r"\label{tab:activation-norms}",
        r"\centering",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Task & Model & Block & Input norm & Output norm\\",
        r"\colrule",
    ]
    for dataset in TASKS:
        subset = norms[norms["dataset"] == dataset].sort_values(
            ["layer_index", "model_variant"]
        )
        if subset.empty:
            raise ValueError(f"Missing activation norm results for {dataset}.")
        for _, row in subset.iterrows():
            model_label = (
                "Pretrained"
                if row.model_variant == "pretrained"
                else "Fine-tuned (seed 42)"
            )
            norm_lines.append(
                f"{dataset.upper()} & {model_label} & {int(row.layer_index) + 1} & "
                f"{row.mean_input_activation_norm:.3f} ({row.sd_input_activation_norm:.3f}) & "
                f"{row.mean_output_activation_norm:.3f} ({row.sd_output_activation_norm:.3f})\\\\"
            )
    norm_lines.extend(
        [
            r"\botrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ]
    )
    (output_dir / "revision_supplement_tables.tex").write_text(
        "\n".join(norm_lines),
        encoding="utf-8",
    )


def run(result_root=RESULT_ROOT, output_dir=OUTPUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_screen_performance(result_root, output_dir)
    plot_review_budget(result_root, output_dir)
    plot_relative_gain(result_root, output_dir)
    plot_unstable_gain(result_root, output_dir)
    write_result_tables(result_root, output_dir)
    return [
        output_dir / "screen_performance.pdf",
        output_dir / "screen_review_budget.pdf",
        output_dir / "relative_gain_depth.pdf",
        output_dir / "unstable_relative_gain.pdf",
        output_dir / "revision_results_tables.tex",
        output_dir / "revision_supplement_tables.tex",
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Plot the held-out screening and relative-gain results."
    )
    parser.add_argument("--result-root", type=Path, default=RESULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    print("\n".join(map(str, run(args.result_root, args.output_dir))))


if __name__ == "__main__":
    main()
