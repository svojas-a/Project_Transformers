# Peer-review revision experiment protocol

## Design

The primary screen uses directional gains from seed 42 only. The screening
target is non-unanimity among seeds 42--46, derived from predictions without
using task labels. Calibration examples and held-out examples are separate
dataset splits:

| Task | Calibration | Held out |
|---|---|---|
| SST-2 | validation | test |
| MNLI | validation_matched | validation_mismatched |
| CoNLL-2003 | validation | test |

The model checkpoints are selected using their task validation split. The
held-out split is not used for checkpoint selection, fitting the screening
classifier, choosing features, or setting a decision threshold. SST-2 test
labels may be hidden; that does not prevent construction of the
seed-disagreement target from model predictions.

The primary predictor is class-balanced logistic regression (`C=0.1`).
Median imputation, standardization, and coefficient fitting use calibration
examples only. The three compared feature sets are single-model sensitivity,
max-softmax/logit-margin/entropy, and their combination. AUROC and average
precision receive paired example-bootstrap intervals and paired differences.
Review-at-20%-capacity metrics are calculated from test predictions.

For CoNLL-2003, prediction disagreement is evaluated per sentence. Confidence
scores are means over first-subtoken positions, matching the sentence-level
target. The Jacobian sensitivity analysis also uses first-subtoken positions;
SST-2 and MNLI use `[CLS]` only.

## Run order

1. (Deferred in the current revision pass due to compute cost.) Train seeds 45
   and 46 with the original training settings. Retain the
   resulting checkpoints and metadata under `results/processed/m8_finetuning`.
2. Run `experiments.run_revision_evaluation` for all five seeds. It writes
   aligned predictions, per-example confidence scores, and forward-pass
   timing to `results/processed/revision_evaluation`.
3. Use the existing seed-42 validation sensitivity files as calibration
   features. Run the M8.4 sensitivity extractor on the held-out split for the
   pretrained model and seed 42, with `--relative-gain`, writing to
   `results/processed/revision_jacobian`.
4. Run `experiments.run_revision_screen` to fit on calibration examples and
   evaluate the frozen screens on held-out examples.
5. Run `experiments.run_revision_relative_gain` for held-out P1 and P3
   comparisons.
6. Run `experiments.plot_revision_results` to generate the four revised
   article figures in `overleaf/`.

The scripts stop with explicit missing-file or index-alignment errors rather
than falling back to the original three-seed validation results.

## Generated result files

- `revision_evaluation/run_summary.csv`: per-split inference time and sample
  counts.
- `revision_screen/heldout_screen_metrics.csv`: held-out predictor metrics
  and bootstrap intervals.
- `revision_screen/heldout_screen_predictions.csv`: per-example held-out
  scores and targets.
- `revision_screen/paired_metric_differences.csv`: paired AUROC and
  average-precision differences with bootstrap intervals.
- `revision_screen/seed_count_stability.csv`: disagreement prevalence and
  set overlap across seed counts.
- `revision_screen/feature_runtime.csv`: measured forward and sensitivity
  extraction time per example.
- `revision_screen/relative_gain_p1_p3.csv`: held-out absolute/relative gain
  comparisons for P1 and P3.
- `revision_screen/activation_norms.csv`: block input/output norms for
  pretrained and seed-42 models.
- `overleaf/revision_results_tables.tex` and
  `overleaf/revision_supplement_tables.tex`: generated manuscript tables,
  including per-block activation norms for the supplement.

Generated checkpoints and result data are local artifacts, not source files.
The repository license remains a project-owner decision. Until the deferred
steps have completed, do not report the planned five-seed held-out metrics or
fill the generated manuscript tables with earlier validation results.
