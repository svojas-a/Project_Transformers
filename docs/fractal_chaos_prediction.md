# Fractal and chaos-pattern analysis

## What this experiment does

M11 adds a finite-sample representation-complexity analysis and an exploratory
fragility predictor. It reuses the cached M8 representations, M8 Jacobian
summaries, and M9 predictions; it does not fine-tune models or re-extract
representations.

Run it from the repository root with:

```bash
python -m experiments.run_m11_fractal_chaos_prediction
```

The run uses CPU-based PCA, nearest-neighbor searches, and logistic regression.
No GPU is needed. It completed locally from the cached 500-example samples.

## Fractal measurement

### Method

The hidden states are treated as point clouds, one per model, dataset split,
and representation stage. Full 768-dimensional box counting is not defensible
with only 500 sequence examples: the number of occupied cells would quickly be
limited by the sample count. M11 therefore estimates a **2D PCA-projected
box-counting slope**:

1. Project each stage's representation vectors onto its first two principal
   components.
2. Scale each non-constant projected coordinate to the unit interval.
3. Count occupied grid cells for dyadic grid sizes from 2 through 256.
4. Fit `log(occupied cells)` against `log(grid size)` only where at least four
   cells and no more than 80% of the sample are occupied; require at least three
   scales for an estimate.

The slope is a descriptive estimate for the sampled 2D projection, not the
intrinsic fractal dimension of the original hidden-state space and not evidence
of chaotic dynamics. Each row also records its fit quality and usable scales.
For CoNLL-2003, token representations are mean-pooled within each sentence so
the analysis uses one vector per each of the 500 examples. This differs from
the existing token-level geometry analysis.

### Results

There are 112 dataset/split/model/stage rows. 100 produced estimates; the
remaining 12 were constant embedding-stage CLS vectors in SST-2 and MNLI.
Across the 100 fits, the median R-squared is 0.984 (minimum 0.927), with 5–8
usable scales. High linear fit within this restricted scale window is not proof
of a genuine scale-invariant fractal.

Final-transformer-layer projected slopes:

| Dataset split | Pretrained | Fine-tuned mean ± seed SD | Change |
|---|---:|---:|---:|
| SST-2 validation | 1.570 | 1.046 ± 0.006 | -0.524 |
| MNLI matched | 1.518 | 0.974 ± 0.057 | -0.544 |
| MNLI mismatched | 1.575 | 0.920 ± 0.051 | -0.655 |
| CoNLL-2003 validation | 1.289 | 1.068 ± 0.013 | -0.221 |

These are exploratory projected estimates; no inferential claim is made from
the three fine-tuning seeds. The embedding stage is not estimable for the
sequence-classification CLS vectors because it is constant across examples.

M11 also checks rank associations between projected slopes and the existing
mean directional Jacobian gains. The Spearman correlations are positive for
SST-2 (0.589–0.720) and MNLI matched (0.362–0.630), and smaller for CoNLL-2003
(0.151–0.240). Each correlation pools 20–24 repeated model/layer observations.
These observations are not independent; the correlations are descriptive and
do not establish that fractal structure causes sensitivity.

## Chaos-pattern prediction experiment

### Target and features

The available M9 files contain unperturbed predictions for fine-tuning seeds
42, 43, and 44. For each example, the target is **seed disagreement**: positive
if any of the three outputs differs from the others. For CoNLL-2003, outputs
are compared as aligned sentence-level tag sequences.

This is an instability proxy, not a direct measurement of an output flip
caused by an activation perturbation. Sensitivity features are per-example
Jacobian gains aggregated by layer and perturbation direction, including
between-seed variation. The second feature set adds per-example local intrinsic
dimension estimates (k-neighbor distance-ratio estimates, `k=10`). These are
related to local dimensionality, but are not the global PCA box-count slopes.

Evaluation is stratified five-fold out-of-fold prediction over the existing
500-example validation sample for each task. Examples are held out by index.
The predictor is a fixed, standardized, median-imputed, class-balanced logistic
regression (`C=0.1`); there is no hyperparameter search. For each fold, local
dimensions for held-out examples are calculated against training examples only.
This avoids using held-out examples as their own neighborhood reference.

### Results

| Task | Seed-disagreement rate | Sensitivity-only ROC-AUC / AP | Plus local dimension ROC-AUC / AP |
|---|---:|---:|---:|
| SST-2 | 7.2% (36/500) | 0.976 / 0.710 | 0.976 / 0.717 |
| MNLI matched | 17.0% (85/500) | 0.895 / 0.601 | 0.896 / 0.602 |
| CoNLL-2003 | 8.2% (41/500) | 0.903 / 0.414 | 0.889 / 0.399 |

The majority baseline has ROC-AUC 0.500 and average precision equal to the
positive rate. With imbalanced targets, accuracy alone is misleading.

A paired 2,000-resample bootstrap over the out-of-fold predictions gives the
following change when local dimension is added (95% intervals):

| Task | ROC-AUC change | Average-precision change |
|---|---:|---:|
| SST-2 | +0.001 [-0.003, +0.005] | +0.007 [-0.022, +0.036] |
| MNLI matched | +0.001 [-0.009, +0.011] | +0.001 [-0.029, +0.029] |
| CoNLL-2003 | -0.014 [-0.048, +0.011] | -0.015 [-0.110, +0.056] |

All intervals include zero. On these data, the added local-dimension features
do not show a reliable improvement over sensitivity features alone. The
bootstrap resamples examples, so its intervals do not include model-fitting or
cross-validation-split uncertainty. MNLI mismatched has fractal estimates but
is excluded from this supervised comparison because no matching
example-level Jacobian sensitivity table is available for that split.

The sensitivity features include measurements from all three fine-tuned seeds.
Thus, this experiment evaluates an offline screening signal when those
measurements are available; it does not show that a single model can detect
its own instability without running sensitivity analysis.

## Mapping existing patterns to possible use

| Observed pattern | Measurement in this project | Potential use | Evidence status |
|---|---|---|---|
| Direction-dependent response | Per-example gains for dominant, low-variance, and random directions | Highlight layers/directions where an internal disturbance is amplified | Measured in prior M8 work; a screening cue, not an intervention guarantee |
| Scale-dependent/nonlinear response | Difference between Jacobian and finite-difference estimates across perturbation sizes | Flag where a first-order estimate may not describe larger disturbances | Prior validation found closer agreement at small scales and larger deviations at larger scales |
| Layer dependence | Per-layer gains and representation geometry | Prioritize layers for robustness testing or monitoring | Layer variation is measured; mitigation benefit has not been tested |
| Fine-tuning changes | Paired pretrained-versus-seed geometry and sensitivity | Compare model versions and identify changed sensitivity profiles | Differences are measured; results are task- and seed-dependent |
| Geometry/sensitivity association | M11 projected-slope correlations plus existing M10 controls | Generate hypotheses about which representation changes co-vary with sensitivity | Exploratory; correlations weaken under some layer/seed controls and are not causal |
| Prediction instability | Five-fold prediction of three-seed output disagreement from sensitivity features | Flag examples for additional checks when multiple model runs are available | Initial held-out-sample evidence only; not validated on an independent dataset or direct perturbation outcomes |
| Added dimension information | Local intrinsic dimension added to the sensitivity predictor | Test whether a per-example geometry statistic improves screening | No reliable lift in these results; projected box-count slopes are cohort-level, so they were not used as per-example features |

The current work is chaos-inspired sensitivity analysis, not a demonstration
that DistilBERT is a chaotic dynamical system. It does not estimate Lyapunov
exponents or attractors. Nor does it measure fairness or demonstrate bias
reduction.

## Outputs

Processed tables and run metadata are written to
`results/processed/m11_fractal_chaos_prediction/`:

- `box_counting_dimension.csv` and `box_counting_scales.csv`
- `fractal_sensitivity_associations.csv`
- `local_intrinsic_dimensions.csv`
- `fragility_prediction_metrics.csv`
- `fragility_oof_predictions.csv`
- `local_dimension_increment.csv`
- `run_summary.json`

Figures are written to `results/figures/fractal_chaos_prediction/`:

- `fractal_box_counting_dimension.png`
- `fragility_prediction_metrics.png`

## Method references

- Grassberger, P. & Procaccia, I. (1983). “Measuring the strangeness of
  strange attractors.” *Physica D: Nonlinear Phenomena*, 9(1–2), 189–208.
  https://doi.org/10.1016/0167-2789(83)90298-1
- Levina, E. & Bickel, P. J. (2005). “Maximum likelihood estimation of
  intrinsic dimension.” *Advances in Neural Information Processing Systems
  17*, 777–784.
- Facco, E., d’Errico, M., Rodriguez, A. & Laio, A. (2017). “Estimating the
  intrinsic dimension of datasets by a minimal neighborhood information.”
  *Scientific Reports*, 7, 12140.
  https://doi.org/10.1038/s41598-017-11873-y
