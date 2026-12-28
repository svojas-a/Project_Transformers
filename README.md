# Project Transformers

## Overview

This repository contains the implementation for the Project Transformers research project.

The repository is organized into modular phases, allowing different team members to work independently while maintaining a consistent development environment.

---

## Repository Structure

```
configs/
data/
docs/
notebooks/
scripts/
src/
tests/
.github/workflows/
```

---

## Environment Setup

### Clone the repository

```bash
git clone <repository-url>
cd Project_Transformers
```

### Create the environment

If using Conda:

```bash
conda activate mlenv
```

or create one if needed:

```bash
conda create -n mlenv python=3.10
conda activate mlenv
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running Tests

```bash
pytest
```

---

## Fractal and Chaos-Pattern Analysis

The M11 experiment reuses cached representations and sensitivity results to
estimate projected box-counting slopes and evaluate an exploratory
seed-disagreement predictor. See [the methods and results note](docs/fractal_chaos_prediction.md).

```bash
python -m experiments.run_m11_fractal_chaos_prediction
```

The analysis runs on CPU and does not require model retraining or a GPU.

## Peer-review revision experiments

The revision pipeline separates calibration from held-out evaluation. It uses
validation / validation-matched examples for calibration and SST-2 test,
MNLI validation-mismatched, and CoNLL-2003 test examples for evaluation. The
test-set target is seed disagreement, not task-label accuracy.

On Apple Silicon, use the `mlenv` environment and `--device mps`. Fine-tune
two additional seeds with the same settings as the original runs:

```bash
python -m models.finetune --dataset all --seeds 45 46 \
  --epochs 3 --batch-size 4 --learning-rate 2e-5 \
  --weight-decay 0.01 --warmup-ratio 0.1 --device mps
```

The additional-seed training and held-out extraction were intentionally
deferred in the current revision pass to avoid a long GPU/CPU run. The paper
therefore has no new held-out result claims yet; run the commands only when
compute time is available.

Extract predictions and confidence baselines, then sensitivity on each
held-out split:

```bash
python -m experiments.run_revision_evaluation --device mps
python -m experiments.run_m8_4_finetuned_jacobian --datasets sst2 \
  --seeds 42 --split test --max-samples 500 --num-directions 20 \
  --sample-seed 42 --relative-gain --device mps \
  --output-root results/processed/revision_jacobian
python -m experiments.run_m8_4_finetuned_jacobian --datasets mnli \
  --seeds 42 --split validation_mismatched --max-samples 500 \
  --num-directions 20 --sample-seed 42 --relative-gain --device mps \
  --output-root results/processed/revision_jacobian
python -m experiments.run_m8_4_finetuned_jacobian --datasets conll2003 \
  --seeds 42 --split test --max-samples 500 --num-directions 20 \
  --sample-seed 42 --relative-gain --device mps \
  --output-root results/processed/revision_jacobian
python -m experiments.run_revision_screen
python -m experiments.run_revision_relative_gain
python -m experiments.plot_revision_results
```

See [the revision experiment protocol](docs/revision_experiments.md) for
inputs, output files, and the calibration/test boundary. Model checkpoints
and generated results are not committed by these commands.

---

## Formatting

```bash
black .
```

---

## Linting

```bash
ruff check .
```

---

## Branching Strategy

- Never push directly to `main`
- Create feature branches
- Open Pull Requests for review
- CI must pass before merging

Example branch:

```
feat/m0-repo-setup
```

---

## Contributors

Project Transformers Team