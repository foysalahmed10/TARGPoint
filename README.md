
<div align="center">

# TARGPoint: Time-Adaptive Routing-Gated Point Diffusion for 3D Point Cloud Completion

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Task](https://img.shields.io/badge/Task-3D%20Point%20Cloud%20Completion-6f42c1)](#overview)

**Research Framework for Conditional 3D Point Cloud Completion**

</div>

---

## Overview

TARGPoint is a diffusion-based framework for conditional 3D point cloud completion. It investigates the reconstruction of missing geometric structures from partial 3D point cloud observations.

This repository accompanies the TARGPoint research project and presents its methodology, dataset preparation protocol, and qualitative experimental results.

**Research paper:** Currently under review.

**Code availability:** The complete source implementation, training scripts, evaluation tools, and model checkpoints are planned for public release following paper acceptance.

---

## Methodology

<p align="center">
  <img src="assets/TARGPoint_Research_Methodology_GitHub.gif"
       alt="TARGPoint methodology overview"
       width="100%">
</p>

<p align="center">
  <em>Animated overview of the TARGPoint framework.</em>
</p>

## Dataset and Qualitative Results

<p align="center">
  <img src="assets/TARGPoint_Dataset_to_Qualitative_Results.gif"
       alt="TARGPoint dataset and qualitative completion results"
       width="100%">
</p>

<p align="center">
  <em>Dataset examples and qualitative comparisons under 25%, 50%, and 75% missing-geometry settings.</em>
</p>

The qualitative comparisons include:

- Input partial point clouds
- SuperPC
- 3DDM
- Simba
- TARGPoint (Ours)
- Ground Truth

---

## Installation

### Requirements

The reference environment used for the supplied v0.3.5 implementation is:

| Component | Reference Version |
|---|---|
| Python | 3.10.14 |
| PyTorch | 2.5.1 |
| CUDA | 11.8 |
| NumPy | 2.2.5 |
| cuDNN | 9.1 |
| GPU | NVIDIA RTX 2080 |

The project metadata specifies Python >= 3.10, NumPy >= 1.23.5, and PyTorch >= 2.0.1.

Other combinations should be tested on the target hardware before running full experiments.

### Create the environment

```bash
conda env create -f environment-reference.yml
conda activate targdiff-reference

python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -r requirements-dev.txt
```

### Verify the installation

```bash
python -c "import torch, numpy; print('PyTorch:', torch.__version__); print('NumPy:', numpy.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda)"
```

For source-tree execution:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

---

## Dataset Preparation

TARGPoint uses controlled partial point cloud observations generated from complete source objects.

The supplied dataset preparation pipeline supports three missing-geometry settings:

| Setting | Missing Geometry | Retained Geometry |
|---|---:|---:|
| remove_25 | 25% | 75% |
| remove_50 | 50% | 50% |
| remove_75 | 75% | 25% |

### 1. Organize the source dataset

Place complete point cloud files into separate directories according to their object classes.

```text
data/
└── raw/
    ├── CLASS_A/
    │   ├── object_0001.xyz
    │   ├── object_0002.xyz
    │   └── ...
    │
    ├── CLASS_B/
    │   ├── object_0001.xyz
    │   ├── object_0002.xyz
    │   └── ...
    │
    └── ...
```

Supported input formats:

- `.txt`
- `.xyz`
- `.pts`
- `.npy`

The current loader reads XYZ coordinates from the first three columns. Additional point attributes are not used.

### 2. Generate source-level dataset splits

Create training, validation, and testing partitions before generating partial observations.

```bash
python scripts/make_split_manifest.py \
    --input-roots data/raw/CLASS_A data/raw/CLASS_B \
    --output data/splits/source_split.csv \
    --train 0.8 \
    --val 0.1 \
    --test 0.1 \
    --seed 42
```

The split is generated deterministically at the original source-object level.

**Important:** All generated views from the same original object must remain in the same partition to prevent data leakage between training, validation, and testing.

For reproducibility, preserve and reuse the original split manifest.

### 3. Generate controlled missingness datasets

```bash
python scripts/prepare_dataset.py \
    --split-manifest data/splits/source_split.csv \
    --output-root data/prepared \
    --remove-ratios 0.25 0.50 0.75 \
    --full-points 2048 \
    --partial-points 2048 \
    --structure-points 256 \
    --views-per-ratio 1 \
    --sampler fps \
    --structure-source partial \
    --seed 42
```

The preparation pipeline performs the following operations:

1. Loads and normalizes the complete source point cloud to a unit sphere.
2. Generates a fixed-cardinality complete target.
3. Creates directional partial observations at the specified missingness levels.
4. Resamples the visible geometry to the required point count.
5. Generates a structural representation using farthest point sampling (FPS).
6. Saves the matched partial, structural, and complete point clouds.

The main deployable structural representation is:

\[
S = \operatorname{FPS}_{256}(P)
\]

where \(P\) is the observed partial point cloud.

The structural representation is derived from the partial observation, not from the complete target.

### 4. Prepared dataset structure

```text
data/prepared/
│
├── remove_25/
│   ├── train/
│   │   └── CLASS_A/
│   │       ├── partial/
│   │       ├── structure/
│   │       └── full/
│   ├── val/
│   └── test/
│
├── remove_50/
│   ├── train/
│   ├── val/
│   └── test/
│
├── remove_75/
│   ├── train/
│   ├── val/
│   └── test/
│
├── manifest.csv
└── dataset_metadata.json
```

Each prepared sample contains three corresponding point clouds:

| Representation | Points | Description |
|---|---:|---|
| Partial (P) | 2,048 | Observed partial geometry |
| Structure (S) | 256 | FPS-sampled structural representation |
| Full (X₀) | 2,048 | Complete reference geometry |

### 5. Validate the prepared dataset

```bash
python scripts/validate_dataset.py \
    --data-root data/prepared/remove_50/train \
    --manifest data/prepared/manifest.csv \
    --require-main-method \
    --require-structure-subset \
    --output-json data/prepared/validation_report.json
```

Generate a dataset summary:

```bash
python scripts/dataset_report.py \
    --manifest data/prepared/manifest.csv \
    --require-main-method \
    --output data/prepared/dataset_report.json
```

Repeat validation for all missingness levels and their respective splits.

---

## Model Training

The supplied v0.3.5 implementation provides severity-specific training. Separate model runs are used for the different missing-geometry settings.

### Reference configuration

The stability-first reference configuration is:

```text
configs/v035_stable_vpred_2048.json
```

Its main settings are:

| Parameter | Value |
|---|---:|
| Partial points | 2,048 |
| Structure points | 256 |
| Output points | 2,048 |
| Diffusion steps | 400 |
| Prediction type | v-prediction |
| Noise schedule | Linear |
| Reverse variance | Posterior |
| Training epochs | 1,500 |
| Batch size | 8 |
| Learning rate | 0.0001 |
| Optimizer weight decay | 0.0001 |
| Random seed | 42 |
| EMA | Disabled |

This is the recommended stability-first configuration in the supplied v0.3.5 source package. It should not be interpreted as independent proof that the final manuscript results have been reproduced.

### 1. GPU preflight

Before starting a full training run, perform the GPU A/B preflight:

```bash
python scripts/gpu_ab_preflight.py \
    --train-root data/prepared/remove_50/train \
    --device cuda:0 \
    --batches 30
```

The preflight compares the historical legacy control and the stability-first v-prediction branch in separate CUDA processes.

Proceed to training only after checking the preflight results.

### 2. One-epoch training preflight

```bash
CUDA_LAUNCH_BLOCKING=1 \
python scripts/train.py \
    --config configs/v035_stable_vpred_2048.json \
    --train-root data/prepared/remove_50/train \
    --val-root data/prepared/remove_50/val \
    --output runs/remove_50_preflight \
    --device cuda:0 \
    --epochs 1
```

This short run checks the training path before committing to a long experiment.

### 3. Full model training

Example training command for the 50% missing-geometry setting:

```bash
python scripts/train.py \
    --config configs/v035_stable_vpred_2048.json \
    --train-root data/prepared/remove_50/train \
    --val-root data/prepared/remove_50/val \
    --output runs/remove_50 \
    --device cuda:0
```

The reference configuration specifies 1,500 training epochs and a batch size of 8.

Repeat the training procedure independently for:

```text
25% missing geometry  →  runs/remove_25/
50% missing geometry  →  runs/remove_50/
75% missing geometry  →  runs/remove_75/
```

A validation dataset should always be supplied through `--val-root` for publication-oriented training.

When validation data are provided, `best.pt` is selected using validation loss. Without `--val-root`, checkpoint selection falls back to training loss.

### 4. Training outputs

```text
runs/
└── remove_50/
    ├── checkpoints/
    │   ├── best.pt
    │   ├── latest.pt
    │   └── epoch_0100.pt
    │
    ├── history.jsonl
    ├── resolved_config.json
    ├── run_metadata.json
    └── training_result.json
```

---

## Model Evaluation

Evaluate the trained checkpoint using the corresponding held-out test dataset.

### Evaluation command

```bash
python scripts/evaluate.py \
    --checkpoint runs/remove_50/checkpoints/best.pt \
    --data-root data/prepared/remove_50/test \
    --output evaluations/remove_50 \
    --device cuda:0 \
    --weights raw \
    --seed 42 \
    --repeats 1 \
    --f-threshold 0.02 \
    --cd-scale 10000
```

The evaluation uses the complete 400-step ancestral reverse-diffusion process.

### Evaluation metrics

The implementation reports:

- Chamfer Distance L1 (CD-L1)
- Chamfer Distance L2 (CD-L2)
- Precision
- Recall
- F-score

CD-L1 uses symmetric unsquared Euclidean nearest-neighbor distance.

CD-L2 uses symmetric squared Euclidean nearest-neighbor distance.

The F-score is calculated using the specified distance threshold.

The `--cd-scale` argument changes the displayed CD-L2 scale only. The raw CD-L2 metric is also preserved.

### Evaluation outputs

```text
evaluations/
└── remove_50/
    ├── summary.json
    └── per_sample.csv
```

To export individual completed point clouds, add:

```bash
--save-predictions
```

The evaluator also supports:

```bash
--weights raw
--weights ema
--weights auto
```

For reproducible paper reporting, explicitly record the selected weight set and evaluation configuration.

---

## Inference

TARGPoint accepts a partial point cloud and generates a completed point cloud using a trained checkpoint.

### Inference command

```bash
python scripts/infer.py \
    --checkpoint runs/remove_50/checkpoints/best.pt \
    --partial path/to/partial_cloud.xyz \
    --output outputs/completed_cloud.txt \
    --device cuda:0 \
    --weights raw \
    --seed 1234
```

The inference pipeline:

1. Loads the partial point cloud.
2. Applies optional normalization when requested.
3. Resamples the partial observation to the model's required point count.
4. Generates the structural representation using FPS.
5. Performs conditional diffusion-based completion.
6. Exports the completed point cloud and associated metadata.

If normalization is required to match the training preprocessing, add:

```bash
--normalize-partial
```

The output remains in the normalized coordinate frame when this option is used. Automatic inverse transformation to the original coordinate frame is not performed.

### Inference outputs

```text
outputs/
├── completed_cloud.txt
├── completed_cloud_prepared_partial.txt
├── completed_cloud_structure_fps256.txt
└── completed_cloud_metadata.json
```

---

## Testing

Run the automated test suite:

```bash
python -m pytest -q
```

Check Python source compilation:

```bash
python -m compileall -q src scripts tests
```

---

## Repository Structure

The planned full repository structure after the source-code release is:

```text
TARGPoint/
│
├── assets/
│   ├── TARGPoint_Research_Methodology_GitHub.gif
│   └── TARGPoint_Dataset_to_Qualitative_Results.gif
│
├── configs/
│   ├── debug_smoke.json
│   ├── paper_controlled_2048.json
│   └── v035_stable_vpred_2048.json
│
├── docs/
│   ├── DATA_PREPARATION.md
│   ├── EVALUATION.md
│   ├── REPRODUCIBILITY.md
│   └── ...
│
├── scripts/
│   ├── make_split_manifest.py
│   ├── prepare_dataset.py
│   ├── validate_dataset.py
│   ├── dataset_report.py
│   ├── gpu_ab_preflight.py
│   ├── train.py
│   ├── evaluate.py
│   ├── infer.py
│   └── ...
│
├── src/
│   └── targdiff/
│       ├── data/
│       ├── models/
│       ├── utils/
│       ├── config.py
│       ├── diffusion.py
│       ├── engine.py
│       ├── evaluation.py
│       ├── losses.py
│       ├── metrics.py
│       └── ...
│
├── tests/
│
├── environment-reference.yml
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── CHANGELOG.md
└── README.md
```

**Implementation note:** The supplied v0.3.5 source package currently uses `targdiff` as its internal Python package name. This name is retained in the documented source layout.

---

## Reproducibility

For reproducible experiments, preserve the following materials together:

1. Source-code version and commit hash.
2. Original source-object split manifest.
3. Prepared dataset manifest and metadata.
4. Resolved model configuration.
5. Python, PyTorch, CUDA, and GPU environment information.
6. Training logs and checkpoints.
7. Evaluation configuration and random seeds.
8. Per-sample evaluation metrics.

The test set must remain untouched during model and configuration selection.

The supplied v0.3.5 release-preparation package does not independently establish reproduction of all final manuscript table values. Scientific results should be reported only from verified, frozen code, configuration, dataset, and checkpoint states.

---

## Code Availability

The manuscript is currently under review.

The complete source implementation, training and evaluation scripts, configuration files, and additional reproducibility materials are planned for public release following paper acceptance.

The current repository presentation does not include the training datasets or model checkpoints.

---

## Citation

The associated manuscript is currently under review.

Publication details and the final BibTeX citation will be added following paper acceptance and public availability.

---

## License

A license has not yet been selected for this repository.

Until an open-source license is added, public visibility should not be interpreted as permission to reuse, modify, or redistribute the source materials.
