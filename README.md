<div align="center">


<p align="center">
  <img src="assets/TARGPoint_PointCloud_Completion.gif"
       alt="TARGPoint progressive point cloud completion"
       width="100%">
</p>

# TARGPoint: Time-Adaptive Routing-Gated Point Diffusion for 3D Point Cloud Completion

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Task](https://img.shields.io/badge/Task-3D%20Point%20Cloud%20Completion-6f42c1)](#overview)

<p align="center">
  <img src="assets/fig1.png"
       alt="TARGPoint methodology overview"
       width="100%">
</p>

</div>

## Overview

TARGPoint is a diffusion-based framework for reconstructing missing geometric structures from partial 3D point cloud observations.

This repository presents the research methodology, dataset preparation protocol, and qualitative experimental results of TARGPoint.

**Paper status:** Under review.

**Code availability:** The complete source code, training and evaluation scripts, and model checkpoints will be released following paper acceptance.


---

## Methodology

<p align="center">
  <img src="assets/TARGPoint_Research_Methodology_GitHub.gif"
       alt="TARGPoint research methodology"
       width="100%">
</p>

<p align="center">
  <em>Overview of the TARGPoint architecture and its main processing stages.</em>
</p>

---

## Dataset and Qualitative Results

<p align="center">
  <img src="assets/TARGPoint_Dataset_to_Qualitative_Results.gif"
       alt="TARGPoint dataset and qualitative point cloud completion results"
       width="100%">
</p>

<p align="center">
  <em>Dataset examples and qualitative comparisons under different missing-geometry settings.</em>
</p>

The qualitative comparisons include:

- Input partial point clouds
- SuperPC
- 3DDM
- Simba
- TARGPoint (Ours)
- Ground Truth

Three missing-geometry settings are considered:

| Setting | Missing Geometry | Retained Geometry |
|---|---:|---:|
| 25% | 25% | 75% |
| 50% | 50% | 50% |
| 75% | 75% | 25% |

---

## Dataset Preparation

TARGPoint uses complete 3D point clouds to generate controlled partial observations.

### 1. Dataset organization

Organize the complete point clouds into directories according to their object classes.

```text
data/
└── raw/
    ├── CLASS_A/
    │   ├── object_0001.xyz
    │   ├── object_0002.xyz
    │   └── ...
    ├── CLASS_B/
    │   ├── object_0001.xyz
    │   ├── object_0002.xyz
    │   └── ...
    └── ...
```

Supported input formats:

- `.txt`
- `.xyz`
- `.pts`
- `.npy`

The data loader reads XYZ coordinates from the first three columns. Additional point attributes are not used.

### 2. Generate dataset splits

Generate training, validation, and testing partitions at the original source-object level.

```bash
python scripts/make_split_manifest.py \
    --input-roots data/raw/CLASS_A data/raw/CLASS_B \
    --output data/splits/source_split.csv \
    --train 0.8 \
    --val 0.1 \
    --test 0.1 \
    --seed 42
```

The split is generated deterministically.

**Important:** All observations generated from the same original object must remain in the same partition to prevent data leakage.

Preserve the original split manifest for reproducibility.

### 3. Generate partial point clouds

Prepare the datasets with 25%, 50%, and 75% missing geometry.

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

The preparation pipeline:

1. Loads and normalizes complete point clouds to a unit sphere.
2. Generates fixed-cardinality complete targets.
3. Creates partial observations at different missing-geometry levels.
4. Resamples visible geometry to the required point count.
5. Generates structural representations using farthest point sampling (FPS).
6. Saves the corresponding partial, structural, and complete point clouds.

The structural representation is defined as:

\[
S = \operatorname{FPS}_{256}(P)
\]

where \(P\) is the observed partial point cloud.

The structural representation is generated exclusively from the partial observation.

### 4. Prepared dataset structure

```text
data/prepared/
├── remove_25/
│   ├── train/
│   ├── val/
│   └── test/
├── remove_50/
│   ├── train/
│   ├── val/
│   └── test/
├── remove_75/
│   ├── train/
│   ├── val/
│   └── test/
├── manifest.csv
└── dataset_metadata.json
```

Each prepared sample contains three corresponding representations:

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

Repeat validation for all missing-geometry settings and their corresponding splits.

---

## Installation

### Requirements

The reference development environment uses:

| Component | Version |
|---|---|
| Python | 3.10.14 |
| PyTorch | 2.5.1 |
| CUDA | 11.8 |
| NumPy | 2.2.5 |
| cuDNN | 9.1 |

The project metadata specifies Python 3.10 or newer, NumPy 1.23.5 or newer, and PyTorch 2.0.1 or newer.

Other combinations should be tested on the target hardware.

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

## Model Training

TARGPoint uses separate training runs for different missing-geometry settings.

### Reference configuration

The reference training configuration uses the following settings:

| Parameter | Value |
|---|---:|
| Partial points | 2,048 |
| Structure points | 256 |
| Output points | 2,048 |
| Diffusion steps | 400 |
| Prediction type | v-prediction |
| Noise schedule | Linear |
| Reverse variance | Posterior |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Random seed | 42 |
| EMA | Disabled |

The corresponding configuration will be provided with the complete source release as:

```text
configs/stable_vpred_2048.json
```

### 1. GPU preflight

Before starting a full training run, check the GPU training configuration.

```bash
python scripts/gpu_ab_preflight.py \
    --train-root data/prepared/remove_50/train \
    --device cuda:0 \
    --batches 30
```

### 2. Training preflight

Run a short training experiment to verify the training pipeline.

```bash
CUDA_LAUNCH_BLOCKING=1 \
python scripts/train.py \
    --config configs/stable_vpred_2048.json \
    --train-root data/prepared/remove_50/train \
    --val-root data/prepared/remove_50/val \
    --output runs/remove_50_preflight \
    --device cuda:0 \
    --epochs 1
```

### 3. Full training

Example training command for the 50% missing-geometry setting:

```bash
python scripts/train.py \
    --config configs/stable_vpred_2048.json \
    --train-root data/prepared/remove_50/train \
    --val-root data/prepared/remove_50/val \
    --output runs/remove_50 \
    --device cuda:0
```

Repeat the training procedure for all three settings:

```text
25% missing geometry  →  runs/remove_25/
50% missing geometry  →  runs/remove_50/
75% missing geometry  →  runs/remove_75/
```

Validation data should be provided for model selection.

When validation data are supplied, the best checkpoint is selected using validation loss.

### 4. Training outputs

```text
runs/
└── remove_50/
    ├── checkpoints/
    │   ├── best.pt
    │   ├── latest.pt
    │   └── epoch_0100.pt
    ├── history.jsonl
    ├── resolved_config.json
    ├── run_metadata.json
    └── training_result.json
```

---

## Model Evaluation

Evaluate the trained model using the corresponding held-out test dataset.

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

Available checkpoint selection options:

```bash
--weights raw
--weights ema
--weights auto
```

For reproducible evaluation, record the selected checkpoint weights, configuration, and random seed.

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
3. Resamples the partial observation to the required point count.
4. Generates the structural representation using FPS.
5. Performs conditional diffusion-based completion.
6. Exports the completed point cloud and associated metadata.

If normalization is required to match the training preprocessing, add:

```bash
--normalize-partial
```

When this option is used, the output remains in the normalized coordinate frame. Automatic inverse transformation to the original coordinate frame is not performed.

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

The repository will contain the following components when the complete implementation is released.

```text
TARGPoint/
├── assets/
│   ├── TARGPoint_Research_Methodology_GitHub.gif
│   └── TARGPoint_Dataset_to_Qualitative_Results.gif
│
├── configs/
│   ├── debug_smoke.json
│   └── stable_vpred_2048.json
│
├── data/
│   └── README.md
│
├── docs/
│   ├── DATA_PREPARATION.md
│   ├── EVALUATION.md
│   └── REPRODUCIBILITY.md
│
├── scripts/
│   ├── make_split_manifest.py
│   ├── prepare_dataset.py
│   ├── validate_dataset.py
│   ├── dataset_report.py
│   ├── gpu_ab_preflight.py
│   ├── train.py
│   ├── evaluate.py
│   └── infer.py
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
│       └── metrics.py
│
├── tests/
├── environment-reference.yml
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── CHANGELOG.md
└── README.md
```

---

## Reproducibility

For reproducible experiments, preserve the following materials:

1. Source-code version and commit hash.
2. Original source-object split manifest.
3. Prepared dataset manifest and metadata.
4. Model configuration.
5. Python, PyTorch, CUDA, and GPU environment information.
6. Training logs and checkpoints.
7. Evaluation configuration and random seeds.
8. Per-sample evaluation metrics.

The test set should remain separate from model and configuration selection.

---

## Code Availability

The associated research manuscript is currently under review.

The complete source implementation, training and evaluation scripts, configuration files, and additional reproducibility materials are planned for public release following paper acceptance.

The current repository presents the research methodology and qualitative results. Training datasets and model checkpoints are not included.

---

## Citation

The associated manuscript is currently under review.

Publication information and the BibTeX citation will be added following paper acceptance and public availability.

---

## License

A license has not yet been selected for this repository.

Until an open-source license is added, public visibility should not be interpreted as permission to reuse, modify, or redistribute the repository materials.
