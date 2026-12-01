<div align="center">

# TARGPoint: Time-Adaptive Routing-Gated Point Diffusion for 3D Point Cloud Completion

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

**A diffusion-based framework for conditional 3D point cloud completion.**

</div>

<p align="center">
  <img src="assets/TARGPoint_PointCloud_Completion.gif" alt="Illustration of progressive point cloud completion" width="100%">
</p>
<p align="center"><em>Conceptual illustration of point cloud completion.</em></p>

## Overview

TARGPoint reconstructs missing geometry from partial point cloud observations using time-adaptive routing of complementary geometric representations.

The manuscript is under review. This repository currently provides visualizations, dataset preparation, validation, and standalone evaluation utilities. The full model implementation and training and inference scripts are planned for release after acceptance.

## Methodology

<p align="center">
  <img src="assets/TARGPoint_Methodology_Overview.png" alt="TARGPoint methodology" width="100%">
</p>

<p align="center">
  <img src="assets/TARGPoint_Research_Methodology_GitHub.gif" alt="Animated methodology overview" width="100%">
</p>

## Dataset and Qualitative Results

<p align="center">
  <img src="assets/TARGPoint_Dataset_to_Qualitative_Results.gif" alt="Dataset and qualitative comparisons" width="100%">
</p>

Qualitative comparisons at 25%, 50%, and 75% missing geometry, across eight object categories. The animations explaining completion and methodology are illustrative; the qualitative comparison panels are taken from the research figures.

## Installation

Python 3.10 or later is required. From the repository root:

```bash
python -m pip install -r requirements.txt
```

For visualization and standalone metrics, also install:

```bash
python -m pip install -r requirements-optional.txt
```

For a CUDA-enabled PyTorch installation, see the [PyTorch installation guide](https://pytorch.org/get-started/locally/). Dataset preparation and validation do not require a GPU or PyTorch.

## Dataset Preparation

See [data/README.md](data/README.md) for the source layout and supported file formats.

### Source-level split

Place complete point clouds in `data/raw/CLASS_A`, `data/raw/CLASS_B`, or other class directories. Replace the example class names below with your actual directory names. Create the split before generating partial views:

```bash
python scripts/make_split_manifest.py \
    --input-roots data/raw/CLASS_A data/raw/CLASS_B \
    --output data/splits/source_split.csv \
    --train 0.8 --val 0.1 --test 0.1 --seed 42
```

These are example split proportions, not the frozen manuscript split. Check that each desired partition has samples, particularly for small classes.

### Generate partial observations

```bash
python scripts/prepare_dataset.py \
    --split-manifest data/splits/source_split.csv \
    --output-root data/prepared \
    --remove-ratios 0.25 0.50 0.75 \
    --full-points 2048 --partial-points 2048 \
    --structure-points 256 --views-per-ratio 1 \
    --sampler fps --structure-source partial --seed 42
```

| Representation | Points |
|---|---:|
| Partial observation | 2,048 |
| FPS structural representation | 256 |
| Complete target | 2,048 |

The structural representation is sampled only from the partial observation. Missing geometry is introduced before resampling; the saved partial clouds have fixed cardinality.

```text
data/prepared/
├── remove_25/
├── remove_50/
│   ├── train/CLASS_A/{partial,structure,full}/
│   ├── val/
│   └── test/
├── remove_75/
├── manifest.csv
└── dataset_metadata.json
```

### Dataset validation

```bash
python scripts/validate_dataset.py \
    --data-root data/prepared/remove_50/train \
    --manifest data/prepared/manifest.csv \
    --require-main-method --require-structure-subset

python scripts/dataset_report.py \
    --manifest data/prepared/manifest.csv \
    --require-main-method
```

Repeat validation for each populated split and missingness setting. The validator checks pairing, point counts, structural subset membership (when requested), and manifest split integrity.

## Visualization

Render prepared point clouds or existing predictions with a shared camera and scale. Replace the example paths with your own files:

```bash
python scripts/visualize_pointclouds.py \
    --inputs partial.xyz structure.xyz full.xyz \
    --labels Partial Structure GroundTruth \
    --output outputs/comparison.png
```

## Evaluation

The standalone metrics tool compares an existing prediction with its complete target. Both clouds must be in the same coordinate frame and scale.

```bash
python scripts/score_pointclouds.py \
    --prediction prediction.xyz --target ground_truth.xyz \
    --f-threshold 0.02 --cd-scale 10000 \
    --output evaluations/metrics.json
```

The tool reports symmetric Chamfer distances (CD-L1 and CD-L2), precision, recall, and F-score. The F-score threshold uses Euclidean distance in the input coordinate system. CD-L2 is also reported with the requested display multiplier; the raw metric is retained. This utility does not generate model predictions.

## Training and Inference

The full implementation, model training and inference instructions, and corresponding experiment configurations are planned for release following paper acceptance. No model architecture, training code, or checkpoints are included in the current release.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Repository Structure

```text
TARGPoint/
├── assets/                # Research figures and animations
├── data/                  # Dataset instructions
├── scripts/               # Preparation, validation, scoring and visualization
├── src/targdiff/          # Standalone data and metric utilities
├── tests/                 # Utility tests
├── requirements.txt
├── requirements-optional.txt
├── requirements-dev.txt
└── README.md
```

## Citation

Bibliographic information will be added when the paper becomes publicly available.

## License

No open-source license has been selected. Public availability does not itself grant a license to reuse, modify, or redistribute the repository contents.
