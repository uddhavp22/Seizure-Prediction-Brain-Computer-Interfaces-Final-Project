# Seizure Prediction — COGS 189 Final Project

Benchmarking **EEGNet** and **EEGNet-Conformer** for patient-independent seizure prediction on [MLSPred-Bench](https://github.com/mls-pred/mlspred-bench), derived from the Temple University Hospital EEG Seizure Corpus (TUSZ).

---

## Overview

We evaluate two deep learning architectures across three MLSPred-Bench configurations (bmrk01, bmrk03, bmrk12) with and without Euclidean Alignment (EA) preprocessing. The core finding is a severe **val→test generalization gap** (~0.34 AUROC) that persists across all models and conditions, reflecting the fundamental challenge of patient-independent EEG classification.

| Model | Params |
|---|---|
| EEGNet | 2,706 |
| EEGNet-Conformer | 28,786 |

---

## Repository Structure

```
├── models/
│   ├── eegnet.py              # EEGNet baseline (Lawhern et al. 2018)
│   ├── eegnet_conformer.py    # EEGNet-Conformer (our proposed model)
│   └── __init__.py
├── config.py                  # Benchmark configs, hyperparameters
├── dataset.py                 # Data loading, z-score norm, Euclidean Alignment
├── train.py                   # Training script
├── evaluate.py                # Metrics (AUROC, sensitivity, specificity, FPR/hr)
├── results/                   # Saved JSON results for all runs
├── figures/                   # Generated plots
├── results.ipynb              # All analysis plots and figures
└── download_all_benchmarks.sh # Downloads MLSPred-Bench data splits
```

> **Note:** `mlspred_bench_v001.py` is upstream code from the MLSPred-Bench repository and is not part of our contribution.

---

## Setup

```bash
pip install torch torchvision torchaudio
pip install numpy scipy scikit-learn matplotlib h5py mne wandb
```

Or install from the pinned requirements:
```bash
pip install -r requirements.txt
```

---

## Data

Download the benchmark data splits:
```bash
bash download_all_benchmarks.sh
```

This creates `data/bmrk01/`, `data/bmrk03/`, `data/bmrk12/` with `train_values.hdf5`, `train_labels.csv`, `valid_values.hdf5`, `valid_labels.csv`, `tests_values.hdf5`, `tests_labels.csv`.

---

## Training

**EEGNet baseline:**
```bash
python train.py --model eegnet --benchmark 1 --lr 3e-4 --no_wandb
python train.py --model eegnet --benchmark 3 --lr 3e-4 --no_wandb
python train.py --model eegnet --benchmark 12 --lr 3e-4 --no_wandb
```

**EEGNet-Conformer:**
```bash
python train.py --model eegnet_conformer --benchmark 1 --lr 3e-4 --no_wandb
python train.py --model eegnet_conformer --benchmark 3 --lr 3e-4 --no_wandb
python train.py --model eegnet_conformer --benchmark 12 --lr 3e-4 --no_wandb
```

**With Euclidean Alignment:**
```bash
python train.py --model eegnet --benchmark 3 --lr 3e-4 --input_mode ea --no_wandb
python train.py --model eegnet_conformer --benchmark 3 --lr 3e-4 --input_mode ea --no_wandb
```

### Key arguments

| Argument | Default | Description |
|---|---|---|
| `--model` | `eegnet` | `eegnet` or `eegnet_conformer` |
| `--benchmark` | `12` | Benchmark ID (1–12) |
| `--lr` | `1e-3` | Learning rate |
| `--input_mode` | `raw` | `raw` or `ea` (Euclidean Alignment) |
| `--epochs` | `25` | Max training epochs |
| `--no_wandb` | — | Disable Weights & Biases logging |

Results are saved to `results/<experiment_name>_results.json`.

---

## Benchmarks

| Benchmark | SPH (min) | SOP (min) | Notes |
|---|---|---|---|
| bmrk01 | 2 | 1 | Shortest prediction window |
| bmrk03 | 2 | 5 | Short window, larger preictal period |
| bmrk12 | 30 | 5 | Long 30-min prediction horizon |

**SPH** (Seizure Prediction Horizon): the time window during which the model must issue a warning.
**SOP** (Seizure Occurrence Period): mandatory gap between end of prediction window and seizure onset.

---

## Results

| Model | Input | bmrk01 | bmrk03 | bmrk12 |
|---|---|---|---|---|
| RFC (published baseline) | — | — | — | 74.76% |
| EEGNet | Raw | 0.367 | 0.344 | 0.473 |
| EEGNet | EA | 0.344 | 0.415 | 0.281 |
| EEGNet-Conformer | Raw | 0.402 | 0.415 | 0.395 |
| EEGNet-Conformer | EA | 0.375 | 0.386 | 0.243 |

All test AUROCs are below the validation AUROCs (0.68–0.82), reflecting the patient-independent generalization gap. See `results.ipynb` for full analysis.

---

## Citation

If you use MLSPred-Bench data or benchmark configurations, please cite the original benchmark paper and TUSZ corpus.

EEGNet: Lawhern et al. (2018). *EEGNet: a compact convolutional neural network for EEG-based brain-computer interfaces.* Journal of Neural Engineering.

EEG-Conformer: Song et al. (2022). *EEG Conformer: Convolutional Transformer for EEG Signal Classification.* IEEE TNSRE.

Euclidean Alignment: He & Wu (2020). *Transfer Learning for Brain–Computer Interfaces: A Euclidean Space Data Alignment Approach.* IEEE TBME.
