# GazeGraph

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)]([https://www.python.org/](https://www.python.org/))
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MNE-Python](https://img.shields.io/badge/MNE--Python-EEG-0D8A7E?style=flat-square)](https://mne.tools/)
[![OpenNeuro ds007537](https://img.shields.io/badge/Dataset-OpenNeuro%20ds007537-0F2B5B?style=flat-square)](https://openneuro.org/datasets/ds007537)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569?style=flat-square)](./LICENSE)

Multimodal EEG-gaze graph neural network and test-time decision calibration pipeline for decoding naturalistic smartphone use versus passive video viewing, with external clinical EEG validation on CHB-MIT.

GazeGraph models 63-channel scalp EEG across five frequency bands (`delta` to `gamma`) using spectral node features (`0-5`), dual functional connectivity graphs (`wPLI` and `AEC`, summarized in node features `6-9` plus a parallel edge readout stream), fine and lobe-aware attention with jumping-knowledge skip connections, gaze/physiology context gating, and past-only causal temporal pooling (`M = 3`, `123,025` parameters). Because between-subject score shifts account for `59-63%` of variance, unsupervised per-person median/IQR scaling (`R4`) bridges within-subject ranking (`AUROC 0.948`) to calibrated deployment decisions (`89.7%` balanced accuracy, `+11.9 pp` over a single global threshold).

## Pipeline Overview

<p align="center">
  <img src="assets/pipeline_overview.svg" alt="GazeGraph Pipeline Overview" width="100%">
</p>

## Headline Results

| Evaluation | Protocol / Setting | Result |
| :--- | :--- | :--- |
| Within-person ranking | 29-fold LOPO x 5 seeds (vs. 11 EEG baselines) | **AUROC 0.948** |
| Single global threshold (`R2`) | Unscaled decision threshold | **77.8%** balanced accuracy |
| Unsupervised calibration (`R4`) | Per-person median / IQR (no labels, TTA) | **89.7%** (`+11.9 pp`; Pooled AUROC `0.868 -> 0.945`) |
| Upper bound & calibration | Oracle (`R6`) / Brier score | **92.1%** / **0.074** |
| Inference latency | Causal pooling (`M = 3`, `123,025` params) | **7.0 ms** (`B = 1`) / **0.56 ms** (`B = 32`) |
| Stress tests (6) | Class mix (`10-90%`), causal streaming, 1-min `R5`, electrode loss (`50-90%`), ICA (`ICLabel`) & order controls, CHB-MIT (`n = 14`) | `R4: 66-91%` (mix), `76.6%` (streaming), `R5: 87%` (any mix), `89.6%` (ICA, no gamma), `R5` best on CHB-MIT |

## Repository Layout

| Directory | Stage | Scripts | Description |
| :--- | :--- | :---: | :--- |
| [`01_preprocessing/`](./01_preprocessing/) | Preprocessing | 3 | BIDS loading, Tobii-EEG clock alignment, filtering, bad-channel masking, and ICA cleaning. |
| [`02_features/`](./02_features/) | Feature Extraction | 5 | 10-second sliding windows (5-second step), 5-band spectral features, SpecParam, and wPLI/AEC graphs. |
| [`03_models/`](./03_models/) | Models & Training | 8 | GazeGraph architecture (123,025 params), 11 EEG baselines, and 29-fold LOSO x 5-seed training. |
| [`04_evaluation/`](./04_evaluation/) | Evaluation & Calibration | 9 | Threshold rules (R1-R6), unsupervised per-person median/IQR calibration (R4), and latency benchmarks. |
| [`05_statistics/`](./05_statistics/) | Statistical Analysis | 9 | Linear mixed-effects models, network-based statistics, bootstrap confidence intervals, and metrics. |
| [`06_ablations/`](./06_ablations/) | Ablations & Mechanisms | 9 | Component ablations, additive buildup, mechanistic knockouts, and electrode-loss experiments. |
| [`07_stress_tests/`](./07_stress_tests/) | Stress Tests & Controls | 17 | Class-mix sweeps, online causal streaming, ICA (ICLabel) parity, order controls, and leakage checks. |
| [`08_external_validation/`](./08_external_validation/) | External Validation (CHB-MIT) | 2 | Cross-domain clinical EEG replication on CHB-MIT (n=14 LOPO) across threshold protocols. |
| [`09_figures/`](./09_figures/) | Publication Figures | 6 | Scripts for reproducing manuscript figures, confusion matrices, and supplementary vector plots. |
| [`configs/`](./configs/) | Configuration | 1 | Locked hyperparameters, frequency bands, and evaluation settings (`default.yaml`). |
| [`docs/`](./docs/) | Documentation | 1 | Dataset download, environment setup, and reproducibility guide. |

## Quick Start

```bash
git clone [https://github.com/projectmanuscript/GazeGraph.git](https://github.com/projectmanuscript/GazeGraph.git)
cd GazeGraph
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
export GAZEGRAPH_ROOT="$(pwd)"
python3 -u 01_preprocessing/preprocess_eeg.py
```

See [`docs/REPRODUCIBILITY.md`](./docs/REPRODUCIBILITY.md) for dataset download and full pipeline instructions.

## Citation

```bibtex
@article{gazegraph2026,
  title   = {GazeGraph: Multimodal EEG-Gaze Graph Decoding and Test-Time Decision Calibration},
  author  = {Anonymous Authors},
  year    = {2026}
}
```

## License

Released under the [MIT License](./LICENSE).
