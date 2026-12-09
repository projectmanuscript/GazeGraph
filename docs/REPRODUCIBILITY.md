# Reproducibility Guide

## 1. Environment Setup

```bash
git clone [https://github.com/projectmanuscript/GazeGraph.git](https://github.com/projectmanuscript/GazeGraph.git)
cd GazeGraph
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
export GAZEGRAPH_ROOT="$(pwd)"
```

## 2. Datasets

### OpenNeuro ds007537
```bash
mkdir -p data/ds007537
aws s3 sync --no-sign-request s3://openneuro.org/ds007537 data/ds007537
```

### CHB-MIT Scalp EEG
Place the PhysioNet CHB-MIT recordings under `data/chbmit/` before running `08_external_validation/`.

## 3. Running Stages

Run stages sequentially from `01_preprocessing/` through `09_figures/` or follow `run_pipeline.sh`.
