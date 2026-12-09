# Models & Training

GazeGraph architecture (123,025 params), 11 EEG baselines, and 29-fold LOSO x 5-seed training.

| Script | Lines | Command |
| :--- | ---: | :--- |
| [`baselines.py`](./baselines.py) | 214 | `python3 -u 03_models/baselines.py` |
| [`gazegraph_math_core.py`](./gazegraph_math_core.py) | 552 | `python3 -u 03_models/gazegraph_math_core.py` |
| [`gazegraph_sota.py`](./gazegraph_sota.py) | 571 | `python3 -u 03_models/gazegraph_sota.py` |
| [`gpu_g1_g2_g3_and_gate1.py`](./gpu_g1_g2_g3_and_gate1.py) | 492 | `python3 -u 03_models/gpu_g1_g2_g3_and_gate1.py` |
| [`gpu_g8_simplified_gazegraph.py`](./gpu_g8_simplified_gazegraph.py) | 313 | `python3 -u 03_models/gpu_g8_simplified_gazegraph.py` |
| [`loso_trainer.py`](./loso_trainer.py) | 315 | `python3 -u 03_models/loso_trainer.py` |
| [`run_benchmarks.py`](./run_benchmarks.py) | 635 | `python3 -u 03_models/run_benchmarks.py` |
| [`unified_gazegraph_core.py`](./unified_gazegraph_core.py) | 894 | `python3 -u 03_models/unified_gazegraph_core.py` |
