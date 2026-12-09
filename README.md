<div align="center">
  <h1>GazeGraph</h1>
  <p><b>Multimodal EEG and Gaze Graph Decoding with Test-Time Decision Calibration</b></p>
  <p>
    <a href="#overview">Overview</a> |
    <a href="#results">Results</a> |
    <a href="#repository-guide">Repository Guide</a> |
    <a href="./docs/ARCHITECTURE.md">Architecture</a> |
    <a href="#quick-start">Quick Start</a> |
    <a href="#citation">Citation</a>
  </p>
  <br>
  <img src="assets/gazegraph_flow.svg" alt="GazeGraph Architecture and Calibration Flow" width="100%">
</div>

<br>

<h2 id="overview">Overview</h2>

<p>
  GazeGraph is a graph neural network and test-time calibration pipeline for decoding naturalistic smartphone use versus passive video viewing from 63-channel scalp EEG, eye tracking, and peripheral physiology on OpenNeuro ds007537 (29 participants, 5,003 ten-second windows), with external clinical EEG validation on CHB-MIT (14 patients).
</p>

<p>
  Across 29-fold leave-one-person-out cross-validation (5 seeds, compared against 11 EEG baselines), GazeGraph ranks windows reliably within each participant (0.948 AUROC). However, between-person baseline shifts account for 59 to 63% of score variance, causing a single global threshold (R2) to drop to 77.8% balanced accuracy. Unsupervised per-person median and IQR scaling (R4, no labels) bridges this gap, raising balanced accuracy to 89.7% (+11.9 pp) and lifting pooled AUROC from 0.868 to 0.945.
</p>

<p>
  The model combines training-fold normalization (Dual-Inv encoder and BSA), two masked ChebConv layers with cross-band mixing and a parallel edge readout stream over wPLI and AEC graphs, fine and lobe-aware attention with jumping-knowledge skips, gaze/PPG/GSR context gating, and past-only causal temporal pooling (M = 3, 123,025 parameters; 7.0 ms per window at batch size 1 and 0.56 ms at batch size 32).
</p>

<h2 id="results">Results</h2>

<table>
  <thead>
    <tr>
      <th align="left">Evaluation Setting</th>
      <th align="left">Metric</th>
      <th align="left">Outcome</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Within-person ranking (29-fold LOPO, 5 seeds)</td>
      <td>AUROC</td>
      <td><b>0.948</b></td>
    </tr>
    <tr>
      <td>Single global threshold (R2)</td>
      <td>Balanced Accuracy</td>
      <td><b>77.8%</b></td>
    </tr>
    <tr>
      <td>Unsupervised per-person scaling (R4, no labels)</td>
      <td>Balanced Accuracy</td>
      <td><b>89.7%</b> (+11.9 pp)</td>
    </tr>
    <tr>
      <td>Pooled discrimination (R2 to R4)</td>
      <td>Pooled AUROC</td>
      <td><b>0.868 to 0.945</b></td>
    </tr>
    <tr>
      <td>Oracle upper bound (R6) and calibration</td>
      <td>Balanced Accuracy / Brier</td>
      <td><b>92.1%</b> / <b>0.074</b></td>
    </tr>
  </tbody>
</table>

<details>
  <summary><b>View Stress Tests and External Validation Summary</b></summary>
  <br>
  <ul>
    <li><b>Class-mix sweep (10 to 90%):</b> R4 ranges from 66% to 91% depending on skew; one minute of labeled calibration (R5) holds near 87% across all mixes.</li>
    <li><b>Online causal streaming:</b> 76.6% balanced accuracy with strictly past-only updates.</li>
    <li><b>Artifact and order controls:</b> 89.6% under ICLabel ICA without gamma; block-order controls remain near chance (phone halves 0.50, video halves 0.60).</li>
    <li><b>Electrode loss (50 to 90%) and CHB-MIT (n = 14 LOPO):</b> Full scripts are provided in 06_ablations and 08_external_validation; on CHB-MIT, R5 is the strongest calibration protocol.</li>
  </ul>
</details>

<h2 id="repository-guide">Repository Guide</h2>

<table>
  <thead>
    <tr>
      <th align="left">Folder</th>
      <th align="left">What It Contains</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="./01_preprocessing/"><b>01_preprocessing</b></a></td>
      <td>BIDS loading, Tobii-EEG clock alignment, filtering, bad-channel masking, and ICA cleaning</td>
    </tr>
    <tr>
      <td><a href="./02_features/"><b>02_features</b></a></td>
      <td>10-second sliding windows (5 s step), 5-band spectral features, SpecParam, and wPLI/AEC graphs</td>
    </tr>
    <tr>
      <td><a href="./03_models/"><b>03_models</b></a></td>
      <td>GazeGraph architecture (123,025 params), 11 EEG baselines, and 29-fold LOSO training</td>
    </tr>
    <tr>
      <td><a href="./04_evaluation/"><b>04_evaluation</b></a></td>
      <td>Decision threshold protocols (R1 to R6), unsupervised median/IQR calibration, and latency</td>
    </tr>
    <tr>
      <td><a href="./05_statistics/"><b>05_statistics</b></a></td>
      <td>Linear mixed-effects models, network-based statistics, bootstrap CIs, and core metrics</td>
    </tr>
    <tr>
      <td><a href="./06_ablations/"><b>06_ablations</b></a></td>
      <td>Component ablations, additive buildup, mechanistic knockouts, and electrode-loss tests</td>
    </tr>
    <tr>
      <td><a href="./07_stress_tests/"><b>07_stress_tests</b></a></td>
      <td>Class-mix sweeps, online causal streaming, ICLabel parity, order controls, and leakage checks</td>
    </tr>
    <tr>
      <td><a href="./08_external_validation/"><b>08_external_validation</b></a></td>
      <td>External clinical EEG replication on CHB-MIT (14 patients, LOPO)</td>
    </tr>
    <tr>
      <td><a href="./09_figures/"><b>09_figures</b></a></td>
      <td>Manuscript figures, confusion matrices, and vector plot scripts</td>
    </tr>
    <tr>
      <td><a href="./configs/default.yaml"><b>configs/default.yaml</b></a></td>
      <td>Locked hyperparameters, frequency bands, and evaluation configuration</td>
    </tr>
    <tr>
      <td><a href="./docs/REPRODUCIBILITY.md"><b>docs/REPRODUCIBILITY.md</b></a></td>
      <td>Dataset download instructions (OpenNeuro ds007537 and CHB-MIT) and hardware notes</td>
    </tr>
    <tr>
      <td><a href="./docs/ARCHITECTURE.md"><b>docs/ARCHITECTURE.md</b></a></td>
      <td>Tensor shapes, 123,025-parameter layout, causal pooling, and R1 to R6 equations</td>
    </tr>
    <tr>
      <td><a href="./tests/test_invariants.py"><b>tests &amp; Makefile</b></a></td>
      <td>Automated causal pooling, R4 shift-invariance, and AST checks (<code>make verify</code>)</td>
    </tr>
  </tbody>
</table>

<h2 id="quick-start">Quick Start</h2>

<pre><code>git clone https://github.com/projectmanuscript/GazeGraph.git
cd GazeGraph

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
export GAZEGRAPH_ROOT="$(pwd)"

python3 -u 01_preprocessing/preprocess_eeg.py</code></pre>

<p>
  Every stage folder includes its own guide with exact commands, and <a href="./run_pipeline.sh">run_pipeline.sh</a> lists the full end-to-end sequence.
</p>

<h2 id="citation">Citation</h2>

<pre><code>@article{gazegraph2026,
  title   = {GazeGraph: Multimodal EEG-Gaze Graph Decoding and Test-Time Decision Calibration},
  author  = {Anonymous Authors},
  year    = {2026}
}</code></pre>

<p>Released under the <a href="./LICENSE">MIT License</a>.</p>
