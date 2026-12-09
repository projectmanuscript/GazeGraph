<div align="center">
  <h1>GazeGraph</h1>
  <p><b>Multimodal EEG-Gaze Graph Neural Network &amp; Test-Time Decision Calibration</b></p>
  <p>
    <a href="#overview">Overview</a> |
    <a href="#results">Results</a> |
    <a href="./docs/ARCHITECTURE.md">Architecture</a> |
    <a href="#repository-guide">Repository</a> |
    <a href="#quick-start">Quick Start</a> |
    <a href="#citation">Citation</a>
  </p>
  <br>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gazegraph_flow_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/gazegraph_flow_light.svg">
    <img src="assets/gazegraph_flow_light.svg" alt="GazeGraph Architecture and Test-Time Calibration Pipeline" width="100%">
  </picture>
</div>

<br>

<table align="center">
  <tr>
    <td align="center"><b>0.948</b><br>Within-Person AUROC</td>
    <td align="center"><b>89.7% (+11.9 pp)</b><br>Unsupervised R4 Acc.</td>
    <td align="center"><b>123,025</b><br>Model Parameters</td>
    <td align="center"><b>7.0 ms / 0.56 ms</b><br>Latency (B=1 / B=32)</td>
    <td align="center"><b>n = 29 + n = 14</b><br>ds007537 &amp; CHB-MIT</td>
  </tr>
</table>

<h2 id="overview">Overview</h2>

<p>
  GazeGraph is a multimodal graph neural network and test-time calibration pipeline for decoding naturalistic smartphone use (own apps: short video, games, reading) versus passive video viewing from 63-channel scalp EEG (extended 10-20), Tobii eye tracking, and peripheral physiology (PPG/GSR) on OpenNeuro ds007537 (n = 29, 5,003 ten-second windows), with external clinical validation on CHB-MIT (n = 14, LOPO).
</p>

<p>
  Across 29-fold leave-one-person-out cross-validation (5 seeds, compared against 11 EEG baselines), GazeGraph ranks windows reliably within each participant (0.948 AUROC). Because between-person baseline shifts explain 59 to 63% of score variance, a single global threshold (R2) drops to 77.8% balanced accuracy. Unsupervised per-person median and IQR scaling (R4, label-free) removes this offset, raising balanced accuracy to 89.7% (+11.9 pp) and lifting pooled AUROC from 0.868 to 0.945.
</p>

<p>
  The architecture combines per-window spatial-z and band-z normalization with training-fold BSA, two masked ChebConv layers and a cross-band mixer, fine and lobe-aware attention with jumping-knowledge skips receiving parallel wPLI/AEC edge readout and gaze/PPG/GSR context gating, and strictly past-only causal temporal pooling (M = 3). Full tensor shapes and equations are documented in <a href="./docs/ARCHITECTURE.md">docs/ARCHITECTURE.md</a>.
</p>

<h2 id="results">Results</h2>

<table>
  <thead>
    <tr>
      <th align="left">Evaluation Protocol</th>
      <th align="left">Metric</th>
      <th align="left">Outcome</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Within-person ranking (29-fold LOPO x 5 seeds)</td>
      <td>AUROC</td>
      <td><b>0.948</b></td>
    </tr>
    <tr>
      <td>Single global threshold (R2)</td>
      <td>Balanced Accuracy</td>
      <td><b>77.8%</b></td>
    </tr>
    <tr>
      <td>Unsupervised per-person median / IQR (R4, no labels)</td>
      <td>Balanced Accuracy</td>
      <td><b>89.7%</b> (+11.9 pp)</td>
    </tr>
    <tr>
      <td>Pooled discrimination (R2 to R4)</td>
      <td>Pooled AUROC</td>
      <td><b>0.868 to 0.945</b></td>
    </tr>
    <tr>
      <td>Oracle upper bound (R6) and probability calibration</td>
      <td>Balanced Accuracy / Brier</td>
      <td><b>92.1%</b> / <b>0.074</b></td>
    </tr>
  </tbody>
</table>

<details>
  <summary><b>Stress Tests, Controls, and Clinical External Validation (6 Checks)</b></summary>
  <br>
  <ul>
    <li><b>Class-mix sweep (10 to 90%):</b> R4 spans 66% to 91% depending on skew; one minute of labeled calibration (R5) holds near 87% across all mixes.</li>
    <li><b>Online causal streaming:</b> 76.6% balanced accuracy with strictly past-only updates.</li>
    <li><b>Electrode loss (50 to 90%):</b> Masked graph propagation and dropout evaluations in <code>06_ablations/</code>.</li>
    <li><b>Artifact and order controls:</b> 89.6% under ICLabel ICA without gamma; block-order controls stay near chance (phone halves 0.50, video halves 0.60).</li>
    <li><b>External clinical validation (CHB-MIT, n = 14 LOPO):</b> Replicated across threshold protocols in <code>08_external_validation/</code>; R5 is the strongest calibration rule.</li>
  </ul>
</details>

<h2 id="repository-guide">Repository Guide</h2>

<table>
  <thead>
    <tr>
      <th align="left">Directory / File</th>
      <th align="left">Role</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="./01_preprocessing/"><b>01_preprocessing</b></a></td>
      <td>BIDS loading, Tobii-EEG clock alignment, filtering, bad-channel masking, and ICA cleaning</td>
    </tr>
    <tr>
      <td><a href="./02_features/"><b>02_features</b></a></td>
      <td>10-second sliding windows (5 s step), 5-band spectral/SpecParam features, and wPLI/AEC graphs</td>
    </tr>
    <tr>
      <td><a href="./03_models/"><b>03_models</b></a></td>
      <td>GazeGraph backbone (123,025 params), 11 EEG baselines, and 29-fold LOPO training</td>
    </tr>
    <tr>
      <td><a href="./04_evaluation/"><b>04_evaluation</b></a></td>
      <td>Calibration protocols (R1 to R6), unsupervised median/IQR scaling, and latency benchmarks</td>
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
      <td>Locked dataset, feature, architecture, and evaluation configuration</td>
    </tr>
    <tr>
      <td><a href="./docs/ARCHITECTURE.md"><b>docs/ARCHITECTURE.md</b></a></td>
      <td>Tensor shapes, 4-block architecture specification, and R1 to R6 equations</td>
    </tr>
    <tr>
      <td><a href="./docs/REPRODUCIBILITY.md"><b>docs/REPRODUCIBILITY.md</b></a></td>
      <td>OpenNeuro ds007537 and CHB-MIT download instructions and hardware notes</td>
    </tr>
    <tr>
      <td><a href="./tests/test_invariants.py"><b>tests &amp; Makefile</b></a></td>
      <td>Automated causal M=3, R4 shift-invariance, pure-ASCII, and AST verification (<code>make verify</code>)</td>
    </tr>
  </tbody>
</table>

<h2 id="quick-start">Quick Start</h2>

<pre><code>git clone https://github.com/projectmanuscript/GazeGraph.git
cd GazeGraph

make env
source venv/bin/activate
make verify

export GAZEGRAPH_ROOT="$(pwd)"
make preprocess</code></pre>

<p>
  Run <code>make help</code> to list all stage targets, or inspect <a href="./run_pipeline.sh">run_pipeline.sh</a> for the complete end-to-end execution order.
</p>

<h2 id="citation">Citation</h2>

<p>Use the <b>Cite this repository</b> button in the GitHub sidebar (<a href="./CITATION.cff">CITATION.cff</a>) or the BibTeX entry below:</p>

<pre><code>@article{gazegraph2026,
  title   = {GazeGraph: Multimodal EEG-Gaze Graph Decoding and Test-Time Decision Calibration},
  author  = {Anonymous Authors},
  year    = {2026}
}</code></pre>

<p>Released under the <a href="./LICENSE">MIT License</a>.</p>
