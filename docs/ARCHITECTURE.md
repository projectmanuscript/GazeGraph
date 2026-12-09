<h1>GazeGraph Technical Specification</h1>

<p>Tensor shapes, parameter allocation, causal temporal pooling, and test-time decision calibration rules locked across OpenNeuro ds007537 (n = 29, 5,003 windows, 63 active channels, extended 10-20) and CHB-MIT (n = 14, LOPO).</p>

<h2>1. Input Representation</h2>

<table>
  <thead>
    <tr>
      <th align="left">Tensor</th>
      <th align="left">Shape (per batch B)</th>
      <th align="left">Definition</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>X_node</code></td>
      <td><code>(B, 5, 63, 10)</code></td>
      <td>5 frequency bands (Delta 1-4, Theta 4-8, Alpha 8-13, Beta 13-30, Gamma 30-45 Hz) x 63 channels x 10 node features (0-5 spectral + SpecParam; 6-9 graph summaries)</td>
    </tr>
    <tr>
      <td><code>A_conn</code></td>
      <td><code>(B, 5, 2, 63, 63)</code></td>
      <td>Dual symmetric functional connectivity graphs per band: weighted Phase Lag Index (wPLI) and Amplitude Envelope Correlation (AEC)</td>
    </tr>
    <tr>
      <td><code>M_chan</code></td>
      <td><code>(B, 63)</code></td>
      <td>Binary validity mask for bad-channel exclusion and electrode-loss stress tests (50 to 90% dropout)</td>
    </tr>
    <tr>
      <td><code>C_ctx</code></td>
      <td><code>(B, d_ctx)</code></td>
      <td>Multimodal behavioral and autonomic context vector (Tobii gaze metrics, PPG, GSR)</td>
    </tr>
  </tbody>
</table>

<h2>2. Forward Pass (123,025 Parameters)</h2>

<ol>
  <li><b>Block 1 -- Normalization:</b> per-window spatial-z + band-z. Baseline spectral alignment (BSA) statistics are fitted strictly on training folds inside each LOPO split (zero test leakage).</li>
  <li><b>Block 2 -- Spectral-Spatial GNN:</b> Two masked Chebyshev graph convolution layers (<code>2x Masked ChebConv</code>) interleaved with a Cross-Band Mixer operating over the 5 canonical bands.</li>
  <li><b>Block 3 -- Attention and Multimodal Fusion:</b> Fine + Lobe-Aware Attention with Jumping-Knowledge (JK) skip connections receives both the parallel <b>Edge Readout</b> stream (wPLI + AEC) and the <b>Context Gate</b> (Tobii gaze + PPG/GSR).</li>
  <li><b>Block 4 -- Causal Temporal Pooling (M = 3):</b> Strictly past-only temporal aggregation over windows <code>{t-2, t-1, t}</code> yielding a scalar logit per window (inference latency: 7.0 ms at B = 1; 0.56 ms at B = 32).</li>
</ol>

<h2>3. Calibration Protocols (R1 to R6)</h2>

<p>Between-person baseline shifts explain 59 to 63% of variance in raw logits, so within-subject ranking (0.948 AUROC) degrades under a single global decision boundary. Given raw window logits <code>s_{i,t}</code> for participant <code>i</code>:</p>

<ul>
  <li><b>R2 (Global Training Threshold):</b> Unscaled decision rule fitted on training folds (77.8% balanced accuracy; pooled AUROC 0.868).</li>
  <li><b>R4 (Unsupervised Per-Person Median / IQR):</b> Label-free test-time scaling <code>z_{i,t} = (s_{i,t} - median(s_i)) / IQR(s_i)</code> with threshold 0 (89.7% balanced accuracy, +11.9 pp; pooled AUROC 0.945; Brier 0.074).</li>
  <li><b>R5 (1-Minute Supervised Few-Shot):</b> Calibrates subject offset using 1 minute of labeled windows (~87% balanced accuracy invariant to 10-90% class mix; strongest protocol on CHB-MIT).</li>
  <li><b>R6 (Per-Person Oracle):</b> Upper-bound subject-optimal threshold (92.1% balanced accuracy).</li>
</ul>

<h2>4. Automated Verification</h2>

<p>Run <code>make verify</code> or <code>make test</code> to execute automated unit tests verifying strict past-only causality for M = 3 pooling, affine shift invariance of R4 median/IQR scaling, pure-ASCII integrity, and syntax validity across all scripts.</p>

<p><a href="../README.md">Back to repository home</a></p>
