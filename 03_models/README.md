<h2>Models & Training</h2>

<p>GazeGraph architecture (123,025 params), 11 EEG baselines, and 29-fold LOSO x 5-seed training.</p>

<table>
  <thead>
    <tr>
      <th align="left">Script</th>
      <th align="right">Lines</th>
      <th align="left">Command</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="./baselines.py"><b>baselines.py</b></a></td>
      <td align="right">214</td>
      <td><code>python3 -u 03_models/baselines.py</code></td>
    </tr>
    <tr>
      <td><a href="./gazegraph_math_core.py"><b>gazegraph_math_core.py</b></a></td>
      <td align="right">543</td>
      <td><code>python3 -u 03_models/gazegraph_math_core.py</code></td>
    </tr>
    <tr>
      <td><a href="./gazegraph_sota.py"><b>gazegraph_sota.py</b></a></td>
      <td align="right">565</td>
      <td><code>python3 -u 03_models/gazegraph_sota.py</code></td>
    </tr>
    <tr>
      <td><a href="./gpu_g1_g2_g3_and_gate1.py"><b>gpu_g1_g2_g3_and_gate1.py</b></a></td>
      <td align="right">480</td>
      <td><code>python3 -u 03_models/gpu_g1_g2_g3_and_gate1.py</code></td>
    </tr>
    <tr>
      <td><a href="./gpu_g8_simplified_gazegraph.py"><b>gpu_g8_simplified_gazegraph.py</b></a></td>
      <td align="right">305</td>
      <td><code>python3 -u 03_models/gpu_g8_simplified_gazegraph.py</code></td>
    </tr>
    <tr>
      <td><a href="./loso_trainer.py"><b>loso_trainer.py</b></a></td>
      <td align="right">313</td>
      <td><code>python3 -u 03_models/loso_trainer.py</code></td>
    </tr>
    <tr>
      <td><a href="./run_benchmarks.py"><b>run_benchmarks.py</b></a></td>
      <td align="right">633</td>
      <td><code>python3 -u 03_models/run_benchmarks.py</code></td>
    </tr>
    <tr>
      <td><a href="./unified_gazegraph_core.py"><b>unified_gazegraph_core.py</b></a></td>
      <td align="right">876</td>
      <td><code>python3 -u 03_models/unified_gazegraph_core.py</code></td>
    </tr>
  </tbody>
</table>

<p><a href="../README.md">Back to repository home</a></p>
