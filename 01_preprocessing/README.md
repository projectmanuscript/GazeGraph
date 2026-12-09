<h2>Preprocessing</h2>

<p>BIDS loading, Tobii-EEG clock alignment, filtering, bad-channel masking, and ICA cleaning.</p>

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
      <td><a href="./preprocess_eeg.py"><b>preprocess_eeg.py</b></a></td>
      <td align="right">211</td>
      <td><code>python3 -u 01_preprocessing/preprocess_eeg.py</code></td>
    </tr>
    <tr>
      <td><a href="./segments.py"><b>segments.py</b></a></td>
      <td align="right">74</td>
      <td><code>python3 -u 01_preprocessing/segments.py</code></td>
    </tr>
    <tr>
      <td><a href="./sync_clock.py"><b>sync_clock.py</b></a></td>
      <td align="right">166</td>
      <td><code>python3 -u 01_preprocessing/sync_clock.py</code></td>
    </tr>
  </tbody>
</table>

<p><a href="../README.md">Back to repository home</a></p>
