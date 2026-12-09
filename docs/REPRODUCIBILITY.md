<h1>Reproducibility Guide</h1>

<p>Instructions for setting up the environment, downloading the datasets, and running the GazeGraph pipeline.</p>

<h2>1. Environment Setup</h2>

<pre><code>git clone [https://github.com/projectmanuscript/GazeGraph.git](https://github.com/projectmanuscript/GazeGraph.git)
cd GazeGraph

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
export GAZEGRAPH_ROOT="$(pwd)"</code></pre>

<h2>2. Datasets</h2>

<p><b>OpenNeuro ds007537:</b> Download the BIDS dataset into <code>data/ds007537/</code>.</p>

<pre><code>mkdir -p data/ds007537
aws s3 sync --no-sign-request s3://openneuro.org/ds007537 data/ds007537</code></pre>

<p><b>CHB-MIT Scalp EEG:</b> Place the PhysioNet CHB-MIT recordings under <code>data/chbmit/</code> before running scripts in <code>08_external_validation/</code>.</p>

<h2>3. Running the Pipeline</h2>

<p>Run stages sequentially from <code>01_preprocessing/</code> through <code>09_figures/</code>, or review the full sequence in <a href="../run_pipeline.sh">run_pipeline.sh</a>.</p>

<p><a href="../README.md">Back to repository home</a></p>
