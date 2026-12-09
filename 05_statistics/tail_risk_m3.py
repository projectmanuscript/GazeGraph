#!/usr/bin/env python3
# Module: 05_bootstrapping_and_statistics/02_tail_risk_m3.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 05_bootstrapping_and_statistics/02_tail_risk_m3.py

"""
tail_risk_m3.py - hard-subject (tail) table with bootstrap CIs, for pooling-matched (M=3) models.

Input: per-subject R4 balanced accuracy (%), one row per subject, one column per model.
       Use the per-subject mean over seeds from your locked scoring engine (the same values behind Table 1a).
       Example header:  subject,GazeGraph,SpecParam_M3,EEGNet_M3,BandPower_M3
Optional: --brier CSV with the same layout (per-subject mean R4 Brier score).

Usage:
    python tail_risk_m3.py per_subject_r4_m3.csv --ref GazeGraph --out tail_m3.csv
    python tail_risk_m3.py per_subject_r4_m3.csv --ref GazeGraph --brier per_subject_brier_m3.csv --out tail_m3.csv

Statistics (state these in the caption):
    * P10 / P25: 10th / 25th percentile of per-subject R4 (numpy 'linear' interpolation).
    * Worst-5 / Worst-10: mean R4 of each model's own 5 / 10 lowest subjects.
    * >=90: number of subjects with R4 >= 90%.
    * 95% CI: percentile bootstrap over subjects (10,000 resamples, seed 2027).
    * Paired difference (ref - model): subjects resampled jointly for both models, so the CI respects pairing.
      Two-sided bootstrap p = 2 * min(P(diff <= 0), P(diff >= 0)).
"""
import argparse

import numpy as np
import pandas as pd

N_BOOT = 10_000
SEED = 2027


def stats(x):
    s = np.sort(x)
    return {
        "Mean": x.mean(),
        "P10": np.percentile(x, 10),
        "P25": np.percentile(x, 25),
        "Worst5": s[:5].mean(),
        "Worst10": s[:10].mean(),
        "N>=90": float((x >= 90).sum()),
    }


def boot(df, cols, rng):
    n = len(df)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    out = {c: {k: np.empty(N_BOOT) for k in stats(df[c].values)} for c in cols}
    vals = {c: df[c].values for c in cols}
    for b in range(N_BOOT):
        for c in cols:
            st = stats(vals[c][idx[b]])
            for k, v in st.items():
                out[c][k][b] = v
    return out


def fmt(v, lo, hi, d=2):
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--brier")
    ap.add_argument("--out", default="tail_m3.csv")
    a = ap.parse_args()

    df = pd.read_csv(a.csv).set_index("subject")
    cols = [c for c in df.columns]
    if a.ref not in cols:
        raise SystemExit(f"--ref {a.ref} not in columns {cols}")
    if df.isna().any().any():
        raise SystemExit("missing values: every model needs all subjects")
    rng = np.random.default_rng(SEED)
    bs = boot(df, cols, rng)

    rows = []
    for c in cols:
        st = stats(df[c].values)
        row = {"Model": c}
        for k, v in st.items():
            lo, hi = np.percentile(bs[c][k], [2.5, 97.5])
            row[k] = f"{int(v)}/{len(df)}" if k == "N>=90" else fmt(v, lo, hi)
        if c != a.ref:
            for k in ["P10", "Worst5", "Worst10"]:
                d = bs[a.ref][k] - bs[c][k]
                obs = stats(df[a.ref].values)[k] - st[k]
                lo, hi = np.percentile(d, [2.5, 97.5])
                p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
                row[f"d{k} (ref-model)"] = f"{obs:+.2f} [{lo:+.2f}, {hi:+.2f}] p={p:.3f}"
        rows.append(row)

    if a.brier:
        br = pd.read_csv(a.brier).set_index("subject").loc[df.index]
        for row in rows:
            c = row["Model"]
            x = br[c].values
            bmeans = np.array([x[i].mean() for i in rng.integers(0, len(x), size=(N_BOOT, len(x)))])
            lo, hi = np.percentile(bmeans, [2.5, 97.5])
            row["Brier"] = fmt(x.mean(), lo, hi, 3)

    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
