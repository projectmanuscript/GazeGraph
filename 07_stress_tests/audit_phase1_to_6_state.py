#!/usr/bin/env python3
# Module: 07_complete_audit/10_audit_phase1_to_6_state.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 07_complete_audit/10_audit_phase1_to_6_state.py

import os
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))

print("=== 1. FAST-TRACK FINALIZER & MASTER LOG TAIL ===")
mlog = root / "runs" / "v6_fasttrack_master.log"
if mlog.exists():
    lines = mlog.read_text(errors="replace").splitlines()
    for l in lines[-25:]:
        print(" ", l)
else:
    print("  v6_fasttrack_master.log not found")

print("\n=== 2. DATASET KEYS, EXCLUSION & ET VALIDITY (sub-10, sub-13) ===")
npz_p = root / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz"
raw = np.load(npz_p, allow_pickle=True)
for k in raw.files:
    arr = raw[k]
    print(f"  {k:16s} | shape={arr.shape} | dtype={arr.dtype}")

subs = raw["subs"]
u_subs = sorted(np.unique(subs).tolist())
print(f"  Total Subjects: {len(u_subs)} | sub-06 present? {'sub-06' in u_subs}")
cm = raw["c_mask"][:, 0] if raw["c_mask"].ndim > 1 else raw["c_mask"]
et_by_sub = {s: float(cm[subs == s].mean() * 100.0) for s in u_subs}
low_et = sorted(et_by_sub.items(), key=lambda x: x[1])[:6]
print("  Lowest 6 ET validity subjects:", [(s, f"{v:.1f}%") for s, v in low_et])
print(f"  sub-10 ET validity: {et_by_sub.get('sub-10', -1):.1f}% | sub-13 ET validity: {et_by_sub.get('sub-13', -1):.1f}%")

print("\n=== 3. PREDICTIONS_MASTER SCHEMA & MODEL COVERAGE ===")
pm_p = root / "runs" / "benchmark_results" / "predictions_master.csv"
if pm_p.exists():
    pm = pd.read_csv(pm_p)
    print("  Columns:", list(pm.columns))
    m_col = "model" if "model" in pm.columns else "Model"
    s_col = "subject" if "subject" in pm.columns else "sub"
    sd_col = "seed" if "seed" in pm.columns else "Seed"
    for m, g in pm.groupby(m_col):
        print(f"  {str(m):30s} | subs={g[s_col].nunique():2d} | seeds={sorted(g[sd_col].unique().tolist())} | rows={len(g)}")

print("\n=== 4. EXISTING SCRIPTS & METADATA FILES (T3 / GRAPH / FIGURES / BIDS) ===")
print("  Scripts:", sorted(p.name for p in (root / "scripts").glob("*.py")))
for dname in ["derivatives", "data", "metadata", "runs/benchmark_results"]:
    dp = root / dname
    if dp.exists():
        found = sorted(str(p.relative_to(root)) for p in dp.rglob("*") if p.is_file() and p.suffix in {".csv", ".tsv", ".npz", ".json"})[:25]
        print(f"  Files in {dname} (first 25):", found)
