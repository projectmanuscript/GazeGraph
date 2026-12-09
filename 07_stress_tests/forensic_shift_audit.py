#!/usr/bin/env python3
# Module: 07_complete_audit/12_forensic_shift_audit.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 07_complete_audit/12_forensic_shift_audit.py

import time
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import balanced_accuracy_score as bacc, roc_auc_score as auc

warnings.filterwarnings("ignore")
t0 = time.perf_counter()

raw = np.load("derivatives/graphs_v2_fixed/dataset_sensor_S29_fixed.npz", allow_pickle=True)
data = {k: raw[k] for k in raw.files}
X = data["X_node"].astype(np.float32)       # (N, 5, 64, D)
nm = data["node_mask"].astype(bool)         # (N, 64)
y = data["y"].astype(int)
subs = data["subs"]
u_subs = sorted(np.unique(subs))
hard5 = ["sub-08", "sub-10", "sub-12", "sub-13", "sub-14"]
D = X.shape[-1]

def drift_ratio(F_mat):
    mids, diffs = [], []
    for s in u_subs:
        m0 = (subs == s) & (y == 0)
        m1 = (subs == s) & (y == 1)
        mu0, mu1 = F_mat[m0].mean(axis=0), F_mat[m1].mean(axis=0)
        mids.append(0.5 * (mu0 + mu1))
        diffs.append(mu1 - mu0)
    M = np.stack(mids, axis=0)
    Dv = np.stack(diffs, axis=0)
    return float(np.mean(M.var(axis=0)) / max(np.mean(Dv.mean(axis=0) ** 2), 1e-8))

def spatial_z(Xf):
    # Xf: (N, 5, 64) -> within-window z-score across valid channels (100% inductive)
    m = nm[:, None, :].astype(np.float32)
    Xm = Xf * m
    cnt = np.maximum(m.sum(axis=2, keepdims=True), 1.0)
    mu = Xm.sum(axis=2, keepdims=True) / cnt
    var = (((Xm - mu) * m) ** 2).sum(axis=2, keepdims=True) / cnt
    return np.clip(((Xm - mu) / np.sqrt(var + 1e-5)) * m, -5.0, 5.0)

def band_z(Xf):
    # Xf: (N, 5, 64) -> within-window z-score across 5 bands per electrode (100% inductive)
    m = nm[:, None, :].astype(np.float32)
    Xm = Xf * m
    mu = Xm.mean(axis=1, keepdims=True)
    sd = np.sqrt(Xm.var(axis=1, keepdims=True) + 1e-5)
    return np.clip(((Xm - mu) / sd) * m, -5.0, 5.0)

def eval_loso_fast(F_mat, name, C=0.20):
    s_acc, s_auc = {}, {}
    for s in u_subs:
        te = subs == s; tr = ~te
        clf = Pipeline([
            ("sc", RobustScaler()),
            ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=200, solver="lbfgs")),
        ])
        pr = clf.fit(F_mat[tr], y[tr]).predict_proba(F_mat[te])[:, 1]
        s_acc[s] = bacc(y[te], (pr >= 0.5).astype(int)) * 100.0
        s_auc[s] = auc(y[te], pr)
    all_ba = np.mean(list(s_acc.values()))
    all_au = np.mean(list(s_auc.values()))
    h5_ba = np.mean([s_acc[s] for s in hard5])
    h5_au = np.mean([s_auc[s] for s in hard5])
    dr = drift_ratio(F_mat)
    print(
        f"  {name:34s} | S29: {all_ba:5.2f}% (AUC {all_au:.3f}) | H5: {h5_ba:5.1f}% ({h5_au:.3f}) | "
        f"s10:{s_acc['sub-10']:4.1f} s13:{s_acc['sub-13']:4.1f} s14:{s_acc['sub-14']:4.1f} | Drift={dr:6.1f}",
        flush=True,
    )

print(f"Dataset: X_node={X.shape}, D={D}, S={len(u_subs)}")
print("\n=== 1. PER-FEATURE FORENSIC AUDIT (X_node feat 0..D-1: Abs vs Spatial-Z vs Band-Z) ===")
for f in range(D):
    Xf = X[..., f]
    eval_loso_fast(Xf.reshape(len(y), -1), f"feat[{f:02d}] RAW Abs")
    eval_loso_fast(spatial_z(Xf).reshape(len(y), -1), f"feat[{f:02d}] Spatial-Z (100% Induct)")
    eval_loso_fast(band_z(Xf).reshape(len(y), -1), f"feat[{f:02d}] Band-Z    (100% Induct)")

print("\n=== 2. MODALITIES & INVARIANT COMBINATIONS AUDIT ===")
eval_loso_fast(X[..., :6].reshape(len(y), -1), "SpecParam[:6] RAW Abs")
sp_sz = np.stack([spatial_z(X[..., f]) for f in range(min(6, D))], axis=-1).reshape(len(y), -1)
sp_bz = np.stack([band_z(X[..., f]) for f in range(min(6, D))], axis=-1).reshape(len(y), -1)
eval_loso_fast(sp_sz, "SpecParam[:6] Spatial-Z ONLY")
eval_loso_fast(sp_bz, "SpecParam[:6] Band-Z ONLY")
eval_loso_fast(np.hstack([X[..., 0].reshape(len(y), -1), sp_sz]), "BP(f0) Abs + SpecParam[:6] SpatZ")
eval_loso_fast(np.hstack([spatial_z(X[..., 0]).reshape(len(y), -1), sp_sz, sp_bz]), "ALL Invariant: SpatZ + BandZ[:6]")

# Check connectivity node-strength & context c
Aw_deg = data["A_wpli"].astype(np.float32).mean(axis=-1).reshape(len(y), -1)
Aa_deg = data["A_aec"].astype(np.float32).mean(axis=-1).reshape(len(y), -1)
eval_loso_fast(Aw_deg, "A_wpli Node-Strength RAW")
eval_loso_fast(spatial_z(data["A_wpli"].astype(np.float32).mean(axis=-1)).reshape(len(y), -1), "A_wpli Node-Strength Spatial-Z")
eval_loso_fast(Aa_deg, "A_aec  Node-Strength RAW")
eval_loso_fast(spatial_z(data["A_aec"].astype(np.float32).mean(axis=-1)).reshape(len(y), -1), "A_aec  Node-Strength Spatial-Z")
eval_loso_fast(data["c"].astype(np.float32), "Context c (ET + Phys) RAW")

print("\n=== 3. HARD-5 METADATA CHECK (Bad Channels & ET Validity) ===")
cm1d = data["c_mask"][:, 0] if data["c_mask"].ndim > 1 else data["c_mask"]
for s in hard5:
    ms = subs == s
    print(f"  {s} | N={ms.sum():3d} (y0={(y[ms]==0).sum():2d}, y1={(y[ms]==1).sum():3d}) | MeanValidCh={nm[ms].sum(axis=1).mean():4.1f}/64 | ET_valid={cm1d[ms].mean()*100:5.1f}%")

print(f"\nDone in {time.perf_counter()-t0:.1f}s.")
