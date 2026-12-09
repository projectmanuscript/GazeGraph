#!/usr/bin/env python3
# Module: 01_data_preprocessing/01_stage0_forensic_inventory.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 01_data_preprocessing/01_stage0_forensic_inventory.py

"""
V9 Stage 0 -- Read-Only Forensic Inventory & Steps 1, 2, 5 Root-Cause Audit (~10s, CPU-only)
Modifies ZERO existing files. Writes diagnostic report to runs/v9_canonical_7776/stage0_audit.json.
"""
import json
import re
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
V7 = ROOT / "runs" / "v7"
OUT = ROOT / "runs" / "v9_canonical_7776"
OUT.mkdir(parents=True, exist_ok=True)


def norm_sub(v):
    m = re.search(r"(\d+)", str(v))
    return f"sub-{int(m.group(1)):02d}" if m else str(v)


def opt_thr_scores(y, s):
    y, s = np.asarray(y, dtype=int), np.asarray(s, dtype=float)
    qs = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 97)))
    best_t, best_ba = float(np.median(s)), -1.0
    for t in qs:
        ba = balanced_accuracy_score(y, (s >= t).astype(int))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t


def main():
    print("-" * 72)
    print(" V9 STAGE 0 -- NVIDIA A30 HARDWARE, 145 CHECKPOINTS & STEPS 1, 2, 5, 6, 11, 14 AUDIT")
    print("-" * 72)

    print("\n[0] NVIDIA A30 & PYTORCH ENVIRONMENT")
    try:
        import torch
        print(f"  torch={torch.__version__} | cuda={torch.version.cuda} | n_gpus={torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            pr = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {pr.name} | cc={pr.major}.{pr.minor} | VRAM={pr.total_memory / (1024**3):.1f} GB | SMs={pr.multi_processor_count}")
        print(f"  has fp32_precision API: {hasattr(torch.backends.cuda.matmul, 'fp32_precision')}")
    except Exception as e:
        print(f"  [WARN] torch check failed: {e}")

    print("\n[1] STEP 1 -- CANONICAL 77.76% PREDICTIONS, 145 CHECKPOINTS & DETERMINISM AUDIT")
    g1_csv = V7 / "batch3_g1" / "g1_predictions.csv"
    df_g1 = pd.read_csv(g1_csv)
    df_g1["subject"] = df_g1["subject"].map(norm_sub)
    print(f"  g1_predictions.csv: rows={len(df_g1)} | cols={list(df_g1.columns)}")
    print(f"  seeds={sorted(df_g1['seed'].unique().tolist())} | n_subs={df_g1['subject'].nunique()}")

    ckpt_dirs = sorted(set(p.parent for p in ROOT.rglob("*.pt") if "_BACKUP" not in str(p)))
    print("  Checkpoint directories (.pt files, >=5 files):")
    for d in ckpt_dirs:
        pts = sorted(d.glob("*.pt"))
        if len(pts) >= 5:
            print(f"    {d.relative_to(ROOT)} : {len(pts)} .pt files (sample: {pts[0].name})")

    g1_script = ROOT / "v7_pipeline" / "10_gpu_g1_g2_g3_and_gate1.py"
    if g1_script.exists():
        txt = g1_script.read_text()
        det_hits = [f"L{i+1}: {l.strip()}" for i, l in enumerate(txt.splitlines())
                    if any(k in l for k in ("deterministic", "CUBLAS", "manual_seed", "benchmark", "allow_tf32", "fp32_precision"))]
        print(f"  Determinism flags in 10_gpu_g1_g2_g3_and_gate1.py ({len(det_hits)} hits):")
        for ln in det_hits[:12]:
            print(f"    {ln}")

    print("\n  Large prediction CSVs (>200 KB) across repo (for canonical Band Power, 12 Baselines, 80.15 run):")
    for p in sorted(ROOT.rglob("*pred*.csv")):
        if any(skip in str(p) for skip in ("shards", "fold_cache", "_BACKUP")):
            continue
        sz_kb = p.stat().st_size / 1024
        if sz_kb > 200:
            try:
                head = pd.read_csv(p, nrows=3)
                extra = ""
                if "model" in head.columns:
                    models = pd.read_csv(p, usecols=["model"])["model"].unique().tolist()
                    extra = f" | n_models={len(models)} sample={models[:4]}"
                print(f"    {p.relative_to(ROOT)} ({sz_kb:.0f} KB) | cols={list(head.columns)[:9]}{extra}")
            except Exception:
                pass

    print("\n[2] STEP 2 -- EXACT R4 SCORING DISCREPANCY DIAGNOSIS ON g1_predictions.csv")
    dm = df_g1.copy()
    subs = sorted(dm["subject"].unique())
    seeds = sorted(dm["seed"].unique())
    dm["z_med_iqr"] = np.nan; dm["tau_r4_train"] = np.nan
    for sd in seeds:
        g = dm.loc[dm["seed"] == sd]
        for s in subs:
            idx = g.index[g["subject"] == s]
            lv = g.loc[idx, "logit"].values
            iq = float(np.percentile(lv, 75) - np.percentile(lv, 25))
            dm.loc[idx, "z_med_iqr"] = (lv - float(np.median(lv))) / (iq if iq >= 1e-6 else (float(np.std(lv)) + 1e-6))
        for ts in subs:
            tr_i, te_i = g.index[g["subject"] != ts], g.index[g["subject"] == ts]
            dm.loc[te_i, "tau_r4_train"] = opt_thr_scores(g.loc[tr_i, "y_true"].values, dm.loc[tr_i, "z_med_iqr"].values)

    per_ss = dm.groupby(["subject", "seed"]).apply(lambda g: pd.Series({
        "R1": balanced_accuracy_score(g["y_true"], (g["prob"] >= 0.5).astype(int)) * 100.0,
        "R2": balanced_accuracy_score(g["y_true"], (g["prob"] >= g["threshold"]).astype(int)) * 100.0,
        "R4_train_tau": balanced_accuracy_score(g["y_true"], (g["z_med_iqr"] >= g["tau_r4_train"]).astype(int)) * 100.0,
        "R4_zero_tau": balanced_accuracy_score(g["y_true"], (g["z_med_iqr"] >= 0.0).astype(int)) * 100.0,
        "R6_oracle": max(balanced_accuracy_score(g["y_true"], (g["logit"] >= t).astype(int)) * 100.0
                         for t in np.unique(np.quantile(g["logit"], np.linspace(0.02, 0.98, 97)))),
        "AUROC": roc_auc_score(g["y_true"], g["logit"]),
    }))
    m_A = per_ss.groupby("subject").mean()
    print(f"  [Method A: per-seed med/IQR + train tau]  R1={m_A['R1'].mean():.3f}% | R2={m_A['R2'].mean():.3f}% | "
          f"R4(train tau)={m_A['R4_train_tau'].mean():.3f}% | R4(tau=0)={m_A['R4_zero_tau'].mean():.3f}% | "
          f"R6={m_A['R6_oracle'].mean():.3f}% | AUROC={m_A['AUROC'].mean():.4f}")

    dm["z_mean_sd"] = np.nan; dm["tau_r4_msd"] = np.nan
    for sd in seeds:
        g = dm.loc[dm["seed"] == sd]
        for s in subs:
            idx = g.index[g["subject"] == s]; lv = g.loc[idx, "logit"].values
            dm.loc[idx, "z_mean_sd"] = (lv - float(np.mean(lv))) / (float(np.std(lv)) + 1e-6)
        for ts in subs:
            tr_i, te_i = g.index[g["subject"] != ts], g.index[g["subject"] == ts]
            dm.loc[te_i, "tau_r4_msd"] = opt_thr_scores(g.loc[tr_i, "y_true"].values, dm.loc[tr_i, "z_mean_sd"].values)
    r4_B = dm.groupby(["subject", "seed"]).apply(
        lambda g: balanced_accuracy_score(g["y_true"], (g["z_mean_sd"] >= g["tau_r4_msd"]).astype(int)) * 100.0
    ).groupby("subject").mean().mean()
    print(f"  [Method B: per-seed mean/SD + train tau]  R4={r4_B:.3f}%")

    agg = dm.groupby(["subject", "window_idx"], as_index=False).agg(y_true=("y_true", "first"), logit=("logit", "mean"))
    agg["z"] = np.nan; agg["tau"] = np.nan
    for s in subs:
        idx = agg.index[agg["subject"] == s]; lv = agg.loc[idx, "logit"].values
        iq = float(np.percentile(lv, 75) - np.percentile(lv, 25))
        agg.loc[idx, "z"] = (lv - float(np.median(lv))) / (iq if iq >= 1e-6 else (float(np.std(lv)) + 1e-6))
    for ts in subs:
        tr_i, te_i = agg.index[agg["subject"] != ts], agg.index[agg["subject"] == ts]
        agg.loc[te_i, "tau"] = opt_thr_scores(agg.loc[tr_i, "y_true"].values, agg.loc[tr_i, "z"].values)
    r4_C = agg.groupby("subject").apply(lambda g: balanced_accuracy_score(g["y_true"], (g["z"] >= g["tau"]).astype(int)) * 100.0).mean()
    print(f"  [Method C: seed-avg logit -> med/IQR]     R4={r4_C:.3f}%")

    print("\n[3] STEP 5 -- 77.42% DUPLICATE CHECK (Table 1a BP M=3 vs Table 7 Model E)")
    t1a = V7 / "phase1_cpu_recompute" / "table1_baselines_M3_causal_pooled.csv"
    t7 = V7 / "step11_12_models" / "step11_models_A_to_G_rectified.csv"
    if t1a.exists():
        print("  Table 1a BP row:\n", pd.read_csv(t1a).head(2).to_string(index=False))
    if t7.exists():
        d7 = pd.read_csv(t7)
        print("  Table 7 Model E row:\n", d7[d7.iloc[:, 0].astype(str).str.contains("E_")].to_string(index=False))

    print("\n[4] STEPS 6, 11, 14-15 -- EXACT ASSET PATHS & CHB-MIT PATIENT AUDIT")
    for label, glob_pat in [
        ("Step 10 Fixed Late Fusion", "runs/v7/step10_fusion/*"),
        ("Step 11 Models A-G", "runs/v7/step11_12_models/*"),
        ("G7 App Transfer", "runs/v7/g7_app_transfer/*"),
        ("CHB-MIT Files", "runs/v7/chbmit_replication/*"),
    ]:
        hits = sorted(ROOT.glob(glob_pat))
        print(f"  {label:28s}: {[p.name for p in hits[:14]]}")

    chb_aud = V7 / "chbmit_replication" / "chbmit_audit_per_patient.csv"
    if chb_aud.exists():
        print("\n  CHB-MIT Audit Per Patient:")
        print(pd.read_csv(chb_aud).to_string(index=False))

    print("\n  Where real SpecParam features are extracted/saved:")
    for py in sorted((ROOT / "scripts").glob("*.py")) + sorted((ROOT / "v7_pipeline").glob("*.py")):
        txt = py.read_text(errors="ignore")
        if "specparam" in txt.lower() or "fooof" in txt.lower():
            hits = [f"L{i+1}: {l.strip()[:92]}" for i, l in enumerate(txt.splitlines())
                    if any(k in l.lower() for k in ("specparam", "fooof", "441", "extract_specparam"))]
            if hits:
                print(f"    {py.relative_to(ROOT)} -> {hits[0]}")

    s03 = ROOT / "v7_pipeline" / "03_step8_timing_step13_stats_step16_difficulty.py"
    if s03.exists():
        print("\n  Step 16 (U=13.23) source lines:")
        for i, l in enumerate(s03.read_text().splitlines()):
            if "mannwhitneyu" in l or "app_type" in l:
                print(f"    L{i+1}: {l.strip()}")

    (OUT / "stage0_audit.json").write_text(json.dumps({
        "g1_R1": float(m_A["R1"].mean()), "g1_R2": float(m_A["R2"].mean()),
        "g1_R4_train_tau": float(m_A["R4_train_tau"].mean()),
        "g1_R4_zero_tau": float(m_A["R4_zero_tau"].mean()),
        "g1_R4_mean_sd": float(r4_B), "g1_R4_seed_avg": float(r4_C),
        "g1_R6_oracle": float(m_A["R6_oracle"].mean()), "g1_AUROC": float(m_A["AUROC"].mean()),
    }, indent=2))
    print(f"\n[DONE STAGE 0] Report saved -> {(OUT / 'stage0_audit.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
