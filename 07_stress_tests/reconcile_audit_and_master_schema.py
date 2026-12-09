#!/usr/bin/env python3
# Module: 07_complete_audit/13_reconcile_audit_and_master_schema.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 07_complete_audit/13_reconcile_audit_and_master_schema.py

"""
V7 Module 01 -- Phase 0 Foundation (Steps 1, 2, 3-Inventory, 4 & 5-Env Check):
  - Step 1: Forensic reconciliation of the 3 GazeGraph runs (80.15 / 81.03 / 76.34)
            including exact window counts (checking M=6 first-5-windows drop) & configs.
  - Step 2: Builds unified `runs/v7/master_predictions_v7.csv` with exact schema:
            run_id, model, variant, seed, subject, window_idx, block, t_start_s,
            y_true, prob, logit, threshold, config_hash.
  - Step 3: Audits saved `.pt`/`.pth` checkpoints on disk (determines if G1 rerun is needed).
  - Step 4: Automated code-scan Leakage Audit table + Step 5 raw EEG / MNE-ICLabel check.
"""
import argparse
import hashlib
import json
import re
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit as sp_logit
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))


def norm_sub(v):
    s = str(v).strip().lower()
    m = re.search(r"(\d+)", s)
    return f"sub-{int(m.group(1)):02d}" if m else s


def safe_logit(p):
    return sp_logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6))


def file_sha10(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:10] if path.exists() else "missing"


def run_step1_reconciliation(root: Path, out_dir: Path):
    print("=" * 88)
    print(" STEP 1: FORENSIC RECONCILIATION OF GAZEGRAPH RUNS (80.15 / 81.03 / 76.34)")
    print("=" * 88)

    candidates = []
    for pat in [
        "runs/benchmark_results/phase_rigor/predictions_canonical_S29_LOCKED.csv",
        "runs/benchmark_results/phase_rigor/predictions_canonical_S29.csv",
        "runs/benchmark_results/predictions_master.csv",
        "runs/checkpoints_v6/stage1_gg_v6_preds.csv",
        "runs/benchmark_results/stage1_gg_v6_preds.csv",
        "runs/benchmark_results/gazegraph_v6_M3_S29x5_LOCKED.csv",
    ]:
        p = root / pat
        if p.exists():
            candidates.append(p)
    for p in sorted((root / "runs").rglob("*.csv")):
        if "shards" in p.parts:
            continue
        if any(k in p.name.lower() for k in ("stage1_gg", "predictions_canonical", "predictions_master", "gazegraph_v6")):
            if p not in candidates:
                candidates.append(p)

    recon_rows = []
    for p in candidates:
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        cols_l = [c.lower() for c in df.columns]
        if not any("prob" in c for c in cols_l) or not any("y_true" in c or c == "label" for c in cols_l):
            continue
        mcol = next((c for c in df.columns if c.lower() in ("model", "m", "context")), None)
        scol = next((c for c in df.columns if "subj" in c.lower()), None)
        sdcol = next((c for c in df.columns if "seed" in c.lower()), None)
        ycol = next((c for c in df.columns if c.lower() in ("y_true", "label", "y")), None)
        pcol = next((c for c in df.columns if "prob" in c.lower()), None)
        tcol = next((c for c in df.columns if "thresh" in c.lower() or "thr" in c.lower()), None)
        if not scol or not ycol or not pcol:
            continue

        if mcol and df[mcol].dtype == object:
            gg_groups = [(str(mv), g) for mv, g in df.groupby(mcol) if "gazegraph" in str(mv).lower()]
        elif mcol:
            gg_groups = [(f"GazeGraph (M={mv})", g) for mv, g in df.groupby(mcol)]
        else:
            gg_groups = [("GazeGraph", df)]

        for mname, g in gg_groups:
            g = g.copy()
            g["_sub"] = g[scol].map(norm_sub)
            g["_sd"] = g[sdcol].astype(int) if sdcol else 0
            g["_pred"] = (g[pcol].astype(float) >= (g[tcol].astype(float) if tcol else 0.5)).astype(int)

            sub_ba, sub_au, win_counts = [], [], []
            for (s, sd), gs in g.groupby(["_sub", "_sd"]):
                yt = gs[ycol].values.astype(int)
                if len(np.unique(yt)) < 2:
                    continue
                sub_ba.append((s, balanced_accuracy_score(yt, gs["_pred"].values) * 100.0))
                sub_au.append((s, roc_auc_score(yt, gs[pcol].values.astype(float))))
                win_counts.append((s, len(gs), int((yt == 1).sum()), int((yt == 0).sum())))
            if not sub_ba:
                continue
            ba_s = pd.DataFrame(sub_ba, columns=["sub", "ba"]).groupby("sub")["ba"].mean()
            au_s = pd.DataFrame(sub_au, columns=["sub", "au"]).groupby("sub")["au"].mean()
            wc_s = pd.DataFrame(win_counts, columns=["sub", "n_tot", "n_ph", "n_vd"]).groupby("sub").mean()
            recon_rows.append({
                "file": str(p.relative_to(root)), "model_label": mname,
                "n_subjects": len(ba_s), "n_seeds": int(g["_sd"].nunique()),
                "seeds": str(sorted(g["_sd"].unique().tolist())),
                "mean_win_per_sub": round(float(wc_s["n_tot"].mean()), 1),
                "mean_phone_win": round(float(wc_s["n_ph"].mean()), 1),
                "mean_video_win": round(float(wc_s["n_vd"].mean()), 1),
                "total_rows_per_seed": int(round(wc_s["n_tot"].sum())),
                "has_inner_thr": bool(tcol is not None and g[tcol].nunique() > 1),
                "bal_acc_pct": round(float(ba_s.mean()), 2),
                "auroc": round(float(au_s.mean()), 4),
                "file_hash": file_sha10(p),
            })

    # Inspect training script hyperparams (LR, epochs, best_val ckpt, M-1 offset)
    script_meta = {}
    for sc in sorted((root / "scripts").glob("*.py")) if (root / "scripts").exists() else []:
        if any(k in sc.name.lower() for k in ("run_v6_master", "fasttrack", "run_phases2_4", "train")):
            txt = sc.read_text(errors="replace")
            script_meta[sc.name] = {
                "lr_values": sorted(set(re.findall(r"(?:lr|learning_rate)\s*=\s*([0-9eE\.\-]+)", txt)))[:6],
                "epoch_values": sorted(set(re.findall(r"(?:epochs|n_epochs|max_epochs)\s*=\s*(\d+)", txt)))[:6],
                "uses_best_val_ckpt": bool(re.search(r"best_val|best_loss|best_auc|best_ba|early_stop", txt, re.I)),
                "mentions_M_minus_1_offset": bool(re.search(r"M\s*-\s*1|range\(M\s*-\s*1|seq_len|temporal_window", txt)),
            }

    rdf = pd.DataFrame(recon_rows)
    rdf.to_csv(out_dir / "step1_run_reconciliation.csv", index=False)
    (out_dir / "step1_script_configs.json").write_text(json.dumps(script_meta, indent=2))
    if not rdf.empty:
        print(rdf[["file", "model_label", "n_subjects", "n_seeds", "mean_win_per_sub", "mean_phone_win", "mean_video_win", "bal_acc_pct", "auroc"]].to_string(index=False))
    print("\n--- TRAINING SCRIPT CONFIGS ---")
    print(json.dumps(script_meta, indent=2))


def build_master_predictions_v7(root: Path, out_dir: Path):
    print("\n" + "=" * 88)
    print(" STEP 2: BUILDING UNIFIED runs/v7/master_predictions_v7.csv (EXACT SCHEMA)")
    print("=" * 88)
    locked_p = root / "runs" / "benchmark_results" / "phase_rigor" / "predictions_canonical_S29_LOCKED.csv"
    if not locked_p.exists():
        raise SystemExit(f"[FAIL] {locked_p} not found!")
    df = pd.read_csv(locked_p).copy()
    cfg_hash = file_sha10(locked_p)

    df["subject"] = df["subject"].map(norm_sub)
    df["y_true"] = df["y_true"].astype(int)
    df["block"] = np.where(df["y_true"] == 1, "phone", "video")
    df["window_idx"] = df["window"].astype(int)
    df = df.sort_values(["model", "seed", "subject", "block", "window_idx"]).reset_index(drop=True)
    df["t_start_s"] = df.groupby(["model", "seed", "subject", "block"]).cumcount() * 5.0

    is_m6 = df["model"].astype(str).str.contains(r"m\s*=\s*6|\bm6\b", case=False, regex=True)
    df["variant"] = np.where(is_m6, "M6_temporal", "canonical_M1")
    df["run_id"] = "canonical_v6_locked"
    df["prob"] = df["prob"].astype(float)
    df["logit"] = safe_logit(df["prob"].values)
    df["threshold"] = df["threshold"].astype(float)
    df["config_hash"] = cfg_hash

    cols_v7 = [
        "run_id", "model", "variant", "seed", "subject", "window_idx",
        "block", "t_start_s", "y_true", "prob", "logit", "threshold", "config_hash"
    ]
    out_p = out_dir / "master_predictions_v7.csv"
    df[cols_v7].to_csv(out_p, index=False)

    ref = df[(df["model"] == "GazeGraph") & (df["seed"] == df["seed"].min())]
    ph_cnt = ref[ref["block"] == "phone"].groupby("subject").size()
    vd_cnt = ref[ref["block"] == "video"].groupby("subject").size()
    print(f"[PASS STEP 2] Saved {out_p} ({len(df):,} rows, {df['model'].nunique()} models, {df['subject'].nunique()} subs)")
    print(f"  Per-subject windows (GazeGraph): Phone median={ph_cnt.median():.0f} (min={ph_cnt.min()}, max={ph_cnt.max()}) | Video median={vd_cnt.median():.0f} (min={vd_cnt.min()}, max={vd_cnt.max()})")
    return out_p


def audit_checkpoints_and_ica_env(root: Path, out_dir: Path):
    print("\n" + "=" * 88)
    print(" STEP 3 & STEP 5 INVENTORY: CHECKPOINTS ON DISK + RAW EEG + MNE-ICALABEL")
    print("=" * 88)
    pt_files = [p for p in sorted(root.rglob("*.pt")) + sorted(root.rglob("*.pth")) if "venv" not in p.parts]
    print(f"  Saved PyTorch checkpoints (.pt/.pth): {len(pt_files)}")
    for p in pt_files[:10]:
        print(f"    - {p.relative_to(root)} ({p.stat().st_size/1024:.1f} KB)")

    raw_eeg = []
    for ext in ("*.set", "*.edf", "*.bdf", "*.vhdr", "*.fif"):
        for p in sorted((root / "data").rglob(ext)) if (root / "data").exists() else []:
            raw_eeg.append(p)
    print(f"  Raw EEG files in data/ for Step 5 ICA: {len(raw_eeg)}")
    for p in raw_eeg[:5]:
        print(f"    - {p.relative_to(root)}")

    pkgs = {}
    for pkg in ("mne", "mne_icalabel", "torch", "pyriemann", "specparam", "fooof", "wfdb"):
        try:
            pkgs[pkg] = getattr(__import__(pkg), "__version__", "installed")
        except ImportError:
            pkgs[pkg] = "NOT_INSTALLED"
    print(f"  Packages: {pkgs}")
    (out_dir / "step3_step5_env_audit.json").write_text(json.dumps({
        "n_checkpoints": len(pt_files), "sample_ckpts": [str(p) for p in pt_files[:15]],
        "n_raw_eeg": len(raw_eeg), "sample_raw_eeg": [str(p) for p in raw_eeg[:10]], "packages": pkgs
    }, indent=2))


def run_step4_leakage_audit(root: Path, out_dir: Path):
    print("\n" + "=" * 88)
    print(" STEP 4: AUTOMATED LEAKAGE AUDIT (CODE SCAN + STRUCTURED TABLE)")
    print("=" * 88)
    patterns = {
        "filtering": r"filter\(|butter\(|sosfiltfilt|filtfilt|notch",
        "bad_channel": r"bad_ch|node_mask|ransac|find_bads",
        "scalers": r"StandardScaler|RobustScaler|fit_transform",
        "dual_inv_norm": r"dual_inv|invariant_norm|per_subject_norm|zscore|robust_norm",
        "bsa_midpoint": r"\bbsa\b|midpoint|batch_stat|domain_adapt",
        "riemann_ref": r"TangentSpace|riemann|mean_covariance|Covariances",
        "late_fusion": r"late_fusion|Late fusion|stacker",
    }
    hits = {}
    scripts_dir = root / "scripts"
    for key, pat in patterns.items():
        found = []
        if scripts_dir.exists():
            for p in sorted(scripts_dir.glob("*.py")):
                for idx, ln in enumerate(p.read_text(errors="replace").splitlines(), 1):
                    if re.search(pat, ln, re.I):
                        found.append(f"{p.name}:L{idx}: {ln.strip()[:95]}")
                        if len(found) >= 10:
                            break
                if len(found) >= 10:
                    break
        hits[key] = found
    (out_dir / "step4_code_scan_hits.json").write_text(json.dumps(hits, indent=2))

    for k in ("dual_inv_norm", "bsa_midpoint", "riemann_ref", "late_fusion"):
        print(f"  [{k}]:")
        for h in hits[k][:5]:
            print(f"    {h}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    r = Path(args.root)
    out_dir = r / "runs" / "v7"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_step1_reconciliation(r, out_dir)
    build_master_predictions_v7(r, out_dir)
    audit_checkpoints_and_ica_env(r, out_dir)
    run_step4_leakage_audit(r, out_dir)


if __name__ == "__main__":
    main()
