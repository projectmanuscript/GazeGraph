#!/usr/bin/env python3
# Module: 07_complete_audit/20_g4_order_controls_zero_ctx_gpu.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 07_complete_audit/20_g4_order_controls_zero_ctx_gpu.py

"""
V7 Module 27B -- G4 Order Control Zero-Context Diagnostic (Video & Phone 1st vs 2nd Half)
Evaluates GazeGraph with strict zeroed context (c=0, c_mask=0, ablation="no_context_gating"),
deterministic seeds [0, 1, 2], 29-subject LOSO, inner-fold temperature + threshold calibration.
"""
import argparse
import gc
import importlib.util
import os
import re
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import bootstrap, wilcoxon
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "v7_pipeline"))

BOOT_SEED = 2027
SUBS_29 = [f"sub-{i:02d}" for i in range(1, 31) if i != 6]
SEEDS3 = [0, 1, 2]


def norm_sub(v):
    s = str(v).strip().lower()
    m = re.search(r"(\d+)", s)
    return f"sub-{int(m.group(1)):02d}" if m else s


def set_gpu_det(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        pass


def bca_ci(vals, n_resamples=10000, seed=BOOT_SEED):
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan, np.nan, np.nan
    m = float(np.mean(arr))
    if len(arr) < 3 or np.std(arr) < 1e-12:
        return m, m, m
    rng = np.random.default_rng(seed)
    try:
        res = bootstrap((arr,), np.mean, confidence_level=0.95, n_resamples=n_resamples, method="BCa", random_state=rng)
        lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
        if np.isnan(lo) or np.isnan(hi):
            raise ValueError("NaN")
        return m, lo, hi
    except Exception:
        res = bootstrap((arr,), np.mean, confidence_level=0.95, n_resamples=n_resamples, method="percentile", random_state=rng)
        return m, float(res.confidence_interval.low), float(res.confidence_interval.high)


def opt_thr_probs(y, p):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    best_t, best_ba = 0.5, -1.0
    for t in np.linspace(0.10, 0.90, 81):
        ba = balanced_accuracy_score(y, (p >= t).astype(int))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t


def opt_thr_scores(y, scores):
    y, s = np.asarray(y, dtype=int), np.asarray(scores, dtype=float)
    qs = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 97)))
    best_t, best_ba = float(np.median(s)), -1.0
    for t in qs:
        ba = balanced_accuracy_score(y, (s >= t).astype(int))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t


def score_order_df(df_v: pd.DataFrame):
    dm = df_v.copy()
    seeds, subs = sorted(dm["seed"].unique()), sorted(dm["subject"].unique())
    dm["z_subj"] = np.nan
    dm["r4_thr"] = np.nan
    for sd in seeds:
        gsd = dm.loc[dm["seed"] == sd]
        for s in subs:
            idx = gsd.index[gsd["subject"] == s]
            lv = gsd.loc[idx, "logit"].values
            iq = float(np.percentile(lv, 75) - np.percentile(lv, 25))
            dm.loc[idx, "z_subj"] = (lv - float(np.median(lv))) / (iq if iq >= 1e-6 else (float(np.std(lv)) + 1e-6))
        for ts in subs:
            tr_i, te_i = gsd.index[gsd["subject"] != ts], gsd.index[gsd["subject"] == ts]
            dm.loc[te_i, "r4_thr"] = opt_thr_scores(gsd.loc[tr_i, "y_true"].values, dm.loc[tr_i, "z_subj"].values)

    return dm.groupby(["subject", "seed"]).apply(
        lambda g: pd.Series({
            "R1": balanced_accuracy_score(g["y_true"], (g["prob"] >= 0.5).astype(int)) * 100.0,
            "R2": balanced_accuracy_score(g["y_true"], (g["prob"] >= g["threshold"]).astype(int)) * 100.0,
            "R4": balanced_accuracy_score(g["y_true"], (g["z_subj"] >= g["r4_thr"]).astype(int)) * 100.0,
            "AUROC": roc_auc_score(g["y_true"], g["logit"]),
        })
    ).groupby("subject").mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    r = Path(args.root)
    out_dir = r / "runs" / "v7" / "g4_order_controls_zero_ctx"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[G4 ZERO-CTX] Device={device} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})", flush=True)

    import gazegraph_superior_core as ggc
    spec = importlib.util.spec_from_file_location("m10", str(r / "v7_pipeline" / "10_gpu_g1_g2_g3_and_gate1.py"))
    m10 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m10)

    z = np.load(r / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    d_orig = {k: z[k] for k in z.files}
    reg, pos = m10.load_canonical_priors(r, [str(c).strip() for c in d_orig["ch_names"]], device)
    X_inv_all = ggc.extract_neuro_11ch(d_orig["X_node"], d_orig["A_wpli"], d_orig["A_aec"], d_orig["node_mask"])

    y_orig = d_orig["y"].astype(int).ravel()
    half_all = d_orig["half"].astype(int).ravel()
    subs_all = np.array([norm_sub(s) for s in d_orig["subs"]])

    summary_rows = []
    for blk_lbl, bval, tag in [
        ("Video 1st vs 2nd half (Zero Context)", 0, "video_zero_ctx"),
        ("Phone 1st vs 2nd half (Zero Context)", 1, "phone_zero_ctx"),
    ]:
        sh_dir = out_dir / f"shards_{tag}"
        sh_dir.mkdir(parents=True, exist_ok=True)
        keep = (y_orig == bval)

        d_sub = {k: (v[keep].copy() if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(y_orig) else v)
                 for k, v in d_orig.items()}
        d_sub["y"] = half_all[keep].copy()
        for ck in ("c", "c_mask"):
            if ck in d_sub:
                d_sub[ck] = np.zeros_like(d_sub[ck])
        X_sub, subs_sub, y_sub = X_inv_all[keep], subs_all[keep], d_sub["y"]

        all_dfs, t0, n_new = [], time.time(), 0
        tot, done = len(SEEDS3) * len(SUBS_29), 0
        for sd in SEEDS3:
            for s in SUBS_29:
                fp = sh_dir / f"{s}__s{sd}.csv"
                if fp.exists() and fp.stat().st_size > 100:
                    all_dfs.append(pd.read_csv(fp)); done += 1; continue
                te_i = np.where(subs_sub == s)[0]
                if len(te_i) == 0 or len(np.unique(y_sub[te_i])) < 2:
                    done += 1; continue
                tr_i = np.where(subs_sub != s)[0]
                set_gpu_det(sd * 31 + 7)
                tr_rel, va_rel = m10.get_canonical_inner_split(subs_sub[tr_i], sd)
                va_lg, te_lg, _, _, _, _ = ggc._train_single_inner_split(
                    d_sub, X_sub, tr_i[tr_rel], tr_i[va_rel], te_i, reg, pos,
                    ablation="no_context_gating", M_temporal=3, epochs=18, pretrain_epochs=1,
                    seed=sd * 31 + 7, gamma_bsa=3.5, beta_rex=1.5, lam_inv=0.16, lam_l2=0.010,
                    return_model=False,
                )
                ta, tb = ggc.fit_temperature_only(va_lg, y_sub[tr_i[va_rel]])
                va_p = expit(np.clip(ta * va_lg + tb, -20.0, 20.0))
                te_lg_c = np.clip(ta * te_lg + tb, -20.0, 20.0)
                tau = opt_thr_probs(y_sub[tr_i[va_rel]], va_p)
                df_s = pd.DataFrame({
                    "task": tag, "seed": sd, "subject": s, "window_idx": np.arange(len(te_i)),
                    "y_true": y_sub[te_i], "prob": expit(te_lg_c), "logit": te_lg_c, "threshold": tau,
                })
                df_s.to_csv(fp, index=False); all_dfs.append(df_s)
                n_new += 1; done += 1
                if n_new % 15 == 0 or done == tot:
                    print(f"  [{tag:16s}] {done:2d}/{tot} shards ({time.time() - t0:.0f}s)", flush=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        df_full = pd.concat(all_dfs, ignore_index=True)
        df_full.to_csv(out_dir / f"g4_{tag}_predictions.csv", index=False)
        ps = score_order_df(df_full)
        r1m, _, _ = bca_ci(ps["R1"].values)
        r2m, r2lo, r2hi = bca_ci(ps["R2"].values)
        r4m, r4lo, r4hi = bca_ci(ps["R4"].values)
        aum, aulo, auhi = bca_ci(ps["AUROC"].values)
        p_au = float(wilcoxon(ps["AUROC"].values - 0.5).pvalue)
        summary_rows.append({
            "control": blk_lbl, "n_subs": len(ps), "R1_05": r1m,
            "R2_inner": r2m, "R2_lo": r2lo, "R2_hi": r2hi,
            "R4_TTA": r4m, "R4_lo": r4lo, "R4_hi": r4hi,
            "AUROC": aum, "AU_lo": aulo, "AU_hi": auhi, "p_AUROC_vs_0.5": p_au,
        })
        print(f"[DONE {tag:16s}] R2={r2m:.2f}% [{r2lo:.2f},{r2hi:.2f}] | R4={r4m:.2f}% | AUROC={aum:.4f} [{aulo:.4f},{auhi:.4f}] (p vs 0.5={p_au:.4g})", flush=True)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "g4_order_controls_zero_ctx_summary.csv", index=False)
    print("\n=== G4 ZERO-CONTEXT SUMMARY ===")
    print(df_sum.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)


if __name__ == "__main__":
    main()
