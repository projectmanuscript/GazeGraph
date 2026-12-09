#!/usr/bin/env python3
# Module: 06_ablations_and_mechanisms/07_step6_additive_buildup_gpu.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 06_ablations_and_mechanisms/07_step6_additive_buildup_gpu.py

"""
V7 Module 26A -- Ablation Step 6: Additive Build-up From Minimal Base (G2 Spectral-Only)
Strict Rule 1: Anchored to deterministic seeds [0, 1, 2] & shared `batch_full_ref`.
Stages:
  0. step6_0_g2_spectral_base : Spectral nodes + attention only
  1. step6_1_plus_wpli        : + wPLI fine graph (single_conn)
  2. step6_2_plus_aec         : + AEC dual connectivity
  3. step6_3_plus_edge_stream : + Edge stream
  4. step6_4_plus_mixer_jk    : + Cross-band mixer + JK residual
  5. step6_5_plus_context     : Reuses already-saved `no_group_regularisers` (87/87)
  6. step6_6_plus_regularisers: Reuses already-saved `batch_full_ref` (87/87)
"""
import argparse
import gc
import importlib.util
import os
import re
import shutil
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


def clone_dict(d_in: dict) -> dict:
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d_in.items()}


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


def score_df(df_v: pd.DataFrame):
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

    per_sub_seed = dm.groupby(["subject", "seed"]).apply(
        lambda g: pd.Series({
            "R1": balanced_accuracy_score(g["y_true"], (g["prob"] >= 0.5).astype(int)) * 100.0,
            "R2": balanced_accuracy_score(g["y_true"], (g["prob"] >= g["threshold"]).astype(int)) * 100.0,
            "R4": balanced_accuracy_score(g["y_true"], (g["z_subj"] >= g["r4_thr"]).astype(int)) * 100.0,
            "AUROC": roc_auc_score(g["y_true"], g["logit"]),
        })
    )
    per_s = per_sub_seed.groupby("subject").mean()
    ssd = float(per_sub_seed.groupby("seed")["R2"].mean().std(ddof=1)) if len(seeds) > 1 else 0.0
    bshares = []
    for cv in (1, 0):
        sc = dm[dm["y_true"] == cv]
        vt = float(np.var(sc["logit"].values, ddof=1))
        if vt > 1e-12:
            vb = float(np.var(sc.groupby("subject")["logit"].mean().values, ddof=1))
            bshares.append(min(1.0, vb / vt))
    return per_s, float(np.mean(bshares)) if bshares else np.nan, ssd


def run_stage(m10, ggc, d_in: dict, X_in: np.ndarray, reg, pos,
              stage_name: str, core_flag: str, out_dir: Path,
              zero_ctx: bool = True, zero_conn: bool = False, single_wpli: bool = False):
    sh_dir = out_dir / "shards" / stage_name
    sh_dir.mkdir(parents=True, exist_ok=True)
    subs = np.array([norm_sub(s) for s in d_in["subs"]])
    y = d_in["y"].astype(int).ravel()

    d_use = clone_dict(d_in)
    if zero_ctx:
        for ck in ("c", "c_mask"):
            if ck in d_use:
                d_use[ck] = np.zeros_like(d_use[ck])
    if zero_conn:
        d_use["A_wpli"] = np.zeros_like(d_use["A_wpli"])
        d_use["A_aec"] = np.zeros_like(d_use["A_aec"])
        X_use = ggc.extract_neuro_11ch(d_use["X_node"], d_use["A_wpli"], d_use["A_aec"], d_use["node_mask"])
    elif single_wpli:
        d_use["A_aec"] = d_use["A_wpli"].copy()
        X_use = ggc.extract_neuro_11ch(d_use["X_node"], d_use["A_wpli"], d_use["A_aec"], d_use["node_mask"])
    else:
        X_use = X_in

    all_dfs, t0, n_new = [], time.time(), 0
    tot, done = len(SEEDS3) * len(SUBS_29), 0
    for sd in SEEDS3:
        for s in SUBS_29:
            fp = sh_dir / f"{s}__s{sd}.csv"
            if fp.exists() and fp.stat().st_size > 100:
                all_dfs.append(pd.read_csv(fp))
                done += 1
                continue
            set_gpu_det(sd * 31 + 7)
            tr_i, te_i = np.where(subs != s)[0], np.where(subs == s)[0]
            tr_rel, va_rel = m10.get_canonical_inner_split(subs[tr_i], sd)
            va_lg, te_lg, _, _, _, _ = ggc._train_single_inner_split(
                d_use, X_use, tr_i[tr_rel], tr_i[va_rel], te_i, reg, pos,
                ablation=core_flag, M_temporal=3, epochs=18, pretrain_epochs=1,
                seed=sd * 31 + 7, gamma_bsa=0.0, beta_rex=0.0, lam_inv=0.0, lam_l2=0.010,
                return_model=False,
            )
            ta, tb = ggc.fit_temperature_only(va_lg, y[tr_i[va_rel]])
            va_p = expit(np.clip(ta * va_lg + tb, -20.0, 20.0))
            te_lg_c = np.clip(ta * te_lg + tb, -20.0, 20.0)
            tau = opt_thr_probs(y[tr_i[va_rel]], va_p)
            y_te = y[te_i]
            t_start = np.zeros(len(y_te), dtype=float)
            for bv in (0, 1):
                bi = np.where(y_te == bv)[0]
                t_start[bi] = np.arange(len(bi)) * 5.0
            df_s = pd.DataFrame({
                "run_id": "p2d_step6_additive", "model": f"GazeGraph ({stage_name})", "variant": stage_name,
                "seed": sd, "subject": s, "window_idx": np.arange(len(y_te)),
                "block": np.where(y_te == 1, "phone", "video"), "t_start_s": t_start,
                "y_true": y_te, "prob": expit(te_lg_c), "logit": te_lg_c, "threshold": tau,
                "config_hash": f"step6_{stage_name}_flag={core_flag}",
            })
            df_s.to_csv(fp, index=False)
            all_dfs.append(df_s)
            n_new += 1
            done += 1
            if n_new % 10 == 0 or done == tot:
                print(f"    [{stage_name:26s}] {done:2d}/{tot} shards ({time.time()-t0:.0f}s)", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    df_full = pd.concat(all_dfs, ignore_index=True)
    df_full.to_csv(out_dir / f"{stage_name}_predictions.csv", index=False)
    ps, bsh, ssd = score_df(df_full)
    print(f"  [DONE {stage_name:26s}] new={n_new:2d} | R1={ps['R1'].mean():5.2f}% | R2={ps['R2'].mean():5.2f}% (sd={ssd:.2f}) | R4={ps['R4'].mean():5.2f}% | AUROC={ps['AUROC'].mean():.4f} | BShare={bsh*100:.1f}% ({time.time()-t0:.0f}s)", flush=True)
    return df_full, ps, bsh, ssd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    r = Path(args.root)
    out_dir = r / "runs" / "v7" / "phase2d_step6_additive"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[STEP 6 ADDITIVE] Device={device} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})", flush=True)

    import gazegraph_superior_core as ggc
    spec = importlib.util.spec_from_file_location("m10", str(r / "v7_pipeline" / "10_gpu_g1_g2_g3_and_gate1.py"))
    m10 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m10)

    z_orig = np.load(r / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    d_orig = {k: z_orig[k] for k in z_orig.files}
    reg, pos = m10.load_canonical_priors(r, [str(c).strip() for c in d_orig["ch_names"]], device)
    X_orig = ggc.extract_neuro_11ch(d_orig["X_node"], d_orig["A_wpli"], d_orig["A_aec"], d_orig["node_mask"])

    stages = [
        ("step6_0_g2_spectral_base", "no_fine_graph+no_edge_stream+no_cross_band_mixer+no_jk_residual+no_context_gating+no_bsa_precond+no_vrex+no_midpoint_inv", True, True, False),
        ("step6_1_plus_wpli",        "single_conn+no_edge_stream+no_cross_band_mixer+no_jk_residual+no_context_gating+no_bsa_precond+no_vrex+no_midpoint_inv", True, False, True),
        ("step6_2_plus_aec",         "no_edge_stream+no_cross_band_mixer+no_jk_residual+no_context_gating+no_bsa_precond+no_vrex+no_midpoint_inv", True, False, False),
        ("step6_3_plus_edge_stream", "no_cross_band_mixer+no_jk_residual+no_context_gating+no_bsa_precond+no_vrex+no_midpoint_inv", True, False, False),
        ("step6_4_plus_mixer_jk",    "no_context_gating+no_bsa_precond+no_vrex+no_midpoint_inv", True, False, False),
    ]

    results = []
    for st_name, flg, z_ctx, z_conn, s_wpli in stages:
        _, ps, bsh, ssd = run_stage(m10, ggc, d_orig, X_orig, reg, pos, st_name, flg, out_dir,
                                    zero_ctx=z_ctx, zero_conn=z_conn, single_wpli=s_wpli)
        results.append((st_name, ps, bsh, ssd))

    for st_name, src_csv in [
        ("step6_5_plus_context", r / "runs" / "v7" / "phase2_group_ablations" / "no_group_regularisers_predictions.csv"),
        ("step6_6_plus_regularisers_full", r / "runs" / "v7" / "phase2_group_ablations" / "batch_full_ref_predictions.csv"),
    ]:
        if src_csv.exists():
            shutil.copy2(src_csv, out_dir / f"{st_name}_predictions.csv")
            ps, bsh, ssd = score_df(pd.read_csv(src_csv))
            results.append((st_name, ps, bsh, ssd))

    rows, prev_ps = [], None
    for st_name, ps, bsh, ssd in results:
        if prev_ps is None:
            d_r4, p_r4, d_au, p_au = 0.0, np.nan, 0.0, np.nan
        else:
            ci = ps.index.intersection(prev_ps.index)
            diff_r4 = (ps.loc[ci, "R4"] - prev_ps.loc[ci, "R4"]).values
            diff_au = (ps.loc[ci, "AUROC"] - prev_ps.loc[ci, "AUROC"]).values
            d_r4, d_au = bca_ci(diff_r4)[0], bca_ci(diff_au)[0]
            p_r4 = float(wilcoxon(diff_r4).pvalue) if np.any(diff_r4 != 0) else 1.0
            p_au = float(wilcoxon(diff_au).pvalue) if np.any(diff_au != 0) else 1.0
        rows.append({
            "Stage": st_name, "R1_05": float(ps["R1"].mean()), "R2_inner": float(ps["R2"].mean()),
            "R4_TTA": float(ps["R4"].mean()), "marginal_dR4_pp": d_r4, "p_step_R4": p_r4,
            "AUROC": float(ps["AUROC"].mean()), "marginal_dAUROC": d_au, "p_step_AU": p_au,
            "between_subj_var_share": bsh, "seed_sd_R2": ssd,
        })
        prev_ps = ps

    df_sum = pd.DataFrame(rows)
    df_sum.to_csv(out_dir / "step6_additive_buildup_marginal_summary.csv", index=False)
    print("\n" + "=" * 96 + "\n [PASS STEP 6 ADDITIVE SUMMARY]\n" + "=" * 96)
    print(df_sum.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)


if __name__ == "__main__":
    main()
