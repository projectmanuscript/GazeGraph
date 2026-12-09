#!/usr/bin/env python3
# Module: 07_complete_audit/22_parity_ica_and_oot5_final_gpu.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 07_complete_audit/22_parity_ica_and_oot5_final_gpu.py

"""
V7 Module 28B -- Final GPU Wave:
  1) 100%-Parity ICA Finalization (reuses cached 29-subject per_subject_cache/*.npz,
     applies EXACT sanitize_single_window_for_t1 from scripts/master_midl2027_pipeline.py,
     asserts 0-removed MAE < 1e-3 & r > 0.9999, builds thr08/thr07 NPZs, refits BP+LR)
  2) Item 9 Channel-Loss Paired Diffs (GazeGraph - Band Power at 50%, 70%, 90% loss)
  3) Dual-GPU Parallel Runs:
       --phase gpu0 : ica_v2_thr08_5band (3s) + ica_v2_thr07_5band (3s)
       --phase gpu1 : ica_v2_thr08_nogamma (3s) + orig_nogamma (3s) + Out-of-Time Half0->Half1 (5s)
  4) Auto-Summarize (--phase summarize)
"""
import argparse
import gc
import importlib.util
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import bootstrap, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import RobustScaler, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "v7_pipeline"))

BOOT_SEED = 2027
SUBS_29 = [f"sub-{i:02d}" for i in range(1, 31) if i != 6]
SEEDS3 = [0, 1, 2]
SEEDS5 = [0, 1, 2, 3, 4]


def norm_sub(v):
    s = str(v).strip().lower()
    m = re.search(r"(\d+)", s)
    return f"sub-{int(m.group(1)):02d}" if m else s


def sanitize_x_node_exact(X_raw: np.ndarray, node_mask: np.ndarray) -> np.ndarray:
    """Exact 1:1 copy of X_node normalization in scripts/master_midl2027_pipeline.py:sanitize_single_window_for_t1."""
    X_clean = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    mask_f = node_mask[:, None, :, None].astype(np.float32)
    n_valid = np.maximum(1.0, mask_f.sum(axis=2, keepdims=True))

    theta_minus_alpha = X_clean[:, 1:2, :, 0] - X_clean[:, 2:3, :, 0]
    X_clean[:, :, :, 2] = np.repeat(theta_minus_alpha, 5, axis=1)

    mean_joint = (X_clean * mask_f).sum(axis=(1, 2), keepdims=True) / (5.0 * n_valid)
    std_joint = np.sqrt(
        (((X_clean - mean_joint) * mask_f) ** 2).sum(axis=(1, 2), keepdims=True) / (5.0 * n_valid) + 1e-5
    )
    X_clean = ((X_clean - mean_joint) / std_joint) * mask_f
    return X_clean


def bca_ci(vals, n_resamples=10000, seed=BOOT_SEED, conf=0.95):
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan, np.nan, np.nan
    m = float(np.mean(arr))
    if len(arr) < 3 or np.std(arr) < 1e-12:
        return m, m, m
    rng = np.random.default_rng(seed)
    try:
        res = bootstrap((arr,), np.mean, confidence_level=conf, n_resamples=n_resamples, method="BCa", random_state=rng)
        lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
        if np.isnan(lo) or np.isnan(hi):
            raise ValueError("NaN")
        return m, lo, hi
    except Exception:
        res = bootstrap((arr,), np.mean, confidence_level=conf, n_resamples=n_resamples, method="percentile", random_state=rng)
        return m, float(res.confidence_interval.low), float(res.confidence_interval.high)


def tost_wilcoxon(diffs, sesoi: float, alpha: float = 0.05):
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    m, lo95, hi95 = bca_ci(d, conf=0.95)
    _, lo90, hi90 = bca_ci(d, conf=0.90)
    p_two = float(wilcoxon(d).pvalue) if len(d) >= 5 and np.any(d != 0) else 1.0
    p_gt = float(wilcoxon(d + sesoi, alternative="greater").pvalue) if len(d) >= 5 else 1.0
    p_lt = float(wilcoxon(d - sesoi, alternative="less").pvalue) if len(d) >= 5 else 1.0
    p_tost = max(p_gt, p_lt)
    if p_two < alpha and lo95 > 0:
        verdict = "Lower_than_Orig"
    elif p_two < alpha and hi95 < 0:
        verdict = "Higher_than_Orig"
    elif p_tost < alpha and lo90 > -sesoi and hi90 < sesoi:
        verdict = "Equivalent"
    else:
        verdict = "Inconclusive"
    return {"mean": m, "lo95": lo95, "hi95": hi95, "p_two": p_two, "p_tost": p_tost, "verdict": verdict}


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
    dm["z_subj"] = np.nan; dm["r4_thr"] = np.nan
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


def run_linear_parity_baselines(d_orig, d_ica08, d_ica07, out_dir: Path):
    print("\n--- [LINEAR PARITY CHECK] BAND POWER + LR (ORIG vs 100%-PARITY ICA) ---", flush=True)
    subs = np.array([norm_sub(s) for s in d_orig["subs"]])
    y = d_orig["y"].astype(int).ravel()
    active_ch = np.where(d_orig["node_mask"].astype(bool).mean(axis=0) > 0.5)[0]

    def eval_bp(X_node, n_bands, name):
        X = np.nan_to_num(X_node[:, :n_bands, active_ch, 0].reshape(len(y), -1).astype(float), nan=0.0)
        rows = []
        for ts in SUBS_29:
            tr_m, te_m = (subs != ts), (subs == ts)
            sc = StandardScaler().fit(X[tr_m])
            X_tr, X_te = sc.transform(X[tr_m]), sc.transform(X[te_m])
            va_rel = np.isin(subs[tr_m], sorted(np.unique(subs[tr_m]).tolist())[::5])
            clf_in = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=42).fit(X_tr[~va_rel], y[tr_m][~va_rel])
            tau = opt_thr_probs(y[tr_m][va_rel], clf_in.predict_proba(X_tr[va_rel])[:, 1])
            clf = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=42).fit(X_tr, y[tr_m])
            lg, pr = clf.decision_function(X_te), clf.predict_proba(X_te)[:, 1]
            for i_w in range(len(lg)):
                rows.append({"model": name, "seed": 0, "subject": ts, "window_idx": i_w,
                             "y_true": int(y[te_m][i_w]), "prob": float(pr[i_w]), "logit": float(lg[i_w]), "threshold": float(tau)})
        df_m = pd.DataFrame(rows)
        df_m.to_csv(out_dir / f"{name}_predictions.csv", index=False)
        return score_df(df_m)

    ref_ps, rows = None, []
    for name, Xn, nb in [
        ("BP_LR_Orig_5band", d_orig["X_node"], 5),
        ("BP_LR_Orig_NoGamma", d_orig["X_node"], 4),
        ("BP_LR_ICA08_5band", d_ica08["X_node"], 5),
        ("BP_LR_ICA08_NoGamma", d_ica08["X_node"], 4),
        ("BP_LR_ICA07_5band", d_ica07["X_node"], 5),
    ]:
        ps, bsh, _ = eval_bp(Xn, nb, name)
        if ref_ps is None:
            ref_ps = ps
            d_r4, d_au, p_r4, p_au = 0.0, 0.0, np.nan, np.nan
        else:
            t4 = tost_wilcoxon((ps["R4"] - ref_ps["R4"]).values, 1.0)
            ta = tost_wilcoxon((ps["AUROC"] - ref_ps["AUROC"]).values, 0.01)
            d_r4, d_au, p_r4, p_au = t4["mean"], ta["mean"], t4["p_two"], ta["p_two"]
        rows.append({
            "model": name, "R1_05": float(ps["R1"].mean()), "R2_inner": float(ps["R2"].mean()),
            "R4_TTA": float(ps["R4"].mean()), "dR4_vs_Orig": d_r4, "p_R4": p_r4,
            "AUROC": float(ps["AUROC"].mean()), "dAU_vs_Orig": d_au, "p_AU": p_au, "BShare": bsh,
        })
    df_bp = pd.DataFrame(rows)
    df_bp.to_csv(out_dir / "ica_v2_parity_bandpower_lr_summary.csv", index=False)
    print(df_bp.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)


def run_item9_channel_loss_paired_diffs(root: Path, d_orig: dict):
    print("\n--- [ITEM 9] PAIRED CHANNEL-LOSS CONTRASTS (GAZEGRAPH - BAND POWER AT 50/70/90% LOSS) ---", flush=True)
    g1_raw_p = root / "runs" / "v7" / "step6_gate1" / "step6_gate1_gazegraph_raw_folds.csv"
    out_p = root / "runs" / "v7" / "phase1_cpu_recompute" / "item9_channel_loss_paired_gg_minus_bp.csv"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if not g1_raw_p.exists():
        print("  [WARN] Missing step6_gate1_gazegraph_raw_folds.csv"); return

    df_gg = pd.read_csv(g1_raw_p)
    df_gg["subject"] = df_gg["subject"].map(norm_sub)
    gg_per_sub = df_gg.groupby(["test", "subject"])[["bal_acc", "auroc"]].mean()

    n_masks_gg = "1 per (subject, seed) = 5 total per subject"
    fp_gg = root / "v7_pipeline" / "10b_fast_gate1_destruction.py"
    if fp_gg.exists():
        m = re.search(r"range\((\d+)\).*mask|n_draws\s*=\s*(\d+)|n_masks\s*=\s*(\d+)", fp_gg.read_text(), re.I)
        if m:
            val = next(x for x in m.groups() if x is not None)
            n_masks_gg = f"{val} per (subject, seed)"

    subs = np.array([norm_sub(s) for s in d_orig["subs"]])
    y = d_orig["y"].astype(int).ravel()
    active_ch = np.where(d_orig["node_mask"].astype(bool).mean(axis=0) > 0.5)[0]
    X_all = np.nan_to_num(d_orig["X_node"][:, :, active_ch, 0].astype(float), nan=0.0)

    bp_sub = {t: {} for t in ("D0_none_repro", "D8_mask_50pct", "D8_mask_70pct", "D8_mask_90pct")}
    N_BP_MASKS = 10
    for si, ts in enumerate(SUBS_29):
        tr_m, te_m = (subs != ts), (subs == ts)
        X_tr_2d = X_all[tr_m].reshape(int(tr_m.sum()), -1)
        sc = RobustScaler().fit(X_tr_2d)
        clf = LogisticRegression(C=0.20, max_iter=1000, class_weight="balanced", random_state=97).fit(sc.transform(X_tr_2d), y[tr_m])

        p0 = clf.predict_proba(sc.transform(X_all[te_m].reshape(int(te_m.sum()), -1)))[:, 1]
        bp_sub["D0_none_repro"][ts] = (balanced_accuracy_score(y[te_m], (p0 >= 0.5).astype(int)) * 100.0, roc_auc_score(y[te_m], p0))

        for tname, frac in [("D8_mask_50pct", 0.50), ("D8_mask_70pct", 0.70), ("D8_mask_90pct", 0.90)]:
            bas, aus = [], []
            n_drop = int(round(frac * len(active_ch)))
            for mk in range(N_BP_MASKS):
                rng = np.random.default_rng(202700 + si * 100 + mk * 10 + int(frac * 100))
                drop_idx = rng.choice(len(active_ch), size=n_drop, replace=False)
                X_te_m = X_all[te_m].copy()
                X_te_m[:, :, drop_idx] = 0.0
                pm = clf.predict_proba(sc.transform(X_te_m.reshape(int(te_m.sum()), -1)))[:, 1]
                bas.append(balanced_accuracy_score(y[te_m], (pm >= 0.5).astype(int)) * 100.0)
                aus.append(roc_auc_score(y[te_m], pm))
            bp_sub[tname][ts] = (float(np.mean(bas)), float(np.mean(aus)))

    rows = []
    for tname, label in [
        ("D0_none_repro", "0% loss (Clean)"),
        ("D8_mask_50pct", "50% channel loss"),
        ("D8_mask_70pct", "70% channel loss"),
        ("D8_mask_90pct", "90% channel loss"),
    ]:
        gg_ba = np.array([gg_per_sub.loc[(tname, s), "bal_acc"] for s in SUBS_29])
        gg_au = np.array([gg_per_sub.loc[(tname, s), "auroc"] for s in SUBS_29])
        bp_ba = np.array([bp_sub[tname][s][0] for s in SUBS_29])
        bp_au = np.array([bp_sub[tname][s][1] for s in SUBS_29])

        dba, dba_lo, dba_hi = bca_ci(gg_ba - bp_ba)
        dau, dau_lo, dau_hi = bca_ci(gg_au - bp_au)
        rows.append({
            "condition": label, "test_key": tname, "n_subs": 29,
            "gg_masks_spec": n_masks_gg, "bp_masks_spec": f"{N_BP_MASKS} random masks/subject",
            "GG_BalAcc": float(gg_ba.mean()), "BP_BalAcc": float(bp_ba.mean()),
            "Delta_BalAcc_GG_minus_BP": dba, "dBA_lo95": dba_lo, "dBA_hi95": dba_hi,
            "p_wilcoxon_BA": float(wilcoxon(gg_ba - bp_ba).pvalue),
            "GG_AUROC": float(gg_au.mean()), "BP_AUROC": float(bp_au.mean()),
            "Delta_AUROC_GG_minus_BP": dau, "dAU_lo95": dau_lo, "dAU_hi95": dau_hi,
            "p_wilcoxon_AU": float(wilcoxon(gg_au - bp_au).pvalue),
        })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_p, index=False)
    print(df_out[["condition", "GG_BalAcc", "BP_BalAcc", "Delta_BalAcc_GG_minus_BP", "p_wilcoxon_BA",
                  "GG_AUROC", "BP_AUROC", "Delta_AUROC_GG_minus_BP", "p_wilcoxon_AU"]].to_string(
        index=False, float_format=lambda v: f"{v:.3f}"), flush=True)


def phase_build_fast(root: Path, out_dir: Path):
    print("=" * 96 + "\n [PHASE BUILD FAST] EXACT sanitize_single_window_for_t1 PARITY GATE (REUSING 29-SUB CACHE)\n" + "=" * 96, flush=True)
    z_orig = np.load(root / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    d_orig = {k: z_orig[k] for k in z_orig.files}
    orig_subs = np.array([norm_sub(s) for s in d_orig["subs"]])
    ordered_subs = []
    for s in orig_subs:
        if not ordered_subs or ordered_subs[-1] != s:
            ordered_subs.append(s)
    sub_cache = out_dir / "per_subject_cache"

    def concat_tag(tag):
        xs, wps, aes, ys, hs, sbs = [], [], [], [], [], []
        for s in ordered_subs:
            d = np.load(sub_cache / f"{s}_{tag}.npz", allow_pickle=True)
            xs.append(d["X_node_raw"]); wps.append(d["A_wpli"]); aes.append(d["A_aec"])
            ys.append(d["y"]); hs.append(d["half"]); sbs.append(np.full(len(d["y"]), s))
        return np.concatenate(xs), np.concatenate(wps), np.concatenate(aes), np.concatenate(ys), np.concatenate(hs), np.concatenate(sbs)

    nm = d_orig["node_mask"].astype(bool)
    m3 = np.broadcast_to(nm[:, None, :], d_orig["X_node"].shape[:3])
    X0_raw, wp0, ae0, y0, _, s0 = concat_tag("zero_rem")
    assert len(y0) == len(d_orig["y"]) and np.array_equal(y0, d_orig["y"].astype(int).ravel()) and np.array_equal(s0, orig_subs)

    X0_san = sanitize_x_node_exact(X0_raw, nm)
    X_orig = d_orig["X_node"].astype(np.float32)

    mae_wp = float(np.mean(np.abs(wp0.astype(np.float32) - d_orig["A_wpli"].astype(np.float32))))
    mae_ae = float(np.mean(np.abs(ae0.astype(np.float32) - d_orig["A_aec"].astype(np.float32))))
    mae_x = float(np.mean(np.abs(X0_san[m3] - X_orig[m3])))
    max_x = float(np.max(np.abs(X0_san[m3] - X_orig[m3])))
    corr_x = float(np.corrcoef(X0_san[m3].ravel(), X_orig[m3].ravel())[0, 1])
    per_ch_mae = {f"ch{f}": float(np.mean(np.abs(X0_san[..., f][m3] - X_orig[..., f][m3]))) for f in range(10)}

    parity = {
        "n_windows": int(len(y0)), "n_windows_match": True,
        "mae_A_wpli_0rem_vs_orig": mae_wp, "mae_A_aec_0rem_vs_orig": mae_ae,
        "mae_X_node_0rem_vs_orig": mae_x, "max_abs_X_node_0rem_vs_orig": max_x,
        "corr_X_node_0rem_vs_orig": corr_x, "per_ch_mae": per_ch_mae,
        "PARITY_PASSED": bool(mae_wp < 1e-3 and mae_ae < 1e-3 and mae_x < 1e-3 and corr_x > 0.9999),
    }
    (out_dir / "ica_v2_parity_audit.json").write_text(json.dumps(parity, indent=2))
    print("\n=== EXACT 0-COMPONENT-REMOVED PARITY AUDIT ===")
    print(json.dumps(parity, indent=2), flush=True)
    if not parity["PARITY_PASSED"]:
        raise RuntimeError(f"PARITY GATE FAILED! mae_x={mae_x}, corr_x={corr_x}")

    saved = {}
    for tag in ("thr08", "thr07"):
        Xr, wp, ae, _, _, _ = concat_tag(tag)
        X_san = sanitize_x_node_exact(Xr, nm)
        d_out = {k: d_orig[k] for k in d_orig.keys()}
        d_out["X_node"] = X_san
        d_out["A_wpli"] = wp.astype(np.float16)
        d_out["A_aec"] = ae.astype(np.float16)
        out_npz = out_dir / f"dataset_ica_v2_parity_{tag}.npz"
        np.savez_compressed(out_npz, **d_out)
        saved[tag] = d_out
        print(f"  [SAVED 100%-PARITY NPZ] {out_npz} | A_aec mean={float(ae.astype(np.float32).mean()):.4f} | X_node ch0 std={float(X_san[..., 0][m3].std()):.4f}", flush=True)

    run_linear_parity_baselines(d_orig, saved["thr08"], saved["thr07"], out_dir)
    run_item9_channel_loss_paired_diffs(root, d_orig)
    print("[PASS PHASE BUILD FAST]", flush=True)


def set_gpu_det(seed: int):
    import torch
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        pass


def run_gpu_ica_variant(root: Path, out_dir: Path, vname: str, npz_path: Path, zero_gamma: bool = False):
    import torch
    import gazegraph_superior_core as ggc
    spec = importlib.util.spec_from_file_location("m10", str(root / "v7_pipeline" / "10_gpu_g1_g2_g3_and_gate1.py"))
    m10 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m10)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    z = np.load(npz_path, allow_pickle=True)
    d_use = {k: z[k].copy() if isinstance(z[k], np.ndarray) else z[k] for k in z.files}
    if zero_gamma:
        d_use["X_node"][:, 4, :, :] = 0.0
        d_use["A_wpli"][:, 4, :, :] = 0.0
        d_use["A_aec"][:, 4, :, :] = 0.0

    reg, pos = m10.load_canonical_priors(root, [str(c).strip() for c in d_use["ch_names"]], device)
    X_inv = ggc.extract_neuro_11ch(d_use["X_node"], d_use["A_wpli"], d_use["A_aec"], d_use["node_mask"])
    subs = np.array([norm_sub(s) for s in d_use["subs"]])
    y = d_use["y"].astype(int).ravel()

    sh_dir = out_dir / "shards" / vname
    sh_dir.mkdir(parents=True, exist_ok=True)
    all_dfs, t0, n_new = [], time.time(), 0
    tot, done = len(SEEDS3) * len(SUBS_29), 0
    for sd in SEEDS3:
        for s in SUBS_29:
            fp = sh_dir / f"{s}__s{sd}.csv"
            if fp.exists() and fp.stat().st_size > 100:
                all_dfs.append(pd.read_csv(fp)); done += 1; continue
            set_gpu_det(sd * 31 + 7)
            tr_i, te_i = np.where(subs != s)[0], np.where(subs == s)[0]
            tr_rel, va_rel = m10.get_canonical_inner_split(subs[tr_i], sd)
            va_lg, te_lg, _, _, _, _ = ggc._train_single_inner_split(
                d_use, X_inv, tr_i[tr_rel], tr_i[va_rel], te_i, reg, pos,
                ablation="full", M_temporal=3, epochs=18, pretrain_epochs=1,
                seed=sd * 31 + 7, gamma_bsa=3.5, beta_rex=1.5, lam_inv=0.16, lam_l2=0.010,
                return_model=False,
            )
            ta, tb = ggc.fit_temperature_only(va_lg, y[tr_i[va_rel]])
            va_p = expit(np.clip(ta * va_lg + tb, -20.0, 20.0))
            te_lg_c = np.clip(ta * te_lg + tb, -20.0, 20.0)
            tau = opt_thr_probs(y[tr_i[va_rel]], va_p)
            df_s = pd.DataFrame({
                "run_id": "ica_v2_parity", "model": f"GazeGraph ({vname})", "variant": vname,
                "seed": sd, "subject": s, "window_idx": np.arange(len(te_i)),
                "y_true": y[te_i], "prob": expit(te_lg_c), "logit": te_lg_c, "threshold": tau,
            })
            df_s.to_csv(fp, index=False); all_dfs.append(df_s)
            n_new += 1; done += 1
            if n_new % 15 == 0 or done == tot:
                print(f"    [{vname:24s}] {done:2d}/{tot} shards ({time.time() - t0:.0f}s)", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    df_full = pd.concat(all_dfs, ignore_index=True)
    df_full.to_csv(out_dir / f"{vname}_predictions.csv", index=False)
    ps, bsh, ssd = score_df(df_full)
    print(f"  [DONE {vname:24s}] R1={ps['R1'].mean():5.2f}% | R2={ps['R2'].mean():5.2f}% (sd={ssd:.2f}) | R4={ps['R4'].mean():5.2f}% | AUROC={ps['AUROC'].mean():.4f} | BShare={bsh*100:.1f}% ({time.time()-t0:.0f}s)", flush=True)


def run_gpu_oot_5seed(root: Path):
    import torch
    import gazegraph_superior_core as ggc
    spec = importlib.util.spec_from_file_location("m10", str(root / "v7_pipeline" / "10_gpu_g1_g2_g3_and_gate1.py"))
    m10 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m10)

    oot_dir = root / "runs" / "v7" / "oot_5seed_half0_to_half1"
    sh_dir = oot_dir / "shards"
    sh_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    z = np.load(root / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    d_use = {k: z[k] for k in z.files}
    reg, pos = m10.load_canonical_priors(root, [str(c).strip() for c in d_use["ch_names"]], device)
    X_inv = ggc.extract_neuro_11ch(d_use["X_node"], d_use["A_wpli"], d_use["A_aec"], d_use["node_mask"])
    subs = np.array([norm_sub(s) for s in d_use["subs"]])
    y = d_use["y"].astype(int).ravel()
    half = d_use["half"].astype(int).ravel()

    print("\n--- [GPU 1] OUT-OF-TIME EVALUATION (HALF 0 -> HALF 1, 5 SEEDS x 29 LOSO = 145 SHARDS) ---", flush=True)
    all_dfs, t0, n_new = [], time.time(), 0
    tot, done = len(SEEDS5) * len(SUBS_29), 0
    for sd in SEEDS5:
        for s in SUBS_29:
            fp = sh_dir / f"{s}__s{sd}.csv"
            if fp.exists() and fp.stat().st_size > 100:
                all_dfs.append(pd.read_csv(fp)); done += 1; continue
            set_gpu_det(sd * 31 + 7)
            tr_i = np.where((subs != s) & (half == 0))[0]
            te_i = np.where((subs == s) & (half == 1))[0]
            tr_rel, va_rel = m10.get_canonical_inner_split(subs[tr_i], sd)
            va_lg, te_lg, _, _, _, _ = ggc._train_single_inner_split(
                d_use, X_inv, tr_i[tr_rel], tr_i[va_rel], te_i, reg, pos,
                ablation="full", M_temporal=3, epochs=18, pretrain_epochs=1,
                seed=sd * 31 + 7, gamma_bsa=3.5, beta_rex=1.5, lam_inv=0.16, lam_l2=0.010,
                return_model=False,
            )
            ta, tb = ggc.fit_temperature_only(va_lg, y[tr_i[va_rel]])
            va_p = expit(np.clip(ta * va_lg + tb, -20.0, 20.0))
            te_lg_c = np.clip(ta * te_lg + tb, -20.0, 20.0)
            tau = opt_thr_probs(y[tr_i[va_rel]], va_p)
            df_s = pd.DataFrame({
                "run_id": "oot_5seed", "model": "GazeGraph (OOT Half0->Half1)", "variant": "oot_half0_to_half1_5seed",
                "seed": sd, "subject": s, "window_idx": np.arange(len(te_i)),
                "y_true": y[te_i], "prob": expit(te_lg_c), "logit": te_lg_c, "threshold": tau,
            })
            df_s.to_csv(fp, index=False); all_dfs.append(df_s)
            n_new += 1; done += 1
            if n_new % 20 == 0 or done == tot:
                print(f"    [oot_5seed_h0_to_h1      ] {done:3d}/{tot} shards ({time.time() - t0:.0f}s)", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    df_full = pd.concat(all_dfs, ignore_index=True)
    df_full.to_csv(oot_dir / "oot_half0_to_half1_5seed_predictions.csv", index=False)
    ps, bsh, ssd = score_df(df_full)
    r1m, r1lo, r1hi = bca_ci(ps["R1"].values)
    r2m, r2lo, r2hi = bca_ci(ps["R2"].values)
    r4m, r4lo, r4hi = bca_ci(ps["R4"].values)
    aum, aulo, auhi = bca_ci(ps["AUROC"].values)
    df_sum = pd.DataFrame([{
        "regime": "Out-of-Time (Train Half 0 -> Test Half 1, LOSO)", "n_subs": 29, "n_seeds": 5, "shards": 145,
        "R1_05": r1m, "R1_lo": r1lo, "R1_hi": r1hi,
        "R2_inner": r2m, "R2_lo": r2lo, "R2_hi": r2hi,
        "R4_TTA": r4m, "R4_lo": r4lo, "R4_hi": r4hi,
        "AUROC": aum, "AU_lo": aulo, "AU_hi": auhi,
        "BShare": bsh, "seed_sd_R2": ssd,
    }])
    df_sum.to_csv(oot_dir / "oot_half0_to_half1_5seed_summary.csv", index=False)
    print(f"  [DONE OOT 5-SEED] R1={r1m:.2f}% | R2={r2m:.2f}% [{r2lo:.2f},{r2hi:.2f}] (sd={ssd:.2f}) | R4={r4m:.2f}% [{r4lo:.2f},{r4hi:.2f}] | AUROC={aum:.4f} [{aulo:.4f},{auhi:.4f}] ({time.time()-t0:.0f}s)", flush=True)


def phase_summarize(root: Path, out_dir: Path):
    print("\n" + "=" * 96 + "\n [SUMMARIZE] 100%-PARITY WITHIN-BATCH ICA + STRICTEST ARTEFACT TEST\n" + "=" * 96)
    ref_csv = root / "runs" / "v7" / "phase2_group_ablations" / "batch_full_ref_predictions.csv"
    ref_ps, ref_bsh, ref_ssd = score_df(pd.read_csv(ref_csv))

    rows = [{
        "Variant": "orig_5band_batch_ref", "R1_05": float(ref_ps["R1"].mean()),
        "R2_inner": float(ref_ps["R2"].mean()), "R4_TTA": float(ref_ps["R4"].mean()),
        "dR4_vs_Orig": 0.0, "p_R4": np.nan, "tost_R4": "Reference",
        "AUROC": float(ref_ps["AUROC"].mean()), "dAU_vs_Orig": 0.0, "p_AU": np.nan, "tost_AU": "Reference",
        "BShare": ref_bsh, "seed_sd_R2": ref_ssd,
    }]
    for vname in ("orig_nogamma", "ica_v2_thr08_5band", "ica_v2_thr08_nogamma", "ica_v2_thr07_5band"):
        fp = out_dir / f"{vname}_predictions.csv"
        if not fp.exists():
            print(f"  [WARN] Missing {fp}"); continue
        ps, bsh, ssd = score_df(pd.read_csv(fp))
        ci = ref_ps.index.intersection(ps.index)
        t4 = tost_wilcoxon((ref_ps.loc[ci, "R4"] - ps.loc[ci, "R4"]).values, 1.0)
        ta = tost_wilcoxon((ref_ps.loc[ci, "AUROC"] - ps.loc[ci, "AUROC"]).values, 0.01)
        rows.append({
            "Variant": vname, "R1_05": float(ps.loc[ci, "R1"].mean()),
            "R2_inner": float(ps.loc[ci, "R2"].mean()), "R4_TTA": float(ps.loc[ci, "R4"].mean()),
            "dR4_vs_Orig": -t4["mean"], "p_R4": t4["p_two"], "tost_R4": t4["verdict"],
            "AUROC": float(ps.loc[ci, "AUROC"].mean()), "dAU_vs_Orig": -ta["mean"], "p_AU": ta["p_two"], "tost_AU": ta["verdict"],
            "BShare": bsh, "seed_sd_R2": ssd,
        })
    df_sum = pd.DataFrame(rows)
    df_sum.to_csv(out_dir / "ica_v2_parity_within_batch_summary.csv", index=False)
    print(df_sum.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)

    gg_ng_p = out_dir / "ica_v2_thr08_nogamma_predictions.csv"
    bp_ng_p = out_dir / "BP_LR_ICA08_NoGamma_predictions.csv"
    if gg_ng_p.exists() and bp_ng_p.exists():
        gg_ps, _, _ = score_df(pd.read_csv(gg_ng_p))
        bp_ps, _, _ = score_df(pd.read_csv(bp_ng_p))
        ci = gg_ps.index.intersection(bp_ps.index)
        d_r2, r2_lo, r2_hi = bca_ci((gg_ps.loc[ci, "R2"] - bp_ps.loc[ci, "R2"]).values)
        d_r4, r4_lo, r4_hi = bca_ci((gg_ps.loc[ci, "R4"] - bp_ps.loc[ci, "R4"]).values)
        d_au, au_lo, au_hi = bca_ci((gg_ps.loc[ci, "AUROC"] - bp_ps.loc[ci, "AUROC"]).values)
        df_strict = pd.DataFrame([{
            "regime": "Strictest Artefact Test (100%-Parity ICA thr08 + Gamma-Free, Paired Same-Cache)",
            "GG_R2": float(gg_ps.loc[ci, "R2"].mean()), "BP_R2": float(bp_ps.loc[ci, "R2"].mean()),
            "dR2_GG_minus_BP": d_r2, "dR2_lo95": r2_lo, "dR2_hi95": r2_hi,
            "p_R2": float(wilcoxon(gg_ps.loc[ci, "R2"] - bp_ps.loc[ci, "R2"]).pvalue),
            "GG_R4": float(gg_ps.loc[ci, "R4"].mean()), "BP_R4": float(bp_ps.loc[ci, "R4"].mean()),
            "dR4_GG_minus_BP": d_r4, "dR4_lo95": r4_lo, "dR4_hi95": r4_hi,
            "p_R4": float(wilcoxon(gg_ps.loc[ci, "R4"] - bp_ps.loc[ci, "R4"]).pvalue),
            "GG_AUROC": float(gg_ps.loc[ci, "AUROC"].mean()), "BP_AUROC": float(bp_ps.loc[ci, "AUROC"].mean()),
            "dAU_GG_minus_BP": d_au, "dAU_lo95": au_lo, "dAU_hi95": au_hi,
            "p_AU": float(wilcoxon(gg_ps.loc[ci, "AUROC"] - bp_ps.loc[ci, "AUROC"]).pvalue),
        }])
        df_strict.to_csv(out_dir / "strictest_artefact_test_parity_ica_nogamma_paired.csv", index=False)
        print("\n=== STRICTEST ARTEFACT TEST (100%-PARITY ICA + GAMMA-FREE, GAZEGRAPH vs BAND POWER) ===")
        print(df_strict.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--phase", required=True, choices=["build", "gpu0", "gpu1", "summarize"])
    args = ap.parse_args()
    r = Path(args.root)
    out_dir = r / "runs" / "v7" / "ica_v2_parity"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "build":
        phase_build_fast(r, out_dir)
    elif args.phase == "gpu0":
        run_gpu_ica_variant(r, out_dir, "ica_v2_thr08_5band", out_dir / "dataset_ica_v2_parity_thr08.npz", zero_gamma=False)
        run_gpu_ica_variant(r, out_dir, "ica_v2_thr07_5band", out_dir / "dataset_ica_v2_parity_thr07.npz", zero_gamma=False)
        print("[DONE PHASE gpu0]", flush=True)
    elif args.phase == "gpu1":
        run_gpu_ica_variant(r, out_dir, "ica_v2_thr08_nogamma", out_dir / "dataset_ica_v2_parity_thr08.npz", zero_gamma=True)
        run_gpu_ica_variant(r, out_dir, "orig_nogamma", r / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", zero_gamma=True)
        run_gpu_oot_5seed(r)
        print("[DONE PHASE gpu1]", flush=True)
    elif args.phase == "summarize":
        phase_summarize(r, out_dir)


if __name__ == "__main__":
    main()
