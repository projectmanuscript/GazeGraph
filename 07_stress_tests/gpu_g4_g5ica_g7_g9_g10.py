#!/usr/bin/env python3
# Module: 07_complete_audit/17_gpu_g4_g5ica_g7_g9_g10.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 07_complete_audit/17_gpu_g4_g5ica_g7_g9_g10.py

"""
V7 Module 11 -- GPU Batch 3d: Remaining GazeGraph GPU Experiments (G4, G5-GATE 3, G7, G9, G10).
All folds auto-checkpoint/resume cleanly and save predictions in exact Step 2 schema.
"""
import argparse
import gc
import importlib.util
import json
import re
import sys
import time
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import bootstrap, wilcoxon
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "v7_pipeline"))

BOOT_SEED = 2027
SUBS_29 = [f"sub-{i:02d}" for i in range(1, 31) if i != 6]


def norm_sub(v):
    s = str(v).strip().lower()
    m = re.search(r"(\d+)", s)
    return f"sub-{int(m.group(1)):02d}" if m else s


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


def opt_threshold(y, probs):
    y, p = np.asarray(y, dtype=int), np.asarray(probs, dtype=float)
    best_t, best_ba = 0.5, -1.0
    for t in np.linspace(0.10, 0.90, 81):
        ba = balanced_accuracy_score(y, (p >= t).astype(int))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t


def import_m10(root: Path):
    spec = importlib.util.spec_from_file_location("m10", str(root / "v7_pipeline" / "10_gpu_g1_g2_g3_and_gate1.py"))
    m10 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m10)
    return m10


def train_eval_fold_indices(data_d, X_inv, idx_tr, idx_te, reg, pos, sd: int, epochs: int = 18, M_temporal: int = 3):
    import gazegraph_superior_core as ggc
    subs_tr = np.array([norm_sub(s) for s in data_d["subs"][idx_tr]])
    u_subs = np.unique(subs_tr)
    perm_subs = np.random.default_rng(42).permutation(u_subs)
    n_rot = min(5, max(2, len(u_subs)))
    sub_to_fold = {s: i % n_rot for i, s in enumerate(perm_subs)}
    va_rel = np.array([sub_to_fold[s] == (sd % n_rot) for s in subs_tr])
    idx_intr, idx_inva = idx_tr[~va_rel], idx_tr[va_rel]

    va_lg, te_lg, _, _, _, _ = ggc._train_single_inner_split(
        data_d, X_inv, idx_intr, idx_inva, idx_te, reg, pos,
        ablation="full", M_temporal=M_temporal, epochs=epochs, pretrain_epochs=1,
        seed=sd * 31 + 7, gamma_bsa=3.5, beta_rex=1.5, lam_inv=0.16, lam_l2=0.010, return_model=False,
    )
    temp_a, temp_b = ggc.fit_temperature_only(va_lg, data_d["y"][idx_inva])
    va_probs = expit(np.clip(temp_a * va_lg + temp_b, -20.0, 20.0))
    te_lg_cal = np.clip(temp_a * te_lg + temp_b, -20.0, 20.0)
    te_probs = expit(te_lg_cal)
    tau = opt_threshold(data_d["y"][idx_inva], va_probs)
    gc.collect()
    if reg.device.type == "cuda":
        torch.cuda.empty_cache()
    return te_probs, te_lg_cal, tau


def run_g4_gazegraph(data_orig: dict, reg, pos, out_root: Path, epochs: int = 18):
    import gazegraph_superior_core as ggc
    print("\n" + "=" * 90)
    print(" G4: GAZEGRAPH ORDER CONTROLS (PHONE 1ST vs 2ND HALF & VIDEO 1ST vs 2ND HALF, 3 SEEDS)")
    print("=" * 90, flush=True)
    out_dir = out_root / "g4_order_controls"; out_dir.mkdir(parents=True, exist_ok=True)
    y = data_orig["y"].astype(int).ravel()
    X_inv_all = ggc.extract_neuro_11ch(data_orig["X_node"], data_orig["A_wpli"], data_orig["A_aec"], data_orig["node_mask"])

    rows = []
    for blk_lbl, bval in [("Phone 1st vs 2nd half", 1), ("Video 1st vs 2nd half", 0)]:
        tag = "phone" if bval == 1 else "video"
        sh_dir = out_dir / f"gg_{tag}_shards"; sh_dir.mkdir(parents=True, exist_ok=True)
        mask = (y == bval)
        d_sub = {k: (v[mask].copy() if (isinstance(v, np.ndarray) and len(v) == len(y)) else v) for k, v in data_orig.items()}
        X_sub = X_inv_all[mask].copy()
        s_sub = np.array([norm_sub(s) for s in d_sub["subs"]])
        y_half = np.zeros(len(s_sub), dtype=int)
        for s in sorted(pd.unique(s_sub)):
            idx = np.where(s_sub == s)[0]
            y_half[idx[len(idx) // 2:]] = 1
        d_sub["y"] = y_half

        sub_ba, sub_au = {}, {}
        for sd in [0, 1, 2]:
            for s in SUBS_29:
                f_sh = sh_dir / f"{s}__s{sd}.json"
                if f_sh.exists():
                    r_j = json.loads(f_sh.read_text())
                else:
                    idx_tr, idx_te = np.where(s_sub != s)[0], np.where(s_sub == s)[0]
                    if len(np.unique(y_half[idx_te])) < 2:
                        continue
                    pr, lg, tau = train_eval_fold_indices(d_sub, X_sub, idx_tr, idx_te, reg, pos, sd, epochs=epochs)
                    r_j = {"ba": balanced_accuracy_score(y_half[idx_te], (pr >= tau).astype(int)) * 100.0,
                           "au": roc_auc_score(y_half[idx_te], lg)}
                    f_sh.write_text(json.dumps(r_j))
                sub_ba.setdefault(s, []).append(r_j["ba"]); sub_au.setdefault(s, []).append(r_j["au"])
        bm, blo, bhi = bca_ci([np.mean(v) for v in sub_ba.values()])
        am, alo, ahi = bca_ci([np.mean(v) for v in sub_au.values()])
        rows.append({"model": "GazeGraph", "block_order_test": blk_lbl, "n_subs": len(sub_ba),
                     "bal_acc": bm, "ba_lo": blo, "ba_hi": bhi, "auroc": am, "au_lo": alo, "au_hi": ahi})
        print(f"  [G4 GazeGraph] {blk_lbl:22s} | BalAcc={bm:5.2f}% [{blo:5.2f}, {bhi:5.2f}] | AUROC={am:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(out_dir / "g4_order_controls_gazegraph.csv", index=False)


def run_g5_ica_gazegraph(root: Path, data_orig: dict, reg, pos, out_root: Path, seeds: list, epochs: int = 18):
    import gazegraph_superior_core as ggc
    print("\n" + "=" * 90)
    print(f" G5 (GATE 3 -- GAZEGRAPH ON ICA_V1): 5-BAND & NO-GAMMA | SEEDS={seeds}")
    print("=" * 90, flush=True)
    ica_p = root / "runs" / "v7" / "ica_v1" / "dataset_ica_v1_thr08.npz"
    if not ica_p.exists():
        print(f"  [SKIP G5] {ica_p} not found!", flush=True); return

    out_dir = out_root / "g5_ica_gate3"; out_dir.mkdir(parents=True, exist_ok=True)
    z_i = np.load(ica_p, allow_pickle=True)
    d_ica = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in data_orig.items()}
    if len(z_i["y"]) == len(data_orig["y"]):
        d_ica["X_node"], d_ica["A_wpli"], d_ica["A_aec"], d_ica["node_mask"] = (
            z_i["X_node"].astype(np.float32), z_i["A_wpli"].astype(np.float16),
            z_i["A_aec"].astype(np.float16), z_i["node_mask"].astype(bool)
        )
    else:
        N_i = len(z_i["y"])
        d_ica = {
            "X_node": z_i["X_node"].astype(np.float32), "A_wpli": z_i["A_wpli"].astype(np.float16),
            "A_aec": z_i["A_aec"].astype(np.float16), "node_mask": z_i["node_mask"].astype(bool),
            "y": z_i["y"].astype(np.int64), "subs": z_i["subs"], "ch_names": z_i["ch_names"],
            "c": np.zeros((N_i, data_orig["c"].shape[1]), dtype=np.float32), "c_mask": np.zeros((N_i, 1), dtype=np.float32),
            "n": np.zeros((N_i, data_orig["n"].shape[1]), dtype=np.float32),
            "gt_full55": np.zeros((N_i, data_orig["gt_full55"].shape[1]), dtype=np.float32),
        }

    ref_p = out_root / "batch3_g1" / "g1_predictions.csv"
    if not ref_p.exists():
        ref_p = out_root / "master_predictions_v7.csv"
    ref_df = pd.read_csv(ref_p)
    ref_df = ref_df[(ref_df["model"] == "GazeGraph") & (ref_df["variant"].isin(["g1_canonical_rerun", "canonical_M1"]))].copy()
    ref_df["pred"] = (ref_df["prob"] >= ref_df["threshold"]).astype(int)
    ref_sub = ref_df.groupby(["subject", "seed"]).apply(
        lambda g: pd.Series({"ba": balanced_accuracy_score(g["y_true"], g["pred"]) * 100.0,
                             "au": roc_auc_score(g["y_true"], g["logit"])})
    ).groupby("subject").mean()

    sum_rows = []
    for var_tag, drop_gamma in [("ica_v1_thr08_5band", False), ("ica_v1_thr08_no_gamma", True)]:
        d_cur = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d_ica.items()}
        if drop_gamma:
            d_cur["X_node"][:, 4] = 0.0; d_cur["A_wpli"][:, 4] = 0.0; d_cur["A_aec"][:, 4] = 0.0
        X_inv = ggc.extract_neuro_11ch(d_cur["X_node"], d_cur["A_wpli"], d_cur["A_aec"], d_cur["node_mask"])
        subs = np.array([norm_sub(s) for s in d_cur["subs"]])
        y = d_cur["y"].astype(int).ravel()
        sh_dir = out_dir / f"gg_{var_tag}_shards"; sh_dir.mkdir(parents=True, exist_ok=True)

        for sd in seeds:
            t_sd = time.perf_counter(); s_bas = []
            for s in SUBS_29:
                f_sh = sh_dir / f"{s}__s{sd}.csv"
                if f_sh.exists():
                    df_s = pd.read_csv(f_sh)
                    s_bas.append(balanced_accuracy_score(df_s["y_true"], (df_s["prob"] >= df_s["threshold"]).astype(int)) * 100.0)
                    continue
                idx_tr, idx_te = np.where(subs != s)[0], np.where(subs == s)[0]
                if len(np.unique(y[idx_te])) < 2:
                    continue
                pr, lg, tau = train_eval_fold_indices(d_cur, X_inv, idx_tr, idx_te, reg, pos, sd, epochs=epochs)
                pd.DataFrame({
                    "run_id": "v7_g5_ica", "model": "GazeGraph", "variant": var_tag, "seed": int(sd),
                    "subject": s, "window_idx": np.arange(len(idx_te)),
                    "block": np.where(y[idx_te] == 1, "phone", "video"),
                    "t_start_s": np.arange(len(idx_te)) * 5.0, "y_true": y[idx_te],
                    "prob": pr, "logit": lg, "threshold": float(tau), "config_hash": var_tag,
                }).to_csv(f_sh, index=False)
                s_bas.append(balanced_accuracy_score(y[idx_te], (pr >= tau).astype(int)) * 100.0)
            print(f"  [G5 {var_tag} Seed {sd}] BalAcc={np.mean(s_bas):.2f}% ({time.perf_counter()-t_sd:.1f}s)", flush=True)

        all_df = pd.concat([pd.read_csv(f) for f in sorted(sh_dir.glob("*.csv"))], ignore_index=True)
        all_df.to_csv(out_dir / f"gg_{var_tag}_predictions.csv", index=False)
        all_df["pred"] = (all_df["prob"] >= all_df["threshold"]).astype(int)
        ps = all_df.groupby(["subject", "seed"]).apply(
            lambda g: pd.Series({"ba": balanced_accuracy_score(g["y_true"], g["pred"]) * 100.0,
                                 "au": roc_auc_score(g["y_true"], g["logit"])})
        ).groupby("subject").mean()
        ci = ps.index.intersection(ref_sub.index)
        bm, blo, bhi = bca_ci(ps.loc[ci, "ba"].values); am, alo, ahi = bca_ci(ps.loc[ci, "au"].values)
        d_ba, d_au = (ps.loc[ci, "ba"] - ref_sub.loc[ci, "ba"]).values, (ps.loc[ci, "au"] - ref_sub.loc[ci, "au"]).values
        dba, dblo, dbhi = bca_ci(d_ba); dau, _, _ = bca_ci(d_au)
        sum_rows.append({"variant": var_tag, "n_subs": len(ci), "bal_acc": bm, "ba_lo": blo, "ba_hi": bhi,
                         "delta_ba_vs_orig": dba, "dba_lo": dblo, "dba_hi": dbhi, "p_wilcoxon_ba": float(wilcoxon(d_ba).pvalue),
                         "auroc": am, "au_lo": alo, "au_hi": ahi, "delta_au_vs_orig": dau, "p_wilcoxon_au": float(wilcoxon(d_au).pvalue)})
    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(out_dir / "g5_gate3_gazegraph_ica_summary.csv", index=False)
    print("\n--- G5 (GATE 3 -- GAZEGRAPH ON ICA_V1) SUMMARY ---")
    print(sdf[["variant", "bal_acc", "delta_ba_vs_orig", "dba_lo", "dba_hi", "p_wilcoxon_ba", "auroc", "delta_au_vs_orig"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)


def run_g7_g9_g10_gazegraph(root: Path, data_orig: dict, reg, pos, out_root: Path, seeds: list, epochs: int = 18):
    import gazegraph_superior_core as ggc
    X_inv_all = ggc.extract_neuro_11ch(data_orig["X_node"], data_orig["A_wpli"], data_orig["A_aec"], data_orig["node_mask"])
    subs = np.array([norm_sub(s) for s in data_orig["subs"]])
    y = data_orig["y"].astype(int).ravel()

    print("\n" + "=" * 90)
    print(" G7: GAZEGRAPH APP-TYPE TRANSFER (GAMING <-> SHORT-VIDEO + 13-MIXED CONTROL, 5 SEEDS)")
    print("=" * 90, flush=True)
    g7_dir = out_root / "g7_app_transfer"; g7_dir.mkdir(parents=True, exist_ok=True)
    pdf = pd.read_csv(root / "data" / "ds007537" / "participants.tsv", sep="\t")
    pdf["subject"] = pdf["participant_id"].map(norm_sub); pdf = pdf[pdf["subject"].isin(SUBS_29)]
    g_subs = sorted(pdf.loc[pdf["app_type"].astype(str).str.upper() == "G", "subject"].tolist())
    s_subs = sorted(pdf.loc[pdf["app_type"].astype(str).str.upper() == "S", "subject"].tolist())

    g7_rows = []
    for reg_lbl, tr_list, te_list in [("Train 13 Gaming -> Test 14 Short-Video", g_subs, s_subs),
                                      ("Train 14 Short-Video -> Test 13 Gaming", s_subs, g_subs)]:
        tag = "g2s" if "Gaming ->" in reg_lbl else "s2g"
        per_s_ba, per_s_au = {s: [] for s in te_list}, {s: [] for s in te_list}
        for sd in seeds:
            f_sh = g7_dir / f"gg_{tag}_s{sd}.csv"
            if f_sh.exists():
                df_t = pd.read_csv(f_sh)
            else:
                idx_tr, idx_te = np.where(np.isin(subs, tr_list))[0], np.where(np.isin(subs, te_list))[0]
                pr, lg, tau = train_eval_fold_indices(data_orig, X_inv_all, idx_tr, idx_te, reg, pos, sd, epochs=epochs)
                df_t = pd.DataFrame({"subject": subs[idx_te], "y_true": y[idx_te], "prob": pr, "logit": lg, "threshold": tau})
                df_t.to_csv(f_sh, index=False)
            for ts, gt in df_t.groupby("subject"):
                per_s_ba[ts].append(balanced_accuracy_score(gt["y_true"], (gt["prob"] >= gt["threshold"]).astype(int)) * 100.0)
                per_s_au[ts].append(roc_auc_score(gt["y_true"], gt["logit"]))
        bm, blo, bhi = bca_ci([np.mean(v) for v in per_s_ba.values() if v])
        am, alo, ahi = bca_ci([np.mean(v) for v in per_s_au.values() if v])
        g7_rows.append({"model": "GazeGraph", "regime": reg_lbl, "bal_acc": bm, "ba_lo": blo, "ba_hi": bhi, "auroc": am, "au_lo": alo, "au_hi": ahi})
        print(f"  [G7 GazeGraph] {reg_lbl:40s} | BalAcc={bm:5.2f}% [{blo:5.2f}, {bhi:5.2f}] | AUROC={am:.3f}", flush=True)

    ctrl_ba_g, ctrl_au_g, ctrl_ba_s, ctrl_au_s = {s: [] for s in g_subs}, {s: [] for s in g_subs}, {s: [] for s in s_subs}, {s: [] for s in s_subs}
    for sd in seeds:
        tr_pick = sorted(np.random.default_rng(900 + sd).choice(SUBS_29, size=13, replace=False).tolist())
        te_pick = [s for s in SUBS_29 if s not in tr_pick]
        f_sh = g7_dir / f"gg_ctrl13mixed_s{sd}.csv"
        if f_sh.exists():
            df_t = pd.read_csv(f_sh)
        else:
            idx_tr, idx_te = np.where(np.isin(subs, tr_pick))[0], np.where(np.isin(subs, te_pick))[0]
            pr, lg, tau = train_eval_fold_indices(data_orig, X_inv_all, idx_tr, idx_te, reg, pos, sd, epochs=epochs)
            df_t = pd.DataFrame({"subject": subs[idx_te], "y_true": y[idx_te], "prob": pr, "logit": lg, "threshold": tau})
            df_t.to_csv(f_sh, index=False)
        for ts, gt in df_t.groupby("subject"):
            ba_v, au_v = balanced_accuracy_score(gt["y_true"], (gt["prob"] >= gt["threshold"]).astype(int)) * 100.0, roc_auc_score(gt["y_true"], gt["logit"])
            if ts in ctrl_ba_g: ctrl_ba_g[ts].append(ba_v); ctrl_au_g[ts].append(au_v)
            if ts in ctrl_ba_s: ctrl_ba_s[ts].append(ba_v); ctrl_au_s[ts].append(au_v)
    for lbl, bd, ad in [("Control 13 Mixed -> Test Short-Video", ctrl_ba_s, ctrl_au_s),
                        ("Control 13 Mixed -> Test Gaming", ctrl_ba_g, ctrl_au_g)]:
        bm, blo, bhi = bca_ci([np.mean(v) for v in bd.values() if v])
        am, alo, ahi = bca_ci([np.mean(v) for v in ad.values() if v])
        g7_rows.append({"model": "GazeGraph", "regime": lbl, "bal_acc": bm, "ba_lo": blo, "ba_hi": bhi, "auroc": am, "au_lo": alo, "au_hi": ahi})
        print(f"  [G7 GazeGraph] {lbl:40s} | BalAcc={bm:5.2f}% [{blo:5.2f}, {bhi:5.2f}] | AUROC={am:.3f}", flush=True)
    pd.DataFrame(g7_rows).to_csv(g7_dir / "g7_app_transfer_gazegraph.csv", index=False)

    print("\n" + "=" * 90)
    print(" G9: GAZEGRAPH BLOCK-PERMUTATION NULL (10x AT 1 SEED)")
    print("=" * 90, flush=True)
    g9_dir = out_root / "g9_block_perm"; g9_dir.mkdir(parents=True, exist_ok=True)
    rng_p = np.random.default_rng(BOOT_SEED)
    perm_rows = []
    for p_i in range(10):
        f_p = g9_dir / f"gg_perm_{p_i:02d}.json"
        if f_p.exists():
            rec = json.loads(f_p.read_text())
        else:
            flip_subs = set(rng_p.choice(SUBS_29, size=len(SUBS_29) // 2, replace=False))
            d_p = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in data_orig.items()}
            y_p = y.copy()
            for fs in flip_subs:
                y_p[subs == fs] = 1 - y_p[subs == fs]
            d_p["y"] = y_p
            s_bas, s_aus = [], []
            for s in SUBS_29:
                pr, lg, tau = train_eval_fold_indices(d_p, X_inv_all, np.where(subs != s)[0], np.where(subs == s)[0], reg, pos, sd=0, epochs=epochs)
                s_bas.append(balanced_accuracy_score(y_p[subs == s], (pr >= tau).astype(int)) * 100.0)
                s_aus.append(roc_auc_score(y_p[subs == s], lg))
            rec = {"perm": p_i, "bal_acc": float(np.mean(s_bas)), "auroc": float(np.mean(s_aus))}
            f_p.write_text(json.dumps(rec))
        perm_rows.append(rec)
        print(f"  [G9 Perm {p_i+1:2d}/10] Null BalAcc={rec['bal_acc']:.2f}% | Null AUROC={rec['auroc']:.4f}", flush=True)
    pdf9 = pd.DataFrame(perm_rows); pdf9.to_csv(g9_dir / "g9_block_perm_gazegraph_10x.csv", index=False)

    print("\n" + "=" * 90)
    print(" G10: GAZEGRAPH WINDOW-WISE RANDOM 5-FOLD SPLIT VS STRICT LOSO (1 SEED)")
    print("=" * 90, flush=True)
    g10_dir = out_root / "g10_random_vs_loso"; g10_dir.mkdir(parents=True, exist_ok=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=BOOT_SEED)
    f_bas, f_aus = [], []
    for tr, te in skf.split(np.zeros(len(y)), y):
        pr, lg, tau = train_eval_fold_indices(data_orig, X_inv_all, tr, te, reg, pos, sd=0, epochs=epochs, M_temporal=1)
        f_bas.append(balanced_accuracy_score(y[te], (pr >= tau).astype(int)) * 100.0)
        f_aus.append(roc_auc_score(y[te], lg))
    res10 = {"model": "GazeGraph", "random_split_bal_acc": float(np.mean(f_bas)), "random_split_sd": float(np.std(f_bas)),
             "random_split_auroc": float(np.mean(f_aus)), "strict_loso_bal_acc": 80.15, "inflation_bal_acc_pp": float(np.mean(f_bas) - 80.15)}
    (g10_dir / "g10_random_vs_loso_gazegraph.json").write_text(json.dumps(res10, indent=2))
    print(f"  [G10 GazeGraph] Random Split={res10['random_split_bal_acc']:.2f}% (AUROC={res10['random_split_auroc']:.4f}) vs LOSO 80.15% -> +{res10['inflation_bal_acc_pp']:.2f} pp", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tasks", default="g4,g5,g7_g9_g10")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=18)
    args = ap.parse_args()

    r = Path(args.root)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    tasks = [t.strip().lower() for t in args.tasks.split(",") if t.strip()]

    m10 = import_m10(r)
    z = np.load(r / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    data_orig = {k: z[k] for k in z.files}
    reg, pos = m10.load_canonical_priors(r, [str(c).strip() for c in data_orig["ch_names"]], device)
    out_root = r / "runs" / "v7"

    for t in tasks:
        if t == "g4": run_g4_gazegraph(data_orig, reg, pos, out_root, epochs=args.epochs)
        elif t == "g5": run_g5_ica_gazegraph(r, data_orig, reg, pos, out_root, seeds=seeds, epochs=args.epochs)
        elif t == "g7_g9_g10": run_g7_g9_g10_gazegraph(r, data_orig, reg, pos, out_root, seeds=seeds, epochs=args.epochs)


if __name__ == "__main__":
    main()
