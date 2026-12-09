#!/usr/bin/env python3
# Module: 06_ablations_and_mechanisms/06_phase2c_dual_gpu_ablations_and_lite.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 06_ablations_and_mechanisms/06_phase2c_dual_gpu_ablations_and_lite.py

"""
V7 Module 24 -- Phase 2C: Dual-GPU Complete 11-Variant Ablations + Fixed no_group_norm + Step 7 Minimal Lite
Anchored to shared within-batch `batch_full_ref` (seeds 0,1,2, deterministic).
Fixes `no_dual_invariant_norm` by passing raw masked 10-ch `X_node`.
Launch via shell CUDA_VISIBLE_DEVICES isolation:
  CUDA_VISIBLE_DEVICES=0 python3 -u v7_pipeline/24_phase2c_dual_gpu_ablations_and_lite.py --subset part1
  CUDA_VISIBLE_DEVICES=1 python3 -u v7_pipeline/24_phase2c_dual_gpu_ablations_and_lite.py --subset part2
  python3 -u v7_pipeline/24_phase2c_dual_gpu_ablations_and_lite.py --subset summarize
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.special import expit
from scipy.stats import bootstrap, wilcoxon
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "v7_pipeline"))

BOOT_SEED = 2027
SUBS_29 = [f"sub-{i:02d}" for i in range(1, 31) if i != 6]
SEEDS3 = [0, 1, 2]

FLAG_ALIAS = {
    "no_nuisance_adv": "no_adversary",
    "no_attention_pool": "mean_pool_collapse",
    "no_attention": "mean_pool_collapse",
    "no_dual_norm": "no_dual_invariant_norm",
    "no_midpoint": "no_midpoint_inv",
    "no_bsa": "no_bsa_precond",
    "no_jk": "no_jk_residual",
    "no_context": "no_context_gating",
}

GROUP_MAP = {
    "no_bsa_precond": "Regularisers",
    "no_vrex": "Regularisers",
    "no_midpoint_inv": "Regularisers",
    "no_adversary": "Regularisers",
    "no_gt_head": "Regularisers",
    "no_subject_aug": "Regularisers",
    "no_dual_invariant_norm": "Normalisation",
    "no_context_gating": "Context",
    "single_conn": "Graph extras",
    "no_edge_stream": "Graph extras",
    "no_jk_residual": "Graph extras",
    "no_cross_band_mixer": "Graph extras",
    "prior_adj_only": "Graph structure",
    "learned_adj_only": "Graph structure",
    "no_fine_graph": "Core backbone",
    "mean_pool_collapse": "Core backbone",
    "minimal_lite_posthoc": "Post-hoc Lite",
}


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
        verdict = "Helps"
    elif p_two < alpha and hi95 < 0:
        verdict = "Hurts"
    elif p_tost < alpha and lo90 > -sesoi and hi90 < sesoi:
        verdict = "Equivalent"
    else:
        verdict = "Inconclusive"
    return {"mean": m, "lo95": lo95, "hi95": hi95, "lo90": lo90, "hi90": hi90,
            "p_two": p_two, "p_tost": p_tost, "verdict": verdict}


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


def score_variant_df(df_v: pd.DataFrame):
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
    seed_sd_r2 = float(per_sub_seed.groupby("seed")["R2"].mean().std(ddof=1)) if len(seeds) > 1 else 0.0
    bshares = []
    for cv in (1, 0):
        sc = dm[dm["y_true"] == cv]
        vt = float(np.var(sc["logit"].values, ddof=1))
        if vt > 1e-12:
            vb = float(np.var(sc.groupby("subject")["logit"].mean().values, ddof=1))
            bshares.append(min(1.0, vb / vt))
    return per_s, float(np.mean(bshares)) if bshares else np.nan, seed_sd_r2


def get_canonical_11_ablations(root: Path):
    abl_csv = root / "runs" / "v7" / "step9_ablations" / "step9_ablations_balacc_and_auroc.csv"
    if abl_csv.exists():
        raw = [str(a).strip() for a in pd.read_csv(abl_csv)["ablation"].tolist() if str(a).strip() != "full"]
    else:
        raw = [
            "no_bsa_precond", "no_vrex", "no_midpoint_inv", "no_dual_invariant_norm",
            "no_context_gating", "no_edge_stream", "single_conn", "no_jk_residual",
            "no_cross_band_mixer", "no_adversary", "mean_pool_collapse",
        ]
    mapped = []
    for r_name in raw:
        c_flag = FLAG_ALIAS.get(r_name, r_name)
        if c_flag not in mapped:
            mapped.append(c_flag)
    return mapped


def run_variant_shards(m10, ggc, d_orig: dict, X_orig: np.ndarray, X_raw10: np.ndarray, reg, pos,
                       vname: str, core_flag: str, out_dir: Path,
                       gamma_bsa: float = 3.5, beta_rex: float = 1.5, lam_inv: float = 0.16,
                       zero_ctx: bool = False):
    sh_dir = out_dir / "shards" / vname
    sh_dir.mkdir(parents=True, exist_ok=True)
    subs = np.array([norm_sub(s) for s in d_orig["subs"]])
    y = d_orig["y"].astype(int).ravel()

    d_use = clone_dict(d_orig)
    if zero_ctx:
        for ck in ("c", "c_mask"):
            if ck in d_use:
                d_use[ck] = np.zeros_like(d_use[ck])

    # CRITICAL FIX: no_dual_invariant_norm uses raw masked 10-ch X_node (matching L925 of core)
    use_raw10 = ("no_dual_invariant_norm" in core_flag.split("+"))
    X_use = X_raw10 if use_raw10 else X_orig

    all_dfs, t0, n_new = [], time.time(), 0
    tot = len(SEEDS3) * len(SUBS_29)
    done = 0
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
                seed=sd * 31 + 7, gamma_bsa=gamma_bsa, beta_rex=beta_rex,
                lam_inv=lam_inv, lam_l2=0.010, return_model=False,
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
                "run_id": "p2c_all11_3s", "model": f"GazeGraph ({vname})", "variant": vname,
                "seed": sd, "subject": s, "window_idx": np.arange(len(y_te)),
                "block": np.where(y_te == 1, "phone", "video"), "t_start_s": t_start,
                "y_true": y_te, "prob": expit(te_lg_c), "logit": te_lg_c, "threshold": tau,
                "config_hash": f"p2c_{vname}_flag={core_flag}_raw10={use_raw10}",
            })
            df_s.to_csv(fp, index=False)
            all_dfs.append(df_s)
            n_new += 1
            done += 1
            if n_new % 10 == 0 or done == tot:
                print(f"    [{vname:24s}] {done:2d}/{tot} shards ({time.time()-t0:.0f}s)", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    df_full = pd.concat(all_dfs, ignore_index=True)
    df_full.to_csv(out_dir / f"{vname}_predictions.csv", index=False)
    ps, bsh, ssd = score_variant_df(df_full)
    elapsed = time.time() - t0
    print(f"  [DONE {vname:24s}] new={n_new:2d} | R1={ps['R1'].mean():5.2f}% | R2={ps['R2'].mean():5.2f}% (sd={ssd:.2f}) | R4={ps['R4'].mean():5.2f}% | AUROC={ps['AUROC'].mean():.4f} | BShare={bsh*100:.1f}% ({elapsed:.0f}s)", flush=True)
    return df_full, ps, bsh, ssd, elapsed


def build_final_tables_and_plot(root: Path, out_dir: Path, abl_list: list):
    print("\n" + "=" * 96 + "\n [SUMMARIZE] BUILDING 8-COL ABLATION TABLE, UPDATED GROUP TABLE & 600-DPI TOST PLOT\n" + "=" * 96)
    ref_csv = out_dir / "batch_full_ref_predictions.csv"
    if not ref_csv.exists():
        ref_csv = root / "runs" / "v7" / "phase2_group_ablations" / "batch_full_ref_predictions.csv"
    df_ref = pd.read_csv(ref_csv)
    ref_ps, ref_bsh, ref_ssd = score_variant_df(df_ref)

    all_targets = abl_list + ["minimal_lite_posthoc"]
    rows, p_r1, p_r2, p_r4, p_au = [], [], [], [], []
    for vn in all_targets:
        fp = out_dir / f"{vn}_predictions.csv"
        if not fp.exists():
            print(f"  [WARN] Missing predictions for {vn} -> skipping.")
            continue
        ps, bsh, ssd = score_variant_df(pd.read_csv(fp))
        ci = ref_ps.index.intersection(ps.index)
        d_r1 = (ref_ps.loc[ci, "R1"] - ps.loc[ci, "R1"]).values
        d_r2 = (ref_ps.loc[ci, "R2"] - ps.loc[ci, "R2"]).values
        d_r4 = (ref_ps.loc[ci, "R4"] - ps.loc[ci, "R4"]).values
        d_au = (ref_ps.loc[ci, "AUROC"] - ps.loc[ci, "AUROC"]).values

        if np.allclose(d_r2, 0.0, atol=1e-9) and np.allclose(d_au, 0.0, atol=1e-9):
            print(f"  [ALERT] NO-OP ABLATION DETECTED for {vn} (identical to batch_full_ref!)")

        t1, t2, t4, ta = tost_wilcoxon(d_r1, 1.0), tost_wilcoxon(d_r2, 1.0), tost_wilcoxon(d_r4, 1.0), tost_wilcoxon(d_au, 0.01)
        p_r1.append(t1["p_two"]); p_r2.append(t2["p_two"]); p_r4.append(t4["p_two"]); p_au.append(ta["p_two"])
        rows.append({
            "Component": vn, "Group": GROUP_MAP.get(vn, "Other"),
            "R1_05": float(ps.loc[ci, "R1"].mean()), "dR1_full_minus_v": t1["mean"], "dR1_lo95": t1["lo95"], "dR1_hi95": t1["hi95"],
            "R2_inner": float(ps.loc[ci, "R2"].mean()), "dR2_full_minus_v": t2["mean"],
            "R4_TTA": float(ps.loc[ci, "R4"].mean()), "dR4_full_minus_v": t4["mean"], "dR4_lo95": t4["lo95"], "dR4_hi95": t4["hi95"],
            "gain_R4_minus_R2": float((ps.loc[ci, "R4"] - ps.loc[ci, "R2"]).mean()),
            "AUROC": float(ps.loc[ci, "AUROC"].mean()), "dAU_full_minus_v": ta["mean"], "dAU_lo95": ta["lo95"], "dAU_hi95": ta["hi95"],
            "between_subj_var_share": bsh, "seed_sd_R2": ssd,
            "tost_R1": t1["verdict"], "tost_R4": t4["verdict"], "tost_AUROC": ta["verdict"],
            "p_tost_R4": t4["p_tost"], "p_tost_AU": ta["p_tost"],
        })

    if not rows:
        print("[ERROR] No completed ablation prediction files found.")
        return

    idx_11 = [i for i, r in enumerate(rows) if r["Component"] != "minimal_lite_posthoc"]
    if idx_11:
        for col, plist in [("p_holm_R1", p_r1), ("p_holm_R2", p_r2), ("p_holm_R4", p_r4), ("p_holm_AU", p_au)]:
            ph = multipletests([plist[i] for i in idx_11], method="holm")[1]
            for j, i_row in enumerate(idx_11):
                rows[i_row][col] = float(ph[j])

    df_tab = pd.DataFrame(rows)
    df_tab.to_csv(out_dir / "ablation_table_step8_complete_3seed.csv", index=False)
    print(f"[SAVED] {out_dir / 'ablation_table_step8_complete_3seed.csv'}")
    print(df_tab[["Component", "Group", "dR1_full_minus_v", "dAU_full_minus_v", "dR4_full_minus_v", "between_subj_var_share", "tost_R4", "tost_AUROC"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    norm_fp = out_dir / "no_dual_invariant_norm_predictions.csv"
    grp_dir = root / "runs" / "v7" / "phase2_group_ablations"
    if norm_fp.exists() and grp_dir.exists():
        shutil.copy2(norm_fp, grp_dir / "no_group_norm_fixed_predictions.csv")
        grp_rows = []
        for gname, gcsv in [
            ("batch_full_ref", grp_dir / "batch_full_ref_predictions.csv"),
            ("no_group_regularisers", grp_dir / "no_group_regularisers_predictions.csv"),
            ("no_group_norm_fixed", grp_dir / "no_group_norm_fixed_predictions.csv"),
            ("no_group_context", grp_dir / "no_group_context_predictions.csv"),
            ("no_group_graph_extras", grp_dir / "no_group_graph_extras_predictions.csv"),
        ]:
            if gcsv.exists():
                ps_g, bsh_g, ssd_g = score_variant_df(pd.read_csv(gcsv))
                ci = ref_ps.index.intersection(ps_g.index)
                t4 = tost_wilcoxon((ref_ps.loc[ci, "R4"] - ps_g.loc[ci, "R4"]).values, 1.0)
                ta = tost_wilcoxon((ref_ps.loc[ci, "AUROC"] - ps_g.loc[ci, "AUROC"]).values, 0.01)
                grp_rows.append({
                    "group_removed": gname, "R2_ba": float(ps_g.loc[ci, "R2"].mean()),
                    "R4_ba": float(ps_g.loc[ci, "R4"].mean()), "dR4_ref_minus_v": 0.0 if gname == "batch_full_ref" else t4["mean"],
                    "AUROC": float(ps_g.loc[ci, "AUROC"].mean()), "dAU_ref_minus_v": 0.0 if gname == "batch_full_ref" else ta["mean"],
                    "gain_R4_minus_R2": float((ps_g.loc[ci, "R4"] - ps_g.loc[ci, "R2"]).mean()),
                    "between_subj_var_share": bsh_g, "seed_sd_R2": ssd_g,
                    "tost_R4": "Reference" if gname == "batch_full_ref" else t4["verdict"],
                    "tost_AUROC": "Reference" if gname == "batch_full_ref" else ta["verdict"],
                })
        df_gf = pd.DataFrame(grp_rows)
        df_gf.to_csv(grp_dir / "group_ablations_within_batch_summary_FIXED.csv", index=False)
        print(f"\n[UPDATED FIXED GROUP TABLE] {grp_dir / 'group_ablations_within_batch_summary_FIXED.csv'}")
        print(df_gf.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    df_p = df_tab[df_tab["Component"] != "minimal_lite_posthoc"].sort_values("dR4_full_minus_v", ascending=True).reset_index(drop=True)
    if not df_p.empty:
        cmap = {"Helps": "#003B6F", "Equivalent": "#009E73", "Inconclusive": "#D55E00", "Hurts": "#CC79A7"}
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 4.3), sharey=True, dpi=600)
        y = np.arange(len(df_p))
        ax1.axvspan(-1.0, 1.0, color="#E2E8F0", alpha=0.8); ax1.axvline(0.0, ls="--", color="#334155", lw=0.9)
        ax2.axvspan(-0.01, 0.01, color="#E2E8F0", alpha=0.8); ax2.axvline(0.0, ls="--", color="#334155", lw=0.9)
        for i, (_, r) in enumerate(df_p.iterrows()):
            ax1.errorbar(r["dR4_full_minus_v"], y[i], xerr=[[max(0, r["dR4_full_minus_v"] - r["dR4_lo95"])], [max(0, r["dR4_hi95"] - r["dR4_full_minus_v"])]],
                         fmt="o", color=cmap.get(r["tost_R4"], "#334155"), markersize=5.2, capsize=2.4, elinewidth=1.4)
            ax2.errorbar(r["dAU_full_minus_v"], y[i], xerr=[[max(0, r["dAU_full_minus_v"] - r["dAU_lo95"])], [max(0, r["dAU_hi95"] - r["dAU_full_minus_v"])]],
                         fmt="o", color=cmap.get(r["tost_AUROC"], "#334155"), markersize=5.2, capsize=2.4, elinewidth=1.4)
        ax1.set_yticks(y); ax1.set_yticklabels(df_p["Component"].str.replace("_", " "), fontsize=7.6)
        ax1.set_xlabel("Delta R4 BalAcc: Full - Ablated (pp, 95% BCa CI)", fontsize=7.8)
        ax2.set_xlabel("Delta AUROC: Full - Ablated (95% BCa CI)", fontsize=7.8)
        ax1.set_title("(a) Ablation R4 TTA (Shaded +/-1.0 pp TOST)", fontsize=8.3, fontweight="bold", color="#003B6F")
        ax2.set_title("(b) Ablation AUROC (Shaded +/-0.01 TOST)", fontsize=8.3, fontweight="bold", color="#003B6F")
        handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=6, label=l)
                   for l, c in [("Helps", "#003B6F"), ("Equivalent", "#009E73"), ("Inconclusive", "#D55E00"), ("Hurts", "#CC79A7")]]
        ax2.legend(handles=handles, frameon=False, fontsize=7.0, loc="lower right")
        for ax in (ax1, ax2):
            ax.grid(axis="x", ls=":", alpha=0.4); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        fig.tight_layout(w_pad=0.6)
        png_p = out_dir / "fig_all11_ablations_R4_AUROC_tost_600dpi.png"
        fig.savefig(str(png_p.with_suffix(".pdf")), bbox_inches="tight", pad_inches=0.06, facecolor="white")
        fig.savefig(str(png_p), dpi=600, bbox_inches="tight", pad_inches=0.06, facecolor="white")
        plt.close(fig)
        print(f"[600 DPI TOST FOREST PLOT] {png_p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--subset", default="all", choices=["all", "part1", "part2", "summarize"])
    args = ap.parse_args()

    r = Path(args.root)
    out_dir = r / "runs" / "v7" / "phase2_all11_ablations_3seed"
    out_dir.mkdir(parents=True, exist_ok=True)
    abl_list = get_canonical_11_ablations(r)
    print(f"[INIT] subset={args.subset} | CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} | canonical_11={abl_list}", flush=True)

    grp_ref_sh = r / "runs" / "v7" / "phase2_group_ablations" / "shards" / "batch_full_ref"
    grp_ref_csv = r / "runs" / "v7" / "phase2_group_ablations" / "batch_full_ref_predictions.csv"
    dst_ref_sh = out_dir / "shards" / "batch_full_ref"
    if grp_ref_sh.exists() and not dst_ref_sh.exists():
        shutil.copytree(grp_ref_sh, dst_ref_sh)
    if grp_ref_csv.exists() and not (out_dir / "batch_full_ref_predictions.csv").exists():
        shutil.copy2(grp_ref_csv, out_dir / "batch_full_ref_predictions.csv")

    if args.subset == "summarize":
        build_final_tables_and_plot(r, out_dir, abl_list)
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[GPU] Using {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    import gazegraph_superior_core as ggc
    spec = importlib.util.spec_from_file_location("m10", str(r / "v7_pipeline" / "10_gpu_g1_g2_g3_and_gate1.py"))
    m10 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m10)

    z_orig = np.load(r / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    d_orig = {k: z_orig[k] for k in z_orig.files}
    reg, pos = m10.load_canonical_priors(r, [str(c).strip() for c in d_orig["ch_names"]], device)
    X_orig = ggc.extract_neuro_11ch(d_orig["X_node"], d_orig["A_wpli"], d_orig["A_aec"], d_orig["node_mask"])
    X_raw10 = d_orig["X_node"].astype(np.float32) * d_orig["node_mask"][:, None, :, None].astype(np.float32)

    mid = (len(abl_list) + 1) // 2
    if args.subset == "part1":
        run_list, run_lite = abl_list[:mid], False
    elif args.subset == "part2":
        run_list, run_lite = abl_list[mid:], True
    else:
        run_list, run_lite = abl_list, True

    for ab in run_list:
        run_variant_shards(m10, ggc, d_orig, X_orig, X_raw10, reg, pos, ab, ab, out_dir)

    if run_lite:
        run_variant_shards(
            m10, ggc, d_orig, X_orig, X_raw10, reg, pos,
            vname="minimal_lite_posthoc",
            core_flag="no_bsa_precond+no_vrex+no_midpoint_inv+no_adversary+no_context_gating",
            out_dir=out_dir, gamma_bsa=0.0, beta_rex=0.0, lam_inv=0.0, zero_ctx=True,
        )

    print(f"[DONE SUBSET {args.subset}]", flush=True)
    if args.subset == "all":
        build_final_tables_and_plot(r, out_dir, abl_list)


if __name__ == "__main__":
    main()
