#!/usr/bin/env python3
# Module: 07_complete_audit/19_phase2_gpu_within_run_ica_and_group_ablations.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 07_complete_audit/19_phase2_gpu_within_run_ica_and_group_ablations.py

"""
V7 Module 23 -- Phase 2: Within-Batch Deterministic GPU Runs (Auto-Resuming Shards, Strict Rule 1)
Every comparison trains its OWN fresh reference model in the EXACT same batch, same seeds, folds & thresholds.
Tasks (`--tasks`, comma-separated):
  - `ica_within_batch` : Original vs ICA_v1 (5-band) vs ICA_v1 (no-gamma) in ONE batch (5 seeds).
  - `group_ablations`  : Shared Fresh Full + 4 Group Removals (Regularisers / Norm / Graph Extras / Context, 3 seeds)
                         with R1@0.5, R2, R4, AUROC, Between-Subject Variance Share, R4-R2 gain & TOST verdicts.
  - `all11_3seed`      : Conditional Full + all 11 single ablations (3 seeds, saves window-level prob/logit/R2/R4).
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
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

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


def clone_data_dict(d_in: dict) -> dict:
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d_in.items()}


def set_gpu_determinism(seed: int):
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
    return {
        "mean": m, "lo95": lo95, "hi95": hi95, "lo90": lo90, "hi90": hi90,
        "p_two": p_two, "p_tost": p_tost, "verdict": verdict,
    }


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


def score_variant_full_metrics(df_v: pd.DataFrame):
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


def run_single_variant_shards(m10, ggc, d_in: dict, X_inv: np.ndarray, reg, pos,
                              variant_name: str, run_id: str, out_dir: Path, seeds: list,
                              ablation: str = "full", gamma_bsa: float = 3.5, beta_rex: float = 1.5,
                              lam_inv: float = 0.16, zero_ctx: bool = False):
    sh_dir = out_dir / "shards" / variant_name
    sh_dir.mkdir(parents=True, exist_ok=True)
    subs = np.array([norm_sub(s) for s in d_in["subs"]])
    y = d_in["y"].astype(int).ravel()
    d_use = clone_data_dict(d_in)
    if zero_ctx:
        for ck in ("c", "c_mask", "C_ctx", "ctx_mask", "C", "c_ctx", "ctx"):
            if ck in d_use and isinstance(d_use[ck], np.ndarray):
                d_use[ck] = np.zeros_like(d_use[ck])

    all_dfs, t0, n_new = [], time.time(), 0
    total_shards = len(seeds) * len(SUBS_29)
    done_count = 0
    for sd in seeds:
        for s in SUBS_29:
            fp = sh_dir / f"{s}__s{sd}.csv"
            if fp.exists() and fp.stat().st_size > 100:
                all_dfs.append(pd.read_csv(fp))
                done_count += 1
                continue
            set_gpu_determinism(sd * 31 + 7)
            tr_i, te_i = np.where(subs != s)[0], np.where(subs == s)[0]
            tr_rel, va_rel = m10.get_canonical_inner_split(subs[tr_i], sd)
            va_lg, te_lg, _, _, _, _ = ggc._train_single_inner_split(
                d_use, X_inv, tr_i[tr_rel], tr_i[va_rel], te_i, reg, pos,
                ablation=ablation, M_temporal=3, epochs=18, pretrain_epochs=1,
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
                "run_id": run_id, "model": f"GazeGraph ({variant_name})", "variant": variant_name,
                "seed": sd, "subject": s, "window_idx": np.arange(len(y_te)),
                "block": np.where(y_te == 1, "phone", "video"), "t_start_s": t_start,
                "y_true": y_te, "prob": expit(te_lg_c), "logit": te_lg_c, "threshold": tau,
                "config_hash": f"{run_id}_{variant_name}_ab={ablation}_bsa={gamma_bsa}_rex={beta_rex}_inv={lam_inv}",
            })
            df_s.to_csv(fp, index=False)
            all_dfs.append(df_s)
            n_new += 1
            done_count += 1
            if n_new % 10 == 0 or done_count == total_shards:
                print(f"    [{variant_name}] progress: {done_count}/{total_shards} shards ({time.time()-t0:.0f}s)", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    df_full = pd.concat(all_dfs, ignore_index=True)
    df_full.to_csv(out_dir / f"{variant_name}_predictions.csv", index=False)
    ps, bsh, ssd = score_variant_full_metrics(df_full)
    print(f"  [DONE {variant_name:28s}] new={n_new:3d} | R2={ps['R2'].mean():5.2f}% (sd={ssd:.2f}) | R1={ps['R1'].mean():5.2f}% | R4={ps['R4'].mean():5.2f}% | AUROC={ps['AUROC'].mean():.4f} | BShare={bsh*100:.1f}% ({time.time()-t0:.1f}s)", flush=True)
    return df_full, ps, bsh, ssd


def summarize_within_batch(ref_name: str, ref_ps: pd.DataFrame, ref_bsh: float, ref_ssd: float, variants_dict: dict, out_csv: Path):
    rows = [{
        "variant": ref_name, "is_reference": True,
        "R2_ba": float(ref_ps["R2"].mean()), "delta_R2_ref_minus_v": 0.0,
        "R1_05_ba": float(ref_ps["R1"].mean()), "delta_R1_ref_minus_v": 0.0,
        "R4_ba": float(ref_ps["R4"].mean()), "delta_R4_ref_minus_v": 0.0, "dR4_lo95": 0.0, "dR4_hi95": 0.0,
        "gain_R4_minus_R2": float((ref_ps["R4"] - ref_ps["R2"]).mean()),
        "AUROC": float(ref_ps["AUROC"].mean()), "delta_AU_ref_minus_v": 0.0, "dAU_lo95": 0.0, "dAU_hi95": 0.0,
        "between_subj_var_share": ref_bsh, "seed_sd_R2": ref_ssd,
        "p_holm_R1": np.nan, "p_holm_R2": np.nan, "p_holm_R4": np.nan, "p_holm_AU": np.nan,
        "p_tost_R4": np.nan, "p_tost_AU": np.nan, "tost_R4": "Reference", "tost_AUROC": "Reference",
    }]

    var_rows, p_r1, p_r2, p_r4, p_au = [], [], [], [], []
    for vname, (ps, bsh, ssd) in variants_dict.items():
        ci = ref_ps.index.intersection(ps.index)
        d_r1 = (ref_ps.loc[ci, "R1"] - ps.loc[ci, "R1"]).values
        d_r2 = (ref_ps.loc[ci, "R2"] - ps.loc[ci, "R2"]).values
        d_r4 = (ref_ps.loc[ci, "R4"] - ps.loc[ci, "R4"]).values
        d_au = (ref_ps.loc[ci, "AUROC"] - ps.loc[ci, "AUROC"]).values

        t_r1 = tost_wilcoxon(d_r1, sesoi=1.0)
        t_r2 = tost_wilcoxon(d_r2, sesoi=1.0)
        t_r4 = tost_wilcoxon(d_r4, sesoi=1.0)
        t_au = tost_wilcoxon(d_au, sesoi=0.01)

        p_r1.append(t_r1["p_two"]); p_r2.append(t_r2["p_two"])
        p_r4.append(t_r4["p_two"]); p_au.append(t_au["p_two"])

        var_rows.append({
            "variant": vname, "is_reference": False,
            "R2_ba": float(ps.loc[ci, "R2"].mean()), "delta_R2_ref_minus_v": t_r2["mean"],
            "R1_05_ba": float(ps.loc[ci, "R1"].mean()), "delta_R1_ref_minus_v": t_r1["mean"],
            "R4_ba": float(ps.loc[ci, "R4"].mean()), "delta_R4_ref_minus_v": t_r4["mean"],
            "dR4_lo95": t_r4["lo95"], "dR4_hi95": t_r4["hi95"],
            "gain_R4_minus_R2": float((ps.loc[ci, "R4"] - ps.loc[ci, "R2"]).mean()),
            "AUROC": float(ps.loc[ci, "AUROC"].mean()), "delta_AU_ref_minus_v": t_au["mean"],
            "dAU_lo95": t_au["lo95"], "dAU_hi95": t_au["hi95"],
            "between_subj_var_share": bsh, "seed_sd_R2": ssd,
            "p_tost_R4": t_r4["p_tost"], "p_tost_AU": t_au["p_tost"],
            "tost_R4": t_r4["verdict"], "tost_AUROC": t_au["verdict"],
        })

    if var_rows:
        for i, (h1, h2, h4, ha) in enumerate(zip(
            multipletests(p_r1, method="holm")[1], multipletests(p_r2, method="holm")[1],
            multipletests(p_r4, method="holm")[1], multipletests(p_au, method="holm")[1]
        )):
            var_rows[i]["p_holm_R1"] = float(h1); var_rows[i]["p_holm_R2"] = float(h2)
            var_rows[i]["p_holm_R4"] = float(h4); var_rows[i]["p_holm_AU"] = float(ha)
        rows.extend(var_rows)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_csv, index=False)
    print(f"\n  [SAVED WITHIN-BATCH SUMMARY] {out_csv}", flush=True)
    cols_show = ["variant", "R2_ba", "delta_R2_ref_minus_v", "R4_ba", "delta_R4_ref_minus_v",
                 "AUROC", "delta_AU_ref_minus_v", "between_subj_var_share", "tost_R4", "tost_AUROC"]
    print(df_out[cols_show].to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tasks", default="ica_within_batch,group_ablations")
    args = ap.parse_args()

    r = Path(args.root)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"[INIT] Device={device} | Tasks={tasks}", flush=True)

    import gazegraph_superior_core as ggc
    spec = importlib.util.spec_from_file_location("m10", str(r / "v7_pipeline" / "10_gpu_g1_g2_g3_and_gate1.py"))
    m10 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m10)

    orig_npz = r / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz"
    if not orig_npz.exists():
        raise FileNotFoundError(f"Original cache not found: {orig_npz}")
    z_orig = np.load(orig_npz, allow_pickle=True)
    d_orig = {k: z_orig[k] for k in z_orig.files}
    print(f"[CACHE] Loaded original cache keys: {list(d_orig.keys())}", flush=True)

    reg, pos = m10.load_canonical_priors(r, [str(c).strip() for c in d_orig["ch_names"]], device)
    X_orig = ggc.extract_neuro_11ch(d_orig["X_node"], d_orig["A_wpli"], d_orig["A_aec"], d_orig["node_mask"])

    if "ica_within_batch" in tasks:
        print("\n" + "=" * 96 + "\n [PHASE 2A] WITHIN-BATCH ICA: ORIGINAL + ICA_V1 + ICA_NO_GAMMA (5 SEEDS)\n" + "=" * 96, flush=True)
        ica_npz = r / "runs" / "v7" / "ica_v1" / "dataset_ica_v1_thr08.npz"
        if not ica_npz.exists():
            raise FileNotFoundError(f"ICA cache not found: {ica_npz}")
        out_ica = r / "runs" / "v7" / "phase2_within_batch_ica"
        out_ica.mkdir(parents=True, exist_ok=True)

        z_ica = np.load(ica_npz, allow_pickle=True)
        d_ica = clone_data_dict(d_orig)
        for k in ("X_node", "A_wpli", "A_aec", "node_mask"):
            if k in z_ica.files:
                d_ica[k] = z_ica[k].copy()
        X_ica = ggc.extract_neuro_11ch(d_ica["X_node"], d_ica["A_wpli"], d_ica["A_aec"], d_ica["node_mask"])

        d_ica_ng = clone_data_dict(d_ica)
        d_ica_ng["X_node"][:, 4, :, :] = 0.0
        d_ica_ng["A_wpli"][:, 4, :, :] = 0.0
        d_ica_ng["A_aec"][:, 4, :, :] = 0.0
        X_ica_ng = ggc.extract_neuro_11ch(d_ica_ng["X_node"], d_ica_ng["A_wpli"], d_ica_ng["A_aec"], d_ica_ng["node_mask"])

        seeds5 = [0, 1, 2, 3, 4]
        _, ref_ps, ref_bsh, ref_ssd = run_single_variant_shards(m10, ggc, d_orig, X_orig, reg, pos, "within_batch_orig_5band", "p2_ica_batch", out_ica, seeds5)
        _, ica_ps, ica_bsh, ica_ssd = run_single_variant_shards(m10, ggc, d_ica, X_ica, reg, pos, "within_batch_ica_v1_5band", "p2_ica_batch", out_ica, seeds5)
        _, ng_ps, ng_bsh, ng_ssd    = run_single_variant_shards(m10, ggc, d_ica_ng, X_ica_ng, reg, pos, "within_batch_ica_v1_no_gamma", "p2_ica_batch", out_ica, seeds5)
        summarize_within_batch(
            "orig_5band_ref", ref_ps, ref_bsh, ref_ssd,
            {"ica_v1_5band": (ica_ps, ica_bsh, ica_ssd), "ica_v1_no_gamma": (ng_ps, ng_bsh, ng_ssd)},
            out_ica / "within_batch_ica_comparison.csv",
        )

    if "group_ablations" in tasks:
        print("\n" + "=" * 96 + "\n [PHASE 2B] STEP 5 FUNCTIONAL GROUP ABLATIONS (SHARED FRESH FULL, 3 SEEDS)\n" + "=" * 96, flush=True)
        out_grp = r / "runs" / "v7" / "phase2_group_ablations"
        out_grp.mkdir(parents=True, exist_ok=True)
        seeds3 = [0, 1, 2]
        _, ref_ps, ref_bsh, ref_ssd = run_single_variant_shards(m10, ggc, d_orig, X_orig, reg, pos, "batch_full_ref", "p2_grp_abl", out_grp, seeds3)
        grp_res = {}
        _, ps1, b1, s1 = run_single_variant_shards(m10, ggc, d_orig, X_orig, reg, pos, "no_group_regularisers", "p2_grp_abl", out_grp, seeds3, ablation="no_bsa_precond", gamma_bsa=0.0, beta_rex=0.0, lam_inv=0.0)
        grp_res["no_group_regularisers"] = (ps1, b1, s1)
        _, ps2, b2, s2 = run_single_variant_shards(m10, ggc, d_orig, X_orig, reg, pos, "no_group_norm", "p2_grp_abl", out_grp, seeds3, ablation="no_dual_invariant_norm")
        grp_res["no_group_norm"] = (ps2, b2, s2)
        _, ps3, b3, s3 = run_single_variant_shards(m10, ggc, d_orig, X_orig, reg, pos, "no_group_context", "p2_grp_abl", out_grp, seeds3, ablation="no_context_gating", zero_ctx=True)
        grp_res["no_group_context"] = (ps3, b3, s3)

        d_single = clone_data_dict(d_orig)
        d_single["A_aec"] = d_orig["A_wpli"].copy()
        X_single = ggc.extract_neuro_11ch(d_single["X_node"], d_single["A_wpli"], d_single["A_aec"], d_single["node_mask"])
        _, ps4, b4, s4 = run_single_variant_shards(m10, ggc, d_single, X_single, reg, pos, "no_group_graph_extras", "p2_grp_abl", out_grp, seeds3, ablation="single_conn+no_edge_stream+no_jk_residual+no_cross_band_mixer")
        grp_res["no_group_graph_extras"] = (ps4, b4, s4)

        summarize_within_batch("batch_full_ref", ref_ps, ref_bsh, ref_ssd, grp_res, out_grp / "group_ablations_within_batch_summary.csv")

    if "all11_3seed" in tasks:
        print("\n" + "=" * 96 + "\n [PHASE 2C] FULL + ALL 11 SINGLE ABLATIONS (3 SEEDS, SAVED PROBS + R2 + R4)\n" + "=" * 96, flush=True)
        out_11 = r / "runs" / "v7" / "phase2_all11_ablations_3seed"
        out_11.mkdir(parents=True, exist_ok=True)
        seeds3 = [0, 1, 2]
        abl_csv = r / "runs" / "v7" / "step9_ablations" / "step9_ablations_balacc_and_auroc.csv"
        abl_names = [a for a in pd.read_csv(abl_csv)["ablation"].tolist() if a != "full"] if abl_csv.exists() else [
            "no_bsa_precond", "no_vrex", "no_midpoint_inv", "no_dual_invariant_norm",
            "no_context_gating", "no_edge_stream", "single_conn", "no_jk_residual",
            "no_cross_band_mixer", "no_adversary", "mean_pool_collapse",
        ]
        _, ref_ps, ref_bsh, ref_ssd = run_single_variant_shards(m10, ggc, d_orig, X_orig, reg, pos, "batch_full_ref", "p2_all11_3s", out_11, seeds3)
        res11 = {}
        for ab in abl_names:
            _, ps_a, b_a, s_a = run_single_variant_shards(m10, ggc, d_orig, X_orig, reg, pos, ab, "p2_all11_3s", out_11, seeds3, ablation=ab)
            res11[ab] = (ps_a, b_a, s_a)
        summarize_within_batch("batch_full_ref", ref_ps, ref_bsh, ref_ssd, res11, out_11 / "all11_ablations_3seed_full_metrics_tost.csv")

    print("\n[ALL PHASE 2 TASKS COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
