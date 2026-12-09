#!/usr/bin/env python3
# Module: 05_bootstrapping_and_statistics/29_phase1_recompute_cpu_suite.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 05_bootstrapping_and_statistics/29_phase1_recompute_cpu_suite.py

"""
V7 Module 21 -- Phase 1: Complete Zero-GPU CPU Recomputations From Saved Predictions
Bootstrap seed 2027 (10k BCa), alpha=0.025, strictly reading unified predictions.
"""
import argparse
import re
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import bootstrap, wilcoxon
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
BOOT_SEED = 2027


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


def tost_paired(diffs, sesoi: float, alpha: float = 0.05):
    """Non-parametric paired TOST (Wilcoxon + 90% BCa CI) -> Helps / Hurts / Equivalent / Inconclusive."""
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
    return {"mean": m, "ci95_lo": lo95, "ci95_hi": hi95, "ci90_lo": lo90, "ci90_hi": hi90,
            "p_two": p_two, "p_tost": p_tost, "verdict": verdict}


def opt_thr_scores(y, scores):
    y, s = np.asarray(y, dtype=int), np.asarray(scores, dtype=float)
    if len(np.unique(y)) < 2:
        return 0.0
    qs = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 97)))
    best_t, best_ba = float(np.median(s)), -1.0
    for t in qs:
        ba = balanced_accuracy_score(y, (s >= t).astype(int))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t


def add_causal_m3_pooling(df_model: pd.DataFrame) -> pd.DataFrame:
    """3-window causal logit pooling strictly within each (seed, subject, block) -- NEVER crossing switch."""
    out = df_model.sort_values(["seed", "subject", "block", "t_start_s", "window_idx"]).copy()
    out["logit_m3"] = out.groupby(["seed", "subject", "block"])["logit"].transform(
        lambda s: s.rolling(window=3, min_periods=1).mean()
    )
    out["prob_m3"] = expit(out["logit_m3"].values)
    out["thr_m3"] = np.nan
    for sd in sorted(out["seed"].unique()):
        gs = out.loc[out["seed"] == sd]
        for ts in sorted(gs["subject"].unique()):
            tr_i, te_i = gs.index[gs["subject"] != ts], gs.index[gs["subject"] == ts]
            out.loc[te_i, "thr_m3"] = opt_thr_scores(gs.loc[tr_i, "y_true"].values, gs.loc[tr_i, "prob_m3"].values)
    return out


def prep_r4_columns(dm: pd.DataFrame) -> pd.DataFrame:
    dm = dm.copy()
    seeds, subs = sorted(dm["seed"].unique()), sorted(dm["subject"].unique())
    for c in ("z_subj", "r4_thr", "p_r4", "z_online", "r4_online_thr"):
        dm[c] = np.nan

    for sd in seeds:
        g_sd = dm.loc[dm["seed"] == sd]
        for s in subs:
            idx = g_sd.index[g_sd["subject"] == s]
            lv = g_sd.loc[idx, "logit"].values
            iqr = float(np.percentile(lv, 75) - np.percentile(lv, 25))
            dm.loc[idx, "z_subj"] = (lv - float(np.median(lv))) / (iqr if iqr >= 1e-6 else (float(np.std(lv)) + 1e-6))

            # Online Causal R4 (chronological: phone block first, then video block; past windows [0..t] only)
            g_ch = g_sd.loc[idx].assign(_bo=(g_sd.loc[idx, "block"] != "phone").astype(int)).sort_values(["_bo", "t_start_s", "window_idx"])
            lv_c = g_ch["logit"].values
            z_on = np.zeros_like(lv_c, dtype=float)
            for t_i in range(len(lv_c)):
                hist = lv_c[: t_i + 1]
                if len(hist) < 5:
                    z_on[t_i] = 0.0
                else:
                    iq_t = float(np.percentile(hist, 75) - np.percentile(hist, 25))
                    z_on[t_i] = (lv_c[t_i] - float(np.median(hist))) / (iq_t if iq_t >= 1e-6 else (float(np.std(hist)) + 1e-6))
            dm.loc[g_ch.index, "z_online"] = z_on

        for ts in subs:
            tr_i, te_i = g_sd.index[g_sd["subject"] != ts], g_sd.index[g_sd["subject"] == ts]
            y_tr = g_sd.loc[tr_i, "y_true"].values
            z_tr, z_te = dm.loc[tr_i, "z_subj"].values, dm.loc[te_i, "z_subj"].values
            dm.loc[te_i, "r4_thr"] = opt_thr_scores(y_tr, z_tr)
            pl4 = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(z_tr.reshape(-1, 1), y_tr)
            dm.loc[te_i, "p_r4"] = pl4.predict_proba(z_te.reshape(-1, 1))[:, 1]
            dm.loc[te_i, "r4_online_thr"] = dm.loc[te_i, "r4_thr"].values
    return dm


def run_prevalence_sensitivity(dm_r4: pd.DataFrame, model_name: str, prevs=(0.10, 0.25, 0.50, 0.67, 0.90), n_draws=20):
    rng = np.random.default_rng(BOOT_SEED)
    seeds, subs = sorted(dm_r4["seed"].unique()), sorted(dm_r4["subject"].unique())
    rows = []
    for pv in prevs:
        per_s = {r: [] for r in ("R2_inner", "R4_TTA", "R5_1min")}
        for s in subs:
            gs_all = dm_r4[dm_r4["subject"] == s]
            s_draws = {r: [] for r in ("R2_inner", "R4_TTA", "R5_1min")}
            for sd in seeds:
                g = gs_all[gs_all["seed"] == sd].sort_values(["block", "t_start_s", "window_idx"])
                cal_p = g[(g["y_true"] == 1) & (g["t_start_s"] < 60.0)]
                cal_v = g[(g["y_true"] == 0) & (g["t_start_s"] < 60.0)]
                rem_p = g[(g["y_true"] == 1) & (g["t_start_s"] >= 70.0)]
                rem_v = g[(g["y_true"] == 0) & (g["t_start_s"] >= 70.0)]
                if len(cal_p) < 2 or len(cal_v) < 2 or len(rem_p) < 5 or len(rem_v) < 5:
                    continue
                t_r5 = 0.5 * (float(cal_p["logit"].mean()) + float(cal_v["logit"].mean()))
                r4_thr_tr, r2_thr_tr = float(g["r4_thr"].iloc[0]), float(g["threshold"].iloc[0])

                n_tot = min(40, int(min(len(rem_p) / max(pv, 1e-6), len(rem_v) / max(1.0 - pv, 1e-6))))
                n_p = max(2, min(len(rem_p), int(round(n_tot * pv))))
                n_v = max(2, min(len(rem_v), n_tot - n_p))
                if n_p < 2 or n_v < 2:
                    continue
                p_idx_all, v_idx_all = rem_p.index.values, rem_v.index.values
                for _ in range(n_draws):
                    sel = np.concatenate([rng.choice(p_idx_all, n_p, replace=False), rng.choice(v_idx_all, n_v, replace=False)])
                    sub = g.loc[sel]
                    yt, pr, lg = sub["y_true"].values, sub["prob"].values, sub["logit"].values
                    iq = float(np.percentile(lg, 75) - np.percentile(lg, 25))
                    z_sk = (lg - float(np.median(lg))) / (iq if iq >= 1e-6 else (float(np.std(lg)) + 1e-6))
                    s_draws["R2_inner"].append(balanced_accuracy_score(yt, (pr >= r2_thr_tr).astype(int)) * 100.0)
                    s_draws["R4_TTA"].append(balanced_accuracy_score(yt, (z_sk >= r4_thr_tr).astype(int)) * 100.0)
                    s_draws["R5_1min"].append(balanced_accuracy_score(yt, (lg >= t_r5).astype(int)) * 100.0)
            for rk in per_s:
                if s_draws[rk]:
                    per_s[rk].append(float(np.mean(s_draws[rk])))
        for rk in ("R2_inner", "R4_TTA", "R5_1min"):
            m, lo, hi = bca_ci(per_s[rk])
            rows.append({"model": model_name, "phone_prevalence": pv, "rule": rk, "bal_acc": m, "ba_lo": lo, "ba_hi": hi})
    return pd.DataFrame(rows)


def run_online_r4_evaluation(dm_r4: pd.DataFrame, model_name: str):
    subs, seeds = sorted(dm_r4["subject"].unique()), sorted(dm_r4["seed"].unique())
    per_s_full, per_s_p1, per_s_p2, per_s_v = [], [], [], []
    for s in subs:
        gs = dm_r4[dm_r4["subject"] == s]
        f_l, p1_l, p2_l, v_l = [], [], [], []
        for sd in seeds:
            g = gs[gs["seed"] == sd]
            pred_on = (g["z_online"].values >= g["r4_online_thr"].values).astype(int)
            yt = g["y_true"].values
            if len(np.unique(yt)) == 2:
                f_l.append(balanced_accuracy_score(yt, pred_on) * 100.0)
            m_p1 = (g["block"] == "phone") & (g["t_start_s"] < 300.0)
            m_p2 = (g["block"] == "phone") & (g["t_start_s"] >= 300.0)
            m_v = (g["block"] == "video")
            if m_p1.any(): p1_l.append(float((pred_on[m_p1] == 1).mean() * 100.0))
            if m_p2.any(): p2_l.append(float((pred_on[m_p2] == 1).mean() * 100.0))
            if m_v.any():  v_l.append(float((pred_on[m_v] == 0).mean() * 100.0))
        if f_l: per_s_full.append(float(np.mean(f_l)))
        if p1_l: per_s_p1.append(float(np.mean(p1_l)))
        if p2_l: per_s_p2.append(float(np.mean(p2_l)))
        if v_l: per_s_v.append(float(np.mean(v_l)))
    m_f, lo_f, hi_f = bca_ci(per_s_full)
    return {"model": model_name, "online_R4_bal_acc": m_f, "lo": lo_f, "hi": hi_f,
            "phone_0_5m_recall": bca_ci(per_s_p1)[0], "phone_5_10m_recall": bca_ci(per_s_p2)[0],
            "video_10_15m_specificity": bca_ci(per_s_v)[0]}


def compute_3way_variance_split(dm: pd.DataFrame, model_name: str):
    out = []
    for cls_v, cls_n in [(1, "phone"), (0, "video")]:
        sub = dm[dm["y_true"] == cls_v].copy()
        gmean = float(sub["logit"].mean())
        ss_tot = float(((sub["logit"] - gmean) ** 2).sum())
        if ss_tot < 1e-12:
            continue
        ss_sub = float(((sub.groupby("subject")["logit"].transform("mean") - gmean) ** 2).sum())
        ss_seed = float(((sub.groupby("seed")["logit"].transform("mean") - gmean) ** 2).sum())
        ss_win = max(0.0, ss_tot - ss_sub - ss_seed)
        out.append({"model": model_name, "class": cls_n,
                    "pct_var_subject": 100.0 * ss_sub / ss_tot,
                    "pct_var_seed": 100.0 * ss_seed / ss_tot,
                    "pct_var_window_resid": 100.0 * ss_win / ss_tot})
    return out


def run_phase1_suite(root: Path, canonical_variant: str = "g1_canonical_rerun"):
    v7 = root / "runs" / "v7"
    out_dir = v7 / "phase1_cpu_recompute"
    out_dir.mkdir(parents=True, exist_ok=True)

    mp = v7 / "MASTER_ALL_PREDICTIONS_V7.csv"
    if not mp.exists():
        mp = v7 / "master_predictions_v7.csv"
    df_all = pd.read_csv(mp)
    g1_p = v7 / "batch3_g1" / "g1_predictions.csv"
    if g1_p.exists() and "g1_canonical_rerun" not in df_all["variant"].unique():
        df_all = pd.concat([df_all, pd.read_csv(g1_p)], ignore_index=True)

    print("-" * 72)
    print(f" PHASE 1 -- ZERO-GPU CPU RECOMPUTATIONS (canonical={canonical_variant}, seed={BOOT_SEED})")
    print("-" * 72)

    gg_can = df_all[(df_all["model"] == "GazeGraph") & (df_all["variant"] == canonical_variant)]
    if gg_can.empty:
        gg_can = df_all[(df_all["model"] == "GazeGraph") & (df_all["variant"] == "canonical_M1")]
        canonical_variant = "canonical_M1"

    gg_ps = gg_can.groupby(["subject", "seed"]).apply(
        lambda g: pd.Series({"ba": balanced_accuracy_score(g["y_true"], (g["prob"] >= g["threshold"]).astype(int)) * 100.0,
                             "au": roc_auc_score(g["y_true"], g["logit"])})
    ).groupby("subject").mean()

    # 1. Matched M=3 Causal Logit Pooling for Baselines
    base_can = df_all[(df_all["variant"] == "canonical_M1") & (df_all["model"] != "GazeGraph")]
    m3_rows, raw_b, raw_a = [], [], []
    for m in sorted(base_can["model"].unique()):
        dm = add_causal_m3_pooling(base_can[base_can["model"] == m])
        ps_m3 = dm.groupby(["subject", "seed"]).apply(
            lambda g: pd.Series({"ba": balanced_accuracy_score(g["y_true"], (g["prob_m3"] >= g["thr_m3"]).astype(int)) * 100.0,
                                 "au": roc_auc_score(g["y_true"], g["logit_m3"])})
        ).groupby("subject").mean()
        ci = gg_ps.index.intersection(ps_m3.index)
        bm, blo, bhi = bca_ci(ps_m3.loc[ci, "ba"].values)
        am, alo, ahi = bca_ci(ps_m3.loc[ci, "au"].values)
        d_ba, d_au = (gg_ps.loc[ci, "ba"] - ps_m3.loc[ci, "ba"]).values, (gg_ps.loc[ci, "au"] - ps_m3.loc[ci, "au"]).values
        p_ba = float(wilcoxon(d_ba).pvalue) if np.any(d_ba != 0) else 1.0
        p_au = float(wilcoxon(d_au).pvalue) if np.any(d_au != 0) else 1.0
        raw_b.append(p_ba); raw_a.append(p_au)
        m3_rows.append({"baseline_M3_pooled": m, "bal_acc_M3": bm, "ba_lo": blo, "ba_hi": bhi,
                        "auroc_M3": am, "au_lo": alo, "au_hi": ahi,
                        "delta_ba_GG_minus_M3": bca_ci(d_ba)[0], "p_raw_ba": p_ba,
                        "delta_au_GG_minus_M3": bca_ci(d_au)[0], "p_raw_au": p_au})
    if m3_rows:
        for i, (pb, pa) in enumerate(zip(multipletests(raw_b, method="holm")[1], multipletests(raw_a, method="holm")[1])):
            m3_rows[i]["p_holm_F1_ba"] = float(pb); m3_rows[i]["p_holm_F2_au"] = float(pa)
        df_m3 = pd.DataFrame(m3_rows).sort_values("bal_acc_M3", ascending=False)
        df_m3.to_csv(out_dir / "table1_baselines_M3_causal_pooled.csv", index=False)
        print("\n--- [1] BASELINES WITH MATCHED M=3 CAUSAL LOGIT POOLING ---")
        print(df_m3[["baseline_M3_pooled", "bal_acc_M3", "auroc_M3", "delta_ba_GG_minus_M3", "p_holm_F1_ba", "delta_au_GG_minus_M3", "p_holm_F2_au"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # 2-6. R4 on all models (incl. G2/G3/MLP/BP+wPLI) + Prevalence + Online R4 + Gain Holm + 3-Way Variance
    target_specs = [
        ("GazeGraph (canonical)", "GazeGraph", canonical_variant),
        ("Band power + LR", "Band power + LR", "canonical_M1"),
        ("SpecParam (1/f + Peaks)", "SpecParam", "canonical_M1"),
        ("EEGNet", "EEGNet", "canonical_M1"),
        ("BNT", "BNT", "canonical_M1"),
        ("GazeGraph (Spectral-Only G2)", "GazeGraph (Spectral-Only G2)", "g2_spectral_only"),
        ("GazeGraph (Connectivity-Only G3)", "GazeGraph (Connectivity-Only G3)", "g3_connectivity_only"),
        ("Band power + MLP (64)", "Band power + MLP (64)", "step12_matched_cap"),
        ("Band power + wPLI + L2 LR", "Band power + wPLI + L2 LR", "step12_matched_cap"),
    ]
    r4_summary, prev_dfs, online_rows, var3_rows, per_sub_gains = [], [], [], [], {}
    for disp, m_kw, var_nm in target_specs:
        sub = df_all[(df_all["variant"] == var_nm) & (df_all["model"].str.contains(re.escape(m_kw), case=False, na=False))]
        if sub.empty:
            continue
        dm = prep_r4_columns(sub)
        ps = dm.groupby(["subject", "seed"]).apply(
            lambda g: pd.Series({
                "R2": balanced_accuracy_score(g["y_true"], (g["prob"] >= g["threshold"]).astype(int)) * 100.0,
                "R4": balanced_accuracy_score(g["y_true"], (g["z_subj"] >= g["r4_thr"]).astype(int)) * 100.0,
                "R6": balanced_accuracy_score(g["y_true"], (g["logit"] >= opt_thr_scores(g["y_true"], g["logit"])).astype(int)) * 100.0,
                "AUROC": roc_auc_score(g["y_true"], g["logit"]),
            })
        ).groupby("subject").mean()
        per_sub_gains[disp] = ps
        r4m, r4lo, r4hi = bca_ci(ps["R4"].values)
        gm, glo, ghi = bca_ci((ps["R4"] - ps["R2"]).values)
        r4_summary.append({"model": disp, "R2_bal_acc": bca_ci(ps["R2"].values)[0],
                           "R4_bal_acc": r4m, "R4_lo": r4lo, "R4_hi": r4hi,
                           "gain_R4_minus_R2": gm, "gain_lo": glo, "gain_hi": ghi,
                           "R6_oracle": bca_ci(ps["R6"].values)[0], "AUROC": bca_ci(ps["AUROC"].values)[0]})
        var3_rows.extend(compute_3way_variance_split(dm, disp))
        if disp in ("GazeGraph (canonical)", "Band power + LR", "EEGNet"):
            prev_dfs.append(run_prevalence_sensitivity(dm, disp))
            online_rows.append(run_online_r4_evaluation(dm, disp))

    df_r4s = pd.DataFrame(r4_summary)
    df_r4s.to_csv(out_dir / "calibration_R4_all_models_including_G2_G3_MLP_wPLI.csv", index=False)
    print("\n--- [2] R4 CALIBRATION ACROSS CANONICAL, BASELINES, G2, G3, MLP, BP+wPLI ---")
    print(df_r4s.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    if prev_dfs:
        df_prev = pd.concat(prev_dfs, ignore_index=True)
        df_prev.to_csv(out_dir / "prevalence_sensitivity_10_to_90pct.csv", index=False)
        print("\n--- [3] PREVALENCE SENSITIVITY (GAZEGRAPH: 10-90% PHONE, 20 DRAWS) ---")
        print(df_prev[df_prev["model"] == "GazeGraph (canonical)"].pivot(index="phone_prevalence", columns="rule", values="bal_acc").to_string(float_format=lambda v: f"{v:.2f}"))

    if online_rows:
        df_on = pd.DataFrame(online_rows)
        df_on.to_csv(out_dir / "online_causal_R4_honest_evaluation.csv", index=False)
        print("\n--- [4] ONLINE CAUSAL R4 (PAST WINDOWS ONLY) ---")
        print(df_on.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    if "GazeGraph (canonical)" in per_sub_gains:
        gg_g = per_sub_gains["GazeGraph (canonical)"]
        gain_rows, raw_ps = [], []
        for disp, ps_b in per_sub_gains.items():
            if disp == "GazeGraph (canonical)":
                continue
            ci = gg_g.index.intersection(ps_b.index)
            dg = ((gg_g.loc[ci, "R4"] - gg_g.loc[ci, "R2"]) - (ps_b.loc[ci, "R4"] - ps_b.loc[ci, "R2"])).values
            dm_v, dlo, dhi = bca_ci(dg)
            pw = float(wilcoxon(dg).pvalue) if np.any(dg != 0) else 1.0
            raw_ps.append(pw)
            gain_rows.append({"comparison": f"Gain(R4-R2): GG vs {disp}", "delta_gain_pp": dm_v, "lo": dlo, "hi": dhi, "p_raw": pw})
        if gain_rows:
            for i, p in enumerate(multipletests(raw_ps, method="holm")[1]):
                gain_rows[i]["p_holm_family"] = float(p)
            df_gn = pd.DataFrame(gain_rows)
            df_gn.to_csv(out_dir / "calibration_gain_R4_minus_R2_between_models_holm.csv", index=False)
            print("\n--- [5] CALIBRATION GAIN (R4 - R2): GAZEGRAPH vs BASELINES (HOLM) ---")
            print(df_gn.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if var3_rows:
        df_v3 = pd.DataFrame(var3_rows)
        df_v3.to_csv(out_dir / "variance_split_subject_seed_window.csv", index=False)
        print("\n--- [6] 3-WAY VARIANCE SPLIT (SUBJECT vs SEED vs WINDOW/RESIDUAL) ---")
        print(df_v3.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    print(f"\n[PASS PHASE 1] Saved all tables -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--canonical-variant", default="g1_canonical_rerun")
    args = ap.parse_args()
    run_phase1_suite(Path(args.root), canonical_variant=args.canonical_variant)
