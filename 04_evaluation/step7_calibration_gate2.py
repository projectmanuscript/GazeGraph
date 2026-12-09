#!/usr/bin/env python3
# Module: 05_bootstrapping_and_statistics/20_step7_calibration_gate2.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 05_bootstrapping_and_statistics/20_step7_calibration_gate2.py

"""
V7 Module 02 -- STEP 7 (GATE 2): Calibration Experiment ("When Ranking Is Not Deciding").
Models: GazeGraph, Band power + LR, SpecParam, EEGNet, Brain Network Transformer.
Rules R1-R6 evaluated on IDENTICAL test windows for each k in {0, 0.5, 1.0, 2.0} min
(zero overlap: t_start_s >= k*60 + 10s). Includes Brier, ECE-10, calibration slope/intercept,
pooled AUROC raw vs centred, between-subject logit variance fraction per class,
Holm-corrected paired Delta vs R2, and 600-DPI Figure (BalAcc vs calibration minutes + dashed oracle).
"""
import argparse
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import logit as sp_logit
from scipy.stats import bootstrap, wilcoxon
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
BOOT_SEED = 2027
DPI_HD = 600

C_PAL = {
    "GazeGraph": "#003B6F",
    "Band power + LR": "#D55E00",
    "SpecParam": "#009E73",
    "EEGNet": "#CC79A7",
    "Brain Network Transformer": "#56B4E9",
}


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


def compute_ece(y_true, probs, n_bins=10):
    y, p = np.asarray(y_true, dtype=float), np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & (p <= bins[i + 1] if i == n_bins - 1 else p < bins[i + 1])
        if np.any(m):
            ece += (np.sum(m) / len(y)) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def calibration_slope_intercept(y_true, logits):
    y = np.asarray(y_true, dtype=int)
    z = np.asarray(logits, dtype=float).reshape(-1, 1)
    if len(np.unique(y)) < 2 or np.std(z) < 1e-8:
        return np.nan, np.nan
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(z, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def opt_balacc_threshold(y, scores):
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


def compute_between_subject_logit_variance(df_m: pd.DataFrame):
    res = {}
    for cls_val, cls_name in [(1, "phone"), (0, "video")]:
        fracs = []
        for _, g in df_m[df_m["y_true"] == cls_val].groupby("seed"):
            tot_v = float(np.var(g["logit"].values, ddof=1))
            if tot_v < 1e-12:
                continue
            between_v = float(np.var(g.groupby("subject")["logit"].mean().values, ddof=1))
            fracs.append(min(1.0, between_v / tot_v))
        res[f"between_var_frac_{cls_name}"] = float(np.mean(fracs)) if fracs else np.nan
    return res


def evaluate_model_calibration(df_m: pd.DataFrame, model_name: str, eval_k_list=(0.0, 0.5, 1.0, 2.0)):
    seeds = sorted(df_m["seed"].unique())
    subs = sorted(df_m["subject"].unique())

    df_work = df_m.copy()
    df_work["z_subj"] = np.nan
    df_work["p_platt"] = np.nan
    df_work["z_platt"] = np.nan
    df_work["r4_thr"] = np.nan

    for sd in seeds:
        g_sd = df_work.loc[df_work["seed"] == sd]
        for s in subs:
            idx = g_sd.index[g_sd["subject"] == s]
            lv = g_sd.loc[idx, "logit"].values
            med = float(np.median(lv))
            iqr = float(np.percentile(lv, 75) - np.percentile(lv, 25))
            if iqr < 1e-6:
                iqr = float(np.std(lv)) + 1e-6
            df_work.loc[idx, "z_subj"] = (lv - med) / iqr

        for test_s in subs:
            tr_idx = g_sd.index[g_sd["subject"] != test_s]
            te_idx = g_sd.index[g_sd["subject"] == test_s]
            y_tr = g_sd.loc[tr_idx, "y_true"].values
            l_tr = g_sd.loc[tr_idx, "logit"].values
            l_te = g_sd.loc[te_idx, "logit"].values

            df_work.loc[te_idx, "r4_thr"] = opt_balacc_threshold(y_tr, df_work.loc[tr_idx, "z_subj"].values)
            platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(l_tr.reshape(-1, 1), y_tr)
            p_te = platt.predict_proba(l_te.reshape(-1, 1))[:, 1]
            df_work.loc[te_idx, "p_platt"] = p_te
            df_work.loc[te_idx, "z_platt"] = sp_logit(np.clip(p_te, 1e-6, 1.0 - 1e-6))

    pooled_raw_l, pooled_ctr_l = [], []
    for sd in seeds:
        g = df_work[df_work["seed"] == sd]
        pooled_raw_l.append(roc_auc_score(g["y_true"].values, g["logit"].values))
        pooled_ctr_l.append(roc_auc_score(g["y_true"].values, g["z_subj"].values))

    var_info = compute_between_subject_logit_variance(df_work)
    var_info.update({
        "model": model_name,
        "pooled_auroc_raw": float(np.mean(pooled_raw_l)),
        "pooled_auroc_centred": float(np.mean(pooled_ctr_l)),
    })

    rule_records = []
    for k_min in eval_k_list:
        cutoff_s = (k_min * 60.0 + 10.0) if k_min > 0 else -1.0
        cal_end_s = k_min * 60.0
        rules = ["R1_fixed_0.5", "R2_inner_fold", "R3_Platt_0.5", "R4_subj_znorm_TTA", "R6_oracle_upper"]
        if k_min > 0:
            rules.insert(4, f"R5_fewshot_{k_min:g}m")

        per_sub_rule_ba = {rn: [] for rn in rules}
        per_sub_auroc = []
        prob_metrics = {rn: {"brier": [], "ece": [], "slope": [], "intercept": []} for rn in ["R2_inner_fold", "R3_Platt_0.5"]}

        for s in subs:
            g_sub = df_work[df_work["subject"] == s]
            te_sub = g_sub[g_sub["t_start_s"] >= cutoff_s] if k_min > 0 else g_sub
            if te_sub["y_true"].nunique() < 2:
                continue
            au_s, ba_s = [], {rn: [] for rn in rules}
            for sd in seeds:
                g_sd = g_sub[g_sub["seed"] == sd]
                te = te_sub[te_sub["seed"] == sd]
                yt = te["y_true"].values
                if len(np.unique(yt)) < 2:
                    continue
                pr, lg = te["prob"].values, te["logit"].values
                au_s.append(roc_auc_score(yt, lg))
                ba_s["R1_fixed_0.5"].append(balanced_accuracy_score(yt, (pr >= 0.5).astype(int)) * 100.0)
                ba_s["R2_inner_fold"].append(balanced_accuracy_score(yt, (pr >= te["threshold"].values).astype(int)) * 100.0)
                ba_s["R3_Platt_0.5"].append(balanced_accuracy_score(yt, (te["p_platt"].values >= 0.5).astype(int)) * 100.0)
                ba_s["R4_subj_znorm_TTA"].append(balanced_accuracy_score(yt, (te["z_subj"].values >= te["r4_thr"].values).astype(int)) * 100.0)
                t_or = opt_balacc_threshold(yt, lg)
                ba_s["R6_oracle_upper"].append(balanced_accuracy_score(yt, (lg >= t_or).astype(int)) * 100.0)
                if k_min > 0:
                    cal = g_sd[g_sd["t_start_s"] <= max(0.0, cal_end_s - 10.0)]
                    c1, c0 = cal.loc[cal["y_true"] == 1, "logit"].values, cal.loc[cal["y_true"] == 0, "logit"].values
                    if len(c1) >= 1 and len(c0) >= 1:
                        t_fs = 0.5 * (float(np.mean(c1)) + float(np.mean(c0)))
                        ba_s[f"R5_fewshot_{k_min:g}m"].append(balanced_accuracy_score(yt, (lg >= t_fs).astype(int)) * 100.0)
            if au_s:
                per_sub_auroc.append((s, float(np.mean(au_s))))
                for rn in rules:
                    if ba_s[rn]:
                        per_sub_rule_ba[rn].append((s, float(np.mean(ba_s[rn]))))

        if k_min == 0.0:
            for sd in seeds:
                g = df_work[df_work["seed"] == sd]
                yt = g["y_true"].values
                for rn, pcol, lcol in [("R2_inner_fold", "prob", "logit"), ("R3_Platt_0.5", "p_platt", "z_platt")]:
                    pv, lv = np.clip(g[pcol].values, 1e-6, 1.0 - 1e-6), g[lcol].values
                    sl, ic = calibration_slope_intercept(yt, lv)
                    prob_metrics[rn]["brier"].append(brier_score_loss(yt, pv))
                    prob_metrics[rn]["ece"].append(compute_ece(yt, pv, n_bins=10))
                    prob_metrics[rn]["slope"].append(sl)
                    prob_metrics[rn]["intercept"].append(ic)

        au_m, au_lo, au_hi = bca_ci([v for _, v in per_sub_auroc])
        r2_map = dict(per_sub_rule_ba["R2_inner_fold"])
        raw_p_list, tmp_rows = [], []

        for rn in rules:
            rmap = dict(per_sub_rule_ba[rn])
            common = sorted(set(rmap.keys()) & set(r2_map.keys()))
            m, lo, hi = bca_ci([rmap[s] for s in common])
            if rn == "R2_inner_fold":
                dm, dlo, dhi, pw = 0.0, 0.0, 0.0, np.nan
            else:
                diff = np.array([rmap[s] - r2_map[s] for s in common])
                dm, dlo, dhi = bca_ci(diff)
                pw = float(wilcoxon(diff).pvalue) if len(diff) >= 5 and np.any(diff != 0) else 1.0
                raw_p_list.append((rn, pw))
            pm = prob_metrics.get(rn, {})
            tmp_rows.append({
                "model": model_name, "k_min": k_min, "rule": rn, "n_subjects": len(common),
                "bal_acc_mean": m, "bal_acc_lo": lo, "bal_acc_hi": hi,
                "delta_vs_R2": dm, "delta_lo": dlo, "delta_hi": dhi, "p_raw": pw,
                "per_sub_auroc": au_m, "auroc_lo": au_lo, "auroc_hi": au_hi,
                "brier": float(np.mean(pm["brier"])) if pm.get("brier") else np.nan,
                "ece_10": float(np.mean(pm["ece"])) if pm.get("ece") else np.nan,
                "cal_slope": float(np.mean(pm["slope"])) if pm.get("slope") else np.nan,
                "cal_intercept": float(np.mean(pm["intercept"])) if pm.get("intercept") else np.nan,
            })

        if raw_p_list:
            holm = multipletests([x[1] for x in raw_p_list], method="holm")[1]
            hmap = {rn: p for (rn, _), p in zip(raw_p_list, holm)}
            for r in tmp_rows:
                r["p_holm"] = hmap.get(r["rule"], np.nan)
        else:
            for r in tmp_rows:
                r["p_holm"] = np.nan
        rule_records.extend(tmp_rows)

    return pd.DataFrame(rule_records), var_info


def plot_calibration_vs_minutes(res_df: pd.DataFrame, out_dir: Path):
    models = res_df["model"].unique().tolist()
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=DPI_HD)
    x_ticks = [0.0, 0.5, 1.0, 2.0]
    for m in models:
        sub = res_df[res_df["model"] == m]
        col = next((v for k, v in C_PAL.items() if k.lower() in m.lower()), "#475569")
        is_gg = (m == "GazeGraph")
        ys, ylo, yhi = [], [], []
        for k in x_ticks:
            rname = "R2_inner_fold" if k == 0.0 else f"R5_fewshot_{k:g}m"
            row = sub[(sub["k_min"] == k) & (sub["rule"] == rname)]
            if not row.empty:
                ys.append(float(row.iloc[0]["bal_acc_mean"]))
                ylo.append(float(row.iloc[0]["bal_acc_lo"]))
                yhi.append(float(row.iloc[0]["bal_acc_hi"]))
            else:
                ys.append(np.nan); ylo.append(np.nan); yhi.append(np.nan)
        ys_a = np.array(ys)
        ax.errorbar(x_ticks, ys_a, yerr=[np.maximum(0, ys_a - np.array(ylo)), np.maximum(0, np.array(yhi) - ys_a)],
                    fmt="-o", color=col, lw=2.2 if is_gg else 1.4, markersize=5.5 if is_gg else 4.2,
                    capsize=2.5, label=m, zorder=5 if is_gg else 3)
        r4 = sub[(sub["k_min"] == 0.0) & (sub["rule"] == "R4_subj_znorm_TTA")]
        if not r4.empty:
            ax.scatter([0.12], [float(r4.iloc[0]["bal_acc_mean"])], marker="D", s=44 if is_gg else 30,
                       facecolors="white", edgecolors=col, linewidths=1.5, zorder=6)
        r6 = sub[(sub["k_min"] == 0.0) & (sub["rule"] == "R6_oracle_upper")]
        if not r6.empty and (is_gg or "band power" in m.lower()):
            ov = float(r6.iloc[0]["bal_acc_mean"])
            ax.axhline(ov, color=col, ls="--", lw=1.0, alpha=0.75)
            ax.text(2.03, ov, f"Oracle ({m.split()[0]}): {ov:.1f}%", va="center", ha="left", fontsize=6.6, color=col)

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(["0 min\n(R2 inner)", "0.5 min\n(R5)", "1.0 min\n(R5)", "2.0 min\n(R5)"], fontsize=7.5)
    ax.set_xlim(-0.1, 2.55)
    ax.set_ylabel("Per-Subject Balanced Accuracy (%, 95% BCa CI)", fontsize=8.0)
    ax.set_xlabel("Few-Shot Labelled Calibration per Block (Open  at 0.12 = Label-Free R4 TTA)", fontsize=7.6)
    ax.set_title("GATE 2: Calibration Unlocks Ranking Advantage (BalAcc vs. Calibration Minutes)", fontsize=8.4, fontweight="bold", color="#003B6F")
    ax.legend(frameon=False, fontsize=7.2, loc="lower right")
    ax.grid(ls=":", alpha=0.45); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_dir / "fig_step7_calibration_vs_minutes.pdf"), bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(str(out_dir / "fig_step7_calibration_vs_minutes.png"), dpi=DPI_HD, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"[PASS] Saved {out_dir / 'fig_step7_calibration_vs_minutes.pdf'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    r = Path(args.root)
    df = pd.read_csv(r / "runs" / "v7" / "master_predictions_v7.csv")
    df = df[df["variant"] == "canonical_M1"].copy()

    avail = df["model"].unique().tolist()
    targets = [m for kw in ["gazegraph", "band power", "specparam", "eegnet", "brain network transformer"]
               for m in [next((x for x in avail if kw in x.lower()), None)] if m]
    print("=" * 88)
    print(f" STEP 7 (GATE 2): CALIBRATION EXPERIMENT ON {targets}")
    print("=" * 88)

    all_res, all_vars = [], []
    for m in targets:
        rdf, vinfo = evaluate_model_calibration(df[df["model"] == m], m)
        all_res.append(rdf); all_vars.append(vinfo)

    res_df = pd.concat(all_res, ignore_index=True)
    var_df = pd.DataFrame(all_vars)
    out_dir = r / "runs" / "v7" / "step7_calibration"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_dir / "step7_decision_rules_all_k.csv", index=False)
    var_df.to_csv(out_dir / "step7_logit_variance_decomposition.csv", index=False)

    print("\n--- MECHANISM: BETWEEN-SUBJECT LOGIT VARIANCE & POOLED AUROC RECOVERY ---")
    print(var_df[["model", "between_var_frac_phone", "between_var_frac_video", "pooled_auroc_raw", "pooled_auroc_centred"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n--- DECISION RULES SUMMARY (ALL WINDOWS k=0) ---")
    k0 = res_df[res_df["k_min"] == 0.0]
    print(k0[["model", "rule", "bal_acc_mean", "delta_vs_R2", "p_holm", "per_sub_auroc", "brier", "ece_10", "cal_slope", "cal_intercept"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n--- FEW-SHOT CALIBRATION (R5 vs R2 ON IDENTICAL TEST WINDOWS, k = 0.5, 1.0, 2.0 min) ---")
    kpos = res_df[(res_df["k_min"] > 0) & (res_df["rule"].str.startswith(("R2_", "R4_", "R5_", "R6_")))]
    print(kpos[["model", "k_min", "rule", "bal_acc_mean", "delta_vs_R2", "p_holm"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    plot_calibration_vs_minutes(res_df, out_dir)

    gg_r2 = float(k0[(k0["model"] == "GazeGraph") & (k0["rule"] == "R2_inner_fold")]["bal_acc_mean"].iloc[0])
    gg_r4 = float(k0[(k0["model"] == "GazeGraph") & (k0["rule"] == "R4_subj_znorm_TTA")]["bal_acc_mean"].iloc[0])
    gg_r6 = float(k0[(k0["model"] == "GazeGraph") & (k0["rule"] == "R6_oracle_upper")]["bal_acc_mean"].iloc[0])
    gg_p_ctr = float(var_df[var_df["model"] == "GazeGraph"]["pooled_auroc_centred"].iloc[0])
    print("\n" + "=" * 88)
    print(f" [GATE 2 READOUT] GazeGraph: R2={gg_r2:.2f}% -> R4(TTA)={gg_r4:.2f}% -> Oracle(R6)={gg_r6:.2f}% | Pooled AUROC centred={gg_p_ctr:.4f}")
    print("=" * 88)


if __name__ == "__main__":
    main()
