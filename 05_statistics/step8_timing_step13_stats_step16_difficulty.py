#!/usr/bin/env python3
# Module: 05_bootstrapping_and_statistics/22_step8_timing_step13_stats_step16_difficulty.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 05_bootstrapping_and_statistics/22_step8_timing_step13_stats_step16_difficulty.py

"""
V7 Module 03 -- Steps 8, 13, and 16 on `runs/v7/master_predictions_v7.csv`:
  - Step 8a: Switch-distance 60-s bins (per-subject Spearman bin vs recall + Wilcoxon vs 0).
  - Step 8b: Boundary exclusion (drop within 30 / 60 / 120 s of switch; BalAcc/AUROC & Delta vs all).
  - Step 8c: Video drift (mean logit 1st vs 2nd half of video block, Wilcoxon).
  - Step 13: Fixed bootstrap seed 2027, separate Holm families F1 (12 baselines BalAcc),
             F2 (12 baselines AUROC), F3 (5 M=6 vs M=1), alpha=0.025, 17 rows, partial r df=n-2-4 + FDR.
  - Step 16: Who is hard to decode (associations + FDR) + Subject vs Model variance split.
"""
import argparse
import json
import re
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import bootstrap, mannwhitneyu, rankdata, spearmanr, t as t_dist, wilcoxon
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
BOOT_SEED = 2027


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


def run_step8_timing(df: pd.DataFrame, out_dir: Path):
    print("\n" + "=" * 88)
    print(" STEP 8: TIMING & ORDER ANALYSES (8a SWITCH DISTANCE, 8b BOUNDARY EXCL, 8c VIDEO DRIFT)")
    print("=" * 88)
    out_dir.mkdir(parents=True, exist_ok=True)
    m_list = [m for m in ["GazeGraph", "Band power + LR"] if m in df["model"].values]
    work = df[df["model"].isin(m_list) & (df["variant"] == "canonical_M1")].copy()
    work["pred"] = (work["prob"] >= work["threshold"]).astype(int)

    ph_max = work[work["block"] == "phone"].groupby(["model", "seed", "subject"])["t_start_s"].transform("max")
    vd_min = work[work["block"] == "video"].groupby(["model", "seed", "subject"])["t_start_s"].transform("min")
    work["dist_switch_s"] = np.nan
    work.loc[work["block"] == "phone", "dist_switch_s"] = ph_max - work.loc[work["block"] == "phone", "t_start_s"]
    work.loc[work["block"] == "video", "dist_switch_s"] = work.loc[work["block"] == "video", "t_start_s"] - vd_min
    work["bin_60s"] = (work["dist_switch_s"] // 60.0).astype(int)

    bin_rows, trend_rows = [], []
    for m in m_list:
        gm = work[work["model"] == m]
        sub_ph = gm[gm["block"] == "phone"].groupby(["subject", "bin_60s"]).agg(
            recall=("pred", lambda x: float(np.mean(x)) * 100.0), mean_logit=("logit", "mean")
        ).reset_index()
        sub_vd = gm[gm["block"] == "video"].groupby(["subject", "bin_60s"]).agg(
            spec=("pred", lambda x: float(np.mean(x == 0)) * 100.0), mean_logit=("logit", "mean")
        ).reset_index()

        for blk, sbf, mcol in [("phone", sub_ph, "recall"), ("video", sub_vd, "spec")]:
            rhos = []
            for _, gs in sbf.groupby("subject"):
                if len(gs) >= 3 and gs[mcol].std() > 1e-8:
                    rv, _ = spearmanr(gs["bin_60s"].values, gs[mcol].values)
                    if not np.isnan(rv):
                        rhos.append(float(rv))
            rm, rlo, rhi = bca_ci(rhos)
            pw = float(wilcoxon(rhos).pvalue) if len(rhos) >= 5 else np.nan
            trend_rows.append({"model": m, "block": blk, "metric": mcol, "n_subs": len(rhos),
                               "mean_spearman_rho": rm, "rho_lo": rlo, "rho_hi": rhi, "p_wilcoxon_vs_0": pw})
            for b_id, gb in sbf.groupby("bin_60s"):
                if len(gb) >= 10:
                    mm, mlo, mhi = bca_ci(gb[mcol].values)
                    lm, _, _ = bca_ci(gb["mean_logit"].values)
                    bin_rows.append({"model": m, "block": blk, "bin_60s": int(b_id), "dist_range_s": f"{b_id*60}-{(b_id+1)*60}s",
                                     "metric_mean": mm, "ci_lo": mlo, "ci_hi": mhi, "mean_logit": lm, "n_subs": len(gb)})

    tdf, bdf = pd.DataFrame(trend_rows), pd.DataFrame(bin_rows)
    tdf.to_csv(out_dir / "step8a_switch_distance_trends.csv", index=False)
    bdf.to_csv(out_dir / "step8a_switch_distance_60s_bins.csv", index=False)
    print("\n--- 8a. Switch-Distance Trend (Per-Subject Spearman bin vs recall, Wilcoxon vs 0) ---")
    print(tdf.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    bexcl_rows = []
    for m in m_list:
        gm = work[work["model"] == m]
        ref_ba, ref_au = {}, {}
        for (s, _), g in gm.groupby(["subject", "seed"]):
            if g["y_true"].nunique() == 2:
                ref_ba.setdefault(s, []).append(balanced_accuracy_score(g["y_true"], g["pred"]) * 100.0)
                ref_au.setdefault(s, []).append(roc_auc_score(g["y_true"], g["logit"]))
        ref_ba = {s: float(np.mean(v)) for s, v in ref_ba.items()}
        ref_au = {s: float(np.mean(v)) for s, v in ref_au.items()}

        for excl_s in [0, 30, 60, 120]:
            sub_g = gm[gm["dist_switch_s"] >= excl_s]
            cur_ba, cur_au = {}, {}
            for (s, _), g in sub_g.groupby(["subject", "seed"]):
                if g["y_true"].nunique() == 2:
                    cur_ba.setdefault(s, []).append(balanced_accuracy_score(g["y_true"], g["pred"]) * 100.0)
                    cur_au.setdefault(s, []).append(roc_auc_score(g["y_true"], g["logit"]))
            cur_ba = {s: float(np.mean(v)) for s, v in cur_ba.items()}
            cur_au = {s: float(np.mean(v)) for s, v in cur_au.items()}
            common = sorted(set(cur_ba.keys()) & set(ref_ba.keys()))
            bm, blo, bhi = bca_ci([cur_ba[s] for s in common])
            am, alo, ahi = bca_ci([cur_au[s] for s in common])
            dba, dblo, dbhi = bca_ci([cur_ba[s] - ref_ba[s] for s in common])
            dau, _, _ = bca_ci([cur_au[s] - ref_au[s] for s in common])
            bexcl_rows.append({"model": m, "exclude_within_s": excl_s, "n_subs": len(common),
                               "bal_acc": bm, "ba_lo": blo, "ba_hi": bhi, "delta_ba": dba, "dba_lo": dblo, "dba_hi": dbhi,
                               "auroc": am, "au_lo": alo, "au_hi": ahi, "delta_au": dau})
    bedf = pd.DataFrame(bexcl_rows)
    bedf.to_csv(out_dir / "step8b_boundary_exclusion.csv", index=False)
    print("\n--- 8b. Boundary Exclusion (Drop Within 30 / 60 / 120 s of Switch) ---")
    print(bedf[["model", "exclude_within_s", "bal_acc", "delta_ba", "dba_lo", "dba_hi", "auroc"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    vdrift_rows = []
    for m in m_list:
        gv = work[(work["model"] == m) & (work["block"] == "video")]
        h1_l, h2_l = [], []
        for _, gs in gv.groupby("subject"):
            med_t = float(gs["t_start_s"].median())
            v1, v2 = gs.loc[gs["t_start_s"] < med_t, "logit"].mean(), gs.loc[gs["t_start_s"] >= med_t, "logit"].mean()
            if not np.isnan(v1) and not np.isnan(v2):
                h1_l.append(float(v1)); h2_l.append(float(v2))
        diff = np.array(h2_l) - np.array(h1_l)
        dm, dlo, dhi = bca_ci(diff)
        pw = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
        vdrift_rows.append({"model": m, "n_subs": len(diff), "video_half1_logit": np.mean(h1_l),
                            "video_half2_logit": np.mean(h2_l), "delta_h2_minus_h1": dm,
                            "ci_lo": dlo, "ci_hi": dhi, "p_wilcoxon": pw})
    vdf = pd.DataFrame(vdrift_rows)
    vdf.to_csv(out_dir / "step8c_video_drift.csv", index=False)
    print("\n--- 8c. Video Block Drift (Mean Logit 1st vs 2nd Half of Video) ---")
    print(vdf.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def run_step13_statistics(df: pd.DataFrame, root: Path, out_dir: Path):
    print("\n" + "=" * 88)
    print(" STEP 13: STRICT STATISTICS (SEED=2027, HOLM F1/F2/F3, alpha=0.025, 17 ROWS)")
    print("=" * 88)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = df.copy()
    work["pred"] = (work["prob"] >= work["threshold"]).astype(int)

    recs = []
    for (m, var, s, sd), g in work.groupby(["model", "variant", "subject", "seed"]):
        if g["y_true"].nunique() == 2:
            recs.append({"model": m, "variant": var, "subject": s, "seed": sd,
                         "bal_acc": balanced_accuracy_score(g["y_true"], g["pred"]) * 100.0,
                         "auroc": roc_auc_score(g["y_true"], g["logit"])})
    per_sub = pd.DataFrame(recs).groupby(["model", "variant", "subject"], as_index=False)[["bal_acc", "auroc"]].mean()
    piv_ba = per_sub.pivot(index="subject", columns="model", values="bal_acc")
    piv_au = per_sub.pivot(index="subject", columns="model", values="auroc")

    main_baselines = sorted([m for m in per_sub[per_sub["variant"] == "canonical_M1"]["model"].unique() if m != "GazeGraph"],
                            key=lambda x: piv_ba[x].mean(), reverse=True)
    f12_rows = []
    for b in main_baselines:
        c = piv_ba[["GazeGraph", b]].dropna()
        d_ba = (c["GazeGraph"] - c[b]).values
        d_au = (piv_au.loc[c.index, "GazeGraph"] - piv_au.loc[c.index, b]).values
        ba_m, ba_lo, ba_hi = bca_ci(d_ba)
        au_m, au_lo, au_hi = bca_ci(d_au)
        f12_rows.append({
            "comparison": f"GazeGraph vs {b}",
            "delta_ba": ba_m, "dba_lo": ba_lo, "dba_hi": ba_hi, "p_raw_ba": float(wilcoxon(d_ba).pvalue) if np.any(d_ba != 0) else 1.0,
            "delta_au": au_m, "dau_lo": au_lo, "dau_hi": au_hi, "p_raw_au": float(wilcoxon(d_au).pvalue) if np.any(d_au != 0) else 1.0,
        })
    f12 = pd.DataFrame(f12_rows)
    f12["p_holm_F1_ba"] = multipletests(f12["p_raw_ba"].values, method="holm")[1]
    f12["p_holm_F2_au"] = multipletests(f12["p_raw_au"].values, method="holm")[1]
    f12["sig_ba_a025"] = f12["p_holm_F1_ba"] < 0.025
    f12["sig_au_a025"] = f12["p_holm_F2_au"] < 0.025

    m6_models = sorted(per_sub[per_sub["variant"] == "M6_temporal"]["model"].unique())
    f3_rows = []
    for m6 in m6_models:
        base_guess = re.sub(r"\s*\(M=6\)|\s*_?M6\b", "", m6, flags=re.I).strip()
        m1 = next((c for c in piv_ba.columns if c.lower() == base_guess.lower()), None)
        if not m1:
            m1 = next((c for c in piv_ba.columns if c != m6 and base_guess.lower() in c.lower() and "6" not in c), None)
        if not m1:
            continue
        c = piv_ba[[m1, m6]].dropna()
        d_ba = (c[m6] - c[m1]).values
        d_au = (piv_au.loc[c.index, m6] - piv_au.loc[c.index, m1]).values
        ba_m, ba_lo, ba_hi = bca_ci(d_ba)
        au_m, au_lo, au_hi = bca_ci(d_au)
        f3_rows.append({
            "comparison": f"{m6} vs {m1}", "delta_ba": ba_m, "dba_lo": ba_lo, "dba_hi": ba_hi,
            "p_raw_ba": float(wilcoxon(d_ba).pvalue) if np.any(d_ba != 0) else 1.0,
            "delta_au": au_m, "dau_lo": au_lo, "dau_hi": au_hi,
            "p_raw_au": float(wilcoxon(d_au).pvalue) if np.any(d_au != 0) else 1.0,
        })
    f3 = pd.DataFrame(f3_rows)
    if not f3.empty:
        f3["p_holm_F3_ba"] = multipletests(f3["p_raw_ba"].values, method="holm")[1]
        f3["p_holm_F3_au"] = multipletests(f3["p_raw_au"].values, method="holm")[1]

    f12.to_csv(out_dir / "step13_F1_F2_12baselines_holm.csv", index=False)
    f3.to_csv(out_dir / "step13_F3_5temporal_holm.csv", index=False)
    print(f"  Paired table rows: {len(f12)} (F1/F2 baselines) + {len(f3)} (F3 M=6 vs M=1) = {len(f12)+len(f3)} rows")
    print(f12[["comparison", "delta_ba", "p_holm_F1_ba", "sig_ba_a025", "delta_au", "p_holm_F2_au", "sig_au_a025"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    t3_sas = root / "midl_pipeline" / "t3_sas_S29.csv"
    if t3_sas.exists():
        tdf = pd.read_csv(t3_sas)
        if "SAS_total" in tdf.columns:
            cov_df = pd.get_dummies(tdf[["age", "sex", "app_type"]], drop_first=True).astype(float)
            k_cov = cov_df.shape[1]
            X_cov = np.column_stack([np.ones(len(cov_df)), cov_df.values])
            metric_cols = [c for c in tdf.columns if c.startswith(("phone_", "diff_", "bp_"))]
            y_rank = rankdata(tdf["SAS_total"].values.astype(float))
            y_res = y_rank - X_cov @ np.linalg.lstsq(X_cov, y_rank, rcond=None)[0]
            prows = []
            for mc in metric_cols:
                xr = rankdata(tdf[mc].values.astype(float))
                x_res = xr - X_cov @ np.linalg.lstsq(X_cov, xr, rcond=None)[0]
                r_p = float(np.corrcoef(x_res, y_res)[0, 1])
                df_exact = len(tdf) - 2 - k_cov
                t_val = r_p * np.sqrt(df_exact / max(1e-12, 1.0 - r_p ** 2))
                prows.append({"metric": mc, "partial_rho": r_p, "df": df_exact, "k_cov": k_cov,
                              "p_exact": float(2.0 * t_dist.sf(abs(t_val), df=df_exact))})
            pdf_out = pd.DataFrame(prows)
            pdf_out["p_fdr"] = multipletests(pdf_out["p_exact"].values, method="fdr_bh")[1]
            pdf_out = pdf_out.sort_values("p_exact")
            pdf_out.to_csv(out_dir / "step13_partial_spearman_exact_df_fdr.csv", index=False)
            print(f"\n--- Step 13 Partial Spearman (df = n - 2 - {k_cov} = {len(tdf)-2-k_cov}, BH-FDR) Top 5 ---")
            print(pdf_out.head(5).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def run_step16_who_is_hard(df: pd.DataFrame, root: Path, out_dir: Path):
    print("\n" + "=" * 88)
    print(" STEP 16: WHO IS HARD TO DECODE + SUBJECT VS. MODEL VARIANCE SPLIT")
    print("=" * 88)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = df[df["variant"] == "canonical_M1"].copy()
    work["pred"] = (work["prob"] >= work["threshold"]).astype(int)

    recs = [{"model": m, "subject": s, "seed": sd, "bal_acc": balanced_accuracy_score(g["y_true"], g["pred"]) * 100.0}
            for (m, s, sd), g in work.groupby(["model", "subject", "seed"]) if g["y_true"].nunique() == 2]
    piv = pd.DataFrame(recs).groupby(["subject", "model"])["bal_acc"].mean().unstack("model")

    M = piv.dropna().values
    grand = M.mean()
    ss_tot = float(np.sum((M - grand) ** 2))
    ss_sub = float(M.shape[1] * np.sum((M.mean(axis=1) - grand) ** 2))
    ss_mod = float(M.shape[0] * np.sum((M.mean(axis=0) - grand) ** 2))
    ss_res = max(0.0, ss_tot - ss_sub - ss_mod)
    vsplit = {
        "n_subjects": int(M.shape[0]), "n_models": int(M.shape[1]),
        "pct_var_subjects": round(100.0 * ss_sub / ss_tot, 2),
        "pct_var_models": round(100.0 * ss_mod / ss_tot, 2),
        "pct_var_interaction_residual": round(100.0 * ss_res / ss_tot, 2),
    }
    (out_dir / "step16_variance_split.json").write_text(json.dumps(vsplit, indent=2))
    print(f"  [VARIANCE SPLIT] Subjects={vsplit['pct_var_subjects']:.1f}% | Models={vsplit['pct_var_models']:.1f}% | Interaction={vsplit['pct_var_interaction_residual']:.1f}%")

    gg_s = piv["GazeGraph"].rename("gg_bal_acc").reset_index()
    part_p = root / "data" / "ds007537" / "participants.tsv"
    qc_p = root / "runs" / "benchmark_results" / "phase1_subject_inventory_fixed.csv"
    npz_p = root / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz"

    if part_p.exists():
        pdf = pd.read_csv(part_p, sep="\t")
        pdf["subject"] = pdf["participant_id"].map(norm_sub)
        gg_s = gg_s.merge(pdf[["subject", "age", "sex", "app_type"]], on="subject", how="left")
    if qc_p.exists():
        qdf = pd.read_csv(qc_p)
        sc = next(c for c in qdf.columns if "part" in c.lower() or "subj" in c.lower())
        qdf["subject"] = qdf[sc].map(norm_sub)
        keep_q = [c for c in ["subject", "bad_channels", "tobii_sample_validity_pct", "et_valid_windows_pct", "n_windows"] if c in qdf.columns]
        gg_s = gg_s.merge(qdf[keep_q], on="subject", how="left")
    if npz_p.exists():
        z = np.load(npz_p, allow_pickle=True)
        subs_z = np.array([norm_sub(s) for s in z["subs"]])
        c_mat, n_mat = z["c"].astype(float), z["n"].astype(float)
        sub_cn = []
        for s in sorted(pd.unique(subs_z)):
            m = (subs_z == s)
            rec = {"subject": s, "context_dispersion_mean": float(np.nanstd(c_mat[m]))}
            for j in range(n_mat.shape[1]):
                rec[f"nuisance_n{j}_mean"] = float(np.nanmean(np.abs(n_mat[m, j])))
            sub_cn.append(rec)
        gg_s = gg_s.merge(pd.DataFrame(sub_cn), on="subject", how="left")

    assoc_rows = []
    if "app_type" in gg_s.columns:
        g_vals = gg_s.loc[gg_s["app_type"].astype(str).str.upper() == "G", "gg_bal_acc"].dropna().values
        s_vals = gg_s.loc[gg_s["app_type"].astype(str).str.upper() == "S", "gg_bal_acc"].dropna().values
        if len(g_vals) >= 3 and len(s_vals) >= 3:
            _, p_mw = mannwhitneyu(g_vals, s_vals, alternative="two-sided")
            assoc_rows.append({"factor": "app_type (Gaming vs Short-Video)", "test": "Mann-Whitney U",
                               "stat": float(np.median(g_vals) - np.median(s_vals)), "p_raw": float(p_mw),
                               "n": len(g_vals) + len(s_vals)})
    for col in [c for c in gg_s.columns if c not in ("subject", "gg_bal_acc", "sex", "app_type") and pd.api.types.is_numeric_dtype(gg_s[c])]:
        sub_xy = gg_s[["gg_bal_acc", col]].dropna()
        if len(sub_xy) >= 10 and sub_xy[col].std() > 1e-8:
            rho, p_sp = spearmanr(sub_xy["gg_bal_acc"], sub_xy[col])
            assoc_rows.append({"factor": col, "test": "Spearman rho", "stat": float(rho), "p_raw": float(p_sp), "n": len(sub_xy)})

    adf = pd.DataFrame(assoc_rows)
    if not adf.empty:
        adf["p_fdr"] = multipletests(adf["p_raw"].values, method="fdr_bh")[1]
        adf = adf.sort_values("p_raw")
        adf.to_csv(out_dir / "step16_difficulty_associations.csv", index=False)
        print("\n--- Step 16: Associations With Per-Subject GazeGraph BalAcc (BH-FDR) ---")
        print(adf.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    r = Path(args.root)
    df = pd.read_csv(r / "runs" / "v7" / "master_predictions_v7.csv")
    run_step8_timing(df, r / "runs" / "v7" / "step8_timing")
    run_step13_statistics(df, r, r / "runs" / "v7" / "step13_statistics")
    run_step16_who_is_hard(df, r, r / "runs" / "v7" / "step16_difficulty")


if __name__ == "__main__":
    main()
