#!/usr/bin/env python3
# Module: 05_bootstrapping_and_statistics/01_metrics_core_v9.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 05_bootstrapping_and_statistics/01_metrics_core_v9.py

"""
V9 Single Source of Truth: Metrics, Calibration (R1-R6), 3-Way Variance Split & 4-Category TOST.
Every V9 table and figure script imports strictly from this module.
"""
import re
import numpy as np
import pandas as pd
from scipy.special import expit, logit as scipy_logit
from scipy.stats import bootstrap, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

BOOT_SEED = 2027
N_BOOT = 10000
SUBS_29 = [f"sub-{i:02d}" for i in range(1, 31) if i != 6]


def norm_sub(v) -> str:
    s = str(v).strip().lower()
    if s.startswith("chb"):
        return s
    m = re.search(r"(\d+)", s)
    return f"sub-{int(m.group(1)):02d}" if m else s


def safe_logit_from_prob(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return scipy_logit(p_clip)


def ensure_standard_columns(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "subject" not in d.columns and "patient" in d.columns:
        d["subject"] = d["patient"].astype(str)
    else:
        d["subject"] = d["subject"].map(norm_sub)
    if "seed" not in d.columns:
        d["seed"] = 0
    if "window_idx" not in d.columns:
        d["window_idx"] = d["window"] if "window" in d.columns else d.groupby(["subject", "seed"]).cumcount()
    if "prob" not in d.columns and "y_prob" in d.columns:
        d["prob"] = d["y_prob"]
    if "threshold" not in d.columns:
        d["threshold"] = d["tau"] if "tau" in d.columns else 0.5
    if "logit" not in d.columns or d["logit"].isna().all():
        d["logit"] = safe_logit_from_prob(d["prob"].values)
    d["y_true"] = d["y_true"].astype(int)
    d["prob"] = d["prob"].astype(float)
    d["logit"] = d["logit"].astype(float)
    d["threshold"] = d["threshold"].astype(float)
    return d


def bca_ci(vals, n_resamples: int = N_BOOT, seed: int = BOOT_SEED, conf: float = 0.95):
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
            raise ValueError("NaN BCa")
        return m, lo, hi
    except Exception:
        res = bootstrap((arr,), np.mean, confidence_level=conf, n_resamples=n_resamples, method="percentile", random_state=rng)
        return m, float(res.confidence_interval.low), float(res.confidence_interval.high)


def holm_adjust(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    out = np.full(n, np.nan)
    valid = ~np.isnan(p)
    pv = p[valid]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pv[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    out[valid] = adj
    return out


def opt_thr_scores(y: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    s = np.asarray(scores, dtype=float)
    qs = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 97)))
    best_t, best_ba = float(np.median(s)), -1.0
    for t in qs:
        ba = balanced_accuracy_score(y, (s >= t).astype(int))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(m):
            ece += (m.sum() / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def fit_platt_slope_intercept(y: np.ndarray, logits: np.ndarray):
    y = np.asarray(y, dtype=int)
    x = np.clip(np.asarray(logits, dtype=float), -20.0, 20.0).reshape(-1, 1)
    if len(np.unique(y)) < 2:
        return 1.0, 0.0
    clf = LogisticRegression(C=1e4, max_iter=500, solver="lbfgs").fit(x, y)
    return float(clf.coef_[0, 0]), float(clf.intercept_[0])


def apply_causal_m3_pooling(df: pd.DataFrame, M: int = 3) -> pd.DataFrame:
    d = ensure_standard_columns(df).sort_values(["seed", "subject", "window_idx"]).reset_index(drop=True)
    grp_cols = ["seed", "subject", "block"] if ("block" in d.columns and d["block"].notna().all()) else ["seed", "subject", "y_true"]
    pooled_logits = np.empty(len(d), dtype=float)
    for _, idx in d.groupby(grp_cols, sort=False).groups.items():
        vals = d.loc[idx, "logit"].values
        pooled_logits[idx] = pd.Series(vals).rolling(window=M, min_periods=1).mean().values
    d["logit"] = pooled_logits
    d["prob"] = expit(np.clip(pooled_logits, -20.0, 20.0))
    return d


def score_predictions_canonical(df: pd.DataFrame, compute_r3: bool = True):
    """
    LOCKED SINGLE SCORING FUNCTION (Step 2):
      Per seed -> per-subject median/IQR (iq>=1e-6 else std+1e-6) -> LOO train-subjects tau_R4
      -> per-(subject, seed) BalAcc/AUROC -> mean over seeds -> mean over subjects.
      R3 (LOCKED Step 4): LOO training-subjects Platt calibration thresholded at 0.50.
    """
    dm = ensure_standard_columns(df)
    seeds = sorted(dm["seed"].unique())
    subs = sorted(dm["subject"].unique())

    dm["z_subj"] = np.nan
    dm["tau_r4"] = np.nan
    dm["prob_r3"] = np.nan
    dm["prob_r4"] = np.nan

    for sd in seeds:
        gsd = dm.loc[dm["seed"] == sd]
        subs_sd = sorted(gsd["subject"].unique())
        for s in subs_sd:
            idx = gsd.index[gsd["subject"] == s]
            lv = gsd.loc[idx, "logit"].values
            if len(lv) == 0:
                continue
            iq = float(np.percentile(lv, 75) - np.percentile(lv, 25))
            scale = iq if iq >= 1e-6 else (float(np.std(lv)) + 1e-6)
            dm.loc[idx, "z_subj"] = (lv - float(np.median(lv))) / scale

        for ts in subs_sd:
            tr_i = gsd.index[gsd["subject"] != ts]
            te_i = gsd.index[gsd["subject"] == ts]
            if len(te_i) == 0 or len(tr_i) == 0:
                continue
            y_tr = gsd.loc[tr_i, "y_true"].values
            z_tr = dm.loc[tr_i, "z_subj"].values
            z_te = dm.loc[te_i, "z_subj"].values

            dm.loc[te_i, "tau_r4"] = opt_thr_scores(y_tr, z_tr)
            a4, b4 = fit_platt_slope_intercept(y_tr, z_tr)
            dm.loc[te_i, "prob_r4"] = expit(np.clip(a4 * z_te + b4, -20.0, 20.0))

            if compute_r3:
                a3, b3 = fit_platt_slope_intercept(y_tr, gsd.loc[tr_i, "logit"].values)
                dm.loc[te_i, "prob_r3"] = expit(np.clip(a3 * gsd.loc[te_i, "logit"].values + b3, -20.0, 20.0))

    rows_ss = []
    for (s, sd), g in dm.groupby(["subject", "seed"]):
        yv = g["y_true"].values
        pv = g["prob"].values
        lv = g["logit"].values
        zv = g["z_subj"].values
        if len(np.unique(yv)) < 2:
            continue
        r1 = balanced_accuracy_score(yv, (pv >= 0.5).astype(int)) * 100.0
        r2 = balanced_accuracy_score(yv, (pv >= g["threshold"].values).astype(int)) * 100.0
        r3 = balanced_accuracy_score(yv, (g["prob_r3"].values >= 0.5).astype(int)) * 100.0 if compute_r3 else np.nan
        r4 = balanced_accuracy_score(yv, (zv >= g["tau_r4"].values).astype(int)) * 100.0
        qs = np.unique(np.quantile(lv, np.linspace(0.02, 0.98, 97)))
        r6 = max(balanced_accuracy_score(yv, (lv >= t).astype(int)) * 100.0 for t in qs)
        au = roc_auc_score(yv, lv)
        rows_ss.append({"subject": s, "seed": sd, "R1": r1, "R2": r2, "R3": r3, "R4": r4, "R6": r6, "AUROC": au})

    per_ss = pd.DataFrame(rows_ss).set_index(["subject", "seed"])
    per_sub = per_ss.groupby("subject").mean()
    if len(seeds) > 1:
        seed_means = per_ss.groupby("seed")[["R2", "R4"]].mean()
        seed_sd_r2 = float(seed_means["R2"].std(ddof=1))
        seed_sd_r4 = float(seed_means["R4"].std(ddof=1))
    else:
        seed_sd_r2, seed_sd_r4 = 0.0, 0.0
    return per_sub, per_ss, dm, seed_sd_r2, seed_sd_r4


def variance_split_3way(df: pd.DataFrame) -> dict:
    """LOCKED SINGLE 3-WAY VARIANCE DECOMPOSITION (Step 3): Subject / Seed / Window Residual."""
    dm = ensure_standard_columns(df)
    out = {}
    subj_shares = []
    for cname, cval in [("phone", 1), ("video", 0)]:
        sc = dm[dm["y_true"] == cval]
        vals = sc["logit"].values
        v_tot = float(np.var(vals, ddof=0))
        if v_tot < 1e-12:
            out[cname] = {"pct_subject": 0.0, "pct_seed": 0.0, "pct_window": 100.0}
            continue
        mu_all = float(np.mean(vals))
        sub_means = sc.groupby("subject")["logit"].transform("mean").values
        ss_means = sc.groupby(["subject", "seed"])["logit"].transform("mean").values
        ss_sub = float(np.mean((sub_means - mu_all) ** 2))
        ss_seed = float(np.mean((ss_means - sub_means) ** 2))
        ss_win = float(np.mean((vals - ss_means) ** 2))
        tot = ss_sub + ss_seed + ss_win
        out[cname] = {
            "pct_subject": 100.0 * ss_sub / tot,
            "pct_seed": 100.0 * ss_seed / tot,
            "pct_window": 100.0 * ss_win / tot,
        }
        subj_shares.append(100.0 * ss_sub / tot)

    raw_aus, cen_aus, sub_aus = [], [], []
    for _, g in dm.groupby("seed"):
        raw_aus.append(roc_auc_score(g["y_true"], g["logit"]))
        g_idx = g.reset_index(drop=True)
        z_v = np.empty(len(g_idx), dtype=float)
        for _, idx in g_idx.groupby("subject").groups.items():
            lv = g_idx.loc[idx, "logit"].values
            iq = float(np.percentile(lv, 75) - np.percentile(lv, 25))
            z_v[idx] = (lv - float(np.median(lv))) / (iq if iq >= 1e-6 else (float(np.std(lv)) + 1e-6))
            if len(np.unique(g_idx.loc[idx, "y_true"].values)) == 2:
                sub_aus.append(roc_auc_score(g_idx.loc[idx, "y_true"].values, lv))
        cen_aus.append(roc_auc_score(g_idx["y_true"].values, z_v))

    out["mean_pct_subject"] = float(np.mean(subj_shares)) if subj_shares else np.nan
    out["pooled_auroc_raw"] = float(np.mean(raw_aus))
    out["pooled_auroc_centred"] = float(np.mean(cen_aus))
    out["within_subj_auroc"] = float(np.mean(sub_aus))
    return out


def tost_4category(diffs, sesoi: float, alpha: float = 0.05) -> dict:
    """LOCKED 4-CATEGORY EQUIVALENCE RULE (Step 12): Full - Variant."""
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    m, lo95, hi95 = bca_ci(d, conf=0.95)
    _, lo90, hi90 = bca_ci(d, conf=0.90)
    p_two = float(wilcoxon(d).pvalue) if len(d) >= 5 and np.any(d != 0) else 1.0
    p_gt = float(wilcoxon(d + sesoi, alternative="greater").pvalue) if len(d) >= 5 else 1.0
    p_lt = float(wilcoxon(d - sesoi, alternative="less").pvalue) if len(d) >= 5 else 1.0
    p_tost = max(p_gt, p_lt)

    if lo95 > sesoi:
        verdict = "Helps"
    elif hi95 < -sesoi:
        verdict = "Lowers perf"
    elif lo95 > 0.0 and hi95 <= sesoi:
        verdict = "Sig. but negligible"
    elif hi95 < 0.0 and lo95 >= -sesoi:
        verdict = "Sig. but negligible (lowers)"
    elif hi95 < 0.0 and lo95 < -sesoi:
        verdict = "Lowers perf (sig.)"
    elif p_tost < alpha and lo90 > -sesoi and hi90 < sesoi:
        verdict = "Equivalent"
    else:
        verdict = "Inconclusive"

    return {
        "mean": m, "lo95": lo95, "hi95": hi95, "lo90": lo90, "hi90": hi90,
        "p_two": p_two, "p_tost": p_tost, "verdict": verdict,
    }
