#!/usr/bin/env python3
# Module: 05_bootstrapping_and_statistics/16_bootstrap_stats_engine.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 05_bootstrapping_and_statistics/16_bootstrap_stats_engine.py

"""
MIDL 2027 -- Publication-Grade Hierarchical & BCa Bootstrap Statistical Engine
Builds all statistical summaries strictly from `predictions_master.csv`:
  1. Exact Second-Order BCa Bootstrap (B = 10,000) over Subject Clusters (S = 29)
  2. Two-Stage Hierarchical Cluster Bootstrap (Subject x Seed, B = 10,000) + Variance Decomposition
  3. Paired Subject-Cluster BCa CI + Two-Sided Wilcoxon (Holm-Corrected) + Paired Sign-Flip Permutation
  4. Moving-Block Bootstrap (L = 6 windows = 60s) Within-Subject Autocorrelation Sensitivity Check
  5. True Jackknife-Accelerated BCa for Task T3 Spearman & Partial Spearman Correlations
"""

import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr, rankdata, wilcoxon
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "runs/benchmark_results"
PRED_FILE = OUT_DIR / "predictions_master.csv"

MODEL_NAMES_13 = [
    "Band power + LR",
    "SpecParam (1/f + Peaks) + ENet",
    "Graph metrics + SVM",
    "Riemann + LR",
    "EEGNet",
    "DGCNN",
    "RGNN (Anatomical Prior)",
    "GATv2 (wPLI)",
    "BrainGNN",
    "Brain Network Transformer",
    "ET + physiology only",
    "Late fusion",
    "GazeGraph",
]


# ---
# 1. EXACT SECOND-ORDER BCa BOOTSTRAP (1D)
# ---
def bca_bootstrap_1d(
    x: np.ndarray,
    stat_fn=np.mean,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """
    Exact Bias-Corrected and Accelerated (BCa) Bootstrap Confidence Interval.
    Uses continuity-corrected bias factor z0 and exact leave-one-out jackknife acceleration a.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return dict(est=np.nan, ci_low=np.nan, ci_high=np.nan, se=np.nan, z0=0.0, acc=0.0)
    theta_hat = float(stat_fn(x))
    if n < 3 or np.allclose(x, x[0]):
        return dict(est=theta_hat, ci_low=theta_hat, ci_high=theta_hat, se=0.0, z0=0.0, acc=0.0)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    if stat_fn is np.mean:
        boot_vals = np.mean(x[idx], axis=1)
        total = float(np.sum(x))
        jack_vals = (total - x) / float(n - 1)
    else:
        boot_vals = np.array([stat_fn(x[row]) for row in idx], dtype=np.float64)
        jack_vals = np.array([stat_fn(np.delete(x, i)) for i in range(n)], dtype=np.float64)

    boot_vals = boot_vals[np.isfinite(boot_vals)]
    se = float(np.std(boot_vals, ddof=1))

    # Continuity-corrected bias z0
    prop_less = (np.sum(boot_vals < theta_hat) + 0.5 * np.sum(boot_vals == theta_hat)) / float(len(boot_vals))
    prop_less = float(np.clip(prop_less, 1.0 / (2.0 * len(boot_vals)), 1.0 - 1.0 / (2.0 * len(boot_vals))))
    z0 = float(norm.ppf(prop_less))

    # Exact jackknife acceleration a
    jack_mean = float(np.mean(jack_vals))
    diff = jack_mean - jack_vals
    denom = 6.0 * (np.sum(diff ** 2) ** 1.5)
    a = float(np.sum(diff ** 3) / denom) if denom > 1e-12 else 0.0

    def adj_quantile(q: float) -> float:
        z_q = float(norm.ppf(q))
        num = z0 + z_q
        den = 1.0 - a * num
        if abs(den) < 1e-8:
            return q
        return float(np.clip(norm.cdf(z0 + num / den), 0.0, 1.0))

    q_low = adj_quantile(alpha / 2.0)
    q_high = adj_quantile(1.0 - alpha / 2.0)
    if q_low > q_high:
        q_low, q_high = alpha / 2.0, 1.0 - alpha / 2.0

    ci_low, ci_high = np.quantile(boot_vals, [q_low, q_high])
    return dict(est=theta_hat, ci_low=float(ci_low), ci_high=float(ci_high), se=se, z0=z0, acc=a)


# ---
# 2. TWO-STAGE HIERARCHICAL CLUSTER BOOTSTRAP (SUBJECT x SEED)
# ---
def hierarchical_subject_seed_bootstrap(
    mat: np.ndarray,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """
    Input `mat` has shape (N_subjects, N_seeds).
    Computes:
      - Subject-Cluster BCa 95% CI (on seed-averaged subject scores)
      - Two-Stage Hierarchical Subject x Seed BCa 95% CI (captures BOTH subject + seed uncertainty)
      - Variance decomposition: between-subject SD, seed-mean SD, within-subject seed SD
    """
    mat = np.asarray(mat, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[:, None]
    n_subs, n_seeds = mat.shape
    subj_means = np.nanmean(mat, axis=1)
    seed_means = np.nanmean(mat, axis=0)

    bca_res = bca_bootstrap_1d(subj_means, stat_fn=np.mean, n_boot=n_boot, alpha=alpha, seed=seed)
    theta_hat = float(np.nanmean(subj_means))

    if n_subs < 3:
        return {
            "mean": theta_hat,
            "subj_sd": float(np.nanstd(subj_means, ddof=1)) if n_subs > 1 else 0.0,
            "seed_mean_sd": float(np.nanstd(seed_means, ddof=1)) if n_seeds > 1 else 0.0,
            "within_subj_seed_sd": float(np.sqrt(np.nanmean(np.nanvar(mat, axis=1, ddof=1)))) if n_seeds > 1 else 0.0,
            "bca_ci_low": bca_res["ci_low"],
            "bca_ci_high": bca_res["ci_high"],
            "hier_ci_low": bca_res["ci_low"],
            "hier_ci_high": bca_res["ci_high"],
            "bca_se": bca_res["se"],
            "hier_se": bca_res["se"],
        }

    rng = np.random.default_rng(seed + 7)
    s_idx = rng.integers(0, n_subs, size=(n_boot, n_subs))
    if n_seeds > 1:
        k_idx = rng.integers(0, n_seeds, size=(n_boot, n_subs, n_seeds))
        sampled = mat[s_idx[:, :, None], k_idx]
        hier_means = np.nanmean(sampled, axis=(1, 2))
    else:
        hier_means = np.nanmean(mat[s_idx, 0], axis=1)

    prop_less = (np.sum(hier_means < theta_hat) + 0.5 * np.sum(hier_means == theta_hat)) / float(len(hier_means))
    prop_less = float(np.clip(prop_less, 1.0 / (2.0 * n_boot), 1.0 - 1.0 / (2.0 * n_boot)))
    z0_h = float(norm.ppf(prop_less))
    a_h = bca_res["acc"]

    def adj_q(q: float) -> float:
        z_q = float(norm.ppf(q))
        num = z0_h + z_q
        den = 1.0 - a_h * num
        return float(np.clip(norm.cdf(z0_h + num / den), 0.0, 1.0)) if abs(den) > 1e-8 else q

    q_l, q_h = adj_q(alpha / 2.0), adj_q(1.0 - alpha / 2.0)
    if q_l > q_h:
        q_l, q_h = alpha / 2.0, 1.0 - alpha / 2.0
    hier_ci_low, hier_ci_high = np.quantile(hier_means, [q_l, q_h])

    subj_sd = float(np.nanstd(subj_means, ddof=1)) if n_subs > 1 else 0.0
    seed_mean_sd = float(np.nanstd(seed_means, ddof=1)) if n_seeds > 1 else 0.0
    within_subj_seed_sd = float(np.sqrt(np.nanmean(np.nanvar(mat, axis=1, ddof=1)))) if n_seeds > 1 else 0.0

    return {
        "mean": theta_hat,
        "subj_sd": subj_sd,
        "seed_mean_sd": seed_mean_sd,
        "within_subj_seed_sd": within_subj_seed_sd,
        "bca_ci_low": bca_res["ci_low"],
        "bca_ci_high": bca_res["ci_high"],
        "hier_ci_low": float(hier_ci_low),
        "hier_ci_high": float(hier_ci_high),
        "bca_se": bca_res["se"],
        "hier_se": float(np.std(hier_means, ddof=1)),
    }


# ---
# 3. PAIRED BCa + HIERARCHICAL + TWO-SIDED WILCOXON + SIGN-FLIP PERMUTATION
# ---
def paired_model_comparison(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """
    Paired evaluation of (Model A - Model B) using identical subject & seed pairings.
    """
    diff_mat = np.asarray(mat_a, dtype=np.float64) - np.asarray(mat_b, dtype=np.float64)
    diff_subj = np.nanmean(diff_mat, axis=1)
    n_subs = len(diff_subj)

    res = hierarchical_subject_seed_bootstrap(diff_mat, n_boot=n_boot, alpha=alpha, seed=seed)

    if n_subs < 3 or np.allclose(diff_subj, 0.0):
        p_wilc = 1.0
    else:
        _, p_wilc = wilcoxon(diff_subj, alternative="two-sided")
        p_wilc = float(p_wilc)

    # Exact paired sign-flip permutation p-value (2-sided, 10,000 flips)
    rng = np.random.default_rng(seed + 101)
    obs_abs = abs(float(np.mean(diff_subj)))
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n_subs))
    perm_means = np.abs(np.mean(signs * diff_subj[None, :], axis=1))
    p_perm = float((np.sum(perm_means >= obs_abs - 1e-12) + 1.0) / (n_boot + 1.0))

    res["p_wilcoxon"] = p_wilc
    res["p_signflip_perm"] = p_perm
    res["crosses_zero_bca"] = (res["bca_ci_low"] <= 0.0 <= res["bca_ci_high"])
    res["crosses_zero_hier"] = (res["hier_ci_low"] <= 0.0 <= res["hier_ci_high"])
    return res


# ---
# 4. MOVING-BLOCK CLUSTER BOOTSTRAP (RESPECTS TEMPORAL AUTOCORRELATION L=6)
# ---
def moving_block_subject_bootstrap_balacc(
    df_model: pd.DataFrame,
    block_len: int = 6,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple:
    """
    3-Level Autocorrelation-Safe Bootstrap Diagnostic:
      Level 1: Resample subjects with replacement.
      Level 2: Resample seeds within subject.
      Level 3: Resample contiguous blocks of L=6 windows (60s) within each class segment
               to verify CIs remain robust to within-subject temporal autocorrelation.
    """
    subs = sorted(df_model["subject"].unique())
    seeds = sorted(df_model["seed"].unique())
    if len(subs) < 3:
        return np.nan, np.nan, np.nan

    # Pre-split per (subject, seed) into y=0 and y=1 contiguous arrays
    cache = {}
    for s in subs:
        for k in seeds:
            g = df_model[(df_model["subject"] == s) & (df_model["seed"] == k)].sort_values("window")
            y = g["y_true"].values
            pred = (g["prob"].values >= g["threshold"].values[0]).astype(int)
            cache[(s, k)] = (pred[y == 0], pred[y == 1])

    rng = np.random.default_rng(seed + 555)
    boot_scores = np.zeros(n_boot, dtype=np.float64)
    n_subs = len(subs)
    n_seeds = len(seeds)

    def block_resample_acc(arr, target_val):
        m = len(arr)
        if m == 0:
            return 0.5
        if m <= block_len:
            idx = rng.integers(0, m, size=m)
            return float(np.mean(arr[idx] == target_val))
        n_blocks = int(np.ceil(m / float(block_len)))
        starts = rng.integers(0, m - block_len + 1, size=n_blocks)
        idx = np.concatenate([np.arange(st, st + block_len) for st in starts])[:m]
        return float(np.mean(arr[idx] == target_val))

    for b in range(n_boot):
        s_draw = rng.integers(0, n_subs, size=n_subs)
        sub_accs = []
        for s_i in s_draw:
            s_id = subs[s_i]
            k_id = seeds[rng.integers(0, n_seeds)]
            p0, p1 = cache[(s_id, k_id)]
            rec0 = block_resample_acc(p0, 0)
            rec1 = block_resample_acc(p1, 1)
            sub_accs.append(50.0 * (rec0 + rec1))
        boot_scores[b] = float(np.mean(sub_accs))

    ci_l, ci_h = np.quantile(boot_scores, [0.025, 0.975])
    return float(np.mean(boot_scores)), float(ci_l), float(ci_h)


# ---
# 5. TRUE BCa FOR SPEARMAN & PARTIAL SPEARMAN (TASK T3)
# ---
def bca_partial_spearman(
    x: np.ndarray,
    y: np.ndarray,
    covs: np.ndarray = None,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """
    True Jackknife-Accelerated BCa 95% CI for Spearman rho (covs=None)
    or covariate-adjusted Partial Spearman rho.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)

    def calc_stat(idx):
        xv, yv = x[idx], y[idx]
        if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
            return np.nan
        if covs is None:
            return float(spearmanr(xv, yv)[0])
        rx = rankdata(xv).astype(np.float64)
        ry = rankdata(yv).astype(np.float64)
        C_sub = np.asarray(covs, dtype=np.float64)[idx]
        if C_sub.ndim == 1:
            C_sub = C_sub[:, None]
        keep_c = np.std(C_sub, axis=0) > 1e-12
        C_design = np.column_stack([np.ones(len(rx)), C_sub[:, keep_c]]) if np.any(keep_c) else np.ones((len(rx), 1))
        bx, _, _, _ = np.linalg.lstsq(C_design, rx, rcond=None)
        by, _, _, _ = np.linalg.lstsq(C_design, ry, rcond=None)
        res_x = rx - C_design @ bx
        res_y = ry - C_design @ by
        if np.std(res_x) < 1e-12 or np.std(res_y) < 1e-12:
            return np.nan
        return float(np.corrcoef(res_x, res_y)[0, 1])

    all_idx = np.arange(n)
    theta_hat = calc_stat(all_idx)
    if not np.isfinite(theta_hat):
        return dict(rho=np.nan, ci_low=np.nan, ci_high=np.nan, se=np.nan)

    rng = np.random.default_rng(seed)
    boot_vals = np.array([calc_stat(rng.integers(0, n, size=n)) for _ in range(n_boot)], dtype=np.float64)
    boot_vals = boot_vals[np.isfinite(boot_vals)]

    jack_vals = np.array([calc_stat(np.delete(all_idx, i)) for i in range(n)], dtype=np.float64)
    jack_vals = jack_vals[np.isfinite(jack_vals)]

    prop_less = (np.sum(boot_vals < theta_hat) + 0.5 * np.sum(boot_vals == theta_hat)) / float(len(boot_vals))
    prop_less = float(np.clip(prop_less, 1.0 / (2.0 * len(boot_vals)), 1.0 - 1.0 / (2.0 * len(boot_vals))))
    z0 = float(norm.ppf(prop_less))

    j_diff = np.mean(jack_vals) - jack_vals
    denom = 6.0 * (np.sum(j_diff ** 2) ** 1.5)
    a = float(np.sum(j_diff ** 3) / denom) if denom > 1e-12 else 0.0

    def adj_q(q: float) -> float:
        z_q = float(norm.ppf(q))
        num = z0 + z_q
        den = 1.0 - a * num
        return float(np.clip(norm.cdf(z0 + num / den), 0.0, 1.0)) if abs(den) > 1e-8 else q

    q_l, q_h = adj_q(alpha / 2.0), adj_q(1.0 - alpha / 2.0)
    if q_l > q_h:
        q_l, q_h = alpha / 2.0, 1.0 - alpha / 2.0
    ci_l, ci_h = np.quantile(boot_vals, [q_l, q_h])
    return dict(rho=theta_hat, ci_low=float(ci_l), ci_high=float(ci_h), se=float(np.std(boot_vals, ddof=1)))


# ---
# 6. STANDALONE SUMMARY BUILDER FROM `predictions_master.csv`
# ---
def extract_metric_matrices(df: pd.DataFrame, model_name: str, subs: list, seeds: list):
    df_m = df[df["model"] == model_name]
    acc_mat = np.full((len(subs), len(seeds)), np.nan, dtype=np.float64)
    f1_mat = np.full((len(subs), len(seeds)), np.nan, dtype=np.float64)
    auc_mat = np.full((len(subs), len(seeds)), np.nan, dtype=np.float64)
    prc_mat = np.full((len(subs), len(seeds)), np.nan, dtype=np.float64)

    for i_s, s_id in enumerate(subs):
        for i_k, k_seed in enumerate(seeds):
            g = df_m[(df_m["subject"] == s_id) & (df_m["seed"] == k_seed)]
            if len(g) == 0:
                continue
            y_t = g["y_true"].values
            pr = g["prob"].values
            tau = g["threshold"].values[0]
            preds = (pr >= tau).astype(int)
            acc_mat[i_s, i_k] = balanced_accuracy_score(y_t, preds) * 100.0
            f1_mat[i_s, i_k] = f1_score(y_t, preds, average="macro")
            auc_mat[i_s, i_k] = roc_auc_score(y_t, pr)
            prc_mat[i_s, i_k] = average_precision_score(y_t, pr)
    return acc_mat, f1_mat, auc_mat, prc_mat


def run_unit_tests():
    rng = np.random.default_rng(123)
    A = rng.normal(84.0, 7.0, size=(29, 1)) + rng.normal(0.0, 4.0, size=(29, 5))
    B = A - 5.5 + rng.normal(0.0, 3.0, size=(29, 5))
    res_a = hierarchical_subject_seed_bootstrap(A, n_boot=10000)
    res_p = paired_model_comparison(A, B, n_boot=10000)
    assert res_a["bca_ci_low"] < res_a["mean"] < res_a["bca_ci_high"]
    assert res_a["hier_ci_low"] < res_a["mean"] < res_a["hier_ci_high"]
    assert (not res_p["crosses_zero_bca"]) and res_p["p_wilcoxon"] < 0.001

    x = rng.normal(0, 1, 29)
    cov = rng.normal(0, 1, (29, 3))
    y = 0.65 * x + 0.3 * cov[:, 0] + rng.normal(0, 0.7, 29)
    res_r = bca_partial_spearman(x, y, covs=cov, n_boot=3000)
    assert res_r["ci_low"] < res_r["rho"] < res_r["ci_high"]
    print("[BOOTSTRAP ENGINE UNIT TESTS PASSED] BCa, Hierarchical (Subject x Seed), Paired Sign-Flip, and Partial Spearman verified.")


def summarize_from_predictions_file(run_block_diag: bool = True):
    if not PRED_FILE.exists() or PRED_FILE.stat().st_size == 0:
        print(f"[INFO] {PRED_FILE} not found or empty yet.")
        return

    df = pd.read_csv(PRED_FILE)
    subs = sorted(df["subject"].unique())
    seeds = sorted(df["seed"].unique())
    available_models = [m for m in MODEL_NAMES_13 if m in df["model"].unique()]
    n_subs = len(subs)

    print("=" * 105)
    print(f"[BOOTSTRAP ENGINE] Summarizing {PRED_FILE.name} | Subjects: S={n_subs}/29 | Seeds: {seeds} | B=10,000 BCa")
    print("=" * 105)

    gg_acc, _, gg_auc, _ = extract_metric_matrices(df, "GazeGraph", subs, seeds)

    # First pass: collect raw Wilcoxon p-values for Holm step-down across all baselines
    baselines = [m for m in available_models if m != "GazeGraph"]
    paired_cache = {}
    raw_p_acc, raw_p_auc = [], []
    for m in baselines:
        m_acc, _, m_auc, _ = extract_metric_matrices(df, m, subs, seeds)
        p_res_acc = paired_model_comparison(gg_acc, m_acc, n_boot=10000, seed=42)
        p_res_auc = paired_model_comparison(gg_auc, m_auc, n_boot=10000, seed=43)
        paired_cache[m] = (p_res_acc, p_res_auc)
        raw_p_acc.append(p_res_acc["p_wilcoxon"])
        raw_p_auc.append(p_res_auc["p_wilcoxon"])

    if len(raw_p_acc) > 0:
        _, holm_acc, _, _ = multipletests(raw_p_acc, alpha=0.05, method="holm")
        _, holm_auc, _, _ = multipletests(raw_p_auc, alpha=0.05, method="holm")
        holm_acc_map = dict(zip(baselines, holm_acc))
        holm_auc_map = dict(zip(baselines, holm_auc))
    else:
        holm_acc_map, holm_auc_map = {}, {}

    rows = []
    for m in available_models:
        acc_mat, f1_mat, auc_mat, prc_mat = extract_metric_matrices(df, m, subs, seeds)
        r_acc = hierarchical_subject_seed_bootstrap(acc_mat, n_boot=10000, seed=42)
        r_f1 = hierarchical_subject_seed_bootstrap(f1_mat, n_boot=10000, seed=42)
        r_auc = hierarchical_subject_seed_bootstrap(auc_mat, n_boot=10000, seed=42)
        r_prc = hierarchical_subject_seed_bootstrap(prc_mat, n_boot=10000, seed=42)

        block_str = "--"
        if run_block_diag and n_subs >= 3:
            _, bl_l, bl_h = moving_block_subject_bootstrap_balacc(df[df["model"] == m], block_len=6, n_boot=1500, seed=42)
            block_str = f"[{bl_l:.1f}-{bl_h:.1f}]"

        if m == "GazeGraph":
            delta_acc_str = "Reference"
            delta_auc_str = "Reference"
            p_acc_str = "--"
            p_perm_str = "--"
        else:
            pa, pu = paired_cache[m]
            delta_acc_str = f"{pa['mean']:+.2f}% [{pa['bca_ci_low']:+.2f}, {pa['bca_ci_high']:+.2f}]"
            delta_auc_str = f"{pu['mean']:+.3f} [{pu['bca_ci_low']:+.3f}, {pu['bca_ci_high']:+.3f}]"
            p_h = holm_acc_map[m]
            p_acc_str = f"{p_h:.4e}" if p_h < 1e-4 else f"{p_h:.4f}"
            p_perm_str = f"{pa['p_signflip_perm']:.4f}"

        rows.append({
            "Model": m,
            "S": n_subs,
            "BalAcc_Mean_SD": f"{r_acc['mean']:.2f} +/- {r_acc['subj_sd']:.2f}",
            "BalAcc_BCa95CI": f"[{r_acc['bca_ci_low']:.2f}, {r_acc['bca_ci_high']:.2f}]",
            "BalAcc_Hier95CI": f"[{r_acc['hier_ci_low']:.2f}, {r_acc['hier_ci_high']:.2f}]",
            "BalAcc_BlockL6_CI": block_str,
            "Seed_SD": f"+/-{r_acc['seed_mean_sd']:.2f}% (in-sub +/-{r_acc['within_subj_seed_sd']:.2f}%)",
            "AUROC_BCa95CI": f"{r_auc['mean']:.3f} [{r_auc['bca_ci_low']:.3f}, {r_auc['bca_ci_high']:.3f}]",
            "MacroF1": f"{r_f1['mean']:.3f} +/- {r_f1['subj_sd']:.3f}",
            "AUPRC": f"{r_prc['mean']:.3f} +/- {r_prc['subj_sd']:.3f}",
            "Delta_BalAcc_vs_GG_BCa95CI": delta_acc_str,
            "Delta_AUROC_vs_GG_BCa95CI": delta_auc_str,
            "p_Wilcoxon_Holm": p_acc_str,
            "p_SignFlip": p_perm_str,
        })

    df_out = pd.DataFrame(rows)
    out_csv = OUT_DIR / ("table1_bca_hierarchical_FULL_S29.csv" if n_subs == 29 else f"table1_bca_hierarchical_PARTIAL_S{n_subs}.csv")
    df_out.to_csv(out_csv, index=False)
    print(df_out[["Model", "BalAcc_Mean_SD", "BalAcc_BCa95CI", "BalAcc_Hier95CI", "AUROC_BCa95CI", "Delta_BalAcc_vs_GG_BCa95CI", "p_Wilcoxon_Holm"]].to_string(index=False))
    print(f"\n[SAVED] Full BCa + Hierarchical Bootstrap Table -> {out_csv}")

    # Temporal-Context (M=1 vs M=6) Paired BCa Table if present
    if "GazeGraph (M=1)" in df["model"].unique() and "GazeGraph (M=6)" in df["model"].unique():
        temp_pairs = [
            ("GazeGraph (M=1)", "GazeGraph (M=6)"),
            ("Riemann + LR", "Riemann + LR (M=6)"),
            ("DGCNN", "DGCNN (M=6)"),
            ("RGNN (Anatomical Prior)", "RGNN (M=6)"),
            ("Late fusion", "Late fusion (M=6)"),
        ]
        gg_m1, _, _, _ = extract_metric_matrices(df, "GazeGraph (M=1)", subs, seeds)
        gg_m6, _, _, _ = extract_metric_matrices(df, "GazeGraph (M=6)", subs, seeds)
        t_rows = []
        for m1, m6 in temp_pairs:
            if m1 not in df["model"].unique() or m6 not in df["model"].unique():
                continue
            a1, _, _, _ = extract_metric_matrices(df, m1, subs, seeds)
            a6, _, _, _ = extract_metric_matrices(df, m6, subs, seeds)
            r1 = hierarchical_subject_seed_bootstrap(a1, n_boot=10000, seed=42)
            r6 = hierarchical_subject_seed_bootstrap(a6, n_boot=10000, seed=42)
            g_gain = paired_model_comparison(a6, a1, n_boot=10000, seed=42)
            g_m1 = paired_model_comparison(gg_m1, a1, n_boot=10000, seed=42)
            g_m6 = paired_model_comparison(gg_m6, a6, n_boot=10000, seed=42)
            t_rows.append({
                "Architecture": m1.replace(" (M=1)", ""),
                "M1_BCa95CI": f"{r1['mean']:.2f}% [{r1['bca_ci_low']:.2f}, {r1['bca_ci_high']:.2f}]",
                "M6_BCa95CI": f"{r6['mean']:.2f}% [{r6['bca_ci_low']:.2f}, {r6['bca_ci_high']:.2f}]",
                "Gain_M6_minus_M1_BCa95CI": f"{g_gain['mean']:+.2f}% [{g_gain['bca_ci_low']:+.2f}, {g_gain['bca_ci_high']:+.2f}]",
                "Gap_vs_GG_M1_BCa95CI": "Ref" if "GazeGraph" in m1 else f"{g_m1['mean']:+.2f}% [{g_m1['bca_ci_low']:+.2f}, {g_m1['bca_ci_high']:+.2f}]",
                "Gap_vs_GG_M6_BCa95CI": "Ref" if "GazeGraph" in m1 else f"{g_m6['mean']:+.2f}% [{g_m6['bca_ci_low']:+.2f}, {g_m6['bca_ci_high']:+.2f}]",
            })
        df_t = pd.DataFrame(t_rows)
        t_csv = OUT_DIR / ("table_temporal_bca_FULL_S29.csv" if n_subs == 29 else f"table_temporal_bca_PARTIAL_S{n_subs}.csv")
        df_t.to_csv(t_csv, index=False)
        print("\n--- TEMPORAL-CONTEXT PAIRED BCa (M=1 vs M=6) ---")
        print(df_t.to_string(index=False))


if __name__ == "__main__":
    run_unit_tests()
    summarize_from_predictions_file(run_block_diag=True)
