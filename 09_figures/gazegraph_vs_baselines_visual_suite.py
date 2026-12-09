#!/usr/bin/env python3
# Module: 05_bootstrapping_and_statistics/12_gazegraph_vs_baselines_visual_suite.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 05_bootstrapping_and_statistics/12_gazegraph_vs_baselines_visual_suite.py

"""
Module 24: Complete Publication-Grade (600 DPI + Vector PDF) Visualization Suite
Comparing GazeGraph vs. All 13 Baselines on predictions_canonical_S29_LOCKED.csv.
Also compiles all 10 figures + master metrics table into ONE standalone Word file.
"""
import argparse
import re
import warnings
from datetime import datetime
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import bootstrap, friedmanchisquare, rankdata, wilcoxon
from statsmodels.stats.multitest import multipletests
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, matthews_corrcoef, precision_recall_curve,
    roc_auc_score, roc_curve,
)
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
DPI_HD = 600

C_GG = "#003B6F"       # GazeGraph Dark Navy
C_GREY = "#64748B"     # Neutral Slate Grey
C_LIGHT = "#94A3B8"
C_ORANGE = "#D55E00"   # Okabe-Ito Vermilion
C_TEAL = "#009E73"     # Okabe-Ito Bluish Green
C_PURPLE = "#CC79A7"   # Okabe-Ito Reddish Purple
C_SKY = "#56B4E9"      # Okabe-Ito Sky Blue
C_GOLD = "#E69F00"     # Okabe-Ito Orange

PALETTE_TOP = [C_GG, C_ORANGE, C_TEAL, C_PURPLE, C_SKY, C_GOLD]

NAVY_RGB = RGBColor(0x00, 0x3B, 0x6F)
SLATE_RGB = RGBColor(0x33, 0x41, 0x55)
MUTED_RGB = RGBColor(0x47, 0x55, 0x69)
DARK_RGB = RGBColor(0x0F, 0x17, 0x2A)


def bca_ci(vals, n_resamples=5000, seed=42):
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan, np.nan, np.nan
    m = float(np.mean(arr))
    if len(arr) < 3 or np.std(arr) < 1e-12:
        return m, m, m
    rng = np.random.default_rng(seed)
    try:
        res = bootstrap((arr,), np.mean, confidence_level=0.95, n_resamples=n_resamples,
                        method="BCa", random_state=rng)
        lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
        if np.isnan(lo) or np.isnan(hi):
            raise ValueError("NaN")
        return m, lo, hi
    except Exception:
        res = bootstrap((arr,), np.mean, confidence_level=0.95, n_resamples=n_resamples,
                        method="percentile", random_state=rng)
        return m, float(res.confidence_interval.low), float(res.confidence_interval.high)


def fmt_p(p):
    if pd.isna(p):
        return "--"
    return "< 0.001" if float(p) < 0.001 else f"{float(p):.3f}"


def save_both(fig, out_base: Path) -> Path:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_base.with_suffix(".pdf")), bbox_inches="tight", pad_inches=0.05, facecolor="white")
    png_p = out_base.with_suffix(".png")
    fig.savefig(str(png_p), dpi=DPI_HD, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"  [PASS] {out_base.name}.pdf & .png (600 DPI)")
    return png_p


def compute_all_tables(df: pd.DataFrame):
    df = df[~df["model"].astype(str).str.contains(r"m\s*=\s*6|\bm6\b", case=False, regex=True)].copy()
    df["_pred"] = (df["prob"].astype(float) >= df["threshold"].astype(float)).astype(int)

    recs = []
    for (m, s, sd), g in df.groupby(["model", "subject", "seed"]):
        yt, yp, pr = g["y_true"].values.astype(int), g["_pred"].values.astype(int), g["prob"].values.astype(float)
        if len(np.unique(yt)) < 2:
            continue
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        sens = tp / max(1, tp + fn) * 100.0
        spec = tn / max(1, tn + fp) * 100.0
        recs.append({
            "model": str(m), "subject": str(s), "seed": int(sd),
            "bal_acc": 0.5 * (sens + spec),
            "auroc": roc_auc_score(yt, pr),
            "auprc": average_precision_score(yt, pr),
            "macro_f1": f1_score(yt, yp, average="macro", zero_division=0) * 100.0,
            "sens": sens, "spec": spec,
            "brier": brier_score_loss(yt, np.clip(pr, 0.0, 1.0)),
            "mcc": matthews_corrcoef(yt, yp),
        })
    rdf = pd.DataFrame(recs)

    # Per-subject (averaged across 5 seeds)
    per_sub = rdf.groupby(["model", "subject"], as_index=False)[
        ["bal_acc", "auroc", "auprc", "macro_f1", "sens", "spec", "brier", "mcc"]
    ].mean()

    # Per-seed (averaged across 29 subjects)
    per_seed = rdf.groupby(["model", "seed"], as_index=False)[["bal_acc", "auroc"]].mean()

    # Pivot table: subjects x models for BalAcc
    piv_ba = per_sub.pivot(index="subject", columns="model", values="bal_acc")
    models = sorted(piv_ba.columns.tolist(), key=lambda m: piv_ba[m].mean(), reverse=True)
    if "GazeGraph" in models:
        models = ["GazeGraph"] + [m for m in models if m != "GazeGraph"]

    # Summary stats + paired Wilcoxon vs GazeGraph
    sum_rows = []
    raw_p = []
    for m in models:
        sub_m = per_sub[per_sub["model"] == m]
        sd_m = per_seed[per_seed["model"] == m]
        ba = bca_ci(sub_m["bal_acc"].values)
        au = bca_ci(sub_m["auroc"].values)
        ap = bca_ci(sub_m["auprc"].values)
        f1 = bca_ci(sub_m["macro_f1"].values)
        se = bca_ci(sub_m["sens"].values)
        sp = bca_ci(sub_m["spec"].values)
        br = bca_ci(sub_m["brier"].values)

        if m == "GazeGraph" or "GazeGraph" not in piv_ba.columns:
            dm, dlo, dhi, pw, wins = 0.0, 0.0, 0.0, np.nan, 0
        else:
            pair = piv_ba[["GazeGraph", m]].dropna()
            diff = (pair["GazeGraph"] - pair[m]).values
            dm, dlo, dhi = bca_ci(diff)
            pw = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
            wins = int(np.sum(diff > 0))
            raw_p.append((m, pw))

        sum_rows.append({
            "model": m, "bal_acc": ba[0], "ba_lo": ba[1], "ba_hi": ba[2],
            "auroc": au[0], "au_lo": au[1], "au_hi": au[2],
            "auprc": ap[0], "ap_lo": ap[1], "ap_hi": ap[2],
            "macro_f1": f1[0], "f1_lo": f1[1], "f1_hi": f1[2],
            "sens": se[0], "se_lo": se[1], "se_hi": se[2],
            "spec": sp[0], "sp_lo": sp[1], "sp_hi": sp[2],
            "brier": br[0], "br_lo": br[1], "br_hi": br[2],
            "seed_sd_ba": float(sd_m["bal_acc"].std()),
            "delta_ba": dm, "d_lo": dlo, "d_hi": dhi, "p_raw": pw, "wins_of_29": wins,
        })

    sdf = pd.DataFrame(sum_rows)
    if raw_p:
        holm = multipletests([x[1] for x in raw_p], method="holm")[1]
        hmap = {m: p for (m, _), p in zip(raw_p, holm)}
        sdf["p_holm"] = sdf["model"].map(lambda m: hmap.get(m, np.nan))
    else:
        sdf["p_holm"] = np.nan

    return df, per_sub, per_seed, piv_ba, sdf


# ---
# 10 PUBLICATION-GRADE VISUALIZATIONS (600 DPI + VECTOR PDF)
# ---
def plot_01_multimetric_forest(sdf: pd.DataFrame, out_dir: Path) -> Path:
    df = sdf.sort_values("bal_acc", ascending=True).reset_index(drop=True)
    y = np.arange(len(df))
    fig, axes = plt.subplots(1, 3, figsize=(6.5, max(3.6, 0.28 * len(df) + 0.8)), sharey=True, dpi=DPI_HD)
    specs = [
        ("bal_acc", "ba_lo", "ba_hi", "Balanced Accuracy (%)", 50.0, "(a) Balanced Accuracy"),
        ("auroc", "au_lo", "au_hi", "AUROC", 0.50, "(b) AUROC"),
        ("macro_f1", "f1_lo", "f1_hi", "Macro-F1 (%)", 50.0, "(c) Macro-F1"),
    ]
    for ax, (mcol, lcol, hcol, xlab, chance, ttl) in zip(axes, specs):
        ax.axvline(chance, color=C_LIGHT, ls="--", lw=0.9)
        for i, (_, r) in enumerate(df.iterrows()):
            is_gg = (r["model"] == "GazeGraph")
            c = C_GG if is_gg else C_GREY
            ax.errorbar(r[mcol], y[i], xerr=[[max(0, r[mcol]-r[lcol])], [max(0, r[hcol]-r[mcol])]],
                        fmt="o", color=c, markersize=5.0 if is_gg else 3.8,
                        capsize=2.2, elinewidth=1.4 if is_gg else 1.0)
        ax.set_xlabel(xlab, fontsize=7.6)
        ax.set_title(ttl, fontsize=8.2, fontweight="bold", color="#0F172A")
        ax.tick_params(axis="x", labelsize=7.0); ax.grid(axis="x", ls=":", alpha=0.45)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df["model"].tolist(), fontsize=7.4)
    for lbl in axes[0].get_yticklabels():
        if lbl.get_text() == "GazeGraph":
            lbl.set_fontweight("bold"); lbl.set_color(C_GG)
    fig.tight_layout(w_pad=0.6)
    return save_both(fig, out_dir / "01_multimetric_forest_3panel")


def plot_02_paired_delta_forest(sdf: pd.DataFrame, out_dir: Path) -> Path:
    df = sdf[sdf["model"] != "GazeGraph"].sort_values("delta_ba", ascending=True).reset_index(drop=True)
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(6.3, max(3.5, 0.30 * len(df) + 0.8)), dpi=DPI_HD)
    ax.axvline(0.0, color="#334155", ls="--", lw=1.0)
    for i, (_, r) in enumerate(df.iterrows()):
        sig = (not pd.isna(r["p_holm"])) and (r["p_holm"] < 0.05)
        col = C_GG if sig else C_ORANGE
        ax.errorbar(r["delta_ba"], y[i], xerr=[[max(0, r["delta_ba"]-r["d_lo"])], [max(0, r["d_hi"]-r["delta_ba"])]],
                    fmt="o", color=col, markersize=4.8 if sig else 4.2, capsize=2.4, elinewidth=1.35)
        txt = f"{r['delta_ba']:+.2f} pp | p={fmt_p(r['p_holm'])} | {int(r['wins_of_29'])}/29"
        ax.text(r["d_hi"] + 0.6, y[i], txt, va="center", ha="left", fontsize=6.8, color="#0F172A")
    ax.set_yticks(y); ax.set_yticklabels(df["model"].tolist(), fontsize=7.6)
    ax.set_xlabel("Delta Balanced Accuracy: GazeGraph - Baseline (pp, 95% BCa CI)", fontsize=8.0)
    ax.set_title("Paired Subject-Level Gain of GazeGraph vs. All Baselines (Holm-Corrected Wilcoxon)", fontsize=8.6, fontweight="bold", color=C_GG)
    ax.set_xlim(min(-6.0, df["d_lo"].min() - 1.5), df["d_hi"].max() + 13.5)
    ax.grid(axis="x", ls=":", alpha=0.45); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return save_both(fig, out_dir / "02_paired_delta_forest_vs_gazegraph")


def plot_03_raincloud_distributions(per_sub: pd.DataFrame, sdf: pd.DataFrame, out_dir: Path) -> Path:
    order = sdf.sort_values("bal_acc", ascending=True)["model"].tolist()
    fig, ax = plt.subplots(figsize=(6.4, max(4.2, 0.34 * len(order) + 0.9)), dpi=DPI_HD)
    rng = np.random.default_rng(7)
    ax.axvline(50.0, color=C_LIGHT, ls="--", lw=0.9)
    for i, m in enumerate(order):
        vals = per_sub.loc[per_sub["model"] == m, "bal_acc"].values
        is_gg = (m == "GazeGraph")
        col = C_GG if is_gg else "#64748B"
        vp = ax.violinplot([vals], positions=[i], vert=False, widths=0.65, showmeans=False, showmedians=False, showextrema=False)
        for b in vp["bodies"]:
            b.set_facecolor(col); b.set_alpha(0.28 if is_gg else 0.18); b.set_edgecolor("none")
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax.plot([q25, q75], [i, i], color=col, lw=3.2 if is_gg else 2.4, zorder=3)
        ax.scatter([med], [i], color="white", edgecolors=col, s=26, lw=1.2, zorder=4)
        jitter = rng.uniform(-0.14, 0.14, len(vals))
        ax.scatter(vals, i + jitter, s=10, color=col, alpha=0.55, edgecolors="none", zorder=2)
    ax.set_yticks(np.arange(len(order))); ax.set_yticklabels(order, fontsize=7.5)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() == "GazeGraph":
            lbl.set_fontweight("bold"); lbl.set_color(C_GG)
    ax.set_xlabel("Per-Subject Balanced Accuracy (%, mean of 5 seeds, S = 29)", fontsize=8.0)
    ax.set_title("Per-Subject Performance Distributions Across All Models (Raincloud Plot)", fontsize=8.6, fontweight="bold", color="#0F172A")
    ax.grid(axis="x", ls=":", alpha=0.45); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return save_both(fig, out_dir / "03_raincloud_per_subject_distributions")


def plot_04_critical_difference(piv_ba: pd.DataFrame, out_dir: Path) -> Path:
    clean = piv_ba.dropna()
    k = clean.shape[1]
    N = clean.shape[0]
    ranks = np.array([rankdata(-row) for row in clean.values])  # 1 = best
    avg_ranks = pd.Series(ranks.mean(axis=0), index=clean.columns).sort_values()
    stat, p_fr = friedmanchisquare(*[clean[c].values for c in clean.columns])
    # Nemenyi critical difference at alpha=0.05 (approx q_alpha for k=13 is ~3.313)
    q_table = {6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354}
    q_a = q_table.get(k, 3.313)
    cd = q_a * np.sqrt(k * (k + 1) / (6.0 * N))

    fig, ax = plt.subplots(figsize=(6.3, max(3.4, 0.28 * k + 0.9)), dpi=DPI_HD)
    y = np.arange(k)[::-1]
    for idx, (m, rk) in enumerate(avg_ranks.items()):
        is_gg = (m == "GazeGraph")
        col = C_GG if is_gg else C_GREY
        ax.barh(y[idx], rk, height=0.62, color=col, alpha=0.88 if is_gg else 0.55)
        ax.text(rk + 0.15, y[idx], f"{rk:.2f}", va="center", ha="left", fontsize=7.2,
                fontweight="bold" if is_gg else "normal", color=col)
    # Draw CD reference bar from top model
    best_rk = avg_ranks.iloc[0]
    ax.axvline(best_rk + cd, color=C_ORANGE, ls="--", lw=1.1, label=f"Nemenyi CD = {cd:.2f} from Rank 1 (p_Friedman {fmt_p(p_fr)})")
    ax.set_yticks(y); ax.set_yticklabels(avg_ranks.index.tolist(), fontsize=7.5)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() == "GazeGraph":
            lbl.set_fontweight("bold"); lbl.set_color(C_GG)
    ax.set_xlabel("Average Rank Across S = 29 Subjects (Lower = Better)", fontsize=8.0)
    ax.set_title("Friedman-Nemenyi Average Rank & Critical Difference Comparison", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax.set_xlim(0, k + 1.5); ax.legend(frameon=False, fontsize=7.2, loc="lower right")
    ax.grid(axis="x", ls=":", alpha=0.45); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return save_both(fig, out_dir / "04_friedman_nemenyi_rank_cd")


def plot_05_subject_heatmap(piv_ba: pd.DataFrame, sdf: pd.DataFrame, out_dir: Path) -> Path:
    col_order = sdf.sort_values("bal_acc", ascending=False)["model"].tolist()
    row_order = piv_ba["GazeGraph"].sort_values(ascending=False).index.tolist() if "GazeGraph" in piv_ba.columns else piv_ba.mean(axis=1).sort_values(ascending=False).index.tolist()
    mat = piv_ba.loc[row_order, col_order].values

    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=DPI_HD)
    cmap = LinearSegmentedColormap.from_list("midl_heat", ["#FEF2F2", "#FEE2E2", "#F8FAFC", "#93C5FD", "#1D4ED8", "#003B6F"])
    im = ax.imshow(mat, cmap=cmap, vmin=40.0, vmax=100.0, aspect="auto")
    ax.set_xticks(np.arange(len(col_order)))
    ax.set_xticklabels(col_order, rotation=45, ha="right", fontsize=7.0)
    ax.set_yticks(np.arange(len(row_order)))
    ax.set_yticklabels(row_order, fontsize=6.6)
    for lbl in ax.get_xticklabels():
        if lbl.get_text() == "GazeGraph":
            lbl.set_fontweight("bold"); lbl.set_color(C_GG)
    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label("Balanced Accuracy (%)", fontsize=7.6); cbar.ax.tick_params(labelsize=7.0)
    ax.set_title("Per-Subject Balanced Accuracy Heatmap (S = 29 Subjects x All Models)", fontsize=8.6, fontweight="bold", color="#0F172A", pad=8)
    fig.tight_layout()
    return save_both(fig, out_dir / "05_per_subject_performance_heatmap")


def plot_06_roc_and_pr(df: pd.DataFrame, sdf: pd.DataFrame, out_dir: Path) -> Path:
    top_models = sdf.sort_values("bal_acc", ascending=False)["model"].head(6).tolist()
    if "GazeGraph" in sdf["model"].values and "GazeGraph" not in top_models:
        top_models = ["GazeGraph"] + top_models[:5]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 3.1), dpi=DPI_HD)
    ax1.plot([0, 1], [0, 1], ls="--", color=C_LIGHT, lw=0.9)
    for idx, m in enumerate(top_models):
        g = df[df["model"] == m]
        yt, pr = g["y_true"].values.astype(int), g["prob"].values.astype(float)
        fpr, tpr, _ = roc_curve(yt, pr)
        prec, rec, _ = precision_recall_curve(yt, pr)
        au = roc_auc_score(yt, pr)
        ap = average_precision_score(yt, pr)
        is_gg = (m == "GazeGraph")
        col = PALETTE_TOP[idx % len(PALETTE_TOP)]
        lw = 2.0 if is_gg else 1.25
        ax1.plot(fpr, tpr, color=col, lw=lw, label=f"{m} ({au:.3f})", zorder=5 if is_gg else 2)
        ax2.plot(rec, prec, color=col, lw=lw, label=f"{m} ({ap:.3f})", zorder=5 if is_gg else 2)

    ax1.set_xlabel("False Positive Rate", fontsize=7.6); ax1.set_ylabel("True Positive Rate", fontsize=7.6)
    ax1.set_title("(a) Pooled ROC Curves (AUROC)", fontsize=8.2, fontweight="bold")
    ax1.legend(frameon=False, fontsize=6.4, loc="lower right")
    ax2.set_xlabel("Recall (Smartphone)", fontsize=7.6); ax2.set_ylabel("Precision (Smartphone)", fontsize=7.6)
    ax2.set_title("(b) Precision-Recall Curves (AUPRC)", fontsize=8.2, fontweight="bold")
    ax2.legend(frameon=False, fontsize=6.4, loc="lower left")
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=7.0); ax.grid(ls=":", alpha=0.4)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(w_pad=0.9)
    return save_both(fig, out_dir / "06_roc_and_pr_curves_2panel")


def plot_07_calibration_and_brier(df: pd.DataFrame, sdf: pd.DataFrame, out_dir: Path) -> Path:
    top_models = sdf.sort_values("bal_acc", ascending=False)["model"].head(5).tolist()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 3.2), gridspec_kw={"width_ratios": [1.1, 1.0]}, dpi=DPI_HD)
    ax1.plot([0, 1], [0, 1], ls="--", color=C_LIGHT, lw=0.9, label="Perfect calibration")
    for idx, m in enumerate(top_models):
        g = df[df["model"] == m]
        yt, pr = g["y_true"].values.astype(int), np.clip(g["prob"].values.astype(float), 0.0, 1.0)
        prob_true, prob_pred = calibration_curve(yt, pr, n_bins=10, strategy="quantile")
        is_gg = (m == "GazeGraph")
        ax1.plot(prob_pred, prob_true, marker="o", markersize=3.5, lw=1.9 if is_gg else 1.2,
                 color=PALETTE_TOP[idx % len(PALETTE_TOP)], label=m, zorder=5 if is_gg else 2)
    ax1.set_xlabel("Mean Predicted P(Phone)", fontsize=7.6); ax1.set_ylabel("Observed Fraction of Phone", fontsize=7.6)
    ax1.set_title("(a) Probability Calibration (Top 5)", fontsize=8.2, fontweight="bold")
    ax1.legend(frameon=False, fontsize=6.4, loc="upper left")
    ax1.grid(ls=":", alpha=0.4); ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    bdf = sdf.sort_values("brier", ascending=False).reset_index(drop=True)
    y = np.arange(len(bdf))
    for i, (_, r) in enumerate(bdf.iterrows()):
        is_gg = (r["model"] == "GazeGraph")
        col = C_GG if is_gg else C_GREY
        ax2.errorbar(r["brier"], y[i], xerr=[[max(0, r["brier"]-r["br_lo"])], [max(0, r["br_hi"]-r["brier"])]],
                     fmt="o", color=col, markersize=4.5 if is_gg else 3.5, capsize=2.0)
    ax2.set_yticks(y); ax2.set_yticklabels(bdf["model"].tolist(), fontsize=6.8)
    ax2.set_xlabel("Brier Score (Lower = Better)", fontsize=7.6)
    ax2.set_title("(b) Brier Score (95% BCa CI)", fontsize=8.2, fontweight="bold")
    ax2.grid(axis="x", ls=":", alpha=0.4); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    fig.tight_layout(w_pad=0.9)
    return save_both(fig, out_dir / "07_calibration_and_brier_score")


def plot_08_sens_spec_iso(sdf: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.4, 4.4), dpi=DPI_HD)
    # Iso-Balanced Accuracy diagonal lines
    x_line = np.linspace(45, 95, 100)
    for ba_lvl in [60, 65, 70, 75, 80, 85]:
        y_line = 2 * ba_lvl - x_line
        m = (y_line >= 45) & (y_line <= 95)
        ax.plot(x_line[m], y_line[m], ls=":", color="#CBD5E1", lw=0.9, zorder=1)
        if np.any(m):
            ax.text(x_line[m][-1] - 0.5, y_line[m][-1] + 0.4, f"{ba_lvl}%", fontsize=6.4, color="#94A3B8", ha="right")

    for _, r in sdf.iterrows():
        is_gg = (r["model"] == "GazeGraph")
        col = C_GG if is_gg else C_GREY
        ax.errorbar(r["spec"], r["sens"],
                    xerr=[[max(0, r["spec"]-r["sp_lo"])], [max(0, r["sp_hi"]-r["spec"])]],
                    yerr=[[max(0, r["sens"]-r["se_lo"])], [max(0, r["se_hi"]-r["sens"])]],
                    fmt="o", color=col, markersize=6.5 if is_gg else 4.5,
                    elinewidth=1.2 if is_gg else 0.7, alpha=0.95 if is_gg else 0.7, zorder=5 if is_gg else 3)
        ax.annotate(r["model"], (r["spec"], r["sens"]), xytext=(4, 3), textcoords="offset points",
                    fontsize=6.6 if not is_gg else 7.6, fontweight="bold" if is_gg else "normal",
                    color=C_GG if is_gg else "#334155")

    ax.set_xlim(52, 92); ax.set_ylim(48, 92)
    ax.set_xlabel("Specificity -- Video Recall (%, 95% BCa CI)", fontsize=8.0)
    ax.set_ylabel("Sensitivity -- Smartphone Recall (%, 95% BCa CI)", fontsize=8.0)
    ax.set_title("Sensitivity vs. Specificity Trade-Off (with Iso-BalAcc Contours)", fontsize=8.6, fontweight="bold", color="#0F172A")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return save_both(fig, out_dir / "08_sensitivity_vs_specificity_iso")


def plot_09_head_to_head_grid(piv_ba: pd.DataFrame, sdf: pd.DataFrame, out_dir: Path) -> Path:
    top4 = [m for m in sdf.sort_values("bal_acc", ascending=False)["model"].tolist() if m != "GazeGraph"][:4]
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 5.5), dpi=DPI_HD)
    for ax, base in zip(axes.ravel(), top4):
        pair = piv_ba[["GazeGraph", base]].dropna()
        xv, yv = pair[base].values, pair["GazeGraph"].values
        wins = int(np.sum(yv > xv))
        lo, hi = max(35.0, float(min(xv.min(), yv.min())) - 4.0), min(102.0, float(max(xv.max(), yv.max())) + 4.0)
        ax.plot([lo, hi], [lo, hi], ls="--", color=C_LIGHT, lw=0.9)
        ax.scatter(xv, yv, s=26, color=C_GG, edgecolors="white", lw=0.5, alpha=0.9, zorder=3)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel(f"{base} (%)", fontsize=7.4); ax.set_ylabel("GazeGraph (%)", fontsize=7.4)
        ax.set_title(f"GazeGraph vs. {base}", fontsize=7.8, fontweight="bold", color="#0F172A")
        ax.text(0.05, 0.93, f"GazeGraph higher\nin {wins}/{len(pair)} subs", transform=ax.transAxes,
                va="top", fontsize=6.8, fontweight="bold", color=C_GG,
                bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec=C_GG, lw=0.6))
        ax.tick_params(labelsize=6.8); ax.grid(ls=":", alpha=0.4)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(h_pad=0.9, w_pad=0.8)
    return save_both(fig, out_dir / "09_head_to_head_top4_scatter_grid")


def plot_10_seed_stability(per_seed: pd.DataFrame, sdf: pd.DataFrame, out_dir: Path) -> Path:
    order = sdf.sort_values("bal_acc", ascending=True)["model"].tolist()
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(6.2, max(3.5, 0.29 * len(order) + 0.8)), dpi=DPI_HD)
    for i, m in enumerate(order):
        vals = per_seed.loc[per_seed["model"] == m, "bal_acc"].values
        is_gg = (m == "GazeGraph")
        col = C_GG if is_gg else C_GREY
        mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        ax.errorbar(mu, y[i], xerr=sd, fmt="o", color=col, markersize=5.0 if is_gg else 3.8,
                    capsize=2.5, elinewidth=1.4 if is_gg else 1.0, zorder=4)
        ax.scatter(vals, np.full(len(vals), y[i]), s=14, color=C_ORANGE if is_gg else C_LIGHT, alpha=0.75, zorder=3)
        ax.text(mu + sd + 0.4, y[i], f"SD={sd:.2f}%", va="center", fontsize=6.6, color="#334155")
    ax.set_yticks(y); ax.set_yticklabels(order, fontsize=7.4)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() == "GazeGraph":
            lbl.set_fontweight("bold"); lbl.set_color(C_GG)
    ax.set_xlabel("Balanced Accuracy Across 5 Random Seeds (%, mean +/- seed SD)", fontsize=8.0)
    ax.set_title("Cross-Seed Stability & Reproducibility Across All Models (5 Seeds)", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax.grid(axis="x", ls=":", alpha=0.45); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return save_both(fig, out_dir / "10_cross_seed_stability")


def build_word_compendium(sdf: pd.DataFrame, figs: list, out_docx: Path):
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.60); sec.bottom_margin = Inches(0.60)
        sec.left_margin = Inches(0.65); sec.right_margin = Inches(0.65)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rt = p.add_run("GazeGraph vs. All 13 Baselines -- Complete Ultra-HD (600 DPI) Visualization Compendium")
    rt.bold = True; rt.font.name = "Calibri"; rt.font.size = Pt(14.5); rt.font.color.rgb = NAVY_RGB

    ps = doc.add_paragraph(); ps.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rs = ps.add_run(f"Canonical S = 29 Subjects | 29-Fold LOSO x 5 Seeds | Unified Inner-Fold Thresholds | {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    rs.font.name = "Calibri"; rs.font.size = Pt(8.8); rs.font.color.rgb = MUTED_RGB

    # Master Comparison Table
    headers = ["Model", "BalAcc (%)\n[95% CI]", "AUROC\n[95% CI]", "AUPRC\n[95% CI]", "Macro-F1\n(%)", "Brier", "Delta vs GG\n(pp)", "Holm p", "Wins\n(/29)"]
    tbl = doc.add_table(rows=1 + len(sdf), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl._tbl.tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}><w:top w:val="single" w:sz="10" w:color="003B6F"/>'
        f'<w:bottom w:val="single" w:sz="10" w:color="003B6F"/>'
        f'<w:insideH w:val="single" w:sz="4" w:color="CBD5E1"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/></w:tblBorders>'
    ))
    for j, h in enumerate(headers):
        c = tbl.rows[0].cells[j]
        c._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="003B6F"/>'))
        p0 = c.paragraphs[0]; p0.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        r0 = p0.add_run(h); r0.bold = True; r0.font.name = "Calibri"; r0.font.size = Pt(7.2); r0.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, (_, r) in enumerate(sdf.iterrows()):
        is_gg = (r["model"] == "GazeGraph")
        fill = "DBEAFE" if is_gg else ("F8FAFC" if i % 2 == 1 else "FFFFFF")
        vals = [
            r["model"], f"{r['bal_acc']:.2f}\n[{r['ba_lo']:.2f}, {r['ba_hi']:.2f}]",
            f"{r['auroc']:.3f}\n[{r['au_lo']:.3f}, {r['au_hi']:.3f}]", f"{r['auprc']:.3f}",
            f"{r['macro_f1']:.2f}", f"{r['brier']:.3f}",
            "--" if is_gg else f"{r['delta_ba']:+.2f}", fmt_p(r["p_holm"]), "--" if is_gg else f"{int(r['wins_of_29'])}/29",
        ]
        for j, v in enumerate(vals):
            c = tbl.rows[i + 1].cells[j]
            c._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill}"/>'))
            p0 = c.paragraphs[0]; p0.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r0 = p0.add_run(v); r0.font.name = "Calibri"; r0.font.size = Pt(7.1); r0.font.color.rgb = DARK_RGB
            if is_gg:
                r0.bold = True

    for idx, (title, img_p, cap, w_in) in enumerate(figs, 1):
        doc.add_page_break()
        ph = doc.add_paragraph()
        rh = ph.add_run(f"{idx}. {title}")
        rh.bold = True; rh.font.name = "Calibri"; rh.font.size = Pt(12); rh.font.color.rgb = NAVY_RGB
        pi = doc.add_paragraph(); pi.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pi.add_run().add_picture(str(img_p), width=Inches(w_in))
        pc = doc.add_paragraph()
        rc = pc.add_run(cap); rc.italic = True; rc.font.name = "Calibri"; rc.font.size = Pt(8.8); rc.font.color.rgb = MUTED_RGB

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    print(f"\n[VERIFY PASS] Complete 600-DPI Visualization Compendium Word File -> {out_docx} ({out_docx.stat().st_size/1e6:.2f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    r = Path(args.root)

    pred_p = r / "runs" / "benchmark_results" / "phase_rigor" / "predictions_canonical_S29_LOCKED.csv"
    if not pred_p.exists():
        pred_p = next(iter(sorted(r.rglob("predictions_canonical_S29_LOCKED.csv"))), None)
    if not pred_p or not pred_p.exists():
        raise SystemExit("[FAIL] predictions_canonical_S29_LOCKED.csv nahi mili!")

    print(f"[LOAD] Reading {pred_p} ...")
    df, per_sub, per_seed, piv_ba, sdf = compute_all_tables(pd.read_csv(pred_p))

    out_dir = r / "paper_final" / "figures" / "comparison_suite_600dpi"
    out_dir.mkdir(parents=True, exist_ok=True)
    sdf.to_csv(r / "paper_final" / "tables" / "table_all_metrics_comparison.csv", index=False)

    print("[RENDER] Generating all 10 Ultra-HD (600 DPI + Vector PDF) comparison visualizations ...")
    figs = [
        ("Multi-Metric Forest Plot (BalAcc, AUROC, Macro-F1)", plot_01_multimetric_forest(sdf, out_dir),
         "Figure 1. Balanced accuracy, AUROC, and Macro-F1 with 95% BCa bootstrap CIs over S = 29 subjects (mean of 5 seeds, inner-fold thresholds).", 6.6),
        ("Paired Subject-Level Gain vs. GazeGraph", plot_02_paired_delta_forest(sdf, out_dir),
         "Figure 2. Paired Delta Balanced Accuracy (GazeGraph minus baseline) with 95% BCa CIs, Holm-corrected Wilcoxon p-values, and per-subject win counts.", 6.5),
        ("Per-Subject Performance Distributions (Raincloud Plot)", plot_03_raincloud_distributions(per_sub, sdf, out_dir),
         "Figure 3. Full per-subject (S = 29) Balanced Accuracy distributions showing density, IQR, median, and individual subject points.", 6.5),
        ("Friedman-Nemenyi Average Rank & Critical Difference", plot_04_critical_difference(piv_ba, out_dir),
         "Figure 4. Mean model ranks across S = 29 subjects (1 = best) with Nemenyi Critical Difference threshold at alpha = 0.05.", 6.4),
        ("Per-Subject Performance Heatmap (29 Subjects x 13 Models)", plot_05_subject_heatmap(piv_ba, sdf, out_dir),
         "Figure 5. Per-subject Balanced Accuracy heatmap ordered by GazeGraph performance, highlighting subject-level heterogeneity.", 6.4),
        ("Pooled ROC & Precision-Recall Curves", plot_06_roc_and_pr(df, sdf, out_dir),
         "Figure 6. Side-by-side ROC (AUROC) and Precision-Recall (AUPRC) curves comparing GazeGraph against top baselines.", 6.6),
        ("Probability Calibration & Brier Score", plot_07_calibration_and_brier(df, sdf, out_dir),
         "Figure 7. Reliability diagram for top 5 models alongside Brier scores (95% BCa CIs) across all models.", 6.6),
        ("Sensitivity vs. Specificity Trade-Off (Iso-BalAcc Contours)", plot_08_sens_spec_iso(sdf, out_dir),
         "Figure 8. Smartphone recall (Sensitivity) vs. video recall (Specificity) with 95% BCa CI crosshairs and diagonal iso-Balanced-Accuracy contours.", 5.6),
        ("Head-to-Head Subject Scatter Grid (Top 4 Baselines)", plot_09_head_to_head_grid(piv_ba, sdf, out_dir),
         "Figure 9. Subject-by-subject Balanced Accuracy scatter plots comparing GazeGraph directly against the four strongest baselines.", 6.2),
        ("Cross-Seed Stability & Reproducibility (5 Seeds)", plot_10_seed_stability(per_seed, sdf, out_dir),
         "Figure 10. Mean +/- SD Balanced Accuracy across 5 fixed random seeds with individual seed points overlaid.", 6.4),
    ]

    build_word_compendium(
        sdf, figs,
        r / "MIDL2027_FINAL_WORD_REPORT" / "GazeGraph_vs_All_Baselines_Complete_Visualizations_600DPI.docx",
    )


if __name__ == "__main__":
    main()
