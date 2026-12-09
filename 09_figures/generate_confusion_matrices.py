#!/usr/bin/env python3
# Module: 05_bootstrapping_and_statistics/10_generate_confusion_matrices.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 05_bootstrapping_and_statistics/10_generate_confusion_matrices.py

"""
Module 21: Publication-Grade MIDL 2027 Confusion Matrices Generator.
Uses predictions_canonical_S29_LOCKED.csv with the unified inner-fold threshold column
so every rate matches Table 1 & numbers.json 100%.
"""
import argparse
import math
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import bootstrap
from sklearn.metrics import confusion_matrix

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
C_NAVY = "#003B6F"
C_SLATE = "#0F172A"

# Colour-blind safe sequential navy colormap matching GazeGraph figures
CMAP_NAVY = LinearSegmentedColormap.from_list(
    "midl_navy", ["#F8FAFC", "#DBEAFE", "#93C5FD", "#3B82F6", "#1D4ED8", "#003B6F"]
)


def bca_ci(vals, n_resamples=10000, seed=42):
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
            raise ValueError("NaN BCa")
        return m, lo, hi
    except Exception:
        res = bootstrap((arr,), np.mean, confidence_level=0.95, n_resamples=n_resamples,
                        method="percentile", random_state=rng)
        return m, float(res.confidence_interval.low), float(res.confidence_interval.high)


def detect_cols(df: pd.DataFrame):
    low = {c.lower(): c for c in df.columns}
    def pick(exact, subs):
        for k in exact:
            if k in low:
                return low[k]
        for c in df.columns:
            if any(s in c.lower() for s in subs):
                return c
        return None
    return {
        "model": pick(["model", "model_name"], ["model"]),
        "subject": pick(["subject", "subject_id", "sub"], ["subj", "part"]),
        "seed": pick(["seed", "run"], ["seed"]),
        "y_true": pick(["y_true", "label", "target", "y"], ["y_true", "label"]),
        "prob": pick(["prob", "y_prob", "p_phone", "pred_prob", "score"], ["prob", "score"]),
        "threshold": pick(["threshold", "inner_threshold", "thr", "tau"], ["thresh", "thr"]),
        "y_pred": pick(["y_pred", "y_pred_inner", "pred"], ["y_pred"]),
    }


def compute_model_cm_stats(df: pd.DataFrame, cm: dict):
    mcol, scol, sdcol = cm["model"], cm["subject"], cm["seed"]
    ycol, pcol, tcol, predcol = cm["y_true"], cm["prob"], cm["threshold"], cm["y_pred"]

    if predcol is not None and df[predcol].notna().all():
        df = df.copy()
        df["_pred"] = df[predcol].astype(int)
    elif tcol is not None and df[tcol].notna().all():
        df = df.copy()
        df["_pred"] = (df[pcol].astype(float) >= df[tcol].astype(float)).astype(int)
    else:
        raise SystemExit("[FAIL] Inner-fold threshold/y_pred column predictions CSV mein nahi mila!")

    stats = {}
    for model, g_m in df.groupby(mcol, sort=True):
        sub_recs = []
        for (s, sd), g in g_m.groupby([scol, sdcol]):
            yt = g[ycol].values.astype(int)
            yp = g["_pred"].values.astype(int)
            if len(np.unique(yt)) < 2:
                continue
            tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
            spec = tn / max(1, tn + fp) * 100.0
            fpr = fp / max(1, tn + fp) * 100.0
            fnr = fn / max(1, tp + fn) * 100.0
            sens = tp / max(1, tp + fn) * 100.0
            prec = tp / max(1, tp + fp) * 100.0
            sub_recs.append({
                "subject": s, "seed": sd, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                "spec": spec, "fpr": fpr, "fnr": fnr, "sens": sens, "prec": prec,
                "bal_acc": 0.5 * (sens + spec),
            })
        if not sub_recs:
            continue
        rdf = pd.DataFrame(sub_recs)
        per_sub = rdf.groupby("subject")[["spec", "fpr", "fnr", "sens", "prec", "bal_acc"]].mean()
        per_seed_cnt = rdf.groupby("seed")[["tn", "fp", "fn", "tp"]].sum().mean()

        norm_mean = np.array([
            [per_sub["spec"].mean(), per_sub["fpr"].mean()],
            [per_sub["fnr"].mean(), per_sub["sens"].mean()],
        ])
        norm_sd = np.array([
            [per_sub["spec"].std(), per_sub["fpr"].std()],
            [per_sub["fnr"].std(), per_sub["sens"].std()],
        ])
        counts_mean = np.array([
            [per_seed_cnt["tn"], per_seed_cnt["fp"]],
            [per_seed_cnt["fn"], per_seed_cnt["tp"]],
        ])

        stats[str(model)] = {
            "model": str(model),
            "n_subjects": int(len(per_sub)),
            "n_seeds": int(rdf["seed"].nunique()),
            "norm_mean": norm_mean,
            "norm_sd": norm_sd,
            "counts_mean": counts_mean,
            "bal_acc": bca_ci(per_sub["bal_acc"].values),
            "sens": bca_ci(per_sub["sens"].values),
            "spec": bca_ci(per_sub["spec"].values),
            "prec": bca_ci(per_sub["prec"].values),
        }
    return stats


def draw_cm_panel(ax, st: dict, title: str, show_sd=True, show_counts=True, show_ylabel=True, compact=False):
    mat, sd, cnt = st["norm_mean"], st["norm_sd"], st["counts_mean"]
    ax.imshow(mat, cmap=CMAP_NAVY, vmin=0.0, vmax=100.0, aspect="equal")

    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Video", "Phone"], fontsize=7.0 if compact else 7.8)
    ax.set_yticklabels(["Video", "Phone"] if show_ylabel else ["", ""], fontsize=7.0 if compact else 7.8)
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="both", length=2.5, pad=2.5)

    for i in range(2):
        for j in range(2):
            val = mat[i, j]
            txt_col = "white" if val >= 55.0 else C_SLATE
            if compact:
                lbl, fs = f"{val:.1f}%\n({int(round(cnt[i, j])):,})", 7.0
            else:
                lines = [f"{val:.1f}%"]
                if show_sd:
                    lines.append(f"+/- {sd[i, j]:.1f}%")
                if show_counts:
                    lines.append(f"n ~= {int(round(cnt[i, j])):,}")
                lbl, fs = "\n".join(lines), 7.4
            ax.text(j, i, lbl, ha="center", va="center", color=txt_col,
                    fontsize=fs, fontweight="bold" if i == j else "normal",
                    linespacing=1.22, family="DejaVu Sans")

    ba_m = st["bal_acc"][0]
    is_gg = "gazegraph" in title.lower()
    ax.set_title(f"{title}\nBalAcc: {ba_m:.2f}%", fontsize=7.2 if compact else 8.0,
                 fontweight="bold" if is_gg else "normal",
                 color=C_NAVY if is_gg else C_SLATE, pad=5)
    for spine in ax.spines.values():
        spine.set_edgecolor("#CBD5E1"); spine.set_linewidth(0.8)


def save_both(fig, pdf_path: Path):
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(pdf_path), bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(str(pdf_path.with_suffix(".png")), dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"[PASS] Saved {pdf_path} & {pdf_path.with_suffix('.png').name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", type=str, default=None)
    ap.add_argument("--root", type=str, default=str(ROOT))
    args = ap.parse_args()

    r = Path(args.root)
    if args.preds:
        pred_p = Path(args.preds)
    else:
        cand = r / "runs" / "benchmark_results" / "phase_rigor" / "predictions_canonical_S29_LOCKED.csv"
        if not cand.exists():
            cand = next(iter(sorted(r.rglob("predictions_canonical_S29_LOCKED.csv"))), None)
        pred_p = cand
    if not pred_p or not pred_p.exists():
        raise SystemExit("[FAIL] predictions_canonical_S29_LOCKED.csv nahi mili!")

    print(f"[LOAD] Reading {pred_p} ...")
    df = pd.read_csv(pred_p)
    stats = compute_model_cm_stats(df, detect_cols(df))

    out_fig, out_tab = r / "paper_final" / "figures", r / "paper_final" / "tables"
    out_fig.mkdir(parents=True, exist_ok=True); out_tab.mkdir(parents=True, exist_ok=True)

    main_models = [m for m in stats.keys() if "m=6" not in m.lower() and "m6" not in m.lower()]
    main_models.sort(key=lambda m: stats[m]["bal_acc"][0], reverse=True)

    # 1. Single-Column GazeGraph Confusion Matrix (3.15 in)
    if "GazeGraph" in stats:
        fig, ax = plt.subplots(figsize=(3.15, 2.95), dpi=300)
        draw_cm_panel(ax, stats["GazeGraph"], "GazeGraph (S=29, 5 seeds)", show_sd=True, show_counts=True, show_ylabel=True, compact=False)
        ax.set_xlabel("Predicted label (inner-fold threshold)", fontsize=7.6, labelpad=4)
        ax.set_ylabel("True label", fontsize=7.6, labelpad=4)
        cbar = fig.colorbar(ax.images[0], ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Row-normalized rate (%)", fontsize=7.0)
        cbar.ax.tick_params(labelsize=6.8)
        save_both(fig, out_fig / "fig_cm_gazegraph.pdf")

    # 2. 4-Panel Full-Width Comparison Grid (6.0 in)
    pick_order = []
    for kw in ["gazegraph", "band power", "specparam", "eye tracking"]:
        found = next((m for m in main_models if kw in m.lower() and m not in pick_order), None)
        if found:
            pick_order.append(found)
    for m in main_models:
        if len(pick_order) >= 4:
            break
        if m not in pick_order:
            pick_order.append(m)

    if len(pick_order) >= 2:
        k = len(pick_order)
        fig, axes = plt.subplots(1, k, figsize=(6.0, 2.15), dpi=300)
        if k == 1:
            axes = [axes]
        for idx, m in enumerate(pick_order):
            draw_cm_panel(axes[idx], stats[m], m, show_sd=False, show_counts=True, show_ylabel=(idx == 0), compact=True)
            axes[idx].set_xlabel("Predicted", fontsize=7.0, labelpad=2.5)
        axes[0].set_ylabel("True label", fontsize=7.4, labelpad=3)
        fig.subplots_adjust(wspace=0.14, right=0.91)
        cax = fig.add_axes([0.925, 0.19, 0.014, 0.64])
        cbar = fig.colorbar(axes[0].images[0], cax=cax)
        cbar.set_label("Rate (%)", fontsize=6.8); cbar.ax.tick_params(labelsize=6.5)
        save_both(fig, out_fig / "fig_cm_comparison_4panel.pdf")

    # 3. Full Appendix Grid of ALL Main Models (6.0 in width, 4 columns)
    if len(main_models) >= 2:
        ncols = 4
        nrows = math.ceil(len(main_models) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(6.0, 1.85 * nrows + 0.35), dpi=300)
        axes = np.atleast_2d(axes)
        for idx in range(nrows * ncols):
            rr, cc = divmod(idx, ncols)
            ax = axes[rr, cc]
            if idx < len(main_models):
                draw_cm_panel(ax, stats[main_models[idx]], main_models[idx], show_sd=False, show_counts=True,
                              show_ylabel=(cc == 0), compact=True)
                if rr == nrows - 1:
                    ax.set_xlabel("Predicted", fontsize=6.8, labelpad=2)
                if cc == 0:
                    ax.set_ylabel("True", fontsize=6.8, labelpad=2)
            else:
                ax.axis("off")
        fig.tight_layout(h_pad=0.7, w_pad=0.35)
        save_both(fig, out_fig / "fig_cm_all_main_models.pdf")

    # 4. Summary Metrics CSV & MIDL Booktabs LaTeX Table
    rows = []
    for m in main_models:
        st = stats[m]
        ba_m, ba_lo, ba_hi = st["bal_acc"]
        se_m, se_lo, se_hi = st["sens"]
        sp_m, sp_lo, sp_hi = st["spec"]
        pr_m, pr_lo, pr_hi = st["prec"]
        tn, fp, fn, tp = st["counts_mean"].ravel()
        rows.append({
            "Model": m,
            "BalAcc_pct": f"{ba_m:.2f} [{ba_lo:.2f}, {ba_hi:.2f}]",
            "Sensitivity_Phone_pct": f"{se_m:.2f} [{se_lo:.2f}, {se_hi:.2f}]",
            "Specificity_Video_pct": f"{sp_m:.2f} [{sp_lo:.2f}, {sp_hi:.2f}]",
            "Precision_Phone_pct": f"{pr_m:.2f} [{pr_lo:.2f}, {pr_hi:.2f}]",
            "Mean_TN_per_seed": int(round(tn)), "Mean_FP_per_seed": int(round(fp)),
            "Mean_FN_per_seed": int(round(fn)), "Mean_TP_per_seed": int(round(tp)),
        })
    tdf = pd.DataFrame(rows)
    tdf.to_csv(out_tab / "table_confusion_metrics.csv", index=False)

    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%")
    tex = [
        r"\begin{table}[htbp]",
        r"\floatconts{tab:confusion_metrics}",
        r"  {\caption{Per-class classification metrics from confusion matrices ($S=29$ subjects, 5 seeds, inner-fold thresholds; 95\% BCa CIs over subjects). Sensitivity = smartphone recall; Specificity = video recall.}}",
        r"  {\footnotesize",
        r"  \begin{tabular}{lcccc}",
        r"  \toprule",
        r"  Model & BalAcc (\%) [95\% CI] & Sensitivity (\%) [95\% CI] & Specificity (\%) [95\% CI] & Precision (\%) [95\% CI] \\",
        r"  \midrule",
    ]
    for _, rr in tdf.iterrows():
        tex.append(
            f"  {esc(rr['Model'])} & {rr['BalAcc_pct']} & {rr['Sensitivity_Phone_pct']} "
            f"& {rr['Specificity_Video_pct']} & {rr['Precision_Phone_pct']} \\\\"
        )
    tex += [r"  \bottomrule", r"  \end{tabular}}", r"\end{table}"]
    (out_tab / "table_confusion_metrics.tex").write_text("\n".join(tex) + "\n")
    print(f"[PASS] Saved {out_tab / 'table_confusion_metrics.csv'} & table_confusion_metrics.tex")
    print("\n=== SUMMARY OF PER-CLASS CONFUSION METRICS ===")
    print(tdf[["Model", "BalAcc_pct", "Sensitivity_Phone_pct", "Specificity_Video_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
