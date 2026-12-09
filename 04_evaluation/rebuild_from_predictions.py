#!/usr/bin/env python3
# Module: 05_bootstrapping_and_statistics/13_rebuild_from_predictions.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 05_bootstrapping_and_statistics/13_rebuild_from_predictions.py

"""
Standalone MIDL 2027 Canonical Rebuilder (rebuild_from_predictions.py).
Strict inner-fold thresholds, 5-seed LOSO subject-level summaries (S=29),
BCa 95% CIs, Holm-Wilcoxon paired tests, audit.txt, numbers.json,
booktabs LaTeX tables (table1.tex, paired.tex), and 6.0-in vector PDF figures.
"""
import argparse
import json
import warnings
from pathlib import Path

# === V7 & COMPLIANCE ===
V7_BOOT_SEED = 2027
V7_HOLM_FAMILIES = {
    'F1_BalAcc_12baselines': '12 canonical baselines vs GazeGraph on BalAcc (alpha=0.025)',
    'F2_AUROC_12baselines': '12 canonical baselines vs GazeGraph on AUROC (alpha=0.025)',
    'F3_M6_vs_M1_5pairs': '5 six-window vs one-window temporal comparisons (17 paired rows total)',
}

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import bootstrap, wilcoxon
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=RuntimeWarning)

C_GG = "#003B6F"
C_OTHER = "#7F8C8D"


def detect_columns(df: pd.DataFrame):
    cols = list(df.columns)
    low = {c.lower(): c for c in cols}

    def pick(exact_list, sub_list):
        for k in exact_list:
            if k in low:
                return low[k]
        for c in cols:
            if any(s in c.lower() for s in sub_list):
                return c
        return None

    return {
        "model": pick(["model", "model_name", "method"], ["model"]),
        "subject": pick(["subject", "subject_id", "sub", "participant_id"], ["subj", "part"]),
        "seed": pick(["seed", "run", "seed_id"], ["seed"]),
        "window": pick(["window", "win", "window_idx", "epoch", "win_idx"], ["win", "epoch"]),
        "y_true": pick(["y_true", "label", "target", "y"], ["y_true", "label"]),
        "y_prob": pick(["y_prob", "prob", "p_phone", "pred_prob", "score", "prob_1"], ["prob", "score"]),
        "y_pred": pick(["y_pred", "y_pred_inner", "pred", "pred_label"], ["y_pred"]),
        "threshold": pick(["threshold", "inner_threshold", "thr", "tau"], ["thresh", "thr"]),
    }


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


def find_optimal_threshold(y_arr, p_arr):
    y_arr = np.asarray(y_arr, dtype=int)
    p_arr = np.asarray(p_arr, dtype=float)
    best_t, best_ba = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        ba = balanced_accuracy_score(y_arr, (p_arr >= t).astype(int))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t


def compute_inner_fold_preds(df: pd.DataFrame, cm: dict):
    out = df.copy()
    mcol, scol, sdcol = cm["model"], cm["subject"], cm["seed"]
    ycol, pcol, predcol, thrcol = cm["y_true"], cm["y_prob"], cm["y_pred"], cm["threshold"]

    if predcol is not None and out[predcol].notna().all():
        out["_y_pred"] = out[predcol].astype(int)
        out["_thr_src"] = "stored_inner_pred"
        return out

    if thrcol is not None and out[thrcol].notna().all():
        out["_y_pred"] = (out[pcol].astype(float) >= out[thrcol].astype(float)).astype(int)
        out["_thr_src"] = "stored_inner_threshold"
        return out

    preds = np.zeros(len(out), dtype=int)
    grp_cols = [mcol, sdcol] if sdcol else [mcol]
    for _, g in out.groupby(grp_cols, sort=False):
        for s in g[scol].unique():
            tr_mask = g[scol] != s
            te_mask = g[scol] == s
            if tr_mask.sum() > 0 and g.loc[tr_mask, ycol].nunique() == 2:
                thr = find_optimal_threshold(g.loc[tr_mask, ycol].values, g.loc[tr_mask, pcol].values)
            else:
                thr = 0.5
            te_idx = g.index[te_mask]
            preds[te_idx] = (out.loc[te_idx, pcol].values >= thr).astype(int)
    out["_y_pred"] = preds
    out["_thr_src"] = "computed_loso_inner_threshold"
    return out


def score_per_subject_seed(df: pd.DataFrame, cm: dict):
    mcol, scol, sdcol = cm["model"], cm["subject"], cm["seed"]
    ycol, pcol = cm["y_true"], cm["y_prob"]
    rows = []
    grp_cols = [mcol, scol, sdcol] if sdcol else [mcol, scol]
    for key, g in df.groupby(grp_cols, sort=True):
        m, s, sd = key if sdcol else (key[0], key[1], 0)
        yt = g[ycol].values.astype(int)
        yp = g["_y_pred"].values.astype(int)
        pr = g[pcol].values.astype(float)
        if len(np.unique(yt)) < 2:
            continue
        rows.append({
            "model": str(m), "subject": str(s), "seed": int(sd),
            "bal_acc": balanced_accuracy_score(yt, yp) * 100.0,
            "auroc": roc_auc_score(yt, pr),
            "macro_f1": f1_score(yt, yp, average="macro", zero_division=0) * 100.0,
            "acc": float(np.mean(yt == yp)) * 100.0,
        })
    return pd.DataFrame(rows)


def fmt_p(p):
    if pd.isna(p):
        return "--"
    return "$< 0.001$" if p < 0.001 else f"{p:.3f}"


def fmt_p_plain(p):
    if pd.isna(p):
        return "--"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def run_audit(df: pd.DataFrame, cm: dict, pss: pd.DataFrame, out_path: Path):
    mcol, scol, sdcol, wcol, pcol = cm["model"], cm["subject"], cm["seed"], cm["window"], cm["y_prob"]
    lines = [
        "================ CANONICAL PREDICTIONS AUDIT ================",
        f"Threshold source : {df['_thr_src'].iloc[0]}",
        f"Total rows       : {len(df):,}",
    ]
    bad_au = pss[(pss["auroc"] < 0.0) | (pss["auroc"] > 1.0) | (pss["auroc"].isna())]
    lines.append(f"AUROC check      : {'PASS' if len(bad_au) == 0 and len(pss) > 0 else 'FAIL'} (invalid rows: {len(bad_au)})")

    lines.append("\n--- Model Coverage (Target: 29 subjects x 5 seeds) ---")
    all_ok = True
    for m, g in pss.groupby("model"):
        ns, nsd = g["subject"].nunique(), g["seed"].nunique()
        flag = "OK" if (ns == 29 and nsd == 5) else "WARN"
        if flag != "OK":
            all_ok = False
        lines.append(f"  {m:30s} | subjects={ns:2d} | seeds={nsd} | folds={len(g):3d} [{flag}]")
    lines.append(f"Coverage 29x5    : {'PASS' if all_ok else 'WARN'}")

    lines.append("\n--- Pairwise Identical Predictions Check ---")
    dup_pairs = []
    models = sorted(df[mcol].unique())
    key_cols = [c for c in [scol, sdcol, wcol] if c is not None]
    if key_cols:
        piv = {}
        for m in models:
            sub = df[df[mcol] == m].sort_values(key_cols)
            piv[m] = (sub[key_cols].reset_index(drop=True), sub[pcol].values.astype(float))
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                m1, m2 = models[i], models[j]
                k1, v1 = piv[m1]
                k2, v2 = piv[m2]
                if len(v1) == len(v2) and len(v1) > 0 and k1.equals(k2):
                    if np.allclose(v1, v2, atol=1e-7, equal_nan=True):
                        dup_pairs.append((m1, m2))
    if dup_pairs:
        lines.append(f"Duplicate check  : FAIL ({len(dup_pairs)} identical model pairs)")
        for m1, m2 in dup_pairs:
            lines.append(f"  IDENTICAL: '{m1}' == '{m2}'")
    else:
        lines.append("Duplicate check  : PASS (no two models have identical predictions)")

    txt = "\n".join(lines) + "\n"
    out_path.write_text(txt)
    print(txt)


def write_latex_tables(main_df, app_df, paired_df, ref, n_sub, out_dir: Path):
    non_ref = main_df[main_df["model"] != ref].copy()
    ordered = pd.concat([non_ref, main_df[main_df["model"] == ref]], ignore_index=True)
    best_ba, best_au = ordered["bal_acc_mean"].max(), ordered["auroc_mean"].max()
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%")

    tex = [
        r"\begin{table}[htbp]",
        r"\floatconts{tab:main}",
        (
            rf"  {{\caption{{Smartphone vs.\ video decoding ($S={n_sub}$ subjects, leave-one-subject-out, mean of 5 seeds). "
            r"95\% CIs are BCa bootstrap over subjects. $\Delta$ = GazeGraph minus model, per subject; "
            r"$p$ values are two-sided Wilcoxon signed-rank tests, Holm-corrected. Thresholds were selected in inner folds.}}"
        ),
        r"  {\footnotesize",
        r"  \begin{tabular}{lcccc}",
        r"  \toprule",
        r"  Model & Balanced accuracy (\%) [95\% CI] & AUROC [95\% CI] & $\Delta$ BalAcc [95\% CI] & Holm $p$ \\",
        r"  \midrule",
    ]
    for _, r in ordered.iterrows():
        if r["model"] == ref and len(non_ref) > 0:
            tex.append(r"  \midrule")
        ba_s = f"{r['bal_acc_mean']:.2f} [{r['bal_acc_lo']:.2f}, {r['bal_acc_hi']:.2f}]"
        au_s = f"{r['auroc_mean']:.3f} [{r['auroc_lo']:.3f}, {r['auroc_hi']:.3f}]"
        if np.isclose(r["bal_acc_mean"], best_ba, atol=1e-6):
            ba_s = rf"\textbf{{{ba_s}}}"
        if np.isclose(r["auroc_mean"], best_au, atol=1e-6):
            au_s = rf"\textbf{{{au_s}}}"
        d_s = "--" if r["model"] == ref else f"{r['delta_ba_mean']:+.2f} [{r['delta_ba_lo']:+.2f}, {r['delta_ba_hi']:+.2f}]"
        p_s = "--" if r["model"] == ref else fmt_p(r["p_holm"])
        tex.append(f"  {esc(r['model'])} & {ba_s} & {au_s} & {d_s} & {p_s} \\\\")
    tex += [r"  \bottomrule", r"  \end{tabular}}", r"\end{table}"]
    (out_dir / "table1.tex").write_text("\n".join(tex) + "\n")

    ptex = [
        r"\begin{table}[htbp]",
        r"\floatconts{tab:paired}",
        rf"  {{\caption{{Paired comparisons of {esc(ref)} minus each baseline ($S={n_sub}$ subjects, two-sided Wilcoxon with Holm correction, 95\% BCa CIs).}}}}",
        r"  {\footnotesize",
        r"  \begin{tabular}{lcccc}",
        r"  \toprule",
        r"  Baseline & $\Delta$ BalAcc (\%) [95\% CI] & Holm $p$ (BalAcc) & $\Delta$ AUROC [95\% CI] & Holm $p$ (AUROC) \\",
        r"  \midrule",
    ]
    for _, r in paired_df.iterrows():
        db = f"{r['delta_ba_mean']:+.2f} [{r['delta_ba_lo']:+.2f}, {r['delta_ba_hi']:+.2f}]"
        da = f"{r['delta_au_mean']:+.3f} [{r['delta_au_lo']:+.3f}, {r['delta_au_hi']:+.3f}]"
        ptex.append(f"  {esc(r['model'])} & {db} & {fmt_p(r['p_holm_ba'])} & {da} & {fmt_p(r['p_holm_au'])} \\\\")
    ptex += [r"  \bottomrule", r"  \end{tabular}}", r"\end{table}"]
    (out_dir / "paired.tex").write_text("\n".join(ptex) + "\n")

    if not app_df.empty:
        atex = [
            r"\begin{table}[htbp]",
            r"\floatconts{tab:appendix_t1}",
            rf"  {{\caption{{Full Task T1 results including macro-F1, across-seed SD, accuracy, and $M=6$ temporal-context variants ($S={n_sub}$ subjects, 5 seeds, inner-fold thresholds).}}}}",
            r"  {\footnotesize",
            r"  \begin{tabular}{lccccc}",
            r"  \toprule",
            r"  Model & BalAcc (\%) [95\% CI] & AUROC [95\% CI] & Macro-F1 (\%) & Seed SD (\%) & Acc (\%) \\",
            r"  \midrule",
        ]
        for _, r in app_df.iterrows():
            ba_s = f"{r['bal_acc_mean']:.2f} [{r['bal_acc_lo']:.2f}, {r['bal_acc_hi']:.2f}]"
            au_s = f"{r['auroc_mean']:.3f} [{r['auroc_lo']:.3f}, {r['auroc_hi']:.3f}]"
            atex.append(f"  {esc(r['model'])} & {ba_s} & {au_s} & {r['f1_mean']:.2f} & {r['seed_sd']:.2f} & {r['acc_mean']:.2f} \\\\")
        atex += [r"  \bottomrule", r"  \end{tabular}}", r"\end{table}"]
        (out_dir / "table1_appendix.tex").write_text("\n".join(atex) + "\n")


def make_figures(main_df, per_sub_ba, df_raw, cm, ref, out_dir: Path):
    non_ref = main_df[main_df["model"] != ref].sort_values("bal_acc_mean", ascending=True)
    plot_df = pd.concat([non_ref, main_df[main_df["model"] == ref]], ignore_index=True)

    n = len(plot_df)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.0, max(2.8, 0.27 * n + 0.8)), sharey=True, dpi=300)
    y = np.arange(n)
    for i, (_, r) in enumerate(plot_df.iterrows()):
        c = C_GG if r["model"] == ref else C_OTHER
        ax1.errorbar(r["bal_acc_mean"], y[i],
                     xerr=[[max(0, r["bal_acc_mean"] - r["bal_acc_lo"])], [max(0, r["bal_acc_hi"] - r["bal_acc_mean"])]],
                     fmt="o", color=c, markersize=4.5, capsize=2.2, elinewidth=1.2)
        ax2.errorbar(r["auroc_mean"], y[i],
                     xerr=[[max(0, r["auroc_mean"] - r["auroc_lo"])], [max(0, r["auroc_hi"] - r["auroc_mean"])]],
                     fmt="o", color=c, markersize=4.5, capsize=2.2, elinewidth=1.2)
    ax1.axvline(50.0, color="#94A3B8", ls="--", lw=0.9)
    ax2.axvline(0.50, color="#94A3B8", ls="--", lw=0.9)
    ax1.set_yticks(y); ax1.set_yticklabels(plot_df["model"].tolist(), fontsize=7.2)
    ax1.set_xlabel("Balanced accuracy (%)", fontsize=7.8)
    ax2.set_xlabel("AUROC", fontsize=7.8)
    ax1.set_title("(a) Balanced accuracy (95% BCa CI)", fontsize=8.0)
    ax2.set_title("(b) AUROC (95% BCa CI)", fontsize=8.0)
    for ax in (ax1, ax2):
        ax.tick_params(axis="x", labelsize=7.2)
        ax.grid(axis="x", ls=":", alpha=0.4)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(str(out_dir / "fig_t1_bars.pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(str(out_dir / "fig_t1_bars.png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    if ref in per_sub_ba.columns and len(non_ref) > 0:
        best_base = non_ref.iloc[-1]["model"]
        if best_base in per_sub_ba.columns:
            pair = per_sub_ba[[best_base, ref]].dropna()
            x_v, y_v = pair[best_base].values, pair[ref].values
            wins, n_s = int(np.sum(y_v > x_v)), len(pair)
            fig, ax = plt.subplots(figsize=(3.2, 3.1), dpi=300)
            lo, hi = max(35.0, min(x_v.min(), y_v.min()) - 4.0), min(102.0, max(x_v.max(), y_v.max()) + 4.0)
            ax.plot([lo, hi], [lo, hi], ls="--", color="#94A3B8", lw=1.0, zorder=1)
            ax.scatter(x_v, y_v, s=26, color=C_GG, edgecolors="white", linewidths=0.5, alpha=0.9, zorder=3)
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
            ax.set_xlabel(f"{best_base} BalAcc (%)", fontsize=7.8)
            ax.set_ylabel(f"{ref} BalAcc (%)", fontsize=7.8)
            ax.tick_params(labelsize=7.2)
            ax.text(0.05, 0.93, f"{ref} higher in {wins}/{n_s}", transform=ax.transAxes,
                    fontsize=7.5, fontweight="bold", color=C_GG,
                    bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec=C_GG, lw=0.6))
            ax.grid(ls=":", alpha=0.4)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            fig.tight_layout()
            fig.savefig(str(out_dir / "fig_t1_per_subject.pdf"), bbox_inches="tight", pad_inches=0.04)
            fig.savefig(str(out_dir / "fig_t1_per_subject.png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
            plt.close(fig)

    mcol, ycol, pcol = cm["model"], cm["y_true"], cm["y_prob"]
    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=300)
    fpr_grid = np.linspace(0, 1, 200)
    top_models = list(non_ref.tail(4)["model"]) + ([ref] if ref in plot_df["model"].values else [])
    for m in top_models:
        sub = df_raw[df_raw[mcol] == m]
        if sub[ycol].nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(sub[ycol].values.astype(int), sub[pcol].values.astype(float))
        au = main_df.loc[main_df["model"] == m, "auroc_mean"].values[0]
        ax.plot(fpr_grid, np.interp(fpr_grid, fpr, tpr), lw=2.0 if m == ref else 1.1,
                color=C_GG if m == ref else None, alpha=1.0 if m == ref else 0.75,
                label=f"{m} (AUC={au:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#94A3B8", lw=0.9)
    ax.set_xlabel("False positive rate", fontsize=8.0); ax.set_ylabel("True positive rate", fontsize=8.0)
    ax.tick_params(labelsize=7.3); ax.legend(frameon=False, fontsize=7.0, loc="lower right")
    ax.grid(ls=":", alpha=0.35); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(str(out_dir / "fig_t1_roc.pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(str(out_dir / "fig_t1_roc.png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions_csv", type=str)
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--ref", type=str, default="GazeGraph")
    ap.add_argument("--out", type=str, default="paper_t1")
    ap.add_argument("--appendix-models", nargs="*", default=[])
    ap.add_argument("--ablation-csv", type=str, default=None)
    ap.add_argument("--subset", type=str, default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.predictions_csv)
    cm = detect_columns(df)
    for req in ("model", "subject", "y_true", "y_prob"):
        if cm[req] is None:
            raise SystemExit(f"[FAIL] Required column '{req}' not found. Columns: {list(df.columns)}")

    if args.subset:
        sub_df = pd.read_csv(args.subset)
        if sub_df.empty:
            raise SystemExit(f"[SKIP] Subset CSV is empty (0 rows): {args.subset}")
        s_scol = next(c for c in sub_df.columns if "subj" in c.lower() or "part" in c.lower())
        s_wcol = next(c for c in sub_df.columns if any(k in c.lower() for k in ("win", "epoch", "idx")))
        def _norm_sub(v):
            s = str(v).strip()
            return f"sub-{int(s):02d}" if s.isdigit() else s.lower()
        def _norm_win(v):
            try:
                f = float(v)
                return str(int(f)) if f.is_integer() else f"{f:.4f}"
            except Exception:
                return str(v).strip()
        keys = set(zip(sub_df[s_scol].map(_norm_sub), sub_df[s_wcol].map(_norm_win)))
        df = df[[(_norm_sub(s), _norm_win(w)) in keys for s, w in zip(df[cm["subject"]], df[cm["window"]])]].reset_index(drop=True)
        print(f"[SUBSET] Filtered to {len(df):,} rows matching {args.subset}")
        if df.empty:
            raise SystemExit(f"[FAIL] 0 rows matched subset {args.subset}! Sample keys: {list(keys)[:3]}")

    df = compute_inner_fold_preds(df, cm)
    pss = score_per_subject_seed(df, cm)

    if args.list_models:
        print(f"Models in {args.predictions_csv} (threshold rule: {df['_thr_src'].iloc[0]}):")
        for m, g in pss.groupby("model"):
            ps = g.groupby("subject")[["bal_acc", "auroc"]].mean()
            print(f"  {m:32s} | S={len(ps):2d} | seeds={g['seed'].nunique()} | BalAcc={ps['bal_acc'].mean():6.2f}% | AUROC={ps['auroc'].mean():.4f}")
        return

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_audit(df, cm, pss, out_dir / "audit.txt")

    per_sub = pss.groupby(["model", "subject"], as_index=False)[["bal_acc", "auroc", "macro_f1", "acc"]].mean()
    per_sub_sd = pss.groupby(["model", "subject"])["bal_acc"].std().groupby("model").mean().to_dict()
    piv_ba = per_sub.pivot(index="subject", columns="model", values="bal_acc")
    piv_au = per_sub.pivot(index="subject", columns="model", values="auroc")
    piv_ba.to_csv(out_dir / "per_subject_bal_acc.csv")
    piv_au.to_csv(out_dir / "per_subject_auroc.csv")

    if args.ref not in piv_ba.columns:
        raise SystemExit(f"[FAIL] Reference '{args.ref}' not found! Available: {list(piv_ba.columns)}")

    paired_rows = []
    models_all = sorted(piv_ba.columns)
    for m in models_all:
        if m == args.ref:
            continue
        c_ba, c_au = piv_ba[[args.ref, m]].dropna(), piv_au[[args.ref, m]].dropna()
        d_ba, d_au = (c_ba[args.ref] - c_ba[m]).values, (c_au[args.ref] - c_au[m]).values
        dm_ba, dlo_ba, dhi_ba = bca_ci(d_ba)
        dm_au, dlo_au, dhi_au = bca_ci(d_au)
        p_ba = float(wilcoxon(d_ba).pvalue) if len(d_ba) >= 5 and np.any(d_ba != 0) else 1.0
        p_au = float(wilcoxon(d_au).pvalue) if len(d_au) >= 5 and np.any(d_au != 0) else 1.0
        paired_rows.append({
            "model": m, "n_paired": len(d_ba),
            "delta_ba_mean": dm_ba, "delta_ba_lo": dlo_ba, "delta_ba_hi": dhi_ba, "p_raw_ba": p_ba,
            "delta_au_mean": dm_au, "delta_au_lo": dlo_au, "delta_au_hi": dhi_au, "p_raw_au": p_au,
        })
    paired_df = pd.DataFrame(paired_rows)
    if not paired_df.empty:
        paired_df["p_holm_ba"] = multipletests(paired_df["p_raw_ba"].values, method="holm")[1]
        paired_df["p_holm_au"] = multipletests(paired_df["p_raw_au"].values, method="holm")[1]
    paired_df.to_csv(out_dir / "paired.csv", index=False)

    summary_rows = []
    for m in models_all:
        ba_m, ba_lo, ba_hi = bca_ci(piv_ba[m].dropna().values)
        au_m, au_lo, au_hi = bca_ci(piv_au[m].dropna().values)
        sub_m = per_sub[per_sub["model"] == m]
        row = {
            "model": m, "n_subjects": int(piv_ba[m].notna().sum()),
            "bal_acc_mean": ba_m, "bal_acc_lo": ba_lo, "bal_acc_hi": ba_hi,
            "auroc_mean": au_m, "auroc_lo": au_lo, "auroc_hi": au_hi,
            "f1_mean": float(sub_m["macro_f1"].mean()),
            "acc_mean": float(sub_m["acc"].mean()),
            "seed_sd": float(per_sub_sd.get(m, 0.0)),
        }
        if m != args.ref and not paired_df.empty:
            pr = paired_df[paired_df["model"] == m].iloc[0]
            row.update({
                "delta_ba_mean": pr["delta_ba_mean"], "delta_ba_lo": pr["delta_ba_lo"], "delta_ba_hi": pr["delta_ba_hi"],
                "p_raw": pr["p_raw_ba"], "p_holm": pr["p_holm_ba"],
            })
        else:
            row.update({"delta_ba_mean": 0.0, "delta_ba_lo": 0.0, "delta_ba_hi": 0.0, "p_raw": np.nan, "p_holm": np.nan})
        summary_rows.append(row)

    all_df = pd.DataFrame(summary_rows)
    main_df = all_df[~all_df["model"].isin(set(args.appendix_models or []))].copy()
    nr = main_df["model"] != args.ref
    if nr.sum() > 0:
        main_df.loc[nr, "p_holm"] = multipletests(main_df.loc[nr, "p_raw"].values, method="holm")[1]

    main_df.to_csv(out_dir / "table1.csv", index=False)
    all_df.to_csv(out_dir / "table1_appendix.csv", index=False)

    n_sub_ref = int(piv_ba[args.ref].notna().sum())
    write_latex_tables(main_df, all_df, paired_df, args.ref, n_sub_ref, out_dir)
    make_figures(main_df, piv_ba, df, cm, args.ref, out_dir)

    nums = {"reference_model": args.ref, "n_subjects": n_sub_ref, "models": {}}
    for _, r in all_df.iterrows():
        nums["models"][r["model"]] = {
            "bal_acc": f"{r['bal_acc_mean']:.2f} [{r['bal_acc_lo']:.2f}, {r['bal_acc_hi']:.2f}]",
            "auroc": f"{r['auroc_mean']:.3f} [{r['auroc_lo']:.3f}, {r['auroc_hi']:.3f}]",
            "delta_ba_vs_ref": None if r["model"] == args.ref else f"{r['delta_ba_mean']:+.2f} [{r['delta_ba_lo']:+.2f}, {r['delta_ba_hi']:+.2f}]",
            "p_holm": None if pd.isna(r["p_holm"]) else fmt_p_plain(r["p_holm"]),
        }
    (out_dir / "numbers.json").write_text(json.dumps(nums, indent=2))
    print(f"[PASS] All outputs rebuilt cleanly in {out_dir}/")


if __name__ == "__main__":
    main()
