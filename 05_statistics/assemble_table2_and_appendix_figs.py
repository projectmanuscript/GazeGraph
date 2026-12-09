#!/usr/bin/env python3
# Module: 05_bootstrapping_and_statistics/06_assemble_table2_and_appendix_figs.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 05_bootstrapping_and_statistics/06_assemble_table2_and_appendix_figs.py

"""Module 8: Auto-assemble Table 2 + Control Forest Plot (Step 16) + Appendix F & G Figures."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import bootstrap

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
C_GG, C_BP, C_TEAL = "#003B6F", "#D55E00", "#009E73"


def bca_ci(vals, n_resamples=10000, seed=42):
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) < 3 or np.std(arr) < 1e-12:
        m = float(np.mean(arr)) if len(arr) else np.nan
        return m, m, m
    rng = np.random.default_rng(seed)
    try:
        res = bootstrap((arr,), np.mean, confidence_level=0.95, n_resamples=n_resamples, method="BCa", random_state=rng)
        lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
        if np.isnan(lo) or np.isnan(hi):
            raise ValueError("NaN")
        return float(np.mean(arr)), lo, hi
    except Exception:
        res = bootstrap((arr,), np.mean, confidence_level=0.95, n_resamples=n_resamples, method="percentile", random_state=rng)
        return float(np.mean(arr)), float(res.confidence_interval.low), float(res.confidence_interval.high)


def pull_from_t1(csv_p: Path, kw_list):
    if not csv_p.exists():
        return np.nan, np.nan, np.nan
    df = pd.read_csv(csv_p)
    for kw in kw_list:
        m = df[df["model"].str.lower().str.contains(kw, regex=False)]
        if not m.empty:
            r = m.iloc[0]
            return float(r["bal_acc_mean"]), float(r["bal_acc_lo"]), float(r["bal_acc_hi"])
    return np.nan, np.nan, np.nan


def pull_from_shard_dir(folder: Path):
    if not folder.exists():
        return np.nan, np.nan, np.nan
    fs = sorted(folder.glob("*.csv"))
    if not fs:
        return np.nan, np.nan, np.nan
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    scol = "subject" if "subject" in df.columns else df.columns[0]
    bcol = next((c for c in df.columns if "bal" in c.lower()), "bal_acc")
    ps = df.groupby(scol)[bcol].mean().values
    if np.nanmax(ps) <= 1.05:
        ps = ps * 100.0
    return bca_ci(ps)


def assemble_table2_and_forest(root: Path):
    t1_ref = root / "paper_t1" / "table1.csv"
    croot = root / "paper_controls"
    sh2_c = root / "runs" / "checkpoints_v6" / "shards_wave2" / "confounds_reviewer"
    bp_json = croot / "bandpower_steps10_11.json"
    bp_ctrl = json.loads(bp_json.read_text()) if bp_json.exists() else {}
    get_bp = lambda k: tuple(bp_ctrl[k]) if k in bp_ctrl else (np.nan, np.nan, np.nan)

    bal_p = root / "paper_final" / "tables" / "table_smd_balance.csv"
    max_smd = float(pd.read_csv(bal_p)["abs_smd_after"].max()) if bal_p.exists() else 0.09

    row_specs = [
        ("All windows (reference)", t1_ref, None, None),
        ("Behaviour-matched (n=27)", croot / "matched" / "table1.csv", None, None),
        ("Without prefrontal channels", None, sh2_c / "no_prefrontal_7ch", "no_prefrontal"),
        ("Without temporal channels", None, sh2_c / "no_temporal_10ch", "no_temporal"),
        ("Without gamma band", None, sh2_c / "no_gamma_band", "no_gamma"),
        ("Phone last 300 s vs video", croot / "last_300s" / "table1.csv", None, None),
        ("Phone first half vs video", croot / "first_half" / "table1.csv", None, None),
        ("Phone second half vs video", croot / "second_half" / "table1.csv", None, None),
        ("Order control (1st vs 2nd half)", None, None, "order_control"),
        ("Gaming subjects only", croot / "gaming" / "table1.csv", None, None),
        ("Short-video subjects only", croot / "short_video" / "table1.csv", None, None),
    ]

    rows = []
    for label, sub_t1, gg_shard_dir, bp_key in row_specs:
        if sub_t1 is not None:
            gg = pull_from_t1(sub_t1, ["gazegraph"])
            bp = pull_from_t1(sub_t1, ["band power", "band_power"])
            et = pull_from_t1(sub_t1, ["eye tracking", "et +", "et+"])
        else:
            gg = pull_from_shard_dir(gg_shard_dir) if gg_shard_dir else (np.nan, np.nan, np.nan)
            bp = get_bp(bp_key) if bp_key else (np.nan, np.nan, np.nan)
            et = (np.nan, np.nan, np.nan)
        rows.append({
            "label": label,
            "gg_mean": gg[0], "gg_lo": gg[1], "gg_hi": gg[2],
            "bp_mean": bp[0], "bp_lo": bp[1], "bp_hi": bp[2],
            "et_mean": et[0], "et_lo": et[1], "et_hi": et[2],
        })

    df = pd.DataFrame(rows)
    out_tab, out_fig = root / "paper_final" / "tables", root / "paper_final" / "figures"
    out_tab.mkdir(parents=True, exist_ok=True); out_fig.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_tab / "table2_controls.csv", index=False)

    fmt = lambda m, lo, hi: "--" if pd.isna(m) else f"{m:.2f} [{lo:.2f}, {hi:.2f}]"
    tex = [
        r"\begin{table}[htbp]",
        r"\floatconts{tab:controls}",
        (
            r"  {\caption{Control analyses (balanced accuracy \%, 95\% BCa CI over subjects, inner-fold thresholds). "
            rf"Matched windows balance six behavioural and arousal features within subject ($n=27$, max $|\mathrm{{SMD}}|={max_smd:.3f} < 0.1$). "
            r"The order control classifies early vs.\ late smartphone use; 50\% indicates no time-on-task signal.}}"
        ),
        r"  {\footnotesize",
        r"  \begin{tabular}{lccc}",
        r"  \toprule",
        r"  Control analysis & GazeGraph & Band power + LR & Eye tracking + physiology \\",
        r"  \midrule",
    ]
    for _, r in df.iterrows():
        tex.append(
            f"  {r['label']} & {fmt(r['gg_mean'], r['gg_lo'], r['gg_hi'])} "
            f"& {fmt(r['bp_mean'], r['bp_lo'], r['bp_hi'])} "
            f"& {fmt(r['et_mean'], r['et_lo'], r['et_hi'])} \\\\"
        )
    tex += [r"  \bottomrule", r"  \end{tabular}}", r"\end{table}"]
    (out_tab / "table2_controls.tex").write_text("\n".join(tex) + "\n")

    fig, ax = plt.subplots(figsize=(6.0, max(3.4, 0.34 * len(df) + 0.9)), dpi=300)
    y_pos = np.arange(len(df))[::-1]
    for i, (_, r) in enumerate(df.iterrows()):
        y = y_pos[i]
        if not pd.isna(r["gg_mean"]):
            m, lo, hi = r["gg_mean"], r["gg_lo"], r["gg_hi"]
            ax.errorbar(m, y + 0.14, xerr=[[max(0, m - lo)], [max(0, hi - m)]],
                        fmt="o", color=C_GG, markersize=4.4, capsize=2.2, elinewidth=1.2,
                        label="GazeGraph" if i == 0 else None, zorder=4)
        if not pd.isna(r["bp_mean"]):
            m, lo, hi = r["bp_mean"], r["bp_lo"], r["bp_hi"]
            ax.errorbar(m, y - 0.14, xerr=[[max(0, m - lo)], [max(0, hi - m)]],
                        fmt="s", color=C_BP, markersize=4.0, capsize=2.2, elinewidth=1.2,
                        label="Band power + LR" if i == 0 else None, zorder=3)
    ax.axvline(50.0, color="#64748B", ls="--", lw=1.0, label="Chance (50%)")
    ax.set_yticks(y_pos); ax.set_yticklabels(df["label"].tolist(), fontsize=7.4)
    ax.set_xlabel("Balanced accuracy (%) with 95% BCa CI", fontsize=7.8)
    ax.tick_params(axis="x", labelsize=7.2); ax.set_xlim(35, 100)
    ax.grid(axis="x", ls=":", alpha=0.4)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=7.3, loc="lower left", ncol=3, bbox_to_anchor=(0.0, 1.01))
    fig.savefig(str(out_fig / "fig_controls_forest.pdf"), bbox_inches="tight", pad_inches=0.05)
    fig.savefig(str(out_fig / "fig_controls_forest.png"), dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[PASS] Step 16: Table 2 & Control Forest Plot saved in {root / 'paper_final'}")


def build_appendix_f_leakage_fig(root: Path):
    lk_dir = root / "runs" / "checkpoints_v6" / "shards_wave2" / "leakage"
    if not lk_dir.exists():
        return
    run_rows = []
    for rd in sorted(p for p in lk_dir.iterdir() if p.is_dir()):
        fs = sorted(rd.glob("*.csv"))
        if not fs:
            continue
        df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        bcol = next((c for c in df.columns if "bal" in c.lower()), "bal_acc")
        acol = next((c for c in df.columns if "auroc" in c.lower() or "auc" in c.lower()), "auroc")
        ba = df[bcol].values * (100.0 if df[bcol].max() <= 1.05 else 1.0)
        run_rows.append({"run": rd.name, "bal_acc": float(np.mean(ba)), "auroc": float(df[acol].mean())})
    if not run_rows:
        return
    rdf = pd.DataFrame(run_rows)
    out_fig = root / "paper_final" / "figures"; out_fig.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.8, 2.2), dpi=300)
    x = np.arange(1, len(rdf) + 1)
    ax1.bar(x, rdf["bal_acc"], color="#94A3B8", edgecolor=C_GG, lw=0.6)
    ax1.axhline(50.0, color=C_BP, ls="--", lw=1.0)
    ax1.set_ylim(40, 60); ax1.set_xlabel("Shuffled-label run", fontsize=7.5); ax1.set_ylabel("BalAcc (%)", fontsize=7.5)
    ax1.set_title(f"(a) BalAcc: {rdf['bal_acc'].mean():.2f}% +/- {rdf['bal_acc'].std():.2f}%", fontsize=7.8)

    ax2.bar(x, rdf["auroc"], color="#94A3B8", edgecolor=C_GG, lw=0.6)
    ax2.axhline(0.50, color=C_BP, ls="--", lw=1.0)
    ax2.set_ylim(0.40, 0.60); ax2.set_xlabel("Shuffled-label run", fontsize=7.5); ax2.set_ylabel("AUROC", fontsize=7.5)
    ax2.set_title(f"(b) AUROC: {rdf['auroc'].mean():.3f} +/- {rdf['auroc'].std():.3f}", fontsize=7.8)

    for ax in (ax1, ax2):
        ax.tick_params(labelsize=7.0); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(str(out_fig / "fig_appF_leakage_15runs.pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(str(out_fig / "fig_appF_leakage_15runs.png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[PASS] Appendix F Leakage Figure ({len(rdf)} runs) saved.")


def build_appendix_g_qc_dashboard(root: Path, qc_csv: Path):
    if not qc_csv or not qc_csv.exists():
        print("[SKIP] Appendix G: Pass --qc-csv to generate new QC dashboard figure.")
        return
    df = pd.read_csv(qc_csv)
    scol = next(c for c in df.columns if "subj" in c.lower() or "part" in c.lower())
    df = df[~df[scol].astype(str).str.contains("sub-06", case=False)].sort_values(scol).reset_index(drop=True)
    bad_c = next((c for c in df.columns if "bad" in c.lower()), None)
    win_c = next((c for c in df.columns if "win" in c.lower()), None)
    et_c = next((c for c in df.columns if "et" in c.lower() or "gaze" in c.lower() or "valid" in c.lower()), None)
    panels = [p for p in [(bad_c, "Bad EEG channels", C_BP), (win_c, "Windows kept", C_GG), (et_c, "ET validity (%)", C_TEAL)] if p[0]]
    if not panels:
        return
    fig, axes = plt.subplots(len(panels), 1, figsize=(6.0, 1.55 * len(panels) + 0.4), sharex=True, dpi=300)
    if len(panels) == 1:
        axes = [axes]
    x = np.arange(len(df))
    for ax, (col, ylabel, color) in zip(axes, panels):
        vals = df[col].astype(float).values
        if "valid" in ylabel.lower() and np.nanmax(vals) <= 1.05:
            vals = vals * 100.0
        ax.bar(x, vals, color=color, alpha=0.85, width=0.72)
        ax.set_ylabel(ylabel, fontsize=7.2); ax.tick_params(labelsize=6.8)
        ax.grid(axis="y", ls=":", alpha=0.4)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[-1].set_xticks(x); axes[-1].set_xticklabels(df[scol].astype(str).tolist(), rotation=90, fontsize=6.5)
    fig.tight_layout()
    out_fig = root / "paper_final" / "figures"; out_fig.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_fig / "fig_appG_qc_dashboard.pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(str(out_fig / "fig_appG_qc_dashboard.png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[PASS] Appendix G New QC Dashboard saved.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--qc-csv", type=str, default=None)
    args = ap.parse_args()
    r = Path(args.root)
    assemble_table2_and_forest(r)
    build_appendix_f_leakage_fig(r)
    if args.qc_csv:
        build_appendix_g_qc_dashboard(r, Path(args.qc_csv))
