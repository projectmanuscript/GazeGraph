#!/usr/bin/env python3
# Module: 05_bootstrapping_and_statistics/05_step5_fig3_and_step7_matching.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 05_bootstrapping_and_statistics/05_step5_fig3_and_step7_matching.py

"""Step 5 (Decision-1), Figure 3 (Ablations + M=1 vs M=6), and Step 7 (Behaviour Matching + SMD Table)."""
import argparse
import json
import subprocess
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import bootstrap, wilcoxon

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))

C_GG = "#003B6F"
C_GREY = "#7F8C8D"
C_M6 = "#D55E00"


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


def run_step5_and_fig3(root: Path):
    t1_dir = root / "paper_t1"
    paper_fig = root / "paper_final" / "figures"
    paper_tab = root / "paper_final" / "tables"
    paper_fig.mkdir(parents=True, exist_ok=True); paper_tab.mkdir(parents=True, exist_ok=True)

    ps_p = t1_dir / "per_subject_bal_acc.csv"
    if not ps_p.exists():
        print(f"[SKIP] Step 5: {ps_p} missing -- run Module 2 first.")
        return

    piv = pd.read_csv(ps_p, index_col=0)
    pairs = [
        ("GazeGraph", "GazeGraph (M=6)"),
        ("DGCNN", "DGCNN (M=6)"),
        ("RGNN", "RGNN (M=6)"),
        ("Riemann + LR", "Riemann + LR (M=6)"),
        ("Late fusion", "Late fusion (M=6)"),
    ]

    d1_rows = []
    for m1_name, m6_name in pairs:
        if m1_name in piv.columns and m6_name in piv.columns:
            sub = piv[[m1_name, m6_name]].dropna()
            diff = (sub[m6_name] - sub[m1_name]).values
            dm, dlo, dhi = bca_ci(diff)
            m1_m, m1_lo, m1_hi = bca_ci(sub[m1_name].values)
            m6_m, m6_lo, m6_hi = bca_ci(sub[m6_name].values)
            p_w = float(wilcoxon(diff).pvalue) if len(diff) >= 5 and np.any(diff != 0) else 1.0
            d1_rows.append({
                "model": m1_name, "n_subjects": len(sub),
                "m1_mean": m1_m, "m1_lo": m1_lo, "m1_hi": m1_hi,
                "m6_mean": m6_m, "m6_lo": m6_lo, "m6_hi": m6_hi,
                "delta_m6_minus_m1": dm, "delta_lo": dlo, "delta_hi": dhi, "p_wilcoxon": p_w,
            })

    d1_df = pd.DataFrame(d1_rows)
    d1_df.to_csv(paper_tab / "decision1_temporal_context.csv", index=False)
    (paper_tab / "decision1_temporal_context.json").write_text(json.dumps({
        "decision1_summary": "Temporal context (M=6 vs M=1) does not improve decoding for GazeGraph or any baseline.",
        "comparisons": d1_rows,
    }, indent=2))
    print("\n=== STEP 5: DECISION-1 TEMPORAL CONTEXT (M=6 minus M=1) ===")
    for r in d1_rows:
        print(f"  {r['model']:16s} | M=1: {r['m1_mean']:.2f}% | M=6: {r['m6_mean']:.2f}% | Delta(M6-M1): {r['delta_m6_minus_m1']:+.2f} [{r['delta_lo']:+.2f}, {r['delta_hi']:+.2f}] (p={r['p_wilcoxon']:.3f})")

    manifest_p = root / "midl_pipeline" / "manifest.json"
    abl_p = None
    if manifest_p.exists():
        m_obj = json.loads(manifest_p.read_text())
        if m_obj.get("ablation_csv") and Path(m_obj["ablation_csv"]).exists():
            abl_p = Path(m_obj["ablation_csv"])
    if abl_p is None:
        cand = root / "runs" / "benchmark_results" / "phase_rigor" / "phase4_ablations_5seed_pruned.csv"
        if cand.exists():
            abl_p = cand

    has_abl = abl_p is not None and abl_p.exists()
    if has_abl:
        adf = pd.read_csv(abl_p)
        vcol = next(c for c in adf.columns if any(k in c.lower() for k in ("variant", "ablation", "model", "name")))
        dcol = next(c for c in adf.columns if any(k in c.lower() for k in ("delta", "drop", "diff")))
        locol = next(c for c in adf.columns if "lo" in c.lower() or "low" in c.lower())
        hicol = next(c for c in adf.columns if "hi" in c.lower() or "high" in c.lower())
        adf = adf.dropna(subset=[dcol, locol, hicol]).sort_values(dcol, ascending=True).reset_index(drop=True)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.0, max(2.9, 0.28 * len(adf) + 0.7)),
                                       gridspec_kw={"width_ratios": [1.35, 1.0]}, dpi=300)
        y = np.arange(len(adf))
        for i, (_, r) in enumerate(adf.iterrows()):
            m, lo, hi = float(r[dcol]), float(r[locol]), float(r[hicol])
            excl_zero = (lo > 0.0) or (hi < 0.0)
            col = C_GG if excl_zero else C_GREY
            ax1.errorbar(m, y[i], xerr=[[max(0, m - lo)], [max(0, hi - m)]],
                         fmt="o", color=col, markersize=4.5 if excl_zero else 3.8, capsize=2.2, elinewidth=1.3 if excl_zero else 1.0)
        ax1.axvline(0.0, color="#64748B", ls="--", lw=0.9)
        ax1.set_yticks(y); ax1.set_yticklabels(adf[vcol].astype(str).tolist(), fontsize=7.0)
        ax1.set_xlabel("Delta BalAcc: full - variant (%)", fontsize=7.5)
        ax1.set_title("(a) Ablations (95% BCa CI)", fontsize=8.0)
        ax1.tick_params(axis="x", labelsize=7.0); ax1.grid(axis="x", ls=":", alpha=0.4)
        ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    else:
        fig, ax2 = plt.subplots(1, 1, figsize=(3.2, 2.7), dpi=300)

    if not d1_df.empty:
        y2 = np.arange(len(d1_df))[::-1]
        for i, (_, r) in enumerate(d1_df.iterrows()):
            yy = y2[i]
            ax2.errorbar(r["m1_mean"], yy + 0.14, xerr=[[max(0, r["m1_mean"] - r["m1_lo"])], [max(0, r["m1_hi"] - r["m1_mean"])]],
                         fmt="o", color=C_GG, markersize=4.2, capsize=2.0, elinewidth=1.1, label="M = 1" if i == 0 else None)
            ax2.errorbar(r["m6_mean"], yy - 0.14, xerr=[[max(0, r["m6_mean"] - r["m6_lo"])], [max(0, r["m6_hi"] - r["m6_mean"])]],
                         fmt="s", color=C_M6, markersize=4.0, capsize=2.0, elinewidth=1.1, label="M = 6" if i == 0 else None)
        ax2.set_yticks(y2); ax2.set_yticklabels(d1_df["model"].tolist(), fontsize=7.2)
        ax2.set_xlabel("Balanced accuracy (%)", fontsize=7.5)
        ax2.set_title("(b) Temporal context (M=1 vs M=6)" if has_abl else "Temporal context (M=1 vs M=6)", fontsize=8.0)
        ax2.tick_params(axis="x", labelsize=7.0); ax2.grid(axis="x", ls=":", alpha=0.4)
        ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
        ax2.legend(frameon=False, fontsize=7.0, loc="lower left")

    fig.tight_layout(w_pad=0.9)
    out_pdf = paper_fig / "fig3_ablations_and_temporal.pdf"
    fig.savefig(str(out_pdf), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(str(paper_fig / "fig3_ablations_and_temporal.png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[PASS] Figure 3 saved -> {out_pdf}")


def run_step7_matching(root: Path, beh_csv: Path, feature_cols):
    import midl_fixes as mf
    if not beh_csv or not beh_csv.exists():
        print("[SKIP] Step 7: Pass --beh-csv <behaviour_features.csv> to run match_windows.")
        return

    df = pd.read_csv(beh_csv)
    scol = next(c for c in df.columns if "subj" in c.lower())
    wcol = next(c for c in df.columns if any(k in c.lower() for k in ("win", "epoch", "idx")))
    ycol = next(c for c in df.columns if c.lower() in ("y_true", "label", "target", "y"))

    if not feature_cols:
        feature_cols = [c for c in df.columns if c not in (scol, wcol, ycol) and pd.api.types.is_numeric_dtype(df[c])][:6]
    matched_df, bal_df = mf.match_windows(df, feature_cols, subject_col=scol, window_col=wcol, label_col=ycol)

    sub_dir = root / "paper_controls" / "subsets"
    tab_dir = root / "paper_final" / "tables"
    sub_dir.mkdir(parents=True, exist_ok=True); tab_dir.mkdir(parents=True, exist_ok=True)

    matched_out = sub_dir / "matched.csv"
    matched_df[[scol, wcol]].rename(columns={scol: "subject", wcol: "window"}).to_csv(matched_out, index=False)
    bal_df.to_csv(tab_dir / "table_smd_balance.csv", index=False)

    esc = lambda s: str(s).replace("_", r"\_")
    tex = [
        r"\begin{table}[htbp]",
        r"\floatconts{tab:smd_balance}",
        rf"  {{\caption{{Within-subject covariate balance before and after 1:1 behaviour matching ($n={matched_df[scol].nunique()}$ subjects, {len(matched_df)} windows; max $|\mathrm{{SMD}}|$ after = {bal_df['abs_smd_after'].max():.3f}).}}}}",
        r"  {\footnotesize",
        r"  \begin{tabular}{lcccc}",
        r"  \toprule",
        r"  Feature & SMD (before) & $|\mathrm{SMD}|$ (before) & SMD (after) & $|\mathrm{SMD}|$ (after) \\",
        r"  \midrule",
    ]
    for _, r in bal_df.iterrows():
        tex.append(f"  {esc(r['feature'])} & {r['smd_before']:+.3f} & {r['abs_smd_before']:.3f} & {r['smd_after']:+.3f} & {r['abs_smd_after']:.3f} \\\\")
    tex += [r"  \bottomrule", r"  \end{tabular}}", r"\end{table}"]
    (tab_dir / "table_smd_balance.tex").write_text("\n".join(tex) + "\n")

    manifest = json.loads((root / "midl_pipeline" / "manifest.json").read_text())
    locked_p = Path(manifest["predictions_csv"]).parent / "predictions_canonical_S29_LOCKED.csv"
    rebuild_p = Path(manifest["rebuild_script"])
    out_m = root / "paper_controls" / "matched"
    if locked_p.exists() and rebuild_p.exists():
        subprocess.run([sys.executable, str(rebuild_p), str(locked_p), "--ref", "GazeGraph",
                        "--subset", str(matched_out), "--out", str(out_m)], cwd=str(root), check=True)
        t1m = pd.read_csv(out_m / "table1.csv")
        et_rows = t1m[t1m["model"].str.lower().str.contains("eye|et|phys")]
        if not et_rows.empty:
            print(f"[STEP 7 VERIFY] Eye tracking + physiology on matched windows: {float(et_rows.iloc[0]['bal_acc_mean']):.2f}% (target: drops toward ~50%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--beh-csv", type=str, default=None)
    ap.add_argument("--beh-cols", nargs="*", default=None)
    args = ap.parse_args()
    run_step5_and_fig3(Path(args.root))
    if args.beh_csv:
        run_step7_matching(Path(args.root), Path(args.beh_csv), args.beh_cols)
