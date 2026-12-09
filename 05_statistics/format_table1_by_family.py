#!/usr/bin/env python3
# Module: 04_model_comparison/14_format_table1_by_family.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 04_model_comparison/14_format_table1_by_family.py

"""Module 12: Format MIDL Table 1 grouped by 7 model families, bold best per col, GazeGraph last."""
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))

FAMILY_RULES = [
    ("Spectral", ["band power", "band_power", "specparam"]),
    ("Covariance", ["riemann"]),
    ("CNN", ["eegnet"]),
    ("EEG graph networks", ["dgcnn", "rgnn", "gatv2", "gat"]),
    ("Connectome models", ["braingnn", "brain network", "bnt", "transformer"]),
    ("Graph metrics", ["graph metric", "svm"]),
    ("Non-EEG reference", ["eye tracking", "et +", "et+", "late fusion", "fusion"]),
]


def assign_family(model_name: str, ref: str):
    if model_name == ref:
        return "Proposed"
    nl = model_name.lower()
    for fam, kws in FAMILY_RULES:
        if any(k in nl for k in kws):
            return fam
    return "Other baselines"


def fmt_p(p):
    if pd.isna(p):
        return "--"
    return "$< 0.001$" if float(p) < 0.001 else f"{float(p):.3f}"


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t1-csv", default=str(ROOT / "paper_t1" / "table1.csv"))
    ap.add_argument("--ref", default="GazeGraph")
    ap.add_argument("--out-tex", default=str(ROOT / "paper_final" / "tables" / "table1_midl_grouped.tex"))
    args = ap.parse_args()

    t1_p = Path(args.t1_csv)
    if not t1_p.exists():
        raise SystemExit(f"[FAIL] {t1_p} not found. Run Module 2 first.")

    df = pd.read_csv(t1_p)
    df = df[~df["model"].astype(str).str.contains(r"M=6|M6", case=False, regex=True)].copy()
    df["family"] = df["model"].apply(lambda m: assign_family(m, args.ref))

    n_sub = int(df["n_subjects"].max()) if "n_subjects" in df.columns else 29
    best_ba = float(df["bal_acc_mean"].max())
    best_au = float(df["auroc_mean"].max())
    fam_order = [f[0] for f in FAMILY_RULES] + ["Other baselines"]

    tex = [
        r"\begin{table}[htbp]",
        r"\floatconts{tab:main}",
        (
            rf"  {{\caption{{Smartphone vs.\ video decoding ($S={n_sub}$ subjects, leave-one-subject-out, mean of 5 seeds). "
            r"95\% CIs are BCa bootstrap over subjects. $\Delta$ = GazeGraph minus model, per subject; "
            r"$p$ values are two-sided Wilcoxon signed-rank tests, Holm-corrected. Thresholds were selected in inner folds. "
            r"Best value in each column is bolded.}}"
        ),
        r"  {\footnotesize",
        r"  \begin{tabular}{lcccc}",
        r"  \toprule",
        r"  Model & Balanced accuracy (\%) [95\% CI] & AUROC [95\% CI] & $\Delta$ BalAcc [95\% CI] & Holm $p$ \\",
        r"  \midrule",
    ]

    def row_to_tex(r):
        ba_s = f"{r['bal_acc_mean']:.2f} [{r['bal_acc_lo']:.2f}, {r['bal_acc_hi']:.2f}]"
        au_s = f"{r['auroc_mean']:.3f} [{r['auroc_lo']:.3f}, {r['auroc_hi']:.3f}]"
        if np.isclose(r["bal_acc_mean"], best_ba, atol=1e-6):
            ba_s = rf"\textbf{{{ba_s}}}"
        if np.isclose(r["auroc_mean"], best_au, atol=1e-6):
            au_s = rf"\textbf{{{au_s}}}"
        if r["model"] == args.ref:
            return f"  {esc(r['model'])} & {ba_s} & {au_s} & -- & -- \\\\"
        d_s = f"{r['delta_ba_mean']:+.2f} [{r['delta_ba_lo']:+.2f}, {r['delta_ba_hi']:+.2f}]"
        return f"  \\quad {esc(r['model'])} & {ba_s} & {au_s} & {d_s} & {fmt_p(r['p_holm'])} \\\\"

    for fam in fam_order:
        sub = df[df["family"] == fam].sort_values("bal_acc_mean", ascending=False)
        if sub.empty:
            continue
        tex.append(rf"  \multicolumn{{5}}{{l}}{{\textit{{{esc(fam)}}}}} \\")
        for _, r in sub.iterrows():
            tex.append(row_to_tex(r))

    ref_df = df[df["model"] == args.ref]
    if not ref_df.empty:
        tex.append(r"  \midrule")
        for _, r in ref_df.iterrows():
            tex.append(row_to_tex(r))

    tex += [r"  \bottomrule", r"  \end{tabular}}", r"\end{table}"]
    out_p = Path(args.out_tex)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(tex) + "\n")
    print(f"[PASS] Family-grouped Table 1 -> {out_p} ({len(df)} models, best BalAcc={best_ba:.2f}%, best AUROC={best_au:.3f})")


if __name__ == "__main__":
    main()
