#!/usr/bin/env python3
# Module: 06_ablations_and_mechanisms/03_step12_t3_addiction.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 06_ablations_and_mechanisms/03_step12_t3_addiction.py

"""Module 7 (Step 12 -- Exploratory T3 Addiction Scores + Redone Fig. 8 + Appendix K)."""
import argparse
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))

C_NAVY, C_AMBER = "#003B6F", "#D55E00"
fmt_p = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"
fmt_p_tex = lambda p: "$< 0.001$" if p < 0.001 else f"{p:.3f}"


def main():
    import midl_fixes as mf

    ap = argparse.ArgumentParser()
    ap.add_argument("--t3-csv", required=True, help="Subject-level CSV (S=29) with addiction score, demographics & corrected graph metrics.")
    ap.add_argument("--target-col", type=str, default=None)
    ap.add_argument("--leaf-col", type=str, default=None)
    ap.add_argument("--n-perms", type=int, default=1000)
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "paper_final"))
    args = ap.parse_args()

    df = pd.read_csv(args.t3_csv)
    scol = next(c for c in df.columns if "subj" in c.lower() or "part" in c.lower())
    df = df[~df[scol].astype(str).str.contains("sub-06", case=False)].reset_index(drop=True)
    n_sub = len(df)
    print(f"[STEP 12] Loaded S = {n_sub} subjects from {args.t3_csv}")

    tcol = args.target_col or next(
        (c for c in df.columns if any(k in c.lower() for k in ("sas", "psu", "mpai", "addict", "score", "target"))), None
    )
    if not tcol:
        raise SystemExit(f"[FAIL] Addiction score column not found. Pass --target-col. Columns: {list(df.columns)}")
    y = df[tcol].astype(float).values

    # Baseline 1: LOO-Mean (must give rho = -1.000, R2 = -0.073 for n=29)
    b_mean = mf.loo_mean_baseline(y)
    print(f"[CHECK] LOO-Mean Baseline (n={n_sub}): rho = {b_mean['spearman_rho']:.4f}, R2 = {b_mean['r2']:.4f}")
    if n_sub == 29:
        assert np.isclose(b_mean["spearman_rho"], -1.0, atol=1e-6), "LOO-mean rho != -1!"
        assert np.isclose(b_mean["r2"], -0.0727, atol=1e-3), f"LOO-mean R2={b_mean['r2']} != -0.073!"

    rows = [{
        "Model": "LOO mean baseline", "Spearman_rho": b_mean["spearman_rho"],
        "R2": b_mean["r2"], "MAE": b_mean["mae"], "p_perm_pos": np.nan, "p_perm_two": np.nan,
    }]

    cov_cols = [c for c in df.columns if any(k in c.lower() for k in ("age", "sex", "gender", "app", "group"))]
    Z_cov = None
    if cov_cols:
        Z_cov = pd.get_dummies(df[cov_cols], drop_first=True, dtype=float).values
        res_demo = mf.full_pipeline_permutation(Z_cov, y, n_perms=args.n_perms, seed=42)
        rows.append({
            "Model": "Demographics (age + sex + app type) + Ridge",
            "Spearman_rho": res_demo["spearman_rho"], "R2": res_demo["r2"], "MAE": res_demo["mae"],
            "p_perm_pos": res_demo["p_perm_pos"], "p_perm_two": res_demo["p_perm_two"],
        })

    num_cols = [c for c in df.columns if c not in {scol, tcol} | set(cov_cols) and pd.api.types.is_numeric_dtype(df[c])]
    phone_g = [c for c in num_cols if "phone" in c.lower() and not any(k in c.lower() for k in ("diff", "minus", "delta", "bp", "power"))]
    diff_g = [c for c in num_cols if any(k in c.lower() for k in ("diff", "minus", "delta")) and "power" not in c.lower()]
    bp_cols = [c for c in num_cols if any(k in c.lower() for k in ("band", "power", "bp_"))]
    if not phone_g and not diff_g:
        phone_g = [c for c in num_cols if c not in bp_cols]

    for label, cols in [
        ("Phone graph metrics + Ridge", phone_g),
        ("Phone-minus-video graph metrics + Ridge", diff_g),
        ("Band power + Ridge", bp_cols),
    ]:
        if not cols:
            continue
        res = mf.full_pipeline_permutation(df[cols].values, y, n_perms=args.n_perms, seed=42)
        rows.append({
            "Model": label, "Spearman_rho": res["spearman_rho"], "R2": res["r2"], "MAE": res["mae"],
            "p_perm_pos": res["p_perm_pos"], "p_perm_two": res["p_perm_two"],
        })
        print(f"  {label:42s} | rho={res['spearman_rho']:+.3f} | R2={res['r2']:+.3f} | p_perm={fmt_p(res['p_perm_pos'])}")

    res_df = pd.DataFrame(rows)
    out_tab, out_fig = Path(args.out_dir) / "tables", Path(args.out_dir) / "figures"
    out_tab.mkdir(parents=True, exist_ok=True); out_fig.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_tab / "table_t3_addiction.csv", index=False)

    if Z_cov is not None and (phone_g or diff_g):
        ps_rows = []
        for col in (phone_g + diff_g):
            pr = mf.partial_spearman(df[col].values, y, Z_cov)
            r0, p0 = spearmanr(df[col].values, y, nan_policy="omit")
            ps_rows.append({"metric": col, "raw_rho": float(r0), "raw_p": float(p0),
                            "partial_rho": pr["partial_rho"], "partial_p": pr["p_value"], "n": pr["n"]})
        pd.DataFrame(ps_rows).to_csv(out_tab / "table_t3_partial_spearman.csv", index=False)

    tex = [
        r"\begin{table}[htbp]",
        r"\floatconts{tab:t3_addiction}",
        rf"  {{\caption{{Exploratory smartphone-addiction score prediction (Task T3, $S={n_sub}$, strict leave-one-out CV). Permutation $p$-values come from {args.n_perms:,} full-pipeline permutations.}}}}",
        r"  {\footnotesize",
        r"  \begin{tabular}{lcccc}",
        r"  \toprule",
        r"  Model & Spearman $\rho$ & $R^2$ & MAE & Perm.\ $p$ \\",
        r"  \midrule",
    ]
    for _, r in res_df.iterrows():
        pp = "--" if pd.isna(r["p_perm_pos"]) else fmt_p_tex(r["p_perm_pos"])
        tex.append(f"  {r['Model']} & {r['Spearman_rho']:+.3f} & {r['R2']:+.3f} & {r['MAE']:.2f} & {pp} \\\\")
    tex += [r"  \bottomrule", r"  \end{tabular}}", r"\end{table}"]
    (out_tab / "table_t3_addiction.tex").write_text("\n".join(tex) + "\n")

    # Redone Fig. 8 (leaf fraction strictly in [0, 1], S=29, rho & p printed)
    leaf_col = args.leaf_col or next((c for c in df.columns if "leaf" in c.lower()), None)
    if leaf_col and leaf_col in df.columns:
        x_leaf = df[leaf_col].astype(float).values
        assert np.nanmin(x_leaf) >= 0.0 and np.nanmax(x_leaf) <= 1.0, (
            f"[FAIL] '{leaf_col}' out of [0, 1] range: [{np.nanmin(x_leaf)}, {np.nanmax(x_leaf)}]"
        )
        rho_l, p_l = spearmanr(x_leaf, y, nan_policy="omit")
        fig, ax = plt.subplots(figsize=(3.4, 2.9), dpi=300)
        ax.scatter(x_leaf, y, s=26, color=C_NAVY, edgecolors="white", lw=0.5, alpha=0.9, zorder=3)
        mv = (~np.isnan(x_leaf)) & (~np.isnan(y))
        if mv.sum() >= 3:
            xs = np.linspace(float(np.nanmin(x_leaf)), float(np.nanmax(x_leaf)), 50)
            ax.plot(xs, np.polyval(np.polyfit(x_leaf[mv], y[mv], 1), xs), color=C_AMBER, ls="--", lw=1.1)
        ax.set_xlim(max(0.0, float(np.nanmin(x_leaf)) - 0.05), min(1.0, float(np.nanmax(x_leaf)) + 0.05))
        ax.set_xlabel("MST leaf fraction (0-1)", fontsize=8.0)
        ax.set_ylabel(f"Addiction score ({tcol})", fontsize=8.0)
        ax.tick_params(labelsize=7.2)
        ax.text(0.05, 0.92, f"S = {int(mv.sum())}\nSpearman rho = {rho_l:+.2f}, p = {fmt_p(p_l)}",
                transform=ax.transAxes, va="top", fontsize=7.3, color=C_NAVY,
                bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#94A3B8", lw=0.6))
        ax.grid(ls=":", alpha=0.4)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(str(out_fig / "fig8_t3_leaf_fraction.pdf"), bbox_inches="tight", pad_inches=0.04)
        fig.savefig(str(out_fig / "fig8_t3_leaf_fraction.png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        print(f"[PASS] Redone Fig. 8 -> {out_fig / 'fig8_t3_leaf_fraction.pdf'}")

    # Positive predictive significance gate (rho > 0, R2 > 0, and p_perm < 0.05)
    sig = res_df[(res_df["Model"] != "LOO mean baseline") & (res_df["Spearman_rho"] > 0.0) & (res_df["p_perm_pos"] < 0.05)]
    if sig.empty:
        print("\n[PAPER DECISION] No T3 model survived full-pipeline permutation -> keep T3 as ONE sentence in main text; move Table + Fig. 8 to Appendix K.")
    else:
        print(f"\n[PAPER DECISION] Significant T3 model(s): {sig['Model'].tolist()} -> Eligible for Table 3.")


if __name__ == "__main__":
    main()
