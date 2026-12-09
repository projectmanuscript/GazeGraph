#!/usr/bin/env python3
# Module: 02_data_organization/01_specparam_fundamental_diagnosis.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 02_data_organization/01_specparam_fundamental_diagnosis.py

"""
V9 Fundamental Diagnosis: Why Linear SpecParam Ties Canonical GazeGraph on Clean 63-ch EEG
100% Read-Only CPU Script (~5 sec, zero overwrites, zero retraining).
  H1: Ceiling Effect Split (Easy 15 vs Hard 14 subjects by objective average difficulty)
  H2: Regulariser Drag Check (already-trained `s3_5_plus_context` [Full - Reg] vs SpecParam)
  H3: Apples-to-Apples M=3 Temporal Pooling (GG M=3 vs SpecParam M=1 & M=3)
  H4: Inter-subject Stability & Failure-Tail Distribution (SD, Min, P10, P25)
"""
import sys
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
V9 = ROOT / "runs" / "v9_canonical_7776"
TAB = V9 / "tables"

sys.path.insert(0, str(ROOT / "v9_pipeline"))
import metrics_core_v9 as mc


def paired_stats(a: pd.Series, b: pd.Series):
    ci = a.index.intersection(b.index)
    diff = (a.loc[ci] - b.loc[ci]).values
    m, lo, hi = mc.bca_ci(diff)
    p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
    return m, lo, hi, p, int(np.sum(diff > 0)), len(ci)


def main():
    print("-" * 72)
    print(" FUNDAMENTAL DIAGNOSIS: CANONICAL GAZEGRAPH vs. REAL SPECPARAM (READ-ONLY)")
    print("-" * 72)

    master = pd.read_csv(V9 / "master_v9_predictions.csv.gz")
    ps_gg = mc.score_predictions_canonical(master[master["model"] == "GazeGraph (Canonical 77.76)"], compute_r3=False)[0]
    ps_sp = mc.score_predictions_canonical(master[master["model"] == "SpecParam (1/f + Peaks) + ENet"], compute_r3=False)[0]
    df_s5 = master[master["model"] == "s3_5_plus_context"]
    ps_s5 = mc.score_predictions_canonical(df_s5, compute_r3=False)[0] if len(df_s5) else None

    print("\n--- [H1] CEILING EFFECT SPLIT (OBJECTIVE DIFFICULTY = MEAN R4 OF BOTH MODELS) ---")
    ci = ps_gg.index.intersection(ps_sp.index)
    mean_ord = ((ps_gg.loc[ci, "R4"] + ps_sp.loc[ci, "R4"]) / 2.0).sort_values()
    hard_subs, easy_subs = mean_ord.index[:14], mean_ord.index[14:]

    for grp_lbl, slist in [("All 29 subjects", ci), ("Easy 15 (ceiling)", easy_subs), ("Hard 14 (non-ceiling)", hard_subs)]:
        m4, l4, h4, p4, w4, n = paired_stats(ps_gg.loc[slist, "R4"], ps_sp.loc[slist, "R4"])
        ma, la, ha, pa, wa, _ = paired_stats(ps_gg.loc[slist, "AUROC"], ps_sp.loc[slist, "AUROC"])
        print(f"  {grp_lbl:22s} | GG R4={ps_gg.loc[slist,'R4'].mean():5.2f}% vs SP={ps_sp.loc[slist,'R4'].mean():5.2f}% "
              f"| DeltaR4={m4:+5.2f} [{l4:+5.2f}, {h4:+5.2f}] (W={w4:2d}/{n}, p={p4:.3f}) "
              f"| DeltaAU={ma:+.3f} (p={pa:.3f})")

    print("\n--- [H2] REGULARISER DRAG TEST: `s3_5_plus_context` (Full - Reg, 3-seed) vs SPECPARAM ---")
    if ps_s5 is not None:
        m2, l2, h2, p2, w2, n = paired_stats(ps_s5["R2"], ps_sp["R2"])
        m4, l4, h4, p4, w4, _ = paired_stats(ps_s5["R4"], ps_sp["R4"])
        ma, la, ha, pa, wa, _ = paired_stats(ps_s5["AUROC"], ps_sp["AUROC"])
        print(f"  Full-Reg vs SP (All 29) | R2: {ps_s5['R2'].mean():.2f}% vs {ps_sp['R2'].mean():.2f}% (Delta={m2:+.2f}, p={p2:.3f})")
        print(f"  Full-Reg vs SP (All 29) | R4: {ps_s5['R4'].mean():.2f}% vs {ps_sp['R4'].mean():.2f}% (Delta={m4:+.2f} [{l4:+.2f}, {h4:+.2f}], W={w4}/{n}, p={p4:.4f})")
        print(f"  Full-Reg vs SP (All 29) | AU: {ps_s5['AUROC'].mean():.4f} vs {ps_sp['AUROC'].mean():.4f} (Delta={ma:+.4f} [{la:+.4f}, {ha:+.4f}], W={wa}/{n}, p={pa:.4f})")

        m4h, l4h, h4h, p4h, w4h, nh = paired_stats(ps_s5.loc[hard_subs, "R4"], ps_sp.loc[hard_subs, "R4"])
        mah, _, _, pah, _, _ = paired_stats(ps_s5.loc[hard_subs, "AUROC"], ps_sp.loc[hard_subs, "AUROC"])
        print(f"  Full-Reg vs SP (Hard 14)| DeltaR4={m4h:+.2f} [{l4h:+.2f}, {h4h:+.2f}] (W={w4h}/{nh}, p={p4h:.4f}) | DeltaAU={mah:+.4f} (p={pah:.4f})")

    print("\n--- [H3] APPLES-TO-APPLES M=3 TEMPORAL POOLING CHECK (T01b) ---")
    t01b = pd.read_csv(TAB / "T01b_paired_contrasts_holm_7776.csv")
    sp_m1 = t01b[(t01b["Baseline_Pooling"] == "M=1") & (t01b["Baseline"].str.contains("SpecParam"))].iloc[0]
    sp_m3 = t01b[(t01b["Baseline_Pooling"] == "M=3") & (t01b["Baseline"].str.contains("SpecParam"))].iloc[0]
    print(f"  GG(M=3) vs SP(M=1): DeltaR2={sp_m1['dR2_GG_minus_Base']:+.2f} (pH={sp_m1['p_holm_F1_R2']:.3f}) | DeltaR4={sp_m1['dR4_GG_minus_Base']:+.2f} (pH={sp_m1['p_holm_R4']:.3f}) | DeltaAU={sp_m1['dAU_GG_minus_Base']:+.3f} (pH={sp_m1['p_holm_F2_AU']:.3f})")
    print(f"  GG(M=3) vs SP(M=3): DeltaR2={sp_m3['dR2_GG_minus_Base']:+.2f} (pH={sp_m3['p_holm_F1_R2']:.3f}) | DeltaR4={sp_m3['dR4_GG_minus_Base']:+.2f} (pH={sp_m3['p_holm_R4']:.3f}) | DeltaAU={sp_m3['dAU_GG_minus_Base']:+.3f} (pH={sp_m3['p_holm_F2_AU']:.3f})")

    print("\n--- [H4] INTER-SUBJECT STABILITY (SD, MIN, P10, P25 OF R4 ACROSS 29 SUBJECTS) ---")
    for lbl, psm in [("GazeGraph (Canonical 77.76)", ps_gg), ("SpecParam (Real 5-seed)", ps_sp), ("GazeGraph (Full - Reg, 3s)", ps_s5)]:
        if psm is None: continue
        vals = psm["R4"].values
        print(f"  {lbl:28s} | Mean={vals.mean():5.2f}% | SD={vals.std(ddof=1):5.2f} pp | Min={vals.min():5.2f}% | P10={np.percentile(vals,10):5.2f}% | P25={np.percentile(vals,25):5.2f}%")


if __name__ == "__main__":
    main()
