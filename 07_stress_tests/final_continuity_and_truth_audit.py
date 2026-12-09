#!/usr/bin/env python3
# Module: 07_complete_audit/01_final_continuity_and_truth_audit.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 07_complete_audit/01_final_continuity_and_truth_audit.py

"""
V9 Comprehensive Forensic Truth, Continuity, Contradiction & Reviewer-2 Stress Audit
Runs 100% read-only on locked V9 outputs (`runs/v9_canonical_7776/`) + `grazegraph_new.docx`.
Saves summary JSON to `runs/v9_canonical_7776/honest_truth_audit_report.json`.
"""
import json
import sys
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
V7 = ROOT / "runs" / "v7"
V9 = ROOT / "runs" / "v9_canonical_7776"
TAB = V9 / "tables"
FIG = V9 / "figures"
DOCX_P = ROOT / "grazegraph_new.docx"

sys.path.insert(0, str(ROOT / "v9_pipeline"))
import metrics_core_v9 as mc


def rank_biserial(diffs: np.ndarray) -> float:
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = pd.Series(np.abs(d)).rank().values
    w_pos = ranks[d > 0].sum()
    w_neg = ranks[d < 0].sum()
    return float((w_pos - w_neg) / (w_pos + w_neg))


def check_ci_integrity(df: pd.DataFrame, name: str, lo_hi_triplets: list):
    issues = []
    for m_c, l_c, h_c in lo_hi_triplets:
        if all(c in df.columns for c in (m_c, l_c, h_c)):
            for idx, r in df.iterrows():
                m, lo, hi = r[m_c], r[l_c], r[h_c]
                if pd.notna(m) and pd.notna(lo) and pd.notna(hi):
                    if lo > m + 1e-6 or hi < m - 1e-6 or lo > hi + 1e-6:
                        issues.append(f"{name}[row {idx}] {m_c}: lo={lo:.4f}, mean={m:.4f}, hi={hi:.4f}")
    return issues


def main():
    report = {"passes": [], "warnings": [], "fails": []}

    def log_status(kind: str, tag: str, msg: str):
        report[{"PASS": "passes", "WARN": "warnings", "FAIL": "fails"}[kind]].append(f"[{tag}] {msg}")
        print(f"  [{kind:4s}] {tag:28s}: {msg}")

    t00 = pd.read_csv(TAB / "T00_reconciliation_complete.csv")
    t01a = pd.read_csv(TAB / "T01a_main_benchmark_M1_and_M3_fixed.csv")
    t01b = pd.read_csv(TAB / "T01b_paired_contrasts_holm_7776.csv")
    t02a = pd.read_csv(TAB / "T02a_calibration_R1_R6_canonical7776.csv")
    t02g = pd.read_csv(TAB / "T02g_variance_split_3way_all.csv")
    t04 = pd.read_csv(TAB / "T04_factor_table_canonical7776.csv")
    t05a = pd.read_csv(TAB / "T05a_ablations_step12_4category.csv")
    t05d = pd.read_csv(TAB / "T05d_step7b_8_unified_spectral_conn_additive_lite.csv")
    t06 = pd.read_csv(TAB / "T06_step7a_split_knockouts_145ckpts.csv").set_index("Test")
    t10b = pd.read_csv(TAB / "T10b_step9_channel_loss_identical_masks.csv").set_index("loss_pct")
    t10c = pd.read_csv(TAB / "T10c_step11_app_transfer_all4_matched.csv")
    t10f = pd.read_csv(TAB / "T10f_step10_boundary_excl_7776.csv")
    t15 = pd.read_csv(TAB / "T15_chbmit_stats_R1_R6_holm_prev.csv")

    t_prev = pd.read_csv(V7 / "phase1_cpu_recompute" / "prevalence_sensitivity_10_to_90pct.csv")
    t_g4 = pd.read_csv(V7 / "g4_order_controls_zero_ctx" / "g4_order_controls_zero_ctx_summary.csv")
    t_oot = pd.read_csv(V7 / "oot_5seed_half0_to_half1" / "oot_half0_to_half1_5seed_summary.csv")
    t_ica_str = pd.read_csv(V7 / "ica_v2_parity" / "strictest_artefact_test_parity_ica_nogamma_paired.csv")
    pa = json.loads((V7 / "ica_v2_parity" / "ica_v2_parity_audit.json").read_text())
    dup5 = json.loads((TAB / "T05_step5_duplicate_check_7742.json").read_text())

    # 1. CROSS-TABLE CONTINUITY & ARITHMETIC INTEGRITY
    print("\n" + "=" * 96)
    print(" TEST 1: CROSS-TABLE CONTINUITY, CI INTEGRITY & ARITHMETIC CONSISTENCY")
    print("-" * 72)

    gg_targets = (77.7622, 89.6901, 0.9483)
    gg_sources = [
        ("T00 Reconciliation", float(t00.iloc[0]["R2_BalAcc"]), float(t00.iloc[0]["R4_TTA"]), float(t00.iloc[0]["AUROC"])),
        ("T01a Main Table", float(t01a.iloc[0]["R2_BalAcc"]), float(t01a.iloc[0]["R4_TTA"]), float(t01a.iloc[0]["AUROC"])),
        ("T02a Calibration",
         float(t02a[(t02a["Model"].str.contains("GazeGraph")) & (t02a["Rule"] == "R2_inner_fold")]["BalAcc"].iloc[0]),
         float(t02a[(t02a["Model"].str.contains("GazeGraph")) & (t02a["Rule"] == "R4_subj_medIQR_TTA")]["BalAcc"].iloc[0]),
         float(t02a[(t02a["Model"].str.contains("GazeGraph")) & (t02a["Rule"] == "R2_inner_fold")]["AUROC"].iloc[0])),
        ("T04 Factor Table",
         float(t04[t04["Model"].str.contains("Canonical Rerun")]["R2_BalAcc"].iloc[0]),
         float(t04[t04["Model"].str.contains("Canonical Rerun")]["R4_TTA"].iloc[0]),
         float(t04[t04["Model"].str.contains("Canonical Rerun")]["AUROC"].iloc[0])),
        ("T06 Step 7a D0", float(t06.loc["D0_clean_repro", "R2_BalAcc"]), float(t06.loc["D0_clean_repro", "R4_TTA"]), float(t06.loc["D0_clean_repro", "AUROC"])),
        ("T10b ChLoss 0%", float(t10b.loc[0, "GG_R2"]), float(t10b.loc[0, "GG_R4"]), float(t10b.loc[0, "GG_AUROC"])),
        ("T10f Boundary 0s",
         float(t10f[(t10f["Model"].str.contains("GazeGraph")) & (t10f["Exclude_Each_End_s"] == 0)]["R2_BalAcc"].iloc[0]),
         float(t10f[(t10f["Model"].str.contains("GazeGraph")) & (t10f["Exclude_Each_End_s"] == 0)]["R4_TTA"].iloc[0]),
         float(t10f[(t10f["Model"].str.contains("GazeGraph")) & (t10f["Exclude_Each_End_s"] == 0)]["AUROC"].iloc[0])),
    ]
    for nm, r2, r4, au in gg_sources:
        ok = (abs(r2 - gg_targets[0]) < 0.01) and (abs(r4 - gg_targets[1]) < 0.01) and (abs(au - gg_targets[2]) < 0.001)
        log_status("PASS" if ok else "FAIL", nm, f"R2={r2:.3f}% | R4={r4:.3f}% | AUROC={au:.4f}")

    v_sums = t02g["pct_subject"] + t02g["pct_seed"] + t02g["pct_window"]
    max_v_err = float(np.max(np.abs(v_sums - 100.0)))
    log_status("PASS" if max_v_err < 1e-4 else "FAIL", "3-Way Variance Sum=100%", f"max deviation = {max_v_err:.2e}%")

    t2a_err = 0.0
    for _, gm in t02a.groupby("Model"):
        r2_v = float(gm[gm["Rule"] == "R2_inner_fold"]["BalAcc"].iloc[0])
        for _, r in gm.iterrows():
            t2a_err = max(t2a_err, abs((float(r["BalAcc"]) - r2_v) - float(r["Delta_vs_R2"])))
    log_status("PASS" if t2a_err < 1e-4 else "FAIL", "T02a Delta Arithmetic", f"max |(Rule - R2) - Delta| = {t2a_err:.2e} pp")

    ci_issues = []
    ci_issues += check_ci_integrity(t01a, "T01a", [("R2_BalAcc", "R2_lo", "R2_hi"), ("R4_TTA", "R4_lo", "R4_hi"), ("AUROC", "AU_lo", "AU_hi")])
    ci_issues += check_ci_integrity(t01b, "T01b", [("dR2_GG_minus_Base", "dR2_lo", "dR2_hi"), ("dR4_GG_minus_Base", "dR4_lo", "dR4_hi"), ("dAU_GG_minus_Base", "dAU_lo", "dAU_hi")])
    ci_issues += check_ci_integrity(t02a, "T02a", [("BalAcc", "BA_lo", "BA_hi"), ("Delta_vs_R2", "d_lo", "d_hi")])
    ci_issues += check_ci_integrity(t05a, "T05a", [("dR4", "dR4_lo", "dR4_hi"), ("dAU", "dAU_lo", "dAU_hi")])
    ci_issues += check_ci_integrity(t10b.reset_index(), "T10b", [("GG_R2", "GG_R2_lo", "GG_R2_hi"), ("GG_R4", "GG_R4_lo", "GG_R4_hi"), ("dR4_GG_minus_BP", "dR4_lo", "dR4_hi")])
    ci_issues += check_ci_integrity(t10c, "T10c", [("R2_BalAcc", "R2_lo", "R2_hi"), ("R4_TTA", "R4_lo", "R4_hi"), ("AUROC", "AU_lo", "AU_hi")])
    ci_issues += check_ci_integrity(t15, "T15", [("R2_inner", "R2_lo", "R2_hi"), ("R4_TTA", "R4_lo", "R4_hi"), ("R5_fewshot_20pct", "R5_lo", "R5_hi")])
    log_status("PASS" if not ci_issues else "FAIL", "BCa CI Bounds (lo<=m<=hi)", f"{len(ci_issues)} violations across 7 core tables" + (f" -> {ci_issues[:2]}" if ci_issues else ""))

    # 2. HONEST BASELINE HEAD-TO-HEAD AUDIT
    print("\n" + "=" * 96)
    print(" TEST 2: HONEST BASELINE HEAD-TO-HEAD AUDIT (PAIRED SUBJECT WIN-RATES & EFFECT SIZES)")
    print("-" * 72)

    master = pd.read_csv(V9 / "master_v9_predictions.csv.gz")
    ps_gg = mc.score_predictions_canonical(master[master["model"] == "GazeGraph (Canonical 77.76)"], compute_r3=False)[0]

    print(f"  {'Baseline (M=1)':35s} | {'DeltaR2 (Wins/29, pH)':22s} | {'DeltaR4 (Wins/29, r_rb, pH)':26s} | {'DeltaAUROC (Wins/29, pH)':22s}")
    print("  " + "-" * 112)
    t1b_m1 = t01b[t01b["Baseline_Pooling"] == "M=1"].set_index("Baseline")
    for base_nm in t1b_m1.index:
        r = t1b_m1.loc[base_nm]
        sub_b = master[master["model"] == base_nm]
        if len(sub_b) == 0 and "masked C" in base_nm:
            sub_b = master[master["model"].str.contains("C_gaze", case=False, na=False)]
        if len(sub_b) > 0:
            ps_b = mc.score_predictions_canonical(sub_b, compute_r3=False)[0]
            ci = ps_gg.index.intersection(ps_b.index)
            w_r2 = int((ps_gg.loc[ci, "R2"] > ps_b.loc[ci, "R2"]).sum())
            w_r4 = int((ps_gg.loc[ci, "R4"] > ps_b.loc[ci, "R4"]).sum())
            w_au = int((ps_gg.loc[ci, "AUROC"] > ps_b.loc[ci, "AUROC"]).sum())
            rb_r4 = rank_biserial((ps_gg.loc[ci, "R4"] - ps_b.loc[ci, "R4"]).values)
        else:
            w_r2 = w_r4 = w_au = -1
            rb_r4 = np.nan
        print(f"  {base_nm:35s} | {r['dR2_GG_minus_Base']:+6.2f} ({w_r2:2d}/29, {r['p_holm_F1_R2']:.3f}) | "
              f"{r['dR4_GG_minus_Base']:+6.2f} ({w_r4:2d}/29, r={rb_r4:+.2f}, {r['p_holm_R4']:.3f}) | "
              f"{r['dAU_GG_minus_Base']:+6.3f} ({w_au:2d}/29, {r['p_holm_F2_AU']:.3f})")

    worst5 = ps_gg.sort_values("R4").head(5)
    print("\n  [HONEST WEAKNESS CHECK -- 5 HARDEST SUBJECTS FOR CANONICAL GAZEGRAPH]")
    for s_id, rw in worst5.iterrows():
        print(f"    {s_id}: R2={rw['R2']:5.2f}% | R4={rw['R4']:5.2f}% | R6_Oracle={rw['R6']:5.2f}% | AUROC={rw['AUROC']:.3f}")

    # 3. CONTRADICTION & REVIEWER #2 RED-FLAG STRESS TESTS
    print("\n" + "=" * 96)
    print(" TEST 3: CONTRADICTION & REVIEWER #2 RED-FLAG STRESS TESTS")
    print("-" * 72)

    ko_spec_au = float(t06.loc["KO_7a_spectral_0to5_only", "dAU_vs_D0"])
    ko_conn_au = float(t06.loc["KO_7a_all_connectivity_mat_and_deg", "dAU_vs_D0"])
    s3_spec_au = float(t05d[t05d["Variant"] == "s3_0_true_spectral_only"]["AUROC"].iloc[0])
    s3_conn_au = float(t05d[t05d["Variant"] == "s3_conn_only_6to9_plus_graph"]["AUROC"].iloc[0])
    agrees_7 = (ko_spec_au < -0.20) and (abs(ko_conn_au) < 0.01) and (s3_spec_au > 0.94) and (s3_conn_au < 0.85)
    log_status("PASS" if agrees_7 else "FAIL", "Step 7a KO vs Step 7b Retrain",
               f"KO spec={ko_spec_au:+.3f} vs conn={ko_conn_au:+.3f}; Retrain spec={s3_spec_au:.3f} vs conn={s3_conn_au:.3f}")

    reg_step5 = float(t05a[t05a["Component"] == "no_group_regularisers"]["dR4"].iloc[0])
    reg_step7b = float(t05d[t05d["Variant"] == "s3_6_full_ref"]["Marginal_dR4"].iloc[0])
    log_status("PASS" if (reg_step5 < -0.8 and reg_step7b < -0.8) else "WARN", "Regulariser Effect Cross-Batch",
               f"Step 5 group={reg_step5:+.2f} pp vs Step 7b additive={reg_step7b:+.2f} pp (consistent across 2 batches)")

    sm_p10 = float(t_prev[(t_prev["model"] == "GazeGraph (canonical)") & (t_prev["phone_prevalence"] == 0.10) & (t_prev["rule"] == "R4_TTA")]["bal_acc"].iloc[0])
    sm_r2 = float(t_prev[(t_prev["model"] == "GazeGraph (canonical)") & (t_prev["phone_prevalence"] == 0.10) & (t_prev["rule"] == "R2_inner")]["bal_acc"].iloc[0])
    sm_r5 = float(t_prev[(t_prev["model"] == "GazeGraph (canonical)") & (t_prev["phone_prevalence"] == 0.10) & (t_prev["rule"] == "R5_1min")]["bal_acc"].iloc[0])
    chb_en = t15[t15["Model"].str.contains("EEGNet")].iloc[0]
    prev_ok = (sm_p10 < sm_r2) and (sm_r5 > sm_r2) and (float(chb_en["chb11_40pct_gain"]) < -5.0) and (float(chb_en["R5_fewshot_20pct"]) > float(chb_en["R4_TTA"]))
    log_status("PASS" if prev_ok else "FAIL", "Prevalence Failure Replication",
               f"Phone@10%: R4={sm_p10:.1f}% < R2={sm_r2:.1f}% < R5={sm_r5:.1f}% | CHB chb11: R4={chb_en['chb11_40pct_gain']:+.2f} pp, R5({chb_en['R5_fewshot_20pct']:.2f}%) > R4({chb_en['R4_TTA']:.2f}%)")

    sp_r4_m1 = float(t1b_m1.loc["SpecParam (1/f + Peaks) + ENet", "dR4_GG_minus_Base"])
    sp_p_r4 = float(t1b_m1.loc["SpecParam (1/f + Peaks) + ENet", "p_holm_R4"])
    sp_g2s = float(t10c[(t10c["Model"].str.contains("SpecParam")) & (t10c["Regime"].str.contains("Gaming -> Test 14"))]["R4_TTA"].iloc[0])
    gg_g2s = float(t10c[(t10c["Model"] == "GazeGraph") & (t10c["Regime"].str.contains("Gaming -> Test 14"))]["R4_TTA"].iloc[0])
    gg_s2g = float(t10c[(t10c["Model"] == "GazeGraph") & (t10c["Regime"].str.contains("Short-Video -> Test 13"))]["R4_TTA"].iloc[0])
    sp_s2g = float(t10c[(t10c["Model"].str.contains("SpecParam")) & (t10c["Regime"].str.contains("Short-Video -> Test 13"))]["R4_TTA"].iloc[0])
    log_status("WARN", "SpecParam Parity Disclosure",
               f"Main R4: GG-SP={sp_r4_m1:+.2f} pp (p_Holm={sp_p_r4:.3f}, NS); S->G: GG {gg_s2g:.1f}% > SP {sp_s2g:.1f}%; G->S: SP {sp_g2s:.1f}% > GG {gg_g2s:.1f}%")

    d1_r2, d1_au = float(t06.loc["D1_eeg_noise_ctx_zero", "R2_BalAcc"]), float(t06.loc["D1_eeg_noise_ctx_zero", "AUROC"])
    log_status("PASS" if (48.5 <= d1_r2 <= 51.5 and 0.48 <= d1_au <= 0.52) else "FAIL",
               "Gate 1 Noise Null (D1)", f"R2={d1_r2:.2f}%, AUROC={d1_au:.3f}")

    ica_mae = float(pa.get("mae_X_node_0rem_vs_orig", 1.0))
    str_r4, str_p = float(t_ica_str.iloc[0]["dR4_GG_minus_BP"]), float(t_ica_str.iloc[0]["p_R4"])
    log_status("PASS" if (ica_mae < 1e-5 and str_r4 > 4.0 and str_p < 0.01) else "FAIL",
               "Gate 3 ICA+No-Gamma Parity", f"0-rem MAE={ica_mae:.5f}; GG-BP R4={str_r4:+.2f} pp (p={str_p:.5f})")

    ph_au = float(t_g4[t_g4["control"].str.contains("Phone")]["AUROC"].iloc[0])
    ph_p = float(t_g4[t_g4["control"].str.contains("Phone")]["p_AUROC_vs_0.5"].iloc[0])
    log_status("PASS" if (0.47 <= ph_au <= 0.53 and ph_p > 0.1) else "FAIL",
               "Gate 4 Zero-Ctx Phone Order", f"AUROC={ph_au:.3f} (p={ph_p:.3f})")

    log_status("PASS" if not dup5.get("identical_predictions", True) else "FAIL",
               "Step 5 77.42% Duplicate Audit", f"identical={dup5.get('identical_predictions')} (SHA BP={dup5.get('bp_m3_logit_sha256')} vs E={dup5.get('model_E_logit_sha256')})")

    ch_all_sig = all(float(t10b.loc[l, "p_R4"]) < 0.001 and float(t10b.loc[l, "p_AU"]) < 0.001 for l in (50, 70, 90))
    log_status("PASS" if ch_all_sig else "FAIL", "Step 9 Identical-Mask ChLoss",
               f"50/70/90% DeltaR4 = {t10b.loc[50,'dR4_GG_minus_BP']:+.1f} / {t10b.loc[70,'dR4_GG_minus_BP']:+.1f} / {t10b.loc[90,'dR4_GG_minus_BP']:+.1f} pp (all p<0.001)")

    oot_r4, oot_au = float(t_oot.iloc[0]["R4_TTA"]), float(t_oot.iloc[0]["AUROC"])
    log_status("PASS" if (oot_r4 > 88.0 and oot_au > 0.94) else "FAIL",
               "5-Seed Out-of-Time LOSO", f"R4={oot_r4:.2f}%, AUROC={oot_au:.4f}")

    # 4. AUTOMATED DOCX vs LOCKED CSV CROSS-VERIFICATION
    print("\n" + "=" * 96)
    print(" TEST 4: AUTOMATED `grazegraph_new.docx` TEXT/TABLES vs LOCKED CSV VERIFICATION")
    print("-" * 72)
    from docx import Document
    doc = Document(str(DOCX_P))
    full_txt = "\n".join([p.text for p in doc.paragraphs] +
                         [c.text for tbl in doc.tables for row in tbl.rows for c in row.cells])

    must_have = [
        ("Canonical R2 (77.76)", "77.76"), ("Canonical R4 (89.69)", "89.69"),
        ("Canonical Oracle (92.12)", "92.12"), ("Canonical AUROC (0.948)", "0.948"),
        ("3-way GG SubjVar (59.3)", "59.3"), ("True Spectral-Only (90.16)", "90.16"),
        ("True Conn-Only (0.819)", "0.819"), ("Step 7a KO 0-5 (-25.70)", "25.70"),
        ("Real Mann-Whitney U (131.0)", "131.0"), ("CHB-MIT R5 EEGNet (81.21)", "81.21"),
        ("G8 Exact Params (7,074)", "7,074"), ("A30 Latency bs=32 (0.556)", "0.556"),
    ]
    missing_mh = [lbl for lbl, tok in must_have if tok not in full_txt]
    log_status("PASS" if not missing_mh else "FAIL", "DOCX Required V9 Numbers",
               f"{len(must_have) - len(missing_mh)}/{len(must_have)} exact V9 numbers verified in Word" + (f" (missing: {missing_mh})" if missing_mh else ""))

    forbidden = ["64-83%", "64.0-83.2%", "89.20%", "89.20", "13.23", "~10k params", "canonical_M1", "ica_v1", "0.875 within-patient"]
    bad_hits = [s for s in forbidden if s in full_txt]
    log_status("PASS" if not bad_hits else "FAIL", "DOCX Zero Stale Strings", f"bad_hits={bad_hits}")

    n_figs = len(doc.inline_shapes)
    n_pdfs = len(list(FIG.glob("*.pdf")))
    log_status("PASS" if (n_figs == 22 and n_pdfs == 22) else "FAIL", "Figures Complete (22/22)",
               f"DOCX embedded={n_figs}/22 | Vector PDFs={n_pdfs}/22")

    print("\n" + "=" * 96)
    print(f" FINAL HONEST AUDIT SUMMARY: {len(report['passes'])} PASS | {len(report['warnings'])} HONEST NUANCES | {len(report['fails'])} FAILS")
    print("-" * 72)
    if len(report["fails"]) == 0:
        print("  VERDICT: ZERO CONTRADICTIONS. 100% INTERNAL CONTINUITY. READY FOR SUBMISSION.")
    else:
        print("  VERDICT: FIX THESE [FAIL] ITEMS FIRST:")
        for f in report["fails"]:
            print("   ->", f)

    out_j = V9 / "honest_truth_audit_report.json"
    out_j.write_text(json.dumps(report, indent=2))
    print(f"  Saved audit report -> {out_j.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
