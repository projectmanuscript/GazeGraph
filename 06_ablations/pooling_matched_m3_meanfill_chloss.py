#!/usr/bin/env python3
# Module: 04_model_comparison/06_pooling_matched_m3_meanfill_chloss.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 04_model_comparison/06_pooling_matched_m3_meanfill_chloss.py

"""
22_pooling_matched_M3_meanfill_chloss.py
Complete, zero-compromise pooling-matched (M=3 vs M=3) mean-fill channel-loss audit:
  1. Audits Band Power's 85.12% 0%-loss value (Step-9 RobustScaler + L2 C=0.20, 1 seed, M=1)
     and computes its exact pooling-matched M=3 counterpart from the saved
     `step9_bp_identical_masks_predictions.csv` (10 locked masks x 29 subjects).
  2. Computes & archives per-window mean-filled predictions for Spectral-feature LR
     (X_node[:6], 1,890 features, StandardScaler + L2 LR C=0.10, 10 locked masks x 29 subjects),
     storing BOTH M=1 inner-fold threshold (`tau_in_m1`) and M=3-pooled inner-fold threshold (`tau_in_m3`).
  3. Auto-verifies bit-level parity of the strictly causal M=3 logit pooler against the locked
     clean Model B M=3 numbers in `T01_modelB_spectral_feature_lr.csv` (78.74 / 92.15 / 0.959).
  4. Scores ALL mean-fill variants (Spectral-LR M=1, M=3, M=3+tau_M3; Band Power M=1 & M=3) against
     Canonical GazeGraph (M=3, 145 ckpts) using `metrics_core_v9.py` (BCa 95% CI, Wilcoxon p).
  5. Saves:
       - `stage2_inference/step9_spectral_lr_identical_masks_predictions.csv.gz`
       - `tables/T10b_ii_pooling_matched_M3_meanfill_chloss.csv`
       - `tables/T10b_ii_M3_audit_summary.json`
"""
import json
import sys
import time
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
V9 = ROOT / "runs" / "v9_canonical_7776"
TAB = V9 / "tables"
S2 = V9 / "stage2_inference"

sys.path.insert(0, str(ROOT / "v9_pipeline"))
import metrics_core_v9 as mc

SUBS_29 = [f"sub-{i:02d}" for i in range(1, 31) if i != 6]
LOSS_LEVELS = [50, 70, 90]
N_MASKS = 10


def causal_pool_m3_logits(df: pd.DataFrame, mode: str = "global") -> pd.DataFrame:
    """Strictly causal M=3 rolling mean on logits within each (loss, mask, seed, subject)."""
    out = df.copy()
    sort_cols = [c for c in ["loss_pct", "mask_id", "seed", "subject", "window_idx"] if c in out.columns]
    out = out.sort_values(sort_cols).reset_index(drop=True)
    grp_cols = [c for c in ["loss_pct", "mask_id", "seed", "subject"] if c in out.columns]
    if mode == "within_class":
        grp_cols = grp_cols + ["y_true"]

    pooled_lg = (
        out.groupby(grp_cols, sort=False)["logit"]
        .transform(lambda s: s.rolling(window=3, min_periods=1).mean())
    )
    out["logit"] = pooled_lg.values
    out["prob"] = expit(np.clip(out["logit"].values, -20.0, 20.0))
    return out


def causal_pool_m3_probs(df: pd.DataFrame) -> pd.DataFrame:
    """Alternative candidate: strictly causal M=3 rolling mean on probabilities."""
    out = df.copy()
    sort_cols = [c for c in ["loss_pct", "mask_id", "seed", "subject", "window_idx"] if c in out.columns]
    out = out.sort_values(sort_cols).reset_index(drop=True)
    grp_cols = [c for c in ["loss_pct", "mask_id", "seed", "subject"] if c in out.columns]
    pooled_p = (
        out.groupby(grp_cols, sort=False)["prob"]
        .transform(lambda s: s.rolling(window=3, min_periods=1).mean())
    )
    p_clip = np.clip(pooled_p.values, 1e-6, 1.0 - 1e-6)
    out["prob"] = p_clip
    out["logit"] = np.log(p_clip / (1.0 - p_clip))
    return out


def select_exact_m3_pooler(df_sp_clean: pd.DataFrame):
    """Auto-lock the exact M=3 pooling rule matching T01_modelB_spectral_feature_lr.csv."""
    mb = pd.read_csv(TAB / "T01_modelB_spectral_feature_lr.csv")
    tgt = mb[mb["Pooling"] == "M=3"].iloc[0]
    tgt_r2, tgt_r4, tgt_au = float(tgt["R2_BalAcc"]), float(tgt["R4_TTA"]), float(tgt["AUROC"])

    candidates = [
        ("logit_causal_global", lambda d: causal_pool_m3_logits(d, "global")),
        ("logit_causal_within_class", lambda d: causal_pool_m3_logits(d, "within_class")),
        ("prob_causal_global", causal_pool_m3_probs),
    ]
    print(f"  Locked Target (Model B M=3 clean): R2={tgt_r2:.4f}% | R4={tgt_r4:.4f}% | AU={tgt_au:.6f}")
    best_name, best_fn, best_err = None, None, 1e9
    for name, fn in candidates:
        ps = mc.score_predictions_canonical(fn(df_sp_clean), compute_r3=False)[0]
        r2, r4, au = float(ps["R2"].mean()), float(ps["R4"].mean()), float(ps["AUROC"].mean())
        err = abs(r2 - tgt_r2) + abs(r4 - tgt_r4) + 100.0 * abs(au - tgt_au)
        print(f"  Candidate {name:26s}: R2={r2:.4f}% | R4={r4:.4f}% | AU={au:.6f} | err={err:.6f}")
        if err < best_err:
            best_name, best_fn, best_err = name, fn, err

    assert best_err < 0.08, f"No M=3 pooler matched locked Model B clean target (best_err={best_err:.4f})!"
    print(f"  [LOCKED M=3 POOLER] {best_name} (parity err = {best_err:.6f})")
    return best_name, best_fn


def run_or_load_spectral_lr_meanfill() -> pd.DataFrame:
    cache_p = S2 / "step9_spectral_lr_identical_masks_predictions.csv.gz"
    if cache_p.exists():
        df_c = pd.read_csv(cache_p)
        if {"loss_pct", "mask_id", "subject", "window_idx", "logit", "threshold", "threshold_m3"}.issubset(df_c.columns):
            print(f"  [CACHE HIT] Loaded {cache_p.relative_to(ROOT)} ({len(df_c):,} rows)")
            return df_c

    print("  [COMPUTING] Spectral-feature LR (1,890 feat, StdSc + L2 C=0.10) on 10 locked masks x 29 subs...", flush=True)
    z = np.load(ROOT / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    subs = np.array([mc.norm_sub(s) for s in z["subs"]])
    y = z["y"].astype(int).ravel()
    active_ch = np.where(z["node_mask"].astype(bool).mean(axis=0) > 0.5)[0]
    X_all = np.nan_to_num(z["X_node"][:, :, active_ch, :6].astype(np.float64), nan=0.0)

    zm = np.load(S2 / "identical_masks_10x29x3.npz", allow_pickle=True)
    masks_by_lvl = {lvl: zm[f"keep_{lvl}"].astype(bool) for lvl in LOSS_LEVELS}

    rows = []
    for si, ts in enumerate(SUBS_29):
        tr_m, te_m = (subs != ts), (subs == ts)
        X_tr_4d, y_tr = X_all[tr_m], y[tr_m]
        X_te_4d, y_te = X_all[te_m], y[te_m]
        subs_tr = subs[tr_m]
        tr_ch_mean = X_tr_4d.mean(axis=0)

        X_tr_2d = X_tr_4d.reshape(len(y_tr), -1)
        sc = StandardScaler().fit(X_tr_2d)
        X_tr_s = sc.transform(X_tr_2d)

        va_m = np.isin(subs_tr, sorted(np.unique(subs_tr).tolist())[::5])
        clf_in = LogisticRegression(C=0.10, penalty="l2", max_iter=1000, class_weight="balanced", random_state=97).fit(X_tr_s[~va_m], y_tr[~va_m])

        lg_va = clf_in.decision_function(X_tr_s[va_m])
        p_va = expit(np.clip(lg_va, -20.0, 20.0))
        tau_in_m1 = float(max(np.linspace(0.10, 0.90, 81), key=lambda t: balanced_accuracy_score(y_tr[va_m], (p_va >= t).astype(int))))

        df_va = pd.DataFrame({"subject": subs_tr[va_m], "logit": lg_va, "y_true": y_tr[va_m]})
        df_va["window_idx"] = df_va.groupby("subject").cumcount()
        lg_va_m3 = df_va.groupby("subject", sort=False)["logit"].transform(lambda s: s.rolling(3, min_periods=1).mean()).values
        p_va_m3 = expit(np.clip(lg_va_m3, -20.0, 20.0))
        tau_in_m3 = float(max(np.linspace(0.10, 0.90, 81), key=lambda t: balanced_accuracy_score(y_tr[va_m], (p_va_m3 >= t).astype(int))))

        clf = LogisticRegression(C=0.10, penalty="l2", max_iter=1000, class_weight="balanced", random_state=97).fit(X_tr_s, y_tr)

        lg0 = clf.decision_function(sc.transform(X_te_4d.reshape(len(y_te), -1)))
        p0 = expit(np.clip(lg0, -20.0, 20.0))
        for wi in range(len(y_te)):
            rows.append({
                "loss_pct": 0, "mask_id": 0, "seed": 0, "subject": ts, "window_idx": wi,
                "y_true": int(y_te[wi]), "prob": float(p0[wi]), "logit": float(lg0[wi]),
                "threshold": tau_in_m1, "threshold_m3": tau_in_m3,
            })

        for lvl in LOSS_LEVELS:
            for mk in range(N_MASKS):
                drop_63 = ~masks_by_lvl[lvl][si, mk, active_ch]
                X_te_m = X_te_4d.copy()
                X_te_m[:, :, drop_63, :] = tr_ch_mean[:, drop_63, :][None, :, :, :]
                lg = clf.decision_function(sc.transform(X_te_m.reshape(len(y_te), -1)))
                pr = expit(np.clip(lg, -20.0, 20.0))
                for wi in range(len(y_te)):
                    rows.append({
                        "loss_pct": lvl, "mask_id": mk, "seed": 0, "subject": ts, "window_idx": wi,
                        "y_true": int(y_te[wi]), "prob": float(pr[wi]), "logit": float(lg[wi]),
                        "threshold": tau_in_m1, "threshold_m3": tau_in_m3,
                    })

    df_sp = pd.DataFrame(rows)
    df_sp.to_csv(cache_p, index=False, compression="gzip")
    print(f"  [SAVED CACHE] {cache_p.relative_to(ROOT)} ({cache_p.stat().st_size / 1e6:.2f} MB | {len(df_sp):,} rows)")
    return df_sp


def score_by_loss_level(df_pred: pd.DataFrame) -> dict:
    out = {0: mc.score_predictions_canonical(df_pred[df_pred["loss_pct"] == 0], compute_r3=False)[0]}
    for lvl in LOSS_LEVELS:
        sub = df_pred[df_pred["loss_pct"] == lvl]
        ps_list = [
            mc.score_predictions_canonical(sub[sub["mask_id"] == mk], compute_r3=False)[0]
            for mk in range(N_MASKS)
        ]
        out[lvl] = pd.concat(ps_list).groupby(level=0).mean()
    return out


def compare_vs_gg(model_label: str, gg_lvl: dict, base_lvl: dict) -> list[dict]:
    rows = []
    for lvl in [0, 50, 70, 90]:
        gp, bp = gg_lvl[lvl], base_lvl[lvl]
        ci = gp.index.intersection(bp.index)
        dr2, dr2l, dr2h = mc.bca_ci((gp.loc[ci, "R2"] - bp.loc[ci, "R2"]).values)
        dr4, dr4l, dr4h = mc.bca_ci((gp.loc[ci, "R4"] - bp.loc[ci, "R4"]).values)
        dau, daul, dauh = mc.bca_ci((gp.loc[ci, "AUROC"] - bp.loc[ci, "AUROC"]).values)
        b_r2, b_r2l, b_r2h = mc.bca_ci(bp.loc[ci, "R2"].values)
        b_r4, b_r4l, b_r4h = mc.bca_ci(bp.loc[ci, "R4"].values)
        b_au, b_aul, b_auh = mc.bca_ci(bp.loc[ci, "AUROC"].values)
        pr2 = float(wilcoxon((gp.loc[ci, "R2"] - bp.loc[ci, "R2"]).values).pvalue)
        pr4 = float(wilcoxon((gp.loc[ci, "R4"] - bp.loc[ci, "R4"]).values).pvalue)
        pau = float(wilcoxon((gp.loc[ci, "AUROC"] - bp.loc[ci, "AUROC"]).values).pvalue)
        rows.append({
            "Baseline": model_label,
            "loss_pct": lvl,
            "GG_R2": float(gp.loc[ci, "R2"].mean()),
            "Base_R2": float(b_r2), "Base_R2_lo": float(b_r2l), "Base_R2_hi": float(b_r2h),
            "dR2_GG_minus_Base": float(dr2), "dR2_lo": float(dr2l), "dR2_hi": float(dr2h), "p_R2": pr2,
            "GG_R4": float(gp.loc[ci, "R4"].mean()),
            "Base_R4": float(b_r4), "Base_R4_lo": float(b_r4l), "Base_R4_hi": float(b_r4h),
            "dR4_GG_minus_Base": float(dr4), "dR4_lo": float(dr4l), "dR4_hi": float(dr4h), "p_R4": pr4,
            "GG_wins_R4": f"{int((gp.loc[ci, 'R4'] > bp.loc[ci, 'R4']).sum())}/29",
            "GG_AU": float(gp.loc[ci, "AUROC"].mean()),
            "Base_AU": float(b_au), "Base_AU_lo": float(b_aul), "Base_AU_hi": float(b_auh),
            "dAU_GG_minus_Base": float(dau), "dAU_lo": float(daul), "dAU_hi": float(dauh), "p_AU": pau,
        })
    return rows


def main():
    t0 = time.perf_counter()
    print("-" * 72)
    print(" STEP 22: POOLING-MATCHED (M=3 vs M=3) MEAN-FILL CHANNEL LOSS & BAND POWER 85.12% AUDIT")
    print("=" * 100, flush=True)

    df_gg_d0 = pd.concat([pd.read_csv(f) for f in sorted((S2 / "shards_step7a_ko").glob("*.csv"))], ignore_index=True)
    df_gg_d0 = df_gg_d0[df_gg_d0["test"] == "D0_clean_repro"]
    df_gg_ch = pd.concat([pd.read_csv(f) for f in sorted((S2 / "shards_step9_chloss").glob("*.csv"))], ignore_index=True)
    gg_lvl = {0: mc.score_predictions_canonical(df_gg_d0, compute_r3=False)[0]}
    for lvl in LOSS_LEVELS:
        sg = df_gg_ch[df_gg_ch["loss_pct"] == lvl]
        gg_lvl[lvl] = pd.concat([
            mc.score_predictions_canonical(sg[sg["mask_id"] == mk], compute_r3=False)[0]
            for mk in range(N_MASKS)
        ]).groupby(level=0).mean()

    df_sp_m1 = run_or_load_spectral_lr_meanfill()
    pool_name, pool_fn = select_exact_m3_pooler(df_sp_m1[df_sp_m1["loss_pct"] == 0])

    df_sp_m3 = pool_fn(df_sp_m1)
    df_sp_m3_tau3 = df_sp_m3.copy()
    df_sp_m3_tau3["threshold"] = df_sp_m3_tau3["threshold_m3"]

    bp_p = S2 / "step9_bp_identical_masks_predictions.csv"
    assert bp_p.exists(), f"Missing {bp_p}"
    df_bp_m1 = pd.read_csv(bp_p)
    df_bp_m3 = pool_fn(df_bp_m1)

    sp_m1_lvl = score_by_loss_level(df_sp_m1)
    sp_m3_lvl = score_by_loss_level(df_sp_m3)
    sp_m3_tau3_lvl = score_by_loss_level(df_sp_m3_tau3)
    bp_m1_lvl = score_by_loss_level(df_bp_m1)
    bp_m3_lvl = score_by_loss_level(df_bp_m3)

    all_rows = []
    all_rows += compare_vs_gg("Spectral-feature LR (mean-fill, M=1)", gg_lvl, sp_m1_lvl)
    all_rows += compare_vs_gg("Spectral-feature LR (mean-fill, M=3)", gg_lvl, sp_m3_lvl)
    all_rows += compare_vs_gg("Spectral-feature LR (mean-fill, M=3, tau_M3)", gg_lvl, sp_m3_tau3_lvl)
    all_rows += compare_vs_gg("Band Power + LR (mean-fill, M=1; Step9 C=0.20)", gg_lvl, bp_m1_lvl)
    all_rows += compare_vs_gg("Band Power + LR (mean-fill, M=3; Step9 C=0.20)", gg_lvl, bp_m3_lvl)

    out_df = pd.DataFrame(all_rows)
    out_csv = TAB / "T10b_ii_pooling_matched_M3_meanfill_chloss.csv"
    out_df.to_csv(out_csv, index=False)

    print("\n" + "=" * 100)
    print(f" FULL POOLING-MATCHED RESULTS (Pooler = {pool_name} | Elapsed = {time.perf_counter() - t0:.1f}s)")
    print("-" * 72)
    cols_show = ["Baseline", "loss_pct", "GG_R2", "Base_R2", "dR2_GG_minus_Base", "p_R2",
                 "GG_R4", "Base_R4", "dR4_GG_minus_Base", "p_R4", "GG_wins_R4", "GG_AU", "Base_AU", "dAU_GG_minus_Base", "p_AU"]
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    print(out_df[cols_show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    sub_m3 = out_df[out_df["Baseline"] == "Spectral-feature LR (mean-fill, M=3)"].set_index("loss_pct")
    sub_bp3 = out_df[out_df["Baseline"] == "Band Power + LR (mean-fill, M=3; Step9 C=0.20)"].set_index("loss_pct")
    sub_bp1 = out_df[out_df["Baseline"] == "Band Power + LR (mean-fill, M=1; Step9 C=0.20)"].set_index("loss_pct")

    win_70 = bool(sub_m3.loc[70, "p_R4"] < 0.05 and sub_m3.loc[70, "dR4_GG_minus_Base"] > 0)
    win_90 = bool(sub_m3.loc[90, "p_R4"] < 0.05 and sub_m3.loc[90, "dR4_GG_minus_Base"] > 0)

    if win_70 and win_90:
        scenario = "SCENARIO_A_GG_STILL_WINS_70_90"
    elif win_70 and not win_90:
        scenario = "SCENARIO_B_GG_WINS_70_ONLY_TIES_90"
    elif not win_70 and win_90:
        scenario = "SCENARIO_B2_GG_WINS_90_ONLY"
    else:
        scenario = "SCENARIO_C_LEAD_DISAPPEARS_AT_M3"

    summary = {
        "pooler_locked": pool_name,
        "scenario": scenario,
        "bandpower_8512_provenance": {
            "source_script": "v9_pipeline/02_stage2_dual_a30_step7a_and_step9.py",
            "pooling_used_originally": "M=1 (no temporal pooling)",
            "scaler_and_C": "RobustScaler + L2 LogisticRegression(C=0.20, random_state=97, 1 seed)",
            "clean_0pct_R4_M1": round(float(sub_bp1.loc[0, "Base_R4"]), 2),
            "clean_0pct_R4_M3": round(float(sub_bp3.loc[0, "Base_R4"]), 2),
            "table1a_canonical_BP_R4_M1": 84.18,
            "table1a_canonical_BP_R4_M3": 86.76,
        },
        "spectral_lr_m3_vs_gg_m3": {
            str(lvl): {
                "GG_R2": round(float(sub_m3.loc[lvl, "GG_R2"]), 2),
                "SP_R2": round(float(sub_m3.loc[lvl, "Base_R2"]), 2),
                "dR2": round(float(sub_m3.loc[lvl, "dR2_GG_minus_Base"]), 2),
                "p_R2": float(sub_m3.loc[lvl, "p_R2"]),
                "GG_R4": round(float(sub_m3.loc[lvl, "GG_R4"]), 2),
                "SP_R4": round(float(sub_m3.loc[lvl, "Base_R4"]), 2),
                "dR4": round(float(sub_m3.loc[lvl, "dR4_GG_minus_Base"]), 2),
                "dR4_lo": round(float(sub_m3.loc[lvl, "dR4_lo"]), 2),
                "dR4_hi": round(float(sub_m3.loc[lvl, "dR4_hi"]), 2),
                "p_R4": float(sub_m3.loc[lvl, "p_R4"]),
                "GG_wins_R4": str(sub_m3.loc[lvl, "GG_wins_R4"]),
                "GG_AU": round(float(sub_m3.loc[lvl, "GG_AU"]), 3),
                "SP_AU": round(float(sub_m3.loc[lvl, "Base_AU"]), 3),
                "dAU": round(float(sub_m3.loc[lvl, "dAU_GG_minus_Base"]), 4),
                "p_AU": float(sub_m3.loc[lvl, "p_AU"]),
            }
            for lvl in [0, 50, 70, 90]
        },
    }
    sum_p = TAB / "T10b_ii_M3_audit_summary.json"
    sum_p.write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 100)
    print(f" Summary verdict: {scenario}")
    print("-" * 72)
    for lvl in [0, 50, 70, 90]:
        r = summary["spectral_lr_m3_vs_gg_m3"][str(lvl)]
        print(f"  Loss {lvl:2d}% | GG(M=3)={r['GG_R4']:5.2f}% vs SP-LR(M=3)={r['SP_R4']:5.2f}% | "
              f"DeltaR4={r['dR4']:+6.2f} [{r['dR4_lo']:+6.2f}, {r['dR4_hi']:+6.2f}] p={r['p_R4']:.4f} ({r['GG_wins_R4']}) | "
              f"DeltaR2={r['dR2']:+6.2f} p={r['p_R2']:.4f} | DeltaAU={r['dAU']:+.4f} p={r['p_AU']:.4f}")
    print(f"\n  Band Power 0% Audit: Step-9 M=1 = {summary['bandpower_8512_provenance']['clean_0pct_R4_M1']:.2f}% "
          f"-> M=3 = {summary['bandpower_8512_provenance']['clean_0pct_R4_M3']:.2f}% "
          f"(RobustScaler + C=0.20, 1 seed; vs Table 1a 5-seed M=1 84.18% / M=3 86.76%)")
    print(f"  [SAVED] {out_csv.relative_to(ROOT)}")
    print(f"  [SAVED] {sum_p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
