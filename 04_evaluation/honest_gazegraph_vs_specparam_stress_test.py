#!/usr/bin/env python3
# Module: 04_model_comparison/02_honest_gazegraph_vs_specparam_stress_test.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 04_model_comparison/02_honest_gazegraph_vs_specparam_stress_test.py

"""
V9 Honest Justification Stress Test: GazeGraph vs. Closest Competitor (Real SpecParam)
100% read-only on locked V9 files (zero overwrites). Evaluates:
  1. Clean LOSO head-to-head: Mean/Median R4, Tail-Risk (Worst-5 & Worst-10 subjects), R4 Brier & ECE
  2. Identical-Mask Channel Loss (0%, 50%, 70%, 90%; exact locked 10 masks/subject from Step 9)
     comparing Canonical GazeGraph (145 ckpts) vs Real SpecParam (X_node[:6] + StdSc + LR C=0.10)
  3. 100%-Parity ICA + Gamma-Free cache (auto-detected if npz exists on disk)
Saves results to `runs/v9_canonical_7776/tables/T17_honest_gg_vs_specparam_chloss.csv`.
"""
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
from sklearn.metrics import balanced_accuracy_score, brier_score_loss
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
V7 = ROOT / "runs" / "v7"
V9 = ROOT / "runs" / "v9_canonical_7776"
TAB = V9 / "tables"
S2 = V9 / "stage2_inference"

sys.path.insert(0, str(ROOT / "v9_pipeline"))
import metrics_core_v9 as mc

SUBS_29 = [f"sub-{i:02d}" for i in range(1, 31) if i != 6]
LOSS_LEVELS = [50, 70, 90]
N_MASKS = 10


def run_specparam_on_identical_masks(data_orig: dict, masks_by_lvl: dict) -> pd.DataFrame:
    subs = np.array([mc.norm_sub(s) for s in data_orig["subs"]])
    y = data_orig["y"].astype(int).ravel()
    active_ch = np.where(data_orig["node_mask"].astype(bool).mean(axis=0) > 0.5)[0]
    X_all = np.nan_to_num(data_orig["X_node"][:, :, active_ch, :6].astype(np.float64), nan=0.0)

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
        p_va = clf_in.predict_proba(X_tr_s[va_m])[:, 1]
        tau_in = max(np.linspace(0.10, 0.90, 81), key=lambda t: balanced_accuracy_score(y_tr[va_m], (p_va >= t).astype(int)))
        clf = LogisticRegression(C=0.10, penalty="l2", max_iter=1000, class_weight="balanced", random_state=97).fit(X_tr_s, y_tr)

        lg0 = clf.decision_function(sc.transform(X_te_4d.reshape(len(y_te), -1)))
        p0 = expit(np.clip(lg0, -20.0, 20.0))
        for wi in range(len(y_te)):
            rows.append({"loss_pct": 0, "mask_id": 0, "seed": 0, "subject": ts, "window_idx": wi,
                         "y_true": int(y_te[wi]), "prob": float(p0[wi]), "logit": float(lg0[wi]), "threshold": float(tau_in)})

        for lvl in LOSS_LEVELS:
            for mk in range(N_MASKS):
                drop_63 = ~masks_by_lvl[lvl][si, mk, active_ch]
                X_te_m = X_te_4d.copy()
                X_te_m[:, :, drop_63, :] = tr_ch_mean[:, drop_63, :][None, :, :, :]
                lg = clf.decision_function(sc.transform(X_te_m.reshape(len(y_te), -1)))
                pr = expit(np.clip(lg, -20.0, 20.0))
                for wi in range(len(y_te)):
                    rows.append({"loss_pct": lvl, "mask_id": mk, "seed": 0, "subject": ts, "window_idx": wi,
                                 "y_true": int(y_te[wi]), "prob": float(pr[wi]), "logit": float(lg[wi]), "threshold": float(tau_in)})
    return pd.DataFrame(rows)


def main():
    t0 = time.perf_counter()
    print("-" * 72)
    print(" HONEST JUSTIFICATION AUDIT: GAZEGRAPH vs. REAL SPECPARAM (CLOSEST COMPETITOR)")
    print("=" * 94, flush=True)

    master = pd.read_csv(V9 / "master_v9_predictions.csv.gz")
    ps_gg, _, dm_gg, _, _ = mc.score_predictions_canonical(master[master["model"] == "GazeGraph (Canonical 77.76)"], compute_r3=False)
    ps_sp, _, dm_sp, _, _ = mc.score_predictions_canonical(master[master["model"] == "SpecParam (1/f + Peaks) + ENet"], compute_r3=False)
    ps_bp, _, dm_bp, _, _ = mc.score_predictions_canonical(master[master["model"] == "Band power + LR"], compute_r3=False)
    ps_en, _, dm_en, _, _ = mc.score_predictions_canonical(master[master["model"] == "EEGNet"], compute_r3=False)

    print("\n--- [1] CLEAN LOSO: TAIL-RISK (WORST-5 / WORST-10 SUBJECTS) & R4 CALIBRATION ---")
    cal_rows = []
    for nm, ps_m, dm_m in [("GazeGraph (77.76)", ps_gg, dm_gg), ("SpecParam (Real)", ps_sp, dm_sp),
                           ("Band Power + LR", ps_bp, dm_bp), ("EEGNet", ps_en, dm_en)]:
        r4_s = np.sort(ps_m["R4"].values)
        au_s = np.sort(ps_m["AUROC"].values)
        cal_rows.append({
            "Model": nm, "Mean_R4": ps_m["R4"].mean(), "Median_R4": np.median(r4_s),
            "Worst5_R4": r4_s[:5].mean(), "Worst10_R4": r4_s[:10].mean(),
            "Subs_>=90pct": int((ps_m["R4"].values >= 90.0).sum()),
            "Subs_<70pct": int((ps_m["R4"].values < 70.0).sum()),
            "Mean_AUROC": ps_m["AUROC"].mean(), "Worst5_AUROC": au_s[:5].mean(),
            "R4_Brier": brier_score_loss(dm_m["y_true"].values, np.clip(dm_m["prob_r4"].values, 0, 1)),
            "R4_ECE": mc.compute_ece(dm_m["y_true"].values, dm_m["prob_r4"].values, 10),
        })
    print(pd.DataFrame(cal_rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)

    print("\n--- [2] IDENTICAL-MASK CHANNEL LOSS (10 LOCKED MASKS/SUBJ): GAZEGRAPH vs REAL SPECPARAM ---", flush=True)
    z = np.load(ROOT / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    data_orig = {k: z[k] for k in z.files}
    zm = np.load(S2 / "identical_masks_10x29x3.npz", allow_pickle=True)
    masks_by_lvl = {lvl: zm[f"keep_{lvl}"].astype(bool) for lvl in LOSS_LEVELS}

    df_sp_ch = run_specparam_on_identical_masks(data_orig, masks_by_lvl)
    df_gg_d0 = pd.concat([pd.read_csv(f) for f in sorted((S2 / "shards_step7a_ko").glob("*.csv"))], ignore_index=True)
    df_gg_d0 = df_gg_d0[df_gg_d0["test"] == "D0_clean_repro"]
    df_gg_ch = pd.concat([pd.read_csv(f) for f in sorted((S2 / "shards_step9_chloss").glob("*.csv"))], ignore_index=True)

    gg_lvl = {0: mc.score_predictions_canonical(df_gg_d0, compute_r3=False)[0]}
    sp_lvl = {0: mc.score_predictions_canonical(df_sp_ch[df_sp_ch["loss_pct"] == 0], compute_r3=False)[0]}
    for lvl in LOSS_LEVELS:
        g_ps, s_ps = [], []
        sg, ss = df_gg_ch[df_gg_ch["loss_pct"] == lvl], df_sp_ch[df_sp_ch["loss_pct"] == lvl]
        for mk in range(N_MASKS):
            g_ps.append(mc.score_predictions_canonical(sg[sg["mask_id"] == mk], compute_r3=False)[0])
            s_ps.append(mc.score_predictions_canonical(ss[ss["mask_id"] == mk], compute_r3=False)[0])
        gg_lvl[lvl] = pd.concat(g_ps).groupby(level=0).mean()
        sp_lvl[lvl] = pd.concat(s_ps).groupby(level=0).mean()

    ch_rows = []
    for lvl in [0, 50, 70, 90]:
        gp, sp = gg_lvl[lvl], sp_lvl[lvl]
        ci = gp.index.intersection(sp.index)
        dr2, _, _ = mc.bca_ci((gp.loc[ci, "R2"] - sp.loc[ci, "R2"]).values)
        dr4, dr4l, dr4h = mc.bca_ci((gp.loc[ci, "R4"] - sp.loc[ci, "R4"]).values)
        dau, _, _ = mc.bca_ci((gp.loc[ci, "AUROC"] - sp.loc[ci, "AUROC"]).values)
        pr2 = float(wilcoxon((gp.loc[ci, "R2"] - sp.loc[ci, "R2"]).values).pvalue)
        pr4 = float(wilcoxon((gp.loc[ci, "R4"] - sp.loc[ci, "R4"]).values).pvalue)
        pau = float(wilcoxon((gp.loc[ci, "AUROC"] - sp.loc[ci, "AUROC"]).values).pvalue)
        ch_rows.append({
            "loss_pct": lvl, "GG_R2": gp.loc[ci, "R2"].mean(), "SP_R2": sp.loc[ci, "R2"].mean(), "dR2": dr2, "p_R2": pr2,
            "GG_R4": gp.loc[ci, "R4"].mean(), "SP_R4": sp.loc[ci, "R4"].mean(), "dR4": dr4, "dR4_lo": dr4l, "dR4_hi": dr4h, "p_R4": pr4,
            "GG_wins_R4": f"{int((gp.loc[ci, 'R4'] > sp.loc[ci, 'R4']).sum())}/29",
            "GG_AU": gp.loc[ci, "AUROC"].mean(), "SP_AU": sp.loc[ci, "AUROC"].mean(), "dAU": dau, "p_AU": pau,
        })
    df_ch = pd.DataFrame(ch_rows)
    df_ch.to_csv(TAB / "T17_honest_gg_vs_specparam_chloss.csv", index=False)
    print(df_ch[["loss_pct", "GG_R2", "SP_R2", "dR2", "p_R2", "GG_R4", "SP_R4", "dR4", "p_R4", "GG_wins_R4", "GG_AU", "SP_AU", "dAU", "p_AU"]].to_string(
        index=False, float_format=lambda v: f"{v:.3f}"), flush=True)

    ica_npz_cands = list((V7 / "ica_v2_parity").glob("*.npz")) + list((ROOT / "derivatives").rglob("*ica*parity*.npz"))
    if ica_npz_cands:
        print(f"\n--- [3] 100%-PARITY ICA + NO-GAMMA: GAZEGRAPH vs REAL SPECPARAM ({ica_npz_cands[0].name}) ---", flush=True)
        zi = np.load(ica_npz_cands[0], allow_pickle=True)
        if "X_node" in zi.files:
            subs_i = np.array([mc.norm_sub(s) for s in zi["subs"]])
            y_i = zi["y"].astype(int).ravel()
            act_i = np.where(zi["node_mask"].astype(bool).mean(axis=0) > 0.5)[0]
            Xi_ng = np.nan_to_num(zi["X_node"][:, :4, act_i, :6].reshape(len(y_i), -1).astype(np.float64), nan=0.0)
            sp_i_rows = []
            for ts in SUBS_29:
                tr_m, te_m = (subs_i != ts), (subs_i == ts)
                sc = StandardScaler().fit(Xi_ng[tr_m])
                Xtr_s, Xte_s = sc.transform(Xi_ng[tr_m]), sc.transform(Xi_ng[te_m])
                va_m = np.isin(subs_i[tr_m], sorted(np.unique(subs_i[tr_m]).tolist())[::5])
                c_in = LogisticRegression(C=0.10, max_iter=1000, class_weight="balanced", random_state=97).fit(Xtr_s[~va_m], y_i[tr_m][~va_m])
                p_va = c_in.predict_proba(Xtr_s[va_m])[:, 1]
                tau_in = max(np.linspace(0.10, 0.90, 81), key=lambda t: balanced_accuracy_score(y_i[tr_m][va_m], (p_va >= t).astype(int)))
                clf = LogisticRegression(C=0.10, max_iter=1000, class_weight="balanced", random_state=97).fit(Xtr_s, y_i[tr_m])
                lg = clf.decision_function(Xte_s); pr = expit(np.clip(lg, -20.0, 20.0))
                for wi in range(len(lg)):
                    sp_i_rows.append({"seed": 0, "subject": ts, "window_idx": wi, "y_true": int(y_i[te_m][wi]),
                                      "prob": float(pr[wi]), "logit": float(lg[wi]), "threshold": float(tau_in)})
            ps_sp_ica = mc.score_predictions_canonical(pd.DataFrame(sp_i_rows), compute_r3=False)[0]
            ps_gg_ica = mc.score_predictions_canonical(pd.read_csv(V7 / "ica_v2_parity" / "ica_v2_thr08_nogamma_predictions.csv"), compute_r3=False)[0]
            ci = ps_gg_ica.index.intersection(ps_sp_ica.index)
            dr4, dr4l, dr4h = mc.bca_ci((ps_gg_ica.loc[ci, "R4"] - ps_sp_ica.loc[ci, "R4"]).values)
            dau, _, _ = mc.bca_ci((ps_gg_ica.loc[ci, "AUROC"] - ps_sp_ica.loc[ci, "AUROC"]).values)
            pr4 = float(wilcoxon((ps_gg_ica.loc[ci, "R4"] - ps_sp_ica.loc[ci, "R4"]).values).pvalue)
            pau = float(wilcoxon((ps_gg_ica.loc[ci, "AUROC"] - ps_sp_ica.loc[ci, "AUROC"]).values).pvalue)
            print(f"  ICA(0.8)+NoGamma | GG R4={ps_gg_ica['R4'].mean():.2f}% vs SP R4={ps_sp_ica['R4'].mean():.2f}% (Delta={dr4:+.2f} pp [{dr4l:+.2f}, {dr4h:+.2f}], p={pr4:.4f})")
            print(f"  ICA(0.8)+NoGamma | GG AU={ps_gg_ica['AUROC'].mean():.4f} vs SP AU={ps_sp_ica['AUROC'].mean():.4f} (Delta={dau:+.4f}, p={pau:.4f})")

    print(f"\n[DONE in {time.perf_counter() - t0:.1f}s] Saved -> {(TAB / 'T17_honest_gg_vs_specparam_chloss.csv').relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
