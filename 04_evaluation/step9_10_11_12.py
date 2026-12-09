#!/usr/bin/env python3
# Module: 05_bootstrapping_and_statistics/23_step9_10_11_12.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 05_bootstrapping_and_statistics/23_step9_10_11_12.py

"""
V7 Module 04 -- Steps 9, 10, 11, and 12:
  - Step 9 : Ablations scored by BOTH BalAcc & AUROC (10k sign-flip p, Holm over 11 per metric).
  - Step 10: Fixed Late Fusion (strictly OOF inner logits + missing-gaze indicator, train-median impute; S=29 & n=27).
  - Step 11: Nested Models A-G (L2 LR, inner 5-fold GroupKFold C + inner threshold; E-D, F-D, G-E Holm over 3).
  - Step 12: Matched-capacity baselines (BP+MLP 5 seeds, vectorised wPLI+L2 LR, BP+wPLI+L2 LR).
Saves all new predictions in exact Step 2 schema to `runs/v7/batch2_step10_11_12_predictions.csv`.
"""
import argparse
import re
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import expit, logit as sp_logit
from scipy.stats import bootstrap, wilcoxon
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
BOOT_SEED = 2027
SUBS_29 = [f"sub-{i:02d}" for i in range(1, 31) if i != 6]


def norm_sub(v):
    s = str(v).strip().lower()
    m = re.search(r"(\d+)", s)
    return f"sub-{int(m.group(1)):02d}" if m else s


def safe_logit(p):
    return sp_logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6))


def bca_ci(vals, n_resamples=10000, seed=BOOT_SEED):
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan, np.nan, np.nan
    m = float(np.mean(arr))
    if len(arr) < 3 or np.std(arr) < 1e-12:
        return m, m, m
    rng = np.random.default_rng(seed)
    try:
        res = bootstrap((arr,), np.mean, confidence_level=0.95, n_resamples=n_resamples, method="BCa", random_state=rng)
        lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
        if np.isnan(lo) or np.isnan(hi):
            raise ValueError("NaN")
        return m, lo, hi
    except Exception:
        res = bootstrap((arr,), np.mean, confidence_level=0.95, n_resamples=n_resamples, method="percentile", random_state=rng)
        return m, float(res.confidence_interval.low), float(res.confidence_interval.high)


def sign_flip_p(diff, n_perm=10000, seed=BOOT_SEED):
    d = np.asarray(diff, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) < 3 or np.all(d == 0):
        return 1.0
    obs = abs(float(np.mean(d)))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    return float((1 + np.sum(np.abs((signs * d[None, :]).mean(axis=1)) >= obs)) / (1 + n_perm))


def opt_threshold(y, probs):
    y, p = np.asarray(y, dtype=int), np.asarray(probs, dtype=float)
    best_t, best_ba = 0.5, -1.0
    for t in np.linspace(0.10, 0.90, 81):
        ba = balanced_accuracy_score(y, (p >= t).astype(int))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t


def impute_and_scale(X_tr, X_te):
    Xtr, Xte = X_tr.astype(float).copy(), X_te.astype(float).copy()
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    itr = np.where(np.isnan(Xtr)); Xtr[itr] = np.take(med, itr[1])
    ite = np.where(np.isnan(Xte)); Xte[ite] = np.take(med, ite[1])
    sc = StandardScaler()
    return sc.fit_transform(Xtr), sc.transform(Xte)


def loso_l2_logreg(X, y, subs, window_idx, t_start_s, run_id, model_name, variant="v7_cpu",
                   c_grid=(0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0), pca_components=None, pca_slice=None):
    uniq_subs = sorted(pd.unique(subs))
    sub_rows, pred_rows = [], []

    for test_s in uniq_subs:
        tr_m, te_m = (subs != test_s), (subs == test_s)
        y_tr, y_te, s_tr = y[tr_m], y[te_m], subs[tr_m]
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
            continue

        if pca_components is not None and pca_slice is not None:
            sl_a, sl_b = pca_slice
            X_keep_tr, X_keep_te = impute_and_scale(X[tr_m, :sl_a], X[te_m, :sl_a]) if sl_a > 0 else (None, None)
            X_pca_tr_s, X_pca_te_s = impute_and_scale(X[tr_m, sl_a:sl_b], X[te_m, sl_a:sl_b])
            n_comp = min(pca_components, X_pca_tr_s.shape[0] - 1, X_pca_tr_s.shape[1])
            pca = PCA(n_components=n_comp, random_state=BOOT_SEED)
            Z_tr, Z_te = pca.fit_transform(X_pca_tr_s), pca.transform(X_pca_te_s)
            parts_tr = [p for p in [X_keep_tr, Z_tr] if p is not None]
            parts_te = [p for p in [X_keep_te, Z_te] if p is not None]
            if sl_b < X.shape[1]:
                Xt_tr, Xt_te = impute_and_scale(X[tr_m, sl_b:], X[te_m, sl_b:])
                parts_tr.append(Xt_tr); parts_te.append(Xt_te)
            Xtr_s, Xte_s = np.hstack(parts_tr), np.hstack(parts_te)
        else:
            Xtr_s, Xte_s = impute_and_scale(X[tr_m], X[te_m])

        gkf = GroupKFold(n_splits=min(5, len(np.unique(s_tr))))
        best_c, best_auc, best_oof = c_grid[len(c_grid) // 2], -1.0, None
        for C_val in c_grid:
            oof_p = np.zeros(len(y_tr), dtype=float)
            for itr, iva in gkf.split(Xtr_s, y_tr, groups=s_tr):
                clf = LogisticRegression(C=C_val, max_iter=500, class_weight="balanced", solver="lbfgs")
                clf.fit(Xtr_s[itr], y_tr[itr])
                oof_p[iva] = clf.predict_proba(Xtr_s[iva])[:, 1]
            aucs = [roc_auc_score(y_tr[s_tr == s0], oof_p[s_tr == s0])
                    for s0 in np.unique(s_tr) if len(np.unique(y_tr[s_tr == s0])) == 2]
            sc_v = float(np.mean(aucs)) if aucs else 0.5
            if sc_v > best_auc:
                best_auc, best_c, best_oof = sc_v, C_val, oof_p

        thr = opt_threshold(y_tr, best_oof)
        clf_f = LogisticRegression(C=best_c, max_iter=600, class_weight="balanced", solver="lbfgs").fit(Xtr_s, y_tr)
        p_te = clf_f.predict_proba(Xte_s)[:, 1]
        sub_rows.append({"model": model_name, "subject": test_s,
                         "bal_acc": balanced_accuracy_score(y_te, (p_te >= thr).astype(int)) * 100.0,
                         "auroc": roc_auc_score(y_te, p_te), "best_C": best_c, "thr": thr})

        te_idx = np.where(te_m)[0]
        lg_te = safe_logit(p_te)
        for j, g_i in enumerate(te_idx):
            pred_rows.append({
                "run_id": run_id, "model": model_name, "variant": variant, "seed": 0,
                "subject": test_s, "window_idx": int(window_idx[g_i]),
                "block": "phone" if y_te[j] == 1 else "video", "t_start_s": float(t_start_s[g_i]),
                "y_true": int(y_te[j]), "prob": float(p_te[j]), "logit": float(lg_te[j]),
                "threshold": float(thr), "config_hash": f"C={best_c}",
            })
    return pd.DataFrame(sub_rows), pd.DataFrame(pred_rows)


def run_step9_ablation_auroc(root: Path, df_v7: pd.DataFrame, out_dir: Path):
    print("\n" + "=" * 88)
    print(" STEP 9: SCORE ABLATIONS BY BOTH BALACC & AUROC (HOLM OVER 11 PER METRIC)")
    print("=" * 88)
    out_dir.mkdir(parents=True, exist_ok=True)
    abl_dir = root / "runs" / "checkpoints_v6" / "shards" / "ablations"
    if not abl_dir.exists():
        print("  [SKIP] Ablations shard dir not found.")
        return

    gg = df_v7[(df_v7["model"] == "GazeGraph") & (df_v7["variant"] == "canonical_M1")].copy()
    gg["pred"] = (gg["prob"] >= gg["threshold"]).astype(int)
    gg_sub = gg.groupby(["subject", "seed"]).apply(
        lambda g: pd.Series({
            "ba": balanced_accuracy_score(g["y_true"], g["pred"]) * 100.0,
            "au": roc_auc_score(g["y_true"], g["logit"]),
        })
    ).groupby("subject").mean()

    rows = []
    for d in sorted(p for p in abl_dir.iterdir() if p.is_dir()):
        fs = sorted(d.glob("*.csv"))
        if not fs:
            continue
        adf = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        scol = next((c for c in adf.columns if "subj" in c.lower()), adf.columns[0])
        bcol = next((c for c in adf.columns if "bal" in c.lower()), None)
        acol = next((c for c in adf.columns if "auroc" in c.lower() or "auc" in c.lower()), None)
        adf["_sub"] = adf[scol].map(norm_sub)
        ba_s = adf.groupby("_sub")[bcol].mean() if bcol else pd.Series(dtype=float)
        if not ba_s.empty and ba_s.max() <= 1.05:
            ba_s = ba_s * 100.0
        au_s = adf.groupby("_sub")[acol].mean() if acol else pd.Series(dtype=float)

        common = gg_sub.index.intersection(ba_s.index)
        if len(common) < 5:
            continue
        va_ba = ba_s.loc[common].values
        d_ba = gg_sub.loc[common, "ba"].values - va_ba
        ba_m, ba_lo, ba_hi = bca_ci(va_ba)
        dba_m, dba_lo, dba_hi = bca_ci(d_ba)
        p_sf_ba = sign_flip_p(d_ba)

        if not au_s.empty and len(gg_sub.index.intersection(au_s.index)) == len(common):
            va_au = au_s.loc[common].values
            d_au = gg_sub.loc[common, "au"].values - va_au
            au_m, au_lo, au_hi = bca_ci(va_au)
            dau_m, dau_lo, dau_hi = bca_ci(d_au)
            p_sf_au = sign_flip_p(d_au)
        else:
            au_m = au_lo = au_hi = dau_m = dau_lo = dau_hi = p_sf_au = np.nan

        rows.append({
            "ablation": d.name, "n_shards": len(fs), "n_subs": len(common),
            "bal_acc": ba_m, "ba_lo": ba_lo, "ba_hi": ba_hi,
            "delta_ba": dba_m, "dba_lo": dba_lo, "dba_hi": dba_hi, "p_sf_ba": p_sf_ba,
            "auroc": au_m, "au_lo": au_lo, "au_hi": au_hi,
            "delta_au": dau_m, "dau_lo": dau_lo, "dau_hi": dau_hi, "p_sf_au": p_sf_au,
        })

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df["p_holm_ba"] = multipletests(out_df["p_sf_ba"].values, method="holm")[1]
        out_df["p_holm_au"] = multipletests(out_df["p_sf_au"].values, method="holm")[1] if out_df["p_sf_au"].notna().all() else np.nan
        out_df = out_df.sort_values("delta_au", ascending=False).reset_index(drop=True)
        out_df.to_csv(out_dir / "step9_ablations_balacc_and_auroc.csv", index=False)
        print(out_df[["ablation", "bal_acc", "delta_ba", "p_holm_ba", "auroc", "delta_au", "p_holm_au"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def run_step10_fixed_late_fusion(df_v7: pd.DataFrame, npz: dict, out_dir: Path):
    print("\n" + "=" * 88)
    print(" STEP 10: FIXED LATE FUSION (OOF LOGITS + MISSING-GAZE INDICATOR, S=29 & n=27)")
    print("=" * 88)
    out_dir.mkdir(parents=True, exist_ok=True)
    subs_z = np.array([norm_sub(s) for s in npz["subs"]])
    cm1d = (npz["c_mask"][:, 0] if npz["c_mask"].ndim > 1 else npz["c_mask"]) >= 0.5
    valid_gaze_subs = {s for s in SUBS_29 if cm1d[subs_z == s].mean() > 0.05}
    print(f"  Valid-gaze subjects: n={len(valid_gaze_subs)} (missing gaze: {sorted(set(SUBS_29) - valid_gaze_subs)})")

    et_name = next((m for m in df_v7["model"].unique() if "et" in m.lower() or "eye" in m.lower()), None)
    if not et_name:
        return pd.DataFrame()

    df_m1 = df_v7[df_v7["variant"] == "canonical_M1"].copy()
    et_df = df_m1[df_m1["model"] == et_name][["seed", "subject", "window_idx", "y_true", "logit", "prob", "threshold"]].rename(
        columns={"logit": "et_logit", "prob": "et_prob", "threshold": "et_thr"}
    )

    summary_rows, all_pred_rows = [], []
    for eeg_name in [m for m in ["GazeGraph", "Band power + LR"] if m in df_m1["model"].values]:
        eeg_df = df_m1[df_m1["model"] == eeg_name][["seed", "subject", "window_idx", "block", "t_start_s", "y_true", "logit", "prob", "threshold"]].rename(
            columns={"logit": "eeg_logit", "prob": "eeg_prob", "threshold": "eeg_thr"}
        )
        m_df = eeg_df.merge(et_df, on=["seed", "subject", "window_idx", "y_true"], how="inner")
        m_df["gaze_missing"] = (~m_df["subject"].isin(valid_gaze_subs)).astype(float)
        m_df.loc[m_df["gaze_missing"] > 0.5, "et_logit"] = np.nan

        seeds, subs = sorted(m_df["seed"].unique()), sorted(m_df["subject"].unique())
        per_sub_seed = []
        for sd in seeds:
            gs = m_df[m_df["seed"] == sd].reset_index(drop=True)
            for test_s in subs:
                tr_m, te_m = (gs["subject"] != test_s).values, (gs["subject"] == test_s).values
                y_tr, y_te, s_tr = gs.loc[tr_m, "y_true"].values, gs.loc[te_m, "y_true"].values, gs.loc[tr_m, "subject"].values
                if len(np.unique(y_te)) < 2:
                    continue
                X_tr = gs.loc[tr_m, ["eeg_logit", "et_logit", "gaze_missing"]].values.astype(float)
                X_te = gs.loc[te_m, ["eeg_logit", "et_logit", "gaze_missing"]].values.astype(float)
                med_et = float(np.nanmedian(X_tr[:, 1]))
                X_tr[np.isnan(X_tr[:, 1]), 1] = med_et
                X_te[np.isnan(X_te[:, 1]), 1] = med_et

                sc = StandardScaler()
                X_tr_s, X_te_s = sc.fit_transform(X_tr), sc.transform(X_te)
                gkf = GroupKFold(n_splits=5)
                best_c, best_auc, best_oof = 0.1, -1.0, None
                for C_v in (0.01, 0.05, 0.1, 0.5, 1.0, 5.0):
                    oof = np.zeros(len(y_tr))
                    for itr, iva in gkf.split(X_tr_s, y_tr, groups=s_tr):
                        clf = LogisticRegression(C=C_v, max_iter=500, class_weight="balanced").fit(X_tr_s[itr], y_tr[itr])
                        oof[iva] = clf.predict_proba(X_tr_s[iva])[:, 1]
                    auc_v = float(np.mean([roc_auc_score(y_tr[s_tr == s0], oof[s_tr == s0])
                                           for s0 in np.unique(s_tr) if len(np.unique(y_tr[s_tr == s0])) == 2]))
                    if auc_v > best_auc:
                        best_auc, best_c, best_oof = auc_v, C_v, oof

                thr = opt_threshold(y_tr, best_oof)
                clf_f = LogisticRegression(C=best_c, max_iter=500, class_weight="balanced").fit(X_tr_s, y_tr)
                p_te = clf_f.predict_proba(X_te_s)[:, 1]
                per_sub_seed.append({
                    "subject": test_s, "seed": sd, "valid_gaze": test_s in valid_gaze_subs,
                    "ba_fusion": balanced_accuracy_score(y_te, (p_te >= thr).astype(int)) * 100.0,
                    "au_fusion": roc_auc_score(y_te, p_te),
                    "ba_eeg": balanced_accuracy_score(y_te, (gs.loc[te_m, "eeg_prob"].values >= gs.loc[te_m, "eeg_thr"].values).astype(int)) * 100.0,
                    "au_eeg": roc_auc_score(y_te, gs.loc[te_m, "eeg_logit"].values),
                })
                lg_te = safe_logit(p_te)
                for j, (_, rr) in enumerate(gs.loc[te_m].iterrows()):
                    all_pred_rows.append({
                        "run_id": "v7_step10_fusion", "model": f"Late fusion fixed ({eeg_name})",
                        "variant": "step10_oof_stacker", "seed": int(sd), "subject": test_s,
                        "window_idx": int(rr["window_idx"]), "block": rr["block"],
                        "t_start_s": float(rr["t_start_s"]), "y_true": int(y_te[j]),
                        "prob": float(p_te[j]), "logit": float(lg_te[j]),
                        "threshold": float(thr), "config_hash": f"C={best_c}",
                    })

        ps = pd.DataFrame(per_sub_seed).groupby(["subject", "valid_gaze"], as_index=False)[["ba_fusion", "au_fusion", "ba_eeg", "au_eeg"]].mean()
        for cohort_lbl, sub_ps in [("All S=29", ps), ("Valid gaze n=27", ps[ps["valid_gaze"]])]:
            fm, flo, fhi = bca_ci(sub_ps["ba_fusion"].values)
            am, alo, ahi = bca_ci(sub_ps["au_fusion"].values)
            em, _, _ = bca_ci(sub_ps["ba_eeg"].values)
            d_ba = (sub_ps["ba_fusion"] - sub_ps["ba_eeg"]).values
            dm, dlo, dhi = bca_ci(d_ba)
            summary_rows.append({
                "eeg_input": eeg_name, "cohort": cohort_lbl, "n_subs": len(sub_ps),
                "eeg_only_balacc": em, "fusion_balacc": fm, "fus_lo": flo, "fus_hi": fhi,
                "delta_fusion_minus_eeg": dm, "d_lo": dlo, "d_hi": dhi,
                "p_wilcoxon": float(wilcoxon(d_ba).pvalue) if np.any(d_ba != 0) else 1.0,
                "fusion_auroc": am, "au_lo": alo, "au_hi": ahi,
            })

    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(out_dir / "step10_fixed_late_fusion.csv", index=False)
    print(sdf[["eeg_input", "cohort", "eeg_only_balacc", "fusion_balacc", "delta_fusion_minus_eeg", "p_wilcoxon", "fusion_auroc"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return pd.DataFrame(all_pred_rows)


def train_bp_mlp_loso(X_bp, y, subs, window_idx, t_start_s, seeds=(0, 1, 2, 3, 4)):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    uniq_subs = sorted(pd.unique(subs))
    sub_seed_rows, pred_rows = [], []

    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        for test_s in uniq_subs:
            tr_m, te_m = (subs != test_s), (subs == test_s)
            y_tr, y_te, s_tr = y[tr_m], y[te_m], subs[tr_m]
            if len(np.unique(y_te)) < 2:
                continue
            tr_subs = sorted(np.unique(s_tr))
            rng_sp = np.random.default_rng(100 * sd + uniq_subs.index(test_s))
            val_subs = set(rng_sp.choice(tr_subs, size=max(3, len(tr_subs) // 5), replace=False))
            itr_m = np.array([s not in val_subs for s in s_tr])
            iva_m = ~itr_m

            X_tr_all, X_te_s = impute_and_scale(X_bp[tr_m], X_bp[te_m])
            X_itr, y_itr = X_tr_all[itr_m], y_tr[itr_m]
            X_iva, y_iva = X_tr_all[iva_m], y_tr[iva_m]

            model = nn.Sequential(nn.Linear(X_itr.shape[1], 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1)).to(device)
            pos_w = torch.tensor([(len(y_itr) - y_itr.sum()) / max(1.0, float(y_itr.sum()))], device=device)
            crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

            Xitr_t = torch.tensor(X_itr, dtype=torch.float32, device=device)
            yitr_t = torch.tensor(y_itr, dtype=torch.float32, device=device)
            Xiva_t = torch.tensor(X_iva, dtype=torch.float32, device=device)
            yiva_t = torch.tensor(y_iva, dtype=torch.float32, device=device)
            Xte_t = torch.tensor(X_te_s, dtype=torch.float32, device=device)

            best_loss, best_state, wait = 1e9, None, 0
            for _ in range(60):
                model.train()
                perm = torch.randperm(len(Xitr_t), device=device)
                for b0 in range(0, len(Xitr_t), 128):
                    bi = perm[b0 : b0 + 128]
                    opt.zero_grad()
                    loss = crit(model(Xitr_t[bi]).squeeze(-1), yitr_t[bi])
                    loss.backward(); opt.step()
                model.eval()
                with torch.no_grad():
                    vloss = float(crit(model(Xiva_t).squeeze(-1), yiva_t).item())
                if vloss < best_loss - 1e-4:
                    best_loss, best_state, wait = vloss, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
                else:
                    wait += 1
                    if wait >= 8:
                        break
            if best_state is not None:
                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            model.eval()
            with torch.no_grad():
                p_va = torch.sigmoid(model(Xiva_t).squeeze(-1)).cpu().numpy()
                lg_te = model(Xte_t).squeeze(-1).cpu().numpy()
                p_te = expit(lg_te)
            thr = opt_threshold(y_iva, p_va)
            sub_seed_rows.append({"model": "Band power + MLP (64)", "subject": test_s, "seed": sd,
                                  "bal_acc": balanced_accuracy_score(y_te, (p_te >= thr).astype(int)) * 100.0,
                                  "auroc": roc_auc_score(y_te, lg_te)})
            te_idx = np.where(te_m)[0]
            for j, g_i in enumerate(te_idx):
                pred_rows.append({
                    "run_id": "v7_step12_mlp", "model": "Band power + MLP (64)", "variant": "step12_matched_cap",
                    "seed": int(sd), "subject": test_s, "window_idx": int(window_idx[g_i]),
                    "block": "phone" if y_te[j] == 1 else "video", "t_start_s": float(t_start_s[g_i]),
                    "y_true": int(y_te[j]), "prob": float(p_te[j]), "logit": float(lg_te[j]),
                    "threshold": float(thr), "config_hash": "mlp64_do03",
                })
    return pd.DataFrame(sub_seed_rows).groupby(["model", "subject"], as_index=False)[["bal_acc", "auroc"]].mean(), pd.DataFrame(pred_rows)


def run_step11_and_step12(root: Path, npz: dict, out_dir: Path):
    print("\n" + "=" * 88)
    print(" STEP 11 (MODELS A-G: DOES EEG ADD BEYOND BEHAVIOUR?) & STEP 12 (MATCHED-CAPACITY)")
    print("=" * 88)
    out_dir.mkdir(parents=True, exist_ok=True)
    subs = np.array([norm_sub(s) for s in npz["subs"]])
    y = npz["y"].astype(int).ravel()
    X_node, A_wpli, node_mask = npz["X_node"].astype(float), npz["A_wpli"].astype(float), npz["node_mask"].astype(bool)
    c_mat, n_mat = npz["c"].astype(float), npz["n"].astype(float)
    cm1d = (npz["c_mask"][:, 0] if npz["c_mask"].ndim > 1 else npz["c_mask"]) >= 0.5

    N = len(y)
    win_idx, t_start = np.zeros(N, dtype=int), np.zeros(N, dtype=float)
    for s in sorted(pd.unique(subs)):
        idx = np.where(subs == s)[0]
        win_idx[idx] = np.arange(len(idx))
        for bval in (0, 1):
            bi = idx[y[idx] == bval]
            t_start[bi] = np.arange(len(bi)) * 5.0

    active_ch = np.where(node_mask.mean(axis=0) > 0.05)[0][:63]
    C_act = len(active_ch)
    nm_act = node_mask[:, active_ch]

    bp_3d = X_node[:, :, active_ch, 0].copy()
    for b in range(5):
        bp_3d[:, b, :][~nm_act] = np.nan
    X_bp = bp_3d.reshape(N, 5 * C_act)

    iu, ju = np.triu_indices(C_act, k=1)
    wpli_parts = []
    for b in range(5):
        Wb = A_wpli[:, b][:, active_ch, :][:, :, active_ch]
        ev = Wb[:, iu, ju].copy()
        ev[~(nm_act[:, iu] & nm_act[:, ju])] = np.nan
        wpli_parts.append(ev)
    X_wpli = np.hstack(wpli_parts).astype(np.float32)

    gaze_cols, phys_cols = [], []
    inv_m = ~cm1d
    for j in range(c_mat.shape[1]):
        if inv_m.sum() > 20 and np.nanstd(c_mat[inv_m, j]) > 1e-4:
            phys_cols.append(j)
        else:
            gaze_cols.append(j)
    if not phys_cols:
        gaze_cols, phys_cols = list(range(min(10, c_mat.shape[1]))), list(range(min(10, c_mat.shape[1]), c_mat.shape[1]))
    print(f"  Feature blocks: BP={X_bp.shape}, wPLI={X_wpli.shape} | gaze={len(gaze_cols)} cols, physio={len(phys_cols)} cols, nuisance={n_mat.shape[1]} cols")

    X_gaze = c_mat[:, gaze_cols].copy(); X_gaze[~cm1d] = np.nan
    miss_ind = (~cm1d).astype(float)[:, None]
    X_A = np.hstack([X_gaze, miss_ind])
    X_B = c_mat[:, phys_cols].copy()
    X_C = np.hstack([X_gaze, X_B, miss_ind])
    X_D = np.hstack([X_C, n_mat])
    X_E = np.hstack([X_D, X_bp])
    X_F = np.hstack([X_D, X_wpli])
    X_G = np.hstack([X_D, X_bp, X_wpli])

    s11_specs = [
        ("A_gaze", X_A, None, None),
        ("B_physiology", X_B, None, None),
        ("C_gaze_plus_physio", X_C, None, None),
        ("D_behav_plus_nuisance", X_D, None, None),
        ("E_D_plus_bandpower", X_E, None, None),
        ("F_D_plus_wpli_pca128", X_F, 128, (X_D.shape[1], X_F.shape[1])),
        ("G_D_plus_bp_plus_wpli", X_G, 128, (X_D.shape[1] + X_bp.shape[1], X_G.shape[1])),
    ]
    s11_subs, all_preds, s11_rows = {}, [], []
    for mname, Xm, pk, psl in s11_specs:
        ps, pr = loso_l2_logreg(Xm, y, subs, win_idx, t_start, "v7_step11", mname, "step11_nested",
                                pca_components=pk, pca_slice=psl)
        s11_subs[mname] = ps.set_index("subject"); all_preds.append(pr)
        bm, blo, bhi = bca_ci(ps["bal_acc"].values); am, alo, ahi = bca_ci(ps["auroc"].values)
        s11_rows.append({"model": mname, "n_subs": len(ps), "bal_acc": bm, "ba_lo": blo, "ba_hi": bhi, "auroc": am, "au_lo": alo, "au_hi": ahi})
        print(f"  [STEP 11] {mname:24s} | BalAcc={bm:5.2f}% [{blo:5.2f}, {bhi:5.2f}] | AUROC={am:.3f} [{alo:.3f}, {ahi:.3f}]")

    p_rows = []
    for lbl, m_hi, m_lo in [
        ("E - D (Band power beyond behav+nuis)", "E_D_plus_bandpower", "D_behav_plus_nuisance"),
        ("F - D (wPLI beyond behav+nuis)", "F_D_plus_wpli_pca128", "D_behav_plus_nuisance"),
        ("G - E (wPLI beyond behav+nuis+BP)", "G_D_plus_bp_plus_wpli", "E_D_plus_bandpower"),
    ]:
        ci = s11_subs[m_hi].index.intersection(s11_subs[m_lo].index)
        d_ba = (s11_subs[m_hi].loc[ci, "bal_acc"] - s11_subs[m_lo].loc[ci, "bal_acc"]).values
        d_au = (s11_subs[m_hi].loc[ci, "auroc"] - s11_subs[m_lo].loc[ci, "auroc"]).values
        dm_ba, dlo_ba, dhi_ba = bca_ci(d_ba); dm_au, dlo_au, dhi_au = bca_ci(d_au)
        p_rows.append({"contrast": lbl, "delta_ba": dm_ba, "dba_lo": dlo_ba, "dba_hi": dhi_ba,
                       "p_raw_ba": float(wilcoxon(d_ba).pvalue) if np.any(d_ba != 0) else 1.0,
                       "delta_au": dm_au, "dau_lo": dlo_au, "dau_hi": dhi_au,
                       "p_raw_au": float(wilcoxon(d_au).pvalue) if np.any(d_au != 0) else 1.0})
    pdf11 = pd.DataFrame(p_rows)
    pdf11["p_holm3_ba"] = multipletests(pdf11["p_raw_ba"].values, method="holm")[1]
    pdf11["p_holm3_au"] = multipletests(pdf11["p_raw_au"].values, method="holm")[1]
    pd.DataFrame(s11_rows).to_csv(out_dir / "step11_models_A_to_G.csv", index=False)
    pdf11.to_csv(out_dir / "step11_paired_contrasts_holm3.csv", index=False)
    print("\n--- STEP 11 PAIRED CONTRASTS (HOLM OVER 3) ---")
    print(pdf11[["contrast", "delta_ba", "dba_lo", "dba_hi", "p_holm3_ba", "delta_au", "p_holm3_au"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n--- STEP 12: MATCHED-CAPACITY BASELINES ---")
    s12_rows = []
    ps_mlp, pr_mlp = train_bp_mlp_loso(X_bp, y, subs, win_idx, t_start, seeds=(0, 1, 2, 3, 4))
    all_preds.append(pr_mlp)
    bm, blo, bhi = bca_ci(ps_mlp["bal_acc"].values); am, alo, ahi = bca_ci(ps_mlp["auroc"].values)
    s12_rows.append({"model": "Band power + MLP (64)", "spectral": "Yes", "connectivity": "No", "nonlinear": "Yes", "attention": "No",
                     "bal_acc": bm, "ba_lo": blo, "ba_hi": bhi, "auroc": am, "au_lo": alo, "au_hi": ahi})
    print(f"  [STEP 12] Band power + MLP (64, 5 seeds) | BalAcc={bm:5.2f}% [{blo:5.2f}, {bhi:5.2f}] | AUROC={am:.3f} [{alo:.3f}, {ahi:.3f}]")

    ps_w, pr_w = loso_l2_logreg(X_wpli, y, subs, win_idx, t_start, "v7_step12", "Vectorised wPLI + L2 LR", "step12_matched_cap",
                                pca_components=200, pca_slice=(0, X_wpli.shape[1]))
    all_preds.append(pr_w)
    bm, blo, bhi = bca_ci(ps_w["bal_acc"].values); am, alo, ahi = bca_ci(ps_w["auroc"].values)
    s12_rows.append({"model": "Vectorised wPLI + L2 LR", "spectral": "No", "connectivity": "Yes", "nonlinear": "No", "attention": "No",
                     "bal_acc": bm, "ba_lo": blo, "ba_hi": bhi, "auroc": am, "au_lo": alo, "au_hi": ahi})
    print(f"  [STEP 12] Vectorised wPLI + L2 LR        | BalAcc={bm:5.2f}% [{blo:5.2f}, {bhi:5.2f}] | AUROC={am:.3f} [{alo:.3f}, {ahi:.3f}]")

    X_bp_w = np.hstack([X_bp, X_wpli])
    ps_bw, pr_bw = loso_l2_logreg(X_bp_w, y, subs, win_idx, t_start, "v7_step12", "Band power + wPLI + L2 LR", "step12_matched_cap",
                                  pca_components=200, pca_slice=(X_bp.shape[1], X_bp_w.shape[1]))
    all_preds.append(pr_bw)
    bm, blo, bhi = bca_ci(ps_bw["bal_acc"].values); am, alo, ahi = bca_ci(ps_bw["auroc"].values)
    s12_rows.append({"model": "Band power + wPLI + L2 LR", "spectral": "Yes", "connectivity": "Yes", "nonlinear": "No", "attention": "No",
                     "bal_acc": bm, "ba_lo": blo, "ba_hi": bhi, "auroc": am, "au_lo": alo, "au_hi": ahi})
    print(f"  [STEP 12] Band power + wPLI + L2 LR      | BalAcc={bm:5.2f}% [{blo:5.2f}, {bhi:5.2f}] | AUROC={am:.3f} [{alo:.3f}, {ahi:.3f}]")

    pd.DataFrame(s12_rows).to_csv(out_dir / "step12_matched_capacity_baselines.csv", index=False)
    return pd.concat(all_preds, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    r = Path(args.root)
    out_v7 = r / "runs" / "v7"

    df_v7 = pd.read_csv(out_v7 / "master_predictions_v7.csv")
    z = np.load(r / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    npz = {k: z[k] for k in z.files}

    run_step9_ablation_auroc(r, df_v7, out_v7 / "step9_ablations")
    pr10 = run_step10_fixed_late_fusion(df_v7, npz, out_v7 / "step10_fusion")
    pr11_12 = run_step11_and_step12(r, npz, out_v7 / "step11_12_models")

    new_preds = pd.concat([p for p in [pr10, pr11_12] if p is not None and not p.empty], ignore_index=True)
    new_preds.to_csv(out_v7 / "batch2_step10_11_12_predictions.csv", index=False)
    print(f"\n[PASS BATCH 2A] Saved {len(new_preds):,} new predictions -> {out_v7 / 'batch2_step10_11_12_predictions.csv'}")


if __name__ == "__main__":
    main()
