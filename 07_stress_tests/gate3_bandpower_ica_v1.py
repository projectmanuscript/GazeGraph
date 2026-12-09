#!/usr/bin/env python3
# Module: 07_complete_audit/16_gate3_bandpower_ica_v1.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 07_complete_audit/16_gate3_bandpower_ica_v1.py

"""
V7 Module 08 -- G5 (GATE 3: Band Power on ica_v1):
  1. Summarizes Appendix ICA component removal counts (`runs/v7/ica_v1/ica_component_counts.csv`).
  2. Evaluates Band Power + LR (strict 29-fold LOSO, inner GroupKFold C + inner threshold) on:
       - Original `dataset_sensor_S29_fixed.npz` (with & without gamma)
       - `dataset_ica_v1_thr08.npz` (primary >= 0.8, with & without gamma)
       - `dataset_ica_v1_thr07.npz` (sensitivity >= 0.7, with & without gamma)
  3. Reports paired Delta (ICA minus Original) with 95% BCa CI (seed=2027) & Wilcoxon p.
"""
import argparse
import re
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit as sp_logit
from scipy.stats import bootstrap, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
BOOT_SEED = 2027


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


def opt_threshold(y, probs):
    y, p = np.asarray(y, dtype=int), np.asarray(probs, dtype=float)
    best_t, best_ba = 0.5, -1.0
    for t in np.linspace(0.10, 0.90, 81):
        ba = balanced_accuracy_score(y, (p >= t).astype(int))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t


def eval_bp_npz(npz_path: Path, variant_tag: str, drop_gamma: bool = False):
    z = np.load(npz_path, allow_pickle=True)
    subs = np.array([norm_sub(s) for s in z["subs"]])
    y = z["y"].astype(int).ravel()
    nm = z["node_mask"].astype(bool)
    active = np.where(nm.mean(axis=0) > 0.05)[0][:63]
    nm_a = nm[:, active]

    n_b = 4 if drop_gamma else 5
    bp = z["X_node"][:, :n_b, :, 0][:, :, active].astype(float).copy()
    for b in range(n_b):
        bp[:, b, :][~nm_a] = np.nan
    X = bp.reshape(len(y), n_b * len(active))

    win_idx = np.zeros(len(y), dtype=int)
    t_start = np.zeros(len(y), dtype=float)
    for s in sorted(pd.unique(subs)):
        idx = np.where(subs == s)[0]
        win_idx[idx] = np.arange(len(idx))
        for bval in (0, 1):
            bi = idx[y[idx] == bval]
            t_start[bi] = np.arange(len(bi)) * 5.0

    sub_rows, pred_rows = [], []
    for ts in sorted(pd.unique(subs)):
        tr, te = (subs != ts), (subs == ts)
        y_tr, y_te, s_tr = y[tr], y[te], subs[tr]
        if len(np.unique(y_te)) < 2 or len(np.unique(y_tr)) < 2:
            continue
        Xtr, Xte = X[tr].copy(), X[te].copy()
        med = np.nanmedian(Xtr, axis=0); med = np.where(np.isnan(med), 0.0, med)
        itr = np.where(np.isnan(Xtr)); Xtr[itr] = np.take(med, itr[1])
        ite = np.where(np.isnan(Xte)); Xte[ite] = np.take(med, ite[1])
        sc = StandardScaler()
        Xtr_s, Xte_s = sc.fit_transform(Xtr), sc.transform(Xte)

        gkf = GroupKFold(n_splits=min(5, len(np.unique(s_tr))))
        best_c, best_auc, best_oof = 0.1, -1.0, None
        for C_v in (0.01, 0.03, 0.1, 0.3, 1.0):
            oof = np.zeros(len(y_tr))
            for i_tr, i_va in gkf.split(Xtr_s, y_tr, groups=s_tr):
                clf = LogisticRegression(C=C_v, max_iter=500, class_weight="balanced", solver="lbfgs").fit(Xtr_s[i_tr], y_tr[i_tr])
                oof[i_va] = clf.predict_proba(Xtr_s[i_va])[:, 1]
            aucs = [roc_auc_score(y_tr[s_tr == s0], oof[s_tr == s0])
                    for s0 in np.unique(s_tr) if len(np.unique(y_tr[s_tr == s0])) == 2]
            sc_v = float(np.mean(aucs)) if aucs else 0.5
            if sc_v > best_auc:
                best_auc, best_c, best_oof = sc_v, C_v, oof

        thr = opt_threshold(y_tr, best_oof)
        clf_f = LogisticRegression(C=best_c, max_iter=600, class_weight="balanced", solver="lbfgs").fit(Xtr_s, y_tr)
        p_te = clf_f.predict_proba(Xte_s)[:, 1]
        sub_rows.append({"subject": ts, "bal_acc": balanced_accuracy_score(y_te, (p_te >= thr).astype(int)) * 100.0,
                         "auroc": roc_auc_score(y_te, p_te)})

        te_idx = np.where(te)[0]
        lg_te = safe_logit(p_te)
        for j, g_i in enumerate(te_idx):
            pred_rows.append({
                "run_id": "v7_g5_ica", "model": "Band power + LR", "variant": variant_tag,
                "seed": 0, "subject": ts, "window_idx": int(win_idx[g_i]),
                "block": "phone" if y_te[j] == 1 else "video", "t_start_s": float(t_start[g_i]),
                "y_true": int(y_te[j]), "prob": float(p_te[j]), "logit": float(lg_te[j]),
                "threshold": float(thr), "config_hash": f"C={best_c}",
            })
    return pd.DataFrame(sub_rows).set_index("subject"), pd.DataFrame(pred_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    r = Path(args.root)
    out_dir = r / "runs" / "v7" / "g5_ica_gate3"
    out_dir.mkdir(parents=True, exist_ok=True)

    cnt_p = r / "runs" / "v7" / "ica_v1" / "ica_component_counts.csv"
    if cnt_p.exists():
        cdf = pd.read_csv(cnt_p)
        print("-" * 72)
        print(" STEP 5 APPENDIX SUMMARY: ICA COMPONENTS REMOVED PER SUBJECT (S = 29)")
        print("-" * 72)
        cols = [c for c in cdf.columns if c.startswith(("n_ica", "n_rej", "n08_", "n07_"))]
        sdf_ica = pd.DataFrame([{"metric": c, "mean": cdf[c].mean(), "sd": cdf[c].std(),
                                 "median": cdf[c].median(), "min": cdf[c].min(), "max": cdf[c].max()} for c in cols])
        sdf_ica.to_csv(out_dir / "ica_component_summary.csv", index=False)
        print(sdf_ica.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    print("\n" + "=" * 90)
    print(" G5 (GATE 3 -- BAND POWER + LR): ORIGINAL vs ICA_V1 (p>=0.8 & p>=0.7, WITH & WITHOUT GAMMA)")
    print("-" * 72)
    orig_p = r / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz"
    ica08_p = r / "runs" / "v7" / "ica_v1" / "dataset_ica_v1_thr08.npz"
    ica07_p = r / "runs" / "v7" / "ica_v1" / "dataset_ica_v1_thr07.npz"

    res_map, all_preds = {}, []
    for tag, npz_p, dg in [
        ("orig_5band", orig_p, False), ("orig_no_gamma", orig_p, True),
        ("ica_v1_thr08_5band", ica08_p, False), ("ica_v1_thr08_no_gamma", ica08_p, True),
        ("ica_v1_thr07_5band", ica07_p, False), ("ica_v1_thr07_no_gamma", ica07_p, True),
    ]:
        if npz_p.exists():
            ps, pr = eval_bp_npz(npz_p, tag, drop_gamma=dg)
            res_map[tag] = ps; all_preds.append(pr)

    rows = []
    for tag, ps in res_map.items():
        ref_key = "orig_no_gamma" if "no_gamma" in tag else "orig_5band"
        bm, blo, bhi = bca_ci(ps["bal_acc"].values); am, alo, ahi = bca_ci(ps["auroc"].values)
        if tag == ref_key or ref_key not in res_map:
            dba = dblo = dbhi = dau = 0.0; p_ba = p_au = np.nan
        else:
            ref = res_map[ref_key]; ci = ps.index.intersection(ref.index)
            diff_b = (ps.loc[ci, "bal_acc"] - ref.loc[ci, "bal_acc"]).values
            diff_a = (ps.loc[ci, "auroc"] - ref.loc[ci, "auroc"]).values
            dba, dblo, dbhi = bca_ci(diff_b); dau, _, _ = bca_ci(diff_a)
            p_ba = float(wilcoxon(diff_b).pvalue) if np.any(diff_b != 0) else 1.0
            p_au = float(wilcoxon(diff_a).pvalue) if np.any(diff_a != 0) else 1.0
        rows.append({
            "variant": tag, "n_subs": len(ps), "bal_acc": bm, "ba_lo": blo, "ba_hi": bhi,
            "delta_ba_vs_orig": dba, "dba_lo": dblo, "dba_hi": dbhi, "p_wilcoxon_ba": p_ba,
            "auroc": am, "au_lo": alo, "au_hi": ahi, "delta_au_vs_orig": dau, "p_wilcoxon_au": p_au,
        })
    tdf = pd.DataFrame(rows)
    tdf.to_csv(out_dir / "g5_gate3_bandpower_ica_summary.csv", index=False)
    if all_preds:
        pd.concat(all_preds, ignore_index=True).to_csv(out_dir / "bp_ica_predictions.csv", index=False)
    print(tdf[["variant", "bal_acc", "delta_ba_vs_orig", "dba_lo", "dba_hi", "p_wilcoxon_ba", "auroc", "delta_au_vs_orig", "p_wilcoxon_au"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
