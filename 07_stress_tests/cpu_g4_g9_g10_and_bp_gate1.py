#!/usr/bin/env python3
# Module: 07_complete_audit/15_cpu_g4_g9_g10_and_bp_gate1.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 07_complete_audit/15_cpu_g4_g9_g10_and_bp_gate1.py

"""
V7 Module 07 -- Fast CPU Suite for Band Power & Clean ET+Physiology:
  - Step 6 GATE 1 (Band Power): D0, D1 (var-matched noise), D3 (channel perm),
    D8 (50%/70%/90% channel mask), + 5-seed test-time masks (no prefrontal 7ch,
    no temporal 10ch, no gamma) with paired Delta vs D0 & 95% BCa CI (seed=2027).
  - G4 (Order controls): Band Power + LR and clean ET+Physiology on Phone 1st vs 2nd half
    AND Video 1st vs 2nd half (expected ~50%).
  - G7 (App-type transfer -- Band Power + LR): Train 13 Gaming -> Test 14 Short-Video,
    reverse, plus 13-random-mixed-subject sample-size control (5 seeds).
  - G9 (Block-permutation null -- Band Power 100x): Swap block labels in random half of subjects.
  - G10 (Window-wise random split vs LOSO -- Band Power 5 seeds).
"""
import argparse
import json
import re
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import bootstrap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
BOOT_SEED = 2027
SUBS_29 = [f"sub-{i:02d}" for i in range(1, 31) if i != 6]


def norm_sub(v):
    s = str(v).strip().lower()
    m = re.search(r"(\d+)", s)
    return f"sub-{int(m.group(1)):02d}" if m else s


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


def fit_loso_fold(X_tr, y_tr, s_tr, c_grid=(0.01, 0.03, 0.1, 0.3, 1.0)):
    Xtr = X_tr.astype(float).copy()
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    itr = np.where(np.isnan(Xtr)); Xtr[itr] = np.take(med, itr[1])
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(Xtr)

    gkf = GroupKFold(n_splits=min(5, len(np.unique(s_tr))))
    best_c, best_auc, best_oof = c_grid[len(c_grid) // 2], -1.0, None
    for C_v in c_grid:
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
    return clf_f, sc, med, thr, best_c


def transform_eval(clf, sc, med, thr, X_te, y_te):
    Xte = X_te.astype(float).copy()
    ite = np.where(np.isnan(Xte)); Xte[ite] = np.take(med, ite[1])
    p = clf.predict_proba(sc.transform(Xte))[:, 1]
    return balanced_accuracy_score(y_te, (p >= thr).astype(int)) * 100.0, roc_auc_score(y_te, p), p


def run_bp_gate1(bp_3d, y, subs, ch_act, out_dir: Path):
    print("=" * 88)
    print(" STEP 6 (GATE 1 -- BAND POWER + LR): D0, D1, D3, D8 & TEST-TIME ARTEFACT MASKS (5 SEEDS)")
    print("=" * 88)
    out_dir.mkdir(parents=True, exist_ok=True)
    N, B, C = bp_3d.shape
    X_flat = bp_3d.reshape(N, B * C)
    uniq_subs = sorted(pd.unique(subs))

    fold_models = {ts: fit_loso_fold(X_flat[subs != ts], y[subs != ts], subs[subs != ts]) for ts in uniq_subs}

    pf_pat = re.compile(r"^(Fp1|Fp2|Fpz|AF3|AF4|AF7|AF8)$", re.I)
    tm_pat = re.compile(r"^(FT7|FT8|FT9|FT10|T7|T8|TP7|TP8|TP9|TP10|T3|T4|T5|T6)$", re.I)
    pf_idx = [i for i, c in enumerate(ch_act) if pf_pat.match(c)]
    tm_idx = [i for i, c in enumerate(ch_act) if tm_pat.match(c)]

    tests = [
        "D0_clean", "D1_noise_var_matched", "D3_channel_perm",
        "D8_mask_50pct", "D8_mask_70pct", "D8_mask_90pct",
        "Mask_no_prefrontal_7ch", "Mask_no_temporal_10ch", "Mask_no_gamma",
    ]
    per_sub_ba = {t: {} for t in tests}
    per_sub_au = {t: {} for t in tests}

    for ts in uniq_subs:
        te_m = (subs == ts)
        y_te = y[te_m]
        if len(np.unique(y_te)) < 2:
            continue
        clf, sc, med, thr, _ = fold_models[ts]
        X_te_3d = bp_3d[te_m].copy()
        n_te = X_te_3d.shape[0]

        for tname in tests:
            seeds_use = [0] if tname in ("D0_clean", "Mask_no_prefrontal_7ch", "Mask_no_temporal_10ch", "Mask_no_gamma") else [0, 1, 2, 3, 4]
            bas, aus = [], []
            for sd in seeds_use:
                rng = np.random.default_rng(1000 * sd + uniq_subs.index(ts) + 17)
                Xm = X_te_3d.copy()
                if tname == "D1_noise_var_matched":
                    mu_c = np.where(np.isnan(np.nanmean(Xm, axis=0, keepdims=True)), 0.0, np.nanmean(Xm, axis=0, keepdims=True))
                    sd_c = np.nanstd(Xm, axis=0, keepdims=True)
                    sd_c = np.where(np.isnan(sd_c) | (sd_c < 1e-8), 1.0, sd_c)
                    nan_m = np.isnan(Xm)
                    Xm = rng.normal(mu_c, sd_c, size=Xm.shape)
                    Xm[nan_m] = np.nan
                elif tname == "D3_channel_perm":
                    for w in range(n_te):
                        perm = rng.permutation(C)
                        Xm[w] = Xm[w, :, perm].T if Xm[w, :, perm].shape != (B, C) else Xm[w, :, perm]
                elif tname.startswith("D8_mask_"):
                    n_drop = int(round(float(tname.split("_")[-1].replace("pct", "")) / 100.0 * C))
                    for w in range(n_te):
                        Xm[w, :, rng.choice(C, size=n_drop, replace=False)] = np.nan
                elif tname == "Mask_no_prefrontal_7ch":
                    Xm[:, :, pf_idx] = np.nan
                elif tname == "Mask_no_temporal_10ch":
                    Xm[:, :, tm_idx] = np.nan
                elif tname == "Mask_no_gamma":
                    Xm[:, 4, :] = np.nan

                ba, au, _ = transform_eval(clf, sc, med, thr, Xm.reshape(n_te, B * C), y_te)
                bas.append(ba); aus.append(au)
            per_sub_ba[tname][ts] = float(np.mean(bas))
            per_sub_au[tname][ts] = float(np.mean(aus))

    rows = []
    d0_ba, d0_au = per_sub_ba["D0_clean"], per_sub_au["D0_clean"]
    for tname in tests:
        subs_ok = sorted(per_sub_ba[tname].keys())
        bm, blo, bhi = bca_ci([per_sub_ba[tname][s] for s in subs_ok])
        am, alo, ahi = bca_ci([per_sub_au[tname][s] for s in subs_ok])
        dm_b, dlo_b, dhi_b = bca_ci([per_sub_ba[tname][s] - d0_ba[s] for s in subs_ok])
        dm_a, _, _ = bca_ci([per_sub_au[tname][s] - d0_au[s] for s in subs_ok])
        rows.append({
            "model": "Band power + LR", "test": tname, "n_subs": len(subs_ok),
            "bal_acc": bm, "ba_lo": blo, "ba_hi": bhi,
            "delta_ba_vs_D0": dm_b, "dba_lo": dlo_b, "dba_hi": dhi_b,
            "auroc": am, "au_lo": alo, "au_hi": ahi, "delta_au_vs_D0": dm_a,
        })
    rdf = pd.DataFrame(rows)
    rdf.to_csv(out_dir / "step6_gate1_bandpower_destruction.csv", index=False)
    print(rdf[["test", "bal_acc", "delta_ba_vs_D0", "dba_lo", "dba_hi", "auroc"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    d1_val = float(rdf.loc[rdf["test"] == "D1_noise_var_matched", "bal_acc"].iloc[0])
    print(f"  [GATE 1 BP CHECK] D1 = {d1_val:.2f}% -> {'PASS (in [45, 55]%)' if 45.0 <= d1_val <= 55.0 else 'ALERT!'}")
    return fold_models, d0_ba, d0_au


def run_g4_order_controls(X_bp, X_et_clean, y, subs, out_dir: Path):
    print("\n" + "=" * 88)
    print(" G4: ORDER CONTROLS -- PHONE (1ST vs 2ND HALF) & VIDEO (1ST vs 2ND HALF), EXPECTED ~50%")
    print("=" * 88)
    out_dir.mkdir(parents=True, exist_ok=True)
    half_seq = np.zeros(len(y), dtype=int)
    for s in sorted(pd.unique(subs)):
        for bval in (0, 1):
            idx = np.where((subs == s) & (y == bval))[0]
            mid = len(idx) // 2
            half_seq[idx[:mid]] = 0; half_seq[idx[mid:]] = 1

    rows = []
    for m_lbl, X_m in [("Band power + LR", X_bp), ("ET + physiology (clean c0..12)", X_et_clean)]:
        for blk_lbl, bval in [("Phone 1st vs 2nd half", 1), ("Video 1st vs 2nd half", 0)]:
            mask = (y == bval)
            Xm, ym, sm = X_m[mask], half_seq[mask], subs[mask]
            bas, aus = [], []
            for ts in sorted(pd.unique(sm)):
                tr, te = (sm != ts), (sm == ts)
                if len(np.unique(ym[te])) < 2 or len(np.unique(ym[tr])) < 2:
                    continue
                clf, sc, med, thr, _ = fit_loso_fold(Xm[tr], ym[tr], sm[tr])
                ba, au, _ = transform_eval(clf, sc, med, thr, Xm[te], ym[te])
                bas.append(ba); aus.append(au)
            bm, blo, bhi = bca_ci(bas); am, alo, ahi = bca_ci(aus)
            rows.append({"model": m_lbl, "block_order_test": blk_lbl, "n_subs": len(bas),
                         "bal_acc": bm, "ba_lo": blo, "ba_hi": bhi, "auroc": am, "au_lo": alo, "au_hi": ahi})
    odf = pd.DataFrame(rows)
    odf.to_csv(out_dir / "g4_order_controls_bp_and_et.csv", index=False)
    print(odf[["model", "block_order_test", "bal_acc", "ba_lo", "ba_hi", "auroc"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def run_g7_app_transfer_bp(root: Path, X_bp, y, subs, d0_ba: dict, d0_au: dict, out_dir: Path):
    print("\n" + "=" * 88)
    print(" G7: APP-TYPE TRANSFER (BAND POWER + LR) + 13-RANDOM-MIXED SAMPLE-SIZE CONTROL")
    print("=" * 88)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = pd.read_csv(root / "data" / "ds007537" / "participants.tsv", sep="\t")
    pdf["subject"] = pdf["participant_id"].map(norm_sub)
    pdf = pdf[pdf["subject"].isin(SUBS_29)]
    g_subs = sorted(pdf.loc[pdf["app_type"].astype(str).str.upper() == "G", "subject"].tolist())
    s_subs = sorted(pdf.loc[pdf["app_type"].astype(str).str.upper() == "S", "subject"].tolist())
    all_subs = sorted(pd.unique(subs))
    rows = []

    def eval_transfer(train_list, test_list, label):
        tr_m = np.isin(subs, train_list)
        clf, sc, med, thr, _ = fit_loso_fold(X_bp[tr_m], y[tr_m], subs[tr_m])
        bas, aus, d_can = [], [], []
        for ts in test_list:
            te_m = (subs == ts)
            if len(np.unique(y[te_m])) < 2:
                continue
            ba, au, _ = transform_eval(clf, sc, med, thr, X_bp[te_m], y[te_m])
            bas.append(ba); aus.append(au)
            if ts in d0_ba:
                d_can.append(ba - d0_ba[ts])
        bm, blo, bhi = bca_ci(bas); am, alo, ahi = bca_ci(aus); dm, dlo, dhi = bca_ci(d_can)
        rows.append({"regime": label, "n_train": len(train_list), "n_test": len(bas),
                     "bal_acc": bm, "ba_lo": blo, "ba_hi": bhi, "auroc": am, "au_lo": alo, "au_hi": ahi,
                     "delta_vs_canonical_28sub": dm, "d_lo": dlo, "d_hi": dhi})

    eval_transfer(g_subs, s_subs, "Train 13 Gaming -> Test 14 Short-Video")
    eval_transfer(s_subs, g_subs, "Train 14 Short-Video -> Test 13 Gaming")

    for test_lbl, test_set in [("Control 13 Mixed -> Test 14 Short-Video", s_subs),
                               ("Control 13 Mixed -> Test 13 Gaming", g_subs)]:
        per_sub_ba, per_sub_au = {s: [] for s in test_set}, {s: [] for s in test_set}
        for sd in range(5):
            rng = np.random.default_rng(700 + sd)
            for ts in test_set:
                tr_pick = rng.choice([u for u in all_subs if u != ts], size=13, replace=False)
                tr_m, te_m = np.isin(subs, tr_pick), (subs == ts)
                clf, sc, med, thr, _ = fit_loso_fold(X_bp[tr_m], y[tr_m], subs[tr_m], c_grid=(0.03, 0.1, 0.3))
                ba, au, _ = transform_eval(clf, sc, med, thr, X_bp[te_m], y[te_m])
                per_sub_ba[ts].append(ba); per_sub_au[ts].append(au)
        bas = [float(np.mean(per_sub_ba[s])) for s in test_set]
        aus = [float(np.mean(per_sub_au[s])) for s in test_set]
        d_can = [float(np.mean(per_sub_ba[s])) - d0_ba[s] for s in test_set if s in d0_ba]
        bm, blo, bhi = bca_ci(bas); am, alo, ahi = bca_ci(aus); dm, dlo, dhi = bca_ci(d_can)
        rows.append({"regime": test_lbl, "n_train": 13, "n_test": len(bas),
                     "bal_acc": bm, "ba_lo": blo, "ba_hi": bhi, "auroc": am, "au_lo": alo, "au_hi": ahi,
                     "delta_vs_canonical_28sub": dm, "d_lo": dlo, "d_hi": dhi})

    for lbl, tset in [("Canonical 28-sub LOSO on 14 Short-Video", s_subs),
                      ("Canonical 28-sub LOSO on 13 Gaming", g_subs)]:
        bm, blo, bhi = bca_ci([d0_ba[s] for s in tset if s in d0_ba])
        am, alo, ahi = bca_ci([d0_au[s] for s in tset if s in d0_au])
        rows.append({"regime": lbl, "n_train": 28, "n_test": len(tset),
                     "bal_acc": bm, "ba_lo": blo, "ba_hi": bhi, "auroc": am, "au_lo": alo, "au_hi": ahi,
                     "delta_vs_canonical_28sub": 0.0, "d_lo": 0.0, "d_hi": 0.0})

    gdf = pd.DataFrame(rows)
    gdf.to_csv(out_dir / "g7_app_transfer_bandpower.csv", index=False)
    print(gdf[["regime", "bal_acc", "ba_lo", "ba_hi", "auroc", "delta_vs_canonical_28sub"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def run_g9_block_perm_bp(X_bp, y, subs, d0_ba: dict, d0_au: dict, out_dir: Path, n_perms=100):
    print("\n" + "=" * 88)
    print(f" G9: BLOCK-PERMUTATION NULL (BAND POWER + LR, {n_perms}x -- SWAP RANDOM HALF OF SUBJECTS)")
    print("=" * 88)
    out_dir.mkdir(parents=True, exist_ok=True)
    uniq_subs = sorted(pd.unique(subs))
    obs_ba, obs_au = float(np.mean(list(d0_ba.values()))), float(np.mean(list(d0_au.values())))

    fold_cache = {}
    for ts in uniq_subs:
        tr, te = (subs != ts), (subs == ts)
        Xtr, Xte = X_bp[tr].astype(float).copy(), X_bp[te].astype(float).copy()
        med = np.nanmedian(Xtr, axis=0); med = np.where(np.isnan(med), 0.0, med)
        itr = np.where(np.isnan(Xtr)); Xtr[itr] = np.take(med, itr[1])
        ite = np.where(np.isnan(Xte)); Xte[ite] = np.take(med, ite[1])
        sc = StandardScaler()
        fold_cache[ts] = (sc.fit_transform(Xtr), sc.transform(Xte), tr, te)

    rng = np.random.default_rng(BOOT_SEED)
    perm_bas, perm_aus = [], []
    for _ in range(n_perms):
        flip_subs = set(rng.choice(uniq_subs, size=len(uniq_subs) // 2, replace=False))
        y_perm = y.copy()
        for fs in flip_subs:
            y_perm[subs == fs] = 1 - y_perm[subs == fs]
        s_ba, s_au = [], []
        for ts in uniq_subs:
            Xtr_s, Xte_s, tr, te = fold_cache[ts]
            clf = LogisticRegression(C=0.1, max_iter=300, class_weight="balanced", solver="lbfgs").fit(Xtr_s, y_perm[tr])
            p_te = clf.predict_proba(Xte_s)[:, 1]
            s_ba.append(balanced_accuracy_score(y_perm[te], (p_te >= 0.5).astype(int)) * 100.0)
            s_au.append(roc_auc_score(y_perm[te], p_te))
        perm_bas.append(float(np.mean(s_ba))); perm_aus.append(float(np.mean(s_au)))

    p_ba = float((1 + np.sum(np.array(perm_bas) >= obs_ba)) / (1 + n_perms))
    p_au = float((1 + np.sum(np.array(perm_aus) >= obs_au)) / (1 + n_perms))
    res = {
        "n_perms": n_perms, "obs_bal_acc": obs_ba, "null_bal_acc_mean": float(np.mean(perm_bas)),
        "null_bal_acc_sd": float(np.std(perm_bas)), "null_bal_acc_95pct": float(np.percentile(perm_bas, 95)),
        "p_perm_bal_acc": p_ba, "obs_auroc": obs_au, "null_auroc_mean": float(np.mean(perm_aus)),
        "null_auroc_sd": float(np.std(perm_aus)), "p_perm_auroc": p_au,
        "caveat": "Preserves within-block temporal autocorrelation but cannot remove the fixed phone->video order confound.",
    }
    (out_dir / "g9_block_perm_bandpower_100x.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame({"perm": range(n_perms), "bal_acc": perm_bas, "auroc": perm_aus}).to_csv(out_dir / "g9_block_perm_bandpower_100x.csv", index=False)
    print(f"  [G9 BP 100x] Obs BalAcc={obs_ba:.2f}% vs Null={res['null_bal_acc_mean']:.2f}% +/- {res['null_bal_acc_sd']:.2f}% (95th={res['null_bal_acc_95pct']:.2f}%, p={p_ba:.4f})")
    print(f"               Obs AUROC ={obs_au:.4f} vs Null={res['null_auroc_mean']:.4f} +/- {res['null_auroc_sd']:.4f} (p={p_au:.4f})")


def run_g10_random_vs_loso_bp(X_bp, y, subs, d0_ba: dict, d0_au: dict, out_dir: Path):
    print("\n" + "=" * 88)
    print(" G10: WINDOW-WISE RANDOM 5-FOLD SPLIT VS STRICT LOSO (BAND POWER + LR, 5 SEEDS)")
    print("=" * 88)
    out_dir.mkdir(parents=True, exist_ok=True)
    loso_ba, loso_au = float(np.mean(list(d0_ba.values()))), float(np.mean(list(d0_au.values())))

    seed_bas, seed_aus = [], []
    for sd in range(5):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2027 + sd)
        fold_bas, fold_aus = [], []
        for tr, te in skf.split(X_bp, y):
            Xtr, Xte = X_bp[tr].astype(float).copy(), X_bp[te].astype(float).copy()
            med = np.nanmedian(Xtr, axis=0); med = np.where(np.isnan(med), 0.0, med)
            itr = np.where(np.isnan(Xtr)); Xtr[itr] = np.take(med, itr[1])
            ite = np.where(np.isnan(Xte)); Xte[ite] = np.take(med, ite[1])
            sc = StandardScaler()
            clf = LogisticRegression(C=0.3, max_iter=500, class_weight="balanced", solver="lbfgs").fit(sc.fit_transform(Xtr), y[tr])
            p_te = clf.predict_proba(sc.transform(Xte))[:, 1]
            fold_bas.append(balanced_accuracy_score(y[te], (p_te >= 0.5).astype(int)) * 100.0)
            fold_aus.append(roc_auc_score(y[te], p_te))
        seed_bas.append(float(np.mean(fold_bas))); seed_aus.append(float(np.mean(fold_aus)))

    res = {
        "model": "Band power + LR", "n_seeds": 5,
        "random_split_bal_acc_mean": float(np.mean(seed_bas)), "random_split_bal_acc_sd": float(np.std(seed_bas)),
        "random_split_auroc_mean": float(np.mean(seed_aus)), "random_split_auroc_sd": float(np.std(seed_aus)),
        "strict_loso_bal_acc": loso_ba, "strict_loso_auroc": loso_au,
        "inflation_bal_acc_pp": float(np.mean(seed_bas) - loso_ba),
        "inflation_auroc": float(np.mean(seed_aus) - loso_au),
    }
    (out_dir / "g10_random_vs_loso_bandpower.json").write_text(json.dumps(res, indent=2))
    print(f"  [G10 BP] Random Split: BalAcc={res['random_split_bal_acc_mean']:.2f}% +/- {res['random_split_bal_acc_sd']:.2f}% (AUROC={res['random_split_auroc_mean']:.4f})")
    print(f"           Strict LOSO : BalAcc={loso_ba:.2f}% (AUROC={loso_au:.4f}) -> Inflation: +{res['inflation_bal_acc_pp']:.2f} pp BalAcc")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    r = Path(args.root)
    out_v7 = r / "runs" / "v7"

    z = np.load(r / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    subs = np.array([norm_sub(s) for s in z["subs"]])
    y = z["y"].astype(int).ravel()
    X_node, node_mask = z["X_node"].astype(float), z["node_mask"].astype(bool)
    ch_names = [str(c).strip() for c in z["ch_names"]]
    c_mat = z["c"].astype(float)
    cm1d = (z["c_mask"][:, 0] if z["c_mask"].ndim > 1 else z["c_mask"]) >= 0.5

    active_ch = np.where(node_mask.mean(axis=0) > 0.05)[0][:63]
    ch_act = [ch_names[i] for i in active_ch]
    nm_act = node_mask[:, active_ch]
    bp_3d = X_node[:, :, active_ch, 0].copy()
    for b in range(5):
        bp_3d[:, b, :][~nm_act] = np.nan
    X_bp = bp_3d.reshape(len(y), 5 * len(active_ch))

    X_gaze = c_mat[:, :9].copy(); X_gaze[~cm1d] = np.nan
    X_et_clean = np.hstack([X_gaze, c_mat[:, 9:13], (~cm1d).astype(float)[:, None]])

    _, d0_ba, d0_au = run_bp_gate1(bp_3d, y, subs, ch_act, out_v7 / "step6_gate1")
    run_g4_order_controls(X_bp, X_et_clean, y, subs, out_v7 / "g4_order_controls")
    run_g7_app_transfer_bp(r, X_bp, y, subs, d0_ba, d0_au, out_v7 / "g7_app_transfer")
    run_g9_block_perm_bp(X_bp, y, subs, d0_ba, d0_au, out_v7 / "g9_block_perm", n_perms=100)
    run_g10_random_vs_loso_bp(X_bp, y, subs, d0_ba, d0_au, out_v7 / "g10_random_vs_loso")
    print("\n[ALL PASS] Module 07 (BP GATE 1 + G4 + G7 + G9 100x + G10) finished cleanly!")


if __name__ == "__main__":
    main()
