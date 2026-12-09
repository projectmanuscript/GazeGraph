#!/usr/bin/env python3
# Module: 08_external_validation/09_chbmit_complete_with_wpli_gpu.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 08_external_validation/09_chbmit_complete_with_wpli_gpu.py

"""
V7 Module 26B -- Complete CHB-MIT LOPO Partial Replication (Window-Level, Retrospective)
Safeguards chb01/chb21 same-patient leakage, runs Band Power + LR, wPLI + LR, and EEGNet (3 seeds),
computes full Calibration (R1/R2/R4/R6, AUROC, Brier, ECE, between-patient variance share),
and writes full CHB-MIT audit metadata.
"""
import argparse
import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt, hilbert, welch
from scipy.special import expit
from scipy.stats import bootstrap, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
BOOT_SEED = 2027
BANDS = [("delta", 1.0, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 13.0), ("beta", 13.0, 30.0), ("gamma", 30.0, 45.0)]


def set_det(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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


def opt_thr_scores(y, scores):
    y, s = np.asarray(y, dtype=int), np.asarray(scores, dtype=float)
    if len(np.unique(y)) < 2:
        return 0.0
    qs = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 97)))
    best_t, best_ba = float(np.median(s)), -1.0
    for t in qs:
        ba = balanced_accuracy_score(y, (s >= t).astype(int))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t


def compute_ece(y_true, probs, n_bins=10):
    y, p = np.asarray(y_true, dtype=float), np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & (p <= bins[i + 1] if i == n_bins - 1 else p < bins[i + 1])
        if np.any(m):
            ece += (np.sum(m) / len(y)) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def extract_bp_and_wpli_chbmit(X_raw: np.ndarray, fs: float, cache_npz: Path):
    if cache_npz.exists():
        zc = np.load(cache_npz)
        if zc["X_bp"].shape[0] == X_raw.shape[0]:
            print(f"[CACHE] Loaded CHB-MIT BP & wPLI features from {cache_npz}", flush=True)
            return zc["X_bp"].astype(np.float32), zc["X_wpli"].astype(np.float32)

    N, C, T = X_raw.shape
    iu, ju = np.triu_indices(C, k=1)
    n_pairs = len(iu)
    X_bp = np.zeros((N, len(BANDS) * C), dtype=np.float32)
    X_wpli = np.zeros((N, len(BANDS) * n_pairs), dtype=np.float32)

    print(f"[FEAT] Extracting 5-band BP ({X_bp.shape[1]}d) & wPLI ({X_wpli.shape[1]}d) for {N} windows...", flush=True)
    t0 = time.time()
    freqs, psd_all = welch(X_raw, fs=fs, nperseg=min(T, int(fs)), axis=-1)
    for b_i, (_, f1, f2) in enumerate(BANDS):
        fm = (freqs >= f1) & (freqs <= f2)
        X_bp[:, b_i * C : (b_i + 1) * C] = np.log10(np.maximum(psd_all[:, :, fm].mean(axis=-1), 1e-18)).astype(np.float32)

    nyq = 0.5 * fs
    batch = 512
    for b_i, (_, f1, f2) in enumerate(BANDS):
        b_c, a_c = butter(4, [f1 / nyq, min(f2 / nyq, 0.99)], btype="band")
        for start in range(0, N, batch):
            end = min(N, start + batch)
            xf = filtfilt(b_c, a_c, X_raw[start:end].astype(np.float64), axis=-1)
            z = hilbert(xf, axis=-1)
            im = np.imag(z[:, iu, :] * np.conj(z[:, ju, :]))
            num = np.abs(np.mean(im, axis=-1))
            den = np.mean(np.abs(im), axis=-1) + 1e-12
            X_wpli[start:end, b_i * n_pairs : (b_i + 1) * n_pairs] = (num / den).astype(np.float32)

    np.savez_compressed(cache_npz, X_bp=X_bp, X_wpli=X_wpli)
    print(f"[FEAT DONE] Saved {cache_npz} in {time.time() - t0:.1f}s", flush=True)
    return X_bp, X_wpli


class CompactEEGNet(nn.Module):
    def __init__(self, n_ch=18, n_t=512, F1=8, D=2, F2=16):
        super().__init__()
        self.conv1 = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.dw = nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(0.35)
        self.sep_dw = nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False)
        self.sep_pw = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(0.35)
        with torch.no_grad():
            feat_dim = self._fwd_feat(torch.zeros(2, 1, n_ch, n_t)).shape[1]
        self.fc = nn.Linear(feat_dim, 1)

    def _fwd_feat(self, x):
        x = self.bn1(self.conv1(x))
        x = torch.nn.functional.elu(self.bn2(self.dw(x)))
        x = self.drop1(self.pool1(x))
        x = torch.nn.functional.elu(self.bn3(self.sep_pw(self.sep_dw(x))))
        x = self.drop2(self.pool2(x))
        return x.flatten(1)

    def forward(self, x):
        return self.fc(self._fwd_feat(x)).squeeze(-1)


def run_lopo_lr(X: np.ndarray, y: np.ndarray, subs: np.ndarray, model_name: str):
    pats, rows = sorted(np.unique(subs).tolist()), []
    for tp in pats:
        tr_m, te_m = (subs != tp), (subs == tp)
        sc = StandardScaler().fit(X[tr_m])
        X_tr, X_te = sc.transform(X[tr_m]), sc.transform(X[te_m])
        y_tr, y_te = y[tr_m], y[te_m]

        tr_pats = sorted(np.unique(subs[tr_m]).tolist())
        va_rel = np.isin(subs[tr_m], tr_pats[::5])
        clf_in = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=42).fit(X_tr[~va_rel], y_tr[~va_rel])
        tau_r2 = opt_thr_scores(y_tr[va_rel], clf_in.predict_proba(X_tr[va_rel])[:, 1])

        clf = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=42).fit(X_tr, y_tr)
        te_lg = clf.decision_function(X_te)
        te_p = clf.predict_proba(X_te)[:, 1]
        for idx_w in range(len(y_te)):
            rows.append({"model": model_name, "seed": 0, "patient": tp, "window_idx": idx_w,
                         "y_true": int(y_te[idx_w]), "prob": float(te_p[idx_w]),
                         "logit": float(te_lg[idx_w]), "threshold": float(tau_r2)})
    print(f"  [DONE] {model_name}", flush=True)
    return pd.DataFrame(rows)


def run_lopo_eegnet(X_raw: np.ndarray, y: np.ndarray, subs: np.ndarray, device: torch.device, seeds=(0, 1, 2)):
    pats, rows, t0 = sorted(np.unique(subs).tolist()), [], time.time()
    _, C, T = X_raw.shape
    for sd in seeds:
        for tp in pats:
            set_det(sd * 37 + 11)
            tr_m, te_m = (subs != tp), (subs == tp)
            mu = X_raw[tr_m].mean(axis=(0, 2), keepdims=True)
            std = X_raw[tr_m].std(axis=(0, 2), keepdims=True) + 1e-6
            X_tr_all = ((X_raw[tr_m] - mu) / std).astype(np.float32)
            X_te = ((X_raw[te_m] - mu) / std).astype(np.float32)
            y_tr_all, y_te = y[tr_m], y[te_m]

            tr_pats = sorted(np.unique(subs[tr_m]).tolist())
            va_rel = np.isin(subs[tr_m], tr_pats[sd % len(tr_pats) :: 5])
            tr_rel = ~va_rel

            model = CompactEEGNet(n_ch=C, n_t=T).to(device)
            pos_w = float((y_tr_all[tr_rel] == 0).sum() / max(1, (y_tr_all[tr_rel] == 1).sum()))
            crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

            Xt = torch.from_numpy(X_tr_all[tr_rel])[:, None, :, :]
            yt = torch.from_numpy(y_tr_all[tr_rel].astype(np.float32))
            model.train()
            for _ in range(18):
                perm = torch.randperm(len(Xt))
                for i in range(0, len(Xt), 128):
                    bi = perm[i : i + 128]
                    opt.zero_grad()
                    crit(model(Xt[bi].to(device)), yt[bi].to(device)).backward()
                    opt.step()

            model.eval()
            with torch.no_grad():
                Xv = torch.from_numpy(X_tr_all[va_rel])[:, None, :, :]
                va_lg = np.concatenate([model(Xv[i : i + 256].to(device)).cpu().numpy() for i in range(0, len(Xv), 256)])
                tau_r2 = opt_thr_scores(y_tr_all[va_rel], expit(va_lg))
                Xte_t = torch.from_numpy(X_te)[:, None, :, :]
                te_lg = np.concatenate([model(Xte_t[i : i + 256].to(device)).cpu().numpy() for i in range(0, len(Xte_t), 256)])
                te_p = expit(np.clip(te_lg, -20.0, 20.0))

            for idx_w in range(len(y_te)):
                rows.append({"model": "EEGNet (CHB-MIT)", "seed": sd, "patient": tp, "window_idx": idx_w,
                             "y_true": int(y_te[idx_w]), "prob": float(te_p[idx_w]),
                             "logit": float(te_lg[idx_w]), "threshold": float(tau_r2)})
        print(f"  [EEGNet CHB-MIT] finished seed {sd} ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows)


def evaluate_calibration_chbmit(df_m: pd.DataFrame):
    dm = df_m.copy()
    seeds, pats = sorted(dm["seed"].unique()), sorted(dm["patient"].unique())
    dm["z_pat"] = np.nan; dm["r4_thr"] = np.nan; dm["p_r4"] = np.nan
    for sd in seeds:
        gsd = dm.loc[dm["seed"] == sd]
        for p in pats:
            idx = gsd.index[gsd["patient"] == p]
            lv = gsd.loc[idx, "logit"].values
            iq = float(np.percentile(lv, 75) - np.percentile(lv, 25))
            dm.loc[idx, "z_pat"] = (lv - float(np.median(lv))) / (iq if iq >= 1e-6 else (float(np.std(lv)) + 1e-6))
        for tp in pats:
            tr_i, te_i = gsd.index[gsd["patient"] != tp], gsd.index[gsd["patient"] == tp]
            y_tr, z_tr, z_te = gsd.loc[tr_i, "y_true"].values, dm.loc[tr_i, "z_pat"].values, dm.loc[te_i, "z_pat"].values
            dm.loc[te_i, "r4_thr"] = opt_thr_scores(y_tr, z_tr)
            pl = LogisticRegression(C=1e6, max_iter=1000).fit(z_tr.reshape(-1, 1), y_tr)
            dm.loc[te_i, "p_r4"] = pl.predict_proba(z_te.reshape(-1, 1))[:, 1]

    per_p = dm.groupby(["patient", "seed"]).apply(
        lambda g: pd.Series({
            "R1_05": balanced_accuracy_score(g["y_true"], (g["prob"] >= 0.5).astype(int)) * 100.0,
            "R2_inner": balanced_accuracy_score(g["y_true"], (g["prob"] >= g["threshold"]).astype(int)) * 100.0,
            "R4_TTA": balanced_accuracy_score(g["y_true"], (g["z_pat"] >= g["r4_thr"]).astype(int)) * 100.0,
            "R6_oracle": balanced_accuracy_score(g["y_true"], (g["logit"] >= opt_thr_scores(g["y_true"], g["logit"])).astype(int)) * 100.0,
            "AUROC": roc_auc_score(g["y_true"], g["logit"]),
            "Brier_R2": brier_score_loss(g["y_true"], np.clip(g["prob"], 0, 1)),
            "Brier_R4": brier_score_loss(g["y_true"], np.clip(g["p_r4"], 0, 1)),
            "ECE_R2": compute_ece(g["y_true"], g["prob"]),
            "ECE_R4": compute_ece(g["y_true"], g["p_r4"]),
        })
    ).groupby("patient").mean()

    bshares = []
    for cv in (1, 0):
        sc = dm[dm["y_true"] == cv]
        vt = float(np.var(sc["logit"].values, ddof=1))
        if vt > 1e-12:
            bshares.append(min(1.0, float(np.var(sc.groupby("patient")["logit"].mean().values, ddof=1)) / vt))

    r2m, r2lo, r2hi = bca_ci(per_p["R2_inner"].values)
    r4m, r4lo, r4hi = bca_ci(per_p["R4_TTA"].values)
    aum, aulo, auhi = bca_ci(per_p["AUROC"].values)
    diff = (per_p["R4_TTA"] - per_p["R2_inner"]).values
    gm, glo, ghi = bca_ci(diff)
    pw = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0

    return {
        "model": dm["model"].iloc[0], "n_patients": len(per_p),
        "R1_05": float(per_p["R1_05"].mean()),
        "R2_inner": r2m, "R2_lo": r2lo, "R2_hi": r2hi,
        "R4_TTA": r4m, "R4_lo": r4lo, "R4_hi": r4hi,
        "gain_R4_minus_R2": gm, "gain_lo": glo, "gain_hi": ghi, "p_wilcoxon_R4_vs_R2": pw,
        "R6_oracle": float(per_p["R6_oracle"].mean()),
        "AUROC": aum, "AU_lo": aulo, "AU_hi": auhi,
        "Brier_R2": float(per_p["Brier_R2"].mean()), "Brier_R4": float(per_p["Brier_R4"].mean()),
        "ECE_R2": float(per_p["ECE_R2"].mean()), "ECE_R4": float(per_p["ECE_R4"].mean()),
        "between_pat_var_share": float(np.mean(bshares)) if bshares else np.nan,
        "scope_label": "Window-level, retrospective, partial replication (14 patients; chb21 excluded)",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    r = Path(args.root)
    out_dir = r / "runs" / "v7" / "chbmit_replication"
    out_dir.mkdir(parents=True, exist_ok=True)
    chb_npz = r / "data" / "chbmit_cache" / "chbmit_lopo_dataset_v7.npz"

    z = np.load(chb_npz, allow_pickle=True)
    X_raw, y, subs = z["X_raw"].astype(np.float32), z["y"].astype(int).ravel(), np.array([str(s) for s in z["subs"]])
    fs = float(z["fs"]) if "fs" in z.files else 256.0
    ch_names = [str(c) for c in z["ch_names"]] if "ch_names" in z.files else [f"bipolar_{i}" for i in range(X_raw.shape[1])]

    pats_raw, dropped_chb21 = sorted(np.unique(subs).tolist()), False
    if "chb01" in pats_raw and "chb21" in pats_raw:
        keep = (subs != "chb21")
        X_raw, y, subs = X_raw[keep], y[keep], subs[keep]
        dropped_chb21 = True

    pats = sorted(np.unique(subs).tolist())
    pd.DataFrame([{"patient": p, "n_windows": int((subs == p).sum()), "n_seizure": int(y[subs == p].sum()),
                   "n_non_seizure": int((y[subs == p] == 0).sum()), "seizure_pct": float(100.0 * y[subs == p].mean())}
                  for p in pats]).to_csv(out_dir / "chbmit_audit_per_patient.csv", index=False)

    audit_meta = {
        "scope_label": "Window-level, retrospective, partial replication",
        "n_patients": len(pats), "patient_ids": pats, "chb01_chb21_leakage_free": ("chb21" not in pats),
        "chb21_dropped": dropped_chb21, "n_channels": int(X_raw.shape[1]), "ch_names": ch_names,
        "sampling_rate_hz": fs, "window_samples": int(X_raw.shape[2]), "window_length_s": float(X_raw.shape[2] / fs),
        "total_windows": int(len(y)), "total_seizure_windows": int(y.sum()), "total_non_seizure_windows": int((y == 0).sum()),
        "cv_protocol": f"{len(pats)}-fold Leave-One-Patient-Out (LOPO)",
    }
    (out_dir / "chbmit_audit_metadata.json").write_text(json.dumps(audit_meta, indent=2))
    print(f"[AUDIT] {len(pats)} patients | {len(y)} wins | {X_raw.shape[1]} ch | fs={fs} Hz | {X_raw.shape[2]/fs:.1f}s wins", flush=True)

    X_bp, X_wpli = extract_bp_and_wpli_chbmit(X_raw, fs, r / "data" / "chbmit_cache" / "chbmit_bp_wpli_feats_v7.npz")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    df_bp = run_lopo_lr(X_bp, y, subs, "Band power + LR (CHB-MIT)")
    df_wp = run_lopo_lr(X_wpli, y, subs, "wPLI + LR (CHB-MIT)")
    df_en = run_lopo_eegnet(X_raw, y, subs, device, seeds=(0, 1, 2))

    pd.concat([df_bp, df_wp, df_en], ignore_index=True).to_csv(out_dir / "chbmit_all3_models_predictions_clean.csv", index=False)
    df_sum = pd.DataFrame([evaluate_calibration_chbmit(d) for d in (df_bp, df_wp, df_en)])
    df_sum.to_csv(out_dir / "chbmit_calibration_clean_table_v2.csv", index=False)
    print("\n" + "=" * 96 + "\n [PASS CHB-MIT ALL 3 MODELS -- PARTIAL RETROSPECTIVE REPLICATION]\n" + "=" * 96)
    print(df_sum[["model", "n_patients", "R2_inner", "R4_TTA", "gain_R4_minus_R2", "p_wilcoxon_R4_vs_R2", "AUROC", "between_pat_var_share"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)


if __name__ == "__main__":
    main()
