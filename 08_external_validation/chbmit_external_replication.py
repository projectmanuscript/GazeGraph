#!/usr/bin/env python3
# Module: 08_external_validation/06_chbmit_external_replication.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 08_external_validation/06_chbmit_external_replication.py

"""
V7 Module 12 (v2) -- Bulletproof External Replication on CHB-MIT Scalp EEG (PhysioNet v1.0.0):
  - Forced IPv4 curl trying PhysioNet AWS Open Data S3 mirror FIRST, then PhysioNet direct.
  - Incremental per-patient NPZ cache (`data/chbmit_cache/per_patient_npz/`) -> 100% resume-safe.
  - Supports `--offline` if EDFs are downloaded locally and scp'd to `data/chbmit_cache/`.
  - Strict Leave-One-Patient-Out (LOPO) for Band power + LR & EEGNet (3 seeds, GPU).
  - Exact Step 7 calibration rules (R1-R6), between-patient logit variance split,
    pooled raw vs centred AUROC, Brier/ECE/slope/intercept, clean table & 600-DPI figure.
"""
import argparse
import gc
import re
import subprocess
import time
import warnings
import os
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch
from scipy.special import expit, logit as sp_logit
from scipy.stats import bootstrap, wilcoxon
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
BOOT_SEED = 2027
AWS_BASE = "https://physionet-open.s3.amazonaws.com/chbmit/1.0.0"
PHYSIO_BASE = "https://physionet.org/files/chbmit/1.0.0"

CANON_18_CH = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]
BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
PATIENTS_DEFAULT = [
    "chb01", "chb02", "chb03", "chb04", "chb05", "chb06", "chb07", "chb08",
    "chb09", "chb10", "chb11", "chb13", "chb14", "chb16", "chb18", "chb19",
    "chb20", "chb21", "chb22", "chb23", "chb24",
]


def safe_logit(p):
    return sp_logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6))


def fmt_p(p):
    if pd.isna(p):
        return "--"
    return "< 0.001" if float(p) < 0.001 else f"{float(p):.3f}"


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


def compute_ece(y_true, probs, n_bins=10):
    y, p = np.asarray(y_true, dtype=float), np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & (p <= bins[i + 1] if i == n_bins - 1 else p < bins[i + 1])
        if np.any(m):
            ece += (np.sum(m) / len(y)) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def cal_slope_intercept(y_true, logits):
    y = np.asarray(y_true, dtype=int)
    z = np.asarray(logits, dtype=float).reshape(-1, 1)
    if len(np.unique(y)) < 2 or np.std(z) < 1e-8:
        return np.nan, np.nan
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(z, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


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


def download_file_ipv4(rel_path: str, dst: Path, offline: bool = False, retries: int = 2) -> bool:
    if dst.exists() and dst.stat().st_size > 200:
        return True
    if offline:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for base in (AWS_BASE, PHYSIO_BASE):
        url = f"{base}/{rel_path}"
        for _ in range(retries):
            r = subprocess.run(
                ["curl", "-4", "-fsSL", "--connect-timeout", "12", "--max-time", "180", "-o", str(tmp), url],
                capture_output=True, text=True,
            )
            if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 200:
                tmp.rename(dst)
                return True
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            time.sleep(1.0)
    print(f"  [DL WARN] Could not download {rel_path} (AWS & PhysioNet failed)", flush=True)
    return False


def parse_chb_summary(summary_path: Path):
    txt = summary_path.read_text(errors="replace")
    files, cur_f, cur_start = {}, None, None
    for ln in txt.splitlines():
        m_f = re.match(r"File Name:\s*(\S+\.edf)", ln, re.I)
        if m_f:
            cur_f, cur_start = m_f.group(1).strip(), None
            continue
        m_s = re.search(r"Seizure\s*(?:\d+\s*)?Start Time:\s*(\d+)\s*seconds", ln, re.I)
        if m_s and cur_f:
            cur_start = int(m_s.group(1))
            continue
        m_e = re.search(r"Seizure\s*(?:\d+\s*)?End Time:\s*(\d+)\s*seconds", ln, re.I)
        if m_e and cur_f and cur_start is not None:
            files.setdefault(cur_f, []).append((cur_start, int(m_e.group(1))))
            cur_start = None
    return files


def extract_patient_windows(edf_files_dict: dict, pat: str, cache_dir: Path, max_files: int = 2,
                            offline: bool = False, win_s: float = 4.0, target_sfreq: float = 128.0, neg_ratio: int = 4):
    ranked = sorted(edf_files_dict.items(), key=lambda kv: sum(e - s for s, e in kv[1]), reverse=True)
    X_raw_l, X_bp_l, y_l, t_l = [], [], [], []
    used_files = 0

    for fname, intervals in ranked:
        if used_files >= max_files:
            break
        edf_p = cache_dir / pat / fname
        if not download_file_ipv4(f"{pat}/{fname}", edf_p, offline=offline):
            continue
        try:
            raw = mne.io.read_raw_edf(str(edf_p), preload=True, verbose=False)
        except Exception as e:
            print(f"    [EDF WARN] {pat}/{fname}: {e}", flush=True)
            continue

        ch_map = {}
        for idx, cname in enumerate(raw.ch_names):
            clean = re.sub(r"-\d+$", "", cname.strip().upper())
            if clean not in ch_map:
                ch_map[clean] = idx
        if not all(c in ch_map for c in CANON_18_CH):
            continue

        raw.filter(0.5, 45.0, fir_design="firwin", verbose=False)
        if abs(raw.info["sfreq"] - target_sfreq) > 1.0:
            raw.resample(target_sfreq, verbose=False)
        sf = float(raw.info["sfreq"])
        win_n, step_ictal = int(round(win_s * sf)), int(round(2.0 * sf))
        data_18 = raw.get_data()[[ch_map[c] for c in CANON_18_CH], :]
        n_times = data_18.shape[1]

        ictal_starts = []
        for s_sec, e_sec in intervals:
            s0, s1 = int(s_sec * sf), min(n_times, int(e_sec * sf))
            for st in range(s0, max(s0, s1 - win_n + 1), step_ictal):
                ictal_starts.append(st)
        if len(ictal_starts) < 4:
            continue

        buf = int(30.0 * sf)
        cand_neg = [st for st in range(0, n_times - win_n + 1, win_n)
                    if not any((s_sec * sf - buf) <= (st + win_n // 2) <= (e_sec * sf + buf) for s_sec, e_sec in intervals)]
        n_neg = min(len(cand_neg), max(20, neg_ratio * len(ictal_starts)))
        if n_neg < 8:
            continue
        neg_starts = [cand_neg[i] for i in np.linspace(0, len(cand_neg) - 1, n_neg, dtype=int)]

        def seg_to_feats(seg):
            seg_uv = np.clip(seg * 1e6, -500.0, 500.0).astype(np.float32)
            freqs, psd = welch(seg_uv, fs=sf, nperseg=min(256, seg_uv.shape[1]), axis=1)
            bp = np.zeros((18, 5), dtype=np.float32)
            for bi, (lo, hi) in enumerate(BANDS):
                fm = (freqs >= lo) & (freqs <= hi)
                bp[:, bi] = np.log10(np.maximum(np.mean(psd[:, fm], axis=1), 1e-12))
            return seg_uv, bp.reshape(-1)

        for st in ictal_starts:
            su, bp = seg_to_feats(data_18[:, st : st + win_n])
            X_raw_l.append(su); X_bp_l.append(bp); y_l.append(1); t_l.append(st / sf)
        for st in neg_starts:
            su, bp = seg_to_feats(data_18[:, st : st + win_n])
            X_raw_l.append(su); X_bp_l.append(bp); y_l.append(0); t_l.append(st / sf)
        used_files += 1

    if not y_l or sum(y_l) < 10:
        return None
    return {"X_raw": np.stack(X_raw_l), "X_bp": np.stack(X_bp_l), "y": np.array(y_l, dtype=int), "t_sec": np.array(t_l, dtype=float)}


def build_or_load_chbmit_cache(cache_dir: Path, max_patients: int = 14, max_files: int = 2, offline: bool = False):
    per_pat_dir = cache_dir / "per_patient_npz"
    per_pat_dir.mkdir(parents=True, exist_ok=True)
    X_raw_all, X_bp_all, y_all, sub_all, t_all, kept = [], [], [], [], [], []

    print("-" * 72)
    print(f" CHB-MIT DATA PREP (target={max_patients} patients, max_files={max_files}/pat, offline={offline})")
    print("=" * 90, flush=True)

    for pat in PATIENTS_DEFAULT:
        if len(kept) >= max_patients:
            break
        pat_npz = per_pat_dir / f"{pat}.npz"
        if pat_npz.exists():
            d = np.load(pat_npz)
            X_raw_all.append(d["X_raw"]); X_bp_all.append(d["X_bp"])
            y_all.append(d["y"]); t_all.append(d["t_sec"])
            sub_all.append(np.full(len(d["y"]), pat))
            kept.append(pat)
            print(f"  [{len(kept):2d}/{max_patients}] [CACHED] {pat}: {int(d['y'].sum())} seizure + {int((d['y']==0).sum())} non-seizure", flush=True)
            continue

        sum_p = cache_dir / pat / f"{pat}-summary.txt"
        if not download_file_ipv4(f"{pat}/{pat}-summary.txt", sum_p, offline=offline):
            continue
        sz_map = parse_chb_summary(sum_p)
        if not sz_map:
            continue
        print(f"  [EXTRACT] {pat} ({len(sz_map)} seizure EDFs available) ...", flush=True)
        d = extract_patient_windows(sz_map, pat, cache_dir, max_files=max_files, offline=offline)
        if d is None:
            print(f"    -> skipped {pat} (channel mismatch or <10 ictal windows)", flush=True)
            continue
        np.savez_compressed(pat_npz, **d)
        X_raw_all.append(d["X_raw"]); X_bp_all.append(d["X_bp"])
        y_all.append(d["y"]); t_all.append(d["t_sec"])
        sub_all.append(np.full(len(d["y"]), pat))
        kept.append(pat)
        print(f"  [{len(kept):2d}/{max_patients}] [OK] {pat}: {int(d['y'].sum())} seizure + {int((d['y']==0).sum())} non-seizure", flush=True)

    if len(kept) < 6:
        raise SystemExit(
            f"[FAIL] Only {len(kept)} CHB-MIT patients available! "
            "Use Plan B (Windows PowerShell downloader + scp), then rerun with --offline."
        )

    ds = {
        "X_raw": np.concatenate(X_raw_all, axis=0).astype(np.float32),
        "X_bp": np.concatenate(X_bp_all, axis=0).astype(np.float32),
        "y": np.concatenate(y_all, axis=0).astype(np.int64),
        "subs": np.concatenate(sub_all, axis=0),
        "t_sec": np.concatenate(t_all, axis=0).astype(np.float32),
    }
    np.savez_compressed(cache_dir / "chbmit_lopo_dataset_v7.npz", **ds)
    print(f"[PASS DATA] CHB-MIT ready: {len(kept)} patients, {len(ds['y'])} windows ({int(ds['y'].sum())} seizure)", flush=True)
    return ds


class CompactEEGNet(nn.Module):
    def __init__(self, n_ch: int = 18, n_t: int = 512, F1: int = 8, D: int = 2, F2: int = 16, dropout: float = 0.3):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(1, F1, kernel_size=(1, 64), padding=(0, 32), bias=False), nn.BatchNorm2d(F1))
        self.depthwise = nn.Sequential(
            nn.Conv2d(F1, F1 * D, kernel_size=(n_ch, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D),
            nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, kernel_size=(1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False), nn.BatchNorm2d(F2),
            nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(dropout),
        )
        with torch.no_grad():
            flat_d = self.separable(self.depthwise(self.conv1(torch.zeros(1, 1, n_ch, n_t)))).numel()
        self.head = nn.Linear(flat_d, 1)

    def forward(self, x):
        return self.head(self.separable(self.depthwise(self.conv1(x))).flatten(1)).squeeze(-1)


def run_lopo_models(ds: dict, device: torch.device, epochs: int = 25):
    subs, y = ds["subs"], ds["y"].astype(int)
    X_bp, X_raw = ds["X_bp"].astype(np.float32), ds["X_raw"].astype(np.float32)
    uniq_p = sorted(pd.unique(subs))
    pred_rows = []

    print("\n" + "=" * 90)
    print(f" CHB-MIT LOPO TRAINING: BAND POWER + LR & EEGNet ({len(uniq_p)} PATIENTS, {len(y)} WINDOWS, {device})")
    print("=" * 90, flush=True)

    for ts in uniq_p:
        tr, te = (subs != ts), (subs == ts)
        y_tr, y_te, s_tr = y[tr], y[te], subs[tr]
        sc = StandardScaler()
        Xtr_s, Xte_s = sc.fit_transform(X_bp[tr]), sc.transform(X_bp[te])
        gkf = GroupKFold(n_splits=min(5, len(np.unique(s_tr))))
        best_c, best_auc, best_oof = 0.1, -1.0, None
        for C_v in (0.005, 0.02, 0.1, 0.5, 2.0):
            oof = np.zeros(len(y_tr))
            for itr, iva in gkf.split(Xtr_s, y_tr, groups=s_tr):
                clf = LogisticRegression(C=C_v, max_iter=500, class_weight="balanced").fit(Xtr_s[itr], y_tr[itr])
                oof[iva] = clf.predict_proba(Xtr_s[iva])[:, 1]
            sc_v = float(np.mean([roc_auc_score(y_tr[s_tr == s0], oof[s_tr == s0])
                                  for s0 in np.unique(s_tr) if len(np.unique(y_tr[s_tr == s0])) == 2]))
            if sc_v > best_auc:
                best_auc, best_c, best_oof = sc_v, C_v, oof

        thr = opt_thr_scores(y_tr, best_oof)
        p_te = LogisticRegression(C=best_c, max_iter=600, class_weight="balanced").fit(Xtr_s, y_tr).predict_proba(Xte_s)[:, 1]
        lg_te = safe_logit(p_te)
        for j, g_i in enumerate(np.where(te)[0]):
            pred_rows.append({
                "run_id": "chbmit_lopo", "model": "Band power + LR", "variant": "chbmit_lopo",
                "seed": 0, "subject": str(ts), "window_idx": int(j),
                "block": "seizure" if y_te[j] == 1 else "non_seizure", "t_start_s": float(ds["t_sec"][g_i]),
                "y_true": int(y_te[j]), "prob": float(p_te[j]), "logit": float(lg_te[j]),
                "threshold": float(thr), "config_hash": f"C={best_c}",
            })
    print("  [DONE] Band power + LR LOPO complete.", flush=True)

    for sd in (0, 1, 2):
        t0 = time.perf_counter()
        for pi, ts in enumerate(uniq_p):
            torch.manual_seed(2027 + sd * 37 + pi); np.random.seed(2027 + sd * 37 + pi)
            tr, te = (subs != ts), (subs == ts)
            y_tr, y_te, s_tr = y[tr], y[te], subs[tr]
            u_tr = sorted(np.unique(s_tr))
            perm_u = np.random.default_rng(42).permutation(u_tr)
            n_rot = min(5, max(2, len(u_tr)))
            sub_fold = {u: i % n_rot for i, u in enumerate(perm_u)}
            va_rel = np.array([sub_fold[u] == (sd % n_rot) for u in s_tr])
            tr_rel = ~va_rel

            X_tr_r, X_te_r = X_raw[tr], X_raw[te]
            mu = X_tr_r[tr_rel].mean(axis=(0, 2), keepdims=True)
            sd_c = np.maximum(X_tr_r[tr_rel].std(axis=(0, 2), keepdims=True), 1e-4)
            X_itr = ((X_tr_r[tr_rel] - mu) / sd_c)[:, None, :, :]
            X_iva = ((X_tr_r[va_rel] - mu) / sd_c)[:, None, :, :]
            X_te_s = ((X_te_r - mu) / sd_c)[:, None, :, :]

            y_itr, y_iva = y_tr[tr_rel], y_tr[va_rel]
            model = CompactEEGNet(n_ch=X_raw.shape[1], n_t=X_raw.shape[2]).to(device)
            pos_w = torch.tensor([(len(y_itr) - y_itr.sum()) / max(1.0, float(y_itr.sum()))], device=device)
            crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)

            tx_tr = torch.from_numpy(X_itr).to(device); ty_tr = torch.from_numpy(y_itr.astype(np.float32)).to(device)
            tx_va = torch.from_numpy(X_iva).to(device); ty_va = torch.from_numpy(y_iva.astype(np.float32)).to(device)
            tx_te = torch.from_numpy(X_te_s).to(device)

            best_loss, best_st, wait = 1e9, None, 0
            for ep in range(epochs):
                model.train()
                perm = torch.randperm(len(tx_tr), device=device)
                for b0 in range(0, len(tx_tr), 64):
                    bi = perm[b0 : b0 + 64]
                    opt.zero_grad(set_to_none=True)
                    loss = crit(model(tx_tr[bi]), ty_tr[bi])
                    loss.backward(); opt.step()
                model.eval()
                with torch.no_grad():
                    vloss = float(crit(model(tx_va), ty_va).item())
                if vloss < best_loss - 1e-4:
                    best_loss, best_st, wait = vloss, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
                else:
                    wait += 1
                    if wait >= 6 and ep >= 8:
                        break
            if best_st is not None:
                model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
            model.eval()
            with torch.no_grad():
                p_va = torch.sigmoid(model(tx_va)).cpu().numpy()
                lg_te = model(tx_te).cpu().numpy()
                p_te = expit(lg_te)

            thr = opt_thr_scores(y_iva, p_va)
            for j, g_i in enumerate(np.where(te)[0]):
                pred_rows.append({
                    "run_id": "chbmit_lopo", "model": "EEGNet", "variant": "chbmit_lopo",
                    "seed": int(sd), "subject": str(ts), "window_idx": int(j),
                    "block": "seizure" if y_te[j] == 1 else "non_seizure", "t_start_s": float(ds["t_sec"][g_i]),
                    "y_true": int(y_te[j]), "prob": float(p_te[j]), "logit": float(lg_te[j]),
                    "threshold": float(thr), "config_hash": f"eegnet_ep{epochs}",
                })
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [DONE] EEGNet LOPO Seed {sd} complete ({time.perf_counter()-t0:.1f}s)", flush=True)
    return pd.DataFrame(pred_rows)


def evaluate_chbmit_calibration(pred_df: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows, var_rows = [], []

    for m in pred_df["model"].unique():
        dm = pred_df[pred_df["model"] == m].copy()
        seeds, subs = sorted(dm["seed"].unique()), sorted(dm["subject"].unique())
        for col in ("z_subj", "p_platt", "z_platt", "r4_thr", "p_r4", "z_r4"):
            dm[col] = np.nan

        for sd in seeds:
            g_sd = dm.loc[dm["seed"] == sd]
            for s in subs:
                idx = g_sd.index[g_sd["subject"] == s]
                lv = g_sd.loc[idx, "logit"].values
                iqr = float(np.percentile(lv, 75) - np.percentile(lv, 25))
                if iqr < 1e-6:
                    iqr = float(np.std(lv)) + 1e-6
                dm.loc[idx, "z_subj"] = (lv - float(np.median(lv))) / iqr

            for ts in subs:
                tr_i, te_i = g_sd.index[g_sd["subject"] != ts], g_sd.index[g_sd["subject"] == ts]
                y_tr = g_sd.loc[tr_i, "y_true"].values
                z_tr, z_te = dm.loc[tr_i, "z_subj"].values, dm.loc[te_i, "z_subj"].values
                dm.loc[te_i, "r4_thr"] = opt_thr_scores(y_tr, z_tr)

                pl = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(g_sd.loc[tr_i, "logit"].values.reshape(-1, 1), y_tr)
                p_p = pl.predict_proba(g_sd.loc[te_i, "logit"].values.reshape(-1, 1))[:, 1]
                dm.loc[te_i, "p_platt"] = p_p; dm.loc[te_i, "z_platt"] = safe_logit(p_p)

                pl4 = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(z_tr.reshape(-1, 1), y_tr)
                p_4 = pl4.predict_proba(z_te.reshape(-1, 1))[:, 1]
                dm.loc[te_i, "p_r4"] = p_4; dm.loc[te_i, "z_r4"] = safe_logit(p_4)

        v_rec = {"model": m, "n_patients": len(subs)}
        for cv, cn in [(1, "seizure"), (0, "non_seizure")]:
            fracs = [min(1.0, float(np.var(g.groupby("subject")["logit"].mean().values, ddof=1)) / float(np.var(g["logit"].values, ddof=1)))
                     for _, g in dm[dm["y_true"] == cv].groupby("seed") if float(np.var(g["logit"].values, ddof=1)) > 1e-12]
            v_rec[f"between_var_frac_{cn}"] = float(np.mean(fracs)) if fracs else np.nan
        v_rec["pooled_auroc_raw"] = float(np.mean([roc_auc_score(g["y_true"], g["logit"]) for _, g in dm.groupby("seed")]))
        v_rec["pooled_auroc_centred"] = float(np.mean([roc_auc_score(g["y_true"], g["z_subj"]) for _, g in dm.groupby("seed")]))
        var_rows.append(v_rec)

        rules_all = ["R1_fixed_0.5", "R2_inner_fold", "R3_Platt_0.5", "R4_subj_znorm_TTA",
                     "R5_fewshot_2w", "R5_fewshot_4w", "R5_fewshot_8w", "R6_oracle_upper"]
        per_sub_ba, per_sub_au = {rn: {} for rn in rules_all}, {}

        for s in subs:
            gs = dm[dm["subject"] == s]
            au_l, ba_l = [], {rn: [] for rn in rules_all}
            for sd in seeds:
                g = gs[gs["seed"] == sd].sort_values("window_idx")
                yt, lg, pr = g["y_true"].values, g["logit"].values, g["prob"].values
                if len(np.unique(yt)) < 2:
                    continue
                au_l.append(roc_auc_score(yt, lg))
                ba_l["R1_fixed_0.5"].append(balanced_accuracy_score(yt, (pr >= 0.5).astype(int)) * 100.0)
                ba_l["R2_inner_fold"].append(balanced_accuracy_score(yt, (pr >= g["threshold"].values).astype(int)) * 100.0)
                ba_l["R3_Platt_0.5"].append(balanced_accuracy_score(yt, (g["p_platt"].values >= 0.5).astype(int)) * 100.0)
                ba_l["R4_subj_znorm_TTA"].append(balanced_accuracy_score(yt, (g["z_subj"].values >= g["r4_thr"].values).astype(int)) * 100.0)
                ba_l["R6_oracle_upper"].append(balanced_accuracy_score(yt, (lg >= opt_thr_scores(yt, lg)).astype(int)) * 100.0)
                i1, i0 = np.where(yt == 1)[0], np.where(yt == 0)[0]
                for kw in (2, 4, 8):
                    if len(i1) >= kw + 2 and len(i0) >= kw + 2:
                        t_fs = 0.5 * (float(np.mean(lg[i1[:kw]])) + float(np.mean(lg[i0[:kw]])))
                        te_idx = np.concatenate([i1[kw:], i0[kw:]])
                        ba_l[f"R5_fewshot_{kw}w"].append(balanced_accuracy_score(yt[te_idx], (lg[te_idx] >= t_fs).astype(int)) * 100.0)
            if au_l:
                per_sub_au[s] = float(np.mean(au_l))
                for rn in rules_all:
                    if ba_l[rn]:
                        per_sub_ba[rn][s] = float(np.mean(ba_l[rn]))

        pcal = {}
        for rn, pc, lc in [("R2_inner_fold", "prob", "logit"), ("R3_Platt_0.5", "p_platt", "z_platt"), ("R4_subj_znorm_TTA", "p_r4", "z_r4")]:
            bl, el, sl, il = [], [], [], []
            for _, g in dm.groupby("seed"):
                pv = np.clip(g[pc].values, 1e-6, 1.0 - 1e-6)
                s_v, i_v = cal_slope_intercept(g["y_true"].values, g[lc].values)
                bl.append(brier_score_loss(g["y_true"].values, pv)); el.append(compute_ece(g["y_true"].values, pv))
                sl.append(s_v); il.append(i_v)
            pcal[rn] = (float(np.mean(bl)), float(np.mean(el)), float(np.mean(sl)), float(np.mean(il)))

        au_m, _, _ = bca_ci(list(per_sub_au.values()))
        r2_map = per_sub_ba["R2_inner_fold"]
        raw_ps, tmp_r = [], []
        for rn in rules_all:
            rmap = per_sub_ba[rn]
            ci = sorted(set(rmap.keys()) & set(r2_map.keys()))
            if not ci:
                continue
            bm, blo, bhi = bca_ci([rmap[s] for s in ci])
            if rn == "R2_inner_fold":
                dm_v = dlo_v = dhi_v = 0.0; pw = np.nan
            else:
                diff = np.array([rmap[s] - r2_map[s] for s in ci])
                dm_v, dlo_v, dhi_v = bca_ci(diff)
                pw = float(wilcoxon(diff).pvalue) if len(diff) >= 5 and np.any(diff != 0) else 1.0
                raw_ps.append((rn, pw))
            brier, ece, slp, icp = pcal.get(rn, (np.nan, np.nan, np.nan, np.nan))
            tmp_r.append({"model": m, "rule": rn, "n_patients": len(ci), "bal_acc": bm, "ba_lo": blo, "ba_hi": bhi,
                          "delta_vs_R2": dm_v, "d_lo": dlo_v, "d_hi": dhi_v, "p_raw": pw,
                          "per_pat_auroc": au_m, "brier": brier, "ece_10": ece, "cal_slope": slp, "cal_intercept": icp})
        if raw_ps:
            ph = multipletests([x[1] for x in raw_ps], method="holm")[1]
            hm = {rn: p for (rn, _), p in zip(raw_ps, ph)}
            for rr in tmp_r:
                rr["p_holm"] = hm.get(rr["rule"], np.nan)
        all_rows.extend(tmp_r)

    res_df, var_df = pd.DataFrame(all_rows), pd.DataFrame(var_rows)
    res_df.to_csv(out_dir / "chbmit_calibration_rules_table.csv", index=False)
    var_df.to_csv(out_dir / "chbmit_logit_variance_decomposition.csv", index=False)

    clean_rows = []
    for _, rr in res_df.iterrows():
        is_r2 = (rr["rule"] == "R2_inner_fold")
        has_p = pd.notna(rr["brier"])
        clean_rows.append({
            "Model": rr["model"], "Rule": rr["rule"], "n": int(rr["n_patients"]),
            "BalAcc (%) [95% CI]": f"{rr['bal_acc']:.2f} [{rr['ba_lo']:.2f}, {rr['ba_hi']:.2f}]",
            "Delta vs R2": "Ref (0.00)" if is_r2 else f"{rr['delta_vs_R2']:+.2f} [{rr['d_lo']:+.2f}, {rr['d_hi']:+.2f}]",
            "Holm p": "--" if is_r2 else fmt_p(rr["p_holm"]),
            "AUROC": f"{rr['per_pat_auroc']:.3f}",
            "Brier": f"{rr['brier']:.3f}" if has_p else "--",
            "ECE": f"{rr['ece_10']:.3f}" if has_p else "--",
        })
    clean_df = pd.DataFrame(clean_rows)
    clean_df.to_csv(out_dir / "chbmit_calibration_clean_table.csv", index=False)

    print("\n" + "=" * 96)
    print(" CHB-MIT EXTERNAL REPLICATION -- MECHANISM (BETWEEN-PATIENT LOGIT VARIANCE & POOLED AUROC)")
    print("-" * 72)
    print(var_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n--- CHB-MIT DECISION RULES SUMMARY (R1-R6, CLEAN) ---")
    print(clean_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=600)
    rule_order = ["R1_fixed_0.5", "R2_inner_fold", "R3_Platt_0.5", "R4_subj_znorm_TTA", "R5_fewshot_4w", "R6_oracle_upper"]
    x = np.arange(len(rule_order))
    cols = {"Band power + LR": "#D55E00", "EEGNet": "#003B6F"}
    for off, m in zip([-0.14, 0.14], res_df["model"].unique()):
        sub = res_df[res_df["model"] == m].set_index("rule")
        ya = np.array([float(sub.loc[r, "bal_acc"]) if r in sub.index else np.nan for r in rule_order])
        lo = np.array([float(sub.loc[r, "ba_lo"]) if r in sub.index else np.nan for r in rule_order])
        hi = np.array([float(sub.loc[r, "ba_hi"]) if r in sub.index else np.nan for r in rule_order])
        ax.errorbar(x + off, ya, yerr=[np.maximum(0, ya - lo), np.maximum(0, hi - ya)],
                    fmt="-o", color=cols.get(m, "#334155"), lw=1.8, markersize=5.0, capsize=2.5, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(["R1\n(0.5)", "R2\n(inner)", "R3\n(Platt)", "R4\n(TTA)", "R5\n(4w/cls)", "R6\n(Oracle)"], fontsize=7.6)
    ax.set_ylabel("Per-Patient Balanced Accuracy (%, 95% BCa CI)", fontsize=8.0)
    ax.set_title("External Replication (CHB-MIT Seizure EEG, LOPO): Ranking vs. Deciding", fontsize=8.6, fontweight="bold", color="#003B6F")
    ax.legend(frameon=False, fontsize=8.0, loc="lower right")
    ax.grid(ls=":", alpha=0.45); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(str(out_dir / "fig_chbmit_ranking_vs_deciding.pdf"), bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(str(out_dir / "fig_chbmit_ranking_vs_deciding.png"), dpi=600, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"[PASS] Saved CHB-MIT figure -> {out_dir / 'fig_chbmit_ranking_vs_deciding.pdf'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max-patients", type=int, default=14)
    ap.add_argument("--max-files", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    r = Path(args.root)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    ds = build_or_load_chbmit_cache(r / "data" / "chbmit_cache", max_patients=args.max_patients,
                                    max_files=args.max_files, offline=args.offline)
    out_dir = r / "runs" / "v7" / "chbmit_replication"; out_dir.mkdir(parents=True, exist_ok=True)
    pred_df = run_lopo_models(ds, device=device, epochs=args.epochs)
    pred_df.to_csv(out_dir / "chbmit_predictions_lopo.csv", index=False)
    evaluate_chbmit_calibration(pred_df, out_dir)
    print("[ALL PASS] CHB-MIT External Replication COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
