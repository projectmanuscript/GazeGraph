#!/usr/bin/env python3
# Module: 07_complete_audit/21_ica_100pct_parity_rebuild_and_eval_gpu.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 07_complete_audit/21_ica_100pct_parity_rebuild_and_eval_gpu.py

"""
V7 Module 28 -- 100%-Parity ICA Cache Rebuild + 0-Removed Parity Gate + Dual-GPU Within-Batch ICA
Imports exact formulas from scripts/05_and_07_rebuild_backbone.py, asserts 0-component-removed
parity against dataset_sensor_S29_fixed.npz, builds thr08/thr07 caches + Band Power LR,
then runs Dual-GPU within-batch ICA (5-band, no-gamma, thr07, orig no-gamma) + summary.
"""
import argparse
import gc
import importlib.util
import json
import os
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import mne
from mne.preprocessing import ICA
from mne_icalabel import label_components
from scipy import signal
from scipy.special import expit
from scipy.stats import bootstrap, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "v7_pipeline"))

BOOT_SEED = 2027
SUBS_29 = [f"sub-{i:02d}" for i in range(1, 31) if i != 6]
SEEDS3 = [0, 1, 2]
REJECT_LABELS = {"eye blink", "muscle artifact", "heart beat", "line noise", "channel noise"}


def norm_sub(v):
    s = str(v).strip().lower()
    m = re.search(r"(\d+)", s)
    return f"sub-{int(m.group(1)):02d}" if m else s


def load_backbone_module(root: Path):
    spec = importlib.util.spec_from_file_location("bb05", str(root / "scripts" / "05_and_07_rebuild_backbone.py"))
    bb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bb)
    return bb


def extract_exact_backbone_features_from_raw(bb, raw_obj, bad_channels, seg,
                                             win_s: float = 10.0, step_s: float = 5.0, trim_s: float = 5.0):
    sfreq = float(raw_obj.info["sfreq"])
    ch_names = raw_obj.ch_names
    n_total = len(ch_names)
    node_mask = np.array([ch not in bad_channels for ch in ch_names], dtype=bool)
    good_idx = np.where(node_mask)[0]

    raw_full = raw_obj.get_data()
    filtered_bands = {
        b_name: raw_obj.copy().filter(fmin, fmax, verbose=False).get_data()
        for b_name, (fmin, fmax) in bb.BANDS.items()
    }

    all_x, all_wpli, all_aec, labels, halves = [], [], [], [], []
    for cond in ["SM", "VM"]:
        t_start_seg = seg[cond][0] + trim_s
        t_end_seg = seg[cond][1] - trim_s
        cond_label = 1 if cond == "SM" else 0
        t = t_start_seg
        while t + win_s <= t_end_seg + 1e-3:
            i0, i1 = int(round(t * sfreq)), int(round((t + win_s) * sfreq))
            if i1 > raw_full.shape[1]:
                break
            eeg_win = raw_full[:, i0:i1]
            ptp_good = np.ptp(eeg_win[good_idx], axis=-1) * 1e6 if len(good_idx) > 0 else np.array([100.0])
            if float(np.percentile(ptp_good, 90)) <= 250.0:
                freqs_w, psd_w = signal.welch(eeg_win, fs=sfreq, nperseg=min(int(sfreq * 2), eeg_win.shape[1]), axis=-1)
                valid_f = (freqs_w >= 2.0) & (freqs_w <= 40.0)
                slope, intercept = np.polyfit(
                    np.log10(freqs_w[valid_f]),
                    np.log10(psd_w[good_idx][:, valid_f] + 1e-16).T,
                    1,
                )
                ap_exp, ap_off = (-slope).astype(np.float32), intercept.astype(np.float32)
                tot_pwr = np.var(eeg_win[good_idx], axis=-1) + 1e-12

                wpli_5b = np.zeros((5, n_total, n_total), dtype=np.float16)
                aec_5b = np.zeros((5, n_total, n_total), dtype=np.float16)
                x_5b = np.zeros((5, n_total, 10), dtype=np.float32)

                for k_idx, b_name in enumerate(bb.BANDS.keys()):
                    band_good = filtered_bands[b_name][good_idx, i0:i1]
                    w_good, aec_good = bb.compute_wpli_and_aec_orth(band_good)
                    _, c_node_good, mst_deg_good = bb.compute_11_classical_metrics_per_band(w_good)

                    var_0 = np.var(band_good, axis=-1) + 1e-12
                    d1 = np.diff(band_good, axis=-1); var_1 = np.var(d1, axis=-1) + 1e-12
                    d2 = np.diff(d1, axis=-1); var_2 = np.var(d2, axis=-1) + 1e-12

                    log_rel_pwr = np.log(var_0 / tot_pwr)
                    mobility = np.sqrt(var_1 / var_0)
                    complexity = np.sqrt(var_2 / var_1) / (mobility + 1e-12)
                    fft_pwr = np.abs(np.fft.rfft(band_good, axis=-1)) ** 2
                    p_norm = fft_pwr / (np.sum(fft_pwr, axis=-1, keepdims=True) + 1e-12)
                    spec_ent = -np.sum(p_norm * np.log(p_norm + 1e-12), axis=-1) / np.log(p_norm.shape[-1])
                    w_str = w_good.sum(axis=-1) / max(1, len(good_idx) - 1)
                    a_str = aec_good.sum(axis=-1) / max(1, len(good_idx) - 1)

                    feats_10d = np.stack([
                        log_rel_pwr, ap_exp, ap_off, spec_ent, mobility,
                        complexity, w_str, a_str, c_node_good, mst_deg_good,
                    ], axis=-1)
                    wpli_5b[np.ix_([k_idx], good_idx, good_idx)] = w_good[None, :, :].astype(np.float16)
                    aec_5b[np.ix_([k_idx], good_idx, good_idx)] = aec_good[None, :, :].astype(np.float16)
                    x_5b[k_idx, good_idx, :] = feats_10d

                all_wpli.append(wpli_5b); all_aec.append(aec_5b); all_x.append(x_5b)
                labels.append(cond_label)
                halves.append(1 if (t - t_start_seg) >= 0.5 * (t_end_seg - t_start_seg) else 0)
            t += step_s

    return (
        np.array(all_x, dtype=np.float32),
        np.array(all_wpli, dtype=np.float16),
        np.array(all_aec, dtype=np.float16),
        np.array(labels, dtype=np.int64),
        np.array(halves, dtype=np.int64),
        node_mask,
        ch_names,
    )


def _process_one_subject_worker(args_tuple):
    sub, root_str, out_dir_str, n_components = args_tuple
    root = Path(root_str)
    sub_cache = Path(out_dir_str) / "per_subject_cache"
    sub_cache.mkdir(parents=True, exist_ok=True)
    done_json = sub_cache / f"{sub}_done.json"

    if done_json.exists() and (sub_cache / f"{sub}_zero_rem.npz").exists() and (sub_cache / f"{sub}_thr08.npz").exists():
        return json.loads(done_json.read_text())

    bb = load_backbone_module(root)
    clean_fif = bb.PREPROC_DIR / f"{sub}_desc-clean_eeg.fif"
    bads_json = bb.PREPROC_DIR / f"{sub}_bads.json"
    seg_json = bb.SEG_DIR / f"{sub}_segments.json"

    raw = mne.io.read_raw_fif(clean_fif, preload=True, verbose=False)
    bads_info = json.loads(bads_json.read_text())
    seg = json.loads(seg_json.read_text())
    bad_channels = set(bads_info["bad_channels"])

    x0, wp0, ae0, y0, h0, nm0, _ = extract_exact_backbone_features_from_raw(bb, raw, bad_channels, seg)
    np.savez_compressed(
        sub_cache / f"{sub}_zero_rem.npz",
        X_node_raw=x0, A_wpli=wp0, A_aec=ae0, y=y0, half=h0, node_mask=nm0,
    )

    raw_ica = raw.copy()
    try:
        raw_ica.set_montage("standard_1005", match_case=False, on_missing="ignore", verbose=False)
    except Exception:
        pass
    raw_ica.info["bads"] = [c for c in raw_ica.ch_names if c in bad_channels]
    raw_ica.filter(1.0, None, fir_design="firwin", verbose=False)
    raw_ica.set_eeg_reference("average", projection=False, verbose=False)

    n_good = len(mne.pick_types(raw_ica.info, eeg=True, exclude="bads"))
    n_comp = min(n_components, max(5, n_good - 2))
    ica = ICA(n_components=n_comp, method="infomax", fit_params=dict(extended=True), random_state=2027, max_iter="auto")
    ica.fit(raw_ica, picks="eeg", verbose=False)

    ic_res = label_components(raw_ica, ica, method="iclabel")
    ic_labels = [str(x).lower() for x in ic_res["labels"]]
    ic_probs = np.asarray(ic_res["y_pred_proba"], dtype=float)
    rej_08 = [i for i, (lb, pr) in enumerate(zip(ic_labels, ic_probs)) if (lb in REJECT_LABELS and pr >= 0.80)]
    rej_07 = [i for i, (lb, pr) in enumerate(zip(ic_labels, ic_probs)) if (lb in REJECT_LABELS and pr >= 0.70)]

    rec = {
        "subject": sub, "n_windows_0rem": int(len(y0)), "n_good_ch": int(n_good),
        "n_ica_comp": int(n_comp), "n_rej_08": len(rej_08), "n_rej_07": len(rej_07),
    }
    for art_t in sorted(REJECT_LABELS):
        k = art_t.replace(" ", "_")
        rec[f"n08_{k}"] = sum(1 for i in rej_08 if ic_labels[i] == art_t)
        rec[f"n07_{k}"] = sum(1 for i in rej_07 if ic_labels[i] == art_t)

    sfreq = float(raw.info["sfreq"])
    good_idx = np.where(nm0)[0]
    raw_full_0 = raw.get_data()
    kept_windows = []
    for cond in ["SM", "VM"]:
        t_start_seg, t_end_seg = seg[cond][0] + 5.0, seg[cond][1] - 5.0
        cond_label = 1 if cond == "SM" else 0
        t = t_start_seg
        while t + 10.0 <= t_end_seg + 1e-3:
            i0, i1 = int(round(t * sfreq)), int(round((t + 10.0) * sfreq))
            if i1 > raw_full_0.shape[1]:
                break
            ptp_good = np.ptp(raw_full_0[good_idx, i0:i1], axis=-1) * 1e6 if len(good_idx) > 0 else np.array([100.0])
            if float(np.percentile(ptp_good, 90)) <= 250.0:
                kept_windows.append((i0, i1, cond_label, 1 if (t - t_start_seg) >= 0.5 * (t_end_seg - t_start_seg) else 0))
            t += 5.0

    for tag, rej_list in [("thr08", rej_08), ("thr07", rej_07)]:
        raw_clean = raw.copy()
        raw_clean.info["bads"] = [c for c in raw_clean.ch_names if c in bad_channels]
        ica.exclude = rej_list
        ica.apply(raw_clean, verbose=False)

        raw_full = raw_clean.get_data()
        filtered_bands = {
            b_name: raw_clean.copy().filter(fmin, fmax, verbose=False).get_data()
            for b_name, (fmin, fmax) in bb.BANDS.items()
        }
        n_total = len(raw_clean.ch_names)
        all_x, all_wpli, all_aec, ys, hs = [], [], [], [], []
        for i0, i1, cond_label, h_val in kept_windows:
            eeg_win = raw_full[:, i0:i1]
            freqs_w, psd_w = signal.welch(eeg_win, fs=sfreq, nperseg=min(int(sfreq * 2), eeg_win.shape[1]), axis=-1)
            valid_f = (freqs_w >= 2.0) & (freqs_w <= 40.0)
            slope, intercept = np.polyfit(
                np.log10(freqs_w[valid_f]),
                np.log10(psd_w[good_idx][:, valid_f] + 1e-16).T,
                1,
            )
            ap_exp, ap_off = (-slope).astype(np.float32), intercept.astype(np.float32)
            tot_pwr = np.var(eeg_win[good_idx], axis=-1) + 1e-12

            wpli_5b = np.zeros((5, n_total, n_total), dtype=np.float16)
            aec_5b = np.zeros((5, n_total, n_total), dtype=np.float16)
            x_5b = np.zeros((5, n_total, 10), dtype=np.float32)
            for k_idx, b_name in enumerate(bb.BANDS.keys()):
                band_good = filtered_bands[b_name][good_idx, i0:i1]
                w_good, aec_good = bb.compute_wpli_and_aec_orth(band_good)
                _, c_node_good, mst_deg_good = bb.compute_11_classical_metrics_per_band(w_good)

                var_0 = np.var(band_good, axis=-1) + 1e-12
                d1 = np.diff(band_good, axis=-1); var_1 = np.var(d1, axis=-1) + 1e-12
                d2 = np.diff(d1, axis=-1); var_2 = np.var(d2, axis=-1) + 1e-12

                log_rel_pwr = np.log(var_0 / tot_pwr)
                mobility = np.sqrt(var_1 / var_0)
                complexity = np.sqrt(var_2 / var_1) / (mobility + 1e-12)
                fft_pwr = np.abs(np.fft.rfft(band_good, axis=-1)) ** 2
                p_norm = fft_pwr / (np.sum(fft_pwr, axis=-1, keepdims=True) + 1e-12)
                spec_ent = -np.sum(p_norm * np.log(p_norm + 1e-12), axis=-1) / np.log(p_norm.shape[-1])
                w_str = w_good.sum(axis=-1) / max(1, len(good_idx) - 1)
                a_str = aec_good.sum(axis=-1) / max(1, len(good_idx) - 1)

                feats_10d = np.stack([
                    log_rel_pwr, ap_exp, ap_off, spec_ent, mobility,
                    complexity, w_str, a_str, c_node_good, mst_deg_good,
                ], axis=-1)
                wpli_5b[np.ix_([k_idx], good_idx, good_idx)] = w_good[None, :, :].astype(np.float16)
                aec_5b[np.ix_([k_idx], good_idx, good_idx)] = aec_good[None, :, :].astype(np.float16)
                x_5b[k_idx, good_idx, :] = feats_10d

            all_wpli.append(wpli_5b); all_aec.append(aec_5b); all_x.append(x_5b)
            ys.append(cond_label); hs.append(h_val)

        np.savez_compressed(
            sub_cache / f"{sub}_{tag}.npz",
            X_node_raw=np.array(all_x, dtype=np.float32),
            A_wpli=np.array(all_wpli, dtype=np.float16),
            A_aec=np.array(all_aec, dtype=np.float16),
            y=np.array(ys, dtype=np.int64),
            half=np.array(hs, dtype=np.int64),
            node_mask=nm0,
        )

    done_json.write_text(json.dumps(rec, indent=2))
    print(f"  [ICA-V2 DONE] {sub}: wins={len(y0)} | comp={n_comp} | rej@0.8={len(rej_08)} | rej@0.7={len(rej_07)}", flush=True)
    return rec


def calibrate_exact_x_standardization(X_raw0: np.ndarray, X_orig: np.ndarray, nm: np.ndarray, subs: np.ndarray):
    mask_3d = np.broadcast_to(nm[:, None, :], X_raw0.shape[:3])
    candidates = {}

    mu1, sd1 = np.zeros(10), np.ones(10)
    X1 = np.zeros_like(X_raw0)
    for f in range(10):
        xr = X_raw0[..., f][mask_3d].astype(np.float64)
        xo = X_orig[..., f][mask_3d].astype(np.float64)
        slope, intercept = np.polyfit(xr, xo, 1)
        sd1[f] = 1.0 / slope if abs(slope) > 1e-12 else 1.0
        mu1[f] = -intercept * sd1[f]
        X1[..., f] = np.where(mask_3d, (X_raw0[..., f] - mu1[f]) / sd1[f], 0.0)
    candidates["global_per_feature"] = (
        float(np.mean(np.abs(X1[mask_3d] - X_orig[mask_3d]))),
        float(np.corrcoef(X1[mask_3d].ravel(), X_orig[mask_3d].ravel())[0, 1]),
        (mu1, sd1),
    )

    mu2, sd2 = np.zeros((5, 10)), np.ones((5, 10))
    X2 = np.zeros_like(X_raw0)
    for b in range(5):
        for f in range(10):
            xr = X_raw0[:, b, :, f][nm].astype(np.float64)
            xo = X_orig[:, b, :, f][nm].astype(np.float64)
            slope, intercept = np.polyfit(xr, xo, 1)
            sd2[b, f] = 1.0 / slope if abs(slope) > 1e-12 else 1.0
            mu2[b, f] = -intercept * sd2[b, f]
            X2[:, b, :, f] = np.where(nm, (X_raw0[:, b, :, f] - mu2[b, f]) / sd2[b, f], 0.0)
    candidates["global_per_band_feature"] = (
        float(np.mean(np.abs(X2[mask_3d] - X_orig[mask_3d]))),
        float(np.corrcoef(X2[mask_3d].ravel(), X_orig[mask_3d].ravel())[0, 1]),
        (mu2, sd2),
    )

    X3 = np.zeros_like(X_raw0)
    for s in np.unique(subs):
        ms = (subs == s); n_m = nm[ms]
        for b in range(5):
            for f in range(10):
                vals = X_raw0[ms, b, :, f][n_m]
                X3[ms, b, :, f] = np.where(n_m, (X_raw0[ms, b, :, f] - float(vals.mean())) / (float(vals.std()) + 1e-8), 0.0)
    candidates["per_subject_band_feature"] = (
        float(np.mean(np.abs(X3[mask_3d] - X_orig[mask_3d]))),
        float(np.corrcoef(X3[mask_3d].ravel(), X_orig[mask_3d].ravel())[0, 1]),
        None,
    )

    best_mode = min(candidates.keys(), key=lambda k: candidates[k][0])
    best_mae, best_corr, params = candidates[best_mode]

    def apply_std(X_raw_in):
        out = np.zeros_like(X_raw_in, dtype=np.float32)
        if best_mode == "global_per_feature":
            m_a, s_a = params
            for f in range(10):
                out[..., f] = np.where(mask_3d, (X_raw_in[..., f] - m_a[f]) / s_a[f], 0.0)
        elif best_mode == "global_per_band_feature":
            m_a, s_a = params
            for b in range(5):
                for f in range(10):
                    out[:, b, :, f] = np.where(nm, (X_raw_in[:, b, :, f] - m_a[b, f]) / s_a[b, f], 0.0)
        else:
            for s in np.unique(subs):
                ms = (subs == s); n_m = nm[ms]
                for b in range(5):
                    for f in range(10):
                        vals = X_raw_in[ms, b, :, f][n_m]
                        out[ms, b, :, f] = np.where(n_m, (X_raw_in[ms, b, :, f] - float(vals.mean())) / (float(vals.std()) + 1e-8), 0.0)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    return best_mode, best_mae, best_corr, {k: {"mae": v[0], "corr": v[1]} for k, v in candidates.items()}, apply_std


def bca_ci(vals, n_resamples=10000, seed=BOOT_SEED, conf=0.95):
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan, np.nan, np.nan
    m = float(np.mean(arr))
    if len(arr) < 3 or np.std(arr) < 1e-12:
        return m, m, m
    rng = np.random.default_rng(seed)
    try:
        res = bootstrap((arr,), np.mean, confidence_level=conf, n_resamples=n_resamples, method="BCa", random_state=rng)
        lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
        if np.isnan(lo) or np.isnan(hi):
            raise ValueError("NaN")
        return m, lo, hi
    except Exception:
        res = bootstrap((arr,), np.mean, confidence_level=conf, n_resamples=n_resamples, method="percentile", random_state=rng)
        return m, float(res.confidence_interval.low), float(res.confidence_interval.high)


def tost_wilcoxon(diffs, sesoi: float, alpha: float = 0.05):
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    m, lo95, hi95 = bca_ci(d, conf=0.95)
    _, lo90, hi90 = bca_ci(d, conf=0.90)
    p_two = float(wilcoxon(d).pvalue) if len(d) >= 5 and np.any(d != 0) else 1.0
    p_gt = float(wilcoxon(d + sesoi, alternative="greater").pvalue) if len(d) >= 5 else 1.0
    p_lt = float(wilcoxon(d - sesoi, alternative="less").pvalue) if len(d) >= 5 else 1.0
    p_tost = max(p_gt, p_lt)
    if p_two < alpha and lo95 > 0:
        verdict = "Lower_than_Orig"
    elif p_two < alpha and hi95 < 0:
        verdict = "Higher_than_Orig"
    elif p_tost < alpha and lo90 > -sesoi and hi90 < sesoi:
        verdict = "Equivalent"
    else:
        verdict = "Inconclusive"
    return {"mean": m, "lo95": lo95, "hi95": hi95, "p_two": p_two, "p_tost": p_tost, "verdict": verdict}


def opt_thr_probs(y, p):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    best_t, best_ba = 0.5, -1.0
    for t in np.linspace(0.10, 0.90, 81):
        ba = balanced_accuracy_score(y, (p >= t).astype(int))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t


def opt_thr_scores(y, scores):
    y, s = np.asarray(y, dtype=int), np.asarray(scores, dtype=float)
    qs = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 97)))
    best_t, best_ba = float(np.median(s)), -1.0
    for t in qs:
        ba = balanced_accuracy_score(y, (s >= t).astype(int))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t


def score_df(df_v: pd.DataFrame):
    dm = df_v.copy()
    seeds, subs = sorted(dm["seed"].unique()), sorted(dm["subject"].unique())
    dm["z_subj"] = np.nan; dm["r4_thr"] = np.nan
    for sd in seeds:
        gsd = dm.loc[dm["seed"] == sd]
        for s in subs:
            idx = gsd.index[gsd["subject"] == s]
            lv = gsd.loc[idx, "logit"].values
            iq = float(np.percentile(lv, 75) - np.percentile(lv, 25))
            dm.loc[idx, "z_subj"] = (lv - float(np.median(lv))) / (iq if iq >= 1e-6 else (float(np.std(lv)) + 1e-6))
        for ts in subs:
            tr_i, te_i = gsd.index[gsd["subject"] != ts], gsd.index[gsd["subject"] == ts]
            dm.loc[te_i, "r4_thr"] = opt_thr_scores(gsd.loc[tr_i, "y_true"].values, dm.loc[tr_i, "z_subj"].values)

    per_sub_seed = dm.groupby(["subject", "seed"]).apply(
        lambda g: pd.Series({
            "R1": balanced_accuracy_score(g["y_true"], (g["prob"] >= 0.5).astype(int)) * 100.0,
            "R2": balanced_accuracy_score(g["y_true"], (g["prob"] >= g["threshold"]).astype(int)) * 100.0,
            "R4": balanced_accuracy_score(g["y_true"], (g["z_subj"] >= g["r4_thr"]).astype(int)) * 100.0,
            "AUROC": roc_auc_score(g["y_true"], g["logit"]),
        })
    )
    per_s = per_sub_seed.groupby("subject").mean()
    ssd = float(per_sub_seed.groupby("seed")["R2"].mean().std(ddof=1)) if len(seeds) > 1 else 0.0
    bshares = []
    for cv in (1, 0):
        sc = dm[dm["y_true"] == cv]
        vt = float(np.var(sc["logit"].values, ddof=1))
        if vt > 1e-12:
            vb = float(np.var(sc.groupby("subject")["logit"].mean().values, ddof=1))
            bshares.append(min(1.0, vb / vt))
    return per_s, float(np.mean(bshares)) if bshares else np.nan, ssd


def run_linear_parity_baselines(d_orig, d_ica08, d_ica07, out_dir: Path):
    print("\n--- [LINEAR PARITY CHECK] BAND POWER + LR (ORIG vs 100%-PARITY ICA) ---", flush=True)
    subs = np.array([norm_sub(s) for s in d_orig["subs"]])
    y = d_orig["y"].astype(int).ravel()
    active_ch = np.where(d_orig["node_mask"].astype(bool).mean(axis=0) > 0.5)[0]

    def eval_bp(X_node, n_bands, name):
        X = np.nan_to_num(X_node[:, :n_bands, active_ch, 0].reshape(len(y), -1).astype(float), nan=0.0)
        rows = []
        for ts in SUBS_29:
            tr_m, te_m = (subs != ts), (subs == ts)
            sc = StandardScaler().fit(X[tr_m])
            X_tr, X_te = sc.transform(X[tr_m]), sc.transform(X[te_m])
            va_rel = np.isin(subs[tr_m], sorted(np.unique(subs[tr_m]).tolist())[::5])
            clf_in = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=42).fit(X_tr[~va_rel], y[tr_m][~va_rel])
            tau = opt_thr_probs(y[tr_m][va_rel], clf_in.predict_proba(X_tr[va_rel])[:, 1])
            clf = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=42).fit(X_tr, y[tr_m])
            lg, pr = clf.decision_function(X_te), clf.predict_proba(X_te)[:, 1]
            for i_w in range(len(lg)):
                rows.append({"model": name, "seed": 0, "subject": ts, "window_idx": i_w,
                             "y_true": int(y[te_m][i_w]), "prob": float(pr[i_w]), "logit": float(lg[i_w]), "threshold": float(tau)})
        return score_df(pd.DataFrame(rows))

    ref_ps, rows = None, []
    for name, Xn, nb in [
        ("BP_LR_Orig_5band", d_orig["X_node"], 5),
        ("BP_LR_Orig_NoGamma", d_orig["X_node"], 4),
        ("BP_LR_ICA08_5band", d_ica08["X_node"], 5),
        ("BP_LR_ICA08_NoGamma", d_ica08["X_node"], 4),
        ("BP_LR_ICA07_5band", d_ica07["X_node"], 5),
    ]:
        ps, bsh, _ = eval_bp(Xn, nb, name)
        if ref_ps is None:
            ref_ps = ps
            d_r4, d_au, p_r4, p_au = 0.0, 0.0, np.nan, np.nan
        else:
            t4 = tost_wilcoxon((ps["R4"] - ref_ps["R4"]).values, 1.0)
            ta = tost_wilcoxon((ps["AUROC"] - ref_ps["AUROC"]).values, 0.01)
            d_r4, d_au, p_r4, p_au = t4["mean"], ta["mean"], t4["p_two"], ta["p_two"]
        rows.append({
            "model": name, "R1_05": float(ps["R1"].mean()), "R2_inner": float(ps["R2"].mean()),
            "R4_TTA": float(ps["R4"].mean()), "dR4_vs_Orig": d_r4, "p_R4": p_r4,
            "AUROC": float(ps["AUROC"].mean()), "dAU_vs_Orig": d_au, "p_AU": p_au, "BShare": bsh,
        })
    df_bp = pd.DataFrame(rows)
    df_bp.to_csv(out_dir / "ica_v2_parity_bandpower_lr_summary.csv", index=False)
    print(df_bp.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)


def phase_build(root: Path, out_dir: Path, n_workers: int = 6):
    print("=" * 96 + "\n [PHASE BUILD] 100%-PARITY ICA CACHE + 0-REMOVED PARITY GATE\n" + "=" * 96, flush=True)
    z_orig = np.load(root / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    d_orig = {k: z_orig[k] for k in z_orig.files}

    tasks = [(s, str(root), str(out_dir), 30) for s in SUBS_29]
    t0 = time.time()
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            recs = list(ex.map(_process_one_subject_worker, tasks))
    else:
        recs = [_process_one_subject_worker(t) for t in tasks]

    pd.DataFrame(recs).to_csv(out_dir / "ica_v2_component_counts.csv", index=False)
    print(f"[ICA EXTRACT DONE] All 29 subjects processed in {time.time() - t0:.1f}s", flush=True)

    orig_subs = np.array([norm_sub(s) for s in d_orig["subs"]])
    ordered_subs = []
    for s in orig_subs:
        if not ordered_subs or ordered_subs[-1] != s:
            ordered_subs.append(s)
    sub_cache = out_dir / "per_subject_cache"

    def concat_tag(tag):
        xs, wps, aes, ys, hs, sbs = [], [], [], [], [], []
        for s in ordered_subs:
            d = np.load(sub_cache / f"{s}_{tag}.npz", allow_pickle=True)
            xs.append(d["X_node_raw"]); wps.append(d["A_wpli"]); aes.append(d["A_aec"])
            ys.append(d["y"]); hs.append(d["half"]); sbs.append(np.full(len(d["y"]), s))
        return np.concatenate(xs), np.concatenate(wps), np.concatenate(aes), np.concatenate(ys), np.concatenate(hs), np.concatenate(sbs)

    X0_raw, wp0, ae0, y0, _, s0 = concat_tag("zero_rem")
    assert len(y0) == len(d_orig["y"]), f"Window count mismatch! 0-rem={len(y0)} vs orig={len(d_orig['y'])}"
    assert np.array_equal(y0, d_orig["y"].astype(int).ravel()), "Label alignment mismatch!"
    assert np.array_equal(s0, orig_subs), "Subject alignment mismatch!"

    nm = d_orig["node_mask"].astype(bool)
    mae_wp = float(np.mean(np.abs(wp0.astype(np.float32) - d_orig["A_wpli"].astype(np.float32))))
    mae_ae = float(np.mean(np.abs(ae0.astype(np.float32) - d_orig["A_aec"].astype(np.float32))))
    best_mode, best_mae_x, best_corr_x, all_modes, apply_std = calibrate_exact_x_standardization(
        X0_raw, d_orig["X_node"].astype(np.float32), nm, orig_subs
    )

    parity = {
        "n_windows_match": True, "n_windows": int(len(y0)),
        "mae_A_wpli_0rem_vs_orig": mae_wp, "mae_A_aec_0rem_vs_orig": mae_ae,
        "orig_A_aec_mean": float(d_orig["A_aec"].astype(np.float32).mean()),
        "zero_rem_A_aec_mean": float(ae0.astype(np.float32).mean()),
        "x_std_best_mode": best_mode, "x_std_mae_0rem_vs_orig": best_mae_x, "x_std_corr_0rem_vs_orig": best_corr_x,
        "all_x_std_modes": all_modes,
        "PARITY_PASSED": bool(mae_wp < 5e-3 and mae_ae < 5e-3 and best_corr_x > 0.995),
    }
    (out_dir / "ica_v2_parity_audit.json").write_text(json.dumps(parity, indent=2))
    print("\n=== 0-COMPONENT-REMOVED PARITY AUDIT ===")
    print(json.dumps(parity, indent=2), flush=True)
    if not parity["PARITY_PASSED"]:
        raise RuntimeError("PARITY GATE FAILED! Check runs/v7/ica_v2_parity/ica_v2_parity_audit.json!")

    saved = {}
    for tag in ("thr08", "thr07"):
        Xr, wp, ae, _, _, _ = concat_tag(tag)
        X_std = apply_std(Xr)
        d_out = {k: d_orig[k] for k in d_orig.files}
        d_out["X_node"] = X_std
        d_out["A_wpli"] = wp.astype(np.float16)
        d_out["A_aec"] = ae.astype(np.float16)
        out_npz = out_dir / f"dataset_ica_v2_parity_{tag}.npz"
        np.savez_compressed(out_npz, **d_out)
        saved[tag] = d_out
        print(f"  [SAVED PARITY NPZ] {out_npz} | A_aec mean={float(ae.astype(np.float32).mean()):.4f} (orig={parity['orig_A_aec_mean']:.4f})", flush=True)

    run_linear_parity_baselines(d_orig, saved["thr08"], saved["thr07"], out_dir)
    print("[PASS PHASE BUILD]", flush=True)


def set_gpu_det(seed: int):
    import torch
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        pass


def run_gpu_variant(root: Path, out_dir: Path, vname: str, npz_path: Path, zero_gamma: bool = False):
    import torch
    import gazegraph_superior_core as ggc
    spec = importlib.util.spec_from_file_location("m10", str(root / "v7_pipeline" / "10_gpu_g1_g2_g3_and_gate1.py"))
    m10 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m10)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    z = np.load(npz_path, allow_pickle=True)
    d_use = {k: z[k].copy() if isinstance(z[k], np.ndarray) else z[k] for k in z.files}
    if zero_gamma:
        d_use["X_node"][:, 4, :, :] = 0.0
        d_use["A_wpli"][:, 4, :, :] = 0.0
        d_use["A_aec"][:, 4, :, :] = 0.0

    reg, pos = m10.load_canonical_priors(root, [str(c).strip() for c in d_use["ch_names"]], device)
    X_inv = ggc.extract_neuro_11ch(d_use["X_node"], d_use["A_wpli"], d_use["A_aec"], d_use["node_mask"])
    subs = np.array([norm_sub(s) for s in d_use["subs"]])
    y = d_use["y"].astype(int).ravel()

    sh_dir = out_dir / "shards" / vname
    sh_dir.mkdir(parents=True, exist_ok=True)
    all_dfs, t0, n_new = [], time.time(), 0
    tot, done = len(SEEDS3) * len(SUBS_29), 0
    for sd in SEEDS3:
        for s in SUBS_29:
            fp = sh_dir / f"{s}__s{sd}.csv"
            if fp.exists() and fp.stat().st_size > 100:
                all_dfs.append(pd.read_csv(fp)); done += 1; continue
            set_gpu_det(sd * 31 + 7)
            tr_i, te_i = np.where(subs != s)[0], np.where(subs == s)[0]
            tr_rel, va_rel = m10.get_canonical_inner_split(subs[tr_i], sd)
            va_lg, te_lg, _, _, _, _ = ggc._train_single_inner_split(
                d_use, X_inv, tr_i[tr_rel], tr_i[va_rel], te_i, reg, pos,
                ablation="full", M_temporal=3, epochs=18, pretrain_epochs=1,
                seed=sd * 31 + 7, gamma_bsa=3.5, beta_rex=1.5, lam_inv=0.16, lam_l2=0.010,
                return_model=False,
            )
            ta, tb = ggc.fit_temperature_only(va_lg, y[tr_i[va_rel]])
            va_p = expit(np.clip(ta * va_lg + tb, -20.0, 20.0))
            te_lg_c = np.clip(ta * te_lg + tb, -20.0, 20.0)
            tau = opt_thr_probs(y[tr_i[va_rel]], va_p)
            df_s = pd.DataFrame({
                "run_id": "ica_v2_parity", "model": f"GazeGraph ({vname})", "variant": vname,
                "seed": sd, "subject": s, "window_idx": np.arange(len(te_i)),
                "y_true": y[te_i], "prob": expit(te_lg_c), "logit": te_lg_c, "threshold": tau,
            })
            df_s.to_csv(fp, index=False); all_dfs.append(df_s)
            n_new += 1; done += 1
            if n_new % 15 == 0 or done == tot:
                print(f"    [{vname:24s}] {done:2d}/{tot} shards ({time.time() - t0:.0f}s)", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    df_full = pd.concat(all_dfs, ignore_index=True)
    df_full.to_csv(out_dir / f"{vname}_predictions.csv", index=False)
    ps, bsh, ssd = score_df(df_full)
    print(f"  [DONE {vname:24s}] R1={ps['R1'].mean():5.2f}% | R2={ps['R2'].mean():5.2f}% (sd={ssd:.2f}) | R4={ps['R4'].mean():5.2f}% | AUROC={ps['AUROC'].mean():.4f} | BShare={bsh*100:.1f}% ({time.time()-t0:.0f}s)", flush=True)


def phase_summarize(root: Path, out_dir: Path):
    print("\n" + "=" * 96 + "\n [SUMMARIZE] 100%-PARITY WITHIN-BATCH ICA SUMMARY TABLE\n" + "=" * 96)
    ref_csv = root / "runs" / "v7" / "phase2_group_ablations" / "batch_full_ref_predictions.csv"
    ref_ps, ref_bsh, ref_ssd = score_df(pd.read_csv(ref_csv))

    rows = [{
        "Variant": "orig_5band_batch_ref", "R1_05": float(ref_ps["R1"].mean()),
        "R2_inner": float(ref_ps["R2"].mean()), "R4_TTA": float(ref_ps["R4"].mean()),
        "dR4_vs_Orig": 0.0, "p_R4": np.nan, "tost_R4": "Reference",
        "AUROC": float(ref_ps["AUROC"].mean()), "dAU_vs_Orig": 0.0, "p_AU": np.nan, "tost_AU": "Reference",
        "BShare": ref_bsh, "seed_sd_R2": ref_ssd,
    }]
    for vname in ("orig_nogamma", "ica_v2_thr08_5band", "ica_v2_thr08_nogamma", "ica_v2_thr07_5band"):
        fp = out_dir / f"{vname}_predictions.csv"
        if not fp.exists():
            print(f"  [WARN] Missing {fp}"); continue
        ps, bsh, ssd = score_df(pd.read_csv(fp))
        ci = ref_ps.index.intersection(ps.index)
        t4 = tost_wilcoxon((ref_ps.loc[ci, "R4"] - ps.loc[ci, "R4"]).values, 1.0)
        ta = tost_wilcoxon((ref_ps.loc[ci, "AUROC"] - ps.loc[ci, "AUROC"]).values, 0.01)
        rows.append({
            "Variant": vname, "R1_05": float(ps.loc[ci, "R1"].mean()),
            "R2_inner": float(ps.loc[ci, "R2"].mean()), "R4_TTA": float(ps.loc[ci, "R4"].mean()),
            "dR4_vs_Orig": -t4["mean"], "p_R4": t4["p_two"], "tost_R4": t4["verdict"],
            "AUROC": float(ps.loc[ci, "AUROC"].mean()), "dAU_vs_Orig": -ta["mean"], "p_AU": ta["p_two"], "tost_AU": ta["verdict"],
            "BShare": bsh, "seed_sd_R2": ssd,
        })
    df_sum = pd.DataFrame(rows)
    df_sum.to_csv(out_dir / "ica_v2_parity_within_batch_summary.csv", index=False)
    print(df_sum.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--phase", required=True, choices=["build", "gpu0", "gpu1", "summarize"])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    r = Path(args.root)
    out_dir = r / "runs" / "v7" / "ica_v2_parity"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "build":
        phase_build(r, out_dir, n_workers=args.workers)
    elif args.phase == "gpu0":
        run_gpu_variant(r, out_dir, "ica_v2_thr08_5band", out_dir / "dataset_ica_v2_parity_thr08.npz", zero_gamma=False)
        run_gpu_variant(r, out_dir, "ica_v2_thr07_5band", out_dir / "dataset_ica_v2_parity_thr07.npz", zero_gamma=False)
        print("[DONE PHASE gpu0]", flush=True)
    elif args.phase == "gpu1":
        run_gpu_variant(r, out_dir, "ica_v2_thr08_nogamma", out_dir / "dataset_ica_v2_parity_thr08.npz", zero_gamma=True)
        run_gpu_variant(r, out_dir, "orig_nogamma", r / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", zero_gamma=True)
        print("[DONE PHASE gpu1]", flush=True)
    elif args.phase == "summarize":
        phase_summarize(r, out_dir)


if __name__ == "__main__":
    main()
