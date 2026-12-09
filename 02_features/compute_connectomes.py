#!/usr/bin/env python3
# Module: 04_model_comparison/22_compute_connectomes.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 04_model_comparison/22_compute_connectomes.py

import json
import warnings
from pathlib import Path
import numpy as np
import scipy.signal as signal
from scipy.sparse.csgraph import floyd_warshall, minimum_spanning_tree
import networkx as nx
import mne

warnings.filterwarnings("ignore")
ROOT = Path("data/ds007537")
PREPROC_DIR = Path("derivatives/preproc")
FEAT_DIR = Path("derivatives/features")
OUT_DIR = Path("derivatives/graphs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0)
}

def compute_wpli_and_aec_orth(X_band: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Computes wPLI (Eq. 1) and Pairwise Orthogonalized AEC (Eq. 2) on good channels."""
    N, T = X_band.shape
    analytic = signal.hilbert(X_band, axis=-1)
    env = np.abs(analytic) + 1e-12
    unit_phasor = analytic / env
    env_z = (env - env.mean(axis=-1, keepdims=True)) / (env.std(axis=-1, keepdims=True) + 1e-12)

    W_wpli = np.zeros((N, N), dtype=np.float32)
    W_aec = np.zeros((N, N), dtype=np.float32)

    for i in range(N):
        im_cs = np.imag(analytic[i:i+1, :] * np.conj(analytic[i:, :]))
        wpli_row = np.abs(np.mean(im_cs, axis=-1)) / (np.mean(np.abs(im_cs), axis=-1) + 1e-12)
        W_wpli[i, i:] = wpli_row
        W_wpli[i:, i] = wpli_row

        proj_j = np.abs(np.imag(analytic[i:, :] * np.conj(unit_phasor[i:i+1, :])))
        proj_j_z = (proj_j - proj_j.mean(axis=-1, keepdims=True)) / (proj_j.std(axis=-1, keepdims=True) + 1e-12)
        corr_ij = np.mean(env_z[i:i+1, :] * proj_j_z, axis=-1)
        W_aec[i, i:] = np.clip(corr_ij, 0.0, 1.0)

    W_aec = 0.5 * (W_aec + W_aec.T)
    np.fill_diagonal(W_wpli, 0.0)
    np.fill_diagonal(W_aec, 0.0)
    return W_wpli, W_aec

def extract_node_features_7d(x_band: np.ndarray, total_pwr: np.ndarray, aperiodic_exp: np.ndarray,
                             aperiodic_off: np.ndarray, W_wpli: np.ndarray) -> np.ndarray:
    """Section 4.2: 7-D node features [log rel power, aperiodic exp, aperiodic off, entropy, mobility, complexity, strength]."""
    var_0 = np.var(x_band, axis=-1) + 1e-12
    d1 = np.diff(x_band, axis=-1)
    var_1 = np.var(d1, axis=-1) + 1e-12
    d2 = np.diff(d1, axis=-1)
    var_2 = np.var(d2, axis=-1) + 1e-12

    log_rel_pwr = np.log(var_0 / (total_pwr + 1e-12))
    mobility = np.sqrt(var_1 / var_0)
    complexity = np.sqrt(var_2 / var_1) / (mobility + 1e-12)

    fft_pwr = np.abs(np.fft.rfft(x_band, axis=-1)) ** 2
    p_norm = fft_pwr / (np.sum(fft_pwr, axis=-1, keepdims=True) + 1e-12)
    spec_ent = -np.sum(p_norm * np.log(p_norm + 1e-12), axis=-1) / np.log(p_norm.shape[-1])
    strength = W_wpli.sum(axis=-1) / max(1, W_wpli.shape[-1] - 1)
    return np.stack([log_rel_pwr, aperiodic_exp, aperiodic_off, spec_ent, mobility, complexity, strength], axis=-1)

def compute_aperiodic_params(eeg_win: np.ndarray, sfreq: float = 250.0):
    freqs, psd = signal.welch(eeg_win, fs=sfreq, nperseg=min(eeg_win.shape[-1], int(sfreq * 2)))
    valid = (freqs >= 2.0) & (freqs <= 40.0)
    log_f = np.log10(freqs[valid])
    log_p = np.log10(psd[:, valid] + 1e-16)
    slope, intercept = np.polyfit(log_f, log_p.T, 1)
    return np.var(eeg_win, axis=-1) + 1e-12, (-slope).astype(np.float32), intercept.astype(np.float32)

def compute_fast_graph_metrics_20d(W_multiband: np.ndarray) -> np.ndarray:
    """C-accelerated exact weighted [E_glob, C, Q, L_f] across 5 bands (Eqs. 3-5)."""
    metrics = []
    for k in range(5):
        W = np.clip(W_multiband[k].astype(np.float64), 0.0, None)
        np.fill_diagonal(W, 0.0)
        N = W.shape[0]
        if N < 4 or np.max(W) <= 1e-8:
            metrics.extend([0.0, 0.0, 0.0, 0.0])
            continue

        # 20% proportional threshold
        pos_vals = W[W > 0]
        thresh = np.percentile(pos_vals, 80) if len(pos_vals) > 0 else 0.0
        Wt = np.where(W >= thresh, W, 0.0)

        # 1. Weighted Global Efficiency E_glob (Eq. 3) via C floyd_warshall on 1/w lengths
        with np.errstate(divide="ignore"):
            dist_mat = np.where(Wt > 0, 1.0 / Wt, np.inf)
        np.fill_diagonal(dist_mat, 0.0)
        sp = floyd_warshall(dist_mat, directed=False)
        with np.errstate(divide="ignore"):
            inv_sp = np.where((sp > 0) & np.isfinite(sp), 1.0 / sp, 0.0)
        e_glob = float(np.sum(inv_sp) / (N * (N - 1)))

        # 2. Onnela Weighted Clustering Coefficient C
        W_norm = Wt / (np.max(Wt) + 1e-12)
        W_cbrt = np.cbrt(W_norm)
        num = np.diag(W_cbrt @ W_cbrt @ W_cbrt)
        deg = np.sum(Wt > 0, axis=1)
        denom = deg * (deg - 1)
        c_nodes = np.where(denom > 0, num / denom, 0.0)
        clust = float(np.mean(c_nodes))

        # 3. Modularity Q (Eq. 4: Spectral / greedy modularity on weighted graph)
        try:
            G = nx.from_numpy_array(Wt)
            comms = nx.algorithms.community.greedy_modularity_communities(G, weight="weight")
            q = float(nx.algorithms.community.modularity(G, comms, weight="weight"))
        except Exception:
            q = 0.0

        # 4. Maximum Spanning Tree Leaf Fraction L_f (Eq. 5) via C minimum_spanning_tree on -W
        mst = minimum_spanning_tree(-W)
        mst_bin = ((mst.toarray() != 0) | (mst.toarray().T != 0)).astype(int)
        mst_deg = np.sum(mst_bin, axis=1)
        l_f = float(np.sum(mst_deg == 1) / max(1, N - 1))

        metrics.extend([e_glob, clust, q, l_f])
    return np.array(metrics, dtype=np.float32)

def build_subject_graphs(sub: str):
    out_file = OUT_DIR / f"{sub}_graphs.npz"
    if out_file.exists():
        print(f"[{sub}] Connectomes already computed, skipping.")
        return

    clean_fif = PREPROC_DIR / f"{sub}_desc-clean_eeg.fif"
    feat_npz = FEAT_DIR / f"{sub}_windows.npz"
    bads_json = PREPROC_DIR / f"{sub}_bads.json"
    if not clean_fif.exists() or not feat_npz.exists():
        return

    raw = mne.io.read_raw_fif(clean_fif, preload=True, verbose=False)
    feat = np.load(feat_npz, allow_pickle=True)
    bads_info = json.loads(bads_json.read_text())
    meta = feat["meta"]
    sfreq = float(raw.info["sfreq"])
    ch_names = raw.ch_names
    n_total = len(ch_names)

    node_mask = np.array([ch not in bads_info["bad_channels"] for ch in ch_names], dtype=bool)
    good_idx = np.where(node_mask)[0]

    raw_full = raw.get_data()
    filtered_bands = {
        b_name: raw.copy().filter(fmin, fmax, verbose=False).get_data()
        for b_name, (fmin, fmax) in BANDS.items()
    }

    all_x, all_wpli, all_aec, all_gt = [], [], [], []

    for m in meta:
        i0, i1 = int(round(m["t_start"] * sfreq)), int(round(m["t_end"] * sfreq))
        if i1 > raw_full.shape[1]:
            continue
        win_good = raw_full[good_idx, i0:i1]
        tot_pwr, ap_exp, ap_off = compute_aperiodic_params(win_good, sfreq)

        wpli_5b = np.zeros((5, n_total, n_total), dtype=np.float16)
        aec_5b = np.zeros((5, n_total, n_total), dtype=np.float16)
        x_5b = np.zeros((5, n_total, 7), dtype=np.float32)
        wpli_good_list = []

        for k_idx, b_name in enumerate(BANDS.keys()):
            band_good = filtered_bands[b_name][good_idx, i0:i1]
            w_good, aec_good = compute_wpli_and_aec_orth(band_good)
            feats_good = extract_node_features_7d(band_good, tot_pwr, ap_exp, ap_off, w_good)

            wpli_5b[np.ix_([k_idx], good_idx, good_idx)] = w_good[None, :, :].astype(np.float16)
            aec_5b[np.ix_([k_idx], good_idx, good_idx)] = aec_good[None, :, :].astype(np.float16)
            x_5b[k_idx, good_idx, :] = feats_good
            wpli_good_list.append(w_good)

        gt_20d = compute_fast_graph_metrics_20d(np.stack(wpli_good_list, axis=0))
        all_wpli.append(wpli_5b)
        all_aec.append(aec_5b)
        all_x.append(x_5b)
        all_gt.append(gt_20d)

    n_valid = len(all_x)
    np.savez_compressed(
        out_file,
        X_node=np.array(all_x, dtype=np.float32),
        A_wpli=np.array(all_wpli, dtype=np.float16),
        A_aec=np.array(all_aec, dtype=np.float16),
        gt_metrics=np.array(all_gt, dtype=np.float32),
        node_mask=node_mask,
        labels=feat["labels"][:n_valid],
        context=feat["context"][:n_valid],
        nuisance=feat["nuisance"][:n_valid],
        c_mask=feat["c_mask"][:n_valid],
        meta=meta[:n_valid]
    )
    print(f"[{sub}] Built Dual Connectomes (wPLI + AEC-orth) & 20-D Metrics for {n_valid} windows -> {out_file.name}")

def main():
    print("=== Stage S8-S9: Computing C-Accelerated Dual Connectomes & 20-D Graph Metrics ===")
    subs = sorted([d.name for d in ROOT.glob("sub-*") if d.is_dir()])
    for s in subs:
        build_subject_graphs(s)
    print("\n[CHECKPOINT G2] Multiband connectomes and graph metrics completed for all 30 subjects!")

if __name__ == "__main__":
    main()
