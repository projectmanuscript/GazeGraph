#!/usr/bin/env python3
# Module: 07_complete_audit/14_step5_ica_background.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 07_complete_audit/14_step5_ica_background.py

"""
V7 Module 06 -- STEP 5: Background ICA Cleaning (MNE + mne-icalabel -> ica_v1).
- Fits Extended Infomax ICA (~30 comp) per subject on 1-100 Hz avg-ref copy (bad ch excluded).
- Rejects {eye blink, muscle artifact, heart beat, line noise, channel noise} at p>=0.8
  (and saves sensitivity cache at p>=0.7).
- Applies strictly to original 0.5-45 Hz data.
- Logs removed component counts per subject & type -> runs/v7/ica_v1/ica_component_counts.csv.
- Recomputes 10-s windows (5-s step), 5-band log band power, wPLI, and AEC ->
  runs/v7/ica_v1/dataset_ica_v1_thr08.npz & dataset_ica_v1_thr07.npz.
"""
import argparse
import json
import re
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
import mne
from mne.preprocessing import ICA
from mne_icalabel import label_components
from scipy.signal import butter, filtfilt, hilbert, welch

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
SUBS_29 = [f"sub-{i:02d}" for i in range(1, 31) if i != 6]
BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
REJECT_LABELS = {"eye blink", "muscle artifact", "heart beat", "line noise", "channel noise"}


def norm_sub(v):
    s = str(v).strip().lower()
    m = re.search(r"(\d+)", s)
    return f"sub-{int(m.group(1)):02d}" if m else s


def find_block_intervals_from_events(ev_path: Path, sfreq: float, n_times: int):
    dur_total = n_times / sfreq
    if not ev_path.exists():
        return (0.0, min(600.0, dur_total * 0.65)), (min(600.0, dur_total * 0.65), dur_total)
    ev = pd.read_csv(ev_path, sep="\t")
    t_col = next((c for c in ev.columns if "onset" in c.lower()), ev.columns[0])
    v_col = next((c for c in ev.columns if any(k in c.lower() for k in ("trial_type", "value", "code", "event", "desc"))), ev.columns[-1])
    ev["_t"] = pd.to_numeric(ev[t_col], errors="coerce")
    ev["_v"] = ev[v_col].astype(str).str.strip().str.lower()

    ph_rows = ev[ev["_v"].str.contains(r"phone|smart|\bsm\b|s\s*1\b|start_phone|mobile", regex=True, na=False)]
    vd_rows = ev[ev["_v"].str.contains(r"video|\bvm\b|s\s*2\b|start_video|watch", regex=True, na=False)]
    if not ph_rows.empty and not vd_rows.empty:
        t_ph0 = float(ph_rows["_t"].iloc[0])
        t_vd0 = float(vd_rows["_t"].iloc[0])
        t_ph1 = min(t_ph0 + 600.0, t_vd0 if t_vd0 > t_ph0 else dur_total)
        t_vd1 = min(t_vd0 + 300.0, dur_total)
        return (t_ph0, t_ph1), (t_vd0, t_vd1)

    ts = sorted(ev["_t"].dropna().unique().tolist()) + [dur_total]
    segs = [(ts[i], ts[i + 1], ts[i + 1] - ts[i]) for i in range(len(ts) - 1)]
    ph_seg = next((s for s in segs if 500 <= s[2] <= 700), None)
    vd_seg = next((s for s in segs if 240 <= s[2] <= 380), None)
    if ph_seg and vd_seg:
        return (ph_seg[0], ph_seg[0] + 600.0), (vd_seg[0], vd_seg[0] + 300.0)
    return (0.0, min(600.0, dur_total - 300.0)), (max(0.0, dur_total - 300.0), dur_total)


def compute_window_features(win_eeg: np.ndarray, sfreq: float, valid_mask: np.ndarray):
    C = win_eeg.shape[0]
    bp = np.zeros((5, C), dtype=np.float32)
    wpli = np.zeros((5, C, C), dtype=np.float16)
    aec = np.zeros((5, C, C), dtype=np.float16)
    nyq = 0.5 * sfreq

    freqs, psd = welch(win_eeg, fs=sfreq, nperseg=min(int(sfreq * 2), win_eeg.shape[1]), axis=1)
    for b_idx, (lo, hi) in enumerate(BANDS):
        fmask = (freqs >= lo) & (freqs <= hi)
        if np.any(fmask):
            p_b = np.log10(np.maximum(np.mean(psd[:, fmask], axis=1), 1e-18))
            p_b[~valid_mask] = 0.0
            bp[b_idx] = p_b.astype(np.float32)

        b_c, a_c = butter(4, [lo / nyq, min(hi / nyq, 0.99)], btype="band")
        z = hilbert(filtfilt(b_c, a_c, win_eeg, axis=1), axis=1)
        env = np.abs(z)
        env_c = env - env.mean(axis=1, keepdims=True)
        env_n = env_c / (np.linalg.norm(env_c, axis=1, keepdims=True) + 1e-12)
        aec_m = np.clip(env_n @ env_n.T, -1.0, 1.0)
        np.fill_diagonal(aec_m, 0.0)
        aec_m[~valid_mask, :] = 0.0; aec_m[:, ~valid_mask] = 0.0
        aec[b_idx] = aec_m.astype(np.float16)

        T = z.shape[1]
        num = np.zeros((C, C), dtype=np.float64)
        den = np.zeros((C, C), dtype=np.float64)
        for t0 in range(0, T, 250):
            zc = z[:, t0 : t0 + 250]
            im = (zc[:, None, :] * np.conj(zc[None, :, :])).imag
            num += im.sum(axis=-1)
            den += np.abs(im).sum(axis=-1)
        wpli_m = np.abs(num) / (den + 1e-12)
        np.fill_diagonal(wpli_m, 0.0)
        wpli_m[~valid_mask, :] = 0.0; wpli_m[:, ~valid_mask] = 0.0
        wpli[b_idx] = wpli_m.astype(np.float16)

    return bp, wpli, aec


def extract_subject_windows(raw_clean, ch_order, valid_mask, ph_iv, vd_iv, target_n_ph, target_n_vd):
    sfreq = float(raw_clean.info["sfreq"])
    win_samp, step_samp = int(round(10.0 * sfreq)), int(round(5.0 * sfreq))
    avail = {c.lower(): idx for idx, c in enumerate(raw_clean.ch_names)}
    data_full = raw_clean.get_data()
    aligned = np.zeros((len(ch_order), data_full.shape[1]), dtype=np.float64)
    for i, cname in enumerate(ch_order):
        if cname.lower() in avail:
            aligned[i] = data_full[avail[cname.lower()]]

    bp_l, wpli_l, aec_l, y_l, half_l = [], [], [], [], []
    for lbl, (t0, t1), n_target in [(1, ph_iv, target_n_ph), (0, vd_iv, target_n_vd)]:
        s0 = int(round(t0 * sfreq)) + step_samp
        s1 = min(aligned.shape[1], int(round(t1 * sfreq))) - step_samp
        starts = list(range(s0, max(s0, s1 - win_samp + 1), step_samp))
        if n_target > 0 and len(starts) > n_target:
            starts = starts[:n_target]
        mid = len(starts) // 2
        for wi, st in enumerate(starts):
            seg = aligned[:, st : st + win_samp]
            if seg.shape[1] < win_samp:
                continue
            bp, wp, ae = compute_window_features(seg, sfreq, valid_mask)
            bp_l.append(bp); wpli_l.append(wp); aec_l.append(ae)
            y_l.append(lbl); half_l.append(0 if wi < mid else 1)

    return (
        np.stack(bp_l) if bp_l else np.zeros((0, 5, len(ch_order)), dtype=np.float32),
        np.stack(wpli_l) if wpli_l else np.zeros((0, 5, len(ch_order), len(ch_order)), dtype=np.float16),
        np.stack(aec_l) if aec_l else np.zeros((0, 5, len(ch_order), len(ch_order)), dtype=np.float16),
        np.array(y_l, dtype=np.int64), np.array(half_l, dtype=np.int64),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--n-components", type=int, default=30)
    args = ap.parse_args()
    r = Path(args.root)

    out_dir = r / "runs" / "v7" / "ica_v1"
    sub_cache_dir = out_dir / "per_subject_cache"
    sub_cache_dir.mkdir(parents=True, exist_ok=True)

    z_orig = np.load(r / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    orig_subs = np.array([norm_sub(s) for s in z_orig["subs"]])
    orig_y = z_orig["y"].astype(int).ravel()
    orig_nm = z_orig["node_mask"].astype(bool)
    ch_order = [str(c).strip() for c in z_orig["ch_names"]]

    log_rows = []
    for sub in SUBS_29:
        vhdr = r / "data" / "ds007537" / sub / "eeg" / f"{sub}_task-phoneuse_eeg.vhdr"
        ev_p = r / "data" / "ds007537" / sub / "eeg" / f"{sub}_task-phoneuse_events.tsv"
        done_flag = sub_cache_dir / f"{sub}_done.json"

        ms = (orig_subs == sub)
        valid_mask = orig_nm[ms].mean(axis=0) > 0.5
        n_ph_tgt = int(((orig_subs == sub) & (orig_y == 1)).sum())
        n_vd_tgt = int(((orig_subs == sub) & (orig_y == 0)).sum())

        if done_flag.exists():
            rec = json.loads(done_flag.read_text())
            log_rows.append(rec)
            print(f"  [CACHED] {sub}: rej@0.8={rec['n_rej_08']} | rej@0.7={rec['n_rej_07']}", flush=True)
            continue
        if not vhdr.exists():
            print(f"  [WARN] Missing {vhdr}", flush=True); continue

        print(f"  [ICA] Processing {sub} (good ch={int(valid_mask.sum())}/64) ...", flush=True)
        raw = mne.io.read_raw_brainvision(str(vhdr), preload=True, verbose=False)
        try:
            raw.set_montage("standard_1005", match_case=False, on_missing="ignore", verbose=False)
        except Exception:
            pass
        if raw.info["sfreq"] > 256.0:
            raw.resample(250.0, verbose=False)

        good_names = {ch_order[i].lower() for i in range(len(ch_order)) if valid_mask[i]}
        eeg_picks = mne.pick_types(raw.info, eeg=True)
        raw.info["bads"] = [raw.ch_names[i] for i in eeg_picks if raw.ch_names[i].lower() not in good_names]

        raw_05_45 = raw.copy().filter(0.5, 45.0, fir_design="firwin", verbose=False)
        raw_ica = raw.copy().filter(1.0, min(100.0, raw.info["sfreq"] / 2.0 - 1.0), fir_design="firwin", verbose=False)
        raw_ica.set_eeg_reference("average", projection=False, verbose=False)

        n_good = len(mne.pick_types(raw_ica.info, eeg=True, exclude="bads"))
        n_comp = min(args.n_components, max(5, n_good - 2))
        ica = ICA(n_components=n_comp, method="infomax", fit_params=dict(extended=True), random_state=2027, max_iter="auto")
        ica.fit(raw_ica, picks="eeg", verbose=False)

        ic_res = label_components(raw_ica, ica, method="iclabel")
        labels = [str(x).lower() for x in ic_res["labels"]]
        probs = np.asarray(ic_res["y_pred_proba"], dtype=float)
        rej_08 = [i for i, (lb, pr) in enumerate(zip(labels, probs)) if (lb in REJECT_LABELS and pr >= 0.80)]
        rej_07 = [i for i, (lb, pr) in enumerate(zip(labels, probs)) if (lb in REJECT_LABELS and pr >= 0.70)]

        rec = {"subject": sub, "n_good_ch": n_good, "n_ica_comp": n_comp, "n_rej_08": len(rej_08), "n_rej_07": len(rej_07)}
        for art_t in sorted(REJECT_LABELS):
            k = art_t.replace(" ", "_")
            rec[f"n08_{k}"] = sum(1 for i in rej_08 if labels[i] == art_t)
            rec[f"n07_{k}"] = sum(1 for i in rej_07 if labels[i] == art_t)

        ph_iv, vd_iv = find_block_intervals_from_events(ev_p, float(raw_05_45.info["sfreq"]), raw_05_45.n_times)
        for tag, rej_list in [("thr08", rej_08), ("thr07", rej_07)]:
            raw_clean = raw_05_45.copy()
            ica.exclude = rej_list
            ica.apply(raw_clean, verbose=False)
            bp, wp, ae, y_s, h_s = extract_subject_windows(raw_clean, ch_order, valid_mask, ph_iv, vd_iv, n_ph_tgt, n_vd_tgt)
            np.savez_compressed(
                sub_cache_dir / f"{sub}_{tag}.npz", bp=bp, A_wpli=wp, A_aec=ae, y=y_s, half=h_s,
                node_mask=np.broadcast_to(valid_mask[None, :], (len(y_s), len(ch_order))).copy(),
                subs=np.full(len(y_s), sub),
            )

        done_flag.write_text(json.dumps(rec, indent=2))
        log_rows.append(rec)
        print(f"  [ICA DONE] {sub}: comp={n_comp} | rej@0.8={len(rej_08)} (eye={rec['n08_eye_blink']}, mus={rec['n08_muscle_artifact']}, hrt={rec['n08_heart_beat']}) | rej@0.7={len(rej_07)}", flush=True)

    pd.DataFrame(log_rows).to_csv(out_dir / "ica_component_counts.csv", index=False)

    for tag in ("thr08", "thr07"):
        bps, wps, aes, ys, hs, nms, sbs = [], [], [], [], [], [], []
        for sub in SUBS_29:
            fp = sub_cache_dir / f"{sub}_{tag}.npz"
            if not fp.exists():
                continue
            d = np.load(fp, allow_pickle=True)
            if len(d["y"]) == 0:
                continue
            bps.append(d["bp"]); wps.append(d["A_wpli"]); aes.append(d["A_aec"])
            ys.append(d["y"]); hs.append(d["half"]); nms.append(d["node_mask"]); sbs.append(d["subs"])
        if ys:
            bp_all, wp_all, ae_all, nm_all = np.concatenate(bps), np.concatenate(wps), np.concatenate(aes), np.concatenate(nms)
            X_node_ica = np.zeros((len(bp_all), 5, 64, 10), dtype=np.float32)
            X_node_ica[:, :, :, 0] = bp_all
            X_node_ica[:, :, :, 1] = wp_all.astype(np.float32).mean(axis=-1)
            X_node_ica[:, :, :, 2] = ae_all.astype(np.float32).mean(axis=-1)
            out_npz = out_dir / f"dataset_ica_v1_{tag}.npz"
            np.savez_compressed(
                out_npz, X_node=X_node_ica, A_wpli=wp_all, A_aec=ae_all, node_mask=nm_all,
                y=np.concatenate(ys), half=np.concatenate(hs), subs=np.concatenate(sbs),
                ch_names=np.array(ch_order),
            )
            print(f"[PASS STEP 5] Built {out_npz} ({len(bp_all)} windows, {len(ys)} subjects)", flush=True)


if __name__ == "__main__":
    main()
