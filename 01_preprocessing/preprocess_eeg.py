#!/usr/bin/env python3
# Module: 01_data_preprocessing/03_preprocess_eeg.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 01_data_preprocessing/03_preprocess_eeg.py

import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import mne
from pyprep.find_noisy_channels import NoisyChannels
from mne_icalabel import label_components

warnings.filterwarnings("ignore")
ROOT = Path("data/ds007537")
SYNC_DIR = Path("derivatives/sync")
OUT_DIR = Path("derivatives/preproc")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def get_saccade_fixation_masks(sub: str, n_samples_250hz: int, sfreq: float = 250.0):
    """Maps Tobii eye-tracking velocity to 250 Hz EEG sample grid for Ploechl et al. (2012) ICA."""
    sync_file = SYNC_DIR / f"{sub}_sync.json"
    a, b = 1.0, 0.0
    if sync_file.exists():
        s_info = json.loads(sync_file.read_text())
        a, b = float(s_info.get("slope_a", 1.0)), float(s_info.get("offset_b", 0.0))

    sac_mask = np.zeros(n_samples_250hz, dtype=bool)
    fix_mask = np.zeros(n_samples_250hz, dtype=bool)

    beh_file = ROOT / sub / "beh" / f"{sub}_task-phoneuse_recording-cyclopean_physio.tsv.gz"
    json_file = ROOT / sub / "beh" / f"{sub}_task-phoneuse_recording-cyclopean_physio.json"
    if not beh_file.exists():
        return sac_mask, fix_mask

    try:
        meta = json.loads(json_file.read_text()) if json_file.exists() else {}
        cols = meta.get("Columns", None)
        df = pd.read_csv(beh_file, sep="\t", header=0 if cols is None else None, names=cols, low_memory=False)
        if len(df) > 0 and str(df.iloc[0, 0]).isalpha():
            df = pd.read_csv(beh_file, sep="\t", low_memory=False)

        t_col = df.columns[0]
        t_et = pd.to_numeric(df[t_col], errors="coerce").values.astype(float)
        if np.nanmedian(np.diff(t_et)) > 50:
            t_et = t_et / (1e6 if np.nanmax(t_et) > 1e7 else 1e3)
        t_eeg = a * t_et + b

        gaze_cols = [c for c in df.columns if any(k in str(c).lower() for k in ["gaze2d", "gaze_x", "gaze_y", "gazepoint", "x", "y"])]
        if len(gaze_cols) >= 2:
            gx = pd.to_numeric(df[gaze_cols[0]], errors="coerce").values
            gy = pd.to_numeric(df[gaze_cols[1]], errors="coerce").values
            dt = np.gradient(t_eeg)
            dt[dt <= 0] = 0.01
            vel = np.hypot(np.gradient(gx), np.gradient(gy)) / dt
            valid = np.isfinite(vel) & (t_eeg >= 0) & (t_eeg < n_samples_250hz / sfreq)
            if valid.sum() > 100:
                sac_times = t_eeg[valid & (vel > np.nanpercentile(vel[valid], 85))]
                fix_times = t_eeg[valid & (vel <= np.nanpercentile(vel[valid], 60))]
                sac_mask[np.clip((sac_times * sfreq).astype(int), 0, n_samples_250hz - 1)] = True
                fix_mask[np.clip((fix_times * sfreq).astype(int), 0, n_samples_250hz - 1)] = True
    except Exception:
        pass
    return sac_mask, fix_mask

def detect_robust_bad_channels(raw: mne.io.BaseRaw) -> list[str]:
    """Combines flat/blown voltage rules + MAD z-score + PyPREP RANSAC."""
    data = raw.get_data(picks="eeg")
    ch_names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True, exclude=[])]
    sd = np.std(data, axis=1)
    ptp = np.ptp(data, axis=1)

    # 1. Flat channels (< 0.1 uV) or extreme blown channels (> 120 uV std or > 2500 uV ptp)
    med_sd = np.median(sd)
    mad_sd = np.median(np.abs(sd - med_sd)) + 1e-12
    robust_z = (sd - med_sd) / (1.4826 * mad_sd)

    rule_bads = [
        ch for ch, s, p, z in zip(ch_names, sd, ptp, robust_z)
        if (s < 1e-7) or (s > 120e-6) or (z > 4.5) or (p > 2500e-6)
    ]

    # 2. PyPREP NoisyChannels
    pyprep_bads = []
    try:
        raw_copy = raw.copy()
        raw_copy.info["bads"] = rule_bads
        nc = NoisyChannels(raw_copy, random_state=97)
        nc.find_bad_by_deviation()
        nc.find_bad_by_correlation()
        nc.find_bad_by_hf_noise()
        pyprep_bads = nc.get_bads()
    except Exception:
        pass

    all_bads = sorted(set(rule_bads) | set(pyprep_bads))
    # Cap bad channels at max 16 (25% rule in Table 15) by worst robust_z if over-flagged
    if len(all_bads) > 16:
        z_map = {ch: abs(z) for ch, z in zip(ch_names, robust_z)}
        all_bads = sorted(all_bads, key=lambda c: z_map.get(c, 0.0), reverse=True)[:16]
    return all_bads

def preprocess_subject(sub_dir: Path):
    sub = sub_dir.name
    clean_fif = OUT_DIR / f"{sub}_desc-clean_eeg.fif"
    bads_file = OUT_DIR / f"{sub}_bads.json"
    if clean_fif.exists() and bads_file.exists():
        print(f"[{sub}] Already preprocessed, skipping.")
        return json.loads(bads_file.read_text())

    vhdr = list((sub_dir / "eeg").glob("*_eeg.vhdr"))[0]
    raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose=False)

    # 1. Save 1000 Hz GSR and PPG
    phys_chs = [ch for ch in raw.ch_names if any(k in ch.upper() for k in ["GSR", "PPG", "EDA", "PLETH"])]
    if phys_chs:
        phys_raw = raw.copy().pick(phys_chs)
        np.savez_compressed(
            OUT_DIR / f"{sub}_physio.npz",
            data=phys_raw.get_data().astype(np.float32),
            ch_names=phys_raw.ch_names,
            sfreq=float(phys_raw.info["sfreq"])
        )
        raw.drop_channels(phys_chs)

    montage = mne.channels.make_standard_montage("standard_1020")
    raw.set_montage(montage, match_case=False, on_missing="ignore")

    # 2. 50 & 100 Hz Notch + 1-100 Hz Filter + 250 Hz Resample
    raw.notch_filter([50.0, 100.0], method="spectrum_fit", verbose=False)
    raw.filter(1.0, 100.0, verbose=False)
    raw.resample(250, npad="auto", verbose=False)

    # 3. Robust Bad Channel Detection (Mask as graph nodes, do NOT interpolate)
    all_bads = detect_robust_bad_channels(raw)
    raw.info["bads"] = all_bads

    # 4. Common Average Reference (automatically excludes raw.info['bads'])
    raw.set_eeg_reference("average", projection=False, verbose=False)

    # 5. Winsorized ICA Training Copy + Rank-Safe Integer n_components (Prevents PCA 1-component crash!)
    n_good = len(raw.ch_names) - len(all_bads)
    n_comp = max(10, min(30, n_good - 1))

    raw_ica_train = raw.copy()
    raw_ica_train._data = np.clip(raw_ica_train._data, -300e-6, 300e-6)

    try:
        ica = mne.preprocessing.ICA(
            n_components=n_comp, method="picard",
            fit_params=dict(ortho=False, extended=True),
            random_state=97, max_iter=500
        )
        ica.fit(raw_ica_train, picks="eeg", verbose=False)
    except Exception:
        ica = mne.preprocessing.ICA(
            n_components=min(20, n_good - 1), method="fastica",
            random_state=97, max_iter=500
        )
        ica.fit(raw_ica_train, picks="eeg", verbose=False)

    drop_indices = set()
    try:
        lab = label_components(raw, ica, method="iclabel")
        for idx, (lbl, prob) in enumerate(zip(lab["labels"], lab["y_pred_proba"])):
            if lbl in ("eye blink", "muscle artifact", "heart beat") and prob > 0.80:
                drop_indices.add(idx)
    except Exception:
        pass

    # Ploechl et al. (2012) Saccade/Fixation variance ratio > 1.1
    sac_mask, fix_mask = get_saccade_fixation_masks(sub, raw.n_times, sfreq=250.0)
    if sac_mask.sum() > 250 and fix_mask.sum() > 250:
        sources = ica.get_sources(raw).get_data()
        ratio = sources[:, sac_mask].var(axis=1) / (sources[:, fix_mask].var(axis=1) + 1e-12)
        drop_indices |= set(np.where(ratio > 1.1)[0].tolist())

    ica.apply(raw, exclude=sorted(drop_indices), verbose=False)

    # 6. Final 1-45 Hz connectivity filter
    raw.filter(None, 45.0, verbose=False)
    raw.save(clean_fif, overwrite=True, verbose=False)

    info = {
        "subject": sub,
        "n_bad_channels": len(all_bads),
        "bad_channels": all_bads,
        "n_ica_dropped": len(drop_indices),
        "ica_dropped": sorted(list(drop_indices)),
        "all_64_channels": raw.ch_names
    }
    with open(bads_file, "w") as f:
        json.dump(info, f, indent=2)
    print(f"[{sub}] Cleaned | Bad Chs: {len(all_bads)}/64 (Masked) | ICA Dropped: {len(drop_indices)}")
    return info

def main():
    print("=== Stage S4: Resuming Robust EEG Preprocessing (30 Subjects) ===")
    subs = sorted([d for d in ROOT.glob("sub-*") if d.is_dir()])
    results = []
    for s in subs:
        try:
            results.append(preprocess_subject(s))
        except Exception as e:
            print(f"[{s.name}] ERROR: {e}")
    bads_counts = [r["n_bad_channels"] for r in results]
    print(f"\n[DONE] Preprocessed {len(results)}/30 subjects | Median Bad Channels: {np.median(bads_counts):.1f}")

if __name__ == "__main__":
    main()
