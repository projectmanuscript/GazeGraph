#!/usr/bin/env python3
# Module: 04_model_comparison/20_sync_clock.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 04_model_comparison/20_sync_clock.py

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("data/ds007537")
SEG_DIR = Path("derivatives/segments")
SYNC_DIR = Path("derivatives/sync")
SYNC_DIR.mkdir(parents=True, exist_ok=True)

def read_bids_tsv_with_json(tsv_path: Path) -> tuple[pd.DataFrame, dict]:
    """Reads BIDS .tsv or .tsv.gz, applying column names from the .json sidecar if headerless."""
    name = tsv_path.name
    base = name[:-7] if name.endswith(".tsv.gz") else name[:-4]
    json_path = tsv_path.parent / f"{base}.json"
    meta = json.loads(json_path.read_text(encoding="utf-8-sig")) if json_path.exists() else {}

    # Check if the file has a header or starts directly with numbers
    first_df = pd.read_csv(tsv_path, sep="\t", nrows=2, header=None)
    first_row_str = [str(x) for x in first_df.iloc[0].values]
    has_header = any(any(c.isalpha() for c in val) and val.lower() not in ["nan", "inf", "-inf", "true", "false"] for val in first_row_str)

    if has_header:
        df = pd.read_csv(tsv_path, sep="\t", low_memory=False)
    else:
        cols = meta.get("Columns", [f"col_{i}" for i in range(first_df.shape[1])])
        df = pd.read_csv(tsv_path, sep="\t", header=None, names=cols, low_memory=False)
    return df, meta

def fit_clock(et_rise_s: np.ndarray, eeg_marker_s: np.ndarray, tol: float = 0.8):
    """Listing 3: Anchor on 5-pulse TTL burst (1-s spacing), then match 20-s ticks."""
    et = np.unique(np.sort(np.asarray(et_rise_s, dtype=float)))
    eeg_m = np.unique(np.sort(np.asarray(eeg_marker_s, dtype=float)))

    # Find first 5-pulse burst with ~1.0s intervals
    burst_idx = 0
    for i in range(len(et) - 4):
        diffs = np.diff(et[i:i+5])
        if np.allclose(diffs, 1.0, atol=0.12):
            burst_idx = i
            break

    # Find first 5-pulse burst in EEG markers (S11)
    eeg_burst_idx = 0
    for i in range(len(eeg_m) - 4):
        if np.allclose(np.diff(eeg_m[i:i+5]), 1.0, atol=0.12):
            eeg_burst_idx = i
            break

    off = eeg_m[eeg_burst_idx] - et[burst_idx]
    pairs = []
    for m in eeg_m:
        idx = int(np.argmin(np.abs((et + off) - m)))
        e = et[idx]
        if abs((e + off) - m) < tol:
            pairs.append((e, m))

    if len(pairs) < 5:
        raise ValueError(f"Only {len(pairs)} matched TTL pulses found")

    e_arr, m_arr = map(np.array, zip(*pairs))
    a, b = np.polyfit(e_arr, m_arr, 1)
    resid_ms = 1e3 * (a * e_arr + b - m_arr)
    return float(a), float(b), resid_ms, len(pairs)

def extract_ttl_pulses_for_subject(sub: str) -> np.ndarray:
    """Extracts rising TTL pulse timestamps (in seconds) from BIDS beh/ and derivatives/."""
    search_files = []
    beh_dir = ROOT / sub / "beh"
    if beh_dir.exists():
        search_files.extend(sorted(beh_dir.glob("*physioevents.tsv*")))
        search_files.extend(sorted(beh_dir.glob("*events.tsv*")))
    for d_sub in (ROOT / "derivatives").rglob(f"*{sub}*"):
        if d_sub.is_file() and (".tsv" in d_sub.name or ".csv" in d_sub.name):
            search_files.append(d_sub)
        elif d_sub.is_dir():
            search_files.extend(sorted(d_sub.rglob("*.tsv*")))
            search_files.extend(sorted(d_sub.rglob("*.csv*")))

    for fp in search_files:
        try:
            df, meta = read_bids_tsv_with_json(fp)
            start_time = float(meta.get("StartTime", 0.0))
            cols_lower = {str(c).lower(): c for c in df.columns}

            # Identify timestamp column
            t_col = None
            for k in ["onset", "timestamp", "recording_timestamp", "time", "t_et", "time_s", "col_0"]:
                if k in cols_lower:
                    t_col = cols_lower[k]
                    break
            if t_col is None:
                t_col = df.columns[0]

            # Filter for rising edge if direction/value/type column exists
            sub_df = df
            for c in df.columns:
                if c == t_col:
                    continue
                vals_str = df[c].astype(str)
                rise_mask = vals_str.str.contains("high|rise|rising|up|in|ttl|sync|pulse|^1$|1\\.0", case=False, na=False, regex=True)
                if 15 <= rise_mask.sum() <= 300:
                    sub_df = df[rise_mask]
                    break

            t_vals = pd.to_numeric(sub_df[t_col], errors="coerce").dropna().values.astype(float)
            if len(t_vals) >= 15:
                diffs = np.diff(np.unique(t_vals))
                med_diff = np.median(diffs[diffs > 0]) if len(diffs[diffs > 0]) > 0 else 1.0
                if med_diff > 50000:
                    t_vals = t_vals / 1e6  # microseconds -> seconds
                elif med_diff > 50:
                    t_vals = t_vals / 1e3  # milliseconds -> seconds
                return t_vals + start_time
        except Exception:
            continue
    return np.array([])

def main():
    print("--- 1. Inspecting JSON Sidecars & Derivatives Structure for sub-01 ---")
    for jf in sorted((ROOT / "sub-01" / "beh").glob("*.json")):
        print(f"[{jf.name}] ->", json.loads(jf.read_text()))
    for tf in sorted((ROOT / "sub-01" / "beh").glob("*.tsv.gz")):
        df_sample, _ = read_bids_tsv_with_json(tf)
        print(f"[{tf.name}] Shape: {df_sample.shape} | Columns: {list(df_sample.columns)}")
        print(df_sample.head(3).to_string(index=False))
    if (ROOT / "derivatives").exists():
        print("Derivatives contents:", [p.relative_to(ROOT / "derivatives") for p in list((ROOT / "derivatives").rglob("*"))[:15]])

    print("\n=== Stage S3: Fitting ET-to-EEG Linear Clock Sync across 30 Subjects ===")
    rows = []
    for seg_file in sorted(SEG_DIR.glob("sub-*_segments.json")):
        seg = json.loads(seg_file.read_text())
        sub = seg["subject"]
        eeg_markers = np.array([t["onset"] for t in seg["ticks"]], dtype=float)
        et_rises = extract_ttl_pulses_for_subject(sub)

        if len(et_rises) >= 10:
            try:
                a, b, resid_ms, n_matched = fit_clock(et_rises, eeg_markers)
                max_res = float(np.abs(resid_ms).max())
                status = "PASS (<10ms)" if max_res < 10.0 else f"WARN ({max_res:.1f}ms)"
            except Exception as e:
                a, b, max_res, n_matched, status = 1.0, 0.0, np.nan, len(et_rises), f"ERR: {e}"
        else:
            a, b, max_res, n_matched, status = 1.0, 0.0, np.nan, len(et_rises), "NO_TTL"

        out = {
            "subject": sub, "slope_a": a, "offset_b": b,
            "max_residual_ms": max_res, "n_matched_pulses": n_matched, "status": status
        }
        with open(SYNC_DIR / f"{sub}_sync.json", "w") as f:
            json.dump(out, f, indent=2)
        rows.append(out)

    sync_df = pd.DataFrame(rows)
    sync_df.to_csv(SYNC_DIR / "sync_summary.csv", index=False)
    print(sync_df.to_string(index=False))

if __name__ == "__main__":
    main()
