#!/usr/bin/env python3
# Module: 04_model_comparison/19_segments.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 04_model_comparison/19_segments.py

import json
import re
from pathlib import Path
import pandas as pd

ROOT = Path("data/ds007537")
SEG_DIR = Path("derivatives/segments")
SEG_DIR.mkdir(parents=True, exist_ok=True)

def parse_code(row) -> int:
    for col in ["value", "trial_type"]:
        if col in row and pd.notna(row[col]):
            m = re.search(r"(\d+)", str(row[col]))
            if m:
                return int(m.group(1))
    return -1

def extract_subject_segments(sub_dir: Path) -> dict:
    sub = sub_dir.name
    ev_path = sub_dir / "eeg" / f"{sub}_task-phoneuse_events.tsv"
    ev = pd.read_csv(ev_path, sep="\t", encoding="utf-8-sig")

    if "trial_type" in ev.columns:
        stim_mask = ev["trial_type"].astype(str).str.contains("Stimulus|S", case=False, na=True)
        if stim_mask.any():
            ev = ev[stim_mask].copy()

    ev["code"] = ev.apply(parse_code, axis=1)
    dedup_cols = ["sample", "code"] if "sample" in ev.columns else ["onset", "code"]
    ev = ev.drop_duplicates(subset=dedup_cols).sort_values("onset").reset_index(drop=True)

    first_onset = lambda c: float(ev.loc[ev["code"] == c, "onset"].min())
    sm_start, sm_end = first_onset(12), first_onset(13)
    vm_start, vm_end = first_onset(22), first_onset(23)

    sm_dur = sm_end - sm_start
    vm_dur = vm_end - vm_start
    assert abs(sm_dur - 600.9) < 5.0, f"{sub}: Unexpected SM duration {sm_dur:.2f}s"
    assert abs(vm_dur - 300.9) < 5.0, f"{sub}: Unexpected VM duration {vm_dur:.2f}s"

    ticks = ev.loc[ev["code"].isin([11, 12, 13, 21, 22, 23]), ["onset", "code"]].to_dict(orient="records")
    out = {
        "subject": sub,
        "SM": [sm_start, sm_end],
        "VM": [vm_start, vm_end],
        "SM_duration_s": round(sm_dur, 3),
        "VM_duration_s": round(vm_dur, 3),
        "n_ttl_pulses": len(ticks),
        "ticks": ticks,
    }
    with open(SEG_DIR / f"{sub}_segments.json", "w") as f:
        json.dump(out, f, indent=2)
    return out

def main():
    print("=== Stage S2: Parsing & Validating SM (600s) and VM (300s) Segments ===")
    summaries = []
    for sd in sorted(ROOT.glob("sub-*")):
        if sd.is_dir():
            info = extract_subject_segments(sd)
            summaries.append({k: v for k, v in info.items() if k != "ticks"})

    df = pd.DataFrame(summaries)
    df.to_csv(SEG_DIR / "segments_summary.csv", index=False)
    print(f"[PASS] Validated all {len(df)} subjects!")
    print(df[["SM_duration_s", "VM_duration_s", "n_ttl_pulses"]].describe().loc[["min", "mean", "max"]])

if __name__ == "__main__":
    main()
