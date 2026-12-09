#!/usr/bin/env python3
# Module: 07_complete_audit/07_audit_and_phenotype.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 07_complete_audit/07_audit_and_phenotype.py

import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("data/ds007537")
OUT_DIR = Path("derivatives/audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def score_scale(tsv_path: Path, scale_name: str, expected_items: int) -> pd.DataFrame:
    df = pd.read_csv(tsv_path, sep="\t", encoding="utf-8-sig")
    id_col = "participant_id" if "participant_id" in df.columns else df.columns[0]
    item_cols = [c for c in df.columns if c != id_col and "total" not in c.lower() and "sum" not in c.lower()]

    # Convert string Likert responses (if any, e.g. "1 - Strongly disagree") to numeric
    num_df = pd.DataFrame()
    for c in item_cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            num_df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            extracted = df[c].astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0]
            num_df[c] = pd.to_numeric(extracted, errors="coerce")

    n_items = len(item_cols)
    missing_frac = num_df.isna().sum(axis=1) / max(1, n_items)
    row_mean = num_df.mean(axis=1)

    # Table 15 rule: Prorate if <10% missing, else exclude (NaN)
    total_score = np.where(
        missing_frac == 0,
        num_df.sum(axis=1),
        np.where(missing_frac < 0.10, row_mean * n_items, np.nan)
    )

    vmin, vmax = float(np.nanmin(num_df.values)), float(np.nanmax(num_df.values))
    print(f"[{scale_name}] Items found: {n_items} (expected {expected_items}) | "
          f"Item Likert range: [{vmin:.0f}, {vmax:.0f}] | "
          f"Total mean+/-SD: {np.nanmean(total_score):.2f} +/- {np.nanstd(total_score):.2f} "
          f"(range: {np.nanmin(total_score):.1f}-{np.nanmax(total_score):.1f})")

    return pd.DataFrame({
        "participant_id": df[id_col].astype(str).str.strip(),
        f"{scale_name}_total": total_score,
        f"{scale_name}_missing_frac": missing_frac,
    })

def main():
    print("=== Stage S1: Auditing ds007537 & Scoring Phenotype Scales ===")
    part_file = ROOT / "participants.tsv"
    part_df = pd.read_csv(part_file, sep="\t", encoding="utf-8-sig")
    print(f"Loaded participants.tsv: {len(part_df)} subjects.")

    # Score SAS and MPPUS
    sas_df = score_scale(ROOT / "phenotype" / "sas.tsv", "SAS", 33)
    mppus_df = score_scale(ROOT / "phenotype" / "mppus.tsv", "MPPUS", 27)

    psu_df = part_df.merge(sas_df, on="participant_id", how="left").merge(mppus_df, on="participant_id", how="left")
    psu_df.to_csv(OUT_DIR / "psu_scores.csv", index=False)
    print(f"Saved merged phenotype scores -> {OUT_DIR / 'psu_scores.csv'}")

    # Per-subject BIDS file inventory
    rows = []
    sub_dirs = sorted([d for d in ROOT.glob("sub-*") if d.is_dir()])
    for sd in sub_dirs:
        sub = sd.name
        eeg_vhdr = list((sd / "eeg").glob("*_eeg.vhdr"))
        eeg_bin = list((sd / "eeg").glob("*_eeg.eeg"))
        ev_file = list((sd / "eeg").glob("*_events.tsv"))
        beh_files = list((sd / "beh").glob("*")) if (sd / "beh").exists() else []
        et_deriv = list((ROOT / "derivatives" / "et_annotation" / sub).rglob("*")) if (ROOT / "derivatives" / "et_annotation" / sub).exists() else []

        rows.append({
            "subject": sub,
            "has_vhdr": len(eeg_vhdr) > 0,
            "has_eeg_bin": len(eeg_bin) > 0 and eeg_bin[0].stat().st_size > 10_000_000,
            "eeg_size_MB": round(eeg_bin[0].stat().st_size / (1024**2), 1) if eeg_bin else 0.0,
            "has_events": len(ev_file) > 0,
            "n_beh_files": len(beh_files),
            "n_et_deriv_files": len([f for f in et_deriv if f.is_file()]),
        })

    inv_df = pd.DataFrame(rows)
    inv_df.to_csv(OUT_DIR / "inventory.csv", index=False)
    print(f"Saved BIDS inventory ({len(inv_df)} subjects) -> {OUT_DIR / 'inventory.csv'}")
    print(inv_df.describe().loc[["count", "mean", "min", "max"]])

if __name__ == "__main__":
    main()
