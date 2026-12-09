#!/usr/bin/env python3
# Module: 05_bootstrapping_and_statistics/03_controls_and_retrains.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 05_bootstrapping_and_statistics/03_controls_and_retrains.py

"""Module 3 v2 (Steps 7-11): Smart app-type detection, normalized keys & resilient execution."""
import argparse
import json
import re
import subprocess
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import bootstrap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))


def norm_sub(v):
    s = str(v).strip().lower()
    m = re.search(r"(\d+)", s)
    return f"sub-{int(m.group(1)):02d}" if m else s


def bca_ci(vals, n_resamples=10000, seed=42):
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) < 3 or np.std(arr) < 1e-12:
        m = float(np.mean(arr)) if len(arr) else np.nan
        return m, m, m
    rng = np.random.default_rng(seed)
    try:
        res = bootstrap((arr,), np.mean, confidence_level=0.95, n_resamples=n_resamples, method="BCa", random_state=rng)
        lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
        if np.isnan(lo) or np.isnan(hi):
            raise ValueError("NaN")
        return float(np.mean(arr)), lo, hi
    except Exception:
        res = bootstrap((arr,), np.mean, confidence_level=0.95, n_resamples=n_resamples, method="percentile", random_state=rng)
        return float(np.mean(arr)), float(res.confidence_interval.low), float(res.confidence_interval.high)


def inner_fold_threshold(y_tr, p_tr):
    best_t, best_ba = 0.5, -1.0
    for t in np.linspace(0.15, 0.85, 71):
        ba = balanced_accuracy_score(y_tr, (p_tr >= t).astype(int))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t


def detect_pred_cols(df: pd.DataFrame):
    cols = list(df.columns)
    mcol = next(c for c in cols if "model" in c.lower())
    scol = next(c for c in cols if "subj" in c.lower() or "part" in c.lower())
    wcol = next((c for c in cols if any(k in c.lower() for k in ("win", "epoch", "idx"))), None)
    ycol = next((c for c in cols if c.lower() in ("y_true", "label", "target", "y")), None)
    tcol = next((c for c in cols if any(k in c.lower() for k in ("time", "sec", "onset", "t_start"))), None)
    return mcol, scol, wcol, ycol, tcol


def find_participants_files(manifest):
    cands = []
    if manifest.get("participants_tsv") and Path(manifest["participants_tsv"]).exists():
        cands.append(Path(manifest["participants_tsv"]))
    for base in [ROOT, Path.home() / "graphitee"]:
        if not base.exists():
            continue
        for pat in ("participants.tsv", "*participants*.csv", "*demograph*.csv", "*app_type*.csv", "*phase5*.csv"):
            for p in sorted(base.rglob(pat)):
                if "venv" not in p.parts and len(p.relative_to(base).parts) <= 4 and p not in cands:
                    cands.append(p)
    return cands


def detect_app_groups(part_candidates):
    for p in part_candidates:
        try:
            sep = "\t" if p.suffix == ".tsv" else ","
            pdf = pd.read_csv(p, sep=sep)
        except Exception:
            continue
        scol = next((c for c in pdf.columns if "part" in c.lower() or "subj" in c.lower()), None)
        if not scol:
            continue
        for col in pdf.columns:
            if col == scol:
                continue
            vals = pdf[col].dropna().astype(str).str.strip()
            uniq = vals.unique()
            if not (2 <= len(uniq) <= 10):
                continue
            joined = " | ".join(u.lower() for u in uniq)
            has_game = any(k in joined for k in ("gam", "honor", "pubg", "genshin", "moba", "play"))
            has_vid = any(k in joined for k in ("short", "tik", "douyin", "reel", "kuaishou", "bili", "vid", "social", "clip"))
            if has_game or has_vid:
                print(f"[STEP 9] Detected app-type col '{col}' in {p.name} -> values: {list(uniq)}")
                g_mask = pdf[col].astype(str).str.lower().str.contains("gam|honor|pubg|genshin|moba|play", na=False)
                v_mask = (~g_mask) & pdf[col].notna()
                return {norm_sub(s) for s in pdf.loc[g_mask, scol]}, {norm_sub(s) for s in pdf.loc[v_mask, scol]}
    return set(), set()


def export_timing_and_app_subsets(locked_p: Path, part_candidates, sub_dir: Path):
    sub_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(locked_p)
    mcol, scol, wcol, ycol, tcol = detect_pred_cols(df)

    ref = df[df[mcol] == "GazeGraph"].copy()
    sdcol = next((c for c in ref.columns if "seed" in c.lower()), None)
    if sdcol:
        ref = ref[ref[sdcol] == ref[sdcol].min()].copy()
    ref = ref.drop_duplicates(subset=[scol, wcol]).reset_index(drop=True)
    ref["_norm_sub"] = ref[scol].map(norm_sub)

    last300_rows, firsth_rows, secondh_rows = [], [], []
    for _, g in ref.groupby(scol):
        g = g.sort_values(tcol if tcol else wcol)
        vid, ph = g[g[ycol] == 0], g[g[ycol] == 1]
        if len(ph) == 0:
            continue
        mid = len(ph) // 2
        ph_last300 = ph[ph[tcol] >= (ph[tcol].max() - 300.0)] if tcol else ph.iloc[mid:]
        last300_rows.append(pd.concat([vid, ph_last300]))
        firsth_rows.append(pd.concat([vid, ph.iloc[:mid]]))
        secondh_rows.append(pd.concat([vid, ph.iloc[mid:]]))

    for name, parts in [("last_300s.csv", last300_rows), ("first_half.csv", firsth_rows), ("second_half.csv", secondh_rows)]:
        out = pd.concat(parts, ignore_index=True)[[scol, wcol]].rename(columns={scol: "subject", wcol: "window"})
        out.to_csv(sub_dir / name, index=False)
        print(f"[STEP 8] Exported {name} ({out['subject'].nunique()} subs, {len(out)} windows)")

    gaming_subs, short_subs = detect_app_groups(part_candidates)
    if gaming_subs and short_subs:
        for fname, sset in [("gaming_only.csv", gaming_subs), ("short_video_only.csv", short_subs)]:
            sub_df = ref[ref["_norm_sub"].isin(sset)][[scol, wcol]].rename(columns={scol: "subject", wcol: "window"})
            sub_df.to_csv(sub_dir / fname, index=False)
            print(f"[STEP 9] Exported {fname} ({sub_df['subject'].nunique()} subs, {len(sub_df)} windows)")
    else:
        print("[WARN] Step 9: Gaming vs short-video column auto-detect nahi hua. Metadata preview:")
        for p in part_candidates[:3]:
            sep = "\t" if p.suffix == ".tsv" else ","
            try:
                tmp = pd.read_csv(p, sep=sep)
                print(f"   File: {p} -> cols={list(tmp.columns)}")
                print(tmp.head(3).to_string(index=False))
            except Exception:
                pass


def run_subset_rescore(rebuild_p: Path, locked_p: Path, subset_csv: Path, out_dir: Path):
    if not subset_csv.exists():
        print(f"[SKIP] Missing subset CSV: {subset_csv}")
        return
    try:
        if pd.read_csv(subset_csv).empty:
            print(f"[SKIP] Empty subset CSV (0 rows): {subset_csv}")
            return
    except Exception:
        print(f"[SKIP] Unreadable subset CSV: {subset_csv}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(rebuild_p), str(locked_p), "--ref", "GazeGraph", "--subset", str(subset_csv), "--out", str(out_dir)]
    print(f"[RESCORE] {subset_csv.name} -> {out_dir}")
    res = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if res.returncode != 0:
        print(f"[WARN] Re-score failed for {subset_csv.name} (continuing safely).")


def run_loso_logreg(X, y, subjects, C=1.0):
    uniq = sorted(pd.unique(subjects))
    sub_bas = []
    for test_s in uniq:
        tr, te = (subjects != test_s), (subjects == test_s)
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        thr = inner_fold_threshold(y[tr], clf.predict_proba(X[tr])[:, 1])
        p_te = clf.predict_proba(X[te])[:, 1]
        sub_bas.append(balanced_accuracy_score(y[te], (p_te >= thr).astype(int)) * 100.0)
    return bca_ci(sub_bas)


def run_bandpower_controls(bp_csv: Path, out_dir: Path):
    if not bp_csv or not bp_csv.exists():
        print("[WARN] Steps 10 & 11: Band-power CSV auto-detect nahi hua.")
        return
    df = pd.read_csv(bp_csv)
    scol = next((c for c in df.columns if "subj" in c.lower() or "part" in c.lower()), None)
    ycol = next((c for c in df.columns if c.lower() in ("y_true", "label", "target", "y")), None)
    if not scol or not ycol:
        print(f"[WARN] Steps 10 & 11: {bp_csv.name} missing subject/label cols.")
        return
    wcol = next((c for c in df.columns if any(k in c.lower() for k in ("win", "epoch", "idx"))), None)
    feat_cols = [c for c in df.columns if c not in {scol, ycol, wcol} and pd.api.types.is_numeric_dtype(df[c])]

    results = {}
    ph_parts = []
    for _, g in df[df[ycol] == 1].groupby(scol):
        g = g.sort_values(wcol) if wcol else g.copy()
        mid = len(g) // 2
        if mid < 2:
            continue
        g = g.copy()
        g["_half_lbl"] = np.concatenate([np.zeros(mid, dtype=int), np.ones(len(g) - mid, dtype=int)])
        ph_parts.append(g)
    if ph_parts:
        ph_df = pd.concat(ph_parts, ignore_index=True)
        m, lo, hi = run_loso_logreg(ph_df[feat_cols].values, ph_df["_half_lbl"].values, ph_df[scol].values)
        results["order_control"] = [m, lo, hi]
        print(f"[STEP 10] Order control (Band power + LR): {m:.2f}% [{lo:.2f}, {hi:.2f}]")

    prefrontal = ("fp1", "fp2", "fpz", "af3", "af4", "af7", "af8")
    temporal = ("ft7", "ft8", "t7", "t8", "tp7", "tp8", "tp9", "tp10", "t3", "t4", "t5", "t6")
    for name, keep in [
        ("no_prefrontal", [c for c in feat_cols if not any(t in c.lower() for t in prefrontal)]),
        ("no_temporal", [c for c in feat_cols if not any(t in c.lower() for t in temporal)]),
        ("no_gamma", [c for c in feat_cols if "gamma" not in c.lower() and "_g_" not in c.lower()]),
    ]:
        if len(keep) == len(feat_cols) or len(keep) == 0:
            print(f"[WARN] Step 11 filter '{name}' column names se match nahi hua.")
            continue
        m, lo, hi = run_loso_logreg(df[keep].values, df[ycol].values, df[scol].values)
        results[name] = [m, lo, hi]
        print(f"[STEP 11] Band power + LR ({name}): {m:.2f}% [{lo:.2f}, {hi:.2f}]")

    (out_dir / "bandpower_steps10_11.json").write_text(json.dumps(results, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matched-csv", type=str, default=str(ROOT / "paper_controls" / "subsets" / "matched.csv"))
    ap.add_argument("--bp-csv", type=str, default=None)
    args = ap.parse_args()

    manifest = json.loads((ROOT / "midl_pipeline" / "manifest.json").read_text())
    locked_p = Path(manifest["predictions_csv"]).parent / "predictions_canonical_S29_LOCKED.csv"
    rebuild_p = Path(manifest["rebuild_script"])
    part_cands = find_participants_files(manifest)

    ctrl_root = ROOT / "paper_controls"
    sub_dir = ctrl_root / "subsets"
    export_timing_and_app_subsets(locked_p, part_cands, sub_dir)

    for key, fname in [
        ("matched", Path(args.matched_csv)),
        ("last_300s", sub_dir / "last_300s.csv"),
        ("first_half", sub_dir / "first_half.csv"),
        ("second_half", sub_dir / "second_half.csv"),
        ("gaming", sub_dir / "gaming_only.csv"),
        ("short_video", sub_dir / "short_video_only.csv"),
    ]:
        run_subset_rescore(rebuild_p, locked_p, fname, ctrl_root / key)

    bp_p = Path(args.bp_csv) if args.bp_csv else (Path(manifest["bandpower_files"][0]) if manifest.get("bandpower_files") else None)
    run_bandpower_controls(bp_p, ctrl_root)
    print("[PASS] Module 3 v2 finished cleanly!")


if __name__ == "__main__":
    main()
