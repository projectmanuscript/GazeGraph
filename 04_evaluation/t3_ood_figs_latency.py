#!/usr/bin/env python3
# Module: 05_bootstrapping_and_statistics/04_t3_ood_figs_latency.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 05_bootstrapping_and_statistics/04_t3_ood_figs_latency.py

"""Module 4 (Steps 13, 14, 17, 19): OOD Table, Clean Vector Fig 1, wPLI FDR Fig 4 & Latency."""
import argparse
import json
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.signal import hilbert, butter, filtfilt
from scipy.stats import bootstrap, wilcoxon
from statsmodels.stats.multitest import multipletests

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
PAPER = ROOT / "paper_final"

C_NAVY, C_BLUE, C_TEAL, C_AMBER, C_SLATE = "#003B6F", "#0072B2", "#009E73", "#E69F00", "#334155"

RENAME_OOD = {
    "cross_app": "Cross-app generalization",
    "app_shift": "Cross-app generalization",
    "out_of_time": "Out-of-time generalization",
    "chdrop_15": "Channel drop (15%)",
    "chdrop_30": "Channel drop (30%)",
    "ch19": "Simulated 19-channel subset",
    "subset_19ch": "Simulated 19-channel subset",
    "et_dropout": "Eye tracking and physiology removed at test time",
    "no_et_physio": "Eye tracking and physiology removed at test time",
}


def bca_ci(vals, n_resamples=10000, seed=42):
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) < 3 or np.std(arr) == 0:
        m = float(np.mean(arr)) if len(arr) else np.nan
        return m, m, m
    res = bootstrap((arr,), np.mean, confidence_level=0.95, n_resamples=n_resamples,
                    method="BCa", random_state=np.random.default_rng(seed))
    return float(np.mean(arr)), float(res.confidence_interval.low), float(res.confidence_interval.high)


def run_step13_generalization():
    ood_dir = ROOT / "runs" / "checkpoints_v6" / "shards" / "ood"
    out_dir = PAPER / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not ood_dir.exists():
        print(f"[SKIP] Step 13: OOD dir not found ({ood_dir})")
        return
    rows, total = [], 0
    for d in sorted(p for p in ood_dir.iterdir() if p.is_dir()):
        fs = sorted(d.glob("*.csv"))
        total += len(fs)
        if not fs:
            continue
        df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        scol = "subject" if "subject" in df.columns else df.columns[0]
        ba_c = next((c for c in df.columns if "bal" in c.lower()), "bal_acc")
        au_c = next((c for c in df.columns if "auroc" in c.lower() or "auc" in c.lower()), "auroc")
        ps = df.groupby(scol)[[ba_c, au_c]].mean()
        ba_v = ps[ba_c].values * (100.0 if ps[ba_c].max() <= 1.05 else 1.0)
        bm, blo, bhi = bca_ci(ba_v)
        am, alo, ahi = bca_ci(ps[au_c].values)
        clean = next((v for k, v in RENAME_OOD.items() if k in d.name.lower()), d.name)
        rows.append({
            "raw_folder": d.name, "Regime": clean, "n_subjects": len(ps), "shards": len(fs),
            "BalAcc_mean": bm, "BalAcc_lo": blo, "BalAcc_hi": bhi,
            "AUROC_mean": am, "AUROC_lo": alo, "AUROC_hi": ahi,
            "BalAcc_str": f"{bm:.2f} [{blo:.2f}, {bhi:.2f}]",
            "AUROC_str": f"{am:.3f} [{alo:.3f}, {ahi:.3f}]",
        })
    odf = pd.DataFrame(rows)
    odf.to_csv(out_dir / "table_generalization_ood.csv", index=False)
    tex = [
        r"\begin{table}[htbp]",
        r"\floatconts{tab:generalization}",
        r"  {\caption{Out-of-distribution generalization of GazeGraph ($S=29$ subjects, mean of 3 seeds, inner-fold thresholds). Means with 95\% BCa bootstrap CIs over subjects.}}",
        r"  {\footnotesize",
        r"  \begin{tabular}{lcc}",
        r"  \toprule",
        r"  Generalization regime & Balanced accuracy (\%) [95\% CI] & AUROC [95\% CI] \\",
        r"  \midrule",
    ]
    for _, r in odf.iterrows():
        tex.append(f"  {r['Regime']} & {r['BalAcc_str']} & {r['AUROC_str']} \\\\")
    tex += [r"  \bottomrule", r"  \end{tabular}}", r"\end{table}"]
    (out_dir / "table_generalization_ood.tex").write_text("\n".join(tex) + "\n")
    print(f"[STEP 13] Aggregated {total}/348 OOD shards -> {out_dir / 'table_generalization_ood.tex'}")


def run_step14_fig1():
    out_dir = PAPER / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 2.85), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    ax.set_xlim(0, 6.0); ax.set_ylim(0, 2.85); ax.axis("off")

    def box(x, y, w, h, title, lines, ec, fc, hc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.07", lw=1.0, edgecolor=ec, facecolor=fc, zorder=2))
        hh = min(0.32, h * 0.26)
        ax.add_patch(FancyBboxPatch((x, y + h - hh), w, hh, boxstyle="round,pad=0.02,rounding_size=0.06", lw=0, facecolor=hc, zorder=3))
        ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center", fontsize=7.6, fontweight="bold", color="white", family="DejaVu Sans", zorder=4)
        top, step = y + h - hh - 0.06, (h - hh - 0.10) / max(1, len(lines))
        for i, ln in enumerate(lines):
            ax.text(x + 0.07, top - (i + 0.5) * step, ln, ha="left", va="center", fontsize=7.0, color="#0F172A", family="DejaVu Sans", zorder=4)

    def arrow(x1, y1, x2, y2, col=C_SLATE):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9.5, lw=1.2, color=col, zorder=5))

    y0, h0 = 1.18, 1.56
    box(0.06, y0, 1.16, h0, "1. Input Data", ["64-ch EEG +", "ET & physio", "Phone (600 s)", "vs Video (300 s)", "S = 29 subjects"], C_BLUE, "#EEF6FB", C_BLUE)
    box(1.38, y0, 0.90, h0, "2. Windows", ["10-s length", "5-s stride", "Causal split", "Bad ch. excl."], C_BLUE, "#EEF6FB", C_BLUE)
    box(2.44, y0, 1.24, h0, "3. Connectivity", ["64 x 64 graphs", "per band (delta-gamma)", "wPLI + AEC", "edge features", "Fine graph"], C_TEAL, "#ECFDF5", C_TEAL)
    box(3.84, y0, 2.10, h0, "4. GazeGraph (Kept Modules)", ["Fine-grained 64-node graph", "-> Multiband Graph Conv", "-> Attention Pooling", "-> Linear Head -> P(phone)"], C_NAVY, "#EEF2FF", C_NAVY)

    ym = y0 + h0 / 2
    arrow(1.24, ym, 1.36, ym, C_BLUE); arrow(2.30, ym, 2.42, ym, C_BLUE); arrow(3.70, ym, 3.82, ym, C_TEAL)

    ax.add_patch(FancyBboxPatch((0.06, 0.08), 5.88, 0.84, boxstyle="round,pad=0.02,rounding_size=0.07", lw=1.1, ls="--", edgecolor=C_AMBER, facecolor="#FFFBEB", zorder=2))
    ax.text(0.16, 0.77, "5. Evaluation & Leakage-Control Protocol", ha="left", va="center", fontsize=7.6, fontweight="bold", color="#92400E", family="DejaVu Sans", zorder=4)
    for txt, tx, ty in [
        ("- LOSO CV: 29 folds x 5 seeds", 0.16, 0.50), ("- Threshold: inner-fold only", 0.16, 0.24),
        ("- Baselines: 13 models (7 families)", 2.18, 0.50), ("- Stats: BCa 95% CI + Holm-Wilcoxon", 2.18, 0.24),
        ("- Leakage check: 15 shuffled runs", 4.24, 0.50), ("- Controls: matched, timing, artefact", 4.24, 0.24),
    ]:
        ax.text(tx, ty, txt, ha="left", va="center", fontsize=7.0, color="#1E293B", family="DejaVu Sans", zorder=4)
    arrow(4.89, y0 - 0.02, 4.89, 0.94, C_NAVY)

    fig.savefig(str(out_dir / "fig1_method_overview.pdf"), bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(str(out_dir / "fig1_method_overview.png"), dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    print(f"[STEP 14] Vector Figure 1 -> {out_dir / 'fig1_method_overview.pdf'}")


def run_step17_connectivity(wpli_npz: Path, band_name="alpha"):
    if not wpli_npz or not wpli_npz.exists():
        print("[SKIP] Step 17: Pass --wpli-npz once path is confirmed.")
        return
    data = np.load(wpli_npz, allow_pickle=True)
    ph, vd = data["phone"].astype(float), data["video"].astype(float)
    C = ph.shape[1]
    ch_names = list(data["ch_names"]) if "ch_names" in data else [f"Ch{i+1}" for i in range(C)]

    if C == 64 and np.all(np.nan_to_num(ph[:, -1, :]) == 0) and np.all(np.nan_to_num(vd[:, -1, :]) == 0):
        ph, vd, ch_names, C = ph[:, :63, :63], vd[:, :63, :63], ch_names[:63], 63

    for arr in (ph, vd):
        for s in range(arr.shape[0]):
            bad = np.isnan(np.nanmean(np.abs(arr[s]), axis=1)) | (np.nanmean(np.abs(arr[s]), axis=1) == 0)
            arr[s, bad, :] = np.nan; arr[s, :, bad] = np.nan

    diff = ph - vd
    mean_diff = np.nanmean(diff, axis=0)
    iu, ju = np.triu_indices(C, k=1)
    pvals = np.ones(len(iu))
    for k, (i, j) in enumerate(zip(iu, ju)):
        d_ij = diff[:, i, j]
        d_ij = d_ij[~np.isnan(d_ij)]
        if len(d_ij) >= 6 and np.any(d_ij != 0):
            _, pvals[k] = wilcoxon(d_ij)
    rej, _, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")

    sig_mat = np.zeros((C, C))
    for k, (i, j) in enumerate(zip(iu, ju)):
        if rej[k]:
            sig_mat[i, j] = sig_mat[j, i] = mean_diff[i, j]

    vmax = float(np.nanmax(np.abs(sig_mat))) if np.any(rej) else 0.05
    fig, ax = plt.subplots(figsize=(6.0, 5.4), dpi=300)
    im = ax.imshow(sig_mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label(f"Smartphone - video wPLI ({band_name}, FDR q < 0.05)", fontsize=7.5)
    ticks = np.arange(0, C, max(1, C // 21))
    ax.set_xticks(ticks); ax.set_xticklabels([ch_names[t] for t in ticks], rotation=90, fontsize=6.8)
    ax.set_yticks(ticks); ax.set_yticklabels([ch_names[t] for t in ticks], fontsize=6.8)
    ax.set_title(f"{band_name.title()}-band wPLI difference (FDR edges: {int(rej.sum())}/{len(iu)})", fontsize=8.5)

    out_dir = PAPER / "figures"; out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_dir / f"fig4_connectivity_{band_name}_fdr.pdf"), bbox_inches="tight", pad_inches=0.05)
    fig.savefig(str(out_dir / f"fig4_connectivity_{band_name}_fdr.png"), dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[STEP 17] Fig 4 ({band_name}) -> {int(rej.sum())}/{len(iu)} FDR edges saved.")


def run_step19_latency(fs=250, n_ch=64, win_s=10, n_bands=5, repeats=20):
    rng = np.random.default_rng(0)
    eeg = rng.standard_normal((n_ch, fs * win_s)).astype(np.float64)
    bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)][:n_bands]
    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for lo, hi in bands:
            b, a = butter(4, [lo / (fs / 2), hi / (fs / 2)], btype="band")
            z = hilbert(filtfilt(b, a, eeg, axis=1), axis=1)
            _ = np.corrcoef(np.abs(z))
            cs = (z[:, None, :] * np.conj(z[None, :, :])).imag
            _ = np.abs(cs.mean(axis=-1)) / (np.abs(cs).mean(axis=-1) + 1e-12)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    med, iqr = float(np.median(times_ms)), float(np.percentile(times_ms, 75) - np.percentile(times_ms, 25))
    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    (PAPER / "tables" / "latency_end_to_end.json").write_text(json.dumps({"window_s": win_s, "n_ch": n_ch, "n_bands": n_bands, "feature_extraction_median_ms": med, "iqr_ms": iqr}, indent=2))
    print(f"[STEP 19] 10-s 64-ch 5-band wPLI+AEC extraction latency: {med:.1f} ms (IQR {iqr:.1f} ms)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wpli-npz", type=str, default=None)
    ap.add_argument("--band", type=str, default="alpha")
    args = ap.parse_args()
    run_step13_generalization()
    run_step14_fig1()
    if args.wpli_npz:
        run_step17_connectivity(Path(args.wpli_npz), band_name=args.band)
    run_step19_latency()


if __name__ == "__main__":
    main()
