#!/usr/bin/env python3
# Module: 09_plots_and_figures/04_build_all22_vector_figures_pdf.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 09_plots_and_figures/04_build_all22_vector_figures_pdf.py

"""
26_build_all22_vector_figures_pdf.py
Compiles ALL 22 canonical GazeGraph figures (Main Figs 1-7 + Appendix Figs A1-A15)
into two 100% TRUE-VECTOR, infinite-zoom publication PDFs (zero rasterization):
  1. `GazeGraph_All22_Vector_Figures_Book.pdf` (Cover + 22 uniform Letter pages + captions + bookmarks)
  2. `GazeGraph_All22_Vector_Native.pdf` (22 native-aspect-ratio vector pages + bookmarks)
"""
import io
import shutil
import textwrap
from datetime import datetime
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pypdf import PdfReader, PdfWriter, Transformation

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
})

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
V9R = ROOT / "runs" / "v9_canonical_7776"
BAK_DIR = ROOT / "_BACKUP_TO_DOWNLOAD"
CB_DIR = ROOT / "GazeGraph_COMPLETE_CODEBOOK"

OUT_BOOK = ROOT / "GazeGraph_All22_Vector_Figures_Book.pdf"
OUT_NATIVE = ROOT / "GazeGraph_All22_Vector_Native.pdf"

FIGURES_22 = [
    ("Figure 1", "fig1_study_design_and_concept", "Study design, GazeGraph architecture, validation protocol, and ranking-vs-deciding schematic",
     "Session timeline (600 s smartphone vs. 300 s desktop video), evaluated GazeGraph (M = 3 causal pooling, 123,025 params), validation protocol (S = 29 LOSO x 5 seeds), and schematic subject-offset threshold shift."),
    ("Figure 2", "fig2_mechanism_subject_shift", "Mechanism of cross-subject threshold shift (S = 29, 5 seeds)",
     "(a) Per-subject logit offset distributions; (b) three-way per-class logit variance split (between-subject, subject x seed, window); (c) 5-seed pooled raw (0.868) vs. centred (0.945) AUROC; (d) run-to-run shift is mostly threshold."),
    ("Figure 3", "fig3_calibration_recovery", "Calibration recovery across decision rules R1-R6",
     "(a) Cross-model balanced accuracy across R1-R6 (S = 29 LOSO); (b) progressive recovery from global inner-fold transfer (R2) to label-free median/IQR alignment (R4), 1-min few-shot (R5), and oracle upper bound (R6)."),
    ("Figure 4", "fig4_when_label_free_calibration_fails", "When label-free calibration (R4) fails: prevalence skew & online streaming",
     "(a) Smartphone test prevalence sweep (10-90%): R4 collapses under 10-25% skew while supervised few-shot R5 stays prevalence-invariant; (b) causal online streaming trajectory across the 600 s phone-to-video switch."),
    ("Figure 5", "fig5_what_carries_the_signal", "What carries the signal: knockouts & deterministic 3-seed IEEE-FP32 ablations",
     "Split test-time knockouts (145 checkpoints) and deterministic 3-seed IEEE-FP32 ablations: spectral nodes 0-5 (-25.70 pp R4), fine spatial structure (+5.03 pp, p_Holm = 0.007), and lobe attention (+4.16 pp) carry the signal; cross-band mixing is equivalent on AUROC (+0.001) and inconclusive on R4 (-0.42 pp), while regularisers lower R4."),
    ("Figure 6", "fig6_brain_artefacts_and_time", "Brain vs. behaviour, ICA (ICLabel) artefacts, and context-zeroed order controls",
     "(a) Nested incremental models A-G (S = 29); (b) ICA (ICLabel) and gamma removal (>30 Hz); (c) context-zeroed within-block 1st-vs-2nd-half order controls; (d) switch-distance accuracy trend under R4."),
    ("Figure 7", "fig7_robustness_and_transfer", "Pooling-matched (M = 3) channel loss robustness, OOT, and cross-app transfer",
     "(a) Strictly pooling-matched (M = 3) identical-mask channel loss (10 locked masks/subject, R4) across Full GG, GazeGraph, spectral only, Retrained Spectral-LR (green), Mean-Fill Spectral-LR (magenta), and Mean-Fill Band Power; (b) 5-seed OOT & matched app transfer."),
    ("Figure A1", "figA1_qc_dashboard", "Cohort quality-control dashboard (S = 29)",
     "Per-subject EEG channel retention, valid epoch counts, and Tobii eye-tracking valid window coverage (identifying sub-10 and sub-13 < 5% gaze validity)."),
    ("Figure A2", "figA2_null_checks", "Pipeline leakage sanity checks: shuffled labels & block permutations",
     "(a) 15 shuffled-label runs and (b) N = 10 GazeGraph block-permutation runs confirming ~50% chance behaviour vs. canonical R2 (77.76%) and R4 (89.69%)."),
    ("Figure A3", "figA3_per_subject_heatmap", "Per-subject balanced accuracy heatmap (R2 vs. R4, S = 29)",
     "Diverging colour scale centred at 50% chance illustrating per-subject recovery from R2 to R4 across all 29 LOSO participants and primary models."),
    ("Figure A4", "figA4_gg_vs_bp_scatter", "Per-subject head-to-head scatter: GazeGraph vs. Band Power + LR",
     "Paired subject-level comparison (S = 29): R2 inner-fold transfer shows no significant difference (+0.52 pp, NS), whereas R4 alignment yields a significant GazeGraph gain (+5.51 pp, p_Holm = 0.021)."),
    ("Figure A5", "figA5_roc_raw_vs_centred", "Pooled ROC curves: raw vs. subject-centred logits (5-seed mean)",
     "Locked 5-seed pooled ROC curves confirming raw pooled AUROC (0.868) recovers to 0.945 after subject-level median/IQR centring."),
    ("Figure A6", "figA6_reliability_diagrams", "Calibration reliability diagrams across R2, R3 Platt, and R4 TTA",
     "Reliability curves for canonical GazeGraph comparing R2 (Brier = 0.148), R3 Platt scaling (ECE = 0.021), and R4 TTA (pooled window-level Brier = 0.074, ECE = 0.030; 0.075 subject-averaged in Table 1d)."),
    ("Figure A7", "figA7_confusion_matrices_r2_r4", "Confusion matrices across 4 models under R2 and R4",
     "Normalized smartphone vs. passive video confusion matrices illustrating how R4 removes systematic class-threshold bias seen under R2."),
    ("Figure A8", "figA8_additive_buildup_v9", "Additive architectural build-up curve (BalAcc & AUROC)",
     "Exact build-up sequence (3-seed IEEE-FP32): 0. Spectral-Only Base (90.16% R4) -> 1. +wPLI -> 2. +AEC & degree -> 3. +Edge stream -> 4. +Cross-band mixer & JK -> 5. +Context (90.89% R4) -> 6. +Regularisers (89.71% R4), vs. Connectivity-Only (74.81% R4)."),
    ("Figure A9", "figA9_group_ablations", "Feature & module group-removal ablations with TOST SESOI bands",
     "Paired Delta-R4 and Delta-AUROC with 95% BCa CIs against pre-specified TOST equivalence margins (+/-1.0 pp R4, +/-0.010 AUROC)."),
    ("Figure A10", "figA10_boundary_exclusion", "Block-boundary exclusion sensitivity (0 / 30 / 60 / 120 s trim)",
     "R2 and R4 balanced accuracy for GazeGraph and Band Power + LR as 0-120 s are trimmed from each block boundary."),
    ("Figure A11", "figA11_app_transfer_all4", "Matched cross-application transfer across all 4 models",
     "Gaming (n = 13) <-> Short-Video (n = 14) cross-app R4 transfer vs. 5x Mixed-13 controls and 28-subject LOSO across GazeGraph, Spectral-LR, Band Power, and EEGNet."),
    ("Figure A12", "figA12_chbmit_and_prevalence", "External clinical replication: CHB-MIT pediatric seizure EEG (n = 14)",
     "(a) R2/R4/R5/R6 for Band Power, EEGNet, and wPLI + LR; (b) natural patient seizure prevalence vs. R4-R2 gain; (c) controlled 5/10/20/40% class-mix sweep (EEGNet R4 sig. only at 20%, p = 0.007; Band Power NS at all mixes, p >= 0.064)."),
    ("Figure A13", "figA13_connectivity_exploratory", "Exploratory sensor-space connectivity & alpha power coupling",
     "(a) Global BH-FDR significant edges across 19,530 sensor pairs; (b) coupling between alpha band-power suppression and alpha wPLI reduction."),
    ("Figure A14", "figA14_mst_overlap_equalN", "Exploratory equal-N, matched-channel MST overlap",
     "Minimum spanning tree overlap comparing cross-condition (Phone H2 vs. Video) against within-condition (Phone H1 vs. H2) across all five bands."),
    ("Figure A15", "figA15_seed_stability", "Five-seed training stability across primary models (R2 & R4)",
     "Per-seed balanced accuracy across 5 random seeds (S = 29): R2 shows low spread for linear models and moderate spread for GazeGraph, but wide variation for EEGNet (68.7-77.5%); R4 alignment narrows cross-seed variation."),
]

PAGE_W_IN, PAGE_H_IN = 8.5, 11.0


def find_latest_pdf(stem: str) -> Path:
    hits = sorted(V9R.rglob(f"{stem}.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not hits and (CB_DIR / "08_figures_vector_pdf" / f"{stem}.pdf").exists():
        hits = [CB_DIR / "08_figures_vector_pdf" / f"{stem}.pdf"]
    assert hits and hits[0].stat().st_size > 2_000, f"Missing or corrupt vector PDF for {stem}!"
    pdf_p = hits[0]

    png_hits = sorted(V9R.rglob(f"{stem}.png"), key=lambda p: p.stat().st_mtime, reverse=True)
    if png_hits and (png_hits[0].stat().st_mtime - pdf_p.stat().st_mtime) > 60:
        print(f"  [WARN] {stem}.png is newer than {stem}.pdf -- verify 04_stage4 saved both.")
    return pdf_p


def make_cover_page_pdf(items: list[tuple[str, str, Path]]) -> PdfReader:
    fig = plt.figure(figsize=(PAGE_W_IN, PAGE_H_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    ax.axhspan(96.8, 100.0, color="#0B2E59")
    ax.axhspan(96.2, 96.8, color="#1B7F79")

    ax.text(6.0, 91.8, "GazeGraph -- Complete Publication Vector Figure Atlas",
            fontsize=17.5, fontweight="bold", color="#0B2E59", va="top")
    ax.text(6.0, 88.2,
            "All 22 Canonical Figures (7 Main + 15 Appendix) | 100% True Lossless Vector Graphics (Infinite Zoom)",
            fontsize=9.5, color="#3A4A5A", va="top")
    ax.text(6.0, 85.8,
            f"Compiled: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  Dataset: OpenNeuro ds007537 (S = 29 LOSO, 5 seeds) & CHB-MIT (n = 14)",
            fontsize=8.2, color="#5A6A7A", va="top")

    ax.plot([6.0, 94.0], [83.6, 83.6], color="#B8C4D0", lw=0.9)
    ax.text(6.0, 81.4, "Table of Figures (Clickable Bookmarks Included in PDF Sidebar)",
            fontsize=10.5, fontweight="bold", color="#0B2E59", va="top")

    y = 78.2
    step = 3.12
    for idx, (fnum, title, _p) in enumerate(items, start=2):
        if idx == 9:
            ax.plot([6.0, 94.0], [y + 1.0, y + 1.0], color="#D8E0E8", lw=0.7, ls="--")
            y -= 0.7
        short_t = title if len(title) <= 78 else title[:75] + "..."
        ax.text(6.5, y, f"{fnum}", fontsize=8.3, fontweight="bold", color="#0B2E59", va="center")
        ax.text(16.0, y, short_t, fontsize=8.2, color="#1F2933", va="center")
        ax.text(93.5, y, f"p. {idx}", fontsize=8.2, color="#4B5563", ha="right", va="center")
        y -= step

    ax.plot([6.0, 94.0], [5.8, 5.8], color="#B8C4D0", lw=0.7)
    ax.text(50.0, 3.8,
            "All figures merged directly from native Matplotlib vector PDFs (TrueType Type-42 fonts; zero raster downsampling).",
            fontsize=7.6, color="#52606D", ha="center", va="center")

    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    buf.seek(0)
    return PdfReader(buf)


def make_figure_frame_pdf(fnum: str, title: str, caption: str, page_num: int, total_pages: int) -> PdfReader:
    fig = plt.figure(figsize=(PAGE_W_IN, PAGE_H_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PAGE_W_IN); ax.set_ylim(0, PAGE_H_IN); ax.axis("off")

    ax.plot([0.55, PAGE_W_IN - 0.55], [PAGE_H_IN - 0.45, PAGE_H_IN - 0.45], color="#0B2E59", lw=1.4)
    wrapped_title = "\n".join(textwrap.wrap(f"{fnum}. {title}", width=86))
    ax.text(0.55, PAGE_H_IN - 0.58, wrapped_title,
            fontsize=11.0, fontweight="bold", color="#0B2E59", va="top", ha="left", linespacing=1.25)

    wrapped_cap = "\n".join(textwrap.wrap(f"Caption: {caption}", width=108))
    ax.plot([0.55, PAGE_W_IN - 0.55], [1.48, 1.48], color="#D0D8E0", lw=0.7)
    ax.text(0.55, 1.38, wrapped_cap,
            fontsize=8.2, color="#2D3748", va="top", ha="left", linespacing=1.32)

    ax.text(0.55, 0.35, "GazeGraph -- High-Quality Vector Figure Atlas",
            fontsize=7.5, color="#6B7280", va="bottom", ha="left")
    ax.text(PAGE_W_IN - 0.55, 0.35, f"Page {page_num} of {total_pages}",
            fontsize=7.5, color="#6B7280", va="bottom", ha="right")

    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    buf.seek(0)
    return PdfReader(buf)


def build_vector_pdfs():
    print("-" * 72)
    print(" BUILDING 100% TRUE-VECTOR PDF ATLAS FOR ALL 22 CANONICAL FIGURES")
    print("-" * 72)

    resolved = []
    for fnum, stem, title, caption in FIGURES_22:
        pdf_p = find_latest_pdf(stem)
        resolved.append((fnum, stem, title, caption, pdf_p))
        print(f"  [FOUND] {fnum:9s} | {pdf_p.name:46s} | {pdf_p.stat().st_size / 1024.0:6.1f} KB")

    total_pages = 1 + len(resolved)
    book_writer = PdfWriter()
    cover_reader = make_cover_page_pdf([(x[0], x[2], x[4]) for x in resolved])
    book_writer.add_page(cover_reader.pages[0])
    book_writer.add_outline_item(title="Cover & Table of Figures", page_number=0)

    BOX_X0, BOX_Y0 = 0.55 * 72.0, 1.65 * 72.0
    BOX_W, BOX_H = 7.40 * 72.0, 8.07 * 72.0

    native_writer = PdfWriter()

    for idx, (fnum, stem, title, caption, pdf_p) in enumerate(resolved):
        page_num = idx + 2
        src_reader = PdfReader(str(pdf_p))
        src_page = src_reader.pages[0]

        native_writer.add_page(src_page)
        native_writer.add_outline_item(title=f"{fnum} -- {title}", page_number=idx)

        frame_page = make_figure_frame_pdf(fnum, title, caption, page_num, total_pages).pages[0]
        box = src_page.cropbox if src_page.cropbox is not None else src_page.mediabox
        llx, lly = float(box.left), float(box.bottom)
        src_w, src_h = float(box.width), float(box.height)

        scale = min(BOX_W / src_w, BOX_H / src_h)
        new_w, new_h = src_w * scale, src_h * scale
        tx = BOX_X0 + (BOX_W - new_w) / 2.0 - llx * scale
        ty = BOX_Y0 + (BOX_H - new_h) / 2.0 - lly * scale

        op = Transformation().scale(sx=scale, sy=scale).translate(tx=tx, ty=ty)
        dest_page = book_writer.add_page(frame_page)
        dest_page.merge_transformed_page(src_page, op, expand=False)
        book_writer.add_outline_item(title=f"{fnum} -- {title}", page_number=idx + 1)

    book_writer.add_metadata({
        "/Title": "GazeGraph -- Complete 22-Figure High-Quality Vector Atlas",
        "/Subject": "Naturalistic Smartphone EEG Decoding (OpenNeuro ds007537 & CHB-MIT)",
        "/Creator": "Matplotlib Type-42 Vector + pypdf Lossless Merger",
    })
    native_writer.add_metadata({
        "/Title": "GazeGraph -- All 22 Native Vector Figures",
        "/Creator": "Matplotlib Type-42 Vector + pypdf Lossless Merger",
    })

    with OUT_BOOK.open("wb") as f:
        book_writer.write(f)
    with OUT_NATIVE.open("wb") as f:
        native_writer.write(f)

    r_book = PdfReader(str(OUT_BOOK))
    r_nat = PdfReader(str(OUT_NATIVE))
    assert len(r_book.pages) == total_pages, f"Expected {total_pages} pages in Book PDF!"
    assert len(r_nat.pages) == len(resolved), f"Expected {len(resolved)} pages in Native PDF!"

    BAK_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_BOOK, BAK_DIR / OUT_BOOK.name)
    shutil.copy2(OUT_NATIVE, BAK_DIR / OUT_NATIVE.name)

    cb_pdf_dir = CB_DIR / "08_figures_vector_pdf"
    if cb_pdf_dir.exists():
        shutil.copy2(OUT_BOOK, cb_pdf_dir / OUT_BOOK.name)
        shutil.copy2(OUT_NATIVE, cb_pdf_dir / OUT_NATIVE.name)

    print("\n" + "=" * 96)
    print(" [OK] TRUE-VECTOR PDFs CREATED & VERIFIED!")
    print("-" * 72)
    print(f"  1. Publication Vector Book (Cover + 22 Letter pages + Captions + Bookmarks):")
    print(f"     {OUT_BOOK} | {len(r_book.pages)} pages | {OUT_BOOK.stat().st_size / 1e6:.2f} MB")
    print(f"  2. Native-Size Vector Pack (Exact 22 native aspect-ratio vector pages + Bookmarks):")
    print(f"     {OUT_NATIVE} | {len(r_nat.pages)} pages | {OUT_NATIVE.stat().st_size / 1e6:.2f} MB")
    print(f"  [BACKUP] {BAK_DIR / OUT_BOOK.name}")


if __name__ == "__main__":
    build_vector_pdfs()
