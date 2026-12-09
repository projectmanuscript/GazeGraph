#!/usr/bin/env python3
# Module: 04_model_comparison/36_generate_master_block_diagram.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 04_model_comparison/36_generate_master_block_diagram.py

"""
Generate a publication-grade (300 DPI PNG + Vector PDF) Swimlane End-to-End
Workflow & Execution Block Diagram for GazeGraph V6 (MIDL 2027).
"""

import argparse
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_lane(ax, x, y, w, h, label, bg_c, border_c, label_c):
    lane = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.16",
        linewidth=1.1, linestyle="--", edgecolor=border_c, facecolor=bg_c, zorder=0
    )
    ax.add_patch(lane)
    ax.text(
        x + 0.22, y + h - 0.22, label,
        ha="left", va="center", fontsize=8.8, fontweight="bold",
        color=label_c, family="DejaVu Sans", zorder=1
    )


def draw_box(ax, x, y, w, h, title, lines, edge_c, fill_c, header_c, title_fs=9.3, body_fs=7.9):
    shadow = FancyBboxPatch(
        (x + 0.07, y - 0.07), w, h,
        boxstyle="round,pad=0.05,rounding_size=0.16",
        linewidth=0, facecolor="#94A3B8", alpha=0.28, zorder=1
    )
    ax.add_patch(shadow)

    card = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.05,rounding_size=0.16",
        linewidth=1.4, edgecolor=edge_c, facecolor=fill_c, zorder=2
    )
    ax.add_patch(card)

    hdr_h = min(0.48, h * 0.27)
    hdr = FancyBboxPatch(
        (x, y + h - hdr_h), w, hdr_h,
        boxstyle="round,pad=0.05,rounding_size=0.14",
        linewidth=0, facecolor=header_c, zorder=3
    )
    ax.add_patch(hdr)

    ax.text(
        x + w / 2.0, y + h - hdr_h / 2.0, title,
        ha="center", va="center", fontsize=title_fs, fontweight="bold",
        color="white", family="DejaVu Sans", zorder=4
    )

    body_top = y + h - hdr_h - 0.14
    body_h = h - hdr_h - 0.20
    n = max(1, len(lines))
    step = body_h / n
    for i, ln in enumerate(lines):
        yy = body_top - (i + 0.5) * step
        ax.text(
            x + 0.15, yy, ln,
            ha="left", va="center", fontsize=body_fs,
            color="#0F172A", family="DejaVu Sans", zorder=4
        )


def draw_arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.9, rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>", mutation_scale=13,
        linewidth=lw, color=color, zorder=5
    )
    ax.add_patch(arr)


def generate_diagram(out_png: Path, out_pdf: Path):
    fig, ax = plt.subplots(figsize=(16.8, 11.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 16.8)
    ax.set_ylim(0, 11.2)
    ax.axis("off")

    # Title Banner
    banner = FancyBboxPatch(
        (0.25, 10.22), 16.3, 0.76,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        linewidth=0, facecolor="#1B365D", zorder=2
    )
    ax.add_patch(banner)
    ax.text(
        8.40, 10.72,
        "GAZEGRAPH V6 (MIDL 2027) -- COMPLETE END-TO-END WORKFLOW & EXECUTION BLOCK DIAGRAM",
        ha="center", va="center", fontsize=13.2, fontweight="bold", color="white",
        family="DejaVu Sans", zorder=3
    )
    ax.text(
        8.40, 10.40,
        "Raw Multimodal Preprocessing  ->  Frozen Graph Architecture  ->  Multi-Wave Rigor Execution  ->  VRAM-Gated OOM Recovery  ->  Phase 6 Freeze & Word Compendium",
        ha="center", va="center", fontsize=8.7, color="#DBEAFE",
        family="DejaVu Sans", zorder=3
    )

    # Swimlane A
    draw_lane(
        ax, 0.25, 7.22, 16.3, 2.74,
        "STAGE A -- DATA CURATION, CAUSAL PREPROCESSING, FROZEN MODEL & LEAKAGE-FREE LOSO PROTOCOL",
        bg_c="#F8FAFC", border_c="#94A3B8", label_c="#1B365D"
    )
    r1_y, r1_h = 7.38, 2.16
    draw_box(
        ax, 0.42, r1_y, 3.68, r1_h,
        "1. Dataset & Cohort Lock",
        [
            "- OpenNeuro ds007537 (v2.0.2)",
            "- 64-ch EEG + Tobii Eye-Tracking",
            "- Task T1: Phone vs Video State",
            "- Task T3: Exploratory Addiction",
            "- Cohort: S = 29 (sub-06 excluded)",
        ],
        edge_c="#1E40AF", fill_c="#EFF6FF", header_c="#1D4ED8"
    )
    draw_box(
        ax, 4.50, r1_y, 3.74, r1_h,
        "2. Causal Preprocessing & Graphs",
        [
            "- Causal Windowing (zero lookahead)",
            "- Train-Only Per-Fold Normalization",
            "- 64x64 Multi-Connectivity Graphs",
            "- Gaze Validity Masking (c_mask)",
            "- Temporal Context: M=1, M=3, M=6",
        ],
        edge_c="#0F766E", fill_c="#F0FDFA", header_c="#0D9488"
    )
    draw_box(
        ax, 8.64, r1_y, 3.74, r1_h,
        "3. Frozen GazeGraph V6 Spec",
        [
            "- Locked Architecture (No QLoRA/DoRA)",
            "- BSA Preconditioning + Graph Conv",
            "- Jumping-Knowledge (JK) Residual",
            "- Midpoint-Invariance Consistency",
            "- V-REx Cross-Subject Invariance",
        ],
        edge_c="#1B365D", fill_c="#EEF2FF", header_c="#1B365D"
    )
    draw_box(
        ax, 12.78, r1_y, 3.60, r1_h,
        "4. Strict LOSO & Stats Protocol",
        [
            "- 29-Fold LOSO x 5 Seeds (s0-s4)",
            "- Strict Inner-Fold Thresholding",
            "- 13 Baselines + 6-Window Check",
            "- Metrics: BalAcc & AUROC (S=29)",
            "- Stats: Holm-Wilcoxon + BCa CI",
        ],
        edge_c="#6D28D9", fill_c="#F5F3FF", header_c="#7C3AED"
    )
    draw_arrow(ax, 4.13, r1_y + r1_h / 2, 4.46, r1_y + r1_h / 2, color="#1E40AF")
    draw_arrow(ax, 8.27, r1_y + r1_h / 2, 8.60, r1_y + r1_h / 2, color="#0F766E")
    draw_arrow(ax, 12.41, r1_y + r1_h / 2, 12.74, r1_y + r1_h / 2, color="#1B365D")

    # Lane A -> Lane B transition
    draw_arrow(ax, 10.50, 7.20, 10.50, 6.76, color="#1B365D", lw=2.2)
    draw_arrow(ax, 14.58, 7.20, 14.58, 6.76, color="#6D28D9", lw=2.2)
    ax.text(
        12.54, 6.98, "Feeds All Multi-Wave Validation Queues",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#E2E8F0", edgecolor="#94A3B8", lw=0.8)
    )

    # Swimlane B
    draw_lane(
        ax, 0.25, 3.36, 16.3, 3.36,
        "STAGE B -- MULTI-WAVE PARALLEL EXECUTION (FAST-TRACK CORE + WAVE 1 CPU + WAVE 2 DUAL-GPU + OOM SWEEPER)",
        bg_c="#F8FAFC", border_c="#94A3B8", label_c="#0F766E"
    )
    r2_y, r2_h = 3.52, 2.78
    draw_box(
        ax, 0.42, r2_y, 3.68, r2_h,
        "5A. Fast-Track Core (Saved)",
        [
            "- Primary T1: M=1, M=3, M=6 (435)",
            "- Stage 1 M=6 Shards (145/145)",
            "- 5 Original Confounds (435/435)",
            "- 4 OOD Stress Tests (348/348):",
            "   ChDrop 15%/30%, ET Drop, OOT",
            "- 11 Ablations Seeds 0-2 (957/957)",
            "- Atomic Shards: 100% Untouched",
        ],
        edge_c="#047857", fill_c="#ECFDF5", header_c="#059669"
    )
    draw_box(
        ax, 4.50, r2_y, 3.74, r2_h,
        "5B. Wave 1: CPU Rigor (Done)",
        [
            "- Phase 1: Toy-Graph & Metric Fixes",
            "- ET Validity Audit (sub-10, sub-13)",
            "- Phase 3: Table 1 (13 Baselines)",
            "- Decision 1: 6-Window Averaging",
            "- Phase 5: T3 Addiction (Exploratory):",
            "   LOO Mean + Demographics + Ridge",
            "   1,000 Permutations + Partial rho",
        ],
        edge_c="#0369A1", fill_c="#F0F9FF", header_c="#0284C7"
    )
    draw_box(
        ax, 8.64, r2_y, 3.74, r2_h,
        "5C. Wave 2: Dual-GPU Pool (3 Workers)",
        [
            "- GPU 0 (1 Worker) + GPU 1 (2 Workers)",
            "- Atomic .csv Shard Claims (.lock)",
            "- Queue 1 -- Phase 2.5 Leakage Proof:",
            "   15 Shuffled Runs (435 -> ~50%/0.50)",
            "- Queue 2 -- 7 Reviewer Confounds:",
            "   no_prefrontal, behav_match, splits",
            "- Queue 3 -- Ablations s3-s4 (638)",
        ],
        edge_c="#B45309", fill_c="#FFFBEB", header_c="#D97706"
    )
    draw_box(
        ax, 12.78, r2_y, 3.60, r2_h,
        "5D. VRAM Guard & OOM Sweeper",
        [
            "- Pre-Fold VRAM Gate (>=2.8 GB free)",
            "- 8-Retry Exponential CUDA Backoff",
            "- Auto-Fix Zero-Gap Sweeper:",
            "   Waits cleanly for Wave 2 finish",
            "   Removes stale .lock files safely",
            "   Recovers all OOM-skipped shards",
            "- Guarantees 100% Zero-Gap Grid",
        ],
        edge_c="#BE123C", fill_c="#FFF1F2", header_c="#E11D48"
    )
    draw_arrow(ax, 12.41, r2_y + r2_h / 2, 12.74, r2_y + r2_h / 2, color="#B45309")

    # Lane B -> Lane C transition
    draw_arrow(ax, 10.50, 3.34, 10.50, 2.90, color="#0F766E", lw=2.2)
    draw_arrow(ax, 14.58, 3.34, 14.58, 2.90, color="#BE123C", lw=2.2)
    ax.text(
        12.54, 3.12, "Zero-Gap Atomic Shards -> Phase 6 Auto-Freeze",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#E2E8F0", edgecolor="#94A3B8", lw=0.8)
    )

    # Swimlane C
    draw_lane(
        ax, 0.25, 0.42, 16.3, 2.46,
        "STAGE C -- STATISTICAL SYNTHESIS, CORRECTED HIGH-RES FIGURES, ARCHIVE FREEZE & MASTER WORD REPORT",
        bg_c="#F8FAFC", border_c="#94A3B8", label_c="#1B365D"
    )
    r3_y, r3_h = 0.56, 1.92
    draw_box(
        ax, 0.42, r3_y, 5.05, r3_h,
        "6. Phase 6 Statistical Synthesis & Claim Lock",
        [
            "- Merges Fast-Track + Wave 1 + Wave 2 + OOM-Recovered Shards",
            "- Paired BCa 95% CIs + Holm-Wilcoxon + CI-Crosses-0 Pruning",
            "- Enforces SOTA-Free Framing, Single Name & Exploratory T3",
            "- Saves Locked Tables -> runs/benchmark_results/phase_rigor/",
        ],
        edge_c="#1B365D", fill_c="#FFFFFF", header_c="#1B365D"
    )
    draw_box(
        ax, 5.88, r3_y, 5.04, r3_h,
        "7. Corrected Figures & Frozen Archive v2",
        [
            "- Fig. 3 (64x64 zero-centered), Fig. 7 (symmetrized), Fig. 8a, 10",
            "- Fig. 9 (Corrected RGNN + End-to-End Latency; Zero Radar Chart)",
            "- PDF Deck: MIDL2027_GazeGraph_Phase6_Final_Figures.pdf",
            "- Frozen Archive: MIDL2027_GazeGraph_Final_Frozen_v2.tar.gz",
        ],
        edge_c="#0F766E", fill_c="#F0FDFA", header_c="#0F766E"
    )
    draw_box(
        ax, 11.33, r3_y, 5.05, r3_h,
        "8. Master Word Compendium (.docx)",
        [
            "- Full-Landscape 300-DPI Master Workflow Block Diagram",
            "- All Phase 1-6 Tables (Auto-Landscape for Wide Tables)",
            "- Every High-Res PNG & 300-DPI Rendered PDF Figure Page",
            "- Shard Integrity Audit + Log Verdicts + SHA256 Checksums",
        ],
        edge_c="#4338CA", fill_c="#EEF2FF", header_c="#4338CA"
    )
    draw_arrow(ax, 5.50, r3_y + r3_h / 2, 5.84, r3_y + r3_h / 2, color="#1B365D")
    draw_arrow(ax, 10.95, r3_y + r3_h / 2, 11.29, r3_y + r3_h / 2, color="#0F766E")

    # Footer
    ax.text(
        8.40, 0.16,
        "GazeGraph V6 Reproducibility Pipeline  -  OpenNeuro ds007537 (v2.0.2, S=29)  -  Atomic Shard Persistence  -  Zero Data Leakage Verified (~50% Shuffled Control)",
        ha="center", va="center", fontsize=7.9, style="italic", color="#64748B", family="DejaVu Sans"
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=300, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    fig.savefig(str(out_pdf), dpi=300, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    print(f"[PASS] Master Block Diagram PNG -> {out_png} ({out_png.stat().st_size/1024:.1f} KB)")
    print(f"[PASS] Master Block Diagram PDF -> {out_pdf} ({out_pdf.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default=str(Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))))
    args = ap.parse_args()
    out_dir = Path(args.root) / "runs" / "figures_final_phase6"
    generate_diagram(
        out_dir / "Fig00_Master_Workflow_Block_Diagram.png",
        out_dir / "Fig00_Master_Workflow_Block_Diagram.pdf",
    )
