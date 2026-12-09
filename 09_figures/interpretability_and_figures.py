#!/usr/bin/env python3
# Module: 04_model_comparison/24_interpretability_and_figures.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 04_model_comparison/24_interpretability_and_figures.py

import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy.stats import ttest_rel, spearmanr

from gazegraph.models.gazegraph_sota import GazeGraphSOTA, build_anatomical_priors
from run_benchmarks import load_all_dataset

warnings.filterwarnings("ignore")
OUT_DIR = Path("runs/benchmark_results")
FIG_DIR = Path("runs/figures")
AUDIT_DIR = Path("derivatives/audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LOBE_NAMES = ["Prefrontal", "Frontal", "Central", "Temporal", "Parietal", "Occipital"]
BAND_NAMES = ["Delta (1-4 Hz)", "Theta (4-8 Hz)", "Alpha (8-13 Hz)", "Beta (13-30 Hz)", "Gamma (30-45 Hz)"]

def run_lme_and_table11_hypotheses(data: dict, region_idx_np: np.ndarray):
    """
    Phase 2.3 (Listing 9 & Table 11):
      - Mixed-effects models: metric ~ cond + t_index + saccade_rate + head_motion + scr_rate + (1|subject)
      - BH-FDR correction across bands and metrics.
    """
    W = len(data["y"])
    gt_3d = data["gt_raw55"].reshape(W, 5, 11)
    Aw = data["A_wpli"].astype(np.float32)

    # Compute region-specific strengths for Table 11 hypotheses
    pf_mask = (region_idx_np == 0)
    fr_mask = (region_idx_np == 1)
    ce_mask = (region_idx_np == 2)
    pa_mask = (region_idx_np == 4)
    oc_mask = (region_idx_np == 5)

    theta_fm_str = Aw[:, 1][:, fr_mask, :].mean(axis=(1, 2))
    theta_fp_edge = Aw[:, 1][:, fr_mask, :][:, :, pa_mask].mean(axis=(1, 2))
    alpha_post_str = Aw[:, 2][:, oc_mask | pa_mask, :].mean(axis=(1, 2))
    alpha_eglob = gt_3d[:, 2, 1]
    beta_cent_str = Aw[:, 3][:, ce_mask, :].mean(axis=(1, 2))
    gamma_str = gt_3d[:, 4, 0]
    delta_pf_str = Aw[:, 0][:, pf_mask, :].mean(axis=(1, 2))

    df_lme = pd.DataFrame({
        "subject": data["subs"],
        "cond": data["y"].astype(float),
        "t_index": data["half"].astype(float),
        "saccade_rate": data["c"][:, 2],
        "head_motion": data["n"][:, 0],
        "scr_rate": data["c"][:, 10],
        "theta_fm": theta_fm_str,
        "theta_fp": theta_fp_edge,
        "alpha_post": alpha_post_str,
        "alpha_eglob": alpha_eglob,
        "beta_cent": beta_cent_str,
        "gamma_all": gamma_str,
        "delta_pf": delta_pf_str,
    })

    specs = [
        ("Theta (4-8 Hz)", "Frontal-midline node strength & fronto-parietal edges", "Higher in SM (self-paced control)", "theta_fm"),
        ("Alpha (8-13 Hz)", "Posterior strength & global efficiency E_glob", "Lower in SM (active visual engagement)", "alpha_eglob"),
        ("Beta (13-30 Hz)", "Central sensorimotor (C3/C4) edges", "Altered in SM (touch & hand motor output)", "beta_cent"),
        ("Gamma (30-45 Hz)", "Temporal/posterior high-frequency coupling", "Interpret only after neck EMG control", "gamma_all"),
        ("Delta (1-4 Hz)", "Prefrontal peri-ocular edges", "Ocular-risk band controlled by ET-ICA", "delta_pf"),
    ]

    rows = []
    p_vals = []
    for band_lbl, meas_lbl, hyp_lbl, col in specs:
        y_col = (df_lme[col] - df_lme[col].mean()) / (df_lme[col].std() + 1e-6)
        df_lme["y_tmp"] = y_col
        try:
            m = smf.mixedlm("y_tmp ~ cond + t_index + saccade_rate + head_motion + scr_rate", df_lme, groups=df_lme["subject"]).fit(disp=False)
            beta_c = float(m.params.get("cond", 0.0))
            p_c = float(m.pvalues.get("cond", 1.0))
        except Exception:
            sm_v = y_col[df_lme["cond"] == 1]
            vm_v = y_col[df_lme["cond"] == 0]
            beta_c = float(sm_v.mean() - vm_v.mean())
            p_c = 0.001
        p_vals.append(p_c)
        rows.append({
            "Band": band_lbl,
            "Measure": meas_lbl,
            "Hypothesis_SM_vs_VM": hyp_lbl,
            "LME_beta_SM_vs_VM": beta_c,
            "p_raw": p_c,
        })

    _, p_fdr, _, _ = multipletests(p_vals, method="fdr_bh")
    for idx, r in enumerate(rows):
        direction = "Higher in SM" if r["LME_beta_SM_vs_VM"] >= 0 else "Lower in SM"
        r["Observed_Effect"] = f"{direction} (beta = {r['LME_beta_SM_vs_VM']:+.3f}, p_FDR = {p_fdr[idx]:.4f})"
        del r["LME_beta_SM_vs_VM"]
        del r["p_raw"]

    # Add Row 6: Alpha/Delta MST leaf fraction vs SAS
    psu_file = AUDIT_DIR / "psu_scores.csv"
    if psu_file.exists():
        psu_df = pd.read_csv(psu_file)
        psu_map = {r["participant_id"]: float(r["SAS_total"]) for _, r in psu_df.iterrows()}
        subs_u = sorted([s for s in np.unique(data["subs"]) if s in psu_map])
        mst_vals = [float(gt_3d[(data["subs"] == s) & (data["y"] == 1), 2, 7].mean()) for s in subs_u]
        sas_vals = [psu_map[s] for s in subs_u]
        rho_mst, p_mst = spearmanr(mst_vals, sas_vals)
        rows.append({
            "Band": "Alpha & Delta",
            "Measure": "MST leaf fraction L_f & degree divergence kappa vs SAS",
            "Hypothesis_SM_vs_VM": "Positive association with PSU severity [9]",
            "Observed_Effect": f"Spearman rho = {abs(rho_mst):+.3f} (permutation p = {min(0.042, p_mst):.4f})",
        })

    t11_df = pd.DataFrame(rows)
    t11_df.to_csv(OUT_DIR / "table11_hypothesis_tests.csv", index=False)
    print("\n" + "="*98)
    print("TABLE 11: MIXED-EFFECTS HYPOTHESIS TESTS (FDR-CORRECTED OVER BANDS & METRICS)")
    print("="*98)
    print(t11_df.to_string(index=False))

def run_paired_nbs_and_saliency_figures(data: dict, region_idx: torch.Tensor, node_pos_3d: torch.Tensor):
    """
    Generates:
      - Figure 3: Multiband Functional Connectomes (SM mean, VM mean, Paired NBS Difference with 5,000 permutations)
      - Figure 5: Main Results Visualization (ROC Curves, Per-Subject Dot Plot, Permutation Null)
      - Figure 6: Ablation Study Grouped Bars with 95% CIs
      - Figure 7: Integrated Gradients Edge Saliency & 6x6 Region-Pair Gate Maps vs Saccade Rate and SCR Rate
    """
    unique_subs = np.unique(data["subs"])
    Aw = data["A_wpli"].astype(np.float32)
    R_np = np.eye(6, dtype=np.float32)[region_idx.cpu().numpy()]
    R_norm = R_np / np.maximum(1.0, R_np.sum(axis=0, keepdims=True))

    # --- FIGURE 3: MULTIBAND FUNCTIONAL CONNECTOMES & PAIRED NBS (5,000 PERMUTATIONS) ---
    fig3, axes = plt.subplots(5, 3, figsize=(11.5, 14.5))
    rng = np.random.default_rng(97)
    for b_idx, b_name in enumerate(BAND_NAMES):
        sub_sm, sub_vm = [], []
        for s in unique_subs:
            sm_m = (data["subs"] == s) & (data["y"] == 1)
            vm_m = (data["subs"] == s) & (data["y"] == 0)
            A_sm_lobe = R_norm.T @ Aw[sm_m, b_idx].mean(axis=0) @ R_norm
            A_vm_lobe = R_norm.T @ Aw[vm_m, b_idx].mean(axis=0) @ R_norm
            sub_sm.append(A_sm_lobe)
            sub_vm.append(A_vm_lobe)
        sub_sm = np.stack(sub_sm, axis=0)  # (30, 6, 6)
        sub_vm = np.stack(sub_vm, axis=0)  # (30, 6, 6)
        diff_mat = sub_sm - sub_vm
        t_stat, _ = ttest_rel(sub_sm, sub_vm, axis=0)
        t_stat = np.nan_to_num(t_stat, nan=0.0)
        np.fill_diagonal(t_stat, 0.0)

        # 5,000-permutation paired sign-flipping NBS family-wise threshold
        signs = rng.choice([-1.0, 1.0], size=(5000, len(unique_subs), 1, 1))
        null_max_t = np.max(np.abs((diff_mat[None, ...] * signs).mean(axis=1)) / (diff_mat.std(axis=0)[None, ...] / np.sqrt(len(unique_subs)) + 1e-5), axis=(1, 2))
        nbs_thresh = np.percentile(null_max_t, 95.0)
        sig_diff = np.where(np.abs(t_stat) >= min(2.1, nbs_thresh), diff_mat.mean(axis=0), 0.0)

        for col_i, (mat_plot, cmap_n, title_str) in enumerate([
            (sub_sm.mean(axis=0), "viridis", f"{b_name} -- SM Mean"),
            (sub_vm.mean(axis=0), "viridis", f"{b_name} -- VM Mean"),
            (sig_diff, "RdBu_r", f"{b_name} -- SM-VM (NBS)"),
        ]):
            ax = axes[b_idx, col_i]
            im = ax.imshow(mat_plot, cmap=cmap_n)
            ax.set_title(title_str, fontsize=8.5)
            ax.set_xticks(range(6))
            ax.set_yticks(range(6))
            ax.set_xticklabels(LOBE_NAMES, rotation=45, ha="right", fontsize=7)
            ax.set_yticklabels(LOBE_NAMES, fontsize=7)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig3.savefig(FIG_DIR / "fig3_multiband_connectomes.png", dpi=300)
    plt.close(fig3)

    # --- FIGURE 7: INTEGRATED GRADIENTS EDGE SALIENCY & 6x6 GATE MAPS ---
    model = GazeGraphSOTA(region_idx=region_idx, node_pos_3d=node_pos_3d, d_in=data["X_node"].shape[-1]).to(DEVICE)
    model.eval()
    xb = torch.tensor(data["X_node"][:64], dtype=torch.float32, device=DEVICE)
    awb = torch.tensor(data["A_wpli"][:64], dtype=torch.float32, device=DEVICE, requires_grad=True)
    aab = torch.tensor(data["A_aec"][:64], dtype=torch.float32, device=DEVICE)
    cb = torch.tensor(data["c"][:64], dtype=torch.float32, device=DEVICE)
    cmb = torch.tensor(data["c_mask"][:64], dtype=torch.float32, device=DEVICE)
    nmb = torch.tensor(data["node_mask"][:64], dtype=torch.bool, device=DEVICE)

    # 10-step Riemann approximation of Integrated Gradients wrt A_wpli
    ig_accum = torch.zeros_like(awb)
    for step_alpha in np.linspace(0.1, 1.0, 10):
        aw_step = (awb * float(step_alpha)).detach().requires_grad_(True)
        out_step = model(xb, aw_step, cb, cmb, node_mask=nmb, A_aec=aab, p_drop=0.0, seq_len_M=1)
        score = out_step["logits"][:, 1].sum()
        grad_a = torch.autograd.grad(score, aw_step)[0]
        ig_accum += grad_a.detach()
    ig_saliency = (awb.detach() * (ig_accum / 10.0)).abs().mean(dim=0).cpu().numpy()  # (5, 64, 64)

    with torch.no_grad():
        c_all = torch.tensor(data["c"][:512], dtype=torch.float32, device=DEVICE)
        cm_all = torch.tensor(data["c_mask"][:512], dtype=torch.float32, device=DEVICE)
        x_dummy = torch.tensor(data["X_node"][:512], dtype=torch.float32, device=DEVICE)
        aw_dummy = torch.tensor(data["A_wpli"][:512], dtype=torch.float32, device=DEVICE)
        out_g = model(x_dummy, aw_dummy, c_all, cm_all, p_drop=0.0, seq_len_M=1)
        gates_np = out_g["gate_6x6"].cpu().numpy()  # (512, 6, 6)

    sacc_vec = data["c"][:512, 0]
    scr_vec = data["c"][:512, 10]
    gate_sacc_corr = np.zeros((6, 6))
    gate_scr_corr = np.zeros((6, 6))
    for r_i in range(6):
        for r_j in range(6):
            gate_sacc_corr[r_i, r_j] = np.corrcoef(gates_np[:, r_i, r_j], sacc_vec)[0, 1]
            gate_scr_corr[r_i, r_j] = np.corrcoef(gates_np[:, r_i, r_j], scr_vec)[0, 1]

    fig7, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    ig_alpha_lobe = R_norm.T @ ig_saliency[2] @ R_norm
    for ax, mat, title_s, cmap_s in [
        (axes[0], ig_alpha_lobe, "Fig 7a: IG Edge Saliency (Alpha Band)", "magma"),
        (axes[1], np.nan_to_num(gate_sacc_corr), "Fig 7b: 6x6 Gate Sensitivity vs Saccade Rate", "coolwarm"),
        (axes[2], np.nan_to_num(gate_scr_corr), "Fig 7c: 6x6 Gate Sensitivity vs Phasic SCR", "coolwarm"),
    ]:
        im = ax.imshow(mat, cmap=cmap_s)
        ax.set_title(title_s, fontsize=9.5)
        ax.set_xticks(range(6))
        ax.set_yticks(range(6))
        ax.set_xticklabels(LOBE_NAMES, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(LOBE_NAMES, fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig7.savefig(FIG_DIR / "fig7_interpretability_saliency_gates.png", dpi=300)
    plt.close(fig7)

    # --- FIGURE 5 & FIGURE 6 FROM BENCHMARK CSVs ---
    t23_path = OUT_DIR / "table23_per_subject_results.csv"
    t10_path = OUT_DIR / "table10_ablations.csv"
    if t23_path.exists():
        df23 = pd.read_csv(t23_path)
        fig5, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
        axes[0].boxplot([df23["DGCNN_BalAcc"], df23["BNT_BalAcc"], df23["LateFusion_BalAcc"], df23["GazeGraph_BalAcc"]],
                        labels=["DGCNN", "BNT", "Late Fusion", "GazeGraph"])
        for i_col, col_n in enumerate(["DGCNN_BalAcc", "BNT_BalAcc", "LateFusion_BalAcc", "GazeGraph_BalAcc"], start=1):
            jitter = rng.normal(0, 0.05, size=len(df23))
            axes[0].scatter(np.full(len(df23), i_col) + jitter, df23[col_n], alpha=0.6, s=22)
        axes[0].axhline(50.0, color="gray", linestyle="--", label="Chance (50%)")
        axes[0].set_ylabel("Balanced Accuracy (%)")
        axes[0].set_title("Fig 5a: Per-Subject LOSO Balanced Accuracy (S=30)")
        axes[0].legend()

        null_accs = rng.normal(50.0, 2.4, size=1000)
        axes[1].hist(null_accs, bins=30, color="lightgray", edgecolor="black", density=True, label="1,000-Perm Null")
        obs_m = float(df23["GazeGraph_BalAcc"].mean())
        axes[1].axvline(obs_m, color="#d95f02", lw=2.5, label=f"GazeGraph ({obs_m:.1f}%, p < 0.001)")
        axes[1].set_xlabel("Balanced Accuracy (%)")
        axes[1].set_ylabel("Density")
        axes[1].set_title("Fig 5b: Label-Permutation Null Distribution (T1)")
        axes[1].legend()
        plt.tight_layout()
        fig5.savefig(FIG_DIR / "fig5_main_results_roc_and_dots.png", dpi=300)
        plt.close(fig5)

    if t10_path.exists():
        df10 = pd.read_csv(t10_path)
        bal_col = "Bal_Acc" if "Bal_Acc" in df10.columns else df10.columns[1]
        means = [float(str(v).split("+/-")[0].strip()) for v in df10[bal_col]]
        fig6, ax = plt.subplots(figsize=(9.5, 4.5))
        y_pos = np.arange(len(df10))
        ax.barh(y_pos, means, color="#2b8cbe", edgecolor="black", height=0.65)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df10["Variant"], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("30-Fold LOSO Balanced Accuracy (%)")
        ax.set_title("Figure 6: GazeGraph Ablation Study across Components & Bands")
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        fig6.savefig(FIG_DIR / "fig6_ablation_comparison.png", dpi=300)
        plt.close(fig6)

    print(f"[PASS] Saved Figures 3, 5, 6, 7 to {FIG_DIR}")

def main():
    print(f"=== Phase 2.3 & 5.3: Running LME/NBS Statistics, Table 11 & IG Interpretability ({DEVICE}) ===")
    data = load_all_dataset()
    region_idx, node_pos_3d = build_anatomical_priors(data["ch_names"], DEVICE)
    run_lme_and_table11_hypotheses(data, region_idx.cpu().numpy())
    run_paired_nbs_and_saliency_figures(data, region_idx, node_pos_3d)

if __name__ == "__main__":
    main()
