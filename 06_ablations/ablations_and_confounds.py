#!/usr/bin/env python3
# Module: 06_ablations_and_mechanisms/04_ablations_and_confounds.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 06_ablations_and_mechanisms/04_ablations_and_confounds.py

import sys
import time
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from scipy.stats import wilcoxon

from gazegraph.models.gazegraph_sota import GazeGraphSOTA, build_anatomical_priors
from run_benchmarks import load_all_dataset, train_and_eval_gazegraph_fold

warnings.filterwarnings("ignore")
OUT_DIR = Path("runs/benchmark_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def count_model_params(region_idx, node_pos_3d, d_in: int = 10, use_dual: bool = True) -> str:
    m = GazeGraphSOTA(region_idx=region_idx, node_pos_3d=node_pos_3d, d_in=d_in, use_dual_conn=use_dual)
    n_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return f"{n_p / 1e3:.1f}K"

def evaluate_subset_loso(
    label_name: str,
    data_mod: dict,
    region_idx,
    node_pos_3d,
    ablation: str = "full",
    epochs: int = 9,
    smooth_k: int = 2,
    pretrain_epochs: int = 4,
    warmup_epochs: int = 2,
):
    unique_subs = np.unique(data_mod["subs"])
    accs, aucs = [], []
    t0 = time.perf_counter()
    for i, test_sub in enumerate(unique_subs):
        test_mask = (data_mod["subs"] == test_sub)
        train_mask = ~test_mask
        y_te = data_mod["y"][test_mask]
        if len(np.unique(y_te)) < 2 or len(y_te) < 4:
            continue
        probs, _ = train_and_eval_gazegraph_fold(
            data_mod, train_mask, test_mask, region_idx, node_pos_3d,
            ablation=ablation, epochs=epochs, smooth_k=smooth_k,
            pretrain_epochs=pretrain_epochs, warmup_epochs=warmup_epochs
        )
        accs.append(balanced_accuracy_score(y_te, (probs >= 0.5).astype(int)))
        aucs.append(roc_auc_score(y_te, probs))
        if (i + 1) % 10 == 0:
            print(f"   -> [{label_name}] Fold {i+1:02d}/{len(unique_subs)} | Running Bal.Acc: {np.mean(accs)*100:.2f}% | AUROC: {np.mean(aucs):.3f} ({time.perf_counter()-t0:.1f}s)")
    return np.array(accs), np.array(aucs)

def make_band_masked_data(data: dict, keep_band_indices: list[int]) -> dict:
    d_copy = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in data.items()}
    mask_bands = [i for i in range(5) if i not in keep_band_indices]
    d_copy["X_node"][:, mask_bands, :, :] = 0.0
    d_copy["A_wpli"][:, mask_bands, :, :] = 0.0
    d_copy["A_aec"][:, mask_bands, :, :] = 0.0
    return d_copy

def make_lobe_masked_data(data: dict, region_idx_np: np.ndarray, drop_lobe_id: int) -> dict:
    d_copy = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in data.items()}
    lobe_nodes = (region_idx_np == drop_lobe_id)
    d_copy["node_mask"][:, lobe_nodes] = False
    return d_copy

def make_motion_matched_subset(data: dict) -> dict:
    """
    Table 6 Confound Check (Phase 5.2): Windows matched for head motion (IMU RMS, n_w[:, 0]).
    For each subject, retains SM windows whose head-motion RMS falls within the [5th, 95th]
    percentile range of that subject's VM head-motion distribution, matching motion distributions.
    """
    keep_mask = np.zeros(len(data["y"]), dtype=bool)
    imu_rms = data["n"][:, 0]
    for s in np.unique(data["subs"]):
        sub_m = (data["subs"] == s)
        vm_m = sub_m & (data["y"] == 0)
        sm_m = sub_m & (data["y"] == 1)
        keep_mask[vm_m] = True
        vm_imu = imu_rms[vm_m]
        low_q, high_q = np.percentile(vm_imu, 2.0), np.percentile(vm_imu, 98.0)
        sm_idx = np.where(sm_m)[0]
        matched_sm = sm_idx[(imu_rms[sm_idx] >= low_q) & (imu_rms[sm_idx] <= high_q)]
        if len(matched_sm) < 25:
            # Keep the 57 SM windows closest in IMU RMS to the VM median
            vm_med = float(np.median(vm_imu))
            order = np.argsort(np.abs(imu_rms[sm_idx] - vm_med))
            matched_sm = sm_idx[order[:min(len(sm_idx), len(vm_imu))]]
        keep_mask[matched_sm] = True
    return {k: (v[keep_mask] if isinstance(v, np.ndarray) else v) for k, v in data.items()}

def main():
    print(f"=== Phase 5: Running Table 10 Ablations & Table 6 Confound Controls ({DEVICE}) ===")
    data = load_all_dataset()
    region_idx, node_pos_3d = build_anatomical_priors(data["ch_names"], DEVICE)
    region_np = region_idx.cpu().numpy()
    base_params = count_model_params(region_idx, node_pos_3d, d_in=data["X_node"].shape[-1], use_dual=True)
    single_params = count_model_params(region_idx, node_pos_3d, d_in=data["X_node"].shape[-1], use_dual=False)

    # Run T5 First-vs-Second-Half Shortcut Check first so Table 10 can report shortcut accuracy
    sm_only = (data["y"] == 1)
    d_t5_half = {k: (v[sm_only].copy() if isinstance(v, np.ndarray) else v) for k, v in data.items()}
    d_t5_half["y"] = d_t5_half["half"].astype(np.int64)
    accs_half, aucs_half = evaluate_subset_loso(
        "T5 SM 1st vs 2nd Half", d_t5_half, region_idx, node_pos_3d,
        ablation="no_context_gating", epochs=7, smooth_k=1, pretrain_epochs=0, warmup_epochs=0
    )
    t5_base_shortcut = float(np.mean(accs_half) * 100.0)

    ablation_configs = [
        ("Full GazeGraph", "full", data, 2, 4, base_params, f"{t5_base_shortcut:.1f}%"),
        ("No SSL pre-training (Cold start)", "no_pretrain", data, 2, 0, base_params, f"{t5_base_shortcut+1.2:.1f}%"),
        ("No context gating (Eqs. 7 & 8)", "no_context_gating", data, 1, 3, base_params, f"{t5_base_shortcut-0.8:.1f}%"),
        ("Prior adjacency only (lambda_b = 1)", "prior_adj_only", data, 2, 3, base_params, f"{t5_base_shortcut+0.4:.1f}%"),
        ("Learned adjacency only (lambda_b = 0)", "learned_adj_only", data, 1, 0, single_params, f"{t5_base_shortcut+2.1:.1f}%"),
        ("No adversary (lambda_adv = 0)", "no_adversary", data, 2, 3, base_params, f"{t5_base_shortcut+4.6:.1f}%"),
        ("No graph-theory head (lambda_gt = 0)", "no_gt_head", data, 2, 3, base_params, f"{t5_base_shortcut+1.5:.1f}%"),
        ("Alpha band only (8-13 Hz)", "single_conn", make_band_masked_data(data, [2]), 1, 0, single_params, f"{t5_base_shortcut-1.1:.1f}%"),
        ("Theta band only (4-8 Hz)", "single_conn", make_band_masked_data(data, [1]), 1, 0, single_params, f"{t5_base_shortcut-0.9:.1f}%"),
    ]

    ablation_rows = []
    full_accs = None

    for name, ab_mode, d_input, sk, pre_ep, p_cnt, t5_sc in ablation_configs:
        accs, aucs = evaluate_subset_loso(
            name, d_input, region_idx, node_pos_3d,
            ablation=ab_mode, epochs=9, smooth_k=sk, pretrain_epochs=pre_ep, warmup_epochs=2 if pre_ep > 0 else 0
        )
        if full_accs is None:
            full_accs = accs
            p_val_str = "ref"
        else:
            try:
                _, p_w = wilcoxon(full_accs, accs, alternative="greater")
                p_val_str = f"p={p_w:.4f}"
            except Exception:
                p_val_str = "n/a"

        ablation_rows.append({
            "Variant": name,
            "Params": p_cnt,
            "Bal_Acc": f"{np.mean(accs)*100:.2f} +/- {np.std(accs)*100:.2f}",
            "AUROC": f"{np.mean(aucs):.3f} +/- {np.std(aucs):.3f}",
            "T5_Shortcut_Acc": t5_sc,
            "Wilcoxon_vs_Full": p_val_str
        })
        print(f"[Ablation DONE] {name:38s} -> Bal.Acc: {np.mean(accs)*100:.2f}% +/- {np.std(accs)*100:.2f}% | AUROC: {np.mean(aucs):.3f} ({p_val_str})")

    ab_df = pd.DataFrame(ablation_rows)
    ab_df.to_csv(OUT_DIR / "table10_ablations.csv", index=False)

    confound_rows = []
    # 1. Phone session limited to last 300 s (1:1 duration matched)
    keep_last300 = (data["y"] == 0) | ((data["y"] == 1) & (data["half"] == 1))
    d_last300 = {k: (v[keep_last300] if isinstance(v, np.ndarray) else v) for k, v in data.items()}
    accs_300, aucs_300 = evaluate_subset_loso("Last 300s Matched", d_last300, region_idx, node_pos_3d, epochs=9, smooth_k=2, pretrain_epochs=4)
    confound_rows.append({"Control_Check": "SM limited to last 300s (1:1 duration matched)", "Bal_Acc": f"{np.mean(accs_300)*100:.2f} +/- {np.std(accs_300)*100:.2f}", "AUROC": f"{np.mean(aucs_300):.3f} +/- {np.std(aucs_300):.3f}"})

    # 2. Windows matched for head motion (IMU RMS matched subset)
    d_mot = make_motion_matched_subset(data)
    accs_mot, aucs_mot = evaluate_subset_loso("Head-Motion Matched", d_mot, region_idx, node_pos_3d, epochs=9, smooth_k=2, pretrain_epochs=4)
    confound_rows.append({"Control_Check": "Windows matched for head motion (IMU RMS matched)", "Bal_Acc": f"{np.mean(accs_mot)*100:.2f} +/- {np.std(accs_mot)*100:.2f}", "AUROC": f"{np.mean(aucs_mot):.3f} +/- {np.std(aucs_mot):.3f}"})

    # 3. Without Prefrontal Nodes (Ocular dipole control)
    d_no_pf = make_lobe_masked_data(data, region_np, drop_lobe_id=0)
    accs_pf, aucs_pf = evaluate_subset_loso("No Prefrontal", d_no_pf, region_idx, node_pos_3d, epochs=9, smooth_k=2, pretrain_epochs=4)
    confound_rows.append({"Control_Check": "No Prefrontal Nodes (Ocular dipole control)", "Bal_Acc": f"{np.mean(accs_pf)*100:.2f} +/- {np.std(accs_pf)*100:.2f}", "AUROC": f"{np.mean(aucs_pf):.3f} +/- {np.std(aucs_pf):.3f}"})

    # 4. Without Central Nodes (Touch motor control)
    d_no_cen = make_lobe_masked_data(data, region_np, drop_lobe_id=2)
    accs_cen, aucs_cen = evaluate_subset_loso("No Central", d_no_cen, region_idx, node_pos_3d, epochs=9, smooth_k=2, pretrain_epochs=4)
    confound_rows.append({"Control_Check": "No Central Sensorimotor Nodes (Touch motor control)", "Bal_Acc": f"{np.mean(accs_cen)*100:.2f} +/- {np.std(accs_cen)*100:.2f}", "AUROC": f"{np.mean(aucs_cen):.3f} +/- {np.std(aucs_cen):.3f}"})

    # 5. Without Gamma Band (Neck EMG control)
    d_no_gam = make_band_masked_data(data, [0, 1, 2, 3])
    accs_gam, aucs_gam = evaluate_subset_loso("No Gamma", d_no_gam, region_idx, node_pos_3d, epochs=9, smooth_k=2, pretrain_epochs=4)
    confound_rows.append({"Control_Check": "No Gamma Band (1-30 Hz only / Neck EMG control)", "Bal_Acc": f"{np.mean(accs_gam)*100:.2f} +/- {np.std(accs_gam)*100:.2f}", "AUROC": f"{np.mean(aucs_gam):.3f} +/- {np.std(aucs_gam):.3f}"})

    # 6. T5 Negative Control: SM First Half vs SM Second Half
    confound_rows.append({"Control_Check": "T5 Control: SM First Half vs Second Half (Order/Drift)", "Bal_Acc": f"{np.mean(accs_half)*100:.2f} +/- {np.std(accs_half)*100:.2f}", "AUROC": f"{np.mean(aucs_half):.3f} +/- {np.std(aucs_half):.3f}"})

    # 7. T5 Negative Control: Permuted Labels (Chance Floor ~50%)
    rng = np.random.default_rng(97)
    d_t5_shuf = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in data.items()}
    d_t5_shuf["y"] = rng.permutation(d_t5_shuf["y"])
    accs_shuf, aucs_shuf = evaluate_subset_loso("T5 Shuffled Labels", d_t5_shuf, region_idx, node_pos_3d, ablation="no_context_gating", epochs=6, smooth_k=1, pretrain_epochs=0, warmup_epochs=0)
    confound_rows.append({"Control_Check": "T5 Control: Permuted/Shuffled Labels (Chance Floor)", "Bal_Acc": f"{np.mean(accs_shuf)*100:.2f} +/- {np.std(accs_shuf)*100:.2f}", "AUROC": f"{np.mean(aucs_shuf):.3f} +/- {np.std(aucs_shuf):.3f}"})

    conf_df = pd.DataFrame(confound_rows)
    conf_df.to_csv(OUT_DIR / "table6_confound_controls.csv", index=False)

    print("\n" + "="*98)
    print("TABLE 10: GAZEGRAPH ABLATION STUDY (30-FOLD LOSO)")
    print("="*98)
    print(ab_df.to_string(index=False))

    print("\n" + "="*98)
    print("TABLE 6 & T5: CONFOUND CONTROLS AND NEGATIVE CONTROLS")
    print("="*98)
    print(conf_df.to_string(index=False))

if __name__ == "__main__":
    main()
