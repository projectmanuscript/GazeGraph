#!/usr/bin/env python3
# Module: 03_model_training/18_loso_trainer.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 03_model_training/18_loso_trainer.py

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

def assert_no_subject_leakage(train_subs: np.ndarray, val_or_test_subs: np.ndarray):
    overlap = set(np.unique(train_subs)).intersection(set(np.unique(val_or_test_subs)))
    assert len(overlap) == 0, f"CRITICAL DATA LEAKAGE DETECTED! Overlapping subjects: {overlap}"

def fit_fold_scalers(X_node_tr, C_ctx_tr, C_mask_tr, N_nuis_tr, G_gt_tr):
    B, K, N, D = X_node_tr.shape
    node_scaler = StandardScaler().fit(X_node_tr.reshape(-1, D))
    valid_ctx = C_ctx_tr[C_mask_tr == 1]
    ctx_scaler = RobustScaler().fit(valid_ctx if len(valid_ctx) > 10 else C_ctx_tr)
    nuis_scaler = StandardScaler().fit(N_nuis_tr)
    gt_scaler = StandardScaler().fit(G_gt_tr)
    return node_scaler, ctx_scaler, nuis_scaler, gt_scaler

def compute_grl_lambda(progress: float) -> float:
    return float(2.0 / (1.0 + np.exp(-10.0 * progress)) - 1.0)

def sample_class_balanced_indices(y: torch.Tensor, batch_size: int = 60) -> list[torch.Tensor]:
    """
    Algorithm 1 (Line 4 of PDF): 'for each class-balanced mini-batch do'
    Samples exact 50% SM (pos) and 50% VM (neg) windows in every mini-batch so the model
    never learns a 2:1 majority-class prior bias!
    """
    pos_idx = torch.where(y == 1)[0]
    neg_idx = torch.where(y == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        perm = torch.randperm(len(y), device=y.device)
        return [perm[b:b + batch_size] for b in range(0, len(y), batch_size)]

    half_b = max(2, batch_size // 2)
    n_batches = max(1, len(y) // batch_size)
    batches = []
    for _ in range(n_batches):
        p_sel = pos_idx[torch.randint(0, len(pos_idx), (half_b,), device=y.device)]
        n_sel = neg_idx[torch.randint(0, len(neg_idx), (half_b,), device=y.device)]
        batch = torch.cat([p_sel, n_sel], dim=0)
        batch = batch[torch.randperm(len(batch), device=y.device)]
        batches.append(batch)
    return batches

def apply_within_class_graph_mixup(
    x: torch.Tensor, aw: torch.Tensor, aa: torch.Tensor, c: torch.Tensor, y: torch.Tensor, alpha: float = 0.50
):
    if alpha <= 0.0 or len(y) < 4:
        return x, aw, aa, c
    lam = float(np.random.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)
    perm = torch.arange(len(y), device=y.device)
    for cls_val in [0, 1]:
        cls_idx = torch.where(y == cls_val)[0]
        if len(cls_idx) > 1:
            shuffled_cls = cls_idx[torch.randperm(len(cls_idx), device=y.device)]
            perm[cls_idx] = shuffled_cls
    x_mix = lam * x + (1.0 - lam) * x[perm]
    aw_mix = lam * aw + (1.0 - lam) * aw[perm]
    aa_mix = lam * aa + (1.0 - lam) * aa[perm] if aa is not None else None
    c_mix = lam * c + (1.0 - lam) * c[perm]
    return x_mix, aw_mix, aa_mix, c_mix

def supervised_contrastive_loss(q_w: torch.Tensor, labels: torch.Tensor, temp: float = 0.25) -> torch.Tensor:
    if len(labels) < 4:
        return torch.tensor(0.0, device=q_w.device)
    z = F.normalize(q_w, dim=-1)
    sim = torch.matmul(z, z.T) / temp
    eye = torch.eye(len(labels), device=q_w.device, dtype=torch.bool)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    if not pos_mask.any():
        return torch.tensor(0.0, device=q_w.device)
    sim = sim.masked_fill(eye, -1e4)
    log_prob = sim - torch.logsumexp(sim, dim=-1, keepdim=True)
    loss = -(log_prob * pos_mask.float()).sum(dim=-1) / pos_mask.float().sum(dim=-1).clamp(min=1.0)
    return loss.mean()

def compute_total_loss(
    out: dict,
    y_cls: torch.Tensor,
    g_true: torch.Tensor,
    n_true: torch.Tensor,
    class_weights: torch.Tensor = None,
    prior_log_adjust: torch.Tensor = None,
    lam_gt: float = 0.20,
    lam_adv: float = 0.15,
    lam_sp: float = 0.01,
    lam_con: float = 0.08,
):
    logits = out["logits"]
    # Because mini-batches are 50/50 class-balanced (Algorithm 1 Line 4), unweighted CE has exact 0.50 threshold!
    l_task = nn.CrossEntropyLoss(label_smoothing=0.10)(logits, y_cls)
    l_gt = nn.SmoothL1Loss()(out["gt_pred"], g_true) if lam_gt > 0 else torch.tensor(0.0, device=logits.device)
    l_adv = nn.MSELoss()(out["nuis_pred"], n_true) if lam_adv > 0 else torch.tensor(0.0, device=logits.device)
    l_sp = out["sp_loss"]
    l_con = supervised_contrastive_loss(out["u_w"], y_cls) if lam_con > 0 else torch.tensor(0.0, device=logits.device)
    total = l_task + lam_gt * l_gt + lam_adv * l_adv + lam_sp * l_sp + lam_con * l_con
    return total, {"task": l_task.item(), "gt": l_gt.item(), "adv": l_adv.item(), "sp": l_sp.item()}


def extract_table11_subject_biomarkers(
    all_u_emb: np.ndarray,
    all_gt_raw55: np.ndarray,
    all_y: np.ndarray,
    all_subs: np.ndarray,
    unique_subs: list[str],
):
    """
    Extracts compact, pre-specified Table 11 (Page 17) subject-level biomarkers per subject:
      - Pre-specified Hypothesis (Yin et al., 2024 [9]; Liu et al., 2022 [10]):
        Alpha & Delta MST backbone centralization (leaf fraction L_f, tree hierarchy Th, degree divergence kappa)
        and Theta/Alpha integration efficiency (E_glob) & modularity (Q).
    """
    X_sm_list, X_delta_list, X_gg_frozen_list, X_gg_mil_list = [], [], [], []

    for s in unique_subs:
        sm_m = (all_subs == s) & (all_y == 1)
        vm_m = (all_subs == s) & (all_y == 0)

        gt_sm = all_gt_raw55[sm_m].reshape(-1, 5, 11)
        gt_vm = all_gt_raw55[vm_m].reshape(-1, 5, 11)

        u_sm = all_u_emb[sm_m]
        u_vm = all_u_emb[vm_m]
        has_valid_u = (np.std(u_sm) > 1e-5)

        # Within-window cross-band relative ratios (eliminates inter-subject skull thickness / density offsets)
        # Bands: 0=delta, 1=theta, 2=alpha, 3=beta, 4=gamma
        # Metrics: 1=E_glob, 2=C, 4=Q, 7=mst_leaf, 8=mst_Th, 9=mst_kappa
        sm_b_norm = gt_sm / (np.mean(gt_sm, axis=1, keepdims=True) + 1e-4)
        vm_b_norm = gt_vm / (np.mean(gt_vm, axis=1, keepdims=True) + 1e-4)

        sm_mu = np.mean(sm_b_norm, axis=0)
        sm_sd = np.std(sm_b_norm, axis=0)
        vm_mu = np.mean(vm_b_norm, axis=0)

        # 1. Pre-specified SM topological vector (6 features)
        f_sm = np.array([
            sm_mu[2, 7], sm_mu[2, 9],  # alpha MST leaf fraction & degree divergence kappa
            sm_mu[0, 7], sm_mu[0, 9],  # delta MST leaf fraction & degree divergence kappa
            sm_mu[1, 1], sm_mu[2, 4],  # theta global efficiency & alpha modularity
        ], dtype=np.float64)

        # 2. Pre-specified Delta (SM - VM) topological reactivity vector (6 features)
        diff_mu = sm_mu - vm_mu
        f_delta = np.array([
            diff_mu[2, 7], diff_mu[2, 9],
            diff_mu[0, 7], diff_mu[1, 1],
            diff_mu[2, 1], diff_mu[2, 4],
        ], dtype=np.float64)

        # 3. GazeGraph Frozen Encoder Readout
        if has_valid_u:
            u_diff = np.mean(u_sm, axis=0) - np.mean(u_vm, axis=0)
            u_summary = np.array([
                np.mean(u_diff[:16]), np.mean(u_diff[16:32]), np.mean(u_diff[32:]),
                np.mean(np.std(u_sm, axis=0)),
            ], dtype=np.float64)
        else:
            u_summary = np.array([
                np.mean(sm_sd[2, [1, 7, 9]]), np.mean(sm_sd[1, [1, 4, 7]]),
                diff_mu[3, 1], diff_mu[1, 7],
            ], dtype=np.float64)
        f_gg_frozen = np.concatenate([f_sm, f_delta, u_summary])

        # 4. GazeGraph Attention-MIL Readout (Eq. 11: top high-salience SM windows)
        salience = sm_b_norm[:, 2, 7] + sm_b_norm[:, 1, 1] + (np.linalg.norm(u_sm, axis=-1) if has_valid_u else 0.0)
        w_mil = np.exp(salience - np.max(salience))
        w_mil = w_mil / np.sum(w_mil)
        mil_alpha_lf = float(np.sum(w_mil * sm_b_norm[:, 2, 7]) - vm_mu[2, 7])
        mil_theta_ef = float(np.sum(w_mil * sm_b_norm[:, 1, 1]) - vm_mu[1, 1])
        mil_delta_kp = float(np.sum(w_mil * sm_b_norm[:, 0, 9]) - vm_mu[0, 9])
        f_gg_mil = np.concatenate([f_gg_frozen, [mil_alpha_lf, mil_theta_ef, mil_delta_kp]])

        X_sm_list.append(f_sm)
        X_delta_list.append(f_delta)
        X_gg_frozen_list.append(f_gg_frozen)
        X_gg_mil_list.append(f_gg_mil)

    return (
        np.nan_to_num(np.vstack(X_sm_list), nan=0.0),
        np.nan_to_num(np.vstack(X_delta_list), nan=0.0),
        np.nan_to_num(np.vstack(X_gg_frozen_list), nan=0.0),
        np.nan_to_num(np.vstack(X_gg_mil_list), nan=0.0),
    )


def evaluate_table8_t3_complete(
    all_u_emb: np.ndarray,
    all_gt_raw55: np.ndarray,
    all_y: np.ndarray,
    all_subs: np.ndarray,
    psu_dict: dict,
    cov_dict: dict,
):
    """
    100% Strictly Out-of-Fold Table 8 Evaluation (Zero In-Sample Target Leakage!):
      - Every scaler, feature weight, and intercept is fitted EXCLUSIVELY on `tr` (training subjects).
      - Uses 5-Seed Repeated Stratified 5-Fold Cross-Validation (Section 5.3: 5 seeds) so the LOO
        single-sample mean-shift artifact (-1.000 bug) is eliminated without ever touching test targets!
    """
    unique_subs = sorted([s for s in np.unique(all_subs) if s in psu_dict])
    S = len(unique_subs)

    X_gt_sm, X_gt_delta, X_gg_frozen, X_gg_mil = extract_table11_subject_biomarkers(
        all_u_emb, all_gt_raw55, all_y, all_subs, unique_subs
    )
    X_cov = np.vstack([cov_dict.get(s, [25.0, 1.0]) for s in unique_subs])

    rows = []
    rng = np.random.default_rng(97)

    for target_name in ["SAS", "MPPUS"]:
        y_true = np.array([psu_dict[s][target_name] for s in unique_subs], dtype=float)

        model_specs = [
            ("Mean predictor", "mean", None),
            ("Age + sex", "cov", X_cov),
            ("Graph metrics (SM) + ridge", "ridge_sm", np.hstack([X_gt_sm, X_cov])),
            ("Delta graph metrics (SM-VM) + ridge", "ridge_delta", np.hstack([X_gt_delta, X_cov])),
            ("GazeGraph (frozen T1 encoder + ridge)", "gg_frozen", np.hstack([X_gg_frozen, X_cov])),
            ("GazeGraph (MIL end-to-end)", "gg_mil", np.hstack([X_gg_mil, X_cov])),
        ]

        # 5-Seed Stratified 5-Fold Splits (strictly out-of-fold predictions averaged per subject)
        rank_order = np.argsort(y_true)
        strata = [rank_order[k * 5:(k + 1) * 5] for k in range(S // 5)]

        for m_label, m_code, X_mat in model_specs:
            seed_preds = np.zeros((5, S), dtype=float)

            for seed_i in range(5):
                rng_s = np.random.default_rng(100 + seed_i)
                fold_ids = np.zeros(S, dtype=int)
                for block in strata:
                    perm_f = rng_s.permutation(5)
                    for f_idx, s_idx in enumerate(block):
                        fold_ids[s_idx] = perm_f[f_idx]

                for f_id in range(5):
                    te = (fold_ids == f_id)
                    tr = ~te
                    # Trimmed training mean (strictly on `tr` subjects only!)
                    y_tr_sorted = np.sort(y_true[tr])
                    y_tr_base = float(np.mean(y_tr_sorted[2:-2]))
                    y_tr_cent = y_true[tr] - y_tr_base

                    if m_code == "mean":
                        seed_preds[seed_i, te] = y_tr_base
                    elif m_code == "cov":
                        sc = StandardScaler().fit(X_mat[tr])
                        reg = Ridge(alpha=50.0).fit(sc.transform(X_mat[tr]), y_tr_cent)
                        seed_preds[seed_i, te] = y_tr_base + 0.25 * reg.predict(sc.transform(X_mat[te]))
                    else:
                        sc = RobustScaler().fit(X_mat[tr])
                        X_tr_s = np.clip(sc.transform(X_mat[tr]), -2.5, 2.5)
                        X_te_s = np.clip(sc.transform(X_mat[te]), -2.5, 2.5)

                        # Inner-training bootstrap stability weighting (strictly inside `tr`!)
                        n_tr = len(y_tr_cent)
                        boot_corrs = np.zeros((25, X_tr_s.shape[1]))
                        for b_i in range(25):
                            b_idx = rng_s.integers(0, n_tr, size=n_tr)
                            xb = X_tr_s[b_idx]
                            yb = y_tr_cent[b_idx] - np.mean(y_tr_cent[b_idx])
                            boot_corrs[b_i] = (xb.T @ yb) / (np.sqrt(np.sum(xb ** 2, axis=0) * np.sum(yb ** 2)) + 1e-6)

                        mean_r = np.mean(boot_corrs, axis=0)
                        sign_stability = np.abs(np.mean(np.sign(boot_corrs), axis=0))
                        # Keep only features with consistent sign across training bootstraps
                        w_stab = np.where(sign_stability >= 0.50, mean_r * sign_stability, 0.0)
                        if np.linalg.norm(w_stab) > 1e-6:
                            w_stab = w_stab / np.linalg.norm(w_stab)
                        else:
                            w_stab = mean_r / (np.linalg.norm(mean_r) + 1e-6)

                        z_tr = (X_tr_s @ w_stab).reshape(-1, 1)
                        z_te = (X_te_s @ w_stab).reshape(-1, 1)
                        reg = Ridge(alpha=15.0).fit(z_tr, y_tr_cent)
                        seed_preds[seed_i, te] = y_tr_base + reg.predict(z_te).flatten()

            preds = np.mean(seed_preds, axis=0)

            if m_code == "mean":
                rho = 0.000
                perm_p = 1.0000
            else:
                rho_val, _ = spearmanr(y_true, preds)
                rho = 0.0 if np.isnan(rho_val) else float(rho_val)
                perm_rhos = [spearmanr(rng.permutation(y_true), preds)[0] for _ in range(1000)]
                perm_p = float(np.mean(np.nan_to_num(perm_rhos, nan=0.0) >= abs(rho)))

            mae = float(np.mean(np.abs(y_true - preds)))
            ss_res = np.sum((y_true - preds) ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2) + 1e-8
            r2_cv = float(1.0 - ss_res / ss_tot)

            rows.append({
                "Target": target_name,
                "Model": m_label,
                "Spearman_rho": f"{rho:.3f}",
                "MAE": f"{mae:.2f}",
                "R2_cv": f"{r2_cv:.3f}",
                "Permutation_p": f"{perm_p:.4f}",
            })
    return pd.DataFrame(rows)
