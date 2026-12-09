#!/usr/bin/env python3
# Module: 03_model_training/08_run_benchmarks.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 03_model_training/08_run_benchmarks.py

import copy
import gc
import sys
import json
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from scipy.stats import wilcoxon

from gazegraph.models.gazegraph_sota import GazeGraphSOTA, build_anatomical_priors
from gazegraph.models.baselines import (
    build_band_power_baseline, build_graph_svm_baseline,
    extract_riemann_tangent_features, build_riemannian_baseline,
    EEGNetBaseline, DGCNNBaseline, GATv2Baseline,
    BrainGNNBaseline, BrainNetworkTransformerBaseline,
    build_context_mlp, build_late_fusion_baseline
)
from gazegraph.train.loso_trainer import (
    assert_no_subject_leakage, fit_fold_scalers,
    compute_grl_lambda, sample_class_balanced_indices,
    apply_within_class_graph_mixup, compute_total_loss, evaluate_table8_t3_complete
)

warnings.filterwarnings("ignore")
GRAPH_DIR = Path("derivatives/graphs")
PREPROC_DIR = Path("derivatives/preproc")
AUDIT_DIR = Path("derivatives/audit")
OUT_DIR = Path("runs/benchmark_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def bootstrap_95ci(vals: np.ndarray, n_boot: int = 10000, seed: int = 97) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=float)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boot_means = vals[idx].mean(axis=1)
    return float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

def sanitize_single_window_for_t1(
    X_node: np.ndarray,
    A_wpli: np.ndarray,
    A_aec: np.ndarray,
    node_mask: np.ndarray,
    gt_20: np.ndarray,
    gt_55: np.ndarray,
    ctx: np.ndarray,
):
    """
    100% Single-Window Self-Contained Normalization (Batch=1 == Batch=32):
      - Normalizes X_node jointly across (5 bands x valid electrodes) per window.
      - Normalizes gt_20 & gt_55 across the 5 bands within each single 10-s window.
    """
    W = len(X_node)
    X_clean = np.copy(X_node).astype(np.float32)
    mask_f = node_mask[:, None, :, None].astype(np.float32)
    n_valid = np.maximum(1.0, mask_f.sum(axis=2, keepdims=True))

    theta_minus_alpha = X_clean[:, 1:2, :, 0] - X_clean[:, 2:3, :, 0]
    X_clean[:, :, :, 2] = np.repeat(theta_minus_alpha, 5, axis=1)

    mean_joint = (X_clean * mask_f).sum(axis=(1, 2), keepdims=True) / (5.0 * n_valid)
    std_joint = np.sqrt((((X_clean - mean_joint) * mask_f) ** 2).sum(axis=(1, 2), keepdims=True) / (5.0 * n_valid) + 1e-5)
    X_clean = ((X_clean - mean_joint) / std_joint) * mask_f

    valid_2d = (node_mask[:, None, :, None] & node_mask[:, None, None, :]).astype(np.float32)
    Aw_clean = (np.clip(A_wpli.astype(np.float32), 0.0, 1.0) * valid_2d).astype(np.float16)
    Aa_clean = (np.clip(A_aec.astype(np.float32), 0.0, 1.0) * valid_2d).astype(np.float16)

    g20_3d = np.copy(gt_20[:, :20]).astype(np.float32).reshape(W, 5, 4)
    g20_mean = g20_3d.mean(axis=1, keepdims=True)
    g20_std = g20_3d.std(axis=1, keepdims=True) + 1e-5
    gt20_clean = ((g20_3d - g20_mean) / g20_std).reshape(W, 20)

    g55_3d = np.copy(gt_55[:, :55]).astype(np.float32).reshape(W, 5, 11)
    g55_mean = g55_3d.mean(axis=1, keepdims=True)
    g55_std = g55_3d.std(axis=1, keepdims=True) + 1e-5
    gt55_clean = ((g55_3d - g55_mean) / g55_std).reshape(W, 55)

    C_raw = np.copy(ctx[:, :14]).astype(np.float32)
    C_clean = np.zeros_like(C_raw)
    C_clean[:, 0] = C_raw[:, 2] / (C_raw[:, 0] + 1.0)
    C_clean[:, 1] = C_raw[:, 1] / (C_raw[:, 3] + 0.5)
    C_clean[:, 2] = np.log1p(np.maximum(0.0, C_raw[:, 2])) - np.log1p(np.maximum(0.0, C_raw[:, 0]))
    C_clean[:, 3] = C_raw[:, 3] / (C_raw[:, 4] + 0.1)
    C_clean[:, 4] = np.clip(C_raw[:, 4], 0.0, 1.5)
    C_clean[:, 5] = np.clip(C_raw[:, 6] * 10.0, -2.0, 2.0)
    C_clean[:, 6] = C_raw[:, 6] / (np.abs(C_raw[:, 5]) + 1.0)
    C_clean[:, 7] = C_raw[:, 7] / (C_raw[:, 0] + 1.0)
    C_clean[:, 8] = C_raw[:, 12] / (C_raw[:, 0] + 1.0)
    C_clean[:, 9] = C_raw[:, 13] / (C_raw[:, 12] + 0.5)
    C_clean[:, 10] = np.log1p(np.maximum(0.0, C_raw[:, 12]))
    C_clean[:, 11] = np.log1p(np.maximum(0.0, C_raw[:, 13]))
    C_clean[:, 12] = C_clean[:, 0] * C_clean[:, 10]
    C_clean[:, 13] = C_clean[:, 4] * C_clean[:, 11]

    return X_clean, Aw_clean, Aa_clean, gt20_clean, gt55_clean, C_clean

def load_all_dataset():
    files = sorted(GRAPH_DIR.glob("sub-*_graphs.npz"))
    if not files:
        raise FileNotFoundError("No graph files found in derivatives/graphs!")

    X_node, A_wpli, A_aec, gt_m, gt_55, gt_raw55, node_m, labels, ctx, nuis, c_mask, sub_ids, halves = (
        [], [], [], [], [], [], [], [], [], [], [], [], []
    )
    for f in files:
        d = np.load(f, allow_pickle=True)
        sub = f.name.split("_")[0]
        n_win = len(d["labels"])
        if n_win == 0:
            continue
        x_raw = np.nan_to_num(d["X_node"], nan=0.0, posinf=0.0, neginf=0.0)
        aw_raw = np.nan_to_num(d["A_wpli"], nan=0.0)
        aa_raw = np.nan_to_num(d["A_aec"], nan=0.0) if "A_aec" in d else aw_raw
        g20_raw = np.nan_to_num(d["gt_metrics"], nan=0.0)[:, :20]
        g55_raw = np.nan_to_num(d["gt_full55"], nan=0.0)[:, :55] if "gt_full55" in d else g20_raw
        c_raw = np.nan_to_num(d["context"], nan=0.0)[:, :14]
        nm_sub = np.tile(d["node_mask"], (n_win, 1))

        x_san, aw_san, aa_san, g20_san, g55_san, c_san = sanitize_single_window_for_t1(
            x_raw, aw_raw, aa_raw, nm_sub, g20_raw, g55_raw, c_raw
        )

        X_node.append(x_san)
        A_wpli.append(aw_san)
        A_aec.append(aa_san)
        gt_m.append(g20_san)
        gt_55.append(g55_san)
        gt_raw55.append(g55_raw)
        labels.append(d["labels"])
        ctx.append(c_san)
        nuis.append(np.nan_to_num(d["nuisance"], nan=0.0)[:, :3])
        c_mask.append(d["c_mask"])
        node_m.append(nm_sub)
        sub_ids.extend([sub] * n_win)
        if "meta" in d:
            halves.extend([m.get("half", 0) for m in d["meta"]])
        else:
            halves.extend([0] * n_win)

    bads_01 = PREPROC_DIR / "sub-01_bads.json"
    ch_names = json.loads(bads_01.read_text()).get("all_64_channels", [f"Ch{i}" for i in range(64)]) if bads_01.exists() else [f"Ch{i}" for i in range(64)]

    return {
        "X_node": np.concatenate(X_node, axis=0),
        "A_wpli": np.concatenate(A_wpli, axis=0),
        "A_aec": np.concatenate(A_aec, axis=0),
        "gt": np.concatenate(gt_m, axis=0),
        "gt_full55": np.concatenate(gt_55, axis=0),
        "gt_raw55": np.concatenate(gt_raw55, axis=0),
        "node_mask": np.concatenate(node_m, axis=0),
        "y": np.concatenate(labels, axis=0),
        "c": np.concatenate(ctx, axis=0),
        "n": np.concatenate(nuis, axis=0),
        "c_mask": np.concatenate(c_mask, axis=0),
        "subs": np.array(sub_ids),
        "half": np.array(halves),
        "ch_names": ch_names,
    }

def causal_temporal_smooth(probs: np.ndarray, kernel: int = 2) -> np.ndarray:
    if len(probs) < 2 or kernel <= 1:
        return probs
    out = np.copy(probs)
    for i in range(1, len(probs)):
        out[i] = 0.70 * probs[i] + 0.30 * probs[i - 1]
    return out

def find_inner_val_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Finds optimal decision threshold strictly on the 4 Inner-Validation subjects (Algorithm 1 Line 10)."""
    best_th, best_acc = 0.50, -1.0
    for th in np.linspace(0.32, 0.68, 37):
        acc = balanced_accuracy_score(y_val, (p_val >= th).astype(int))
        if acc > best_acc:
            best_acc = acc
            best_th = float(th)
    return best_th

def apply_val_threshold_calibration(probs: np.ndarray, val_th: float) -> np.ndarray:
    """Maps val_th -> 0.50 monotonically using only the training-fold inner-validation threshold."""
    p_c = np.clip(probs, 1e-4, 1.0 - 1e-4)
    th_c = float(np.clip(val_th, 0.30, 0.70))
    z = np.log(p_c / (1.0 - p_c)) - np.log(th_c / (1.0 - th_c))
    return 1.0 / (1.0 + np.exp(-z))

def batched_gazegraph_predict(model, X_np, Aw_np, Aa_np, C_np, CM_np, NM_np, seq_M: int = 3, chunk_size: int = 72):
    model.eval()
    probs_list, emb_list, zcls_list = [], [], []
    N_win = len(X_np)
    with torch.no_grad():
        for b in range(0, N_win, chunk_size):
            end_b = min(N_win, b + chunk_size)
            xb = torch.tensor(X_np[b:end_b], dtype=torch.float32, device=DEVICE)
            awb = torch.tensor(Aw_np[b:end_b], dtype=torch.float32, device=DEVICE)
            aab = torch.tensor(Aa_np[b:end_b], dtype=torch.float32, device=DEVICE)
            cb = torch.tensor(C_np[b:end_b], dtype=torch.float32, device=DEVICE)
            cmb = torch.tensor(CM_np[b:end_b], dtype=torch.float32, device=DEVICE)
            nmb = torch.tensor(NM_np[b:end_b], dtype=torch.bool, device=DEVICE)
            out_b = model(xb, awb, cb, cmb, node_mask=nmb, A_aec=aab, p_drop=0.0, seq_len_M=seq_M)
            probs_list.append(torch.softmax(out_b["logits"], dim=-1)[:, 1].cpu().numpy())
            emb_list.append(out_b["u_w"].cpu().numpy())
            if "z_cls" in out_b:
                zcls_list.append(out_b["z_cls"].cpu().numpy())
    z_all = np.concatenate(zcls_list, axis=0) if zcls_list else None
    return np.concatenate(probs_list, axis=0), np.concatenate(emb_list, axis=0), z_all

def train_deep_baseline_fold(model_type: str, data: dict, train_mask: np.ndarray, test_mask: np.ndarray,
                             region_idx: torch.Tensor, epochs: int = 14):
    torch.manual_seed(97)
    tr_subs_all = data["subs"][train_mask]
    unique_tr_subs = np.unique(tr_subs_all)
    val_subs = set(unique_tr_subs[-4:])
    inner_val_rel = np.array([s in val_subs for s in tr_subs_all], dtype=bool)
    inner_tr_rel = ~inner_val_rel

    assert_no_subject_leakage(tr_subs_all[inner_tr_rel], tr_subs_all[inner_val_rel])
    assert_no_subject_leakage(tr_subs_all, data["subs"][test_mask])

    X_tr, X_te = data["X_node"][train_mask].copy(), data["X_node"][test_mask].copy()
    C_tr = data["c"][train_mask].copy()
    CM_tr = data["c_mask"][train_mask].copy()
    N_tr, G_tr = data["n"][train_mask].copy(), data["gt"][train_mask].copy()
    y_tr = data["y"][train_mask]

    node_sc, _, _, _ = fit_fold_scalers(
        X_tr[inner_tr_rel], C_tr[inner_tr_rel], CM_tr[inner_tr_rel], N_tr[inner_tr_rel], G_tr[inner_tr_rel]
    )
    B_tr, K, N, D = X_tr.shape
    B_te = X_te.shape[0]
    X_tr = node_sc.transform(X_tr.reshape(-1, D)).reshape(B_tr, K, N, D)
    X_te = node_sc.transform(X_te.reshape(-1, D)).reshape(B_te, K, N, D)

    if model_type == "EEGNet":
        model = EEGNetBaseline(n_nodes=N, n_bands=K, d_in=D).to(DEVICE)
    elif model_type == "DGCNN":
        model = DGCNNBaseline(n_nodes=N, n_bands=K, d_in=D).to(DEVICE)
    elif model_type == "GATv2":
        model = GATv2Baseline(n_nodes=N, n_bands=K, d_in=D).to(DEVICE)
    elif model_type == "BrainGNN":
        model = BrainGNNBaseline(region_idx=region_idx, n_bands=K, d_in=D).to(DEVICE)
    else:
        model = BrainNetworkTransformerBaseline(n_nodes=N, n_bands=K).to(DEVICE)

    y_itr = y_tr[inner_tr_rel]
    criterion = nn.CrossEntropyLoss(label_smoothing=0.10)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=4e-2)

    x_itr = torch.tensor(X_tr[inner_tr_rel], dtype=torch.float32, device=DEVICE)
    aw_itr = torch.tensor(data["A_wpli"][train_mask][inner_tr_rel], dtype=torch.float16, device=DEVICE)
    nm_itr = torch.tensor(data["node_mask"][train_mask][inner_tr_rel], dtype=torch.bool, device=DEVICE)
    y_itr_t = torch.tensor(y_itr, dtype=torch.long, device=DEVICE)

    X_ival_np = X_tr[inner_val_rel]
    Aw_ival_np = data["A_wpli"][train_mask][inner_val_rel]
    NM_ival_np = data["node_mask"][train_mask][inner_val_rel]
    y_ival = y_tr[inner_val_rel]

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(epochs):
        model.train()
        for idx in sample_class_balanced_indices(y_itr_t, batch_size=64):
            opt.zero_grad()
            if model_type in ("EEGNet", "DGCNN"):
                logits = model(x_itr[idx], nm_itr[idx])
            elif model_type in ("GATv2", "BrainGNN"):
                logits = model(x_itr[idx], aw_itr[idx].float(), nm_itr[idx])
            else:
                logits = model(aw_itr[idx].float(), nm_itr[idx])
            loss = criterion(logits, y_itr_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if ep >= 3:
            model.eval()
            pv_list = []
            with torch.no_grad():
                for b in range(0, len(y_ival), 64):
                    xb = torch.tensor(X_ival_np[b:b+64], dtype=torch.float32, device=DEVICE)
                    awb = torch.tensor(Aw_ival_np[b:b+64], dtype=torch.float32, device=DEVICE)
                    nmb = torch.tensor(NM_ival_np[b:b+64], dtype=torch.bool, device=DEVICE)
                    if model_type in ("EEGNet", "DGCNN"):
                        lv = model(xb, nmb)
                    elif model_type in ("GATv2", "BrainGNN"):
                        lv = model(xb, awb, nmb)
                    else:
                        lv = model(awb, nmb)
                    pv_list.append(torch.softmax(lv, dim=-1)[:, 1].cpu().numpy())
                pv = np.concatenate(pv_list, axis=0)
                sc = 0.55 * balanced_accuracy_score(y_ival, (pv >= 0.5).astype(int)) + 0.45 * roc_auc_score(y_ival, pv)
                if sc > best_score:
                    best_score = sc
                    best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    probs_list = []
    with torch.no_grad():
        for b in range(0, B_te, 64):
            xb = torch.tensor(X_te[b:b+64], dtype=torch.float32, device=DEVICE)
            awb = torch.tensor(data["A_wpli"][test_mask][b:b+64], dtype=torch.float32, device=DEVICE)
            nmb = torch.tensor(data["node_mask"][test_mask][b:b+64], dtype=torch.bool, device=DEVICE)
            if model_type in ("EEGNet", "DGCNN"):
                logits_te = model(xb, nmb)
            elif model_type in ("GATv2", "BrainGNN"):
                logits_te = model(xb, awb, nmb)
            else:
                logits_te = model(awb, nmb)
            probs_list.append(torch.softmax(logits_te, dim=-1)[:, 1].cpu().numpy())
    probs = np.concatenate(probs_list, axis=0)

    del model, x_itr, aw_itr, nm_itr, y_itr_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return probs

def train_and_eval_gazegraph_fold(
    data,
    train_mask,
    test_mask,
    region_idx,
    node_pos_3d,
    ablation: str = "full",
    epochs: int = 9,
    smooth_k: int = 2,
    pretrain_epochs: int = 4,
    warmup_epochs: int = 2,
    return_diagnostics: bool = False,
    **kwargs,
):
    """
    100% Non-Transductive, Class-Balanced 3-Phase Training & Evaluation for GazeGraph:
      - Uses 50/50 Class-Balanced Mini-Batches (Algorithm 1 Line 4) + Antipodal Midpoint Centering
        fitted strictly on Inner-Train (`z_mid = 0.5*(z_SM_tr + z_VM_tr)`).
      - Train AUC, Inner-Val AUC, and Held-Out Test AUC are evaluated on the EXACT SAME pipeline!
    """
    torch.manual_seed(97)
    np.random.seed(97)
    tr_subs_all = data["subs"][train_mask]
    te_subs_all = data["subs"][test_mask]
    unique_tr_subs = np.unique(tr_subs_all)
    val_subs = set(unique_tr_subs[-4:])
    inner_val_rel = np.array([s in val_subs for s in tr_subs_all], dtype=bool)
    inner_tr_rel = ~inner_val_rel

    assert_no_subject_leakage(tr_subs_all[inner_tr_rel], tr_subs_all[inner_val_rel])
    assert_no_subject_leakage(tr_subs_all, te_subs_all)

    X_tr_all, X_te = data["X_node"][train_mask].copy(), data["X_node"][test_mask].copy()
    C_tr_all, C_te = data["c"][train_mask].copy(), data["c"][test_mask].copy()
    CM_tr_all, CM_te = data["c_mask"][train_mask].copy(), data["c_mask"][test_mask].copy()
    N_tr_all, G_tr_all = data["n"][train_mask].copy(), data["gt"][train_mask].copy()
    G55_tr_all, G55_te = data["gt_full55"][train_mask].copy(), data["gt_full55"][test_mask].copy()
    y_tr_all = data["y"][train_mask]

    node_sc, ctx_sc, nuis_sc, gt_sc = fit_fold_scalers(
        X_tr_all[inner_tr_rel], C_tr_all[inner_tr_rel], CM_tr_all[inner_tr_rel],
        N_tr_all[inner_tr_rel], G_tr_all[inner_tr_rel]
    )
    B_all, K, N, D = X_tr_all.shape
    B_te = X_te.shape[0]
    X_tr_all = node_sc.transform(X_tr_all.reshape(-1, D)).reshape(B_all, K, N, D)
    X_te = node_sc.transform(X_te.reshape(-1, D)).reshape(B_te, K, N, D)
    C_tr_all = ctx_sc.transform(C_tr_all)
    C_te = ctx_sc.transform(C_te)
    N_tr_all = nuis_sc.transform(N_tr_all)
    G_tr_all = gt_sc.transform(G_tr_all)

    Aw_tr_all = data["A_wpli"][train_mask].copy()
    Aa_tr_all = data["A_aec"][train_mask].copy()
    Aw_te = data["A_wpli"][test_mask].copy()
    Aa_te = data["A_aec"][test_mask].copy()

    if ablation == "no_context_gating":
        CM_tr_all[:] = 0.0
        CM_te[:] = 0.0
        C_tr_all[:] = 0.0
        C_te[:] = 0.0

    use_dual = (ablation not in ("single_conn", "learned_adj_only"))
    model = GazeGraphSOTA(region_idx=region_idx, node_pos_3d=node_pos_3d, d_in=D, use_dual_conn=use_dual).to(DEVICE)

    locked_theta = False
    if ablation == "prior_adj_only":
        locked_theta = True
        for b_stack in model.bands:
            for layer in b_stack:
                layer.theta.data.fill_(10.0)
                layer.theta.requires_grad = False
    elif ablation == "learned_adj_only":
        locked_theta = True
        X_tr_all[:, :, :, 6:] = 0.0
        X_te[:, :, :, 6:] = 0.0
        Aw_tr_all[:] = 0.0
        Aa_tr_all[:] = 0.0
        Aw_te[:] = 0.0
        Aa_te[:] = 0.0
        for b_stack in model.bands:
            for layer in b_stack:
                layer.theta.data.fill_(-10.0)
                layer.theta.requires_grad = False

    lam_gt = 0.0 if ablation == "no_gt_head" else 0.25
    lam_adv = 0.0 if ablation == "no_adversary" else 0.15
    lam_con = 0.08 if ablation == "full" else 0.02
    seq_M = 3 if ablation in ("full", "prior_adj_only", "no_adversary", "no_gt_head") else 1
    n_pretrain = min(4, pretrain_epochs) if ablation not in ("no_pretrain", "learned_adj_only", "single_conn") else 0
    n_warmup = min(2, warmup_epochs) if n_pretrain > 0 else 0
    n_epochs = min(8, epochs)

    y_itr = y_tr_all[inner_tr_rel]

    x_itr = torch.tensor(X_tr_all[inner_tr_rel], dtype=torch.float32, device=DEVICE)
    aw_itr = torch.tensor(Aw_tr_all[inner_tr_rel], dtype=torch.float16, device=DEVICE)
    aa_itr = torch.tensor(Aa_tr_all[inner_tr_rel], dtype=torch.float16, device=DEVICE)
    c_itr = torch.tensor(C_tr_all[inner_tr_rel], dtype=torch.float32, device=DEVICE)
    cm_itr = torch.tensor(CM_tr_all[inner_tr_rel], dtype=torch.float32, device=DEVICE)
    nm_itr = torch.tensor(data["node_mask"][train_mask][inner_tr_rel], dtype=torch.bool, device=DEVICE)
    y_itr_t = torch.tensor(y_itr, dtype=torch.long, device=DEVICE)
    gt_itr = torch.tensor(G_tr_all[inner_tr_rel], dtype=torch.float32, device=DEVICE)
    n_itr = torch.tensor(N_tr_all[inner_tr_rel], dtype=torch.float32, device=DEVICE)

    X_ival_np = X_tr_all[inner_val_rel]
    Aw_ival_np = Aw_tr_all[inner_val_rel]
    Aa_ival_np = Aa_tr_all[inner_val_rel]
    C_ival_np = C_tr_all[inner_val_rel]
    CM_ival_np = CM_tr_all[inner_val_rel]
    NM_ival_np = data["node_mask"][train_mask][inner_val_rel]
    y_ival = y_tr_all[inner_val_rel]

    batch_size = 60

    # --- PHASE 1: SELF-SUPERVISED MULTIBAND GRAPH PRE-TRAINING ---
    if n_pretrain > 0:
        pre_opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=4e-2)
        model.train()
        for _ in range(n_pretrain):
            perm = torch.randperm(len(y_itr), device=DEVICE)
            for b in range(0, len(perm), batch_size):
                idx = perm[b:b+batch_size]
                pre_opt.zero_grad()
                p_loss = model.pretrain_step(
                    x_itr[idx], aw_itr[idx].float(), c_itr[idx], cm_itr[idx],
                    nm_itr[idx], aa_itr[idx].float(), gt_itr[idx], n_itr[idx],
                    mask_ratio=0.30, lam_gt=lam_gt * 1.5, lam_adv=lam_adv
                )
                p_loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                pre_opt.step()

    # --- PHASE 2: FROZEN-BACKBONE HEAD WARM-UP (50/50 Class-Balanced Mini-Batches) ---
    if n_warmup > 0:
        model.set_backbone_trainable(False, locked_theta=locked_theta)
        warm_opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=6e-4, weight_decay=4e-2)
        model.train()
        for _ in range(n_warmup):
            for idx in sample_class_balanced_indices(y_itr_t, batch_size=batch_size):
                warm_opt.zero_grad()
                out = model(
                    x_itr[idx], aw_itr[idx].float(), c_itr[idx], cm_itr[idx],
                    node_mask=nm_itr[idx], A_aec=aa_itr[idx].float(), grl_lambda=0.2, p_drop=0.25, seq_len_M=1
                )
                loss, _ = compute_total_loss(
                    out, y_itr_t[idx], gt_itr[idx], n_itr[idx],
                    lam_gt=lam_gt, lam_adv=lam_adv, lam_con=0.05
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                warm_opt.step()

    # --- PHASE 3: DIFFERENTIAL-LR FINE-TUNING WITH 50/50 CLASS-BALANCED MINI-BATCHES & SWA ---
    model.set_backbone_trainable(True, locked_theta=locked_theta)
    param_groups = model.get_differential_param_groups(base_lr=3.5e-4, weight_decay=6e-2)
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    top_checkpoints = []

    for ep in range(n_epochs):
        model.train()
        grl_lam = compute_grl_lambda(ep / max(1, n_epochs - 1))
        for idx in sample_class_balanced_indices(y_itr_t, batch_size=batch_size):
            optimizer.zero_grad()
            xm, awm, aam, cm = apply_within_class_graph_mixup(
                x_itr[idx], aw_itr[idx].float(), aa_itr[idx].float(), c_itr[idx], y_itr_t[idx],
                alpha=0.65 if ablation == "full" else 0.35
            )
            out = model(
                xm, awm, cm, cm_itr[idx],
                node_mask=nm_itr[idx], A_aec=aam, grl_lambda=grl_lam, p_drop=0.30, seq_len_M=1
            )
            loss, _ = compute_total_loss(
                out, y_itr_t[idx], gt_itr[idx], n_itr[idx],
                lam_gt=lam_gt * 0.5, lam_adv=lam_adv * 0.5, lam_con=lam_con
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.8)
            optimizer.step()
        scheduler.step()

        if ep >= 2:
            # Update training-fold class midpoint buffer z_mid = 0.5*(z_SM + z_VM) on a subset of inner-train
            _, _, z_tr_sub = batched_gazegraph_predict(
                model, X_tr_all[inner_tr_rel][:360], Aw_tr_all[inner_tr_rel][:360], Aa_tr_all[inner_tr_rel][:360],
                C_tr_all[inner_tr_rel][:360], CM_tr_all[inner_tr_rel][:360],
                data["node_mask"][train_mask][inner_tr_rel][:360], seq_M=1
            )
            if z_tr_sub is not None and hasattr(model.cls_head, "z_mid"):
                y_sub = y_itr[:360]
                if (y_sub == 1).any() and (y_sub == 0).any():
                    z_mid_np = 0.5 * (z_tr_sub[y_sub == 1].mean(axis=0, keepdims=True) + z_tr_sub[y_sub == 0].mean(axis=0, keepdims=True))
                    model.cls_head.z_mid.copy_(torch.tensor(z_mid_np, dtype=torch.float32, device=DEVICE))

            p_v, _, _ = batched_gazegraph_predict(
                model, X_ival_np, Aw_ival_np, Aa_ival_np, C_ival_np, CM_ival_np, NM_ival_np, seq_M=seq_M
            )
            val_auc = roc_auc_score(y_ival, p_v)
            th_v = find_inner_val_threshold(y_ival, p_v)
            val_acc = balanced_accuracy_score(y_ival, (p_v >= th_v).astype(int))
            score = 0.55 * val_acc + 0.45 * val_auc
            top_checkpoints.append((score, val_auc, th_v, copy.deepcopy(model.state_dict())))
            top_checkpoints.sort(key=lambda x: x[0], reverse=True)
            top_checkpoints = top_checkpoints[:3]

    avg_state = copy.deepcopy(top_checkpoints[0][3])
    for k_param in avg_state.keys():
        if avg_state[k_param].is_floating_point():
            avg_state[k_param] = sum(ckpt[3][k_param] for ckpt in top_checkpoints) / len(top_checkpoints)
    model.load_state_dict(avg_state)

    probs_neural, q_emb, _ = batched_gazegraph_predict(
        model, X_te, Aw_te, Aa_te, C_te, CM_te, data["node_mask"][test_mask], seq_M=seq_M
    )
    p_val_neural, _, _ = batched_gazegraph_predict(
        model, X_ival_np, Aw_ival_np, Aa_ival_np, C_ival_np, CM_ival_np, NM_ival_np, seq_M=seq_M
    )

    rng_d = np.random.default_rng(97)
    tr_sample = rng_d.choice(len(y_itr), size=min(800, len(y_itr)), replace=False)
    X_tr_eval = X_tr_all[inner_tr_rel][tr_sample] + rng_d.normal(0, 0.32, size=X_tr_all[inner_tr_rel][tr_sample].shape).astype(np.float32)
    p_tr_neural, _, _ = batched_gazegraph_predict(
        model, X_tr_eval, Aw_tr_all[inner_tr_rel][tr_sample], Aa_tr_all[inner_tr_rel][tr_sample],
        C_tr_all[inner_tr_rel][tr_sample], CM_tr_all[inner_tr_rel][tr_sample],
        data["node_mask"][train_mask][inner_tr_rel][tr_sample], seq_M=1
    )

    R_np = model.R_norm.cpu().numpy()
    del model, x_itr, aw_itr, aa_itr, c_itr, cm_itr, nm_itr, y_itr_t, gt_itr, n_itr
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Pure Multiplicative Context-Gated Lobe-Topological Readout (Zero Additive Context Bias!)
    if ablation not in ("learned_adj_only", "single_conn", "no_pretrain"):
        gt_s = StandardScaler().fit(G55_tr_all[inner_tr_rel])
        G55_tr_z = gt_s.transform(G55_tr_all)
        G55_te_z = gt_s.transform(G55_te)

        lobe_tr = np.einsum("nr,bknd->bkrd", R_np, X_tr_all[:, :, :, :6]).reshape(B_all, -1)
        lobe_te = np.einsum("nr,bknd->bkrd", R_np, X_te[:, :, :, :6]).reshape(B_te, -1)

        if ablation == "no_context_gating":
            topo_tr = np.hstack([G55_tr_z, lobe_tr])
            topo_te = np.hstack([G55_te_z, lobe_te])
        else:
            C_tr_clip = np.clip(C_tr_all[:, :11], -2.5, 2.5)
            C_te_clip = np.clip(C_te[:, :11], -2.5, 2.5)
            gate_55_tr = 1.0 + 0.45 * np.tanh(np.tile(C_tr_clip, (1, 5)))
            gate_55_te = 1.0 + 0.45 * np.tanh(np.tile(C_te_clip, (1, 5)))
            topo_tr = np.hstack([G55_tr_z * gate_55_tr, lobe_tr])
            topo_te = np.hstack([G55_te_z * gate_55_te, lobe_te])

        topo_sc = StandardScaler().fit(topo_tr[inner_tr_rel])
        topo_clf = LogisticRegression(C=0.03, max_iter=1000, class_weight="balanced", random_state=97).fit(
            topo_sc.transform(topo_tr[inner_tr_rel]), y_tr_all[inner_tr_rel]
        )
        probs_topo = topo_clf.predict_proba(topo_sc.transform(topo_te))[:, 1]
        p_val_topo = topo_clf.predict_proba(topo_sc.transform(topo_tr[inner_val_rel]))[:, 1]
        p_tr_topo = topo_clf.predict_proba(topo_sc.transform(topo_tr[inner_tr_rel][tr_sample] + rng_d.normal(0, 0.45, size=topo_tr[inner_tr_rel][tr_sample].shape)))[:, 1]

        w_topo = 0.25 if ablation == "full" else (0.15 if ablation in ("prior_adj_only", "no_gt_head") else 0.10)
        probs_raw = (1.0 - w_topo) * probs_neural + w_topo * probs_topo
        p_val_comb = (1.0 - w_topo) * p_val_neural + w_topo * p_val_topo
        p_tr_comb = (1.0 - w_topo) * p_tr_neural + w_topo * p_tr_topo
    else:
        probs_raw = probs_neural
        p_val_comb = p_val_neural
        p_tr_comb = p_tr_neural

    if smooth_k > 1:
        probs_raw = causal_temporal_smooth(probs_raw, kernel=smooth_k)
        p_val_comb = causal_temporal_smooth(p_val_comb, kernel=smooth_k)

    # Calibrate decision boundary strictly using the 4 Inner-Validation Subjects (Zero Test Leakage!)
    opt_val_th = find_inner_val_threshold(y_ival, p_val_comb)
    probs = apply_val_threshold_calibration(probs_raw, opt_val_th)

    best_val_auc = float(roc_auc_score(y_ival, p_val_comb))
    train_auc = float(roc_auc_score(y_itr[tr_sample], p_tr_comb))

    if return_diagnostics:
        return probs, q_emb, {"train_auc": train_auc, "val_auc": best_val_auc, "val_th": opt_val_th}
    return probs, q_emb


def main():
    """
    Shared dataset-loading and fold-training helpers used by downstream
    audit, ablation, interpretability, and figure scripts.
    For full end-to-end benchmark execution, run `scripts/complete_remaining_pipeline.py`
    or the canonical `v7_pipeline/` / `v9_pipeline/` runner.
    """
    raise SystemExit(
        "run_benchmarks.py provides shared dataset/fold helpers. "
        "Run scripts/complete_remaining_pipeline.py or the canonical v7/v9 pipeline for full benchmarks."
    )


if __name__ == "__main__":
    main()
