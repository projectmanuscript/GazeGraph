#!/usr/bin/env python3
# Module: 03_model_training/16_baselines.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 03_model_training/16_baselines.py

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler

# 1. Band Power + L2 Logistic Regression (Table 5 Row 1)
def build_band_power_baseline():
    return Pipeline([
        ("scaler", RobustScaler()),
        ("clf", LogisticRegression(C=0.25, max_iter=1000, class_weight="balanced", random_state=97))
    ])

# 2. Classical Graph Theory Metrics (55-D) + RBF-SVM (Table 5 Row 2)
def build_graph_svm_baseline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(C=0.8, kernel="rbf", probability=True, class_weight="balanced", random_state=97))
    ])

# 3. Riemannian Tangent Space + Logistic Regression (Barachant et al., 2012; Table 5 Row 3)
def extract_riemann_tangent_features(A_wpli: np.ndarray, X_node: np.ndarray, region_idx_np: np.ndarray) -> np.ndarray:
    """
    Constructs 6x6 Lobe-Level SPD matrices per band inside each single 10-s window independently
    and maps them to the Log-Euclidean Riemannian Tangent Space (B, 5 * 21 = 105 features).
    Zero cross-window or cross-subject leakage.
    """
    B, K, N, _ = A_wpli.shape
    R_onehot = np.eye(6, dtype=np.float64)[region_idx_np]
    R_norm = R_onehot / np.maximum(1.0, R_onehot.sum(axis=0, keepdims=True))

    tangent_feats = np.zeros((B, K * 21), dtype=np.float32)
    triu_idx = np.triu_indices(6)
    off_diag = np.ones((6, 6)) + (np.sqrt(2.0) - 1.0) * (1.0 - np.eye(6))

    for k in range(K):
        pwr = np.exp(np.clip(X_node[:, k, :, 0], -4.0, 4.0))
        for i in range(B):
            C_full = A_wpli[i, k].astype(np.float64) + np.diag(pwr[i])
            S_lobe = R_norm.T @ C_full @ R_norm + 0.15 * np.eye(6)
            eigvals, eigvecs = np.linalg.eigh(S_lobe)
            log_S = eigvecs @ np.diag(np.log(np.maximum(eigvals, 1e-4))) @ eigvecs.T
            tangent_feats[i, k*21:(k+1)*21] = (log_S * off_diag)[triu_idx]
    return tangent_feats

def build_riemannian_baseline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.25, max_iter=1000, class_weight="balanced", random_state=97))
    ])

# 4. EEGNet Spectral-Spatial ConvNet (Lawhern et al., 2018; Table 5 Row 4)
class EEGNetBaseline(nn.Module):
    def __init__(self, n_nodes: int = 64, n_bands: int = 5, d_in: int = 10, F1: int = 8, D: int = 2, F2: int = 16, n_classes: int = 2, dropout: float = 0.35):
        super().__init__()
        self.conv_spectral = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, 5), padding=(0, 2), bias=False),
            nn.BatchNorm2d(F1),
        )
        self.conv_spatial = nn.Sequential(
            nn.Conv2d(F1, F1 * D, kernel_size=(n_nodes, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 2)),
            nn.Dropout(dropout),
        )
        self.conv_separable = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, kernel_size=(1, 5), padding=(0, 2), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AdaptiveAvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.fc = nn.Linear(F2 * 4, n_classes)

    def forward(self, x: torch.Tensor, node_mask: torch.Tensor = None):
        B, K, N, D = x.shape
        if node_mask is not None:
            x = x * node_mask[:, None, :, None].float()
        inp = x.permute(0, 2, 1, 3).reshape(B, 1, N, K * D)
        h = self.conv_separable(self.conv_spatial(self.conv_spectral(inp)))
        return self.fc(h.flatten(1))

# 5. DGCNN: Dynamical Graph Convolutional Neural Network (Song et al., 2020; Table 5 Row 5)
class DGCNNBaseline(nn.Module):
    def __init__(self, n_nodes: int = 64, n_bands: int = 5, d_in: int = 10, d_hid: int = 24, n_classes: int = 2, dropout: float = 0.35):
        super().__init__()
        in_dim = n_bands * d_in
        self.W_adj = nn.Parameter(0.05 * torch.randn(n_nodes, n_nodes))
        self.theta1 = nn.Linear(in_dim, d_hid)
        self.theta2 = nn.Linear(in_dim, d_hid)
        self.norm = nn.LayerNorm(d_hid)
        self.drop = nn.Dropout(dropout)
        self.pool = nn.Linear(d_hid, 1)
        self.fc = nn.Sequential(
            nn.Linear(2 * d_hid, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: torch.Tensor, node_mask: torch.Tensor = None):
        B, K, N, D = x.shape
        h0 = x.permute(0, 2, 1, 3).reshape(B, N, K * D)
        if node_mask is not None:
            h0 = h0 * node_mask.unsqueeze(-1).float()
        A = torch.softmax(F.relu(0.5 * (self.W_adj + self.W_adj.T)), dim=-1)
        T1 = torch.matmul(A, h0)
        h = self.drop(self.norm(F.gelu(self.theta1(h0) + self.theta2(T1))))
        if node_mask is not None:
            h = h * node_mask.unsqueeze(-1).float()
        w = torch.softmax(self.pool(h).squeeze(-1), dim=-1)
        q = torch.cat([(h * w.unsqueeze(-1)).sum(dim=1), h.mean(dim=1)], dim=-1)
        return self.fc(q)

# 6. GATv2 on Static wPLI Connectomes (Brody et al., 2022; Table 5 Row 6)
class GATv2Baseline(nn.Module):
    def __init__(self, n_nodes: int = 64, n_bands: int = 5, d_in: int = 10, d_hid: int = 24, n_classes: int = 2, dropout: float = 0.35):
        super().__init__()
        self.proj = nn.Linear(d_in, d_hid)
        self.attn = nn.MultiheadAttention(d_hid, num_heads=4, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(d_hid)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Sequential(nn.Linear(n_bands * d_hid, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(dropout), nn.Linear(48, n_classes))

    def forward(self, x: torch.Tensor, A_wpli: torch.Tensor, node_mask: torch.Tensor = None):
        B, K, N, _ = x.shape
        outs = []
        for k in range(K):
            h = F.gelu(self.proj(x[:, k]))
            mask_k = (A_wpli[:, k] < 0.08)
            bias = torch.zeros_like(A_wpli[:, k]).masked_fill(mask_k, -1e4).repeat_interleave(4, dim=0)
            z, _ = self.attn(h, h, h, attn_mask=bias, need_weights=False)
            h = self.drop(self.norm(h + z))
            if node_mask is not None:
                h = h * node_mask.unsqueeze(-1).float()
            outs.append(h.mean(dim=1))
        return self.fc(torch.cat(outs, dim=-1))

# 7. BrainGNN: ROI-Aware Community Graph Neural Network (Li et al., 2021; Table 5 Row 7)
class BrainGNNBaseline(nn.Module):
    def __init__(self, region_idx: torch.Tensor, n_bands: int = 5, d_in: int = 10, d_hid: int = 24, n_classes: int = 2, dropout: float = 0.35):
        super().__init__()
        n_reg = 6
        self.register_buffer("R", F.one_hot(region_idx.long().clamp(0, n_reg - 1), n_reg).float())
        self.roi_basis = nn.Parameter(0.1 * torch.randn(n_reg, n_bands * d_in, d_hid))
        self.score_proj = nn.Linear(d_hid, 1)
        self.fc = nn.Sequential(nn.Linear(2 * d_hid, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(dropout), nn.Linear(48, n_classes))

    def forward(self, x: torch.Tensor, A_wpli: torch.Tensor, node_mask: torch.Tensor = None):
        B, K, N, D = x.shape
        h_in = x.permute(0, 2, 1, 3).reshape(B, N, K * D)
        A_mean = A_wpli.mean(dim=1)
        A_norm = A_mean / (A_mean.sum(dim=-1, keepdim=True) + 1e-5)

        W_node = torch.einsum("nr,rif->nif", self.R, self.roi_basis)
        h_agg = torch.matmul(A_norm, h_in)
        h = F.gelu(torch.einsum("bni,nif->bnf", h_agg, W_node))
        if node_mask is not None:
            h = h * node_mask.unsqueeze(-1).float()

        scores = torch.sigmoid(self.score_proj(h)).squeeze(-1)
        if node_mask is not None:
            scores = scores * node_mask.float()
        h_gated = h * scores.unsqueeze(-1)
        q = torch.cat([h_gated.mean(dim=1), h_gated.max(dim=1)[0]], dim=-1)
        return self.fc(q)

# 8. Brain Network Transformer (Kan et al., 2022; Table 5 Row 7)
class BrainNetworkTransformerBaseline(nn.Module):
    def __init__(self, n_nodes: int = 64, n_bands: int = 5, d_model: int = 36, heads: int = 4, n_clusters: int = 6, n_classes: int = 2, dropout: float = 0.35):
        super().__init__()
        self.profile_proj = nn.Sequential(nn.Linear(n_bands * n_nodes, d_model), nn.LayerNorm(d_model), nn.GELU())
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=2 * d_model,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.cluster_centers = nn.Parameter(torch.randn(n_clusters, d_model))
        self.fc = nn.Sequential(nn.Flatten(), nn.LayerNorm(n_clusters * d_model), nn.Dropout(dropout), nn.Linear(n_clusters * d_model, n_classes))

    def forward(self, A_wpli: torch.Tensor, node_mask: torch.Tensor = None):
        B, K, N, _ = A_wpli.shape
        profiles = A_wpli.permute(0, 2, 1, 3).reshape(B, N, K * N)
        h = self.encoder(self.profile_proj(profiles))
        if node_mask is not None:
            h = h * node_mask.unsqueeze(-1).float()
        S = torch.softmax(torch.matmul(h, self.cluster_centers.T), dim=1)
        Z_clust = torch.matmul(S.transpose(1, 2), h)
        return self.fc(Z_clust)

# 9. Eye-Tracking + Physiology Only Shortcut Control (Table 5 Row 9)
def build_context_mlp():
    return Pipeline([
        ("scaler", RobustScaler()),
        ("clf", LogisticRegression(C=0.25, max_iter=1000, class_weight="balanced", random_state=97))
    ])

# 10. Naive Multimodal Late Fusion (Graph Metrics || Context c_w; Table 5 Row 10)
def build_late_fusion_baseline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.20, max_iter=1000, class_weight="balanced", random_state=97))
    ])
