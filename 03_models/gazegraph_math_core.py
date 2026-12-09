#!/usr/bin/env python3
# Module: 03_model_training/05_gazegraph_math_core.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 03_model_training/05_gazegraph_math_core.py

import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class GradientReversalFn(torch.autograd.Function):
    """Exact Autograd Gradient Reversal Layer (Ganin et al.) for Nuisance-Invariant Embeddings."""
    @staticmethod
    def forward(ctx, x, alpha: float):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return GradientReversalFn.apply(x, alpha)


def build_causal_sequences(U_win: torch.Tensor, subs: np.ndarray, y: np.ndarray = None, M: int = 6) -> torch.Tensor:
    """
    Builds causal window sequence tensor [u_{t-M+1}, ..., u_t] of shape (N_win, M, D)
    strictly within each contiguous (subject, condition) segment boundary.
    Guarantees zero temporal bleeding across subjects or across SM/VM segments.
    """
    N_win, D = U_win.shape
    if M <= 1:
        return U_win.unsqueeze(1)
    out = torch.zeros((N_win, M, D), dtype=U_win.dtype, device=U_win.device)
    seg_starts = [0]
    for i in range(1, N_win):
        if subs[i] != subs[i - 1] or (y is not None and y[i] != y[i - 1]):
            seg_starts.append(i)
    seg_starts.append(N_win)

    for s_i in range(len(seg_starts) - 1):
        start, end = seg_starts[s_i], seg_starts[s_i + 1]
        for t in range(start, end):
            hist_idx = [max(start, t - M + 1 + k) for k in range(M)]
            out[t] = U_win[hist_idx]
    return out


class MaskedChebGraphConv(nn.Module):
    """
    2nd-Order Chebyshev Spectral Graph Convolution on the Node-Masked Normalized Laplacian:
      L_tilde = (I_N - D^{-1/2} A_eff D^{-1/2}) * (m_v m_v^T)
      T_0(L) X = X,  T_1(L) X = L_tilde X,  T_2(L) X = 2 L_tilde T_1(L) X - T_0(L) X
    Strictly isolates PyPREP bad channels (m_v = 0) before, during, and after message passing.
    """
    def __init__(self, d_in: int, d_out: int, K_order: int = 2):
        super().__init__()
        self.K_order = K_order
        self.lins = nn.ModuleList([nn.Linear(d_in, d_out, bias=False) for _ in range(K_order + 1)])
        self.norm = nn.LayerNorm(d_out)

    def forward(self, X: torch.Tensor, A_eff: torch.Tensor, m_v_4d: torch.Tensor, m_edge: torch.Tensor) -> torch.Tensor:
        X = X * m_v_4d
        A_clean = A_eff * m_edge
        deg = A_clean.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        inv_sqrt_deg = torch.rsqrt(deg) * m_v_4d
        S_norm = inv_sqrt_deg * A_clean * inv_sqrt_deg.transpose(-1, -2)
        eye_N = torch.eye(X.shape[2], device=X.device)[None, None, :, :] * m_edge
        L_tilde = (eye_N - S_norm) * m_edge

        T_0 = X
        out = self.lins[0](T_0) * m_v_4d
        if self.K_order >= 1:
            T_1 = torch.matmul(L_tilde, X) * m_v_4d
            out = out + self.lins[1](T_1) * m_v_4d
        if self.K_order >= 2:
            T_2 = (2.0 * torch.matmul(L_tilde, T_1) - T_0) * m_v_4d
            out = out + self.lins[2](T_2) * m_v_4d

        out = self.norm(out + X) * m_v_4d
        return F.gelu(out) * m_v_4d


class GazeGraph(nn.Module):
    """
    Mathematically Verified GazeGraph Architecture (Frozen Model Name, No QLoRA/DoRA).
    """
    def __init__(
        self,
        region_idx: torch.Tensor,
        node_pos_3d: torch.Tensor,
        d_in: int = 12,
        d_ctx: int = 14,
        d_nuis: int = 3,
        d_riem: int = 0,
        d_model: int = 48,
        n_bands: int = 5,
        n_regions: int = 6,
    ):
        super().__init__()
        self.register_buffer("region_idx", region_idx.long())
        self.register_buffer("node_pos_3d", node_pos_3d.float())
        R_onehot = F.one_hot(region_idx.long(), num_classes=n_regions).float()
        self.register_buffer("R_onehot", R_onehot)  # (N, 6)
        dist_sq = torch.cdist(node_pos_3d.float(), node_pos_3d.float(), p=2.0) ** 2
        self.register_buffer("dist_sq", dist_sq)    # (N, N)

        self.d_in = d_in
        self.d_model = d_model
        self.n_bands = n_bands
        self.n_regions = n_regions
        self.d_riem = d_riem

        # 1. Masked Spectral-Node + 3D Coordinate Encoder
        self.node_proj = nn.Sequential(
            nn.Linear(d_in + 3, d_model, bias=False),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model, bias=False),
            nn.LayerNorm(d_model),
        )
        self.band_emb = nn.Parameter(torch.randn(1, n_bands, 1, d_model) * 0.02)

        # Self-Supervised Masked Node Feature Reconstruction Head
        self.ssl_recon_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_in),
        )

        # 2. Symmetric Spatial-Metric Adjacency Parameters
        self.W_metric = nn.Linear(d_model, d_model // 2, bias=False)
        self.dist_decay = nn.Parameter(torch.ones(n_bands, 1, 1) * 0.5)
        self.logit_alpha_conn = nn.Parameter(torch.zeros(n_bands, 1, 1))
        self.logit_lambda_prior = nn.Parameter(torch.ones(n_bands, 1, 1))

        # 3. Modality-Decoupled Context Encoder with Learnable Null Token
        self.et_encoder = nn.Sequential(
            nn.Linear(6, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
        )
        self.et_null_token = nn.Parameter(torch.zeros(1, d_model // 2))
        self.phys_encoder = nn.Sequential(
            nn.Linear(max(1, d_ctx - 6), d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
        )
        self.ctx_fusion = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.region_gate_head = nn.Linear(d_model, n_bands * n_regions * n_regions)

        # 4. Two-Layer 2nd-Order Chebyshev Spectral Graph Filtering
        self.cheb1 = MaskedChebGraphConv(d_model, d_model, K_order=2)
        self.cheb2 = MaskedChebGraphConv(d_model, d_model, K_order=2)

        # 5. Cross-Band Spectral Transformer
        self.band_transformer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=0.10,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        if d_riem > 0:
            self.riem_proj = nn.Sequential(
                nn.Linear(d_riem, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
        else:
            self.riem_proj = None

        # 6. Causal Temporal Context Sequence Module
        self.temporal_gru = nn.GRU(input_size=d_model, hidden_size=d_model, num_layers=1, batch_first=True)
        self.temporal_gate = nn.Linear(d_model * 2, d_model)
        self.emb_norm = nn.LayerNorm(d_model)

        # 7. Multi-Task Heads
        self.classifier = nn.Linear(d_model, 1)
        self.gt_aux_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 55),
        )
        self.nuis_adv_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_nuis),
        )

    def encode_single_windows(
        self,
        X_node: torch.Tensor,
        A_wpli: torch.Tensor,
        A_aec: torch.Tensor,
        c: torch.Tensor,
        c_mask: torch.Tensor,
        node_mask: torch.Tensor,
        riem_feat: torch.Tensor = None,
        ablation: str = "full",
    ):
        B, K, N, D = X_node.shape
        m_v = node_mask.float()
        m_v_4d = m_v[:, None, :, None]
        m_edge = m_v[:, None, :, None] * m_v[:, None, None, :]
        eye_N = torch.eye(N, device=X_node.device)[None, None, :, :]

        pos_exp = self.node_pos_3d[None, None, :, :].expand(B, K, N, 3)
        x_cat = torch.cat([X_node * m_v_4d, pos_exp * m_v_4d], dim=-1)
        H0 = (self.node_proj(x_cat) + self.band_emb) * m_v_4d

        Aw_sym = 0.5 * (A_wpli.float() + A_wpli.float().transpose(-1, -2)) * (1.0 - eye_N)
        Aa_sym = 0.5 * (A_aec.float() + A_aec.float().transpose(-1, -2)) * (1.0 - eye_N)

        if ablation == "single_conn":
            A_prior = Aw_sym
        else:
            alpha_c = torch.sigmoid(self.logit_alpha_conn)[None, :, :, :]
            A_prior = alpha_c * Aw_sym + (1.0 - alpha_c) * Aa_sym

        Q = self.W_metric(H0) * m_v_4d
        gram_scores = torch.matmul(Q, Q.transpose(-1, -2)) / math.sqrt(max(1, Q.shape[-1]))
        gram_scores = gram_scores - F.softplus(self.dist_decay)[None, :, :, :] * self.dist_sq[None, None, :, :]
        A_learn = torch.sigmoid(gram_scores) * (1.0 - eye_N) * m_edge

        if ablation == "prior_adj_only":
            A_comb = A_prior * m_edge
        elif ablation == "learned_adj_only":
            A_comb = A_learn
        else:
            lam = torch.sigmoid(self.logit_lambda_prior)[None, :, :, :]
            A_comb = (lam * A_prior + (1.0 - lam) * A_learn) * m_edge

        m_et = c_mask[:, 0:1].float() if c_mask.ndim > 1 else c_mask[:, None].float()
        c_et_safe = c[:, :6] * m_et
        et_emb = self.et_encoder(c_et_safe)
        et_masked = m_et * et_emb + (1.0 - m_et) * self.et_null_token.expand(B, -1)
        phys_emb = self.phys_encoder(c[:, 6:])
        z_ctx = self.ctx_fusion(torch.cat([et_masked, phys_emb], dim=-1))

        if ablation == "no_context_gating":
            G_sym = torch.ones((B, K, self.n_regions, self.n_regions), device=X_node.device)
        else:
            G_raw = self.region_gate_head(z_ctx).view(B, K, self.n_regions, self.n_regions)
            G_sym = torch.sigmoid(0.5 * (G_raw + G_raw.transpose(-1, -2)))

        G_node = torch.einsum("ir,bkrs,js->bkij", self.R_onehot, G_sym, self.R_onehot)
        A_eff = A_comb * G_node * m_edge
        A_eff = 0.5 * (A_eff + A_eff.transpose(-1, -2))

        H1 = self.cheb1(H0, A_eff, m_v_4d, m_edge)
        H2 = self.cheb2(H1, A_eff, m_v_4d, m_edge)

        active_R = self.R_onehot[None, None, :, :] * m_v_4d
        reg_counts = active_R.sum(dim=2, keepdim=False).clamp(min=1.0)
        H_reg = torch.einsum("bknd,bknr->bkrd", H2, active_R) / reg_counts.unsqueeze(-1)
        H_band = H_reg.mean(dim=2)

        U_bands = self.band_transformer(H_band)
        u_win = U_bands.mean(dim=1)

        if ablation != "no_context_gating":
            u_win = u_win + 0.25 * z_ctx

        if self.riem_proj is not None and riem_feat is not None and ablation == "full":
            u_win = u_win + 0.35 * self.riem_proj(riem_feat)

        return u_win, H2, G_sym, A_eff

    def forward(
        self,
        X_node: torch.Tensor,
        A_wpli: torch.Tensor,
        A_aec: torch.Tensor,
        c: torch.Tensor,
        c_mask: torch.Tensor,
        node_mask: torch.Tensor,
        riem_feat: torch.Tensor = None,
        subs: np.ndarray = None,
        y_seg: np.ndarray = None,
        M_temporal: int = 1,
        ablation: str = "full",
        grl_alpha: float = 1.0,
    ):
        u_win, H2, G_sym, A_eff = self.encode_single_windows(
            X_node, A_wpli, A_aec, c, c_mask, node_mask, riem_feat=riem_feat, ablation=ablation
        )

        if M_temporal > 1 and subs is not None:
            u_seq_in = build_causal_sequences(u_win, subs, y_seg, M=M_temporal)
            gru_out, _ = self.temporal_gru(u_seq_in)
            u_temporal = gru_out[:, -1, :]
            g_t = torch.sigmoid(self.temporal_gate(torch.cat([u_win, u_temporal], dim=-1)))
            u_final = self.emb_norm(g_t * u_temporal + (1.0 - g_t) * u_win)
        else:
            u_final = self.emb_norm(u_win)

        logit = self.classifier(u_final).squeeze(-1)
        gt_pred = self.gt_aux_head(u_final)
        nuis_pred = self.nuis_adv_head(grad_reverse(u_final, grl_alpha))

        return {
            "logit": logit,
            "emb": u_final,
            "H_node": H2,
            "gt_pred": gt_pred,
            "nuis_pred": nuis_pred,
            "gate_6x6": G_sym.mean(dim=1),
            "gate_5x6x6": G_sym,
            "A_eff": A_eff,
        }


def run_mathematical_invariance_unit_tests():
    set_all_seeds(0)
    region_idx = torch.arange(64) % 6
    node_pos = torch.randn(64, 3)
    model = GazeGraph(region_idx, node_pos, d_in=12, d_ctx=14, d_nuis=3, d_model=48)
    model.eval()

    B = 10
    X = torch.randn(B, 5, 64, 12)
    Aw = torch.rand(B, 5, 64, 64)
    Aa = torch.rand(B, 5, 64, 64)
    c = torch.randn(B, 14)
    c_mask = torch.ones(B, 1)
    c_mask[0, 0] = 0.0
    node_mask = torch.ones(B, 64, dtype=torch.bool)
    node_mask[:, :6] = False
    subs = np.array(["sub-01"] * 5 + ["sub-02"] * 5)
    y_seg = np.array([1, 1, 1, 0, 0, 1, 1, 0, 0, 0])

    out1 = model(X, Aw, Aa, c, c_mask, node_mask, subs=subs, y_seg=y_seg, M_temporal=6)
    assert torch.allclose(out1["gate_5x6x6"], out1["gate_5x6x6"].transpose(-1, -2), atol=1e-7), "6x6 Gate asymmetry!"
    assert torch.allclose(out1["A_eff"], out1["A_eff"].transpose(-1, -2), atol=1e-7), "A_eff asymmetry!"

    X_bad = X.clone()
    X_bad[:, :, :6, :] = 1e6
    Aw_bad = Aw.clone()
    Aw_bad[:, :, :6, :] = 1e6
    Aw_bad[:, :, :, :6] = 1e6
    out2 = model(X_bad, Aw_bad, Aa, c, c_mask, node_mask, subs=subs, y_seg=y_seg, M_temporal=6)
    bad_leak = torch.max(torch.abs(out1["logit"] - out2["logit"])).item()
    assert bad_leak < 1e-6, f"Bad channel leaked into output: {bad_leak}"

    c_bad = c.clone()
    c_bad[0, :6] = -1e6
    out3 = model(X, Aw, Aa, c_bad, c_mask, node_mask, subs=subs, y_seg=y_seg, M_temporal=1)
    out1_m1 = model(X, Aw, Aa, c, c_mask, node_mask, subs=subs, y_seg=y_seg, M_temporal=1)
    et_leak = torch.abs(out1_m1["logit"][0] - out3["logit"][0]).item()
    assert et_leak < 1e-6, f"Masked ET leaked into output: {et_leak}"

    print(
        f"[MATHEMATICAL ARCHITECTURE VERIFIED] "
        f"Chebyshev K=2 Spectral Filter | 6x6 Gate & 64x64 Adjacency Symmetry: EXACT | "
        f"Bad-Channel Leak: {bad_leak:.2e} | Invalid-ET Leak: {et_leak:.2e}"
    )


def train_and_eval_gazegraph_rigorous_fold(
    data: dict,
    tr_m: np.ndarray,
    te_m: np.ndarray,
    region_idx: torch.Tensor,
    node_pos_3d: torch.Tensor,
    riemann_all: np.ndarray = None,
    ablation: str = "full",
    M_temporal: int = 3,
    epochs: int = 8,
    pretrain_epochs: int = 2,
    seed: int = 0,
):
    set_all_seeds(seed)
    device = region_idx.device

    X_tr_raw = data["X_node"][tr_m].astype(np.float32)
    X_te_raw = data["X_node"][te_m].astype(np.float32)
    nm_tr = data["node_mask"][tr_m]
    nm_te = data["node_mask"][te_m]

    active_x = X_tr_raw.transpose(0, 2, 1, 3)[nm_tr]
    x_mean = active_x.mean(axis=0, keepdims=True)[:, :, None, :]
    x_std = np.maximum(active_x.std(axis=0, keepdims=True)[:, :, None, :], 1e-5)
    X_tr = ((X_tr_raw - x_mean) / x_std) * nm_tr[:, None, :, None]
    X_te = ((X_te_raw - x_mean) / x_std) * nm_te[:, None, :, None]

    c_tr_raw = data["c"][tr_m].astype(np.float32).copy()
    c_te_raw = data["c"][te_m].astype(np.float32).copy()
    cm_tr = data["c_mask"][tr_m]
    cm_te = data["c_mask"][te_m]
    cm_tr_1d = (cm_tr[:, 0] if cm_tr.ndim > 1 else cm_tr) >= 0.5
    cm_te_1d = (cm_te[:, 0] if cm_te.ndim > 1 else cm_te) >= 0.5

    c_scaler = RobustScaler()
    if np.sum(cm_tr_1d) > 10:
        c_scaler.fit(c_tr_raw[cm_tr_1d])
    else:
        c_scaler.fit(c_tr_raw)
    c_tr = np.clip(c_scaler.transform(c_tr_raw), -5.0, 5.0).astype(np.float32)
    c_te = np.clip(c_scaler.transform(c_te_raw), -5.0, 5.0).astype(np.float32)
    c_tr[~cm_tr_1d, :6] = 0.0
    c_te[~cm_te_1d, :6] = 0.0

    gt_scaler = RobustScaler().fit(data["gt_full55"][tr_m].astype(np.float32))
    gt_tr = np.clip(gt_scaler.transform(data["gt_full55"][tr_m].astype(np.float32)), -5.0, 5.0).astype(np.float32)

    nuis_scaler = RobustScaler().fit(data["n"][tr_m].astype(np.float32))
    n_tr = np.clip(nuis_scaler.transform(data["n"][tr_m].astype(np.float32)), -5.0, 5.0).astype(np.float32)

    d_riem = 0
    r_tr_t, r_te_t = None, None
    if riemann_all is not None:
        r_scaler = StandardScaler().fit(riemann_all[tr_m].astype(np.float32))
        r_tr = np.clip(r_scaler.transform(riemann_all[tr_m].astype(np.float32)), -5.0, 5.0).astype(np.float32)
        r_te = np.clip(r_scaler.transform(riemann_all[te_m].astype(np.float32)), -5.0, 5.0).astype(np.float32)
        d_riem = r_tr.shape[1]
        r_tr_t = torch.tensor(r_tr, dtype=torch.float32, device=device)
        r_te_t = torch.tensor(r_te, dtype=torch.float32, device=device)

    model = GazeGraph(
        region_idx=region_idx,
        node_pos_3d=node_pos_3d,
        d_in=X_tr.shape[-1],
        d_ctx=c_tr.shape[-1],
        d_nuis=n_tr.shape[-1],
        d_riem=d_riem,
        d_model=48,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-2)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    Aw_tr_t = torch.tensor(data["A_wpli"][tr_m].astype(np.float32), dtype=torch.float32, device=device)
    Aa_tr_t = torch.tensor(data["A_aec"][tr_m].astype(np.float32), dtype=torch.float32, device=device)
    c_tr_t = torch.tensor(c_tr, dtype=torch.float32, device=device)
    cm_tr_t = torch.tensor(cm_tr_1d.astype(np.float32)[:, None], dtype=torch.float32, device=device)
    nm_tr_t = torch.tensor(nm_tr, dtype=torch.bool, device=device)
    y_tr_t = torch.tensor(data["y"][tr_m].astype(np.float32), dtype=torch.float32, device=device)
    gt_tr_t = torch.tensor(gt_tr, dtype=torch.float32, device=device)
    n_tr_t = torch.tensor(n_tr, dtype=torch.float32, device=device)
    subs_tr = data["subs"][tr_m]
    y_tr_np = data["y"][tr_m]

    if pretrain_epochs > 0:
        model.train()
        gen = torch.Generator().manual_seed(seed)
        perm_idx = torch.randperm(len(X_tr_t), generator=gen)
        batch_size = 128
        for _ in range(pretrain_epochs):
            for b_start in range(0, len(X_tr_t), batch_size):
                b_id = perm_idx[b_start : b_start + batch_size]
                xb = X_tr_t[b_id]
                nmb = nm_tr_t[b_id]
                ssl_keep = (torch.rand(nmb.shape, device=device) > 0.20) & nmb
                ssl_target_mask = nmb & (~ssl_keep)
                if torch.any(ssl_target_mask):
                    optimizer.zero_grad()
                    _, H_node, _, _ = model.encode_single_windows(
                        xb, Aw_tr_t[b_id], Aa_tr_t[b_id], c_tr_t[b_id], cm_tr_t[b_id], ssl_keep,
                        riem_feat=r_tr_t[b_id] if r_tr_t is not None else None, ablation=ablation
                    )
                    x_recon = model.ssl_recon_head(H_node)
                    m_4d = ssl_target_mask[:, None, :, None].float()
                    loss_ssl = F.smooth_l1_loss(x_recon * m_4d, xb * m_4d, reduction="sum") / m_4d.sum().clamp(min=1.0)
                    loss_ssl.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

    pos_weight = torch.tensor([float(np.sum(y_tr_np == 0)) / max(1.0, float(np.sum(y_tr_np == 1)))], device=device)
    bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    lam_gt = 0.0 if ablation == "no_gt_head" else 0.15
    lam_adv = 0.0 if ablation == "no_adversary" else 0.10
    lam_gate = 0.0 if ablation == "no_context_gating" else 0.02

    tr_unique_subs = np.unique(subs_tr)
    rng_tr = np.random.default_rng(seed)
    model.train()
    for ep in range(epochs):
        shuffled_subs = rng_tr.permutation(tr_unique_subs)
        grl_alpha = min(1.0, float(ep + 1) / float(max(1, epochs))) if lam_adv > 0 else 0.0
        for s_chunk in np.array_split(shuffled_subs, max(1, len(shuffled_subs) // 4)):
            c_idx = np.where(np.isin(subs_tr, s_chunk))[0]
            optimizer.zero_grad()
            out = model(
                X_tr_t[c_idx], Aw_tr_t[c_idx], Aa_tr_t[c_idx], c_tr_t[c_idx], cm_tr_t[c_idx], nm_tr_t[c_idx],
                riem_feat=r_tr_t[c_idx] if r_tr_t is not None else None,
                subs=subs_tr[c_idx], y_seg=y_tr_np[c_idx],
                M_temporal=M_temporal, ablation=ablation, grl_alpha=grl_alpha
            )
            if len(c_idx) == 0:
                continue
            _logit = out["logit"].reshape(-1).float()
            _y_b = y_tr_t[c_idx].reshape(-1).float()
            loss_cls = bce_fn(_logit, _y_b)
            loss_gt = F.smooth_l1_loss(out["gt_pred"], gt_tr_t[c_idx]) if lam_gt > 0 else 0.0
            loss_adv = F.mse_loss(out["nuis_pred"], n_tr_t[c_idx]) if lam_adv > 0 else 0.0
            loss_gate = torch.mean((out["gate_5x6x6"] - 1.0) ** 2) if lam_gate > 0 else 0.0

            loss = loss_cls + lam_gt * loss_gt + lam_adv * loss_adv + lam_gate * loss_gate
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    model.eval()
    with torch.no_grad():
        X_te_t = torch.tensor(X_te, dtype=torch.float32, device=device)
        Aw_te_t = torch.tensor(data["A_wpli"][te_m].astype(np.float32), dtype=torch.float32, device=device)
        Aa_te_t = torch.tensor(data["A_aec"][te_m].astype(np.float32), dtype=torch.float32, device=device)
        c_te_t = torch.tensor(c_te, dtype=torch.float32, device=device)
        cm_te_t = torch.tensor(cm_te_1d.astype(np.float32)[:, None], dtype=torch.float32, device=device)
        nm_te_t = torch.tensor(nm_te, dtype=torch.bool, device=device)

        out_te = model(
            X_te_t, Aw_te_t, Aa_te_t, c_te_t, cm_te_t, nm_te_t,
            riem_feat=r_te_t, subs=data["subs"][te_m], y_seg=None,
            M_temporal=M_temporal, ablation=ablation, grl_alpha=0.0
        )
        probs_te = torch.sigmoid(out_te["logit"]).cpu().numpy().astype(np.float32)
        emb_te = out_te["emb"].cpu().numpy().astype(np.float32)

    return probs_te, emb_te


if __name__ == "__main__":
    run_mathematical_invariance_unit_tests()
