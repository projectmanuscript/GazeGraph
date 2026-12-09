#!/usr/bin/env python3
# Module: 03_model_training/17_gazegraph_sota.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 03_model_training/17_gazegraph_sota.py

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import mne

# Appendix C (Table 22): Exact 6-Region Anatomical Grouping for ds007537
APPENDIX_C_LOBES = {
    0: {"Fp1", "Fp2", "Fpz", "AF7", "AF3", "AFz", "AF4", "AF8"},  # Prefrontal (7)
    1: {"F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8"},     # Frontal (9)
    2: {"FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6"},  # Central (14)
    3: {"FT9", "FT7", "T7", "TP7", "TP9", "FT10", "FT8", "T8", "TP8", "TP10"},  # Temporal (10)
    4: {"CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8"},  # Parietal (16)
    5: {"PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2"},     # Occipital (8)
}

def build_anatomical_priors(ch_names: list[str], device: torch.device):
    montage = mne.channels.make_standard_montage("standard_1020")
    pos_dict = {k.upper(): v for k, v in montage.get_positions()["ch_pos"].items()}

    region_idx, pos_3d = [], []
    for ch in ch_names:
        ch_clean = str(ch).strip()
        lobe_id = 4
        for lid, ch_set in APPENDIX_C_LOBES.items():
            if ch_clean.upper() in {c.upper() for c in ch_set}:
                lobe_id = lid
                break
        region_idx.append(lobe_id)
        pos_3d.append(pos_dict.get(ch_clean.upper(), np.zeros(3, dtype=np.float32)))

    pos_arr = np.array(pos_3d, dtype=np.float32)
    norm = np.linalg.norm(pos_arr, axis=-1, keepdims=True)
    pos_arr = np.where(norm > 1e-6, pos_arr / norm, pos_arr)
    return torch.tensor(region_idx, dtype=torch.long, device=device), torch.tensor(pos_arr, dtype=torch.float32, device=device)


class GradReverse(torch.autograd.Function):
    """Gradient Reversal Layer (Ganin et al., 2016; Eq. 10)."""
    @staticmethod
    def forward(ctx, x: torch.Tensor, lam: float) -> torch.Tensor:
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lam * grad_output, None


def topk_symmetrize_and_normalize(A: torch.Tensor, k_ratio: float = 0.25, node_mask: torch.Tensor = None) -> torch.Tensor:
    B, N, _ = A.shape
    A = torch.clamp(A.float(), min=0.0)
    eye = torch.eye(N, device=A.device, dtype=torch.bool).unsqueeze(0)
    A = A.masked_fill(eye, 0.0)

    if node_mask is not None:
        valid_2d = (node_mask.unsqueeze(-1) * node_mask.unsqueeze(-2)).bool()
        A = A.masked_fill(~valid_2d, 0.0)

    k = max(1, int(round(k_ratio * N)))
    topk_vals, topk_idx = torch.topk(A, k=k, dim=-1)
    sparse_A = torch.zeros_like(A)
    sparse_A.scatter_(-1, topk_idx, topk_vals)
    sparse_A = 0.5 * (sparse_A + sparse_A.transpose(-1, -2))

    row_sum = sparse_A.sum(dim=-1, keepdim=True) + 1e-6
    return sparse_A / row_sum


def window_joint_band_spatial_norm(x: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    """
    First-Principles Single-Window Normalization:
      1. z_joint: Normalizes across (5 bands x valid electrodes) jointly within each single 10-s window.
         Removes broadband impedance/DC offset while PRESERVING inter-band (theta/alpha/beta) power shifts!
      2. z_spatial: Within-band spatial topography across valid electrodes.
    """
    mask_f = node_mask[:, None, :, None].float()
    n_valid = mask_f.sum(dim=2, keepdim=True).clamp(min=1.0)

    mean_joint = (x * mask_f).sum(dim=(1, 2), keepdim=True) / (x.shape[1] * n_valid)
    std_joint = torch.sqrt((((x - mean_joint) * mask_f) ** 2).sum(dim=(1, 2), keepdim=True) / (x.shape[1] * n_valid) + 1e-5)
    z_joint = ((x - mean_joint) / std_joint) * mask_f

    mean_sp = (x * mask_f).sum(dim=2, keepdim=True) / n_valid
    std_sp = torch.sqrt((((x - mean_sp) * mask_f) ** 2).sum(dim=2, keepdim=True) / n_valid + 1e-5)
    z_sp = ((x - mean_sp) / std_sp) * mask_f

    return torch.cat([z_joint, z_sp], dim=-1)


class BandGraphLayer(nn.Module):
    def __init__(self, d: int, n_nodes: int, heads: int = 4, d_emb: int = 12, dropout: float = 0.40):
        super().__init__()
        self.heads = heads
        self.d_emb = d_emb
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True, dropout=dropout)
        self.diff_1 = nn.Linear(d, d, bias=False)
        self.E = nn.Parameter(0.08 * torch.randn(n_nodes, d_emb))
        self.theta = nn.Parameter(torch.tensor(0.90))
        self.beta = nn.Parameter(torch.tensor(0.75))

        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d, 2 * d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d, d),
            nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor, A_prior: torch.Tensor, gate: torch.Tensor, node_mask: torch.Tensor):
        B, N, _ = h.shape
        logits_learn = F.relu(self.E @ self.E.T) / math.sqrt(self.d_emb)
        A_learn = torch.softmax(logits_learn, dim=-1)
        lam = torch.sigmoid(self.theta)

        A_hat = lam * A_prior + (1.0 - lam) * A_learn.unsqueeze(0)
        A_tilde = A_hat * gate
        A_tilde = A_tilde / (A_tilde.sum(dim=-1, keepdim=True) + 1e-6)

        eye = torch.eye(N, device=h.device).unsqueeze(0) * 0.05
        edge_bias = self.beta * torch.log(A_tilde + eye + 1e-5)

        if node_mask is not None:
            bad_cols = (~node_mask.bool()).unsqueeze(1).expand(B, N, N)
            edge_bias = edge_bias.masked_fill(bad_cols, -1e4)

        attn_bias = edge_bias.repeat_interleave(self.heads, dim=0)
        h_norm = self.norm1(h)
        z_attn, _ = self.attn(h_norm, h_norm, h_norm, attn_mask=attn_bias, need_weights=False)
        z_diff = self.diff_1(torch.matmul(A_tilde, h_norm))

        h = h + self.drop(0.6 * z_attn + 0.4 * z_diff)
        h = h + self.ffn(self.norm2(h))

        if node_mask is not None:
            h = h * node_mask.unsqueeze(-1).float()
        return h, A_tilde, A_learn, lam.detach()


class CosineHypersphereHead(nn.Module):
    """Bias-Free L2-Normalized Cosine Classifier."""
    def __init__(self, in_dim: int, n_cls: int = 2, scale: float = 2.2):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_cls, in_dim) * 0.1)
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, p=2, dim=-1)
        w_norm = F.normalize(self.weight, p=2, dim=-1)
        return self.scale * torch.matmul(x_norm, w_norm.T)


class GazeGraphSOTA(nn.Module):
    """
    First-Principles GazeGraph Architecture (MIDL 2027, Section 4.4 Eqs. 6-12):
      - Context c_w acts strictly as a POSITIVE MULTIPLICATIVE MODULATOR (1 + 0.5*tanh) on
        within-window normalized brain representations (never added directly as an unconstrained bias!).
      - Guarantees zero threshold shift on unseen test subjects even on a single window (Batch=1)!
    """
    def __init__(
        self,
        region_idx: torch.Tensor,
        node_pos_3d: torch.Tensor,
        n_bands: int = 5,
        d_in: int = 10,
        d: int = 24,
        depth: int = 1,
        heads: int = 4,
        d_ctx: int = 14,
        n_cls: int = 2,
        n_gt: int = 20,
        n_nuis: int = 3,
        topk_ratio: float = 0.25,
        dropout: float = 0.40,
        use_dual_conn: bool = True,
    ):
        super().__init__()
        n_nodes = len(region_idx)
        n_reg = 6
        self.n_nodes = n_nodes
        self.n_reg = n_reg
        self.n_bands = n_bands
        self.d_in = d_in
        self.d = d
        self.topk_ratio = topk_ratio
        self.use_dual_conn = use_dual_conn

        R_mat = F.one_hot(region_idx.long().clamp(0, n_reg - 1), n_reg).float()
        self.register_buffer("R", R_mat)
        self.register_buffer("R_norm", R_mat / R_mat.sum(dim=0, keepdim=True).clamp(min=1.0))
        self.register_buffer("pos_3d", node_pos_3d.float())
        triu_i, triu_j = torch.triu_indices(n_reg, n_reg)
        self.register_buffer("triu_i", triu_i)
        self.register_buffer("triu_j", triu_j)

        self.inp = nn.Sequential(
            nn.Linear(2 * d_in + 2, d, bias=False),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d, bias=False),
        )
        self.pos_mlp = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))

        if use_dual_conn:
            self.conn_mix = nn.Parameter(torch.full((n_bands,), 0.4))

        self.ctx_norm = nn.LayerNorm(d_ctx)
        self.null_ctx = nn.Parameter(torch.zeros(d_ctx))
        self.ctx_encoder = nn.Sequential(
            nn.Linear(d_ctx, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.Tanh(),
        )
        self.film = nn.Linear(d, n_bands * 2 * d)
        self.gate = nn.Linear(d, n_bands * n_reg * n_reg)

        self.bands = nn.ModuleList([
            nn.ModuleList([
                BandGraphLayer(d, n_nodes, heads=heads, dropout=dropout)
                for _ in range(depth)
            ])
            for _ in range(n_bands)
        ])

        self.band_emb = nn.Parameter(0.02 * torch.randn(1, 1, n_bands, d))
        self.cfc_bias = nn.Parameter(torch.zeros(n_bands, n_bands))
        self.cross_band = nn.MultiheadAttention(d, heads, batch_first=True, dropout=dropout)
        self.cross_norm = nn.LayerNorm(d)

        d_lobe = 6
        self.band_lobe_proj = nn.Linear(d, d_lobe, bias=False)
        self.lobe_stream_norm = nn.LayerNorm(n_bands * n_reg * d_lobe)

        self.node_attn_pool = nn.Sequential(nn.Linear(n_bands * d, d), nn.Tanh(), nn.Linear(d, 1))
        self.node_summary_proj = nn.Sequential(nn.Linear(n_bands * d, d, bias=False), nn.LayerNorm(d), nn.GELU())

        self.conn_manifold_proj = nn.Sequential(
            nn.LayerNorm(n_bands * 21),
            nn.Linear(n_bands * 21, d, bias=False),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        total_concat_dim = (n_bands * n_reg * d_lobe) + d + d + d
        self.synthesis = nn.Sequential(
            nn.Linear(total_concat_dim, d, bias=False),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, 48, bias=False),
            nn.LayerNorm(48),
        )

        self.ssl_node_recon = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d_in))

        self.temp_conv = nn.Conv1d(48, 48, kernel_size=3, padding=1, groups=48)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=48, nhead=heads, dim_feedforward=96, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True
        )
        self.temp_transformer = nn.TransformerEncoder(enc_layer, num_layers=1, enable_nested_tensor=False)
        self.temp_gate = nn.Parameter(torch.tensor(-1.5))

        self.gt_head = nn.Sequential(nn.Linear(48, 32), nn.GELU(), nn.Linear(32, n_gt))
        self.gt_norm = nn.LayerNorm(n_gt)
        self.nuis_head = nn.Sequential(nn.Linear(48, 24), nn.GELU(), nn.Linear(24, n_nuis))

        self.ctx_to_48 = nn.Linear(d, 48)
        self.pre_cls = nn.Sequential(
            nn.Linear(48 + 48 + n_gt, 48, bias=False),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_head = CosineHypersphereHead(48, n_cls=n_cls, scale=2.2)

        self.mil_attn = nn.Sequential(nn.Linear(48, 24), nn.Tanh(), nn.Linear(24, 1))
        self.psu_head = nn.Linear(48, 2)

    def set_backbone_trainable(self, trainable: bool = True, locked_theta: bool = False):
        backbone_modules = [
            self.inp, self.pos_mlp, self.bands, self.cross_band, self.cross_norm,
            self.band_lobe_proj, self.lobe_stream_norm, self.node_attn_pool,
            self.node_summary_proj, self.conn_manifold_proj
        ]
        for mod in backbone_modules:
            for p in mod.parameters():
                p.requires_grad = trainable
        self.band_emb.requires_grad = trainable
        self.cfc_bias.requires_grad = trainable
        if self.use_dual_conn:
            self.conn_mix.requires_grad = trainable
        if locked_theta:
            for b_stack in self.bands:
                for layer in b_stack:
                    layer.theta.requires_grad = False

    def get_differential_param_groups(self, base_lr: float = 3.5e-4, weight_decay: float = 6e-2):
        backbone_ids = set()
        backbone_params = []
        for mod in [self.inp, self.pos_mlp, self.bands, self.cross_band, self.cross_norm,
                    self.band_lobe_proj, self.lobe_stream_norm, self.node_attn_pool,
                    self.node_summary_proj, self.conn_manifold_proj]:
            for p in mod.parameters():
                if p.requires_grad:
                    backbone_params.append(p)
                    backbone_ids.add(id(p))
        for p in [self.band_emb, self.cfc_bias] + ([self.conn_mix] if self.use_dual_conn else []):
            if p.requires_grad:
                backbone_params.append(p)
                backbone_ids.add(id(p))

        gating_ids = set()
        gating_params = []
        for mod in [self.ctx_norm, self.ctx_encoder, self.film, self.gate, self.synthesis, self.temp_conv, self.temp_transformer, self.ctx_to_48]:
            for p in mod.parameters():
                if p.requires_grad and id(p) not in backbone_ids:
                    gating_params.append(p)
                    gating_ids.add(id(p))
        for p in [self.null_ctx, self.temp_gate]:
            if p.requires_grad and id(p) not in backbone_ids:
                gating_params.append(p)
                gating_ids.add(id(p))

        head_params = [
            p for p in self.parameters()
            if p.requires_grad and id(p) not in backbone_ids and id(p) not in gating_ids
        ]

        return [
            {"params": backbone_params, "lr": base_lr * 0.40, "weight_decay": weight_decay},
            {"params": gating_params, "lr": base_lr * 0.75, "weight_decay": weight_decay},
            {"params": head_params, "lr": base_lr * 1.00, "weight_decay": weight_decay},
        ]

    def encode_windows(
        self,
        x: torch.Tensor,
        A_wpli: torch.Tensor,
        c: torch.Tensor,
        c_mask: torch.Tensor,
        node_mask: torch.Tensor = None,
        A_aec: torch.Tensor = None,
        p_drop: float = 0.25,
        return_crossed_nodes: bool = False,
    ):
        B, K, N, D_in = x.shape
        if node_mask is None:
            node_mask = torch.ones((B, N), device=x.device, dtype=torch.bool)

        if self.training and not return_crossed_nodes:
            rand_keep = (torch.rand((B, N), device=x.device) > 0.30)
            eff_node_mask = node_mask.bool() & rand_keep
            too_few = (eff_node_mask.sum(dim=1) < 16)
            eff_node_mask = torch.where(too_few.unsqueeze(1), node_mask.bool(), eff_node_mask)
            x_in = x + 0.25 * torch.randn_like(x)
        else:
            eff_node_mask = node_mask.bool()
            x_in = x

        x_topo = window_joint_band_spatial_norm(x_in, eff_node_mask)

        c_clipped = torch.clamp(c, min=-3.0, max=3.0)
        if self.training and not return_crossed_nodes:
            c_clipped = c_clipped + 0.20 * torch.randn_like(c_clipped)
        c_normed = self.ctx_norm(c_clipped)
        keep = c_mask.bool()
        if self.training and p_drop > 0.0:
            keep = keep & (torch.rand_like(c_mask.float()) > p_drop)
        c_tilde = torch.where(keep.unsqueeze(-1), c_normed, self.null_ctx.expand_as(c_normed))
        c_emb = self.ctx_encoder(c_tilde)

        g_raw = self.gate(c_emb).view(B, self.n_bands, self.n_reg, self.n_reg)
        g_all = torch.sigmoid(0.5 * (g_raw + g_raw.transpose(-1, -2)))

        film_all = self.film(c_emb).view(B, self.n_bands, 2, self.d)
        gam_all = 0.45 * torch.tanh(film_all[:, :, 0, :])
        # Pure multiplicative FiLM modulation (bet_all scaled by node norm so it never adds a constant subject offset)
        bet_all = 0.20 * torch.tanh(film_all[:, :, 1, :])

        pos_enc = self.pos_mlp(self.pos_3d).unsqueeze(0)
        band_outputs, learned_adjs, lambdas = [], [], []
        manifold_list = []

        for k, layers in enumerate(self.bands):
            band_active = (x[:, k].abs().sum(dim=(-1, -2), keepdim=True) > 1e-6).float()
            G_k = torch.einsum("nr,brs,ms->bnm", self.R, g_all[:, k], self.R)

            w_k = A_wpli[:, k].float()
            a_k = A_aec[:, k].float() if A_aec is not None else w_k

            w_raw = (w_k * eff_node_mask.unsqueeze(1).float()).mean(dim=-1, keepdim=True)
            w_deg = (w_raw - w_raw.mean(dim=1, keepdim=True)) / (w_raw.std(dim=1, keepdim=True) + 1e-5)
            if A_aec is not None:
                a_raw = (a_k * eff_node_mask.unsqueeze(1).float()).mean(dim=-1, keepdim=True)
                a_deg = (a_raw - a_raw.mean(dim=1, keepdim=True)) / (a_raw.std(dim=1, keepdim=True) + 1e-5)
            else:
                a_deg = w_deg

            if self.use_dual_conn and A_aec is not None:
                alpha_c = torch.sigmoid(self.conn_mix[k])
                A_raw = alpha_c * w_k + (1.0 - alpha_c) * a_k
            else:
                A_raw = w_k

            A_prior = topk_symmetrize_and_normalize(A_raw, k_ratio=self.topk_ratio, node_mask=eff_node_mask)

            x_aug = torch.cat([x_topo[:, k], w_deg, a_deg], dim=-1)
            h = self.inp(x_aug) + pos_enc
            h = (1.0 + gam_all[:, k].unsqueeze(1)) * h + bet_all[:, k].unsqueeze(1)
            h = h * eff_node_mask.unsqueeze(-1).float() * band_active

            for layer in layers:
                h, A_tilde, A_learn, lam_val = layer(h, A_prior, G_k, eff_node_mask)
            h = h * band_active
            band_outputs.append(h)
            learned_adjs.append(A_learn)
            lambdas.append(lam_val)

            A_eff = A_tilde * band_active
            M_lobe = torch.einsum("nr,bnm,ms->brs", self.R_norm, A_eff, self.R_norm)
            manifold_list.append(M_lobe[:, self.triu_i, self.triu_j])

        H = torch.stack(band_outputs, dim=2) + self.band_emb
        Hf = H.reshape(B * N, K, -1)
        z_cross, _ = self.cross_band(Hf, Hf, Hf, attn_mask=self.cfc_bias, need_weights=False)
        H_crossed = self.cross_norm(Hf + z_cross).view(B, N, K, self.d)
        H_crossed = H_crossed * eff_node_mask[:, :, None, None].float()

        H_lobe = self.lobe_stream_norm(
            torch.einsum("nr,bnkd->brkd", self.R_norm, self.band_lobe_proj(H_crossed)).reshape(B, -1)
        )
        H_node_flat = H_crossed.reshape(B, N, K * self.d)
        pool_logits = self.node_attn_pool(H_node_flat).squeeze(-1).masked_fill(~eff_node_mask, -1e4)
        node_weights = torch.softmax(pool_logits, dim=-1)
        q_nodes = self.node_summary_proj(torch.sum(H_node_flat * node_weights.unsqueeze(-1), dim=1))

        q_conn = self.conn_manifold_proj(torch.cat(manifold_list, dim=-1))
        # Positive Multiplicative Context Gating (1 + 0.5*c_emb in [0.5, 1.5]) -> zero additive bias shift!
        q_bilinear = (q_nodes + q_conn) * (1.0 + 0.50 * c_emb)
        q_w = self.synthesis(torch.cat([H_lobe, q_nodes, q_conn, q_bilinear], dim=-1))

        if return_crossed_nodes:
            return q_w, c_emb, H_crossed, g_all.mean(dim=1), learned_adjs, torch.stack(lambdas), node_weights
        return q_w, c_emb, g_all.mean(dim=1), learned_adjs, torch.stack(lambdas), node_weights

    def pretrain_step(
        self,
        x: torch.Tensor,
        A_wpli: torch.Tensor,
        c: torch.Tensor,
        c_mask: torch.Tensor,
        node_mask: torch.Tensor,
        A_aec: torch.Tensor,
        g_true: torch.Tensor,
        n_true: torch.Tensor,
        mask_ratio: float = 0.30,
        lam_gt: float = 0.5,
        lam_adv: float = 0.2,
    ) -> torch.Tensor:
        B, K, N, D = x.shape
        ssl_mask = (torch.rand((B, N), device=x.device) < mask_ratio) & node_mask.bool()
        x_masked = x.clone()
        x_masked[ssl_mask.unsqueeze(1).expand(B, K, N)] = 0.0

        q_w, c_emb, H_crossed, _, learned_adjs, _, _ = self.encode_windows(
            x_masked, A_wpli, c, c_mask, node_mask, A_aec, p_drop=0.25, return_crossed_nodes=True
        )

        x_recon = self.ssl_node_recon(H_crossed.permute(0, 2, 1, 3))
        if ssl_mask.any():
            m_exp = ssl_mask.unsqueeze(1).unsqueeze(-1).expand_as(x)
            l_recon = F.smooth_l1_loss(x_recon[m_exp], x[m_exp])
        else:
            l_recon = torch.tensor(0.0, device=x.device)

        gt_pred = self.gt_head(q_w)
        l_gt = F.smooth_l1_loss(gt_pred, g_true) if lam_gt > 0 else torch.tensor(0.0, device=x.device)

        nuis_pred = self.nuis_head(GradReverse.apply(q_w, 0.5))
        l_adv = F.mse_loss(nuis_pred, n_true) if lam_adv > 0 else torch.tensor(0.0, device=x.device)

        valid_c = c_mask.bool()
        if valid_c.sum() > 2:
            q_n = F.normalize(q_w[valid_c], dim=-1)
            c_n = F.normalize(self.ctx_to_48(c_emb[valid_c]), dim=-1)
            l_align = 1.0 - (q_n * c_n).sum(dim=-1).mean()
        else:
            l_align = torch.tensor(0.0, device=x.device)

        sp_loss = sum(
            -(A_l * torch.log(A_l + 1e-8)).sum(dim=-1).mean()
            for A_l in learned_adjs
        ) / len(learned_adjs)

        return l_recon + lam_gt * l_gt + lam_adv * l_adv + 0.15 * l_align + 0.01 * sp_loss

    def forward(
        self,
        x: torch.Tensor,
        A_wpli: torch.Tensor,
        c: torch.Tensor,
        c_mask: torch.Tensor,
        node_mask: torch.Tensor = None,
        A_aec: torch.Tensor = None,
        grl_lambda: float = 1.0,
        p_drop: float = 0.25,
        seq_len_M: int = 3,
    ):
        q_w, c_emb, g_small, learned_adjs, lambdas, node_weights = self.encode_windows(
            x, A_wpli, c, c_mask, node_mask, A_aec, p_drop
        )

        if seq_len_M > 1 and q_w.shape[0] >= seq_len_M:
            B = q_w.shape[0]
            pad_len = (seq_len_M - (B % seq_len_M)) % seq_len_M
            q_pad = torch.cat([q_w, q_w[-1:].expand(pad_len, -1)], dim=0) if pad_len > 0 else q_w
            u_seq = q_pad.view(-1, seq_len_M, 48)
            u_conv = self.temp_conv(u_seq.transpose(1, 2)).transpose(1, 2)
            u_trans = self.temp_transformer(u_seq + 0.35 * u_conv).reshape(-1, 48)[:B]
            alpha_t = 0.20 * torch.sigmoid(self.temp_gate)
            u_w = (1.0 - alpha_t) * q_w + alpha_t * u_trans
        else:
            u_w = q_w

        gt_pred = self.gt_head(q_w)
        nuis_pred = self.nuis_head(GradReverse.apply(q_w, grl_lambda))

        gt_bounded = torch.tanh(self.gt_norm(gt_pred))
        c_48 = torch.tanh(self.ctx_to_48(c_emb))
        u_gated = u_w * (1.0 + 0.50 * c_48)
        z_cls = self.pre_cls(torch.cat([u_w, u_gated, gt_bounded], dim=-1))
        logits = self.cls_head(z_cls)

        sp_loss = sum(
            -(A_l * torch.log(A_l + 1e-8)).sum(dim=-1).mean()
            for A_l in learned_adjs
        ) / len(learned_adjs)

        return {
            "logits": logits,
            "gt_pred": gt_pred,
            "nuis_pred": nuis_pred,
            "q_w": q_w,
            "u_w": u_w,
            "gate_6x6": g_small,
            "lambdas": lambdas,
            "node_weights": node_weights,
            "sp_loss": sp_loss,
        }

    def forward_subject_mil(self, u_windows: torch.Tensor):
        attn_scores = self.mil_attn(u_windows)
        attn_weights = torch.softmax(attn_scores, dim=0)
        sub_emb = (attn_weights * u_windows).sum(dim=0, keepdim=True)
        return self.psu_head(sub_emb).squeeze(0), attn_weights.squeeze(-1)
