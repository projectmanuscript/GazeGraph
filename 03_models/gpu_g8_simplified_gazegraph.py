#!/usr/bin/env python3
# Module: 05_bootstrapping_and_statistics/25_gpu_g8_simplified_gazegraph.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 05_bootstrapping_and_statistics/25_gpu_g8_simplified_gazegraph.py

"""
V7 Module 09 -- G8: Simplified GazeGraph (POST HOC):
  wPLI graph + 2 masked graph-conv layers + attention pooling, NOTHING ELSE.
  Strict 29-fold LOSO x 5 seeds; logs BalAcc, AUROC, params, train/inference time,
  seed SD, paired Delta vs canonical GazeGraph, and R2 -> R4 (TTA) -> R6 (Oracle).
"""
import argparse
import json
import re
import time
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit
from scipy.stats import bootstrap, wilcoxon
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
BOOT_SEED = 2027


def norm_sub(v):
    s = str(v).strip().lower()
    m = re.search(r"(\d+)", s)
    return f"sub-{int(m.group(1)):02d}" if m else s


def bca_ci(vals, n_resamples=10000, seed=BOOT_SEED):
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan, np.nan, np.nan
    m = float(np.mean(arr))
    if len(arr) < 3 or np.std(arr) < 1e-12:
        return m, m, m
    rng = np.random.default_rng(seed)
    try:
        res = bootstrap((arr,), np.mean, confidence_level=0.95, n_resamples=n_resamples, method="BCa", random_state=rng)
        lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
        if np.isnan(lo) or np.isnan(hi):
            raise ValueError("NaN")
        return m, lo, hi
    except Exception:
        res = bootstrap((arr,), np.mean, confidence_level=0.95, n_resamples=n_resamples, method="percentile", random_state=rng)
        return m, float(res.confidence_interval.low), float(res.confidence_interval.high)


def opt_threshold(y, probs):
    y, p = np.asarray(y, dtype=int), np.asarray(probs, dtype=float)
    best_t, best_ba = 0.5, -1.0
    for t in np.linspace(0.10, 0.90, 81):
        ba = balanced_accuracy_score(y, (p >= t).astype(int))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t


def opt_logit_thr(y, scores):
    qs = np.unique(np.quantile(scores, np.linspace(0.02, 0.98, 97)))
    best_t, best_ba = float(np.median(scores)), -1.0
    for t in qs:
        ba = balanced_accuracy_score(y, (scores >= t).astype(int))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t


class MaskedGraphConv(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.lin_self = nn.Linear(d_in, d_out, bias=False)
        self.lin_neigh = nn.Linear(d_in, d_out, bias=False)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x, adj, mask):
        m = mask[:, None, :, None].float()
        m_mat = mask[:, None, :, None].float() * mask[:, None, None, :].float()
        A = adj.clamp(min=0.0) * m_mat
        deg_inv_sqrt = A.sum(dim=-1, keepdim=True).clamp(min=1e-6).pow(-0.5)
        A_norm = A * deg_inv_sqrt * deg_inv_sqrt.transpose(-1, -2)
        h = self.lin_self(x) + self.lin_neigh(torch.matmul(A_norm, x * m))
        return F.gelu(self.norm(h)) * m


class SimplifiedGazeGraph(nn.Module):
    def __init__(self, n_bands: int = 5, n_nodes: int = 63, d_hidden: int = 32, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Linear(2, d_hidden)
        self.band_emb = nn.Parameter(torch.randn(1, n_bands, 1, d_hidden) * 0.02)
        self.node_emb = nn.Parameter(torch.randn(1, 1, n_nodes, d_hidden) * 0.02)
        self.gc1 = MaskedGraphConv(d_hidden, d_hidden)
        self.gc2 = MaskedGraphConv(d_hidden, d_hidden)
        self.drop = nn.Dropout(dropout)
        self.attn_score = nn.Sequential(nn.Linear(d_hidden, d_hidden // 2), nn.Tanh(), nn.Linear(d_hidden // 2, 1))
        self.head = nn.Linear(d_hidden, 1)

    def forward(self, x_node, adj_wpli, node_mask):
        h = self.in_proj(x_node) + self.band_emb + self.node_emb
        h = self.drop(self.gc1(h, adj_wpli, node_mask))
        h = self.drop(self.gc2(h, adj_wpli, node_mask))
        B, nb, C, D = h.shape
        tok = h.reshape(B, nb * C, D)
        tok_mask = node_mask[:, None, :].expand(B, nb, C).reshape(B, nb * C)
        att = self.attn_score(tok).squeeze(-1).masked_fill(~tok_mask, -1e9)
        g_emb = (tok * torch.softmax(att, dim=-1).unsqueeze(-1)).sum(dim=1)
        return self.head(self.drop(g_emb)).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    r = Path(args.root)
    out_dir = r / "runs" / "v7" / "g8_simplified"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    z = np.load(r / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    subs = np.array([norm_sub(s) for s in z["subs"]])
    y = z["y"].astype(int).ravel()
    nm = z["node_mask"].astype(bool)
    active = np.where(nm.mean(axis=0) > 0.05)[0][:63]
    C = len(active)
    nm_a = nm[:, active]

    bp = z["X_node"][:, :, active, 0].astype(np.float32)
    Aw = z["A_wpli"][:, :, active, :][:, :, :, active].astype(np.float32)
    w_str = (Aw.sum(axis=-1) / np.maximum(1.0, nm_a[:, None, :].sum(axis=-1, keepdims=True) - 1.0)).astype(np.float32)
    X_raw = np.stack([bp, w_str], axis=-1)

    N = len(y)
    win_idx, t_start = np.zeros(N, dtype=int), np.zeros(N, dtype=float)
    for s in sorted(pd.unique(subs)):
        idx = np.where(subs == s)[0]
        win_idx[idx] = np.arange(len(idx))
        for bval in (0, 1):
            bi = idx[y[idx] == bval]
            t_start[bi] = np.arange(len(bi)) * 5.0

    probe_m = SimplifiedGazeGraph(n_bands=5, n_nodes=C, d_hidden=32).to(device)
    n_params = sum(p.numel() for p in probe_m.parameters() if p.requires_grad)
    print("-" * 72)
    print(f" G8: SIMPLIFIED GAZEGRAPH (POST HOC) | Device={device} | Params={n_params:,} | 29 LOSO x 5 seeds")
    print("=" * 90, flush=True)
    del probe_m

    uniq_subs = sorted(pd.unique(subs))
    pred_rows, inf_times_ms = [], []
    t_train_start = time.perf_counter()

    for sd in range(5):
        t_sd = time.perf_counter()
        seed_bas, seed_aus = [], []
        for fi, ts in enumerate(uniq_subs):
            torch.manual_seed(100 * sd + fi + 7); np.random.seed(100 * sd + fi + 7)
            tr_m, te_m = (subs != ts), (subs == ts)
            y_tr, y_te, s_tr = y[tr_m], y[te_m], subs[tr_m]

            u_tr = sorted(np.unique(s_tr))
            perm_u = np.random.default_rng(42).permutation(u_tr)
            sub_fold = {u: i % 5 for i, u in enumerate(perm_u)}
            va_rel = np.array([sub_fold[u] == (sd % 5) for u in s_tr])
            tr_rel = ~va_rel

            X_tr_all, X_te_all = X_raw[tr_m], X_raw[te_m]
            X_itr_raw, nm_itr = X_tr_all[tr_rel], nm_a[tr_m][tr_rel]
            mu = np.zeros((1, 5, C, 2), dtype=np.float32)
            sd_v = np.ones((1, 5, C, 2), dtype=np.float32)
            for c_i in range(C):
                vm = nm_itr[:, c_i]
                if vm.sum() > 5:
                    mu[0, :, c_i, :] = X_itr_raw[vm, :, c_i, :].mean(axis=0)
                    s_c = X_itr_raw[vm, :, c_i, :].std(axis=0)
                    sd_v[0, :, c_i, :] = np.where(s_c < 1e-6, 1.0, s_c)

            X_itr = np.clip((X_itr_raw - mu) / sd_v, -5.0, 5.0) * nm_itr[:, None, :, None]
            X_iva = np.clip((X_tr_all[va_rel] - mu) / sd_v, -5.0, 5.0) * nm_a[tr_m][va_rel][:, None, :, None]
            X_te_s = np.clip((X_te_all - mu) / sd_v, -5.0, 5.0) * nm_a[te_m][:, None, :, None]

            t_xtr = torch.from_numpy(X_itr).to(device); t_atr = torch.from_numpy(Aw[tr_m][tr_rel]).to(device)
            t_mtr = torch.from_numpy(nm_itr).to(device); t_ytr = torch.from_numpy(y_tr[tr_rel].astype(np.float32)).to(device)
            t_xva = torch.from_numpy(X_iva).to(device); t_ava = torch.from_numpy(Aw[tr_m][va_rel]).to(device)
            t_mva = torch.from_numpy(nm_a[tr_m][va_rel]).to(device); t_yva = torch.from_numpy(y_tr[va_rel].astype(np.float32)).to(device)
            t_xte = torch.from_numpy(X_te_s).to(device); t_ate = torch.from_numpy(Aw[te_m]).to(device)
            t_mte = torch.from_numpy(nm_a[te_m]).to(device)

            model = SimplifiedGazeGraph(n_bands=5, n_nodes=C, d_hidden=32, dropout=0.25).to(device)
            pos_w = torch.tensor([(len(y_tr[tr_rel]) - y_tr[tr_rel].sum()) / max(1.0, float(y_tr[tr_rel].sum()))], device=device)
            crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

            best_loss, best_state, wait = 1e9, None, 0
            for ep in range(args.epochs):
                model.train()
                perm = torch.randperm(len(t_xtr), device=device)
                for b0 in range(0, len(t_xtr), 128):
                    bi = perm[b0 : b0 + 128]
                    opt.zero_grad(set_to_none=True)
                    loss = crit(model(t_xtr[bi], t_atr[bi], t_mtr[bi]), t_ytr[bi])
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                sched.step()
                model.eval()
                with torch.no_grad():
                    v_loss = float(crit(model(t_xva, t_ava, t_mva), t_yva).item())
                if v_loss < best_loss - 1e-4:
                    best_loss, best_state, wait = v_loss, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
                else:
                    wait += 1
                    if wait >= 8 and ep >= 12:
                        break

            if best_state is not None:
                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            model.eval()
            with torch.no_grad():
                p_va = torch.sigmoid(model(t_xva, t_ava, t_mva)).cpu().numpy()
                t0_i = time.perf_counter()
                lg_te = model(t_xte, t_ate, t_mte).cpu().numpy()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                inf_times_ms.append((time.perf_counter() - t0_i) * 1000.0 / max(1, len(y_te)))
                p_te = expit(lg_te)

            thr = opt_threshold(y_tr[va_rel], p_va)
            seed_bas.append(balanced_accuracy_score(y_te, (p_te >= thr).astype(int)) * 100.0)
            seed_aus.append(roc_auc_score(y_te, lg_te))
            te_idx = np.where(te_m)[0]
            for j, g_i in enumerate(te_idx):
                pred_rows.append({
                    "run_id": "v7_g8_simplified", "model": "GazeGraph Simplified (Post Hoc)",
                    "variant": "g8_wpli_2gc_attn", "seed": int(sd), "subject": ts,
                    "window_idx": int(win_idx[g_i]), "block": "phone" if y_te[j] == 1 else "video",
                    "t_start_s": float(t_start[g_i]), "y_true": int(y_te[j]),
                    "prob": float(p_te[j]), "logit": float(lg_te[j]),
                    "threshold": float(thr), "config_hash": f"p{n_params}",
                })

        print(f"  [G8 Seed {sd}] BalAcc={np.mean(seed_bas):.2f}% | AUROC={np.mean(seed_aus):.4f} ({time.perf_counter()-t_sd:.1f}s)", flush=True)

    total_s = time.perf_counter() - t_train_start
    pdf = pd.DataFrame(pred_rows)
    pdf.to_csv(out_dir / "g8_simplified_predictions.csv", index=False)

    pdf["pred"] = (pdf["prob"] >= pdf["threshold"]).astype(int)
    per_sub_seed = pdf.groupby(["subject", "seed"]).apply(
        lambda g: pd.Series({"ba": balanced_accuracy_score(g["y_true"], g["pred"]) * 100.0,
                             "au": roc_auc_score(g["y_true"], g["logit"])})
    ).reset_index()
    per_sub = per_sub_seed.groupby("subject")[["ba", "au"]].mean()
    bm, blo, bhi = bca_ci(per_sub["ba"].values); am, alo, ahi = bca_ci(per_sub["au"].values)

    r4_subs, r6_subs = [], []
    for s in uniq_subs:
        r4_s, r6_s = [], []
        for sd in range(5):
            gs = pdf[(pdf["seed"] == sd) & (pdf["subject"] == s)]
            lv, yt = gs["logit"].values, gs["y_true"].values
            z_s = (lv - np.median(lv)) / max(1e-6, np.percentile(lv, 75) - np.percentile(lv, 25))
            r4_s.append(balanced_accuracy_score(yt, (z_s >= 0.0).astype(int)) * 100.0)
            r6_s.append(balanced_accuracy_score(yt, (lv >= opt_logit_thr(yt, lv)).astype(int)) * 100.0)
        r4_subs.append(float(np.mean(r4_s))); r6_subs.append(float(np.mean(r6_s)))

    summary = {
        "model": "GazeGraph Simplified (Post Hoc: wPLI + 2 GraphConv + Attention)",
        "n_params": int(n_params), "bal_acc_R2": bm, "ba_lo": blo, "ba_hi": bhi,
        "auroc": am, "au_lo": alo, "au_hi": ahi,
        "seed_sd_bal_acc": float(per_sub_seed.groupby("seed")["ba"].mean().std()),
        "bal_acc_R4_TTA": float(np.mean(r4_subs)), "bal_acc_R6_oracle": float(np.mean(r6_subs)),
        "total_train_time_s_145folds": round(total_s, 1),
        "forward_ms_per_window": round(float(np.median(inf_times_ms)), 3),
    }

    v7_p = r / "runs" / "v7" / "master_predictions_v7.csv"
    if v7_p.exists():
        dv7 = pd.read_csv(v7_p)
        gg = dv7[(dv7["model"] == "GazeGraph") & (dv7["variant"] == "canonical_M1")].copy()
        gg["pred"] = (gg["prob"] >= gg["threshold"]).astype(int)
        gg_sub = gg.groupby(["subject", "seed"]).apply(
            lambda g: pd.Series({"ba": balanced_accuracy_score(g["y_true"], g["pred"]) * 100.0,
                                 "au": roc_auc_score(g["y_true"], g["logit"])})
        ).groupby("subject").mean()
        ci = per_sub.index.intersection(gg_sub.index)
        d_ba, d_au = (per_sub.loc[ci, "ba"] - gg_sub.loc[ci, "ba"]).values, (per_sub.loc[ci, "au"] - gg_sub.loc[ci, "au"]).values
        summary["delta_ba_vs_canonical_gg"] = float(np.mean(d_ba))
        summary["p_wilcoxon_ba_vs_gg"] = float(wilcoxon(d_ba).pvalue)
        summary["delta_au_vs_canonical_gg"] = float(np.mean(d_au))
        summary["p_wilcoxon_au_vs_gg"] = float(wilcoxon(d_au).pvalue)

    (out_dir / "g8_simplified_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n" + "=" * 90)
    print(" [PASS G8 SIMPLIFIED POST-HOC SUMMARY]")
    print(json.dumps(summary, indent=2))
    print("-" * 72)


if __name__ == "__main__":
    main()
