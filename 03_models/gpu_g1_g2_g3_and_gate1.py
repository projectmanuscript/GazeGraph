#!/usr/bin/env python3
# Module: 05_bootstrapping_and_statistics/26_gpu_g1_g2_g3_and_gate1.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 05_bootstrapping_and_statistics/26_gpu_g1_g2_g3_and_gate1.py

"""
V7 Module 10 -- GPU Batch 3c: G1-G3 (Same Batch) + Step 3 Checkpoints + Step 6 GATE 1 (D0-D8)
  - G1 (Canonical GazeGraph V6, 29 LOSO x 5 seeds = 145 folds):
      Saves EVERY fold checkpoint (.pt), train/val/test subject lists, inner-fold threshold,
      temperature (temp_a, temp_b), RobustScaler params, and predictions in Step 2 schema.
  - G2 (Spectral-Only, 5 seeds): Adjacency = Identity, edge stream off (`no_edge_stream`).
  - G3 (Connectivity-Only, 5 seeds): Nodal spectral power replaced by wPLI/AEC node strength.
  - Step 6 GATE 1 (D0-D8 + 5-Seed Test-Time Artefact Masks): strictly test-time on G1 checkpoints.
"""
import argparse
import gc
import importlib.util
import json
import re
import sys
import time
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import bootstrap
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

BOOT_SEED = 2027
SUBS_29 = [f"sub-{i:02d}" for i in range(1, 31) if i != 6]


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


def load_canonical_priors(root: Path, ch_names: list, device: torch.device):
    for sc_name in ["run_v6_master_pipeline.py", "v6_fasttrack_worker.py", "unified_gazegraph_core.py", "gazegraph_superior_core.py"]:
        sc_p = root / "scripts" / sc_name
        if not sc_p.exists():
            continue
        try:
            spec = importlib.util.spec_from_file_location(f"priors_{sc_p.stem}", str(sc_p))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for fn_name in ("build_priors", "get_priors", "build_sensor_priors", "build_electrode_priors",
                            "get_region_and_pos", "make_region_pos", "build_spatial_priors"):
                fn = getattr(mod, fn_name, None)
                if callable(fn):
                    for call_args in [(ch_names, device), (ch_names,), (device,), ()]:
                        try:
                            res = fn(*call_args)
                            if isinstance(res, tuple) and len(res) == 2:
                                r_t, p_t = res
                                if hasattr(r_t, "shape") and len(r_t) == len(ch_names):
                                    print(f"[PRIORS] Loaded exact (reg, pos) via {sc_name}::{fn_name}()", flush=True)
                                    return r_t.to(device=device, dtype=torch.long), p_t.to(device=device, dtype=torch.float32)
                        except TypeError:
                            continue
        except Exception:
            continue

    print("[PRIORS] Using MNE standard_1005 3D coordinates + 6 canonical EEG lobes", flush=True)
    import mne
    mont = mne.channels.make_standard_montage("standard_1005")
    pos_map = {k.lower(): v for k, v in mont.get_positions()["ch_pos"].items()}
    reg = np.zeros(len(ch_names), dtype=np.int64)
    pos = np.zeros((len(ch_names), 3), dtype=np.float32)
    for i, c in enumerate(ch_names):
        cl = str(c).strip().lower()
        if cl in pos_map:
            pos[i] = pos_map[cl].astype(np.float32)
        if re.match(r"^(fp|af|f[0-9z])", cl): reg[i] = 0
        elif re.match(r"^(fc|c[0-9z])", cl): reg[i] = 1
        elif re.match(r"^(ft|t[0-9]|tp)", cl): reg[i] = 2
        elif re.match(r"^(cp|p[0-9z])", cl): reg[i] = 3
        elif re.match(r"^(po|o[0-9z]|iz)", cl): reg[i] = 4
        else: reg[i] = 5
    return torch.tensor(reg, dtype=torch.long, device=device), torch.tensor(pos, dtype=torch.float32, device=device)


def build_window_meta(subs, y):
    N = len(y)
    win_idx, t_start = np.zeros(N, dtype=int), np.zeros(N, dtype=float)
    for s in sorted(pd.unique(subs)):
        idx = np.where(subs == s)[0]
        win_idx[idx] = np.arange(len(idx))
        for bv in (0, 1):
            bi = idx[y[idx] == bv]
            t_start[bi] = np.arange(len(bi)) * 5.0
    return win_idx, t_start


def get_canonical_inner_split(subs_tr: np.ndarray, seed: int):
    u_subs = np.unique(subs_tr)
    perm_subs = np.random.default_rng(42).permutation(u_subs)
    n_rot = min(5, max(2, len(u_subs)))
    sub_to_fold = {s: i % n_rot for i, s in enumerate(perm_subs)}
    va_rel = np.array([sub_to_fold[s] == (seed % n_rot) for s in subs_tr])
    return ~va_rel, va_rel


def run_eval_with_saved_model(model, X_te_bsa, Aw_te, Aa_te, c_te, cm_te, nm_te, subs_te,
                              M_temporal: int, ablation: str, device: torch.device):
    import gazegraph_superior_core as ggc
    use_amp = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    store_dtype = amp_dtype if use_amp else torch.float32
    model = model.to(device); model.eval()

    def _to_gpu(arr, dt):
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=dt)

    X_t, Aw_t, Aa_t = _to_gpu(X_te_bsa, store_dtype), _to_gpu(Aw_te, store_dtype), _to_gpu(Aa_te, store_dtype)
    c_t = _to_gpu(c_te, store_dtype)
    cm_t = _to_gpu(cm_te.astype(np.float32)[:, None], store_dtype)
    nm_t = _to_gpu(nm_te, torch.bool)

    si = np.arange(len(subs_te))
    seq_mat = ggc.build_causal_index_matrix(subs_te, y=None, M=M_temporal)
    idx_mb, seq_mb, _ = ggc._build_megabatch_causal([(torch.tensor(si, dtype=torch.long, device=device),
                                                      torch.tensor(seq_mat, dtype=torch.long, device=device))])
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
        out = model(X_t[idx_mb], Aw_t[idx_mb], Aa_t[idx_mb], c_t[idx_mb], cm_t[idx_mb], nm_t[idx_mb],
                    seq_idx_t=seq_mb, M_temporal=M_temporal, ablation=ablation, grl_alpha=0.0)
        return out["logit"].float().cpu().numpy()


def prepare_variant_data(data_orig: dict, task_name: str):
    import gazegraph_superior_core as ggc
    if task_name == "g1":
        X_inv = ggc.extract_neuro_11ch(data_orig["X_node"], data_orig["A_wpli"], data_orig["A_aec"], data_orig["node_mask"])
        return data_orig, X_inv, "full", "GazeGraph", "g1_canonical_rerun"

    if task_name == "g2":
        d = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in data_orig.items()}
        N, B, C, _ = d["A_wpli"].shape
        eye_all = np.broadcast_to(np.eye(C, dtype=np.float16)[None, None, :, :], (N, B, C, C)).copy()
        nm = d["node_mask"].astype(bool)
        for ci in range(C):
            eye_all[~nm[:, ci], :, ci, ci] = 0.0
        d["A_wpli"], d["A_aec"] = eye_all, eye_all.copy()
        X_inv = ggc.extract_neuro_11ch(d["X_node"], d["A_wpli"], d["A_aec"], d["node_mask"])
        return d, X_inv, "no_edge_stream", "GazeGraph (Spectral-Only G2)", "g2_spectral_only"

    if task_name == "g3":
        d = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in data_orig.items()}
        nm = d["node_mask"].astype(bool)
        Aw, Aa = d["A_wpli"].astype(np.float32), d["A_aec"].astype(np.float32)
        denom = np.maximum(1.0, nm.sum(axis=-1, keepdims=True) - 1.0)[:, None, :]
        X_conn = np.zeros_like(d["X_node"], dtype=np.float32)
        X_conn[:, :, :, 0] = Aw.sum(axis=-1) / denom
        X_conn[:, :, :, 1] = Aa.sum(axis=-1) / denom
        X_conn[:, :, :, 2] = np.maximum(Aw, 0.0).max(axis=-1)
        X_conn[:, :, :, 3] = np.maximum(Aa, 0.0).max(axis=-1)
        X_conn *= nm[:, None, :, None].astype(np.float32)
        d["X_node"] = X_conn
        X_inv = ggc.extract_neuro_11ch(d["X_node"], d["A_wpli"], d["A_aec"], d["node_mask"])
        return d, X_inv, "full", "GazeGraph (Connectivity-Only G3)", "g3_connectivity_only"
    raise ValueError(task_name)


def run_train_task(task_name: str, data_orig: dict, reg, pos, seeds: list, out_root: Path, device: torch.device, epochs: int = 18):
    import gazegraph_superior_core as ggc
    d, X_inv_all, ablation, model_label, variant_tag = prepare_variant_data(data_orig, task_name)
    subs = np.array([norm_sub(s) for s in d["subs"]])
    y = d["y"].astype(int).ravel()
    win_idx, t_start = build_window_meta(subs, y)

    task_dir = out_root / f"batch3_{task_name}"
    ckpt_dir = out_root / "checkpoints_g1" if task_name == "g1" else (task_dir / "shards")
    pred_sh_dir = task_dir / "pred_shards"
    ckpt_dir.mkdir(parents=True, exist_ok=True); pred_sh_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 90)
    print(f" [{task_name.upper()}] {model_label} | ablation={ablation} | M=3 | epochs={epochs} | seeds={seeds} | {device}")
    print("=" * 90, flush=True)

    t0_all = time.perf_counter()
    for sd in seeds:
        t_sd = time.perf_counter()
        ba_inner_l, ba_05_l, au_l = [], [], []
        for s in SUBS_29:
            sh_csv = pred_sh_dir / f"{s}__s{sd}.csv"
            ckpt_pt = ckpt_dir / f"{s}__s{sd}.pt"
            need_ckpt = (task_name == "g1")

            if sh_csv.exists() and (not need_ckpt or ckpt_pt.exists()):
                df_sh = pd.read_csv(sh_csv)
                yt, pr, th = df_sh["y_true"].values.astype(int), df_sh["prob"].values.astype(float), df_sh["threshold"].values.astype(float)
                ba_inner_l.append(balanced_accuracy_score(yt, (pr >= th).astype(int)) * 100.0)
                ba_05_l.append(balanced_accuracy_score(yt, (pr >= 0.5).astype(int)) * 100.0)
                au_l.append(roc_auc_score(yt, df_sh["logit"].values.astype(float)))
                continue

            tr_indices, idx_te = np.where(subs != s)[0], np.where(subs == s)[0]
            tr_rel, va_rel = get_canonical_inner_split(subs[tr_indices], sd)
            idx_intr, idx_inva = tr_indices[tr_rel], tr_indices[va_rel]

            va_lg, te_lg, _, _, _, saved_m = ggc._train_single_inner_split(
                d, X_inv_all, idx_intr, idx_inva, idx_te, reg, pos,
                ablation=ablation, M_temporal=3, epochs=epochs, pretrain_epochs=1,
                seed=sd * 31 + 7, gamma_bsa=3.5, beta_rex=1.5, lam_inv=0.16, lam_l2=0.010,
                return_model=need_ckpt,
            )
            temp_a, temp_b = ggc.fit_temperature_only(va_lg, y[idx_inva])
            va_probs = expit(np.clip(temp_a * va_lg + temp_b, -20.0, 20.0))
            te_lg_cal = np.clip(temp_a * te_lg + temp_b, -20.0, 20.0)
            te_probs = expit(te_lg_cal)
            tau_inner = opt_threshold(y[idx_inva], va_probs)

            if need_ckpt and saved_m is not None:
                cm_intr = ((d["c_mask"][idx_intr, 0] if d["c_mask"].ndim > 1 else d["c_mask"][idx_intr]) >= 0.5)
                c_scaler = RobustScaler()
                c_fit = d["c"][idx_intr].astype(np.float32)
                c_scaler.fit(c_fit[cm_intr] if np.sum(cm_intr) > 10 else c_fit)
                torch.save({
                    "state_dict": {k: v.cpu() for k, v in saved_m.state_dict().items()},
                    "train_subjects": sorted(np.unique(subs[idx_intr]).tolist()),
                    "val_subjects": sorted(np.unique(subs[idx_inva]).tolist()),
                    "test_subject": s, "idx_intr": idx_intr, "idx_inva": idx_inva, "idx_te": idx_te,
                    "seed": int(sd), "M_temporal": 3, "ablation": ablation,
                    "tau_inner": float(tau_inner), "temp_a": float(temp_a), "temp_b": float(temp_b),
                    "c_scaler_center": c_scaler.center_.astype(np.float32),
                    "c_scaler_scale": c_scaler.scale_.astype(np.float32),
                    "d_in": int(X_inv_all.shape[-1]), "d_ctx": int(d["c"].shape[-1]), "d_nuis": int(d["n"].shape[-1]),
                }, ckpt_pt)
                del saved_m

            pd.DataFrame([{
                "run_id": f"v7_{task_name}", "model": model_label, "variant": variant_tag,
                "seed": int(sd), "subject": s, "window_idx": int(win_idx[g_i]),
                "block": "phone" if y[g_i] == 1 else "video", "t_start_s": float(t_start[g_i]),
                "y_true": int(y[g_i]), "prob": float(te_probs[j]), "logit": float(te_lg_cal[j]),
                "threshold": float(tau_inner), "config_hash": f"M3_ep{epochs}",
            } for j, g_i in enumerate(idx_te)]).to_csv(sh_csv, index=False)

            ba_inner_l.append(balanced_accuracy_score(y[idx_te], (te_probs >= tau_inner).astype(int)) * 100.0)
            ba_05_l.append(balanced_accuracy_score(y[idx_te], (te_probs >= 0.5).astype(int)) * 100.0)
            au_l.append(roc_auc_score(y[idx_te], te_lg_cal))
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        print(f"  [{task_name.upper()} Seed {sd}] BalAcc(inner)={np.mean(ba_inner_l):.2f}% | BalAcc(0.5)={np.mean(ba_05_l):.2f}% | AUROC={np.mean(au_l):.4f} ({time.perf_counter()-t_sd:.1f}s)", flush=True)

    all_fs = sorted(pred_sh_dir.glob("*.csv"))
    if all_fs:
        full_df = pd.concat([pd.read_csv(f) for f in all_fs], ignore_index=True)
        full_df.to_csv(task_dir / f"{task_name}_predictions.csv", index=False)
        full_df["pred"] = (full_df["prob"] >= full_df["threshold"]).astype(int)
        ps = full_df.groupby(["subject", "seed"]).apply(
            lambda g: pd.Series({"ba": balanced_accuracy_score(g["y_true"], g["pred"]) * 100.0,
                                 "ba05": balanced_accuracy_score(g["y_true"], (g["prob"] >= 0.5).astype(int)) * 100.0,
                                 "au": roc_auc_score(g["y_true"], g["logit"])})
        ).groupby("subject").mean()
        bm, blo, bhi = bca_ci(ps["ba"].values); bm05, _, _ = bca_ci(ps["ba05"].values); am, alo, ahi = bca_ci(ps["au"].values)
        print(f"\n[SUMMARY {task_name.upper()}] {len(all_fs)} folds ({time.perf_counter()-t0_all:.0f}s) -> "
              f"BalAcc(inner)={bm:.2f}% [{blo:.2f}, {bhi:.2f}] | BalAcc(0.5)={bm05:.2f}% | AUROC={am:.4f} [{alo:.4f}, {ahi:.4f}]", flush=True)


def run_gate1_destruction_gazegraph(data_orig: dict, reg, pos, out_root: Path, device: torch.device):
    import gazegraph_superior_core as ggc
    ckpt_dir = out_root / "checkpoints_g1"
    ckpts = sorted(ckpt_dir.glob("*.pt"))
    if not ckpts:
        print("[SKIP GATE 1] No G1 checkpoints found! Run --tasks g1 first.", flush=True)
        return

    print("\n" + "=" * 94)
    print(f" STEP 6 (GATE 1 -- GAZEGRAPH): INPUT-DESTRUCTION D0-D8 & ARTEFACT MASKS ({len(ckpts)} CHECKPOINTS)")
    print("=" * 94, flush=True)

    subs = np.array([norm_sub(s) for s in data_orig["subs"]])
    y = data_orig["y"].astype(int).ravel()
    ch_names = [str(c).strip() for c in data_orig["ch_names"]]
    X_inv_clean = ggc.extract_neuro_11ch(data_orig["X_node"], data_orig["A_wpli"], data_orig["A_aec"], data_orig["node_mask"])

    pf_idx = [i for i, c in enumerate(ch_names) if re.match(r"^(Fp1|Fp2|Fpz|AF3|AF4|AF7|AF8)$", c, re.I)]
    tm_idx = [i for i, c in enumerate(ch_names) if re.match(r"^(FT7|FT8|FT9|FT10|T7|T8|TP7|TP8|TP9|TP10|T3|T4|T5|T6)$", c, re.I)]

    tests = [
        "D0_none_repro", "D1_eeg_noise_ctx_zero", "D2_eeg_noise_ctx_kept", "D3_channel_perm",
        "D4_conn_const_train_mean", "D5_conn_sym_shuffled", "D6_node_spec_train_mean",
        "D7_ctx_random_train", "D8_mask_50pct", "D8_mask_70pct", "D8_mask_90pct",
        "Mask_no_prefrontal_7ch", "Mask_no_temporal_10ch", "Mask_no_gamma",
    ]
    recs = []
    for ci_k, ck_p in enumerate(ckpts):
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        s, sd = ck["test_subject"], int(ck["seed"])
        idx_intr, idx_te = ck["idx_intr"], ck["idx_te"]
        tau_inner, temp_a, temp_b = float(ck["tau_inner"]), float(ck["temp_a"]), float(ck["temp_b"])

        model = ggc.GazeGraphSuperior(region_idx=reg, node_pos_3d=pos,
                                      d_in=ck["d_in"], d_ctx=ck["d_ctx"], d_nuis=ck["d_nuis"]).to(device)
        model.load_state_dict({k: v.to(device) for k, v in ck["state_dict"].items()})
        model.eval()

        nm_intr, y_intr, subs_intr, X_inv_intr = data_orig["node_mask"][idx_intr], y[idx_intr], subs[idx_intr], X_inv_clean[idx_intr]
        Aw_tr_mean = data_orig["A_wpli"][idx_intr].astype(np.float32).mean(axis=0, keepdims=True)
        Aa_tr_mean = data_orig["A_aec"][idx_intr].astype(np.float32).mean(axis=0, keepdims=True)
        Xn_tr_mean = data_orig["X_node"][idx_intr].astype(np.float32).mean(axis=0, keepdims=True)

        c_center = ck["c_scaler_center"]
        c_scale_safe = np.where(np.abs(ck["c_scaler_scale"]) < 1e-8, 1.0, ck["c_scaler_scale"])

        def scale_c(c_raw, cm_bool):
            arr = np.clip((c_raw.astype(np.float32) - c_center) / c_scale_safe, -5.0, 5.0).astype(np.float32)
            arr[~cm_bool, :6] = 0.0
            return arr

        Xn_te0, Aw_te0, Aa_te0 = data_orig["X_node"][idx_te].astype(np.float32), data_orig["A_wpli"][idx_te].astype(np.float32), data_orig["A_aec"][idx_te].astype(np.float32)
        nm_te0, c_te0 = data_orig["node_mask"][idx_te].copy(), data_orig["c"][idx_te].astype(np.float32)
        cm_raw = data_orig["c_mask"][idx_te]
        cm_te0 = ((cm_raw[:, 0] if cm_raw.ndim > 1 else cm_raw) >= 0.5)
        y_te, subs_te = y[idx_te], subs[idx_te]
        n_te, B, C, _ = Xn_te0.shape
        rng = np.random.default_rng(5000 + sd * 97 + ci_k)

        for tname in tests:
            Xn_t, Aw_t, Aa_t, nm_t = Xn_te0.copy(), Aw_te0.copy(), Aa_te0.copy(), nm_te0.copy()
            c_t_raw, cm_t = c_te0.copy(), cm_te0.copy()

            if tname in ("D1_eeg_noise_ctx_zero", "D2_eeg_noise_ctx_kept"):
                Xn_t = rng.normal(Xn_t.mean(axis=0, keepdims=True), np.maximum(Xn_t.std(axis=0, keepdims=True), 1e-5), size=Xn_t.shape).astype(np.float32) * nm_t[:, None, :, None]
                iu, ju = np.triu_indices(C, k=1)
                for b_i in range(B):
                    for M_arr, lo_c, hi_c in [(Aw_t, 0.0, 1.0), (Aa_t, -1.0, 1.0)]:
                        vals = M_arr[:, b_i, iu, ju]
                        rn = np.clip(rng.normal(vals.mean(), max(vals.std(), 1e-4), size=vals.shape), lo_c, hi_c)
                        M_arr[:, b_i] = 0.0; M_arr[:, b_i, iu, ju] = rn; M_arr[:, b_i, ju, iu] = rn
                        M_arr[:, b_i] *= (nm_t[:, :, None] & nm_t[:, None, :])
                if tname == "D1_eeg_noise_ctx_zero":
                    c_t_raw[:] = 0.0; cm_t[:] = False
            elif tname == "D3_channel_perm":
                for w in range(n_te):
                    p_ch = rng.permutation(C)
                    Xn_t[w] = Xn_t[w][:, p_ch, :]
                    Aw_t[w] = Aw_t[w][:, p_ch, :][:, :, p_ch]
                    Aa_t[w] = Aa_t[w][:, p_ch, :][:, :, p_ch]
                    nm_t[w] = nm_t[w, p_ch]
            elif tname == "D4_conn_const_train_mean":
                Aw_t = np.broadcast_to(Aw_tr_mean, Aw_t.shape).copy() * (nm_t[:, None, :, None] & nm_t[:, None, None, :])
                Aa_t = np.broadcast_to(Aa_tr_mean, Aa_t.shape).copy() * (nm_t[:, None, :, None] & nm_t[:, None, None, :])
            elif tname == "D5_conn_sym_shuffled":
                iu, ju = np.triu_indices(C, k=1)
                for w in range(n_te):
                    for b_i in range(B):
                        for M_arr in (Aw_t, Aa_t):
                            ev = M_arr[w, b_i, iu, ju].copy(); rng.shuffle(ev)
                            M_arr[w, b_i] = 0.0; M_arr[w, b_i, iu, ju] = ev; M_arr[w, b_i, ju, iu] = ev
            elif tname == "D6_node_spec_train_mean":
                Xn_t = np.broadcast_to(Xn_tr_mean, Xn_t.shape).copy() * nm_t[:, None, :, None]
            elif tname == "D7_ctx_random_train":
                draw = rng.choice(idx_intr, size=n_te, replace=True)
                c_t_raw = data_orig["c"][draw].astype(np.float32)
                cm_d = data_orig["c_mask"][draw]
                cm_t = ((cm_d[:, 0] if cm_d.ndim > 1 else cm_d) >= 0.5)
            elif tname.startswith("D8_mask_"):
                frac = float(tname.split("_")[-1].replace("pct", "")) / 100.0
                for w in range(n_te):
                    vc = np.where(nm_t[w])[0]
                    nd = int(round(frac * len(vc)))
                    if nd > 0:
                        nm_t[w, rng.choice(vc, size=min(nd, len(vc) - 1), replace=False)] = False
                Xn_t *= nm_t[:, None, :, None]; Aw_t *= (nm_t[:, None, :, None] & nm_t[:, None, None, :]); Aa_t *= (nm_t[:, None, :, None] & nm_t[:, None, None, :])
            elif tname == "Mask_no_prefrontal_7ch":
                nm_t[:, pf_idx] = False
                Xn_t *= nm_t[:, None, :, None]; Aw_t *= (nm_t[:, None, :, None] & nm_t[:, None, None, :]); Aa_t *= (nm_t[:, None, :, None] & nm_t[:, None, None, :])
            elif tname == "Mask_no_temporal_10ch":
                nm_t[:, tm_idx] = False
                Xn_t *= nm_t[:, None, :, None]; Aw_t *= (nm_t[:, None, :, None] & nm_t[:, None, None, :]); Aa_t *= (nm_t[:, None, :, None] & nm_t[:, None, None, :])
            elif tname == "Mask_no_gamma":
                Xn_t[:, 4] = 0.0; Aw_t[:, 4] = 0.0; Aa_t[:, 4] = 0.0

            X_inv_te_p = X_inv_clean[idx_te] if tname in ("D0_none_repro", "D7_ctx_random_train") else ggc.extract_neuro_11ch(Xn_t, Aw_t, Aa_t, nm_t)
            _, X_te_bsa = ggc.fit_apply_node_bsa(X_inv_intr, nm_intr, y_intr, subs_intr,
                                                 [X_inv_intr, X_inv_te_p], [nm_intr, nm_t],
                                                 gamma_bsa=3.5, gamma_hi_osc=9.0)
            c_te_s = np.zeros_like(c_t_raw, dtype=np.float32) if tname == "D1_eeg_noise_ctx_zero" else scale_c(c_t_raw, cm_t)
            raw_lg = run_eval_with_saved_model(model, X_te_bsa, Aw_t, Aa_t, c_te_s, cm_t, nm_t, subs_te, M_temporal=3, ablation="full", device=device)
            cal_lg = np.clip(temp_a * raw_lg + temp_b, -20.0, 20.0)
            probs = expit(cal_lg)
            recs.append({"subject": s, "seed": sd, "test": tname,
                         "bal_acc": balanced_accuracy_score(y_te, (probs >= tau_inner).astype(int)) * 100.0,
                         "auroc": roc_auc_score(y_te, cal_lg)})
        if (ci_k + 1) % 29 == 0 or (ci_k + 1) == len(ckpts):
            print(f"  [GATE 1 Progress] Evaluated {ci_k + 1}/{len(ckpts)} checkpoints ...", flush=True)

    rdf = pd.DataFrame(recs)
    out_dir = out_root / "step6_gate1"
    out_dir.mkdir(parents=True, exist_ok=True)
    rdf.to_csv(out_dir / "step6_gate1_gazegraph_raw_folds.csv", index=False)

    per_sub = rdf.groupby(["test", "subject"], as_index=False)[["bal_acc", "auroc"]].mean()
    d0_sub = per_sub[per_sub["test"] == "D0_none_repro"].set_index("subject")
    sum_rows = []
    for tname in tests:
        sub_t = per_sub[per_sub["test"] == tname].set_index("subject")
        ci = sub_t.index.intersection(d0_sub.index)
        bm, blo, bhi = bca_ci(sub_t.loc[ci, "bal_acc"].values); am, alo, ahi = bca_ci(sub_t.loc[ci, "auroc"].values)
        dba, dblo, dbhi = bca_ci((sub_t.loc[ci, "bal_acc"] - d0_sub.loc[ci, "bal_acc"]).values)
        dau, dalo, dahi = bca_ci((sub_t.loc[ci, "auroc"] - d0_sub.loc[ci, "auroc"]).values)
        sum_rows.append({"test": tname, "n_subs": len(ci), "bal_acc": bm, "ba_lo": blo, "ba_hi": bhi,
                         "delta_ba_vs_D0": dba, "dba_lo": dblo, "dba_hi": dbhi,
                         "auroc": am, "au_lo": alo, "au_hi": ahi, "delta_au_vs_D0": dau, "dau_lo": dalo, "dau_hi": dahi})
    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(out_dir / "step6_gate1_gazegraph_summary.csv", index=False)
    print("\n" + "=" * 94)
    print(" STEP 6 (GATE 1 -- GAZEGRAPH) INPUT-DESTRUCTION CONTROLS TABLE")
    print("-" * 72)
    print(sdf[["test", "bal_acc", "delta_ba_vs_D0", "dba_lo", "dba_hi", "auroc", "delta_au_vs_D0"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    d1_ba = float(sdf.loc[sdf["test"] == "D1_eeg_noise_ctx_zero", "bal_acc"].iloc[0])
    d1_au = float(sdf.loc[sdf["test"] == "D1_eeg_noise_ctx_zero", "auroc"].iloc[0])
    verdict = "PASS (in [45%, 55%] -> ZERO NON-EEG LEAKAGE!)" if (45.0 <= d1_ba <= 55.0) else "FAIL (>=60% -> INVESTIGATE LEAKAGE PATH!)"
    print(f"\n  >>> [GATE 1 VERDICT] D1 = {d1_ba:.2f}% (AUROC={d1_au:.4f}) -> {verdict} <<<\n", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tasks", default="g1,g2,g3,gate1")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=18)
    args = ap.parse_args()

    r = Path(args.root)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    tasks = [t.strip().lower() for t in args.tasks.split(",") if t.strip()]

    z = np.load(r / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    data_orig = {k: z[k] for k in z.files}
    reg, pos = load_canonical_priors(r, [str(c).strip() for c in data_orig["ch_names"]], device)
    out_root = r / "runs" / "v7"
    out_root.mkdir(parents=True, exist_ok=True)

    for t in tasks:
        if t in ("g1", "g2", "g3"):
            run_train_task(t, data_orig, reg, pos, seeds, out_root, device, epochs=args.epochs)
        elif t == "gate1":
            run_gate1_destruction_gazegraph(data_orig, reg, pos, out_root, device)


if __name__ == "__main__":
    main()
