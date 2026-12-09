#!/usr/bin/env python3
# Module: 06_ablations_and_mechanisms/01_stage2_dual_a30_step7a_and_step9.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 06_ablations_and_mechanisms/01_stage2_dual_a30_step7a_and_step9.py

"""
V9 Stage 2 -- Dual NVIDIA A30 Batched Inference on All 145 Canonical Checkpoints:
  - Step 7a: Split Test-Time Knockouts (Spectral 0-5 [X_inv ch 0-8] vs
             Connectivity-Summary Nodes [X_inv ch 9-10] vs Adjacency D4/D5 vs
             Full Connectivity Knockout vs D0-D3, D6, D7) -- R2, R4 & AUROC.
  - Step 9 : Identical-Mask Channel Loss (0%, 50%, 70%, 90%; 10 locked masks/subject)
             applied identically to GazeGraph (145 checkpoints) & Canonical Band Power + LR
             (masked channels set to training-fold mean) -- R2, R4, AUROC + exact paired Wilcoxon p.
"""
import argparse
import gc
import importlib.util
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
V7 = ROOT / "runs" / "v7"
OUT = ROOT / "runs" / "v9_canonical_7776" / "stage2_inference"
TAB = ROOT / "runs" / "v9_canonical_7776" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "v7_pipeline"))
sys.path.insert(0, str(ROOT / "v9_pipeline"))

import metrics_core_v9 as mc

SUBS_29 = [f"sub-{i:02d}" for i in range(1, 31) if i != 6]
LOSS_LEVELS = [50, 70, 90]
N_MASKS = 10
MASK_SEED = 202709

KO_TESTS = [
    "D0_clean_repro",
    "D1_eeg_noise_ctx_zero",
    "D2_eeg_noise_ctx_kept",
    "D3_channel_perm",
    "KO_7a_spectral_0to5_only",
    "KO_7a_conn_summaries_6to9_only",
    "D4_conn_mat_constant",
    "D5_conn_mat_shuffled",
    "KO_7a_all_connectivity_mat_and_deg",
    "D6_all_node_features",
    "D7_ctx_randomised",
]


def configure_a30_ieee():
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    elif hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "conv") and hasattr(torch.backends.cudnn.conv, "fp32_precision"):
        torch.backends.cudnn.conv.fp32_precision = "ieee"
    elif hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_or_load_identical_masks(data_orig: dict) -> dict:
    mask_p = OUT / "identical_masks_10x29x3.npz"
    subs = np.array([mc.norm_sub(s) for s in data_orig["subs"]])
    nm_all = data_orig["node_mask"].astype(bool)

    if mask_p.exists():
        z = np.load(mask_p, allow_pickle=True)
        return {int(lvl): z[f"keep_{lvl}"].astype(bool) for lvl in LOSS_LEVELS}

    rng = np.random.default_rng(MASK_SEED)
    out = {}
    for lvl in LOSS_LEVELS:
        frac = lvl / 100.0
        keep_arr = np.zeros((len(SUBS_29), N_MASKS, nm_all.shape[1]), dtype=bool)
        for si, s in enumerate(SUBS_29):
            sub_valid = nm_all[subs == s].all(axis=0)
            vc = np.where(sub_valid)[0]
            n_drop = min(int(round(frac * len(vc))), len(vc) - 1)
            for mk in range(N_MASKS):
                k_vec = sub_valid.copy()
                k_vec[rng.choice(vc, size=n_drop, replace=False)] = False
                keep_arr[si, mk] = k_vec
        out[lvl] = keep_arr

    np.savez_compressed(mask_p, subs=np.array(SUBS_29), **{f"keep_{lvl}": out[lvl] for lvl in LOSS_LEVELS})
    print(f"  [SAVED LOCKED IDENTICAL MASKS] {mask_p.relative_to(ROOT)} (10 masks/subj x 3 levels, seed={MASK_SEED})", flush=True)
    return out


def run_gpu_shard(seeds_to_run: list[int], gpu_idx: int):
    configure_a30_ieee()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    import gazegraph_superior_core as ggc
    spec = importlib.util.spec_from_file_location("m10", str(ROOT / "v7_pipeline" / "10_gpu_g1_g2_g3_and_gate1.py"))
    m10 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m10)

    z = np.load(ROOT / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    data_orig = {k: z[k] for k in z.files}
    subs = np.array([mc.norm_sub(s) for s in data_orig["subs"]])
    y = data_orig["y"].astype(int).ravel()
    ch_names = [str(c).strip() for c in data_orig["ch_names"]]
    reg, pos = m10.load_canonical_priors(ROOT, ch_names, device)

    X_inv_clean = ggc.extract_neuro_11ch(data_orig["X_node"], data_orig["A_wpli"], data_orig["A_aec"], data_orig["node_mask"])
    masks_by_lvl = build_or_load_identical_masks(data_orig)

    sh_ko_dir = OUT / "shards_step7a_ko"
    sh_ch_dir = OUT / "shards_step9_chloss"
    sh_ko_dir.mkdir(parents=True, exist_ok=True)
    sh_ch_dir.mkdir(parents=True, exist_ok=True)

    sub_to_idx = {s: i for i, s in enumerate(SUBS_29)}
    ckpts = [(s, sd, V7 / "checkpoints_g1" / f"{s}__s{sd}.pt")
             for sd in seeds_to_run for s in SUBS_29 if (V7 / "checkpoints_g1" / f"{s}__s{sd}.pt").exists()]

    print(f"=== [GPU {gpu_idx}] Running {len(ckpts)} checkpoints (seeds={seeds_to_run}) on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} ===", flush=True)
    t0 = time.perf_counter()

    for idx_ck, (s, sd, ck_p) in enumerate(ckpts, start=1):
        ko_fp = sh_ko_dir / f"{s}__s{sd}.csv"
        ch_fp = sh_ch_dir / f"{s}__s{sd}.csv"
        if ko_fp.exists() and ch_fp.exists() and ko_fp.stat().st_size > 200 and ch_fp.stat().st_size > 200:
            continue

        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        idx_intr, idx_te = ck["idx_intr"], ck["idx_te"]
        tau_inner, temp_a, temp_b = float(ck["tau_inner"]), float(ck["temp_a"]), float(ck["temp_b"])

        model = ggc.GazeGraphSuperior(
            region_idx=reg, node_pos_3d=pos,
            d_in=ck["d_in"], d_ctx=ck["d_ctx"], d_nuis=ck["d_nuis"],
        ).to(device)
        model.load_state_dict({k: v.to(device) for k, v in ck["state_dict"].items()})
        model.eval()

        nm_intr, y_intr, subs_intr, X_inv_intr = data_orig["node_mask"][idx_intr], y[idx_intr], subs[idx_intr], X_inv_clean[idx_intr]
        Aw_tr_mean = data_orig["A_wpli"][idx_intr].astype(np.float32).mean(axis=0, keepdims=True)
        Aa_tr_mean = data_orig["A_aec"][idx_intr].astype(np.float32).mean(axis=0, keepdims=True)
        Xn_tr_mean = data_orig["X_node"][idx_intr].astype(np.float32).mean(axis=0, keepdims=True)
        Xinv_tr_mean = X_inv_intr.astype(np.float32).mean(axis=0, keepdims=True)

        c_center = ck["c_scaler_center"]
        c_scale_safe = np.where(np.abs(ck["c_scaler_scale"]) < 1e-8, 1.0, ck["c_scaler_scale"])

        def scale_c(c_raw, cm_bool):
            arr = np.clip((c_raw.astype(np.float32) - c_center) / c_scale_safe, -5.0, 5.0).astype(np.float32)
            arr[~cm_bool, :6] = 0.0
            return arr

        Xn_te0 = data_orig["X_node"][idx_te].astype(np.float32)
        Aw_te0 = data_orig["A_wpli"][idx_te].astype(np.float32)
        Aa_te0 = data_orig["A_aec"][idx_te].astype(np.float32)
        nm_te0 = data_orig["node_mask"][idx_te].astype(bool).copy()
        c_te0 = data_orig["c"][idx_te].astype(np.float32)
        cm_raw = data_orig["c_mask"][idx_te]
        cm_te0 = ((cm_raw[:, 0] if cm_raw.ndim > 1 else cm_raw) >= 0.5)
        c_te0_s = scale_c(c_te0, cm_te0)
        y_te, subs_te = y[idx_te], subs[idx_te]
        n_te, B, C, _ = Xn_te0.shape
        iu, ju = np.triu_indices(C, k=1)
        rng = np.random.default_rng(7700 + sd * 97 + sub_to_idx[s])

        pert_meta = []
        X_inv_list, nm_list, Aw_list, Aa_list, c_s_list, cm_list = [], [], [], [], [], []

        for tname in KO_TESTS:
            Xn_t, Aw_t, Aa_t, nm_t = Xn_te0.copy(), Aw_te0.copy(), Aa_te0.copy(), nm_te0.copy()
            c_s_t, cm_t = c_te0_s.copy(), cm_te0.copy()

            if tname == "D0_clean_repro":
                X_inv_p = X_inv_clean[idx_te].copy()
            elif tname in ("D1_eeg_noise_ctx_zero", "D2_eeg_noise_ctx_kept"):
                Xn_t = rng.normal(Xn_t.mean(axis=0, keepdims=True), np.maximum(Xn_t.std(axis=0, keepdims=True), 1e-5), size=Xn_t.shape).astype(np.float32) * nm_t[:, None, :, None]
                for b_i in range(B):
                    for M_arr, lo_c, hi_c in [(Aw_t, 0.0, 1.0), (Aa_t, -1.0, 1.0)]:
                        vals = M_arr[:, b_i, iu, ju]
                        rn = np.clip(rng.normal(vals.mean(), max(vals.std(), 1e-4), size=vals.shape), lo_c, hi_c)
                        M_arr[:, b_i] = 0.0; M_arr[:, b_i, iu, ju] = rn; M_arr[:, b_i, ju, iu] = rn
                        M_arr[:, b_i] *= (nm_t[:, :, None] & nm_t[:, None, :])
                X_inv_p = ggc.extract_neuro_11ch(Xn_t, Aw_t, Aa_t, nm_t)
                if tname == "D1_eeg_noise_ctx_zero":
                    c_s_t[:] = 0.0; cm_t[:] = False
            elif tname == "D3_channel_perm":
                for w in range(n_te):
                    p_ch = rng.permutation(C)
                    Xn_t[w] = Xn_t[w][:, p_ch, :]
                    Aw_t[w] = Aw_t[w][:, p_ch, :][:, :, p_ch]
                    Aa_t[w] = Aa_t[w][:, p_ch, :][:, :, p_ch]
                    nm_t[w] = nm_t[w, p_ch]
                X_inv_p = ggc.extract_neuro_11ch(Xn_t, Aw_t, Aa_t, nm_t)
            elif tname == "KO_7a_spectral_0to5_only":
                X_inv_p = X_inv_clean[idx_te].copy()
                X_inv_p[..., :9] = np.broadcast_to(Xinv_tr_mean[..., :9], X_inv_p[..., :9].shape) * nm_t[:, None, :, None]
            elif tname == "KO_7a_conn_summaries_6to9_only":
                X_inv_p = X_inv_clean[idx_te].copy()
                X_inv_p[..., 9:11] = np.broadcast_to(Xinv_tr_mean[..., 9:11], X_inv_p[..., 9:11].shape) * nm_t[:, None, :, None]
            elif tname == "D4_conn_mat_constant":
                Aw_t = np.broadcast_to(Aw_tr_mean, Aw_t.shape).copy() * (nm_t[:, None, :, None] & nm_t[:, None, None, :])
                Aa_t = np.broadcast_to(Aa_tr_mean, Aa_t.shape).copy() * (nm_t[:, None, :, None] & nm_t[:, None, None, :])
                X_inv_p = X_inv_clean[idx_te].copy()
            elif tname == "D5_conn_mat_shuffled":
                for w in range(n_te):
                    for b_i in range(B):
                        for M_arr in (Aw_t, Aa_t):
                            ev = M_arr[w, b_i, iu, ju].copy(); rng.shuffle(ev)
                            M_arr[w, b_i] = 0.0; M_arr[w, b_i, iu, ju] = ev; M_arr[w, b_i, ju, iu] = ev
                X_inv_p = X_inv_clean[idx_te].copy()
            elif tname == "KO_7a_all_connectivity_mat_and_deg":
                Aw_t = np.broadcast_to(Aw_tr_mean, Aw_t.shape).copy() * (nm_t[:, None, :, None] & nm_t[:, None, None, :])
                Aa_t = np.broadcast_to(Aa_tr_mean, Aa_t.shape).copy() * (nm_t[:, None, :, None] & nm_t[:, None, None, :])
                X_inv_p = X_inv_clean[idx_te].copy()
                X_inv_p[..., 9:11] = np.broadcast_to(Xinv_tr_mean[..., 9:11], X_inv_p[..., 9:11].shape) * nm_t[:, None, :, None]
            elif tname == "D6_all_node_features":
                Xn_t = np.broadcast_to(Xn_tr_mean, Xn_t.shape).copy() * nm_t[:, None, :, None]
                X_inv_p = ggc.extract_neuro_11ch(Xn_t, Aw_t, Aa_t, nm_t)
            elif tname == "D7_ctx_randomised":
                draw = rng.choice(idx_intr, size=n_te, replace=True)
                c_d = data_orig["c"][draw].astype(np.float32)
                cm_d = data_orig["c_mask"][draw]
                cm_t = ((cm_d[:, 0] if cm_d.ndim > 1 else cm_d) >= 0.5)
                c_s_t = scale_c(c_d, cm_t)
                X_inv_p = X_inv_clean[idx_te].copy()

            pert_meta.append(("ko", tname, -1))
            X_inv_list.append(X_inv_p); nm_list.append(nm_t)
            Aw_list.append(Aw_t); Aa_list.append(Aa_t)
            c_s_list.append(c_s_t); cm_list.append(cm_t)

        si = sub_to_idx[s]
        for lvl in LOSS_LEVELS:
            for mk in range(N_MASKS):
                keep_vec = masks_by_lvl[lvl][si, mk]
                nm_t = nm_te0 & keep_vec[None, :]
                Xn_t = Xn_te0 * nm_t[:, None, :, None]
                edge_m = (nm_t[:, None, :, None] & nm_t[:, None, None, :])
                Aw_t, Aa_t = Aw_te0 * edge_m, Aa_te0 * edge_m
                X_inv_p = ggc.extract_neuro_11ch(Xn_t, Aw_t, Aa_t, nm_t)
                pert_meta.append(("chloss", f"loss_{lvl}pct", mk))
                X_inv_list.append(X_inv_p); nm_list.append(nm_t)
                Aw_list.append(Aw_t); Aa_list.append(Aa_t)
                c_s_list.append(c_te0_s); cm_list.append(cm_te0)

        X_bsa_list = ggc.fit_apply_node_bsa(
            X_inv_intr, nm_intr, y_intr, subs_intr,
            X_inv_list, nm_list,
            gamma_bsa=3.5, gamma_hi_osc=9.0,
        )

        ko_win_rows, ch_win_rows = [], []
        with torch.inference_mode():
            for pi, (ptype, tname, mk) in enumerate(pert_meta):
                raw_lg = m10.run_eval_with_saved_model(
                    model, X_bsa_list[pi], Aw_list[pi], Aa_list[pi], c_s_list[pi], cm_list[pi], nm_list[pi],
                    subs_te, M_temporal=3, ablation="full", device=device,
                )
                cal_lg = np.clip(temp_a * raw_lg + temp_b, -20.0, 20.0)
                probs = expit(cal_lg)
                if ptype == "ko":
                    for wi in range(n_te):
                        ko_win_rows.append({
                            "test": tname, "seed": sd, "subject": s, "window_idx": wi,
                            "y_true": int(y_te[wi]), "prob": float(probs[wi]), "logit": float(cal_lg[wi]), "threshold": tau_inner,
                        })
                else:
                    lvl_v = int(tname.split("_")[1].replace("pct", ""))
                    for wi in range(n_te):
                        ch_win_rows.append({
                            "loss_pct": lvl_v, "mask_id": mk, "seed": sd, "subject": s, "window_idx": wi,
                            "y_true": int(y_te[wi]), "prob": float(probs[wi]), "logit": float(cal_lg[wi]), "threshold": tau_inner,
                        })

        pd.DataFrame(ko_win_rows).to_csv(ko_fp, index=False)
        pd.DataFrame(ch_win_rows).to_csv(ch_fp, index=False)

        if idx_ck % 10 == 0 or idx_ck == len(ckpts):
            elapsed = time.perf_counter() - t0
            eta = (elapsed / idx_ck) * (len(ckpts) - idx_ck)
            print(f"  [GPU {gpu_idx}] {idx_ck:2d}/{len(ckpts)} ({s} s{sd}) | elapsed={elapsed:.0f}s | ETA={eta:.0f}s", flush=True)

        del model, X_bsa_list, X_inv_list
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[DONE GPU {gpu_idx}] Finished seeds={seeds_to_run} in {time.perf_counter() - t0:.1f}s!", flush=True)


def run_canonical_bp_identical_masks(data_orig: dict, masks_by_lvl: dict) -> pd.DataFrame:
    print("\n--- [STEP 9 CPU] CANONICAL BAND POWER + LR ON IDENTICAL 10 MASKS/SUBJ (TRAIN-MEAN IMPUTED) ---", flush=True)
    subs = np.array([mc.norm_sub(s) for s in data_orig["subs"]])
    y = data_orig["y"].astype(int).ravel()
    active_ch = np.where(data_orig["node_mask"].astype(bool).mean(axis=0) > 0.5)[0]
    X_all = np.nan_to_num(data_orig["X_node"][:, :, active_ch, 0].astype(np.float64), nan=0.0)

    rows = []
    for si, ts in enumerate(SUBS_29):
        tr_m, te_m = (subs != ts), (subs == ts)
        X_tr_3d, y_tr = X_all[tr_m], y[tr_m]
        X_te_3d, y_te = X_all[te_m], y[te_m]
        subs_tr = subs[tr_m]
        tr_ch_mean = X_tr_3d.mean(axis=0)

        X_tr_2d = X_tr_3d.reshape(len(y_tr), -1)
        sc = RobustScaler().fit(X_tr_2d)
        X_tr_s = sc.transform(X_tr_2d)

        va_subs = sorted(np.unique(subs_tr).tolist())[::5]
        va_m = np.isin(subs_tr, va_subs)
        clf_in = LogisticRegression(C=0.20, max_iter=1000, class_weight="balanced", random_state=97).fit(X_tr_s[~va_m], y_tr[~va_m])
        p_va = clf_in.predict_proba(X_tr_s[va_m])[:, 1]
        tau_in = max(np.linspace(0.10, 0.90, 81), key=lambda t: balanced_accuracy_score(y_tr[va_m], (p_va >= t).astype(int)))

        clf = LogisticRegression(C=0.20, max_iter=1000, class_weight="balanced", random_state=97).fit(X_tr_s, y_tr)

        lg0 = clf.decision_function(sc.transform(X_te_3d.reshape(len(y_te), -1)))
        p0 = expit(np.clip(lg0, -20.0, 20.0))
        for wi in range(len(y_te)):
            rows.append({"loss_pct": 0, "mask_id": 0, "seed": 0, "subject": ts, "window_idx": wi,
                         "y_true": int(y_te[wi]), "prob": float(p0[wi]), "logit": float(lg0[wi]), "threshold": float(tau_in)})

        for lvl in LOSS_LEVELS:
            for mk in range(N_MASKS):
                drop_mask_63 = ~masks_by_lvl[lvl][si, mk, active_ch]
                X_te_m = X_te_3d.copy()
                X_te_m[:, :, drop_mask_63] = tr_ch_mean[:, drop_mask_63][None, :, :]
                lg = clf.decision_function(sc.transform(X_te_m.reshape(len(y_te), -1)))
                pr = expit(np.clip(lg, -20.0, 20.0))
                for wi in range(len(y_te)):
                    rows.append({"loss_pct": lvl, "mask_id": mk, "seed": 0, "subject": ts, "window_idx": wi,
                                 "y_true": int(y_te[wi]), "prob": float(pr[wi]), "logit": float(lg[wi]), "threshold": float(tau_in)})

    df_bp = pd.DataFrame(rows)
    df_bp.to_csv(OUT / "step9_bp_identical_masks_predictions.csv", index=False)
    print(f"  [DONE BP] Saved {len(df_bp):,} prediction rows.", flush=True)
    return df_bp


def run_summarize():
    print("\n" + "=" * 96)
    print(" V9 STAGE 2 SUMMARIZE -- STEP 7a SPLIT KNOCKOUTS & STEP 9 IDENTICAL-MASK CHANNEL LOSS")
    print("=" * 96, flush=True)

    z = np.load(ROOT / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    data_orig = {k: z[k] for k in z.files}
    masks_by_lvl = build_or_load_identical_masks(data_orig)

    sh_ko_files = sorted((OUT / "shards_step7a_ko").glob("*.csv"))
    assert len(sh_ko_files) == 145, f"Expected 145 KO shards, found {len(sh_ko_files)}"
    df_ko_all = pd.concat([pd.read_csv(f) for f in sh_ko_files], ignore_index=True)

    ps_d0 = mc.score_predictions_canonical(df_ko_all[df_ko_all["test"] == "D0_clean_repro"], compute_r3=False)[0]
    print(f"  [D0 EXACT CHECK] R2={ps_d0['R2'].mean():.3f}% (target 77.762%) | R4={ps_d0['R4'].mean():.3f}% (target 89.690%) | AUROC={ps_d0['AUROC'].mean():.4f} (target 0.9483)")

    ko_rows = []
    for tname in KO_TESTS:
        ps_t = mc.score_predictions_canonical(df_ko_all[df_ko_all["test"] == tname], compute_r3=False)[0]
        ci = ps_d0.index.intersection(ps_t.index)
        r2m, r2lo, r2hi = mc.bca_ci(ps_t.loc[ci, "R2"])
        r4m, r4lo, r4hi = mc.bca_ci(ps_t.loc[ci, "R4"])
        aum, aulo, auhi = mc.bca_ci(ps_t.loc[ci, "AUROC"])
        dr2, dr2_lo, dr2_hi = mc.bca_ci((ps_t.loc[ci, "R2"] - ps_d0.loc[ci, "R2"]).values)
        dr4, dr4_lo, dr4_hi = mc.bca_ci((ps_t.loc[ci, "R4"] - ps_d0.loc[ci, "R4"]).values)
        dau, dau_lo, dau_hi = mc.bca_ci((ps_t.loc[ci, "AUROC"] - ps_d0.loc[ci, "AUROC"]).values)
        ko_rows.append({
            "Test": tname, "n_subs": len(ci),
            "R2_BalAcc": r2m, "R2_lo": r2lo, "R2_hi": r2hi, "dR2_vs_D0": dr2, "dR2_lo": dr2_lo, "dR2_hi": dr2_hi,
            "R4_TTA": r4m, "R4_lo": r4lo, "R4_hi": r4hi, "dR4_vs_D0": dr4, "dR4_lo": dr4_lo, "dR4_hi": dr4_hi,
            "AUROC": aum, "AU_lo": aulo, "AU_hi": auhi, "dAU_vs_D0": dau, "dAU_lo": dau_lo, "dAU_hi": dau_hi,
        })
    df_ko_sum = pd.DataFrame(ko_rows)
    df_ko_sum.to_csv(TAB / "T06_step7a_split_knockouts_145ckpts.csv", index=False)
    print("\n  --- STEP 7a SPLIT KNOCKOUTS SUMMARY (145 CANONICAL CHECKPOINTS) ---")
    print(df_ko_sum[["Test", "R2_BalAcc", "dR2_vs_D0", "R4_TTA", "dR4_vs_D0", "AUROC", "dAU_vs_D0"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)

    df_bp_ch = run_canonical_bp_identical_masks(data_orig, masks_by_lvl)
    sh_ch_files = sorted((OUT / "shards_step9_chloss").glob("*.csv"))
    assert len(sh_ch_files) == 145, f"Expected 145 chloss shards, found {len(sh_ch_files)}"
    df_gg_ch = pd.concat([pd.read_csv(f) for f in sh_ch_files], ignore_index=True)

    bp_per_lvl = {0: mc.score_predictions_canonical(df_bp_ch[df_bp_ch["loss_pct"] == 0], compute_r3=False)[0]}
    gg_per_lvl = {0: ps_d0}

    for lvl in LOSS_LEVELS:
        gg_masks_ps, bp_masks_ps = [], []
        sub_gg = df_gg_ch[df_gg_ch["loss_pct"] == lvl]
        sub_bp = df_bp_ch[df_bp_ch["loss_pct"] == lvl]
        for mk in range(N_MASKS):
            gg_masks_ps.append(mc.score_predictions_canonical(sub_gg[sub_gg["mask_id"] == mk], compute_r3=False)[0])
            bp_masks_ps.append(mc.score_predictions_canonical(sub_bp[sub_bp["mask_id"] == mk], compute_r3=False)[0])
        gg_per_lvl[lvl] = pd.concat(gg_masks_ps).groupby(level=0).mean()
        bp_per_lvl[lvl] = pd.concat(bp_masks_ps).groupby(level=0).mean()

    ch_rows = []
    for lvl in [0, 50, 70, 90]:
        gp, bp = gg_per_lvl[lvl], bp_per_lvl[lvl]
        ci = gp.index.intersection(bp.index)
        g_r2, b_r2 = gp.loc[ci, "R2"].values, bp.loc[ci, "R2"].values
        g_r4, b_r4 = gp.loc[ci, "R4"].values, bp.loc[ci, "R4"].values
        g_au, b_au = gp.loc[ci, "AUROC"].values, bp.loc[ci, "AUROC"].values
        dr2, dr2_lo, dr2_hi = mc.bca_ci(g_r2 - b_r2)
        dr4, dr4_lo, dr4_hi = mc.bca_ci(g_r4 - b_r4)
        dau, dau_lo, dau_hi = mc.bca_ci(g_au - b_au)
        ch_rows.append({
            "loss_pct": lvl, "n_subs": len(ci), "masks_per_subj": 1 if lvl == 0 else N_MASKS,
            "GG_R2": float(g_r2.mean()), "GG_R2_lo": mc.bca_ci(g_r2)[1], "GG_R2_hi": mc.bca_ci(g_r2)[2],
            "BP_R2": float(b_r2.mean()), "BP_R2_lo": mc.bca_ci(b_r2)[1], "BP_R2_hi": mc.bca_ci(b_r2)[2],
            "dR2_GG_minus_BP": dr2, "dR2_lo": dr2_lo, "dR2_hi": dr2_hi, "p_R2": float(wilcoxon(g_r2 - b_r2).pvalue),
            "GG_R4": float(g_r4.mean()), "GG_R4_lo": mc.bca_ci(g_r4)[1], "GG_R4_hi": mc.bca_ci(g_r4)[2],
            "BP_R4": float(b_r4.mean()), "BP_R4_lo": mc.bca_ci(b_r4)[1], "BP_R4_hi": mc.bca_ci(b_r4)[2],
            "dR4_GG_minus_BP": dr4, "dR4_lo": dr4_lo, "dR4_hi": dr4_hi, "p_R4": float(wilcoxon(g_r4 - b_r4).pvalue),
            "GG_AUROC": float(g_au.mean()), "GG_AU_lo": mc.bca_ci(g_au)[1], "GG_AU_hi": mc.bca_ci(g_au)[2],
            "BP_AUROC": float(b_au.mean()), "BP_AU_lo": mc.bca_ci(b_au)[1], "BP_AU_hi": mc.bca_ci(b_au)[2],
            "dAU_GG_minus_BP": dau, "dAU_lo": dau_lo, "dAU_hi": dau_hi, "p_AU": float(wilcoxon(g_au - b_au).pvalue),
        })
    df_ch_sum = pd.DataFrame(ch_rows)
    df_ch_sum.to_csv(TAB / "T10b_step9_channel_loss_identical_masks.csv", index=False)
    print("\n  --- STEP 9 IDENTICAL-MASK CHANNEL LOSS (10 IDENTICAL MASKS/SUBJ, BOTH MODELS) ---")
    print(df_ch_sum[["loss_pct", "GG_R2", "BP_R2", "dR2_GG_minus_BP", "p_R2", "GG_R4", "BP_R4", "dR4_GG_minus_BP", "p_R4", "GG_AUROC", "BP_AUROC", "dAU_GG_minus_BP", "p_AU"]].to_string(
        index=False, float_format=lambda v: f"{v:.3f}"), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["gpu0", "gpu1", "summarize"])
    args = ap.parse_args()
    if args.phase == "gpu0":
        run_gpu_shard([0, 1, 2], gpu_idx=0)
    elif args.phase == "gpu1":
        run_gpu_shard([3, 4], gpu_idx=1)
    elif args.phase == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
