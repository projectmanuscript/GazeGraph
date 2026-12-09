#!/usr/bin/env python3
# Module: 06_ablations_and_mechanisms/02_stepa3c_spectral_only_chloss_dual_a30.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 06_ablations_and_mechanisms/02_stepa3c_spectral_only_chloss_dual_a30.py

"""
Step A.3(c) -- Dual-A30 IEEE-FP32 Evaluation of `s3_0_true_spectral_only` (Zero MP, 3 Seeds)
on the Exact Same 10 Locked Channel-Loss Masks/Subject (`identical_masks_10x29x3.npz`).
"""
import argparse
import gc
import importlib.util
import os
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
V9 = ROOT / "runs" / "v9_canonical_7776"
S2 = V9 / "stage2_inference"
SH_DIR = S2 / "shards_stepA3c_spec_only_chloss"
TAB = V9 / "tables"

sys.path.insert(0, str(ROOT / "v9_pipeline"))
sys.path.insert(0, str(ROOT / "scripts"))
import metrics_core_v9 as mc

SUBS_29 = [f"sub-{i:02d}" for i in range(1, 31) if i != 6]
SEEDS3 = [0, 1, 2]
LOSS_LEVELS = [50, 70, 90]
N_MASKS = 10

SPEC_S3_0 = {
    "ablation": "no_edge_stream+no_cross_band_mixer+no_jk_residual+no_context_gating+no_vrex+no_midpoint_inv",
    "gamma_bsa": 0.0,
    "beta_rex": 0.0,
    "lam_inv": 0.0,
}


def set_a30_det(seed: int):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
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


def opt_thr_probs(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_ba, best_t = -1.0, 0.5
    for t in np.linspace(0.10, 0.90, 81):
        ba = balanced_accuracy_score(y_true, (probs >= t).astype(int))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t


def install_zero_offdiag_mp_patch(ggc_module, enable: bool):
    if not hasattr(ggc_module, "_ORIG_GGS_INIT"):
        ggc_module._ORIG_GGS_INIT = ggc_module.GazeGraphSuperior.__init__
    if not enable:
        ggc_module.GazeGraphSuperior.__init__ = ggc_module._ORIG_GGS_INIT
        return

    def _zero_offdiag_hook(_mod, inputs):
        H, A_mp, *rest = inputs
        diag = torch.diagonal(A_mp, dim1=-2, dim2=-1)
        return (H, torch.diag_embed(diag), *rest)

    def _patched_init(self, *args, **kwargs):
        ggc_module._ORIG_GGS_INIT(self, *args, **kwargs)
        self.cheb1.register_forward_pre_hook(_zero_offdiag_hook)
        self.cheb2.register_forward_pre_hook(_zero_offdiag_hook)

    ggc_module.GazeGraphSuperior.__init__ = _patched_init


def run_worker(worker_idx: int, n_workers: int):
    set_a30_det(2027)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    import gazegraph_superior_core as ggc
    spec_m10 = importlib.util.spec_from_file_location("m10", str(ROOT / "v7_pipeline" / "10_gpu_g1_g2_g3_and_gate1.py"))
    m10 = importlib.util.module_from_spec(spec_m10)
    spec_m10.loader.exec_module(m10)

    SH_DIR.mkdir(parents=True, exist_ok=True)

    z = np.load(ROOT / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    d_use = {k: (z[k].copy() if isinstance(z[k], np.ndarray) else z[k]) for k in z.files}
    d_use["c"][:] = 0.0
    d_use["c_mask"][:] = 0.0
    d_use["A_wpli"][:] = 0.0
    d_use["A_aec"][:] = 0.0

    X_inv_clean = ggc.extract_neuro_11ch(d_use["X_node"], d_use["A_wpli"], d_use["A_aec"], d_use["node_mask"])
    X_inv_clean[..., 9:11] = 0.0

    subs = np.array([mc.norm_sub(s) for s in d_use["subs"]])
    y = d_use["y"].astype(int).ravel()
    ch_names = [str(c).strip() for c in d_use["ch_names"]]
    reg, pos = m10.load_canonical_priors(ROOT, ch_names, device)

    zm = np.load(S2 / "identical_masks_10x29x3.npz", allow_pickle=True)
    masks_by_lvl = {lvl: zm[f"keep_{lvl}"].astype(bool) for lvl in LOSS_LEVELS}
    sub_to_idx = {s: i for i, s in enumerate(SUBS_29)}

    all_jobs = [(sd, s) for sd in SEEDS3 for s in SUBS_29]
    my_jobs = [job for i, job in enumerate(all_jobs) if (i % n_workers) == worker_idx]

    print(f"=== [Worker {worker_idx}/{n_workers}] {len(my_jobs)} folds on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} ===", flush=True)
    t0 = time.perf_counter()
    bsa_mode = None

    install_zero_offdiag_mp_patch(ggc, enable=True)
    try:
        for ji, (sd, s) in enumerate(my_jobs, start=1):
            fp = SH_DIR / f"{s}__s{sd}.csv"
            if fp.exists() and fp.stat().st_size > 200:
                continue

            set_a30_det(sd * 31 + 7)
            tr_i, te_i = np.where(subs != s)[0], np.where(subs == s)[0]
            tr_rel, va_rel = m10.get_canonical_inner_split(subs[tr_i], sd)
            idx_intr, idx_inva = tr_i[tr_rel], tr_i[va_rel]

            va_lg, te_lg, _, _, _, model = ggc._train_single_inner_split(
                d_use, X_inv_clean, idx_intr, idx_inva, te_i, reg, pos,
                ablation=SPEC_S3_0["ablation"], M_temporal=3, epochs=18, pretrain_epochs=1,
                seed=sd * 31 + 7, gamma_bsa=0.0, beta_rex=0.0, lam_inv=0.0, lam_l2=0.010,
                return_model=True,
            )
            model = model.to(device)
            model.eval()

            ta, tb = ggc.fit_temperature_only(va_lg, y[idx_inva])
            va_p = expit(np.clip(ta * va_lg + tb, -20.0, 20.0))
            tau_inner = opt_thr_probs(y[idx_inva], va_p)

            Xn_te0 = d_use["X_node"][te_i].astype(np.float32)
            nm_te0 = d_use["node_mask"][te_i].astype(bool).copy()
            Aw_z = np.zeros_like(d_use["A_wpli"][te_i], dtype=np.float32)
            Aa_z = np.zeros_like(d_use["A_aec"][te_i], dtype=np.float32)
            c_z = np.zeros_like(d_use["c"][te_i], dtype=np.float32)
            cm_z = np.zeros(len(te_i), dtype=bool)
            y_te, subs_te = y[te_i], subs[te_i]
            n_te = len(te_i)

            if bsa_mode is None:
                with torch.inference_mode():
                    lg_raw = m10.run_eval_with_saved_model(
                        model, X_inv_clean[te_i], Aw_z, Aa_z, c_z, cm_z, nm_te0,
                        subs_te, M_temporal=3, ablation=SPEC_S3_0["ablation"], device=device,
                    )
                    X_bsa_chk = ggc.fit_apply_node_bsa(
                        X_inv_clean[idx_intr], d_use["node_mask"][idx_intr].astype(bool), y[idx_intr], subs[idx_intr],
                        [X_inv_clean[te_i]], [nm_te0], gamma_bsa=0.0, gamma_hi_osc=9.0,
                    )[0]
                    lg_bsa = m10.run_eval_with_saved_model(
                        model, X_bsa_chk, Aw_z, Aa_z, c_z, cm_z, nm_te0,
                        subs_te, M_temporal=3, ablation=SPEC_S3_0["ablation"], device=device,
                    )
                err_raw = float(np.max(np.abs(lg_raw - te_lg)))
                err_bsa = float(np.max(np.abs(lg_bsa - te_lg)))
                bsa_mode = "bsa" if err_bsa < err_raw else "raw"
                print(f"  [PARITY CHECK {s} s{sd}] err_raw={err_raw:.6f} vs err_bsa={err_bsa:.6f} -> LOCKED mode='{bsa_mode}'", flush=True)
                assert min(err_raw, err_bsa) < 1e-2, f"Parity check failed: err_raw={err_raw}, err_bsa={err_bsa}"

            si = sub_to_idx[s]
            pert_meta = [(0, 0)]
            X_inv_list = [X_inv_clean[te_i].copy()]
            nm_list = [nm_te0.copy()]

            for lvl in LOSS_LEVELS:
                for mk in range(N_MASKS):
                    keep_vec = masks_by_lvl[lvl][si, mk]
                    nm_t = nm_te0 & keep_vec[None, :]
                    Xn_t = Xn_te0 * nm_t[:, None, :, None]
                    X_inv_p = ggc.extract_neuro_11ch(Xn_t, Aw_z, Aa_z, nm_t)
                    X_inv_p[..., 9:11] = 0.0
                    pert_meta.append((lvl, mk))
                    X_inv_list.append(X_inv_p)
                    nm_list.append(nm_t)

            if bsa_mode == "bsa":
                X_eval_list = ggc.fit_apply_node_bsa(
                    X_inv_clean[idx_intr], d_use["node_mask"][idx_intr].astype(bool), y[idx_intr], subs[idx_intr],
                    X_inv_list, nm_list, gamma_bsa=0.0, gamma_hi_osc=9.0,
                )
            else:
                X_eval_list = X_inv_list

            rows = []
            with torch.inference_mode():
                for pi, (lvl_v, mk) in enumerate(pert_meta):
                    raw_lg = m10.run_eval_with_saved_model(
                        model, X_eval_list[pi], Aw_z, Aa_z, c_z, cm_z, nm_list[pi],
                        subs_te, M_temporal=3, ablation=SPEC_S3_0["ablation"], device=device,
                    )
                    cal_lg = np.clip(ta * raw_lg + tb, -20.0, 20.0)
                    probs = expit(cal_lg)
                    for wi in range(n_te):
                        rows.append({
                            "loss_pct": lvl_v, "mask_id": mk, "seed": sd, "subject": s, "window_idx": wi,
                            "y_true": int(y_te[wi]), "prob": float(probs[wi]), "logit": float(cal_lg[wi]), "threshold": tau_inner,
                        })

            pd.DataFrame(rows).to_csv(fp, index=False)
            if ji % 5 == 0 or ji == len(my_jobs):
                el = time.perf_counter() - t0
                eta = (el / ji) * (len(my_jobs) - ji)
                print(f"  [W{worker_idx}] {ji:2d}/{len(my_jobs)} ({s} s{sd}) | elapsed={el:.0f}s | ETA={eta:.0f}s", flush=True)

            del model, X_inv_list, X_eval_list
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        install_zero_offdiag_mp_patch(ggc, enable=False)

    print(f"[DONE Worker {worker_idx}] Finished {len(my_jobs)} folds in {time.perf_counter() - t0:.1f}s!", flush=True)


def run_aggregate():
    print("\n" + "=" * 94)
    print(" [STEP A.3(c) AGGREGATE] SPECTRAL-ONLY GAZEGRAPH (ZERO MP, 3 SEEDS) vs FULL GAZEGRAPH")
    print("=" * 94, flush=True)

    shards = sorted(SH_DIR.glob("*.csv"))
    assert len(shards) == 87, f"Expected 87 shards (29x3), found {len(shards)}"
    df_spec = pd.concat([pd.read_csv(f) for f in shards], ignore_index=True)

    master = pd.read_csv(V9 / "master_v9_predictions.csv.gz")
    gg_0 = mc.score_predictions_canonical(master[master["model"] == "GazeGraph (Canonical 77.76)"], compute_r3=False)[0]
    df_gg_ch = pd.concat([pd.read_csv(f) for f in sorted((S2 / "shards_step9_chloss").glob("*.csv"))], ignore_index=True)

    gg_lvl = {0: gg_0}
    sp_lvl = {}
    for lvl in [0, 50, 70, 90]:
        sl = df_spec[df_spec["loss_pct"] == lvl]
        if lvl == 0:
            sp_lvl[0] = mc.score_predictions_canonical(sl, compute_r3=False)[0]
        else:
            ps_l = [mc.score_predictions_canonical(sl[sl["mask_id"] == mk], compute_r3=False)[0] for mk in range(N_MASKS)]
            sp_lvl[lvl] = pd.concat(ps_l).groupby(level=0).mean()
            gl = df_gg_ch[df_gg_ch["loss_pct"] == lvl]
            gp_l = [mc.score_predictions_canonical(gl[gl["mask_id"] == mk], compute_r3=False)[0] for mk in range(N_MASKS)]
            gg_lvl[lvl] = pd.concat(gp_l).groupby(level=0).mean()

    rows = []
    for lvl in [0, 50, 70, 90]:
        gp, sp = gg_lvl[lvl], sp_lvl[lvl]
        ci = gp.index.intersection(sp.index)
        sr2, sr2l, sr2h = mc.bca_ci(sp.loc[ci, "R2"].values)
        sr4, sr4l, sr4h = mc.bca_ci(sp.loc[ci, "R4"].values)
        sau, saul, sauh = mc.bca_ci(sp.loc[ci, "AUROC"].values)
        dr2, dr2l, dr2h = mc.bca_ci((sp.loc[ci, "R2"] - gp.loc[ci, "R2"]).values)
        dr4, dr4l, dr4h = mc.bca_ci((sp.loc[ci, "R4"] - gp.loc[ci, "R4"]).values)
        dau, daul, dauh = mc.bca_ci((sp.loc[ci, "AUROC"] - gp.loc[ci, "AUROC"]).values)
        pr2 = float(wilcoxon((sp.loc[ci, "R2"] - gp.loc[ci, "R2"]).values).pvalue)
        pr4 = float(wilcoxon((sp.loc[ci, "R4"] - gp.loc[ci, "R4"]).values).pvalue)
        pau = float(wilcoxon((sp.loc[ci, "AUROC"] - gp.loc[ci, "AUROC"]).values).pvalue)
        rows.append({
            "loss_pct": lvl,
            "SpecOnly_R2": sr2, "SpecOnly_R2_lo": sr2l, "SpecOnly_R2_hi": sr2h,
            "FullGG_R2": gp.loc[ci, "R2"].mean(), "dR2_Spec_minus_Full": dr2, "p_R2": pr2,
            "SpecOnly_R4": sr4, "SpecOnly_R4_lo": sr4l, "SpecOnly_R4_hi": sr4h,
            "FullGG_R4": gp.loc[ci, "R4"].mean(), "dR4_Spec_minus_Full": dr4, "dR4_lo": dr4l, "dR4_hi": dr4h, "p_R4": pr4,
            "SpecOnly_AU": sau, "FullGG_AU": gp.loc[ci, "AUROC"].mean(), "dAU_Spec_minus_Full": dau, "p_AU": pau,
        })
    df_out = pd.DataFrame(rows)
    out_p = TAB / "T10b_stepA3c_spectral_only_chloss.csv"
    df_out.to_csv(out_p, index=False)
    print(df_out[["loss_pct", "SpecOnly_R2", "FullGG_R2", "p_R2", "SpecOnly_R4", "FullGG_R4", "dR4_Spec_minus_Full", "p_R4", "SpecOnly_AU", "FullGG_AU", "p_AU"]].to_string(
        index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n[SAVED] {out_p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=2)
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    if args.aggregate:
        run_aggregate()
    else:
        run_worker(args.worker, args.n_workers)
