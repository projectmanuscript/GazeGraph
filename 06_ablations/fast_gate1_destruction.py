#!/usr/bin/env python3
# Module: 06_ablations_and_mechanisms/05_fast_gate1_destruction.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 06_ablations_and_mechanisms/05_fast_gate1_destruction.py

"""
V7 Module 10b -- Fast, Zero-OOM, Auto-Resuming Step 6 GATE 1 (Input-Destruction D0-D8).
- Fits BSA ONCE per checkpoint across all 14 perturbations (~15-20x faster).
- Live per-checkpoint printout (`[1/145] sub-01 s0 | D0=..% | D1=..% | ETA ..s`).
- Per-checkpoint fold cache + explicit gc.collect() / torch.cuda.empty_cache().
"""
import argparse
import gc
import importlib.util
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

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "v7_pipeline"))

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


def import_m10(root: Path):
    spec = importlib.util.spec_from_file_location("m10", str(root / "v7_pipeline" / "10_gpu_g1_g2_g3_and_gate1.py"))
    m10 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m10)
    return m10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    r = Path(args.root)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    import gazegraph_superior_core as ggc
    m10 = import_m10(r)

    z = np.load(r / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    data_orig = {k: z[k] for k in z.files}
    subs = np.array([norm_sub(s) for s in data_orig["subs"]])
    y = data_orig["y"].astype(int).ravel()
    ch_names = [str(c).strip() for c in data_orig["ch_names"]]
    reg, pos = m10.load_canonical_priors(r, ch_names, device)

    X_inv_clean = ggc.extract_neuro_11ch(data_orig["X_node"], data_orig["A_wpli"], data_orig["A_aec"], data_orig["node_mask"])

    pf_idx = [i for i, c in enumerate(ch_names) if re.match(r"^(Fp1|Fp2|Fpz|AF3|AF4|AF7|AF8)$", c, re.I)]
    tm_idx = [i for i, c in enumerate(ch_names) if re.match(r"^(FT7|FT8|FT9|FT10|T7|T8|TP7|TP8|TP9|TP10|T3|T4|T5|T6)$", c, re.I)]

    tests = [
        "D0_none_repro", "D1_eeg_noise_ctx_zero", "D2_eeg_noise_ctx_kept", "D3_channel_perm",
        "D4_conn_const_train_mean", "D5_conn_sym_shuffled", "D6_node_spec_train_mean",
        "D7_ctx_random_train", "D8_mask_50pct", "D8_mask_70pct", "D8_mask_90pct",
        "Mask_no_prefrontal_7ch", "Mask_no_temporal_10ch", "Mask_no_gamma",
    ]

    out_root = r / "runs" / "v7"
    ckpts = sorted((out_root / "checkpoints_g1").glob("*.pt"))
    if not ckpts:
        raise SystemExit("[FAIL] No checkpoints found in runs/v7/checkpoints_g1/")

    out_dir = out_root / "step6_gate1"
    cache_dir = out_dir / "fold_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("-" * 72)
    print(f" STEP 6 (FAST GATE 1 -- GAZEGRAPH): {len(ckpts)} CHECKPOINTS x {len(tests)} TESTS on {device}")
    print("=" * 94, flush=True)

    t_start = time.perf_counter()
    done_now = 0
    all_recs = []

    for ci_k, ck_p in enumerate(ckpts):
        cache_csv = cache_dir / f"{ck_p.stem}.csv"
        if cache_csv.exists():
            dfc = pd.read_csv(cache_csv)
            if len(dfc) == len(tests):
                all_recs.append(dfc)
                continue

        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        s, sd = ck["test_subject"], int(ck["seed"])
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

        c_center = ck["c_scaler_center"]
        c_scale_safe = np.where(np.abs(ck["c_scaler_scale"]) < 1e-8, 1.0, ck["c_scaler_scale"])

        def scale_c(c_raw, cm_bool):
            arr = np.clip((c_raw.astype(np.float32) - c_center) / c_scale_safe, -5.0, 5.0).astype(np.float32)
            arr[~cm_bool, :6] = 0.0
            return arr

        Xn_te0 = data_orig["X_node"][idx_te].astype(np.float32)
        Aw_te0 = data_orig["A_wpli"][idx_te].astype(np.float32)
        Aa_te0 = data_orig["A_aec"][idx_te].astype(np.float32)
        nm_te0 = data_orig["node_mask"][idx_te].copy()
        c_te0 = data_orig["c"][idx_te].astype(np.float32)
        cm_raw = data_orig["c_mask"][idx_te]
        cm_te0 = ((cm_raw[:, 0] if cm_raw.ndim > 1 else cm_raw) >= 0.5)
        y_te, subs_te = y[idx_te], subs[idx_te]
        n_te, B, C, _ = Xn_te0.shape
        rng = np.random.default_rng(5000 + sd * 97 + ci_k)
        iu, ju = np.triu_indices(C, k=1)

        X_inv_list, nm_list, Aw_list, Aa_list, c_s_list, cm_list = [], [], [], [], [], []
        for tname in tests:
            Xn_t, Aw_t, Aa_t, nm_t = Xn_te0.copy(), Aw_te0.copy(), Aa_te0.copy(), nm_te0.copy()
            c_t_raw, cm_t = c_te0.copy(), cm_te0.copy()

            if tname in ("D1_eeg_noise_ctx_zero", "D2_eeg_noise_ctx_kept"):
                Xn_t = rng.normal(Xn_t.mean(axis=0, keepdims=True), np.maximum(Xn_t.std(axis=0, keepdims=True), 1e-5), size=Xn_t.shape).astype(np.float32) * nm_t[:, None, :, None]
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
                Xn_t *= nm_t[:, None, :, None]
                Aw_t *= (nm_t[:, None, :, None] & nm_t[:, None, None, :])
                Aa_t *= (nm_t[:, None, :, None] & nm_t[:, None, None, :])
            elif tname == "Mask_no_prefrontal_7ch":
                nm_t[:, pf_idx] = False
                Xn_t *= nm_t[:, None, :, None]; Aw_t *= (nm_t[:, None, :, None] & nm_t[:, None, None, :]); Aa_t *= (nm_t[:, None, :, None] & nm_t[:, None, None, :])
            elif tname == "Mask_no_temporal_10ch":
                nm_t[:, tm_idx] = False
                Xn_t *= nm_t[:, None, :, None]; Aw_t *= (nm_t[:, None, :, None] & nm_t[:, None, None, :]); Aa_t *= (nm_t[:, None, :, None] & nm_t[:, None, None, :])
            elif tname == "Mask_no_gamma":
                Xn_t[:, 4] = 0.0; Aw_t[:, 4] = 0.0; Aa_t[:, 4] = 0.0

            X_inv_p = X_inv_clean[idx_te] if tname in ("D0_none_repro", "D7_ctx_random_train") else ggc.extract_neuro_11ch(Xn_t, Aw_t, Aa_t, nm_t)
            c_te_s = np.zeros_like(c_t_raw, dtype=np.float32) if tname == "D1_eeg_noise_ctx_zero" else scale_c(c_t_raw, cm_t)

            X_inv_list.append(X_inv_p); nm_list.append(nm_t)
            Aw_list.append(Aw_t); Aa_list.append(Aa_t)
            c_s_list.append(c_te_s); cm_list.append(cm_t)

        # SINGLE batched BSA fit on idx_intr -> transform all 14 perturbations at once!
        X_bsa_list = ggc.fit_apply_node_bsa(
            X_inv_intr, nm_intr, y_intr, subs_intr,
            X_inv_list, nm_list,
            gamma_bsa=3.5, gamma_hi_osc=9.0,
        )

        fold_rows = []
        for ti, tname in enumerate(tests):
            raw_lg = m10.run_eval_with_saved_model(
                model, X_bsa_list[ti], Aw_list[ti], Aa_list[ti], c_s_list[ti], cm_list[ti], nm_list[ti],
                subs_te, M_temporal=3, ablation="full", device=device,
            )
            cal_lg = np.clip(temp_a * raw_lg + temp_b, -20.0, 20.0)
            probs = expit(cal_lg)
            fold_rows.append({
                "subject": s, "seed": sd, "test": tname,
                "bal_acc": balanced_accuracy_score(y_te, (probs >= tau_inner).astype(int)) * 100.0,
                "auroc": roc_auc_score(y_te, cal_lg),
            })

        dfc = pd.DataFrame(fold_rows)
        dfc.to_csv(cache_csv, index=False)
        all_recs.append(dfc)
        done_now += 1

        d0_v = dfc.loc[dfc["test"] == "D0_none_repro", "bal_acc"].iloc[0]
        d1_v = dfc.loc[dfc["test"] == "D1_eeg_noise_ctx_zero", "bal_acc"].iloc[0]
        el = time.perf_counter() - t_start
        eta = (el / done_now) * (len(ckpts) - ci_k - 1)
        print(f"  [{ci_k+1:3d}/{len(ckpts)}] {s} s{sd} | D0={d0_v:5.1f}% | D1={d1_v:5.1f}% | elapsed={el:5.1f}s | ETA={eta:4.0f}s", flush=True)

        del model, ck, X_inv_list, X_bsa_list, Aw_list, Aa_list
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    rdf = pd.concat(all_recs, ignore_index=True)
    rdf.to_csv(out_dir / "step6_gate1_gazegraph_raw_folds.csv", index=False)

    per_sub = rdf.groupby(["test", "subject"], as_index=False)[["bal_acc", "auroc"]].mean()
    d0_sub = per_sub[per_sub["test"] == "D0_none_repro"].set_index("subject")
    sum_rows = []
    for tname in tests:
        sub_t = per_sub[per_sub["test"] == tname].set_index("subject")
        ci = sub_t.index.intersection(d0_sub.index)
        bm, blo, bhi = bca_ci(sub_t.loc[ci, "bal_acc"].values)
        am, alo, ahi = bca_ci(sub_t.loc[ci, "auroc"].values)
        dba, dblo, dbhi = bca_ci((sub_t.loc[ci, "bal_acc"] - d0_sub.loc[ci, "bal_acc"]).values)
        dau, dalo, dahi = bca_ci((sub_t.loc[ci, "auroc"] - d0_sub.loc[ci, "auroc"]).values)
        sum_rows.append({
            "test": tname, "n_subs": len(ci),
            "bal_acc": bm, "ba_lo": blo, "ba_hi": bhi,
            "delta_ba_vs_D0": dba, "dba_lo": dblo, "dba_hi": dbhi,
            "auroc": am, "au_lo": alo, "au_hi": ahi,
            "delta_au_vs_D0": dau, "dau_lo": dalo, "dau_hi": dahi,
        })
    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(out_dir / "step6_gate1_gazegraph_summary.csv", index=False)

    print("\n" + "=" * 94)
    print(" STEP 6 (GATE 1 -- GAZEGRAPH) INPUT-DESTRUCTION CONTROLS TABLE")
    print("-" * 72)
    print(sdf[["test", "bal_acc", "delta_ba_vs_D0", "dba_lo", "dba_hi", "auroc", "delta_au_vs_D0"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    d1_ba = float(sdf.loc[sdf["test"] == "D1_eeg_noise_ctx_zero", "bal_acc"].iloc[0])
    d1_au = float(sdf.loc[sdf["test"] == "D1_eeg_noise_ctx_zero", "auroc"].iloc[0])
    verdict = "PASS (in [45%, 55%] -> ZERO NON-EEG LEAKAGE!)" if (45.0 <= d1_ba <= 55.0) else "CHECK / ALERT!"
    print(f"\n  >>> [GATE 1 VERDICT] D1 = {d1_ba:.2f}% (AUROC={d1_au:.4f}) -> {verdict} <<<\n", flush=True)


if __name__ == "__main__":
    main()
