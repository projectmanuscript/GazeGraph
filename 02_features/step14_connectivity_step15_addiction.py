#!/usr/bin/env python3
# Module: 02_data_organization/15_step14_connectivity_step15_addiction.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 02_data_organization/15_step14_connectivity_step15_addiction.py

"""
V7 Module 05 -- Secondary Analyses (Step 14 & Step 15):
  - Step 14: 5 bands x {wPLI, AEC} = 19,530 edges (global & per-band FDR, exploratory),
             alpha-power control (subject Spearman + per-edge OLS regression),
             MST metrics (leaf fraction, diameter, max degree, tree hierarchy) +
             MST edge overlap (phone vs video compared with phone half-1 vs half-2).
  - Step 15: SAS & MPPUS addiction scores with DeltaMAE = MAE(model) - MAE(LOO mean) + 1,000 perms.
"""
import argparse
import json
import re
import sys
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.stats import spearmanr, t as t_dist, wilcoxon
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
BOOT_SEED = 2027
SUBS_29 = [f"sub-{i:02d}" for i in range(1, 31) if i != 6]
BAND_NAMES = ["delta", "theta", "alpha", "beta", "gamma"]


def norm_sub(v):
    s = str(v).strip().lower()
    m = re.search(r"(\d+)", s)
    return f"sub-{int(m.group(1)):02d}" if m else s


def mst_metrics_and_edges(mat: np.ndarray, valid_ch_mask: np.ndarray):
    good = np.where(valid_ch_mask)[0]
    n = len(good)
    if n < 6:
        return np.nan, np.nan, np.nan, np.nan, set()
    A = np.clip(0.5 * (np.nan_to_num(mat[np.ix_(good, good)], nan=0.0) + np.nan_to_num(mat[np.ix_(good, good)], nan=0.0).T), 0.0, None)
    np.fill_diagonal(A, 0.0)
    mst = minimum_spanning_tree(-A).toarray()
    adj = (np.abs(mst) > 0) | (np.abs(mst.T) > 0)
    G = nx.from_numpy_array(adj.astype(int))
    if not nx.is_connected(G):
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        n = G.number_of_nodes()
        if n < 6:
            return np.nan, np.nan, np.nan, np.nan, set()
    M = float(n - 1)
    degs = dict(G.degree())
    leaf_frac = sum(1 for d in degs.values() if d == 1) / M
    diam = nx.diameter(G) / M
    max_deg = max(degs.values()) / M
    bc = nx.betweenness_centrality(G, normalized=True)
    tree_hier = leaf_frac / max(1e-6, 2.0 * (max(bc.values()) if bc else 1e-6))
    edge_set = {tuple(sorted((int(good[u]), int(good[v])))) for u, v in G.edges()}
    return float(leaf_frac), float(diam), float(max_deg), float(tree_hier), edge_set


def edge_jaccard(e1: set, e2: set):
    return np.nan if (not e1 or not e2) else float(len(e1 & e2)) / float(len(e1 | e2))


def run_step14_connectivity(root: Path, out_dir: Path):
    print("=" * 88)
    print(" STEP 14: EXPLORATORY CONNECTIVITY (19,530 EDGES, ALPHA-POWER CONTROL, MST OVERLAP)")
    print("=" * 88)
    out_dir.mkdir(parents=True, exist_ok=True)
    z = np.load(root / "derivatives" / "graphs_v2_fixed" / "dataset_sensor_S29_fixed.npz", allow_pickle=True)
    subs = np.array([norm_sub(s) for s in z["subs"]])
    y, half, node_mask = z["y"].astype(int).ravel(), z["half"].astype(int).ravel(), z["node_mask"].astype(bool)
    ch_names = [str(c).strip() for c in z["ch_names"]]
    X_bp = z["X_node"][:, :, :, 0].astype(float)
    A_wpli, A_aec = z["A_wpli"].astype(float), z["A_aec"].astype(float)

    active = np.where(node_mask.mean(axis=0) > 0.05)[0][:63]
    C = len(active)
    ch_act = [ch_names[i] for i in active]
    iu, ju = np.triu_indices(C, k=1)
    n_edges = len(iu)

    S = len(SUBS_29)
    sub_wpli_ph, sub_wpli_vd = np.full((S, 5, C, C), np.nan), np.full((S, 5, C, C), np.nan)
    sub_wpli_h0, sub_wpli_h1 = np.full((S, 5, C, C), np.nan), np.full((S, 5, C, C), np.nan)
    sub_aec_ph, sub_aec_vd = np.full((S, 5, C, C), np.nan), np.full((S, 5, C, C), np.nan)
    sub_bp_ph, sub_bp_vd = np.full((S, 5, C), np.nan), np.full((S, 5, C), np.nan)
    sub_valid_ch = np.zeros((S, C), dtype=bool)

    for si, s in enumerate(SUBS_29):
        ms = (subs == s)
        vc = node_mask[ms][:, active].mean(axis=0) > 0.5
        sub_valid_ch[si] = vc
        m_ph, m_vd = ms & (y == 1), ms & (y == 0)
        m_h0, m_h1 = m_ph & (half == 0), m_ph & (half == 1)
        for b in range(5):
            for dst, msk, src in [
                (sub_wpli_ph, m_ph, A_wpli), (sub_wpli_vd, m_vd, A_wpli),
                (sub_wpli_h0, m_h0, A_wpli), (sub_wpli_h1, m_h1, A_wpli),
                (sub_aec_ph, m_ph, A_aec), (sub_aec_vd, m_vd, A_aec),
            ]:
                if msk.sum() >= 2:
                    mat = np.nanmean(src[msk, b][:, active, :][:, :, active], axis=0)
                    mat[~vc, :] = np.nan; mat[:, ~vc] = np.nan
                    dst[si, b] = mat
            if m_ph.sum() >= 2:
                v = np.nanmean(X_bp[m_ph, b][:, active], axis=0); v[~vc] = np.nan; sub_bp_ph[si, b] = v
            if m_vd.sum() >= 2:
                v = np.nanmean(X_bp[m_vd, b][:, active], axis=0); v[~vc] = np.nan; sub_bp_vd[si, b] = v

    edge_rows = []
    for meas_name, ph_arr, vd_arr in [("wPLI", sub_wpli_ph, sub_wpli_vd), ("AEC", sub_aec_ph, sub_aec_vd)]:
        for b_idx, b_name in enumerate(BAND_NAMES):
            diff = ph_arr[:, b_idx, iu, ju] - vd_arr[:, b_idx, iu, ju]
            for k in range(n_edges):
                d = diff[:, k]; d = d[~np.isnan(d)]
                n_val = len(d)
                if n_val >= 8 and np.any(d != 0):
                    st_w = wilcoxon(d)
                    p_w = float(st_w.pvalue)
                    r_rb = float(np.sign(np.median(d)) * abs(1.0 - (2.0 * float(st_w.statistic)) / (n_val * (n_val + 1) / 2.0)))
                else:
                    p_w, r_rb = 1.0, 0.0
                edge_rows.append({
                    "measure": meas_name, "band": b_name, "ch1": ch_act[iu[k]], "ch2": ch_act[ju[k]],
                    "n_valid_subs": n_val, "median_delta": float(np.median(d)) if n_val else np.nan,
                    "p_wilcoxon": p_w, "rank_biserial_r": r_rb,
                })

    edf = pd.DataFrame(edge_rows)
    edf["q_fdr_global_19530"] = multipletests(edf["p_wilcoxon"].values, method="fdr_bh")[1]
    edf["q_fdr_per_band"] = np.nan
    for _, idx in edf.groupby(["measure", "band"]).groups.items():
        edf.loc[idx, "q_fdr_per_band"] = multipletests(edf.loc[idx, "p_wilcoxon"].values, method="fdr_bh")[1]
    edf.to_csv(out_dir / "step14_all_19530_edges_fdr.csv", index=False)

    sum_rows = []
    for (meas, band), g in edf.groupby(["measure", "band"], sort=False):
        n_glob = int((g["q_fdr_global_19530"] < 0.05).sum())
        n_loc = int((g["q_fdr_per_band"] < 0.05).sum())
        sig_g = g[g["q_fdr_global_19530"] < 0.05]
        sum_rows.append({
            "measure": meas, "band": band, "n_edges": len(g),
            "sig_global_FDR_19530": n_glob, "sig_per_band_FDR": n_loc,
            "pct_lower_in_phone": float((sig_g["median_delta"] < 0).mean() * 100.0) if len(sig_g) else np.nan,
            "median_r": float(g["rank_biserial_r"].median()),
        })
    sdf_conn = pd.DataFrame(sum_rows)
    sdf_conn.to_csv(out_dir / "step14_connectivity_summary_10bands.csv", index=False)
    print("\n--- STEP 14 CONNECTIVITY SUMMARY (GLOBAL 19,530 FDR vs PER-BAND FDR) ---")
    print(sdf_conn.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Alpha-power control (band 2)
    d_al_bp = sub_bp_ph[:, 2, :] - sub_bp_vd[:, 2, :]
    d_al_wpli = sub_wpli_ph[:, 2, :, :] - sub_wpli_vd[:, 2, :, :]
    rho_ap, p_ap = spearmanr(np.nanmean(d_al_bp, axis=1), np.nanmean(d_al_wpli[:, iu, ju], axis=1), nan_policy="omit")

    ctrl_p = np.ones(n_edges)
    for k in range(n_edges):
        y_e = d_al_wpli[:, iu[k], ju[k]]
        x_e = 0.5 * (d_al_bp[:, iu[k]] + d_al_bp[:, ju[k]])
        ok = (~np.isnan(y_e)) & (~np.isnan(x_e))
        n_ok = int(ok.sum())
        if n_ok >= 10 and np.std(x_e[ok]) > 1e-10:
            X_des = np.column_stack([np.ones(n_ok), x_e[ok]])
            beta, _, _, _ = np.linalg.lstsq(X_des, y_e[ok], rcond=None)
            s2 = float(np.sum((y_e[ok] - X_des @ beta) ** 2)) / (n_ok - 2)
            se_b0 = float(np.sqrt(max(1e-18, (s2 * np.linalg.pinv(X_des.T @ X_des))[0, 0])))
            ctrl_p[k] = float(2.0 * t_dist.sf(abs(float(beta[0]) / se_b0), df=n_ok - 2))
    ctrl_q = multipletests(ctrl_p, method="fdr_bh")[1]
    n_al_raw = int((edf[(edf["measure"] == "wPLI") & (edf["band"] == "alpha")]["q_fdr_per_band"] < 0.05).sum())
    n_al_ctrl = int((ctrl_q < 0.05).sum())
    (out_dir / "step14_alpha_power_control.json").write_text(json.dumps({
        "spearman_rho": float(rho_ap), "spearman_p": float(p_ap),
        "alpha_fdr_before_power_ctrl": n_al_raw, "alpha_fdr_after_power_ctrl": n_al_ctrl,
    }, indent=2))
    print(f"\n--- STEP 14 ALPHA-POWER CONTROL ---")
    print(f"  Subject Spearman (Delta alpha BP vs Delta mean alpha wPLI): rho={rho_ap:+.3f} (p={p_ap:.4f})")
    print(f"  Alpha wPLI FDR edges: {n_al_raw} before power control -> {n_al_ctrl} remaining after controlling for mean electrode Delta alpha power")

    # MST metrics & edge overlap (phone vs video vs phone-h1 vs phone-h2)
    mst_rows = []
    for b_idx, b_name in enumerate(BAND_NAMES):
        lf_d, dm_d, md_d, th_d, ov_pv, ov_hh = [], [], [], [], [], []
        for si in range(S):
            vc = sub_valid_ch[si]
            lf_p, dm_p, md_p, th_p, ep = mst_metrics_and_edges(sub_wpli_ph[si, b_idx], vc)
            lf_v, dm_v, md_v, th_v, ev = mst_metrics_and_edges(sub_wpli_vd[si, b_idx], vc)
            _, _, _, _, eh0 = mst_metrics_and_edges(sub_wpli_h0[si, b_idx], vc)
            _, _, _, _, eh1 = mst_metrics_and_edges(sub_wpli_h1[si, b_idx], vc)
            if not np.isnan(lf_p) and not np.isnan(lf_v):
                lf_d.append(lf_p - lf_v); dm_d.append(dm_p - dm_v)
                md_d.append(md_p - md_v); th_d.append(th_p - th_v)
                ov_pv.append(edge_jaccard(ep, ev)); ov_hh.append(edge_jaccard(eh0, eh1))
        ov_pv_a, ov_hh_a = np.array(ov_pv), np.array(ov_hh)
        ok_ov = (~np.isnan(ov_pv_a)) & (~np.isnan(ov_hh_a))
        mst_rows.append({
            "band": b_name,
            "delta_leaf_frac": float(np.mean(lf_d)), "p_leaf": float(wilcoxon(lf_d).pvalue),
            "delta_diameter": float(np.mean(dm_d)), "p_diam": float(wilcoxon(dm_d).pvalue),
            "delta_max_deg": float(np.mean(md_d)), "p_maxdeg": float(wilcoxon(md_d).pvalue),
            "delta_tree_hier": float(np.mean(th_d)), "p_hier": float(wilcoxon(th_d).pvalue),
            "mst_overlap_phone_vs_video": float(np.nanmean(ov_pv_a)),
            "mst_overlap_phone_h1_vs_h2": float(np.nanmean(ov_hh_a)),
            "p_overlap_diff": float(wilcoxon(ov_pv_a[ok_ov] - ov_hh_a[ok_ov]).pvalue) if ok_ov.sum() >= 6 else np.nan,
        })
    mdf = pd.DataFrame(mst_rows)
    mdf.to_csv(out_dir / "step14_mst_metrics_and_overlap.csv", index=False)
    print("\n--- STEP 14 MST METRICS & EDGE OVERLAP ---")
    print(mdf[["band", "delta_leaf_frac", "p_leaf", "delta_diameter", "p_diam", "mst_overlap_phone_vs_video", "mst_overlap_phone_h1_vs_h2", "p_overlap_diff"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def run_step15_addiction_delta_mae(root: Path, out_dir: Path, n_perms=1000):
    import midl_fixes as mf
    print("\n" + "=" * 88)
    print(" STEP 15: ADDICTION SCORES (SAS & MPPUS) -- DeltaMAE = MAE(model) - MAE(LOO mean), 1,000 PERMS")
    print("=" * 88)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for scale_lbl, csv_p, target_col in [
        ("SAS", root / "midl_pipeline" / "t3_sas_S29.csv", "SAS_total"),
        ("MPPUS", root / "midl_pipeline" / "t3_mppus_S29.csv", "MPPUS_total"),
    ]:
        if not csv_p.exists():
            continue
        df = pd.read_csv(csv_p)
        y = df[target_col].astype(float).values
        mae_base = mf.loo_mean_baseline(y)["mae"]
        Z_cov = pd.get_dummies(df[[c for c in ["age", "sex", "app_type"] if c in df.columns]], drop_first=True, dtype=float).values
        phone_g = [c for c in df.columns if c.startswith("phone_")]
        diff_g = [c for c in df.columns if c.startswith("diff_")]
        bp_cols = [c for c in df.columns if c.startswith("bp_")]
        rng = np.random.default_rng(BOOT_SEED)
        for m_lbl, X_m in [
            ("Demographics (age+sex+app) + Ridge", Z_cov),
            ("Phone graph metrics + Ridge", df[phone_g].values),
            ("Phone-minus-video graph metrics + Ridge", df[diff_g].values),
            ("Band power + Ridge", df[bp_cols].values),
        ]:
            obs = mf.loo_regression(X_m, y)
            dmae_obs = obs["mae"] - mae_base
            null_dmae = np.array([mf.loo_regression(X_m, yp)["mae"] - mf.loo_mean_baseline(yp)["mae"]
                                  for yp in (rng.permutation(y) for _ in range(n_perms))])
            p_perm = float((1 + np.sum(null_dmae <= dmae_obs)) / (1 + n_perms))
            all_rows.append({"scale": scale_lbl, "model": m_lbl, "n_subs": len(y),
                             "loo_mean_mae": mae_base, "model_mae": obs["mae"],
                             "delta_mae": dmae_obs, "p_perm_dmae": p_perm,
                             "spearman_rho": obs["spearman_rho"], "r2": obs["r2"]})
    rdf = pd.DataFrame(all_rows)
    rdf.to_csv(out_dir / "step15_addiction_sas_mppus_dmae.csv", index=False)
    print(rdf[["scale", "model", "loo_mean_mae", "model_mae", "delta_mae", "p_perm_dmae", "r2"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--n-perms", type=int, default=1000)
    args = ap.parse_args()
    r = Path(args.root)
    run_step14_connectivity(r, r / "runs" / "v7" / "step14_connectivity")
    run_step15_addiction_delta_mae(r, r / "runs" / "v7" / "step15_addiction", n_perms=args.n_perms)


if __name__ == "__main__":
    main()
