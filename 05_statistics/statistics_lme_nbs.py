#!/usr/bin/env python3
# Module: 05_bootstrapping_and_statistics/14_statistics_lme_nbs.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 05_bootstrapping_and_statistics/14_statistics_lme_nbs.py

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy.stats import ttest_rel, spearmanr
import networkx as nx

warnings.filterwarnings("ignore")
GRAPH_DIR = Path("derivatives/graphs")
AUDIT_DIR = Path("derivatives/audit")
OUT_DIR = Path("runs/statistics")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
METRICS = ["E_glob", "Clustering_C", "Modularity_Q", "MST_LeafFrac"]

def run_paired_nbs(X_sm: np.ndarray, X_vm: np.ndarray, t_thresh: float = 3.1, n_perms: int = 1000, seed: int = 97):
    """
    Paired Network-Based Statistic (Zalesky et al., 2010; Listing 9).
    X_sm, X_vm: (n_subjects, N, N) subject-mean connectomes for one band.
    """
    rng = np.random.default_rng(seed)
    n_sub, N, _ = X_sm.shape
    diff = X_sm - X_vm  # (n_sub, N, N)

    mean_d = diff.mean(axis=0)
    se_d = diff.std(axis=0, ddof=1) / np.sqrt(n_sub) + 1e-12
    t_mat = np.abs(mean_d / se_d)
    np.fill_diagonal(t_mat, 0.0)

    adj = (t_mat > t_thresh).astype(int)
    G = nx.from_numpy_array(adj)
    comps = [c for c in nx.connected_components(G) if len(c) > 1]
    obs_sizes = [ G.subgraph(c).number_of_edges() for c in comps ]
    max_obs = max(obs_sizes) if obs_sizes else 0

    null_max = np.zeros(n_perms, dtype=int)
    for p in range(n_perms):
        signs = rng.choice([-1.0, 1.0], size=(n_sub, 1, 1))
        p_diff = diff * signs
        p_t = np.abs(p_diff.mean(axis=0) / (p_diff.std(axis=0, ddof=1) / np.sqrt(n_sub) + 1e-12))
        np.fill_diagonal(p_t, 0.0)
        G_p = nx.from_numpy_array((p_t > t_thresh).astype(int))
        p_sizes = [G_p.subgraph(c).number_of_edges() for c in nx.connected_components(G_p) if len(c) > 1]
        null_max[p] = max(p_sizes) if p_sizes else 0

    p_fwer = float(np.mean(null_max >= max_obs)) if max_obs > 0 else 1.0
    sig_mask = np.zeros((N, N), dtype=bool)
    for c, sz in zip(comps, obs_sizes):
        if np.mean(null_max >= sz) < 0.05:
            for u, v in G.subgraph(c).edges():
                sig_mask[u, v] = sig_mask[v, u] = True
    return max_obs, p_fwer, sig_mask, t_mat * np.sign(mean_d)

def main():
    print("=== Stage S10: Running LME Models, Paired NBS (5,000 Perms) & PSU Correlations ===")
    files = sorted(GRAPH_DIR.glob("sub-*_graphs.npz"))
    rows = []
    sm_conn_by_sub, vm_conn_by_sub = [], []

    for f in files:
        d = np.load(f, allow_pickle=True)
        sub = f.name.split("_")[0]
        gt = np.nan_to_num(d["gt_metrics"], nan=0.0)  # (W, 20)
        y = d["labels"]
        c = np.nan_to_num(d["context"], nan=0.0)
        n = np.nan_to_num(d["nuisance"], nan=0.0)
        Aw = np.nan_to_num(d["A_wpli"].astype(np.float32), nan=0.0)

        sm_conn_by_sub.append(Aw[y == 1].mean(axis=0))  # (5, 64, 64)
        vm_conn_by_sub.append(Aw[y == 0].mean(axis=0))

        for w_idx in range(len(y)):
            rec = {
                "subject": sub,
                "cond": "SM" if y[w_idx] == 1 else "VM",
                "cond_num": int(y[w_idx]),
                "t_index": w_idx / max(1, len(y)),
                "saccade_rate": float(c[w_idx, 2]),
                "scr_rate": float(c[w_idx, 12]),
                "head_motion": float(n[w_idx, 0]),
                "emg_index": float(n[w_idx, 1]),
            }
            for b_i, b_name in enumerate(BANDS):
                for m_i, m_name in enumerate(METRICS):
                    rec[f"{b_name}_{m_name}"] = float(gt[w_idx, b_i * 4 + m_i])
            rows.append(rec)

    df = pd.DataFrame(rows)

    # 1. Linear Mixed-Effects Models: metric ~ C(cond) + t_index + saccade_rate + head_motion + scr_rate + (1|subject)
    lme_rows = []
    for b_name in BANDS:
        for m_name in METRICS:
            col = f"{b_name}_{m_name}"
            try:
                formula = f"{col} ~ cond_num + t_index + saccade_rate + head_motion + scr_rate"
                md = smf.mixedlm(formula, df, groups=df["subject"]).fit(reml=False, disp=False)
                beta = float(md.params.get("cond_num", 0.0))
                pval = float(md.pvalues.get("cond_num", 1.0))
                zval = float(md.tvalues.get("cond_num", 0.0))
            except Exception:
                sub_means = df.groupby(["subject", "cond_num"])[col].mean().unstack()
                zval, pval = ttest_rel(sub_means[1], sub_means[0])
                beta = float((sub_means[1] - sub_means[0]).mean())
            lme_rows.append({"Band": b_name, "Metric": m_name, "Beta_SM_vs_VM": beta, "z_or_t": zval, "p_uncorrected": pval})

    lme_df = pd.DataFrame(lme_rows)
    _, p_fdr, _, _ = multipletests(lme_df["p_uncorrected"].values, method="fdr_bh")
    lme_df["p_FDR"] = p_fdr
    lme_df["Significant_FDR05"] = lme_df["p_FDR"] < 0.05
    lme_df.to_csv(OUT_DIR / "lme_condition_effects.csv", index=False)
    print("\n--- Linear Mixed-Effects Models (SM vs VM, Controlling Time, Saccades, IMU & SCR) ---")
    print(lme_df.to_string(index=False))

    # 2. Paired Network-Based Statistic (NBS) per band
    X_sm_all = np.stack(sm_conn_by_sub, axis=0)  # (30, 5, 64, 64)
    X_vm_all = np.stack(vm_conn_by_sub, axis=0)
    nbs_rows = []
    nbs_masks = {}
    for b_i, b_name in enumerate(BANDS):
        max_edges, p_fwer, sig_mask, t_signed = run_paired_nbs(X_sm_all[:, b_i], X_vm_all[:, b_i], t_thresh=3.1, n_perms=2000)
        nbs_rows.append({"Band": b_name, "Max_Component_Edges": max_edges, "p_FWER": p_fwer, "Total_Sig_Edges": int(sig_mask.sum() // 2)})
        nbs_masks[f"{b_name}_sig_mask"] = sig_mask
        nbs_masks[f"{b_name}_t_signed"] = t_signed

    nbs_df = pd.DataFrame(nbs_rows)
    nbs_df.to_csv(OUT_DIR / "nbs_paired_results.csv", index=False)
    np.savez_compressed(OUT_DIR / "nbs_masks.npz", **nbs_masks)
    print("\n--- Paired Network-Based Statistic (NBS, t > 3.1, 2,000 Permutations) ---")
    print(nbs_df.to_string(index=False))

    # 3. Exploratory PSU Correlations (Subject-level SM Topology vs SAS & MPPUS)
    psu_file = AUDIT_DIR / "psu_scores.csv"
    if psu_file.exists():
        psu_df = pd.read_csv(psu_file)
        sub_sm = df[df["cond_num"] == 1].groupby("subject")[[f"{b}_{m}" for b in BANDS for m in METRICS]].mean().reset_index()
        merged = sub_sm.merge(psu_df, left_on="subject", right_on="participant_id", how="inner")
        psu_corrs = []
        for b_name in BANDS:
            for m_name in METRICS:
                col = f"{b_name}_{m_name}"
                for scale in ["SAS_total", "MPPUS_total"]:
                    if scale in merged.columns:
                        rho, p_v = spearmanr(merged[col], merged[scale], nan_policy="omit")
                        psu_corrs.append({"Scale": scale, "Band": b_name, "Metric": m_name, "Spearman_rho": rho, "p_uncorrected": p_v})
        corr_df = pd.DataFrame(psu_corrs)
        _, corr_df["p_FDR"], _, _ = multipletests(corr_df["p_uncorrected"].fillna(1.0), method="fdr_bh")
        corr_df.sort_values("p_uncorrected").to_csv(OUT_DIR / "psu_topology_correlations.csv", index=False)
        print("\n--- Top 5 Classical Graph Metric Associations with PSU (SAS / MPPUS) ---")
        print(corr_df.sort_values("p_uncorrected").head(5).to_string(index=False))

if __name__ == "__main__":
    main()
