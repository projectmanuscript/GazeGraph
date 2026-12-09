#!/usr/bin/env python3
# Module: 07_complete_audit/09_audit_bootstrapping_rigor.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 07_complete_audit/09_audit_bootstrapping_rigor.py

import time
import warnings
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, f1_score, average_precision_score

warnings.filterwarnings("ignore")
t0 = time.perf_counter()

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))
RES = ROOT / "runs" / "benchmark_results"
PM_PATH = RES / "predictions_master.csv"
T1_PATH = RES / "table1_main_t1_results.csv"

# ---
# PART 0: Quick Check of Core Version & v32_gate.log (that scrolled off)
# ---
print("=== 0. CORE VERSION & GATE LOG STATUS ===")
core_p = ROOT / "scripts" / "gazegraph_superior_core.py"
if core_p.exists():
    head = "\n".join(core_p.read_text(errors="replace").splitlines()[:4])
    ver = "V3.2" if "V3.2" in head else ("V3.1" if "V3.1" in head else "V3/Older")
    print(f"  Core on disk: {ver}")
for lg in ["v32_gate.log", "master_v31_execution.log"]:
    lp = ROOT / "runs" / lg
    if lp.exists():
        lines = lp.read_text(errors="replace").splitlines()
        print(f"  {lg} ({len(lines)} lines) -> last 3 lines:")
        for l in lines[-3:]:
            print("    ", l)
    else:
        print(f"  {lg}: NOT RUN YET")

# ---
# PART 1: Inspect Existing table1_main_t1_results.csv (Nov 20)
# ---
print("\n=== 1. EXISTING table1_main_t1_results.csv AUDIT ===")
if T1_PATH.exists():
    t1_old = pd.read_csv(T1_PATH)
    print(f"  Rows: {len(t1_old)} | Columns: {list(t1_old.columns)}")
    has_bca = any("bca" in c.lower() or "ci" in c.lower() for c in t1_old.columns) or t1_old.astype(str).apply(lambda s: s.str.contains(r"\[.*-.*\]")).any().any()
    has_hier = any("hier" in c.lower() for c in t1_old.columns)
    has_blk = any("block" in c.lower() or "l6" in c.lower() for c in t1_old.columns)
    has_p = any("wilcoxon" in c.lower() or "signflip" in c.lower() or "p_" in c.lower() for c in t1_old.columns)
    print(f"  Contains BCa CI? {has_bca} | Hierarchical CI? {has_hier} | Block-L6 CI? {has_blk} | Paired p-vals? {has_p}")
else:
    print("  table1_main_t1_results.csv NOT FOUND")

# ---
# PART 2: Independent 6-Point Rigorous Bootstrapping Audit on predictions_master.csv
# ---
print("\n=== 2. INDEPENDENT 6-POINT BOOTSTRAPPING AUDIT ON predictions_master.csv ===")
df = pd.read_csv(PM_PATH)

def pick(cands):
    for c in cands:
        if c in df.columns:
            return c
    return None

m_col = pick(["model", "Model"])
s_col = pick(["subject", "sub", "Subject"])
sd_col = pick(["seed", "Seed"])
y_col = pick(["y_true", "y", "label"])
p_col = pick(["y_prob", "prob", "p_hat", "pred_prob"])
sp_col = pick(["space", "Space"])

print(f"  Schema detected: model={m_col}, subject={s_col}, seed={sd_col}, y={y_col}, prob={p_col}, space={sp_col}")
if sp_col is not None:
    print(f"  Spaces present: {df[sp_col].value_counts(dropna=False).to_dict()}")
    sens_mask = df[sp_col].astype(str).str.contains("sensor", case=False, na=True)
    if sens_mask.any():
        df = df[sens_mask].copy()

u_subs = sorted(df[s_col].unique().tolist())
print(f"  Evaluating sensor-space S={len(u_subs)} subjects | NaNs in y/prob: {int(df[[y_col, p_col]].isna().sum().sum())}")

def bca_ci_full(vals, B=10000, alpha=0.05, seed=42):
    vals = np.asarray(vals, dtype=np.float64)
    n = len(vals)
    theta = float(np.mean(vals))
    if n < 3 or np.std(vals) < 1e-12:
        return theta, theta, 0.0, 0.0
    rng = np.random.default_rng(seed)
    boot = np.mean(vals[rng.integers(0, n, size=(B, n))], axis=1)
    prop = float(np.clip(np.mean(boot < theta), 1e-5, 1.0 - 1e-5))
    z0 = float(stats.norm.ppf(prop))
    jack = (np.sum(vals) - vals) / (n - 1.0)
    jm = np.mean(jack)
    num = np.sum((jm - jack) ** 3)
    den = 6.0 * (np.sum((jm - jack) ** 2) ** 1.5)
    acc = float(num / den) if abs(den) > 1e-12 else 0.0
    z_lo, z_hi = stats.norm.ppf(alpha / 2.0), stats.norm.ppf(1.0 - alpha / 2.0)
    a1 = float(np.clip(stats.norm.cdf(z0 + (z0 + z_lo) / max(1e-6, 1.0 - acc * (z0 + z_lo))), 1e-4, 1.0 - 1e-4))
    a2 = float(np.clip(stats.norm.cdf(z0 + (z0 + z_hi) / max(1e-6, 1.0 - acc * (z0 + z_hi))), 1e-4, 1.0 - 1e-4))
    return float(np.quantile(boot, a1)), float(np.quantile(boot, a2)), z0, acc

def hier_ci(mat_sk, B=10000, seed=42):
    S, K = mat_sk.shape
    rng = np.random.default_rng(seed)
    s_i = rng.integers(0, S, size=(B, S))
    k_i = rng.integers(0, K, size=(B, S))
    boot = np.mean(mat_sk[s_i, k_i], axis=1)
    return float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))

def moving_block_ci(dm, L=6, B=1000, seed=42):
    rng = np.random.default_rng(seed)
    # Use seed 0 (or first seed) per subject for clean block temporal sequence
    first_sd = sorted(dm[sd_col].unique())[0]
    d0 = dm[dm[sd_col] == first_sd]
    series = [(g[y_col].values.astype(int), g[p_col].values.astype(np.float64)) for _, g in d0.groupby(s_col)]
    S = len(series)
    boots = np.empty(B, dtype=np.float64)
    for b in range(B):
        accs = []
        for si in rng.integers(0, S, size=S):
            yt, yp = series[si]
            n = len(yt)
            starts = rng.integers(0, max(1, n - L + 1), size=max(1, int(np.ceil(n / L))))
            idx = np.concatenate([np.arange(st, min(st + L, n)) for st in starts])[:n]
            if len(np.unique(yt[idx])) > 1:
                accs.append(balanced_accuracy_score(yt[idx], yp[idx] >= 0.50) * 100.0)
        boots[b] = np.mean(accs) if accs else 50.0
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))

def sign_flip_p(deltas, B=10000, seed=42):
    d = np.asarray(deltas, dtype=np.float64)
    obs = abs(float(np.mean(d)))
    rng = np.random.default_rng(seed)
    null = np.abs(np.mean(rng.choice([-1.0, 1.0], size=(B, len(d))) * d[None, :], axis=1))
    return float((np.sum(null >= obs) + 1) / (B + 1))

def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    prev = 0.0
    for r, idx in enumerate(order):
        val = max(prev, min(1.0, (m - r) * pvals[idx]))
        adj[idx] = val
        prev = val
    return adj.tolist()

# Build per-(model, subject, seed) matrices
models = sorted(df[m_col].unique().tolist())
valid_models = [m for m in models if df[df[m_col] == m][s_col].nunique() == len(u_subs)]
sub_ba_map, mat_ba_map, sub_au_map = {}, {}, {}
rows_out = []
max_mc_drift = 0.0
hier_ok_cnt = 0

for m in valid_models:
    dm = df[df[m_col] == m]
    seeds = sorted(dm[sd_col].unique().tolist())
    mat_ba = np.zeros((len(u_subs), len(seeds)))
    mat_au = np.zeros((len(u_subs), len(seeds)))
    for i, s in enumerate(u_subs):
        ds = dm[dm[s_col] == s]
        for j, sd in enumerate(seeds):
            dss = ds[ds[sd_col] == sd]
            yt, yp = dss[y_col].values.astype(int), dss[p_col].values.astype(np.float64)
            mat_ba[i, j] = balanced_accuracy_score(yt, yp >= 0.50) * 100.0
            mat_au[i, j] = roc_auc_score(yt, yp) if len(np.unique(yt)) > 1 else 0.5
    sub_ba = mat_ba.mean(axis=1)
    sub_au = mat_au.mean(axis=1)
    sub_ba_map[m] = sub_ba
    mat_ba_map[m] = mat_ba
    sub_au_map[m] = sub_au

    lo1, hi1, z0, acc = bca_ci_full(sub_ba, B=10000, seed=42)
    lo2, hi2, _, _ = bca_ci_full(sub_ba, B=10000, seed=999)
    drift = max(abs(lo1 - lo2), abs(hi1 - hi2))
    max_mc_drift = max(max_mc_drift, drift)

    h_lo, h_hi = hier_ci(mat_ba, B=10000, seed=42)
    b_lo, b_hi = moving_block_ci(dm, L=6, B=1000, seed=42)
    au_lo, au_hi, _, _ = bca_ci_full(sub_au, B=10000, seed=42)

    # Hierarchical CI should be roughly >= cluster CI (allowing 0.5% MC tolerance for single-seed models)
    if (h_hi - h_lo) >= (hi1 - lo1) - 0.8:
        hier_ok_cnt += 1

    rows_out.append({
        "Model": m,
        "N_Subs": len(u_subs),
        "N_Seeds": len(seeds),
        "BalAcc_Mean": round(float(sub_ba.mean()), 2),
        "BalAcc_SD": round(float(sub_ba.std(ddof=1)), 2),
        "BCa_95CI": f"[{lo1:.2f}, {hi1:.2f}]",
        "Hier_95CI": f"[{h_lo:.2f}, {h_hi:.2f}]",
        "BlockL6_95CI": f"[{b_lo:.2f}, {b_hi:.2f}]",
        "AUROC_BCa95": f"{sub_au.mean():.3f} [{au_lo:.3f}, {au_hi:.3f}]",
        "BCa_z0": round(z0, 3),
        "BCa_acc": round(acc, 4),
        "MC_Drift": round(drift, 3),
    })

# Anti-cheat check: Compare Subject-Cluster CI width vs Illegal Window-Level CI width on Reference model
ref_m = "GazeGraph" if "GazeGraph" in valid_models else valid_models[-1]
dm_ref = df[(df[m_col] == ref_m) & (df[sd_col] == sorted(df[df[m_col] == ref_m][sd_col].unique())[0])]
yt_w, yp_w = dm_ref[y_col].values.astype(int), (dm_ref[p_col].values >= 0.50).astype(int)
rng_w = np.random.default_rng(42)
w_boots = []
for _ in range(500):
    ix = rng_w.integers(0, len(yt_w), size=len(yt_w))
    w_boots.append(balanced_accuracy_score(yt_w[ix], yp_w[ix]) * 100.0)
win_ci_width = float(np.quantile(w_boots, 0.975) - np.quantile(w_boots, 0.025))
sub_lo, sub_hi, _, _ = bca_ci_full(sub_ba_map[ref_m], B=10000, seed=42)
sub_ci_width = sub_hi - sub_lo

# Paired Hypothesis Tests vs Reference Model
comp_models = [m for m in valid_models if m != ref_m]
p_wilc_raw, h_rows = [], []
for m in comp_models:
    delta = sub_ba_map[ref_m] - sub_ba_map[m]
    d_lo, d_hi, _, _ = bca_ci_full(delta, B=10000, seed=42)
    try:
        _, pw = stats.wilcoxon(delta, alternative="two-sided")
    except Exception:
        pw = 1.0
    p_sf = sign_flip_p(delta, B=10000, seed=42)
    p_wilc_raw.append(float(pw))
    ci_excl_0 = (d_lo > 0.0) or (d_hi < 0.0)
    agree = (ci_excl_0 == (p_sf < 0.05))
    h_rows.append({
        "Comparison": f"{ref_m} vs {m}",
        "Delta_Mean": round(float(delta.mean()), 2),
        "Delta_BCa95CI": f"[{d_lo:+.2f}, {d_hi:+.2f}]",
        "p_Wilcoxon_Raw": float(pw),
        "p_SignFlip_10k": round(p_sf, 4),
        "CI_pVal_Consistent": agree,
    })

holm_adj = holm_bonferroni(p_wilc_raw)
for i, r in enumerate(h_rows):
    r["p_Wilcoxon_Holm"] = round(holm_adj[i], 4)

df_ver = pd.DataFrame(rows_out).sort_values("BalAcc_Mean", ascending=False)
df_hyp = pd.DataFrame(h_rows)
df_ver.to_csv(RES / "table1_verified_bootstrap_S29.csv", index=False)
df_hyp.to_csv(RES / "table11_verified_hypothesis_S29.csv", index=False)

# ---
# PART 3: PASS / FAIL SCORECARD
# ---
print("\n=== 3. 6-POINT BOOTSTRAPPING RIGOR SCORECARD ===")
c1 = (len(u_subs) == 29) and (int(df[[y_col, p_col]].isna().sum().sum()) == 0)
c2 = (max_mc_drift < 0.25)
c3 = (sub_ci_width > 3.0 * win_ci_width)
c4 = (hier_ok_cnt == len(valid_models))
c5 = all(r["CI_pVal_Consistent"] for r in h_rows)
c6 = (Path(RES / "table11_hypothesis_tests.csv").stat().st_mtime >= PM_PATH.stat().st_mtime) if (RES / "table11_hypothesis_tests.csv").exists() else False

print(f"  [{'PASS' if c1 else 'FAIL'}] Check 1 - Complete S=29 & Zero NaNs          : S={len(u_subs)}/29, Models={len(valid_models)}")
print(f"  [{'PASS' if c2 else 'FAIL'}] Check 2 - B=10,000 MC Convergence            : Max drift across seeds = {max_mc_drift:.3f}% (target < 0.25%)")
print(f"  [{'PASS' if c3 else 'FAIL'}] Check 3 - Subject-Cluster vs Window AntiCheat: Subject CI width={sub_ci_width:.2f}% vs Illegal Window CI={win_ci_width:.2f}% ({sub_ci_width/max(win_ci_width,1e-6):.1f}x)")
print(f"  [{'PASS' if c4 else 'FAIL'}] Check 4 - Hierarchical >= Cluster Coverage   : {hier_ok_cnt}/{len(valid_models)} models consistent")
print(f"  [{'PASS' if c5 else 'FAIL'}] Check 5 - Paired BCa CI <-> SignFlip p Agree : {sum(r['CI_pVal_Consistent'] for r in h_rows)}/{len(h_rows)} comparisons agree")
print(f"  [{'PASS' if c6 else 'FAIL'}] Check 6 - Disk table11 Synced with Nov20 CSV : {'Synced' if c6 else 'STALE Nov-16 table11 on disk! (Use newly saved table11_verified_hypothesis_S29.csv)'}")

print("\n=== 4. FRESH VERIFIED S=29 BOOTSTRAP TABLE (Top 10 Models) ===")
print(df_ver[["Model", "N_Seeds", "BalAcc_Mean", "BCa_95CI", "Hier_95CI", "BlockL6_95CI", "AUROC_BCa95", "MC_Drift"]].head(10).to_string(index=False))
print(f"\nSaved: table1_verified_bootstrap_S29.csv & table11_verified_hypothesis_S29.csv ({time.perf_counter()-t0:.1f}s)")
