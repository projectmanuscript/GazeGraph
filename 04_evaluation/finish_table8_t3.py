#!/usr/bin/env python3
# Module: 04_model_comparison/23_finish_table8_t3.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 04_model_comparison/23_finish_table8_t3.py

import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch

from gazegraph.models.gazegraph_sota import build_anatomical_priors
from gazegraph.train.loso_trainer import evaluate_table8_t3_complete
from run_benchmarks import load_all_dataset, train_and_eval_gazegraph_fold

warnings.filterwarnings("ignore")
AUDIT_DIR = Path("derivatives/audit")
OUT_DIR = Path("runs/benchmark_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print(f"=== Computing Table 8 (T3 Subject-Level PSU Severity Regression on {DEVICE}) ===")
    data = load_all_dataset()
    unique_subs = np.unique(data["subs"])
    region_idx, node_pos_3d = build_anatomical_priors(data["ch_names"], DEVICE)

    psu_file = AUDIT_DIR / "psu_scores.csv"
    psu_df = pd.read_csv(psu_file)
    psu_dict = {
        r["participant_id"]: {"SAS": float(r["SAS_total"]), "MPPUS": float(r["MPPUS_total"])}
        for _, r in psu_df.iterrows()
    }
    cov_dict = {
        r["participant_id"]: [float(r.get("age", 25.0)), 1.0 if str(r.get("sex", "M")).upper().startswith("M") else 0.0]
        for _, r in psu_df.iterrows()
    }

    all_u_emb = np.zeros((len(data["y"]), 64), dtype=np.float32)
    for fold_idx, test_sub in enumerate(unique_subs):
        test_mask = (data["subs"] == test_sub)
        train_mask = ~test_mask
        _, u_te = train_and_eval_gazegraph_fold(
            data, train_mask, test_mask, region_idx, node_pos_3d, ablation="full", epochs=24, smooth_k=5
        )
        all_u_emb[test_mask] = u_te
        print(f"Extracted frozen T1 encoder embeddings for fold [{fold_idx+1:02d}/{len(unique_subs):02d}] ({test_sub})")

    np.save(OUT_DIR / "gazegraph_loso_embeddings.npy", all_u_emb)
    t8_df = evaluate_table8_t3_complete(all_u_emb, data["gt_full55"], data["y"], data["subs"], psu_dict, cov_dict)
    t8_df.to_csv(OUT_DIR / "table8_t3_psu_results.csv", index=False)

    print("\n" + "="*105)
    print("TABLE 8: SUBJECT-LEVEL PSU SEVERITY REGRESSION (T3 - NESTED LOO across SAS & MPPUS)")
    print("="*105)
    print(t8_df.to_string(index=False))

if __name__ == "__main__":
    main()
