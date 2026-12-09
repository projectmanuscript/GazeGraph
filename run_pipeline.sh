#!/usr/bin/env bash
set -euo pipefail
export GAZEGRAPH_ROOT="${GAZEGRAPH_ROOT:-$(pwd)}"

# Preprocessing
python3 -u 01_preprocessing/preprocess_eeg.py
python3 -u 01_preprocessing/segments.py
python3 -u 01_preprocessing/sync_clock.py

# Feature Extraction
python3 -u 02_features/and_07_rebuild_backbone.py
python3 -u 02_features/compute_connectomes.py
python3 -u 02_features/specparam_fundamental_diagnosis.py
python3 -u 02_features/step14_connectivity_step15_addiction.py
python3 -u 02_features/windowing_and_features.py

# Models & Training
python3 -u 03_models/baselines.py
python3 -u 03_models/gazegraph_math_core.py
python3 -u 03_models/gazegraph_sota.py
python3 -u 03_models/gpu_g1_g2_g3_and_gate1.py
python3 -u 03_models/gpu_g8_simplified_gazegraph.py
python3 -u 03_models/loso_trainer.py
python3 -u 03_models/run_benchmarks.py
python3 -u 03_models/unified_gazegraph_core.py

# Evaluation & Calibration
python3 -u 04_evaluation/finish_table8_t3.py
python3 -u 04_evaluation/honest_gazegraph_vs_specparam_stress_test.py
python3 -u 04_evaluation/phase1_recompute_cpu_suite.py
python3 -u 04_evaluation/rebuild_from_predictions.py
# bash 04_evaluation/run_pipeline.sh
python3 -u 04_evaluation/stage1_cpu_recompute_all.py
python3 -u 04_evaluation/step7_calibration_gate2.py
python3 -u 04_evaluation/step9_10_11_12.py
python3 -u 04_evaluation/t3_ood_figs_latency.py

# Statistical Analysis
python3 -u 05_statistics/assemble_table2_and_appendix_figs.py
python3 -u 05_statistics/bootstrap_stats_engine.py
python3 -u 05_statistics/format_table1_by_family.py
python3 -u 05_statistics/metrics_core_v9.py
python3 -u 05_statistics/source_space_bootstrap_and_fig8.py
python3 -u 05_statistics/statistics_lme_nbs.py
python3 -u 05_statistics/step5_fig3_and_step7_matching.py
python3 -u 05_statistics/step8_timing_step13_stats_step16_difficulty.py
python3 -u 05_statistics/tail_risk_m3.py

# Ablations & Mechanisms
python3 -u 06_ablations/ablations_and_confounds.py
python3 -u 06_ablations/fast_gate1_destruction.py
python3 -u 06_ablations/phase2_gpu_within_run_ica_and_group_ablations.py
python3 -u 06_ablations/phase2c_dual_gpu_ablations_and_lite.py
python3 -u 06_ablations/pooling_matched_m3_meanfill_chloss.py
python3 -u 06_ablations/stage2_dual_a30_step7a_and_step9.py
python3 -u 06_ablations/step12_t3_addiction.py
python3 -u 06_ablations/step6_additive_buildup_gpu.py
python3 -u 06_ablations/stepa3c_spectral_only_chloss_dual_a30.py

# Stress Tests & Controls
python3 -u 07_stress_tests/audit_and_phenotype.py
python3 -u 07_stress_tests/audit_bootstrapping_rigor.py
python3 -u 07_stress_tests/audit_leakage_and_overfitting.py
python3 -u 07_stress_tests/audit_phase1_to_6_state.py
python3 -u 07_stress_tests/audit_results.py
python3 -u 07_stress_tests/controls_and_retrains.py
python3 -u 07_stress_tests/cpu_g4_g9_g10_and_bp_gate1.py
python3 -u 07_stress_tests/final_continuity_and_truth_audit.py
python3 -u 07_stress_tests/forensic_shift_audit.py
python3 -u 07_stress_tests/g4_order_controls_zero_ctx_gpu.py
python3 -u 07_stress_tests/gate3_bandpower_ica_v1.py
python3 -u 07_stress_tests/gpu_g4_g5ica_g7_g9_g10.py
python3 -u 07_stress_tests/ica_100pct_parity_rebuild_and_eval_gpu.py
python3 -u 07_stress_tests/parity_ica_and_oot5_final_gpu.py
python3 -u 07_stress_tests/reconcile_audit_and_master_schema.py
python3 -u 07_stress_tests/stage0_forensic_inventory.py
python3 -u 07_stress_tests/step5_ica_background.py

# External Validation (CHB-MIT)
python3 -u 08_external_validation/chbmit_complete_with_wpli_gpu.py
python3 -u 08_external_validation/chbmit_external_replication.py

# Publication Figures
python3 -u 09_figures/build_all22_vector_figures_pdf.py
python3 -u 09_figures/complete_paper_tables_and_figures.py
python3 -u 09_figures/gazegraph_vs_baselines_visual_suite.py
python3 -u 09_figures/generate_confusion_matrices.py
python3 -u 09_figures/generate_master_block_diagram.py
python3 -u 09_figures/interpretability_and_figures.py
