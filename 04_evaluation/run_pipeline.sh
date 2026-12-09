#!/usr/bin/env bash
# Master step-by-step execution guide for GazeGraph (Stages 01 to 09)
set -euo pipefail

export GAZEGRAPH_ROOT="${GAZEGRAPH_ROOT:-$(pwd)}"

# ----------------------------------------------------------------------
# Stage 01 -- Data Preprocessing
# ----------------------------------------------------------------------
python3 -u 01_data_preprocessing/01_stage0_forensic_inventory.py
python3 -u 01_data_preprocessing/02_discover_and_verify.py
python3 -u 01_data_preprocessing/03_preprocess_eeg.py

# ----------------------------------------------------------------------
# Stage 02 -- Data Organization & Feature/Graph Construction
# ----------------------------------------------------------------------
python3 -u 02_data_organization/01_specparam_fundamental_diagnosis.py
python3 -u 02_data_organization/02_forensic_verify_context_and_manuscript.py
python3 -u 02_data_organization/03_windowing_and_features.py
python3 -u 02_data_organization/04_bench_hard5_v2.py
python3 -u 02_data_organization/05_bench_hard5_v3.py
python3 -u 02_data_organization/06_bench_v4_full29.py
python3 -u 02_data_organization/07_bench_v6_full29.py
python3 -u 02_data_organization/08_diagnose_speed_and_2dz.py
python3 -u 02_data_organization/09_dissect_v3_full29.py
python3 -u 02_data_organization/10_phase6_generate_clean_figures.py
python3 -u 02_data_organization/11_run_v6_master_pipeline.py
python3 -u 02_data_organization/12_verify_bsa_breakthrough.py
python3 -u 02_data_organization/13_verify_v31_gate.py
python3 -u 02_data_organization/14_verify_v32_gate.py
python3 -u 02_data_organization/15_step14_connectivity_step15_addiction.py

# ----------------------------------------------------------------------
# Stage 03 -- Model Training (Proposed GazeGraph & All Baselines)
# ----------------------------------------------------------------------
python3 -u 03_model_training/01_stage3_dual_a30_steps7b_8_11.py
bash 03_model_training/02_run_stage2_dual_a30.sh
bash 03_model_training/03_run_stage3_dual_a30.sh
python3 -u 03_model_training/04_complete_paper_tables_and_figures.py
python3 -u 03_model_training/05_gazegraph_math_core.py
python3 -u 03_model_training/06_gazegraph_superior_core.py
python3 -u 03_model_training/07_run_all_6_phases.py
python3 -u 03_model_training/08_run_benchmarks.py
python3 -u 03_model_training/09_run_phase6_figures_and_freeze.py
python3 -u 03_model_training/10_run_phases1_3_5_cpu.py
python3 -u 03_model_training/11_run_phases2_4_gpu_worker.py
bash 03_model_training/12_run_v6_nohup.sh
python3 -u 03_model_training/13_unified_gazegraph_core.py
bash 03_model_training/14_run_all_v7_nohup.sh
bash 03_model_training/15_run_phase2f_final_gpu_wave.sh
python3 -u 03_model_training/16_baselines.py
python3 -u 03_model_training/17_gazegraph_sota.py
python3 -u 03_model_training/18_loso_trainer.py

# ----------------------------------------------------------------------
# Stage 04 -- Cross-Model Comparison & Calibration Regimes
# ----------------------------------------------------------------------
python3 -u 04_model_comparison/01_stage1_cpu_recompute_all.py
python3 -u 04_model_comparison/02_honest_gazegraph_vs_specparam_stress_test.py
python3 -u 04_model_comparison/03_phasea_complete_inspection.py
python3 -u 04_model_comparison/04_phaseb_cpu_fixes_a1_a2_a3b_a4.py
python3 -u 04_model_comparison/05_rebuild_zero_overlap_hq_manuscript.py
python3 -u 04_model_comparison/06_pooling_matched_m3_meanfill_chloss.py
python3 -u 04_model_comparison/07_fix_touch_count_wording_and_sync_docx.py
python3 -u 04_model_comparison/08_final_lock_context_prose_and_sync_all.py
python3 -u 04_model_comparison/09_midl_fixes.py
python3 -u 04_model_comparison/10_sweep_missing_shards.py
python3 -u 04_model_comparison/11_auto_remaining.py
python3 -u 04_model_comparison/12_checklist_verifier.py
python3 -u 04_model_comparison/13_smart_inspect_and_sweep.py
python3 -u 04_model_comparison/14_format_table1_by_family.py
python3 -u 04_model_comparison/15_master_cache_bridge.py
python3 -u 04_model_comparison/16_cache_schema_inspector.py
python3 -u 04_model_comparison/17_generate_missing_figs_and_appendix_tex.py
python3 -u 04_model_comparison/18_compile_midl_master_word_doc.py
python3 -u 04_model_comparison/19_segments.py
python3 -u 04_model_comparison/20_sync_clock.py
python3 -u 04_model_comparison/21_and_07_rebuild_backbone.py
python3 -u 04_model_comparison/22_compute_connectomes.py
python3 -u 04_model_comparison/23_finish_table8_t3.py
python3 -u 04_model_comparison/24_interpretability_and_figures.py
python3 -u 04_model_comparison/25_export_overleaf_latex_and_zip.py
bash 04_model_comparison/26_auto_fix_oom_and_freeze.sh
bash 04_model_comparison/27_build_final_word_package.sh
python3 -u 04_model_comparison/28_check_eta.py
python3 -u 04_model_comparison/29_compile_master_word_report.py
python3 -u 04_model_comparison/30_complete_remaining_pipeline.py
python3 -u 04_model_comparison/31_diag_probs.py
python3 -u 04_model_comparison/32_display_comparison.py
python3 -u 04_model_comparison/33_eta_wave2.py
bash 04_model_comparison/34_export_single_word_report.sh
python3 -u 04_model_comparison/35_find_exact_missing_shards.py
python3 -u 04_model_comparison/36_generate_master_block_diagram.py
python3 -u 04_model_comparison/37_generate_pdf_report.py
python3 -u 04_model_comparison/38_generate_sota_pdf_report.py
python3 -u 04_model_comparison/39_generate_word_report.py
bash 04_model_comparison/40_launch_phases2_4_nohup.sh
bash 04_model_comparison/41_launch_v6_fasttrack_nohup.sh
bash 04_model_comparison/42_launch_v6_master_nohup.sh
python3 -u 04_model_comparison/43_master_midl2027_pipeline.py
python3 -u 04_model_comparison/44_patch_wave1.py
python3 -u 04_model_comparison/45_patch_wave2_vram_guard.py
python3 -u 04_model_comparison/46_phase1_fix_bugs_and_recompute.py
python3 -u 04_model_comparison/47_phase2_to_5_master_reruns.py
python3 -u 04_model_comparison/48_save_completed_m3_m1_results.py
bash 04_model_comparison/49_sweep_missing_wave2_and_freeze.sh
python3 -u 04_model_comparison/50_v6_fasttrack_finalize.py
python3 -u 04_model_comparison/51_v6_fasttrack_worker.py
python3 -u 04_model_comparison/52_init.py
python3 -u 04_model_comparison/53_build_ultimate_single_word_masterpiece.py
python3 -u 04_model_comparison/54_live_dashboard.py
bash 04_model_comparison/55_live_monitor.sh

# ----------------------------------------------------------------------
# Stage 05 -- Bootstrapping & Statistical Testing
# ----------------------------------------------------------------------
python3 -u 05_bootstrapping_and_statistics/02_tail_risk_m3.py
python3 -u 05_bootstrapping_and_statistics/03_controls_and_retrains.py
python3 -u 05_bootstrapping_and_statistics/04_t3_ood_figs_latency.py
python3 -u 05_bootstrapping_and_statistics/05_step5_fig3_and_step7_matching.py
python3 -u 05_bootstrapping_and_statistics/06_assemble_table2_and_appendix_figs.py
python3 -u 05_bootstrapping_and_statistics/07_execute_all_pending.py
python3 -u 05_bootstrapping_and_statistics/08_finish_all_pending_exact.py
python3 -u 05_bootstrapping_and_statistics/09_complete_all_remaining_100pct.py
python3 -u 05_bootstrapping_and_statistics/10_generate_confusion_matrices.py
python3 -u 05_bootstrapping_and_statistics/11_build_ultra_hd_confusion_matrices_docx.py
python3 -u 05_bootstrapping_and_statistics/12_gazegraph_vs_baselines_visual_suite.py
python3 -u 05_bootstrapping_and_statistics/13_rebuild_from_predictions.py
python3 -u 05_bootstrapping_and_statistics/14_statistics_lme_nbs.py
python3 -u 05_bootstrapping_and_statistics/15_source_space_bootstrap_and_fig8.py
python3 -u 05_bootstrapping_and_statistics/16_bootstrap_stats_engine.py
python3 -u 05_bootstrapping_and_statistics/17_check_master_status.py
python3 -u 05_bootstrapping_and_statistics/18_check_wave2_status.py
python3 -u 05_bootstrapping_and_statistics/19_connect_status.py
python3 -u 05_bootstrapping_and_statistics/20_step7_calibration_gate2.py
python3 -u 05_bootstrapping_and_statistics/21_polish_step7_table.py
python3 -u 05_bootstrapping_and_statistics/22_step8_timing_step13_stats_step16_difficulty.py
python3 -u 05_bootstrapping_and_statistics/23_step9_10_11_12.py
python3 -u 05_bootstrapping_and_statistics/24_fix_step11_gaze_physio_and_check_c13.py
python3 -u 05_bootstrapping_and_statistics/25_gpu_g8_simplified_gazegraph.py
python3 -u 05_bootstrapping_and_statistics/26_gpu_g1_g2_g3_and_gate1.py
python3 -u 05_bootstrapping_and_statistics/27_consolidate_master_v7_and_rebuild_all.py
python3 -u 05_bootstrapping_and_statistics/28_fill_remaining_gaps_step9params_g7spec_eegnet.py
python3 -u 05_bootstrapping_and_statistics/29_phase1_recompute_cpu_suite.py
python3 -u 05_bootstrapping_and_statistics/30_phase2_closure_params_step4_g7.py

# ----------------------------------------------------------------------
# Stage 06 -- Ablations & Mechanistic Attribution
# ----------------------------------------------------------------------
python3 -u 06_ablations_and_mechanisms/01_stage2_dual_a30_step7a_and_step9.py
python3 -u 06_ablations_and_mechanisms/02_stepa3c_spectral_only_chloss_dual_a30.py
python3 -u 06_ablations_and_mechanisms/03_step12_t3_addiction.py
python3 -u 06_ablations_and_mechanisms/04_ablations_and_confounds.py
python3 -u 06_ablations_and_mechanisms/05_fast_gate1_destruction.py
python3 -u 06_ablations_and_mechanisms/06_phase2c_dual_gpu_ablations_and_lite.py
python3 -u 06_ablations_and_mechanisms/07_step6_additive_buildup_gpu.py

# ----------------------------------------------------------------------
# Stage 07 -- Complete Scientific & Reproducibility Audit
# ----------------------------------------------------------------------
python3 -u 07_complete_audit/01_final_continuity_and_truth_audit.py
python3 -u 07_complete_audit/02_audit_results.py
python3 -u 07_complete_audit/03_lock_canonical_and_t1.py
python3 -u 07_complete_audit/04_purge_audit_freeze.py
python3 -u 07_complete_audit/05_fix_step5_step6_and_audit_step1.py
python3 -u 07_complete_audit/06_fix_step7_n27_and_audit_green.py
python3 -u 07_complete_audit/07_audit_and_phenotype.py
python3 -u 07_complete_audit/08_audit_leakage_and_overfitting.py
python3 -u 07_complete_audit/09_audit_bootstrapping_rigor.py
python3 -u 07_complete_audit/10_audit_phase1_to_6_state.py
python3 -u 07_complete_audit/11_audit_results.py
python3 -u 07_complete_audit/12_forensic_shift_audit.py
python3 -u 07_complete_audit/13_reconcile_audit_and_master_schema.py
python3 -u 07_complete_audit/14_step5_ica_background.py
python3 -u 07_complete_audit/15_cpu_g4_g9_g10_and_bp_gate1.py
python3 -u 07_complete_audit/16_gate3_bandpower_ica_v1.py
python3 -u 07_complete_audit/17_gpu_g4_g5ica_g7_g9_g10.py
python3 -u 07_complete_audit/18_phase0_freeze_and_9_audits.py
python3 -u 07_complete_audit/19_phase2_gpu_within_run_ica_and_group_ablations.py
python3 -u 07_complete_audit/20_g4_order_controls_zero_ctx_gpu.py
python3 -u 07_complete_audit/21_ica_100pct_parity_rebuild_and_eval_gpu.py
python3 -u 07_complete_audit/22_parity_ica_and_oot5_final_gpu.py
python3 -u 07_complete_audit/23_master_checklist_audit.py
bash 07_complete_audit/24_run_phase2f_ica_parity_master.sh

# ----------------------------------------------------------------------
# Stage 08 -- External Clinical Validation (PhysioNet CHB-MIT)
# ----------------------------------------------------------------------
python3 -u 08_external_validation/01_apply_4_high_roi_upgrades.py
python3 -u 08_external_validation/02_phasea_forensic_discovery.py
python3 -u 08_external_validation/03_phaseb_finish_a3b_a4_and_a1check.py
python3 -u 08_external_validation/04_build_github_text_files.py
python3 -u 08_external_validation/05_pack_all_codes.py
python3 -u 08_external_validation/06_chbmit_external_replication.py
python3 -u 08_external_validation/07_build_final_midl_v7_paper_and_freeze.py
python3 -u 08_external_validation/08_audit_patch_and_complete_remaining.py
python3 -u 08_external_validation/09_chbmit_complete_with_wpli_gpu.py
python3 -u 08_external_validation/10_final_v8_figures_tables_and_docx_freeze.py

# ----------------------------------------------------------------------
# Stage 09 -- Publication Plots, Vector Figures & Tables
# ----------------------------------------------------------------------
python3 -u 09_plots_and_figures/01_stage4_master_predictions_and_all22_figures.py
python3 -u 09_plots_and_figures/02_stage5_build_grazegraph_new_v9_final.py
python3 -u 09_plots_and_figures/03_build_gg_new_publication_docx.py
python3 -u 09_plots_and_figures/04_build_all22_vector_figures_pdf.py
python3 -u 09_plots_and_figures/05_apply_reviewer_fig_fixes_and_rebuild_all.py
python3 -u 09_plots_and_figures/06_apply_reviewer_fig_fixes_rev2.py
python3 -u 09_plots_and_figures/07_phase1b_remaining_cpu_and_tost_plots.py
python3 -u 09_plots_and_figures/08_build_grazegraph_new_masterpiece.py
