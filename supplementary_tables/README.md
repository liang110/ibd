# EstiScore publication tables

Four main tables and 82 supplementary CSVs in 21 groups accompany the article. Run `python scripts/build_supplementary_workbook.py` from the repository root to create `results/EstiScore_BiB/EstiScore_Supplementary_Tables_S1_S21.xlsx`. The workbook contains an index plus the 82 numbered supplementary tables. The four main tables appear in the manuscript. `Table_S11_estiscore_scope_and_applicability.csv` duplicates S11 and is excluded from the workbook.

Figure 4 uses the same HMP2 target and participant resamples throughout each paired comparison. S12m gives within-group and joint estimates for all 18 combinations. The score rows give 100 × AUROC, and the contrasts are in percentage points. S12n reports time windows and sampling sensitivity. S12o orders the contributions of 27 controls separately in each analysis. S12p–r cover site and subtype subsets, matched clinical measurements and paired L2 minus MLP contrasts. S12s–v include paired model and case-reference contrasts, repeat visits, run diagnostics and majority crossings. S15e–g report simulated coverage, empirical calibration of two-model intervals and the distribution of visit counts. S1a records selected hyperparameters. S10a supplies the input digests. S21d gives the SVM comparison by run. See the project README for executable examples.

## Main tables

- [`Main_Table_1_protocol_vs_existing_tools.csv`](Main_Table_1_protocol_vs_existing_tools.csv)
- [`Main_Table_2_protocol_objects_and_minimum_reporting_set.csv`](Main_Table_2_protocol_objects_and_minimum_reporting_set.csv)
- [`Main_Table_3_ibd_cohorts_and_baseline_ap.csv`](Main_Table_3_ibd_cohorts_and_baseline_ap.csv)
- [`Main_Table_4_worked_example_six_objects_2000.csv`](Main_Table_4_worked_example_six_objects_2000.csv)

## Supplementary tables

- [S1](Supplementary_Table_S1_upstream_grids_and_environments.csv) — 17 rows, 4 columns
- [S1a](Supplementary_Table_S1a_HMP2_full_training_choices.csv) — 180 rows, 7 columns
- [S2a](Supplementary_Table_S2a_cohorts_and_hmp2_curation.csv) — 33 rows, 12 columns
- [S2b](Supplementary_Table_S2b_126_shared_taxa_coordinates.csv) — 146 rows, 3 columns
- [S3](Supplementary_Table_S3_schema_and_validation_rules.csv) — 7 rows, 5 columns
- [S4](Supplementary_Table_S4_matched_six_directions_six_objects_2000.csv) — 2016 rows, 14 columns
- [S5](Supplementary_Table_S5_nielsen_windows_and_pair_strata.csv) — 29 rows, 15 columns
- [S6](Supplementary_Table_S6_contract_mass_and_prism_internal.csv) — 22 rows, 6 columns
- [S7](Supplementary_Table_S7_paired_brier_model_contrasts_2000.csv) — 120 rows, 13 columns
- [S8](Supplementary_Table_S8_native_siamcat_benchmark_and_bridge.csv) — 114 rows, 13 columns
- [S8a](Supplementary_Table_S8a_siamcat_precision_recall.csv) — 2 rows, 10 columns
- [S9](Supplementary_Table_S9_semisynthetic_and_leakage_controls.csv) — 8 rows, 11 columns
- [S10](Supplementary_Table_S10_independent_verification_and_rejections.csv) — 9 rows, 3 columns
- [S10a](Supplementary_Table_S10a_input_manifest.csv) — 10 rows, 4 columns
- [S10b](Supplementary_Table_S10b_weight_layout.csv) — 16 rows, 17 columns
- [S10c](Supplementary_Table_S10c_PRISM_HMP2_site_omissions.csv) — 24 rows, 33 columns
- [S10d](Supplementary_Table_S10d_joint_AUROC_draws.csv) — 2001 rows, 22 columns
- [S10e](Supplementary_Table_S10e_paired_score_map.csv) — 57 rows, 10 columns
- [S11](Supplementary_Table_S11_scope_and_claim_boundaries.csv) — 7 rows, 3 columns
- [S12a](Supplementary_Table_S12a_HMP2_full1584_six_objects_and_contrasts.csv) — 3600 rows, 14 columns
- [S12b](Supplementary_Table_S12b_HMP2_full1584_ordered_eligibility.csv) — 1728 rows, 12 columns
- [S12c](Supplementary_Table_S12c_HMP2_nested_full130_full105_matched105.csv) — 252 rows, 19 columns
- [S12d](Supplementary_Table_S12d_HMP2_full105_vs_full130_EA_CE.csv) — 504 rows, 11 columns
- [S12e](Supplementary_Table_S12e_HMP2_24excluded_vs_79matched_ibd_scores.csv) — 36 rows, 16 columns
- [S12f](Supplementary_Table_S12f_HMP2_activity_stratified_C_minus_E.csv) — 12 rows, 21 columns
- [S12g](Supplementary_Table_S12g_HMP2_EA_bilinear_and_leaveoneout_E5002.csv) — 18 rows, 13 columns
- [S12h](Supplementary_Table_S12h_HMP2_visit_vs_avg_decomposition.csv) — 18 rows, 19 columns
- [S12i](Supplementary_Table_S12i_HMP2_within_days_k_windows.csv) — 18 rows, 15 columns
- [S12j](Supplementary_Table_S12j_HMP2_case_vs_control_followup_2000.csv) — 18 rows, 74 columns
- [S12k](Supplementary_Table_S12k_HMP2_constant118_paired_calendar_2000.csv) — 18 rows, 25 columns
- [S12l](Supplementary_Table_S12l_reverse_order_decomposition_2000.csv) — 24 rows, 23 columns
- [S12m](Supplementary_Table_S12m_group_decomposition.csv) — 342 rows, 12 columns
- [S12n](Supplementary_Table_S12n_paired_windows.csv) — 702 rows, 13 columns
- [S12o](Supplementary_Table_S12o_control_contributions.csv) — 486 rows, 9 columns
- [S12p](Supplementary_Table_S12p_hmp2_site_subtype.csv) — 162 rows, 19 columns
- [S12q](Supplementary_Table_S12q_hmp2_paired_scores.csv) — 6 rows, 23 columns
- [S12r](Supplementary_Table_S12r_hmp2_model_contrasts.csv) — 27 rows, 22 columns
- [S12s](Supplementary_Table_S12s_conditional_control.csv) — 378 rows, 13 columns
- [S12t](Supplementary_Table_S12t_repeat_contrasts.csv) — 378 rows, 14 columns
- [S12u](Supplementary_Table_S12u_run_diagnostics.csv) — 216 rows, 18 columns
- [S12v](Supplementary_Table_S12v_control_scores.csv) — 198 rows, 14 columns
- [S12w](Supplementary_Table_S12w_control_aggregation.csv) — 90 rows, 15 columns
- [S12x](Supplementary_Table_S12x_probability_scale.csv) — 1350 rows, 17 columns
- [S12y](Supplementary_Table_S12y_control_visits.csv) — 630 rows, 16 columns
- [S12z](Supplementary_Table_S12z_source_comparisons.csv) — 216 rows, 20 columns
- [S13a](Supplementary_Table_S13a_all16_scopes_leader_changes_2000.csv) — 592 rows, 32 columns
- [S13b](Supplementary_Table_S13b_all16_scopes_prespecified_pairs_2000.csv) — 520 rows, 12 columns
- [S13c](Supplementary_Table_S13c_run_diversity_all_models.csv) — 91 rows, 7 columns
- [S14a](Supplementary_Table_S14a_NielsenESP_source_six_objects_and_contrasts.csv) — 2160 rows, 14 columns
- [S14b](Supplementary_Table_S14b_NielsenESP_to_PRISM_prespecified_pairs_2000.csv) — 40 rows, 12 columns
- [S14c](Supplementary_Table_S14c_Nielsen_66repeat_V1_vs_V2.csv) — 21 rows, 11 columns
- [S14d](Supplementary_Table_S14d_Nielsen_CminusV1_and_country_interaction.csv) — 63 rows, 14 columns
- [S14e](Supplementary_Table_S14e_NielsenESP_target_six_objects_2000.csv) — 864 rows, 14 columns
- [S14f](Supplementary_Table_S14f_nielsen_rs_interaction_ci.csv) — 6 rows, 11 columns
- [S14g](Supplementary_Table_S14g_nielsen_paired_full_vs_esp_window_2000.csv) — 18 rows, 15 columns
- [S15a](Supplementary_Table_S15a_exact_rational_tie_benchmark.csv) — 84 rows, 9 columns
- [S15b](Supplementary_Table_S15b_simulation_R1_R4_pct_vs_bca.csv) — 392 rows, 25 columns
- [S15c](Supplementary_Table_S15c_random_one_specimen_vs_object_E.csv) — 120 rows, 15 columns
- [S15d](Supplementary_Table_S15d_cross_window_auroc_coverage_simulation.csv) — 24 rows, 26 columns
- [S15e](Supplementary_Table_S15e_group_coverage.csv) — 32 rows, 27 columns
- [S15f](Supplementary_Table_S15f_paired_empirical_coverage.csv) — 18 rows, 16 columns
- [S15g](Supplementary_Table_S15g_visit_distribution.csv) — 24 rows, 3 columns
- [S15h](Supplementary_Table_S15h_analytic_AUROC.csv) — 9 rows, 13 columns
- [S16a](Supplementary_Table_S16a_all16_scopes_dual_path_decomposition_2000.csv) — 8064 rows, 15 columns
- [S16b](Supplementary_Table_S16b_all16_scopes_four_pr_metrics_2000.csv) — 2048 rows, 15 columns
- [S16c](Supplementary_Table_S16c_reference_case_fractions.csv) — 24 rows, 12 columns
- [S16d](Supplementary_Table_S16d_table4_interval_comparison.csv) — 50 rows, 14 columns
- [S17a](Supplementary_Table_S17a_subtype_CD_vs_UC_stratified_2000.csv) — 7296 rows, 14 columns
- [S17b](Supplementary_Table_S17b_subtype_CD_vs_UC_leaders_2000.csv) — 64 rows, 13 columns
- [S18a](Supplementary_Table_S18a_HMP2_25_excluded_clinical_profile.csv) — 35 rows, 12 columns
- [S18b](Supplementary_Table_S18b_HMP2_full_inv_cluster_source_2000.csv) — 375 rows, 23 columns
- [S19a](Supplementary_Table_S19a_cross_cohort_calibration_diagnostics.csv) — 208 rows, 16 columns
- [S19b](Supplementary_Table_S19b_stratified_retained_mass_and_excluded_taxa.csv) — 125 rows, 31 columns
- [S19c](Supplementary_Table_S19c_other_taxa_127_closure_sensitivity_2000.csv) — 192 rows, 29 columns
- [S19d](Supplementary_Table_S19d_other_taxa_127_HMP2full_NielsenESP_2000.csv) — 96 rows, 19 columns
- [S19e](Supplementary_Table_S19e_retained_mass_eligibility.csv) — 180 rows, 18 columns
- [S19f](Supplementary_Table_S19f_probability_diagnostics.csv) — 18 rows, 11 columns
- [S20](Supplementary_Table_S20_nielsen_66repeat_l2_weights_and_driver_taxa.csv) — 126 rows, 18 columns
- [S21a](Supplementary_Table_S21a_upstream_configuration_sensitivity_2000.csv) — 168 rows, 39 columns
- [S21b](Supplementary_Table_S21b_balanced_xgboost_scale_pos_weight_2000.csv) — 32 rows, 19 columns
- [S21c](Supplementary_Table_S21c_without_svm_sensitivity.csv) — 23 rows, 10 columns
- [S21d](Supplementary_Table_S21d_svm_rank_orientation.csv) — 60 rows, 11 columns
