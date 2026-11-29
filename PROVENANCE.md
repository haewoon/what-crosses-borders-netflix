# Provenance map

Where each result in the paper comes from. For every section, table, and figure, this lists the script
that produces the reported numbers (Source) and the file that holds them (Data). Section, table, and
figure numbers follow the camera-ready paper. Run scripts from the repository root.

## §3.1 Data Collection

- Source: `src/analysis/dataset_stats.py`; Data: `data/processed/netflix_top10_consolidated.csv`

## §3.2 Metadata Enrichment

- Source: `src/analysis/verify_matching_stats.py`; Data: `data/processed/netflix_top10_with_countries.csv`

## §4 Cross-Border Hit Incidence: Origins, Markets, and Content

- **Origin-subregion diversity and markets per subregion.** Source: `src/visualization/plot_origin_subregion_diversity_map.py`; Data: `results/revision_appendix/origin_subregion_diversity.csv`, `data/external/un_m49_subregion.csv`

## §4.1 Model Specification

- Source: `src/analysis/run_hit_model_revision.py`, `src/analysis/run_revision_targeted_sensitivities.py`; Data: `results/revision_hit_model/main_block_summary.csv`, `results/revision_hit_model/main_block_coefficients.csv`

## §4.3 The Origin-and-Consumer Hierarchy

- **Figure 1.** Source: `src/visualization/plot_main_two_panel.py`, `src/analysis/run_dmain_fe_scatter.py`; Data: `results/broader_panel/dmain_fe_scatter.csv`, `results/domestic_impact.csv`
- **FE-only AUC across origin-inclusion thresholds.** Source: `src/analysis/run_sustained_sweep.py`; Data: `results/broader_panel/sustained_sweep_*.csv`
- **GDP-and-distance absorption.** Source: `src/analysis/_fit_gravity_with_fe.py`; Data: `results/revision_anchor/gravity_with_fe_summary.csv`
- **Hofstede.** Source: `src/analysis/run_revision_hofstede_sensitivity.py`; Data: `results/revision_anchor/hofstede_drop_summary.csv`

## §4.4 Adding the Title-Level Content Block

- **D_main ladder, Table 2 upper block.** Source: `src/analysis/run_dmain_ladder_mediation.py`; Data: `results/broader_panel/dmain_ladder.csv`, `results/broader_panel/dmain_ladder_folds.csv`
- Source: `src/analysis/_intrinsic_phase1.py`, `src/analysis/_intrinsic_phase1_summary.py`, `src/analysis/_intrinsic_phase1_franchise_cv.py`, `src/analysis/_intrinsic_phase1_franchise_cv_repeated.py`; Data: `results/revision_hit_model/phase1_intrinsic_ladder_summary.csv`, `results/revision_hit_model/phase1_intrinsic_spec*.csv`, `results/revision_hit_model/phase1_intrinsic_franchise_spec*.csv`, `results/revision_hit_model/phase1_intrinsic_franchise_repeated_paired.csv`

## §4.5 Content Controls and the Origin Hierarchy

- Source: `src/analysis/run_dmain_ladder_mediation.py`; Data: `results/broader_panel/dmain_fe_mediation_summary.csv`, `results/broader_panel/dmain_fe_mediation_per_origin.csv`

## §4.6 Dyadic Proximity Block: Small Marginal Lift

- Source: `src/analysis/run_hit_model_revision.py`, `src/analysis/_intrinsic_phase1.py`, `src/analysis/_intrinsic_phase1_summary.py`, `src/analysis/run_revision_targeted_sensitivities.py`; Data: `results/revision_hit_model/main_block_summary.csv`, `results/revision_hit_model/phase1_intrinsic_ladder_summary.csv`, `results/revision_hit_model/main_block_calibration.csv`, `results/revision_hit_model/time_block_summary.csv`, `results/revision_hit_model/hit_threshold_summary.csv`, `results/revision_hit_model/lls_exclusion_summary.csv`

## §4.7 Hits That Last

- Source: `src/analysis/run_sustained_hit_sensitivity.py`; Data: `results/revision_hit_model/sustained_hit_ladder.csv`
- **ratio across origin cutoffs.** Source: `src/analysis/run_sustained_sweep.py`; Data: `results/broader_panel/sustained_sweep_*.csv`

## §5.2 Origin × Genre Decomposition for KR, JP, and IN

- **title bases.** Source: `src/analysis/run_representative_titles.py`; Data: `results/revision_appendix/positive_cell_title_counts.csv`
- **main-panel ORs.** Source: `src/analysis/run_carveout_ge10.py`, `src/analysis/run_carveout_bh_fdr.py`; Data: `results/broader_panel/carveout_ge10.csv`, `results/broader_panel/carveout_ge10_bh_fdr.csv`
- **dyadic sensitivity.** Source: `src/analysis/run_genre_origin_consumer_interactions.py`; Data: `results/revision_hit_model/genre_origin_interactions.csv`

## §5.3 Format Stratification: What Carries Each Signature

- **Table 3.** Source: `src/analysis/run_signature_film_tv_dmain.py`; Data: `results/broader_panel/signature_film_tv_dmain.csv`, `results/broader_panel/signature_film_tv_dmain_counts.csv`

## §6.1 General Reception Patterns

- **coverage, lag, and their link to domestic share.** Source: `src/analysis/compute_trend_correlations.py`, `src/analysis/compute_domestic_impact.py`; Data: `results/trend_metrics.csv`, `results/domestic_impact.csv`

## §6.2 Selective Reception Among Domestic-Strong Markets

- **Table 4.** Source: `src/analysis/compute_trend_correlations.py`, `src/analysis/compute_domestic_impact.py`; Data: `results/trend_metrics.csv`, `results/domestic_impact.csv`

## §8 Discussion: Returning to the Theoretical Debate

- **between-pair share of hit variance, 8%.** Source: `src/analysis/run_revision_collapsed_ladder.py`; Data: `results/revision_hit_model/hit_variance_by_pair.csv`

## Appendix A.1 Per-Origin FE Coefficient Shift Table

- Source: `src/analysis/run_dmain_ladder_mediation.py`; Data: `results/broader_panel/dmain_fe_mediation_per_origin.csv`, `results/broader_panel/dmain_fe_mediation_summary.csv`

## Appendix A.2 Missingness Audit for Excluded Production-Scale Fields

- Source: `src/analysis/_intrinsic_missingness_audit.py`; Data: `results/revision_hit_model/missingness_audit_summary.csv`, `results/revision_hit_model/missingness_audit_auc.csv`

## Appendix A.3 Dyad-Collapsed Grouped-Binomial GLM

- **Table A2.** Source: `src/analysis/run_hit_model_revision.py`; Data: `results/revision_hit_model/dyad_collapsed_summary.csv`, `results/revision_hit_model/dyad_collapsed_coefficients.csv`
- **Table A2, row-level coefficients without and with the expanded metadata block.** Data: `results/revision_hit_model/main_block_coefficients.csv`, `results/revision_hit_model/content_control_coefficients.csv`

## Appendix A.4 Origin Inclusion Threshold Sensitivity

- **Table A3.** Source: `src/analysis/run_threshold_sweep.py`; Data: `results/broader_panel/threshold_sweep_summary.csv`, `results/broader_panel/threshold_sweep_per_origin.csv`
- **Table A3, main-panel row.** Source: `src/analysis/run_dmain_ladder_mediation.py`; Data: `results/broader_panel/dmain_fe_mediation_summary.csv`, `results/broader_panel/dmain_fe_mediation_per_origin.csv`

## Appendix A.5 Top-Origin Removal Sensitivity

- **Table A4.** Source: `src/analysis/run_revision_top_origin_removal.py`; Data: `results/revision_anchor/top_origin_removal_summary.csv`

## Appendix A.6 Hit-Definition, Debut-Window, and Subset Sensitivities

- Source: `src/analysis/run_hit_model_revision.py`; Data: `results/revision_hit_model/debut_window_summary.csv`, `results/revision_hit_model/debut_window_coefficients.csv`, `results/revision_hit_model/originals_proxy_summary.csv`, `results/revision_hit_model/originals_proxy_coverage.csv`
- **hit thresholds.** Source: `src/analysis/run_revision_targeted_sensitivities.py`; Data: `results/revision_hit_model/hit_threshold_summary.csv`, `results/revision_hit_model/hit_threshold_delta_summary.csv`
- **single-origin sensitivity.** Source: `src/analysis/run_revision_single_origin_sensitivity.py`; Data: `results/revision_hit_model/single_origin_summary.csv`, `results/revision_hit_model/single_origin_delta_summary.csv`
- **Russia-excluded panel.** Source: `src/analysis/run_revision_review_diagnostics.py`; Data: `results/revision_review/russia_removal_summary.csv`

## Appendix A.7 CV Design and Calibration Diagnostics

- Source: `src/analysis/run_hit_model_revision.py`, `src/analysis/run_revision_collapsed_ladder.py`; Data: `results/revision_hit_model/main_block_summary.csv`, `results/revision_hit_model/main_block_fold_aucs.csv`, `results/revision_hit_model/main_block_delta_summary.csv`, `results/revision_hit_model/time_block_summary.csv`, `results/revision_hit_model/main_block_coefficients.csv`, `results/revision_hit_model/dyad_collapsed_summary.csv`, `results/revision_hit_model/dyad_model_ladder_summary.csv`, `results/revision_hit_model/dyad_collapsed_coefficients.csv`
- **Figure A1.** Source: `src/visualization/plot_revision_diagnostics.py`; Data: `results/revision_hit_model/main_block_calibration.csv`, `results/revision_hit_model/content_control_calibration.csv`
- **Figure A2.** Source: `src/visualization/plot_revision_diagnostics.py`; Data: `results/revision_hit_model/dyad_collapsed_coefficients.csv`

## Appendix A.8 Sustained-Hit Sensitivity

- Source: `src/analysis/run_sustained_hit_sensitivity.py`; Data: `results/revision_hit_model/sustained_hit_ladder.csv`

## Appendix B.1 Representative Titles per Signature

- **Table B1.** Source: `src/analysis/run_representative_titles.py`; Data: `results/revision_appendix/representative_titles_per_cell.csv`

## Appendix B.2 Robustness of the Origin × Genre Signatures and Sustained-Hit Pattern

- **Table B2.** Source: `src/analysis/run_carveout_sweep.py`, `src/analysis/run_sustained_sweep.py`, `src/analysis/run_carveout_ge10.py`; Data: `results/broader_panel/carveout_sweep_*.csv`, `results/broader_panel/carveout_ge10.csv`, `results/broader_panel/sustained_sweep_*.csv`
- **Table B2, main-panel gain ratio.** Source: `src/analysis/run_sustained_hit_sensitivity.py`; Data: `results/revision_hit_model/sustained_hit_ladder.csv`

## Appendix B.3 Multiple-Comparison Correction and Dyadic-Control Sensitivity for the Signature Combinations

- Source: `src/analysis/run_carveout_ge10.py`, `src/analysis/run_carveout_bh_fdr.py`, `src/analysis/run_genre_origin_consumer_interactions.py`; Data: `results/broader_panel/carveout_ge10.csv`, `results/broader_panel/carveout_ge10_bh_fdr.csv`, `results/revision_hit_model/genre_origin_interactions.csv`

## Appendix B.4 Leave-Top-Title Robustness for the Signatures

- Source: `src/analysis/_n6_leave_top_title_main.py`; Data: `results/broader_panel/leave_top_title_main_panel.csv`

## Appendix B.5 Signature Evolution Across Yearly Windows

- **Table B3.** Source: `src/analysis/run_longitudinal_carveouts.py`; Data: `results/broader_panel/longitudinal_carveouts_1yr.csv`

## Appendix B.6 Consumer × Genre Selectivity

- Source: `src/analysis/run_genre_origin_consumer_interactions.py`; Data: `results/revision_hit_model/genre_consumer_interactions.csv`

## Appendix C.1 How Much of the Consumer FE Is Access?

- Source: `src/analysis/run_access_proxy_fe_decomposition.py`, `src/analysis/run_fe_baseline_profile.py`; Data: `results/revision_hit_model/access_proxy_fe_decomposition.csv`, `results/revision_hit_model/access_proxy_fe_decomposition.txt`, `data/external/access_proxies.csv`, `results/hit_prediction/fe_baseline_profile/all_origins_consumer_effects.csv`

## Appendix C.2 Access-Stratified Model Ordering and Signatures

- **Table C1.** Source: `src/analysis/run_access_stratified_robustness.py`; Data: `results/revision_hit_model/access_stratified_auc.csv`, `results/revision_hit_model/access_stratified_signatures.csv`

## Appendix D Cross-Platform Scope Check: Steam

- Source: `src/analysis/run_grouped_steam_scope_check.py`, `src/analysis/run_cross_platform_block_decomposition.py`; Data: `results/cross_platform_block_decomposition/steam_grouped_scope_summary.csv`, `results/cross_platform_block_decomposition/steam_grouped_scope_delta_summary.csv`

## Appendix E.1 Origin-Subregion Diversity Map

- **Figure E1.** Source: `src/visualization/plot_origin_subregion_diversity_map.py`; Data: `results/revision_appendix/origin_subregion_diversity.csv`, `data/external/un_m49_subregion.csv`

## Appendix E.2 Domestic-Share Threshold Sensitivity for §6.2

- **Table E1.** Source: `src/analysis/compute_domestic_impact.py`; Data: `results/domestic_impact.csv`, `results/revision_appendix/domestic_share_threshold_sweep.csv`

## Appendix E.3 Religion Match: Drop and Origin-Region Stratification

- **Table E2.** Source: `src/analysis/run_revision_religion_diagnostics.py`; Data: `results/revision_anchor/religion_drop_summary.csv`, `results/revision_anchor/religion_origin_strat.csv`

## Appendix E.5 Matching and Coverage Diagnostics

- Source: `src/analysis/run_revision_transparency_diagnostics.py`; Data: `results/revision_diagnostics/netflix_matching_summary.csv`, `results/revision_diagnostics/netflix_matching_by_category.csv`, `results/revision_diagnostics/netflix_matching_by_region.csv`, `results/revision_diagnostics/netflix_matching_by_language_type.csv`, `results/revision_diagnostics/netflix_matching_country_extremes.csv`, `results/revision_diagnostics/netflix_unmatched_top_titles.csv`
- **Table E3.** Source: `src/analysis/run_revision_appendix_diagnostics.py`; Data: `results/revision_appendix/co_production_prevalence.csv`, `results/revision_appendix/dyadic_feature_coverage.csv`

## Appendix E.6 Co-Production Country Sensitivity

- **Table E4.** Source: `scripts/coprod_sensitivity/table.py`, `scripts/coprod_sensitivity/build_variant.sh` (not included); Data: `results/revision_appendix/coprod_sensitivity.csv`
- **Table E4, sustained-hit row.** Data: `results/revision_hit_model/sustained_hit_ladder.csv`, `results/coprod_sensitivity/work/results/revision_hit_model/sustained_hit_ladder.csv`

## Other analyses kept for transparency (exploratory checks)

- Source: `src/analysis/analyze_cluster_genres.py`, `src/analysis/run_sci_supplementary_checks.py`, `src/analysis/run_lls_additional_validations.py`, `src/analysis/run_proximity_decomposition.py`, `src/analysis/run_yearly_proximity_decomposition.py`; Data: `data/processed/tmdb_full_metadata.jsonl` (not redistributed; see README), `results/supplementary/sci_incremental_fit.csv`, `results/supplementary/sci_vif.csv`, `results/supplementary/sci_condition_number.csv`, `results/supplementary/sci_orthogonalized_robustness.csv`, `results/supplementary/lls_same_sample_check.csv`, `results/supplementary/lls_missing_dummy_check.csv`, `results/supplementary/lls_cv_check.csv`, `results/proximity/proximity_nested_same_sample_fit.csv`, `results/proximity/proximity_residualized_checks.csv`, `results/yearly_proximity/yearly_coeff_paths.csv`
