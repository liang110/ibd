# Participant multiplicities and subtype comparisons

Table S10a identifies the input files by record count, key and SHA-256 digest. Table S10b maps each of the 16 weight scopes to its prediction direction, target selection and draw set. Run these commands from the repository root.

## Reproduce the checks

Place the separately obtained `master_prediction_registry.csv.gz` and `master_shared_weights_2000.csv.gz` in a local input directory. The first command checks the archive, expands the participant counts in memory and compares the summary with S10b. The second also needs the specimen crosswalk and scores all of S17a,b.

```sh
python scripts/audit_study_weights.py --ssot inputs --verify supplementary_tables
python scripts/audit_study_weights.py --ssot inputs --crosswalk inputs/all_cohorts_subtype_crosswalk.csv --verify supplementary_tables
```

The default output directory is `results/weight_audit`. The script writes aggregate CSVs there. Use `--output` to select a different directory. Reference score tables enter only the final comparison. The commands require the study archives identified in S10a. The bundled example alone supports one scope and one fitted classifier.

For participant-level export, add `--dense-dir` with an approved private directory outside the repository. This creates a separate `<scope>.csv.gz` for each scope with columns `direction,replicate,bootstrap_cluster,weight`. Treat these files and the crosswalk as individual-level data.

## From the archive to Rule 7

The prediction key is `direction,model,split,sample_id`. The weight key is `direction,replicate,bootstrap_cluster`, where weight `direction` is the S10b `scope`. Join by identifiers as strings. Derive each participant roster from the matching prediction records.

1. Check the S10a digests and counts. Confirm the registry contains all ten runs for each model and specimen, consistent participant links and binary outcomes.
2. In each scope, require the exact participant roster, replicate IDs 0 through 1999, unique keys and strictly positive integer multiplicities. Each replicate must already sum to the scope size U.
3. The study archive stores only positive counts. After these checks, supply zero for every absent replicate–participant combination. Other weight inputs to the CLI must contain all cells, including zeros.
4. Apply the CLI Rule 7 validator to the full matrix. Check totals, participant alignment and positive mass in both classes. S10b counts rejections among the supplied draws.

Across the 16 rosters, 2,962 participant entries give 5,924,000 cells. The archive contains 3,751,965 positive counts. The remaining 2,172,035 are zero. Participants can occur in several rosters. The eight values of `draw_set` identify distinct matrices after ordering participant identifiers and checking outcomes. Equal numbers indicate identical draws. Some directions with the same target have different draws.

For `NielsenESP_to_HMP2_full`, 164,840 positive counts and 95,160 zeros reproduce all 260,000 cells of `examples/cross_window_demo/weights_hmp2_full_2000.csv.gz`. All three HMP2-full target directions share this matrix. With an export to a directory named `private_weights`, the following command checks the example using the expanded counts.

```sh
python estiscore.py --declaration examples/cross_window_demo/declaration_all.json --predictions examples/cross_window_demo/predictions_nielsen_esp_to_hmp2_full_l2.csv.gz --order examples/cross_window_demo/order_hmp2_full.csv --weights private_weights/NielsenESP_to_HMP2_full.csv.gz --validate-only
```

## The Spain-only target and nested comparisons

Each scope draws U participants with replacement, uniformly from its roster. The 13 keys without a country suffix use the full target of the prediction direction. For a weight key ending in `__ESP`, remove that suffix to locate the prediction direction, then select `origin == "ESP"`. The resulting 141 participants and 219 specimens define a separate target within Nielsen. All three Spain-only targets use the same draws generated on this 141-person roster. Each draw sums to 141. A direction beginning with `NielsenESP_to_` names the training cohort.

For CLI scoring of a Spain-only scope, assign the full scope key to `direction` in the selected predictions and declaration. Use `NielsenHB_2014__ESP` as the declaration target and, when supplied, as the target in the selected order records. The expanded weight file already carries the scope key.

Nested analyses such as S17 retain the corresponding columns of a validated parent matrix. The subset total varies across draws. Recompute the weights for each object using the retained counts and visit numbers. The script performs this step after Rule 7 validation of the parent.

## S17a and S17b

The crosswalk has one row per specimen and fields `cohort,sample_id,participant_id,outcome_ibd,subtype`. Check its 2,200 specimen identifiers against the registry, validate the participant and binary outcome, and require a single subtype per participant. The analysis strata are CD plus all controls and UC plus all controls in each scope. The classifier probabilities still target IBD. Each stratum inherits participant counts from its scope. Case and control totals can both vary. Reject a restricted draw if either class has zero mass. All 32 comparisons retained all 2,000 draws. The file `subtype_draw_counts.csv` gives ranges for the two class totals and their sum.

For example, PRISM to Nielsen-ESP has 13 CD cases and 59 controls in the observed CD comparison. Their bootstrap counts ranged from 3 to 27 and 39 to 81, respectively. The combined count ranged from 52 to 93. Logistic regression under D gave AUROC 0.971317 with percentile limits 0.932821 and 0.996364.

S17a reports six objects and four paired contrasts for each model and comparison. Use unit multiplicities for the point estimate and linear 2.5th and 97.5th percentiles of valid bootstrap values for the limits. Form differences within the same draw before taking percentiles. A separate calculation checks all 192 D AUROCs in the observed sample and every draw by weighting case–control pairs, with half credit for equal probabilities.

S17b compares C or D on the left with A on the right. A leading set includes every classifier within 10⁻¹² of the largest AUROC. The `leader_left` and `leader_right` fields list the observed leaders. The `plugin_flipped` field records a change between those observed sets. The `turnover_rate` field gives the fraction of paired draws with different sets across rules. Each `within_*_instability` field compares a rule's bootstrap set with its own observed set.

For sensitivity to tie handling, `first_maximum.csv` selects the first exact maximum in the order logistic L2, elastic net, linear SVM, random forest, XGBoost, MLP without early stopping. The observed leaders agree under both conventions. The turnover rates differ in 42 of 64 comparisons, by up to 6.00 percentage points. The largest difference occurs for D versus A in PRISM to Nielsen-ESP for CD, where leading sets give 31.95% and the first maximum gives 25.95%.
