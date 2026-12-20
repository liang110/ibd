# EstiScore: task-aligned evaluation of cross-cohort microbiome predictions with repeated sampling

This repository provides the reference implementation of **EstiScore** (`v1.0.0`), a model-agnostic declarative post-fit evaluation framework for repeated-sample cross-cohort microbiome predictions with participant-constant binary outcomes (accepting disease-agnostic input columns `y_true`/`outcome`, `y_prob`, `participant_id`, `run_id` alongside the IBD benchmark defaults), together with the representative multi-cohort IBD testbed source code and complete publication result tables.

## Protocol Overview

Given supplied specimen-level prediction probabilities from any upstream classifier, EstiScore evaluates six formal reporting objects along two exact ordered paths:

- **Run-averaged path**: `A` (equal-specimen) -> `E` (equal-participant specimen reweighting) -> `C` (equal-participant within-person probability average), yielding `C - A = (E - A) + (C - E)`.
- **Run-ensembled path**: `B` (equal-specimen probability ensemble) -> `E_B` (equal-participant ensembled specimen reweighting) -> `D` (equal-participant ensembled average), yielding `D - B = (E_B - B) + (D - E_B)`.

Key software capabilities:
- **Machine-readable JSON contract**: `src/estiscore_schema/estiscore_declaration.schema.json` (Draft 2020-12) covering `label_policy = "constant_within_participant"`, explicit `upstream_run_semantics`, ordered eligibility windows (`all_retained`, `earliest_retained`, `first_two_retained`, `first_three_retained`, `within_days_k`), native paired cross-window decomposition (`--baseline-declaration` / `--window-contrasts-output`), seven native CLI metrics (`roc_auc`, `average_precision`, `ap_minus_prevalence`, `ap_skill_normalized`, `ap_std_05`, `brier`, `brier_skill_score`) with emitted `weighted_prevalence` and `constant_brier_baseline` columns, and shared participant-cluster bootstrap intervals (`percentile_95`, `bca_95`).
- **Seven pre-scoring validation rules (Rules 1-7)**: `--validate-only` checks primary key uniqueness, within-participant label constancy and binary integrality, finite `[0, 1]` probabilities (no clipping), complete run x specimen coverage and integer run identifiers, contiguous specimen ordering, bidirectional target roster completeness, and cross-table participant linkage (validated whenever `--order` is supplied), schema compliance, shared multiplicity matrix alignment (`sum = U`), multi-model panel alignment, optional `--weights-manifest` SHA-256 verification, and minimum valid two-class draws.
- **Exact-rational probability aggregation & permutation-invariant tie-aware ranking**: `estiscore.py` performs each probability averaging step in exact rational arithmetic (`fractions.Fraction`) before rounding once to IEEE-754 `binary64`, with half-credit AUROC, tie-grouped step-integral AP / `AP_std(0.5)`, permutation-invariant multi-model leader sets at tolerance `1e-12`, plug-in top-1 minus top-2 margin 95% CIs, and paired difference-in-differences (`Delta_DID`) rule-by-model contrasts.
- **Native R `SIAMCAT` export bridge**: `export_siamcat_to_estiscore.R` preserves character IDs (including leading zeros), validates ID uniqueness, exact metadata alignment, binary participant-constant labels, `[0, 1]` probabilities, and contiguous visit order before writing EstiScore long-format CSVs.

## Installation

The standalone evaluator depends only on `numpy`, `pandas`, `scipy`, and `jsonschema` (**Python >= 3.10**; no `scikit-learn` or `xgboost` dependency is required for post-fit scoring). Both editable and non-editable installations package the JSON Schema resource automatically:

```bash
pip install -r requirements.txt
# or install CLI entry points (estiscore, generate-cluster-weights):
pip install -e .
# or non-editable installation:
pip install .
```

To run the optional upstream classifier training and cross-cohort benchmark pipeline (`src/ibd_microbiome_framework/` and `scripts/`), install the benchmark extras:

```bash
pip install -e ".[benchmark,dev]"
```

## Five-Step Workflow (Minimal Demo — No Restricted Cohort Data Required)

Run directly from the repository root using the bundled synthetic demo in `examples/minimal_demo/`:

```bash
# Step 1: Generate deterministic shared participant-cluster bootstrap weights
# (add --order, --target, --eligibility within_days_k --calendar-window-days K
#  to align participant clusters under calendar-window exclusion, or --stratified
#  for class-stratified cluster draws)
generate-cluster-weights \
  --predictions examples/minimal_demo/predictions.csv \
  --direction DemoSrc_to_DemoTarget \
  --draws 200 \
  --seed 20261212 \
  --output examples/minimal_demo/weights.csv \
  --manifest examples/minimal_demo/weights_manifest.json

# Steps 2-3: Run Rules 1-7 pre-scoring validation + SHA-256 manifest verification
estiscore \
  --validate-only \
  --declaration examples/minimal_demo/declaration_multi.json \
  --predictions examples/minimal_demo/predictions.csv \
  --weights examples/minimal_demo/weights.csv \
  --weights-manifest examples/minimal_demo/weights_manifest.json \
  --order examples/minimal_demo/order.csv

# Step 4: Execute dual-path six-object scoring, paired contrasts, top-2 margin CIs, and Delta_DID ranking audit
estiscore \
  --declaration examples/minimal_demo/declaration_multi.json \
  --predictions examples/minimal_demo/predictions.csv \
  --weights examples/minimal_demo/weights.csv \
  --weights-manifest examples/minimal_demo/weights_manifest.json \
  --order examples/minimal_demo/order.csv \
  --output examples/minimal_demo/out_scores.csv \
  --contrasts-output examples/minimal_demo/out_contrasts.csv \
  --ranking-output examples/minimal_demo/out_rankings.csv
```

*(Direct script invocation `python generate_cluster_weights.py ...` and `python estiscore.py ...` is equivalent prior to `pip install`.)* Reference outputs (`expected_scores.csv`, `expected_contrasts.csv`, `expected_rankings.csv`, `weights_manifest.json`) are provided in `examples/minimal_demo/` for verification.

## Native R `SIAMCAT` Interoperability

Export predictions from a fitted external `SIAMCAT` object into EstiScore long-format CSVs (rejects duplicate or unmatched `sample_id` values by default; accepts `y_true`, `outcome`, or `outcome_ibd` in `target_metadata.csv`; pass `--allow-subset` only to log an explicit subsetting step; upstream `pred_matrix` probabilities must correspond to positive class `1`):

```bash
Rscript export_siamcat_to_estiscore.R \
  siamcat_external.rds target_metadata.csv \
  PRISM_to_HMP2_matched siamcat_lasso \
  siamcat_predictions.csv siamcat_order.csv
```

## Reproducing the study tables

The [table index](supplementary_tables/README.md) lists all 82 tables. The workbook builder writes the same data and index to `results/EstiScore_BiB/EstiScore_Supplementary_Tables_S1_S21.xlsx`. The index and CSV headings distinguish probabilities, percentages and differences in percentage points. For an independent check of the three model panels and their paired comparisons, use Tables S10d and S10e. The observed row has identifier 0. Each remaining row represents one joint draw. Row numbers index the jointly sorted scores, not the replicate identifiers of the individual weight files.

```sh
python scripts/paired_score_tables.py --output results/paired_scores
python -m pytest -q tests/test_tables_consistency.py tests/test_paired_score_tables.py tests/test_publication_outputs.py
```

With the study files listed in S10a, the following commands compute the probability and sampling diagnostics. The last command uses HMP2 visit counts and the R4 simulation design. Its run-level arrays contain simulated estimates, percentile limits and BCa limits for A, E and E minus A. S15b uses independent Monte Carlo targets for all metrics. S15h uses analytic AUROC targets for the three designs with independent run errors, checked on the same intervals. Neither simulation file contains participant predictions.

```sh
python scripts/score_scale_diagnostics.py --registry inputs/master_prediction_registry.csv.gz
python scripts/r4_reference.py --registry inputs/master_prediction_registry.csv.gz
```

- [Weight storage, zero counts and subtype comparisons](docs/study_weights.md) covers S10b and S17. In the S17a filename, stratification identifies the diagnostic groups being evaluated. The bootstrap mass varies within each group.
- [Seed controls, site subsets, Table 4 intervals and training output comparisons](docs/SENSITIVITY_TABLES.md) covers S9, S10c, S16d and S18b.
- [Means, medians, scale, visit counts and source selection](docs/control_sensitivities.md) covers S12w–z. The generator and the separate sorted-score check read specimen probabilities. S19f compares all six primary classifiers across three sources.
- For S15f, sample whole observed prediction profiles. The 18 rows include the case-only and interaction contrasts. Every comparison uses shared participant multiplicities within a resample.

Full prediction files and linked clinical inputs are separate from these aggregate tables. Consult the study access terms and contact the corresponding authors for the analysis-specific inputs. The code manifest covers the scoring and analysis files, example inputs and result CSVs. Participant data governed by the source studies should stay outside the repository.

## Reproducing Figure 4

Run `python scripts/verify_analysis_manifest.py` to verify the code, example data and publication tables against [the analysis manifest](docs/analysis_manifest.json). Text in that manifest uses LF line endings for portability. In contrast, the SHA-256 values in Table S10a identify the bytes used for scoring. In particular, the bundled `order_hmp2_full.csv` had CRLF line endings on the analysis system. The names `combined_tuning.csv` and `combined_predictions.csv` in S10a refer to the training exports. The input checker accepts a single file ending with each of these names.

### Paired comparison of the three panels

Run from the repository root in the reader environment.

~~~sh
python scripts/reproduce_figure4.py
python examples/cross_window_demo/run_paired_paths.py --verify supplementary_tables
~~~

The first command checks 57 observed estimates and paired endpoints in S12m and S12s for Nielsen-ESP L2, Nielsen-full L2 and Nielsen-full MLP. It reads 21 aggregate AUROCs per row in [figure4_scores.csv.gz](examples/cross_window_demo/figure4_scores.csv.gz). The first data row is the observed cohort. The remaining 2,000 rows are jointly sorted bootstrap results. Columns in the same row share one participant draw, so the program can calculate model differences **before** taking quantiles. The columns are the three model prefixes ESP_L2, full_L2 and full_MLP, each with first, control_mean, case_mean, both_mean, both_specimens, control_specimens and case_specimens. Values are AUROCs on the 0–1 scale, averaged over ten runs. In the output scores are multiplied by 100 and changes are in percentage points.

The second command works from the included specimen predictions for Nielsen-ESP L2. To recompute the three model columns and the paired comparison from specimen predictions, pass the study registry to the first command. The registry and clinical files are separate inputs. Full digests and key definitions appear in S10a. No participant identifiers or individual predictions occur in the aggregate draw file.

~~~sh
python scripts/reproduce_figure4.py --registry inputs/master_prediction_registry.csv.gz
python examples/cross_window_demo/run_paired_paths.py --registry inputs/master_prediction_registry.csv.gz --verify supplementary_tables
python examples/cross_window_demo/verify_sorted_paths.py --archive inputs
python scripts/paired_empirical_coverage.py --registry inputs/master_prediction_registry.csv.gz
python scripts/benchmark_fraction.py
python scripts/study_inputs.py --ssot inputs --results inputs
~~~

[Paired paths](examples/cross_window_demo/PAIRED_PATHS.md) describes S12s–v. [Cohort strata](docs/strata.md) documents S2a, S6, S12f and S19e. [Sensitivity analyses](docs/sensitivity_analysis.md) covers S8a, S13a, S16c, S19c,d and S21b,d. In S15f, the outer population consists of whole observed HMP2 prediction profiles. Each sample of 130 has its own 2,000 inner draws. Coverage concerns that empirical distribution. It does not estimate performance in a new centre. S15g provides class-specific counts for the W4 simulation.

### First and all visits

Use Python 3.10 or later from the repository root. Install the evaluator and its numerical dependencies with `python -m pip install -e .`. The bundled example contains 1,584 retained HMP2 specimens from 103 cases and 27 controls, with ten runs of L2 logistic regression trained on Nielsen-ESP. Its specimen order, participant multiplicities and compressed predictions are checked against `demo_checksums.json` before scoring.

```bash
python examples/cross_window_demo/run_cross_window_demo.py
python examples/cross_window_demo/run_group_decomposition.py --output results/group
```

The first command evaluates the two windows using the EstiScore API. The second evaluates case and control contrasts and checks the estimates, draw counts and limits in `expected_group_decomposition.csv`. The commands require no model training. Both use the same 2,000 draws. The group script checks the decomposition within every draw and uses linear percentile interpolation. Mid-p BCa limits use a participant jackknife. The two 20,000-draw checks in S12n use seed 20261220.

| Comparison | Estimate in AUROC points | 95% percentile interval |
| --- | ---: | ---: |
| Both groups, personal means versus first scores | 9.17 | 4.29 to 14.86 |
| Both groups, window | 7.74 | 3.16 to 13.12 |
| Both groups, averaging | 1.43 | 0.16 to 2.76 |
| Controls alone, personal means versus first scores | 5.68 | 1.79 to 9.91 |
| Controls alone, window | 5.12 | 1.41 to 9.25 |
| Controls alone, averaging | 0.56 | −0.39 to 1.57 |
| Cases alone | 3.24 | −0.0009 to 6.43 |
| Controls minus cases | 2.45 | −2.36 to 7.35 |
| Interaction | 0.25 | −1.75 to 2.27 |

The one-group comparisons use the recorded diagnoses to analyse a retrospective difference. Predictions for one class use the first retained specimen. In the other class, compare the first score, individual specimens weighted equally within each participant, and the mean probability. Across runs, average the resulting metrics. Table S12m reports 100 times AUROC for the score rows and percentage points for contrasts. Table S12o sorts contributions within a model and source, so rank does not identify the same person across models. Its positive and negative masses are based on the run-averaged change in each pair's concordance.

### Full panel, site analysis and interval coverage

The figures and workbook below can be built directly from the included summary tables. Plotting and spreadsheet export require `matplotlib` and `openpyxl`.

```bash
python scripts/plot_group_decomposition.py --output Figure4.png
python scripts/draw_panel.py --tables supplementary_tables --output FigureS6.png
python scripts/plot_rankings.py --tables supplementary_tables --out results/figures
python scripts/plot_aggregation.py --output FigureS7.pdf
python scripts/build_supplementary_workbook.py
```

For the full six-classifier panel, provide the study's 638,000-row long-format registry (13 directions, eight configurations, ten runs). The raw registry and clinical metadata are separate inputs. Columns are `direction`, `split`, `model`, `sample_id`, `outcome_ibd`, `probability` and `bootstrap_cluster`, with `origin` for stratified evaluations. The HMP2 target is labelled `HMP2_full`. The HMP2 metadata file is `hmp2_metadata_2018-08-20.csv`. For the SVM diagnostic, PLATT is the study's external prediction CSV containing the `grouped_platt_svm` branch with the same prediction keys. Substitute the input paths in these commands.

```bash
python examples/cross_window_demo/run_group_decomposition.py --registry REGISTRY.csv.gz --output results/panel
python scripts/hmp2_site_analysis.py --registry REGISTRY.csv.gz --metadata HMP2.csv --demo examples/cross_window_demo --output results/sites
python scripts/audit_hmp2_cohorts.py --metadata HMP2.csv --predictions REGISTRY.csv.gz --out-dir results/cohorts
python scripts/check_calibration.py --registry REGISTRY.csv.gz --platt PLATT.csv --output results/diagnostics
python scripts/simulate_group_coverage.py --output results/group_coverage.csv
```

The panel script writes Tables S12j,k,m–o. The three site files contain S12p (site and subtype), S12q (paired scores and calprotectin) and S12r (paired L2 minus MLP contrasts). The cohort script reconstructs the exact specimen matches in S2a and computes S18a. The calibration script checks all 208 combinations in S19a. The sensitivity script generates S21d from the SVM exports. The simulation reproduces the 32 cells of S15e with the empirical class-specific visit-count distributions from the bundled data. The reported analysis used Python 3.12, NumPy 2.3.5 and pandas 3.0.1. Output aggregation uses the clinical fields described in Supplementary Note S7.

The original cohort data remain subject to their providers' access terms. Do not put patient-level metadata or full registries in the publication table directory.

## Repository Contents

- `src/estiscore_schema/estiscore_declaration.schema.json`: Canonical EstiScore JSON Schema (Draft 2020-12, packaged for wheel installation).
- `estiscore.py`: Pre-scoring validator, exact-rational probability-aggregation dual-path scorer (`A, B, C, D, E, E_B`), and permutation-invariant tie-aware multi-model ranking evaluator.
- `generate_cluster_weights.py`: Deterministic shared participant-cluster weight generator supporting unstratified or class-stratified multinomial draws, calendar-window participant alignment, one-class draw rejection, and SHA-256 manifests.
- `export_siamcat_to_estiscore.R`: Validated R export script for `SIAMCAT` external prediction matrices.
- `example_declaration.json` / `example_multimodel_declaration.json`: Single-model and multi-model EstiScore declaration templates.
- `examples/minimal_demo/`: Self-contained synthetic multi-visit demo with expected reference outputs.
- `examples/cross_window_demo/` contains the Nielsen-ESP L2 example for joint and group-specific analyses of HMP2.
- `supplementary_tables/` contains four main tables and 82 supplementary tables in groups S1–S21. The workbook has 83 sheets including the index.
- `tests/test_estiscore_protocol.py`: Automated verification suite covering exact-rational dyadic and non-dyadic R=3 parity, `AP_std(0.5)` prevalence invariance, `brier_skill_score`, single-visit collapse (`A = E = C`, `B = E_B = D`), `R = 1` collapse, `within_days_k` window-aligned & stratified weights, `bca_95` minority-class guard and stratified-weight warning, permutation-invariant multi-model ranking + top-2 margin CIs + `Delta_DID`, all pre-scoring Rules 1-7, leading-zero ID preservation, mandatory SHA-256 manifest checks, and CLI end-to-end execution.
- `src/ibd_microbiome_framework/` & `scripts/`: Upstream CLR compositional preprocessing (`CLR -> StandardScaler -> mutual_info_classif`), participant-grouped cross-cohort benchmark training, and reproducibility utilities. Cohort matrices and metadata must be obtained under the original providers' access terms (HMP2/IBDMDB, Franzosa/PRISM, NielsenHB_2014).

## Automated Verification

Run the EstiScore protocol test suite (requires only the minimal reader environment):

```bash
pytest -v tests/test_estiscore_protocol.py
```

Run the full repository test suite (including upstream benchmark modules):

```bash
pytest -q
```

## License

MIT.
