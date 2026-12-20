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

## Reproducing Figure 4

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

The two figures and workbook below can be built directly from the included summary tables. Plotting and spreadsheet export require `matplotlib` and `openpyxl`.

```bash
python scripts/plot_group_decomposition.py --output Figure4.png
python scripts/draw_panel.py --tables supplementary_tables --output FigureS6.png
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

The panel script writes Tables S12j,k,m–o. The three site files contain S12p (site and subtype), S12q (paired scores and calprotectin) and S12r (paired L2 minus MLP contrasts). The cohort script reconstructs the exact specimen matches in S2a and computes S18a. The calibration script checks all 208 combinations in S19a and produces S21d. The simulation reproduces the 32 cells of S15e with the empirical class-specific visit-count distributions from the bundled data. The reported analysis used Python 3.12, NumPy 2.3.5 and pandas 3.0.1. Output aggregation uses the clinical fields described in Supplementary Note S7.

The original cohort data remain subject to their providers' access terms. Do not put patient-level metadata or full registries in the publication table directory.

## Repository Contents

- `src/estiscore_schema/estiscore_declaration.schema.json`: Canonical EstiScore JSON Schema (Draft 2020-12, packaged for wheel installation).
- `estiscore.py`: Pre-scoring validator, exact-rational probability-aggregation dual-path scorer (`A, B, C, D, E, E_B`), and permutation-invariant tie-aware multi-model ranking evaluator.
- `generate_cluster_weights.py`: Deterministic shared participant-cluster weight generator supporting unstratified or class-stratified multinomial draws, calendar-window participant alignment, one-class draw rejection, and SHA-256 manifests.
- `export_siamcat_to_estiscore.R`: Validated R export script for `SIAMCAT` external prediction matrices.
- `example_declaration.json` / `example_multimodel_declaration.json`: Single-model and multi-model EstiScore declaration templates.
- `examples/minimal_demo/`: Self-contained synthetic multi-visit demo with expected reference outputs.
- `examples/cross_window_demo/` contains the Nielsen-ESP L2 example for joint and group-specific analyses of HMP2.
- `supplementary_tables/` contains four main tables and 60 supplementary tables in groups S1–S21. The workbook has 61 sheets including the index.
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
