# EstiScore: A Declarative Framework for Estimand-Aware Evaluation of Cross-Cohort Microbiome Prediction with Repeated Sampling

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

## Repository Contents

- `src/estiscore_schema/estiscore_declaration.schema.json`: Canonical EstiScore JSON Schema (Draft 2020-12, packaged for wheel installation).
- `estiscore.py`: Pre-scoring validator, exact-rational probability-aggregation dual-path scorer (`A, B, C, D, E, E_B`), and permutation-invariant tie-aware multi-model ranking evaluator.
- `generate_cluster_weights.py`: Deterministic shared participant-cluster weight generator supporting unstratified or class-stratified multinomial draws, calendar-window participant alignment, one-class draw rejection, and SHA-256 manifests.
- `export_siamcat_to_estiscore.R`: Validated R export script for `SIAMCAT` external prediction matrices.
- `example_declaration.json` / `example_multimodel_declaration.json`: Single-model and multi-model EstiScore declaration templates.
- `examples/minimal_demo/`: Self-contained synthetic multi-visit demo with expected reference outputs.
- `examples/cross_window_demo/`: Self-contained runnable reproduction of the headline `Nielsen-ESP -> HMP2-full` L2 cross-window decomposition (total +9.17 pp [+4.29, +14.86]; follow-up shift +7.74 pp [+3.16, +13.12]; averaging +1.43 pp [+0.16, +2.76], via native `estiscore --declaration examples/cross_window_demo/declaration_all.json --baseline-declaration examples/cross_window_demo/declaration_earliest.json ...` or `python examples/cross_window_demo/run_cross_window_demo.py`, verifying `0.00e+00` decomposition residual and exact match against `expected_cross_window_decomposition.csv` with SHA-256 input checksums).
- `supplementary_tables/`: Complete set of 4 Main Tables and 52 Supplementary Tables (CSV, 21 numbered groups S1–S21; compiled across 53 sheets including `Index` in the submission workbook `Supplementary_Tables_S1_S21.xlsx`) supporting all manuscript analyses. The full 638,000-row external prediction registry across 13 trained directions and shared target-participant weight tables across 16 evaluation scopes are reproducibly generated from the public cohorts via `scripts/`.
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
