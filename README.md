# EstiScore: A Declarative Framework for Estimand-Aware Evaluation of Cross-Cohort Microbiome Prediction with Repeated Sampling (Schema 1.1)

This repository provides the reference implementation of **EstiScore** (**Schema 1.1 declarative post-fit evaluation framework**) for repeated-sample cross-cohort microbiome predictions with participant-constant binary outcomes (accepting disease-agnostic input columns `y_true`/`outcome`, `y_prob`, `participant_id`, `run_id` alongside the IBD benchmark defaults), together with the representative multi-cohort IBD testbed source code and complete publication result tables.

## Protocol Overview

Given supplied specimen-level prediction probabilities from any upstream classifier, Schema 1.1 evaluates six formal reporting objects along two zero-residual telescoping paths:

- **Run-averaged path**: `A` (equal-specimen) → `E` (equal-participant specimen reweighting) → `C` (equal-participant within-person probability average), yielding `C - A = (E - A) + (C - E)`.
- **Run-ensembled path**: `B` (equal-specimen probability ensemble) → `E_B` (equal-participant ensembled specimen reweighting) → `D` (equal-participant ensembled average), yielding `D - B = (E_B - B) + (D - E_B)`.

Key software capabilities:
- **Machine-readable JSON contract**: `scoring_declaration_v1_1.schema.json` (Draft 2020-12) covering `label_policy = "constant_within_participant"`, explicit `upstream_run_semantics`, ordered eligibility windows (`all_retained`, `earliest_retained`, `first_two_retained`, `first_three_retained`, `within_days_k`), seven native CLI metrics (`roc_auc`, `average_precision`, `ap_minus_prevalence`, `ap_skill_normalized`, `ap_std_05`, `brier`, `brier_skill_score`) with emitted `weighted_prevalence` and `constant_brier_baseline` columns (companion calibration slope and intercept diagnostics in `Table S19a` are computed externally), and shared participant-cluster bootstrap intervals (`percentile_95`, `bca_95`).
- **Seven fail-closed pre-scoring rules (Rules 1–7)**: `--validate-only` checks primary key uniqueness, within-participant label constancy and binary integrality, finite `[0, 1]` probabilities (no clipping), complete run × specimen coverage and integer run identifiers, contiguous specimen ordering and cross-table participant linkage (validated whenever `--order` is supplied), schema compliance, and shared multiplicity matrix alignment (`sum = U`), multi-model panel alignment, optional `--weights-manifest` SHA-256 verification, and minimum valid two-class draws.
- **Exact-rational probability aggregation & permutation-invariant tie-aware ranking**: `score_declaration_v1_1.py` performs each probability averaging step in exact rational arithmetic (`fractions.Fraction`) before rounding once to IEEE-754 `binary64`, with half-credit AUROC, tie-grouped step-integral AP / `AP_std(0.5)`, permutation-invariant multi-model leader sets at tolerance `1e-12`, plug-in top-1 minus top-2 margin 95% CIs, and paired difference-in-differences (`Delta_DID`) rule-by-model contrasts.
- **Native R `SIAMCAT 2.14.0` fail-closed export**: `export_siamcat_to_schema_v1_1.R` preserves character IDs (including leading zeros), validates ID uniqueness, exact metadata alignment, binary participant-constant labels, `[0, 1]` probabilities, and contiguous visit order before writing safely quoted Schema 1.1 CSVs.

## Installation

The post-fit reader depends only on `numpy`, `pandas`, `scipy`, and `jsonschema` (**Python >= 3.10**; no `scikit-learn` or `xgboost` dependency is required for post-fit scoring). Both editable and non-editable installations package the JSON Schema 1.1 resource automatically:

```bash
pip install -r requirements.txt
# or install CLI entrypoints and package:
pip install -e .
# or non-editable installation:
pip install .
```

To run the full upstream classifier training and cross-cohort benchmark pipeline (`src/ibd_microbiome_framework/` and `scripts/`), install the optional benchmark extras:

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
python generate_cluster_weights.py \
  --predictions examples/minimal_demo/predictions.csv \
  --direction DemoSrc_to_DemoTarget \
  --draws 200 \
  --seed 20261212 \
  --output examples/minimal_demo/weights.csv \
  --manifest examples/minimal_demo/weights_manifest.json

# Steps 2–3: Run Rules 1–7 fail-closed pre-scoring validation + SHA-256 manifest verification
python score_declaration_v1_1.py \
  --validate-only \
  --declaration examples/minimal_demo/declaration_multi.json \
  --predictions examples/minimal_demo/predictions.csv \
  --weights examples/minimal_demo/weights.csv \
  --weights-manifest examples/minimal_demo/weights_manifest.json \
  --order examples/minimal_demo/order.csv

# Step 4: Execute dual-path six-object scoring, paired contrasts, top-2 margin CIs, and Delta_DID ranking audit
python score_declaration_v1_1.py \
  --declaration examples/minimal_demo/declaration_multi.json \
  --predictions examples/minimal_demo/predictions.csv \
  --weights examples/minimal_demo/weights.csv \
  --weights-manifest examples/minimal_demo/weights_manifest.json \
  --order examples/minimal_demo/order.csv \
  --output examples/minimal_demo/out_scores.csv \
  --contrasts-output examples/minimal_demo/out_contrasts.csv \
  --ranking-output examples/minimal_demo/out_rankings.csv
```

Reference outputs (`expected_scores.csv`, `expected_contrasts.csv`, `expected_rankings.csv`, `weights_manifest.json`) are provided in `examples/minimal_demo/` for verification.

## Native R `SIAMCAT 2.14.0` Interoperability

Export predictions from a fitted external `SIAMCAT` object into Schema 1.1 long-format CSVs (fail-closed on duplicate or unmatched `sample_id` values by default; accepts `y_true`, `outcome`, or `outcome_ibd` in `target_metadata.csv`; pass `--allow-subset` only to log an explicit subsetting step; upstream `pred_matrix` probabilities must correspond to the declared positive class `1`):

```bash
Rscript export_siamcat_to_schema_v1_1.R \
  siamcat_external.rds target_metadata.csv \
  PRISM_to_HMP2_matched siamcat_lasso \
  siamcat_predictions.csv siamcat_order.csv
```

## Repository Contents

- `scoring_declaration_v1_1.schema.json` & `src/scoring_protocol_schema/`: Canonical JSON Schema (Draft 2020-12) for Schema 1.1 declarations (packaged for wheel installation).
- `score_declaration_v1_1.py`: Fail-closed validator, exact-rational probability-aggregation dual-path scorer (`A, B, C, D, E, E_B`), and permutation-invariant tie-aware multi-model ranking evaluator.
- `generate_cluster_weights.py`: Deterministic shared participant-cluster weight generator supporting unstratified or class-stratified multinomial draws, calendar-window participant alignment, one-class draw rejection, and SHA-256 manifests.
- `export_siamcat_to_schema_v1_1.R`: Fail-closed R export script for `SIAMCAT 2.14.0` external prediction matrices.
- `example_declaration_v1_1.json` / `example_multimodel_declaration_v1_1.json`: Single-model and multi-model Schema 1.1 declaration templates.
- `examples/minimal_demo/`: Self-contained synthetic multi-visit demo with expected reference outputs.
- `supplementary_tables/`: Complete set of 4 Main Tables and 44 Supplementary Tables (CSV) supporting all manuscript claims (including 84-cell 7-metric exact-rational verification `S15a`, bilinear `E - A` decomposition and `E5002` leave-one-out sensitivity `S12g`, Visit-1 versus averaging decomposition `S12h`, and `within_days_k` calendar windows `S12i`).
- `tests/test_protocol_v1_1.py`: Automated verification suite covering exact-rational dyadic and non-dyadic $R=3$ parity, `AP_std(0.5)` prevalence invariance, `brier_skill_score`, single-visit cohort identity (`A = E = C`, `B = E_B = D`), `R = 1` collapse, `within_days_k` window-aligned & stratified weights, `bca_95` minority-class guard and stratified-weight warning, permutation-invariant multi-model ranking + top-2 margin CIs + `Delta_DID`, all fail-closed Rules 1–7 (including multi-model specimen/participant/label equality), leading-zero ID preservation, mandatory SHA-256 manifest checks, and CLI end-to-end execution.
- `src/ibd_microbiome_framework/` & `scripts/`: Upstream CLR compositional preprocessing (`CLR -> StandardScaler -> mutual_info_classif`), participant-grouped cross-cohort benchmark training, and reproducibility utilities. Cohort matrices and restricted metadata must be obtained under the original providers' access terms (HMP2/IBDMDB, Franzosa/PRISM, NielsenHB_2014).

## Automated Verification

Run the Schema 1.1 protocol test suite (requires only the minimal reader environment):

```bash
pytest -v tests/test_protocol_v1_1.py
```

Run the full repository test suite (including upstream benchmark modules):

```bash
pytest -q
```

## License

MIT.
