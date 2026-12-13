# Declarative Post-Fit Scoring Protocol for Repeated-Sample Microbiome Predictions (Schema 1.1)

This repository provides the reference implementation of the **Schema 1.1 declarative post-fit scoring protocol** for repeated-sample binary prediction benchmarks with participant-constant diagnostic labels, together with the upstream IBD microbiome transfer-benchmark source code and complete publication result tables.

## Protocol Overview

Given supplied specimen-level prediction probabilities from any upstream classifier, Schema 1.1 evaluates six formal reporting objects along two zero-residual telescoping paths:

- **Run-averaged path**: `A` (equal-specimen) → `E` (equal-participant specimen reweighting) → `C` (equal-participant within-person probability average), yielding `C - A = (E - A) + (C - E)`.
- **Run-ensembled path**: `B` (equal-specimen probability ensemble) → `E_B` (equal-participant ensembled specimen reweighting) → `D` (equal-participant ensembled average), yielding `D - B = (E_B - B) + (D - E_B)`.

Key software capabilities:
- **Machine-readable JSON contract**: `scoring_declaration_v1_1.schema.json` (Draft 2020-12) covering `label_policy = "constant_within_participant"`, explicit `upstream_run_semantics`, ordered eligibility windows (`all_retained`, `earliest_retained`, `first_two_retained`, `first_three_retained`, `within_days_k`), six metrics (`roc_auc`, `average_precision`, `ap_minus_prevalence`, `ap_skill_normalized`, `ap_std_05`, `brier`), and shared participant-cluster bootstrap intervals (`percentile_95`, `bca_95`).
- **Seven fail-closed pre-scoring rules (Rules 1–7b)**: `--validate-only` checks primary key uniqueness, within-participant label constancy, finite `[0, 1]` probabilities (no silent clipping), complete run × specimen coverage, contiguous specimen ordering and cross-table participant linkage, schema compliance, shared multiplicity matrix alignment (`sum = U`), and minimum valid two-class draws.
- **Exact-rational probability averaging & tie-grouped scoring**: `score_declaration_v1_1.py` performs each probability averaging step in exact rational arithmetic (`fractions.Fraction`) before rounding once to IEEE-754 `binary64`, with half-credit AUROC and tie-grouped step-integral AP / `AP_std(0.5)`.
- **Native R `SIAMCAT 2.14.0` fail-closed export**: `export_siamcat_to_schema_v1_1.R` validates ID uniqueness, exact metadata alignment, binary participant-constant labels, `[0, 1]` probabilities, and contiguous visit order before writing Schema 1.1 CSVs.

## Installation

The post-fit reader depends only on `numpy`, `pandas`, `scipy`, and `jsonschema` (**Python >= 3.10**; no `scikit-learn` or `xgboost` dependency is required for post-fit scoring):

```bash
pip install -r requirements.txt
# or install CLI entrypoints and package in editable mode:
pip install -e .
```

To run the full upstream classifier training and cross-cohort benchmark pipeline (`src/ibd_microbiome_framework/` and `scripts/`), install the optional benchmark extras:

```bash
pip install -e ".[benchmark,dev]"
```

## Five-Step Workflow (Minimal Demo — No Restricted Cohort Data Required)

Run directly from the repository root using the bundled synthetic demo in `examples/minimal_demo/`:

```bash
# Step 1: Generate deterministic shared participant-cluster bootstrap weights
python generate_cluster_weights.py \
  --predictions examples/minimal_demo/predictions.csv \
  --direction DemoSrc_to_DemoTarget \
  --draws 200 \
  --seed 20261212 \
  --output examples/minimal_demo/weights.csv

# Steps 2–3: Run Rules 1–7b fail-closed pre-scoring validation
python score_declaration_v1_1.py \
  --validate-only \
  --declaration examples/minimal_demo/declaration_multi.json \
  --predictions examples/minimal_demo/predictions.csv \
  --weights examples/minimal_demo/weights.csv \
  --order examples/minimal_demo/order.csv

# Step 4: Execute dual-path six-object scoring, paired contrasts, and leader-turnover audit
python score_declaration_v1_1.py \
  --declaration examples/minimal_demo/declaration_multi.json \
  --predictions examples/minimal_demo/predictions.csv \
  --weights examples/minimal_demo/weights.csv \
  --order examples/minimal_demo/order.csv \
  --output examples/minimal_demo/out_scores.csv \
  --contrasts-output examples/minimal_demo/out_contrasts.csv \
  --ranking-output examples/minimal_demo/out_rankings.csv
```

Reference outputs (`expected_scores.csv`, `expected_contrasts.csv`, `expected_rankings.csv`, `weights_manifest.json`) are provided in `examples/minimal_demo/` for verification.

## Native R `SIAMCAT 2.14.0` Interoperability

Export predictions from a fitted external `SIAMCAT` object into Schema 1.1 long-format CSVs (fail-closed on duplicate or unmatched `sample_id` values by default; pass `--allow-subset` only to log an explicit subsetting step):

```bash
Rscript export_siamcat_to_schema_v1_1.R \
  siamcat_external.rds target_metadata.csv \
  PRISM_to_HMP2_matched siamcat_lasso \
  siamcat_predictions.csv siamcat_order.csv
```

## Repository Contents

- `scoring_declaration_v1_1.schema.json`: Canonical JSON Schema (Draft 2020-12) for Schema 1.1 declarations.
- `score_declaration_v1_1.py`: Fail-closed validator, exact-rational dual-path scorer (`A, B, C, D, E, E_B`), and multi-model leader-turnover evaluator.
- `generate_cluster_weights.py`: Deterministic `Multinomial(U, 1/U)` shared participant-cluster weight generator with one-class draw rejection and SHA-256 manifest output.
- `export_siamcat_to_schema_v1_1.R`: Fail-closed R export script for `SIAMCAT 2.14.0` external prediction matrices.
- `example_declaration_v1_1.json` / `example_multimodel_declaration_v1_1.json`: Single-model and multi-model Schema 1.1 declaration templates.
- `examples/minimal_demo/`: Self-contained synthetic multi-visit demo with expected reference outputs.
- `supplementary_tables/`: Complete set of 4 Main Tables and 41 Supplementary Tables (CSV) supporting all manuscript claims.
- `tests/test_protocol_v1_1.py`: Automated verification suite covering exact-rational dyadic parity, `AP_std(0.5)` prevalence invariance, single-visit cohort identity (`A = E = C`, `B = E_B = D`), `R = 1` collapse, `within_days_k` & `bca_95`, multi-model turnover, all fail-closed Rules 1–7b, cross-table participant linkage, resample size (`sum = U`), and CLI end-to-end execution.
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
