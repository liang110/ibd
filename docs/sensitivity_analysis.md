# Ranking, precision–recall and training sensitivities

Run the commands below from the repository root with EstiScore and its dependencies installed. The scoring inputs are specimen probabilities, binary diagnoses and sparse positive participant counts per draw. Each exported run must cover the entire target sample roster. The code checks labels, participant identities and ten runs. The 2,000 participant draws in each setting must represent both classes. All intervals use the 2.5th and 97.5th percentiles of the paired draw values.

## Rescoring prediction exports

The example uses a local folder named `inputs`. Supply authorized prediction exports as needed. The recorded file names, SHA-256 digests and row counts are in `sensitivity_inputs.json`. Inputs with different compression can have different byte digests. The figure commands below require only the aggregate tables.

```sh
python scripts/rescore_sensitivities.py --rankings \
  --registry inputs/master_prediction_registry.csv.gz \
  --weights inputs/master_shared_weights_2000.csv.gz \
  --siamcat inputs/siamcat_reference_predictions.csv \
  --platt inputs/c3_predictions.csv \
  --closure inputs/c2_predictions.csv \
  --extended inputs/b2_4b_other127_ext_predictions.csv.gz \
  --balanced inputs/b2_4a_balanced_xgb_predictions.csv.gz \
  --out results/sensitivities
```

Each option requests a specific analysis. For S13a and S16c use `--rankings`, `--registry` and `--weights`. S8a requires only `--siamcat`. S21d takes `--platt` and `--registry`. S19c, S19d and S21b each take a prediction file (`--closure`, `--extended` or `--balanced`) plus the registry and weights. These commands evaluate fitted models. They do not train classifiers. The program writes aggregate CSVs and a digest manifest in the selected output folder.

Prediction keys are `direction`, `model`, `split` (1 through 10) and `sample_id`. Each row includes `bootstrap_cluster`, `outcome_ibd` (1 for IBD, 0 for controls) and `probability`. The registry also supplies `origin` to select Spanish targets within Nielsen. Sensitivity-specific identifiers are `branch` for the grouped Platt export, `mode` for the matched closure export, and `experiment` for the other two training exports. Weights are keyed by `direction`, `replicate` and `bootstrap_cluster`, with an integer `weight`. A missing participant in one sparse draw has multiplicity zero.

## Reading the tables

- **S13a.** In `Y_vs_X`, Y is the target rule and X the reference rule. The target columns identify the two leading classifiers under Y. Their observed AUROC difference is `target_top2_margin`. When the observed leaders differ, `target_vs_reference_leader_margin` compares the two leaders under Y. This field stays empty for a common leader. `did_top2_point` measures the change from X to Y in the margin for the two models selected under X. The model pair and its order appear in `did_top2_pair`. The full-target model pairs are held throughout the draws. The intervals are descriptive after model selection.
- **S13a rates.** `rate` is the fraction of draws with different leader sets for X and Y, or for the single-rule rows, the fraction differing from the observed leader set. A leader lies within 10⁻¹² of the highest AUROC in that draw. `boot_tie_rate` counts draws with multiple leaders under either relevant rule. Positive fractions refer to paired gaps above 10⁻¹². Each setting has six objects, nine comparisons in the primary panel and five in each sensitivity panel, giving 592 rows across 16 settings.
- **S16c.** Standardized step AP uses the stated reference case fraction in each draw, applied to the same L2 probabilities for A and C. Scores and contrasts use the 0–1 scale. Multiply differences by 100 for percentage points. The four rows at 0.5 match the corresponding estimates and intervals in S16b.
- **S8a.** The continuous precision–recall integral uses straight segments in cumulative true-positive and false-positive counts between distinct thresholds. Step AP uses precision at the end of each segment. A averages the ten areas, whereas B scores the mean specimen probabilities. The final column is continuous area minus step AP in percentage points.
- **S19c, S19d and S21b.** Each difference subtracts the benchmark from the named alternative on the same target observations. For taxonomic sensitivity, take the absolute AUROC differences within each zero treatment, direction set and evaluation rule before summarising the 24 direction–model pairs in each of six groups. The XGBoost comparison contains eight directions of which five involve Nielsen-full.
- **S21d.** Each row compares the two SVM prediction exports on identical specimens in one run. The rank correlation refers to benchmark and grouped calibration probabilities. The files allow direct verification of the target class labels and prediction ranks. Estimating individual calibration slopes would require fold-level model records.

## Figures and tests

Install Matplotlib for the plots. The plotting command reads the aggregate S13a and S13b tables and writes PNG and PDF files. Triangles in Figure 5a mark observed leader changes for each corresponding bar. Figure S3 omits MLP in the five-model panel.

```sh
python scripts/plot_rankings.py --tables supplementary_tables --out results/figures
python -m pytest -q tests/test_rescore_sensitivities.py
```
