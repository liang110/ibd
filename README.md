# EstiScore 1.1.0

Evaluate repeated predictions of a binary outcome that is constant within each participant.
Choose eligible visits, then compare specimen weighting (A), equal participant weights
across specimens (E) and personal means (C). The corresponding ensemble rules are B, E_B and D.
Each paired comparison uses shared participant draws.

## Install and run the example

From the repository root, use Python 3.10 or later. Install the study extra to read the workbook.

```sh
python -m pip install ".[study]"
generate-cluster-weights --predictions examples/predictions.csv --direction DemoSrc_to_DemoTarget --draws 200 --seed 20261212 --output results/weights.csv --manifest results/weights.json
estiscore --declaration examples/declaration.json --predictions examples/predictions.csv --order examples/order.csv --weights results/weights.csv --weights-manifest results/weights.json --output results/scores.csv --contrasts-output results/contrasts.csv --ranking-output results/rankings.csv
```

The synthetic example has six people, two models and two runs. Expect 72 score rows,
108 contrasts and 45 ranking rows. The example accepts 200 draws and rejects eight one-class candidates. The main study uses 2,000.

Use unique headers and one row per specimen, model and run. Supply the weight
manifest to verify the file, direction, roster, labels and draw counts. With
`--stratified`, the evaluator checks both class sizes in each draw. External
weights without a manifest receive structural checks only.

For two windows, pass a second declaration
with `--baseline-declaration` and set `--window-contrasts-output`. Both windows need
the same endpoint, positive class, participants, ordered model list and runs. Include a common
metric and C with E or D with E_B in both. Use `--validate-only` to check before scoring.

## Check Figures 4b,e and S7b,g

Use the workbook supplied with the article. Run from the project root, replacing
`TABLES.xlsx` with the workbook path. No participant records are needed.

```sh
python scripts/reproduce_figure4.py TABLES.xlsx
```

S10d contains 23 AUROCs per row. Row 0 is the observation. Rows 1–2,000 are jointly
ordered draws. Compute contrasts within each row, then take percentiles. The script
checks the formulas, units, 69 estimates and 138 limits in S10e against S12m, S12s and
S12w. For Nielsen-full, the L2 minus MLP control contrast is 12.41 percentage points
with means and 2.32 with medians. The paired reduction in the signed contrast is 10.10
(6.54 to 14.21). The script also checks absolute gaps and ranks for 45 pairs
in S19g from S19f. Medians narrow 21 gaps and widen 24. The draw columns in
S19g use absolute gaps and require the specimen workflow below.

## Recompute from specimen predictions

Email the corresponding authors with the tables of interest and intended use. Under the studies’
access terms, request the first three files in S10a. Place `master_prediction_registry.csv.gz`, `master_specimen_order.csv`
and `master_shared_weights_2000.csv.gz` in `inputs/`. Keep file bytes intact for the
SHA-256 checks in S10a. The master weight file stores positive multiplicities only.

```sh
python scripts/analysis.py --archive inputs --output results/analysis
python scripts/reproduce_figure4.py TABLES.xlsx --results results/analysis
python scripts/benchmarks.py --archive inputs --output results/benchmarks --workbook TABLES.xlsx
```

The first two commands generate and check S10d, S12m–o, S12s–z and S19f–g
(absolute tolerance 1e-10). The third recomputes and checks S15c and S12l.
The study scripts below cover upstream analyses. Linked clinical records require
separate access. Keep generated files and study inputs outside version control.

## Tests and study code

```sh
python -m pip install ".[dev]"
python -m pytest -q
```

Validation used Python 3.11.3, NumPy 1.26.4, pandas 2.2.0, SciPy 1.16.3,
jsonschema 4.25.1, openpyxl 3.1.5 and pytest 8.3.5.
The [study code](https://github.com/liang110/ibd/tree/cfb2d9440227671d361a005d4f43997f03f79674)
provides upstream training, simulation designs and the R SIAMCAT export.
Use this distribution for scoring and the mid-p rule in Supplementary Methods S3.
The evaluator is distributed under the [MIT licence](LICENSE).
