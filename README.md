# EstiScore

Evaluate repeated predictions of a binary outcome that is constant within each participant.
Choose eligible visits, then compare specimen weighting (A), equal participant weights
across specimens (E) and personal means (C). The corresponding ensemble rules are B, E_B and D.
The same participant draws enter every comparison.

## Install and run the example

From the repository root, use Python 3.10 or later. Install the study extra to read the workbook.

```sh
python -m pip install ".[study]"
generate-cluster-weights --predictions examples/predictions.csv --direction DemoSrc_to_DemoTarget --draws 200 --seed 20261212 --output results/weights.csv --manifest results/weights.json
estiscore --declaration examples/declaration.json --predictions examples/predictions.csv --order examples/order.csv --weights results/weights.csv --weights-manifest results/weights.json --output results/scores.csv --contrasts-output results/contrasts.csv --ranking-output results/rankings.csv
```

The synthetic example has six people, two models and two runs. Expect 72 score rows,
108 contrasts and 45 ranking rows. The example uses 200 draws. The main study uses 2,000.

Use one row per specimen, model and run. The order file gives the specimen roster and
visit order. Keep participant labels consistent and specify how the model runs were generated
in the [declaration](examples/declaration.json). For two windows, supply a second declaration
with `--baseline-declaration` and a destination with `--window-contrasts-output`.
Use `estiscore --help` for the input and output options.

## Check Figure 4 with the published tables

Set the workbook path in the commands below to the location of the supplementary Excel file.

```sh
python scripts/reproduce_figure4.py EstiScore_Supplementary_Tables_S1_S21.xlsx
```

S10d contains the observed scores in row 0 and 2,000 jointly ordered participant draws.
Form differences within a row before taking percentiles. The script checks the 57 estimates
and 114 limits in S10e against S12m and S12s. For Nielsen-ESP L2, the window and averaging
steps in Figure 4b sum to the control contrast in Figure 4e. The Nielsen-full comparison
subtracts MLP from L2 in each draw. Scores are 100 × AUROC and changes are percentage points.

## Recompute from specimen predictions

Obtain the three study inputs from the corresponding authors under the source studies’
access terms. Place the following files in `inputs/` and preserve their bytes.

- `master_prediction_registry.csv.gz`
- `master_shared_weights_2000.csv.gz`
- `master_specimen_order.csv`

```sh
python scripts/analysis.py --archive inputs --output results/analysis
python scripts/reproduce_figure4.py EstiScore_Supplementary_Tables_S1_S21.xlsx --results results/analysis
```

The analysis checks the SHA-256 digests in S10a and scores the 18 HMP2 panels.
It writes S10d, S12m–o, S12s–z and S19f. These include the mean and median comparisons,
probability transformations, visit limits and training-source contrasts.
The second command checks all 13 outputs against the workbook (absolute tolerance 1e-10).
Keep the study inputs and generated files outside version control.

## Tests and study code

```sh
python -m pip install ".[dev]"
python -m pytest -q
```

The study calculations were checked with Python 3.12, NumPy 2.3.5, pandas 3.0.1,
SciPy 1.18.1, jsonschema 4.26.0 and openpyxl 3.1.5.
The [study code](https://github.com/liang110/ibd/tree/cfb2d9440227671d361a005d4f43997f03f79674)
includes the training, simulation, plotting and R SIAMCAT export scripts.
The evaluator is distributed under the [MIT licence](LICENSE).
