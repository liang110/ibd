# EstiScore 1.1.4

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

For S15a, add `brier_skill_score` to the six metrics and use the original participants
once each for the point estimates. Ranking uses the requested members of `roc_auc`,
`ap_std_05` and `brier`. If none is requested, ranking uses all requested metrics.

## Compare control visit summaries (Figure 4e and S1C)

```sh
python scripts/group_contrasts.py --demo --output results/groups.csv
python scripts/group_contrasts.py --declaration examples/declaration.json --predictions examples/predictions.csv --order examples/order.csv --weights results/weights.csv --weights-manifest results/weights.json --output results/own.csv
```

The first command adds a third visit to synthetic control u4 in memory. In the 93 rows,
the Model_1 minus Model_2 control contrast on C is +5.56 pp under means and −11.11 pp
under medians. On D it is +38.89 and 0.00 pp. The second command uses the original
two-visit files. Substitute your own matched inputs with `retained_order`, `roc_auc`
and `percentile_95`. Keep first case scores throughout. For either control summary,
`window` plus the summary step equals its total. For pairs, `mean_minus_median`
compares signed contrasts and `absolute_reduction` compares magnitudes.
`C_minus_D` uses the same draws on both paths. Intervals are pointwise.

## Input checks

Use unique headers and decimal probabilities in [0, 1]. Identifiers must be nonempty
and have no surrounding whitespace. A target field must match the declaration.
The weight generator checks the roster and specimen ownership. When supplied, visit
order must agree with the declaration's order key. Only the scorer checks for one
prediction per model, run and specimen across the entire panel before selecting visits.
If both visit fields occur, days must be nondecreasing in rank order. Ranks distinguish
same-day specimens. The CLI compares decimal days inclusively. In Python, load
declarations with json.loads(text, parse_float=Decimal) and preserve decimal days.

Draw IDs and counts are nonnegative integers. Boolean fields are invalid. IDs 0 and 00
denote one draw. Supply explicit zeros and one row per participant and draw. The manifest
binds the direction, roster, labels and draw counts. Both interfaces check the normalized
count digest when present. The CLI also verifies the file digest. Stratified draws must
preserve both class sizes. Generation rejections are distinct from one-class draws in
the input. Identical accepted weight vectors trigger a warning.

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

S10d provides the observation and 2,000 paired draws for 23 run-averaged (C)
and six ensemble (D) AUROCs. S10e defines 69 contrasts and their 138 limits.
For Nielsen-full L2 minus MLP, subtract signed contrasts within each draw or
subtract their absolute values. These reductions differ in 134 draws for C and
81 for D (S19g–i). The named-pair intervals omit selection across 45 pairs.

S19j identifies the maxima and counts shared top-five pairs under means and
medians, including ties. Each maximum shares one vote equally with tied pairs.
The checker binds the ordered C and D values in S10d and the paired records in S19j to one release digest. It checks overlap bounds, the observed rankings, joint events within and across paths,
S6a against S4 and S6, and S21c skill counts. S16a accepts logical flags or
the text True and False. The workbook alone cannot regenerate every draw's rankings.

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

The first two commands generate and check S10d, S12k, S12m–o, S12s–z, S19f–j and S19l
(absolute tolerance 1e-10). S12k restricts each shared draw to participants with a specimen by day 14.
The study script takes the 118 eligible people from the 130-person draw and normalizes within class. A standalone CLI draw must sum to its own roster size. S19l varies the candidate set on each path. S19h compares empirical participant draws with 2,000 draws preserving class sizes (103 cases and 27 controls,
NumPy default_rng seed 20261221). The third recomputes and checks S15c and S12l.
To reproduce the five site omissions in S12p and the within-site and cross-site pairs in S19k, request hmp2_sites.csv from S10a,
place it in inputs/ and append --sites inputs/hmp2_sites.csv to the analysis command.
Run the workbook check with --results as above. Each omission uses 18 classifiers
and compares 45 pairs under both visit summaries on path C.
The separate feature fits in S6a use the five prediction files listed in S10a.
Linked clinical records require separate access. Keep generated files and study inputs outside version control.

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
