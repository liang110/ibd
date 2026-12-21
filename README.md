# EstiScore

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
once each for the point estimates. Match model, object and metric, then compare
`float(point).hex()` in memory with `evaluator_hex` before writing CSV. Ranking uses the requested members of `roc_auc`,
`ap_std_05` and `brier`. If none is requested, ranking uses all requested metrics.

## Decompose follow-up by group (Figure 4e and Box S1C)

```sh
python scripts/group_contrasts.py --demo --output results/groups.csv
python scripts/group_contrasts.py --declaration examples/declaration.json --predictions examples/predictions.csv --order examples/order.csv --weights results/weights.csv --weights-manifest results/weights.json --output results/own.csv
```

Both commands write 192 rows. The original files have at most two visits per control.
`--demo` adds a third visit to control u4 in memory. The table shows Model_1 minus
Model_2 in AUROC percentage points relative to first visits.

| Output | `input_mode` | Specimens | C `mean_total` | C `median_total` | D `mean_total` | D `median_total` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `groups.csv` | `demo` | 11 | +5.56 | −11.11 | +38.89 | 0.00 |
| `own.csv` | `files` | 10 | −13.89 | −13.89 | 0.00 | 0.00 |

Supply `retained_order` and declare both C and D, `roc_auc` and `percentile_95`.
For controls alone, keep first case scores. Add `window` to `mean_step` or
`median_step` to obtain `mean_total` or `median_total`. With first control scores,
`case_only` equals `case_window + case_averaging`. For personal means in both groups,
`joint = mean_total + case_only + interaction = joint_window + joint_averaging`.
For Model_2 in the demo on C, both single-group changes are zero. AUROC rises
from 0.6944 to 0.7500 with both means, giving a +5.56 pp interaction.
All identities are checked within draws. For pairs, `mean_minus_median` compares signed contrasts and
`absolute_reduction` compares magnitudes. `C_minus_D` uses the same draws on both
paths. Intervals are pointwise.

Each row records `eligibility`, `assessment_time`, the exact `calendar_window_days`
(blank for visit-based rules), eligible specimen and participant counts, and run count.
`declaration_sha256` hashes the UTF-8 output of
`json.dumps(decl, sort_keys=True, separators=(",", ":"), default=str)` with decimal
limits parsed as `Decimal`. Both examples share a declaration. Use `input_mode`
to distinguish them (the Python function defaults to `python`).

`n_rejected_generation_draws` counts candidates discarded before writing the weights
(blank without a manifest). `n_rejected_one_class_draws` counts rejected draws in
the supplied weights. This count plus `valid` equals the declared `expected_draws`.
Both commands above report 8 generation rejections, 0 input rejections and 200 valid draws.

## Input checks

Use unique headers and decimal probabilities in [0, 1]. Identifiers must be nonempty
and have no surrounding whitespace. A target field must match the declaration.
The weight generator checks the roster and specimen ownership. When supplied, visit
order must agree with the declaration's order key. Only the scorer checks for one
prediction per model, run and specimen across the entire panel before selecting visits.
If both visit fields occur, days must be nondecreasing in rank order. Ranks distinguish
same-day specimens. The CLI compares decimal days inclusively. In Python, load
declarations with json.loads(text, parse_float=Decimal) and preserve decimal days.

Run and draw IDs reject surrounding whitespace before numeric conversion.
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

## Check the paired calendar windows and Figures 4b,e and S7b,g

Use the workbook supplied with the article. Run from the project root, replacing
`TABLES.xlsx` with the workbook path. No participant records are needed.

```sh
python scripts/reproduce_figure4.py TABLES.xlsx
```

S12ab contains the observed AUROCs (row 0) and 2,000 paired draws for Nielsen-ESP
L2 in the same 91 cases and 27 controls. Each row gives C and E at days 14 and 90.
The checker takes the change in C, the change in E and the change in C minus E
within rows, then computes the 2.5th and 97.5th percentiles in percentage points.
It checks S12k against the joint changes in S12n for all 18 models and sources.
The draw rows are sorted as four-tuples. The window_row key is local to S12ab.

S10d provides the observation and 2,000 paired draws for 23 run-averaged (C)
and six ensemble (D) AUROCs. S10e defines 69 contrasts and their 138 limits.
Use `case_reference` when joining S12s and S12w. On C, `first_total` in S12s equals
`mean_total` in S12w. The `mean_total` in S12s uses case means.
For Nielsen-full L2 minus MLP, subtract signed contrasts within each draw or
subtract their absolute values. These reductions differ in 134 draws for C and
81 for D (S19g–i). The named-pair intervals omit selection across 45 pairs.

S19j identifies the maxima and counts shared top-five pairs under means and
medians, including ties. Each maximum shares one vote equally with tied pairs.
The checker binds the ordered C and D values in S10d and the paired records in S19j to one release digest. It checks overlap bounds, the observed rankings, joint events within and across paths,
S6a against S4 and S6, and S21c skill counts. S16a accepts logical flags or
the text True and False. The workbook alone cannot regenerate every draw's rankings. The checker also
pairs the two control steps in S10d and checks the reference fields and repeat
sampling counts against the calendar rosters.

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

The first two commands generate and check S10d, S12k, S12m–o, S12s–z, S12aa, S12ab, S19f–j and S19l
(absolute tolerance 1e-10). For S12k the study script restricts each 130-person draw to 118 early contributors
and normalizes within class. Single-window intervals in S12i resample the eligible
roster directly. A standalone CLI draw must sum to its own roster size.
S12aa counts additional specimens per early contributor on (14, 90] using seven
times the recorded study week. S12n names the score retained in the other group
(`first` or `day14_mean`), with `varies` for a group whose scores change.
S12m subtracts the averaging step from the window step in each paired draw. S19l varies the candidate set on each path. S19h compares empirical participant draws with 2,000 draws preserving class sizes (103 cases and 27 controls,
NumPy default_rng seed 20261221). The third recomputes and checks S15c and S12l.
To reproduce the five site omissions in S12p and the within-site and cross-site pairs in S19k, request hmp2_sites.csv from S10a,
place it in inputs/ and append --sites inputs/hmp2_sites.csv to the analysis command.
Run the workbook check with --results as above. In S12p, "Omit MGH" removes only the adult site.
Each omission uses 18 classifiers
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
