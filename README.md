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
108 contrasts and 45 ranking rows. The example retains 200 draws after rejecting eight one-class candidates.

For S15a, add `brier_skill_score` to the six metrics and use the original participants
once each for the point estimates. Match model, object and metric, then compare
`float(point).hex()` in memory with `evaluator_hex` before writing CSV. Ranking uses the requested members of `roc_auc`,
`ap_std_05` and `brier`. If none is requested, ranking uses all requested metrics.

## Decompose follow-up by group (Figure 4e and Supplementary Protocol S1C)

```sh
python scripts/group_contrasts.py --demo --output results/groups.csv
python scripts/group_contrasts.py --declaration examples/declaration.json --predictions examples/predictions.csv --order examples/order.csv --weights results/weights.csv --weights-manifest results/weights.json --output results/own.csv
```

Each command writes 192 rows. The example CSVs contain at most two visits per control.
`--demo` adds a third visit to control u4 in memory. The table shows the difference in control-only AUROC changes (Model_1 minus Model_2, percentage points).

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

For a pair, `mean_minus_median` compares signed changes. `absolute_reduction`
compares their magnitudes. `C_minus_D` pairs the same draws across paths.
Use `input_mode` to distinguish the examples. Both have the same declaration
digest. Each output records eligibility, assessment time, calendar limit, counts
and runs. The examples have eight generation rejections, zero input rejections
and 200 valid draws. Without a manifest the generation count is blank.

## Input checks

- Use unique headers, finite decimal probabilities in [0, 1] and nonempty identifiers
  without surrounding whitespace. Include every model, run and specimen before visit filtering.
  Use `--validate-only` to check the inputs without writing scores.
- For restricted eligibility, supply `--order` with the declared key. Days must be
  nondecreasing by rank when both fields are present. Calendar limits are inclusive.
  In Python, use `json.loads(text, parse_float=Decimal)` and preserve decimal days.
- Supply a nonnegative integer count for each participant and draw, including zeros.
  Numeric draw IDs such as 0 and 00 refer to the same draw. A stratified draw must
  preserve both class sizes. The manifest checks the roster, labels, direction and
  multiplicities. The CLI also verifies the file digest.
- For paired windows, supply `--baseline-declaration` and `--order`. Match endpoints,
  positive class, eligible participants, ordered models and runs. Include a common
  metric and either C with E or D with E_B. Use distinct paths for each output.
  The optional `--window-contrasts-output` names the paired CSV.

## Check the article workbook

From the project root, replace `TABLES.xlsx` with the path to
`EstiScore_Supplementary_Tables_S1_S21.xlsx`. No participant files are needed.

```sh
python scripts/reproduce_figure4.py TABLES.xlsx
```

- **Figure 4 and Figure S7.** The checker uses the observation and 2,000 paired
  draws in S10d to check 69 estimates and 138 interval limits in S10e. Match
  S12w `mean_total` to S12s `first_total` on C by source and model. Both use first
  case scores. S12s `mean_total` uses case means. Check `case_reference` before joining.
- **Days 14 and 90.** S12ab covers the same 91 cases and 27 controls. Row 0 contains
  the observed AUROCs. Subtract the day-14 value from the day-90 value within
  each draw for C, E and C minus E. The checker takes the 2.5th and 97.5th
  percentiles and compares S12k with S12n across all 18 combinations.
  `window_row` is local to S12ab.
- **Selection.** S19g–j cover 45 within-source pairs. Signed and absolute reductions
  for Nielsen-full L2 minus MLP differ in 134 draws on C and 81 on D. The named-pair
  intervals omit selection. A shared digest binds S10d and S19j across paths.
  The checker verifies the recorded maxima, ties and overlap counts. Recomputing
  winners from specimen scores or stratified limits requires S10a inputs.
- Other checks cover the five feature fits in S6a, site omissions, repeat sampling
  and S21c skill counts.

## Recompute from specimen predictions

Request the files listed in S10a from the corresponding authors, naming the tables
and intended use. Source study terms apply. Put `master_prediction_registry.csv.gz`,
`master_specimen_order.csv` and `master_shared_weights_2000.csv.gz` in `inputs/`.
Preserve file bytes for digest checks. Only the archived weight file omits zeros.

```sh
python scripts/analysis.py --archive inputs --output results/analysis
python scripts/reproduce_figure4.py TABLES.xlsx --results results/analysis
python scripts/benchmarks.py --archive inputs --output results/benchmarks --workbook TABLES.xlsx
```

The first two commands generate and check S10d, S12k, S12m–o, S12s–z, S12aa,
S12ab, S19f–j and S19l. For S12k the study script restricts each 130-person
draw to 118 early contributors and normalises within class. S12i resamples
each eligible roster directly. Standalone CLI draws sum to the roster size.
The benchmark command checks S15c and S12l. The absolute tolerance is 1e-10.

For S12p and S19k, add `--sites inputs/hmp2_sites.csv` to the analysis command
and repeat the check with `--results`. “Omit MGH” excludes the adult site only.
The five fits in S6a require the separate prediction files listed in S10a.
Keep study inputs and generated results outside version control.

## Tests and study code

```sh
python -m pip install ".[dev]"
python -m pytest -q
```

Table S1 lists the study environment. The [scoring code cited in the paper](https://github.com/liang110/ibd/tree/24f1d14f7599a6213ba3020cfdb3fdf47fd106e3)
includes the evaluator, tests and workbook checks. The [study code](https://github.com/liang110/ibd/tree/cfb2d9440227671d361a005d4f43997f03f79674)
covers training, simulations and the R SIAMCAT export. Use the evaluator for
the mid-p rule in Supplementary Methods S3. See the [MIT licence](LICENSE).
