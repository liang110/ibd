# Control aggregation and training-source comparisons in HMP2

## Reproduction

Run the commands below from the repository root in the scoring environment. The tests use
small examples. Reproducing all six prediction panels requires access to the project archive.
Replace `ARCHIVE` with the directory that holds the input files.

```sh
python -m pytest -q tests/test_control_sensitivities.py
python scripts/control_sensitivities.py --registry ARCHIVE/master_prediction_registry.csv.gz --verify supplementary_tables --output results/control_sensitivities
python scripts/verify_control_sensitivities.py --archive ARCHIVE --tables results/control_sensitivities
```

The generator reads the 638,000-row registry and selects ten runs on 1,584 HMP2-full
specimens for each of two classifiers and three training sources. It takes specimen order and
2,000 participant multiplicities per person from `examples/cross_window_demo`. Use `--demo`
to supply a different location for the same two files. Both programs check SHA-256 digests.
The optional `--verify` compares all output columns against the reference CSVs before writing
to a separate directory.

The independent check reads the registry, `master_specimen_order.csv` and
`master_shared_weights_2000.csv.gz` from the archive. It fills absent multiplicities with
zero and checks that the three sources use identical draws. It sorts case scores and evaluates
the weighted empirical probability of a case scoring above each control, giving ties half
credit. It also computes transformed aggregates in the log-odds domain. The check covers
all 2,286 rows, including limits, counts and run ranges. Its tolerance is 1e−10 percentage
points for numerical estimates.

## Common quantities

Each HMP2 participant has equal weight in the observed cohort of 103 cases and 27 controls.
For each draw, a person's multiplicity applies to their complete record across all runs, rules,
models and sources. Each case–control comparison contributes 1 for a higher case score,
0.5 for equal scores and 0 otherwise. The product of the two participant multiplicities
weights the comparison. The denominator is the product of the two sampled class totals.
All 2,000 draws contain both classes.

Path C averages the ten run-specific AUROCs. The tables give absolute AUROCs as 100 × AUROC
and differences in percentage points (pp). The `L2_minus_MLP` rows subtract the shallow
MLP without early stopping from L2 logistic regression. For change scores, each model uses
its own baseline. All contrasts use paired observations within each draw.

| Field | Meaning |
|---|---|
| `point_pp` | Estimate on the complete cohort |
| `lo_pp`, `hi_pp` | Pointwise conditional 95% percentile limits, with linear interpolation at 0.025 and 0.975 |
| `valid`, `negative`, `zero`, `positive` | Draw count and sign counts. The zero tolerance is 1e−12 in AUROC units. |
| `run_min_pp`, `run_max_pp` | Range across ten runs on the complete cohort. Contrasts use matching run indices. |

These intervals condition on the archived predictions and observed training sources.
They describe variation from sampling target participants. Counts across draws describe
stability and do not provide p-values.

## S12w, S12x and S12y

All three tables use each case's first retained specimen. The four control rules use the
first score (`first`), all eligible specimens with equal total weight per person
(`control_specimens`), a personal arithmetic mean (`control_mean`) or a personal median
(`control_median`). A median uses the central ordered value for an odd count and the
arithmetic mean of the two central values for an even count. Thirteen of the 27 controls
have even counts across all visits. The two summaries coincide at one or two visits.

| Term | Subtraction |
|---|---|
| `window` | Equal-person specimen AUROC minus first AUROC |
| `mean_step`, `median_step` | Respective aggregate AUROC minus equal-person specimen AUROC |
| `mean_total`, `median_total` | Respective aggregate AUROC minus first AUROC |
| `mean_minus_median` | Mean AUROC minus median AUROC using the same first case scores |

The last contrast also equals the difference between the two totals or the two steps. Its
`L2_minus_MLP` row is the difference between the models' responses to changing the aggregate.
In S12v, `mean_minus_median_pp` uses this same contrast for each individual run or the
probability ensemble. S12w uses only the ten runs.

**S12w** reports all 412 control specimens on the original score scale. The total is
the sum of the window and corresponding aggregation step within each draw. Interval
endpoints for these components need not add.

**S12x** applies `expit(a + b × logit(p))` before aggregating specimens within each run.
The common exploratory grid crosses intercepts −2, −1, 0, 1 and 2 with slopes 0.5, 1 and 2.
The grid includes the original probabilities at (0, 1). All 15 combinations are reported.
No parameters were fit using HMP2 labels. Scores of zero and one retain their limiting values.
Strictly increasing maps preserve specimen ranks, so first and equal-person specimen AUROCs
stay unchanged. Arithmetic means and even-count medians can change ordering. At the identity,
arithmetic means use exact sums of binary64 inputs rounded once after division. Other
transformations use 50-digit decimal arithmetic to preserve distinctions near one.

**S12y** uses each control's first 1, 2, 3, 4 or 5 retained specimens in chronological order
and then all available specimens (5–24 per control). The roster stays at 130 throughout.
The `all_minus_two` rows subtract the two-specimen estimate from the all-specimen estimate
within each draw. More observations and longer follow-up vary together. The repeat-visit
subset in S12t has 84 cases and 27 controls.

## S12z

On the original scale, `minus_source=none` gives a single source. Other rows subtract the
second source from the first in each shared HMP2 draw. The two Nielsen training sets overlap.

| Term | Contrast |
|---|---|
| `control`, `control_window`, `control_averaging` | Control total, window and arithmetic-mean step with cases at first scores |
| `case`, `case_window`, `case_averaging` | Case total, window and arithmetic-mean step with controls at first scores |
| `control_minus_case` | Control total minus case total |
| `joint` | Both groups at personal means minus both at first scores |
| `interaction` | Joint change minus the control and case totals |
| `mean_total`, `mean_window`, `mean_averaging` | As in S12s, control contrasts with **cases at personal means** throughout. Here the baseline uses case means and control first scores. |

Only the three single-source `control` rows for `L2_minus_MLP` contain selection counts.
Each draw contributes one vote to the largest signed difference (`signed_max_draws`) and
one to the largest absolute difference (`absolute_max_draws`). Sources within 1e−12 AUROC
of a maximum split that vote evenly. Divide by 2,000 to obtain frequencies. The two rules
describe sensitivity to the choice of selection criterion.

For each model and term, `bonf_lo_pp` and `bonf_hi_pp` use percentile probabilities
0.025/3 and 1 − 0.025/3. The three single-source estimates form one family and the three
between-source contrasts form a separate family. The nominal family confidence level is
95% under this Bonferroni adjustment. The adjustment covers only the three comparisons
within the specified family. Other classifier pairs, terms, scales and windows fall outside
that family. The procedure leaves the observed estimates intact and does not estimate
the effect of retraining.
