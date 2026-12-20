# Paired AUROC comparisons in HMP2

Run these commands from the repository root in the EstiScore scoring environment.

```sh
python examples/cross_window_demo/run_group_decomposition.py
python examples/cross_window_demo/run_paired_paths.py --verify supplementary_tables
python scripts/benchmark_fraction.py
python -m pytest -q tests/test_group_decomposition.py tests/test_paired_paths.py
```

The bundled example scores Nielsen-ESP L2 on 1,584 specimens from 130 people. Its 15,840 probabilities are keyed by specimen and run. Files in this directory supply the target roster, order, 2,000 participant draws and SHA-256 digests. The first command checks its 19 S12m rows against the example reference. The second checks all 59 example rows in S12s through S12v before writing the four CSVs under `results/paired`. Use a separate output directory for each analysis.

## Full panel

Researchers with access to the prediction archive can generate all 18 model and source combinations. Replace `ARCHIVE` with the directory containing the three files listed below. The full registry is a project input. The bundled example covers one classifier and training source.

```sh
python examples/cross_window_demo/run_group_decomposition.py --registry ARCHIVE/master_prediction_registry.csv.gz --output results/full_groups
python examples/cross_window_demo/run_paired_paths.py --registry ARCHIVE/master_prediction_registry.csv.gz --verify supplementary_tables --output results/full_paths
python examples/cross_window_demo/verify_sorted_paths.py --archive ARCHIVE --tables results/full_paths
```

| File | Contents | Keys |
| --- | --- | --- |
| master_prediction_registry.csv.gz | 638,000 rows, including 10 runs for each HMP2 panel | direction, model, sample_id, split |
| master_shared_weights_2000.csv.gz | Participant multiplicities for 2,000 draws. Absent cells in the archive denote zero. The bundled example includes explicit zeros. | direction, replicate, bootstrap_cluster |
| master_specimen_order.csv | Retained order and visits, including 1,584 HMP2-full specimens | target, sample_id |

The first two scripts use the bundled order and draws. The third reads the three project inputs directly, validates SHA-256 digests and calculates AUROC from the weighted empirical distribution of case scores. It checks the 756 S12s and S12t rows, including point estimates, both percentile limits and counts of positive, negative and near-zero draws. Ties receive half credit. Verification allows absolute numerical differences of 1e−10 percentage points.

## Reading the tables

C averages AUROC across the ten runs. D averages the ten probabilities per specimen before scoring. Each participant has equal total weight. Control specimens share that weight at the intermediate step. All differences use percentage points. The same participant multiplicities are applied to models and scoring rules within each draw. Intervals are the 2.5th and 97.5th percentiles of the paired differences, using linear interpolation. Signs use a tolerance of 1e−12 in AUROC units. These intervals condition on the stored predictions.

- **S12s** uses 103 cases and 27 controls. The prefixes `first_` and `mean_` specify the case score throughout a control comparison. For either prefix, `window` compares all control specimens with first control scores, `averaging` compares personal means with all individual control specimens, and `total` compares personal means with first control scores. The interaction is the control change under case means minus that under first case scores. The joint and case-only contrasts start with first scores in both groups.
- **S12t** retains 84 cases and 27 controls with at least two specimens. Cases contribute first scores. The first two and all-visit control comparisons use this same roster. For each draw, subset the original multiplicities and normalize by the resulting class totals. The all-versus-two averaging contrast is the difference between the two windows’ averaging terms.
- In S12s and S12t, `L2_minus_MLP` subtracts the response of the MLP without early stopping from that of L2 within each paired draw. The comparisons are exploratory. The two Nielsen sources overlap, and all sources share HMP2 participants.
- **S12u** contains per-run estimates plus C and D. Direction counts classify the contribution from each of the 27 controls averaged over cases. For C, contributions are averaged across runs before counting signs.
- **S12v** describes each run and the probability ensemble. For each control, compute the mean, median and 90th percentile over specimens. The corresponding columns report medians across the 27 controls. A majority loss occurs when strictly more than half of one control’s specimens score below a case’s first score but the control’s mean exceeds it. A majority gain reverses both inequalities. A tie counts toward neither strict inequality. The 2,781 pairs share people. These counts describe reversals and differ from the weighted AUROC contributions. The mean-minus-median column compares the AUROC for control means with the AUROC for control medians, with cases at first scores throughout.

## Numerical benchmark

`scripts/benchmark_fraction.py` contains the ten-specimen synthetic fixture. It calculates rational references by pair enumeration and threshold precision, checks both within-person Brier identities, and runs EstiScore on the same inputs. S15a gives the exact fractions, the nearest binary64 references and the evaluator outputs. The error column compares those two binary64 values. Use `float.fromhex` on the last two text columns to reproduce their difference independently of spreadsheet precision.
