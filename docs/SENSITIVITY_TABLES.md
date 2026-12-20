# Reproducing Tables S9, S10c, S16d and S18b

Run the commands at the EstiScore repository root using the dependencies in `requirements.txt`. Results are aggregate CSVs. To run an individual analysis, select its table ID after `--tables` and supply the relevant inputs below. The scripts perform post-fit calculations. They do not train a model.

## Table S9

```sh
python scripts/summarize_study_controls.py --input data/controls --output results/sensitivity
```

The two files in `data/controls` contain 50 semi-synthetic records and 10 leakage-control records. Each row summarizes one run. The ten random seeds were 20260815 through 20260824 in each scenario. The script checks each run against its recorded rule before calculating the sample standard deviation across seeds with denominator 9. Blank cells indicate an inapplicable criterion or measure.

The semi-synthetic procedure in `scripts/run_synthetic_control_suite.py` uses 180 source and 180 target profiles. It fits the preprocessing and logistic regression model on source data. Negative controls require AUROC in [0.35, 0.65]. Positive controls require AUROC of at least 0.70 and recovery of at least three of six signal features among the 20 selected features. Rule checks use the unrounded AUROC. All five unsuccessful runs fell below 0.70 and two also recovered fewer than three features.

| Scenario | Seed | AUROC | Recovered out of six |
|---|---:|---:|---:|
| Signal only | 20260820 | 0.631251 | 6 |
| Signal only | 20260822 | 0.584887 | 2 |
| Reversing batch | 20260820 | 0.646714 | 6 |
| Reversing batch | 20260821 | 0.699790 | 6 |
| Reversing batch | 20260822 | 0.623781 | 2 |

The leakage experiment in `scripts/run_repeated_leakage_controls.py` uses 80 simulated participants with three specimens per participant. Its three criteria are overlap after a random specimen split, zero overlap after a participant split and rejection of one planted clinical proxy. The AUROCs describe the behavior of a one-nearest-neighbor classifier. The leakage criteria concern overlap and feature rejection. All three criteria were met in each of ten runs.

## Post-fit inputs

Replace `inputs/` with the directory containing the study inputs. The participant records are separate from the aggregate tables and are required to recompute these analyses. Table S10a identifies the prediction registry and shared weights.

| Input | Required for | Data used |
|---|---|---|
| `master_prediction_registry.csv.gz` | S10c, S16d, S18b | Model, direction, run, specimen, participant, label, probability and target country |
| `hmp2_metadata_2018-08-20.csv` | S10c | Site assignment by participant among metagenomic profiles |
| `master_shared_weights_2000.csv.gz` | S16d, S18b | Multiplicities indexed by direction, participant and replicate |
| `c1_predictions.csv` | S18b | 43,120 source-comparison predictions with the registry schema |

```sh
python scripts/reproduce_sensitivity_tables.py --tables S10c --registry inputs/master_prediction_registry.csv.gz --metadata inputs/hmp2_metadata_2018-08-20.csv --output results/sensitivity
python scripts/reproduce_sensitivity_tables.py --tables S16d --registry inputs/master_prediction_registry.csv.gz --weights inputs/master_shared_weights_2000.csv.gz --output results/sensitivity
python scripts/reproduce_sensitivity_tables.py --tables S18b --registry inputs/master_prediction_registry.csv.gz --weights inputs/master_shared_weights_2000.csv.gz --comparison inputs/c1_predictions.csv --output results/sensitivity
```

### Table S10c

For each of two HMP2 targets, omit the adult MGH site alone or both MGH sites. The script orders participants by identifier within each subset. It initializes NumPy's default random generator with seed 20261212 separately for each subset. It draws as many participants as the subset contains, with replacement and equal probability. The six models and all scoring rules share the same 2,000 valid draws within that subset. A single-class draw would be discarded. None occurred.

In each draw, all classifiers within 1e−12 of the maximum AUROC form the leader set. Turnover counts draws whose leader sets differ between two scoring rules. Counts and percentages apply to the six-model panel and repeat on each model row. C is on the AUROC scale. Paired differences are in percentage points. All intervals in this table are 95% percentile intervals.

### Table S16d

This table uses the 2,000 archived PRISM-to-HMP2-matched participant draws used for Table 4. Omitted participant counts in the sparse input are zero. Each contrast is evaluated within each draw. Mid-p BCa uses half the bootstrap mass tied at the observed estimate and the 105 leave-one-participant-out contrasts for acceleration. A 95% interval excludes zero when its lower bound exceeds 1e−12 or its upper bound falls below −1e−12. The comparison covers the seven MLP and three L2 contrast rows displayed in Table 4, each with five metrics. The two methods both exclude zero for 12 estimates and both include zero for 38.

### Table S18b

The archive labels the comparison predictions `invW` and describes a source weighting plan of 1/nⱼ for each of participant j's nⱼ specimens. The script scores those predictions against the ordinary HMP2-full and HMP2-matched models on identical target rosters and shared draws. The original fitting code and tuning history for the comparison were unavailable. The observed differences therefore describe prediction sets. They cannot isolate an effect of weighting alone.

The table includes L2, elastic net, linear SVM, random forest and XGBoost. It omits the constant reference and the MLP. The recorded environment used scikit-learn 1.6.1, whose [MLP fitting method](https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/neural_network/_multilayer_perceptron.py#L678) takes features and labels. The [official documentation](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html#sklearn.neural_network.MLPClassifier.fit) dates the sample-weight argument to version 1.7. The MLP predictions alone cannot establish whether resampling, another implementation or a different tuning procedure was used.

## Checks

```sh
python -m pytest -q tests/test_sensitivity_tables.py
```

The tests require the four published aggregate tables and the two per-seed CSVs. They check the sample SDs, pass criteria before rounding, incomplete inputs, site-specific leader sets and turnover counts, Table 4 decisions and paired source contrasts. They can run without any individual participant data.
