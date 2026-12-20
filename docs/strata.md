# Reproducing cohort and specimen strata

Run the commands from the repository root with Python, NumPy and pandas. The input arguments point to locally available study files. Use the study access conditions for individual records. The scripts write only aggregates.

```sh
python scripts/analyze_strata.py \
  --registry inputs/master_prediction_registry.csv.gz \
  --weights inputs/master_shared_weights_2000.csv.gz \
  --metadata inputs/hmp2_metadata_2018-08-20.csv \
  --mass inputs/b2_2_retained_mass_by_sample_all3.csv \
  --table-dir supplementary_tables --out results/strata
python scripts/audit_hmp2_cohorts.py \
  --predictions inputs/master_prediction_registry.csv.gz \
  --metadata inputs/hmp2_metadata_2018-08-20.csv \
  --out-dir results/strata
python -m pytest tests/test_strata.py
```

## Inputs

| File | Records and key | SHA-256 |
|---|---|---|
| master_prediction_registry.csv.gz | 638,000 rows keyed by direction, model, split and sample_id. The prediction column is probability. The participant key is bootstrap_cluster. | `44165c82ea889d743182942edf563b47450668dd3fcd6763c79cf24c45ca835f` |
| master_shared_weights_2000.csv.gz | Nonzero participant counts by direction, replicate and bootstrap_cluster. Absent entries have weight zero. | `096c09436bfb952893442545ac8a6632ebaf7259bec3067f1fb3809ae41227d5` |
| hmp2_metadata_2018-08-20.csv | [HMP2 metadata](https://ibdmdb.org/) keyed by data_type and External ID for metagenomics and metabolomics. | `656b7bd97660ddb875548805e30bede31f2d1208293f7170d2d5755e33862ec9` |
| b2_2_retained_mass_by_sample_all3.csv | Project abundance export. Join cohort, sample_id, participant_id and outcome_ibd to the registry. The retained_mass field is the fraction of species abundance in the 126 taxa of Table S2b before renormalization. | `fa0fd17fbdf057271e2c66c29a82fb9e8eaf8209df6956c303b9fd3859ccfce9` |

To supply a corresponding abundance export, use the relative-abundance matrices and species mapping in Supplementary Methods S1. Calculate the sum across the shared taxa divided by the total species abundance per specimen. Use cohort labels HMP2_full, PRISM and Nielsen_full. The registry identifies the matched HMP2 subset. The public minimal example contains only one transfer and cannot generate the complete tables.

## Outputs and interpretation

* **S2a** uses HMP2 collection and specimen identifiers, labels, ages and visit metadata. The positive-mass roster comes from the prediction registry. HMP2-full-105 contains all retained visits of the people who contributed at least one exact metabolomics match. The output `hmp2_denominators.csv` provides the age denominator and single-specimen counts. PRISM and Nielsen participant and specimen totals come from the registry. Their subtype breakdown, covariate summaries and species nomenclature are catalogue annotations from Table S2a.
* **S18a** comes from `audit_hmp2_cohorts.py`. It describes all retained visits of 25 participants outside the matched roster versus 105 inside. The case-only comparison has 24 versus 79 participants.
* **S12f** uses the three L2 transfers into HMP2-full. The script verifies equality of the ten runs for each transfer. It classifies case specimens separately for each marker. The clinical thresholds are HBI ≥5 in Crohn’s disease and SCCAI ≥3 in ulcerative colitis. The faecal calprotectin threshold is 150 μg/g in the fecalcal field. A missing value excludes the case specimen from that marker analysis. Cases can enter both strata on different visits. Both strata include all 412 specimens from 27 non-IBD controls. Comparisons concern case versus control discrimination within each stratum. The endpoint is IBD status. The E and C kernels respectively compare all visit pairs at equal participant weight and the two participants’ mean probabilities. Each interval uses the 2.5th and 97.5th percentiles of paired C minus E estimates under the shared HMP2 participant draws.
* **S19e** uses the six core transfers, six main classifiers and five specimen-level abundance floors. Each row reports mean run-specific specimen scores (object A) and participant counts. A floor of zero includes all eligible specimens. Apply each threshold before counting represented classes under the shared target participant draws. The bootstrap count columns identify draws without cases or controls, including any empty draws. Rejected draws are omitted without replacement.
* **S6** reports the unweighted means of the 36 direction-by-model scores per threshold, the median retained specimen and participant counts, and the smallest valid draw count. Other S6 sections are read from the supplied CSV. At the 0.90 floor, three controls remain in PRISM. The HMP2-matched and Nielsen-full transfers into PRISM lose 101 and 95 draws respectively, both through absence of controls.

The tests cover marker thresholds, missing observations, tied ranks, averaging across runs and incomplete prediction grids. To check the unfiltered S19e scores, join each direction and model to object A in S4 for roc_auc, average_precision and brier.


