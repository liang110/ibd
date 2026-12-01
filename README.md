# IBD microbiome post-fit evaluation contract

This repository contains the source implementation and a minimal reader for the post-fit evaluation contract. The reader scores supplied prediction probabilities by specimen or participant and checks specimen order, participant labels and required fields.

## Minimal reader example

Run from the repository root:

    python -m pip install -r requirements.txt
    python reproducibility/examples/custom_panel/verify_example.py --output reader_custom
    python reproducibility/validation/contract_fixture/validate_fixture.py
    python reproducibility/validation/contract_fixture/validate_adversarial_fixture.py
    python -m pytest -q tests/test_registered_replay.py

The interface returns four primary reporting objects, A–D. E is an equal-participant-weighted specimen object used to decompose the A→E→C contrast. It is emitted for this audit and is not a fifth primary claim. The example writes scores and paired contrasts, while the validation fixtures reject malformed mappings, conflicting labels and other incompatible requests.

The declaration-aware reader example validates the scoring declaration before scoring. The registered prediction replay is a separate result-level path for a validated prediction table and participant-multiplicity table:

    python scripts/replay_registered.py --predictions reproducibility/examples/custom_panel/predictions.csv --weights reproducibility/examples/custom_panel/weights.csv --output-dir reader_replay

The replay writes cell summaries, cell-level draws, paired contrasts and rankings. Its ranking file orders models by bootstrap-mean metric for each cell; the manuscript model-ranking audit uses complete-target AUROC. This fixture requires no restricted cohort files.

## Inputs and outputs

The canonical minimum interface is recorded in `reproducibility/interface/Minimum_IO_Specification.json`. The public prediction fixture uses the columns `direction`, `model`, `run_id`, `sample_id`, `participant_id`, `y_true` and `y_prob`. The participant-multiplicity fixture uses `direction`, `replicate_id`, `participant_id` and `multiplicity`. The replay entry point maps these public fields to its internal scoring schema and also accepts the registered internal names (`split`, `outcome_ibd`, `probability` and `bootstrap_cluster`) for result-level inputs. Result-level tables used by the manuscript are in `reproducibility/publication/` and `reproducibility/supplementary_source_data/`. Figure 2 panel-c values are in `reproducibility/publication/Figure2.csv`; Figure 5 panels d/e are in `reproducibility/publication/Figure5de.csv`. The claim–evidence–limit matrix is in `reproducibility/supplementary_source_data/Supplementary_Table_S11.csv`. Cohort matrices, participant identifiers, specimen order, prediction registries and participant multiplicities are obtained or reconstructed under the original providers’ access terms and are not redistributed here.

## Source reconstruction and prediction replay

For source reconstruction, obtain the HMP2/IBDMDB, Franzosa/PRISM and NielsenHB_2014 inputs under the original provider terms and run the permitted local workflow:

    python scripts/prepare_manuscript_contract.py --source-root <permitted-source-root> --provider-metadata <provider-metadata.csv> --prediction-registry <prediction-registry.csv> --output-dir <private-contract-dir>
    python scripts/run_standard_model_benchmark.py --contract-dir <private-contract-dir> --source-root <permitted-source-root> --nielsen-projection <nielsen-projection.csv> --nielsen-manifest <nielsen-manifest.csv> --output-dir <private-results>

This path refits the declared source models and requires permitted local cohort inputs. A registered prediction replay starts from an existing permitted prediction registry, retained-order table and participant multiplicity table, then applies the same declaration and validation interface without refitting a model. Both paths use the same A–D interface and emit the diagnostic E object for the A→E→C decomposition.

The published transfer analyses use a declared 126-coordinate unlabeled transductive feature contract. This vocabulary is defined without disease labels but is not a source-only feature discovery step. A strict source-only analysis must define and report a separate vocabulary.

`requirements.txt` pins the public reader environment. The full source benchmark uses the package dependencies in `pyproject.toml` and its optional benchmark extras.

## License

MIT.

The reader names the ordered eligibility rule “up-to-two retained specimens”. A participant with one retained specimen contributes one record. Existing machine-readable fixture names are preserved for interface compatibility.
