# Final Protocol Freeze

**Date:** 2026-12-17
**Freeze ID:** `qk-tox-final-freeze-2026-12-17`
**Branch:** `research/smiles-bert-hybrid-pipeline-2026-12-16`
**Head commit at freeze:** `e47df3ff6b2f8708e1b3c2b8f8c2cc05843a9503`
  (`results: add the full-cohort SMILES-BERT classical and quantum comparison`, 2026-12-16 23:39:19 +0600)

**Scope:** Phase 6 of the master audit. This document freezes the research code,
the model configurations, the preprocessing rules and the evaluation protocol,
and records the state of every artefact the final reports cite.

**This freeze did not commit, switch, merge, reset or push anything.** The
working tree is unchanged by it. It records; it does not act.

---

## 1. What "frozen" means here

1. **No further model selection may use the test partition.** The test partition
   has been scored once. Its labels were used for scoring only, never for
   selection, tuning or threshold choice
   (`test_used_for_selection: false`, `test_used_for_tuning: false`,
   `test_used_for_threshold: false`).
2. **No artefact listed in §5 may be overwritten.** A correction goes into a new
   versioned namespace, as the Phase 2.2 statistics correction did
   (`statistics_corrected_v2/`).
3. **No result from one protocol may be placed in a table with a result from
   another.** The five protocol tags are defined in
   `reports/final/FINAL_SCIENTIFIC_EVALUATION.md` §0.
4. **The five frozen scaffold partitions are repeated measurements of one
   benchmark, never independent replicates.** Across-partition spread is
   partition stability.

---

## 2. The frozen dataset and splits

| Artefact | SHA-256 |
|---|---|
| `data/raw/herg_karim.csv` | `554f5f6db861de0c887c72e267fa5124e732536d1268808eb5095fd7ffc106d8` |
| `data/processed/herg_karim.csv` | `33d946db181de43fb37cb0c6f64864684587c035b68ef32338e6ce3d5fc1f32c` |
| `data/splits/herg_karim_scaffold.json` | `9445819e21204de914fad5252a6a5db8c6c0d83c17e29c455cbed6ce85335ba3` |

10,824 curated molecules; 5,342 positives / 5,482 negatives (49.4% positive);
10,824 unique InChIKeys; 5,784 unique Bemis-Murcko scaffolds (4,249 singletons,
largest group 100 molecules); 17 acyclic molecules.

| Split | train | validation | test |
|---|---:|---:|---:|
| scaffold_r0 | 7,790 | 869 | 2,165 |
| scaffold_r1 | 7,791 | 867 | 2,166 |
| scaffold_r2 | 7,792 | 867 | 2,165 |
| scaffold_r3 | 7,790 | 869 | 2,165 |
| scaffold_r4 | 7,756 | 863 | 2,205 |

**Pairwise overlap (all 10 pairs).** Train-set Jaccard 0.5533–0.5719
(5,551–5,669 shared molecules); test-set Jaccard 0.1023–0.1250 (402–481 shared
molecules). `same_test_partition: False` on every pair.

---

## 3. The frozen encoder and representations

| Property | Value |
|---|---|
| Model | `DeepChem/ChemBERTa-100M-MLM` |
| Revision | `f5c45f44d3061f0346888f5c09db17ec1146d29d` |
| Tokenizer revision | `f5c45f44d3061f0346888f5c09db17ec1146d29d` |
| Pooling | `cls` |
| Hidden size | 768 |
| Max length | 510 |
| Tokenizer class | `RobertaTokenizerFast` |
| Fine-tuned | **No.** Frozen throughout; gradients disabled. |
| Selection basis | Mean scaffold-grouped CV AUROC on training rows |
| `selection_used_validation` | `false` |
| `selection_used_test` | `false` |

Four candidates were compared on training-side evidence only:

| Candidate | Pooling | Hidden | Mean CV AUROC | Std |
|---|---|---:|---:|---:|
| ChemBERTa-100M | cls | 768 | **0.657185** | 0.045066 |
| ChemBERTa-100M | mean | 768 | 0.565902 | 0.067082 |
| ChemBERTa-77M | cls | 384 | 0.607953 | 0.032491 |
| ChemBERTa-77M | mean | 384 | — | — |

ChemBERTa-100M-CLS was selected. Its licence is MIT and was verified.
ChemBERTa-77M's licence is undeclared and was not verified.

**Reduced representations.** Five projections, all fitted on the **full training
set** (`training_fold = "full_train"`, n = 7,790) and applied to validation and
test by `load`, never by refit:

| Representation | Method | Dim | Selected indices | Angle scale | Angle factor |
|---|---|---:|---|---:|---:|
| `smiles_bert_pca_4d` | PCA | 4 | — | π/2 | 0.061639 |
| `smiles_bert_pca_8d` | PCA | 8 | — | π/2 | 0.061639 |
| `smiles_bert_anova_4d` | ANOVA | 4 | [117, 194, 394, 723] | π/2 | 0.373001 |
| `smiles_bert_anova_8d` | ANOVA | 8 | [117, 132, 194, 216, 330, 392, 394, 723] | π/2 | 0.373001 |
| `smiles_bert_pca_16d` | PCA | 16 | — | — | 1.0 |

`train_reproduction_deviation: 0.0` and `validation_reproduction_deviation: 0.0`
on all five. `angle_is_bijection_of_reduced: true`, `angle_residual: 0.0`.

**Preprocessing rules.** StandardScaler inside a scikit-learn `Pipeline` for the
logistic-regression and MLP models (`with_mean: true`, `with_std: true`); tree
models take the raw features. No preprocessing is refitted on the test
partition (`preprocessing_refitted_on_test: false`).

---

## 4. The frozen models

### 4.1 Classical (24 runs: 6 representations × 4 estimators)

All with `random_state = 20261216`.

| Estimator | Frozen hyperparameters |
|---|---|
| `logistic_regression` | C=1.0, class_weight=balanced, solver=lbfgs, max_iter=2000, tol=1e-4, StandardScaler in-pipeline |
| `random_forest` | n_estimators=300, min_samples_leaf=2, min_samples_split=2, max_features=sqrt, class_weight=balanced_subsample, criterion=gini |
| `lightgbm` | n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=20, class_weight=balanced, objective=binary, deterministic=true, force_col_wise=true |
| `mlp` | hidden layers default, activation=relu, solver=adam, learning_rate_init=0.001, alpha=0.001, max_iter=400, early_stopping=true, validation_fraction=0.1, n_iter_no_change=20, StandardScaler in-pipeline |

### 4.2 Quantum (12 runs: 2 representations × 2 readouts × 3 seeds)

| Property | Value |
|---|---|
| Qubits | 4 |
| Layers | 2 |
| Encoding | `multi_projected` |
| Projections per qubit | 4 |
| Gate | RY |
| Entanglement | linear |
| Reuploads | 1 |
| Optimiser | adam |
| Learning rate | 0.1 |
| Epochs | 40 |
| Patience | 12 |
| Batch size | full (`null`) |
| Device | `default.qubit` |
| Seeds | 20261201, 20261202, 20261203 |
| Circuit parameters | 8 |

| Readout | Readout features | Total trainable parameters |
|---|---:|---:|
| `sigmoid` | 7 | 16 (8 circuit + 8 head) |
| `overlap` | 16 | 25 (8 circuit + 17 head) |

**Verification gates, both representations.** All 8 circuit parameters receive a
non-zero gradient (`all_parameters_receive_gradient: true`); every input
dimension influences the circuit (`influences_circuit: true` on all 4 and all 8
dimensions respectively). Recorded at `n_samples = 32`, `epsilon = 0.001`.

| Representation | Loss at init | Max \|∂θ\| | Max \|∂head\| |
|---|---:|---:|---:|
| `anova_4d` | 0.678215 | 0.007021 | 0.130197 |
| `anova_8d` | 0.679612 | 0.006087 | 0.137245 |

### 4.3 Quantum kernel (separate protocol, 12 feature maps)

| Property | Value |
|---|---|
| Sample size | **512** (not the full cohort) |
| Folds | 5, scaffold-grouped |
| Seed | 42 |
| `C` values, quantum | 0.1, 1.0, 10.0, 100.0 |
| `C` values, classical | **1.0 only** |
| Feature maps | 8 summation (`hamming`, `angle`, `zz`) + 4 `projected` |
| Default `FeatureMapSpec.name` | `projected` (changed from `hamming`) |
| Projection seed | 20260913, fixed, **not wired to the run seed** |

---

## 5. The frozen evaluation protocol

### 5.1 Threshold policy

| | Policy | Threshold | Applies to |
|---|---|---:|---|
| **Primary** | `fixed_0.50` | 0.50 | Every model in every arm |
| Secondary | `training_side_oof_selected` (metric `positive_f1`) | per run | Every model with stored OOF predictions |

The primary threshold is fixed in advance and reads no label of any kind. The
secondary is carried because it is already recorded and costs nothing, and it
never replaces the primary. `validation_selected_threshold_used: false`.

The pre-existing fingerprint-arm table used a validation-selected threshold
(for example 0.453333 for `random_forest_combined`). That table is left intact;
the fixed-0.50 re-scoring is a separate file.

### 5.2 Metrics

Primary: **AUROC**. Secondary: AUPRC, positive F1, MCC, balanced accuracy,
precision, recall, Brier score, log loss.

### 5.3 Statistical plan

| Test | Specification |
|---|---|
| DeLong | Placement values, molecule-level paired predictions within one partition |
| Paired bootstrap | 2,000 replicates, seed 0, **scaffold groups** as units |
| Group-aware Wilcoxon | Signed-rank over per-scaffold-group differences; qualifying groups need ≥2 members and both classes; minimum 5 groups; `zero_method="zsplit"` |
| Multiple testing | Holm-Bonferroni, **within family only** |
| Equivalence bound | \|d\| < 0.01 |

**`group_aware_qualifying_groups` = 98 on every row** of the corrected table.
The uncorrected artefact reported 1,182 — the total partition group count.

### 5.4 Novelty

`novelty(x) = 1 − max Tanimoto similarity to the TRAINING set`. The stored
column is a **dissimilarity**. Bands: `familiar ≤ 0.4 < intermediate ≤ 0.6 <
novel`. Direction verified: recomputed from the 7,790 training SMILES, maximum
absolute deviation **0.0**, correlation −1.0 with similarity.

| Band | n | Positives | Positive rate | Scaffold groups |
|---|---:|---:|---:|---:|
| familiar | 1,416 | 710 | 0.5014 | 771 |
| intermediate | 458 | 236 | 0.5153 | 286 |
| novel | 291 | 95 | 0.3265 | 218 |
| all | 2,165 | 1,041 | 0.4808 | 1,182 |

**5** groups span familiar *and* novel; **90** span more than one band (so the
per-band group counts sum to 1,275 against a partition total of 1,182). Both
counts are recorded under unambiguous names in
`BAND_SPANNING_GROUP_COUNTS_ADDENDUM.json`.

Group convention: acyclic molecules share one `__acyclic__` sentinel group.

### 5.5 Pre-registered primary rows

Selected on training-side pooled scaffold-grouped OOF AUROC, before the test
partition was opened.

| | Key | Pooled OOF AUROC | n |
|---|---|---:|---:|
| Classical | `classical\|smiles_bert_cls_768d\|lightgbm` | 0.7433045 | 7,790 |
| Quantum | `quantum\|sigmoid\|smiles_bert_anova_4d\|20261203` | 0.6626984 | 7,790 |

**No single quantum configuration is named primary across representations.** On
training-side evidence the sigmoid readout's `anova_4d` and `anova_8d` differ by
a mean of −0.00008 AUROC with a standard deviation of 0.011343 across three
seeds — far inside the spread. Both are reported on test; naming one would be a
selection the evidence does not support.

---

## 6. The reproduction gate

Every one of the 36 models was refitted on the training rows only and its
validation predictions compared with the committed ones.

| | |
|---|---:|
| Models checked | 36 |
| Models reproduced | **36** |
| Tolerance | 1e-09 |
| Maximum absolute deviation | **1.1102230246251565e-16** |

`refit_reproduces_recorded_validation: true` on all 36 rows of `TEST_METRICS.csv`.
The fingerprint arm's fixed-threshold re-scoring carries
`auroc_recomputed_deviation: 0.0` and `reproduces_committed_table: True` on all
seven rows.

Independent re-verification (`TEST_RESULTS_VERIFICATION.json`): 18 of 18 frozen
checksums match; all 36 confusion matrices sum to 2,165; all thresholds are
0.50; classical maximum deviation 8.88e-16; quantum 1.11e-16.

---

## 7. Frozen artefact inventory (SHA-256)

### 7.1 Data

| Path | SHA-256 | Bytes |
|---|---|---:|
| `data/raw/herg_karim.csv` | `554f5f6d…106d8` | 871,628 |
| `data/processed/herg_karim.csv` | `33d946db…1f32c` | 1,675,272 |
| `data/splits/herg_karim_scaffold.json` | `9445819e…35ba3` | 532,785 |

### 7.2 Protocol and manifests

| Path | SHA-256 | Bytes |
|---|---|---:|
| `frozen_test_protocol/FROZEN_TEST_PROTOCOL.json` | `885aea79…4638` | 14,475 |
| `final_test/TEST_MANIFEST.json` | `41f605ff…df2a` | 17,716 |
| `final_test/TEST_EMBEDDING_MANIFEST.json` | — (see note) | — |
| `SMILES_BERT_MODEL_SELECTION.json` | `9acdae7d…3160` | 5,329 |
| `SMILES_BERT_CLASSICAL_MANIFEST_full.json` | — | — |
| `SMILES_BERT_QUANTUM_MANIFEST_full.json` | `f0c0f4df…edb7` | 5,841 |
| `SMILES_BERT_CLASSICAL_RESULTS_full.csv` | `e2c0b852…5473` | 16,317 |
| `SMILES_BERT_QUANTUM_RESULTS_full_sigmoid.csv` | `0ab10d93…130a` | 6,407 |

### 7.3 Frozen-test results

| Path | SHA-256 | Bytes |
|---|---|---:|
| `final_test/TEST_METRICS.csv` | `fa3e1f6a…318e` | 26,725 |
| `final_test/TEST_PREDICTIONS_classical.csv` | `480e4e05…92b8` | 10,288,268 |
| `final_test/TEST_PREDICTIONS_quantum.csv` | `09d3d6af…0485` | 6,365,081 |
| `final_test/TEST_CONFUSION_MATRICES.csv` | `5dc94de9…8c1` | 4,643 |
| `final_test/TEST_NOVELTY_STRATIFIED.csv` | `13415f2a…196d` | 60,225 |
| `final_test/TEST_METRICS_fingerprint_arm_fixed050.csv` | `28b9832d…51b3` | 4,866 |
| `final_test/TEST_NOVELTY_BANDS_fingerprint_arm_fixed050.csv` | `3a10aeea…69fb` | 2,585 |

### 7.4 Corrected statistics (the Phase 2.2 new namespace)

| Path | SHA-256 | Bytes |
|---|---|---:|
| `statistics_corrected_v2/TEST_PAIRED_COMPARISONS_corrected.csv` | `aa402872…cb10` | 56,417 |
| `statistics_corrected_v2/TEST_PAIRED_FAMILY_SUMMARY_corrected.csv` | `708cc723…6b20` | 1,048 |
| `statistics_corrected_v2/TEST_PAIRED_STATISTICS_MANIFEST_corrected.json` | `871af1b1…2e287` | 5,776 |

The uncorrected `statistics/TEST_PAIRED_COMPARISONS.csv` is **preserved
untouched**. It is not reused: its bootstrap resampled molecules rather than
scaffold groups.

### 7.5 Verification artefacts

| Path | SHA-256 | Bytes |
|---|---|---:|
| `novelty_independent_verification/NOVELTY_DEGRADATION_REPORT.json` | `1e946358…1168` | 14,043 |
| `novelty_independent_verification/BAND_SPANNING_GROUP_COUNTS_ADDENDUM.json` | `b2eec050…a8c8` | 2,357 |
| `novelty_independent_verification/NOVELTY_BAND_GEOMETRY_all_partitions.csv` | `3f60d4fc…d516` | 1,289 |
| `methodology_audit/TEST_RESULTS_VERIFICATION.json` | `dbb457a0…4ab` | 31,037 |
| `methodology_audit/REDUCTION_CV_LEAKAGE_AUDIT_full.json` | `6a8f2e2a…3673` | 20,772 |
| `fold_cv_independent_verification/FOLD_CV_INDEPENDENT_VERIFICATION.json` | `4af00163…9d0` | 27,016 |
| `fold_cv_independent_verification/CORRECTED_ENDPOINT_SELECTION.csv` | `98a360f5…6eb2` | 2,097 |
| `fold_cv_independent_verification/PERTURBATION_NON_VACUITY_CONTROL.json` | `0b8346cf…e42` | 11,998 |
| `fold_cv_independent_verification/UNREDUCED_ARM_DTYPE_ADDENDUM.json` | `c31dce86…a3c57` | 2,693 |

### 7.6 Publication-benchmark track

| Path | SHA-256 | Bytes |
|---|---|---:|
| `quantum_kernel/QUANTUM_KERNEL_BENCHMARK.csv` | `b2a166ac…a724` | 125,138 |
| `quantum_kernel/quantum_kernel_fold_metrics.csv` | `6a08825c…2f5d2` | 382,459 |
| `quantum_kernel/quantum_kernel_manifest.json` | `5ae447ea…85ff` | 2,167 |
| `classical/CLASSICAL_BENCHMARK_SUMMARY.csv` | `0685add0…b717` | 5,679 |
| `statistics/PARTITION_STABILITY.csv` | `10971e4c…561c` | 1,315 |
| `split_audit/split_pairwise_independence.csv` | `30460cde…98a6` | 910 |
| `external_validation/EXTERNAL_OVERLAP_SUMMARY.json` | `da83767e…2f75` | 5,869 |
| `external_validation/EXTERNAL_OVERLAP_AUDIT.csv` | `7e1663c7…e724` | 91,341 |
| `results/reports/herg_karim/advanced_analysis_inputs.csv` | `549970bc…8446` | 11,374,616 |

**Absent from disk:** `quantum_kernel/quantum_kernel_oof_predictions.csv`. The
benchmark script writes it, but it is not present. Any claim requiring
molecule-level kernel predictions cannot be checked.

### 7.7 Model checkpoints

84 `.npz` files under `results/smiles_bert_hybrid/checkpoints/`, 3,080,770 bytes
in total, all git-ignored (`.gitignore:76`). **These are prediction archives,
not serialised estimators.**

| Family | Count | Contents |
|---|---:|---|
| classical | 48 (24 `full__`, 24 `pilot__`) | `probabilities` (869), `oof` (7,790 or 512), `fit_seconds` |
| quantum | 36 (12 `full__`, 24 `pilot__`) | `probabilities` (869), `oof` (7,790 or 512), `metadata` (JSON: config, row, fold records, training history) |

The checkpoints are git-ignored, so a clean checkout reproduces the models by
re-running the training scripts rather than by loading them.

---

## 8. Environment

| | Version |
|---|---|
| Python | 3.11.9 |
| OS | Windows 11 Home Single Language, build 10.0.26200 |
| CPU | 11th Gen Intel Core i5-11400H @ 2.70 GHz, 6 cores / 12 threads |
| RAM | 16,867,045,376 bytes (15.7 GiB) |
| numpy | 1.26.4 |
| pandas | 2.2.3 |
| scikit-learn | 1.9.1 |
| scipy | 1.17.1 |
| lightgbm | 4.6.0 |
| matplotlib | 3.11.2 |
| joblib | 1.6.0 |
| pyarrow | 19.0.1 |
| PyYAML | 6.0.3 |
| PyTDC | 0.4.1 |
| pytest | 9.1.1 |
| pennylane | 0.45.1 |
| rdkit | **2022.09.5** (see §8.1) |
| torch / transformers | absent from `.venv` by design; present in `.venv-smilesbert` (2.5.1+cpu / 4.46.3) |
| qiskit | absent (2 tests skip) |
| GPU | none — every circuit ran on a classical simulator |

### 8.1 The committed requirements do not match the installed environment

This is gap-analysis item B7 and it is recorded here as a fact, not fixed.

| Package | `requirements.txt` | Installed in `.venv` |
|---|---|---|
| numpy | 2.4.6 | **1.26.4** |
| pandas | 3.1.0 | **2.2.3** |
| rdkit | 2026.9.1 | **2022.09.5** |

The rdkit case is a metadata artefact: `importlib.metadata.version('rdkit')`
reports 2026.9.1 while `rdkit.__version__` and `rdkit.rdBase.rdkitVersion` both
report 2022.09.5. The functional version is 2022.09.5.

`requirements-quantum.txt` lists qiskit, qiskit-machine-learning and
qiskit-algorithms, none of which are installed; the quantum code uses PennyLane.

**Consequence.** A clean environment built from `requirements.txt` would not
reproduce the measured numbers. Reproduction requires pinning to the installed
versions above. Fixing `requirements.txt` is a documentation change that needs
approval, because altering a dependency pin could change results.

### 8.2 A native environment conflict

Importing RDKit and then executing any `lightning.qubit` circuit segfaults the
interpreter (exit 139; Windows reports the same fault as 0xC0000005 =
3221225477). It reproduces for every gate set, at every qubit count, in either
import order, and at any thread count. It is a native conflict between two
prebuilt libraries, it predates this work, and it cannot be fixed from Python.

`build_feature_map` and `build_projected_feature_map` hard-code
`lightning.qubit`. `tests/test_pennylane_kernel_encoding_default.py` redirects
the device to `default.qubit` for the duration of each test, and
`test_the_lightning_rdkit_conflict_is_still_present_and_documented` runs the
probe in a subprocess so a segfault there cannot take the session down — and so
that the redirect is removed if the conflict is ever fixed. The two devices are
numerically identical for an ideal simulation, and the repository already relies
on that when it runs the state-returning overlap readout on `default.qubit`
because `lightning.qubit` cannot backpropagate it.

**Test suite at freeze:** **369 passed, 2 skipped, 0 failed** (158 s). The two
skips are `qiskit` being absent.

---

## 9. Inherited defects carried into the freeze

Recorded by the frozen protocol; **not** fixed, because fixing them would change
a stored result.

| Defect | Affects | Not affected | Action |
|---|---|---|---|
| `reduction_fitted_outside_folds` | The training-side CV AUROC of every reduced representation, and the quantum ranking made on those numbers. Optimistic by up to 0.0078 mean-fold AUROC. | Validation and test results — both use a projection fitted on training rows only. | The corrected protocol is reported alongside the recorded one. No committed artefact is replaced. Correcting it changed **no** selection on any of five representations. |
| `projection_seed_not_wired_to_run_seed` | The across-seed spread of the quantum arm. `reduced_checksum` and `angle_checksum` are identical across all three seeds within a representation. | Nothing else. | The seed spread is documented as measuring θ and head initialisation only, never the encoding. |
| `reference_states_prepared_with_untrained_theta` | The overlap readout. `select_reference_states` uses `_initial_theta`, so the 16 readout features are similarities against an untrained circuit. | The sigmoid readout. | Documented. With `reuploads = 1` the state is `W(θ)E(x)|0⟩`, so all pairwise inner products are θ-free and re-selecting after training would return the identical features. |
| `pooling_not_reselected_at_full_scale` | The choice of `cls` over `mean` pooling. The full-cohort re-check measured mean 0.7437 ± 0.0155 against cls 0.7208 ± 0.0057. | — | `cls` is retained because it is the pre-registered selection. Changing it now would invalidate every stored embedding. Disclosed, not hidden. |
| `stale_artefact_not_reused` | `results/publication_benchmark_v1/statistics/PAIRED_COMPARISONS.csv` — all 15 rows record `group_count == n_pairs` and a null `group_aware_p_value`, so its bootstrap resampled molecules. | — | Not reused. The Phase 6 statistics were regenerated into `statistics_corrected_v2/`. |

Two further defects are known and **were** fixed before the freeze, because they
were code defects rather than protocol choices:

| Fixed defect | Evidence |
|---|---|
| The summation encoding default (`FeatureMapSpec.name = "hamming"`) | Kernel-vs-Tanimoto Pearson 0.043 → 0.918. Default changed to `projected`; summation maps retained for reproducibility. `tests/test_pennylane_kernel_encoding_default.py` pins both the default and the measured behaviour. |
| An unsound reference-state cache key | Two different reference matrices of the same row count under one token collided; measured fidelity 1.0 where the correct value was 0.235. The key now includes a SHA-256 digest of the matrix content. No stored result was affected — every production call site already passed a distinct token — but the failure was silent. |

---

## 10. Repository state at freeze

**`git status --porcelain`: 30 entries.** 2 modified, 28 untracked.

**Modified (2):**
- `scripts/37_diagnose_quantum_kernel_signal.py` (+30 lines: `projected` default, warnings for summation maps and for `reps ≠ 1` on a projected map)
- `src/qktox/pennylane_kernel.py` (+54/−8: default `projected`, content-digest cache key, `reps`-invariance documented)

**Untracked (28):**
- `frontend/`
- `paper/progress_reports/Quantum_Kernel_Toxicity_Model_Inputs_Prediction_Flow_and_Repository_Audit.pdf`
- `reports/` (this audit's deliverables, including this document)
- `results/smiles_bert_hybrid/final_test/`
- `results/smiles_bert_hybrid/fold_cv_independent_verification/`
- `results/smiles_bert_hybrid/frozen_test_protocol/`
- `results/smiles_bert_hybrid/methodology_audit/`
- `scripts/audit_report_common.py`
- `scripts/generate_model_inputs_audit_pdf.py`
- `scripts/smiles_bert/12_corrected_reduction_cv.py` through `27_band_spanning_addendum.py` (16 scripts)
- `src/qktox/smiles_bert/fold_cv.py`
- `tests/test_pennylane_kernel_encoding_default.py`
- `tests/test_smiles_bert_fold_cv_leakage.py`

**`git ls-files reports/` returns nothing. `git ls-files results/smiles_bert_hybrid/final_test` returns nothing.**

This is gap-analysis item A1 and it is the single most urgent action in the
repository: **the entire frozen-test result set, the corrected statistics, both
verification namespaces and the audit reports would be lost on a clean
checkout.** Committing them requires approval and has not been done.

---

## 11. Reproduction instructions

```bash
# 1. Environment. Do NOT build from requirements.txt — the pins do not match
#    the installed environment (see §8.1). Pin to the versions in §8.
.venv/Scripts/python.exe -m pip install \
    numpy==1.26.4 pandas==2.2.3 scikit-learn==1.9.1 scipy==1.17.1 \
    lightgbm==4.6.0 matplotlib==3.11.2 joblib==1.6.0 pyarrow==19.0.1 \
    PyYAML==6.0.3 rdkit==2022.09.5 pennylane==0.45.1 pytest==9.1.1

# 2. Tests. 369 pass, 2 skip (qiskit absent).
.venv/Scripts/python.exe -m pytest tests/ -q

# 3. Verify the frozen inputs.
#    data/processed/herg_karim.csv     33d946db…
#    data/splits/herg_karim_scaffold.json  9445819e…

# 4. Re-run the SMILES-BERT pipeline in order. The encoder needs .venv-smilesbert.
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/01_audit_inputs.py
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/02_select_encoder.py
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/03_extract_embeddings.py
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/04_analyze_embeddings.py
.venv/Scripts/python.exe         scripts/smiles_bert/05_run_classical.py
.venv/Scripts/python.exe         scripts/smiles_bert/06_run_quantum.py
.venv/Scripts/python.exe         scripts/smiles_bert/07_compare_models.py
.venv/Scripts/python.exe         scripts/smiles_bert/09_select_quantum_config.py
.venv/Scripts/python.exe         scripts/smiles_bert/12_corrected_reduction_cv.py
.venv/Scripts/python.exe         scripts/smiles_bert/13_freeze_test_protocol.py
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/14_embed_test_partition.py
.venv/Scripts/python.exe         scripts/smiles_bert/15_evaluate_frozen_test.py
.venv/Scripts/python.exe         scripts/smiles_bert/16_fingerprint_arm_fixed_threshold.py
.venv/Scripts/python.exe         scripts/smiles_bert/17_novelty_stratified_analysis.py
.venv/Scripts/python.exe         scripts/smiles_bert/18_verify_test_results.py
.venv/Scripts/python.exe         scripts/smiles_bert/19_paired_statistics.py
.venv/Scripts/python.exe         scripts/smiles_bert/21_corrected_paired_statistics.py
.venv/Scripts/python.exe         scripts/smiles_bert/22_verify_fold_cv_independently.py
.venv/Scripts/python.exe         scripts/smiles_bert/23_fold_cv_perturbation_control.py
.venv/Scripts/python.exe         scripts/smiles_bert/25_verify_novelty_analysis.py
.venv/Scripts/python.exe         scripts/smiles_bert/26_novelty_degradation_analysis.py
.venv/Scripts/python.exe         scripts/smiles_bert/27_band_spanning_addendum.py

# 5. The kernel track, a separate protocol at sample_size 512.
.venv/Scripts/python.exe scripts/31_benchmark_quantum_kernel.py
```

**Ordering is not optional.** `13_freeze_test_protocol.py` must run before
`14_embed_test_partition.py`, which must run before `15_evaluate_frozen_test.py`.
The freeze script reads no test label, no test feature and no test novelty value,
and records that fact so a later reader can verify the ordering rather than take
it on trust.

**Determinism.** The test embedding matrix is regenerated deterministically from
the frozen SMILES, the frozen model revision and the recorded pooling method
(`embedding_checksum: 5cf75a21…`, `cache_digest: 9735ebc575427c88`, 68 batches,
110.6 s on CPU). It is not committed.

---

## 12. What was not done

- No file was created, modified, overwritten or deleted outside this document.
- No experiment was run. No model was trained. No configuration was changed.
- No branch was switched, merged, reset or pushed. **No commit was made.**
- No artefact listed in §7 was touched; all checksums were computed read-only.
- No model selection was reopened.
- `requirements.txt` was not corrected (item B7), because changing a dependency
  pin could change results and needs approval.
- The 30 untracked paths were not committed (item A1), because committing needs
  approval.

---
