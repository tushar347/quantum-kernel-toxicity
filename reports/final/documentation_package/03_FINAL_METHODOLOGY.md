# Final Methodology

**Date:** 2026-12-17
**Branch:** `research/smiles-bert-hybrid-pipeline-2026-12-16` (no switch, no merge, no push)
**Freeze ID:** `qk-tox-final-freeze-2026-12-17`
**Head commit at freeze:** `e47df3ff6b2f8708e1b3c2b8f8c2cc05843a9503`

**Purpose.** This document contains enough information to re-implement the
study from scratch. It describes what was done, in what order, with which
parameters. It reports **no results** — every number it produces appears in
`05_MODEL_COMPARISON_TABLES.md`, `06_INDEPENDENT_TEST_EVALUATION.md`,
`07_NOVELTY_ANALYSIS.md` or `08_STATISTICAL_COMPARISON.md`.

**Reading rule.** Every table carries a protocol tag. Results from different
protocols are never placed in the same table, and two numbers in different
tables must never be subtracted. The tags are **[PILOT]**, **[VAL]**, **[CV]**,
**[TEST]** and **[KERNEL]**, defined in `02_FULL_TECHNICAL_RESEARCH_REPORT.md`
§0.

---

## 1. The study design, in one page

| Stage | What happens | Where the decision is made |
|---|---|---|
| 1. Curation | 13,445 raw records → 10,824 curated molecules | No decision uses a label beyond the published binary label |
| 2. Splitting | Five Bemis-Murcko scaffold partitions are frozen | Partition geometry only; no model sees a partition |
| 3. Encoding | One frozen SMILES encoder produces 768-d embeddings | Encoder chosen by training-side scaffold-grouped CV |
| 4. Reduction | Five projections 768 → 4/8/16 fitted on training rows | Fitted on training rows; applied to validation and test by `load` |
| 5. Classical arm | 4 estimators × 6 representations = 24 models | Hyperparameters fixed from prior repository measurements |
| 6. Quantum arm | 2 representations × 2 readouts × 3 seeds = 12 runs | Configuration chosen on training-side OOF AUROC |
| 7. Freeze | The protocol is written to disk before the test set is opened | `FROZEN_TEST_PROTOCOL.json`, 2026-12-16T21:38:05Z |
| 8. Test | 2,165 molecules scored once, at a fixed 0.50 threshold | Nothing; test labels are used for scoring only |
| 9. Statistics | 31 paired comparisons, corrected and independently verified | Nothing; p-values are recomputed, not re-tuned |
| 10. Novelty | Per-band AUROC with scaffold-grouped bootstrap intervals | Nothing |

Two separate quantum protocols exist and they are never combined:

- the **VQC track** — 12 variational runs on the full cohort, evaluated on the
  frozen test partition;
- the **kernel track** — 12 fidelity-kernel feature maps on a 512-molecule
  scaffold-grouped subsample, evaluated by 5-fold inner CV inside the training
  partition.

---

## 2. The dataset

### 2.1 Source

The hERG-Karim benchmark as distributed by TDC as `herg_karim`.

| File | Rows × columns | SHA-256 |
|---|---|---|
| `data/raw/herg_karim.csv` | 13,445 × 3 | `554f5f6db861de0c887c72e267fa5124e732536d1268808eb5095fd7ffc106d8` |
| `data/processed/herg_karim.csv` | 10,824 × 7 | `33d946db181de43fb37cb0c6f64864684587c035b68ef32338e6ce3d5fc1f32c` |
| `data/splits/herg_karim_scaffold.json` | five partitions | `9445819e21204de914fad5252a6a5db8c6c0d83c17e29c455cbed6ce85335ba3` |
| `data/processed/herg_karim_curation_log.csv` | 2,103 × 4 | `806b567977d0de95bb076ac3e40947e3395dbec2de60c46eb2e936100477dedb` |

The raw table has exactly three columns: `Drug_ID`, `Drug` (SMILES), `Y`
(binary label). There is **no IC50 column, no activity value, no unit and no
assay metadata**. The commonly cited rule "IC50 < 10 µM → blocker" therefore
**cannot be verified from the artefacts in this repository**. The labels are
carried through the entire pipeline unchanged, and the rule is recorded as an
open provenance question rather than a confirmed property.

### 2.2 Curation, with the arithmetic

The curation is `scripts/02_curate.py`. The flow is recorded in
`results/publication_benchmark_v1/curation/DATA_CURATION_FLOW.csv` (8 stages).

| Stage | In | Out | Removed | What happens |
|---|---:|---:|---:|---|
| 1 raw records | 13,445 | 13,445 | 0 | Raw TDC table |
| 2 valid structures | 13,445 | 13,445 | 0 | SMILES parse, empty molecule, sanitisation |
| 3 standardised structures | 13,445 | 13,445 | 0 | Normalise, strip salts, uncharge, canonical SMILES, InChIKey. **No row removed; only its representation changes** |
| 4 duplicate audit | 13,445 | 13,445 | 0 | 2,103 parent-identity groups contain more than one raw record |
| 5 parent-identity collapse | 13,445 | 10,824 | **2,621** | Merge repeated parents; exclude conflicting parents |
| 6 label verification | 10,824 | 10,824 | 0 | 83 parent identities (202 raw records) carried both labels and were excluded at stage 5 rather than arbitrarily resolved |
| 7 scaffold assignment | 10,824 | 10,824 | 0 | Bemis-Murcko scaffold; 5,784 distinct; 17 acyclic |
| 8 final curated dataset | 10,824 | 10,824 | 0 | Consumed by every downstream experiment |

**The curation log closes exactly.** `herg_karim_curation_log.csv` has 2,103
rows whose `row` column holds **parent-key strings, not integers**, so it must
be read with `groupby(['action','reason'])['n'].agg(['count','sum'])`, never
cast to `int`:

| action | reason | rows | sum of `n` |
|---|---|---:|---:|
| `merge` | `duplicate_parent` | 2,020 | 4,439 |
| `drop` | `label_conflict` | 83 | 202 |
| **all rows** | | **2,103** | **4,641** |

Net rows removed = (4,439 − 2,020) + 202 = 2,419 + 202 = **2,621**, and
13,445 − 2,621 = **10,824**, matching the curated file exactly. The figure
4,641 is the sum over *all* log rows and is not a merge total; the prose in
`DATA_CURATION_FLOW.csv` stage 5 ("2538 excess rows removed") describes the
merge stage under a different accounting and conflicts are counted separately,
so the two figures must never be added.

### 2.3 The curated table

| Column | Type | Meaning |
|---|---|---|
| `orig_id` | int64 | The **positional index into the raw table**, range 0–13,444, unique 10,824 |
| `smiles` | object | Canonical SMILES used as the model input. Unique 10,824 |
| `inchikey` | object | InChIKey. Unique 10,824 |
| `parent_key` | object | Parent identity. Unique 10,824. **Its first block equals the InChIKey first block for every row** |
| `scaffold` | object | Bemis-Murcko scaffold; 17 NaN |
| `label` | int64 | 0 = non-blocker (5,482), 1 = blocker (5,342). Positive rate 0.493533 |
| `acyclic` | bool | True for the 17 rows with no scaffold |

**Row order is part of the contract.** The curated file ends with
`groupby('parent_key')`, so its row order is alphabetical by parent key. The
frozen split JSON stores **positional indices into this file**, so it must never
be re-sorted, re-indexed or regenerated.

Two rows (indices 355 and 3275) have a curated SMILES that differs from RDKit's
own canonical form. The policy is deliberate: **the curated SMILES is the model
input**; RDKit is used to verify that the molecule parses, not to re-clean it.
No salt is stripped and no molecule identity changes.

### 2.4 Scaffolds

5,784 distinct non-null scaffolds. 4,249 are singletons. The largest groups are
`c1ccccc1` (100), a tricyclic amine scaffold (98), `c1ccc(Oc2ccccc2)cc1` (69),
`c1ccc(CCNCCOc2ccccc2)cc1` (35) and a fused diphenyl ring system (30). The 17
acyclic rows have an empty Murcko scaffold and are flagged `acyclic` for
singleton split grouping.

---

## 3. The splits

### 3.1 What a scaffold split is here

`scripts/03_make_splits.py` assigns whole scaffold groups to train, validation
and test, so **no test molecule's Bemis-Murcko core appears in training**. Five
partitions (`scaffold_r0` … `scaffold_r4`) were generated with different seeds.

| Partition | train | validation | test |
|---|---:|---:|---:|
| `scaffold_r0` | 7,790 | 869 | 2,165 |
| `scaffold_r1` | 7,791 | 867 | 2,166 |
| `scaffold_r2` | 7,792 | 867 | 2,165 |
| `scaffold_r3` | 7,790 | 869 | 2,165 |
| `scaffold_r4` | 7,756 | 863 | 2,205 |

`SMILES_BERT_DATA_AUDIT.json` records for every partition: the partitions cover
every row exactly once, and train/validation/test index and scaffold overlaps
are all zero. **`scaffold_r0` is the primary partition**; the other four are used
only for partition-stability and geometry checks.

### 3.2 The five partitions are not five independent replicates

They are five assignments of the **same 5,784 scaffold groups over the same
10,824 molecules**. They measure sensitivity to the scaffold-to-partition
assignment, not generalisation to a different dataset.
`split_pairwise_independence.csv` (10 pairs) shows train-set Jaccard
0.5533–0.5719 (5,551–5,669 shared molecules) and test-set Jaccard 0.1023–0.1250
(402–481 shared molecules), with `same_test_partition: False` on every pair.
Any interval computed across them is **descriptive**.

### 3.3 The split file structure

`data/splits/herg_karim_scaffold.json` has top-level keys `scaffold_r0` …
`scaffold_r4`. Each contains `train`, `val`, `test` and `test_novelty` as lists
of positional integers. **`test_novelty` aligns positionally with `test`** — it
is not a separate partition.

---

## 4. The encoder

### 4.1 Selection

Four candidates were compared on **training-side scaffold-grouped CV only**
(`SMILES_BERT_MODEL_SELECTION.json`, generated 2026-12-16T13:23:50).
`selection_used_validation: false` and `selection_used_test: false`.

| Candidate | Revision | Pooling | Hidden | max_length | Mean CV AUROC | Std | Licence | Verified |
|---|---|---|---:|---:|---:|---:|---|---|
| **ChemBERTa-100M** | `f5c45f44…` | **cls** | 768 | 510 | **0.657185** | 0.045066 | MIT | yes |
| ChemBERTa-100M | `f5c45f44…` | mean | 768 | 510 | 0.565902 | 0.067082 | MIT | yes |
| ChemBERTa-77M | `ed8a5374…` | cls | 384 | 512 | 0.607953 | 0.032492 | undeclared | **no** |
| ChemBERTa-77M | `ed8a5374…` | mean | 384 | 512 | 0.669118 | 0.029956 | undeclared | **no** |

**Selected: `DeepChem/ChemBERTa-100M-MLM`, revision
`f5c45f44d3061f0346888f5c09db17ec1146d29d`, CLS pooling, hidden 768,
max_length 510.**

The selection metric is "mean scaffold-grouped CV AUROC on training rows". The
77M-mean candidate scored marginally higher on that metric, but its licence is
undeclared and unverified, its pretraining corpus is undocumented and its
weights ship as a pickle (`pytorch_model.bin`). A candidate that cannot be
legally redistributed or provenance-checked was not selected; this is recorded
rather than hidden.

**Runtime pilot** (256 molecules, CPU): 100M 13.98 s (18.31 mol/s, 9.85 min
estimated for the full dataset, max batch tokens 91); 77M 0.82 s (311.93 mol/s,
0.58 min, max batch tokens 89).

### 4.2 The five rejected candidates, with reasons

| Candidate | Why rejected |
|---|---|
| `uta-smile/SMILES-BERT` | The original SMILES-BERT (Wang et al. 2019). The official README states the weights "will be uploaded soon"; none have ever been released |
| `JuIm/SMILES_BERT` | No licence, no paper, and a 52,000-token vocabulary implying an English-derived tokenizer |
| `unikei/bert-base-smiles` | BigScience OpenRAIL-M — a use-restricted licence, not a permissive one |
| `nepp1d0/Bert-pretrained-smilesBindingDB` | No model card, no licence, no stated pretraining corpus |
| `Shoriful025/chemical_structure_smiles_bert` | Apache-2.0, but the repository contains no weights at all |

### 4.3 Encoder properties

`RobertaForMaskedLM` (RoBERTa encoder, 12 layers, 12 heads,
`max_position_embeddings` 512, vocabulary 7,924),
`RobertaTokenizerFast` byte-level BPE, special tokens
`('<s>','</s>','<pad>','<mask>','<unk>')`. **The tokenisation is not
character-level.** Pretraining corpus: a subset of 100M molecules from ZINC20
(Chithrananda, Grand & Ramsundar, arXiv:2010.09885). `trust_remote_code_required:
False`.

**The encoder is frozen throughout.** `frozen_encoder: true`,
`gradient_enabled: false`. No fine-tuning was performed. This is a deliberate
scope boundary, not an omission, and it is the single largest thing a follow-up
study would change.

### 4.4 Embedding extraction

| Partition | Rows | Checksum |
|---|---:|---|
| Training | 7,790 | `b905b039aa093176ed7335f3b3e61fe6d86ceda8247ff6f339a7f786333b8308` |
| Validation | 869 | `3489fcce8b3e2c2488f247cbfad69442c304bb8ceb9ca1f099fc895bd35556d5` |
| Test | 2,165 | `5cf75a210f21e938e7fe7d620486353b489c4f67ab90eef50040e2a50486d4ca` |

The test embedding was produced by `14_embed_test_partition.py` in 68 batches
of 32 on CPU in 110.57 s, cache digest `9735ebc575427c88`, with
`train_id_overlap: 0` and `validation_id_overlap: 0`. That script loaded the
test **SMILES only** — `test_labels_loaded: false`,
`test_novelty_loaded: false`, `test_fingerprints_loaded: false`,
`test_descriptors_loaded: false` — so the embedding cannot depend on the answer.

The embedding matrices themselves are not committed; they are regenerated
deterministically from the frozen SMILES, the frozen revision and the recorded
pooling method.

---

## 5. The five reduced representations

### 5.1 The projections

`SMILES_BERT_FEATURE_ANALYSIS_full.json` (2026-12-16T16:36:08), `random_state:
20261216`, `training_fold: 'full_train'`, `n_train: 7790`,
`original_dimension: 768`, `fitted_on: "training rows only"`.

| Name | Method | Dim | Selected indices | Angle scale | Angle factor | Explained variance | Train reduced mean AUROC ± std |
|---|---|---:|---|---:|---:|---:|---|
| `pca_4d` | PCA | 4 | — | π/2 | 0.061639145860486126 | 0.412449 | 0.657342 ± 0.018116 |
| `pca_8d` | PCA | 8 | — | π/2 | 0.061639145860486126 | 0.558571 | 0.670499 ± 0.010816 |
| `anova_4d` | ANOVA | 4 | [117, 194, 394, 723] | π/2 | 0.3730011374115541 | — | 0.662748 ± 0.016928 |
| `anova_8d` | ANOVA | 8 | [117, 132, 194, 216, 330, 392, 394, 723] | π/2 | 0.3730011374115541 | — | 0.669129 ± 0.012448 |
| `pca_16d` | PCA | 16 | — | — | 1.0 | 0.700343 | 0.680913 ± 0.007536 |

PCA explained-variance ratios for `pca_4d`: 0.179529, 0.096339, 0.083417,
0.053164.

The ANOVA `f_scores` recorded for `anova_4d` are 11.295, 5.897, 15.238 and
247.894 — one selected dimension dominates the univariate ranking, which is
worth knowing when reading an ANOVA result.

`pca_16d` has `angles: null` and `purpose: "classical comparison point only;
not fed to the circuit"`.

### 5.2 The angle map

```
angle = reduced * angle_factor
```

`angle_factor` is a **single global scalar fitted on the training rows**, so the
circuit receives the classical arm's geometry expressed in radians. The
quantum manifest records `angle_is_bijection_of_reduced: true` and
`angle_residual: 0.0` for both ANOVA representations, with
`angle_factor_max_deviation: 5.55e-17`.

| Representation | Train angle min | Train angle max | Train angle std | Validation angle max | Exceeds scale? |
|---|---:|---:|---:|---:|---|
| `pca_4d` | −1.301659 | 1.570796 | 0.548520 | 1.649419 | **yes** |
| `pca_8d` | −1.397245 | 1.570796 | 0.451369 | 1.649419 | **yes** |
| `anova_4d` | −1.372704 | 1.570796 | 0.373001 | 1.271614 | no |
| `anova_8d` | −1.384486 | 1.570796 | 0.373001 | 1.551125 | no |

**Validation rows outside the training range keep their true angle; they are
not clipped**, because clipping would discard information the classical arm
receives. The asymmetry between the PCA and ANOVA rows on this point is a real
difference in the inputs the two arms saw and is not hidden.

### 5.3 How the projections reach the test set

The committed full-training projections are **applied to the test embeddings by
`load`, never by refit**. The freeze records the reason: a refit would produce
a different projection than the one the validation experiment used, so the test
number would no longer describe the same model.

Each reduced matrix is stored as
`results/smiles_bert_hybrid/features/full_<name>.npz` with arrays `train`
(7,790 × d), `validation` (869 × d), `train_angles`, `validation_angles`,
`train_mol_id`, `validation_mol_id`, `train_y`, `validation_y`, alongside a
`<name>_projection.json` recording `method`, `n_components`, `scale`,
`angle_scale`, `random_state`, `training_fold`, `n_train`, `input_dim`,
`reduced_dim`, `mean`, `scale_values`, `components`, `explained_variance_ratio`,
`selected_indices`, `f_scores`, `angle_factor` and `metadata`.

---

## 6. The classical arm

### 6.1 Configuration

24 runs = 6 representations × 4 estimators, all `random_state = 20261216`,
`src/qktox/smiles_bert/classical.py`.

| Estimator | Frozen hyperparameters |
|---|---|
| `logistic_regression` | C=1.0, `class_weight="balanced"`, solver `lbfgs`, `max_iter=2000`, tol 1e-4, `StandardScaler` in-pipeline |
| `random_forest` | `n_estimators=300`, `min_samples_leaf=2`, `min_samples_split=2`, `max_features="sqrt"`, `class_weight="balanced_subsample"`, criterion gini, `n_jobs=1` |
| `lightgbm` | `n_estimators=300`, `learning_rate=0.03`, `num_leaves=31`, `min_child_samples=20`, `class_weight="balanced"`, `objective="binary"`, `deterministic=True`, `force_col_wise=True`, `verbosity=-1`, `n_jobs=1` |
| `mlp` | `hidden_layer_sizes=(128,)`, activation relu, solver adam, `learning_rate_init=1e-3`, `alpha=1e-3`, `max_iter=400`, `early_stopping=True`, `validation_fraction=0.1`, `n_iter_no_change=20`, `StandardScaler` in-pipeline |

### 6.2 Why the grid is small

`make_estimator`'s docstring records the reasoning, and it matters for reading
the results honestly: **the purpose is a matched comparison against a four-qubit
circuit, not a classical hyperparameter search.** The values come from what this
repository's own classical grid work already measured on this dataset —
`min_samples_leaf` was the dominant axis and `n_estimators` saturated at 300.
Logistic regression uses the L2 `lbfgs` path; the repository's `liblinear` L1
tolerance finding (tol 1e-2 is both faster and better than 1e-4) **applies only
to the L1 path and is not used here.**

A reader must therefore not interpret the classical arm as a tuned state-of-the-art
baseline. It is a *fair* baseline — the same information, the same folds, the
same threshold — not an *optimal* one. The stronger baseline in this study is
the fingerprint arm (§7).

### 6.3 The two feature regimes

`classical.py` defines two regimes that must never be conflated:

- **`full`** — the unreduced 768-d embedding. This is what a SMILES-BERT
  classical baseline actually looks like, and the number to compare against the
  ECFP4 + RDKit reference.
- **`reduced`** — the *exact same* 4-D or 8-D matrix handed to the quantum
  circuit. The classical model receives no information the circuit does not
  receive.

A model fitted on `full` features and a model fitted on `reduced` features are
different experiments and always appear in different rows.

`fit_classical` casts to `float64` before fitting and `oof_probabilities` raises
if any NaN remains in the out-of-fold vector. The `float64` cast is the cause of
the one non-zero verification delta documented in §11.3.

---

## 7. The fingerprint arm

A separate, pre-existing arm that is **not** part of the SMILES-BERT pipeline and
was produced on a different date and at a different git commit.

`results/classical_baselines/herg_karim/full/experiment_manifest.json`, generated
2026-11-05T00:37:10Z, `git_commit 3587bec36ad53a65c629300df8272f006d1e96d2`.
Runtime versions: joblib 1.6.0, lightgbm 4.6.0, matplotlib 3.11.2, numpy 1.26.4,
pandas 2.2.3, python 3.11.9, rdkit 2022.09.5, scikit-learn 1.9.1, scipy 1.17.1.

### 7.1 Representations

`src/qktox/baselines.py` defines the mapping:

| Model | Representations |
|---|---|
| `lightgbm` | descriptors, fingerprints, combined |
| `random_forest` | descriptors, fingerprints, combined |
| `tanimoto_svm` | fingerprints only |

`_feature_matrix` returns `data.descriptors`, `data.fingerprints`, or
`np.concatenate((data.fingerprints, data.descriptors), axis=1)`.
`_feature_names` prefixes fingerprint columns `ecfp4_{bit_index:04d}`.

### 7.2 Selection protocol

`configs/classical_baselines.yaml`: `seed: 42`, `n_jobs: 4`,
`tuning.selection_metric: validation_auroc`,
`tuning.decision_threshold_metric: validation_balanced_accuracy`; 4 forest
candidates, 4 LightGBM candidates, Tanimoto-SVM `c_values`
[0.03, 0.1, 0.3, 1.0, 3.0, 10.0] × `class_weights` [null, balanced].
`tuning_budget` is 12 per model family.

Fixed parameters: LightGBM `deterministic=True`, `force_col_wise=True`,
`n_jobs=4`, objective binary. Random forest `bootstrap=True`,
`class_weight="balanced"`, `n_jobs=4`. Tanimoto-SVM `cache_size_mib=512`,
`calibration_folds=5`, `calibration_logistic_c=1.0`, kernel
`"precomputed Tanimoto"`, `probability_calibration:
"stratified_5fold_oof_margins_and_logistic_regression"`.

`test_set_use: "Final evaluation only; no test metric or label is used for model
selection or threshold choice."`

### 7.3 Selected parameters on `scaffold_r0`

| Model | Representation | Selected parameters |
|---|---|---|
| `lightgbm_descriptors` | descriptors | learning_rate 0.03, min_child_samples 40, n_estimators 500, num_leaves 31, reg_lambda 5.0 |
| `lightgbm_fingerprints` | fingerprints | learning_rate 0.05, min_child_samples 20, n_estimators 300, num_leaves 31, reg_lambda 1.0 |
| `lightgbm_combined` | combined | same as fingerprints |
| `random_forest_descriptors` | descriptors | max_features sqrt, min_samples_leaf 2, n_estimators 300 |
| `random_forest_fingerprints` | fingerprints | max_features sqrt, min_samples_leaf 1, n_estimators 300 |
| `random_forest_combined` | combined | same as fingerprints |
| `tanimoto_svm_fingerprints` | fingerprints | C 10.0, class_weight balanced |

### 7.4 The threshold difference

This arm selected its decision threshold on the **validation** partition
(`validation_balanced_accuracy`), for example 0.453333 for
`random_forest_combined`. The frozen protocol's primary threshold is 0.50 for
every model in every arm. Both are reported: the committed table is left intact
and a fixed-0.50 re-scoring was written to a **separate file**
(`TEST_METRICS_fingerprint_arm_fixed050.csv`). Threshold-free metrics are
identical between the two files by construction; only the threshold-dependent
ones move.

---

## 8. The quantum arm (VQC)

### 8.1 The circuit

`src/qktox/pennylane_vqc.py` — `VQCSpec`, a frozen dataclass. The
configuration used by the SMILES-BERT pipeline is built by
`src/qktox/smiles_bert/quantum.py::build_spec`.

| Property | Value |
|---|---|
| Qubits | 4 |
| Layers | 2 |
| Reuploads | 1 |
| Encoding | `multi_projected` |
| Projections per qubit | 4 |
| Gate | `RY` |
| Entanglement | `linear` |
| Optimiser | adam |
| Learning rate | 0.1 |
| Epochs | 40 |
| Patience | 12 |
| Batch size | full (`null`) |
| Device | `default.qubit` |
| `readout_regularisation` | 0.0 |
| `extra_observables` | True |
| Seeds | 20261201, 20261202, 20261203 |
| Circuit parameters | 8 |

| Readout | Readout features | Total trainable parameters |
|---|---:|---:|
| `sigmoid` | 7 | 16 (8 circuit + 8 head) |
| `overlap` | 16 | 25 (8 circuit + 17 head) |

`ENCODINGS = ("multi_projected", "angle")` and `READOUTS = ("overlap",
"sigmoid")` are the only values `build_spec` accepts for this pipeline. The
`angle` encoding is legitimate here in a way it was not for a 2,048-bit
fingerprint: with `d` reduced features and `d` qubits, each qubit receives
exactly one feature, so no summation collapse can occur.

`label()` is
`q{qubits}_l{layers}_r{reuploads}_{encoding}_{gate}_{entanglement}_{readout}_{optimiser}_lr{lr:g}_reg{reg:g}_s{seed}`
plus `_p{projections_per_qubit}` when the encoding is `multi_projected`.

### 8.2 Why four projections per qubit

The `projections_per_qubit` docstring records the measurement that forced the
change. With a **single** projection per qubit, the observable vector collapsed:
per-coordinate AUROC 0.45–0.53, observable spread 0.031, logit standard
deviation 0.029, and the training loss **floored at ln(2) = 0.6931 for every
learning rate and every qubit count**. With four projections per qubit the
observable spread rises to 0.120, the logit standard deviation to 0.524, the
loss drops to 0.667 and the AUROC reaches 0.634.

This is a base-rate collapse, not a hyperparameter problem. Any VQC result
produced before this fix is measuring the collapse.

### 8.3 Device choice

`default.qubit` and `lightning.qubit` are numerically identical for an ideal
simulation but not equally fast: on this four-qubit circuit, a 409-molecule
PauliZ batch takes **2.05 s on `lightning.qubit` against 0.009 s on
`default.qubit`**, and the gradient evaluation 2.06 s against 0.018 s. The
device is therefore a configurable field defaulting to `default.qubit`, which
is what makes the experiment affordable inside its budget.

Separately, `lightning.qubit` cannot backpropagate a state-returning QNode, so
the overlap readout's QNode is forced onto `default.qubit` with
`diff_method="backprop"` regardless of the spec's device field.

### 8.4 The two readouts

- **`sigmoid`** — a classical linear head maps the PauliZ observable vector to a
  logit; a sigmoid maps the logit to a probability. 7 features, 16 total
  parameters.
- **`overlap`** — squared fidelities against reference states prepared from
  **training molecules only**. 16 features, 25 total parameters.

Both readouts are run because the better readout reversed between inputs on
training-side evidence and the choice was not pre-registered.

### 8.5 The verification gates

Recorded in `SMILES_BERT_QUANTUM_MANIFEST_full.json` at `n_rows = 16`,
`epsilon = 0.001`:

| Representation | Loss at init | Max \|∂θ\| | θ params with non-zero gradient | Max \|∂head\| | Bias gradient | All parameters receive gradient |
|---|---:|---:|---:|---:|---:|---|
| `anova_4d` | 0.678215 | 0.007021 | 8 of 8 | 0.130197 | −0.165944 | **true** |
| `anova_8d` | 0.679577 | 0.006087 | 8 of 8 | 0.137245 | −0.166546 | **true** |

Input sensitivity — per-dimension maximum absolute change in the circuit output
when that input dimension is perturbed by ε:

| Representation | Dim 1 | Dim 2 | Dim 3 | Dim 4 | All dimensions influence the circuit |
|---|---:|---:|---:|---:|---|
| `anova_4d` | 0.000828 | 0.000381 | 0.000937 | 0.000391 | **true** |
| `anova_8d` | 0.000574 | 0.000253 | 0.000676 | 0.000254 | **true** |

Minimum over all dimensions: 0.000381. No dimension is dead.

### 8.6 The budget review

`SMILES_BERT_QUANTUM_BUDGET_REVIEW_full.json` (2026-12-16T16:52:34). The pilot
grid was 4 representations × 3 seeds × 2 readouts = 24 runs at epoch budget 40,
patience 12, with `test_partition_loaded: false` and
`validation_used_for_selection: false`.

Measured epoch cost (one warm-up epoch discarded, then three timed, at
n_train 7,790): overlap/anova_4d 0.573 s, overlap/anova_8d 0.585 s,
sigmoid/anova_4d 0.592 s, sigmoid/anova_8d 0.633 s.

Per-seed upper bounds 68.79 / 70.21 / 71.00 / 75.94 s; total upper bound
857.82 s = **14.30 min against a 120-minute budget**. `within_budget: true`.

**The selected plan** kept the epoch budget at 40 because the pilot's inner
folds chose a best epoch with median 8–22; ran both readouts because the better
one reversed between inputs; and chose the two ANOVA representations because
they rank first and second for sigmoid and first and third for overlap, and
because the degenerate pilot runs (MCC exactly 0) were all on `anova_4d` with
overlap — *"which is exactly the failure the full cohort needs to test rather
than avoid."*

### 8.7 Quantum configuration selection

The selection metric is **pooled scaffold-grouped out-of-fold AUROC on training
rows**, 3 folds, seed 20261216. It must not use validation, because the
validation partition is a reporting partition and using it for selection would
turn it into a training partition.

Training-side ranking of the pilot grid (mean ± std over 3 seeds):

| Readout | Representation | Pooled OOF AUROC |
|---|---|---:|
| sigmoid | anova_4d | 0.639809 ± 0.009465 |
| sigmoid | anova_8d | 0.639381 ± 0.003094 |
| overlap | anova_8d | 0.608545 ± 0.003483 |
| sigmoid | pca_4d | 0.591083 ± 0.012760 |
| sigmoid | pca_8d | 0.583261 ± 0.015198 |
| overlap | pca_4d | 0.571181 ± 0.014500 |
| overlap | anova_4d | 0.560685 ± 0.013160 (3 degenerate runs, MCC exactly 0) |
| overlap | pca_8d | 0.539755 ± 0.003173 |

---

## 9. The quantum kernel track

A **separate protocol**, and the two must never be merged into one table.

`results/publication_benchmark_v1/quantum_kernel/quantum_kernel_manifest.json`,
`status: "completed"`, `completed_at_utc: 2026-12-13T09:56:05Z`.

| Property | Value |
|---|---|
| Dataset | `herg_karim` |
| Splits | all five partitions |
| Sample size | **512** (not the full cohort) |
| Folds | 5, scaffold-grouped |
| Seed | 42 |
| `C` values, quantum | 0.1, 1.0, 10.0, 100.0 |
| `C` values, classical | **1.0 only** |
| Features | ECFP4 from the paper-replication archive |

`protocol`: "Five-fold scaffold-grouped inner CV inside the frozen training
partition only. No validation or test labels are read. The decision threshold is
fixed at 0.50. Classical RBF and Tanimoto kernels are evaluated on exactly the
same molecules so that the comparison is paired."

`label_access_policy`: "Only row positions belonging to the current frozen split
train partition are parsed. Frozen validation/test labels are not requested."

**Sampling.** `scripts/31_benchmark_quantum_kernel.py` draws
`rng = np.random.default_rng(args.seed + int(split_name[-1]))`, sets
`sample_size = min(args.sample_size, len(train_positions))` and takes
`sampled = np.sort(rng.choice(train_positions, size=sample_size,
replace=False))`.

**The asymmetry is a real limitation.** The quantum rows received four values of
`C`; the classical rows received one. Any comparison that reads a quantum row's
best-`C` figure against a classical row's single-`C` figure is comparing
different amounts of tuning effort.

### 9.1 The twelve feature maps

| # | Name | Qubits | Reps | Entanglement |
|---:|---|---:|---:|---|
| 1 | `hamming` | 4 | 1 | linear |
| 2 | `hamming` | 4 | 2 | linear |
| 3 | `hamming` | 4 | 1 | ring |
| 4 | `angle` | 4 | 1 | linear |
| 5 | `angle` | 4 | 2 | linear |
| 6 | `zz` | 4 | 1 | linear |
| 7 | `hamming` | 6 | 1 | linear |
| 8 | `hamming` | 8 | 1 | linear |
| 9 | `projected` | 8 | 1 | linear |
| 10 | `projected` | 10 | 1 | linear |
| 11 | `projected` | 12 | 1 | linear |
| 12 | `projected` | 10 | 2 | linear |

### 9.2 Kernel diagnostics

`quantum_kernel_diagnostics.csv` (60 × 18): `split, feature_map, qubits, reps,
entanglement, sample_size, kernel_build_seconds, total_seconds,
symmetry_max_abs_error, diagonal_mean, diagonal_min, diagonal_max,
off_diagonal_mean, min_eigenvalue_gram, min_eigenvalue_centred,
positive_semidefinite, positive_semidefinite_centred, matrix_bytes`.

Every row: `matrix_bytes` 2,097,152; `symmetry_max_abs_error` 0.0; diagonal
mean/min/max 1.0; both PSD flags true. Mean build seconds per map: 69.4–79.9 s
for the summation maps against 6.4–9.8 s for the projected maps.

`zz_q4_r1_linear` has `off_diagonal_mean` 0.712 — every pair of molecules looks
about 71% similar. That is the symptom of the encoding defect in §10.

### 9.3 The encoding diagnostic

`scripts/37_diagnose_quantum_kernel_signal.py` builds a kernel on a diagnostic
sample and reports its correlation with Tanimoto similarity, its kernel-only
AUROC and its SVM AUROC, alongside a **random feature-map control** — a kernel
built from a random projection of the same shape. The control is what makes the
table interpretable: a map whose AUROC is close to its random control has
learned nothing.

This diagnostic is the single most transferable piece of methodology in the
project, and it should be run before anything else is trusted.

---

## 10. The quantum implementation defects, and what was done about each

Full detail in `reports/final/QUANTUM_IMPLEMENTATION_INVESTIGATION.md`. This
section states the methodology consequences only.

### 10.1 The summation-encoding defect (P0, latent — **fixed**)

The original feature map summed the input features belonging to each qubit into
a single rotation angle. Measured directly:

| Map | Input bits that change the fidelity kernel, of 2,048 |
|---|---:|
| `hamming` | 2,048 |
| `angle` | 2,048 |
| **`zz`** | **7** — indices [0, 1, 2, 3, 4, 5, 6] |
| `projected` | 2,048 |

`zz` is not a summation map at all: its entangling layer rotates by
`2.0 * x[left]` for each `left` in the entanglement pairs, and linear
entanglement on eight qubits is `[(0,1), …, (6,7)]`. It reads exactly seven
input features and discards the other 2,041 before the circuit sees them. 200
random fingerprint pairs differing only in bits at index ≥ 8 produced **zero**
state difference in 200 of 200 cases.

For two fingerprints sharing every set bit but one, `hamming`, `angle` and `zz`
all return fidelity **1.000000** — they cannot distinguish the molecules.
`projected` returns **0.807698**. For two molecules sharing no bits, the
summation maps return 0.746–0.961 while `projected` returns **0.000858**. The
mechanism: the per-qubit sums of two sparse vectors are both near zero, so both
rotation angles sit near zero and the fidelity stays high.

**Fix.** `FeatureMapSpec.name` now defaults to `"projected"` instead of
`"hamming"`; the diagnostic script defaults to `projected` and warns when a
summation map is selected or when `projected` is selected with `reps != 1`;
`tests/test_pennylane_kernel_encoding_default.py` pins all of it.

**No stored result was affected**, because all 14 `FeatureMapSpec` constructions
in the repository pass `name` explicitly, so the default was unreachable
in-repo. The summation maps are retained so the historical benchmark rows stay
reproducible.

### 10.2 Reference-state cache key (P0, latent — **fixed**)

The cache key contained the reference matrix's **row count** but not its
contents, so two different reference matrices of the same length collided and
the second call silently received the first call's states. Measured before the
fix: molecule A vs B (one bit apart) fidelity 1.000000, and A vs C (disjoint
bits) fidelity **1.000000**, against the correct value 0.235306.

**Fix.** The key now includes a SHA-256 digest of the reference matrix and its
width. **No stored result was affected** — every production call site already
passes a token unique per reference matrix, verified to reproduce a
cache-bypassed computation to 1e-15.

### 10.3 `reps` cannot move a projected fidelity kernel (P1, affects stored rows)

`projected_q10_r1_linear` and `projected_q10_r2_linear` agree **exactly** on all
18 metric columns across all 20 rows (max absolute difference 0.0; only Brier
and log-loss differ, by 6.5e-07 to 2.3e-06). The circuit has the form
`|ψ(x, reps)⟩ = W(reps) E(x)|0⟩` with `W` a fixed unitary, so

```
|<W ψ(x) | W ψ(x')>|² = |<ψ(x) | ψ(x')>|²
```

because `W` is unitary and cancels. Measured confirmation: prepared states
differ by 0.296 in amplitude, the state Gram matrices differ by 6.7e-16, and the
fidelity kernel matrices by 1.3e-15. The states genuinely differ; the inner
products are preserved exactly.

`hamming` **does** move the kernel under `reps` (max difference 0.0727) because
its extra layers carry input-dependent rotations. The invariance is specific to
`projected`.

**This is a property, not a bug**, and it is not fixable without changing the
circuit and invalidating every stored `projected` row.

**Reporting rule:** a `projected` row with `reps != 1` is the same measurement as
`reps = 1` and must never be presented as a depth comparison. The
`hamming_q4_r2_linear` and `angle_q4_r2_linear` rows **are** genuine depth
comparisons.

### 10.4 Overlap reference states use untrained θ (P1)

The earlier audit said the reference selection was seed-determined. That is
wrong, and the corrected version is stronger. With `reuploads = 1`,

```
<ψ(x_i) | ψ(x_j)> = <0| E(x_i)† W† W E(x_j) |0> = <0| E(x_i)† E(x_j) |0>
```

which does not contain θ. `select_reference_states` ranks molecules by their
inner product with a class centroid, so **the θ argument cannot change the
selection, for any θ**. Verified: θ = +1.0, −1.5, zeros and five random θ in
[−π, π] all return an identical selection, while the states themselves move by
up to 1.22 in amplitude and the centroid-score Spearman correlation with the
baseline is 1.000000 in every case. With `reuploads = 3` the Gram matrix differs
by 0.711, so the boundary of the effect is `reuploads`.

Consequence: the reference **molecules** are a deterministic function of the
training data alone — identical for every seed and every θ. The reference
**states** do differ across seeds (max difference 0.168), because each run
prepares them with its own `reference_theta`. The proposed fix of re-selecting
references with the trained θ **cannot work**: it would return the same 16
molecules.

What remains true is the limitation itself — the readout measures fidelity
between a trained query state and an **untrained** reference state. Recorded in
`FROZEN_TEST_PROTOCOL.json` as
`inherited_defects.reference_states_prepared_with_untrained_theta`.

### 10.5 Overlap readout calibration (P0 — reporting rule, in force)

Measured on the frozen test predictions (n = 2,165 per row), the mean standard
deviation of the predicted probability is **3.1× larger for sigmoid than overlap
on `anova_4d` and 10.1× larger on `anova_8d`**. The overlap readout's features
are squared fidelities in [0, 1] that cluster tightly for a fixed reference
frame, so the head's logits have small variance and the sigmoid output is
compressed. AUROC is rank-based and survives; a metric at a fixed 0.50 cut does
not.

The evidence that this is calibration and not failure: `anova_8d` overlap seed
20261202 has AUROC 0.5875 and MCC 0.0083. An MCC of 0.0083 is indistinguishable
from a coin flip while the AUROC is clearly above chance. The two are not
contradicting each other; the threshold lands arbitrarily relative to a
0.07-wide probability band.

**Reporting rule:** an overlap-readout F1, MCC or balanced accuracy at a fixed
0.50 must never be compared against a sigmoid-readout value at the same
threshold. Compare readouts by AUROC, AUPRC, Brier score or log loss.

### 10.6 Fixed projection seed (P1 — unchanged, needs an unapproved experiment)

`build_state_circuit` calls `multi_projection_matrix(n_features, width)` without
a seed, so the module default 20260913 is used for every run. Measured:
encoding-only states with θ zeroed are **identical** (max abs difference 0.0)
between seeds 20261201 and 20261202, while
`multi_projection_matrix(4, 16, seed=20260913)` and `seed=20260914` differ by
1.61. The `reduced_checksum` and `angle_checksum` are identical across all three
seeds and both readouts.

θ does move the sigmoid observable matrix (0.233 between two seeds), so the
across-seed spread is real — it is simply narrower than the spread of the whole
configuration.

Adding a `projection_seed` field with the current value as its default would
preserve every stored result bit-for-bit, and a five-seed sweep costs about four
minutes. It was **not approved, so it was not run**.

**Interpretation rule:** projection seeds are different initialisations of a
random-feature map, not independent dataset replicates. A spread across them is
the spread of the map, not evidence about the population.

### 10.7 Gradient and input-sensitivity checks (P2 — both correct)

See §8.5. All parameters receive gradient; every input dimension influences the
circuit.

### 10.8 RDKit + `lightning.qubit` segfault (P0, environment — not fixable here)

Importing RDKit and then executing any `lightning.qubit` circuit segfaults the
interpreter (exit 139; Windows reports 0xC0000005 = 3221225477). It reproduces
for every gate set, at every qubit count, in either import order and at any
thread count. It is a native conflict between two prebuilt libraries, it
predates this work, and it cannot be fixed from Python.

`build_feature_map` and `build_projected_feature_map` hard-code
`lightning.qubit`. The test
`tests/test_pennylane_kernel_encoding_default.py` redirects the device to
`default.qubit` for the duration of each test, and
`test_the_lightning_rdkit_conflict_is_still_present_and_documented` runs the
probe in a subprocess so a segfault there cannot take the session down — and so
that the redirect is removed if the conflict is ever fixed.

### 10.9 The two reporting rules this investigation adds

1. An overlap-readout threshold-dependent metric must never be compared with a
   sigmoid-readout one at the same threshold (§10.5).
2. A `projected` row with `reps != 1` is the same measurement as `reps = 1`
   (§10.3).

---

## 11. The corrected fold-specific cross-validation

### 11.1 The defect

`scripts/smiles_bert/04_analyze_embeddings.py` fits the scaler and the PCA or
ANOVA selector **once, on every training row**, and only then runs grouped
cross-validation on the already-reduced matrix. The classifier's own scaler is
refitted per fold, but the reduction is not, so the rows that fitted the reducer
also score it. The resulting training-side estimate is optimistic by
construction.

`src/qktox/smiles_bert/fold_cv.py` provides the missing path. For every fold it
fits a fresh `TrainOnlyProjection` on that fold's **training rows only** — using
that fold's training labels for ANOVA — applies it to both sides, fits the
classifier on the fold's reduced training rows and predicts on the fold's reduced
held-out rows.

The held-out rows never influence the scaler, the components, the ANOVA ranking,
the selected indices or the angle map. **That holds for features and for
labels**: an ANOVA selector fitted on a fold containing a held-out label would
leak the answer even with the features excluded.

The module does not touch the committed full-training projections, the reduced
`.npz` matrices or any recorded result. It is a measurement path, not a
replacement.

### 11.2 The audit

`methodology_audit/REDUCTION_CV_LEAKAGE_AUDIT_full.json`
(2026-12-16T21:32:07). Reference model `logistic_regression` (C 1.0,
class_weight balanced, solver lbfgs, max_iter 2000, StandardScaler refitted per
fold in **both** protocols), 3 folds, seed 20261216,
`folds_identical_across_protocols: true`, `validation_partition_loaded: false`,
`test_partition_loaded: false`, `test_labels_loaded: false`,
`committed_artefacts_modified: false`.

| Representation | Committed mean ± std | Corrected mean ± std | Mean shift | Corrected pooled OOF |
|---|---:|---:|---:|---:|
| `pca_4d` | 0.657342 ± 0.018116 | 0.657399 ± 0.016879 | **+0.000056** | 0.656886 |
| `pca_8d` | 0.670499 ± 0.010816 | 0.668765 ± 0.010844 | −0.001734 | 0.668443 |
| `anova_4d` | 0.662748 ± 0.016928 | 0.654976 ± 0.026879 | **−0.007772** | 0.654497 |
| `anova_8d` | 0.669129 ± 0.012448 | 0.663829 ± 0.015427 | −0.005300 | 0.663499 |
| `pca_16d` | 0.680913 ± 0.007536 | 0.680946 ± 0.007937 | +0.000033 | 0.678965 |

Shift range −0.007772 to +0.000056; mean −0.002943. Pooled-OOF shift range
−0.007752 to +0.000099; mean −0.002733.

**Selection effect.** The recorded order was
[pca_16d, pca_8d, anova_8d, anova_4d, pca_4d]; the corrected order is
[pca_16d, pca_8d, anova_8d, pca_4d, anova_4d]. `recorded_best =
corrected_best = pca_16d`. `order_changed: true` — the bottom two swapped. This
is the classical reference classifier's ranking of the five reduced
representations, not the quantum configuration ranking, and it is reported
because the quantum arm consumes the same matrices.

**Caveat, verbatim:** "Both protocols are training-side estimates. Neither is a
test result and neither may be described as one."

### 11.3 Independent verification

`fold_cv_independent_verification/FOLD_CV_INDEPENDENT_VERIFICATION.json`
(2026-12-17T05:53:49), written by
`scripts/smiles_bert/22_verify_fold_cv_independently.py`.

**Independence, verbatim:** "The reduction is re-implemented here from
scikit-learn primitives and the classifier is rebuilt here. Neither
`qktox.smiles_bert.fold_cv` nor `qktox.smiles_bert.projection` is imported, so
agreement is evidence rather than tautology."

| Check | Result |
|---|---|
| Embedding checksum `b905b039…` matches the audit | true |
| 7,790 rows in split, 7,790 loaded | true |
| Training rows are exactly the split train | true |
| Validation rows in training / test rows in training / test rows in validation | 0 / 0 / 0 |
| Reduction fitted inside each training fold | true |
| Held-out rows cannot move the fold | true |
| Held-out labels cannot move the fold | true |
| Every fold scaffold-disjoint | true |
| Selected indices match the audit | true |
| Max fold / mean fold / pooled OOF absolute delta | **0.0 / 0.0 / 0.0** |
| Tolerance | 1e-09 |
| Audit file modified / committed OOF modified / test partition loaded / test labels loaded / validation loaded | false (all five) |
| Models retrained / selection changed | false / false |

### 11.4 The perturbation non-vacuity control

`PERTURBATION_NON_VACUITY_CONTROL.json` (2026-12-17T05:54:55),
`23_fold_cv_perturbation_control.py`, `offset: 1000.0`, 15 folds tested
(5 representations × 3 folds).

On **every** fold: the held-out arm's scaler mean, scaler scale and reducer
parameters move by **0.0**, and `selected_indices_changed: 0.0`. On **every**
fold, an identical perturbation applied to the **training** arm moves the scaler
mean by 1000.0000000000006 (last bits vary), the scaler scale by ~2.8e-15 to
3.6e-15 and the reducer parameters by ~4.7e-16 to 2.7e-15.

`verdicts`: `held_out_perturbation_never_moves_the_fold: true`,
`training_perturbation_always_moves_the_fold: true`, `test_is_not_vacuous:
true`.

**Interpretation, verbatim:** "The two arms are distinguished on every fold, so
a zero held-out delta is evidence that the reduction is fitted inside the fold
rather than evidence that the test is inert."

### 11.5 The one non-zero delta, and its cause

The unreduced arm's endpoint check reported a recorded 0.7208041150520152
against a recomputed 0.7208841091508437 — a delta of 7.9994e-05. This is
**not** a reproduction failure.

`UNREDUCED_ARM_DTYPE_ADDENDUM.json` (2026-12-17T05:56:07),
`24_fold_cv_verification_addendum.py`, `cache_dtype: "float32"`. The spot check
passed the cached embedding matrix in `float32` while
`qktox.smiles_bert.classical.fit_classical` casts to `float64` before fitting.
`float32` gives 0.7208841091508437 (matching the verification report);
`float64` gives 0.7208041150520152 (matching the recorded value **exactly**).

Conclusions: `float64_reproduces_the_recorded_value_exactly: true`,
`the_unreduced_arm_was_never_affected_by_the_reduction_defect: true`,
`reduced_representations_unaffected: true` — every reduction in the
verification casts to `float64` before fitting, which is why the per-fold and
pooled deltas are exactly zero.

### 11.6 The corrected endpoint table

`fold_cv_independent_verification/CORRECTED_ENDPOINT_SELECTION.csv` (20 × 6):
`representation, model, recorded_pooled_oof_auroc,
corrected_pooled_oof_auroc, shift_corrected_minus_recorded,
used_as_matched_endpoint`. The eight ANOVA rows are the matched endpoints and
shift by −0.003333 to −0.010900; the twelve PCA rows shift by −0.003202 to
+0.006223 and are not matched endpoints.

---

## 12. The evaluation protocol

### 12.1 Thresholds

| | Policy | Threshold | Applies to |
|---|---|---:|---|
| **Primary** | `fixed_0.50` | 0.50 | Every model in every arm |
| Secondary | `training_side_oof_selected`, metric `positive_f1` | per run | Every model with stored OOF predictions |

The primary threshold is fixed in advance and reads no label of any kind. The
secondary is carried because it is already recorded and costs nothing, and it
never replaces the primary. `validation_selected_threshold_used: false`.

### 12.2 Metrics

Primary: **AUROC**. Secondary: AUPRC, positive F1, MCC, balanced accuracy,
precision, recall, Brier score, log loss.

### 12.3 The statistical plan

| Test | Specification |
|---|---|
| DeLong | Placement values (not mid-ranks), molecule-level paired predictions within one partition |
| Paired bootstrap | 2,000 replicates, seed 0, **scaffold groups** as units |
| Group-aware Wilcoxon | Signed-rank over per-scaffold-group differences; qualifying groups need ≥2 members and both classes; minimum 5 groups; `zero_method="zsplit"` |
| Multiple testing | Holm-Bonferroni, **within family only** |
| Equivalence bound | \|d\| < 0.01 |

The DeLong implementation uses **placement values**, not mid-ranks; the two
differ and the repository's test pins the correct one. The bootstrap resamples
**explicit per-molecule groups**, not molecules.

### 12.4 The two corrected reporting defects

`statistics_corrected_v2/TEST_PAIRED_STATISTICS_MANIFEST_corrected.json`
(2026-12-17T05:45:04), `21_corrected_paired_statistics.py`. Both defects are in
**label columns**; neither affects a p-value, an interval or a classification.

**`group_aware_qualifying_groups`.** Stored 1,182; corrected **98**. Cause: the
column was filled from `PairedComparison.group_count`, which `paired_bootstrap`
sets to `len(group_list)` — the number of bootstrap resampling units — rather
than the number of groups passing the "two members and both classes" filter.
Consequence: `group_aware_reported` was gated on `1182 >= 5`, so the "5
qualifying groups" rule was never actually tested. After correction the gate is
`98 >= 5` and still passes, so the reported flag is unchanged.

**`n_scaffold_groups`.** Stored 1,182; `TEST_MANIFEST.json` 1,186; corrected
**1,186**; bootstrap value 1,182. Cause: two conventions for the five acyclic
molecules. `19_paired_statistics.py` folds them into one `__acyclic__` sentinel
group; `qktox.classical_cv.scaffold_group_ids` gives each its own group.
Resolution: the reporting convention is the per-molecule one, because it is what
`TEST_MANIFEST.json` and the fold-CV code already use and because an acyclic
molecule genuinely shares no scaffold with another. The bootstrap's own unit
count is preserved as `n_bootstrap_groups`.

**Why the two conventions cannot change a number.** Every acyclic molecule is
label 0, so under both conventions the acyclic groups fail the "both classes
present" filter and are excluded. The 98 qualifying groups are the same set with
the same members in the same sorted order
(`qualifying_group_sets_identical: true`, `qualifying_group_order_identical:
true`). `max_abs_p_delta_between_conventions: 0.0`.

| | Sentinel per acyclic molecule | Own group per acyclic molecule |
|---|---:|---:|
| Groups | 1,182 | 1,186 |
| Qualifying | 98 | 98 |
| Singleton groups | 856 | 861 |
| One-class multi-member groups | 228 | 227 |

**Independent re-verification.** AUROC, the DeLong p-value and the group-aware
Wilcoxon p-value were recomputed from the stored test predictions; the group
test was recomputed directly from per-group AUROC differences, not through
`paired_bootstrap`, under both conventions. Maximum absolute deltas: AUROC
2.22e-16, DeLong p 9.91e-17, group-aware p 1.11e-16. `classifications_unchanged:
true`, `family_summary_identical: true`. The stored bootstrap intervals are
carried forward unchanged; re-running 2,000 replicates for 31 comparisons would
change nothing that is reported.

**The stale artefact that was not reused.** `results/publication_benchmark_v1/
statistics/PAIRED_COMPARISONS.csv` resampled molecules rather than scaffold
groups. It is preserved untouched and is not cited.

### 12.5 Novelty

```
novelty(x) = 1 − max Tanimoto similarity to the TRAINING set
```

**The stored column is a dissimilarity.** Reading it as a similarity would
invert every band label and every conclusion drawn from them. Verified by
recomputation from the 7,790 training SMILES: maximum absolute deviation **0.0**,
correlation −1.0 with similarity, 6.31 s. Similarity range 0.172414 to 1.0.

Nine test molecules have novelty exactly 0. They are **not** duplicate SMILES —
they are pairs differing by a ring size or a bond placement that the radius-2
Morgan fingerprint cannot distinguish, so their Tanimoto is exactly 1.0 while
their InChIKey, parent key and scaffold all differ. The scaffold split keeps them
apart; the fingerprint does not.

Bands: `familiar ≤ 0.4 < intermediate ≤ 0.6 < novel`. Edge handling: 8 molecules
sit exactly at the familiar edge and 12 at the intermediate edge, and all are
assigned to the lower band. All values lie in the unit interval.

### 12.6 Bootstrap dependence across bands

5 scaffold groups span familiar **and** novel; 71 span familiar and
intermediate; 20 span intermediate and novel; **90 span more than one band**.
Because groups span bands, the band AUROCs are dependent, so the degradation
bootstrap resamples groups over the **whole partition** and recomputes both
bands inside each replicate. Bootstrapping each band separately would understate
the interval.

This is also why the per-band group counts sum to 1,275 against a partition total
of 1,182 — a property of the stratification, not an error. The two counts are
recorded under unambiguous names in `BAND_SPANNING_GROUP_COUNTS_ADDENDUM.json`:
`n_groups_spanning_familiar_and_novel` (5) is the count the degradation
bootstrap depends on; `n_groups_spanning_more_than_one_band` (90) is the count
that explains the column sums.

---

## 13. The pre-registration and the freeze

### 13.1 The pre-registered primary rows

Selected on training-side pooled scaffold-grouped OOF AUROC, **before** the test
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

Training-side quantum means by representation:

| Readout | Representation | Mean pooled OOF ± std |
|---|---|---:|
| overlap | anova_4d | 0.609102 ± 0.029316 |
| overlap | anova_8d | 0.605094 ± 0.014166 |
| sigmoid | anova_4d | 0.653571 ± 0.009394 |
| sigmoid | anova_8d | 0.653650 ± 0.002183 |

### 13.2 The freeze

`frozen_test_protocol/FROZEN_TEST_PROTOCOL.json`, frozen
2026-12-16T21:38:05.885459+00:00 by `13_freeze_test_protocol.py`.

The freeze script read **no test label, no test feature and no test novelty
value**: `test_partition_loaded`, `test_labels_loaded`, `test_features_loaded`,
`test_novelty_loaded` and `validation_used_for_any_decision_here` are all false.
It verified 18 input checksums with `missing_inputs: []`.

`models.classical`: 24 runs, 4 estimators, 6 representations, seed [20261216],
`hyperparameters_changed: false`, with the note "Every recorded run is
evaluated. No run is dropped, re-tuned or replaced, so the test table has exactly
the rows the validation table has."

`models.quantum`: 12 runs, both readouts, both ANOVA representations, 3 seeds,
`hyperparameters_changed: false`.

`inherited_defects` records four entries:
`reduction_fitted_outside_folds`, `projection_seed_not_wired_to_run_seed`,
`reference_states_prepared_with_untrained_theta`,
`pooling_not_reselected_at_full_scale`.

`outputs.namespace` is `results/smiles_bert_hybrid/final_test/` with 7 files and
`no_existing_file_is_overwritten: true`.

The five rules, verbatim:

1. "No test label is used for selection, tuning or threshold choice."
2. "No preprocessing is refitted on the test partition."
3. "No committed artefact is overwritten or deleted."
4. "No validation number is described as a test number."
5. "No git commit, push, merge, reset or branch switch."

### 13.3 The ordering that makes it meaningful

`13_freeze_test_protocol.py` **must** run before `14_embed_test_partition.py`,
which **must** run before `15_evaluate_frozen_test.py`. The freeze script
records that it read no test label, so a later reader can verify the ordering
rather than take it on trust.

---

## 14. The reproduction gate

Every one of the 36 models was refitted on the training rows only and its
validation predictions compared with the committed ones.

| | |
|---|---:|
| Models checked | 36 |
| Models reproduced | **36** |
| Tolerance | 1e-09 |
| Maximum absolute deviation | **1.1102230246251565e-16** |

`refit_reproduces_recorded_validation: true` on all 36 rows of
`TEST_METRICS.csv`. The fingerprint arm's fixed-threshold re-scoring carries
`auroc_recomputed_deviation: 0.0` and `reproduces_committed_table: True` on all
seven rows.

Independent re-verification (`methodology_audit/TEST_RESULTS_VERIFICATION.json`,
`18_verify_test_results.py`, 2026-12-16T22:03:48):

- 18 of 18 frozen input checksums match.
- All 36 confusion matrices sum to 2,165.
- All thresholds are 0.50; `all_fixed_0.50: true`.
- Every model covers the same 2,165 molecules; IDs, labels, scaffolds and SMILES
  were rebuilt from the split.
- The stored decision column is `p >= 0.50`.
- Classical maximum absolute deviation 8.88e-16; quantum 1.11e-16.
- The 5 projections are the committed `full_train` ones, applied by load.
- `test_used_for_selection`, `test_used_for_tuning`, `test_used_for_threshold`,
  `preprocessing_refitted_on_test`, `committed_artefacts_modified` — all false.

---

## 15. What was not done

- No experiment was run, no model was trained and no configuration was changed
  in producing this document.
- No branch was switched, merged, reset or pushed. No commit was made.
- No test label, test prediction or frozen artefact was touched.
- The encoder was not fine-tuned.
- The projection seed was not wired to the run seed.
- The reference states were not re-prepared with trained θ (and §10.4 shows this
  would not change which molecules are selected).
- No hardware quantum device was used; every circuit ran on a classical
  simulator.
