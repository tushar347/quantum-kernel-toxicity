# Full Technical Research Report

**Title:** Quantum machine learning for hERG potassium-channel blockade
prediction on a scaffold-split benchmark

**Author:** Tushar Abdullah
**Date:** 2026-12-17
**Branch:** `research/smiles-bert-hybrid-pipeline-2026-12-16`
**Freeze ID:** `qk-tox-final-freeze-2026-12-17`
**Head commit at freeze:** `e47df3ff6b2f8708e1b3c2b8f8c2cc05843a9503`

**Reading rule.** Every table carries a protocol tag. Results from different
protocols are never placed in the same table, and two numbers in different
tables must never be subtracted. The tags are defined in §0.

---

## 0. The five protocols

| Tag | Protocol | n | What it is |
|---|---|---:|---|
| **[PILOT]** | Historical pilot | 128–512 | Early exploration. Not evidence for any conclusion. |
| **[VAL]** | Validation partition | 869 | Training-side. Used for reporting only. |
| **[CV]** | Corrected fold-specific CV | 7,790 | Training-side estimate under the corrected protocol. |
| **[TEST]** | Independent frozen test set | 2,165 | **The only protocol that supports a conclusion.** |
| **[KERNEL]** | Kernel-track scaffold CV | 512 | A separate, smaller protocol on fingerprint features. |

A reader who sees two numbers in one table can assume they came from one
protocol. A reader who sees two numbers in different tables must not subtract
them.

---

## 1. The research question

> Do quantum machine-learning approaches offer a meaningful predictive or
> generalisation benefit over classical machine-learning methods for hERG
> potassium-channel blocking prediction, especially on structurally unfamiliar
> molecules?

The question has two halves, and the second is the harder and more useful one.
The **predictive** half asks whether a quantum model scores better on molecules
drawn from the same chemical space as the training set. The **generalisation**
half asks whether it survives contact with scaffolds it has never seen — which
is what a real drug-discovery programme actually needs.

## 2. Why hERG, and why this framing

Blockade of the hERG potassium channel (Kv11.1) is the single most common cause
of drug-induced cardiotoxicity and of post-marketing drug withdrawal. The
channel's pore is unusually promiscuous: it binds a wide range of structurally
diverse lipophilic amines. That promiscuity is exactly why the endpoint is hard
to predict and why it is worth predicting. A model that flags a hERG liability
early saves a programme years of work; a model that silently fails on chemistry
the training set never saw is worse than no model at all.

This framing makes the *generalisation* half of the question matter more than
the *predictive* half. Anyone can fit hERG on a random split. The useful
question is whether the model survives contact with new scaffolds.

## 3. Why scaffold splitting is the right test

A random split measures memorisation. Molecules sharing a Bemis-Murcko scaffold
share a core, and analogues in a medicinal chemistry series differ by small
substituents — so a random split leaks the answer through the scaffold. This
study splits on scaffold groups, so **every test molecule's core is unseen in
training**.

It also groups every cross-validation fold, every bootstrap resample and every
statistical test on scaffold groups rather than molecules, because molecules
within a group are not independent observations. That single discipline is what
makes the group-aware statistical column (§11) the honest one, and it is why
the repository's most important statistical correction was to report **98
qualifying scaffold groups** where the original artefact reported 1,182.

## 4. The dataset

**Source.** TDC `herg_karim`, curated to 10,824 molecules
(`data/processed/herg_karim.csv`, SHA-256 `33d946db…1f32c`).

| Property | Value |
|---|---:|
| Rows | 10,824 |
| Positives / negatives | 5,342 / 5,482 |
| Positive rate | 49.35% |
| Unique InChIKeys | 10,824 |
| Unique parent keys | 10,824 |
| Unique Bemis-Murcko scaffolds | 5,784 |
| Singleton scaffolds | 4,249 |
| Largest scaffold group | 100 molecules |
| Acyclic molecules | 17 |

The raw table has 13,445 rows and three columns only: `Drug_ID`, `Drug`, `Y`.
**No activity value is present**, so the IC50 threshold that produced the binary
label cannot be re-derived from the repository. This is a limitation of the
upstream dataset, not of the method, and it is reported rather than papered
over.

**Five frozen partitions** (`data/splits/herg_karim_scaffold.json`, SHA-256
`9445819e…35ba3`):

| Split | train | validation | test |
|---|---:|---:|---:|
| scaffold_r0 | 7,790 | 869 | 2,165 |
| scaffold_r1 | 7,791 | 867 | 2,166 |
| scaffold_r2 | 7,792 | 867 | 2,165 |
| scaffold_r3 | 7,790 | 869 | 2,165 |
| scaffold_r4 | 7,756 | 863 | 2,205 |

**The five splits are not independent replicates.** `split_pairwise_independence.csv`
measures pairwise train-set Jaccard at 0.5533–0.5719 (5,551–5,669 shared
training molecules) and test-set Jaccard at 0.1023–0.1250 (402–481 shared test
molecules); `same_test_partition` is `False` on all ten pairs. Every
across-partition quantity in this report is therefore **partition stability**,
never a standard error over replicates.

**Scaffold disjointness holds exactly** in `scaffold_r0`: 4,164 train
scaffolds, 441 validation scaffolds, 1,182 test scaffolds, disjoint except for
the documented `__acyclic__` sentinel shared by the 17 acyclic molecules.

## 5. The external set is not an independent validation set

The external hERG set holds 553 molecules (371 positive / 182 negative). The
overlap audit is complete; scoring is not, and the reason is a fact rather than
a cost.

| Identity level | Matches | Share |
|---|---:|---:|
| Exact InChIKey | 293 | 52.98% |
| Exact or parent | 413 | 74.68% |
| Any level (exact, parent, scaffold) | 483 | 87.34% |
| No match (genuinely independent) | 70 | 12.66% |

Among the 483 overlapping molecules there are **82 label conflicts (16.98%)**.
The independent subset is 70 molecules (23 positive / 47 negative) — too small
to support a stratified claim. Per `EXTERNAL_PARTITION_MEMBERSHIP.csv`, between
67 and 93 external molecules sit *inside each partition's frozen test set*
(r0: 281 train / 57 validation / 75 test).

**An unstratified external score would mostly re-score the test set.** The
overlap audit is complete; stratified scoring is deferred and is recorded as an
optional extension, not as a missing requirement.

## 6. Representations

### 6.1 Classical features

| Representation | Definition |
|---|---|
| `fingerprints` | ECFP4: Morgan radius 2, 2,048 bits, `includeChirality=True`, RDKit `GetMorganGenerator` |
| `descriptors` | 14 RDKit 2D descriptors (listed in `04_DATASET_AND_FEATURE_DICTIONARY.md`) |
| `combined` | The 2,048-bit fingerprint concatenated with the 14 descriptors |

A separate feature archive holds all 217 `Descriptors.descList` descriptors plus
MACCS-167, computed for completeness; the reported classical arm uses the
14-descriptor set above.

### 6.2 The SMILES encoder

`DeepChem/ChemBERTa-100M-MLM`, revision
`f5c45f44d3061f0346888f5c09db17ec1146d29d`, `RobertaTokenizerFast`, max length
510, **CLS pooling**, 768 dimensions, **frozen throughout — never fine-tuned,
gradients disabled**.

The encoder was selected on training-side scaffold-grouped CV only
(`selection_used_validation: false`, `selection_used_test: false`). Four
candidates were compared on 3-fold grouped CV inside the 512-molecule pilot
training cohort:

| Candidate | Pooling | Hidden | Licence | Mean CV AUROC | Std |
|---|---|---:|---|---:|---:|
| ChemBERTa-100M | cls | 768 | MIT (verified) | **0.657185** | 0.045066 |
| ChemBERTa-100M | mean | 768 | MIT (verified) | 0.565902 | 0.067082 |
| ChemBERTa-77M | cls | 384 | undeclared | 0.607953 | 0.032491 |
| ChemBERTa-77M | mean | 384 | undeclared | 0.669118 | 0.029956 |

**The honest reading.** The highest-scoring configuration overall is
ChemBERTa-77M with mean pooling (0.669118), and it is *ineligible* because its
licence is undeclared. The licence filter is applied before the ranking, so the
decision was made by the licence, not by the score. Within the eligible
candidate, the pooling gap (0.657185 vs 0.565902) is the larger effect and is
what the pooling decision rests on. Five further candidates were rejected
outright, with reasons recorded in `SMILES_BERT_MODEL_SELECTION.json` — including
the original SMILES-BERT of Wang et al. 2019, whose weights were never released.

### 6.3 The five reduced representations

All fitted on the **full training set** (`training_fold = "full_train"`,
n = 7,790) and applied to validation and test **by load, never by refit**. A
refit would produce a different projection than the validation experiment used,
so the test number would no longer describe the same model.

| Representation | Method | Dim | Selected indices | Angle factor |
|---|---|---:|---|---:|
| `smiles_bert_pca_4d` | PCA | 4 | — | 0.061639 |
| `smiles_bert_pca_8d` | PCA | 8 | — | 0.061639 |
| `smiles_bert_pca_16d` | PCA | 16 | — | 1.0 (no angle matrix; classical only) |
| `smiles_bert_anova_4d` | ANOVA | 4 | [117, 194, 394, 723] | 0.373001 |
| `smiles_bert_anova_8d` | ANOVA | 8 | [117, 132, 194, 216, 330, 392, 394, 723] | 0.373001 |

`train_reproduction_deviation: 0.0` and `validation_reproduction_deviation: 0.0`
on all five. The angle map is `angle = reduced × angle_factor`, one global
scalar fitted on the training rows, so the circuit receives the classical arm's
geometry expressed in radians. `angle_is_bijection_of_reduced: true`,
`angle_residual: 0.0`, `angle_factor_max_deviation: 5.55e-17`,
`train_angle_abs_max: 1.5707963267948966` (π/2).

**Preprocessing.** `StandardScaler` inside a scikit-learn `Pipeline` for
logistic regression and MLP (`with_mean: true`, `with_std: true`); tree models
take the raw features. No preprocessing is refitted on the test partition
(`preprocessing_refitted_on_test: false`).

## 7. Models

### 7.1 Classical (24 runs: 6 representations × 4 estimators), seed 20261216

| Estimator | Frozen hyperparameters |
|---|---|
| `logistic_regression` | C=1.0, class_weight=balanced, solver=lbfgs, max_iter=2000, tol=1e-4, StandardScaler in-pipeline |
| `random_forest` | n_estimators=300, min_samples_leaf=2, min_samples_split=2, max_features=sqrt, class_weight=balanced_subsample, criterion=gini |
| `lightgbm` | n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=20, class_weight=balanced, objective=binary, deterministic=true, force_col_wise=true |
| `mlp` | activation=relu, solver=adam, learning_rate_init=0.001, alpha=0.001, max_iter=400, early_stopping=true, validation_fraction=0.1, n_iter_no_change=20, StandardScaler in-pipeline |

### 7.2 Quantum (12 runs: 2 representations × 2 readouts × 3 seeds)

| Property | Value |
|---|---|
| Qubits | 4 |
| Layers | 2 |
| Encoding | `multi_projected`, 4 projections per qubit |
| Gate | RY |
| Entanglement | linear |
| Reuploads | 1 |
| Optimiser | adam, learning rate 0.1 |
| Epochs | 40, patience 12 |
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
dimensions). Recorded at `n_samples = 32`, `epsilon = 0.001`.

| Representation | Loss at init | Max \|∂θ\| | Max \|∂head\| | Bias gradient | Min input sensitivity |
|---|---:|---:|---:|---:|---:|
| `anova_4d` | 0.678215 | 0.007021 | 0.130197 | −0.165944 | 0.000381 |
| `anova_8d` | 0.679577 | 0.006087 | 0.137245 | −0.166546 | 0.000253 |

### 7.3 The quantum kernel track (separate protocol)

| Property | Value |
|---|---|
| Sample size | **512** (not the full cohort) |
| Folds | 5, scaffold-grouped |
| Seed | 42 (`np.random.default_rng(seed + int(split_name[-1]))`) |
| Features | **ECFP4 only** (`features = ecfp4[sampled]`), not the combined representation |
| `C` values, quantum | 0.1, 1.0, 10.0, 100.0 |
| `C` values, classical | **1.0 only** |
| Feature maps | 8 summation (`hamming`, `angle`, `zz`) + 4 `projected` |
| Projection seed | 20260913, fixed, **not wired to the run seed** |

**Important:** any document describing the kernel track's features must say
**ECFP4 only**. `docs/results_summary.md` describes them as "ECFP4 +
descriptors"; that is incorrect.

## 8. The evaluation protocol

### 8.1 The freeze

`FROZEN_TEST_PROTOCOL.json`, frozen 2026-12-16T21:38:05Z by
`scripts/smiles_bert/13_freeze_test_protocol.py`, records at freeze time:

```
test_partition_loaded: false
test_labels_loaded: false
test_features_loaded: false
test_novelty_loaded: false
validation_used_for_any_decision_here: false
```

It records 18 input checksums and `missing_inputs: []`. The ordering
freeze → embed → evaluate is **not optional** and is verifiable rather than
trusted.

### 8.2 Threshold policy

| | Policy | Threshold | Applies to |
|---|---|---:|---|
| **Primary** | `fixed_0.50` | 0.50 | Every model in every arm |
| Secondary | `training_side_oof_selected` (metric `positive_f1`) | per run | Every model with stored OOF predictions |

The primary threshold is fixed in advance and reads no label of any kind. The
secondary is carried because it is already recorded and costs nothing, and it
never replaces the primary. `validation_selected_threshold_used: false`.

The pre-existing fingerprint-arm table used a validation-selected threshold
(0.453333 for `random_forest_combined`, 0.546318 for `lightgbm_combined`,
0.494068 for `lightgbm_descriptors`, 0.508182 for `lightgbm_fingerprints`).
That table is left intact; the fixed-0.50 re-scoring is a separate file.

### 8.3 Metrics

Primary: **AUROC**. Secondary: AUPRC, positive F1, MCC, balanced accuracy,
precision, recall, Brier score, log loss.

### 8.4 Statistical plan

| Test | Specification |
|---|---|
| DeLong | Placement values, molecule-level paired predictions within one partition |
| Paired bootstrap | 2,000 replicates, seed 0, **scaffold groups** as units |
| Group-aware Wilcoxon | Signed-rank over per-scaffold-group differences; qualifying groups need ≥2 members and both classes; minimum 5 groups; `zero_method="zsplit"` |
| Multiple testing | Holm-Bonferroni, **within family only** |
| Equivalence bound | \|d\| < 0.01 |

### 8.5 Pre-registered primary rows

Selected on training-side pooled scaffold-grouped OOF AUROC, **before** the test
partition was opened.

| | Key | Pooled OOF AUROC | n |
|---|---|---:|---:|
| Classical | `classical\|smiles_bert_cls_768d\|lightgbm` | 0.7433045 | 7,790 |
| Quantum | `quantum\|sigmoid\|smiles_bert_anova_4d\|20261203` | 0.6626984 | 7,790 |

**No single quantum configuration is named primary across representations.** On
training-side evidence the sigmoid readout's `anova_4d` and `anova_8d` differ
by a mean of −0.00008 AUROC with a standard deviation of 0.011343 across three
seeds — far inside the spread. Both are reported on test; naming one would be a
selection the evidence does not support.

| Quantum configuration | Seeds | Mean pooled OOF AUROC | Std |
|---|---:|---:|---:|
| `overlap \| anova_4d` | 3 | 0.609102 | 0.029316 |
| `overlap \| anova_8d` | 3 | 0.605094 | 0.014166 |
| `sigmoid \| anova_4d` | 3 | 0.653571 | 0.009394 |
| `sigmoid \| anova_8d` | 3 | 0.653650 | 0.002183 |

---

## 9. [TEST] Results — the classical arm

**Protocol.** 2,165 frozen test molecules, `scaffold_r0`, threshold fixed at
0.50 for every model in every arm. 36 models evaluated (24 classical + 12
quantum). Every model was refitted on the training rows only; all 36 reproduced
their committed validation predictions to a maximum deviation of **1.11e-16**.

Full tables are in `05_MODEL_COMPARISON_TABLES.md`. The summary:

| Arm | Best model | Test AUROC |
|---|---|---:|
| Fingerprint | `random_forest_combined` | **0.866160** |
| SMILES-BERT classical | `smiles_bert_cls_768d` / MLP | 0.786378 |
| Quantum | `anova_4d` / sigmoid / s20261203 | 0.688789 |

**Within the fingerprint arm**, the combined representation is strongest
(0.866160), fingerprints alone follow closely (0.843264), descriptors alone are
substantially weaker (0.799723). This is the expected ordering for a hERG
endpoint, where the binding pocket recognises specific substructures rather
than bulk physicochemical properties.

**Within the SMILES-BERT arm**, the unreduced 768-d embedding is clearly best
(mean 0.772677 across four estimators), then `pca_16d` (0.716761), then the
8-dimensional views (`pca_8d` 0.689517, `anova_8d` 0.688318), then the
4-dimensional views (`anova_4d` 0.675316, `pca_4d` 0.663348). Dimensionality
reduction costs 0.05–0.11 AUROC. That is not a defect — it is the price of
being able to run a 4-qubit circuit at all, and it is why the comparison in §10
is *matched*.

**The gap that matters.** The fingerprint arm beats the best SMILES-BERT model
by 0.079782 AUROC. That gap survives Holm correction in 6 of 7
fingerprint-versus-SMILES-BERT comparisons and survives the group-aware test in
4. **A frozen pretrained SMILES encoder, on this endpoint, does not beat a
substructure fingerprint.** That is itself a useful result: for hERG, the
chemistry that matters is already captured by circular substructures, and a
general-purpose molecular language model adds nothing on top of it — at least
without fine-tuning, which was never done and would be a different experiment.

## 10. [TEST] Results — the quantum arm, and whether the comparison is fair

### 10.1 The 12 quantum runs

Full table in `05_MODEL_COMPARISON_TABLES.md`. Three observations matter.

**First, the AUROC spread is narrow and the threshold metrics are not.** Across
the 12 runs AUROC runs from 0.587463 to 0.688789, but the threshold-dependent
metrics collapse on the overlap readout: `anova_8d` overlap s20261202 has
AUROC 0.587463 with **positive F1 0.084433 and MCC 0.008264**; `anova_4d`
overlap s20261203 has AUROC 0.671370 with **F1 0.282190 and MCC 0.171516**.

**An MCC of 0.0083 beside an AUROC of 0.5875 is not a contradiction — it is a
threshold artefact.** The overlap readout's probabilities occupy a band up to
22× narrower than the sigmoid readout's, so a fixed 0.50 threshold is not the
same operating point for the two readouts.

> **Reporting rule (P0).** An overlap-readout F1 or MCC at a fixed 0.50 must
> never be compared against a sigmoid-readout F1 or MCC at the same threshold.
> Compare readouts on AUROC, which is threshold-free, or calibrate first.

**Second, the overlap readout stops early.** Five of the six overlap runs hit
the patience limit at epoch 19 with `best_epoch = 7`; the sigmoid runs mostly
run the full 40 epochs. The overlap runs that stopped early are exactly the ones
with degenerate threshold metrics.

**Third, the seeds are not independent encodings.** `reduced_checksum` and
`angle_checksum` are **identical across all three seeds** within a
representation (`anova_4d`: `7641f46b…` / `85bf14b8…`; `anova_8d`:
`b5c6607c…` / `ad1bb63d…`). The projection seed (20260913) is not wired to the
run seed, so the across-seed spread measures θ and head initialisation only,
**never the encoding**. It is a lower bound on the configuration's spread, not a
measurement of it.

### 10.2 What is fair

| Fair | Because |
|---|---|
| Same 2,165 molecules for every model | `every_model_covers_the_same_2165_molecules: true` |
| Same fixed 0.50 threshold for every model | `all_fixed_0.50: true`; reads no label |
| Same training rows for every model | All refitted on the 7,790 training rows only |
| Same reproduction gate | 36 of 36 reproduced to 1.11e-16 |
| Matched features for the primary comparison | `anova_4d` quantum vs `anova_4d` classical |
| Same bootstrap units and seed | Scaffold groups, 2,000 replicates, seed 0 |
| Same encoder for the SMILES-BERT arm | One revision, one pooling, frozen |

### 10.3 What is not fair, and is disclosed

| Not fair | Consequence | Disclosed as |
|---|---|---|
| The quantum arm cannot see 768 dimensions | A 4-qubit circuit holds 16 amplitudes. The quantum arm is structurally limited to 4- or 8-d views, so the 0.786 vs 0.689 gap is **not** a like-for-like comparison. | The matched comparison is on `anova_4d` / `anova_8d`; the unmatched gap is labelled `unmatched_reference` in every statistics table. |
| The quantum arm's across-seed spread is a lower bound | The projection is shared across seeds, so the spread omits encoding variance. | `projection_seed_not_wired_to_run_seed` in the frozen protocol's inherited-defect list. |
| Overlap reference states are prepared with untrained θ | The 16 overlap features are similarities against an untrained circuit. | `reference_states_prepared_with_untrained_theta`. With `reuploads = 1` the state is `W(θ)E(x)\|0⟩`, so all pairwise inner products are θ-free and re-selecting after training would return identical features — the defect is real but, for this configuration, inert. |
| Pooling was not re-selected at full scale | `cls` was chosen on the 512-molecule pilot; the full-cohort re-check measured mean 0.7437 ± 0.0155 against cls 0.7208 ± 0.0057. | `pooling_not_reselected_at_full_scale`. `cls` is retained because it is the pre-registered selection; changing it now would invalidate every stored embedding. |
| [KERNEL] asymmetric `C` search | Four `C` values for quantum, one for classical. | Stated in every kernel table. |
| [KERNEL] 512-molecule subsample | Not the 2,165-molecule test set. | Protocol tag `[KERNEL]`; never combined with `[TEST]`. |

## 11. [TEST] The statistical comparison

**Protocol.** 31 paired comparisons on the 2,165 test molecules, in the
corrected namespace `statistics_corrected_v2/`. Full table in
`08_STATISTICAL_COMPARISON.md`.

### 11.1 The two tests disagree, and that is the finding

| | Count |
|---|---:|
| DeLong significant after Holm | **16 of 31** |
| Group-aware Wilcoxon significant (unadjusted) | **5** |
| Both agree | **5** |
| DeLong-significant but group-aware null | **11** |

`group_aware_qualifying_groups` = **98** on every row. The uncorrected artefact
reported 1,182 — the total partition group count, not the number of groups that
could support a paired difference. The corrected table also records, per row,
`n_acyclic_molecules`, `n_singleton_groups`, `n_one_class_multi_member_groups`,
`n_bootstrap_groups`, and a recomputed `group_aware_p_value_per_molecule_convention`
so that a reader can see exactly which convention produced which number.

**The five comparisons that survive both tests:**

| Family | Comparison | Difference |
|---|---|---:|
| fingerprint_vs_smiles_bert | `cls_768d lightgbm` vs `lightgbm_combined` | −0.074943 |
| fingerprint_vs_smiles_bert | `cls_768d lightgbm` vs `random_forest_combined` | −0.087719 |
| fingerprint_vs_smiles_bert | `cls_768d lightgbm` vs `random_forest_fingerprints` | −0.064823 |
| fingerprint_vs_smiles_bert | `cls_768d lightgbm` vs `tanimoto_svm_fingerprints` | −0.063718 |
| unmatched_reference | `cls_768d lightgbm` vs `anova_8d sigmoid` | +0.104528 |

**Every quantum-versus-classical matched comparison is DeLong-significant but
group-aware null.** At the molecule level the differences are detectable; at the
scaffold-group level — the unit the benchmark's own splitting strategy treats
as independent — they are not.

**The defensible statement: on matched features, the quantum arm is not
distinguishable from its classical counterpart at the scaffold-group level.**
A document that quotes only the DeLong column would overstate the quantum
result.

### 11.2 The primary pre-registered comparison

| | Model | Pooled OOF AUROC (training-side) | Test AUROC |
|---|---|---:|---:|
| Classical primary | `classical\|smiles_bert_cls_768d\|lightgbm` | 0.7433045 | 0.778441 |
| Quantum primary | `quantum\|sigmoid\|smiles_bert_anova_4d\|20261203` | 0.6626984 | 0.688789 |

The primary matched comparison (`anova_4d` logistic_regression vs `anova_4d`
sigmoid 20261203) has difference −0.003248, DeLong Holm p = 0.05784 (**not**
significant), group-aware p = 0.92291 (**not** significant) — classified
`practically_equivalent` under the |d| < 0.01 bound.

**The pre-registered primary result is a null.** That is the honest answer to
the research question.

### 11.3 The family summary

| Family | Matched | Classification | n | Mean \|d\| | Max \|d\| | Sig. after Holm |
|---|---|---|---:|---:|---:|---:|
| `primary_matched` | Yes | practically_equivalent | 1 | 0.003248 | 0.003248 | 0 |
| `primary_matched` | Yes | inconclusive | 1 | 0.015132 | 0.015132 | 0 |
| `secondary_matched` | Yes | practically_equivalent | 2 | 0.003155 | 0.003248 | 0 |
| `secondary_matched` | Yes | inconclusive | 3 | 0.015478 | 0.017130 | 0 |
| `secondary_matched` | Yes | significant | 7 | 0.045984 | 0.101582 | 7 |
| `all_classical_baselines` | Yes | practically_equivalent | 2 | 0.002605 | 0.003248 | 0 |
| `all_classical_baselines` | Yes | inconclusive | 3 | 0.011911 | 0.015132 | 0 |
| `all_classical_baselines` | Yes | significant | 3 | 0.023523 | 0.025881 | 1 |
| `fingerprint_vs_smiles_bert` | No | significant | 6 | 0.060728 | 0.087719 | 6 |
| `fingerprint_vs_smiles_bert` | No | inconclusive | 1 | 0.009145 | 0.009145 | 0 |
| `unmatched_reference` | No | significant | 2 | 0.097090 | 0.104528 | 2 |

The `secondary_matched` "significant" rows are almost all overlap-readout rows,
where the classical model wins by 0.06–0.10 because the overlap readout's
threshold metrics are degenerate. Those rows are **significant but not
meaningful** — the same seven rows fail the group-aware test. They must be
reported with that caveat attached, or omitted in favour of the AUROC
comparison.

## 12. [KERNEL] The kernel track — the repository's strongest quantum result

**Protocol.** 512 molecules, 5-fold scaffold-grouped CV within a training
subsample, five frozen partitions, 12 feature maps, four `C` values for quantum
and one for classical. Features are **ECFP4 only**. This is **not** the [TEST]
protocol and must never be combined with it.

### 12.1 The corrected projected kernel matches the classical kernels

At `C = 1.0`, best quantum map per partition against best classical kernel per
partition:

| Partition | Best quantum map | Quantum AUROC | Best classical kernel | Classical AUROC | Delta |
|---|---|---:|---|---:|---:|
| `scaffold_r0` | `projected_q12_r1_linear` | 0.729384 | `tanimoto` | 0.722560 | +0.006824 |
| `scaffold_r1` | `projected_q10_r1_linear` | 0.727212 | `tanimoto` | 0.722622 | +0.004590 |
| `scaffold_r2` | `projected_q12_r1_linear` | 0.710412 | `rbf` | 0.705576 | +0.004837 |
| `scaffold_r3` | `projected_q12_r1_linear` | 0.715439 | `rbf` | 0.706537 | +0.008902 |
| `scaffold_r4` | `projected_q10_r1_linear` | 0.729018 | `rbf` | 0.722227 | +0.006791 |
| **mean** | | | | | **+0.006389** |

The corrected projected kernel is ahead on **all five partitions**. This is the
result the repository historically understated, and it deserves to be stated
clearly — with three qualifications that must travel with it.

1. **Different protocol.** 512 molecules with internal CV, not a 2,165-molecule
   held-out test set.
2. **Asymmetric regularisation.** Four `C` values for quantum, one for
   classical.
3. **Below the measurement's noise floor.** The same map at the same `C` moves
   from 0.700817 (r2) to 0.729018 (r4) — a 0.028 range. A +0.0064 mean
   difference is well inside that.

**The correct claim: on a 512-molecule subsample, the corrected projected
fidelity kernel is competitive with the classical kernels. This is not a
quantum advantage.**

If the quantum maps are allowed their best `C` (which the classical kernels were
not), the mean rises to **+0.011281**, with r4 reaching 0.751181 at `C = 10`
(+0.028953). That number is reported for completeness and must not be quoted
without the asymmetry attached, because it is exactly the asymmetry that
produces it.

### 12.2 Why the correction mattered — the encoding defect

The original feature map **summed** the input features belonging to each qubit
into a single rotation angle. On a 2,048-bit fingerprint over 8 qubits that
collapses 2,048 binary values into 8 angles; the only surviving information is
*how many* bits are set in each block, not *which* bits. Two molecules differing
in a single bit position produced a fidelity of 1.0 to floating-point noise.

Measured consequence, from `diagnostics/diagnostic_*.json`:

| Partition | Map | Qubits | n | Pearson r vs Tanimoto | Spearman | SVM: quantum | SVM: Tanimoto | SVM: random control |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `scaffold_r0` | `hamming` | 8 | 256 | 0.0432 | −0.0124 | 0.4978 | 0.7456 | 0.5917 |
| `scaffold_r0` | `projected` | 10 | 256 | **0.9179** | **0.8843** | **0.7707** | 0.7456 | 0.5237 |
| `scaffold_r0` | `projected` | 8 | 256 | 0.7992 | 0.6902 | 0.7530 | 0.7456 | 0.5562 |
| `scaffold_r0` | `projected` | 12 | 256 | 0.1199 | 0.0936 | 0.3979 | 0.7456 | 0.3787 |
| `scaffold_r0` | `projected` | 16 | 256 | 0.0732 | 0.0264 | 0.6420 | 0.7456 | 0.6982 |
| `scaffold_r1` | `projected` | 10 | 384 | 0.9281 | 0.8923 | 0.7364 | 0.7344 | 0.5976 |

**The `hamming` row is the defect, and the random control is what makes it
unambiguous.** A random feature map on the same inputs scores 0.5917, *above*
the `hamming` map's 0.4978 — so the summation encoding is not merely weak, it
carries less molecular information than noise. The corrected `projected` map at
10 qubits scores 0.7707 against the Tanimoto kernel's 0.7456, with its random
control at 0.5237.

**The failure is silent.** Every one of the 60 kernel matrices in the diagnostic
table is symmetric to 0.0, has a unit diagonal, and is positive semi-definite
both raw and centred:

| Feature map | Symmetry error | Diagonal mean | Off-diagonal mean | Min eigenvalue (centred) | PSD |
|---|---:|---:|---:|---:|---|
| `angle_q4_r1_linear` | 0.0 | 1.000000000000 | 0.062344 | −2.52e-14 | yes |
| `hamming_q4_r1_linear` | 0.0 | 1.000000000000 | 0.062351 | −1.29e-14 | yes |
| `hamming_q6_r1_linear` | 0.0 | 1.000000000000 | 0.015761 | −4.57e-15 | yes |
| `hamming_q8_r1_linear` | 0.0 | 1.000000000000 | 0.004036 | −3.34e-15 | yes |
| `projected_q10_r1_linear` | 0.0 | 1.000000000000 | 0.048562 | −1.78e-14 | yes |
| `projected_q12_r1_linear` | 0.0 | 1.000000000000 | 0.054190 | −1.76e-14 | yes |
| `zz_q4_r1_linear` | 0.0 | 1.000000000000 | **0.712031** | −9.64e-13 | yes |

The matrix is a valid PSD kernel. The SVM trains. The AUROC comes back near
chance. **Nothing says "your encoding discarded 2,048 of 2,048 bits."** The
kernel-versus-Tanimoto correlation is the cheapest possible test that catches
it, and it should be run before anything else is trusted.

The `zz` map is a sharper version of the same lesson: its entangling layer
rotates by `2.0 * x[left]` for each `left` in the entanglement pairs, so with
linear entanglement on 8 qubits it reads exactly **seven** of the 2,048 input
bits. Flipping any of the other 2,041 leaves the state bit-for-bit identical.
Its off-diagonal mean of 0.712 confirms it: nearly every molecule looks like
every other molecule.

### 12.3 `reps` is invisible to a projected fidelity kernel

The extra layers of the projected feature map apply fixed rotations and a CNOT
ladder that do not depend on the input, so every prepared state receives the
same unitary `W`. The fidelity kernel is then

```
|<W ψ(x) | W ψ(x')>|² = |<ψ(x) | ψ(x')>|²
```

exactly. `reps` therefore cannot change the kernel matrix. This is visible
directly in the benchmark: `projected_q10_r1_linear` and `projected_q10_r2_linear`
agree to 0.0 on every threshold-dependent metric on every partition, and their
off-diagonal means agree to six decimals (0.048562 both).

This is a **property of the map, not a broken parameter** — the contrast with
`hamming` proves it, because `hamming`'s extra layers carry input-dependent
rotations, so its `reps` *does* move the kernel. The stored benchmark's two rows
must be reported as **one configuration**, not two.

### 12.4 The correction, and what was preserved

The `FeatureMapSpec.name` default was changed from `"hamming"` to
`"projected"`. The summation maps were **retained**, because the stored kernel
benchmark reports them as comparison rows and must stay reproducible.
`tests/test_pennylane_kernel_encoding_default.py` pins both the new default and
the measured behaviour, including an assertion that a summation map cannot
separate two molecules differing in one bit, and an assertion that `zz` reads
only `qubits − 1` features.

A second defect was found and fixed in the same module: the reference-state
cache key was `(name, qubits, reps, entanglement, n_rows, token)`, so two
unrelated reference matrices of the same row count passed under one token
collided and the second call silently received the first call's states — the
measured fidelity was 1.0 where the correct value was 0.235. The key now
includes a SHA-256 digest of the matrix content. **No stored result was
affected**, because every production call site already passed a distinct token
per reference matrix, but the failure was silent and a new caller had no way to
know the key was unsound.

## 13. [TEST] Molecular novelty

Full analysis in `07_NOVELTY_ANALYSIS.md`. The summary:

**Definition.** `novelty(x) = 1 − max Tanimoto similarity to the TRAINING set`
(`src/qktox/novelty.py`). The stored column is a **dissimilarity**: higher means
less familiar. Bands: `familiar ≤ 0.4 < intermediate ≤ 0.6 < novel`. Direction
verified by recomputing from the 7,790 training SMILES — maximum absolute
deviation **0.0**, correlation −1.0 with similarity. Reading the column as a
similarity would invert every label and every conclusion.

| Band | n | Positives | Negatives | Positive rate | Scaffold groups |
|---|---:|---:|---:|---:|---:|
| familiar | 1,416 | 710 | 706 | 0.5014 | 771 |
| intermediate | 458 | 236 | 222 | 0.5153 | 286 |
| **novel** | **291** | 95 | 196 | **0.3265** | 218 |
| all | 2,165 | 1,041 | 1,124 | 0.4808 | 1,182 |

The per-band group counts sum to 1,275 against a partition total of 1,182,
because 90 groups span more than one band. **5** groups span familiar *and*
novel specifically — that is the count the degradation bootstrap depends on.
`BAND_SPANNING_GROUP_COUNTS_ADDENDUM.json` disambiguates the two figures under
unambiguous names. Group convention: acyclic molecules share one `__acyclic__`
sentinel group.

**Degradation = AUROC(familiar) − AUROC(novel), per model.**

| Arm | n models | min | median | max |
|---|---:|---:|---:|---:|
| fingerprint | 7 | 0.056558 | 0.118200 | 0.178357 |
| smiles_bert classical | 24 | −0.016920 | 0.044090 | 0.095641 |
| smiles_bert quantum | 12 | 0.001321 | 0.044315 | 0.072894 |

**41 of 43 models degrade.** The two negatives are `smiles_bert_pca_16d` mlp
(−0.016920) and `smiles_bert_pca_8d` mlp (−0.016518), both small and both
inside their own intervals.

### 13.1 The quantum arm's lower degradation is a base effect, not robustness

This is the most misreadable number in the repository, and every document must
present the degradation column next to the base column.

| Arm (best model) | Familiar AUROC | Novel AUROC | Degradation |
|---|---:|---:|---:|
| Fingerprint (`random_forest_combined`) | 0.8838 | 0.7531 | 0.1307 |
| SMILES-BERT classical (`cls_768d` mlp) | 0.7983 | 0.7038 | 0.0945 |
| Quantum (`anova_4d` sigmoid s20261203) | 0.6995 | 0.6541 | 0.0454 |

A model that scores 0.70 on familiar molecules has less room to fall than one
that scores 0.88. **The quantum arm is worse in both bands.** The quantum arm
degrades least in absolute terms only because it starts from 0.6995 against the
fingerprint arm's 0.8838.

### 13.2 The difference-in-differences is unresolvable

`NOVELTY_DEGRADATION_REPORT.json`: 43 models, 13 difference-in-differences
comparisons, **0 resolvable, 13 inconclusive**. Every interval spans zero.
Widths run 0.022539 – 0.163992.

| Comparison | DiD (A−B) | 95% CI | Width |
|---|---:|---|---:|
| `anova_4d LR` vs `anova_4d sigmoid s20261202` | −0.001005 | −0.012698 … +0.009841 | 0.022539 |
| `anova_4d LR` vs `anova_4d sigmoid s20261203` | −0.004421 | −0.021226 … +0.010945 | 0.032170 |
| `anova_4d LR` vs `anova_4d overlap s20261201` | +0.023800 | −0.031601 … +0.078684 | 0.110285 |
| `anova_8d MLP` vs `anova_8d overlap s20261202` | +0.034686 | −0.046062 … +0.117929 | 0.163992 |
| `cls_768d lightgbm` vs `random_forest_combined` | −0.056761 | −0.116363 … +0.000147 | 0.116509 |

**The novel band cannot tell two models' degradation apart.** This must be
reported as inconclusive — not as evidence of equality, and not as a novelty
effect.

**Why the bootstrap resamples the whole partition.** Groups span both bands, so
the two band AUROCs are dependent. Resampling groups over the whole partition
and recomputing both bands inside each replicate preserves that dependence;
bootstrapping each band separately would understate the interval. 2,000 valid
replicates, seed 0, in every row.

### 13.3 The novel band is too small for strong conclusions

Per-band 95% CI widths across all 43 models:

| Band | n models | min | median | max |
|---|---:|---:|---:|---:|
| all | 43 | 0.0466 | 0.0587 | 0.0683 |
| familiar | 43 | 0.0541 | 0.0769 | 0.0860 |
| intermediate | 43 | 0.0885 | 0.1129 | 0.1396 |
| **novel** | 43 | **0.1270** | **0.1488** | **0.1745** |

The novel band's intervals are 2.5× the width of the whole-test-set intervals.
**A difference smaller than roughly 0.15 AUROC is not resolvable in that
band.** No conclusion in this research rests on the novel band alone.

A related measurement: for 13 of 43 models the familiar band's 95% CI *contains*
the novel band's point estimate (9 of 24 classical, 4 of 12 quantum, 0 of 7
fingerprint). The fingerprint arm is the only arm whose familiar→novel drop
clears its own uncertainty for every model.

### 13.4 The cross-partition confirmation (fingerprint arm)

The fingerprint arm has molecule-level test predictions and novelty bands for
all five partitions (`advanced_analysis_inputs.csv`, 76,958 rows; filtered to
`evaluation_partition == "official_frozen_test"`).

| Model | r0 | r1 | r2 | r3 | r4 | mean | std | range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lightgbm_combined` | 0.1098 | 0.1815 | 0.0521 | 0.0758 | 0.1649 | 0.1168 | 0.0557 | 0.1294 |
| `lightgbm_descriptors` | 0.0566 | 0.1426 | 0.0486 | 0.0783 | 0.1491 | 0.0950 | 0.0477 | 0.1005 |
| `lightgbm_fingerprints` | 0.1182 | 0.1614 | 0.1079 | 0.0973 | 0.0941 | 0.1158 | 0.0272 | 0.0673 |
| `random_forest_combined` | 0.1307 | 0.1824 | 0.0645 | 0.0933 | 0.1361 | 0.1214 | 0.0449 | 0.1179 |
| `random_forest_descriptors` | 0.1079 | 0.1655 | 0.0623 | 0.0917 | 0.2142 | 0.1283 | 0.0610 | 0.1519 |
| `random_forest_fingerprints` | 0.1370 | 0.1637 | 0.1050 | 0.0845 | 0.0749 | 0.1130 | 0.0370 | 0.0888 |
| `tanimoto_svm_fingerprints` | 0.1784 | 0.1963 | 0.1124 | 0.0904 | 0.1103 | 0.1376 | 0.0467 | 0.1059 |

**All 35 of 35 model × partition cells show positive degradation** (minimum
0.0486, maximum 0.2142). The r0 column was validated against the stored
`TEST_NOVELTY_BANDS_fingerprint_arm_fixed050.csv`: all 21 band sizes match
exactly, all 21 AUROCs match to a maximum deviation of 4.56e-07.

**The confound that travels with it.** The novel band's positive rate is itself
unstable across partitions:

| Partition | familiar n | familiar pos rate | novel n | novel pos rate |
|---|---:|---:|---:|---:|
| scaffold_r0 | 1,416 | 0.5014 | 291 | 0.3265 |
| scaffold_r1 | 1,416 | 0.5339 | 291 | 0.2955 |
| scaffold_r2 | 1,386 | 0.5772 | 344 | 0.3459 |
| scaffold_r3 | 1,411 | 0.4855 | 336 | 0.2976 |
| scaffold_r4 | 1,409 | 0.5429 | 348 | 0.4799 |

r1's 0.2955 against r4's 0.4799 is a 0.184 swing in base rate. AUROC is
base-rate invariant, so this does not bias the AUROC itself, but the bands are
not the same population across partitions, and the stability range above mixes
a real stability signal with a composition effect. **Both must be reported.**

## 14. [CV] The corrected fold-specific cross-validation

**Protocol.** Training-side scaffold-grouped 3-fold CV on the 7,790 training
molecules, with scaler, PCA and ANOVA fitted **inside each training fold**.
This is a training-side estimate. It was never used to select a model for the
test set.

### 14.1 The leakage was real

`REDUCTION_CV_LEAKAGE_AUDIT_full.json` confirms that the original protocol
fitted the scaler, PCA and ANOVA on the **full training set** before splitting
into folds. Reference model: logistic regression, 3 folds, fold seed 20261216,
`folds_identical_across_protocols: true`.

| Representation | Recorded mean | Corrected mean | Mean shift | Recorded pooled | Corrected pooled | Pooled shift |
|---|---:|---:|---:|---:|---:|---:|
| `pca_4d` | 0.657342 | 0.657399 | **+0.000056** | 0.656787 | 0.656886 | +0.000099 |
| `pca_8d` | 0.670499 | 0.668765 | −0.001734 | 0.669239 | 0.668443 | −0.000795 |
| `anova_4d` | 0.662748 | 0.654976 | **−0.007772** | 0.662249 | 0.654497 | **−0.007752** |
| `anova_8d` | 0.669129 | 0.663829 | −0.005300 | 0.668730 | 0.663499 | −0.005231 |
| `pca_16d` | 0.680913 | 0.680946 | +0.000033 | 0.678948 | 0.678965 | +0.000016 |

`every_representation_optimistic_under_recorded_protocol: false` — the PCA rows
were slightly *pessimistic* under the recorded protocol, which is a real
finding rather than a rounding artefact. Mean fold shift across the five:
−0.002943. Pooled OOF shift: −0.002733.

### 14.2 ANOVA selection is unstable, and that is why it moved most

| Representation | Distinct indices across 3 folds | Common to every fold | Pairwise Jaccard min | Pairwise Jaccard mean | Fully stable |
|---|---:|---|---:|---:|---|
| `anova_4d` | 7 | 1 (`194`) | 0.142857 | 0.358730 | **no** |
| `anova_8d` | 12 | 5 (`117, 132, 194, 216, 394`) | 0.454545 | 0.551515 | **no** |

`anova_4d`'s per-fold index sets were `[117,194,689,723]`, `[132,194,216,394]`
and `[117,194,394,723]` — only index 194 survives every fold. A feature
selection that changes almost entirely between folds cannot have its leakage
cost bounded in advance, and it moved most (−0.0078).

### 14.3 It did not move any selection

`FOLD_CV_INDEPENDENT_VERIFICATION.json` records
`reduction_fitted_inside_each_training_fold: true`,
`held_out_rows_cannot_move_the_fold: true`,
`held_out_labels_cannot_move_the_fold: true`,
`every_fold_scaffold_disjoint: true`, `selected_indices_match_audit: true`,
`max_fold_auroc_abs_delta: 0.0`, `max_mean_fold_auroc_abs_delta: 0.0`,
`max_pooled_oof_auroc_abs_delta: 0.0`, `reproduces_the_audit: true`, tolerance
1e-09, and `training_rows_exclude_validation_and_test: true`.

The classical reference classifier's ranking of the five representations did
change at the bottom — recorded order
`[pca_16d, pca_8d, anova_8d, anova_4d, pca_4d]`, corrected order
`[pca_16d, pca_8d, anova_8d, pca_4d, anova_4d]` — but
`recorded_best == corrected_best == pca_16d`. The unreduced 768-d arm was never
affected (recorded 0.7208041 vs recomputed 0.7208841, delta 8.0e-05). The
perturbation control shows 0.0 delta on scaler mean/scale, reducer parameters
and training-row predictions across all 15 fold records.

**This is the correct place to state the methodological lesson: the leakage was
real, measurable, and — at this sample size — did not change which model anyone
would have picked.** It is a lesson about protocol hygiene, not a result. The
lesson is not that leakage does not matter; it is that leakage's *cost* depends
on how close the candidates are, and the honest thing is to measure the
correction rather than assert either direction.

## 15. [TEST] Cost

| Model | Fit seconds | Notes |
|---|---:|---|
| VQC, sigmoid readout | 12.17 – 17.32 | + 28.06 – 38.69 s OOF wall, 3 folds |
| VQC, overlap readout | 7.67 – 19.17 | + 22.77 – 32.26 s OOF wall, 3 folds |
| Classical `logistic_regression` (reduced) | 0.011 – 0.015 | |
| Classical `lightgbm` (reduced) | 0.21 – 0.76 | |
| Classical `mlp` (reduced) | 1.51 – 2.55 | |
| Classical `random_forest` (reduced) | 4.71 – 8.28 | |
| Classical `random_forest` (768-d) | 50.55 | the slowest classical row |
| Classical `lightgbm` (768-d) | 27.51 | |
| Classical `mlp` (768-d) | 8.78 | |
| Classical `logistic_regression` (768-d) | 1.68 | |

The VQC costs **2–4× the reduced classical models that beat it on the same
features**.

[KERNEL] the quantum kernel build costs 412.93 – 720.88 s per partition across
all 12 maps, against a classical SVM fit summed over 5 folds of 23.83 s (rbf)
and 5.60 s (tanimoto). **Most of the quantum build time is spent on the
defective summation maps**: mean build seconds per map are 69.4–79.9 s for the
summation maps against 6.4–9.8 s for the projected maps.

| Feature map | Build seconds (mean of 5 partitions) |
|---|---:|
| `hamming_q6_r1_linear` | 79.90 |
| `hamming_q4_r1_ring` | 73.56 |
| `hamming_q8_r1_linear` | 72.58 |
| `angle_q4_r2_linear` | 71.34 |
| `angle_q4_r1_linear` | 70.21 |
| `hamming_q4_r1_linear` | 69.65 |
| `hamming_q4_r2_linear` | 69.39 |
| `projected_q12_r1_linear` | 9.79 |
| `projected_q10_r2_linear` | 9.64 |
| `projected_q10_r1_linear` | 7.77 |
| `projected_q8_r1_linear` | 6.40 |
| `zz_q4_r1_linear` | 5.46 |

**Quantum is more expensive here, and it does not buy accuracy.**

## 16. Partition stability of the classical benchmark

`CLASSICAL_BENCHMARK_SUMMARY.csv` (23 rows, 5-fold inner CV on the training
partition) and `PARTITION_STABILITY.csv` (20 rows, n_molecules 7,756–7,792).
Across the five partitions:

| Model | min | max | range | std |
|---|---:|---:|---:|---:|
| `random_forest` | 0.844652 | 0.856778 | 0.012125 | 0.004404 |
| `extra_trees` | 0.834781 | 0.847881 | 0.013100 | 0.005123 |
| `lightgbm` | 0.841983 | 0.846456 | 0.004473 | 0.001817 |
| `class_prior` | 0.499692 | 0.499872 | 0.000180 | — |

Random forest's 0.012 range across five partitions is the scale against which
any claimed improvement on this benchmark should be judged. **A 0.0064 kernel
margin is half of one partition's stability range.**

## 17. Reproducibility

Every one of the 36 models was refitted on the training rows only and its
validation predictions compared with the committed ones:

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
input checksums match (`all_match: true`); partition 2,165 / 7,790 / 869 disjoint
and covering the cohort; 1,041 positives / 1,124 negatives; 1,182 test scaffold
groups; 5 projections all `training_fold: "full_train"` with n_train 7,790;
24 classical + 12 quantum configurations with
`every_model_covers_the_same_2165_molecules: true`; 36 confusion matrices all
sum to 2,165; all thresholds 0.50; classical maximum deviation 8.88e-16, quantum
1.11e-16; `all_models_reproduce: true`; and all five safety flags false
(`test_used_for_selection`, `test_used_for_tuning`, `test_used_for_threshold`,
`preprocessing_refitted_on_test`, `committed_artefacts_modified`).

**Test suite at freeze: 369 passed, 2 skipped, 0 failed (158 s).** The two skips
are `qiskit` being absent.

Full environment, checksums and commands are in `09_REPRODUCIBILITY_GUIDE.md`.

## 18. Inherited defects carried into the freeze

Recorded by the frozen protocol; **not** fixed, because fixing them would change
a stored result.

| Defect | Affects | Not affected | Action |
|---|---|---|---|
| `reduction_fitted_outside_folds` | The training-side CV AUROC of every reduced representation, and the quantum ranking made on those numbers. Optimistic by up to 0.0078 mean-fold AUROC. | Validation and test results — both use a projection fitted on training rows only. | The corrected protocol is reported alongside the recorded one. No committed artefact is replaced. Correcting it changed **no** selection on any of five representations. |
| `projection_seed_not_wired_to_run_seed` | The across-seed spread of the quantum arm. `reduced_checksum` and `angle_checksum` are identical across all three seeds within a representation. | Nothing else. | The seed spread is documented as measuring θ and head initialisation only, never the encoding. |
| `reference_states_prepared_with_untrained_theta` | The overlap readout. `select_reference_states` uses `_initial_theta`, so the 16 readout features are similarities against an untrained circuit. | The sigmoid readout. | Documented. With `reuploads = 1` the state is `W(θ)E(x)\|0⟩`, so all pairwise inner products are θ-free and re-selecting after training would return the identical features. |
| `pooling_not_reselected_at_full_scale` | The choice of `cls` over `mean` pooling. The full-cohort re-check measured mean 0.7437 ± 0.0155 against cls 0.7208 ± 0.0057. | — | `cls` is retained because it is the pre-registered selection. Changing it now would invalidate every stored embedding. Disclosed, not hidden. |
| `stale_artefact_not_reused` | `results/publication_benchmark_v1/statistics/PAIRED_COMPARISONS.csv` — all 15 rows record `group_count == n_pairs` and a null `group_aware_p_value`, so its bootstrap resampled molecules. | — | Not reused. The statistics were regenerated into `statistics_corrected_v2/`. |

Two further defects were **fixed** before the freeze, because they were code
defects rather than protocol choices: the summation encoding default (kernel-vs-
Tanimoto Pearson 0.043 → 0.918) and the unsound reference-state cache key
(measured fidelity 1.0 where the correct value was 0.235).

## 19. What this work establishes

1. **A strong, reproducible classical baseline.** 0.866160 AUROC on 2,165
   held-out molecules, with a fixed threshold, a reproduction gate at 1.11e-16,
   and five scaffold partitions showing a 0.012 stability range for random
   forest.
2. **A pre-registered null on matched features.** The quantum VQC and the
   classical model on the same 4 dimensions are practically equivalent
   (−0.003248, both tests non-significant, inside |d| < 0.01), and the
   scaffold-group-aware test cannot distinguish them (p = 0.92291).
3. **A quantum kernel that is competitive once correctly encoded** (+0.006389
   mean over the classical kernels across five partitions), and the diagnostic
   that tells you whether your encoding is working.
4. **A leakage defect that was real, measured and harmless to the conclusion.**
5. **A novelty finding that is large, universal and honestly bounded.** Every
   arm degrades on unfamiliar molecules; 35 of 35 fingerprint model × partition
   cells show positive degradation; the difference-in-differences between arms
   is 0 resolvable out of 13.

## 20. What this work does not establish

1. **No quantum advantage.** Not on any protocol, not in any sense.
2. **No claim that quantum generalises better to unfamiliar chemistry.** The
   quantum arm degrades least in absolute terms only because it starts from
   0.6995 on familiar molecules against the fingerprint arm's 0.8838. **It is
   worse in both bands.**
3. **No hardware quantum result.** Every circuit ran on a classical simulator.
4. **No fine-tuned-encoder result.** The ChemBERTa is frozen throughout.
5. **No external validation.** The external set is 74.68% overlapping with the
   benchmark; only the overlap audit is complete.
6. **No potency claim.** The label is binary and its IC50 threshold cannot be
   re-derived from the repository.
7. **No resolution in the novel band.** 291 molecules, CI widths 0.1270–0.1745.
   Differences smaller than about 0.15 AUROC are not resolvable there.

## 21. The contribution

**First — a rigorous negative result.** Quantum machine learning offers no
measurable predictive or generalisation benefit over classical methods for hERG
blockade prediction on this benchmark, at 2–4× the training cost. The result is
pre-registered, measured on a never-touched test set, reproduced to machine
precision, and reported with the scaffold-group-aware statistic that the
benchmark's own design demands. Negative results of this quality are rare in
the quantum ML literature, where the incentive runs the other way.

**Second — a transferable engineering finding.** The difference between a
quantum fidelity kernel that carries molecular information and one that carries
none was a two-line encoding choice — summing features into an angle rather than
projecting them into an amplitude. The failure is silent: the kernel is a valid
PSD matrix, the SVM trains, the AUROC comes back near chance, and nothing says
"your encoding discarded 2,048 of 2,048 bits." The kernel-versus-Tanimoto
correlation diagnostic (0.043 broken, 0.918 fixed) is the cheapest possible test
and it should be run before anything else is trusted. The `zz` map's behaviour —
reading 7 of 2,048 bits — is a sharper version of the same lesson.

**Third — a protocol-discipline result.** Fitting the dimensionality reduction
outside the cross-validation folds was a genuine leak, worth up to 0.0078 AUROC.
Correcting it changed no model selection. The repository measures it, publishes
both sets of numbers, and records that no selection moved.

## 22. The sentence to remember

> A correctly encoded quantum kernel on hERG fingerprints is competitive with
> classical kernels and no better; the interesting part was finding out that
> the encoding, not the quantum mechanics, was what was broken.

---

**Sources.** Every number in this report was read from a frozen artefact. The
artefact for each table is named in `05_MODEL_COMPARISON_TABLES.md`,
`06_INDEPENDENT_TEST_EVALUATION.md`, `07_NOVELTY_ANALYSIS.md`,
`08_STATISTICAL_COMPARISON.md` and `09_REPRODUCIBILITY_GUIDE.md`.

**What was not done.** No experiment was run. No model was trained. No
configuration was changed. No branch was switched, merged, reset or pushed. No
commit was made. No test label, test prediction or frozen artefact was touched.
