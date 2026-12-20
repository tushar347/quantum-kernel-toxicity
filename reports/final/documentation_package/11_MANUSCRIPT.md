# Manuscript

**Working title:** Quantum machine learning for hERG potassium-channel blockade
prediction on a scaffold-split benchmark: a pre-registered negative result and a
silent encoding defect

**Author:** Tushar Abdullah
**Date:** 2026-12-17
**Branch:** `research/smiles-bert-hybrid-pipeline-2026-12-16`
**Freeze ID:** `qk-tox-final-freeze-2026-12-17`
**Head commit at freeze:** `e47df3ff6b2f8708e1b3c2b8f8c2cc05843a9503`

**Reading rule.** Every table carries a protocol tag. Results from different
protocols are never placed in the same table, and two numbers in different
tables must never be subtracted.

| Tag | Protocol | n | What it is |
|---|---|---:|---|
| **[PILOT]** | Historical pilot | 128-512 | Early exploration. Not evidence for any conclusion. |
| **[VAL]** | Validation partition | 869 | Training-side. Used for reporting only. |
| **[CV]** | Corrected fold-specific CV | 7,790 | Training-side estimate under the corrected protocol. |
| **[TEST]** | Independent frozen test set | 2,165 | **The only protocol that supports a conclusion.** |
| **[KERNEL]** | Kernel-track scaffold CV | 512 | A separate, smaller protocol on fingerprint features. |

**Status of this document.** This is the journal submission draft. It is written
only from frozen artefacts. The numbers are identical to those in
`05_MODEL_COMPARISON_TABLES.md`, `06_INDEPENDENT_TEST_EVALUATION.md`,
`07_NOVELTY_ANALYSIS.md` and `08_STATISTICAL_COMPARISON.md`; the caveats are
those in `10_RESEARCH_LIMITATIONS.md`. No number was retyped from memory.

**Two items must be completed before submission** and are flagged where they
occur: (a) the primary dataset citation (§References, note), and (b) the
wording corrections listed in `10_RESEARCH_LIMITATIONS.md` §8, which affect
documents 01-09 rather than this one.

---

## Abstract

**Background.** Blockade of the hERG potassium channel (Kv11.1) is the most
common cause of drug-induced cardiotoxicity and of post-marketing withdrawal.
Whether quantum machine learning offers any predictive or generalisation
benefit for this endpoint is an open question that the literature has mostly
answered with positive-sounding but weakly controlled comparisons.

**Methods.** We built a scaffold-split hERG benchmark of 10,824 molecules
(5,342 blockers, 5,482 non-blockers; 5,784 Bemis-Murcko scaffolds). Five frozen
scaffold partitions were produced; the primary partition holds 7,790 training,
869 validation and 2,165 test molecules. The test partition was frozen by a
script that read no test label, feature or novelty value, and every model was
fitted before any test label was opened. Three arms were evaluated on the test
partition at a threshold fixed in advance at 0.50: a fingerprint arm (ECFP4 plus
14 RDKit 2D descriptors), a frozen ChemBERTa-100M embedding arm, and a 4-qubit
variational quantum circuit arm consuming a reduced 4- or 8-dimensional view of
the same embedding. Comparisons between the classical and quantum arms are
matched on representation. Paired inference used DeLong's test on molecule-level
predictions, a scaffold-grouped paired bootstrap (2,000 replicates), and a
scaffold-group Wilcoxon signed-rank test, with Holm-Bonferroni correction within
family. A separate quantum-kernel track compared twelve quantum feature maps
against classical RBF and Tanimoto kernels on a 512-molecule protocol.

**Results.** On the frozen test set the best fingerprint model reaches AUROC
0.866160, the best frozen-embedding classical model 0.786378, and the best
quantum circuit 0.688789. On matched 4-dimensional features the pre-registered
primary comparison is a null: classical 0.685541 against quantum 0.688789, a
difference of -0.003248 (scaffold-grouped bootstrap 95% CI [-0.0076, +0.0009];
DeLong p = 0.0578 after Holm correction; group-aware p = 0.9229), inside the
pre-registered |d| < 0.01 equivalence bound. Across 31 paired comparisons the
molecule-level test is significant after correction on 16 while the
scaffold-group test is significant on 5; 11 comparisons are significant at the
molecule level and null at the group level. On the kernel track, a corrected
projected quantum feature map is competitive with the best classical kernel but
not superior: the +0.006389 mean margin is smaller than the 0.022-0.028 range the
same fixed map exhibits across partitions. Every arm degrades on structurally
unfamiliar molecules; 35 of 35 fingerprint model x partition cells show positive
degradation. The quantum arm degrades least in absolute terms only because it
starts lower, and it is worse in both novelty bands. A summation-based quantum
encoding was found to collapse a 2,048-bit fingerprint into a handful of rotation
angles, producing a symmetric, positive semi-definite, unit-diagonal kernel with
a Tanimoto correlation of 0.043 and near-chance AUROC; correcting it raises that
correlation to 0.918.

**Conclusions.** We find no measurable quantum predictive or generalisation
benefit for hERG blockade prediction on this benchmark. Every quantum circuit
ran on a classical simulator. The transferable contribution is the encoding
diagnostic: a kernel-versus-Tanimoto correlation check that detects a silent
information-destroying feature map before any downstream metric is trusted.

**Keywords:** hERG; Kv11.1; cardiotoxicity; quantum machine learning; quantum
kernel; variational quantum circuit; scaffold split; pre-registration; negative
result; molecular fingerprints.

---

## 1. Introduction

Blockade of the hERG potassium channel (Kv11.1) is the single most common cause
of drug-induced cardiotoxicity and of post-marketing drug withdrawal. The
channel's pore is unusually promiscuous, binding a wide range of structurally
diverse lipophilic amines. That promiscuity is exactly why the endpoint is hard
to predict and why it is worth predicting: a model that flags a liability early
saves a discovery programme years of work, whereas a model that silently fails
on chemistry the training set never contained is worse than no model at all.

Quantum machine learning has been proposed as a route to better molecular
property prediction, on the argument that a quantum state can encode structure in
a way a classical kernel cannot, and that a fidelity kernel
`K(x,x') = |<psi(x)|psi(x')>|^2` is a genuinely different similarity measure from
Tanimoto or an RBF kernel. The claim is plausible and testable. It is also
frequently evaluated under conditions that cannot answer it: random rather than
scaffold splits, unmatched feature dimensionality between the quantum and
classical arms, a test set used somewhere in the selection loop, and no
correction for the fact that molecules sharing a scaffold are not independent
observations.

This work asks one question, and answers it under conditions designed so that
the answer means something:

> Do quantum machine-learning approaches offer a meaningful predictive or
> generalisation benefit over classical machine-learning methods for hERG
> potassium-channel blocking prediction, especially on structurally unfamiliar
> molecules?

The answer is no, and it is supported by three things that are uncommon in the
quantum machine-learning literature: a test partition frozen before it was read,
a comparison matched on representation, and a statistical analysis that resamples
scaffold groups rather than molecules.

We also report a defect that is more useful than the negative result. A
summation-based quantum feature map was found to destroy almost all of the
information in a 2,048-bit fingerprint while producing a kernel matrix that
passes every structural validity check a practitioner would normally apply. The
kernel-versus-Tanimoto correlation diagnostic that detected it is cheap, and it
transfers to any quantum kernel built on molecular fingerprints.

---

## 2. Materials and methods

### 2.1 Dataset

The benchmark is hERG-Karim as distributed by the Therapeutics Data Commons
`herg_karim` adapter. The raw table holds 13,445 rows and exactly three columns:
`Drug_ID`, `Drug` (SMILES) and `Y` (binary label). It contains **no IC50, no
activity value, no unit and no assay metadata**, so the concentration threshold
that produced the binary label cannot be re-derived from the repository. The
label is carried through unchanged and this is reported as an open provenance
question rather than a confirmed property (§5.1).

Curation standardises each structure (normalised, largest fragment retained,
uncharged, canonicalised), computes the full InChIKey and the first-block parent
key, and collapses duplicates on parent identity. The curated table holds
**10,824 molecules**: 5,342 positives and 5,482 negatives, a positive rate of
0.493533. All 10,824 InChIKeys and all 10,824 parent keys are unique.

| Property | Value |
|---|---:|
| Raw rows | 13,445 |
| Curated rows | 10,824 |
| Positives / negatives | 5,342 / 5,482 |
| Positive rate | 0.493533 |
| Unique InChIKeys | 10,824 |
| Unique parent keys | 10,824 |
| Unique Bemis-Murcko scaffolds | 5,784 |
| Singleton scaffold groups | 4,249 |
| Largest scaffold group | 100 molecules |
| Acyclic molecules (no scaffold) | 17 |

Row order is `pandas.groupby(sort=True)` on `parent_key`, which is independent
of the label. The order is a contract rather than a convention, because the split
file's positional indices are valid only against this exact file; the file hash
is recorded in `data_sorting_manifest.json`.

### 2.2 Splits

Five scaffold partitions were produced and frozen. The primary partition is
`scaffold_r0`.

| Partition | train | validation | test |
|---|---:|---:|---:|
| `scaffold_r0` | 7,790 | 869 | 2,165 |
| `scaffold_r1` | 7,791 | 867 | 2,166 |
| `scaffold_r2` | 7,792 | 867 | 2,165 |
| `scaffold_r3` | 7,790 | 869 | 2,165 |
| `scaffold_r4` | 7,756 | 863 | 2,205 |

The split is Bemis-Murcko scaffold-grouped, so every test molecule's core is
absent from the training rows. In `scaffold_r0` the 4,164 training scaffolds, 441
validation scaffolds and 1,182 test scaffolds are disjoint, except for a
documented `__acyclic__` sentinel shared by the 17 acyclic molecules, which are
grouped as singletons.

**The five partitions are not independent replicates.** They contain the same
5,784 scaffold groups and the same 10,824 molecules. Pairwise training-set
Jaccard is 0.5533-0.5719 (5,551-5,669 shared training molecules) and pairwise
test-set Jaccard is 0.1023-0.1250 (402-481 shared test molecules). Every
across-partition quantity in this paper is reported as partition stability and
never as a standard error over replicates.

Two scaffold-group counting conventions coexist and are reported separately:
1,182 groups under the sentinel convention used by the bootstrap, and 1,186
under the per-molecule convention used by the statistics table. The five acyclic
molecules account for the difference.

### 2.3 Representations

**Fingerprint arm.** ECFP4 (Morgan radius 2, 2,048 bits,
`includeChirality=True`) generated with RDKit's `GetMorganGenerator`; a set of 14
RDKit 2D descriptors; and the two concatenated (2,062 dimensions). A separate
archive holds all 217 `Descriptors.descList` descriptors plus MACCS-167 (2,265
combined dimensions), computed for completeness; the reported fingerprint arm
uses the 14-descriptor set.

**SMILES encoder.** `DeepChem/ChemBERTa-100M-MLM`, revision
`f5c45f44d3061f0346888f5c09db17ec1146d29d`, `RobertaTokenizerFast`,
`max_length = 510`, **CLS pooling**, 768 dimensions. The encoder is **frozen
throughout and never fine-tuned**; gradients are disabled.

Encoder selection used training-side scaffold-grouped cross-validation only
(`selection_used_validation: false`, `selection_used_test: false`), on 3-fold
grouped CV inside the 512-molecule pilot training cohort.

| Candidate | Pooling | Hidden | Licence | Mean CV AUROC | Std |
|---|---|---:|---|---:|---:|
| ChemBERTa-100M | cls | 768 | MIT (verified) | **0.657185** | 0.045066 |
| ChemBERTa-100M | mean | 768 | MIT (verified) | 0.565902 | 0.067082 |
| ChemBERTa-77M | cls | 384 | undeclared | 0.607953 | 0.032491 |
| ChemBERTa-77M | mean | 384 | undeclared | 0.669118 | 0.029956 |

The highest-scoring configuration is ChemBERTa-77M with mean pooling, and it is
ineligible because its licence is undeclared and its pretraining corpus is
undocumented. The licence filter is applied before the ranking, so the decision
was made by provenance, not by the score. Within the eligible candidate the
pooling gap (0.657185 against 0.565902) is the larger effect and is what the
pooling decision rests on. Five further candidates were rejected outright, with
reasons recorded, including the original SMILES-BERT of Wang et al., whose
weights were never released.

A full-cohort pooling re-check measured mean pooling at 0.7437 +/- 0.0155 and
CLS pooling at 0.7208 +/- 0.0057. CLS was retained because changing the pooling
would invalidate every stored embedding; this is recorded as an inherited defect
rather than a hidden choice.

**Reduced representations.** Five reduced views of the 768-dimensional embedding
were fitted on the **full training set** (n = 7,790) and applied to validation
and test **by load, never by refit**. A refit would produce a different
projection from the one the validation experiment used, so the test number would
no longer describe the same model.

| Representation | Method | Dim | Selected indices |
|---|---|---:|---|
| `smiles_bert_pca_4d` | PCA | 4 | — |
| `smiles_bert_pca_8d` | PCA | 8 | — |
| `smiles_bert_pca_16d` | PCA | 16 | — |
| `smiles_bert_anova_4d` | ANOVA | 4 | [117, 194, 394, 723] |
| `smiles_bert_anova_8d` | ANOVA | 8 | [117, 132, 194, 216, 330, 392, 394, 723] |

`train_reproduction_deviation: 0.0` and `validation_reproduction_deviation: 0.0`
on all five. An angle map is fitted alongside each reduced representation
(`angle = reduced x angle_factor`, one global scalar fitted on the training
rows) so the circuit receives the classical arm's geometry expressed in radians;
`angle_is_bijection_of_reduced: true`, `angle_residual: 0.0`,
`train_angle_abs_max: 1.5707963267948966`.

**Preprocessing.** A `StandardScaler` inside a scikit-learn `Pipeline` for
logistic regression and MLP; tree models take raw features. No preprocessing is
refitted on the test partition.

### 2.4 Classical models

Four estimators at frozen hyperparameters, single seed 20261216.

| Estimator | Frozen hyperparameters |
|---|---|
| `logistic_regression` | C=1.0, class_weight=balanced, solver=lbfgs, max_iter=2000, tol=1e-4, StandardScaler in-pipeline |
| `random_forest` | n_estimators=300, min_samples_leaf=2, min_samples_split=2, max_features=sqrt, class_weight=balanced_subsample, criterion=gini |
| `lightgbm` | n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=20, class_weight=balanced, objective=binary, deterministic=true, force_col_wise=true |
| `mlp` | activation=relu, solver=adam, learning_rate_init=0.001, alpha=0.001, max_iter=400, early_stopping=true, validation_fraction=0.1, n_iter_no_change=20, StandardScaler in-pipeline |

Six representations x four estimators gives 24 SMILES-BERT classical runs. The
fingerprint arm is 7 further models: random forest, LightGBM and a Tanimoto SVM
across the fingerprint, descriptor and combined representations.

### 2.5 The variational quantum circuit

`src/qktox/pennylane_vqc.py` provides a frozen `VQCSpec` dataclass; the
configuration used here is built by `src/qktox/smiles_bert/quantum.py::build_spec`.

| Property | Value |
|---|---|
| Qubits | 4 |
| Layers | 2 |
| Reuploads | 1 |
| Encoding | `multi_projected`, 4 projections per qubit |
| Gate | RY |
| Entanglement | linear |
| Optimiser | adam |
| Learning rate | 0.1 |
| Epochs | 40 |
| Patience | 12 |
| Batch size | full |
| Device | `default.qubit` |
| Seeds | 20261201, 20261202, 20261203 |
| Circuit parameters | 8 |

| Readout | Readout features | Total trainable parameters |
|---|---:|---:|
| `sigmoid` | 7 | 16 (8 circuit + 8 head) |
| `overlap` | 16 | 25 (8 circuit + 17 head) |

The `sigmoid` readout maps the PauliZ observable vector to a logit through a
classical linear head. The `overlap` readout uses squared fidelities against
reference states prepared from **training molecules only**. Both readouts are
reported because the better readout reversed between inputs on training-side
evidence and the choice was not pre-registered.

**Why four projections per qubit.** With a single projection per qubit the
observable vector collapsed: per-coordinate AUROC 0.45-0.53, observable spread
0.031, logit standard deviation 0.029, and a training loss that **floored at
ln(2) = 0.6931 for every learning rate and every qubit count**. With four
projections per qubit the observable spread rises to 0.120, the logit standard
deviation to 0.524, the loss drops to 0.667 and the AUROC reaches 0.634. This is
a base-rate collapse rather than a hyperparameter problem, and any VQC result
produced before the fix measures the collapse.

**Device.** `default.qubit` and `lightning.qubit` are numerically identical for
an ideal simulation but not equally fast on this circuit: a 409-molecule PauliZ
batch takes 2.05 s on `lightning.qubit` against 0.009 s on `default.qubit`, and
the gradient evaluation 2.06 s against 0.018 s. `lightning.qubit` additionally
cannot backpropagate a state-returning QNode, so the overlap readout's QNode is
forced onto `default.qubit` with `diff_method="backprop"` regardless of the
spec's device field. Every circuit in this work therefore ran on a classical
simulator; there is no quantum hardware result.

**Verification gates** (n = 16, epsilon = 0.001):

| Representation | Loss at init | Max abs d-theta | Theta params with gradient | Max abs d-head | All parameters receive gradient |
|---|---:|---:|---:|---:|---|
| `anova_4d` | 0.678215 | 0.007021 | 8 of 8 | 0.130197 | true |
| `anova_8d` | 0.679577 | 0.006087 | 8 of 8 | 0.137245 | true |

Input sensitivity, per-dimension maximum absolute change in circuit output under
a perturbation of epsilon:

| Representation | Dim 1 | Dim 2 | Dim 3 | Dim 4 | All dimensions influence the circuit |
|---|---:|---:|---:|---:|---|
| `anova_4d` | 0.000828 | 0.000381 | 0.000937 | 0.000391 | true |
| `anova_8d` | 0.000574 | 0.000253 | 0.000676 | 0.000254 | true |

These gates confirm that every parameter and every input dimension is reachable.
They do not verify gradient correctness or information preservation; both were
demonstrated once during development and not promoted to tests (§5.6).

### 2.6 The quantum kernel track

A **separate protocol**, reported under the [KERNEL] tag and never combined with
a [TEST] or [CV] number.

| Property | Value |
|---|---|
| Dataset | `herg_karim` |
| Partitions | all five |
| Sample size | **512** (not the full cohort) |
| Folds | 5, scaffold-grouped |
| Seed | 42 |
| `C` values, quantum | 0.1, 1.0, 10.0, 100.0 |
| `C` values, classical | **1.0 only** |
| Features | **ECFP4 only**, not the combined representation |
| Feature maps | 8 summation (`hamming`, `angle`, `zz`) + 4 `projected` |
| Projection seed | 20260913, fixed, not wired to the run seed |
| Benchmark rows | 250 |

Sampling is `rng = np.random.default_rng(seed + int(split_name[-1]))` followed by
`sampled = np.sort(rng.choice(train_positions, size=512, replace=False))`. The
protocol reads only row positions in the current frozen split's train partition;
frozen validation and test labels are never requested.

**The `C` asymmetry is a real limitation.** Quantum rows received four values of
`C`; classical rows received one. Any comparison reading a quantum row's
best-`C` figure against a classical row's single-`C` figure compares different
amounts of tuning effort. Both the matched `C = 1.0` comparison and the
asymmetric one are reported below.

**The `zz` map reads only `qubits - 1` input bits.** Its entangling layer is a
linear chain of `qubits - 1` CNOT-RZ-CNOT blocks, each rotating on
`x[left % n_features]`. Direct sensitivity measurement confirms that the 4-qubit
configuration depends on exactly three input bits (indices 0, 1, 2) and the
8-qubit configuration on exactly seven (indices 0-6). The stored
`zz_q4_r1_linear` row is therefore a kernel over three input features, not four.

### 2.7 Evaluation protocol and freeze

The test partition was frozen before it was read. `FROZEN_TEST_PROTOCOL.json`,
written at `2026-12-16T21:38:05.885459+00:00` by
`scripts/smiles_bert/13_freeze_test_protocol.py`, records at freeze time:

```
test_partition_loaded: false
test_labels_loaded: false
test_features_loaded: false
test_novelty_loaded: false
validation_used_for_any_decision_here: false
```

It records 18 input checksums with `missing_inputs: []`. The ordering
freeze -> embed -> evaluate is not optional, and the freeze script's own record
of what it did not read is what makes the ordering verifiable rather than
trusted. The evaluation was written at `2026-12-16T21:52:09.207611+00:00`,
fourteen minutes after the freeze.

Five rules were recorded verbatim in the freeze: no test label is used for
selection, tuning or threshold choice; no preprocessing is refitted on the test
partition; no committed artefact is overwritten or deleted; no validation number
is described as a test number; no git commit, push, merge, reset or branch
switch.

**Threshold policy.**

| | Policy | Threshold | Applies to |
|---|---|---:|---|
| **Primary** | `fixed_0.50` | 0.50 | Every model in every arm |
| Secondary | `training_side_oof_selected` (metric `positive_f1`) | per run | Every model with stored OOF predictions |

The primary threshold is fixed in advance and reads no label of any kind. The
secondary is carried because it was already recorded and never replaces the
primary. `validation_selected_threshold_used: false`. A pre-existing
fingerprint-arm table that used validation-selected thresholds (0.453333 for
`random_forest_combined`, 0.546318 for `lightgbm_combined`, 0.494068 for
`lightgbm_descriptors`, 0.508182 for `lightgbm_fingerprints`) is left intact;
the fixed-0.50 re-scoring is a separate file.

**Metrics.** Primary: AUROC. Secondary: AUPRC, positive F1, MCC, balanced
accuracy, precision, recall, Brier score, log loss.

**Reproduction gate.** Before any model was scored on the test partition it had
to reproduce its own committed validation predictions. 36 models were checked,
**36 reproduced**, tolerance 1e-09, maximum absolute deviation
**1.1102230246251565e-16**. A model that could not reproduce its own recorded
validation prediction would have been refused, not scored.

### 2.8 Statistical analysis

The plan was written into the freeze before the test partition was loaded.

| Test | Specification |
|---|---|
| DeLong | Placement values, molecule-level paired predictions within one partition |
| Paired bootstrap | 2,000 replicates, seed 0, **scaffold groups** as units |
| Group-aware Wilcoxon | Signed-rank over per-scaffold-group differences; qualifying groups need >=2 members and both classes; minimum 5 groups; `zero_method="zsplit"` |
| Multiple testing | Holm-Bonferroni, **within family only** |
| Equivalence bound | \|d\| < 0.01 |
| Primary metric | AUROC |

The bootstrap unit is the detail that the first version of a related
publication artefact got wrong: it resampled molecules rather than scaffold
groups. That artefact was not reused.

**Pre-registered primary rows**, selected on training-side pooled
scaffold-grouped out-of-fold AUROC before the test partition was opened:

| | Key | Pooled OOF AUROC | n |
|---|---|---:|---:|
| Classical | `classical\|smiles_bert_cls_768d\|lightgbm` | 0.7433045 | 7,790 |
| Quantum | `quantum\|sigmoid\|smiles_bert_anova_4d\|20261203` | 0.6626984 | 7,790 |

No single quantum configuration is named primary across representations. On
training-side evidence the sigmoid readout's `anova_4d` and `anova_8d` differ by
a mean of -0.00008 AUROC with a standard deviation of 0.011343 across three seeds,
far inside the spread. Both are reported on test; naming one would be a
selection the evidence does not support.

| Quantum configuration | Seeds | Mean pooled OOF AUROC | Std |
|---|---:|---:|---:|
| `overlap \| anova_4d` | 3 | 0.609102 | 0.029316 |
| `overlap \| anova_8d` | 3 | 0.605094 | 0.014166 |
| `sigmoid \| anova_4d` | 3 | 0.653571 | 0.009394 |
| `sigmoid \| anova_8d` | 3 | 0.653650 | 0.002183 |

### 2.9 Novelty

```
novelty(x) = 1 - max Tanimoto similarity to the TRAINING set
```

The stored column is a **dissimilarity**: higher means less familiar. The
direction was verified by recomputation from the 7,790 training SMILES, giving a
maximum absolute deviation from the stored column of exactly 0.0. The direction
check is concrete: a molecule whose nearest training neighbour has Tanimoto 1.0
must have novelty 0 and sit in the familiar band. Nine molecules do. Those nine
are not duplicate SMILES; they are pairs differing by a ring size or bond
placement that a radius-2 Morgan fingerprint cannot distinguish, so their
Tanimoto is exactly 1.0 while their InChIKey, parent key and scaffold all differ.

Bands:

```
familiar     : novelty <= 0.4
intermediate : 0.4 < novelty <= 0.6
novel        : novelty > 0.6
```

Molecules exactly on an edge are assigned to the lower band: 8 sit exactly at the
familiar edge and 12 exactly at the intermediate edge. Degradation is
`AUROC(familiar) - AUROC(novel)`; a positive value means the model is worse on
structurally unfamiliar molecules.

---

## 3. Results

### 3.1 [TEST] The classical arms

Protocol: 2,165 frozen test molecules, `scaffold_r0`, threshold fixed at 0.50
for every model in every arm. 36 models evaluated (24 classical + 12 quantum).

| Arm | Best model | Representation | AUROC | AUPRC | Pos. F1 | MCC | Brier |
|---|---|---|---:|---:|---:|---:|---:|
| fingerprint | `random_forest_combined` | `combined` | **0.866160** | 0.859850 | 0.762391 | 0.571761 | 0.154658 |
| SMILES-BERT classical | `mlp` | `smiles_bert_cls_768d` | **0.786378** | 0.766647 | 0.696694 | 0.414490 | 0.209056 |
| SMILES-BERT quantum | `vqc ... sigmoid ... s20261203` | `smiles_bert_anova_4d` | **0.688789** | 0.650085 | 0.602173 | 0.287557 | 0.223881 |

All three rows are the same protocol and may be compared.

The fingerprint arm, 7 models:

| Model | Representation | AUROC | AUPRC | Pos. F1 | MCC | Bal. acc. | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| `random_forest_combined` | `combined` | 0.866160 | 0.859850 | 0.762391 | 0.571761 | 0.782687 | 0.154658 |
| `lightgbm_combined` | `combined` | 0.853384 | 0.846837 | 0.757789 | 0.554645 | 0.775408 | 0.155569 |
| `random_forest_fingerprints` | `fingerprints` | 0.843264 | 0.841400 | 0.736521 | 0.521833 | 0.758330 | 0.164315 |
| `tanimoto_svm_fingerprints` | `fingerprints` | 0.842158 | 0.836277 | 0.753580 | 0.538168 | 0.768165 | 0.161193 |
| `lightgbm_fingerprints` | `fingerprints` | 0.830324 | 0.829663 | 0.735992 | 0.516685 | 0.756283 | 0.167168 |
| `random_forest_descriptors` | `descriptors` | 0.799723 | 0.789181 | 0.696846 | 0.448949 | 0.722249 | 0.182766 |
| `lightgbm_descriptors` | `descriptors` | 0.769295 | 0.755730 | 0.669688 | 0.392592 | 0.694849 | 0.196045 |

The combined representation is strongest, fingerprints alone follow closely, and
descriptors alone are substantially weaker. That is the expected ordering for
hERG, where the pocket recognises specific substructures rather than bulk
physicochemical properties.

Per-representation aggregates for the 24 SMILES-BERT classical models:

| Representation | n | Best AUROC | Best model | Mean AUROC | Worst AUROC |
|---|---:|---:|---|---:|---:|
| `smiles_bert_anova_4d` | 4 | 0.686826 | `mlp` | 0.675316 | 0.662908 |
| `smiles_bert_anova_8d` | 4 | 0.695800 | `random_forest` | 0.688318 | 0.681300 |
| `smiles_bert_cls_768d` | 4 | 0.786378 | `mlp` | 0.772677 | 0.749180 |
| `smiles_bert_pca_16d` | 4 | 0.736048 | `random_forest` | 0.716761 | 0.695318 |
| `smiles_bert_pca_4d` | 4 | 0.678795 | `mlp` | 0.663348 | 0.649050 |
| `smiles_bert_pca_8d` | 4 | 0.696970 | `random_forest` | 0.689517 | 0.683242 |

The unreduced 768-dimensional embedding is the strongest SMILES-BERT
representation on every aggregate and every reduction loses information. This is
expected and is not a defect: the reductions exist so that a 4-qubit circuit can
consume the representation at all. A frozen pretrained SMILES encoder does not
beat a substructure fingerprint on this endpoint (0.786378 against 0.866160).

### 3.2 [TEST] The quantum arm, and what makes the comparison fair

The 12 quantum runs:

| Representation | Readout | Seed | AUROC | AUPRC | Pos. F1 | MCC | Bal. acc. | Epochs | Best epoch |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `smiles_bert_anova_4d` | `sigmoid` | 20261203 | 0.688789 | 0.650085 | 0.602173 | 0.287557 | 0.641639 | 40 | 38 |
| `smiles_bert_anova_4d` | `sigmoid` | 20261202 | 0.682479 | 0.646844 | 0.606183 | 0.279808 | 0.638647 | 40 | 40 |
| `smiles_bert_anova_4d` | `sigmoid` | 20261201 | 0.676950 | 0.646433 | 0.607161 | 0.277947 | 0.637900 | 40 | 36 |
| `smiles_bert_anova_8d` | `sigmoid` | 20261203 | 0.673913 | 0.643647 | 0.621048 | 0.258231 | 0.629210 | 29 | 17 |
| `smiles_bert_anova_8d` | `sigmoid` | 20261201 | 0.671916 | 0.643261 | 0.597030 | 0.245677 | 0.622366 | 40 | 39 |
| `smiles_bert_anova_4d` | `overlap` | 20261203 | 0.671370 | 0.633759 | 0.282190 | 0.171516 | 0.555423 | 20 | 8 |
| `smiles_bert_anova_4d` | `overlap` | 20261202 | 0.668824 | 0.631459 | 0.613985 | 0.254494 | 0.627272 | 40 | 39 |
| `smiles_bert_anova_8d` | `sigmoid` | 20261202 | 0.665409 | 0.638212 | 0.606903 | 0.241489 | 0.620761 | 40 | 40 |
| `smiles_bert_anova_4d` | `overlap` | 20261201 | 0.657562 | 0.620616 | 0.649733 | 0.033246 | 0.502937 | 19 | 7 |
| `smiles_bert_anova_8d` | `overlap` | 20261203 | 0.626590 | 0.594269 | 0.652570 | 0.098405 | 0.523563 | 19 | 7 |
| `smiles_bert_anova_8d` | `overlap` | 20261201 | 0.608117 | 0.574358 | 0.648271 | 0.038789 | 0.505999 | 19 | 7 |
| `smiles_bert_anova_8d` | `overlap` | 20261202 | 0.587463 | 0.538369 | 0.084433 | 0.008264 | 0.501702 | 19 | 7 |

**What is fair.** A 4-qubit circuit holds 16 amplitudes, so the quantum arm
necessarily consumes a 4- or 8-dimensional view. Every quantum-versus-classical
comparison in this paper is matched: a quantum model on `anova_4d` is compared
against a classical model on `anova_4d`, never against one on 768 dimensions.
Both arms consume the identical matrix and the identical training-fitted
projection.

**What is not fair, and is disclosed.** The `unmatched_reference` family
compares the unreduced 768-dimensional classical model against the quantum arm.
Both rows are significant in the classical arm's favour (mean difference
0.097090), and both are labelled `matched: no` because the two arms consume
different representations.

**Readout non-comparability.** The overlap and sigmoid readouts produce output
distributions of very different width: the sigmoid standard deviation is 3.1x the
overlap standard deviation on `anova_4d` and 10.1x on `anova_8d`. A fixed 0.50
threshold therefore sits at a different effective operating point for each
readout. The consequence is visible in the confusion matrices: `anova_8d` overlap
seed 20261202 predicts negative for 2,069 of 2,165 molecules (TN 1076 / FN 993)
and scores AUROC 0.587463 with F1 0.084433 and MCC 0.008264. Threshold-dependent
metrics are therefore **not** compared between readouts; AUROC and AUPRC are
threshold-free and are compared. Every quantum-versus-classical comparison in
this paper is made on AUROC for this reason.

### 3.3 [TEST] The statistical comparison

The pre-registered primary comparison:

| | |
|---|---|
| Model A | `classical\|smiles_bert_anova_4d\|logistic_regression` |
| Model B | `quantum\|smiles_bert_anova_4d\|sigmoid\|20261203` |
| Matched | yes |
| AUROC A | 0.685541 |
| AUROC B | 0.688789 |
| A - B | **-0.003248** |
| Scaffold-grouped bootstrap 95% CI | [-0.0076, +0.0009] |
| DeLong p | 0.057528 (Holm 0.057838) |
| Bootstrap p | 0.125 (Holm 0.214) |
| Group-aware p | 0.922906 |
| Qualifying groups | 98 |
| Significant after Holm | **no** |
| Classification | **practically_equivalent** |

This is the headline statistical result of the paper, and it is a null. On
matched features the quantum circuit and the classical model are not
distinguishable.

**The two tests disagree, and that is the finding.**

| Outcome | Count of 31 |
|---|---:|
| DeLong-significant after Holm | 16 |
| Group-aware p < 0.05 | 5 |
| Significant by both | 5 |
| DeLong-significant but group-aware null | 11 |
| Non-significant by both | 15 |

The cause is structural. DeLong treats the 2,165 molecules as independent
observations; the Wilcoxon test resamples the 1,182 scaffold groups and finds
that only **98** carry enough information to contribute a paired difference at
all (a group needs at least two members and both classes). When the effective
number of independent units is 98 rather than 2,165, a 0.028 difference is not
surprising: `anova_4d LR` against `anova_4d overlap s20261201` gives A-B =
+0.027979, DeLong Holm p = 2.627e-03, group p = 0.55999. Both columns are
reported throughout and neither is suppressed.

Family summary (Holm correction applied within family only):

| Family | Matched | Classification | n | Mean abs. difference | Max abs. difference | Significant after Holm |
|---|---|---|---:|---:|---:|---:|
| `all_classical_baselines` | yes | `inconclusive` | 3 | 0.011911 | 0.015132 | 0 |
| `all_classical_baselines` | yes | `practically_equivalent` | 2 | 0.002605 | 0.003248 | 0 |
| `all_classical_baselines` | yes | `significant` | 3 | 0.023523 | 0.025881 | 1 |
| `fingerprint_vs_smiles_bert` | no | `inconclusive` | 1 | 0.009145 | 0.009145 | 0 |
| `fingerprint_vs_smiles_bert` | no | `significant` | 6 | 0.060728 | 0.087719 | 6 |
| `primary_matched` | yes | `inconclusive` | 1 | 0.015132 | 0.015132 | 0 |
| `primary_matched` | yes | `practically_equivalent` | 1 | 0.003248 | 0.003248 | 0 |
| `secondary_matched` | yes | `inconclusive` | 3 | 0.015478 | 0.017130 | 0 |
| `secondary_matched` | yes | `practically_equivalent` | 2 | 0.003155 | 0.003248 | 0 |
| `secondary_matched` | yes | `significant` | 7 | 0.045984 | 0.101582 | 7 |
| `unmatched_reference` | no | `significant` | 2 | 0.097090 | 0.104528 | 2 |

Every `significant` row in `secondary_matched` is in the classical model's
favour. No matched comparison is significant in the quantum arm's favour.

**Two reporting defects were found and corrected.** The first version of the
paired-comparison table stored `group_aware_qualifying_groups` as 1182 (the
number of bootstrap resampling units) where 98 groups qualified, and stored
`n_scaffold_groups` as 1182 where the manifest records 1186. Both were corrected
into a new versioned namespace (`statistics_corrected_v2/`), with the original
file preserved untouched. Neither affected a p-value, an interval or a
classification. Independent re-verification of the corrected table found a
maximum AUROC delta of 2.22e-16, a maximum DeLong p delta of 9.91e-17 and a
maximum group-aware p delta of 1.11e-16, with all classifications unchanged.

### 3.4 [KERNEL] The quantum kernel track

At the matched `C = 1.0`, mean AUROC over five partitions:

| Feature map | r0 | r1 | r2 | r3 | r4 | mean |
|---|---:|---:|---:|---:|---:|---:|
| `angle_q4_r1_linear` | 0.4749 | 0.4876 | 0.5132 | 0.4953 | 0.4614 | 0.4865 |
| `angle_q4_r2_linear` | 0.4762 | 0.5026 | 0.4825 | 0.4730 | 0.4740 | 0.4817 |
| `hamming_q4_r1_linear` | 0.4753 | 0.4900 | 0.4942 | 0.4938 | 0.4604 | 0.4827 |
| `hamming_q4_r1_ring` | 0.4740 | 0.4904 | 0.4942 | 0.4938 | 0.4607 | 0.4826 |
| `hamming_q4_r2_linear` | 0.4672 | 0.4898 | 0.4913 | 0.4839 | 0.4575 | 0.4780 |
| `hamming_q6_r1_linear` | 0.4810 | 0.4986 | 0.5586 | 0.4859 | 0.4956 | 0.5040 |
| `hamming_q8_r1_linear` | 0.5243 | 0.5601 | 0.5071 | 0.5452 | 0.4631 | 0.5200 |
| `projected_q10_r1_linear` | 0.7145 | 0.7272 | 0.7008 | 0.7113 | 0.7290 | 0.7166 |
| `projected_q10_r2_linear` | 0.7145 | 0.7272 | 0.7008 | 0.7113 | 0.7290 | 0.7166 |
| `projected_q12_r1_linear` | 0.7294 | 0.7073 | 0.7104 | 0.7154 | 0.7159 | 0.7157 |
| `projected_q8_r1_linear` | 0.6933 | 0.6870 | 0.6488 | 0.6943 | 0.7144 | 0.6876 |
| `zz_q4_r1_linear` | 0.4753 | 0.5300 | 0.4726 | 0.4848 | 0.5063 | 0.4938 |
| **classical `rbf`** | 0.7207 | 0.7164 | 0.7056 | 0.7065 | 0.7222 | 0.7143 |
| **classical `tanimoto`** | 0.7226 | 0.7226 | 0.7040 | 0.7022 | 0.7198 | 0.7142 |

The eight summation maps sit at 0.4780-0.5200, which is chance. The four
projected maps sit at 0.6876-0.7166, level with the two classical kernels.

**The margin depends entirely on how the map is selected.** Three selections
from the same 250-row table give three answers.

*Selection A — a fixed map at C = 1.0*, mean over five partitions, against the
best classical kernel mean:

| Fixed projected map | Mean AUROC | Delta vs best classical | Partitions where quantum wins |
|---|---:|---:|---:|
| `projected_q10_r1_linear` | 0.716567 | +0.000662 | 3 of 5 |
| `projected_q12_r1_linear` | 0.715685 | -0.000219 | 3 of 5 |
| `projected_q8_r1_linear` | 0.687573 | -0.028331 | 0 of 5 |

*Selection B — best projected map chosen separately per partition:*

| Partition | Best quantum map | Quantum AUROC | Best classical kernel | Classical AUROC | Delta |
|---|---|---:|---|---:|---:|
| `scaffold_r0` | `projected_q12_r1_linear` | 0.729384 | `tanimoto` | 0.722560 | +0.006824 |
| `scaffold_r1` | `projected_q10_r1_linear` | 0.727212 | `tanimoto` | 0.722622 | +0.004590 |
| `scaffold_r2` | `projected_q12_r1_linear` | 0.710412 | `rbf` | 0.705576 | +0.004837 |
| `scaffold_r3` | `projected_q12_r1_linear` | 0.715439 | `rbf` | 0.706537 | +0.008902 |
| `scaffold_r4` | `projected_q10_r1_linear` | 0.729018 | `rbf` | 0.722227 | +0.006791 |
| **mean** | | | | | **+0.006389** |

*Selection C — best of the four projected maps at fixed C = 1.0:* best fixed map
mean 0.716567 against best classical mean 0.714280, a difference of +0.002287.

*Allowing each quantum map its own best C* (the asymmetric comparison) gives a
mean delta of **+0.011281**, with r4 contributing +0.028953. This figure is
inflated by the four-fold `C` advantage the quantum side was given and should
not be quoted as a like-for-like comparison.

Three cautions follow. The +0.006389 headline requires picking a different map on
each partition after seeing that partition's result, so a fixed configuration
cannot reproduce it. The +0.002287 fixed-map figure itself involves selecting
the best fixed map after seeing the five-partition mean. And the margin is
smaller than the same map's variation across partitions: at C = 1.0,
`projected_q10_r1_linear` ranges 0.700817-0.729018 (range 0.028201) and
`projected_q12_r1_linear` ranges 0.707284-0.729384 (range 0.022101). **Both
within-map ranges exceed the +0.006389 margin.**

For scale, random forest's across-partition stability range on the classical
benchmark is 0.012125 (min 0.844652, max 0.856778, std 0.004404), so the kernel
margin is half of one partition's stability range.

No p-value is attached to any kernel figure: the kernel track stores aggregate
metrics, not per-molecule out-of-fold predictions, so no DeLong, bootstrap or
Wilcoxon test can be run on it. The kernel margins are descriptive differences
of means.

### 3.5 [KERNEL] The encoding defect

The original feature map **summed** the input features belonging to each qubit
into a single rotation angle. On a 2,048-bit fingerprint over 8 qubits that
collapses 2,048 binary values into 8 angles, and the only surviving information
is *how many* bits are set in each block, not *which* bits. Two molecules
differing in a single bit position produced a fidelity of 1.0 to
floating-point noise.

Kernel diagnostics:

| Partition | Map | Qubits | n | Pearson r vs Tanimoto | Spearman | SVM: quantum | SVM: Tanimoto | SVM: random control |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `scaffold_r0` | `hamming` | 8 | 256 | **0.0432** | -0.0124 | 0.4978 | 0.7456 | 0.5917 |
| `scaffold_r0` | `projected` | 10 | 256 | **0.9179** | 0.8843 | 0.7707 | 0.7456 | 0.5237 |
| `scaffold_r0` | `projected` | 12 | 256 | 0.1199 | 0.0936 | 0.3979 | 0.7456 | 0.3787 |
| `scaffold_r0` | `projected` | 16 | 256 | 0.0732 | 0.0264 | 0.6420 | 0.7456 | 0.6982 |
| `scaffold_r0` | `projected` | 8 | 256 | 0.7992 | 0.6902 | 0.7530 | 0.7456 | 0.5562 |
| `scaffold_r1` | `projected` | 10 | 384 | **0.9281** | 0.8923 | 0.7364 | 0.7344 | 0.5976 |

The failure is **silent**. Every one of the 60 kernel diagnostic rows has a
symmetry error of exactly 0.0, a diagonal mean of exactly 1.0, and a centred
minimum eigenvalue at the -1e-13 to -1e-15 level, so every matrix is a valid
positive semi-definite kernel. The SVM trains. The AUROC comes back near chance.
Nothing in the structural checks says that 2,048 of 2,048 bits were discarded.

The `Off-diagonal mean` column is the more informative structural signal: the
`zz` map's 0.712031 means every pair of molecules looks 71% similar regardless of
structure, and `hamming_q8`'s 0.004036 means almost no pair does. Both are
degenerate in opposite directions and both score at chance. The working
projected maps sit at 0.048562-0.054190.

**The property is configuration-dependent and must never be stated without the
qubit count.** The projected encoding restores Tanimoto-level kernel similarity
at 8 and 10 qubits (Pearson 0.7992 and 0.9179) and does not at 12 and 16 qubits
(0.1199 and 0.0732). At 16 qubits the **random control scores higher than the
quantum map** (0.6982 against 0.6420).

The corrected `projected` map puts a random projection of the full fingerprint
into the amplitude register, so every input bit carries its own weight. The
default was changed from `hamming` to `projected`; the summation maps were
retained so the historical benchmark rows stay reproducible.

**`reps` is structurally invisible to a projected fidelity kernel.** For a state
`|psi(x,theta)> = W(theta) E(x) |0>`, the fidelity
`|<W psi|W psi'>|^2 = |<psi|psi'>|^2`, because the extra layers are
input-independent and therefore unitary. Measured: prepared states at reps=1 and
reps=2 differ by 0.296, state Gram matrices differ by 6.7e-16, and fidelity
kernel matrices differ by 1.3e-15. The `hamming` map moves by 0.0727 under the
same change, proving the measurement can detect a real difference and that the
invariance is map-specific.

A precise statement about the two duplicate rows: comparing the 20 rows of
`projected_q10_r1_linear` and `projected_q10_r2_linear` cell by cell, all 18
discrimination and classification metric columns are **exactly identical**
(difference 0.0), while the Brier and log-loss columns differ in 49 of 440 cells
with a maximum absolute difference of 2.288686827695008e-06. They are the same
experiment run twice, identical on discrimination metrics and differing on
calibration metrics at floating-point and solver-noise scale.

### 3.6 [TEST] Molecular novelty

Band geometry on the primary partition (identical for every arm, one test
partition):

| Band | n | Positives | Negatives | Positive rate | Scaffold groups |
|---|---:|---:|---:|---:|---:|
| familiar | 1416 | 710 | 706 | 0.5014 | 771 |
| intermediate | 458 | 236 | 222 | 0.5153 | 286 |
| novel | 291 | 95 | 196 | 0.3265 | 218 |
| all | 2165 | 1041 | 1124 | 0.4808 | 1182 |

The per-band group counts sum to 1,275 against a partition total of 1,182
because 90 groups span more than one band. Of those, 5 span familiar and novel
(these make AUROC(familiar) and AUROC(novel) dependent, so both bands are
recomputed inside each bootstrap replicate), 71 span familiar and intermediate,
and 20 span intermediate and novel.

Degradation by arm:

| Arm | n models | min | median | max |
|---|---:|---:|---:|---:|
| fingerprint | 7 | 0.056558 | 0.118200 | 0.178357 |
| SMILES-BERT classical | 24 | -0.016920 | 0.044090 | 0.095641 |
| SMILES-BERT quantum | 12 | 0.001321 | 0.044315 | 0.072894 |

**41 of 43 models show positive degradation.** The two exceptions are
`smiles_bert_pca_16d` mlp (-0.016920) and `smiles_bert_pca_8d` mlp (-0.016518),
both small and both inside their own intervals.

**The quantum arm degrades least, and that is a base effect rather than
robustness:**

| Arm (best model) | Familiar AUROC | Novel AUROC | Degradation |
|---|---:|---:|---:|
| Fingerprint `random_forest_combined` | 0.883804 | 0.753142 | 0.130662 |
| SMILES-BERT `cls_768d` MLP | 0.798335 | 0.703826 | 0.094509 |
| Quantum `anova_4d` sigmoid s20261203 | 0.699497 | 0.654082 | 0.045415 |

A model scoring 0.6995 on familiar molecules has less room to fall than one
scoring 0.8838. The quantum arm is **worse in both bands**. Any presentation of
the degradation column without the base column is misleading.

Per-band intervals for the fingerprint arm:

| Model | Band | n | Positive rate | AUROC | 95% CI | Pos. F1 | MCC |
|---|---|---:|---:|---:|---|---:|---:|
| `random_forest_combined` | `familiar` | 1416 | 0.501412 | 0.883804 | [0.853828, 0.911264] | 0.798834 | 0.611648 |
| `random_forest_combined` | `intermediate` | 458 | 0.515284 | 0.851676 | [0.801088, 0.898554] | 0.745283 | 0.542879 |
| `random_forest_combined` | `novel` | 291 | 0.326460 | 0.753142 | [0.681175, 0.819012] | 0.496894 | 0.322940 |
| `tanimoto_svm_fingerprints` | `familiar` | 1416 | 0.501412 | 0.867616 | [0.839950, 0.894075] | 0.791726 | 0.587787 |
| `tanimoto_svm_fingerprints` | `intermediate` | 458 | 0.515284 | 0.828161 | [0.775914, 0.874506] | 0.731034 | 0.497606 |
| `tanimoto_svm_fingerprints` | `novel` | 291 | 0.326460 | 0.689259 | [0.605515, 0.776174] | 0.521277 | 0.292925 |

Bootstrap CI widths across models (min / median / max):

| Band | Min | Median | Max |
|---|---:|---:|---:|
| Whole test set | 0.046599 | 0.058713 | 0.068332 |
| Familiar | 0.054125 | 0.076855 | 0.085987 |
| Intermediate | 0.088496 | 0.112891 | 0.139604 |
| Novel | 0.127029 | 0.148839 | 0.174452 |

**The difference-in-differences between arms is unresolvable.** All 13
comparisons are inconclusive and every interval spans zero; widths range from
0.022539 to 0.163992. The largest effect measured is `cls_768d` LightGBM against
`random_forest_combined` at -0.056761 with CI [-0.116363, +0.000147], and it
still spans zero. This dataset cannot answer whether SMILES-BERT representations
degrade differently from fingerprints on novel molecules.

**The novel band is small and confounded.** It holds 291 molecules in 218
scaffold groups (95 positives, 196 negatives). A class-balance test across bands
gives chi-square 32.359804 on 2 degrees of freedom, p = 9.400648e-08, so band
membership is associated with the label. AUROC is invariant to class ratio, so
the degradation measurements are not invalidated; threshold-dependent metrics
are directly affected. The novel band's positive rate is also unstable across
partitions: 0.326460 (r0), 0.295533 (r1), 0.345930 (r2), 0.297619 (r3),
0.479885 (r4). The smallest novel-band difference this dataset can resolve is
approximately 0.10 AUROC.

**The one strong form of the novelty finding** comes from the fingerprint arm,
which has molecule-level predictions and novelty bands on all five partitions:
**35 of 35 model x partition cells show positive degradation**, from a minimum
of 0.0486 to a maximum of 0.2142. The r0 values were validated against the
stored fingerprint-arm table, with all 21 band sizes matching and all 21 AUROCs
matching to a maximum deviation of 4.56e-07.

### 3.7 [CV] The corrected fold-specific cross-validation

Training-side scaffold-grouped 3-fold CV on the 7,790 training molecules, with
scaler, PCA and ANOVA fitted **inside each training fold**. This is a
training-side estimate and was never used to select a model for the test set.

The original protocol fitted the scaler, PCA and ANOVA on the full training set
before splitting into folds. Reference model: logistic regression, 3 folds, fold
seed 20261216, `folds_identical_across_protocols: true`.

| Representation | Recorded mean | Corrected mean | Mean shift | Recorded pooled | Corrected pooled | Pooled shift |
|---|---:|---:|---:|---:|---:|---:|
| `pca_4d` | 0.657342 | 0.657399 | +0.000056 | 0.656787 | 0.656886 | +0.000099 |
| `pca_8d` | 0.670499 | 0.668765 | -0.001734 | 0.669239 | 0.668443 | -0.000795 |
| `anova_4d` | 0.662748 | 0.654976 | **-0.007772** | 0.662249 | 0.654497 | **-0.007752** |
| `anova_8d` | 0.669129 | 0.663829 | -0.005300 | 0.668730 | 0.663499 | -0.005231 |
| `pca_16d` | 0.680913 | 0.680946 | +0.000033 | 0.678948 | 0.678965 | +0.000016 |

`every_representation_optimistic_under_recorded_protocol: false` — the PCA rows
were slightly *pessimistic* under the recorded protocol, which is a real finding
rather than a rounding artefact. Mean fold shift across the five is -0.002943;
pooled OOF shift -0.002733.

**ANOVA selection is unstable, and that is why it moved most.**

| Representation | Distinct indices across 3 folds | Common to every fold | Pairwise Jaccard min | Pairwise Jaccard mean | Fully stable |
|---|---:|---|---:|---:|---|
| `anova_4d` | 7 | 1 (`194`) | 0.142857 | 0.358730 | **no** |
| `anova_8d` | 12 | 5 (`117, 132, 194, 216, 394`) | 0.454545 | 0.551515 | **no** |

`anova_4d`'s per-fold index sets were `[117,194,689,723]`, `[132,194,216,394]`
and `[117,194,394,723]`. A feature selection that changes almost entirely between
folds cannot have its leakage cost bounded in advance.

**The correction changed no selection.** Independent verification
(`FOLD_CV_INDEPENDENT_VERIFICATION.json`, 11 verdict booleans, all true, built
from scikit-learn primitives rather than by importing the original module)
reports `reduction_fitted_inside_each_training_fold: true`,
`held_out_rows_cannot_move_the_fold: true`,
`held_out_labels_cannot_move_the_fold: true`,
`every_fold_scaffold_disjoint: true`, `selected_indices_match_audit: true`,
`training_rows_exclude_validation_and_test: true`, and maximum fold, mean-fold
and pooled-OOF AUROC deltas of exactly 0.0 at tolerance 1e-09.

The ranking changed only at the bottom: recorded order
`[pca_16d, pca_8d, anova_8d, anova_4d, pca_4d]`, corrected order
`[pca_16d, pca_8d, anova_8d, pca_4d, anova_4d]`, with
`recorded_best == corrected_best == pca_16d`. The unreduced 768-dimensional arm
was never affected (recorded 0.7208041 against recomputed 0.7208841, delta
8.0e-05, caused by passing cached float32 embeddings to an estimator that
normally casts to float64).

A non-vacuity control confirms the test can fail: across 15 fold records,
held-out perturbation deltas are all 0.0 while training perturbation moves the
scaler mean by 1000.0000000000006 and the reducer parameters by approximately
4.72e-16.

### 3.8 Cost

| Model | Fit seconds | Notes |
|---|---|---:|
| VQC, sigmoid readout | 12.17 - 17.32 | + 28.06 - 38.69 s OOF wall, 3 folds |
| VQC, overlap readout | 7.67 - 19.17 | + 22.77 - 32.26 s OOF wall, 3 folds |
| Classical `logistic_regression` (reduced) | 0.011 - 0.015 | |
| Classical `lightgbm` (reduced) | 0.21 - 0.76 | |
| Classical `mlp` (reduced) | 1.51 - 2.55 | |
| Classical `random_forest` (reduced) | 4.71 - 8.28 | |
| Classical `random_forest` (768-d) | 50.55 | the slowest classical row |
| Classical `lightgbm` (768-d) | 27.51 | |
| Classical `mlp` (768-d) | 8.78 | |
| Classical `logistic_regression` (768-d) | 1.68 | |

**The quantum-to-classical cost ratio is estimator-dependent, not a single
number.** Measured quantum-minimum-fit divided by classical-fit, by
representation and estimator:

| Representation | Classical estimator | Ratio range |
|---|---|---|
| `anova_4d` | Logistic regression | 599.51 - 1270.64x |
| `anova_4d` | Random forest | 1.64 - 3.48x |
| `anova_4d` | LightGBM | 42.60 - 90.30x |
| `anova_4d` | MLP | 5.54 - 11.75x |
| `anova_8d` | Logistic regression | 572.15 - 1280.33x |
| `anova_8d` | Random forest | 1.48 - 3.31x |
| `anova_8d` | LightGBM | 18.09 - 40.48x |
| `anova_8d` | MLP | 3.99 - 8.94x |

On the kernel track the quantum kernel build costs 412.93-720.88 s per partition
across all 12 maps, against a classical SVM fit summed over 5 folds of 23.83 s
(rbf) and 5.60 s (tanimoto). Most of that build time is spent on the eight
defective summation maps (69.39-79.90 s each) rather than on the four projected
maps that work (6.40-9.79 s each).

Quantum is more expensive here, and it does not buy accuracy.

### 3.9 Verification summary

| Check | Result |
|---|---|
| Models refitted and compared with committed validation predictions | 36 checked, **36 reproduced**, max deviation 1.1102230246251565e-16 |
| Frozen input checksums | 18 of 18 match, 0 mismatched |
| Partitions disjoint and covering the cohort | yes (2,165 / 7,790 / 869) |
| Test molecules | 2,165 (1,041 positive / 1,124 negative) |
| Classical metric reproduction, max deviation | 8.881784197001252e-16 |
| Quantum metric reproduction, max deviation | 1.1102230246251565e-16 |
| Confusion matrices | 36 rows, all sum to 2,165 |
| Thresholds | `[0.5]`, policies `["fixed_0.50"]` |
| `test_used_for_selection` / `_tuning` / `_threshold` | false / false / false |
| `preprocessing_refitted_on_test` | false |
| `committed_artefacts_modified` | false |
| Fingerprint arm fixed-threshold re-scoring | 7 rows, `auroc_recomputed_deviation: 0.0`, `reproduces_committed_table: True` |
| Test suite | 369 passed, 2 skipped, 0 failed |

The two skipped tests are because Qiskit is absent from the environment.

---

## 4. Discussion

### 4.1 The answer

Quantum machine learning offers no measurable predictive or generalisation
benefit over classical methods for hERG blockade prediction on this benchmark.
On matched features the quantum circuit and the classical model are practically
equivalent and the scaffold-group-aware test cannot separate them. Against the
strongest arm in the study the quantum arm trails by 0.177 AUROC. Every arm
degrades on structurally unfamiliar molecules, and the quantum arm's smaller
absolute drop is an artefact of starting lower, not evidence of robustness.

A negative result is an acceptable outcome, and this one is unusually
well-supported: it is pre-registered, measured on a held-out test set that the
quantum arm never influenced, reproduced to machine precision, and reported with
the scaffold-group-aware statistic that the benchmark's own splitting design
demands.

### 4.2 Why the two statistical tests disagree

The disagreement between the molecule-level and group-level tests is not a
defect in either. They answer different questions. DeLong asks whether the
difference between two AUROCs is detectable if the 2,165 molecules are
independent; the group-aware test asks whether it is detectable if the 1,182
scaffold groups are the independent units. On a scaffold-split benchmark the
second is the chemically honest question, and the answer is that only 98 groups
carry enough information to contribute at all.

The practical consequence is that 11 of 31 comparisons are significant at the
molecule level and null at the group level, and every quantum-versus-classical
matched comparison falls into that category. A paper that quoted only the DeLong
column would overstate the quantum result in one direction and understate the
classical result in the other. Both columns are reported throughout.

### 4.3 The encoding defect is the transferable finding

The difference between a quantum fidelity kernel that carries molecular
information and one that carries none was a two-line encoding choice: summing
features into a rotation angle rather than projecting them into an amplitude. The
failure is silent — the matrix is symmetric, has a unit diagonal, is positive
semi-definite both raw and centred, the SVM trains, and the AUROC comes back near
chance. The kernel-versus-Tanimoto correlation diagnostic (0.043 broken, 0.918
fixed) is the cheapest possible test, and it should be run before anything else
is trusted.

This is not a quantum result. It is a quantum-kernel-engineering result, and it
generalises to any quantum kernel built on high-dimensional binary molecular
features. The `zz` map is a sharper version of the same lesson: it reads
`qubits - 1` of 2,048 input bits and discards the rest before the circuit sees
them.

### 4.4 Why a frozen SMILES encoder does not beat a fingerprint here

ECFP4 encodes circular substructures, and hERG binding is largely a matter of
specific substructures — a basic amine at the right distance from an aromatic
system, a particular linker geometry. A substructure fingerprint is therefore
close to a purpose-built representation for this endpoint, and a general-purpose
molecular language model has to beat a representation that already encodes the
right chemistry. Without fine-tuning, it does not: 0.786378 against 0.866160.

This is a statement about a frozen encoder on one endpoint, not about transformer
representations in general.

### 4.5 A methodological lesson about leakage

Fitting the dimensionality reduction outside the cross-validation folds was a
genuine leak, worth up to 0.0078 mean-fold AUROC. Correcting it changed no model
selection on any of five representations. The lesson is not that leakage does not
matter; it is that leakage's cost depends on how close the candidates are, and
the honest thing is to measure the correction rather than assert either
direction. The repository measures it, publishes both sets of numbers, and
records that nothing moved.

---

## 5. Limitations

The full measured list is in `10_RESEARCH_LIMITATIONS.md`. The ones that bound
what this paper can claim:

### 5.1 The label rule is unverifiable from the repository

The raw table carries only `Drug_ID`, `Drug` and `Y`. The concentration
threshold commonly cited for this dataset is not recorded anywhere in the
repository. This paper predicts the label as distributed; it does not predict
blockade at any particular concentration, and it makes no potency,
dose-response or rank-ordering claim.

### 5.2 The five partitions are five views of one benchmark

Pairwise training Jaccard is 0.5533-0.5719. No confidence interval derived from
the five partitions alone is valid, and no quantity here is reported as a
standard error over replicates.

### 5.3 There is no independent external validation

The one external hERG set examined (553 molecules, 371 positive / 182 negative)
overlaps the benchmark at 52.98% by exact InChIKey, 74.68% by exact-or-parent,
and 87.34% at any identity level, leaving 70 genuinely independent molecules
(23 positive / 47 negative) with 82 label conflicts among the overlapping ones.
Between 67 and 93 external molecules sit inside each partition's frozen test set.
An unstratified external score would mostly re-score the test set, so scoring was
deferred and the audit is reported instead.

### 5.4 There is no quantum hardware result and no GPU

Every circuit ran on a classical simulator, on six CPU cores. The kernels here
are noiseless; nothing in this work measures shot noise or coherence limits. The
hardware was also the binding constraint on the experiment decision matrix.

### 5.5 The encoder was never fine-tuned

ChemBERTa was frozen throughout. The SMILES-BERT arm measures an off-the-shelf
encoder, not the best achievable transformer baseline.

### 5.6 Quantum implementation limitations

- **The projection seed is fixed at 20260913** and is not wired to the run seed.
  `reduced_checksum` and `angle_checksum` are identical across all three
  quantum seeds, so the three seeds vary parameter initialisation and data
  ordering, not the encoding. The reported across-seed spread
  (e.g. `anova_4d` sigmoid mean 0.682739, std 0.005924, range 0.011839 on
  [TEST]) is therefore a **lower bound** on the true variability.
- **Overlap reference states were prepared with untrained theta.** The reference
  *selection* is theta-invariant (with `reuploads = 1` the centroid score is
  invariant to the parameter-dependent unitary; selection is identical at theta
  +1.0, -1.5, zeros and five random thetas, with centroid-score Spearman 1.0),
  so the proposed fix of re-selecting references with trained theta cannot change
  which molecules are selected. It could only change the reference states.
- **Overlap and sigmoid readouts are not comparable on threshold-dependent
  metrics** (§3.2).
- **The gradient and sensitivity gates verify reachability, not correctness.** A
  finite-difference cross-check (max relative error 4.7e-08 for theta, 2.6e-09
  for the head) and a state-similarity Spearman check (+0.5658, p = 1.9e-96) were
  run as prototypes but not promoted to tests, after an earlier observable-QNode
  prototype produced impossible fidelity values up to 15.06.
- **RDKit and `lightning.qubit` cannot be imported in the same process**
  (segfault, exit 139 / `0xC0000005`), for every tested gate set, qubit count,
  import order, thread setting and RDKit submodule. This is pre-existing and not
  fixable from Python; the test suite redirects to `default.qubit` and one
  subprocess test probes the conflict.

### 5.7 Statistical and kernel limitations

- **Only 98 scaffold groups are informative** for the group-aware test.
- **The kernel `C` search was asymmetric**: four values for quantum, one for
  classical.
- **The kernel margin depends on the selection structure** (§3.4). The +0.006389
  headline is a per-partition best-map selection; fixed-map margins are
  +0.000662, -0.000219 and -0.028331.
- **No kernel p-value exists**: the track stores no per-molecule out-of-fold
  predictions.
- **The kernel protocol is 512 molecules**, not the cohort, and uses ECFP4 only.
- **The projected encoding's Tanimoto correlation is configuration-dependent**
  and fails at 12 and 16 qubits, where at 16 qubits the random control scores
  higher than the quantum map.

### 5.8 Novelty limitations

The novel band holds 291 molecules in 218 groups. Its bootstrap CI widths are
0.127029-0.174452, so no difference smaller than about 0.10 AUROC should be
interpreted there. Band membership is associated with the label (p = 9.4e-08),
and the novel band's positive rate swings from 0.2955 to 0.4799 across
partitions. No difference-in-differences comparison between arms is resolvable;
all 13 intervals span zero.

### 5.9 Environment and repository limitations

`requirements.txt` pins numpy 2.4.6, pandas 3.1.0 and rdkit 2026.9.1 while the
environment that produced these results has numpy 1.26.4, pandas 2.2.3 and rdkit
2022.09.5, so a clean install from that file would not reproduce this work.
`torch` and `transformers` are absent from the primary environment by design, so
the encoder and the quantum simulator cannot run in one environment. Six virtual
environments exist and one of them is empty. The frozen-test result set, the
corrected statistics, both verification namespaces and the 16 scripts that
produce them are **untracked**; `git ls-files reports/` and `git ls-files
results/smiles_bert_hybrid/final_test` both return nothing. Three tracked
documents (`docs/limitations.md`, `docs/reproducibility.md`,
`docs/data_dictionary.md`) are stale and must not be cited.

---

## 6. Conclusion

On a scaffold-split hERG benchmark of 10,824 molecules, with 43 models evaluated
on a 2,165-molecule test partition that was frozen before it was read and that no
decision ever used, quantum machine learning offers no measurable predictive or
generalisation benefit over classical methods. The best classical model reaches
0.866160 AUROC, the best frozen-embedding classical model 0.786378, and the best
quantum circuit 0.688789. On matched features the quantum circuit and the
classical model are practically equivalent and the scaffold-group-aware test
cannot separate them. Every arm degrades on structurally unfamiliar molecules,
and the quantum arm's smaller absolute drop is a base effect rather than
robustness.

The contribution is threefold. First, a rigorous negative result, pre-registered
and reproduced to machine precision, reported with the scaffold-group-aware
statistic that the benchmark's own design demands. Second, a transferable
engineering finding: a quantum fidelity kernel that appeared to carry no
molecular information was in fact broken by a two-line encoding choice, the
failure was silent, and the kernel-versus-Tanimoto correlation diagnostic is the
cheapest test that catches it. Third, a protocol-discipline result: a real
reduction-leakage defect worth up to 0.0078 AUROC was measured, corrected, and
shown not to have changed any selection.

A correctly encoded quantum kernel on hERG fingerprints is competitive with
classical kernels and no better; the interesting part was finding out that the
encoding, not the quantum mechanics, was what was broken.

---

## Data and code availability

| Item | Location |
|---|---|
| Curated dataset | `data/processed/herg_karim.csv` (SHA-256 `33d946db…1f32c`) |
| Frozen splits | `data/splits/herg_karim_scaffold.json` (SHA-256 `9445819e…35ba3`) |
| Freeze record | `results/smiles_bert_hybrid/frozen_test_protocol/FROZEN_TEST_PROTOCOL.json` |
| Test metrics | `results/smiles_bert_hybrid/final_test/TEST_METRICS.csv` (36 x 49) |
| Test predictions | `TEST_PREDICTIONS_classical.csv` (51,960 x 12), `TEST_PREDICTIONS_quantum.csv` (25,980 x 12) |
| Corrected statistics | `results/smiles_bert_hybrid/final_test/statistics_corrected_v2/` |
| Corrected CV audit | `results/smiles_bert_hybrid/methodology_audit/REDUCTION_CV_LEAKAGE_AUDIT_full.json` |
| Kernel benchmark | `results/publication_benchmark_v1/quantum_kernel/QUANTUM_KERNEL_BENCHMARK.csv` (250 x 29) |
| Quantum feature map | `src/qktox/pennylane_kernel.py` |
| VQC | `src/qktox/pennylane_vqc.py` |
| Fold-CV module | `src/qktox/smiles_bert/fold_cv.py` |
| Scripts | `scripts/smiles_bert/12_corrected_reduction_cv.py` … `27_band_spanning_addendum.py` |
| Documentation package | `reports/final/documentation_package/` (12 documents) |

Reproduction order, environment, checksums and commands are in
`09_REPRODUCIBILITY_GUIDE.md`. The reproduction gate, the freeze ordering and the
independent re-verification are in `06_INDEPENDENT_TEST_EVALUATION.md`.

**Environment.** Python 3.11.9 on an 11th Gen Intel Core i5-11400H, 6 cores / 12
threads, no GPU. numpy 1.26.4, pandas 2.2.3, RDKit 2022.09.5, PennyLane 0.45.1.
ChemBERTa embedding extraction ran in a separate environment holding `torch` and
`transformers`.

---

## References

> **Note.** Only the methods and datasets actually used are listed. The primary
> dataset citation must be verified against the TDC `herg_karim` adapter before
> submission — the repository records the adapter and the row counts but not the
> originating publication, and no citation is asserted here that the repository
> does not support. Every other entry below is a standard methods reference.

1. Bemis, G. A.; Murcko, M. A. The properties of known drugs. 1. Molecular
   frameworks. *J. Med. Chem.* **1996**, *39*, 2887-2893.
2. Rogers, D.; Hahn, M. Extended-connectivity fingerprints. *J. Chem. Inf.
   Model.* **2010**, *50*, 742-754.
3. DeLong, E. R.; DeLong, D. M.; Clarke-Pearson, D. L. Comparing the areas
   under two or more correlated receiver operating characteristic curves: a
   nonparametric approach. *Biometrics* **1988**, *44*, 837-845.
4. Holm, S. A simple sequentially rejective multiple test procedure.
   *Scand. J. Stat.* **1979**, *6*, 65-70.
5. Wilcoxon, F. Individual comparisons by ranking methods. *Biometrics
   Bulletin* **1945**, *1*, 80-83.
6. Efron, B. Bootstrap methods: another look at the jackknife. *Ann. Stat.*
   **1979**, *7*, 1-26.
7. Havlicek, V.; Corcoles, A. D.; Temme, K.; Harrow, A. W.; Kandala, A.; Chow,
   J. M.; Gambetta, J. M. Supervised learning with quantum-enhanced feature
   spaces. *Nature* **2019**, *567*, 209-212.
8. Schuld, M.; Killoran, N. Quantum machine learning in feature Hilbert spaces.
   *Phys. Rev. Lett.* **2019**, *122*, 040504.
9. Chithrananda, S.; Grand, G.; Ramsundar, B. ChemBERTa: large-scale
   self-supervised pretraining for molecular property prediction.
   *arXiv:2010.09885* **2020**.
10. Bergholm, V.; et al. PennyLane: automatic differentiation of hybrid
    quantum-classical computations. *arXiv:1811.04968* **2018**.
11. Pedregosa, F.; et al. Scikit-learn: machine learning in Python. *J. Mach.
    Learn. Res.* **2011**, *12*, 2825-2830.
12. Ke, G.; et al. LightGBM: a highly efficient gradient boosting decision tree.
    *Adv. Neural Inf. Process. Syst.* **2017**, *30*, 3146-3154.
13. Huang, K.; et al. Therapeutics Data Commons: machine learning datasets and
    tasks for drug discovery and development. *NeurIPS Datasets and Benchmarks*
    **2021**.
14. Landrum, G. RDKit: open-source cheminformatics. https://www.rdkit.org.

---

## What was not done

- No experiment was run for this document. No model was trained. No
  configuration was changed. No number was retyped from memory.
- No branch was switched, merged, reset or pushed. No commit was made.
- No test label, test prediction or frozen artefact was read for the purpose of
  changing anything.
- No existing file in `reports/final/` was modified or overwritten.
- The four approval-gated repository actions remain pending: commit the 30
  untracked/modified paths; correct `requirements.txt`; edit the stale tracked
  documents; apply the wording corrections in `10_RESEARCH_LIMITATIONS.md` §8 to
  documents 01-09.
- The primary dataset citation was deliberately left unasserted rather than
  guessed.
