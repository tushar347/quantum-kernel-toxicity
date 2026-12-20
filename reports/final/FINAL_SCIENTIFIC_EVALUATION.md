# Final Scientific Evaluation

**Date:** 2026-12-17
**Branch:** `research/smiles-bert-hybrid-pipeline-2026-12-16` (no switch, no merge, no push)
**Scope:** Phase 4 of the master audit — the final scientific evaluation of the
dataset, the classical models, the quantum models, the fairness of the
comparison, and the molecular-novelty finding.

**The rule this document obeys.** Every result below belongs to exactly one of
five protocols, and results from different protocols are **never placed in the
same table**. The five protocols are:

| Tag | Protocol | n | What it is |
|---|---|---:|---|
| **[PILOT]** | Historical pilot | 128–512 | Early exploration. Not evidence for any conclusion. |
| **[VAL]** | Validation partition | 869 | Training-side. Used for nothing but reporting. |
| **[CV]** | Corrected fold-specific CV | 7,790 | Training-side estimate under the corrected protocol. |
| **[TEST]** | Independent frozen test set | 2,165 | **The only protocol that supports a conclusion.** |
| **[KERNEL]** | Kernel-track scaffold CV | 512 | A separate, smaller protocol on the fingerprint features. |

Every table below is tagged. A reader who sees two numbers in one table can
assume they came from one protocol; a reader who sees two numbers in different
tables must not subtract them.

---

## 1. The dataset

**Source.** TDC `herg_karim`, curated to 10,824 molecules
(`data/processed/herg_karim.csv`, SHA-256 `33d946db…`). 5,342 positives / 5,482
negatives — a 49.4% positive rate, which is unusually balanced for a toxicity
endpoint and makes AUROC directly interpretable.

**Partitions.** Five frozen Bemis-Murcko scaffold splits
(`data/splits/herg_karim_scaffold.json`, SHA-256 `9445819e…`):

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
molecules). Every across-partition quantity in this document is therefore
**partition stability**, never a standard error over replicates. This is stated
in the frozen protocol and must survive into every downstream document.

**The label rule is unverifiable from the repository.** The TDC table carries
`Drug_ID`, `Drug`, `Y` and no activity value, so the IC50 threshold that
produced the binary label cannot be re-derived. `docs/dataset_and_curation.md`
documents this as an open provenance question. It is a limitation of the
upstream dataset, not of this work, and it is reported rather than papered over.

**The external set is not an independent validation set.** 553 molecules;
293 (52.98%) match the benchmark by exact InChIKey; 413 (74.68%) match by exact
or parent; 87.34% overlap at some identity level; 82 label conflicts among 483
overlapping molecules (16.98%). 67–93 external molecules sit *inside each
partition's frozen test set*. No unstratified external score is reported.

---

## 2. [TEST] The classical models

**Protocol.** 2,165 frozen test molecules, `scaffold_r0`. Threshold fixed at
0.50 for every model in every arm, fixed in advance, reading no label of any
kind. 36 models evaluated (24 classical + 12 quantum). Every model was refitted
on the training rows only; all 36 reproduced their committed validation
predictions to a maximum deviation of **1.11e-16**.

### 2.1 The fingerprint arm (fixed-threshold re-scoring, 7 models)

`TEST_METRICS_fingerprint_arm_fixed050.csv`. These seven rows re-score the
existing fingerprint-arm predictions at the same fixed 0.50 threshold used by
every other arm, so the threshold-dependent metrics are comparable. All seven
carry `auroc_recomputed_deviation: 0.0` and `reproduces_committed_table: True`.

| Model | Test AUROC | AUPRC | Pos. F1 | MCC | Bal. acc. |
|---|---:|---:|---:|---:|---:|
| `random_forest_combined` | **0.866160** | 0.859850 | 0.762391 | 0.571761 | 0.782687 |
| `lightgbm_combined` | 0.853384 | 0.846837 | 0.757789 | 0.554645 | 0.775408 |
| `random_forest_fingerprints` | 0.843264 | 0.841400 | 0.736521 | 0.521833 | 0.758330 |
| `tanimoto_svm_fingerprints` | 0.842158 | 0.836277 | 0.753580 | 0.538168 | 0.768165 |
| `lightgbm_fingerprints` | 0.830324 | 0.829663 | 0.735992 | 0.516685 | 0.756283 |
| `random_forest_descriptors` | 0.799723 | 0.789181 | 0.696846 | 0.448949 | 0.722249 |
| `lightgbm_descriptors` | 0.769295 | 0.755730 | 0.669688 | 0.392592 | 0.694849 |

The combined representation (ECFP4 2,048 bits + 14 RDKit 2D descriptors) is the
strongest. Fingerprints alone are close behind. Descriptors alone are
substantially weaker. This is the expected ordering for a hERG endpoint, where
the binding pocket recognises specific substructures rather than bulk
physicochemical properties.

### 2.2 The SMILES-BERT classical arm (24 models)

`TEST_METRICS.csv`, classical rows. Grouped by representation:

| Representation | n models | Best test AUROC | Mean test AUROC |
|---|---:|---:|---:|
| `smiles_bert_cls_768d` (unreduced) | 4 | **0.786378** (mlp) | 0.772677 |
| `smiles_bert_pca_16d` | 4 | 0.736048 (random_forest) | 0.716761 |
| `smiles_bert_pca_8d` | 4 | 0.696970 (random_forest) | 0.689517 |
| `smiles_bert_anova_8d` | 4 | 0.695800 (random_forest) | 0.688318 |
| `smiles_bert_anova_4d` | 4 | 0.686826 (mlp) | 0.675316 |
| `smiles_bert_pca_4d` | 4 | 0.678795 (mlp) | 0.663348 |

Dimensionality reduction costs 0.05–0.11 AUROC on the SMILES-BERT embeddings.
That is not a defect — it is the reason the quantum arm can run at all, since a
4-qubit circuit cannot consume 768 features. It is also why the comparison in
§4 is *matched*: a quantum model on `anova_4d` is compared against a classical
model on `anova_4d`, never against a classical model on 768 dimensions.

### 2.3 The four unreduced SMILES-BERT models individually

| Model | Test AUROC | AUPRC | Pos. F1 | MCC | Bal. acc. |
|---|---:|---:|---:|---:|---:|
| `mlp` | 0.786378 | 0.766647 | 0.696694 | 0.414490 | 0.707280 |
| `lightgbm` | 0.778441 | 0.760126 | 0.683309 | 0.400862 | 0.700023 |
| `random_forest` | 0.776709 | 0.756326 | 0.668660 | 0.384067 | 0.691059 |
| `logistic_regression` | 0.749180 | 0.724201 | 0.670520 | 0.367070 | 0.683493 |

---

## 3. [TEST] The quantum models

**Protocol.** Same 2,165 test molecules, same fixed 0.50 threshold, same
reproduction gate. 12 runs: 2 representations × 2 readouts × 3 seeds. The
circuit is 4 qubits, 2 layers, `multi_projected` encoding with 4 projections
per qubit, adam at lr 0.1, 40 epochs, patience 12, 8 circuit parameters. The
readout head differs by readout: the **sigmoid** readout has 7 features and
16 trainable parameters in total (8 circuit + 8 head); the **overlap** readout
has 16 features and 25 trainable parameters in total (8 circuit + 17 head).
The encoding was **not** re-selected; the pre-registered configuration was
refitted on the training rows and applied unchanged.

| Representation | Readout | Seed | Test AUROC | AUPRC | Pos. F1 | MCC |
|---|---|---:|---:|---:|---:|---:|
| `anova_4d` | sigmoid | 20261203 | **0.688789** | 0.650085 | 0.602173 | 0.287557 |
| `anova_4d` | sigmoid | 20261202 | 0.682479 | 0.646844 | 0.606183 | 0.279808 |
| `anova_4d` | sigmoid | 20261201 | 0.676950 | 0.646433 | 0.607161 | 0.277947 |
| `anova_8d` | sigmoid | 20261203 | 0.673913 | 0.643647 | 0.621048 | 0.258231 |
| `anova_8d` | sigmoid | 20261201 | 0.671916 | 0.643261 | 0.597030 | 0.245677 |
| `anova_4d` | overlap | 20261203 | 0.671370 | 0.633759 | 0.282190 | 0.171516 |
| `anova_4d` | overlap | 20261202 | 0.668824 | 0.631459 | 0.613985 | 0.254494 |
| `anova_8d` | sigmoid | 20261202 | 0.665409 | 0.638212 | 0.606903 | 0.241489 |
| `anova_4d` | overlap | 20261201 | 0.657562 | 0.620616 | 0.649733 | 0.033246 |
| `anova_8d` | overlap | 20261203 | 0.626590 | 0.594269 | 0.652570 | 0.098405 |
| `anova_8d` | overlap | 20261201 | 0.608117 | 0.574358 | 0.648271 | 0.038789 |
| `anova_8d` | overlap | 20261202 | 0.587463 | 0.538369 | **0.084433** | **0.008264** |

**The last row is a threshold artefact, not a model property.** An AUROC of
0.5875 with an F1 of 0.0844 and an MCC of 0.0083 means the classifier's scores
carry ranking information that its 0.50 threshold does not convert into
decisions. The overlap readout's raw similarities are not calibrated
probabilities. Every document that compares readouts must state that the
threshold-dependent metrics of the overlap rows are **not comparable** to the
sigmoid rows, and that the comparison must be made on AUROC.

**The quantum arm's best test AUROC is 0.688789. The classical SMILES-BERT arm's
best on the same features (`anova_4d`) is 0.686826.** The gap is +0.0020 in the
quantum arm's favour, and it is not significant (§5).

---

## 4. Is the comparison fair?

This is the section a reviewer will read first, so the answers are stated
plainly.

### 4.1 What is fair

| Fairness property | Status |
|---|---|
| Same test molecules for every model | Yes — 2,165, identical indices |
| Same threshold for every model | Yes — 0.50, fixed in advance, reads no label |
| Same training rows for every model | Yes — 7,790, identical |
| Same reproduction gate for every model | Yes — 36 of 36 reproduced to 1.11e-16 |
| No test label used for selection, tuning or threshold | Yes — all four manifest flags are `false` |
| No preprocessing refitted on test | Yes — `preprocessing_refitted_on_test: false` |
| Validation not used for fitting, early stopping or threshold | Yes — all three flags `false` |
| Matched comparison on identical features | Yes — quantum `anova_4d` vs classical `anova_4d`, and `anova_8d` vs `anova_8d` |
| No committed artefact overwritten | Yes — `committed_artefacts_modified: false` |

### 4.2 What is not fair, and is disclosed

**The fingerprint arm and the SMILES-BERT arm are different feature regimes.**
The fingerprint arm uses ECFP4 + 14 RDKit descriptors. The SMILES-BERT arm uses
a frozen, never-fine-tuned ChemBERTa CLS embedding. The 0.866160 vs 0.786378
gap is therefore a statement about *representations*, not about model families,
and it is reported as such: `fingerprint_vs_smiles_bert` is an explicitly
**unmatched** family in the statistics.

**The kernel track is a 512-molecule subsample, not the full cohort.**
`quantum_kernel_fold_metrics.csv` records `sample_size: 512`, with 408–411
training rows and 101–104 validation rows per fold. Every kernel-track number in
the repository is a 512-molecule measurement. It must never be placed in the
same table as a 2,165-molecule test result.

**The kernel-track regularisation search was asymmetric.** The quantum rows
received four `C` values (0.1, 1.0, 10.0, 100.0 — 240 rows); the classical rows
received one (`C = 1.0` — 10 rows). The comparison is paired on molecules but
not on tuning effort. Disclosed wherever the +0.0064 figure appears.

**The quantum seed spread is a lower bound.** `reduced_checksum` and
`angle_checksum` are identical across all three seeds within a representation,
because the projection matrix is seeded at a fixed constant and is never wired
to the run seed. The three runs differ only in weight initialisation and batch
order. The recorded spread measures initialisation, not the encoding.

**The pooling strategy was not re-selected.** The full-cohort comparison
measured mean pooling at 0.7437 ± 0.0155 against CLS at 0.7208 ± 0.0057, but
CLS is the pre-registered selection and changing it now would invalidate every
stored embedding. This is disclosed, not hidden: mean pooling might have been
the better choice, and the repository says so.

**`group_aware_qualifying_groups` was reported as 1182 where 98 groups
qualified.** Corrected in `statistics_corrected_v2/`. The original file is
preserved.

---

## 5. [TEST] The statistical comparison

**Protocol.** 31 paired comparisons on the 2,165 test molecules, in the
corrected namespace `statistics_corrected_v2/`. DeLong's test on placement
values (molecule-level, paired within the partition); a scaffold-grouped paired
bootstrap (2,000 replicates, seed 0); a Wilcoxon signed-rank over per-scaffold-
group differences (qualifying groups need ≥2 members and both classes, minimum
5 groups, `zero_method="zsplit"`). Holm-Bonferroni applied **within family only**.
Equivalence bound |d| < 0.01.

### 5.1 The two tests disagree, and that is the finding

| | Count |
|---|---:|
| DeLong significant after Holm | **16 of 31** |
| Group-aware Wilcoxon significant (unadjusted) | **5** |
| Both agree | **5** |
| DeLong-significant but group-aware null | **11** |

`group_aware_qualifying_groups` = **98** on every row. The uncorrected artefact
reported 1,182 — the total partition group count, not the number of groups that
could support a paired difference.

**The five comparisons that survive both tests:**

| Family | Comparison | Difference |
|---|---|---:|
| fingerprint_vs_smiles_bert | `cls_768d lightgbm` vs `lightgbm_combined` | −0.07494 |
| fingerprint_vs_smiles_bert | `cls_768d lightgbm` vs `random_forest_combined` | −0.08772 |
| fingerprint_vs_smiles_bert | `cls_768d lightgbm` vs `random_forest_fingerprints` | −0.06482 |
| fingerprint_vs_smiles_bert | `cls_768d lightgbm` vs `tanimoto_svm_fingerprints` | −0.06372 |
| unmatched_reference | `cls_768d lightgbm` vs `anova_8d sigmoid` | +0.10453 |

**Every quantum-vs-classical matched comparison is DeLong-significant but
group-aware null.** At the molecule level the differences are detectable; at
the scaffold-group level — the unit the benchmark's own splitting strategy
treats as independent — they are not.

**The defensible statement is: on matched features, the quantum arm is not
distinguishable from its classical counterpart at the scaffold-group level.**
The final report must lead with the group-aware column. A document that quotes
only the DeLong column would overstate the quantum result.

### 5.2 The primary pre-registered comparison

| | Model | Pooled OOF AUROC (training-side) | Test AUROC |
|---|---|---:|---:|
| Classical primary | `classical\|smiles_bert_cls_768d\|lightgbm` | 0.7433045 | 0.778441 |
| Quantum primary | `quantum\|sigmoid\|smiles_bert_anova_4d\|20261203` | 0.6626984 | 0.688789 |

The pre-registration was made on training-side pooled OOF AUROC, before the test
partition was touched. Both rows were then evaluated on test without change.
The primary matched comparison (`anova_4d` logistic_regression vs `anova_4d`
sigmoid 20261203) has difference −0.00325, DeLong Holm p = 0.05784 (**not**
significant), group-aware p = 0.92291 (**not** significant) — classified
`practically_equivalent` under the |d| < 0.01 bound.

**The pre-registered primary result is a null.** That is the honest answer to the
research question, and it is the answer the rest of this document supports.

### 5.3 The family summary

| Family | Matched | Classification | n | Mean \|d\| | Max \|d\| | Sig. after Holm |
|---|---|---|---:|---:|---:|---:|
| `primary_matched` | Yes | practically_equivalent | 1 | 0.00325 | 0.00325 | 0 |
| `primary_matched` | Yes | inconclusive | 1 | 0.01513 | 0.01513 | 0 |
| `secondary_matched` | Yes | practically_equivalent | 2 | 0.00315 | 0.00325 | 0 |
| `secondary_matched` | Yes | inconclusive | 3 | 0.01548 | 0.01713 | 0 |
| `secondary_matched` | Yes | significant | 7 | 0.04598 | 0.10158 | 7 |
| `all_classical_baselines` | Yes | practically_equivalent | 2 | 0.00261 | 0.00325 | 0 |
| `all_classical_baselines` | Yes | inconclusive | 3 | 0.01191 | 0.01513 | 0 |
| `all_classical_baselines` | Yes | significant | 3 | 0.02352 | 0.02588 | 1 |
| `fingerprint_vs_smiles_bert` | No | significant | 6 | 0.06073 | 0.08772 | 6 |
| `fingerprint_vs_smiles_bert` | No | inconclusive | 1 | 0.00915 | 0.00915 | 0 |
| `unmatched_reference` | No | significant | 2 | 0.09709 | 0.10453 | 2 |

The `secondary_matched` "significant" rows are almost all overlap-readout rows,
where the classical model wins by 0.06–0.10 because the overlap readout's
threshold metrics are degenerate. Those rows are **significant but not
meaningful** — the same seven rows fail the group-aware test. They must be
reported with that caveat attached, or omitted in favour of the AUROC
comparison.

---

## 6. [KERNEL] The kernel track — the repository's strongest quantum result

**Protocol.** 512 molecules, 5-fold scaffold-grouped CV within a training
subsample, five frozen splits, 12 feature maps, four `C` values for quantum and
one for classical. This is **not** the [TEST] protocol and must never be
combined with it.

### 6.1 The corrected projected kernel matches the classical kernels

At `C = 1.0`, best quantum map per split against best classical kernel per
split:

| Split | Best quantum | Best classical | Delta |
|---|---|---|---:|
| scaffold_r0 | `projected_q12_r1` 0.729384 | `tanimoto` 0.722560 | +0.006824 |
| scaffold_r1 | `projected_q10_r1` 0.727212 | `tanimoto` 0.722622 | +0.004590 |
| scaffold_r2 | `projected_q12_r1` 0.710412 | `rbf` 0.705576 | +0.004837 |
| scaffold_r3 | `projected_q12_r1` 0.715439 | `rbf` 0.706537 | +0.008902 |
| scaffold_r4 | `projected_q10_r1` 0.729018 | `rbf` 0.722227 | +0.006791 |
| **mean** | | | **+0.006389** |

The corrected projected kernel is ahead on **all five splits**. This is the
result the repository currently understates, and it deserves to be stated
clearly — with three qualifications that must travel with it:

1. **Different protocol.** 512 molecules with internal CV, not a 2,165-molecule
   held-out test set.
2. **Asymmetric regularisation.** Four `C` values for quantum, one for classical.
3. **Below the measurement's noise floor.** The same map at `C = 1.0` moves
   from 0.700817 (r2) to 0.729018 (r4) — a 0.028 range. A +0.0064 mean
   difference is well inside that.

**The correct claim: on a 512-molecule subsample, the corrected projected
fidelity kernel is competitive with the classical kernels. This is not a
quantum advantage.**

### 6.2 Why the correction mattered

The diagnostic that motivated the fix, at `n_train = 204` / `n_valid = 52`:

| Map | Kernel-vs-Tanimoto Pearson | SVM AUROC | Random-control AUROC |
|---|---:|---:|---:|
| `projected_q10` (r0) | **0.9179** | 0.7707 | 0.5237 |
| `projected_q8` (r0) | 0.7992 | 0.7530 | — |
| `projected_q12` (r0) | 0.1199 | 0.3979 | 0.3787 |
| `projected_q16` (r0) | 0.0732 | 0.6420 | 0.6982 |
| `hamming_q8` (r0) | 0.0432 | 0.4978 | 0.5917 |

The summation encoding (the historical default) produced a kernel with **0.043**
correlation to Tanimoto — it carried essentially no molecular information. The
corrected projected encoding produces **0.918**. That single change is the
difference between the quantum kernel working and not working, and it was a
**code defect**, not a modelling choice.

The `q12`/`q16` rows are a separate and important finding: more qubits made the
kernel *worse*, falling below chance and below its own random control. This is
the amplitude-encoding resolution limit (2,048 bits into 2^q amplitudes) and it
bounds what this architecture can do at this sample size.

### 6.3 `reps` is invisible to a projected fidelity kernel

`projected_q10_r1_linear` and `projected_q10_r2_linear` agree to **0.0** on
every one of the 20 split × `C` cells. The extra layers apply a fixed rotation
and a CNOT ladder that do not depend on the input, so both arguments receive the
same unitary `W` and `|<Wψ|Wψ'>|² = |<ψ|ψ'>|²` exactly. **These are one
configuration, not two.** Twenty benchmark rows currently present them as a
depth comparison that cannot exist.

---

## 7. [TEST] Molecular novelty

**Definition.** `novelty(x) = 1 − max Tanimoto similarity to the TRAINING set`.
The stored column is a **dissimilarity**: higher means less familiar. Bands:
`familiar ≤ 0.4 < intermediate ≤ 0.6 < novel`. The direction was verified by
recomputing from the 7,790 training SMILES (max absolute deviation **0.0**,
correlation −1.0 with similarity). Reading the column as a similarity would
invert every label and every conclusion.

### 7.1 Band geometry

| Band | n | Positives | Positive rate | Scaffold groups |
|---|---:|---:|---:|---:|
| familiar | 1,416 | 710 | 0.5014 | 771 |
| intermediate | 458 | 236 | 0.5153 | 286 |
| novel | **291** | 95 | 0.3265 | 218 |
| all | 2,165 | 1,041 | 0.4808 | 1,182 |

The per-band group counts sum to 1,275 against a partition total of 1,182,
because 90 groups span more than one band. **5** groups span familiar *and*
novel specifically — that is the count the degradation bootstrap depends on.
`BAND_SPANNING_GROUP_COUNTS_ADDENDUM.json` disambiguates the two figures under
unambiguous names.

### 7.2 Degradation is real and universal

Degradation = AUROC(familiar) − AUROC(novel), per model:

| Arm | n models | min | median | max |
|---|---:|---:|---:|---:|
| fingerprint | 7 | 0.0566 | 0.1182 | 0.1784 |
| smiles_bert classical | 24 | −0.0169 | 0.0441 | 0.0956 |
| smiles_bert quantum | 12 | 0.0013 | 0.0443 | 0.0729 |

**Every arm degrades on structurally unfamiliar molecules.** 41 of 43 models
show positive degradation; the two negatives are `smiles_bert_pca_16d` mlp
(−0.0169) and `smiles_bert_pca_8d` mlp (−0.0165), both small and both inside
their own intervals.

### 7.3 The quantum arm's lower degradation is a base effect, not robustness

The quantum arm degrades least in absolute terms (median 0.0443 against the
fingerprint arm's 0.1182). **This is not evidence that quantum generalises
better to unfamiliar chemistry.** The quantum arm starts from a much lower base:

| Arm | Familiar AUROC | Novel AUROC | Degradation |
|---|---:|---:|---:|
| fingerprint (best) | 0.8838 | 0.7531 | 0.1307 |
| smiles_bert classical (best) | 0.7983 | 0.7038 | 0.0945 |
| smiles_bert quantum (best) | 0.6995 | 0.6541 | 0.0454 |

A model that scores 0.70 on familiar molecules has less room to fall than one
that scores 0.88. The quantum arm is **worse in both bands**. Any document that
reports the degradation column without the base column is misleading, and the
final report must present them together.

### 7.4 The difference-in-differences is unresolvable — and that is the honest answer

`NOVELTY_DEGRADATION_REPORT.json`: 43 models, 13 difference-in-differences
comparisons, **0 resolvable, 13 inconclusive**. DiD interval widths run
0.0225 – 0.1640. Example rows:

| Comparison | DiD (A−B) | 95% CI | Width |
|---|---:|---|---:|
| `anova_4d LR` vs `anova_4d overlap s20261201` | +0.0238 | −0.0316 … +0.0787 | 0.1103 |
| `anova_4d LR` vs `anova_4d sigmoid s20261202` | −0.0010 | −0.0127 … +0.0098 | 0.0225 |
| `anova_8d MLP` vs `anova_8d overlap s20261202` | +0.0347 | −0.0461 … +0.1179 | 0.1640 |
| `cls_768d lightgbm` vs `random_forest_combined` | −0.0568 | −0.1164 … +0.0001 | 0.1165 |

Every interval spans zero. **The novel band cannot tell two models' degradation
apart.** This must be reported as inconclusive — not as evidence of equality,
and not as a novelty effect.

### 7.5 The novel band is too small for strong conclusions

Per-band 95% CI widths across all 43 models:

| Band | min | median | max |
|---|---:|---:|---:|
| all | 0.0466 | 0.0587 | 0.0683 |
| familiar | 0.0541 | 0.0769 | 0.0860 |
| intermediate | 0.0885 | 0.1129 | 0.1396 |
| **novel** | **0.1270** | **0.1488** | **0.1745** |

The novel band's intervals are 2.5× the width of the whole-test-set intervals.
A difference smaller than roughly 0.15 AUROC is not resolvable in that band.
**No conclusion in this research rests on the novel band alone.**

A related measurement: for 13 of 43 models the familiar band's 95% CI *contains*
the novel band's point estimate (9 of 24 classical, 4 of 12 quantum, 0 of 7
fingerprint). The fingerprint arm is the only arm whose familiar→novel drop
clears its own uncertainty for every model.

### 7.6 The cross-partition confirmation (fingerprint arm)

The fingerprint arm has molecule-level test predictions and novelty bands for
all five partitions (`advanced_analysis_inputs.csv`, 76,958 rows; filtered to
`evaluation_partition == "official_frozen_test"`). Degradation per model per
partition:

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
0.0486, maximum 0.2142). This is the strongest form of the novelty finding the
repository can produce. The r0 column was validated against the stored
`TEST_NOVELTY_BANDS_fingerprint_arm_fixed050.csv`: all 21 band sizes match
exactly, all 21 AUROCs match to a maximum deviation of 4.56e-07.

**The confound that travels with it.** The novel band's positive rate is itself
unstable across partitions:

| Partition | familiar pos rate | novel n | novel pos rate |
|---|---:|---:|---:|
| scaffold_r0 | 0.5014 | 291 | 0.3265 |
| scaffold_r1 | 0.5339 | 291 | 0.2955 |
| scaffold_r2 | 0.5772 | 344 | 0.3459 |
| scaffold_r3 | 0.4855 | 336 | 0.2976 |
| scaffold_r4 | 0.5429 | 348 | 0.4799 |

r1's 0.2955 against r4's 0.4799 is a 0.184 swing in base rate. AUROC is
base-rate invariant, so this does not bias the AUROC itself, but the bands are
not the same population across partitions, and the stability range above mixes
a real stability signal with a composition effect. Both must be reported.

---

## 8. [CV] The corrected fold-specific cross-validation

**Protocol.** Training-side scaffold-grouped 5-fold CV on the 7,790 training
molecules, with PCA/ANOVA/scaling fitted **inside each training fold**. This is
a training-side estimate. It was never used to select a model for the test set.

### 8.1 The leakage was real

`REDUCTION_CV_LEAKAGE_AUDIT_full.json` and the 15 leakage tests confirm that the
original protocol fitted the scaler, PCA and ANOVA on the **full training set**
before splitting into folds. That is optimistic by up to **0.0078** mean-fold
AUROC.

### 8.2 It did not move any selection

`FOLD_CV_INDEPENDENT_VERIFICATION.json`: `max_fold_auroc_abs_delta: 0.0`,
`max_pooled_oof_auroc_abs_delta: 0.0`, `reproduces_the_audit: true`, and **no
selection changes on any of the five representations**. Recorded vs corrected
margins:

| Representation | Recorded | Corrected |
|---|---:|---:|
| `anova_4d` | 0.00116 | 0.00028 |
| `anova_8d` | 0.00098 | 0.00523 |
| `pca_16d` | 0.01482 | 0.01194 |
| `pca_4d` | 0.00671 | 0.00629 |
| `pca_8d` | 0.00481 | 0.00191 |

The unreduced 768-d arm was never affected (recorded 0.7208041 vs recomputed
0.7208841, delta 8.0e-05). The perturbation control shows 0.0 delta on scaler
mean/scale, reducer parameters and training-row predictions across all 15 fold
records.

### 8.3 The shift, per model

`CORRECTED_ENDPOINT_SELECTION.csv`, pooled OOF AUROC:

| Representation | Model | Recorded | Corrected | Shift |
|---|---|---:|---:|---:|
| `anova_4d` | logistic_regression | 0.662249 | 0.654497 | −0.007752 |
| `anova_4d` | random_forest | 0.642891 | 0.631991 | −0.010900 |
| `anova_4d` | lightgbm | 0.648461 | 0.639568 | −0.008893 |
| `anova_4d` | mlp | 0.661090 | 0.654213 | −0.006876 |
| `anova_8d` | logistic_regression | 0.668730 | 0.663499 | −0.005231 |
| `anova_8d` | random_forest | 0.672845 | 0.665257 | −0.007588 |
| `anova_8d` | lightgbm | 0.664402 | 0.658993 | −0.005408 |
| `anova_8d` | mlp | 0.673821 | 0.670489 | −0.003333 |
| `pca_16d` | random_forest | 0.705129 | 0.708464 | +0.003335 |
| `pca_16d` | lightgbm | 0.690305 | 0.696527 | +0.006223 |
| `pca_4d` | random_forest | 0.644631 | 0.643283 | −0.001349 |
| `pca_8d` | random_forest | 0.679936 | 0.676734 | −0.003202 |

The ANOVA representations were optimistic (selection is unstable — `anova_4d`
shares only 1 of 4 indices across every fold, Jaccard mean 0.3587, min 0.1429).
The PCA representations were slightly pessimistic or neutral. The mean shift is
−0.0029 mean-fold and −0.0027 pooled OOF. One ranking swap occurred at the
bottom (`anova_4d` ↔ `pca_4d`).

**This is the correct place to state the methodological lesson: the leakage was
real, measurable, and — at this sample size — did not change which model anyone
would have picked.** It is a lesson about protocol hygiene, not a result.

---

## 9. [TEST] Cost

| Arm | Fit (s) | Notes |
|---|---:|---|
| VQC, sigmoid readout | 12.2 – 17.3 | + 28.1 – 38.7 s OOF wall |
| VQC, overlap readout | 7.7 – 19.2 | + 22.8 – 32.3 s OOF wall |
| classical `logistic_regression` (reduced) | 0.011 – 0.015 | |
| classical `lightgbm` (reduced) | 0.21 – 0.76 | |
| classical `mlp` (reduced) | 1.51 – 2.55 | |
| classical `random_forest` (reduced) | 4.71 – 8.28 | |
| classical `random_forest` (768-d) | 50.55 | the slowest classical row |

The VQC costs 2–4× the reduced classical models that beat it on the same
features. [KERNEL] the quantum kernel build costs 412.9 – 720.9 s per split
across all 12 maps, against a classical SVM fit of 4.20 – 5.69 s (rbf) and
0.96 – 1.59 s (tanimoto) — and most of the quantum build is spent on the
defective summation maps.

**Quantum is more expensive here, and it does not buy accuracy.**

---

## 10. What this evaluation establishes, and what it does not

### 10.1 Established

1. **The pre-registered primary comparison is a null.** On matched 4-dimensional
   features, the quantum VQC and the classical model are practically equivalent
   (difference −0.00325, both tests non-significant, inside the |d| < 0.01
   equivalence bound).
2. **The fingerprint representation beats every SMILES-BERT model**, by a margin
   that survives Holm correction and the group-aware test in 4 of 7
   comparisons.
3. **The corrected projected quantum kernel is competitive with the classical
   kernels** on a 512-molecule subsample (+0.0064 mean across five splits) —
   but the margin is inside the measurement's own noise and is not an advantage.
4. **The summation encoding was a code defect**, not a modelling choice. It
   produced a kernel with 0.043 Tanimoto correlation; the corrected map produces
   0.918.
5. **Every arm degrades on structurally unfamiliar molecules**, and the
   fingerprint arm degrades most. The quantum arm degrades least in absolute
   terms only because it starts far lower.
6. **Quantum costs more and does not deliver more** on this problem.
7. **The reduction-leakage defect was real and did not move any selection.**

### 10.2 Not established

1. **No quantum advantage, in any sense, on any protocol.** The strongest
   quantum result is a +0.0064 mean difference on a 512-molecule subsample with
   an asymmetric regularisation search, inside a 0.028 noise range.
2. **No claim that quantum generalises better to unfamiliar chemistry.** The
   difference-in-differences is 0 resolvable / 13 inconclusive, and the quantum
   arm is worse in both bands.
3. **No external validation.** The external set is 74.68% overlapping with the
   benchmark; only the overlap audit is complete.
4. **No fine-tuned-encoder result.** The ChemBERTa is frozen throughout.
5. **No statement about hERG potency.** The label is binary and its IC50
   threshold is not re-derivable from the repository.
6. **No statement about hardware quantum advantage.** Every circuit ran on a
   classical simulator (`default.qubit` / `lightning.qubit`). Nothing here
   measures execution on quantum hardware.

### 10.3 The honest one-paragraph summary

On 2,165 held-out molecules from a scaffold split of the hERG-Karim dataset,
ECFP4 fingerprints with a random forest reach 0.866 AUROC; a frozen ChemBERTa
embedding with an MLP reaches 0.786; a 4-qubit variational circuit on 4
ANOVA-selected embedding dimensions reaches 0.689. On matched features the
quantum circuit and the classical model are practically equivalent, and the
group-aware test cannot separate them. A separate, smaller kernel study found
that a *correctly encoded* quantum fidelity kernel matches the classical kernels
to +0.0064 — a result that exists only because a summation-encoding defect was
found and fixed, and that vanishes into the noise when examined. Every model
degrades on structurally unfamiliar molecules; the novel band holds 291
molecules and cannot resolve differences smaller than about 0.15 AUROC.
**Quantum machine learning offers no measurable predictive or generalisation
benefit over classical methods for this problem, at higher cost. That is a
well-evidenced negative result, and it is the contribution.**

---

## 11. What was not done

- No file was created, modified, overwritten or deleted outside this document.
- No experiment was run. No model was trained. No configuration was changed.
- No branch was switched, merged, reset or pushed. No commit was made.
- No test label, test prediction or frozen artefact was touched.

---
