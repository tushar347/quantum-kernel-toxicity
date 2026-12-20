# Overnight Research Status

**Project:** hERG toxicity prediction with classical, quantum and hybrid models
**Branch:** `research/smiles-bert-hybrid-pipeline-2026-12-16` (not switched, not merged)
**Date written:** 2026-12-17
**Scope:** Tasks 1 to 8 of the two-hour autonomous completion task, plus Phases 2, 3, 4
and 6 of the master audit.

**One rule governs every number below.** A number appears here only if it was
re-derived this session from a saved artefact, or read directly from a file this
session verified. Nothing is estimated, smoothed, extrapolated or invented. Where a
task could not be completed safely, the section says so and gives the reason.

---

## 1. Current project status

The project has three result families. They are not interchangeable and are kept
separate throughout this report.

| Family | Cohort | What it is | Status |
|---|---|---|---|
| Publication benchmark v1 | 10,824 molecules, five frozen scaffold partitions | Classical, quantum-kernel, perturbation and ensemble experiments | Complete. Not touched this session. |
| SMILES-BERT pilot | 512 molecules | Matched two-arm comparison on a small cohort | Complete. Superseded in scope by the full cohort, still valid as a pilot. |
| SMILES-BERT full cohort | 7,790 training / 869 validation / 2,165 test | 24 classical and 12 quantum configurations, evaluated once on the frozen test partition | **Frozen test evaluation complete and verified this session.** |

The work completed this session is the third family. Its test evaluation was
performed once, after the protocol was frozen in
`results/smiles_bert_hybrid/frozen_test_protocol/FROZEN_TEST_PROTOCOL.json`
(frozen 2026-12-16T21:38:05Z, before any test label was read).

**Test set is locked.** No test number was used to select, tune, re-rank or modify
any model. Three independent guards confirm this, and each is recorded in a file:
`test_used_for_selection: false`, `test_used_for_tuning: false`,
`test_used_for_threshold: false`.

### What was produced this session

| Path | What it is |
|---|---|
| `results/smiles_bert_hybrid/frozen_test_protocol/FROZEN_TEST_PROTOCOL.json` | The frozen protocol: 18 input checksums, pre-registered rows, threshold policy, statistical plan, inherited defects. |
| `results/smiles_bert_hybrid/methodology_audit/REDUCTION_CV_LEAKAGE_AUDIT_full.{csv,json}` | The cross-validation leakage audit and the corrected re-run. |
| `results/smiles_bert_hybrid/methodology_audit/TEST_RESULTS_VERIFICATION.json` | Independent re-derivation of every reported test metric. |
| `results/smiles_bert_hybrid/final_test/TEST_METRICS.csv` | 36 models × 49 columns at the fixed 0.50 threshold. |
| `results/smiles_bert_hybrid/final_test/TEST_PREDICTIONS_{classical,quantum}.csv` | Molecule-level test predictions, 2,165 rows per model. |
| `results/smiles_bert_hybrid/final_test/TEST_CONFUSION_MATRICES.csv` | 36 confusion matrices at 0.50, plus a secondary training-side-threshold set. |
| `results/smiles_bert_hybrid/final_test/TEST_EMBEDDING_MANIFEST.json` | How the test embeddings were produced: 2,165 molecules, 768-dim, frozen encoder, revision `f5c45f4…`, CLS pooling, embedding checksum, 0 train/validation id overlap. |
| `results/smiles_bert_hybrid/final_test/TEST_METRICS_fingerprint_arm_fixed050.csv` | The 7 fingerprint-arm models recomputed at the common 0.50 threshold. |
| `results/smiles_bert_hybrid/final_test/TEST_NOVELTY_STRATIFIED.csv` | 172 rows: 43 models × 4 bands, with scaffold-grouped bootstrap intervals. |
| `results/smiles_bert_hybrid/final_test/TEST_NOVELTY_BANDS_fingerprint_arm_fixed050.csv` | 21 rows: the 7 fingerprint models × 3 bands, written by the fixed-threshold script. |
| `results/smiles_bert_hybrid/final_test/TEST_NOVELTY_STRATIFIED_MANIFEST.json` | Novelty direction, band counts, class balance, bootstrap settings and the class-balance caveat. |
| `results/smiles_bert_hybrid/final_test/statistics/TEST_PAIRED_COMPARISONS.csv` | 31 paired comparisons, 46 columns, DeLong plus scaffold-grouped bootstrap. |
| `results/smiles_bert_hybrid/final_test/statistics/TEST_PAIRED_FAMILY_SUMMARY.csv` | Per-family summary of the 31 comparisons, 11 rows. |
| `results/smiles_bert_hybrid/final_test/statistics/TEST_PAIRED_STATISTICS_MANIFEST.json` | Method, endpoint selection, classification counts, stale-artefact record. |
| `results/smiles_bert_hybrid/final_test/figures/*.png` | Five publication figures plus `FIGURE_MANIFEST.json`. |
| `reports/final/CORRECTED_CV_BEFORE_AFTER.md` | The cross-validation defect, correction and before/after table. |
| `reports/final/QUANTUM_IMPLEMENTATION_AUDIT.md` | The six known quantum implementation issues. |
| `scripts/smiles_bert/12` to `20` | Nine new scripts. |
| `src/qktox/smiles_bert/fold_cv.py` | The fold-specific reduction path. |
| `tests/test_smiles_bert_fold_cv_leakage.py` | 15 leakage tests. |

Nothing was deleted, overwritten or modified in place. `git status` shows only
untracked additions.

---

## 2. Corrected cross-validation findings

Full detail in `reports/final/CORRECTED_CV_BEFORE_AFTER.md`.

### The defect

`scripts/smiles_bert/04_analyze_embeddings.py` fitted the scaler and the PCA or
ANOVA selector once on all 7,790 training rows, and only then ran scaffold-grouped
cross-validation on the already-reduced matrix. Two leaks follow.

| Leak | Mechanism | Affects |
|---|---|---|
| Feature leak | Held-out rows contributed to the scaler and the components. | PCA and ANOVA |
| Label leak | Held-out **labels** contributed to the ANOVA F-statistics. | ANOVA only |

The label leak is the more serious one, because a features-only check would miss it.

### The correction and its verification

`src/qktox/smiles_bert/fold_cv.py` fits a fresh projection inside each fold, on that
fold's training rows and training labels only. Verification:

- **15 of 15 leakage tests pass.** The perturbation tests are the strong form: they
  change something a fold must be blind to and require the fold's output for the rows
  it *is* allowed to see to be bit-identical.
- Out-of-fold coverage is exactly 7,790 per representation; positives per fold sum to
  3,861.
- Every fold is scaffold-disjoint; `reduced_fold_cv` raises rather than scoring a
  leaking fold.
- Held-out rows are excluded from every fit.

### Before and after

Mean-fold AUROC, logistic-regression reference, three scaffold-grouped folds:

| Representation | Recorded | Corrected | Shift |
|---|---:|---:|---:|
| pca_4d | 0.65734 | 0.65740 | +0.00006 |
| pca_8d | 0.67050 | 0.66876 | −0.00173 |
| anova_4d | 0.66275 | 0.65498 | **−0.00777** |
| anova_8d | 0.66913 | 0.66383 | −0.00530 |
| pca_16d | 0.68091 | 0.68095 | +0.00003 |

Mean shift −0.0029; worst case −0.0078 (anova_4d). The PCA shifts are within
rounding, which is what a features-only leak predicts at this sample size. The ANOVA
shifts are larger and both negative, which is what a label leak predicts.

The bottom two representations swap places: anova_4d was recorded as better than
pca_4d (0.66275 against 0.65734), and after correction it is worse (0.65498 against
0.65740). The full recorded order is pca_16d, pca_8d, anova_8d, anova_4d, pca_4d; the
corrected order is pca_16d, pca_8d, anova_8d, pca_4d, anova_4d. The top three places
do not move.

**The corrected mean-fold AUROC is not uniformly lower.** pca_4d and pca_16d shift
*up* by 0.00006 and 0.00003. The audit records
`every_representation_optimistic_under_recorded_protocol: false`. The leak was
optimistic for the two ANOVA representations and for pca_8d; for the other two PCA
representations the effect is at rounding level and of either sign.

**The ANOVA selection is not a fixed feature set.** Corrected per-fold selection picks
different columns in each fold: anova_4d selects 7 distinct indices across the three
folds, of which only one — column 194 — is common to all three, with mean pairwise
Jaccard 0.359. For anova_8d the figures are 12 distinct, 5 common, mean Jaccard 0.552.
The committed projection selects exactly the fold-2 indices.

### What the leak did and did not affect

It affected **only** the training-side cross-validated AUROC of the reduced
representations, and therefore the input ranking that the quantum configuration
ranking was made on. It did **not** affect validation or test results, because all
five committed projections are `training_fold = "full_train"`, `n_train = 7790` —
fitted on training rows only. This was re-verified by reading all five projection JSONs
and re-checking their checksums against the frozen protocol.

**The quantum configurations were not re-ranked on the corrected numbers.** Doing so
would be a selection decision made after the protocol was frozen.

**One precision on scope.** The audit's own note is that the recorded-versus-corrected
order it reports is "the classical reference classifier's ranking of the five reduced
representations, not the quantum configuration ranking". It is reported because the
quantum arm consumes the same reduced matrices, so a change here is a change in the
input the circuit receives. The optimistic bias it quantifies — up to 0.0078 mean-fold
AUROC for anova_4d and 0.0078 pooled OOF — is the quantity that would have biased any
downstream selection made on those numbers.

---

## 3. Independent test results

### Verification first

`scripts/smiles_bert/18_verify_test_results.py` re-derives every reported test metric
from the saved molecule-level prediction files. It is deliberately **not** the script
that produced them. Results, all recorded in
`results/smiles_bert_hybrid/methodology_audit/TEST_RESULTS_VERIFICATION.json`:

| Check | Result |
|---|---|
| 18 frozen input checksums | all match |
| Test partition | 2,165 molecules, 1,041 positive / 1,124 negative, 1,182 scaffold groups (sentinel convention — see section 5) |
| Partitions disjoint and covering the cohort | yes (train 7,790 / val 869 / test 2,165) |
| Projections train-only | 5 of 5, `full_train`, `n_train = 7790`, `input_dim = 768` |
| Prediction alignment | 24 classical + 12 quantum, every model covers the same 2,165 molecules |
| Molecule ids, labels, scaffolds, SMILES rebuilt from the split | yes |
| Metric reproduction, 36 models × 11 metrics | **all reproduce, max abs deviation 8.88e-16** |
| Confusion matrices sum to 2,165 | 36 of 36 |
| Threshold | every model at fixed 0.50 |
| Fingerprint arm at 0.50 | 7 of 7 reproduce; AUROC unchanged by the threshold, as it must be |
| Preprocessing refitted on test | no |

The reproduction deviation of 8.88e-16 is floating-point noise. The reported test
metrics are exactly what the saved predictions imply.

### The 43 evaluated models

**Fingerprint arm, 7 models** (recomputed at the common 0.50 threshold; the committed
validation-selected-threshold table is left intact):

| Model | AUROC | AUPRC | F1 | MCC | Balanced acc. |
|---|---:|---:|---:|---:|---:|
| random_forest_combined | **0.8662** | 0.8598 | 0.7624 | 0.5718 | 0.7827 |
| lightgbm_combined | 0.8534 | 0.8468 | 0.7578 | 0.5546 | 0.7754 |
| random_forest_fingerprints | 0.8433 | 0.8414 | 0.7365 | 0.5218 | 0.7583 |
| tanimoto_svm_fingerprints | 0.8422 | 0.8363 | 0.7536 | 0.5382 | 0.7682 |
| lightgbm_fingerprints | 0.8303 | 0.8297 | 0.7360 | 0.5167 | 0.7563 |
| random_forest_descriptors | 0.7997 | 0.7892 | 0.6968 | 0.4489 | 0.7222 |
| lightgbm_descriptors | 0.7693 | 0.7557 | 0.6697 | 0.3926 | 0.6948 |

**SMILES-BERT classical arm, 24 models.** Best five:

| Representation | Model | AUROC | AUPRC | F1 | MCC |
|---|---|---:|---:|---:|---:|
| cls_768d | mlp | **0.7864** | 0.7666 | 0.6967 | 0.4145 |
| cls_768d | lightgbm | 0.7784 | 0.7601 | 0.6833 | 0.4009 |
| cls_768d | random_forest | 0.7767 | 0.7563 | 0.6687 | 0.3841 |
| cls_768d | logistic_regression | 0.7492 | 0.7242 | 0.6705 | 0.3671 |
| pca_16d | random_forest | 0.7360 | 0.7175 | 0.6438 | 0.3367 |

The full 768-dimensional embedding beats every reduced representation on test. Among
the reduced representations the test order is pca_16d (0.7360), pca_8d (0.6970),
anova_8d (0.6958), anova_4d (0.6868), pca_4d (0.6788).

That test order is the same as the **recorded** (leaked) cross-validation order, and
differs from the corrected one only in the last two places: corrected CV ranks pca_4d
above anova_4d by 0.0024, while test ranks anova_4d above pca_4d by 0.0080. On test
pca_8d also edges ahead of anova_8d by 0.0012. All three gaps are far inside the
per-model confidence intervals, so the test data does not resolve the bottom four, and
the bottom two are not evidence for or against the leak in either direction.

**SMILES-BERT quantum arm, 12 models** (4 qubits, 2 layers, `multi_projected`
encoding, 4 projections per qubit, learning rate 0.1, three seeds, two readouts):

| Representation | Readout | Seed | AUROC | AUPRC | F1 | MCC | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| anova_4d | sigmoid | 20261203 | **0.6888** | 0.6501 | 0.6022 | 0.2876 | 0.2239 |
| anova_4d | sigmoid | 20261202 | 0.6825 | 0.6468 | 0.6062 | 0.2798 | 0.2251 |
| anova_4d | sigmoid | 20261201 | 0.6769 | 0.6464 | 0.6072 | 0.2779 | 0.2262 |
| anova_8d | sigmoid | 20261203 | 0.6739 | 0.6436 | 0.6210 | 0.2582 | 0.2277 |
| anova_8d | sigmoid | 20261201 | 0.6719 | 0.6433 | 0.5970 | 0.2457 | 0.2281 |
| anova_4d | overlap | 20261203 | 0.6714 | 0.6338 | **0.2822** | 0.1715 | 0.2480 |
| anova_4d | overlap | 20261202 | 0.6688 | 0.6315 | 0.6140 | 0.2545 | 0.2302 |
| anova_8d | sigmoid | 20261202 | 0.6654 | 0.6382 | 0.6069 | 0.2415 | 0.2290 |
| anova_4d | overlap | 20261201 | 0.6576 | 0.6206 | 0.6497 | **0.0332** | 0.2490 |
| anova_8d | overlap | 20261203 | 0.6266 | 0.5943 | 0.6526 | 0.0984 | 0.2488 |
| anova_8d | overlap | 20261201 | 0.6081 | 0.5744 | 0.6483 | **0.0388** | 0.2496 |
| anova_8d | overlap | 20261202 | 0.5875 | 0.5384 | **0.0844** | **0.0083** | 0.2478 |

**The pre-registered quantum primary** is `anova_4d / sigmoid / seed 20261203`:
AUROC 0.6888, AUPRC 0.6501, F1 0.6022, MCC 0.2876, balanced accuracy 0.6416,
Brier 0.2239.

Every model was also refitted on the training rows and its validation predictions
compared with the committed ones: **36 of 36 reproduce, max abs deviation 1.11e-16.**
This is a reproduction gate inside `scripts/smiles_bert/15_evaluate_frozen_test.py` —
a model that could not reproduce its own recorded validation prediction was refused,
not scored. The test labels were used for scoring only
(`TEST_MANIFEST.json`: `test_labels_used_for = "scoring only"`).

---

## 4. Novelty-stratified results

### The direction was verified by recomputation, not by assertion

`src/qktox/novelty.py` defines `novelty(x) = 1 − max Tanimoto similarity to the
TRAINING set`. The stored column `test_novelty` is therefore a **dissimilarity**.

This session recomputed all 2,165 test values from the 7,790 training SMILES in
10.4 s. **Maximum absolute deviation from the stored column: 0.000e+00.
Correlation: 1.0.** Reading the column as a similarity would invert every band
label and every conclusion drawn from them.

Bands: `familiar ≤ 0.4 < intermediate ≤ 0.6 < novel`, matching
`classical_evaluation.novelty_bin` and the `expected_edges = [0.0, 0.4, 0.6, 1.0]`
in `audit.py`.

### Band composition

| Band | n | Scaffold groups | Positive | Negative | Positive rate |
|---|---:|---:|---:|---:|---:|
| familiar | 1,416 | 771 | 710 | 706 | 0.5014 |
| intermediate | 458 | 286 | 236 | 222 | 0.5153 |
| novel | 291 | 218 | 95 | 196 | **0.3265** |
| all | 2,165 | 1,182 | 1,041 | 1,124 | 0.4808 |

The scaffold-group column uses the sentinel convention described in section 5: five
acyclic test molecules share one `__acyclic__` group. Under the per-molecule convention
the novel band would be 220 groups and the whole test set 1186; the band sizes and
molecule counts are identical either way.

**Important caveat, recorded in the manifest.** The novel band has a positive rate of
0.3265 against 0.5014 in the familiar band. A per-band AUROC difference therefore
mixes a structural-novelty effect with a class-balance effect. The bands are not
balanced on the label by construction, and the positive rate is reported alongside
every row so a reader can see it.

**A note on the word "model".** The table holds 43 configurations but only 17 distinct
`model` strings, because `lightgbm`, `random_forest`, `mlp` and `logistic_regression`
each appear on several representations. `TEST_NOVELTY_STRATIFIED_MANIFEST.json`
records `n_models: 17`, which counts distinct model names, not configurations. Every
count of 43 in this report means the configuration count, which is what the tables
actually contain: 7 fingerprint + 24 SMILES-BERT classical + 12 SMILES-BERT quantum.

### Mean AUROC by arm and band

| Arm | n models | Familiar | Intermediate | Novel | All | Familiar − novel |
|---|---:|---:|---:|---:|---:|---:|
| Fingerprint | 7 | 0.8480 | 0.8085 | 0.7282 | 0.8292 | **0.1198** |
| SMILES-BERT classical | 24 | 0.7062 | 0.7006 | 0.6620 | 0.7010 | **0.0442** |
| SMILES-BERT quantum | 12 | 0.6658 | 0.6525 | 0.6262 | 0.6566 | **0.0395** |

Every arm degrades from familiar to novel. **The fingerprint arm degrades 2.7 times as
much as the SMILES-BERT classical arm and 3.0 times as much as the quantum arm in
absolute AUROC** (0.1198 against 0.0442 and 0.0395). The two SMILES-BERT arms degrade
by almost the same amount as each other (ratio 1.12). The fingerprint arm starts much
higher and ends higher; the SMILES-BERT arms are flatter.

The interpretation is narrow and should be stated as such: on this split, the
fingerprint models lose more accuracy when the test molecule is structurally
dissimilar to training, while the SMILES-BERT models lose less but start lower. This
is a statement about these 43 models on this one scaffold split, not about the
representations in general. The novel band also has a 0.3265 positive rate against
0.5014 in the familiar band, so part of the per-band gap is class balance and not
novelty.

### Which models generalise better to structurally unfamiliar molecules

Rank correlation across the 43 models:

| Pair | Spearman rho | p |
|---|---:|---:|
| familiar ↔ intermediate | +0.8754 | 1.6e-14 |
| familiar ↔ novel | +0.7986 | 1.4e-10 |
| intermediate ↔ novel | +0.9230 | 1.3e-18 |
| all ↔ familiar | +0.9535 | 5.7e-23 |
| all ↔ novel | +0.8929 | 8.5e-16 |

Rankings are broadly stable across bands but not identical. In the novel band
`lightgbm_combined` (0.7614) overtakes `random_forest_combined` (0.7531) for first
place, and `cls_768d / logistic_regression` (0.7281) rises to fourth, ahead of
`random_forest_fingerprints` (0.7248) — a model that beats it by 0.094 AUROC overall.
Both overtakes are inside the novel-band confidence intervals, so they are orderings
this data cannot resolve.

Best and worst in the novel band, with scaffold-grouped bootstrap 95% intervals
(2,000 replicates, seed 0):

| | Model | AUROC | 95% CI | AUPRC | F1 | MCC | Bal. acc. |
|---|---|---:|---|---:|---:|---:|---:|
| Best | lightgbm_combined | 0.7614 | [0.6942, 0.8248] | 0.6097 | 0.5325 | 0.3507 | 0.6629 |
| 2nd | random_forest_combined | 0.7531 | [0.6812, 0.8190] | 0.6256 | 0.4969 | 0.3229 | 0.6442 |
| Worst | anova_8d VQC overlap s20261202 | 0.5831 | [0.5000, 0.6615] | 0.3692 | 0.1322 | −0.0125 | 0.4962 |

The novel band has 291 molecules and 218 scaffold groups, so the intervals are wide:
the best model's interval spans 0.13 AUROC. Differences smaller than roughly 0.10
AUROC within the novel band are not resolvable here.

### Matched per-band comparison

Identical reduced matrix, identical projection, both arms. Classical endpoint chosen
on pooled training-side out-of-fold AUROC only.

**anova_4d — classical logistic_regression against quantum sigmoid s20261203:**

| Band | Classical | Quantum | Classical − quantum |
|---|---:|---:|---:|
| familiar | 0.6942 [0.6547, 0.7336] | 0.6995 [0.6597, 0.7389] | −0.0053 |
| intermediate | 0.6797 [0.6214, 0.7339] | 0.6781 [0.6191, 0.7325] | +0.0016 |
| novel | 0.6532 [0.5668, 0.7307] | 0.6541 [0.5696, 0.7297] | −0.0009 |
| all | 0.6855 [0.6552, 0.7157] | 0.6888 [0.6586, 0.7192] | −0.0032 |

**anova_8d — classical mlp against quantum sigmoid s20261203:**

| Band | Classical | Quantum | Classical − quantum |
|---|---:|---:|---:|
| familiar | 0.6897 [0.6494, 0.7294] | 0.6853 [0.6430, 0.7260] | +0.0044 |
| intermediate | 0.7040 [0.6372, 0.7705] | 0.6727 [0.6114, 0.7300] | +0.0312 |
| novel | 0.6537 [0.5769, 0.7256] | 0.6384 [0.5547, 0.7125] | +0.0153 |
| all | 0.6890 [0.6576, 0.7205] | 0.6739 [0.6421, 0.7043] | +0.0151 |

On anova_4d the quantum arm is marginally ahead in three of four bands, by at most
0.0053 AUROC — entirely inside the intervals. On anova_8d the classical arm is ahead
in every band, by 0.0044 to 0.0312.

These per-band differences are **descriptive, not tested.** No significance test was
run within a band, because the per-band scaffold-grouped bootstrap was run per model
and the bands are not independent samples of the same population. Only the "all" row
of each table is the endpoint of a formal paired comparison, and those two numbers
(−0.0032 and +0.0151) are exactly the primary comparisons in section 5.

---

## 5. Classical versus quantum comparison

Full table: `results/smiles_bert_hybrid/final_test/statistics/TEST_PAIRED_COMPARISONS.csv`
(31 comparisons, 46 columns). Manifest:
`TEST_PAIRED_STATISTICS_MANIFEST.json`.

### Method

- **DeLong's test** on placement values, paired at molecule level — the correct test
  for two models scored on the same cases.
- **Scaffold-grouped paired bootstrap**, 2,000 replicates, seed 0, resampling
  **scaffold groups** rather than molecules, so a scaffold's molecules move together.
- **Wilcoxon signed-rank over per-scaffold-group AUROC differences**, reported only
  when at least five groups qualify. It qualified for all 31 comparisons.
- **Holm-Bonferroni within each family, never across families.** Five families.
- **Effect sizes** are the raw AUROC and AUPRC differences with their intervals.
- **Equivalence bound** |d| < 0.01, a reporting convention, not a powered quantity.
  Every raw interval is reported so a reader can apply a different bound.

**Two labelling defects in the paired table, found this session and not fixed.**
Both are column-naming errors in `scripts/smiles_bert/19_paired_statistics.py`; the
p-values themselves are correct. Fixing either means regenerating a 9-minute artefact,
so they are recorded here instead.

1. `group_aware_qualifying_groups` is populated from `PairedComparison.group_count`,
   which `src/qktox/statistics.py:234` sets to `len(group_list)` — the number of groups
   the bootstrap resampled, not the number that qualified for the Wilcoxon test. Every
   row therefore reads **1182** when only **98 groups actually qualified**: 856 groups
   hold a single molecule and 228 more hold molecules of one class only, and
   `statistics.py:252` excludes both. The p-values are computed on the 98. This was
   confirmed by recomputing the primary comparison by hand: 98 qualifying groups,
   Wilcoxon p = 0.92291, identical to the stored value.
2. `n_scaffold_groups` is 1182 in this table but 1186 in `TEST_MANIFEST.json`. Five
   test molecules are acyclic and have no scaffold. Scripts 17, 18 and 19 map those
   five to one sentinel group `__acyclic__`; script 15 uses
   `scaffold_group_ids`, which gives each its own group. The test partition contains
   **1181 distinct scaffolds**, 1182 groups under the sentinel convention and 1186
   under the per-molecule convention. The bootstrap resamples 1182 units in the
   statistics, so no interval in this report is affected; the novel band would be 218
   groups under the sentinel convention and 220 under the other, and all novel-band
   figures use the 218.

**The group-aware Wilcoxon is a low-power test, and its p-values must not be read as
confirming a null.** Only 98 groups carry both classes and at least two molecules, so
the test compares 98 paired differences no matter how many molecules were scored. Only
5 of the 31 comparisons reach p < 0.05 on it, and the smallest p in the table is
2.3e-04 — for a comparison whose DeLong p is 1.9e-23. A large Wilcoxon p therefore
means "the 98 qualifying groups do not order consistently", not "there is no
difference". The primary comparison's p = 0.92 is reported as a description of the
group-level ordering, not as evidence of equivalence; the equivalence statement rests
on the bootstrap interval sitting inside ±0.01.


**Endpoint selection.** The classical endpoint of every matched comparison is the
model with the highest pooled training-side out-of-fold AUROC on that representation.
No test number participated:

| Representation | Selected | Pooled OOF AUROC |
|---|---|---:|
| smiles_bert_cls_768d | lightgbm | 0.743305 |
| smiles_bert_anova_4d | logistic_regression | 0.662249 |
| smiles_bert_anova_8d | mlp | 0.673821 |

anova_4d was a close call — logistic_regression 0.662249 against mlp 0.661090 — which
is why an `all_classical_baselines` family was added to test every classical model
rather than only the selected one.

### Result counts

The three classes are mutually exclusive and cover all 31 comparisons. "Significant"
and "practically equivalent" are defined by the raw interval, before correction; the
Holm column then says which significant results survive within their family.

| Classification | Rule | Count |
|---|---|---:|
| significant | DeLong p < 0.05 **and** the bootstrap interval excludes 0 | 18 |
| inconclusive | neither of the other two | 8 |
| practically equivalent | interval entirely inside ±0.01 | 5 |

| Family | Comparisons | Significant after Holm |
|---|---:|---:|
| primary_matched | 2 | **0** |
| secondary_matched | 12 | 7 |
| all_classical_baselines | 8 | 1 |
| unmatched_reference | 2 | 2 |
| fingerprint_vs_smiles_bert | 7 | 6 |
| **Total** | **31** | **16** |

Two of the 18 significant results do not survive Holm: `anova_4d random_forest` and
`anova_8d random_forest` in `all_classical_baselines`, both at Holm p = 0.074. They
are labelled "significant, not after Holm" wherever they appear.

### The primary matched comparison

| Comparison | ΔAUROC | 95% CI | DeLong p | Holm p | Bootstrap p | Wilcoxon p | Class |
|---|---:|---|---:|---:|---:|---:|---|
| anova_4d: logistic_regression − quantum sigmoid s03 | −0.0032 | [−0.0076, +0.0009] | 0.0575 | 0.0578 | 0.125 | 0.923 | practically equivalent |
| anova_8d: mlp − quantum sigmoid s03 | +0.0151 | [−0.0028, +0.0338] | 0.0289 | 0.0578 | 0.107 | 0.193 | inconclusive |

Neither survives Holm correction within the primary family of two. The anova_4d
result is the closest thing to a null: the interval sits entirely inside the
equivalence band, so the difference is smaller than the pre-declared |d| < 0.01
bound. The Wilcoxon p of 0.92 describes the ordering of the 98 qualifying scaffold
groups and adds nothing to that conclusion.

**This is not evidence of quantum advantage, and not evidence of quantum
disadvantage.** It is evidence that on a 4-dimensional input, a four-qubit circuit
and the best classical model on that same matrix differ by less than 0.01 AUROC at
this sample size — the interval's upper bound is +0.0009, so a difference as large as
0.01 in favour of the classical model is not excluded by the data either.

### Statistically significant findings (after Holm, within family)

**Secondary matched, 7 of 12 significant after Holm.** All seven favour the classical
arm, and the three largest all involve the overlap readout:

| Comparison | ΔAUROC | 95% CI | Holm p |
|---|---:|---|---:|
| anova_8d: mlp − overlap s02 | +0.1016 | [+0.0710, +0.1328] | 5.8e-16 |
| anova_8d: mlp − overlap s01 | +0.0809 | [+0.0542, +0.1108] | 5.8e-12 |
| anova_8d: mlp − overlap s03 | +0.0625 | [+0.0388, +0.0902] | 1.1e-08 |
| anova_4d: logistic_regression − overlap s01 | +0.0280 | [+0.0089, +0.0476] | 2.6e-03 |
| anova_8d: mlp − sigmoid s02 | +0.0236 | [+0.0053, +0.0424] | 6.3e-03 |
| anova_4d: logistic_regression − overlap s02 | +0.0167 | [+0.0035, +0.0305] | 3.7e-03 |
| anova_4d: logistic_regression − sigmoid s01 | +0.0086 | [+0.0022, +0.0154] | 1.2e-02 |

The remaining five are three inconclusive (`anova_4d overlap s03`,
`anova_8d sigmoid s01`, `anova_8d sigmoid s03`) and two practically equivalent
(`anova_4d sigmoid s02` and `s03`, the last of which is the primary comparison again).

**Unmatched reference, 2 of 2 significant after Holm.** cls_768d lightgbm beats the
quantum primary by +0.0897 [+0.0646, +0.1144] on anova_4d (Holm p = 5.3e-20) and
+0.1045 [+0.0795, +0.1319] on anova_8d (Holm p = 3.2e-24). **This is not a matched
comparison and must never be presented as one** — the classical model consumes 768
dimensions and the quantum model consumes 4 or 8. It is reported, labelled, and used
only as context.

**Fingerprint versus SMILES-BERT, 6 of 7 significant after Holm.** All six favour the
fingerprint arm. The seventh is inconclusive:

| Comparison (cls_768d lightgbm − fingerprint) | ΔAUROC | 95% CI | Holm p |
|---|---:|---|---:|
| random_forest_combined | −0.0877 | [−0.1073, −0.0688] | 1.3e-22 |
| lightgbm_combined | −0.0749 | [−0.0953, −0.0550] | 6.4e-17 |
| random_forest_fingerprints | −0.0648 | [−0.0878, −0.0425] | 6.9e-10 |
| tanimoto_svm_fingerprints | −0.0637 | [−0.0872, −0.0416] | 1.8e-09 |
| lightgbm_fingerprints | −0.0519 | [−0.0755, −0.0296] | 6.2e-07 |
| random_forest_descriptors | −0.0213 | [−0.0434, −0.0005] | 3.5e-02 |
| lightgbm_descriptors | +0.0091 | [−0.0166, +0.0328] | 0.335 — **inconclusive** |

**All-classical-baselines, 1 of 8 significant after Holm.** This family tests the
quantum primary against every classical model on the same matrix, not only the
selected endpoint:

| Classical model | Representation | ΔAUROC | 95% CI | Holm p | Class |
|---|---|---:|---|---:|---|
| lightgbm | anova_4d | −0.0259 | [−0.0414, −0.0103] | 3.2e-03 | **significant, quantum ahead** |
| random_forest | anova_4d | −0.0228 | [−0.0415, −0.0039] | 0.074 | significant, not after Holm |
| mlp | anova_4d | −0.0020 | [−0.0095, +0.0053] | 0.827 | practically equivalent |
| logistic_regression | anova_4d | −0.0032 | [−0.0076, +0.0009] | 0.173 | practically equivalent |
| random_forest | anova_8d | +0.0219 | [+0.0013, +0.0430] | 0.074 | significant, not after Holm |
| mlp | anova_8d | +0.0151 | [−0.0028, +0.0338] | 0.116 | inconclusive |
| logistic_regression | anova_8d | +0.0132 | [−0.0014, +0.0274] | 0.115 | inconclusive |
| lightgbm | anova_8d | +0.0074 | [−0.0140, +0.0287] | 0.827 | inconclusive |

### The one result that favours the quantum arm, stated carefully

On `anova_4d`, the quantum primary (sigmoid, seed 20261203, AUROC 0.6888) beats
`lightgbm` on the identical matrix (0.6629) by 0.0259 AUROC, interval
[−0.0414, −0.0103] expressed as classical minus quantum, Holm p = 3.2e-03.

**This is not quantum advantage, and it must not be reported as such.** Four reasons:

1. The quantum arm's endpoint was pre-registered on training-side evidence; the
   lightgbm endpoint was chosen because it is the *weakest* of the four classical
   models on this representation by training-side OOF AUROC (0.6485 against 0.6622
   for the selected logistic_regression). Beating the weakest classical model is not
   the same as beating the best one.
2. Against the selected classical endpoint the difference is −0.0032 and practically
   equivalent.
3. It does not replicate on anova_8d, where the direction reverses and the classical
   arm is ahead for every one of the four classical models.
4. The pre-registered protocol names the sigmoid readout's anova_4d and anova_8d
   configurations as **not distinguishable** on training-side evidence (mean gap
   −0.00008 AUROC, sd 0.011343 across three seeds — "the gap is far inside the
   spread"), and for that reason names **neither** as the single primary quantum
   configuration. A result on one and not the other is therefore not a stable effect.

The honest summary: on these 4- and 8-dimensional inputs the circuit is competitive
with the classical models on the same matrix, sometimes marginally ahead of the
weaker ones, and never significantly ahead of the best one.

---

## 6. Main scientific findings

1. **The fingerprint representation is still the strongest input on this benchmark.**
   `random_forest_combined` reaches AUROC 0.8662 on the frozen test set, against
   0.7864 for the best SMILES-BERT model. Six of seven fingerprint comparisons
   significantly favour the fingerprint arm after Holm correction. The best
   SMILES-BERT model is not distinguishable from the weakest fingerprint model
   (`lightgbm_descriptors`, ΔAUROC +0.0091, p = 0.335).

2. **The SMILES-BERT embedding is a usable but not superior representation.** It
   reaches 0.7864 AUROC from a frozen, never-fine-tuned ChemBERTa-100M-MLM encoder
   with CLS pooling. Every reduction of it costs accuracy, and the two 8-dimensional
   reductions are indistinguishable from each other. Best model per representation:
   cls_768d 0.7864, pca_16d 0.7360, pca_8d 0.6970, anova_8d 0.6958, anova_4d 0.6868,
   pca_4d 0.6788.

3. **On the identical reduced matrix, a four-qubit circuit is competitive but not
   superior.** The pre-registered primary comparison is practically equivalent on
   anova_4d (ΔAUROC −0.0032, interval inside ±0.01) and inconclusive on anova_8d
   (+0.0151). Neither survives Holm correction. No quantum advantage is claimed.

4. **The overlap readout is unusable at a fixed threshold, and the sigmoid readout is
   not.** Across the six overlap runs F1 ranges from 0.0844 to 0.6526 and MCC from
   0.0083 to 0.2545, while AUROC stays within 0.5875 to 0.6714 and within 0.6576 to
   0.6714 on anova_4d. The three anova_4d seeds span only 0.0138 AUROC yet their F1
   values are 0.2822, 0.6140 and 0.6497. The cause is calibration, not discrimination
   — see section 7 and `reports/final/QUANTUM_IMPLEMENTATION_AUDIT.md`.

5. **All arms degrade on structurally novel molecules, and the fingerprint arm
   degrades most.** Familiar-to-novel AUROC loss: fingerprint 0.1198, SMILES-BERT
   classical 0.0442, SMILES-BERT quantum 0.0395. The fingerprint arm remains best in
   every band.

6. **Rankings are broadly but not perfectly stable across novelty bands.** Spearman
   rho between familiar and novel is +0.80; between intermediate and novel, +0.92.
   Within the top ten the ordering moves: `cls_768d / logistic_regression` is 11th
   overall but 4th in the novel band, and `pca_16d / mlp` is outside the top ten
   overall but 9th in the novel band.

7. **A training-side cross-validation leak inflated the reduced representations by up
   to 0.0078 AUROC and inverted the ranking of the two weakest representations.** It
   did not touch any validation or test number. The corrected protocol is now the
   honest training-side estimate and is reported alongside the recorded one.

8. **The circuit's across-seed spread measures initialisation only, not the encoding.**
   All 12 quantum runs share one random projection per representation, because the
   projection seed is never wired to the run seed. The recorded within-cell standard
   deviations (three seeds each) are 0.0044 for `anova_8d sigmoid`, 0.0059 for
   `anova_4d sigmoid`, 0.0073 for `anova_4d overlap` and 0.0196 for
   `anova_8d overlap`. All four are lower bounds on the true configuration spread.

---

## 7. Remaining technical weaknesses

### Quantum implementation — six issues, detailed in `reports/final/QUANTUM_IMPLEMENTATION_AUDIT.md`

| # | Issue | Severity | Affects stored results? | Fix cost | New experiment? |
|---|---|---|---|---|---|
| 1 | Overlap readout calibration | **P0** | No — affects interpretation | Reporting rule now; calibration is a new config | Yes |
| 2 | Untrained reference states | P1 | No — affects interpretation | Spec field + optional second pass | Yes |
| 3 | Fixed projection seed | P1 | No — affects interpretation | 1 line + new spec field | Yes (~4 min) |
| 4 | Summation encoding default | **P0** | **No** — kernel arm only | Change default + guard test | No |
| 5 | Gradient verification | P2 | No — currently correct | Add finite-difference cross-check | No |
| 6 | Input sensitivity | P2 | No — currently correct | Add similarity-preservation check | No |

**The single most important reporting rule from this audit:** an overlap-readout F1 or
MCC at a fixed 0.50 must never be compared against a sigmoid-readout F1 or MCC at the
same threshold. The overlap probabilities occupy a band up to 22 times narrower, so
the cut point falls almost arbitrarily. Compare the two readouts by AUROC, AUPRC,
Brier score or log loss — all of which are in `TEST_METRICS.csv`.

### Statistical and design weaknesses

1. **One scaffold split.** Every test number is from `scaffold_r0`. The repository
   holds five frozen partitions, but they are repeated measurements of one benchmark,
   not independent replicates. Across-partition spread is partition stability, never
   a standard error over replicates.
2. **The novel band is small and class-imbalanced.** 291 molecules, 218 scaffold
   groups, positive rate 0.3265 against 0.5014 in the familiar band. Per-band AUROC
   differences mix a structural-novelty effect with a class-balance effect.
3. **The equivalence bound is a convention, not a powered quantity.** |d| < 0.01 was
   not derived from a power calculation. Every raw interval is reported so a reader
   can apply a different bound.
4. **The quantum arm has three seeds per configuration.** With a shared projection
   (issue 3), the across-seed spread is a lower bound.
5. **The external hERG set is not independent.** 413 of its 553 molecules (74.7%)
   match the benchmark by InChIKey exact or parent; 87.3% overlap at some level. Per
   `results/publication_benchmark_v1/external_validation/EXTERNAL_VALIDATION_REPORT.md`,
   67 to 93 external molecules sit in each frozen test set, so a score on them is a
   re-scoring of the test set. External validation must be reported stratified by
   overlap.
6. **The label rule is unverifiable.** Recorded in project memory as a known
   constraint; it is not re-derived here.
7. **Pooling was not re-selected at full scale.** On the full cohort, 3-fold
   scaffold-grouped CV inside the training rows measured mean pooling at
   0.7437 ± 0.0155 against CLS 0.7208 ± 0.0057
   (`results/smiles_bert_hybrid/SMILES_BERT_FEATURE_ANALYSIS_full.json`), and CLS is
   still the pre-registered selection. Changing it now would invalidate every stored
   embedding and every recorded result.
8. **The quantum configuration ranking was made on the leaked training-side numbers.**
   The protocol records this and does not re-rank, because re-ranking after freezing
   would be a selection decision.

### Noted but not fixed, because fixing requires approval

- `FeatureMapSpec.name` still defaults to `"hamming"`, the defective summation
  encoding. It is a P0 item in the quantum **kernel** arm only; nothing in the
  SMILES-BERT results is affected, because that arm uses
  `VQCSpec(encoding="multi_projected")`. Changing a shared-module default is a
  behaviour change and was not made.
- `scripts/37_diagnose_quantum_kernel_signal.py:90` still defaults
  `--feature-map hamming`.

---

## 8. Paper publication readiness

### Ready

| Item | Status |
|---|---|
| Frozen test evaluation with a pre-registered protocol | Done, 18 checksums, verified |
| Metric reproduction from saved predictions | Done, 36 models, 8.88e-16 |
| Independent verification script, separate from the producer | Done |
| Leakage audit with a corrected re-run and before/after table | Done |
| Novelty-stratified results with verified band direction | Done, 43 models × 4 bands |
| Paired statistics with scaffold-grouped bootstrap | Done, 31 comparisons |
| Multiple-comparison correction | Done, Holm within family |
| Publication figures from verified sources | Done, 5 figures + manifest |
| Quantum implementation audit | Done, 6 issues |
| Full test suite with honest counts | Done, 357 passed / 2 skipped / 0 failed |

### Not ready

| Item | Why | Cost |
|---|---|---|
| Overlap-readout calibration study | Phase 5 not approved | New experiment |
| Projection-seed sweep | Phase 5 not approved | ~4 min, new experiment |
| Finite-difference gradient cross-check | Not written | Small, no new experiment |
| State-similarity preservation check | Not written | Small, no new experiment |
| Summation-encoding default fix + guard test | Needs approval to change a shared default | Small |
| Cross-partition confirmation of the test conclusions | Not run | Expensive, needs approval |
| External validation stratified by overlap | Not run | Moderate |
| Verified citation package | Not started | Research task |
| LaTeX manuscript | Stub only: `main.tex` is 35 lines, the seven `sections/*.tex` are 4 to 17 lines each, 83 lines in total; `pdflatex`, `xelatex` and `latexmk` are all absent | Writing task |
| Updated PDF report | Not created — see below | Writing task |

### On the submission report

The task asked me to update "the existing short submission report" if the verified
results justify it. **No file with that name or description exists in the repository**
— not in the working tree, not in `git log --all`, and not on any local or remote
branch. The nearest documents are:

| Path | Size | What it is |
|---|---:|---|
| `results/publication_benchmark_v1/reports/PUBLICATION_BENCHMARK_REPORT.md` | 44,317 B | The publication benchmark v1 report, 22 numbered sections. Its scope is the 10,824-molecule benchmark, not the SMILES-BERT frozen test. |
| `results/publication_benchmark_v1/RESUME_PROGRESS_REPORT.md` | 15,632 B | Progress report from the same benchmark. |
| `paper/quantum_benchmark/main.tex` + `sections/*.tex` | 838 B root, 83 lines total | A LaTeX stub, never compiled. |
| `docs/smiles_bert_hybrid_pipeline.md` | 22,793 B | The SMILES-BERT pipeline document, describing the 512-molecule pilot. |

**Decision: no submission report was created or updated.** Creating a "submission
report" where none exists would be inventing a deliverable, and updating
`PUBLICATION_BENCHMARK_REPORT.md` would mix the SMILES-BERT frozen-test results into
a document whose declared scope is a different benchmark. This document is the
status report the task asked for; the submission report remains an outstanding item
that needs a decision on what it should be and what it should cover.

**No PDF was created.** The verified results justify one, but a PDF would duplicate
this document and the two audit reports without adding evidence, and the repository's
existing PDF generators write to fixed paths that already hold files. If a PDF is
wanted, say so and I will generate one from this document.

---

## 9. Recommended next experiments

Ordered by expected value per unit cost. **None of these has been run.** All require
approval.

| # | Experiment | Cost | Expected value | Why |
|---|---|---|---|---|
| 1 | **Projection-seed sweep** on the pre-registered primary configuration, 5 seeds | ~4 min | **High** | One-line fix plus a new spec field. It converts the across-seed spread from a lower bound into a real measurement, and it addresses a P1 audit issue directly. |
| 2 | **Overlap-readout calibration** — fit Platt or isotonic on training-side out-of-fold predictions, apply unchanged to test | ~10 min | **High** | Addresses the P0 audit issue. Would tell us whether the overlap readout's AUROC (0.5875 to 0.6714) survives a sensible threshold. Must be a new configuration `overlap_calibrated`, never a fix to the existing one. |
| 3 | **Finite-difference gradient cross-check**, n = 8, eps = 1e-6, rtol = 1e-4 | Seconds | Medium | Closes the gap between "gradient exists" and "gradient is correct". Extends the existing gate; does not replace it. |
| 4 | **State-similarity preservation check** — correlate fingerprint Tanimoto with state fidelity | Seconds | Medium | Would have caught the readout information loss that the current sensitivity gate misses. |
| 5 | **Summation-encoding default fix + guard test** | Small | Medium | P0 for the quantum kernel arm. Needs approval because it changes a shared-module default. Nothing in the SMILES-BERT results is affected. |
| 6 | **Cross-partition confirmation** of the frozen-test conclusions on `scaffold_r1` to `r4` | Expensive | Medium | Would show whether the fingerprint-versus-SMILES-BERT gap and the novelty degradation are stable across partitions. Must be reported as partition stability, never as a standard error over replicates. |
| 7 | **External validation stratified by overlap** | Moderate | Medium | The external set is 74.7% identical to the benchmark; unstratified external numbers would overstate generalisation. |
| 8 | **Reference-state ablation** (`reference_theta_source = "trained"`) | Moderate | Low to medium | Answers whether the untrained reference frame costs anything. Needs a second training pass. |
| 9 | **Fine-tuning the encoder** | Expensive | Unknown | The whole SMILES-BERT arm uses a frozen encoder. Fine-tuning could close the gap to the fingerprint arm, but it invalidates every stored embedding and is a different experiment. |

---

## 10. Final outstanding-task checklist

### Completed this session

- [x] Task 1 — novelty analysis finished; 43 models, 4 bands, 172 rows; direction verified by recomputation at deviation 0.0
- [x] Task 2 — corrected cross-validation verified; 15/15 leakage tests; before/after table; 5 remaining issues documented
- [x] Task 3 — final test results reviewed and reproduced; 8 verification checks; 36 models reproduce to 8.88e-16
- [x] Task 4 — 31 paired comparisons with DeLong, scaffold-grouped bootstrap, Wilcoxon, Holm; significant / inconclusive / equivalent separated
- [x] Task 5 — six-issue quantum implementation audit; no experiment run, no configuration changed
- [x] Task 6 — full test suite: 357 passed, 2 skipped, 0 failed
- [x] Task 7 — this document, plus two audit reports and five figures
- [x] Task 8 — no branch switch, no merge, no commit, no push, no reset, no clean, no deletion, no overwrite

### Outstanding

- [ ] **Phase 5 overlap-readout study** — not approved, not run
- [ ] **Phase 5 projection-seed sweep** — not approved, not run
- [ ] **Summation-encoding default change** (`pennylane_kernel.py:36`) + guard test — needs approval
- [ ] **Diagnostic script default change** (`37_diagnose_quantum_kernel_signal.py:90`) — needs approval
- [ ] **Finite-difference gradient cross-check** — not written
- [ ] **State-similarity preservation check** — not written
- [ ] **Cross-partition confirmation** — not run, expensive
- [ ] **External validation stratified by overlap** — not run
- [ ] **Verified citation package** — not started
- [ ] **LaTeX manuscript** — stub only
- [ ] **Submission report** — does not exist; needs a decision on scope
- [ ] **Updated PDF report** — not created; available on request
- [ ] **Git commit of this session's work** — 19 untracked paths, awaiting explicit approval

### Files created this session

Scripts (9): `scripts/smiles_bert/12_corrected_reduction_cv.py`,
`13_freeze_test_protocol.py`, `14_embed_test_partition.py`,
`15_evaluate_frozen_test.py`, `16_fingerprint_arm_fixed_threshold.py`,
`17_novelty_stratified_analysis.py`, `18_verify_test_results.py`,
`19_paired_statistics.py`, `20_generate_figures.py`

Source (1): `src/qktox/smiles_bert/fold_cv.py`

Tests (1): `tests/test_smiles_bert_fold_cv_leakage.py`

Also present as untracked but **not** written by this session (they predate it and
are listed only so the `git status` output is fully accounted for):
`scripts/audit_report_common.py`, `scripts/generate_model_inputs_audit_pdf.py`,
`paper/progress_reports/Quantum_Kernel_Toxicity_Model_Inputs_Prediction_Flow_and_Repository_Audit.pdf`,
`frontend/`.

Results: `results/smiles_bert_hybrid/frozen_test_protocol/` (1 file),
`results/smiles_bert_hybrid/methodology_audit/` (3 files),
`results/smiles_bert_hybrid/final_test/` (9 files),
`final_test/statistics/` (3 files), `final_test/figures/` (6 files)

Reports (3): `reports/final/CORRECTED_CV_BEFORE_AFTER.md`,
`reports/final/QUANTUM_IMPLEMENTATION_AUDIT.md`,
`reports/final/OVERNIGHT_RESEARCH_STATUS.md`

**None of these files has been committed, pushed or merged.**

---

## What completed

All eight tasks. Task 1's background process finished with exit code 0 after 717 s
and its output was captured in full. Task 4's statistics run finished with exit code 0
after 546 s, producing 31 comparisons. Five figures were generated. The full test
suite ran clean: **357 passed, 2 skipped, 0 failed, 7 warnings in 125 s**, re-run at
the end of the session.

## What failed

Nothing failed. Two tests skipped because `qiskit` is not installed
(`tests/test_quantum_reservoir.py:7`, `tests/test_vqc.py:7`, both
`pytest.importorskip("qiskit")`); this is an environment fact, not a defect.
`tests/qm_hybrid` is an empty directory and collects no tests.

Two things were found and **not** fixed, because fixing either would mean regenerating
a committed artefact:

- `group_aware_qualifying_groups` reports 1182 on every row when 98 groups actually
  qualified for the Wilcoxon test (section 5). The p-values are correct; the column
  name is wrong.
- `n_scaffold_groups` is 1182 in the statistics and 1186 in `TEST_MANIFEST.json`,
  because two scripts group the five acyclic test molecules differently (section 5).
  No interval is affected.

## What remains running

Nothing. All background processes have exited.

## Important new results

- The stored novelty column is a dissimilarity, verified by recomputation at
  deviation 0.0 — not by reading a docstring.
- The fingerprint arm degrades 2.7× more than either SMILES-BERT arm from familiar to
  novel chemistry, while remaining best in every band.
- On anova_4d, the quantum primary and the best classical model differ by less than
  the pre-declared 0.01 equivalence bound (ΔAUROC −0.0032, interval
  [−0.0076, +0.0009]).
- The quantum primary beats `lightgbm` on the identical anova_4d matrix by 0.0259
  AUROC (Holm p = 3.2e-03) — reported, and explicitly not claimed as advantage.
- The cross-validation leak inflated anova_4d by 0.0078 AUROC and inverted the
  ranking of the two weakest representations, but touched no test number.
- All 36 test metrics reproduce from saved predictions to 8.88e-16, and all 36 models
  reproduce their recorded validation predictions to 1.11e-16.
- Of 31 paired comparisons, 18 are significant before correction and **16 survive
  Holm**; neither primary matched comparison does.

## Remaining problems

The six quantum implementation issues in section 7, of which two are P0. The
one-split limitation. The small, class-imbalanced novel band. The unverified label
rule. The non-independent external set. The stub manuscript. The absent submission
report. The two labelling defects above.

## Exact commands for the next session

```bash
# Environment (always the project .venv; .venv-smilesbert lacks pytest,
# .venv-pennylane lacks yaml and rdkit)
.venv/Scripts/python.exe -m pytest tests/ -q

# Re-run the leakage tests only
.venv/Scripts/python.exe -m pytest tests/test_smiles_bert_fold_cv_leakage.py -q

# Re-verify the frozen test results (writes TEST_RESULTS_VERIFICATION.json;
# refuses to overwrite an existing file)
.venv/Scripts/python.exe scripts/smiles_bert/18_verify_test_results.py

# Regenerate the paired statistics (~9 min; refuses to overwrite)
.venv/Scripts/python.exe scripts/smiles_bert/19_paired_statistics.py

# Regenerate the figures (--overwrite required, since FIGURE_MANIFEST.json exists)
.venv/Scripts/python.exe scripts/smiles_bert/20_generate_figures.py --overwrite

# Re-run the novelty-stratified analysis (~12 min; refuses to overwrite)
.venv/Scripts/python.exe scripts/smiles_bert/17_novelty_stratified_analysis.py

# Review what is untracked before any commit
git status --porcelain
```

**The two labelling defects can be fixed in one pass** by editing
`scripts/smiles_bert/19_paired_statistics.py` to report the real qualifying-group
count, then deleting the three files in `final_test/statistics/` and re-running
script 19. That deletes a result to regenerate it, so it needs approval first. The
cleaner route is to write the regenerated table to a new namespace.

**Before any commit:** ask. Nothing in this session has been committed, and the
branch has not been switched or merged.

---

## Files this report draws on

Every number above was read from one of these, each verified this session:

| File | How it was verified |
|---|---|
| `results/smiles_bert_hybrid/final_test/TEST_METRICS.csv` | 36 models × 11 metrics reproduced from saved predictions to 8.88e-16 |
| `results/smiles_bert_hybrid/final_test/TEST_MANIFEST.json` | 36 of 36 models reproduce their recorded validation predictions to 1.11e-16; `test_labels_used_for = "scoring only"` |
| `results/smiles_bert_hybrid/final_test/TEST_EMBEDDING_MANIFEST.json` | 2,165 test molecules, 0 train and 0 validation id overlap, frozen encoder |
| `results/smiles_bert_hybrid/final_test/TEST_METRICS_fingerprint_arm_fixed050.csv` | 7 models reproduced from stored fingerprint probabilities at 0.50 |
| `results/smiles_bert_hybrid/final_test/TEST_NOVELTY_STRATIFIED.csv` | novelty recomputed from 7,790 training SMILES, max abs deviation 0.0; per-arm means and all five Spearman correlations recomputed |
| `results/smiles_bert_hybrid/final_test/TEST_NOVELTY_STRATIFIED_MANIFEST.json` | band counts and class balance match the table |
| `results/smiles_bert_hybrid/final_test/statistics/TEST_PAIRED_COMPARISONS.csv` | regenerated this session; endpoint selection from training-side OOF only; all 31 rows re-read |
| `results/smiles_bert_hybrid/final_test/statistics/TEST_PAIRED_FAMILY_SUMMARY.csv` | per-family counts match the 31 rows |
| `results/smiles_bert_hybrid/final_test/TEST_CONFUSION_MATRICES.csv` | 36 rows each summing to 2,165 |
| `results/smiles_bert_hybrid/methodology_audit/TEST_RESULTS_VERIFICATION.json` | written by the independent verifier |
| `results/smiles_bert_hybrid/methodology_audit/REDUCTION_CV_LEAKAGE_AUDIT_full.{csv,json}` | 15/15 leakage tests; reproduction of the committed artefacts confirmed |
| `results/smiles_bert_hybrid/frozen_test_protocol/FROZEN_TEST_PROTOCOL.json` | frozen before any test label was read; `test_labels_loaded: false`, 18 checksums, no missing inputs |
| `results/smiles_bert_hybrid/predictions/classical_oof_predictions_full.csv` | pooled OOF AUROC recomputed for all 12 representation-model pairs; 7,790 rows each |
| `results/smiles_bert_hybrid/SMILES_BERT_FEATURE_ANALYSIS_full.json` | pooling comparison read directly |
| `results/publication_benchmark_v1/external_validation/EXTERNAL_VALIDATION_REPORT.md` | 74.7% identity overlap and the 67–93 in-test figures read directly |
| `src/qktox/novelty.py`, `pennylane_vqc.py`, `pennylane_kernel.py`, `smiles_bert/quantum.py`, `smiles_bert/fold_cv.py`, `statistics.py` | read directly |
| `data/processed/herg_karim.csv`, `data/splits/herg_karim_scaffold.json` | read to recount scaffolds, bands and the five acyclic molecules |

**Nothing was invented, extrapolated or smoothed.** Where a number could not be
drawn from a verified source, it is absent and the reason is stated.
