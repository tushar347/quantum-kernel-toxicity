# Novelty Analysis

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


This document covers the second half of the research question: what happens on
structurally unfamiliar molecules.

---

## 1. The definition, and the direction trap

```
novelty(x) = 1 - max Tanimoto similarity to the TRAINING set
```

The stored column `test_novelty` is a **dissimilarity**. Higher means *less*
familiar. Reading it as a similarity would invert every band label and every
conclusion drawn from them, so the direction was verified by recomputation
rather than by inspection.

| Verification | Result |
|---|---|
| Recomputed from the 7,790 training SMILES | yes, 6.31 s |
| Maximum absolute deviation from the stored column | **0.0** |
| Exactly equal to the stored column | yes |
| Stored column is a dissimilarity | yes |
| Similarity range observed | 0.172414 - 1.0 |
| Molecules with novelty exactly 0 | 9 |

The direction check is concrete: a molecule whose nearest training neighbour has
Tanimoto 1.0 must have novelty 0 and sit in the familiar band. Those nine
molecules do. If the column were a similarity they would sit at 1.0 and would be
labelled novel.

**The nine are not duplicate SMILES.** They are pairs that differ by a ring size
or a bond placement that the radius-2 Morgan fingerprint cannot distinguish, so
their Tanimoto is exactly 1.0 while their InChIKey, parent key and scaffold all
differ. The split keeps them apart because the split is scaffold-grouped, not
because the fingerprint tells them apart.

---

## 2. Band boundaries

```
familiar     : novelty <= 0.4
intermediate : 0.4 < novelty <= 0.6
novel        : novelty > 0.6
```

The rule comes from `qktox.classical_evaluation.novelty_bin`, with expected
edges `[0.0, 0.4, 0.6, 1.0]`. Molecules exactly on an edge are assigned to the
lower band: 8 molecules sit exactly at the familiar edge and 12 exactly at the
intermediate edge. Bands computed from the stored column match bands computed
from the recomputed column, and all values lie in the unit interval.

---

## 3. [TEST] Band geometry on the primary partition

### F. Band geometry (identical for every arm; one test partition)

| Band | n | Positives | Negatives | Positive rate | Scaffold groups |
|---|---:|---:|---:|---:|---:|
| familiar | 1416 | 710 | 706 | 0.5014 | 771 |
| intermediate | 458 | 236 | 222 | 0.5153 | 286 |
| novel | 291 | 95 | 196 | 0.3265 | 218 |
| all | 2165 | 1041 | 1124 | 0.4808 | 1182 |

Three facts matter more than the rest:

- The **novel band holds 291 molecules**. That is 13.4% of the test set.
- The novel band's **positive rate is 0.3265** against 0.5014 in the familiar
  band. The bands are not balanced on the label.
- The per-band scaffold-group counts sum to 1,275 against a partition total of
  1,182, because 90 groups span more than one band. That is a property of the
  stratification, not an error.

### 3.1 The two spanning counts, disambiguated

`BAND_SPANNING_GROUP_COUNTS_ADDENDUM.json` exists because two different counts
were both called "the number of groups spanning both bands":

| Count | Value | What it supports |
|---|---:|---|
| `n_groups_spanning_familiar_and_novel` | **5** | The degradation estimator's bootstrap. These groups make AUROC(familiar) and AUROC(novel) dependent, so both bands must be recomputed inside each replicate rather than bootstrapped separately. |
| `n_groups_spanning_familiar_and_intermediate` | 71 | Reporting only. |
| `n_groups_spanning_intermediate_and_novel` | 20 | Reporting only. |
| `n_groups_spanning_more_than_one_band` | **90** | The explanation of why the per-band group counts sum to more than the partition total. |

The source report's `band_sizes.n_groups_spanning_both_bands = 5` holds the
familiar-and-novel count only. It does not include the intermediate band. The
addendum records this explicitly so that no reader has to guess which number a
claim refers to.

---

## 4. [TEST] Per-band AUROC for every model

### E. Per-band AUROC for every model

| Arm | Model | all | familiar | intermediate | novel | Deg. |
|---|---|---:|---:|---:|---:|---:|
| `fingerprint` | `svm_fingerprints / tanimoto_svm_fingerprints s0` | 0.8422 | 0.8676 | 0.8282 | 0.6893 | 0.1784 |
| `fingerprint` | `forest_fingerprints / random_forest_fingerprints s0` | 0.8433 | 0.8618 | 0.8359 | 0.7248 | 0.1370 |
| `fingerprint` | `forest_combined / random_forest_combined s0` | 0.8662 | 0.8838 | 0.8517 | 0.7531 | 0.1307 |
| `fingerprint` | `fingerprints / lightgbm_fingerprints s0` | 0.8303 | 0.8479 | 0.8124 | 0.7297 | 0.1182 |
| `fingerprint` | `combined / lightgbm_combined s0` | 0.8534 | 0.8712 | 0.8332 | 0.7614 | 0.1098 |
| `fingerprint` | `forest_descriptors / random_forest_descriptors s0` | 0.7997 | 0.8211 | 0.7621 | 0.7132 | 0.1079 |
| `fingerprint` | `descriptors / lightgbm_descriptors s0` | 0.7693 | 0.7827 | 0.7359 | 0.7261 | 0.0566 |
| `smiles_bert_classical` | `smiles_bert_anova_8d / random_forest s20261216` | 0.6958 | 0.7173 | 0.6652 | 0.6216 | 0.0956 |
| `smiles_bert_classical` | `smiles_bert_cls_768d / mlp s20261216` | 0.7864 | 0.7983 | 0.7773 | 0.7038 | 0.0945 |
| `smiles_bert_classical` | `smiles_bert_cls_768d / random_forest s20261216` | 0.7767 | 0.7847 | 0.7815 | 0.7026 | 0.0822 |
| `smiles_bert_classical` | `smiles_bert_cls_768d / lightgbm s20261216` | 0.7784 | 0.7879 | 0.7713 | 0.7140 | 0.0739 |
| `smiles_bert_classical` | `smiles_bert_anova_8d / lightgbm s20261216` | 0.6813 | 0.6969 | 0.6653 | 0.6246 | 0.0723 |
| `smiles_bert_classical` | `smiles_bert_pca_4d / logistic_regression s20261216` | 0.6666 | 0.6857 | 0.6470 | 0.6146 | 0.0712 |
| `smiles_bert_classical` | `smiles_bert_anova_4d / mlp s20261216` | 0.6868 | 0.6978 | 0.6805 | 0.6358 | 0.0620 |
| `smiles_bert_classical` | `smiles_bert_anova_4d / random_forest s20261216` | 0.6660 | 0.6742 | 0.6620 | 0.6229 | 0.0513 |
| `smiles_bert_classical` | `smiles_bert_pca_4d / mlp s20261216` | 0.6788 | 0.6863 | 0.6816 | 0.6353 | 0.0511 |
| `smiles_bert_classical` | `smiles_bert_anova_8d / logistic_regression s20261216` | 0.6871 | 0.6967 | 0.6865 | 0.6465 | 0.0501 |
| `smiles_bert_classical` | `smiles_bert_pca_16d / logistic_regression s20261216` | 0.6953 | 0.6916 | 0.7188 | 0.6438 | 0.0477 |
| `smiles_bert_classical` | `smiles_bert_pca_4d / lightgbm s20261216` | 0.6589 | 0.6684 | 0.6512 | 0.6213 | 0.0471 |
| `smiles_bert_classical` | `smiles_bert_pca_8d / logistic_regression s20261216` | 0.6865 | 0.6941 | 0.6821 | 0.6530 | 0.0411 |
| `smiles_bert_classical` | `smiles_bert_anova_4d / logistic_regression s20261216` | 0.6855 | 0.6942 | 0.6797 | 0.6532 | 0.0410 |
| `smiles_bert_classical` | `smiles_bert_pca_16d / random_forest s20261216` | 0.7360 | 0.7323 | 0.7561 | 0.6930 | 0.0392 |
| `smiles_bert_classical` | `smiles_bert_anova_8d / mlp s20261216` | 0.6890 | 0.6897 | 0.7040 | 0.6537 | 0.0360 |
| `smiles_bert_classical` | `smiles_bert_pca_8d / random_forest s20261216` | 0.6970 | 0.7037 | 0.6920 | 0.6691 | 0.0346 |
| `smiles_bert_classical` | `smiles_bert_anova_4d / lightgbm s20261216` | 0.6629 | 0.6704 | 0.6537 | 0.6384 | 0.0320 |
| `smiles_bert_classical` | `smiles_bert_pca_16d / lightgbm s20261216` | 0.7247 | 0.7146 | 0.7527 | 0.6883 | 0.0263 |
| `smiles_bert_classical` | `smiles_bert_pca_4d / random_forest s20261216` | 0.6490 | 0.6578 | 0.6336 | 0.6339 | 0.0239 |
| `smiles_bert_classical` | `smiles_bert_cls_768d / logistic_regression s20261216` | 0.7492 | 0.7457 | 0.7529 | 0.7281 | 0.0176 |
| `smiles_bert_classical` | `smiles_bert_pca_8d / lightgbm s20261216` | 0.6832 | 0.6815 | 0.6884 | 0.6778 | 0.0038 |
| `smiles_bert_classical` | `smiles_bert_pca_8d / mlp s20261216` | 0.6913 | 0.6848 | 0.6980 | 0.7013 | -0.0165 |
| `smiles_bert_classical` | `smiles_bert_pca_16d / mlp s20261216` | 0.7110 | 0.6949 | 0.7339 | 0.7118 | -0.0169 |
| `smiles_bert_quantum` | `smiles_bert_anova_8d / vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261202 sigmoid s20261202` | 0.6654 | 0.6842 | 0.6551 | 0.6113 | 0.0729 |
| `smiles_bert_quantum` | `smiles_bert_anova_4d / vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261202 overlap s20261202` | 0.6688 | 0.6817 | 0.6632 | 0.6311 | 0.0506 |
| `smiles_bert_quantum` | `smiles_bert_anova_8d / vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261201 sigmoid s20261201` | 0.6719 | 0.6877 | 0.6594 | 0.6398 | 0.0479 |
| `smiles_bert_quantum` | `smiles_bert_anova_4d / vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261201 sigmoid s20261201` | 0.6769 | 0.6884 | 0.6690 | 0.6406 | 0.0478 |
| `smiles_bert_quantum` | `smiles_bert_anova_8d / vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261203 sigmoid s20261203` | 0.6739 | 0.6853 | 0.6727 | 0.6384 | 0.0469 |
| `smiles_bert_quantum` | `smiles_bert_anova_4d / vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261203 sigmoid s20261203` | 0.6888 | 0.6995 | 0.6781 | 0.6541 | 0.0454 |
| `smiles_bert_quantum` | `smiles_bert_anova_4d / vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261203 overlap s20261203` | 0.6714 | 0.6813 | 0.6655 | 0.6381 | 0.0432 |
| `smiles_bert_quantum` | `smiles_bert_anova_4d / vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261202 sigmoid s20261202` | 0.6825 | 0.6944 | 0.6680 | 0.6524 | 0.0420 |
| `smiles_bert_quantum` | `smiles_bert_anova_8d / vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261203 overlap s20261203` | 0.6266 | 0.6323 | 0.6267 | 0.6004 | 0.0320 |
| `smiles_bert_quantum` | `smiles_bert_anova_8d / vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261201 overlap s20261201` | 0.6081 | 0.6123 | 0.6111 | 0.5853 | 0.0270 |
| `smiles_bert_quantum` | `smiles_bert_anova_4d / vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261201 overlap s20261201` | 0.6576 | 0.6575 | 0.6640 | 0.6403 | 0.0172 |
| `smiles_bert_quantum` | `smiles_bert_anova_8d / vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261202 overlap s20261202` | 0.5875 | 0.5844 | 0.5975 | 0.5831 | 0.0013 |

`Deg.` is `AUROC(familiar) - AUROC(novel)`. A positive value means the model is
worse on structurally unfamiliar molecules.

---

## 5. [TEST] Degradation is real and universal

| Arm | n models | min | median | max |
|---|---:|---:|---:|---:|
| fingerprint | 7 | 0.056558 | 0.118200 | 0.178357 |
| SMILES-BERT classical | 24 | -0.016920 | 0.044090 | 0.095641 |
| SMILES-BERT quantum | 12 | 0.001321 | 0.044315 | 0.072894 |

**41 of 43 models show positive degradation.** The two exceptions are
`smiles_bert_pca_16d` mlp (-0.016920) and `smiles_bert_pca_8d` mlp (-0.016518),
both small and both inside their own intervals. The fingerprint arm degrades
most, on every model and by a wide margin.

---

## 6. [TEST] Per-band AUROC with intervals, fingerprint arm

| Model | Band | n | Positive rate | AUROC | 95% CI | Pos. F1 | MCC |
|---|---|---:|---:|---:|---|---:|---:|
| `lightgbm_combined` | `familiar` | 1416 | 0.501412 | 0.871213 | [0.841861, 0.899119] | 0.788142 | 0.587018 |
| `lightgbm_combined` | `intermediate` | 458 | 0.515284 | 0.833181 | [0.780028, 0.877152] | 0.748858 | 0.527176 |
| `lightgbm_combined` | `novel` | 291 | 0.326460 | 0.761386 | [0.694249, 0.824784] | 0.532544 | 0.350748 |
| `lightgbm_descriptors` | `familiar` | 1416 | 0.501412 | 0.782659 | [0.742089, 0.821832] | 0.691466 | 0.403622 |
| `lightgbm_descriptors` | `intermediate` | 458 | 0.515284 | 0.735885 | [0.679080, 0.791186] | 0.660508 | 0.366112 |
| `lightgbm_descriptors` | `novel` | 291 | 0.326460 | 0.726101 | [0.653419, 0.793528] | 0.527473 | 0.313718 |
| `lightgbm_fingerprints` | `familiar` | 1416 | 0.501412 | 0.847899 | [0.817247, 0.878025] | 0.767323 | 0.550840 |
| `lightgbm_fingerprints` | `intermediate` | 458 | 0.515284 | 0.812414 | [0.758826, 0.859710] | 0.720554 | 0.480827 |
| `lightgbm_fingerprints` | `novel` | 291 | 0.326460 | 0.729699 | [0.657173, 0.800531] | 0.531073 | 0.329552 |
| `random_forest_combined` | `familiar` | 1416 | 0.501412 | 0.883804 | [0.853828, 0.911264] | 0.798834 | 0.611648 |
| `random_forest_combined` | `intermediate` | 458 | 0.515284 | 0.851676 | [0.801088, 0.898554] | 0.745283 | 0.542879 |
| `random_forest_combined` | `novel` | 291 | 0.326460 | 0.753142 | [0.681175, 0.819012] | 0.496894 | 0.322940 |
| `random_forest_descriptors` | `familiar` | 1416 | 0.501412 | 0.821129 | [0.785815, 0.856058] | 0.727273 | 0.481107 |
| `random_forest_descriptors` | `intermediate` | 458 | 0.515284 | 0.762130 | [0.704873, 0.813873] | 0.680556 | 0.406213 |
| `random_forest_descriptors` | `novel` | 291 | 0.326460 | 0.713212 | [0.638381, 0.785836] | 0.508287 | 0.287887 |
| `random_forest_fingerprints` | `familiar` | 1416 | 0.501412 | 0.861764 | [0.831244, 0.891489] | 0.771778 | 0.552842 |
| `random_forest_fingerprints` | `intermediate` | 458 | 0.515284 | 0.835872 | [0.786407, 0.881097] | 0.712264 | 0.480710 |
| `random_forest_fingerprints` | `novel` | 291 | 0.326460 | 0.724812 | [0.647573, 0.803405] | 0.483660 | 0.331403 |
| `tanimoto_svm_fingerprints` | `familiar` | 1416 | 0.501412 | 0.867616 | [0.839950, 0.894075] | 0.791726 | 0.587787 |
| `tanimoto_svm_fingerprints` | `intermediate` | 458 | 0.515284 | 0.828161 | [0.775914, 0.874506] | 0.731034 | 0.497606 |
| `tanimoto_svm_fingerprints` | `novel` | 291 | 0.326460 | 0.689259 | [0.605515, 0.776174] | 0.521277 | 0.292925 |

---

## 7. [TEST] Per-band AUROC with intervals, the matched 4-dimensional arm

| Arm | Model | Readout | Seed | Band | n | AUROC | 95% CI | Pos. F1 | MCC |
|---|---|---|---:|---|---:|---:|---|---:|---:|
| `smiles_bert_classical` | `lightgbm` | - | 20261216 | `familiar` | 1416 | 0.670396 | [0.631944, 0.707491] | 0.609455 | 0.242145 |
| `smiles_bert_classical` | `lightgbm` | - | 20261216 | `intermediate` | 458 | 0.653726 | [0.598769, 0.708057] | 0.624454 | 0.250076 |
| `smiles_bert_classical` | `lightgbm` | - | 20261216 | `novel` | 291 | 0.638400 | [0.563086, 0.711924] | 0.484305 | 0.180314 |
| `smiles_bert_classical` | `logistic_regression` | - | 20261216 | `familiar` | 1416 | 0.694217 | [0.654736, 0.733573] | 0.629630 | 0.295424 |
| `smiles_bert_classical` | `logistic_regression` | - | 20261216 | `intermediate` | 458 | 0.679722 | [0.621391, 0.733918] | 0.637363 | 0.281210 |
| `smiles_bert_classical` | `logistic_regression` | - | 20261216 | `novel` | 291 | 0.653222 | [0.566764, 0.730748] | 0.520548 | 0.244802 |
| `smiles_bert_classical` | `mlp` | - | 20261216 | `familiar` | 1416 | 0.697804 | [0.657098, 0.737666] | 0.609718 | 0.303342 |
| `smiles_bert_classical` | `mlp` | - | 20261216 | `intermediate` | 458 | 0.680524 | [0.623481, 0.736372] | 0.606205 | 0.291695 |
| `smiles_bert_classical` | `mlp` | - | 20261216 | `novel` | 291 | 0.635768 | [0.548962, 0.716466] | 0.465347 | 0.183427 |
| `smiles_bert_classical` | `random_forest` | - | 20261216 | `familiar` | 1416 | 0.674213 | [0.634955, 0.712366] | 0.625181 | 0.268854 |
| `smiles_bert_classical` | `random_forest` | - | 20261216 | `intermediate` | 458 | 0.661971 | [0.603117, 0.716664] | 0.603524 | 0.215792 |
| `smiles_bert_classical` | `random_forest` | - | 20261216 | `novel` | 291 | 0.622932 | [0.541480, 0.693173] | 0.473214 | 0.160599 |
| `smiles_bert_quantum` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261201` | `overlap` | 20261201 | `familiar` | 1416 | 0.657527 | [0.616000, 0.697365] | 0.668871 | 0.044659 |
| `smiles_bert_quantum` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261201` | `overlap` | 20261201 | `intermediate` | 458 | 0.663975 | [0.605869, 0.718632] | 0.679191 | 0.002025 |
| `smiles_bert_quantum` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261201` | `overlap` | 20261201 | `novel` | 291 | 0.640333 | [0.565583, 0.712477] | 0.489474 | -0.002127 |
| `smiles_bert_quantum` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261202` | `overlap` | 20261202 | `familiar` | 1416 | 0.681724 | [0.640327, 0.720527] | 0.624909 | 0.273332 |
| `smiles_bert_quantum` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261202` | `overlap` | 20261202 | `intermediate` | 458 | 0.663193 | [0.608328, 0.716774] | 0.648760 | 0.256108 |
| `smiles_bert_quantum` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261202` | `overlap` | 20261202 | `novel` | 291 | 0.631096 | [0.549663, 0.706076] | 0.476190 | 0.155715 |
| `smiles_bert_quantum` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261203` | `overlap` | 20261203 | `familiar` | 1416 | 0.681291 | [0.638532, 0.722033] | 0.283753 | 0.184355 |
| `smiles_bert_quantum` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261203` | `overlap` | 20261203 | `intermediate` | 458 | 0.665502 | [0.609950, 0.720186] | 0.285714 | 0.159133 |
| `smiles_bert_quantum` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261203` | `overlap` | 20261203 | `novel` | 291 | 0.638077 | [0.564102, 0.706426] | 0.263566 | 0.134609 |
| `smiles_bert_quantum` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261201` | `sigmoid` | 20261201 | `familiar` | 1416 | 0.688433 | [0.647385, 0.727457] | 0.616667 | 0.288480 |
| `smiles_bert_quantum` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261201` | `sigmoid` | 20261201 | `intermediate` | 458 | 0.669014 | [0.613056, 0.721885] | 0.627803 | 0.278736 |
| `smiles_bert_quantum` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261201` | `sigmoid` | 20261201 | `novel` | 291 | 0.640602 | [0.554229, 0.722533] | 0.506912 | 0.225329 |
| `smiles_bert_quantum` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261202` | `sigmoid` | 20261202 | `familiar` | 1416 | 0.694416 | [0.654178, 0.733676] | 0.617960 | 0.294572 |
| `smiles_bert_quantum` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261202` | `sigmoid` | 20261202 | `intermediate` | 458 | 0.668003 | [0.609746, 0.721960] | 0.617117 | 0.261669 |
| `smiles_bert_quantum` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261202` | `sigmoid` | 20261202 | `novel` | 291 | 0.652417 | [0.566447, 0.730917] | 0.511628 | 0.235587 |
| `smiles_bert_quantum` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261203` | `sigmoid` | 20261203 | `familiar` | 1416 | 0.699497 | [0.659671, 0.738933] | 0.609435 | 0.291807 |
| `smiles_bert_quantum` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261203` | `sigmoid` | 20261203 | `intermediate` | 458 | 0.678081 | [0.619056, 0.732465] | 0.623853 | 0.290185 |
| `smiles_bert_quantum` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261203` | `sigmoid` | 20261203 | `novel` | 291 | 0.654082 | [0.569587, 0.729745] | 0.509804 | 0.248552 |

This is the table that makes the matched comparison visible band by band. On the
identical `smiles_bert_anova_4d` matrix, the four classical estimators and the
six quantum runs occupy overlapping intervals in every band.

---

## 8. The quantum arm's lower degradation is a base effect, not robustness

The quantum arm degrades least in absolute terms (median 0.044315 against the
fingerprint arm's 0.118200). **This is not evidence that quantum generalises
better to unfamiliar chemistry.** It starts from a much lower base:

| Arm | Best model | Familiar AUROC | Novel AUROC | Degradation |
|---|---|---:|---:|---:|
| fingerprint | `random_forest_combined` | 0.883804 | 0.753142 | 0.130662 |
| SMILES-BERT classical | `smiles_bert_cls_768d` mlp | 0.798335 | 0.703826 | 0.094509 |
| SMILES-BERT quantum | `anova_4d` sigmoid s20261203 | 0.699497 | 0.654082 | 0.045415 |

A model that scores 0.70 on familiar molecules has less room to fall than one
that scores 0.88. **The quantum arm is worse in both bands.** Any document that
reports the degradation column without the base column is misleading, and this
package always presents them together.

---

## 9. [TEST] The difference-in-differences is unresolvable

| Comparison | A | B | Deg. A | Deg. B | DiD (A-B) | 95% CI | Width | Class |
|---|---|---|---:|---:|---:|---|---:|---|
| `matched_quantum_vs_classical` | `classical|smiles_bert_anova_4d|logistic_regression` | `quantum|smiles_bert_anova_4d|overlap|20261201` | 0.040994 | 0.017194 | +0.023800 | [-0.031601, +0.078684] | 0.110285 | `inconclusive` |
| `matched_quantum_vs_classical` | `classical|smiles_bert_anova_4d|logistic_regression` | `quantum|smiles_bert_anova_4d|overlap|20261202` | 0.040994 | 0.050628 | -0.009634 | [-0.045987, +0.029212] | 0.075199 | `inconclusive` |
| `matched_quantum_vs_classical` | `classical|smiles_bert_anova_4d|logistic_regression` | `quantum|smiles_bert_anova_4d|overlap|20261203` | 0.040994 | 0.043214 | -0.002220 | [-0.052734, +0.046387] | 0.099121 | `inconclusive` |
| `matched_quantum_vs_classical` | `classical|smiles_bert_anova_4d|logistic_regression` | `quantum|smiles_bert_anova_4d|sigmoid|20261201` | 0.040994 | 0.047832 | -0.006837 | [-0.030252, +0.017401] | 0.047653 | `inconclusive` |
| `matched_quantum_vs_classical` | `classical|smiles_bert_anova_4d|logistic_regression` | `quantum|smiles_bert_anova_4d|sigmoid|20261202` | 0.040994 | 0.041999 | -0.001005 | [-0.012698, +0.009841] | 0.022539 | `inconclusive` |
| `matched_quantum_vs_classical` | `classical|smiles_bert_anova_4d|logistic_regression` | `quantum|smiles_bert_anova_4d|sigmoid|20261203` | 0.040994 | 0.045416 | -0.004421 | [-0.021226, +0.010945] | 0.032170 | `inconclusive` |
| `matched_quantum_vs_classical` | `classical|smiles_bert_anova_8d|mlp` | `quantum|smiles_bert_anova_8d|overlap|20261201` | 0.036006 | 0.027028 | +0.008978 | [-0.073327, +0.089028] | 0.162355 | `inconclusive` |
| `matched_quantum_vs_classical` | `classical|smiles_bert_anova_8d|mlp` | `quantum|smiles_bert_anova_8d|overlap|20261202` | 0.036006 | 0.001321 | +0.034686 | [-0.046062, +0.117929] | 0.163992 | `inconclusive` |
| `matched_quantum_vs_classical` | `classical|smiles_bert_anova_8d|mlp` | `quantum|smiles_bert_anova_8d|overlap|20261203` | 0.036006 | 0.031955 | +0.004052 | [-0.074924, +0.079872] | 0.154796 | `inconclusive` |
| `matched_quantum_vs_classical` | `classical|smiles_bert_anova_8d|mlp` | `quantum|smiles_bert_anova_8d|sigmoid|20261201` | 0.036006 | 0.047877 | -0.011871 | [-0.073339, +0.045630] | 0.118969 | `inconclusive` |
| `matched_quantum_vs_classical` | `classical|smiles_bert_anova_8d|mlp` | `quantum|smiles_bert_anova_8d|sigmoid|20261202` | 0.036006 | 0.072894 | -0.036888 | [-0.102939, +0.025916] | 0.128855 | `inconclusive` |
| `matched_quantum_vs_classical` | `classical|smiles_bert_anova_8d|mlp` | `quantum|smiles_bert_anova_8d|sigmoid|20261203` | 0.036006 | 0.046939 | -0.010933 | [-0.067574, +0.042789] | 0.110362 | `inconclusive` |
| `unmatched_fingerprint_vs_smiles_bert` | `classical|smiles_bert_cls_768d|lightgbm` | `fingerprint|random_forest_combined` | 0.073901 | 0.130662 | -0.056761 | [-0.116363, +0.000147] | 0.116509 | `inconclusive` |

**0 resolvable, 13 inconclusive.** Every interval spans zero. The interval
widths run from 0.022539 (`anova_4d` LR against `anova_4d` sigmoid s20261202)
to 0.163992 (`anova_8d` MLP against `anova_8d` overlap s20261202).

The honest reading is stated in the generating report: *"A DiD whose interval
spans zero means the novel band cannot tell the two models' degradation apart,
and it must be reported as inconclusive rather than as evidence of equality or
of a novelty effect."*

The one comparison that is not a matched-representation pair is
`unmatched_fingerprint_vs_smiles_bert` (`cls_768d` lightgbm against
`random_forest_combined`), which gives -0.056761 with an interval of
[-0.116363, +0.000147]. It is the closest any row comes to resolving, and it
still spans zero. It is also unmatched, so it would not support a causal claim
even if it resolved.

---

## 10. The novel band is too small for strong conclusions

### G. Per-band 95% bootstrap interval width, across all 43 models

| Band | n models | min | median | max |
|---|---:|---:|---:|---:|
| all | 43 | 0.0466 | 0.0587 | 0.0683 |
| familiar | 43 | 0.0541 | 0.0769 | 0.0860 |
| intermediate | 43 | 0.0885 | 0.1129 | 0.1396 |
| novel | 43 | 0.1270 | 0.1488 | 0.1745 |

The novel band's 95% intervals are 0.1270-0.1745 wide, which is 2.5x the
whole-test-set width. **A difference smaller than roughly 0.15 AUROC is not
resolvable in that band.**

A related measurement: for 13 of 43 models the familiar band's 95% interval
*contains* the novel band's point estimate (9 of 24 classical, 4 of 12 quantum,
0 of 7 fingerprint). The fingerprint arm is the only arm whose familiar-to-novel
drop clears its own uncertainty for every model.

**No conclusion in this research rests on the novel band alone.**

---

## 11. The class-balance confound

| Band | Negative | Positive | Positive rate |
|---|---:|---:|---:|
| familiar | 706 | 710 | 0.501412 |
| intermediate | 222 | 236 | 0.515284 |
| novel | 196 | 95 | 0.326460 |

| | |
|---|---:|
| Chi-square statistic | 32.359804 |
| Degrees of freedom | 2 |
| p-value | **9.400648e-08** |
| Label is associated with band | yes |

The bands are not balanced on the label, and the association is strong. A
per-band AUROC difference therefore mixes a structural-novelty effect with a
class-balance effect, and the two cannot be separated with this design. AUROC is
itself invariant to the class ratio, so the balance affects the *interpretation*
of the comparison rather than the AUROC value. The threshold-dependent metrics
(F1, MCC) are affected directly, which is why §6 and §7 show them but §8 and §9
reason from AUROC.

---

## 12. Cross-partition geometry: the novel band is small everywhere

| Partition | Band | n | Scaffold groups | Positives | Negatives | Positive rate | Novelty min | Novelty max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `scaffold_r0` | `familiar` | 1416 | 771 | 710 | 706 | 0.501412 | 0.000000 | 0.400000 |
| `scaffold_r0` | `intermediate` | 458 | 286 | 236 | 222 | 0.515284 | 0.402174 | 0.600000 |
| `scaffold_r0` | `novel` | 291 | 218 | 95 | 196 | 0.326460 | 0.602041 | 0.827586 |
| `scaffold_r1` | `familiar` | 1416 | 767 | 756 | 660 | 0.533898 | 0.000000 | 0.400000 |
| `scaffold_r1` | `intermediate` | 459 | 284 | 229 | 230 | 0.498911 | 0.402439 | 0.600000 |
| `scaffold_r1` | `novel` | 291 | 223 | 86 | 205 | 0.295533 | 0.602041 | 0.900000 |
| `scaffold_r2` | `familiar` | 1386 | 770 | 800 | 586 | 0.577201 | 0.000000 | 0.400000 |
| `scaffold_r2` | `intermediate` | 435 | 282 | 189 | 246 | 0.434483 | 0.402597 | 0.600000 |
| `scaffold_r2` | `novel` | 344 | 238 | 119 | 225 | 0.345930 | 0.602273 | 0.826087 |
| `scaffold_r3` | `familiar` | 1411 | 752 | 685 | 726 | 0.485471 | 0.000000 | 0.400000 |
| `scaffold_r3` | `intermediate` | 418 | 254 | 209 | 209 | 0.500000 | 0.402299 | 0.600000 |
| `scaffold_r3` | `novel` | 336 | 217 | 100 | 236 | 0.297619 | 0.602410 | 0.823529 |
| `scaffold_r4` | `familiar` | 1409 | 779 | 765 | 644 | 0.542938 | 0.000000 | 0.400000 |
| `scaffold_r4` | `intermediate` | 448 | 291 | 220 | 228 | 0.491071 | 0.402299 | 0.600000 |
| `scaffold_r4` | `novel` | 348 | 213 | 167 | 181 | 0.479885 | 0.602041 | 0.823529 |

Only the split geometry is read here. No model was trained and no prediction was
made for r1-r4, so nothing in this section is a performance result.

| | r0 | r1 | r2 | r3 | r4 |
|---|---:|---:|---:|---:|---:|
| novel band n | 291 | 291 | 344 | 336 | 348 |
| novel band positive rate | 0.326460 | 0.295533 | 0.345930 | 0.297619 | 0.479885 |

The novel band never exceeds 348 molecules, and its positive rate moves from
0.2955 to 0.4799 — a swing of 0.184. The r0 novel band is one draw from that
spread, not a stable property of the dataset.

---

## 13. The cross-partition confirmation, fingerprint arm

The fingerprint arm has molecule-level test predictions and novelty bands for
all five partitions (`advanced_analysis_inputs.csv`, 76,958 rows, filtered to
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

**All 35 of 35 model x partition cells show positive degradation** (minimum
0.0486, maximum 0.2142). This is the strongest form of the novelty finding the
repository can produce. The r0 column was validated against the stored
`TEST_NOVELTY_BANDS_fingerprint_arm_fixed050.csv`: all 21 band sizes match
exactly and all 21 AUROCs match to a maximum deviation of 4.56e-07.

**The confound that travels with it.** The bands are not the same population
across partitions (§12). AUROC is base-rate invariant, so the composition
change does not bias the AUROC itself, but the stability range above mixes a
real stability signal with a composition effect. Both must be reported together.

**The five partitions are repeated measurements of one benchmark, not
independent replicates.** Pairwise train Jaccard is 0.5533-0.5719 and test
Jaccard is 0.1023-0.1250. The spread above is partition stability and is never
a standard error over replicates.

---

## 14. What the novelty analysis establishes, and what it does not

### 14.1 Established

1. The novelty column's direction, boundaries, group counts and per-band metrics
   are all correct, verified by independent recomputation to a maximum
   deviation of 0.0 on AUROC and 9.89e-17 on MCC across 172 band rows.
2. Degradation on structurally unfamiliar molecules is real and nearly
   universal: 41 of 43 models on r0, and 35 of 35 fingerprint model x partition
   cells across all five partitions.
3. The fingerprint arm degrades most and is the only arm whose familiar-to-novel
   drop clears its own uncertainty for every model.
4. The quantum arm's smaller absolute degradation is explained by its lower
   starting point, not by robustness.

### 14.2 Not established

1. **That quantum generalises better to unfamiliar chemistry.** 0 of 13
   difference-in-differences comparisons resolve, and the quantum arm is worse
   in both bands.
2. **Any fine-grained ranking of models inside the novel band.** The intervals
   are 0.13-0.17 wide.
3. **That the degradation is caused by structural novelty rather than by the
   class-balance shift.** The label is associated with the band at
   p = 9.40e-08, and the design cannot separate the two.
4. **That the r0 novel band's composition is stable.** Its positive rate is one
   draw from a 0.2955-0.4799 range.

---

## 15. What was not done

- No experiment was run. No model was trained. No configuration was changed.
- No branch was switched, merged, reset or pushed. No commit was made.
- No test label, test prediction, stored novelty column or stratified table was
  touched.
- No novelty finding was exaggerated. The generating reports record
  `novelty_findings_exaggerated: false`.
- The cross-partition fingerprint table in §13 was computed from stored
  predictions and is reported here; it is not a new training run.
