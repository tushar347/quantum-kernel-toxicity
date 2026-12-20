# Independent Test Evaluation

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


This document covers the frozen test evaluation and its verification. It is the
document to read if the question is "is the headline number real?"

---

## 1. What "independent" means here

The test partition is `scaffold_r0`'s 2,165 molecules. It is independent in
three specific senses, each of which is recorded in a manifest rather than
asserted:

1. **No scaffold overlap with training.** The split is Bemis-Murcko
   scaffold-grouped, so every test molecule's core is absent from the training
   rows. The 2,165 test molecules span 1,182 scaffold groups under the sentinel
   convention and 1,186 under the per-molecule convention (the five acyclic
   molecules account for the difference; see `08_STATISTICAL_COMPARISON.md` §6).
2. **No label, feature or novelty value was read before the protocol was
   frozen.** `FROZEN_TEST_PROTOCOL.json` records
   `test_partition_loaded: false`, `test_labels_loaded: false`,
   `test_features_loaded: false`, `test_novelty_loaded: false` and
   `validation_used_for_any_decision_here: false` at the moment of freezing.
3. **No test quantity participated in any decision afterwards.**
   `TEST_MANIFEST.json` records `test_used_for_selection: false`,
   `test_used_for_tuning: false`, `test_used_for_threshold: false`,
   `preprocessing_refitted_on_test: false`, `validation_used_for_fitting:
   false`, `validation_used_for_early_stopping: false`,
   `validation_used_for_threshold: false`, and
   `test_labels_used_for: "scoring only"`.

It is **not** independent of the benchmark's own chemistry in the sense an
external dataset would be. That is a separate question, and the answer is no:
the external hERG set overlaps the benchmark at 74.68% by parent-or-exact
identity. See §9.

---

## 2. The freeze, and the ordering that makes it meaningful

| Step | Script | What it may read |
|---|---|---|
| 1 | `13_freeze_test_protocol.py` | Training-side artefacts only. No test label, no test feature, no test novelty value. |
| 2 | `14_embed_test_partition.py` | The frozen SMILES, the frozen encoder revision, the recorded pooling. No label. |
| 3 | `15_evaluate_frozen_test.py` | Test labels **for scoring only**, after every model is already fitted. |

**Ordering is not optional.** The freeze script records that it read no test
quantity, so a later reader can verify the ordering from the artefact instead
of taking it on trust. The freeze was written at
`2026-12-16T21:38:05.885459+00:00`; the evaluation was written at
`2026-12-16T21:52:09.207611+00:00`, fourteen minutes later.

The freeze also pins 18 input checksums covering the processed dataset, the
split file, the encoder selection, the five projection manifests, the five
projection arrays, the two validation result tables and the leakage audit.
`missing_inputs: []`.

---

## 3. The reproduction gate

Before any model was scored on the test partition, it had to reproduce its own
committed validation predictions.

| | |
|---|---:|
| Models checked | 36 |
| Models reproduced | **36** |
| Tolerance | 1e-09 |
| Maximum absolute deviation | **1.1102230246251565e-16** |

`refit_reproduces_recorded_validation: true` on all 36 rows. A model that could
not reproduce its own recorded validation prediction would have been refused,
not scored. The maximum deviation is one unit in the last place of a double
precision float, which is the floor of the arithmetic rather than a discrepancy.

---

## 4. Independent re-verification

`methodology_audit/TEST_RESULTS_VERIFICATION.json` re-derives every metric from
the saved molecule-level prediction files, without retraining or refitting
anything.

| Check | Result |
|---|---|
| Frozen input checksums | **18 of 18 match**, 0 mismatched |
| Partitions disjoint | yes |
| Partitions cover the cohort | yes |
| Test molecules | 2,165 (1,041 positive / 1,124 negative) |
| Prediction alignment | 24 classical + 12 quantum configurations, every model covers the same 2,165 molecules |
| Ids, labels, scaffolds, SMILES rebuilt from the split | yes |
| Stored decision column is `p >= 0.50` | yes |
| Classical metric reproduction, max deviation | **8.881784197001252e-16** |
| Quantum metric reproduction, max deviation | **1.1102230246251565e-16** |
| All models reproduce | yes |
| Confusion matrices | 36 rows, **all sum to 2,165** |
| Thresholds | `[0.5]`, policies `["fixed_0.50"]`, all fixed at 0.50 |

The verification script records its own constraint: *"This script reads test
labels only to score predictions that already exist. It uses them for no
selection, tuning or threshold decision."*

---

## 5. [TEST] The fingerprint arm, 7 models

### A. The fingerprint arm, 7 models, fixed threshold 0.50

| Model | Representation | AUROC | AUPRC | Pos. F1 | MCC | Bal. acc. | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| `random_forest_combined` | `combined` | 0.866160 | 0.859850 | 0.762391 | 0.571761 | 0.782687 | 0.154658 |
| `lightgbm_combined` | `combined` | 0.853384 | 0.846837 | 0.757789 | 0.554645 | 0.775408 | 0.155569 |
| `random_forest_fingerprints` | `fingerprints` | 0.843264 | 0.841400 | 0.736521 | 0.521833 | 0.758330 | 0.164315 |
| `tanimoto_svm_fingerprints` | `fingerprints` | 0.842158 | 0.836277 | 0.753580 | 0.538168 | 0.768165 | 0.161193 |
| `lightgbm_fingerprints` | `fingerprints` | 0.830324 | 0.829663 | 0.735992 | 0.516685 | 0.756283 | 0.167168 |
| `random_forest_descriptors` | `descriptors` | 0.799723 | 0.789181 | 0.696846 | 0.448949 | 0.722249 | 0.182766 |
| `lightgbm_descriptors` | `descriptors` | 0.769295 | 0.755730 | 0.669688 | 0.392592 | 0.694849 | 0.196045 |

The fingerprint arm's committed test table used a validation-selected threshold
(for example 0.453333 for `random_forest_combined`). That table is preserved
intact. The rows above are the same models re-scored at the fixed 0.50
threshold so that the cross-arm comparison uses one policy. All seven rows
carry `auroc_recomputed_deviation: 0.0`, `auprc_recomputed_deviation: 0.0`,
`f1_at_stored_threshold_deviation: 0.0` and `reproduces_committed_table: True`.

---

## 6. [TEST] The SMILES-BERT classical arm, 24 models

### B. The SMILES-BERT classical arm, 24 models, fixed threshold 0.50

| Representation | Estimator | AUROC | AUPRC | Pos. F1 | MCC | Bal. acc. | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| `smiles_bert_anova_4d` | `mlp` | 0.686826 | 0.652551 | 0.593569 | 0.286281 | 0.640075 | 0.224145 |
| `smiles_bert_anova_4d` | `logistic_regression` | 0.685541 | 0.650700 | 0.619565 | 0.286583 | 0.642790 | 0.224245 |
| `smiles_bert_anova_4d` | `random_forest` | 0.665990 | 0.627294 | 0.603883 | 0.244541 | 0.622150 | 0.230421 |
| `smiles_bert_anova_4d` | `lightgbm` | 0.662908 | 0.633959 | 0.599222 | 0.237044 | 0.618378 | 0.229727 |
| `smiles_bert_anova_8d` | `random_forest` | 0.695800 | 0.655062 | 0.617530 | 0.288297 | 0.643431 | 0.221089 |
| `smiles_bert_anova_8d` | `mlp` | 0.689045 | 0.651968 | 0.600000 | 0.280911 | 0.638525 | 0.223421 |
| `smiles_bert_anova_8d` | `logistic_regression` | 0.687128 | 0.647492 | 0.616285 | 0.271220 | 0.635405 | 0.224241 |
| `smiles_bert_anova_8d` | `lightgbm` | 0.681300 | 0.648527 | 0.604511 | 0.268677 | 0.633487 | 0.225261 |
| `smiles_bert_cls_768d` | `mlp` | 0.786378 | 0.766647 | 0.696694 | 0.414490 | 0.707280 | 0.209056 |
| `smiles_bert_cls_768d` | `lightgbm` | 0.778441 | 0.760126 | 0.683309 | 0.400862 | 0.700023 | 0.191487 |
| `smiles_bert_cls_768d` | `random_forest` | 0.776709 | 0.756326 | 0.668660 | 0.384067 | 0.691059 | 0.196792 |
| `smiles_bert_cls_768d` | `logistic_regression` | 0.749180 | 0.724201 | 0.670520 | 0.367070 | 0.683493 | 0.210973 |
| `smiles_bert_pca_16d` | `random_forest` | 0.736048 | 0.717543 | 0.643781 | 0.336650 | 0.667520 | 0.207825 |
| `smiles_bert_pca_16d` | `lightgbm` | 0.724701 | 0.716680 | 0.632512 | 0.308924 | 0.653998 | 0.210518 |
| `smiles_bert_pca_16d` | `mlp` | 0.710979 | 0.684986 | 0.620347 | 0.291139 | 0.644943 | 0.215698 |
| `smiles_bert_pca_16d` | `logistic_regression` | 0.695318 | 0.670375 | 0.632283 | 0.287957 | 0.644031 | 0.221086 |
| `smiles_bert_pca_4d` | `mlp` | 0.678795 | 0.647239 | 0.612822 | 0.289135 | 0.643415 | 0.225804 |
| `smiles_bert_pca_4d` | `logistic_regression` | 0.666599 | 0.632314 | 0.586707 | 0.233359 | 0.616015 | 0.228862 |
| `smiles_bert_pca_4d` | `lightgbm` | 0.658948 | 0.632431 | 0.603662 | 0.257763 | 0.628397 | 0.233149 |
| `smiles_bert_pca_4d` | `random_forest` | 0.649050 | 0.623203 | 0.588235 | 0.234346 | 0.616566 | 0.237426 |
| `smiles_bert_pca_8d` | `random_forest` | 0.696970 | 0.669845 | 0.617575 | 0.278400 | 0.638857 | 0.220187 |
| `smiles_bert_pca_8d` | `mlp` | 0.691315 | 0.662458 | 0.613793 | 0.273662 | 0.636420 | 0.221951 |
| `smiles_bert_pca_8d` | `logistic_regression` | 0.686542 | 0.649593 | 0.625896 | 0.275906 | 0.638000 | 0.223968 |
| `smiles_bert_pca_8d` | `lightgbm` | 0.683242 | 0.656324 | 0.612165 | 0.262033 | 0.630850 | 0.224803 |

---

## 7. [TEST] The quantum arm, 12 runs

### C. The quantum arm, 12 runs, fixed threshold 0.50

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

---

## 8. [TEST] The complete metric table and the confusion matrices

### 8.1 All 36 models, 16 columns

| Arm | Representation | Model | Readout | Seed | AUROC | AUPRC | Accuracy | Precision | Recall | Pos. F1 | Macro F1 | Bal. acc. | MCC | Brier | Log loss | OOF-thr F1 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `classical` | `smiles_bert_cls_768d` | `logistic_regression` | - | 20261216 | 0.749180 | 0.724201 | 0.684065 | 0.672464 | 0.668588 | 0.670520 | 0.683530 | 0.683493 | 0.367070 | 0.210973 | 0.626847 | 0.700707 |
| `classical` | `smiles_bert_cls_768d` | `random_forest` | - | 20261216 | 0.776709 | 0.756326 | 0.692841 | 0.694617 | 0.644573 | 0.668660 | 0.691196 | 0.691059 | 0.384067 | 0.196792 | 0.577465 | 0.714449 |
| `classical` | `smiles_bert_cls_768d` | `lightgbm` | - | 20261216 | 0.778441 | 0.760126 | 0.701155 | 0.696607 | 0.670509 | 0.683309 | 0.700203 | 0.700023 | 0.400862 | 0.191487 | 0.563800 | 0.705325 |
| `classical` | `smiles_bert_cls_768d` | `mlp` | - | 20261216 | 0.786378 | 0.766647 | 0.707621 | 0.695029 | 0.698367 | 0.696694 | 0.707241 | 0.707280 | 0.414490 | 0.209056 | 0.687476 | 0.728129 |
| `classical` | `smiles_bert_pca_4d` | `logistic_regression` | - | 20261216 | 0.666599 | 0.632314 | 0.618014 | 0.611458 | 0.563881 | 0.586707 | 0.615809 | 0.616015 | 0.233359 | 0.228862 | 0.649501 | 0.667341 |
| `classical` | `smiles_bert_pca_4d` | `random_forest` | - | 20261216 | 0.649050 | 0.623203 | 0.618476 | 0.611399 | 0.566763 | 0.588235 | 0.616407 | 0.616566 | 0.234346 | 0.237426 | 0.672371 | 0.650618 |
| `classical` | `smiles_bert_pca_4d` | `lightgbm` | - | 20261216 | 0.658948 | 0.632431 | 0.630023 | 0.622449 | 0.585975 | 0.603662 | 0.628379 | 0.628397 | 0.257763 | 0.233149 | 0.661697 | 0.650872 |
| `classical` | `smiles_bert_pca_4d` | `mlp` | - | 20261216 | 0.678795 | 0.647239 | 0.645727 | 0.645745 | 0.583093 | 0.612822 | 0.643150 | 0.643415 | 0.289135 | 0.225804 | 0.643197 | 0.668783 |
| `classical` | `smiles_bert_pca_8d` | `logistic_regression` | - | 20261216 | 0.686542 | 0.649593 | 0.638337 | 0.622624 | 0.629203 | 0.625896 | 0.637937 | 0.638000 | 0.275906 | 0.223968 | 0.639228 | 0.666209 |
| `classical` | `smiles_bert_pca_8d` | `random_forest` | - | 20261216 | 0.696970 | 0.669845 | 0.640185 | 0.631526 | 0.604227 | 0.617575 | 0.638923 | 0.638857 | 0.278400 | 0.220187 | 0.630270 | 0.676482 |
| `classical` | `smiles_bert_pca_8d` | `lightgbm` | - | 20261216 | 0.683242 | 0.656324 | 0.631871 | 0.620316 | 0.604227 | 0.612165 | 0.630918 | 0.630850 | 0.262033 | 0.224803 | 0.641490 | 0.667786 |
| `classical` | `smiles_bert_pca_8d` | `mlp` | - | 20261216 | 0.691315 | 0.662458 | 0.637875 | 0.629929 | 0.598463 | 0.613793 | 0.636462 | 0.636420 | 0.273662 | 0.221951 | 0.634198 | 0.675045 |
| `classical` | `smiles_bert_anova_4d` | `logistic_regression` | - | 20261216 | 0.685541 | 0.650700 | 0.644342 | 0.637843 | 0.602305 | 0.619565 | 0.642827 | 0.642790 | 0.286583 | 0.224245 | 0.639689 | 0.667586 |
| `classical` | `smiles_bert_anova_4d` | `random_forest` | - | 20261216 | 0.665990 | 0.627294 | 0.623095 | 0.610402 | 0.597502 | 0.603883 | 0.622206 | 0.622150 | 0.244541 | 0.230421 | 0.654359 | 0.661248 |
| `classical` | `smiles_bert_anova_4d` | `lightgbm` | - | 20261216 | 0.662908 | 0.633959 | 0.619400 | 0.606897 | 0.591739 | 0.599222 | 0.618432 | 0.618378 | 0.237044 | 0.229727 | 0.651363 | 0.667793 |
| `classical` | `smiles_bert_anova_4d` | `mlp` | - | 20261216 | 0.686826 | 0.652551 | 0.643880 | 0.657710 | 0.540826 | 0.593569 | 0.638338 | 0.640075 | 0.286281 | 0.224145 | 0.639484 | 0.662475 |
| `classical` | `smiles_bert_anova_8d` | `logistic_regression` | - | 20261216 | 0.687128 | 0.647492 | 0.636490 | 0.625743 | 0.607109 | 0.616285 | 0.635479 | 0.635405 | 0.271220 | 0.224241 | 0.640124 | 0.665328 |
| `classical` | `smiles_bert_anova_8d` | `random_forest` | - | 20261216 | 0.695800 | 0.655062 | 0.645266 | 0.641158 | 0.595581 | 0.617530 | 0.643390 | 0.643431 | 0.288297 | 0.221089 | 0.632772 | 0.672425 |
| `classical` | `smiles_bert_anova_8d` | `lightgbm` | - | 20261216 | 0.681300 | 0.648527 | 0.635566 | 0.632075 | 0.579251 | 0.604511 | 0.633305 | 0.633487 | 0.268677 | 0.225261 | 0.642725 | 0.667105 |
| `classical` | `smiles_bert_anova_8d` | `mlp` | - | 20261216 | 0.689045 | 0.651968 | 0.641570 | 0.647386 | 0.559078 | 0.600000 | 0.637657 | 0.638525 | 0.280911 | 0.223421 | 0.638359 | 0.674569 |
| `classical` | `smiles_bert_pca_16d` | `logistic_regression` | - | 20261216 | 0.695318 | 0.670375 | 0.644342 | 0.628680 | 0.635927 | 0.632283 | 0.643959 | 0.644031 | 0.287957 | 0.221086 | 0.632728 | 0.665323 |
| `classical` | `smiles_bert_pca_16d` | `random_forest` | - | 20261216 | 0.736048 | 0.717543 | 0.669284 | 0.667699 | 0.621518 | 0.643781 | 0.667580 | 0.667520 | 0.336650 | 0.207825 | 0.601844 | 0.690936 |
| `classical` | `smiles_bert_pca_16d` | `lightgbm` | - | 20261216 | 0.724701 | 0.716680 | 0.655427 | 0.649141 | 0.616715 | 0.632512 | 0.654082 | 0.653998 | 0.308924 | 0.210518 | 0.607178 | 0.682739 |
| `classical` | `smiles_bert_pca_16d` | `mlp` | - | 20261216 | 0.710979 | 0.684986 | 0.646651 | 0.641684 | 0.600384 | 0.620347 | 0.644947 | 0.644943 | 0.291139 | 0.215698 | 0.619161 | 0.690207 |
| `quantum` | `smiles_bert_anova_4d` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261201` | `overlap` | 20261201 | 0.657562 | 0.620616 | 0.484065 | 0.482309 | 0.995197 | 0.649733 | 0.335384 | 0.502937 | 0.033246 | 0.249014 | 0.691158 | 0.649407 |
| `quantum` | `smiles_bert_anova_4d` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261202` | `overlap` | 20261202 | 0.668824 | 0.631459 | 0.627714 | 0.612225 | 0.615754 | 0.613985 | 0.627242 | 0.627272 | 0.254494 | 0.230165 | 0.652229 | 0.594567 |
| `quantum` | `smiles_bert_anova_4d` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261203` | `overlap` | 20261203 | 0.671370 | 0.633759 | 0.569977 | 0.714844 | 0.175793 | 0.282190 | 0.487616 | 0.555423 | 0.171516 | 0.247952 | 0.689051 | 0.667334 |
| `quantum` | `smiles_bert_anova_4d` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261201` | `sigmoid` | 20261201 | 0.676950 | 0.646433 | 0.640185 | 0.639066 | 0.578290 | 0.607161 | 0.637624 | 0.637900 | 0.277947 | 0.226190 | 0.644097 | 0.663286 |
| `quantum` | `smiles_bert_anova_4d` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261202` | `sigmoid` | 20261202 | 0.682479 | 0.646844 | 0.641109 | 0.641631 | 0.574448 | 0.606183 | 0.638264 | 0.638647 | 0.279808 | 0.225121 | 0.641745 | 0.666208 |
| `quantum` | `smiles_bert_anova_4d` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261203` | `sigmoid` | 20261203 | 0.688789 | 0.650085 | 0.644804 | 0.652466 | 0.559078 | 0.602173 | 0.640678 | 0.641639 | 0.287557 | 0.223881 | 0.639218 | 0.664474 |
| `quantum` | `smiles_bert_anova_8d` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261201` | `overlap` | 20261201 | 0.608117 | 0.574358 | 0.487760 | 0.483902 | 0.981748 | 0.648271 | 0.353023 | 0.505999 | 0.038789 | 0.249582 | 0.692305 | 0.649407 |
| `quantum` | `smiles_bert_anova_8d` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261202` | `overlap` | 20261202 | 0.587463 | 0.538369 | 0.519169 | 0.500000 | 0.046110 | 0.084433 | 0.379204 | 0.501702 | 0.008264 | 0.247790 | 0.688711 | 0.649407 |
| `quantum` | `smiles_bert_anova_8d` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261203` | `overlap` | 20261203 | 0.626590 | 0.594269 | 0.506697 | 0.493360 | 0.963497 | 0.652570 | 0.401126 | 0.523563 | 0.098405 | 0.248780 | 0.690701 | 0.649407 |
| `quantum` | `smiles_bert_anova_8d` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261201` | `sigmoid` | 20261201 | 0.671916 | 0.643261 | 0.624018 | 0.615935 | 0.579251 | 0.597030 | 0.622324 | 0.622366 | 0.245677 | 0.228067 | 0.647877 | 0.662869 |
| `quantum` | `smiles_bert_anova_8d` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261202` | `sigmoid` | 20261202 | 0.665409 | 0.638212 | 0.621247 | 0.605742 | 0.608069 | 0.606903 | 0.620742 | 0.620761 | 0.241489 | 0.228965 | 0.649443 | 0.658616 |
| `quantum` | `smiles_bert_anova_8d` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261203` | `sigmoid` | 20261203 | 0.673913 | 0.643647 | 0.629099 | 0.610390 | 0.632085 | 0.621048 | 0.628932 | 0.629210 | 0.258231 | 0.227663 | 0.646975 | 0.650914 |

### 8.2 Confusion matrices at the fixed 0.50 threshold

| Arm | Representation | Model | Readout | Seed | TP | TN | FP | FN | Sum |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `classical` | `smiles_bert_cls_768d` | `logistic_regression` | - | 20261216 | 696 | 785 | 339 | 345 | 2165 |
| `classical` | `smiles_bert_cls_768d` | `random_forest` | - | 20261216 | 671 | 829 | 295 | 370 | 2165 |
| `classical` | `smiles_bert_cls_768d` | `lightgbm` | - | 20261216 | 698 | 820 | 304 | 343 | 2165 |
| `classical` | `smiles_bert_cls_768d` | `mlp` | - | 20261216 | 727 | 805 | 319 | 314 | 2165 |
| `classical` | `smiles_bert_pca_4d` | `logistic_regression` | - | 20261216 | 587 | 751 | 373 | 454 | 2165 |
| `classical` | `smiles_bert_pca_4d` | `random_forest` | - | 20261216 | 590 | 749 | 375 | 451 | 2165 |
| `classical` | `smiles_bert_pca_4d` | `lightgbm` | - | 20261216 | 610 | 754 | 370 | 431 | 2165 |
| `classical` | `smiles_bert_pca_4d` | `mlp` | - | 20261216 | 607 | 791 | 333 | 434 | 2165 |
| `classical` | `smiles_bert_pca_8d` | `logistic_regression` | - | 20261216 | 655 | 727 | 397 | 386 | 2165 |
| `classical` | `smiles_bert_pca_8d` | `random_forest` | - | 20261216 | 629 | 757 | 367 | 412 | 2165 |
| `classical` | `smiles_bert_pca_8d` | `lightgbm` | - | 20261216 | 629 | 739 | 385 | 412 | 2165 |
| `classical` | `smiles_bert_pca_8d` | `mlp` | - | 20261216 | 623 | 758 | 366 | 418 | 2165 |
| `classical` | `smiles_bert_anova_4d` | `logistic_regression` | - | 20261216 | 627 | 768 | 356 | 414 | 2165 |
| `classical` | `smiles_bert_anova_4d` | `random_forest` | - | 20261216 | 622 | 727 | 397 | 419 | 2165 |
| `classical` | `smiles_bert_anova_4d` | `lightgbm` | - | 20261216 | 616 | 725 | 399 | 425 | 2165 |
| `classical` | `smiles_bert_anova_4d` | `mlp` | - | 20261216 | 563 | 831 | 293 | 478 | 2165 |
| `classical` | `smiles_bert_anova_8d` | `logistic_regression` | - | 20261216 | 632 | 746 | 378 | 409 | 2165 |
| `classical` | `smiles_bert_anova_8d` | `random_forest` | - | 20261216 | 620 | 777 | 347 | 421 | 2165 |
| `classical` | `smiles_bert_anova_8d` | `lightgbm` | - | 20261216 | 603 | 773 | 351 | 438 | 2165 |
| `classical` | `smiles_bert_anova_8d` | `mlp` | - | 20261216 | 582 | 807 | 317 | 459 | 2165 |
| `classical` | `smiles_bert_pca_16d` | `logistic_regression` | - | 20261216 | 662 | 733 | 391 | 379 | 2165 |
| `classical` | `smiles_bert_pca_16d` | `random_forest` | - | 20261216 | 647 | 802 | 322 | 394 | 2165 |
| `classical` | `smiles_bert_pca_16d` | `lightgbm` | - | 20261216 | 642 | 777 | 347 | 399 | 2165 |
| `classical` | `smiles_bert_pca_16d` | `mlp` | - | 20261216 | 625 | 775 | 349 | 416 | 2165 |
| `quantum` | `smiles_bert_anova_4d` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261201` | `overlap` | 20261201 | 1036 | 12 | 1112 | 5 | 2165 |
| `quantum` | `smiles_bert_anova_4d` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261202` | `overlap` | 20261202 | 641 | 718 | 406 | 400 | 2165 |
| `quantum` | `smiles_bert_anova_4d` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261203` | `overlap` | 20261203 | 183 | 1051 | 73 | 858 | 2165 |
| `quantum` | `smiles_bert_anova_4d` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261201` | `sigmoid` | 20261201 | 602 | 784 | 340 | 439 | 2165 |
| `quantum` | `smiles_bert_anova_4d` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261202` | `sigmoid` | 20261202 | 598 | 790 | 334 | 443 | 2165 |
| `quantum` | `smiles_bert_anova_4d` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261203` | `sigmoid` | 20261203 | 582 | 814 | 310 | 459 | 2165 |
| `quantum` | `smiles_bert_anova_8d` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261201` | `overlap` | 20261201 | 1022 | 34 | 1090 | 19 | 2165 |
| `quantum` | `smiles_bert_anova_8d` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261202` | `overlap` | 20261202 | 48 | 1076 | 48 | 993 | 2165 |
| `quantum` | `smiles_bert_anova_8d` | `vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261203` | `overlap` | 20261203 | 1003 | 94 | 1030 | 38 | 2165 |
| `quantum` | `smiles_bert_anova_8d` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261201` | `sigmoid` | 20261201 | 603 | 748 | 376 | 438 | 2165 |
| `quantum` | `smiles_bert_anova_8d` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261202` | `sigmoid` | 20261202 | 633 | 712 | 412 | 408 | 2165 |
| `quantum` | `smiles_bert_anova_8d` | `vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261203` | `sigmoid` | 20261203 | 658 | 704 | 420 | 383 | 2165 |

Every row sums to 2,165. Read the collapsed quantum rows together with §7: the
overlap readout's AUROC is 0.587463-0.671370 while its MCC at 0.50 is
0.008264-0.171516. The model is not useless; the threshold is badly placed for
that readout's probability scale. The repository reports AUROC as primary
precisely so that this does not contaminate the comparison.

---

## 9. What this test set can and cannot support

### 9.1 It can support

- A comparison of 43 models (7 fingerprint + 24 SMILES-BERT classical + 12
  quantum) on identical molecules, identical threshold and identical metrics.
- A paired statistical comparison at the molecule level and at the scaffold-group
  level, because every model predicted the same 2,165 molecules.
- A novelty-stratified analysis, because the novelty vector covers all 2,165
  test molecules and its direction was verified by recomputation (maximum
  absolute deviation 0.0).

### 9.2 It cannot support

- **Any external generalisation claim.** The external hERG set has 553
  molecules, of which 293 match the benchmark exactly, 120 match at parent
  level and 70 at scaffold level; only 70 molecules (23 positive / 47 negative)
  have no identity overlap at all. The audit's verdict is
  *"NOT INDEPENDENT"*, and 82 of the 483 overlapping molecules carry a
  conflicting label (16.98%).
- **Any claim about hERG potency.** The label is binary and the IC50 threshold
  that produced it is not re-derivable from the repository: the upstream table
  carries only `Drug_ID`, `Drug` and `Y`.
- **Any hardware claim.** Every circuit ran on a classical simulator
  (`default.qubit`, and `lightning.qubit` for the kernel track). Nothing here
  measures execution on quantum hardware.
- **Any fine-grained novelty claim.** The novel band holds 291 molecules and
  its 95% intervals are 0.1270-0.1745 wide. See `07_NOVELTY_ANALYSIS.md` §9.

---

## 10. What was not done

- No experiment was run. No model was trained. No configuration was changed.
- No branch was switched, merged, reset or pushed. No commit was made.
- No test label, test prediction or frozen artefact was touched.
- No model was re-selected after the test partition was opened.
- The validation-selected fingerprint table was not overwritten; the
  fixed-threshold re-scoring is a separate file.
