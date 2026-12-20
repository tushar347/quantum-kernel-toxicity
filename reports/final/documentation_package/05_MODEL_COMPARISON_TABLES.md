# Model Comparison Tables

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


This document is the numbers, in one place, tagged by protocol. It contains no
argument. The argument is in `01_SHORT_ACADEMIC_SUBMISSION_REPORT.md` and
`02_FULL_TECHNICAL_RESEARCH_REPORT.md`; the caveats are in
`10_RESEARCH_LIMITATIONS.md`.

Every table below was generated directly from a frozen artefact. The generating
script read the artefact and formatted the cells; no value was retyped,
rounded by hand or carried from memory.

---

## 1. [TEST] The headline, one row per arm

| Arm | Best model | Representation | AUROC | AUPRC | Pos. F1 | MCC | Brier |
|---|---|---|---:|---:|---:|---:|---:|
| fingerprint | `random_forest_combined` | `combined` (ECFP4 + 14 RDKit 2D) | **0.866160** | 0.859850 | 0.762391 | 0.571761 | 0.154658 |
| SMILES-BERT classical | `mlp` | `smiles_bert_cls_768d` | **0.786378** | 0.766647 | 0.696694 | 0.414490 | 0.209056 |
| SMILES-BERT quantum | `vqc ... sigmoid ... s20261203` | `smiles_bert_anova_4d` | **0.688789** | 0.650085 | 0.602173 | 0.287557 | 0.223881 |

All three rows are the same protocol (2,165 frozen test molecules, fixed
threshold 0.50) and may be compared.

**The matched comparison is the honest one.** The quantum arm consumes 4
ANOVA-selected embedding dimensions; the classical model on those *same* four
dimensions reaches 0.685541 against the circuit's 0.688789, a difference of
-0.003248 that sits inside the pre-registered |d| < 0.01 equivalence bound. See
`08_STATISTICAL_COMPARISON.md`.

---

## 2. [TEST] A. The fingerprint arm, 7 models, fixed threshold 0.50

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

---

## 3. [TEST] B. The SMILES-BERT classical arm, 24 models, fixed threshold 0.50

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

## 4. [TEST] C. The quantum arm, 12 runs, fixed threshold 0.50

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

The `Epochs` and `Best epoch` columns are the training-side record carried into
the test manifest, not a test quantity.

**The overlap readout's threshold metrics are not comparable to anything else.**
Four of the six overlap rows collapse at the fixed 0.50 threshold: their MCC
runs 0.008264-0.171516 while their AUROC is 0.587463-0.671370. AUROC is
threshold-free and is the primary metric for exactly this reason. The confusion
matrices in §7 show the collapse directly.

---

## 5. [TEST] D. Per-representation aggregates, classical arm

### D. Per-representation aggregates, classical arm

| Representation | n | Best AUROC | Best model | Mean AUROC | Worst AUROC |
|---|---:|---:|---|---:|---:|
| `smiles_bert_anova_4d` | 4 | 0.686826 | `mlp` | 0.675316 | 0.662908 |
| `smiles_bert_anova_8d` | 4 | 0.695800 | `random_forest` | 0.688318 | 0.681300 |
| `smiles_bert_cls_768d` | 4 | 0.786378 | `mlp` | 0.772677 | 0.749180 |
| `smiles_bert_pca_16d` | 4 | 0.736048 | `random_forest` | 0.716761 | 0.695318 |
| `smiles_bert_pca_4d` | 4 | 0.678795 | `mlp` | 0.663348 | 0.649050 |
| `smiles_bert_pca_8d` | 4 | 0.696970 | `random_forest` | 0.689517 | 0.683242 |

The full 768-dimensional embedding is the strongest SMILES-BERT representation
on every aggregate, and every reduction loses information. That is expected and
is not a defect: the reductions exist so that a 4-qubit circuit can consume the
representation at all.

---

## 6. [TEST] The complete metric table, 36 models x 16 columns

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

The `OOF-thr F1` column is the secondary threshold policy (positive-F1
maximised on training-side out-of-fold predictions). It is carried because it
was already recorded; it never replaces the fixed-0.50 primary.

---

## 7. [TEST] Confusion matrices at the fixed 0.50 threshold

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

Every row sums to 2,165. The five collapsed quantum rows are visible here:
`anova_4d overlap s20261201` predicts positive for 2,148 of 2,165 molecules
(TP 1036 / FP 1112), and `anova_8d overlap s20261202` predicts negative for
2,069 of 2,165 (TN 1076 / FN 993). Both are the same underlying model quality
seen through a badly placed threshold, which is why the primary metric is
threshold-free.

---

## 8. [VAL] The classical arm on the validation partition

| Representation | Model | n features | Fit seconds | AUROC | AUPRC | Pos. F1 | MCC | OOF threshold |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `smiles_bert_cls_768d` | `logistic_regression` | 768 | 1.677466 | 0.760479 | 0.753982 | 0.708197 | 0.386032 | 0.252433 |
| `smiles_bert_cls_768d` | `random_forest` | 768 | 50.551922 | 0.788912 | 0.796909 | 0.694313 | 0.408142 | 0.369716 |
| `smiles_bert_cls_768d` | `lightgbm` | 768 | 27.509967 | 0.801271 | 0.806650 | 0.729167 | 0.461928 | 0.269642 |
| `smiles_bert_cls_768d` | `mlp` | 768 | 8.780482 | 0.788271 | 0.777373 | 0.711364 | 0.415326 | 0.147290 |
| `smiles_bert_pca_4d` | `logistic_regression` | 4 | 0.010735 | 0.703226 | 0.696410 | 0.627358 | 0.274031 | 0.319507 |
| `smiles_bert_pca_4d` | `random_forest` | 4 | 4.708315 | 0.698379 | 0.688989 | 0.655012 | 0.319494 | 0.195736 |
| `smiles_bert_pca_4d` | `lightgbm` | 4 | 0.248373 | 0.714934 | 0.699329 | 0.648148 | 0.300763 | 0.249705 |
| `smiles_bert_pca_4d` | `mlp` | 4 | 1.510287 | 0.720010 | 0.710012 | 0.655093 | 0.314577 | 0.328376 |
| `smiles_bert_pca_8d` | `logistic_regression` | 8 | 0.012033 | 0.724857 | 0.712387 | 0.672646 | 0.327746 | 0.319263 |
| `smiles_bert_pca_8d` | `random_forest` | 8 | 4.942851 | 0.737487 | 0.732841 | 0.686636 | 0.374254 | 0.346684 |
| `smiles_bert_pca_8d` | `lightgbm` | 8 | 0.379003 | 0.730277 | 0.726020 | 0.679590 | 0.353241 | 0.246840 |
| `smiles_bert_pca_8d` | `mlp` | 8 | 2.554184 | 0.741714 | 0.728678 | 0.677532 | 0.363197 | 0.307399 |
| `smiles_bert_anova_4d` | `logistic_regression` | 4 | 0.015084 | 0.703300 | 0.701281 | 0.637911 | 0.265684 | 0.329267 |
| `smiles_bert_anova_4d` | `random_forest` | 4 | 5.500922 | 0.693298 | 0.674445 | 0.627451 | 0.256894 | 0.205323 |
| `smiles_bert_anova_4d` | `lightgbm` | 4 | 0.212259 | 0.699412 | 0.692999 | 0.646992 | 0.284100 | 0.270624 |
| `smiles_bert_anova_4d` | `mlp` | 4 | 1.631632 | 0.710622 | 0.708549 | 0.638197 | 0.299774 | 0.307080 |
| `smiles_bert_anova_8d` | `logistic_regression` | 8 | 0.013402 | 0.702050 | 0.697541 | 0.643757 | 0.284303 | 0.296965 |
| `smiles_bert_anova_8d` | `random_forest` | 8 | 5.186643 | 0.722436 | 0.719553 | 0.644783 | 0.303669 | 0.254021 |
| `smiles_bert_anova_8d` | `lightgbm` | 8 | 0.423868 | 0.718987 | 0.720369 | 0.638596 | 0.289721 | 0.220554 |
| `smiles_bert_anova_8d` | `mlp` | 8 | 1.920457 | 0.724841 | 0.715593 | 0.649227 | 0.323022 | 0.330918 |
| `smiles_bert_pca_16d` | `logistic_regression` | 16 | 0.013047 | 0.736973 | 0.738928 | 0.698768 | 0.380734 | 0.270172 |
| `smiles_bert_pca_16d` | `random_forest` | 16 | 8.278537 | 0.765830 | 0.759831 | 0.686047 | 0.379260 | 0.344579 |
| `smiles_bert_pca_16d` | `lightgbm` | 16 | 0.764871 | 0.766063 | 0.761068 | 0.696655 | 0.395016 | 0.266422 |
| `smiles_bert_pca_16d` | `mlp` | 16 | 1.795275 | 0.769188 | 0.762100 | 0.690782 | 0.390962 | 0.299624 |

**[VAL] is not [TEST].** These 869 molecules are training-side. They were never
used for fitting, early stopping or threshold selection
(`validation_used_for_fitting: false`, `validation_used_for_early_stopping:
false`, `validation_used_for_threshold: false`), but they are also not the
independent test set, and a validation number must never be reported as a test
number.

---

## 9. [VAL] The quantum arm on the validation partition

| Representation | Readout | Seed | Qubits | Layers | Proj./qubit | Epochs | Best epoch | Params | Circuit params | Readout feats | Fit seconds | Final loss | OOF wall s | AUROC | AUPRC | Pos. F1 | MCC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `smiles_bert_anova_4d` | `overlap` | 20261201 | 4 | 2 | 4 | 19 | 7 | 25 | 8 | 16 | 9.043147 | 0.694245 | 23.949970 | 0.651139 | 0.615212 | 0.677966 | 0.114670 |
| `smiles_bert_anova_4d` | `overlap` | 20261202 | 4 | 2 | 4 | 40 | 39 | 25 | 8 | 16 | 19.166659 | 0.663317 | 26.615576 | 0.689256 | 0.684259 | 0.648770 | 0.277064 |
| `smiles_bert_anova_4d` | `overlap` | 20261203 | 4 | 2 | 4 | 20 | 8 | 25 | 8 | 16 | 9.423102 | 0.693139 | 24.496224 | 0.674777 | 0.664770 | 0.272059 | 0.151338 |
| `smiles_bert_anova_4d` | `sigmoid` | 20261201 | 4 | 2 | 4 | 40 | 36 | 16 | 8 | 7 | 16.248846 | 0.652794 | 28.070406 | 0.694872 | 0.695138 | 0.639908 | 0.277430 |
| `smiles_bert_anova_4d` | `sigmoid` | 20261202 | 4 | 2 | 4 | 40 | 40 | 16 | 8 | 7 | 17.320259 | 0.650828 | 33.657945 | 0.702686 | 0.697949 | 0.629630 | 0.263925 |
| `smiles_bert_anova_4d` | `sigmoid` | 20261203 | 4 | 2 | 4 | 40 | 38 | 16 | 8 | 7 | 16.647780 | 0.649922 | 38.687990 | 0.705224 | 0.700461 | 0.624561 | 0.262073 |
| `smiles_bert_anova_8d` | `overlap` | 20261201 | 4 | 2 | 4 | 19 | 7 | 25 | 8 | 16 | 9.282308 | 0.693503 | 22.774191 | 0.579911 | 0.571184 | 0.674419 | 0.072718 |
| `smiles_bert_anova_8d` | `overlap` | 20261202 | 4 | 2 | 4 | 19 | 7 | 25 | 8 | 16 | 9.809299 | 0.690318 | 32.260907 | 0.600932 | 0.588159 | 0.137652 | 0.063482 |
| `smiles_bert_anova_8d` | `overlap` | 20261203 | 4 | 2 | 4 | 19 | 7 | 25 | 8 | 16 | 7.668060 | 0.693015 | 23.168738 | 0.600895 | 0.588464 | 0.670927 | 0.082380 |
| `smiles_bert_anova_8d` | `sigmoid` | 20261201 | 4 | 2 | 4 | 40 | 39 | 16 | 8 | 7 | 16.507344 | 0.654297 | 35.834693 | 0.684965 | 0.667805 | 0.630105 | 0.271177 |
| `smiles_bert_anova_8d` | `sigmoid` | 20261202 | 4 | 2 | 4 | 40 | 40 | 16 | 8 | 7 | 17.159349 | 0.657025 | 38.301438 | 0.671217 | 0.664791 | 0.615034 | 0.222017 |
| `smiles_bert_anova_8d` | `sigmoid` | 20261203 | 4 | 2 | 4 | 29 | 17 | 16 | 8 | 7 | 12.171488 | 0.656272 | 28.060065 | 0.676134 | 0.658210 | 0.633257 | 0.258845 |

The `Final loss` column is the training loss at the last epoch. It is not a
validation loss and not a test loss. The loss floors at 0.649922-0.694245
across all twelve runs, close to ln(2) = 0.693147, which is what a
binary-cross-entropy loss looks like for a model that has learned little beyond
the base rate. The AUROC column is the honest measure of what the circuit
learned.

---

## 10. [CV] Recorded versus corrected pooled out-of-fold AUROC

| Representation | Model | Recorded pooled OOF AUROC | Corrected pooled OOF AUROC | Shift | Matched endpoint |
|---|---|---:|---:|---:|---|
| `smiles_bert_pca_4d` | `logistic_regression` | 0.656787 | 0.656886 | +0.000099 | no |
| `smiles_bert_pca_4d` | `random_forest` | 0.644631 | 0.643283 | -0.001349 | no |
| `smiles_bert_pca_4d` | `lightgbm` | 0.645470 | 0.646163 | +0.000693 | no |
| `smiles_bert_pca_4d` | `mlp` | 0.663492 | 0.663171 | -0.000321 | no |
| `smiles_bert_pca_8d` | `logistic_regression` | 0.669239 | 0.668443 | -0.000795 | no |
| `smiles_bert_pca_8d` | `random_forest` | 0.679936 | 0.676734 | -0.003202 | no |
| `smiles_bert_pca_8d` | `lightgbm` | 0.669019 | 0.668889 | -0.000130 | no |
| `smiles_bert_pca_8d` | `mlp` | 0.675122 | 0.674829 | -0.000293 | no |
| `smiles_bert_anova_4d` | `logistic_regression` | 0.662249 | 0.654497 | -0.007752 | yes |
| `smiles_bert_anova_4d` | `random_forest` | 0.642891 | 0.631991 | -0.010900 | yes |
| `smiles_bert_anova_4d` | `lightgbm` | 0.648461 | 0.639568 | -0.008893 | yes |
| `smiles_bert_anova_4d` | `mlp` | 0.661090 | 0.654213 | -0.006876 | yes |
| `smiles_bert_anova_8d` | `logistic_regression` | 0.668730 | 0.663499 | -0.005231 | yes |
| `smiles_bert_anova_8d` | `random_forest` | 0.672845 | 0.665257 | -0.007588 | yes |
| `smiles_bert_anova_8d` | `lightgbm` | 0.664402 | 0.658993 | -0.005408 | yes |
| `smiles_bert_anova_8d` | `mlp` | 0.673821 | 0.670489 | -0.003333 | yes |
| `smiles_bert_pca_16d` | `logistic_regression` | 0.678948 | 0.678965 | +0.000016 | no |
| `smiles_bert_pca_16d` | `random_forest` | 0.705129 | 0.708464 | +0.003335 | no |
| `smiles_bert_pca_16d` | `lightgbm` | 0.690305 | 0.696527 | +0.006223 | no |
| `smiles_bert_pca_16d` | `mlp` | 0.687453 | 0.690673 | +0.003219 | no |

The `Matched endpoint` column marks the eight rows whose representation is fed
to the quantum circuit. Those are the rows where the corrected protocol matters,
because the quantum configuration was ranked on the recorded numbers. The
largest shift is -0.010900 (`anova_4d` random forest); the smallest is
+0.000016 (`pca_16d` logistic regression).

**The correction changed no selection on any of the five representations.**
See `03_FINAL_METHODOLOGY.md` §8 for the margins.

---

## 11. [KERNEL] Every feature map at C = 1.0

### I. [KERNEL] every feature map at C = 1.0, mean AUROC over 5 scaffold folds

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

**[KERNEL] is a separate protocol** at `sample_size = 512`, five scaffold folds
inside the frozen training partition. Its numbers are not comparable to any
[TEST] number and must never be placed beside one.

Read the table as three groups:

- **The eight summation maps** (`angle`, `hamming`, `zz`) sit at 0.4780-0.5200
  mean AUROC. That is chance. They are the defective encoding, documented in
  `02_FULL_TECHNICAL_RESEARCH_REPORT.md` §12.2.
- **The four projected maps** sit at 0.6876-0.7166, level with the two classical
  kernels (0.7143 and 0.7142).
- **The two classical kernels** sit at 0.7143 and 0.7142.

`projected_q10_r1_linear` and `projected_q10_r2_linear` are identical to six
decimal places in every column. That is not a copy error: for a projected
fidelity kernel with `reps = 2`, the extra layer is input-independent, and a
unitary applied to both states cancels in the inner product. The proof is in
`02_FULL_TECHNICAL_RESEARCH_REPORT.md` §12.3.

---

## 12. [KERNEL] Best quantum map against best classical kernel

### 12.1 At the matched C = 1.0

| Partition | Best quantum map | Quantum AUROC | Best classical kernel | Classical AUROC | Delta |
|---|---|---:|---|---:|---:|
| `scaffold_r0` | `projected_q12_r1_linear` | 0.729384 | `tanimoto` | 0.722560 | +0.006824 |
| `scaffold_r1` | `projected_q10_r1_linear` | 0.727212 | `tanimoto` | 0.722622 | +0.004590 |
| `scaffold_r2` | `projected_q12_r1_linear` | 0.710412 | `rbf` | 0.705576 | +0.004837 |
| `scaffold_r3` | `projected_q12_r1_linear` | 0.715439 | `rbf` | 0.706537 | +0.008902 |
| `scaffold_r4` | `projected_q10_r1_linear` | 0.729018 | `rbf` | 0.722227 | +0.006791 |
| **mean** | | | | | **+0.006389** |

### 12.2 Allowing each map its own best C

| Partition | Best quantum map | C | Quantum AUROC | Best classical kernel | Classical AUROC | Delta |
|---|---|---:|---:|---|---:|---:|
| `scaffold_r0` | `projected_q12_r1_linear` | 1 | 0.729384 | `tanimoto` | 0.722560 | +0.006824 |
| `scaffold_r1` | `projected_q10_r1_linear` | 1 | 0.727212 | `tanimoto` | 0.722622 | +0.004590 |
| `scaffold_r2` | `projected_q12_r1_linear` | 10 | 0.712712 | `rbf` | 0.705576 | +0.007137 |
| `scaffold_r3` | `projected_q12_r1_linear` | 1 | 0.715439 | `rbf` | 0.706537 | +0.008902 |
| `scaffold_r4` | `projected_q10_r1_linear` | 10 | 0.751181 | `rbf` | 0.722227 | +0.028953 |
| **mean** | | | | | | **+0.011281** |

**Read the second table with its asymmetry in view.** The quantum maps were
searched over C in {0.1, 1.0, 10.0, 100.0}; the classical kernels were
evaluated at C = 1.0 only. The +0.011281 mean in §12.2 is therefore an
upper bound produced by a wider search on one side, not a like-for-like
comparison. The like-for-like number is +0.006389 in §12.1, and that sits inside
the across-split spread of the same map (0.028). **Neither number is a quantum
advantage.**

---

## 13. [KERNEL] Cost

### 13.1 Kernel build seconds per fold, mean over the five partitions

| Feature map | Qubits | reps | Entanglement | Build seconds (mean of 5 partitions) |
|---|---:|---:|---|---:|
| `angle_q4_r1_linear` | 4 | 1 | `linear` | 70.21 |
| `angle_q4_r2_linear` | 4 | 2 | `linear` | 71.34 |
| `hamming_q4_r1_linear` | 4 | 1 | `linear` | 69.65 |
| `hamming_q4_r1_ring` | 4 | 1 | `ring` | 73.56 |
| `hamming_q4_r2_linear` | 4 | 2 | `linear` | 69.39 |
| `hamming_q6_r1_linear` | 6 | 1 | `linear` | 79.90 |
| `hamming_q8_r1_linear` | 8 | 1 | `linear` | 72.58 |
| `projected_q10_r1_linear` | 10 | 1 | `linear` | 7.77 |
| `projected_q10_r2_linear` | 10 | 2 | `linear` | 9.64 |
| `projected_q12_r1_linear` | 12 | 1 | `linear` | 9.79 |
| `projected_q8_r1_linear` | 8 | 1 | `linear` | 6.40 |
| `zz_q4_r1_linear` | 4 | 1 | `linear` | 5.46 |

### 13.2 Total build seconds per partition, all 12 maps

| Partition | Total build seconds across all 12 maps |
|---|---:|
| `scaffold_r0` | 469.17 |
| `scaffold_r1` | 498.17 |
| `scaffold_r2` | 720.88 |
| `scaffold_r3` | 627.35 |
| `scaffold_r4` | 412.93 |

### 13.3 SVM fit seconds summed over five folds at C = 1.0

| Feature map | Fit seconds summed over 5 folds at C = 1.0 |
|---|---:|
| `angle_q4_r1_linear` | 4.94 |
| `angle_q4_r2_linear` | 3.79 |
| `hamming_q4_r1_linear` | 4.78 |
| `hamming_q4_r1_ring` | 4.11 |
| `hamming_q4_r2_linear` | 4.25 |
| `hamming_q6_r1_linear` | 4.38 |
| `hamming_q8_r1_linear` | 4.15 |
| `projected_q10_r1_linear` | 4.13 |
| `projected_q10_r2_linear` | 4.15 |
| `projected_q12_r1_linear` | 3.95 |
| `projected_q8_r1_linear` | 3.94 |
| `rbf` | 23.83 |
| `tanimoto` | 5.60 |
| `zz_q4_r1_linear` | 4.34 |

The build column is where the quantum cost lives: 412.93-720.88 s per split to
construct twelve kernel matrices, against 3.94-23.83 s of SVM fitting. Most of
that build time is spent on the eight defective summation maps
(69.39-79.90 s each) rather than on the four projected maps that actually work
(6.40-9.79 s each).

---

## 14. [KERNEL] Positive semi-definiteness

| Feature map | Symmetry error | Diagonal mean | Off-diagonal mean | Min eigenvalue (centred) | PSD |
|---|---:|---:|---:|---:|---|
| `angle_q4_r1_linear` | 0.0e+00 | 1.000000000000 | 0.062344 | -2.52e-14 | yes |
| `angle_q4_r2_linear` | 0.0e+00 | 1.000000000000 | 0.062345 | -1.07e-14 | yes |
| `hamming_q4_r1_linear` | 0.0e+00 | 1.000000000000 | 0.062351 | -1.29e-14 | yes |
| `hamming_q4_r1_ring` | 0.0e+00 | 1.000000000000 | 0.062348 | -9.75e-15 | yes |
| `hamming_q4_r2_linear` | 0.0e+00 | 1.000000000000 | 0.062382 | -2.19e-14 | yes |
| `hamming_q6_r1_linear` | 0.0e+00 | 1.000000000000 | 0.015761 | -4.57e-15 | yes |
| `hamming_q8_r1_linear` | 0.0e+00 | 1.000000000000 | 0.004036 | -3.34e-15 | yes |
| `projected_q10_r1_linear` | 0.0e+00 | 1.000000000000 | 0.048562 | -1.78e-14 | yes |
| `projected_q10_r2_linear` | 0.0e+00 | 1.000000000000 | 0.048562 | -1.28e-14 | yes |
| `projected_q12_r1_linear` | 0.0e+00 | 1.000000000000 | 0.054190 | -1.76e-14 | yes |
| `projected_q8_r1_linear` | 0.0e+00 | 1.000000000000 | 0.052126 | -5.56e-15 | yes |
| `zz_q4_r1_linear` | 0.0e+00 | 1.000000000000 | 0.712031 | -9.64e-13 | yes |

Every map is symmetric (symmetry error exactly 0.0) and every centred matrix has
a minimum eigenvalue at the -1e-13 to -1e-15 level, which is floating-point
noise rather than a negative eigenvalue. The kernels are valid.

The `Off-diagonal mean` column is the more informative one. The `zz` map's
0.712031 means every pair of molecules looks 71% similar regardless of
structure; the `hamming_q8` map's 0.004036 means almost no pair does. Both are
degenerate, in opposite directions, and both score at chance. The projected
maps sit at 0.048562-0.054190, which is the range that carries information.

---

## 15. [KERNEL] The encoding diagnostic

### 15.1 Kernel-to-Tanimoto correlation and SVM AUROC on a diagnostic sample

| Partition | Map | Qubits | n | Pearson r vs Tanimoto | Spearman | SVM: quantum | SVM: Tanimoto | SVM: random control |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `scaffold_r0` | `hamming` | 8 | 256 | 0.0432 | -0.0124 | 0.4978 | 0.7456 | 0.5917 |
| `scaffold_r0` | `projected` | 10 | 256 | 0.9179 | 0.8843 | 0.7707 | 0.7456 | 0.5237 |
| `scaffold_r0` | `projected` | 12 | 256 | 0.1199 | 0.0936 | 0.3979 | 0.7456 | 0.3787 |
| `scaffold_r0` | `projected` | 16 | 256 | 0.0732 | 0.0264 | 0.6420 | 0.7456 | 0.6982 |
| `scaffold_r0` | `projected` | 8 | 256 | 0.7992 | 0.6902 | 0.7530 | 0.7456 | 0.5562 |
| `scaffold_r1` | `projected` | 10 | 384 | 0.9281 | 0.8923 | 0.7364 | 0.7344 | 0.5976 |

### 15.2 The same diagnostic, kernel-only AUROC

| Partition | Map | Kernel-only AUROC: quantum | Tanimoto | Random control |
|---|---|---:|---:|---:|
| `scaffold_r0` | `hamming` | 0.4837 | 0.7944 | 0.5799 |
| `scaffold_r0` | `projected` | 0.7885 | 0.7944 | 0.4763 |
| `scaffold_r0` | `projected` | 0.6568 | 0.7944 | 0.6228 |
| `scaffold_r0` | `projected` | 0.6331 | 0.7944 | 0.6982 |
| `scaffold_r0` | `projected` | 0.7766 | 0.7944 | 0.4438 |
| `scaffold_r1` | `projected` | 0.7283 | 0.7331 | 0.5976 |

The `Random control` column is a kernel built from a random projection of the
same shape. It is the control that makes the first table interpretable: a map
whose AUROC is close to its random control has learned nothing, and the
`projected` 12-qubit and 16-qubit rows are close to theirs.

---

## 16. What was not done

- No experiment was run. No model was trained. No configuration was changed.
- No branch was switched, merged, reset or pushed. No commit was made.
- No test label, test prediction or frozen artefact was touched.
- No number in this document was estimated or rounded by hand. Every cell was
  read from the frozen artefact named in the section that contains it.
- No two numbers from different protocols appear in the same table.
