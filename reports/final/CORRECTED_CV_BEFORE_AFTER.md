# Corrected Fold-Specific Cross-Validation: Verification and Before/After

**Written by:** `scripts/smiles_bert/18_verify_test_results.py` inputs plus manual audit
**Date:** 2026-12-17
**Scope:** Phase 2 of the master audit — cross-validation preprocessing leakage
**Status:** Verified. The corrected pipeline passes every leakage test. The recorded
pipeline was optimistic on the two ANOVA representations.

---

## 1. The defect

`scripts/smiles_bert/04_analyze_embeddings.py` fitted the scaler and the PCA or ANOVA
selector **once**, on all 7,790 training rows, and only then ran scaffold-grouped
cross-validation on the already-reduced matrix. The classifier's own scaler *was*
refitted per fold, which is why the recorded number was optimistic rather than
meaningless.

Two distinct leaks follow from that ordering:

| Leak | Mechanism | Affects |
|---|---|---|
| Feature leak | The held-out rows contributed to the scaler mean and scale, and to the principal components. | PCA and ANOVA |
| Label leak | The held-out **labels** contributed to the ANOVA F-statistics that ranked the features. | ANOVA only |

The label leak is the more serious of the two. An ANOVA selector fitted on a fold
containing a held-out label encodes the answer even when the held-out features are
excluded, so a features-only check would miss it.

## 2. The correction

`src/qktox/smiles_bert/fold_cv.py` provides the missing path. For every fold it:

1. fits a fresh `TrainOnlyProjection` on that fold's **training rows only**, passing
   that fold's training labels to `fit_anova`;
2. applies that fold's projection to the fold's training rows and to its held-out rows;
3. fits the classifier on the fold's reduced training rows;
4. predicts on the fold's reduced held-out rows.

The classifier and its hyperparameters are identical to the ones the recorded protocol
used (`reference_estimator`: `StandardScaler` → `LogisticRegression(C=1.0,
class_weight="balanced", solver="lbfgs", max_iter=2000)`), so the before/after
comparison isolates the reduction refit and nothing else.

## 3. Verification

### 3.1 Automated tests — 15 passed, 0 failed

`tests/test_smiles_bert_fold_cv_leakage.py`, run with
`.venv/Scripts/python.exe -m pytest`:

| Check | Result |
|---|---|
| Held-out **row** cannot move its own fold's reduction (PCA and ANOVA) | pass |
| Held-out **label** cannot move its own fold's reduction (PCA and ANOVA) | pass |
| Held-out molecule cannot influence its own prediction (end-to-end, production function) | pass |
| Held-out feature cannot influence the other held-out molecules of its fold | pass |
| Every fold records its own `training_fold` tag | pass |
| Every molecule is scored exactly once | pass |
| A scaffold-leaking fold is refused | pass |
| Overlapping train/validation rows are refused | pass |
| The corrected protocol differs from the recorded protocol | pass |
| The recorded protocol is optimistic where selection carries signal | pass |
| `selection_stability` reports real movement (ANOVA) | pass |
| `selection_stability` declines to invent indices for PCA | pass |

The perturbation tests are the strong form. They change something the fold must be
blind to and require the fold's output for the rows it *is* allowed to see to be
bit-identical. A test that only asserted a flag would pass even if the fit had moved
back outside the fold.

### 3.2 Out-of-fold coverage — verified

From `REDUCTION_CV_LEAKAGE_AUDIT_full.json`, every representation:

| Representation | Fold 0 (train / held-out) | Fold 1 | Fold 2 | Held-out sum |
|---|---|---|---|---|
| pca_4d | 5,192 / 2,598 | 5,193 / 2,597 | 5,195 / 2,595 | **7,790** |
| pca_8d | 5,192 / 2,598 | 5,193 / 2,597 | 5,195 / 2,595 | **7,790** |
| anova_4d | 5,192 / 2,598 | 5,193 / 2,597 | 5,195 / 2,595 | **7,790** |
| anova_8d | 5,192 / 2,598 | 5,193 / 2,597 | 5,195 / 2,595 | **7,790** |
| pca_16d | 5,192 / 2,598 | 5,193 / 2,597 | 5,195 / 2,595 | **7,790** |

Every training molecule is scored exactly once, and the positive counts per fold
(1,288 + 1,287 + 1,286 = 3,861) sum to the training positive total.

### 3.3 Scaffold leakage — none

`groups_disjoint: true` on all 15 fold records, and `reduced_fold_cv` raises
`ValueError` rather than scoring a fold whose groups straddle the boundary.

### 3.4 Held-out rows excluded from fit — confirmed

`held_out_rows_excluded_from_fit: true` on all 15 fold records. This is a recorded
assertion backed by the perturbation tests above, not a self-report.

## 4. Before/after comparison

Mean-fold AUROC, logistic-regression reference classifier, 3 scaffold-grouped folds,
seed 20261216, n = 7,790 training rows:

| Representation | Recorded (committed) | Corrected | Shift | Pooled OOF recorded | Pooled OOF corrected | Pooled shift |
|---|---|---|---|---|---|---|
| pca_4d | 0.65734 | 0.65740 | **+0.00006** | 0.65679 | 0.65689 | +0.00010 |
| pca_8d | 0.67050 | 0.66876 | **−0.00173** | 0.66924 | 0.66844 | −0.00080 |
| anova_4d | 0.66275 | 0.65498 | **−0.00777** | 0.66225 | 0.65450 | −0.00775 |
| anova_8d | 0.66913 | 0.66383 | **−0.00530** | 0.66873 | 0.66350 | −0.00523 |
| pca_16d | 0.68091 | 0.68095 | **+0.00003** | 0.67895 | 0.67896 | +0.00002 |

Mean shift across the five: **−0.0029** mean-fold, **−0.0027** pooled OOF.
Worst case: **−0.0078** (anova_4d).

The PCA shifts are within rounding — PCA does not use labels, so its leak was only
through the scaler and the component directions, and with 5,192 training rows in each
fold the influence of 2,598 held-out rows on the covariance estimate is small. The
ANOVA shifts are larger and both negative, which is what a label leak predicts.

### 4.1 The recorded protocol reproduced the committed artefacts exactly

`reproduction_matches_committed: true` on all five rows, so the "before" column is
the committed number, not a re-derivation that might differ.

### 4.2 The ranking changed

| | Order by pooled OOF AUROC |
|---|---|
| Recorded | pca_16d, pca_8d, anova_8d, **anova_4d**, pca_4d |
| Corrected | pca_16d, pca_8d, anova_8d, **pca_4d**, anova_4d |

The best representation is unchanged (pca_16d). The bottom two swap: anova_4d was
recorded as better than pca_4d, and after the correction it is worse. This is a
ranking of the five *reduced representations* under the classical reference classifier,
not the quantum configuration ranking, but the quantum arm consumes the same reduced
matrices, so the change is a change in the input the circuit receives.

### 4.3 The ANOVA selection was never a fixed feature set

| Representation | Indices common to every fold | Distinct across folds | Pairwise Jaccard mean | Pairwise Jaccard min |
|---|---|---|---|---|
| anova_4d | **1** of 4 | 7 | 0.3587 | 0.1429 |
| anova_8d | **5** of 8 | 12 | 0.5515 | 0.4545 |

For anova_4d only one of the four selected features was selected in every fold. The
"selected feature set" was an artefact of the fold, not a property of the data.

## 5. Remaining methodological issues — documented, not hidden

1. **The committed full-training projections still exist and are still used.** They
   are `training_fold = "full_train"`, `n_train = 7,790` — fitted on training rows
   only, so they are *not* affected by the CV leak. The validation and test results
   that consume them are unaffected. This is stated in the frozen protocol under
   `inherited_defects.reduction_fitted_outside_folds.not_affected` and was
   re-verified here by reading all five projection JSONs and re-checking their
   checksums.

2. **The quantum configuration ranking was made on the recorded numbers.** The
   recorded pooled OOF AUROC for the quantum configurations is therefore optimistic by
   up to 0.0078 for anova_4d and 0.0052 for anova_8d. The frozen protocol records this
   and does not re-rank. Re-ranking on the corrected numbers would be a selection
   decision made after the protocol was frozen, so it was not done.

3. **Three folds is a small number.** Per-fold AUROC spread is wide — for anova_4d the
   three corrected fold AUROCs are 0.62525, 0.67756 and 0.66212, a range of 0.052.
   The mean-fold AUROC has a correspondingly wide uncertainty, which is why the
   pooled out-of-fold AUROC is reported alongside it and why the two are never
   compared with each other.

4. **Only the reduction leak was corrected here.** The classifier's own scaler was
   already refitted per fold in both protocols. No other preprocessing step is fitted
   outside the fold in this pipeline.

5. **Both protocols are training-side estimates.** Neither is a test result and
   neither may be described as one. The corrected number is the honest training-side
   estimate; the recorded number is what the committed artefact contains.

## 6. What was not done

- No committed artefact was replaced, overwritten or deleted.
- The full-training projections were not refitted.
- The quantum configurations were not re-ranked.
- No model was retrained.
