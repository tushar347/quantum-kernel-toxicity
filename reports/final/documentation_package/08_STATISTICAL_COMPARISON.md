# Statistical Comparison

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


This document covers the 31 paired comparisons on the frozen test set, the two
reporting defects that were found in the first version of that table, and the
independent re-verification of every p-value.

---

## 1. The plan, fixed before the test partition was opened

| Test | Specification |
|---|---|
| DeLong | Placement values, molecule-level paired predictions within one partition |
| Paired bootstrap | 2,000 replicates, seed 0, **scaffold groups** as units |
| Group-aware Wilcoxon | Signed-rank over per-scaffold-group differences; qualifying groups need >=2 members and both classes; minimum 5 groups; `zero_method="zsplit"` |
| Multiple testing | Holm-Bonferroni, **within family only** |
| Equivalence bound | \|d\| < 0.01 |
| Primary metric | AUROC |

The plan was written into `FROZEN_TEST_PROTOCOL.json` at
`2026-12-16T21:38:05.885459+00:00`, before the test partition was loaded. It
also records the bootstrap unit explicitly (`bootstrap_units: "scaffold
groups"`), which is the detail the first version of the table got wrong in a
different file (§8).

---

## 2. The two tests disagree, and that is the finding

The molecule-level DeLong test and the scaffold-group Wilcoxon test answer
different questions, and on this dataset they frequently disagree. Two examples
from the table in §3:

| Comparison | A-B | DeLong p (Holm) | Group p | Class |
|---|---:|---:|---:|---|
| `anova_4d LR` vs `anova_4d overlap s20261201` | +0.027979 | 2.627e-03 | 0.55999 | significant |
| `cls_768d lightgbm` vs `random_forest_combined` | -0.087719 | 1.309e-22 | 0.00023 | significant |

In the first row DeLong calls a 0.028 difference significant while the
group-aware test returns p = 0.56. The reason is structural: DeLong treats the
2,165 molecules as independent observations, while the Wilcoxon test resamples
the 1,182 scaffold groups and finds that only 98 of them carry enough
information to contribute a paired difference at all. When the effective number
of independent units is 98 rather than 2,165, a 0.028 difference is not
surprising.

**Both columns are reported, always, and neither is suppressed.** A reader who
wants the molecule-level answer reads the DeLong column; a reader who wants the
chemically honest answer reads the group-aware column. Where they disagree, the
package says so rather than picking the convenient one.

---

## 3. [TEST] All 31 paired comparisons

### H. All 31 paired comparisons

| Family | Matched | A | B | AUROC A | AUROC B | A-B | Boot. CI | DeLong p (Holm) | Group p | Holm sig. | Class |
|---|---|---|---|---:|---:|---:|---|---:|---:|---|---|
| `primary_matched` | yes | `classical|smiles_bert_anova_4d|logistic_regression` | `quantum|smiles_bert_anova_4d|sigmoid|20261203` | 0.685541 | 0.688789 | -0.003248 | [-0.0076, +0.0009] | 5.784e-02 | 0.92291 | no | practically_equivalent |
| `primary_matched` | yes | `classical|smiles_bert_anova_8d|mlp` | `quantum|smiles_bert_anova_8d|sigmoid|20261203` | 0.689045 | 0.673913 | +0.015132 | [-0.0028, +0.0338] | 5.784e-02 | 0.19252 | no | inconclusive |
| `secondary_matched` | yes | `classical|smiles_bert_anova_4d|logistic_regression` | `quantum|smiles_bert_anova_4d|overlap|20261201` | 0.685541 | 0.657562 | +0.027979 | [+0.0089, +0.0476] | 2.627e-03 | 0.55999 | yes | significant |
| `secondary_matched` | yes | `classical|smiles_bert_anova_4d|logistic_regression` | `quantum|smiles_bert_anova_4d|overlap|20261202` | 0.685541 | 0.668824 | +0.016718 | [+0.0035, +0.0305] | 3.664e-03 | 0.73945 | yes | significant |
| `secondary_matched` | yes | `classical|smiles_bert_anova_4d|logistic_regression` | `quantum|smiles_bert_anova_4d|overlap|20261203` | 0.685541 | 0.671370 | +0.014172 | [-0.0004, +0.0300] | 8.780e-02 | 0.40014 | no | inconclusive |
| `secondary_matched` | yes | `classical|smiles_bert_anova_4d|logistic_regression` | `quantum|smiles_bert_anova_4d|sigmoid|20261201` | 0.685541 | 0.676950 | +0.008592 | [+0.0022, +0.0154] | 1.170e-02 | 0.90175 | yes | significant |
| `secondary_matched` | yes | `classical|smiles_bert_anova_4d|logistic_regression` | `quantum|smiles_bert_anova_4d|sigmoid|20261202` | 0.685541 | 0.682479 | +0.003062 | [-0.0006, +0.0066] | 8.780e-02 | 0.65290 | no | practically_equivalent |
| `secondary_matched` | yes | `classical|smiles_bert_anova_4d|logistic_regression` | `quantum|smiles_bert_anova_4d|sigmoid|20261203` | 0.685541 | 0.688789 | -0.003248 | [-0.0076, +0.0009] | 8.780e-02 | 0.92291 | no | practically_equivalent |
| `secondary_matched` | yes | `classical|smiles_bert_anova_8d|mlp` | `quantum|smiles_bert_anova_8d|overlap|20261201` | 0.689045 | 0.608117 | +0.080928 | [+0.0542, +0.1108] | 5.772e-12 | 0.74380 | yes | significant |
| `secondary_matched` | yes | `classical|smiles_bert_anova_8d|mlp` | `quantum|smiles_bert_anova_8d|overlap|20261202` | 0.689045 | 0.587463 | +0.101582 | [+0.0710, +0.1328] | 5.843e-16 | 0.06130 | yes | significant |
| `secondary_matched` | yes | `classical|smiles_bert_anova_8d|mlp` | `quantum|smiles_bert_anova_8d|overlap|20261203` | 0.689045 | 0.626590 | +0.062455 | [+0.0388, +0.0902] | 1.087e-08 | 0.70213 | yes | significant |
| `secondary_matched` | yes | `classical|smiles_bert_anova_8d|mlp` | `quantum|smiles_bert_anova_8d|sigmoid|20261201` | 0.689045 | 0.671916 | +0.017130 | [-0.0001, +0.0352] | 6.060e-02 | 0.69268 | no | inconclusive |
| `secondary_matched` | yes | `classical|smiles_bert_anova_8d|mlp` | `quantum|smiles_bert_anova_8d|sigmoid|20261202` | 0.689045 | 0.665409 | +0.023636 | [+0.0053, +0.0424] | 6.348e-03 | 0.76711 | yes | significant |
| `secondary_matched` | yes | `classical|smiles_bert_anova_8d|mlp` | `quantum|smiles_bert_anova_8d|sigmoid|20261203` | 0.689045 | 0.673913 | +0.015132 | [-0.0028, +0.0338] | 8.780e-02 | 0.19252 | no | inconclusive |
| `all_classical_baselines` | yes | `classical|smiles_bert_anova_4d|lightgbm` | `quantum|smiles_bert_anova_4d|sigmoid|20261203` | 0.662908 | 0.688789 | -0.025881 | [-0.0414, -0.0103] | 3.196e-03 | 0.62575 | yes | significant |
| `all_classical_baselines` | yes | `classical|smiles_bert_anova_4d|logistic_regression` | `quantum|smiles_bert_anova_4d|sigmoid|20261203` | 0.685541 | 0.688789 | -0.003248 | [-0.0076, +0.0009] | 1.726e-01 | 0.92291 | no | practically_equivalent |
| `all_classical_baselines` | yes | `classical|smiles_bert_anova_4d|mlp` | `quantum|smiles_bert_anova_4d|sigmoid|20261203` | 0.686826 | 0.688789 | -0.001963 | [-0.0095, +0.0053] | 8.270e-01 | 0.17225 | no | practically_equivalent |
| `all_classical_baselines` | yes | `classical|smiles_bert_anova_4d|random_forest` | `quantum|smiles_bert_anova_4d|sigmoid|20261203` | 0.665990 | 0.688789 | -0.022799 | [-0.0415, -0.0039] | 7.414e-02 | 0.24705 | no | significant |
| `all_classical_baselines` | yes | `classical|smiles_bert_anova_8d|lightgbm` | `quantum|smiles_bert_anova_8d|sigmoid|20261203` | 0.681300 | 0.673913 | +0.007387 | [-0.0140, +0.0287] | 8.270e-01 | 0.10591 | no | inconclusive |
| `all_classical_baselines` | yes | `classical|smiles_bert_anova_8d|logistic_regression` | `quantum|smiles_bert_anova_8d|sigmoid|20261203` | 0.687128 | 0.673913 | +0.013214 | [-0.0014, +0.0274] | 1.154e-01 | 0.13452 | no | inconclusive |
| `all_classical_baselines` | yes | `classical|smiles_bert_anova_8d|mlp` | `quantum|smiles_bert_anova_8d|sigmoid|20261203` | 0.689045 | 0.673913 | +0.015132 | [-0.0028, +0.0338] | 1.157e-01 | 0.19252 | no | inconclusive |
| `all_classical_baselines` | yes | `classical|smiles_bert_anova_8d|random_forest` | `quantum|smiles_bert_anova_8d|sigmoid|20261203` | 0.695800 | 0.673913 | +0.021887 | [+0.0013, +0.0430] | 7.414e-02 | 0.14818 | no | significant |
| `unmatched_reference` | no | `classical|smiles_bert_cls_768d|lightgbm` | `quantum|smiles_bert_anova_4d|sigmoid|20261203` | 0.778441 | 0.688789 | +0.089652 | [+0.0646, +0.1144] | 5.317e-20 | 0.31163 | yes | significant |
| `unmatched_reference` | no | `classical|smiles_bert_cls_768d|lightgbm` | `quantum|smiles_bert_anova_8d|sigmoid|20261203` | 0.778441 | 0.673913 | +0.104528 | [+0.0795, +0.1319] | 3.170e-24 | 0.04831 | yes | significant |
| `fingerprint_vs_smiles_bert` | no | `classical|smiles_bert_cls_768d|lightgbm` | `fingerprint|lightgbm_combined` | 0.778441 | 0.853384 | -0.074943 | [-0.0953, -0.0550] | 6.440e-17 | 0.00239 | yes | significant |
| `fingerprint_vs_smiles_bert` | no | `classical|smiles_bert_cls_768d|lightgbm` | `fingerprint|lightgbm_descriptors` | 0.778441 | 0.769295 | +0.009145 | [-0.0166, +0.0328] | 3.349e-01 | 0.88219 | no | inconclusive |
| `fingerprint_vs_smiles_bert` | no | `classical|smiles_bert_cls_768d|lightgbm` | `fingerprint|lightgbm_fingerprints` | 0.778441 | 0.830324 | -0.051883 | [-0.0755, -0.0296] | 6.226e-07 | 0.17622 | yes | significant |
| `fingerprint_vs_smiles_bert` | no | `classical|smiles_bert_cls_768d|lightgbm` | `fingerprint|random_forest_combined` | 0.778441 | 0.866160 | -0.087719 | [-0.1073, -0.0688] | 1.309e-22 | 0.00023 | yes | significant |
| `fingerprint_vs_smiles_bert` | no | `classical|smiles_bert_cls_768d|lightgbm` | `fingerprint|random_forest_descriptors` | 0.778441 | 0.799723 | -0.021283 | [-0.0434, -0.0005] | 3.472e-02 | 0.37966 | yes | significant |
| `fingerprint_vs_smiles_bert` | no | `classical|smiles_bert_cls_768d|lightgbm` | `fingerprint|random_forest_fingerprints` | 0.778441 | 0.843264 | -0.064823 | [-0.0878, -0.0425] | 6.869e-10 | 0.01957 | yes | significant |
| `fingerprint_vs_smiles_bert` | no | `classical|smiles_bert_cls_768d|lightgbm` | `fingerprint|tanimoto_svm_fingerprints` | 0.778441 | 0.842158 | -0.063718 | [-0.0872, -0.0416] | 1.792e-09 | 0.00301 | yes | significant |

`A-B` is positive when model A is better. `Boot. CI` is the scaffold-grouped
paired bootstrap interval, so it respects the scaffold dependence structure.
`Group p` is the group-aware Wilcoxon p-value. `Holm sig.` is whether the DeLong
p-value survives Holm correction within its family.

---

## 4. [TEST] The family summary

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

Read the families separately; Holm correction is applied **within family only**
and never across families.

- **`primary_matched`** (2 rows) is the pre-registered comparison. One
  practically equivalent, one inconclusive. Nothing significant.
- **`secondary_matched`** (12 rows) is the full matched grid. 7 significant, all
  in the classical model's favour; 2 practically equivalent; 3 inconclusive.
- **`all_classical_baselines`** (8 rows) compares every classical estimator on
  the matched representation against the same quantum run. 3 significant, 2
  practically equivalent, 3 inconclusive. Only 1 survives Holm.
- **`unmatched_reference`** (2 rows) compares the unreduced 768-dimensional
  classical model against the quantum arm. Both significant, mean difference
  0.097090. **This is not a fair comparison** and is labelled `matched: no`
  because the two arms consume different representations.
- **`fingerprint_vs_smiles_bert`** (7 rows) compares the fingerprint arm against
  the best SMILES-BERT classical model. 6 of 7 significant, mean absolute
  difference 0.060728, all in the fingerprint arm's favour.

---

## 5. The primary pre-registered comparison

| | |
|---|---|
| Model A | `classical\|smiles_bert_anova_4d\|logistic_regression` |
| Model B | `quantum\|smiles_bert_anova_4d\|sigmoid\|20261203` |
| Matched | yes — both consume the identical `smiles_bert_anova_4d` matrix and the identical training-fitted projection |
| AUROC A | 0.685541 |
| AUROC B | 0.688789 |
| A - B | **-0.003248** |
| Bootstrap 95% CI | [-0.0076, +0.0009] |
| DeLong p | 0.057528 (Holm 0.057838) |
| Bootstrap p | 0.125 (Holm 0.214) |
| Group-aware p | 0.922906 |
| Qualifying groups | 98 |
| Significant after Holm | **no** |
| Classification | **practically_equivalent** |

Both endpoints were chosen on training-side out-of-fold AUROC before the test
partition was opened; no test number participated. The difference is inside the
pre-registered \|d\| < 0.01 equivalence bound.

**This is the headline statistical result of the project, and it is a null.**
On matched features, the quantum circuit and the classical model are not
distinguishable.

---

## 6. The two reporting defects, and how they were corrected

The first version of the paired-comparison table had two labelling defects.
Neither affected a p-value, an interval or a classification. Both were corrected
into a **new versioned namespace** (`statistics_corrected_v2/`), and the
original file is preserved untouched.

### 6.1 Defect one: `group_aware_qualifying_groups`

| | |
|---|---|
| Stored value | 1182 |
| Corrected value | **98** |
| Cause | The column was filled from `PairedComparison.group_count`, which `paired_bootstrap` sets to `len(group_list)` — the number of bootstrap resampling units — rather than the number of groups passing the "two members and both classes" filter. |
| Consequence | `group_aware_reported` was gated on `1182 >= 5`, so the "5 qualifying groups" rule was never actually tested. After correction the gate is `98 >= 5` and still passes, so the reported flag is unchanged. |
| Affects p-values | **no** |
| Affects intervals | **no** |
| Affects classification | **no** |

### 6.2 Defect two: `n_scaffold_groups`

| | |
|---|---|
| Stored value | 1182 |
| `TEST_MANIFEST.json` value | 1186 |
| Corrected value | **1186** (reporting convention) |
| Bootstrap value | **1182** (bootstrap convention, preserved as `n_bootstrap_groups`) |
| Cause | Two conventions for the five acyclic molecules, whose Bemis-Murcko scaffold is empty. `scripts/smiles_bert/19_paired_statistics.py` folds them into one `__acyclic__` sentinel group; `qktox.classical_cv.scaffold_group_ids` gives each its own group. |
| Resolution | The reporting convention is the per-molecule one, because it is what `TEST_MANIFEST.json` and the fold-CV code already use, and because an acyclic molecule genuinely shares no scaffold with another. The bootstrap's own unit count is preserved so the interval is still describable. |
| Affects p-values | **no** |
| Affects intervals | **no** |
| Affects classification | **no** |

### 6.3 The group composition under both conventions

| Convention | n groups | n qualifying | n singleton | n one-class multi-member |
|---|---:|---:|---:|---:|
| `sentinel_group_per_acyclic_molecule` | 1182 | 98 | 856 | 228 |
| `own_group_per_acyclic_molecule` | 1186 | 98 | 861 | 227 |

| | |
|---|---|
| Acyclic molecules | 5 |
| Acyclic labels | all 0 |
| Qualifying group sets identical | **yes** |
| Qualifying group order identical | **yes** |
| Maximum p-value difference between conventions | **0.0** |

The reason the two conventions give an identical result is simple and worth
stating: **every acyclic molecule is label 0**, so under either convention the
acyclic groups fail the "both classes present" filter and are excluded. The 98
qualifying groups are the same set, with the same members, in the same sorted
order.

---

## 7. Independent re-verification of every p-value

`TEST_PAIRED_STATISTICS_MANIFEST_corrected.json` records that AUROC, the DeLong
p-value and the group-aware Wilcoxon p-value were recomputed from the stored
test predictions, with the group test recomputed **directly from per-group AUROC
differences** rather than through `paired_bootstrap`, under both grouping
conventions.

| Check | Result |
|---|---:|
| Maximum absolute AUROC delta | 2.220446e-16 |
| Maximum absolute DeLong p delta | **9.909608e-17** |
| Maximum absolute group-aware p delta | 1.110223e-16 |
| Maximum p delta between the two conventions | **0.0** |
| Classifications unchanged | yes |
| Family summary identical | yes |

Comparing the original and corrected tables directly: **3 of 31 rows differ at
all**, all three being the `anova_8d` MLP against overlap comparisons, with a
maximum difference of 2.07e-25 — floating-point noise. Every classification is
identical, every bootstrap interval is identical to 0.0 and every group-aware
p-value is identical to 0.0.

**The bootstrap intervals were not recomputed**, and the manifest says why: the
defect is in two label columns, the resampling unit is explicitly recorded, and
re-running 2,000 replicates for 31 comparisons would change nothing that is
reported. That decision is recorded rather than silent.

---

## 8. The stale artefact that was not reused

`results/publication_benchmark_v1/statistics/PAIRED_COMPARISONS.csv` is
**preserved untouched and not reused**. All 15 of its rows record
`group_count == n_pairs` and a null `group_aware_p_value`, which means its
bootstrap resampled **molecules** rather than scaffold groups, contrary to its
own manifest. It predates the committed statistics module.

The corrected statistics were regenerated into `statistics_corrected_v2/`. No
existing file was overwritten.

---

## 9. What the statistics establish

1. **On matched features, quantum and classical are practically equivalent.**
   The pre-registered primary comparison gives -0.003248 with a bootstrap
   interval of [-0.0076, +0.0009], inside the \|d\| < 0.01 bound.
2. **The fingerprint arm beats the SMILES-BERT arm**, in 6 of 7 comparisons,
   surviving Holm correction, with a mean absolute difference of 0.060728.
3. **The quantum arm loses on unmatched features**, by a mean of 0.097090, and
   that comparison is labelled as unmatched because the representations differ.
4. **The two tests disagree often**, and the disagreement is informative rather
   than a defect: the scaffold-group test reflects the 98 qualifying groups, not
   2,165 independent molecules.
5. **The two reporting defects were labelling errors**, verified to affect no
   p-value, no interval and no classification.

---

## 10. What the statistics do not establish

1. **That the quantum and classical models are equal.** The primary comparison
   is *practically equivalent within a 0.01 bound*, which is a statement about
   the resolution of the measurement, not about the underlying models.
2. **That the fingerprint arm would beat the SMILES-BERT arm on a different
   dataset.** This is one benchmark, one scaffold split, one test partition.
3. **Any quantum advantage on any protocol.** Exactly one of the 31 rows favours
   the quantum arm and survives Holm correction: `all_classical_baselines`,
   `anova_4d` lightgbm against `anova_4d` sigmoid s20261203, difference
   -0.025881. One further row is classified `significant` but does not survive
   Holm: `anova_4d` random forest, -0.022799. Both of those classical models
   are the *weakest* estimators on that representation (0.662908 and 0.665990).
   Against the *best* classical models on the same features — logistic
   regression at 0.685541 and MLP at 0.686826 — the quantum arm's advantage is
   -0.003248 and -0.001963, both classified `practically_equivalent` and both
   non-significant. **The quantum arm never beats the best classical model on
   matched features.**

---

## 11. What was not done

- No experiment was run. No model was trained. No configuration was changed.
- No branch was switched, merged, reset or pushed. No commit was made.
- No test label, test prediction or frozen artefact was touched.
- No existing statistics file was overwritten or deleted. The corrected table
  is a new namespace and the original is preserved.
- No p-value was recomputed by hand. Every recomputation was performed by the
  verification script from the stored predictions.
