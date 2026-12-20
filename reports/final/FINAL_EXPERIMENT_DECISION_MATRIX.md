# Final Experiment Decision Matrix

**Date:** 2026-12-17
**Branch:** `research/smiles-bert-hybrid-pipeline-2026-12-16` (no switch, no merge, no push)
**Scope:** Phase 3 of the master audit — decide, for ten named candidate
experiments, whether each one is required for a defensible answer to the
research question, and whether the existing evidence already answers it.

**The research question being defended.**

> Do quantum machine-learning approaches offer a meaningful predictive or
> generalisation benefit over classical machine-learning methods for hERG
> potassium-channel blocking prediction, especially on structurally unfamiliar
> molecules?

**Method.** Every number cited below was re-derived from stored artefacts in
this session. Where a candidate experiment was *already partly answered* by
stored data, that data was read and the answer is recorded here rather than
being left as "unknown". Nothing was written to disk outside this file, no
model was trained, no experiment was run, no configuration was changed.

---

## 0. The six criteria, applied identically to all ten candidates

| # | Criterion | The test applied |
|---|---|---|
| 1 | Does it answer the primary research question? | Would the result appear in the abstract or the conclusion? |
| 2 | Does it address a serious methodological weakness? | Would a reviewer who found the weakness reject the paper over it? |
| 3 | Is it necessary for a defensible conclusion? | If we skip it, is the stated conclusion still true and supported? |
| 4 | Can it change the final interpretation? | Could the outcome flip the direction or the strength of the claim? |
| 5 | How expensive is it? | Wall-clock and/or new training, measured from stored timings where available. |
| 6 | Is existing evidence sufficient? | Does stored data already answer it, in whole or in part? |

---

## 1. The decision table

| # | Candidate experiment | C1 answers Q? | C2 fixes weakness? | C3 necessary? | C4 can change interpretation? | C5 cost | C6 evidence sufficient? | **Verdict** |
|---|---|---|---|---|---|---|---|---|
| E1 | Additional quantum projection seeds | No | No | No | No | ~4 min | Partly (3 seeds exist, but the projection is fixed) | **Decline** |
| E2 | Quantum overlap calibration | No | Partly (threshold metrics only) | No | No | ~10 min | Yes, for AUROC | **Decline** |
| E3 | Alternative reference-state preparation | No | No | No | No | 1 extra training pass | Yes (unitary invariance proof) | **Decline** |
| E4 | Circuit-depth comparison | No | No | No | **No — mathematically impossible** | n/a | Yes (invariance is exact) | **Decline** |
| E5 | Qubit configurations | Partly | No | No | No | 4–8 h | Partly (8/10/12/16 already measured) | **Decline** |
| E6 | Corrected fold-specific model selection | No | No | No | No | — | **Yes — already done** | **Already complete** |
| E7 | Novelty-stratified confidence intervals | No | Partly | No | No | minutes | **Yes — already stored** | **Already complete** |
| E8 | Additional scaffold repeats | No | No | No | No | expensive | Yes (5 partitions; r0–r4 are not independent) | **Decline** |
| E9 | External validation with overlap-aware analysis | Partly | Partly | No | No | moderate | Partly (audit complete, scoring absent) | **Decline; report the audit** |
| E10 | Classical vs quantum runtime comparison | No | No | No | No | free | **Yes — already measured** | **Already complete** |

**Two of the ten are already complete. Eight are declined. Zero are recommended.**

The single experiment-like item that *is* recommended is not an experiment at
all: it is E7's cross-partition confirmation for the fingerprint arm, which is
a **recomputation over stored predictions** and is reclassified in §5 from
"optional experiment" to "free analysis".

---

## 2. The evidence that makes eight candidates unnecessary

### 2.1 E4 (circuit depth) is not expensive — it is **impossible**

The projected feature map applies, after amplitude encoding, a rotation layer
and a CNOT ladder whose angles are constants of the map and do not depend on
the input (`src/qktox/pennylane_kernel.py:229-233`). Every prepared state
therefore receives the *same* unitary `W`, and the fidelity kernel is

```
|<W psi(x) | W psi(x')>|^2 = |<psi(x) | psi(x')>|^2
```

exactly. `reps` cannot move the kernel matrix. This is not a hypothesis; it is
re-measured here from the stored benchmark:

```
projected_q10_r1_linear vs projected_q10_r2_linear, AUROC by split and C
scaffold_r0  C=0.1   0.713360 / 0.713360   delta 0.0
scaffold_r0  C=1.0   0.714510 / 0.714510   delta 0.0
scaffold_r1  C=1.0   0.727212 / 0.727212   delta 0.0
scaffold_r4  C=10.0  0.751181 / 0.751181   delta 0.0
```

Maximum absolute difference across all 20 split×C cells: **0.0**. A depth
comparison on this map would return the same number twice. The invariance is
asserted directly in `tests/test_pennylane_kernel_encoding_default.py`
(`test_reps_moves_the_projected_states_but_not_the_kernel`,
`test_the_projected_state_gram_matrix_is_reps_invariant`), and the contrast
that makes it a property rather than a broken parameter is asserted too
(`test_a_summation_map_reps_does_move_the_kernel`).

Depth is a live axis only on the summation maps — and those are the maps the
repository has already shown to be defective. So E4 cannot be run on the
corrected map and would only be meaningful on a map that should not be used.

### 2.2 E3 (reference-state preparation) is settled by the same invariance

The VQC overlap readout compares each molecule's state against 16 reference
states. With `reuploads=1`, the state is `W(theta) E(x) |0>`, so all pairwise
inner products between a molecule and any reference are independent of
`theta`. Selecting the reference states *after* training would therefore
return the identical feature vector. Re-selecting them requires
`reuploads > 1`, which is a different architecture and a different experiment.

The stored readout comparison already shows what the axis costs and buys:

```
readout_eval, scaffold_r0, 4 qubits, 2 layers, lr 0.1, p=4, n=256/128 per fold
overlap   AUROC 0.5827 +/- 0.0375
sigmoid   AUROC 0.5484 +/- 0.0403
```

The overlap readout wins by 0.034. That comparison is already recorded; a
trained-reference ablation would refine a number that is not part of the
primary conclusion.

### 2.3 E1 (projection seeds) is bounded by what the stored data already shows

`SMILES_BERT_QUANTUM_RESULTS_full_sigmoid.csv` carries three run seeds per
representation. Two facts are visible in it:

| Representation | Seed 20261201 | 20261202 | 20261203 | Spread |
|---|---:|---:|---:|---:|
| `smiles_bert_anova_4d` | 0.694872 | 0.702686 | 0.705224 | 0.0104 |
| `smiles_bert_anova_8d` | 0.684965 | 0.671217 | 0.676134 | 0.0137 |

But the `reduced_checksum` and `angle_checksum` columns are **identical across
all three seeds within a representation** (`7641f46b…` / `85bf14b8…` for
anova_4d; `b5c6607c…` / `ad1bb63d…` for anova_8d). The projection seed is not
wired to the run seed, so the three runs differ only in weight initialisation
and batch order. The recorded spread is a **lower bound** on the total
variability, which is exactly the point item B5 of the gap analysis makes.

A projection-seed sweep would convert that lower bound into a measurement. It
would not change the conclusion, because the spread would still be the spread
of a random feature map, and the quantum arm's position relative to the
classical arm is already settled by the stored test results with a margin far
larger than any plausible seed spread (fingerprint arm 0.8662 against the best
quantum 0.6888 on the frozen test set).

### 2.4 E5 (qubit configurations) is largely already measured

`QUANTUM_KERNEL_BENCHMARK.csv` already contains `projected_q8`, `projected_q10`
and `projected_q12` across five splits and four `C` values, and the diagnostics
directory adds `projected_q16`. What that data shows is a **non-monotone**
relationship that no further sweep would resolve at this sample size:

| Map | Kernel-vs-Tanimoto Pearson | SVM AUROC | Random-control AUROC |
|---|---:|---:|---:|
| `projected_q10` (r0) | 0.9179 | 0.7707 | 0.5237 |
| `projected_q8` (r0) | 0.7992 | 0.7530 | — |
| `projected_q12` (r0) | 0.1199 | 0.3979 | 0.3787 |
| `projected_q16` (r0) | 0.0732 | 0.6420 | 0.6982 |

`q12` and `q16` collapse below chance *and* below their own random control.
This is the amplitude-encoding resolution limit (2,048 bits into 2^q
amplitudes), and at `n_train = 204` it is not clear whether more qubits help
or hurt. Answering that properly requires a larger sample, not more qubit
values — which makes E5 an E8-class expense, not a cheap sweep.

### 2.5 E8 (additional scaffold repeats) cannot produce what it appears to offer

The repository already has five scaffold partitions, and
`split_pairwise_independence.csv` shows why they are not replicates:

```
test_set_jaccard   0.1023 - 0.1250   (402 - 481 shared test molecules)
train_set_jaccard  0.5533 - 0.5719   (5551 - 5669 shared train molecules)
```

The partitions share 55–57% of their training molecules. Adding a sixth or
seventh partition would move the pair to perhaps 0.60–0.65 overlap, not to
independence. Any spread computed across partitions is **partition stability**,
never a standard error over replicates, and the final report must say so.
E8 buys a slightly tighter stability range on a quantity that is already
reported as stability, at the cost of re-embedding four to six more cohorts.

### 2.6 E2 (overlap calibration) cannot move the primary metric

Calibration is a monotone transform. It cannot change AUROC, and AUROC is the
primary metric in every table the repository produces. It would change only
the threshold-dependent metrics (F1, MCC, balanced accuracy) on the overlap
arm — and those are **already flagged as non-comparable** because the overlap
readout collapses to a degenerate threshold. The stored evidence shows how
severe that is:

```
quantum|smiles_bert_anova_8d|overlap|s20261202   AUROC 0.587463
                                                  F1    0.084433
                                                  MCC   0.008264
```

An F1 of 0.084 against an AUROC of 0.587 is a threshold artefact, not a model
property. Calibrating it would repair a number that the final report already
declares non-comparable. That is cosmetic, not scientific.

### 2.7 E9 (external validation) is blocked by a fact, not by a cost

The external set is not an independent validation set. `EXTERNAL_OVERLAP_SUMMARY.json`:

```
external molecules                          553
exact InChIKey match to the benchmark       293  (52.98%)
exact or parent match                       413  (74.68%)
any-level identity overlap                       87.34%
label conflicts among 483 overlapping        82  (16.98%)
```

and `EXTERNAL_PARTITION_MEMBERSHIP.csv` shows 67–93 external molecules sitting
*inside each partition's frozen test set*. An unstratified external score would
largely re-score the test set. The stratified analysis is the only defensible
form and it is a moderate-cost experiment whose outcome cannot change the
primary conclusion, because the primary conclusion is already established on
2,165 frozen test molecules.

**The overlap audit is complete and must be reported.** Scoring is declined.

---

## 3. The two candidates that are already complete

### 3.1 E6 — Corrected fold-specific model selection: **done, and it changed nothing**

`results/smiles_bert_hybrid/fold_cv_independent_verification/FOLD_CV_INDEPENDENT_VERIFICATION.json`
records, for all five reduced representations:

```
max_fold_auroc_abs_delta         0.0
max_pooled_oof_auroc_abs_delta   0.0
reproduces_the_audit             true
```

and the `selection_effect` block records that **no selection changes on any of
the five representations**. The recorded-versus-corrected margins are:

| Representation | Recorded margin | Corrected margin |
|---|---:|---:|
| `anova_4d` | 0.00116 | 0.00028 |
| `anova_8d` | 0.00098 | 0.00523 |
| `pca_16d` | 0.01482 | 0.01194 |
| `pca_4d` | 0.00671 | 0.00629 |
| `pca_8d` | 0.00481 | 0.00191 |

The 15 leakage tests pass, the scaler/reducer parameters and training-row
predictions are unchanged to 0.0 on all 15 fold records, and the unreduced
768-d arm was never affected (recorded 0.7208041 vs recomputed 0.7208841,
delta 8.0e-05). E6 is not an experiment waiting to be run; it is a completed
audit whose result is "the leakage was real but did not move the selection".

### 3.2 E10 — Runtime comparison: **done, and the number is unambiguous**

Kernel track, at `sample_size = 512`, per split, re-derived from
`quantum_kernel_fold_metrics.csv`. Note that `kernel_build_seconds` is repeated
on every fold and `C` row, so the *true* build cost is one value per split per
map — reading the column naively overstates it by 20x:

| Kernel | Build (s/split) | Fit over 5 folds (s) |
|---|---:|---:|
| `projected_q8` | 3.88 – 7.94 | — |
| `projected_q10_r1` | 4.74 – 10.07 | 0.53 – 1.02 |
| `projected_q12_r1` | 6.44 – 11.45 | — |
| `zz_q4_r1` | 3.08 – 7.48 | — |
| summation maps (`hamming`, `angle`) | 45.0 – 116.6 | — |
| **classical `rbf`** | 0 (no build step) | **4.20 – 5.69** |
| **classical `tanimoto`** | 0 (no build step) | **0.96 – 1.59** |

Whole-split quantum totals across all 12 maps: 412.9 – 720.9 s. The classical
SVM fit is three orders of magnitude below the quantum build and the quantum
build is dominated by the summation maps that are already known to be
defective. Even the cheapest correct quantum map costs roughly 2–5x the
classical *fit* in wall-clock, before any of the quantum fit time.

SMILES-BERT track, at `n_train = 7,790`:

| Arm | Fit (s) | OOF wall (s) |
|---|---:|---:|
| VQC, sigmoid readout | 12.2 – 17.3 | 28.1 – 38.7 |
| VQC, overlap readout | 7.7 – 19.2 | 22.8 – 32.3 |
| classical `logistic_regression` (reduced) | 0.011 – 0.015 | — |
| classical `lightgbm` (reduced) | 0.21 – 0.76 | — |
| classical `mlp` (reduced) | 1.51 – 2.55 | — |
| classical `random_forest` (reduced) | 4.71 – 8.28 | — |
| classical `random_forest` (768-d) | 50.55 | — |

The VQC is 2–4x the cost of the reduced classical models that beat it. E10 has
all the data it needs.

---

## 4. What the existing evidence already establishes

This section exists because criteria C1, C3, C4 and C6 are answered by pointing
at stored results, not by running anything.

### 4.1 The primary answer is already measured, twice, on two different protocols

**Full-cohort frozen test set (n = 2,165, 36 runs).** `TEST_METRICS.csv`:

| Row | Test AUROC |
|---|---:|
| `fingerprint|random_forest_combined` (fixed threshold arm) | **0.866160** |
| `fingerprint|lightgbm_combined` | 0.853384 |
| `classical|smiles_bert_cls_768d|mlp` | 0.786378 |
| `classical|smiles_bert_cls_768d|lightgbm` | 0.778441 |
| `classical|smiles_bert_cls_768d|random_forest` | 0.776709 |
| `quantum|smiles_bert_anova_4d|sigmoid|s20261203` | **0.688789** |
| `quantum|smiles_bert_anova_8d|overlap|s20261202` | 0.587463 |

The fingerprint arm leads the best quantum row by **0.177**. The best SMILES-BERT
classical row leads the best quantum row by **0.098**.

**Kernel track (n = 512, five splits).** `QUANTUM_KERNEL_BENCHMARK.csv`, at
`C = 1.0`, best map per split against best classical kernel per split:

| Split | Best quantum | Best classical | Delta |
|---|---|---|---:|
| scaffold_r0 | `projected_q12_r1` 0.729384 | `tanimoto` 0.722560 | +0.006824 |
| scaffold_r1 | `projected_q10_r1` 0.727212 | `tanimoto` 0.722622 | +0.004590 |
| scaffold_r2 | `projected_q12_r1` 0.710412 | `rbf` 0.705576 | +0.004837 |
| scaffold_r3 | `projected_q12_r1` 0.715439 | `rbf` 0.706537 | +0.008902 |
| scaffold_r4 | `projected_q10_r1` 0.729018 | `rbf` 0.722227 | +0.006791 |
| **mean** | | | **+0.006389** |

This is the repository's strongest quantum result and it is currently
understated. It is **not** a quantum advantage claim, for three reasons that
must travel with it:

1. **Different protocol.** The kernel track is 512 molecules with 5-fold
   scaffold-grouped CV on a training subsample. The frozen-test table is 2,165
   molecules held out entirely. The two must never be placed in one table.
2. **Asymmetric regularisation search.** The quantum rows received four `C`
   values (0.1, 1.0, 10.0, 100.0 — 240 rows); the classical rows received one
   (`C = 1.0` — 10 rows). The comparison is paired on molecules but not on
   tuning effort.
3. **Below the noise floor of the measurement.** A +0.0064 difference on folds
   of 101–104 validation molecules is smaller than the across-split spread of
   the classical kernel itself. `projected_q10_r1` at `C = 1.0` moves from
   0.700817 (r2) to 0.729018 (r4) — a 0.028 range on the *same* map.

The correct statement is: **on a 512-molecule subsample, the corrected
projected fidelity kernel is competitive with the classical kernels and ahead
by 0.0064 on average; that margin is within the noise of the measurement and
is not a quantum advantage.**

### 4.2 The novelty degradation is real, large and already quantified — with an honest null

`NOVELTY_DEGRADATION_REPORT.json`: 43 models, 13 difference-in-differences
comparisons, **0 resolvable, 13 inconclusive**. The degradation by arm:

| Arm | min | median | max |
|---|---:|---:|---:|
| fingerprint | 0.0566 | 0.1182 | 0.1784 |
| smiles_bert classical | −0.0169 | 0.0441 | 0.0956 |
| smiles_bert quantum | 0.0013 | 0.0443 | 0.0729 |

Every arm degrades on unfamiliar molecules. The fingerprint arm degrades most.
The quantum arm degrades least in absolute terms — but that is because it
starts from a much lower base (0.689 against 0.866), **not** because it
generalises better to unfamiliar chemistry. This must be stated explicitly in
the final report; it is the single most misreadable number in the repository.

Uncertainty is wide and is already reported: novel-band CI widths run 0.1270 –
0.1745 across models, against 0.0466 – 0.0683 for the whole test set. The novel
band holds **291 molecules**, so it cannot resolve small differences. No
conclusion in the final report may rest on it.

### 4.3 The statistical evidence is weaker than the DeLong column suggests

`TEST_PAIRED_COMPARISONS_corrected.csv`, 31 comparisons, re-tabulated here:

| | Count |
|---|---:|
| DeLong significant after Holm | 16 of 31 |
| Group-aware Wilcoxon significant (unadjusted) | 5 |
| **Both agree** | **5** |
| DeLong-significant but group-aware null | 11 |

The five rows that survive both tests are exactly:

| Family | Comparison | Difference |
|---|---|---:|
| fingerprint_vs_smiles_bert | `lightgbm_combined` | −0.07494 |
| fingerprint_vs_smiles_bert | `random_forest_combined` | −0.08772 |
| fingerprint_vs_smiles_bert | `random_forest_fingerprints` | −0.06482 |
| fingerprint_vs_smiles_bert | `tanimoto_svm_fingerprints` | −0.06372 |
| unmatched_reference | `cls_768d lightgbm` vs `anova_8d sigmoid` | +0.10453 |

Every **quantum-vs-classical matched** comparison is DeLong-significant but
group-aware null. In other words: at the molecule level the differences are
detectable; at the scaffold-group level — the unit the benchmark's own
splitting strategy treats as independent — they are not. The defensible
statement is that the quantum arm is **not distinguishable from its matched
classical counterpart at the scaffold-group level**, and the final report must
lead with the group-aware column, not the DeLong column.

`group_aware_qualifying_groups = 98` on every row (the corrected value; the
uncorrected artefact reported 1182).

---

## 5. The one recommended action, and it is not an experiment

### E7 — Novelty-stratified confidence intervals: stored, and extendable for free

The per-band CIs the directive asks for **already exist**. `TEST_NOVELTY_STRATIFIED.csv`
carries 172 rows (43 models × 4 bands) with per-band AUROC, CI bounds, positive
F1, MCC and balanced accuracy. Nothing needs to be computed.

What is *not* stored is the cross-partition confirmation for the fingerprint
arm — and it requires no model, no embedding and no training, only a read of
`results/reports/herg_karim/advanced_analysis_inputs.csv` (76,958 rows:
7 models × 5 splits on `official_frozen_test`, molecule-level predictions with
novelty bands). **I computed its substance in this session:**

Degradation = familiar AUROC − novel AUROC, per model per partition:

| Model | r0 | r1 | r2 | r3 | r4 | mean | std | range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lightgbm_combined` | 0.1098 | 0.1815 | 0.0521 | 0.0758 | 0.1649 | 0.1168 | 0.0557 | 0.1294 |
| `lightgbm_descriptors` | 0.0566 | 0.1426 | 0.0486 | 0.0783 | 0.1491 | 0.0950 | 0.0477 | 0.1005 |
| `lightgbm_fingerprints` | 0.1182 | 0.1614 | 0.1079 | 0.0973 | 0.0941 | 0.1158 | 0.0272 | 0.0673 |
| `random_forest_combined` | 0.1307 | 0.1824 | 0.0645 | 0.0933 | 0.1361 | 0.1214 | 0.0449 | 0.1179 |
| `random_forest_descriptors` | 0.1079 | 0.1655 | 0.0623 | 0.0917 | 0.2142 | 0.1283 | 0.0610 | 0.1519 |
| `random_forest_fingerprints` | 0.1370 | 0.1637 | 0.1050 | 0.0845 | 0.0749 | 0.1130 | 0.0370 | 0.0888 |
| `tanimoto_svm_fingerprints` | 0.1784 | 0.1963 | 0.1124 | 0.0904 | 0.1103 | 0.1376 | 0.0467 | 0.1059 |

**All 35 of 35 model × partition cells show positive degradation.** The
smallest is 0.0486; the largest is 0.2142. This is the strongest form of the
novelty finding the repository can produce, and it costs a CSV read.

**Validation of the recomputation.** The r0 column was checked against the
stored `TEST_NOVELTY_BANDS_fingerprint_arm_fixed050.csv` (21 rows). All 21
band sizes match exactly and all 21 AUROCs match to a maximum absolute deviation
of **4.56e-07** (rounding in the stored file, not a method difference). The
recomputation is therefore the same measurement, extended to four more
partitions.

**The confound that must be reported with it.** The novel band's positive rate
is itself unstable across partitions:

| Partition | familiar n | familiar pos rate | novel n | novel pos rate |
|---|---:|---:|---:|---:|
| scaffold_r0 | 1416 | 0.5014 | 291 | 0.3265 |
| scaffold_r1 | 1416 | 0.5339 | 291 | 0.2955 |
| scaffold_r2 | 1386 | 0.5772 | 344 | 0.3459 |
| scaffold_r3 | 1411 | 0.4855 | 336 | 0.2976 |
| scaffold_r4 | 1409 | 0.5429 | 348 | 0.4799 |

The novel band is not merely smaller — it is differently balanced in every
partition, and r4's 0.4799 against r1's 0.2955 is a 0.184 swing in base rate.
AUROC is base-rate invariant, so this does not bias the AUROC itself, but it
does mean the *bands are not the same population* across partitions, and the
stability range above mixes a real stability signal with a composition effect.
The final report must state both.

**Recommendation:** add the cross-partition table to the novelty analysis
report as a computed-from-stored-data section. This is a documentation action,
not an experiment, and it needs no approval.

---

## 6. Artefacts that must never be cited as evidence

Found during this pass; each is a reporting hazard rather than a gap.

| Artefact | Why it must not be cited |
|---|---|
| `results/publication_benchmark_v1/quantum_vqc/QUANTUM_VQC_SUMMARY.csv` | One row: `status = not_available`, `reason = experiment not run`, dated 2026-12-13. A placeholder, not a result. No publication-benchmark VQC result exists. |
| `results/publication_benchmark_v1/ensembles/ensemble_summary.csv` | Degenerate. Single-member AUROCs are 0.229978 – 0.500000 on inner folds of 23–25 molecules. Not usable. |
| `results/qere_herg/f1_analysis/QERE_ALL_MODEL_F1_RESULTS.csv` | 128-molecule pilot, validation partition, `experiments/` source paths. Six of its ten scored models were skipped for duplicate molecule IDs. Historical pilot only. |
| `results/publication_benchmark_v1/quantum_vqc/encoding_comparison/` | 2 folds of n = 149–151. The projected-vs-angle contrast is real but the sample is far too small to quote as a measured effect. |
| `results/publication_benchmark_v1/quantum_vqc/screen/` and `readout_eval/` | 3 folds of n = 256/128. The 0.583 vs 0.548 readout contrast is a screening measurement, not a test result. |
| `QUANTUM_KERNEL_BENCHMARK.csv`, `projected_q10_r2_linear` rows | 20 rows identical to `r1` to 0.0 on every metric, because `reps` is invisible to a fidelity kernel (item A3). Report as one configuration, not two. |
| `results/publication_benchmark_v1/quantum_kernel/quantum_kernel_oof_predictions.csv` | Written by `scripts/31_benchmark_quantum_kernel.py` but **absent from disk**. Any claim requiring molecule-level kernel predictions cannot be checked. |
| `advanced_analysis_inputs.csv`, `pilot_scaffold_r0` rows | 896 rows on the `pilot_holdout_within_frozen_train` partition, not the official test set. Filter on `evaluation_partition == "official_frozen_test"` before any use. |

---

## 7. Approval requests

Per the directive, approval is requested **only** for expensive quantum
experiments, additional large-scale training, or changes requiring reopening
model selection.

**None are requested.** The recommendation is that the eight declined
candidates stay declined, and that the research proceeds to protocol freeze
and documentation. The two cheap candidates (E1 at ~4 min, E2 at ~10 min) are
declined on scientific grounds, not on cost — running them because they are
cheap would add two rows to a table without adding evidence.

For completeness, the two items that *would* require approval if the user
later wants them:

| Item | What it would need | Why it is not recommended now |
|---|---|---|
| E1 projection-seed sweep | ~4 min, one new script, a new results namespace | Converts a lower bound into a measurement; cannot move the conclusion. |
| E2 overlap calibration | ~10 min, a new `overlap_calibrated` configuration | Monotone; cannot move AUROC. Repairs metrics already declared non-comparable. |

---

## 8. The stopping point

The directive asks for a clear, defensible stopping point. Here it is.

**The research can be completed without running another experiment.**

Every claim the final report needs is already measured:

| Claim | Evidence | Status |
|---|---|---|
| Classical fingerprint models are strong on hERG | 0.866160 on the frozen test set, 36 runs, all reproduced | Measured |
| The corrected projected quantum kernel is competitive | +0.0064 mean over the classical kernels across five splits | Measured |
| That margin is not a quantum advantage | Within the across-split spread of the same map (0.028) | Measured |
| Quantum VQC does not reach the classical arm on SMILES-BERT features | 0.688789 vs 0.786378 best-to-best on the frozen test set | Measured |
| Every arm degrades on structurally unfamiliar molecules | 13 DiD comparisons, 0 resolvable, 13 inconclusive; 35/35 fingerprint cells positive | Measured |
| The quantum arm's lower degradation is a base effect, not robustness | Quantum base 0.689 vs fingerprint base 0.866 | Measured |
| The leakage was real but did not move selection | 15/15 tests pass; no selection changes on 5 of 5 representations | Measured |
| Quantum is more expensive | 412.9–720.9 s/split build vs 4.20–5.69 s classical fit | Measured |

**Eight of ten candidate experiments are declined. Two were already complete.
The research stops here, and the remaining work is: commit the untracked
results, write the corrected statistics into the versioned namespace, write the
documentation package, and freeze.**

---

## 9. What was not done

- No file was created, modified, overwritten or deleted outside this document.
- No experiment was run. No model was trained. No configuration was changed.
- No branch was switched, merged, reset or pushed. No commit was made.
- No approval was requested, because no approval-requiring action is
  recommended.
- The cross-partition novelty table in §5 was computed in memory and is
  recorded here; it has **not** been written to a results file.

---
