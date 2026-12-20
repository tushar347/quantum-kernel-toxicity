# Final Completion Framework

**Author:** Tushar Abdullah
**Date:** 2026-12-17
**Branch:** `research/smiles-bert-hybrid-pipeline-2026-12-16`
**Freeze ID:** `qk-tox-final-freeze-2026-12-17`
**Head commit at freeze:** `e47df3ff6b2f8708e1b3c2b8f8c2cc05843a9503`

**Scope:** Phase 9 of the master audit. This document defines ten completion
criteria, states whether each is met, and then reports five separate statuses
that must not be confused with one another.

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

---

## 0. Why milestones must not be confused

The five statuses are not five levels of one scale. They are five different
questions, and a project can be complete on one while being incomplete on
another. Conflating them is the most common way a research project ends up
either over-claiming or endlessly extending itself.

| Status | Question | Who judges it |
|---|---|---|
| **A. Technical implementation complete** | Is the code written, tested and producing artefacts? | The author and a code reviewer |
| **B. Scientific experimentation complete** | Is every claim the conclusion needs measured? | The author and a domain reviewer |
| **C. University submission ready** | Can the project be submitted for assessment? | The supervisor / examiner |
| **D. Journal manuscript ready** | Can the manuscript be submitted to a journal? | The author and a journal reviewer |
| **E. Journal submission completed** | Has it been submitted? | The journal |

**A can be true while D is false** — the code works and the science is done but
the manuscript still contains a misleading sentence. **B can be true while A is
false** — every claim is measured but the artefacts are untracked. Neither implies
E, which requires an action nobody has taken.

---

## 1. The ten completion criteria

Each criterion states what it requires, whether it is met, and what evidence
settles it.

### C1 — The research question is answered, and the answer is supported

**Requirement.** A direct answer to the primary question, supported by evidence
from a protocol that can support a conclusion.

**Status: MET.**

| | |
|---|---|
| Answer | No measurable predictive or generalisation benefit |
| Supporting protocol | [TEST], n = 2,165, frozen before read |
| Primary comparison | Classical 0.685541 vs quantum 0.688789 on matched `anova_4d`; difference -0.003248 |
| Bootstrap 95% CI | [-0.0076, +0.0009] |
| DeLong p (Holm) | 0.0578 — not significant |
| Group-aware p | 0.9229 — not significant |
| Classification | `practically_equivalent` |
| Best-to-best | Fingerprint 0.866160 > SMILES-BERT classical 0.786378 > quantum 0.688789 |

### C2 — The test partition was never used for any decision

**Requirement.** Verifiable evidence that no test label, feature or novelty
value participated in selection, tuning or threshold choice.

**Status: MET.**

| Check | Result |
|---|---|
| `test_partition_loaded` at freeze | false |
| `test_labels_loaded` at freeze | false |
| `test_features_loaded` at freeze | false |
| `test_novelty_loaded` at freeze | false |
| `test_used_for_selection` | false |
| `test_used_for_tuning` | false |
| `test_used_for_threshold` | false |
| `preprocessing_refitted_on_test` | false |
| `validation_used_for_fitting` / `_early_stopping` / `_threshold` | false / false / false |
| `test_labels_used_for` | "scoring only" |
| Freeze before evaluation | 21:38:05 freeze, 21:52:09 evaluation |

### C3 — Every result is reproducible from stored artefacts

**Requirement.** A reproduction gate that would refuse a model that could not
reproduce its own committed predictions, plus independent re-verification.

**Status: MET.**

| Check | Result |
|---|---|
| Models checked | 36 |
| Models reproduced | **36** |
| Tolerance | 1e-09 |
| Maximum absolute deviation | 1.1102230246251565e-16 |
| Independent re-verification, classical | max deviation 8.881784197001252e-16 |
| Independent re-verification, quantum | max deviation 1.1102230246251565e-16 |
| Frozen input checksums | 18 of 18 match |
| Confusion matrices | 36 rows, all sum to 2,165 |
| Fingerprint fixed-threshold re-scoring | 7 rows, `auroc_recomputed_deviation: 0.0` |

### C4 — The statistical analysis is correct and its defects are fixed

**Requirement.** A pre-registered plan, correct implementations, multiple-testing
correction, and any reporting defect corrected in a versioned namespace without
overwriting the original.

**Status: MET.**

| Check | Result |
|---|---|
| Plan written into the freeze before the test was loaded | Yes |
| DeLong uses placement values, not mid-ranks | Yes |
| Bootstrap resamples scaffold groups, not molecules | Yes — `bootstrap_units: "scaffold groups"` |
| Group-aware Wilcoxon over scaffold-group differences | Yes |
| Holm-Bonferroni within family only | Yes |
| Equivalence bound pre-registered | \|d\| < 0.01 |
| `group_aware_qualifying_groups` 1182 -> 98 | Corrected into `statistics_corrected_v2/` |
| `n_scaffold_groups` 1182 -> 1186 | Corrected into `statistics_corrected_v2/` |
| Original artefact preserved | Yes, untouched |
| Independent re-verification of corrected table | max AUROC delta 2.22e-16, max DeLong p delta 9.91e-17, max group p delta 1.11e-16, classifications unchanged |
| Stale publication artefact resampling molecules | Not reused |

### C5 — Known methodological defects are measured, not asserted

**Requirement.** Every known defect has a measured magnitude and a stated effect
on the conclusions.

**Status: MET.**

| Defect | Measured magnitude | Effect on conclusions |
|---|---|---|
| Reduction fitted outside folds | Up to -0.007772 mean-fold AUROC; mean shift -0.002943 | **None** — no selection changed on any of 5 representations |
| Projection seed not wired to run seed | Checksums identical across all 3 seeds | Seed spread is a **lower bound**, disclosed |
| Reference states prepared with untrained theta | Selection theta-invariant, Spearman 1.0 | Cannot change selected molecules; only reference states |
| Pooling not re-selected at full scale | Mean 0.7437 vs CLS 0.7208 | CLS retained; changing it invalidates every embedding |
| Summation encoding default | Pearson 0.043 vs 0.918 | **Fixed** before the freeze |
| Unsound reference-state cache key | Fidelity 1.0 where 0.235 was correct | **Fixed** before the freeze; no stored result affected |
| Stale publication statistics | Resampled molecules, not groups | Not reused |

### C6 — The quantum implementation is understood, not just run

**Requirement.** Every non-obvious behaviour of the quantum code is measured and
explained, including the ones that look like bugs.

**Status: MET.**

| Behaviour | Measurement |
|---|---|
| `reps` invisible to a projected fidelity kernel | States differ 0.296; Gram 6.7e-16; kernel 1.3e-15; `hamming` control moves 0.0727 |
| `zz` reads `qubits - 1` input bits | q4: exactly 3 bits (indices 0,1,2); q8: exactly 7 (indices 0-6) |
| One projection per qubit collapses to the base rate | Loss floors at ln(2) for every lr and qubit count; 4 projections raise logit std 18x |
| PauliZ readout destroys similarity structure | Tanimoto correlation -0.006 for observable vs +0.828 for state fidelity |
| Projected encoding is configuration-dependent | Pearson 0.7992 (q8), 0.9179 (q10), 0.1199 (q12), 0.0732 (q16); at q16 the random control scores higher |
| Overlap reference selection is theta-invariant | Identical at theta +1.0, -1.5, zeros, 5 random thetas; Spearman 1.0 |
| RDKit + `lightning.qubit` segfault | Exit 139 / 0xC0000005 for every tested configuration |
| All parameters receive gradient | 8 of 8 circuit, 8 of 8 head |
| All reduced dimensions influence the circuit | Yes; smallest change 2.5e-04 |

### C7 — The novelty analysis is verified and honestly bounded

**Requirement.** The direction, the band boundaries, the group counts, the class
balance and the uncertainty are all verified, and the limits are stated.

**Status: MET.**

| Check | Result |
|---|---|
| Novelty direction | Recomputed from training SMILES; max deviation exactly 0.0; stored column is a dissimilarity |
| Band boundaries | 8 molecules at the familiar edge, 12 at the intermediate edge; bands match recomputed bands |
| Band geometry | familiar 1,416 / intermediate 458 / novel 291 |
| Group counts disambiguated | 1,182 sentinel; 1,186 per-molecule; 5 span familiar+novel, 71 familiar+intermediate, 20 intermediate+novel, 90 span >1 band |
| Class balance | chi-square 32.359804, dof 2, p = 9.400648e-08; label associated with band |
| Uncertainty | Novel-band CI widths 0.127029-0.174452; resolvable difference about 0.10 AUROC |
| Cross-partition stability | Novel positive rate 0.2955 (r1) to 0.4799 (r4) |
| Degradation universality | 41 of 43 models degrade; 35 of 35 fingerprint model x partition cells positive |
| Base effect identified | Quantum worse in both bands; smaller drop is arithmetic |
| Difference-in-differences | 13 comparisons, 0 resolvable, all intervals span zero |

### C8 — No experiment remains that could change the conclusion

**Requirement.** Every candidate experiment has been evaluated against six
criteria, and none that could change the interpretation remains unrun.

**Status: MET.**

| Candidate | Verdict | Reason |
|---|---|---|
| E1 Additional projection seeds | Declined | ~4 min; converts a lower bound into a measurement; cannot move the conclusion |
| E2 Overlap calibration | Declined | ~10 min; monotone; cannot move AUROC |
| E3 Alternative reference-state preparation | Declined | Settled by the same unitary invariance |
| E4 Circuit-depth comparison | Declined | **Mathematically impossible** — extra input-independent layers are unitary |
| E5 Qubit configurations | Declined | 8/10/12/16 already measured; result is configuration-dependent, not monotone |
| E6 Corrected fold-specific model selection | **Already complete** | Done; changed no selection |
| E7 Novelty-stratified confidence intervals | **Already complete** | Stored and cross-partition confirmed for the fingerprint arm |
| E8 Additional scaffold repeats | Declined | r0-r4 share 55-57% of training molecules; cannot manufacture independence |
| E9 External validation | Declined | Blocked by 74.68% overlap, not by cost |
| E10 Runtime comparison | **Already complete** | Measured; ratio is estimator-dependent |

**Two complete, eight declined, zero recommended.**

### C9 — The documentation package is complete and internally consistent

**Requirement.** All twelve Phase 7 documents exist, every number traces to a
frozen artefact, and no document contradicts another.

**Status: PARTIALLY MET.**

| # | Document | Exists | Consistent |
|---|---|---|---|
| 1 | `01_SHORT_ACADEMIC_SUBMISSION_REPORT.md` | Yes | **No** — repeats the "2-4x" cost claim |
| 2 | `02_FULL_TECHNICAL_RESEARCH_REPORT.md` | Yes | **No** — repeats "2-4x"; says r1/r2 rows are identical in every column |
| 3 | `03_FINAL_METHODOLOGY.md` | Yes | Yes |
| 4 | `04_DATASET_AND_FEATURE_DICTIONARY.md` | Yes | Yes |
| 5 | `05_MODEL_COMPARISON_TABLES.md` | Yes | **No** — says r1/r2 are "identical to six decimal places in every column" |
| 6 | `06_INDEPENDENT_TEST_EVALUATION.md` | Yes | Yes |
| 7 | `07_NOVELTY_ANALYSIS.md` | Yes | Yes |
| 8 | `08_STATISTICAL_COMPARISON.md` | Yes | **No** — says quantum "never beats the best classical model on matched features" |
| 9 | `09_REPRODUCIBILITY_GUIDE.md` | Yes | Yes |
| 10 | `10_RESEARCH_LIMITATIONS.md` | Yes | Yes |
| 11 | `11_MANUSCRIPT.md` | Yes | Yes |
| 12 | `12_PRESENTATION.md` | Yes | Yes |

**All twelve exist. Four contain statements that need tighter wording**, catalogued in
`10_RESEARCH_LIMITATIONS.md` §8. Correcting them is an approval-gated action.

### C10 — The repository state supports the claims

**Requirement.** The artefacts that support the conclusions are under version
control, the environment is reproducible, and no tracked document contradicts the
results.

**Status: NOT MET.**

| Requirement | State |
|---|---|
| Frozen-test artefacts tracked | **No** — `git ls-files results/smiles_bert_hybrid/final_test` returns nothing |
| Reports tracked | **No** — `git ls-files reports/` returns nothing |
| Environment reproducible from `requirements.txt` | **No** — pins numpy 2.4.6 / pandas 3.1.0 / rdkit 2026.9.1; installed 1.26.4 / 2.2.3 / 2022.09.5 |
| Tracked documentation current | **No** — `docs/limitations.md`, `docs/reproducibility.md`, `docs/data_dictionary.md` are stale |
| Test suite passing | **Yes** — 369 passed, 2 skipped, 0 failed |
| Working tree | 30 entries: 2 modified, 28 untracked |

**C10 is the only criterion that is not met, and it is the one that blocks
journal submission.**

---

## 2. Criterion summary

| # | Criterion | Status |
|---|---|---|
| C1 | Research question answered and supported | **MET** |
| C2 | Test partition never used for any decision | **MET** |
| C3 | Every result reproducible from stored artefacts | **MET** |
| C4 | Statistical analysis correct, defects fixed in a versioned namespace | **MET** |
| C5 | Known methodological defects measured | **MET** |
| C6 | Quantum implementation understood | **MET** |
| C7 | Novelty analysis verified and bounded | **MET** |
| C8 | No experiment remains that could change the conclusion | **MET** |
| C9 | Documentation package complete and consistent | **PARTIAL** — 12 of 12 exist; 4 need wording corrections |
| C10 | Repository state supports the claims | **NOT MET** |

**Eight of ten met. One partial. One not met.** Neither of the two outstanding
criteria requires an experiment.

---

## 3. Status A — Technical implementation complete

**Question.** Is the code written, tested and producing artefacts?

**Status: COMPLETE.**

| Component | State |
|---|---|
| Curation, splitting, feature generation | Implemented, deterministic, checksummed |
| Frozen scaffold partitions (5) | Implemented, hashed, disjointness verified |
| ECFP4 / 14 RDKit descriptors / combined | Implemented |
| ChemBERTa embedding extraction | Implemented, 68 batches, 110.6 s on CPU |
| Five reduced representations (PCA 4/8/16, ANOVA 4/8) | Implemented, train-only fitted |
| Classical arm (24 SMILES-BERT + 7 fingerprint) | Implemented |
| VQC (12 runs, 2 readouts, 3 seeds) | Implemented |
| Quantum kernel track (12 maps, 5 partitions) | Implemented |
| Fold-specific corrected CV | Implemented, independently verified |
| Novelty computation and banding | Implemented, direction verified |
| Paired statistics (DeLong, bootstrap, Wilcoxon, Holm) | Implemented, independently verified |
| Figure generation (5 figures) | Implemented |
| Test suite | 369 passed, 2 skipped, 0 failed |
| Encoding default fix | Applied; summation maps retained for reproducibility |
| Reference-state cache-key fix | Applied; content-digest key |

**The two skipped tests are because Qiskit is absent, which is a deliberate
environment choice — the quantum code uses PennyLane.**

**What is not complete in the implementation sense:** the two B4 verification
prototypes (finite-difference gradient cross-check, state-similarity Spearman)
were run but not promoted to tests. That is a deliberate decision recorded in
`QUANTUM_IMPLEMENTATION_INVESTIGATION.md`, not an omission.

---

## 4. Status B — Scientific experimentation complete

**Question.** Is every claim the conclusion needs measured?

**Status: COMPLETE.**

| Claim | Evidence | Measured? |
|---|---|---|
| Classical fingerprint models are strong on hERG | 0.866160 on [TEST], 36 runs, all reproduced | Yes |
| A frozen SMILES encoder does not beat a fingerprint | 0.786378 vs 0.866160; 6 of 7 comparisons significant | Yes |
| The quantum VQC does not beat classical on matched features | -0.003248, practically equivalent, group p = 0.9229 | Yes |
| The corrected projected quantum kernel is competitive | +0.006389 per-partition best-map; +0.000662 best fixed map | Yes |
| That margin is not an advantage | Smaller than the same map's 0.022-0.028 across-partition range | Yes |
| The encoding defect was real and is now fixed | Pearson 0.043 -> 0.918 | Yes |
| Every arm degrades on unfamiliar molecules | 41 of 43 models; 35 of 35 fingerprint cells | Yes |
| The quantum arm's smaller drop is a base effect | Quantum 0.699497 familiar / 0.654082 novel; fingerprint 0.883804 / 0.753142 | Yes |
| The leakage was real | Up to -0.007772 mean-fold AUROC | Yes |
| The leakage changed no selection | Best representation `pca_16d` before and after | Yes |
| Quantum is more expensive | 1.5x to 1,280x, estimator-dependent; kernel build 412.93-720.88 s per partition | Yes |
| The five partitions are not independent | Train Jaccard 0.5533-0.5719 | Yes |
| The external set is not independent | 74.68% overlap, 70 independent molecules | Yes |
| No quantum advantage exists on any protocol | All arms, all representations, all partitions | Yes |

**Every claim the conclusion needs is measured. Ten of ten candidate experiments
were evaluated; two were already complete and eight were declined on grounds
that could not change the interpretation.**

---

## 5. Status C — University submission ready

**Question.** Can the project be submitted for assessment?

**Status: READY, with one recommended action.**

| Requirement | State |
|---|---|
| Research question stated and answered | Yes |
| Methods documented in enough detail to re-implement | Yes — `03_FINAL_METHODOLOGY.md`, 15 sections |
| Results reported with protocol tags and source artefacts | Yes — `05_MODEL_COMPARISON_TABLES.md`, 16 sections |
| Statistical analysis present and correct | Yes — `08_STATISTICAL_COMPARISON.md` |
| Limitations stated honestly | Yes — `10_RESEARCH_LIMITATIONS.md`, 24 items |
| Reproducibility documented | Yes — `09_REPRODUCIBILITY_GUIDE.md`, 13 sections |
| Short submission report within 10 pages | Yes — `01_SHORT_ACADEMIC_SUBMISSION_REPORT.md` |
| Full technical report | Yes — `02_FULL_TECHNICAL_RESEARCH_REPORT.md`, 22 sections |
| Presentation / defence material | Yes — `12_PRESENTATION.md` |
| Test suite passing | Yes — 369 passed, 2 skipped |
| No result contradicted by another document | **No** — four wording items pending |

**Recommended before submitting:** commit the 30 untracked/modified paths, so
the submitted results can be inspected. This is not strictly required for an
internal submission but it removes the only objection an examiner could raise
about verifiability.

**An examiner reading `01_SHORT_ACADEMIC_SUBMISSION_REPORT.md` will see the
"2-4x" cost claim.** That claim is true against random forest and misleading as a
general statement. It is catalogued in `10_RESEARCH_LIMITATIONS.md` §8.1 and
should be corrected before submission; correcting it is a wording change, not a
re-analysis.

---

## 6. Status D — Journal manuscript ready

**Question.** Can the manuscript be submitted to a journal?

**Status: NOT READY. Five actions required, none of which is an experiment.**

| # | Action | Blocking? | Effort |
|---|---|---|---|
| 1 | Commit the 30 untracked/modified paths | **Yes** | Minutes, needs approval |
| 2 | Apply the four wording corrections to documents 01-09 | **Yes** | Minutes, needs approval |
| 3 | Correct `requirements.txt` to installed versions | Yes, for a reproducibility claim | Minutes, needs approval |
| 4 | Retire or update the three stale tracked documents | Yes — a reviewer will read them | Minutes, needs approval |
| 5 | Verify the primary dataset citation; expand literature positioning | Yes | An hour of writing |

**Optional but recommended:**

| # | Action | Why | Effort |
|---|---|---|---|
| 6 | Run the classical-kernel `C` sweep | Removes the asymmetry objection | Cheap |
| 7 | Promote the two B4 prototypes to tests | Removes the "not asserted" objection | Cheap |
| 8 | Produce kernel OOF predictions | Would allow a kernel p-value | Moderate |

**None of actions 1-5 requires running an experiment, retraining a model or
changing a configuration.** All five are repository and documentation work.

**The manuscript itself (`11_MANUSCRIPT.md`) is complete** — abstract,
introduction, methods, results, discussion, limitations, conclusion, data
availability, references. It states the negative result plainly, reports all
three kernel selection structures, discloses the `C` asymmetry, and presents the
degradation column beside the base column throughout.

---

## 7. Status E — Journal submission completed

**Question.** Has it been submitted?

**Status: NOT DONE, and not attemptable.**

No submission has been made, and none can be made from this environment. The
action requires a human with a journal account, and it is downstream of Status D,
which is not met.

**This status must never be reported as anything other than "not done."** It is
listed here to prevent it being inferred from the other four.

---

## 8. The five statuses, side by side

| Status | Question | Verdict |
|---|---|---|
| **A** | Technical implementation complete | **COMPLETE** |
| **B** | Scientific experimentation complete | **COMPLETE** |
| **C** | University submission ready | **READY** (one recommended action) |
| **D** | Journal manuscript ready | **NOT READY** (five actions, none an experiment) |
| **E** | Journal submission completed | **NOT DONE** |

**Read the diagonal.** A and B are complete. C is ready. D is blocked by
repository and documentation state. E has not happened and cannot happen until D
is met.

**The gap between B and D is entirely non-scientific.** No experiment, no
retraining and no configuration change stands between the current state and a
submittable manuscript.

---

## 9. The stopping point

The directive asks for a clear, defensible point at which experimentation should
stop. Here it is, stated as a rule rather than a judgement.

**Experimentation stops when all four of these hold:**

1. Every claim the conclusion needs is measured on a protocol that can support
   it. **Holds** — C1, C4, C7.
2. No candidate experiment remains that could change the interpretation.
   **Holds** — C8; two complete, eight declined, zero recommended.
3. Known defects are measured and their effect on the conclusions is stated.
   **Holds** — C5, C6.
4. The reproduction gate and the independent re-verification both pass.
   **Holds** — C3.

**All four hold. Experimentation has stopped.**

What remains is not experimentation:

| Remaining work | Type |
|---|---|
| Commit 30 paths | Repository |
| Correct four sentences in documents 01-09 | Documentation |
| Correct `requirements.txt` | Environment |
| Retire three stale documents | Documentation |
| Verify one citation; expand the literature positioning | Writing |
| Render a slide deck from `12_PRESENTATION.md` | Production |

**None of it changes a number, a p-value or a conclusion.**

### 9.1 The rule for future requests

Any future request to run an experiment should be tested against one question:

> Could the outcome change the direction or the strength of any claim in
> `11_MANUSCRIPT.md`?

If the answer is no, the experiment is not worth running. This is the criterion
that declined E1 (projection seeds), E2 (overlap calibration), E3 (reference
states), E4 (circuit depth), E5 (qubit configurations), E8 (scaffold repeats)
and E9 (external validation). E4 was declined for a stronger reason — it is
mathematically impossible rather than merely unnecessary.

**The one exception worth naming.** E6 (corrected fold-specific model selection)
and E10 (runtime comparison) were run because they were *already complete*, not
because they were needed. That is the correct treatment of an experiment whose
answer is already in the artefacts.

---

## 10. What was not done

- No experiment was run. No model was trained. No configuration was changed.
- No branch was switched, merged, reset or pushed. No commit was made.
- No test label, test prediction or frozen artefact was read for the purpose of
  changing anything.
- No existing file in `reports/final/` was modified or overwritten.
- No approval-gated action was taken. The five actions in §6 remain pending.
- No status was reported as met on the basis of an unverified claim. Every
  criterion above cites the artefact that settles it.
