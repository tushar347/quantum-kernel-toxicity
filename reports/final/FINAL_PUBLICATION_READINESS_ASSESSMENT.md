# Final Publication-Readiness Assessment

**Author:** Tushar Abdullah
**Date:** 2026-12-17
**Branch:** `research/smiles-bert-hybrid-pipeline-2026-12-16`
**Freeze ID:** `qk-tox-final-freeze-2026-12-17`
**Head commit at freeze:** `e47df3ff6b2f8708e1b3c2b8f8c2cc05843a9503`

**Scope:** Phase 8 of the master audit. This document assesses whether the
research is publishable, honestly, across ten dimensions. It does not argue for
a verdict; it measures one.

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

## 0. The verdict, stated first

**This work is not ready for journal submission today, and the reason is
repository state rather than science.** The research design, the measurements
and the statistical analysis are of a standard that would survive review. The
artefacts that support them are untracked, three tracked documents are stale,
the environment is not reproducible from the committed requirements, and four
statements in the existing documentation are true under one reading and
misleading under another.

**It is ready for university submission** once the frozen-test artefacts are
committed, because a submission is judged on the report and the results rather
than on the repository's version-control hygiene.

**It is ready for journal submission** after four specific actions, none of
which is an experiment:

| # | Action | Type | Blocking? |
|---|---|---|---|
| 1 | Commit the 30 untracked/modified paths | Repository | **Yes** |
| 2 | Apply the four wording corrections in `10_RESEARCH_LIMITATIONS.md` §8 to documents 01-09 | Documentation | **Yes** |
| 3 | Correct `requirements.txt` to the installed versions | Environment | Yes, for a reproducibility claim |
| 4 | Retire or update `docs/limitations.md`, `docs/reproducibility.md`, `docs/data_dictionary.md` | Documentation | Yes, because a reviewer will read them |
| 5 | Verify the primary dataset citation against the TDC adapter | Documentation | Yes, for submission |

**The verdict is not "publishable because there are many models."** It is
publishable, after the actions above, because of one specific transferable
finding plus a negative result that is unusually well controlled.

---

## 1. Novelty

**Assessment: real, but narrow. It is methodological, not scientific.**

The scientific question — does quantum machine learning help on hERG? — has been
asked before and the answer "no" is not new in the literature. What is new here
is the *way* it is answered and one specific engineering finding.

### 1.1 What is genuinely novel

| Finding | Why it is new |
|---|---|
| A summation-based quantum feature map silently destroys molecular information | The failure mode is not described in the quantum-kernel literature as a diagnosed, measured, reproducible defect on molecular fingerprints. |
| The kernel-versus-Tanimoto correlation as a pre-flight diagnostic | The diagnostic is trivial once stated, but it is not standard practice, and this work measures what it detects (0.043 broken against 0.918 fixed). |
| The `zz` map reads `qubits - 1` of its input bits | A concrete, measured instance of an encoding discarding its input before computation. |
| `reps` is provably invisible to a projected fidelity kernel | A short proof plus a measured confirmation (6.7e-16 Gram difference) plus a positive control (`hamming` moves by 0.0727). |
| A group-aware statistical column reported alongside a molecule-level one, with the disagreement quantified | Most comparisons pick one. Reporting both, and reporting that 11 of 31 are significant on one and null on the other, is the honest form. |
| A reduction-leakage defect measured, corrected, and shown to have changed nothing | The interesting result is the *measurement* of the correction, not the correction. |

### 1.2 What is not novel

| | Why not |
|---|---|
| The negative result itself | Negative quantum-ML results on molecular property prediction exist. |
| The scaffold-split methodology | Standard practice. |
| ECFP4, ChemBERTa, the four classical estimators | All standard. |
| The 4-qubit VQC | Standard architecture. |

### 1.3 The honest novelty statement

The paper's novelty is: *a quantum kernel's apparent failure was an encoding
defect, the defect is silent under every structural check a practitioner would
normally apply, and a one-matrix-product diagnostic catches it.* That is a
methods contribution. It is not a claim about quantum computing.

---

## 2. Significance

**Assessment: moderate for a methods audience, low for a quantum-computing
audience.**

### 2.1 Who benefits

| Audience | Benefit | Strength |
|---|---|---|
| Practitioners building quantum kernels on molecular data | A cheap diagnostic that catches a silent failure | **Strong** |
| Medicinal chemists | A trustworthy hERG baseline (0.866160 AUROC, scaffold-split, reproduced) | Moderate |
| Quantum-ML reviewers | A negative result with the controls that make it believable | Moderate |
| Statistical methodologists | A worked example of molecule-level versus group-level inference disagreeing | Moderate |
| Quantum hardware researchers | Nothing — no hardware result | **None** |

### 2.2 The significance ceiling

Three things cap it.

1. **No hardware result.** Every circuit ran on a classical simulator, so the
   kernels are noiseless. A quantum-computing audience will reasonably ask what
   happens on a real device, and this work cannot answer.
2. **No fine-tuning.** The SMILES-BERT arm measures a frozen encoder, so the
   0.786378 figure is not the best achievable transformer baseline.
3. **One benchmark.** The external set overlaps at 74.68%, so the generalisation
   claim rests on one dataset's scaffold split.

### 2.3 The significance floor

The work cannot be dismissed as "we tried quantum and it failed," because the
encoding diagnostic is transferable and the negative result is controlled. A
methods reader can use the diagnostic on their own kernel tomorrow.

---

## 3. Methodological validity

**Assessment: strong. This is the strongest dimension of the work.**

### 3.1 The controls that are present

| Control | Status | Evidence |
|---|---|---|
| Test partition frozen before being read | **Yes** | `FROZEN_TEST_PROTOCOL.json` records `test_partition_loaded: false`, `test_labels_loaded: false`, `test_features_loaded: false`, `test_novelty_loaded: false` |
| Freeze ordering verifiable | **Yes** | The freeze script records what it did not read; freeze at 21:38:05, evaluation at 21:52:09 |
| No test quantity used for any decision | **Yes** | `test_used_for_selection`, `_tuning`, `_threshold` all false; `preprocessing_refitted_on_test` false |
| Threshold fixed in advance | **Yes** | 0.50 for every model in every arm; validation-selected threshold not used |
| Pre-registered primary comparison | **Yes** | Both endpoints selected on training-side pooled OOF AUROC before the test was opened |
| Scaffold-disjoint splits | **Yes** | 4,164 / 441 / 1,182 scaffolds, disjoint except the documented `__acyclic__` sentinel |
| Scaffold-grouped folds, bootstrap and tests | **Yes** | Bootstrap units are scaffold groups; group-aware Wilcoxon over scaffold groups |
| Multiple-testing correction | **Yes** | Holm-Bonferroni within family only |
| Reproduction gate | **Yes** | 36 checked, 36 reproduced, max deviation 1.11e-16 |
| Independent re-verification | **Yes** | Metrics re-derived from saved predictions: 8.88e-16 classical, 1.11e-16 quantum |
| Reduction leakage corrected | **Yes** | Corrected protocol published alongside the recorded one; independent verification with max delta 0.0 |
| Non-vacuity control for the leakage test | **Yes** | Held-out deltas 0.0; training perturbation moves scaler mean by 1000.0 |
| Novelty direction verified | **Yes** | Recomputed from training SMILES, max deviation exactly 0.0 |
| Protocol tags prevent cross-protocol comparison | **Yes** | Five tags defined and applied in every table |

### 3.2 The controls that are absent

| Missing | Consequence | Severity |
|---|---|---|
| Gradient-correctness test in the suite | Demonstrated once (max relative error 4.7e-08) but not asserted | Moderate |
| Information-preservation test for the encoding | Demonstrated once (Spearman +0.5658, p = 1.9e-96) but not asserted | Moderate |
| Classical-kernel `C` sweep on the kernel track | Classical received C = 1.0 only; quantum received four values | Moderate |
| Per-molecule kernel out-of-fold predictions | No p-value is possible on the kernel track | Moderate |
| Independent external validation | Blocked by 74.68% overlap, not by cost | High for a generalisation claim |

### 3.3 Verdict on validity

A reviewer who looks for the standard methodological failures — test-set
leakage, selection on the test set, unmatched comparisons, ungrouped
resampling, missing multiple-testing correction — will find none of them
present. The ones that are present are disclosed, measured and bounded. This is
the dimension where the work is strongest, and it is the reason the negative
result is credible.

---

## 4. Baseline quality

**Assessment: strong. The classical baseline is not a strawman.**

| Baseline | Test AUROC | Comment |
|---|---:|---|
| `random_forest_combined` (ECFP4 + 14 RDKit 2D) | **0.866160** | The headline classical result |
| `lightgbm_combined` | 0.853384 | |
| `random_forest_fingerprints` | 0.843264 | |
| `tanimoto_svm_fingerprints` | 0.842158 | A domain-appropriate kernel baseline |
| `lightgbm_fingerprints` | 0.830324 | |
| `random_forest_descriptors` | 0.799723 | |
| `lightgbm_descriptors` | 0.769295 | |
| `mlp` on `cls_768d` | 0.786378 | The strongest SMILES-BERT classical result |

The baseline set includes a Tanimoto-SVM, which is the natural kernel baseline
for a fingerprint problem, and four estimator families across three
representations. The quantum arm is compared against these, not against a weak
baseline.

**One limitation.** Hyperparameters were frozen from a prior grid search rather
than re-tuned per representation on the final protocol. That is a defensible
protocol choice (it removes a tuning axis), but it means the classical arm is
not necessarily at its ceiling.

**The important point.** A quantum method beating a weak baseline is the standard
failure mode of this literature. Here the baseline is strong, the quantum arm is
compared on matched features, and the quantum arm loses. That makes the negative
result informative rather than merely null.

---

## 5. Experimental fairness

**Assessment: fair on the main comparison, asymmetric on the kernel comparison,
and both are disclosed.**

### 5.1 The main comparison is fair

| Fairness property | Status |
|---|---|
| Same molecules | Yes — all 43 models scored on the same 2,165 molecules |
| Same representation where the comparison is matched | Yes — identical matrix, identical training-fitted projection |
| Same threshold | Yes — 0.50 for every model |
| Same evaluation code | Yes — one pipeline, one metrics table |
| Same folds and bootstrap | Yes |
| Quantum arm not handicapped by a bad encoding | Yes — `multi_projected` with 4 projections per qubit was adopted after measuring that 1 projection collapses to the base rate |
| Quantum arm not handicapped by a bad readout | Yes — both readouts run because the better one reversed between inputs on training-side evidence |

### 5.2 The kernel comparison is asymmetric, and disclosed

| | Quantum maps | Classical kernels |
|---|---|---|
| `C` values searched | 0.1, 1.0, 10.0, 100.0 | **1.0 only** |
| Feature maps | 12 | 2 |
| Per-partition best-of selection | yes | yes |

The like-for-like comparison is at matched C = 1.0 and gives +0.006389 under
per-partition best-map selection, or +0.000662 for the best *fixed* map. The
asymmetric +0.011281 figure is reported but explicitly labelled as an upper
bound produced by a wider search on one side.

### 5.3 A fairness issue that is disclosed rather than resolved

The `unmatched_reference` family compares the unreduced 768-dimensional
classical model against a quantum circuit on 4 dimensions. Both rows are
significant in the classical arm's favour. This is not a fair comparison and it
is labelled `matched: no` in the table. It is reported because it is in the
artefact, not because it is evidence.

### 5.4 Verdict on fairness

The quantum arm was given its best shot: a corrected encoding, four projections
per qubit, two readouts, three seeds, and the readout that won on training-side
evidence. It lost on matched features. That is a fair test.

---

## 6. Independent-test reliability

**Assessment: high, with one scope limitation.**

| Reliability property | Status |
|---|---|
| Partition scaffold-disjoint from training | Yes |
| Freeze before read, ordering recorded | Yes |
| No test quantity used for any decision | Yes |
| Reproduction gate before scoring | 36 of 36, max deviation 1.11e-16 |
| Independent re-verification of every metric | Yes, 8.88e-16 classical, 1.11e-16 quantum |
| Frozen input checksums | 18 of 18 match |
| Confusion matrices consistent | 36 rows, all sum to 2,165 |
| Thresholds consistent | All `[0.5]`, policy `fixed_0.50` |
| Prediction alignment across models | 24 classical + 12 quantum, all covering the same 2,165 molecules |

**The scope limitation.** The test partition is independent of the *training*
data, not of the benchmark's chemistry. It is one scaffold split of one dataset.
The external set that could have provided genuine independence overlaps the
benchmark at 74.68%, leaving 70 independent molecules — too few to support a
stratified claim. This is a property of the available data, not of the method,
and it is disclosed.

**One caveat about the quantum arm's test numbers.** They are single runs at a
fixed threshold on a frozen partition. The three-seed spread is measured
(0.005924 std for `anova_4d` sigmoid), but the projection seed is fixed, so that
spread is a lower bound. A reader should not treat 0.688789 as a point estimate
with a standard error of 0.006; it is a point estimate whose true variability is
unknown and larger.

---

## 7. Statistical power

**Assessment: the weak point of the work, and it is disclosed rather than
worked around.**

### 7.1 The effective sample size

| Quantity | Value |
|---|---:|
| Test molecules | 2,165 |
| Scaffold groups (per-molecule convention) | 1,186 |
| Bootstrap groups (sentinel convention) | 1,182 |
| **Groups with >=2 members and both classes** | **98** |

**98 is the number that governs every group-aware p-value in the paper.** It is
the effective number of independent units, not 2,165.

### 7.2 What that buys and costs

| Comparison class | Power |
|---|---|
| Fingerprint vs SMILES-BERT (6 of 7 significant on both tests) | Adequate |
| Unmatched reference vs quantum (both significant) | Adequate |
| Matched quantum vs classical (0 significant on the group-aware test) | **Inadequate** |
| Novel-band AUROC differences | **Inadequate** — CI widths 0.127-0.174 |
| Difference-in-differences between arms (13 comparisons, 0 resolvable) | **Inadequate** |
| Kernel margins (no p-value possible) | **None** |

### 7.3 The honest reading of the primary null

The primary comparison returns `practically_equivalent` with the group-aware
p at 0.9229. **This is not evidence that the two models are the same.** It is
evidence that the dataset cannot distinguish them. The paper must say that, and
does: "on matched features the quantum circuit and the classical model are not
distinguishable," not "the two models are equivalent."

The distinction matters because a reader who takes "practically equivalent" as a
positive claim of equality will over-read it. The correct reading is a failure to
reject, at a sample size that could not have rejected.

### 7.4 What would fix it

Only more independent scaffold groups would. The five partitions share 55-57% of
their training molecules, so they cannot be pooled to manufacture power. A larger
or genuinely independent dataset would be required, and none is available.

---

## 8. Reproducibility

**Assessment: good in principle, broken in practice by repository state.**

### 8.1 What is reproducible

| Item | Status |
|---|---|
| Deterministic curation, splits, features, projections, classical models, kernel construction, bootstrap | Yes |
| Seeded (not bit-exact) VQC training | Yes — this is why three seeds are reported |
| Frozen checksums for dataset, splits, 18 inputs | Yes |
| Reproduction order documented | Yes |
| Test suite | 369 passed, 2 skipped, 0 failed |
| Environment versions recorded | Yes |
| Known native conflict (RDKit + `lightning.qubit`) documented and probed by a test | Yes |

### 8.2 What is not reproducible

| Problem | Severity | Fixable? |
|---|---|---|
| **Frozen-test artefacts are untracked** | **Critical** | Yes — commit, needs approval |
| `requirements.txt` pins numpy 2.4.6 / pandas 3.1.0 / rdkit 2026.9.1; installed is 1.26.4 / 2.2.3 / 2022.09.5 | High | Yes — needs approval |
| Two environments required (`torch`/`transformers` absent from `.venv` by design) | Moderate | By design; documented |
| One of six environments is empty | Low | Yes |
| Kernel OOF predictions absent from disk | Moderate | Yes — re-run the benchmark |
| Feature arrays (`.npz`), checkpoints, embeddings and prediction dumps are git-ignored | Moderate | By design; regeneration documented |
| No LaTeX toolchain | Low | Out of scope |

### 8.3 The single most important sentence in this assessment

**`git ls-files reports/` returns nothing. `git ls-files results/smiles_bert_hybrid/final_test` returns nothing.** Every artefact supporting the headline result is untracked and would be lost on a clean checkout. This is not a scientific defect but it is a publication-blocking repository defect, and it is the first thing that must be fixed.

---

## 9. Literature positioning

**Assessment: the positioning is clear, but the reference list is thin and one
citation is unverified.**

### 9.1 Where this sits

| Strand | This work's position |
|---|---|
| hERG prediction | Classical fingerprint baselines are strong; a frozen SMILES encoder does not beat them. Consistent with the endpoint's pharmacophore being substructure-driven. |
| Quantum kernels for chemistry | A fidelity kernel can be competitive with classical kernels on 512 molecules *if correctly encoded*, and the encoding is the part that fails silently. |
| VQCs for chemistry | A 4-qubit VQC on 4-8 reduced dimensions does not beat a classical model on the same dimensions. |
| Negative results in QML | Unusually well controlled: pre-registered, scaffold-split, matched features, group-aware inference, reproduction gate. |
| Reproducibility in QML | The reproduction gate at 1.11e-16 and the independent re-verification are above the field's norm. |

### 9.2 The reference list is thin

`paper/quantum_benchmark/references.bib` contains **two entries**: Havlicek et
al. 2019 and Schuld & Killoran 2019. The manuscript's reference list has 14
entries covering the methods actually used, which is the minimum for a methods
paper, not a comprehensive literature review.

**Before submission, the reference list needs a proper literature positioning
section** covering: the hERG prediction literature, the quantum-kernel-for-chemistry
literature, the negative-results-in-QML literature, and the scaffold-split
methodology literature. This is a writing task, not an experiment.

### 9.3 One citation is unverified

The primary dataset citation is not asserted in the manuscript. The repository
records the TDC `herg_karim` adapter, the row counts and the curation arithmetic,
but not the originating publication. **This must be verified against the TDC
adapter before submission.** No citation should be guessed.

---

## 10. Limitations

**Assessment: comprehensively documented, honestly stated, and partially
unresolved.**

The full measured list is in `10_RESEARCH_LIMITATIONS.md` (24 items the work
cannot claim). The ones that bear on publication:

| Limitation | Severity | Resolvable? |
|---|---|---|
| IC50 label rule unverifiable from the repository | High | **No** — the data does not exist here |
| Five partitions are not independent replicates | Moderate | No — measured and disclosed |
| No independent external validation | High | Partly — 70 independent molecules is too few |
| No quantum hardware result | High for a QML audience | Not on this hardware |
| No GPU | Moderate | No |
| No fine-tuning | Moderate | Would require reopening the protocol |
| Only 98 informative scaffold groups | High for the matched comparison | No — more data needed |
| Novel band: 291 molecules, CI widths 0.127-0.174 | High for novelty claims | No |
| 13 of 13 DiD comparisons inconclusive | High for the novelty arm-comparison | No |
| Kernel `C` search asymmetric | Moderate | Yes — a classical sweep, cheap |
| No kernel p-value | Moderate | Yes — re-run to produce OOF predictions |
| Projection seed not wired to run seed | Moderate | Yes — a 4-minute sweep, declined on scientific grounds |
| Overlap and sigmoid readouts non-comparable at 0.50 | Moderate | Yes — calibration, declined because monotone |
| Gradient and information-preservation gates not promoted to tests | Moderate | Yes — two tests |
| Stale tracked documents | Moderate | Yes — needs approval |
| Environment not reproducible from `requirements.txt` | High for a reproducibility claim | Yes — needs approval |

**Two limitations are unresolvable and must be accepted, not argued away:** the
IC50 rule cannot be verified from this repository, and the five partitions cannot
be treated as independent replicates. Both are properties of the data, both are
measured, and both are stated.

---

## 11. The dimensions, scored

A rough scoring on a five-point scale, stated with the reasoning rather than as a
summary number.

| Dimension | Score | Reasoning |
|---|---:|---|
| Novelty | 3 / 5 | Real methodological novelty in the encoding diagnostic; no scientific novelty. |
| Significance | 3 / 5 | Useful to kernel practitioners; limited by no hardware result and one benchmark. |
| Methodological validity | **5 / 5** | Every standard failure mode is controlled, and the residual defects are measured and disclosed. |
| Baseline quality | 4 / 5 | Strong, includes a domain-appropriate kernel baseline; hyperparameters frozen rather than re-tuned. |
| Experimental fairness | 4 / 5 | Main comparison is matched and fair; kernel `C` asymmetry is disclosed but unresolved. |
| Independent-test reliability | 4 / 5 | Exemplary freeze, gate and re-verification; limited by one dataset's scaffold split. |
| Statistical power | **2 / 5** | 98 informative groups; the primary null is a failure to reject, not a demonstration of equality. |
| Reproducibility | 3 / 5 | Good design and documentation, broken by untracked artefacts and a wrong `requirements.txt`. |
| Literature positioning | 2 / 5 | Clear position, thin reference list, one unverified citation. |
| Limitations | 4 / 5 | Comprehensively measured and honestly stated; two are unresolvable. |

**The profile is exactly what it should be for a well-controlled negative
result:** validity at the top, power at the bottom, and the gap between them
disclosed rather than papered over.

---

## 12. What a reviewer would likely raise

Ranked by likelihood and severity.

| # | Likely objection | Current state | Response |
|---|---|---|---|
| 1 | "Everything is untracked — I cannot verify the artefacts." | Unresolved | **Commit the 30 paths.** This is the blocking issue. |
| 2 | "Only 98 scaffold groups carry information; your primary null is underpowered." | Disclosed | Agree. The paper states it is a failure to reject, not a demonstration of equality. |
| 3 | "No hardware result — why is this in a quantum venue?" | Disclosed | The contribution is the encoding diagnostic, which is hardware-independent. Frame accordingly. |
| 4 | "The classical kernels got one `C` while quantum got four." | Disclosed, not fixed | Either run the classical sweep (cheap) or report only the matched C = 1.0 comparison, which the paper already does. |
| 5 | "`+0.006389` is a per-partition best-of selection." | Disclosed | The paper reports all three selection structures and states that a fixed configuration cannot reproduce the headline. |
| 6 | "Your novel band is 291 molecules." | Disclosed | The paper states the resolvable difference is about 0.10 AUROC and that no conclusion rests on the novel band alone. |
| 7 | "Your IC50 threshold is unverified." | Unresolvable | State it as a dataset limitation; cite the upstream source rather than the repository. |
| 8 | "The quantum seed spread is a lower bound." | Disclosed | Agreed, and recorded as an inherited defect in the freeze. |
| 9 | "`docs/limitations.md` says the opposite of your results." | Unresolved | **Retire or update the three stale documents.** |
| 10 | "Where is the code?" | Unresolved | **Commit, then point to it.** |

**Objections 1, 9 and 10 are all the same problem: repository state.** Fixing it
removes three of the ten.

---

## 13. The publication-readiness verdict

### 13.1 University submission

**Ready after committing the artefacts.** A submission is judged on the report,
the results and the reasoning. All three are complete. The repository's
version-control state is a housekeeping matter for an internal submission, but
the frozen-test artefacts should still be committed so the submitted results can
be inspected.

### 13.2 Journal submission

**Not ready today. Ready after five actions**, none of which is an experiment:

1. Commit the 30 untracked/modified paths. **Blocking.**
2. Apply the four wording corrections in `10_RESEARCH_LIMITATIONS.md` §8 to
   documents 01-09. **Blocking** — three of the four would be caught by a careful
   reviewer.
3. Correct `requirements.txt` to the installed versions, or state explicitly
   that reproduction requires the pinned list in `09_REPRODUCIBILITY_GUIDE.md`.
4. Retire or update `docs/limitations.md`, `docs/reproducibility.md` and
   `docs/data_dictionary.md`.
5. Verify the primary dataset citation and expand the literature positioning.

**Optional but recommended:** run the classical-kernel `C` sweep to remove the
asymmetry objection, and promote the two B4 verification prototypes to tests.
Both are cheap. Neither changes a conclusion.

### 13.3 Where to submit

| Venue type | Fit | Note |
|---|---|---|
| A chemoinformatics or ML-methods journal | **Best fit** | The encoding diagnostic and the benchmark are the contribution. |
| A quantum-computing venue | Moderate | Requires framing the encoding defect as the finding and being explicit that there is no hardware result. |
| A reproducibility or meta-science venue | Good | The reproduction gate, the freeze ordering and the leakage measurement are the strongest elements. |
| A high-impact general venue | Poor | The result is negative and the benchmark is one dataset. |

### 13.4 The one-sentence verdict

**The science is publishable; the repository is not yet. Committing 30 paths and
correcting four sentences turns a defensible negative result into a submittable
methods paper.**

---

## 14. What was not done

- No experiment was run. No model was trained. No configuration was changed.
- No branch was switched, merged, reset or pushed. No commit was made.
- No test label, test prediction or frozen artefact was read for the purpose of
  changing anything.
- No existing file in `reports/final/` was modified or overwritten.
- No approval-gated action was taken. All five actions in §13.2 remain pending.
- No citation was guessed. The primary dataset citation is left unasserted.
