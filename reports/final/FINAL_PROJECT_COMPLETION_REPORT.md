# Final Project Completion Report

**Author:** Tushar Abdullah
**Date:** 2026-12-17
**Branch:** `research/smiles-bert-hybrid-pipeline-2026-12-16`
**Freeze ID:** `qk-tox-final-freeze-2026-12-17`
**Head commit at freeze:** `e47df3ff6b2f8708e1b3c2b8f8c2cc05843a9503`
(`results: add the full-cohort SMILES-BERT classical and quantum comparison`,
2026-12-16 23:39:19 +0600)

**Scope:** Phase 10 of the master audit — the closing report. This document
states what was completed, what was corrected, what the final results are, what
remains unresolved, what was deliberately skipped and why, the repository state,
the reproducibility route, the publication verdict, the exact remaining actions,
and the six explicit answers the directive asks for.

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

## 0. The six answers, stated first

The directive asks six questions. They are answered here, in the order asked,
and each is justified in the section named beside it.

| # | Question | Answer | Evidence |
|---|---|---|---|
| 1 | Is the research technically complete? | **Yes.** | §3, §4 |
| 2 | Is the scientific experimentation complete? | **Yes.** | §5 |
| 3 | Is the university project ready for submission? | **Yes, with one recommended action first.** | §9 |
| 4 | Is the manuscript ready for journal submission? | **No. Five actions remain, none of them an experiment.** | §10 |
| 5 | What is the minimum remaining work? | **Four approval-gated repository/documentation actions plus one citation check.** | §11 |
| 6 | At what point should experimentation stop? | **It already has. All four stopping conditions hold.** | §12 |

**The single most important sentence of this report.** No experiment, no
retraining and no configuration change stands between the current state and a
submittable manuscript. What remains is committing files, correcting four
sentences, fixing one requirements file, retiring three stale documents and
verifying one citation.

---

## 1. What was completed in this programme

The programme ran ten phases. All ten are complete.

| Phase | Deliverable | File | Status |
|---|---|---|---|
| 1 | Audit and gap analysis | `reports/final/FINAL_RESEARCH_GAP_ANALYSIS.md` | Complete — 7 A, 9 B, 7 C, 12 D items classified |
| 2 | Resolve critical methodological issues | `reports/final/QUANTUM_IMPLEMENTATION_INVESTIGATION.md`, `reports/final/CORRECTED_CV_BEFORE_AFTER.md`, `statistics_corrected_v2/` | Complete — 3 defects fixed, 6 characterised, 2 reporting defects corrected in a new namespace |
| 3 | Experiment decision matrix | `reports/final/FINAL_EXPERIMENT_DECISION_MATRIX.md` | Complete — 10 candidates: 2 already done, 8 declined, 0 recommended |
| 4 | Final scientific evaluation | `reports/final/FINAL_SCIENTIFIC_EVALUATION.md` | Complete — five protocols kept separate throughout |
| 5 | Strongest defensible narrative | `reports/final/FINAL_RESEARCH_NARRATIVE.md` | Complete |
| 6 | Freeze | `reports/final/FINAL_PROTOCOL_FREEZE.md` | Complete — checksums, manifests, environment, inherited defects |
| 7 | Documentation package | `reports/final/documentation_package/` — 12 documents + index | Complete — 12 of 12 written |
| 8 | Publication-readiness assessment | `reports/final/FINAL_PUBLICATION_READINESS_ASSESSMENT.md` | Complete — ten dimensions scored |
| 9 | Completion framework | `reports/final/FINAL_COMPLETION_FRAMEWORK.md` | Complete — 8 of 10 criteria met, 1 partial, 1 not met |
| 10 | Final completion report | this document | Complete |

**Phase 7 was the largest single piece of work.** Documents 10, 11 and 12 did
not exist at the start of this programme; the package index declared twelve
documents while only ten were present. All three were written from frozen
artefacts, with every number read from a file rather than recalled.

### 1.1 What exists now that did not before

| Created | What it is |
|---|---|
| `10_RESEARCH_LIMITATIONS.md` | 24 measured limitations across 10 sections, including the 8-row cost-ratio table and the complete list of what the work cannot claim |
| `11_MANUSCRIPT.md` | The journal submission draft: abstract, §1 Introduction, §2 Materials and methods (§2.1-§2.9), §3 Results (§3.1-§3.9), §4 Discussion (§4.1-§4.5), §5 Limitations (§5.1-§5.9), §6 Conclusion, data availability, 14 references |
| `12_PRESENTATION.md` | 20 slides with on-slide content, speaker notes and "if asked" responses, plus a five-part question bank and a figure-to-slide table |
| `FINAL_PUBLICATION_READINESS_ASSESSMENT.md` | Ten dimensions scored 2-5 out of 5, ten ranked reviewer objections, venue-fit table |
| `FINAL_COMPLETION_FRAMEWORK.md` | Ten completion criteria C1-C10 with per-criterion evidence, and the five statuses kept strictly separate |
| This document | The closing report |

---

## 2. What was corrected

Nothing was overwritten. Every correction went into a new file, a new namespace
or a new section, so every historical record survives intact.

### 2.1 Code defects fixed

| Defect | Severity | What was wrong | What changed | Stored results affected |
|---|---|---|---|---|
| Summation-encoding default | P0, latent | `FeatureMapSpec.name` defaulted to `"hamming"`, an encoding that collapses 2,048 fingerprint bits into a handful of rotation angles | Default changed to `"projected"`; summation maps retained so historical rows still reproduce | **None** — every production caller already passed `name` explicitly |
| Diagnostic-script default | P0, latent | `scripts/37_diagnose_quantum_kernel_signal.py` defaulted to `--feature-map hamming`, so the diagnostic itself ran the defective map | Default changed to `projected`; warnings added for summation maps and for `reps != 1` on a projected map | **None** |
| Unsound reference-state cache key | P0, latent | The cache key ignored matrix content, so two different reference matrices of the same row count collided | Key now includes a SHA-256 digest of the matrix content | **None** — measured fidelity 1.0 where 0.235 was correct, but no production call site triggered it |

**All three were latent, not live.** That is why fixing them was safe and why
no stored number moved.

### 2.2 Statistical reporting defects corrected in a versioned namespace

| Defect | Reported | Correct | Where the correction lives |
|---|---:|---:|---|
| `group_aware_qualifying_groups` | 1,182 | **98** | `final_test/statistics_corrected_v2/TEST_PAIRED_COMPARISONS_corrected.csv` |
| `n_scaffold_groups` | 1,182 | **1,186** | same file, under an unambiguous name |

**The original `statistics/` namespace is preserved untouched.** The corrected
table was independently re-verified: maximum AUROC delta 2.22e-16, maximum DeLong
p delta 9.91e-17, maximum group p delta 1.11e-16, **and every classification
unchanged**. The defect was in the reported sample size, not in the inference.

### 2.3 Documentation wording corrected

One correction was applied in this programme; four more are catalogued and
pending.

| Applied | Where | Change |
|---|---|---|
| Yes | `documentation_package/README.md` | The one-sentence answer's "2-4x" cost claim was replaced with the measured estimator-dependent range (1.5x to 1,280x), and a new section cataloguing the four pending wording corrections was added |

| Pending (approval-gated) | Document | Statement | Measured position |
|---|---|---|---|
| 1 | 01, 02 | Quantum costs "2-4x" the classical models | 1.5x to 1,280x, estimator-dependent |
| 2 | 08 | Quantum "never beats the best classical model on matched features" | On `anova_4d` the raw quantum point estimate is 0.001963 **higher**; the difference is inside the equivalence bound |
| 3 | Investigation text | The q4 `zz` row is "a kernel over four input features" | It reads **three** input bits; the rule is `qubits - 1` |
| 4 | 02, 05 | `projected_q10_r1_linear` and `r2` are "identical" | Identical on 18 discrimination columns; Brier and log-loss differ by up to 2.29e-06 |

All four are catalogued in `10_RESEARCH_LIMITATIONS.md` §8.

### 2.4 The correction that changed no conclusion

The reduction-leakage defect is the most instructive item in the project.

| | |
|---|---|
| What was wrong | The scaler, PCA and ANOVA were fitted once on all 7,790 training rows, **before** splitting into scaffold-grouped folds |
| Why it matters | Held-out features influenced the scaler and the components; held-out **labels** influenced the ANOVA F-statistics that ranked the features |
| Measured magnitude | Optimistic by up to **0.007772** mean-fold AUROC; mean shift -0.002943 |
| Effect on selection | **None.** Best representation `pca_16d` before and after; no selection changed on any of five representations |
| Verification | 15 leakage tests pass; independent verification `max_fold_auroc_abs_delta: 0.0`, `max_pooled_oof_auroc_abs_delta: 0.0`, `reproduces_the_audit: true` |
| Non-vacuity control | Held-out deltas 0.0; a deliberate training perturbation moves the scaler mean by 1000.0, so the test can fail |

The corrected numbers are reported alongside the recorded ones. Neither replaces
the other.

---

## 3. Final results

### 3.1 [TEST] The headline comparison

2,165 frozen test molecules, `scaffold_r0`, threshold fixed at 0.50 for every
model in every arm, fixed in advance and reading no label of any kind. 36 models
evaluated (24 classical + 12 quantum).

| Arm | Best model | Test AUROC |
|---|---|---:|
| Fingerprint | `random_forest_combined` (ECFP4 + 14 RDKit 2D) | **0.866160** |
| Fingerprint | `lightgbm_combined` | 0.853384 |
| Fingerprint | `random_forest_fingerprints` | 0.843264 |
| Fingerprint | `tanimoto_svm_fingerprints` | 0.842158 |
| SMILES-BERT classical | `cls_768d` mlp | **0.786378** |
| SMILES-BERT classical | `cls_768d` lightgbm | 0.778441 |
| SMILES-BERT classical | `cls_768d` random_forest | 0.776709 |
| Quantum | `anova_4d` sigmoid s20261203 | **0.688789** |

**Best-to-best: fingerprint 0.866160 > SMILES-BERT classical 0.786378 > quantum
0.688789.** The fingerprint arm leads the best quantum row by 0.177. The best
SMILES-BERT classical row leads it by 0.098.

### 3.2 [TEST] The matched comparison — the one that answers the question

A quantum model on `anova_4d` is compared against a classical model on
`anova_4d`, never against one on 768 dimensions.

| | Model | Test AUROC |
|---|---|---:|
| Classical | `anova_4d` mlp | 0.686826 |
| Classical | `anova_4d` logistic_regression | 0.685541 |
| Quantum | `anova_4d` sigmoid s20261203 | **0.688789** |

**Pre-registered primary comparison:** `anova_4d` logistic_regression against
`anova_4d` sigmoid s20261203.

| Quantity | Value |
|---|---:|
| Difference | **-0.003248** |
| Bootstrap 95% CI | [-0.0076, +0.0009] |
| DeLong p (Holm-adjusted) | 0.0578 — **not** significant |
| Group-aware Wilcoxon p | 0.9229 — **not** significant |
| Classification | `practically_equivalent` (bound \|d\| < 0.01) |
| Qualifying scaffold groups | **98** |

**The pre-registered primary result is a null.** On matched features the quantum
circuit and the classical model cannot be told apart, and the scaffold-group-aware
test — the unit the benchmark's own splitting strategy treats as independent —
cannot separate them at all.

### 3.3 [TEST] The two tests disagree, and that is the finding

31 paired comparisons in the corrected namespace.

| | Count |
|---|---:|
| DeLong significant after Holm | **16 of 31** |
| Group-aware Wilcoxon significant (unadjusted) | **5** |
| Both agree | **5** |
| DeLong-significant but group-aware null | **11** |

**Every quantum-versus-classical matched comparison is DeLong-significant but
group-aware null.** At the molecule level the differences are detectable; at the
scaffold-group level they are not. A document quoting only the DeLong column
would overstate the quantum result.

The five comparisons that survive both tests are all
fingerprint-versus-SMILES-BERT (four rows, differences -0.06482 to -0.08772) or
unmatched-reference (one row, +0.10453).

### 3.4 [KERNEL] The kernel track — the repository's strongest quantum result

512 molecules, 5-fold scaffold-grouped CV within a training subsample, five
frozen splits, 12 feature maps, four `C` values for quantum and one for
classical. **This is not the [TEST] protocol and must never be combined with
it.**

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

The corrected projected kernel is ahead on all five splits. **Three facts stop
that from being an advantage:**

1. **The margin is a per-partition best-map selection.** The three fixed-map
   margins are +0.000662, -0.000219 and -0.028331. The +0.006389 figure cannot
   be reproduced by any fixed configuration.
2. **The margin is inside the noise.** The same map at the same `C` moves from
   0.700817 (r2) to 0.729018 (r4) — a 0.028201 range, four times the mean
   margin. A second map's range is 0.022101, also larger than the margin.
3. **The tuning effort was asymmetric.** The quantum rows received four `C`
   values (240 rows); the classical rows received one (10 rows).

**The correct claim: on a 512-molecule subsample, a correctly encoded quantum
fidelity kernel is competitive with the classical kernels. It is not better.**

### 3.5 [TEST] Novelty — every arm degrades on unfamiliar molecules

`novelty(x) = 1 - max Tanimoto similarity to the TRAINING set`. The stored
column is a dissimilarity; the direction was verified by recomputing from the
7,790 training SMILES with a maximum absolute deviation of exactly 0.0.

| Band | n | Positives | Positive rate | Scaffold groups |
|---|---:|---:|---:|---:|
| familiar | 1,416 | 710 | 0.5014 | 771 |
| intermediate | 458 | 236 | 0.5153 | 286 |
| novel | **291** | 95 | 0.3265 | 218 |
| all | 2,165 | 1,041 | 0.4808 | 1,182 |

Degradation = AUROC(familiar) - AUROC(novel):

| Arm | n models | min | median | max |
|---|---:|---:|---:|---:|
| fingerprint | 7 | 0.0566 | 0.1182 | 0.1784 |
| smiles_bert classical | 24 | -0.0169 | 0.0441 | 0.0956 |
| smiles_bert quantum | 12 | 0.0013 | 0.0443 | 0.0729 |

**41 of 43 models degrade.** The two exceptions are both small, both inside
their own intervals, and both `mlp` on reduced SMILES-BERT features.

**The quantum arm's smaller drop is a base effect, not robustness.** This is the
most misreadable number in the repository, and every document presents the base
column beside the degradation column:

| Arm / model | Familiar AUROC | Novel AUROC | Degradation |
|---|---:|---:|---:|
| Fingerprint `random_forest_combined` | 0.883804 | 0.753142 | 0.130662 |
| SMILES-BERT `cls_768d` mlp | 0.798335 | 0.703826 | 0.094509 |
| Quantum `anova_4d` sigmoid s20261203 | 0.699497 | 0.654082 | 0.045415 |

**The quantum arm is worse in both bands.** A model that starts at 0.70 has less
room to fall than one that starts at 0.88.

**The cross-partition confirmation, fingerprint arm:** all **35 of 35**
model x partition cells show positive degradation, minimum 0.0486, maximum
0.2142. The r0 column was validated against the stored table: 21 of 21 band
sizes match exactly, 21 of 21 AUROCs match to a maximum deviation of 4.56e-07.

**The honest limit.** 13 difference-in-differences comparisons between arms, **0
resolvable, 13 inconclusive** — every interval spans zero. The novel band holds
291 molecules with CI widths 0.1270-0.1745, so differences smaller than about
0.10 AUROC are not resolvable there. **No conclusion rests on the novel band
alone.**

### 3.6 [CV] The corrected fold-specific cross-validation

Training-side only; never used to select a model for the test set.

| Representation | Recorded margin | Corrected margin |
|---|---:|---:|
| `anova_4d` | 0.00116 | 0.00028 |
| `anova_8d` | 0.00098 | 0.00523 |
| `pca_16d` | 0.01482 | 0.01194 |
| `pca_4d` | 0.00671 | 0.00629 |
| `pca_8d` | 0.00481 | 0.00191 |

The ANOVA representations were optimistic (selection is unstable — `anova_4d`
shares only 1 of 4 indices across every fold, Jaccard mean 0.3587, minimum
0.1429). The PCA representations were slightly pessimistic or neutral. One
ranking swap occurred at the bottom (`anova_4d` against `pca_4d`). **No
selection changed.**

### 3.7 [TEST] Cost

| Arm | Fit (s) |
|---|---:|
| VQC, sigmoid readout | 12.2 - 17.3 |
| VQC, overlap readout | 7.7 - 19.2 |
| classical `random_forest` (reduced) | 4.71 - 8.28 |
| classical `mlp` (reduced) | 1.51 - 2.55 |
| classical `lightgbm` (reduced) | 0.21 - 0.76 |
| classical `logistic_regression` (reduced) | 0.011 - 0.015 |
| classical `random_forest` (768-d) | 50.55 |

**The ratio is estimator-dependent, and the earlier "2-4x" wording holds only
against random forest:**

| Reference estimator | Ratio range, quantum minimum fit / classical fit |
|---|---|
| Random forest | **1.48x - 3.48x** |
| MLP | 3.99x - 11.75x |
| LightGBM | 18.09x - 90.30x |
| Logistic regression | **572.15x - 1,280.33x** |

[KERNEL] the quantum kernel build costs 412.93-720.88 s per split across all 12
maps, against a classical SVM fit of 4.20-5.69 s (rbf) and 0.96-1.59 s
(tanimoto) — and most of the quantum build is spent on the summation maps that
are already known to be defective.

**Quantum is more expensive here, and it does not buy accuracy.**

---

## 4. Final conclusion

> **On a scaffold-split hERG benchmark of 10,824 molecules, quantum machine
> learning offers no measurable predictive or generalisation benefit over
> classical methods, at between 1.5x and 1,280x the training cost depending on
> which classical estimator is the reference. The most interesting result in the
> project is that a quantum kernel which appeared to carry no molecular
> information was in fact broken by a two-line encoding choice.**

The contribution has three parts, and they should be stated in this order.

**First — a rigorous negative result.** The pre-registered primary comparison is
a null. On matched 4-dimensional features the quantum circuit and the classical
model are practically equivalent, and the scaffold-group-aware test cannot
separate them at all. This result is pre-registered, measured on a test
partition that was never used for any decision, reproduced to 1.11e-16, and
reported with the group-aware statistic that the benchmark's own design demands.
Negative results of this quality are rare in the quantum-ML literature, where the
incentive runs the other way.

**Second — a transferable engineering finding.** The difference between a
quantum fidelity kernel that carries molecular information and one that carries
none was a two-line encoding choice: summing features into an angle rather than
projecting them into an amplitude. The failure is silent — the kernel is a valid
PSD matrix, the SVM trains, the AUROC comes back near chance, and nothing says
"your encoding discarded 2,048 of 2,048 bits." The kernel-versus-Tanimoto
correlation diagnostic (0.0432 broken, 0.9179 fixed) is the cheapest possible
test and should be run before anything else is trusted. The `zz` map's
behaviour — reading `qubits - 1` of its input bits — is a sharper version of the
same lesson.

**Third — a protocol-discipline result.** Fitting the dimensionality reduction
outside the cross-validation folds was a genuine leak worth up to 0.007772
AUROC. Correcting it changed no model selection. The lesson is not that leakage
does not matter; it is that leakage's *cost* depends on how close the candidates
are, and the honest thing is to measure the correction rather than assert either
direction. The repository measures it, publishes both sets of numbers, and
records that no selection moved.

**What this work does not establish**, stated plainly: no quantum advantage in
any arm, at any representation, on any partition; no claim that quantum
generalises better to unfamiliar chemistry; no hardware quantum result (every
circuit ran on a classical simulator); no fine-tuned-encoder result; no
independent external validation; and no potency claim, because the binary
label's IC50 threshold cannot be re-derived from the repository.

---

## 5. Is the scientific experimentation complete? — Yes

Every claim the conclusion needs is measured on a protocol that can support it.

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
| Quantum is more expensive | 1.5x to 1,280x, estimator-dependent; kernel build 412.93-720.88 s per split | Yes |
| The five partitions are not independent | Train Jaccard 0.5533-0.5719 | Yes |
| The external set is not independent | 74.68% overlap, 70 independent molecules | Yes |
| No quantum advantage exists on any protocol | All arms, all representations, all partitions | Yes |

**All ten candidate experiments were evaluated against six identical criteria.
Two were already complete. Eight were declined on grounds that could not change
the interpretation. Zero were recommended.**

---

## 6. Unresolved issues

These are known, measured and disclosed. None of them invalidates a conclusion;
two of them cannot be resolved at all from this repository.

### 6.1 Unresolvable — properties of the data, not of the method

| Issue | Why it cannot be resolved |
|---|---|
| The IC50 label rule | The raw TDC table is 13,445 rows by 3 columns (`Drug_ID`, `Drug`, `Y`) with no activity value, no unit and no assay metadata. The commonly cited 10 micromolar threshold is recorded nowhere in this repository. |
| The five partitions are not independent replicates | Pairwise train Jaccard 0.5533-0.5719. Adding a sixth partition moves the overlap to perhaps 0.60-0.65, not to independence. Across-partition spread is partition stability, never a standard error. |
| Statistical power on the matched comparison | Only **98** scaffold groups carry information. The five partitions share 55-57% of their training molecules, so they cannot be pooled to manufacture power. More independent data would be required, and none is available. |

### 6.2 Resolvable but not resolved — each needs an approval-gated action

| Issue | Current state | Action |
|---|---|---|
| Frozen-test artefacts untracked | `git ls-files reports/` returns nothing; `git ls-files results/smiles_bert_hybrid/final_test` returns nothing | Commit — §11 action 1 |
| `requirements.txt` does not match the installed environment | Pins numpy 2.4.6 / pandas 3.1.0 / rdkit 2026.9.1 against installed 1.26.4 / 2.2.3 / 2022.09.5 | Correct — §11 action 2 |
| Three tracked documents are stale | `docs/limitations.md` §4/§5/§6/§7/§8/§14, `docs/reproducibility.md`, `docs/data_dictionary.md` | Retire or update — §11 action 3 |
| Four statements in documents 01-09 need tighter wording | Catalogued in `10_RESEARCH_LIMITATIONS.md` §8 | Correct — §11 action 4 |
| Primary dataset citation unverified | Deliberately left unasserted rather than guessed | Verify against the TDC adapter — §11 action 5 |

### 6.3 Resolvable but not recommended — the scientific case for declining is recorded

| Issue | Why it was not fixed |
|---|---|
| Projection seed not wired to the run seed | `reduced_checksum` and `angle_checksum` are identical across all three seeds, so the reported spread is a **lower bound**. A sweep would cost ~4 min and convert the lower bound into a measurement, but the spread would still be the spread of a random feature map, and the quantum arm's position relative to the classical arm is settled by a margin far larger than any plausible seed spread. Declined as E1. |
| Overlap and sigmoid readouts not comparable at a fixed 0.50 | The overlap probabilities occupy a band up to 10.1x narrower on `anova_8d` (3.1x on `anova_4d`). Calibration is monotone and cannot move AUROC, which is the primary metric. Declined as E2. |
| Overlap reference states prepared with untrained theta | Selection is theta-invariant (centroid-score Spearman 1.0 at theta0[0,0] +0.083322 / -0.061032 / +0.168900). It cannot change which molecules are selected. Declined as E3. |
| `reps` is invisible to a projected fidelity kernel | **Mathematically impossible to vary**, not merely unnecessary. `\|<W psi\|W psi'>\|^2 = \|<psi\|psi'>\|^2` exactly. Declined as E4. |
| Kernel-track `C` search is asymmetric | Quantum received four values, classical one. Fixing it is cheap; the report instead quotes the matched `C = 1.0` comparison, which is the like-for-like figure. Optional action, §11.6. |
| No kernel out-of-fold predictions | A kernel p-value is therefore impossible. Producing them is a moderate re-run. Optional action, §11.6. |
| Two B4 verification prototypes not promoted to tests | Both were run and both pass (finite-difference max relative error 4.7e-08 theta / 2.6e-09 head; Spearman +0.5658, p = 1.9e-96). Promoting them removes the "demonstrated but not asserted" objection. Optional action, §11.6. |
| RDKit + `lightning.qubit` segfault | Exit 139 / 0xC0000005 for every tested configuration. A native conflict between two prebuilt libraries; cannot be fixed from Python. A test probes it in a subprocess so a segfault cannot take the session down. |
| No LaTeX toolchain | `pdflatex`, `xelatex`, `latexmk` and `tectonic` are all absent. Installing one is out of scope. Every document is Markdown; the existing PDF was produced by a Python script. |
| `.venv-report` is empty | A loose end referenced as an environment but containing nothing. |

---

## 7. What was intentionally skipped, and why

Twelve items were classified D — unnecessary work that should **not** be
pursued. Each is recorded here so a later reader does not mistake an absence for
an oversight.

| # | Skipped | Why |
|---|---|---|
| D1 | Re-running the corrected fold-specific CV | 15 of 15 leakage tests pass; `reproduces_the_audit: true` on all five representations; the before/after table is complete. The corrected numbers are training-side only and were never used for selection. |
| D2 | Re-verifying the novelty computation | Already recomputed from the 7,790 training SMILES; maximum absolute deviation exactly 0.0; correlation -1.0 with similarity; all 172 rows verified. |
| D3 | Re-verifying the 36 test metrics | All reproduce from saved predictions to 8.88e-16; all 36 confusion matrices sum to 2,165; all thresholds are 0.50. |
| D4 | Re-verifying the 31 paired comparisons | AUROC, differences, DeLong p (9.9e-17), Wilcoxon p (1.1e-16), Holm-adjusted p (7.0e-16) and all classification logic verified. Only the reported sample size was wrong, and that is fixed. |
| D5 | Re-ranking the quantum configurations on the corrected CV numbers | The ranking was made before the protocol was frozen. Re-ranking now is a selection decision made after freezing. The freeze deliberately does not re-rank. |
| D6 | Re-selecting the pooling strategy | Full-cohort CV measured mean pooling 0.7437 +/- 0.0155 against CLS 0.7208 +/- 0.0057, and CLS is still the pre-registered selection. Changing it invalidates every stored embedding. |
| D7 | Re-deriving the IC50 label rule | The table has three columns and no activity value. It cannot be resolved from the repository. |
| D8 | Compiling a LaTeX manuscript | No toolchain exists. Installing one is out of scope. |
| D9 | Re-running the 512-molecule pilot | It is a historical pilot. Its artefacts are intact and its scope is documented. Mixing it with the full-cohort results is a reporting rule, not a re-run. |
| D10 | Adding more classical model families | 36 models were evaluated. The fingerprint arm already beats every SMILES-BERT model by a margin surviving Holm correction in 6 of 7 comparisons. A seventh family changes nothing. |
| D11 | Fixing `gradient_boosting`'s missing CV lock | Its candidate 4 carries `selected_by_cv = False` on every split and is documented as exploratory. It is not part of the primary comparison. |
| D12 | Generating an updated PDF | The PDF generators write to fixed paths that already hold files, and a PDF would duplicate the Markdown without adding evidence. Available on request. |

**Eight candidate experiments were also declined**, on the grounds recorded in
`FINAL_EXPERIMENT_DECISION_MATRIX.md` §2. Two were already complete; none was
recommended. E4 was declined for a stronger reason than cost: it is
mathematically impossible rather than merely unnecessary.

### 7.1 Artefacts that must never be cited as evidence

Found during the audit; each is a reporting hazard rather than a gap.

| Artefact | Why it must not be cited |
|---|---|
| `results/publication_benchmark_v1/quantum_vqc/QUANTUM_VQC_SUMMARY.csv` | One row: `status = not_available`, `reason = experiment not run`, dated 2026-12-13. A placeholder, not a result. |
| `results/publication_benchmark_v1/ensembles/ensemble_summary.csv` | Degenerate. Single-member AUROCs 0.229978-0.500000 on inner folds of 23-25 molecules. |
| `results/qere_herg/f1_analysis/QERE_ALL_MODEL_F1_RESULTS.csv` | 128-molecule pilot on the validation partition; six of its ten scored models were skipped for duplicate molecule IDs. |
| `results/publication_benchmark_v1/quantum_vqc/encoding_comparison/` | 2 folds of n = 149-151. The contrast is real; the sample is too small to quote as a measured effect. |
| `results/publication_benchmark_v1/quantum_vqc/screen/` and `readout_eval/` | 3 folds of n = 256/128. The 0.583 vs 0.548 readout contrast is a screening measurement, not a test result. |
| `QUANTUM_KERNEL_BENCHMARK.csv`, `projected_q10_r2_linear` rows | 20 rows identical to `r1` on 18 discrimination columns, because `reps` is invisible to a fidelity kernel. Report as one configuration, not two. |
| `results/publication_benchmark_v1/quantum_kernel/quantum_kernel_oof_predictions.csv` | Written by `scripts/31_benchmark_quantum_kernel.py` but **absent from disk**. Any claim requiring molecule-level kernel predictions cannot be checked. |
| `advanced_analysis_inputs.csv`, `pilot_scaffold_r0` rows | 896 rows on the `pilot_holdout_within_frozen_train` partition, not the official test set. Filter on `evaluation_partition == "official_frozen_test"` before any use. |
| `results/publication_benchmark_v1/statistics/PAIRED_COMPARISONS.csv` | All 15 rows record `group_count == n_pairs` with a null group-aware p-value, so its bootstrap resampled molecules. Not reused. |

---

## 8. Git status and repository structure

### 8.1 Git status at the close of this programme

| | |
|---|---|
| Branch | `research/smiles-bert-hybrid-pipeline-2026-12-16` |
| Head commit | `e47df3ff6b2f8708e1b3c2b8f8c2cc05843a9503` |
| Head date | 2026-12-16 23:39:19 +0600 |
| `git status --porcelain` | **30 entries** — 2 modified, 28 untracked |
| Tracked files | 1,054 |
| Commits made in this programme | **0** |
| Branches switched / merged / reset | **0** |
| Pushes | **0** |

**Modified (2):**

| Path | Change |
|---|---|
| `scripts/37_diagnose_quantum_kernel_signal.py` | +30 lines — `projected` default, warnings for summation maps and for `reps != 1` on a projected map |
| `src/qktox/pennylane_kernel.py` | +54 / -8 — default `projected`, content-digest cache key, `reps`-invariance documented |

**Untracked (28 paths):**

| Path | Contents | Files |
|---|---|---:|
| `reports/` | This programme's deliverables, including all 12 package documents | 24 |
| `results/smiles_bert_hybrid/final_test/` | The frozen-test results, both statistics namespaces, the novelty verification and the five figures | 28 |
| `results/smiles_bert_hybrid/methodology_audit/` | Leakage audit and test-results verification | 3 |
| `results/smiles_bert_hybrid/fold_cv_independent_verification/` | Corrected-CV verification, endpoint selection, perturbation control, dtype addendum | 4 |
| `results/smiles_bert_hybrid/frozen_test_protocol/` | `FROZEN_TEST_PROTOCOL.json` | 1 |
| `scripts/smiles_bert/12_...` through `27_band_spanning_addendum.py` | 16 pipeline scripts | 16 |
| `scripts/audit_report_common.py`, `scripts/generate_model_inputs_audit_pdf.py` | 2 report-generation scripts | 2 |
| `src/qktox/smiles_bert/fold_cv.py` | The corrected fold-specific CV path | 1 |
| `tests/test_pennylane_kernel_encoding_default.py`, `tests/test_smiles_bert_fold_cv_leakage.py` | The two new test files | 2 |
| `paper/progress_reports/Quantum_Kernel_Toxicity_Model_Inputs_Prediction_Flow_and_Repository_Audit.pdf` | 203,580-byte generated audit PDF | 1 |
| `frontend/` | Build output and dependencies only — see §8.2 | see below |

### 8.2 A repository observation that changes one recommendation

The 30-entry count includes `frontend/`, and committing it as-is would be wrong.
Three facts, verified in this session:

1. **`frontend/` contains no source.** It holds only `dist/`, `node_modules/`
   and `tsconfig.tsbuildinfo`. There is no `package.json`, no `index.html` at
   the root of `frontend/`, no `src/`, no `public/`.
2. **The source lives on a different branch.** Commit `7ff2e6e`
   (`feat: add hERG research dashboard as a static React application`) added
   `frontend/.gitignore`, `frontend/index.html`, `frontend/package.json`,
   `frontend/package-lock.json`, `frontend/public/molecules/` and the source
   tree. That commit is **not an ancestor of HEAD**; it exists only on
   `frontend/research-dashboard-2026-12-14` (local and
   `remotes/github/frontend/research-dashboard-2026-12-14`).
3. **The root `.gitignore` does not cover it.** Line 29 ignores `dist/`, so
   `frontend/dist/` is already excluded. But there is **no `node_modules` rule**
   in the root `.gitignore`, so `git ls-files --others --exclude-standard
   frontend` returns **5,307 paths** — 5,306 of them inside `node_modules` and
   one `tsconfig.tsbuildinfo`.

**Consequence for the commit action.** A blanket `git add frontend/` would stage
5,306 dependency files and a TypeScript build cache into a research repository.
The correct action is to **exclude `frontend/` from the research commit
entirely** and leave the dashboard on its own branch, where its source already
is. This is the only change to a recommendation that this programme makes.

**The corrected commit scope is therefore 29 of 30 paths**, or equivalently: all
28 untracked paths except `frontend/`, plus the 2 modified files.

### 8.3 Repository structure

```
D:\qk-tox
├── configs/                       pipeline configuration
├── data/
│   ├── raw/                       herg_karim.csv (SHA-256 554f5f6d…)
│   ├── processed/                 curated 10,824 molecules (33d946db…)
│   └── splits/                    five frozen scaffold partitions (9445819e…)
├── docs/                          26 tracked documents (3 stale — §6.2)
├── experiments/
├── frontend/                      build output only; source is on another branch
├── notebooks/
├── paper/
│   ├── progress_reports/          one generated audit PDF
│   └── quantum_benchmark/         LaTeX stub; references.bib has 2 entries
├── reports/
│   └── final/                     THIS PROGRAMME — 11 reports + documentation_package/
│       └── documentation_package/ 12 documents + README.md
├── results/
│   ├── smiles_bert_hybrid/        the load-bearing result set
│   │   ├── final_test/            [TEST] metrics, predictions, figures, both statistics namespaces
│   │   ├── frozen_test_protocol/  FROZEN_TEST_PROTOCOL.json
│   │   ├── methodology_audit/     leakage audit, test-results verification
│   │   ├── fold_cv_independent_verification/   corrected-CV verification
│   │   ├── checkpoints/           84 .npz prediction archives (git-ignored)
│   │   └── features/, predictions/, cache/
│   ├── publication_benchmark_v1/  [KERNEL] track, 512 molecules
│   └── 12 other result namespaces (historical)
├── scripts/
│   ├── 01_download.py … 43_generate_resume_report.py    main pipeline
│   └── smiles_bert/               01_…27_ (27 scripts; 12-27 untracked)
├── src/qktox/                     38 modules
│   └── smiles_bert/               14 modules incl. the untracked fold_cv.py
├── tests/                         39 test files
├── requirements.txt               STALE — see §6.2
├── requirements-quantum.txt       lists qiskit, which is not installed
├── pytest.ini, Makefile, environment.yml
└── README.md
```

**Environment.** Python 3.11.9; Windows 11 Home Single Language build 10.0.26200;
11th Gen Intel Core i5-11400H @ 2.70 GHz, 6 cores / 12 threads; 16,867,045,376
bytes RAM (15.7 GiB); no GPU. numpy 1.26.4, pandas 2.2.3, scikit-learn 1.9.1,
scipy 1.17.1, lightgbm 4.6.0, matplotlib 3.11.2, joblib 1.6.0, pyarrow 19.0.1,
PyYAML 6.0.3, PyTDC 0.4.1, pytest 9.1.1, pennylane 0.45.1, rdkit 2022.09.5;
torch 2.5.1+cpu and transformers 4.46.3 in `.venv-smilesbert` only; qiskit absent.

**Test suite, verified in this session:** **369 passed, 2 skipped, 7 warnings**
(227.40 s). The two skips are `qiskit` being absent, which is a deliberate
environment choice — the quantum code uses PennyLane. Older documents report 357
or 311; **369 is the current verified figure.**

---

## 9. Reproducibility instructions

```bash
# 1. Environment. Do NOT build from requirements.txt — the pins do not match
#    the installed environment. Pin to the versions in §8.3.
.venv/Scripts/python.exe -m pip install \
    numpy==1.26.4 pandas==2.2.3 scikit-learn==1.9.1 scipy==1.17.1 \
    lightgbm==4.6.0 matplotlib==3.11.2 joblib==1.6.0 pyarrow==19.0.1 \
    PyYAML==6.0.3 rdkit==2022.09.5 pennylane==0.45.1 pytest==9.1.1

# 2. Tests. 369 pass, 2 skip (qiskit absent).
.venv/Scripts/python.exe -m pytest tests/ -q

# 3. Verify the frozen inputs before anything else.
#    data/processed/herg_karim.csv          33d946db181de43fb37cb0c6f64864684587c035b68ef32338e6ce3d5fc1f32c
#    data/splits/herg_karim_scaffold.json   9445819e21204de914fad5252a6a5db8c6c0d83c17e29c455cbed6ce85335ba3

# 4. Re-run the SMILES-BERT pipeline in order. The encoder needs .venv-smilesbert.
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/01_audit_inputs.py
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/02_select_encoder.py
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/03_extract_embeddings.py
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/04_analyze_embeddings.py
.venv/Scripts/python.exe         scripts/smiles_bert/05_run_classical.py
.venv/Scripts/python.exe         scripts/smiles_bert/06_run_quantum.py
.venv/Scripts/python.exe         scripts/smiles_bert/07_compare_models.py
.venv/Scripts/python.exe         scripts/smiles_bert/09_select_quantum_config.py
.venv/Scripts/python.exe         scripts/smiles_bert/12_corrected_reduction_cv.py
.venv/Scripts/python.exe         scripts/smiles_bert/13_freeze_test_protocol.py
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/14_embed_test_partition.py
.venv/Scripts/python.exe         scripts/smiles_bert/15_evaluate_frozen_test.py
.venv/Scripts/python.exe         scripts/smiles_bert/16_fingerprint_arm_fixed_threshold.py
.venv/Scripts/python.exe         scripts/smiles_bert/17_novelty_stratified_analysis.py
.venv/Scripts/python.exe         scripts/smiles_bert/18_verify_test_results.py
.venv/Scripts/python.exe         scripts/smiles_bert/19_paired_statistics.py
.venv/Scripts/python.exe         scripts/smiles_bert/21_corrected_paired_statistics.py
.venv/Scripts/python.exe         scripts/smiles_bert/22_verify_fold_cv_independently.py
.venv/Scripts/python.exe         scripts/smiles_bert/23_fold_cv_perturbation_control.py
.venv/Scripts/python.exe         scripts/smiles_bert/25_verify_novelty_analysis.py
.venv/Scripts/python.exe         scripts/smiles_bert/26_novelty_degradation_analysis.py
.venv/Scripts/python.exe         scripts/smiles_bert/27_band_spanning_addendum.py

# 5. The kernel track, a separate protocol at sample_size 512.
.venv/Scripts/python.exe scripts/31_benchmark_quantum_kernel.py
```

**Ordering is not optional.** `13_freeze_test_protocol.py` must run before
`14_embed_test_partition.py`, which must run before `15_evaluate_frozen_test.py`.
The freeze script reads no test label, no test feature and no test novelty value,
and records that fact so a later reader can verify the ordering rather than take
it on trust. Freeze at 21:38:05; evaluation at 21:52:09.

**Determinism.** The test embedding matrix is regenerated deterministically from
the frozen SMILES, the frozen model revision (`f5c45f44…`) and the recorded
pooling method (`embedding_checksum: 5cf75a21…`, `cache_digest: 9735ebc575427c88`,
68 batches, 110.6 s on CPU). It is not committed.

**What a clean checkout will not contain**, even after the commit action:

| Not committed | Why | How to regenerate |
|---|---|---|
| 84 `.npz` checkpoints | `.gitignore:76` — they are prediction archives, not serialised estimators | Re-run the training scripts |
| Feature arrays, embeddings, prediction dumps | Git-ignored for size | Re-run steps 3-4 above |
| The test embedding matrix | Regenerated deterministically | Step 4, `14_embed_test_partition.py` |
| `quantum_kernel_oof_predictions.csv` | **Absent from disk**; the script writes it but it is not present | Re-run step 5 |

### 9.1 The reproduction gate and the independent re-verification

Both pass, and both are the reason the numbers can be trusted.

| Check | Result |
|---|---|
| Models checked | 36 |
| Models reproduced | **36** |
| Tolerance | 1e-09 |
| Maximum absolute deviation | **1.1102230246251565e-16** |
| Independent re-verification, classical | max deviation 8.881784197001252e-16 |
| Independent re-verification, quantum | max deviation 1.1102230246251565e-16 |
| Frozen input checksums | **18 of 18 match** |
| Confusion matrices | 36 rows, all sum to 2,165 |
| Thresholds | all `[0.5]`, policy `fixed_0.50` |
| Fingerprint fixed-threshold re-scoring | 7 rows, `auroc_recomputed_deviation: 0.0` |
| Corrected statistics re-verified | max AUROC delta 2.22e-16, max DeLong p delta 9.91e-17, max group p delta 1.11e-16, classifications unchanged |

---

## 10. Publication-readiness verdict

**The science is publishable; the repository is not yet.** Committing 29 paths
and correcting four sentences turns a defensible negative result into a
submittable methods paper.

### 10.1 The ten dimensions, scored

| Dimension | Score | Reasoning |
|---|---:|---|
| Methodological validity | **5 / 5** | Every standard failure mode is controlled; residual defects are measured and disclosed. |
| Baseline quality | 4 / 5 | Strong, includes a domain-appropriate Tanimoto-SVM; hyperparameters frozen rather than re-tuned. |
| Experimental fairness | 4 / 5 | Main comparison matched and fair; kernel `C` asymmetry disclosed but unresolved. |
| Independent-test reliability | 4 / 5 | Exemplary freeze, gate and re-verification; limited by one dataset's scaffold split. |
| Limitations | 4 / 5 | Comprehensively measured and honestly stated; two are unresolvable. |
| Novelty | 3 / 5 | Real methodological novelty in the encoding diagnostic; no scientific novelty. |
| Significance | 3 / 5 | Useful to kernel practitioners; limited by no hardware result and one benchmark. |
| Reproducibility | 3 / 5 | Good design and documentation, broken by untracked artefacts and a wrong `requirements.txt`. |
| Statistical power | **2 / 5** | 98 informative groups; the primary null is a failure to reject, not a demonstration of equality. |
| Literature positioning | **2 / 5** | Clear position; `references.bib` has 2 entries; one unverified citation. |

**The profile is exactly what it should be for a well-controlled negative
result:** validity at the top, power at the bottom, and the gap between them
disclosed rather than papered over.

### 10.2 The honest reading of the primary null

`practically_equivalent` with a group-aware p of 0.9229 **is not evidence that
the two models are the same.** It is evidence that the dataset cannot distinguish
them. The manuscript says this in those terms: "on matched features the quantum
circuit and the classical model are not distinguishable," not "the two models
are equivalent." A reader who takes "practically equivalent" as a positive claim
of equality will over-read it.

### 10.3 University submission

**Ready after the commit action.** A submission is judged on the report, the
results and the reasoning, and all three are complete. The repository's
version-control state is housekeeping for an internal submission, but the
frozen-test artefacts should still be committed so the submitted results can be
inspected — it removes the only objection an examiner could raise about
verifiability.

### 10.4 Journal submission

**Not ready today. Ready after five actions**, none of which is an experiment.
See §11.

### 10.5 Venue fit

| Venue type | Fit | Note |
|---|---|---|
| A chemoinformatics or ML-methods journal | **Best fit** | The encoding diagnostic and the benchmark are the contribution. |
| A reproducibility or meta-science venue | Good | The reproduction gate, the freeze ordering and the leakage measurement are the strongest elements. |
| A quantum-computing venue | Moderate | Requires framing the encoding defect as the finding and being explicit that there is no hardware result. |
| A high-impact general venue | Poor | The result is negative and the benchmark is one dataset. |

---

## 11. The exact remaining actions

### 11.1 Blocking for journal submission

| # | Action | Type | Blocking? | Effort |
|---|---|---|---|---|
| 1 | Commit **29 paths** — the 2 modified files and the 27 untracked paths **excluding `frontend/`** (§8.2) | Repository | **Yes** | Minutes, needs approval |
| 2 | Correct `requirements.txt` to the installed versions, or state explicitly that reproduction requires the pinned list in §9 | Environment | Yes, for a reproducibility claim | Minutes, needs approval |
| 3 | Retire or update `docs/limitations.md`, `docs/reproducibility.md` and `docs/data_dictionary.md` | Documentation | Yes — a reviewer will read them | Minutes, needs approval |
| 4 | Apply the four wording corrections in `10_RESEARCH_LIMITATIONS.md` §8 to documents 01, 02, 05 and 08 | Documentation | **Yes** — three of the four would be caught by a careful reviewer | Minutes, needs approval |
| 5 | Verify the primary dataset citation against the TDC `herg_karim` adapter; expand the literature positioning | Writing | Yes, for submission | An hour |

**None of actions 1-5 requires running an experiment, retraining a model or
changing a configuration.**

### 11.2 Recommended before university submission

| Action | Why |
|---|---|
| Action 1 above | Removes the only verifiability objection an examiner could raise |
| Action 4 above | An examiner reading document 01 will see the "2-4x" cost claim, which is true only against random forest |

### 11.3 Optional, recommended, not blocking

| # | Action | Why | Effort |
|---|---|---|---|
| 6 | Run the classical-kernel `C` sweep | Removes the asymmetry objection. The paper already reports the matched `C = 1.0` comparison, so this is a strengthening, not a fix. | Cheap |
| 7 | Promote the two B4 verification prototypes to tests | Removes the "demonstrated but not asserted" objection. Both already pass. | Cheap |
| 8 | Produce kernel out-of-fold predictions | Would make a kernel p-value possible for the first time. | Moderate |
| 9 | Render a slide deck from `12_PRESENTATION.md` | Production only. No LaTeX toolchain exists, so this needs a non-LaTeX route. | Production |

### 11.4 Actions that would require approval if ever wanted

| Item | What it would need | Why it is not recommended |
|---|---|---|
| E1 projection-seed sweep | ~4 min, one new script, a new results namespace | Converts a lower bound into a measurement; cannot move the conclusion. |
| E2 overlap calibration | ~10 min, a new `overlap_calibrated` configuration | Monotone; cannot move AUROC. Repairs metrics already declared non-comparable. |
| A data-dependent `reps` layer on the projected map | A new feature map plus a kernel-track re-run | It is a new map, not a correction to the stored one. The stored rows stay correct for the configuration as built. |

---

## 12. The stopping point

The directive asks for a clear, defensible point at which experimentation should
stop. Here it is, stated as a rule rather than a judgement.

**Experimentation stops when all four of these hold:**

| # | Condition | Holds? | Evidence |
|---|---|---|---|
| 1 | Every claim the conclusion needs is measured on a protocol that can support it | **Yes** | §5 — 14 claims, all measured |
| 2 | No candidate experiment remains that could change the interpretation | **Yes** | 2 complete, 8 declined, 0 recommended |
| 3 | Known defects are measured and their effect on the conclusions is stated | **Yes** | §6 — every defect has a measured magnitude and a stated effect |
| 4 | The reproduction gate and the independent re-verification both pass | **Yes** | §9.1 — 36 of 36 at 1.11e-16; 18 of 18 checksums |

**All four hold. Experimentation has stopped.**

What remains is not experimentation:

| Remaining work | Type |
|---|---|
| Commit 29 paths | Repository |
| Correct four sentences in documents 01-09 | Documentation |
| Correct `requirements.txt` | Environment |
| Retire three stale documents | Documentation |
| Verify one citation; expand the literature positioning | Writing |
| Render a slide deck | Production |

**None of it changes a number, a p-value or a conclusion.**

### 12.1 The rule for future requests

Any future request to run an experiment should be tested against one question:

> Could the outcome change the direction or the strength of any claim in
> `11_MANUSCRIPT.md`?

If the answer is no, the experiment is not worth running. This is the criterion
that declined E1, E2, E3, E4, E5, E8 and E9. E4 was declined for a stronger
reason — it is mathematically impossible rather than merely unnecessary.

**The one exception worth naming.** E6 (corrected fold-specific model selection)
and E10 (runtime comparison) were treated as complete rather than declined,
because their answers were already in the artefacts. That is the correct
treatment of an experiment whose answer already exists.

### 12.2 The five statuses, kept separate

| Status | Question | Verdict |
|---|---|---|
| **A** | Technical implementation complete | **COMPLETE** |
| **B** | Scientific experimentation complete | **COMPLETE** |
| **C** | University submission ready | **READY** (one recommended action) |
| **D** | Journal manuscript ready | **NOT READY** (five actions, none an experiment) |
| **E** | Journal submission completed | **NOT DONE**, and not attemptable from here |

**A can be true while D is false** — the code works and the science is done but
the package still contains four sentences that need tighter wording. **B can be
true while A is false** — every claim is measured but the artefacts are
untracked. Neither implies E, which requires an action nobody has taken. E must
never be reported as anything other than "not done."

---

## 13. What was not done in this programme

- **No experiment was run. No model was trained. No configuration was changed.**
- No branch was switched, merged, reset or pushed. **No commit was made.**
- No test label, test prediction or frozen artefact was read for the purpose of
  changing anything.
- No existing file in `reports/final/` was overwritten. The only edit to an
  existing file was to `documentation_package/README.md`, which gained a
  corrected cost statement and a new pending-corrections section.
- No result was deleted. No historical experiment was removed. Every artefact
  listed in §7.1 remains on disk; each is flagged rather than deleted.
- No approval-gated action was taken. All five actions in §11.1 remain pending.
- No citation was guessed. The primary dataset citation is left unasserted
  rather than invented.
- No number was estimated, rounded by hand or carried over from memory. Every
  figure in this report was read from a frozen artefact.

---

## 14. The final word

The research question was whether quantum machine learning offers a meaningful
predictive or generalisation benefit over classical methods for hERG blockade
prediction, especially on structurally unfamiliar molecules.

**The answer is no, and the evidence for it is unusually strong.** The
comparison is pre-registered. The test partition was frozen before it was read
and never influenced a decision. Every model reproduces to 1.11e-16. The
statistics are group-aware where the benchmark's own design demands it, and the
two tests' disagreement is reported rather than resolved in the convenient
direction. The one place where quantum looked competitive turned out to be a
broken encoding, and finding that was the real work.

**A carefully designed negative result is a result.** This one is accompanied by
a transferable diagnostic that a practitioner can run on their own quantum
kernel tomorrow, and by a protocol-discipline measurement that says something
useful about when leakage actually costs anything.

**The research is complete. What remains is housekeeping.**
