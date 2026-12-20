# Presentation and Defence Material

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

**How to use this document.** It is slide-by-slide material for a viva,
supervisor meeting or conference talk. Each slide gives the on-slide content,
the speaker note, the artefact the number comes from, and — in the "If asked"
column — the answer to the question an examiner is most likely to ask. The final
section is a bank of anticipated questions with answers drawn only from verified
artefacts.

**Figures available.** Five figures exist in
`results/smiles_bert_hybrid/final_test/figures/`, written by
`scripts/smiles_bert/20_generate_figures.py` at
`2026-12-16T22:26:23.417100+00:00`, each drawn from a file verified in the same
session:

| File | Use on slide |
|---|---|
| `18_all_models_test_auroc.png` | Slide 8 — the full 36-model test result |
| `17_matched_quantum_versus_classical.png` | Slide 9 — the matched comparison |
| `19_paired_difference_forest.png` | Slide 11 — the 31 paired differences |
| `15_novelty_band_auroc_by_arm.png` | Slide 13 — per-band AUROC by arm |
| `16_familiar_versus_novel.png` | Slide 14 — the base-effect demonstration |

---

## Slide 1 — Title

**On slide.**

> **Quantum machine learning for hERG potassium-channel blockade prediction on
> a scaffold-split benchmark**
>
> A pre-registered negative result, and a silent encoding defect
>
> Tushar Abdullah — 2026-12-17

**Speaker note.** One sentence: "I asked whether quantum machine learning helps
predict hERG blockade, especially on unfamiliar chemistry. The answer is no,
and the most useful thing I found was a bug in my own encoding."

---

## Slide 2 — The question

**On slide.**

> Do quantum machine-learning approaches offer a meaningful predictive or
> generalisation benefit over classical machine-learning methods for hERG
> potassium-channel blocking prediction, especially on structurally unfamiliar
> molecules?

**Speaker note.** hERG blockade is the most common cause of drug-induced
cardiotoxicity and of post-marketing withdrawal. The pore binds a wide range of
structurally diverse lipophilic amines, which is why it is hard to predict. The
*generalisation* half of the question matters more than the *predictive* half:
anyone can fit hERG on a random split; the useful question is whether the model
survives contact with new scaffolds.

**If asked: "Why is this a fair question to ask about quantum?"**
A fidelity kernel `K(x,x') = |<psi(x)|psi(x')>|^2` is a genuinely different
similarity measure from Tanimoto or RBF. If the state encodes structure
faithfully, it could in principle express a similarity no classical kernel does.
That is a specific, testable claim — not a fashionable one.

---

## Slide 3 — The answer

**On slide.**

| | Test AUROC |
|---|---:|
| Best classical (fingerprint) | **0.866160** |
| Best classical (frozen ChemBERTa) | 0.786378 |
| Best quantum circuit | 0.688789 |
| Matched 4-d comparison, classical vs quantum | 0.685541 vs 0.688789 |
| Difference | **-0.003248**, practically equivalent |
| Group-aware p | 0.9229 |
| Cost | quantum 1.5x - 1,280x classical, estimator-dependent |

> No measurable predictive or generalisation benefit. Every circuit ran on a
> classical simulator.

**Speaker note.** Lead with the null. It is pre-registered, measured on a test
set the quantum arm never influenced, and reproduced to 1.11e-16.

**If asked: "Isn't a negative result a failed project?"**
The strongest version of this work is not "we tried quantum and it did not
work." It is: we built a benchmark that is hard to game, found that a quantum
kernel's apparent failure was an encoding defect, fixed it, showed the corrected
kernel becomes *competitive* with classical kernels, and then showed that
competitiveness is not superiority. That is a methods paper a reader can use,
because the encoding diagnostic transfers to their problem.

---

## Slide 4 — The benchmark

**On slide.**

| Property | Value |
|---|---:|
| Curated molecules | 10,824 |
| Positives / negatives | 5,342 / 5,482 (49.35%) |
| Bemis-Murcko scaffolds | 5,784 |
| Singleton scaffolds | 4,249 |
| Largest scaffold group | 100 |
| Acyclic (no scaffold) | 17 |
| Primary partition | 7,790 train / 869 val / **2,165 test** |

**Speaker note.** Five frozen scaffold partitions exist. They are five views of
one benchmark, not five replicates — pairwise training Jaccard 0.5533-0.5719.
Every across-partition number in this work is partition stability, never a
standard error.

**If asked: "What concentration threshold defines a blocker?"**
I cannot tell you from this repository. The raw table has three columns —
`Drug_ID`, `Drug`, `Y` — and no activity value, unit or assay metadata. The
commonly cited threshold is not recorded anywhere here. I report the label as
distributed and make no potency claim.

---

## Slide 5 — Why scaffold splitting

**On slide.**

- Molecules sharing a scaffold share a core.
- Analogues in a series differ by small substituents.
- A random split leaks the answer through the scaffold.
- Every test molecule's core is **absent from training**.
- Every CV fold, bootstrap resample and statistical test groups on
  **scaffold groups, not molecules**.

**Speaker note.** The last line is the discipline that makes the group-aware
statistic the honest one. Molecules within a group are not independent
observations, so resampling molecules overstates the effective sample size.

**If asked: "Does scaffold splitting make the benchmark artificially hard?"**
It makes it representative of the real problem. A model is used on chemistry a
project has not made yet. Random-split performance on hERG is memorisation of a
series, not a generalisation estimate.

---

## Slide 6 — The three arms

**On slide.**

| Arm | Representation | Models |
|---|---|---:|
| Fingerprint | ECFP4 (2,048 bits, radius 2, chirality-aware) + 14 RDKit 2D | 7 |
| SMILES-BERT classical | Frozen ChemBERTa-100M CLS, 768-d, + 5 reduced views | 24 |
| Quantum | 4 qubits, 2 layers, `multi_projected`, 4 projections/qubit | 12 |
| **Total on test** | | **43** |

**Speaker note.** The encoder is ChemBERTa-100M-MLM at revision `f5c45f44…`,
CLS pooling, 768 dimensions, **frozen throughout and never fine-tuned**. It was
selected on training-side scaffold-grouped CV only. The quantum arm consumes a
4- or 8-dimensional reduced view of the *same* embedding, because a 4-qubit
circuit holds 16 amplitudes.

**If asked: "Why is the comparison matched on representation?"**
Comparing a quantum circuit on 4 dimensions against a classical model on 768
would not measure quantum versus classical; it would measure information loss.
Every quantum-versus-classical comparison here uses the identical matrix and the
identical training-fitted projection. The one unmatched family is reported
separately and labelled `matched: no`.

**If asked: "Why did you pick CLS pooling when mean pooling scored higher?"**
Two reasons, and the second is the binding one. In the selection run, the
highest-scoring configuration was ChemBERTa-77M with mean pooling — and it is
ineligible because its licence is undeclared and its pretraining corpus
undocumented. The licence filter is applied before the ranking, so provenance
decided it, not the score. A later full-cohort re-check did find mean pooling
higher (0.7437 vs 0.7208), but changing pooling would invalidate every stored
embedding, so CLS was retained and this is recorded as an inherited defect in the
freeze.

---

## Slide 7 — The protocol discipline

**On slide.**

| Step | Reads |
|---|---|
| 1. `13_freeze_test_protocol.py` | Training-side artefacts only. No test label, feature or novelty value. |
| 2. `14_embed_test_partition.py` | Frozen SMILES, frozen encoder revision, recorded pooling. No label. |
| 3. `15_evaluate_frozen_test.py` | Test labels **for scoring only**, after every model is fitted. |

| Check | Result |
|---|---|
| Freeze recorded no test read | `test_partition_loaded`, `test_labels_loaded`, `test_features_loaded`, `test_novelty_loaded` all false |
| Reproduction gate | 36 checked, **36 reproduced**, max deviation 1.11e-16 |
| Frozen input checksums | 18 of 18 match |
| Threshold | fixed 0.50, every model, every arm |
| `test_used_for_selection` / `_tuning` / `_threshold` | false / false / false |

**Speaker note.** The ordering is verifiable rather than trusted, because the
freeze script records what it did not read. The freeze was written at
`2026-12-16T21:38:05Z`, the evaluation fourteen minutes later.

**If asked: "How do I know you did not look at the test set?"**
Three independent records. The freeze artefact records that it read no test
quantity. The test manifest records that no test quantity participated in
selection, tuning or threshold. And independent re-verification re-derived every
metric from the saved molecule-level predictions and matched to 8.88e-16
(classical) and 1.11e-16 (quantum).

---

## Slide 8 — [TEST] The full result

**On slide.** Figure `18_all_models_test_auroc.png`.

| Arm | Best model | AUROC | AUPRC | MCC | Brier |
|---|---|---:|---:|---:|---:|
| fingerprint | `random_forest_combined` | **0.866160** | 0.859850 | 0.571761 | 0.154658 |
| SMILES-BERT classical | `mlp` on `cls_768d` | **0.786378** | 0.766647 | 0.414490 | 0.209056 |
| SMILES-BERT quantum | `sigmoid` s20261203 on `anova_4d` | **0.688789** | 0.650085 | 0.287557 | 0.223881 |

**Speaker note.** Combined fingerprint-plus-descriptor is strongest; fingerprints
alone follow closely; descriptors alone are substantially weaker. That is the
expected ordering for hERG, where the pocket recognises specific substructures.
A frozen pretrained SMILES encoder does not beat a substructure fingerprint here
— 0.786378 against 0.866160.

**If asked: "Is the 0.080 fingerprint-over-embedding gap real?"**
Yes. `cls_768d lightgbm` against `random_forest_combined` gives A-B = -0.087719,
DeLong Holm p = 1.309e-22, group-aware p = 0.00023. Significant on both tests.

---

## Slide 9 — [TEST] The matched comparison

**On slide.** Figure `17_matched_quantum_versus_classical.png`.

| `anova_4d` | AUROC |
|---|---:|
| Classical logistic regression | 0.685541 |
| Classical MLP | 0.686826 |
| Classical random forest | 0.665990 |
| Classical LightGBM | 0.662908 |
| **Quantum sigmoid s20261203** | **0.688789** |

| Pre-registered primary comparison | |
|---|---|
| A - B | **-0.003248** |
| Scaffold-grouped bootstrap 95% CI | [-0.0076, +0.0009] |
| DeLong p (Holm) | 0.0578 — not significant |
| Group-aware p | 0.9229 — not significant |
| Equivalence bound | \|d\| < 0.01 |
| Classification | **practically_equivalent** |

**Speaker note.** Both endpoints were chosen on training-side out-of-fold
evidence before the test partition was opened. The quantum point estimate is
0.001963 *above* the best classical model on `anova_4d`, and that difference is
inside the equivalence bound and classified as practically equivalent. On
`anova_8d` the sign reverses: best classical 0.695800 minus best quantum
0.673913 = +0.021887.

**If asked: "So the quantum model won on `anova_4d`?"**
It has a higher point estimate by 0.001963. That is inside the pre-registered
|d| < 0.01 equivalence bound, the DeLong p is 0.827 for that pair, and the
group-aware p is 0.172. The honest statement is that it never beats the best
classical model by a statistically significant or practically meaningful margin —
not that it never beats it at all.

---

## Slide 10 — [TEST] Why the two tests disagree

**On slide.**

| Outcome | Count of 31 |
|---|---:|
| DeLong-significant after Holm | 16 |
| Group-aware p < 0.05 | 5 |
| Significant by both | 5 |
| DeLong-significant but group-aware null | 11 |
| Non-significant by both | 15 |

| | |
|---|---:|
| Molecules | 2,165 |
| Scaffold groups | 1,186 |
| Bootstrap groups | 1,182 |
| **Groups with >=2 members and both classes** | **98** |

**Speaker note.** The disagreement is structural, not a defect. DeLong treats
2,165 molecules as independent; the group-aware test resamples scaffold groups
and finds only 98 carry enough information to contribute a paired difference.
When the effective number of independent units is 98, a 0.028 difference is not
surprising: `anova_4d LR` vs `anova_4d overlap s20261201` gives DeLong Holm
p = 2.627e-03 and group p = 0.55999.

**If asked: "Which column should I believe?"**
Both are reported and neither is suppressed. If you want the molecule-level
answer, read DeLong. If you want the chemically honest answer for a
scaffold-split benchmark, read the group-aware column. Every quantum-versus-
classical matched comparison is DeLong-significant-or-null and group-aware null,
so the conclusion does not depend on which you pick — but a paper quoting only
DeLong would overstate the quantum result.

---

## Slide 11 — [TEST] The paired differences

**On slide.** Figure `19_paired_difference_forest.png`.

| Family | Matched | n | Classification breakdown |
|---|---|---:|---|
| `primary_matched` | yes | 2 | 1 practically equivalent, 1 inconclusive |
| `secondary_matched` | yes | 12 | 7 significant (all classical-favouring), 2 practically equivalent, 3 inconclusive |
| `all_classical_baselines` | yes | 8 | 3 significant, 2 practically equivalent, 3 inconclusive; 1 survives Holm |
| `unmatched_reference` | **no** | 2 | 2 significant, mean 0.097090 |
| `fingerprint_vs_smiles_bert` | no | 7 | 6 significant, all fingerprint-favouring |

**Speaker note.** Holm correction is applied **within family only**, never across
families. No matched comparison is significant in the quantum arm's favour.

**If asked: "The unmatched family is significant against quantum — is that the
result?"**
No. That family compares the unreduced 768-dimensional classical model against
a quantum circuit on 4 dimensions. It measures information loss, not the
method. It is reported because it is in the table, and labelled `matched: no` so
nobody mistakes it for the headline.

---

## Slide 12 — [KERNEL] The quantum kernel track

**On slide.**

| Feature map | Mean AUROC over 5 partitions, C = 1.0 |
|---|---:|
| `projected_q10_r1_linear` | 0.7166 |
| `projected_q12_r1_linear` | 0.7157 |
| `projected_q8_r1_linear` | 0.6876 |
| **classical `rbf`** | 0.7143 |
| **classical `tanimoto`** | 0.7142 |
| 8 summation maps | 0.4780 - 0.5200 (chance) |

| Selection | Delta vs best classical |
|---|---:|
| Fixed map, best of four at C = 1.0 | +0.002287 |
| **Per-partition best map** | **+0.006389** |
| Each map at its own best C (asymmetric) | +0.011281 |

**Speaker note.** Three selections from the same 250-row table give three
answers. The +0.006389 headline requires picking a different map on each
partition after seeing that partition's result, so a fixed configuration cannot
reproduce it. The fixed-map deltas are +0.000662 (q10), -0.000219 (q12) and
-0.028331 (q8).

**If asked: "Is +0.0064 a quantum advantage?"**
No, for four reasons. It is smaller than the same fixed map's across-partition
range — `projected_q10_r1_linear` spans 0.700817 to 0.729018, a 0.028 range,
four times the margin. The quantum side received four `C` values while the
classical side received one. It is a 512-molecule subsample, not the 2,165-
molecule test set. And there is no p-value: the kernel track stores aggregate
metrics, not per-molecule predictions, so no DeLong or bootstrap can be run on
it.

**If asked: "Why is it only 512 molecules?"**
Because building 12 quantum kernel matrices costs 412.93-720.88 seconds per
partition on six CPU cores with no GPU, and most of that is spent on the eight
defective summation maps (69.39-79.90 s each) rather than the four that work
(6.40-9.79 s each).

---

## Slide 13 — [KERNEL] The encoding defect

**On slide.**

| Partition | Map | Qubits | Pearson r vs Tanimoto | SVM: quantum | SVM: random control |
|---|---|---:|---:|---:|---:|
| r0 | `hamming` | 8 | **0.0432** | 0.4978 | 0.5917 |
| r0 | `projected` | 10 | **0.9179** | 0.7707 | 0.5237 |
| r0 | `projected` | 12 | 0.1199 | 0.3979 | 0.3787 |
| r0 | `projected` | 16 | 0.0732 | 0.6420 | **0.6982** |
| r0 | `projected` | 8 | 0.7992 | 0.7530 | 0.5562 |

**Speaker note.** The original map summed the features belonging to each qubit
into one rotation angle. On a 2,048-bit fingerprint over 8 qubits, that collapses
2,048 binary values into 8 angles: the only surviving information is *how many*
bits are set in each block, not *which* bits. Two molecules differing in a single
bit position produced a fidelity of 1.0 to floating-point noise.

**The failure is silent.** Every one of the 60 diagnostic rows has symmetry error
exactly 0.0, diagonal mean exactly 1.0, and a centred minimum eigenvalue at
-1e-13 to -1e-15 — a valid positive semi-definite kernel. The SVM trains. The
AUROC comes back near chance. Nothing says "your encoding discarded 2,048 of
2,048 bits."

**If asked: "What is the diagnostic, precisely?"**
Correlate the quantum kernel matrix's off-diagonal entries against the Tanimoto
similarity matrix's. If the correlation is near zero, the encoding is not
carrying molecular information regardless of what the downstream AUROC says. It
costs one matrix product and it should be run before anything else is trusted.

**If asked: "Does the fix always work?"**
No, and this matters. The projected encoding restores Tanimoto-level similarity
at 8 and 10 qubits (Pearson 0.7992 and 0.9179) and not at 12 and 16 (0.1199 and
0.0732). At 16 qubits the random control scores *higher* than the quantum map.
The property is configuration-specific and must never be stated without the qubit
count.

**If asked: "Why does `reps` have no effect?"**
For a state `|psi(x,theta)> = W(theta) E(x) |0>`, the fidelity
`|<W psi|W psi'>|^2 = |<psi|psi'>|^2` because the extra layers are
input-independent and therefore unitary. Measured: states differ by 0.296
between reps 1 and 2, Gram matrices by 6.7e-16, kernel matrices by 1.3e-15. The
`hamming` map moves by 0.0727 under the same change, so the measurement can
detect a real difference — the invariance is map-specific. `projected_q10_r1` and
`projected_q10_r2` are the same experiment run twice.

---

## Slide 14 — [TEST] Novelty, and the base effect

**On slide.** Figures `15_novelty_band_auroc_by_arm.png` and
`16_familiar_versus_novel.png`.

| Band | n | Positive rate |
|---|---:|---:|
| familiar | 1,416 | 0.5014 |
| intermediate | 458 | 0.5153 |
| **novel** | **291** | 0.3265 |

| Arm (best model) | Familiar | Novel | Degradation |
|---|---:|---:|---:|
| Fingerprint `random_forest_combined` | 0.883804 | 0.753142 | 0.130662 |
| SMILES-BERT `cls_768d` MLP | 0.798335 | 0.703826 | 0.094509 |
| Quantum `anova_4d` sigmoid s20261203 | 0.699497 | 0.654082 | 0.045415 |

**Speaker note.** 41 of 43 models degrade. The quantum arm degrades *least* —
and that is a base effect, not robustness. A model scoring 0.6995 on familiar
molecules has less room to fall than one scoring 0.8838. **The quantum arm is
worse in both bands.** Any presentation of the degradation column without the
base column is misleading, and this is the most misreadable number in the
repository.

**If asked: "Can you say quantum is more robust on novel chemistry?"**
No. It is uniformly weaker. The smaller drop is arithmetic, not chemistry.

**If asked: "Do SMILES-BERT representations degrade differently from
fingerprints?"**
This dataset cannot answer that. All 13 difference-in-differences comparisons
are inconclusive; every interval spans zero, with widths from 0.022539 to
0.163992. The largest effect, `cls_768d` LightGBM vs `random_forest_combined` at
-0.056761 with CI [-0.116363, +0.000147], still spans zero.

**If asked: "What can you say about novelty, then?"**
One strong thing: the fingerprint arm has molecule-level predictions and novelty
bands on all five partitions, and **35 of 35 model x partition cells show
positive degradation**, from 0.0486 to 0.2142. Performance degrades on
structurally unfamiliar molecules; that is robust. The *magnitude* differences
between arms are not resolvable.

---

## Slide 15 — [CV] The leakage correction

**On slide.**

| Representation | Recorded mean | Corrected mean | Shift |
|---|---:|---:|---:|
| `pca_4d` | 0.657342 | 0.657399 | +0.000056 |
| `pca_8d` | 0.670499 | 0.668765 | -0.001734 |
| `anova_4d` | 0.662748 | 0.654976 | **-0.007772** |
| `anova_8d` | 0.669129 | 0.663829 | -0.005300 |
| `pca_16d` | 0.680913 | 0.680946 | +0.000033 |

| | |
|---|---|
| Best representation before | `pca_16d` |
| Best representation after | `pca_16d` |
| Every representation optimistic under recorded protocol | **false** |
| Independent verification | 11 of 11 verdict booleans true, max delta 0.0 |

**Speaker note.** The original protocol fitted scaler, PCA and ANOVA on the full
training set before splitting into folds. The corrected protocol fits them inside
each training fold. The leak was real and worth up to 0.0078 AUROC. Correcting it
changed **no selection** on any of five representations — only the bottom of the
ranking swapped.

**If asked: "Does this invalidate your earlier results?"**
No, and I measured rather than assumed. The corrected protocol is the one that
should be cited, and it is what the independent verification reproduces. But the
correction changed nothing a decision rested on, so no conclusion moved. The
PCA rows were in fact slightly *pessimistic* under the recorded protocol.

**If asked: "Why did ANOVA move most?"**
Because its feature selection is unstable. `anova_4d` used 7 distinct indices
across 3 folds with only index 194 common to all three; pairwise Jaccard min
0.142857. `anova_8d` used 12 distinct indices with 5 common; min Jaccard
0.454545. A selection that changes almost entirely between folds cannot have its
leakage cost bounded in advance.

---

## Slide 16 — Cost

**On slide.**

| Model | Fit seconds |
|---|---:|
| VQC, sigmoid | 12.17 - 17.32 |
| VQC, overlap | 7.67 - 19.17 |
| Classical logistic regression (reduced) | 0.011 - 0.015 |
| Classical LightGBM (reduced) | 0.21 - 0.76 |
| Classical MLP (reduced) | 1.51 - 2.55 |
| Classical random forest (reduced) | 4.71 - 8.28 |

| Quantum / classical fit ratio | Range |
|---|---|
| vs logistic regression | 572 - 1,280x |
| vs LightGBM | 18 - 90x |
| vs MLP | 4 - 12x |
| vs random forest | 1.5 - 3.5x |

**Speaker note.** There is no single quantum-to-classical cost ratio. It depends
entirely on which classical estimator is the reference: 1.5x against random
forest, 1,280x against logistic regression. The commonly quoted "2-4x" holds only
against random forest.

**If asked: "Where is the kernel cost?"**
In the build, not the fit. 412.93-720.88 s per partition to construct 12 kernel
matrices, against 23.83 s (rbf) and 5.60 s (tanimoto) of SVM fitting summed over
five folds. Most of the build time is spent on the eight defective summation
maps.

---

## Slide 17 — What this work establishes

**On slide.**

1. A strong, reproducible classical baseline: 0.866160 AUROC on 2,165 held-out
   molecules, fixed threshold, reproduction gate at 1.11e-16.
2. A pre-registered null on matched features: quantum and classical practically
   equivalent, group-aware test cannot separate them.
3. A quantum kernel that is competitive once correctly encoded, plus the
   diagnostic that tells you whether your encoding is working.
4. A leakage defect that was real, measured, and harmless to the conclusion.
5. A novelty finding that is large, universal and honestly bounded.

**Speaker note.** The third item is the transferable one. The diagnostic costs
one matrix product and applies to any quantum kernel built on molecular
fingerprints.

---

## Slide 18 — What this work does not establish

**On slide.**

1. No quantum advantage, on any protocol, in any sense.
2. No claim that quantum generalises better to unfamiliar chemistry.
3. No hardware quantum result — every circuit ran on a simulator, no GPU.
4. No fine-tuned-encoder result — ChemBERTa is frozen throughout.
5. No external validation — the external set overlaps the benchmark at 74.68%;
   only the audit is complete.
6. No potency claim — the label is binary and its threshold is unverifiable.
7. No resolution in the novel band below about 0.10 AUROC.
8. No kernel p-value — no per-molecule kernel predictions exist.

**Speaker note.** Do not soften these. Stating them plainly is what makes the
positive claims credible.

**If asked: "What about the external set?"**
553 molecules, 371 positive / 182 negative. Overlap with the benchmark: 52.98%
by exact InChIKey, 74.68% by exact-or-parent, 87.34% at any identity level,
leaving 70 genuinely independent molecules (23 positive / 47 negative) with 82
label conflicts among the overlapping ones. Between 67 and 93 external molecules
sit inside each partition's frozen test set. An unstratified external score would
mostly re-score the test set, so I report the audit and defer stratified scoring.

---

## Slide 19 — The one sentence

**On slide.**

> A correctly encoded quantum kernel on hERG fingerprints is competitive with
> classical kernels and no better; the interesting part was finding out that the
> encoding, not the quantum mechanics, was what was broken.

**Speaker note.** Close on this. It is the honest version of the whole project.

---

## Slide 20 — Reproducibility

**On slide.**

| Item | Value |
|---|---|
| Python | 3.11.9 |
| CPU | 11th Gen Intel Core i5-11400H, 6 cores / 12 threads |
| GPU | none |
| numpy / pandas / RDKit / PennyLane | 1.26.4 / 2.2.3 / 2022.09.5 / 0.45.1 |
| Test suite | 369 passed, 2 skipped, 0 failed |
| Skips | Qiskit absent |
| Reproduction gate | 36 of 36 models, max deviation 1.11e-16 |

**Speaker note.** The two environments are deliberate: `torch` and
`transformers` are absent from the primary environment by design, so the encoder
and the quantum simulator cannot run in the same process. That is a real
reproducibility limitation, not an oversight.

**If asked: "Can I rebuild your environment from requirements.txt?"**
Not from that file. It pins numpy 2.4.6, pandas 3.1.0 and rdkit 2026.9.1 while
the environment that produced these results has numpy 1.26.4, pandas 2.2.3 and
rdkit 2022.09.5. Correcting it is a pending approval-gated action.

---

## Question bank

### On the negative result

**Q: Why should I believe a negative result?**
Because the design can only produce a negative result honestly. The test
partition was frozen before it was read, the comparison is matched on
representation, the statistical test resamples scaffold groups, the threshold was
fixed at 0.50 in advance, and every model had to reproduce its own committed
validation predictions to 1e-09 before it was allowed to be scored.

**Q: Could a better quantum circuit have won?**
Possibly, but not one I could run. A 4-qubit circuit holds 16 amplitudes, so the
quantum arm must consume a 4- or 8-dimensional view. On the kernel track I did
test 8, 10, 12 and 16 qubits, and the result is configuration-dependent rather
than monotone: q8 and q10 give strong Tanimoto correlation, q12 and q16 do not,
and at q16 the random control beats the quantum map. That is evidence that more
qubits is not automatically better here.

**Q: You declined eight of ten candidate experiments. Was that motivated
avoidance?**
No — two were already complete and eight could not change the conclusion. E4
(circuit depth) is not expensive but *mathematically impossible*: for a projected
fidelity kernel, extra input-independent layers are unitary and cancel in the
inner product. E3 (reference states) is settled by the same invariance. E8
(additional scaffold repeats) cannot produce what it appears to offer, because
r0-r4 share 55-57% of their training molecules. E9 (external validation) is
blocked by a fact rather than a cost: the external set overlaps the benchmark at
74.68%.

### On the statistics

**Q: Why report two tests that disagree?**
Because they answer different questions and the disagreement is informative. On a
scaffold-split benchmark the group-aware test is the honest one, and it says
only 98 groups carry information. Suppressing either column would be a choice
that changes the story.

**Q: What is the corrected `group_aware_qualifying_groups` issue?**
The first version of the table stored 1182 in that column — the number of
bootstrap resampling units — where only 98 groups passed the "at least two
members and both classes" filter. The consequence was that the "minimum 5 groups"
gate was never actually tested. Corrected into a versioned namespace with the
original preserved. It changed no p-value, no interval and no classification.

### On the quantum implementation

**Q: The projection seed is fixed — doesn't that make the three seeds
meaningless?**
It makes them a lower bound. `reduced_checksum` and `angle_checksum` are
identical across all three run seeds, so the seeds vary parameter initialisation
and data ordering, not the encoding. The measured across-seed spread
(`anova_4d` sigmoid: mean 0.682739, std 0.005924, range 0.011839) therefore
understates the true variability. This is recorded as an inherited defect in the
freeze.

**Q: Why can't you compare the overlap and sigmoid readouts?**
Because their output distributions differ in width by 3.1x on `anova_4d` and
10.1x on `anova_8d`, so a fixed 0.50 threshold sits at a different effective
operating point for each. `anova_8d` overlap seed 20261202 has AUROC 0.587463
but F1 0.084433 and MCC 0.008264 — it predicts negative for 2,069 of 2,165
molecules. AUROC is threshold-free and is what I compare.

**Q: Is the overlap readout's reference-state preparation a bug?**
It is an inherited defect, but its correct repair is not the obvious one. The
reference *selection* is theta-invariant: with `reuploads = 1` the centroid score
is invariant to the parameter-dependent unitary, and selection is identical at
theta +1.0, -1.5, zeros and five random thetas, with centroid-score Spearman 1.0.
So "re-select references with trained theta" cannot change which molecules are
chosen — only the reference states. With `reuploads = 3` the Gram matrix does
change, by 0.711; production uses 1.

### On the data

**Q: Are the five partitions independent replicates?**
No, and this is measured. Same 5,784 scaffold groups, same 10,824 molecules.
Pairwise training Jaccard 0.5533-0.5719, test Jaccard 0.1023-0.1250. They are
five views of one benchmark. Every across-partition number here is partition
stability, never a standard error.

**Q: Why 1,182 scaffold groups in one place and 1,186 in another?**
Two counting conventions. 1,182 is the sentinel convention used by the bootstrap
(`__acyclic__` for the 17 acyclic molecules); 1,186 is the per-molecule
convention. Both are reported and the five-molecule difference is the acyclic
rows.

### On the repository

**Q: Is the work committed?**
No, and that is the single most urgent outstanding action. `git status --porcelain`
reports 30 entries — 2 modified, 28 untracked — and `git ls-files reports/` and
`git ls-files results/smiles_bert_hybrid/final_test` both return nothing. Every
artefact supporting the headline result is untracked. Committing requires your
approval and has not been done.

**Q: Which documents should I not cite?**
`docs/limitations.md`, `docs/reproducibility.md` and `docs/data_dictionary.md`.
The first says the quantum kernel is at chance (it refers to the defective
summation encoding), says no test evaluation exists (it does), and says
`anova_4d` was never swept (it has been). The documentation package in
`reports/final/documentation_package/` supersedes all three.

---

## What was not done

- No experiment was run for this document. No model was trained. No
  configuration was changed.
- No branch was switched, merged, reset or pushed. No commit was made.
- No test label, test prediction or frozen artefact was read for the purpose of
  changing anything.
- No existing file in `reports/final/` was modified or overwritten.
- No slide deck was rendered; this document is the source material.
