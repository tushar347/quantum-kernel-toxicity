# Short Academic Submission Report

**Title:** Quantum machine learning for hERG potassium-channel blockade
prediction on a scaffold-split benchmark: a pre-registered negative result

**Author:** Tushar Abdullah
**Date:** 2026-12-17
**Branch:** `research/smiles-bert-hybrid-pipeline-2026-12-16`
**Freeze ID:** `qk-tox-final-freeze-2026-12-17`

**Length:** this document is written to be submitted as-is at a 10-page limit
(roughly 4,500 words plus tables). The full technical report is
`02_FULL_TECHNICAL_RESEARCH_REPORT.md`.

---

## 1. The question

> Do quantum machine-learning approaches offer a meaningful predictive or
> generalisation benefit over classical machine-learning methods for hERG
> potassium-channel blocking prediction, especially on structurally unfamiliar
> molecules?

## 2. The answer

**No.** On a scaffold-split benchmark of 10,824 molecules, with 43 models
evaluated on a 2,165-molecule test set that was never used for any decision:

- The best classical model reaches **0.866160** AUROC.
- The best SMILES-BERT classical model reaches **0.786378**.
- The best quantum variational circuit reaches **0.688789**.
- On **matched features**, the quantum circuit and the classical model are
  statistically **indistinguishable** (difference −0.003248, inside the
  pre-registered |d| < 0.01 equivalence bound).
- Quantum costs **2–4× more** to train and does not buy accuracy.
- Every arm degrades on structurally unfamiliar molecules, and the quantum
  arm's smaller drop is an artefact of starting lower, not evidence of
  robustness.

This is a carefully designed **negative result**. It is pre-registered,
measured on a never-touched test partition, reproduced to 1.11e-16, and
accompanied by a positive methodological finding that transfers to other
problems.

## 3. Why hERG, and why scaffold splitting

Blockade of the hERG potassium channel (Kv11.1) is the single most common cause
of drug-induced cardiotoxicity and of post-marketing drug withdrawal. The
channel's pore binds a wide range of structurally diverse lipophilic amines,
which is exactly why the endpoint is hard to predict and worth predicting. A
model that flags a liability early saves a programme years of work; a model
that silently fails on chemistry the training set never saw is worse than no
model.

A random split measures memorisation. Molecules that share a Bemis-Murcko
scaffold share a core, and analogues in a medicinal chemistry series differ by
small substituents, so a random split leaks the answer through the scaffold.
This study splits on scaffold groups, so **every test molecule's core is unseen
in training**. It also groups every cross-validation fold, every bootstrap
resample and every statistical test on scaffold groups rather than molecules,
because molecules within a group are not independent observations.

## 4. Data

The hERG-Karim dataset, curated to **10,824 molecules**: 5,342 positives and
5,482 negatives, a 49.35% positive rate. 10,824 unique InChIKeys; 5,784 unique
Bemis-Murcko scaffolds (4,249 singletons, largest group 100 molecules); 17
acyclic molecules.

Five frozen scaffold partitions were produced. The primary one is `scaffold_r0`:
7,790 training / 869 validation / **2,165 test** molecules. The five partitions
share molecules (pairwise train Jaccard 0.5533–0.5719, test Jaccard
0.1023–0.1250), so they are **repeated measurements of one benchmark, never
independent replicates**. Every across-partition quantity in this work is
reported as partition stability, never as a standard error over replicates.

**One provenance limitation.** The upstream table carries only `Drug_ID`,
`Drug` and `Y`; no activity value. The IC50 threshold that produced the binary
label therefore cannot be re-derived from the repository. This is a limitation
of the dataset, not of the method, and it is reported rather than papered over.

## 5. Representations and models

**Classical representations.** ECFP4 fingerprints (Morgan radius 2, 2,048 bits,
chirality-aware) and 14 RDKit 2D descriptors, used separately and combined. A
frozen pretrained SMILES encoder, ChemBERTa-100M-MLM at revision
`f5c45f44…`, CLS pooling, 768 dimensions, **never fine-tuned**. Five reduced
views of that embedding (PCA 4/8/16-d, ANOVA 4/8-d), each fitted on the training
rows only and applied to test by load, never by refit.

**Classical estimators.** Logistic regression, random forest, LightGBM and MLP,
all at frozen hyperparameters with a single seed (20261216).

**Quantum models.** A 4-qubit, 2-layer variational circuit (PennyLane 0.45.1)
with a `multi_projected` encoding — four random projections per qubit — and two
readouts: a sigmoid readout and an overlap (state-fidelity) readout. Three
seeds (20261201, 20261202, 20261203). Because a 4-qubit circuit holds only 16
amplitudes, the quantum arm necessarily operates on the 4- or 8-dimensional
reduced views. **The comparison is therefore matched**: a quantum model on
`anova_4d` is compared against a classical model on `anova_4d`, never against
one on 768 dimensions.

**A separate quantum-kernel track.** Twelve feature maps (eight summation
encodings and four `projected` encodings) on a 512-molecule subsample with
5-fold scaffold-grouped CV across all five partitions, compared against
classical RBF and Tanimoto kernels. This is a **different protocol** and is
never combined with the test results.

**Totals.** 7 fingerprint-arm models, 24 SMILES-BERT classical models, 12
quantum runs = **43 models on the frozen test set**. 12 feature maps × 5
partitions × 4 `C` values on the kernel track.

## 6. The evaluation protocol

The test partition was frozen **before** it was read. `FROZEN_TEST_PROTOCOL.json`
records, at freeze time, that the script had read no test label, no test feature
and no test novelty value. The encoder, the projections, the model
configurations, the threshold policy and the statistical plan were all fixed
first. `test_used_for_selection`, `test_used_for_tuning`,
`test_used_for_threshold` and `preprocessing_refitted_on_test` are all `false`.

The **primary threshold is 0.50 for every model in every arm**, fixed in
advance, reading no label of any kind. A secondary training-side out-of-fold
threshold is carried because it was already recorded, and it never replaces the
primary.

**Pre-registration.** The single primary classical row
(`classical|smiles_bert_cls_768d|lightgbm`, pooled OOF AUROC 0.7433045) and the
single primary quantum row (`quantum|sigmoid|smiles_bert_anova_4d|20261203`,
0.6626984) were chosen on training-side out-of-fold evidence **before** the test
partition was opened.

## 7. Results

### 7.1 The frozen test set [TEST]

| Arm | Best model | Test AUROC |
|---|---|---:|
| Fingerprint | `random_forest_combined` | **0.866160** |
| SMILES-BERT classical | `smiles_bert_cls_768d` / MLP | 0.786378 |
| Quantum | `anova_4d` / sigmoid / s20261203 | 0.688789 |

The combined fingerprint-plus-descriptor representation is strongest;
fingerprints alone follow closely; descriptors alone are substantially weaker.
That is the expected ordering for hERG, where the pocket recognises specific
substructures rather than bulk physicochemical properties. Dimensionality
reduction costs 0.05–0.11 AUROC on the SMILES-BERT embeddings — which is not a
defect, it is the price of being able to run a 4-qubit circuit at all.

### 7.2 The pre-registered primary comparison is a null

On matched 4-dimensional features:

| | Test AUROC |
|---|---:|
| Classical `anova_4d` logistic regression | 0.685541 |
| Quantum `anova_4d` sigmoid s20261203 | 0.688789 |
| Difference | **−0.003248** |

DeLong's test after Holm correction gives p = 0.0578 (**not** significant). The
scaffold-group-aware Wilcoxon test gives p = 0.9229 (**not** significant). The
difference is inside the pre-registered |d| < 0.01 equivalence bound, so the
row is classified **`practically_equivalent`**.

### 7.3 The two statistical tests disagree, and that is the finding

Across all 31 paired comparisons: DeLong is significant after Holm correction on
**16 of 31**; the scaffold-group-aware test is significant on **5**; both agree
on **5**; and **11** are DeLong-significant but group-aware null. Every
quantum-versus-classical matched comparison falls into that last category. At
the molecule level the differences are detectable; at the scaffold-group level —
the unit the benchmark's own splitting strategy treats as independent — they are
not. **The defensible statement is that on matched features the quantum arm is
not distinguishable from its classical counterpart at the scaffold-group
level.** A document that quotes only the DeLong column would overstate the
quantum result.

### 7.4 The kernel track [KERNEL] — the strongest quantum result, and not an advantage

At `C = 1.0`, the best quantum feature map beats the best classical kernel on
**all five partitions**, by a mean of **+0.006389** AUROC.

Three facts stop that from being a quantum advantage. The margin is inside the
measurement's own noise (the same map at the same `C` moves from 0.700817 to
0.729018 across partitions — a 0.028 range, four times the mean margin). The
tuning effort was asymmetric (four `C` values for quantum, one for classical).
And it is a 512-molecule subsample, not the 2,165-molecule test set.

### 7.5 The encoding defect — the transferable finding

The original feature map **summed** the input features belonging to each qubit
into a single rotation angle. On a 2,048-bit fingerprint over 8 qubits that
collapses 2,048 binary values into 8 angles; the only surviving information is
*how many* bits are set in each block, not *which* bits. Two molecules differing
in a single bit position produced a fidelity of 1.0 to floating-point noise.

Measured consequence: the kernel's correlation with Tanimoto similarity was
**0.043**, against **0.918** for the corrected projected map. The failure is
**silent** — the matrix is symmetric, has a unit diagonal, is positive
semi-definite both raw and centred, the SVM trains, and the AUROC comes back
near chance. The `zz` map is worse: its entangling layer reads exactly
`qubits − 1` of the 2,048 input bits and discards the other 2,041 before the
circuit sees them.

The corrected `projected` map puts a random projection of the full fingerprint
into the amplitude register, so every input bit carries its own weight. The
default was changed from `hamming` to `projected`; the summation maps were
retained so the historical benchmark rows stay reproducible.

**This is not a quantum result. It is a quantum-kernel-engineering result**, and
the kernel-versus-Tanimoto correlation is the cheapest possible diagnostic that
catches it. Anyone building a quantum kernel on molecular fingerprints should
run it before trusting anything else.

### 7.6 Novelty [TEST]

`novelty(x) = 1 − max Tanimoto similarity to the TRAINING set` — a
**dissimilarity**. Bands: `familiar ≤ 0.4 < intermediate ≤ 0.6 < novel`.

| Band | n | Positive rate |
|---|---:|---:|
| familiar | 1,416 | 0.5014 |
| intermediate | 458 | 0.5153 |
| **novel** | **291** | 0.3265 |

Degradation = AUROC(familiar) − AUROC(novel). **41 of 43 models degrade.**
Per arm: fingerprint median 0.1182, SMILES-BERT classical 0.0441, quantum
0.0443.

The quantum arm degrades least — and that is a **base effect, not robustness**:

| Arm (best model) | Familiar | Novel | Degradation |
|---|---:|---:|---:|
| Fingerprint | 0.8838 | 0.7531 | 0.1307 |
| SMILES-BERT classical | 0.7983 | 0.7038 | 0.0945 |
| Quantum | 0.6995 | 0.6541 | 0.0454 |

A model scoring 0.70 on familiar molecules has less room to fall than one
scoring 0.88. **The quantum arm is worse in both bands.** Any document that
reports the degradation column without the base column is misleading.

The difference-in-differences between arms is **0 resolvable out of 13**
comparisons; every interval spans zero. The novel band's 95% intervals are
0.127–0.175 wide, so a difference smaller than about 0.15 AUROC is not
resolvable there. **No conclusion in this work rests on the novel band alone.**

The one strong form of the novelty finding: the fingerprint arm has
molecule-level predictions and novelty bands on all five partitions, and
**35 of 35 model × partition cells show positive degradation** (minimum 0.0486,
maximum 0.2142).

### 7.7 A second defect, and a second correction

The VQC's sigmoid readout collapsed to the base rate when the encoding gave each
qubit a single random projection: the loss floored at ln(2) for every learning
rate and qubit count, because all molecules mapped to nearly the same state.
Four projections per qubit (`multi_projected`) raises the logit standard
deviation 18-fold, drops the loss below ln(2), and moves the AUROC from chance
to 0.634. Separately, an overlap readout recovers the similarity structure that
a PauliZ observable readout destroys (Tanimoto correlation −0.006 for the
observable against +0.828 for the state fidelity). Both corrections were made
**before** the frozen protocol was written.

### 7.8 A leakage defect that was real and harmless

Fitting PCA/ANOVA outside the cross-validation folds was a genuine leak, worth
up to **0.0078** mean-fold AUROC. Correcting it changed **no** model selection
on any of the five representations. The lesson is not that leakage does not
matter; it is that leakage's cost depends on how close the candidates are, and
the honest thing is to measure the correction rather than assert a direction.

## 8. Cost

| Arm | Fit seconds |
|---|---:|
| VQC, sigmoid readout | 12.2 – 17.3 (+28.1 – 38.7 s OOF wall) |
| VQC, overlap readout | 7.7 – 19.2 (+22.8 – 32.3 s OOF wall) |
| Classical logistic regression (reduced) | 0.011 – 0.015 |
| Classical random forest (reduced) | 4.71 – 8.28 |
| Classical random forest (768-d) | 50.55 |

On the kernel track the quantum kernel build costs 412.9–720.9 s per partition
across all 12 maps, against a classical SVM fit of 4.20–5.69 s (RBF) and
0.96–1.59 s (Tanimoto) — and most of the quantum build time is spent on the
defective summation maps. **Quantum is more expensive here, and it does not buy
accuracy.**

## 9. Reproducibility

Every one of the 36 models was refitted on the training rows only and its
validation predictions compared with the committed ones: **36 of 36 reproduced,
maximum absolute deviation 1.1102230246251565e-16**. Independent
re-verification confirmed 18 of 18 frozen input checksums, that all 36 confusion
matrices sum to 2,165, and that all thresholds are 0.50. The test suite stands
at **369 passed, 2 skipped, 0 failed** (the two skips are `qiskit` being absent).
Every circuit ran on a classical simulator; there is no GPU and no quantum
hardware result.

## 10. What this work establishes

1. A strong, reproducible classical baseline: 0.866 AUROC on 2,165 held-out
   molecules, with a fixed threshold and a machine-precision reproduction gate.
2. A pre-registered null on matched features: the quantum VQC and the classical
   model on the same 4 dimensions are practically equivalent, and the
   scaffold-group-aware test cannot separate them.
3. A quantum kernel that is competitive once correctly encoded, plus the
   diagnostic that tells you whether your encoding is working.
4. A leakage defect that was real, measured, and harmless to the conclusion.
5. A novelty finding that is large, universal and honestly bounded.

## 11. What this work does not establish

1. **No quantum advantage**, on any protocol, in any sense.
2. **No claim that quantum generalises better to unfamiliar chemistry.**
3. **No hardware quantum result** — every circuit ran on a simulator.
4. **No fine-tuned-encoder result** — the ChemBERTa is frozen throughout.
5. **No external validation** — the external set is 74.68% overlapping with the
   benchmark; only the overlap audit is complete.
6. **No potency claim** — the label is binary and its threshold is unverifiable.
7. **No resolution in the novel band** beyond about 0.15 AUROC.

## 12. The contribution

Stated plainly, in three parts.

**First, a rigorous negative result.** Quantum machine learning offers no
measurable predictive or generalisation benefit over classical methods for hERG
blockade prediction on this benchmark, at 2–4× the training cost. It is
pre-registered, measured on a never-touched test set, reproduced to machine
precision, and reported with the scaffold-group-aware statistic the benchmark's
own design demands. Negative results of this quality are rare in the quantum ML
literature, where the incentive runs the other way.

**Second, a transferable engineering finding.** The difference between a quantum
fidelity kernel that carries molecular information and one that carries none was
a two-line encoding choice. The failure is silent, and the kernel-versus-Tanimoto
correlation diagnostic (0.043 broken, 0.918 fixed) is the cheapest possible test.

**Third, a protocol-discipline result.** Fitting the dimensionality reduction
outside the cross-validation folds was a genuine leak worth up to 0.0078 AUROC,
and correcting it changed no selection. The repository measures it, publishes
both sets of numbers, and records that nothing moved.

## 13. The sentence to remember

> A correctly encoded quantum kernel on hERG fingerprints is competitive with
> classical kernels and no better; the interesting part was finding out that
> the encoding, not the quantum mechanics, was what was broken.

---

**Sources for every number above:** `reports/final/documentation_package/05_MODEL_COMPARISON_TABLES.md`
(all model results), `06_INDEPENDENT_TEST_EVALUATION.md` (test metrics and
verification), `07_NOVELTY_ANALYSIS.md` (novelty), `08_STATISTICAL_COMPARISON.md`
(the 31 comparisons), `09_REPRODUCIBILITY_GUIDE.md` (environment, checksums,
commands). Each cites the frozen artefact it was read from.
