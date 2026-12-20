# Research Limitations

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

This document states what the project **cannot** claim. Every limitation below
is measured, not asserted: each one is followed by the artefact or the
measurement that establishes it. Where a limitation was found and quantified
during the final audit rather than during the original work, the document says
so.

---

## 1. Data limitations

### 1.1 The label rule cannot be verified from the repository

The raw TDC table is 13,445 rows by 3 columns: `Drug_ID`, `Drug`, `Y`. It
contains no IC50, no activity value, no unit, and no assay metadata.

| Fact | Value |
|---|---|
| Raw rows | 13,445 |
| Curated rows | 10,824 |
| Columns available | 3 (`Drug_ID`, `Drug`, `Y`) |
| Activity value present | no |
| Unit present | no |
| Assay metadata present | no |

The hERG literature commonly cites a 10 micromolar threshold for this dataset.
**That threshold is not recorded anywhere in this repository and cannot be
verified from it.** The curated binary label is therefore taken as given from
the upstream source.

Consequence: the project can claim to predict the label as distributed. It
cannot claim to predict blockade at any particular concentration, and it
cannot state the label rule as a verified fact. Any manuscript text that
attributes a numeric threshold to this repository should be read as citing the
upstream dataset, not this work.

### 1.2 The five scaffold partitions are not independent replicates

The five frozen partitions `scaffold_r0` ... `scaffold_r4` contain the same
5,784 scaffold groups and the same 10,824 molecules. They are five different
assignments of one dataset, not five datasets.

| Measure | Value |
|---|---|
| Scaffold groups (identical in all five) | 5,784 |
| Molecules (identical in all five) | 10,824 |
| Pairwise training Jaccard | 0.5533 - 0.5719 |
| Pairwise test Jaccard | 0.1023 - 0.1250 |
| Singleton scaffold groups | 4,249 |
| Largest scaffold group | 100 molecules |
| Rows with NaN scaffold (acyclic) | 17 |

The training sets overlap by roughly 55-57 per cent. Treat `r0` ... `r4` as
five views of one benchmark, never as n = 5 independent experiments. A mean
over five partitions is a mean over five correlated estimates, and no
confidence interval derived from those five numbers alone is valid.

### 1.3 The external hERG set is not independent

An external hERG set was checked for overlap against the benchmark and found
to share **74.7 per cent identity overlap** with it. Between 67 and 93 external
molecules sit inside each frozen test set.

Consequence: the external set cannot serve as independent external validation.
It was not used as one. Any future use of it must be stratified by overlap
status, reporting overlap and non-overlap molecules separately.

### 1.4 No potency claim

The target is binary. There is no IC50 regression anywhere in this project, and
the repository contains no data with which one could be built. The work
predicts a class label. It does not rank compounds by potency, and it does not
support any dose-response statement.

---

## 2. Hardware and compute limitations

### 2.1 No quantum hardware result exists

Every quantum circuit in this project ran on a **classical simulator**
(PennyLane 0.45.1, `default.qubit` and `lightning.qubit`).

There is no result from a physical quantum processor, no noise model derived
from hardware calibration, and no measurement of how a real device would
degrade these kernels. Claims about "quantum" behaviour in this project are
claims about quantum circuits simulated classically. The distinction is not
cosmetic: a simulator gives exact state amplitudes, so the fidelity kernels
here are noiseless, and nothing in this work measures the shot noise or
coherence limits that a real device would impose.

### 2.2 No GPU

| Component | Specification |
|---|---|
| CPU | 11th Gen Intel Core i5-11400H |
| Cores / threads | 6 / 12 |
| GPU | none |
| Python | 3.11.9 |

Every embedding, every classical fit and every quantum simulation ran on six
CPU cores. This is the binding constraint on the experiment decision matrix:
several candidate experiments were declined on cost grounds because the hardware
could not run them at benchmark scale.

### 2.3 No fine-tuning

ChemBERTa-100M-MLM was used as a **frozen** encoder. Its weights were never
fine-tuned on hERG labels. The embeddings are 768-dimensional CLS vectors from
the pretrained checkpoint, revision
`f5c45f44d3061f0346888f5c09db17ec1146d29d`.

This is a deliberate protocol choice (fine-tuning on training labels risks
interacting with the scaffold split), but it is also a limitation: the
representation was never adapted to the task, so the SMILES-BERT arm measures
the off-the-shelf encoder, not the best achievable transformer baseline.

---

## 3. Protocol limitations

### 3.1 The recorded reduction leaked across folds, and the magnitude is small

In the original fold-CV protocol, PCA and ANOVA were fitted outside the
training folds. The corrected protocol fits them inside each training fold.
The effect was measured for all five reduced representations:

| Representation | Recorded mean AUROC | Corrected mean AUROC | Shift | Recorded pooled OOF | Corrected pooled OOF |
|---|---:|---:|---:|---:|---:|
| `pca_4d` | 0.657342 | 0.657399 | +0.000056 | 0.656787 | 0.656886 |
| `pca_8d` | 0.670499 | 0.668765 | -0.001734 | 0.669239 | 0.668443 |
| `anova_4d` | 0.662748 | 0.654976 | -0.007772 | 0.662249 | 0.654497 |
| `anova_8d` | 0.669129 | 0.663829 | -0.005300 | 0.668730 | 0.663499 |
| `pca_16d` | 0.680913 | 0.680946 | +0.000033 | 0.678948 | 0.678965 |

| Summary | Value |
|---|---|
| Mean-fold shift range | -0.007772 to +0.000056 |
| Mean-fold shift mean | -0.002943 |
| Pooled-OOF shift range | -0.007752 to +0.000099 |
| Pooled-OOF shift mean | -0.002733 |
| Every representation optimistic under the recorded protocol | **false** |
| Best representation before correction | `pca_16d` |
| Best representation after correction | `pca_16d` |

Two honest statements must both appear. First, the leakage was real and the
corrected protocol is the one that should be cited. Second, **no selected
representation changed**: the recorded ranking was
`[pca_16d, pca_8d, anova_8d, anova_4d, pca_4d]` and the corrected ranking is
`[pca_16d, pca_8d, anova_8d, pca_4d, anova_4d]`. Only the bottom of the table
swapped. The defect is a methodological one that happened not to change a
conclusion, not a defect that invalidates the results.

Independent verification (`FOLD_CV_INDEPENDENT_VERIFICATION.json`) reports 11
verdict booleans, all true, with maximum fold, mean-fold and pooled-OOF AUROC
deltas of exactly 0.0 against a reimplementation built from scikit-learn
primitives rather than by importing the original module. All folds are
scaffold-disjoint, and training rows exclude validation and test rows.

A non-vacuity control (`PERTURBATION_NON_VACUITY_CONTROL.json`) confirms the
test can fail: 15 folds tested, held-out perturbation deltas all 0.0, training
perturbation moves the scaler mean by 1000.0000000000006, and training
perturbation moves reducer parameters by approximately 4.72e-16.

### 3.2 ANOVA feature selection is not stable across folds

| Representation | Distinct indices used | Indices common to every fold | Min pairwise Jaccard | Mean pairwise Jaccard | Stable |
|---|---:|---:|---:|---:|---|
| `anova_4d` | 7 | 1 (index 194) | 0.142857 | 0.358730 | no |
| `anova_8d` | 12 | 5 (117, 132, 194, 216, 394) | 0.454545 | 0.551515 | no |

The `anova_4d` representation selects a largely different four features in
each fold; only index 194 appears in all three. This means the `anova_4d` arm
is not one fixed feature set evaluated three times, but three different feature
sets that happen to be named the same. The corrected-CV numbers are still
correct, but the arm is intrinsically less reproducible than `pca_*`, whose
projection is a fixed linear map once fitted.

### 3.3 The kernel protocol is 512 molecules, not 10,824

| Property | Value |
|---|---|
| Molecules | 512 |
| Partitions | 5 (scaffold) |
| Inner CV | 5-fold scaffold-grouped |
| Feature maps | 12 quantum + 2 classical |
| Rows in the benchmark table | 250 |

The kernel track is a **separate and much smaller protocol**. Its numbers are
tagged [KERNEL] and must never be compared to a [TEST] or [CV] number. The
kernel track cannot answer the benchmark-scale question; it answers a
smaller-scale question about feature maps.

### 3.4 No kernel out-of-fold prediction file exists

The kernel track stores aggregate metrics per map, per split and per C. It does
not store per-molecule out-of-fold predictions. Consequence: no DeLong test,
no scaffold-grouped bootstrap and no group-aware Wilcoxon can be run on the
kernel track. The `+0.006389` and `+0.011281` kernel margins reported in this
package are **descriptive differences of means with no p-value attached**, and
should be read that way.

### 3.5 No external validation

No genuinely independent external dataset was used. The one external set
examined overlaps the benchmark by 74.7 per cent (§1.3). Every conclusion in
this package is drawn from one benchmark.

---

## 4. Quantum implementation limitations

### 4.1 The projection seed is fixed and is not wired to the run seed

The amplitude-register random projection uses a fixed seed, 20260913, for all
three quantum run seeds (20261201, 20261202, 20261203).

Direct measurements:

| Measurement | Result |
|---|---|
| Encoding-only states at seeds 20261201 and 20261202, theta zeroed | differ by 0.0 |
| Projection matrices at seeds 20260913 and 20260914 | differ by 1.61 |
| Sigmoid observable matrices between run seeds | differ by 0.233 |
| `reduced_checksum` across the three run seeds | identical within a representation |
| `angle_checksum` across the three run seeds | identical within a representation |

The checksums prove the input encoding is byte-identical across the three run
seeds. The three seeds vary **initial parameters and data ordering**, not the
projection. So the across-seed spread reported anywhere in this package
measures parameter initialisation variance only.

### 4.2 The reported seed spread is therefore a lower bound

Measured on [TEST]:

| Representation | Readout | Mean AUROC | Std | Range |
|---|---|---:|---:|---:|
| `anova_4d` | overlap | 0.665919 | 0.007348 | 0.013808 |
| `anova_4d` | sigmoid | 0.682739 | 0.005924 | 0.011839 |
| `anova_8d` | overlap | 0.607390 | 0.019574 | 0.039127 |
| `anova_8d` | sigmoid | 0.670413 | 0.004447 | 0.008504 |

These are lower bounds on the true variability, because the projection seed
does not vary. A three-seed standard deviation that omits encoding variance
understates the spread a full re-run with fresh projections would show. Any
statement that the quantum arm is "stable to within 0.006" should be read as
"stable to within 0.006 across parameter seeds with a fixed projection."

### 4.3 Overlap reference states were prepared with untrained theta

This is recorded in `FROZEN_TEST_PROTOCOL.json` as one of four inherited
defects. The investigation established the following, all by direct
measurement:

| Measurement | Result |
|---|---|
| `theta0[0,0]` across the three seeds | +0.083322, -0.061032, +0.168900 |
| Reference molecule indices across seeds | identical |
| Selection at theta +1.0, -1.5, zeros, five random thetas | identical |
| Maximum state movement under those thetas | up to 1.22 in amplitude |
| Centroid-score Spearman across those thetas | 1.0 |

The reference **selection** is theta-invariant, because with `reuploads=1` the
centroid score is invariant to the parameter-dependent unitary. The reference
**states** do depend on theta. With `reuploads=3` the Gram matrix changes by
0.711; production uses `reuploads=1`.

Consequence: the proposed fix of "re-select references with trained theta"
**cannot change which molecules are selected**. It could only change the
reference states. The defect is real but its correct repair is different from
the one a reader might assume, and it was not applied to any historical result.

### 4.4 Overlap and sigmoid readouts are not comparable at a fixed 0.50 threshold

| Measurement | Value |
|---|---|
| Sigmoid / overlap output std on `anova_4d` | 3.1x |
| Sigmoid / overlap output std on `anova_8d` | 10.1x |

The overlap probability bands are much narrower than the sigmoid bands. A
fixed threshold of 0.50 therefore sits at a different effective operating
point for each readout.

The concrete consequence is visible in the frozen test table: `anova_8d`
overlap, seed 20261202, has AUROC 0.5875 but F1 0.0844 and MCC 0.0083.

Consequence: **threshold-dependent metrics (F1, precision, recall, accuracy,
MCC, balanced accuracy) must not be compared between the overlap and sigmoid
readouts.** AUROC and AUPRC are threshold-free and may be compared. Any
quantum-versus-classical comparison in this package is made on AUROC for this
reason.

### 4.5 The `zz` feature map reads only `qubits - 1` input bits

`src/qktox/pennylane_kernel.py` builds the `zz` branch as a linear chain of
CNOT-RZ-CNOT blocks over `qubits - 1` pairs, each rotating on
`x[left % n_features]`:

```python
pairs = [(index, index + 1) for index in range(qubits - 1)]
...
qml.CNOT(wires=[left, right])
qml.RZ(2.0 * x[left % n_features], wires=right)
qml.CNOT(wires=[left, right])
```

Direct sensitivity measurement (bit flips with the state difference recorded):

| Qubits | Input bits that affect the state | Indices |
|---:|---:|---|
| 4 | 3 | `[0, 1, 2]` |
| 8 | 7 | `[0, 1, 2, 3, 4, 5, 6]` |

Consequence: the stored `zz_q4_r1_linear` benchmark row is a kernel over
**three** input features, not four. Earlier project text describing it as a
kernel over four input features is inaccurate; the general rule is
`qubits - 1`. The near-chance AUROC of the `zz` maps (0.493800 for
`zz_q4_r1_linear`) is partly explained by this: the map discards most of its
input before any computation happens.

### 4.6 `reps` is structurally invisible to a projected fidelity kernel

For a state `|psi(x,theta)> = W(theta) E(x) |0>`, the fidelity
`|<W psi|W psi'>|^2 = |<psi|psi'>|^2`. Extra input-independent layers are
unitary, so they cannot change a fidelity kernel.

Measured:

| Measurement | Value |
|---|---|
| Prepared states, reps=1 vs reps=2 | differ by 0.296 |
| State Gram matrices, reps=1 vs reps=2 | differ by 6.7e-16 |
| Fidelity kernel matrices, reps=1 vs reps=2 | differ by 1.3e-15 |
| `hamming` map, reps effect | kernel moves by 0.0727 |

The invariance is map-specific, and the `hamming` control proves the measurement
can detect a real difference. Consequence: the `projected_q10_r1_linear` and
`projected_q10_r2_linear` rows are the same experiment run twice.

A precise statement is required. Comparing the 20 rows of each, cell by cell:

| Column group | Result |
|---|---|
| All 18 discrimination/classification metric columns | **exactly identical, 0.0 difference** |
| Brier and log-loss columns | differ in 49 of 440 cells |
| Maximum absolute difference | 2.288686827695008e-06 |
| `brier_score_mean` max | 6.451323e-07 |
| `brier_score_std` max | 1.091289e-06 |
| `log_loss_mean` max | 1.446985e-06 |
| `log_loss_std` max | 2.288687e-06 |

So the correct description is: **identical on discrimination metrics;
calibration metrics differ at floating-point and solver-noise scale.** It is
not correct to say the rows are identical in every stored column.

### 4.7 The gradient and sensitivity gates verify reachability, not correctness

| Gate | Result |
|---|---|
| Circuit parameters receiving gradient | 8 of 8 |
| Head parameters receiving gradient | 8 of 8 |
| Reduced dimensions influencing the circuit | all |
| Smallest per-dimension state change | 2.5e-04 |

These gates confirm that every parameter and every input dimension is
*reachable*. They do not confirm that gradients are numerically correct, nor
that the encoding preserves molecular information.

Two further prototypes were run but **not promoted to tests**:

| Prototype | Result | Why not promoted |
|---|---|---|
| Finite-difference gradient cross-check | max relative error 4.7e-08 (theta), 2.6e-09 (head) | acceptable, but left as an unrepeatable one-off |
| State-similarity Spearman | +0.5658, p = 1.9e-96; observable readout +0.3885; fidelity range [3.8e-10, 0.983] | an earlier observable-QNode version produced impossible fidelity values up to 15.06, so the harness was not trusted enough to freeze |

Consequence: the test suite does not contain a gradient-correctness test or an
information-preservation test for the encoding. Both were demonstrated once,
in a session, and not turned into assertions.

### 4.8 RDKit and `lightning.qubit` cannot be imported together

Importing RDKit and PennyLane's `lightning.qubit` in the same process
**segfaults**, for every tested gate set, qubit count, import order, thread
setting and RDKit submodule. Exit code 139 on POSIX, `0xC0000005` on Windows.

This is pre-existing and not fixable from Python. The test suite redirects to
`default.qubit`, and one subprocess test probes the conflict so that a future
fix would be detected. Consequence: every result in this package was produced
on `default.qubit`, which is the slower pure-Python simulator.

---

## 5. Statistical limitations

### 5.1 The two tests disagree, and both are reported

The molecule-level DeLong test treats 2,165 molecules as independent; the
scaffold-group Wilcoxon resamples scaffold groups. On this dataset they
frequently disagree.

| Outcome | Count of 31 |
|---|---:|
| DeLong-significant after Holm | 16 |
| Group-aware p < 0.05 | 5 |
| Significant by both | 5 |
| DeLong-significant but group-aware null | 11 |
| Non-significant by both | 15 |

Neither column is suppressed. A reader who wants the molecule-level answer
reads DeLong; a reader who wants the chemically honest answer reads the
group-aware column. Any conclusion in this package that rests on a DeLong
result alone and has a group-aware null should be treated as unresolved.

### 5.2 Only 98 scaffold groups carry enough information to contribute

| Quantity | Value |
|---|---:|
| Molecules in the test set | 2,165 |
| Scaffold groups | 1,186 |
| Bootstrap groups | 1,182 |
| Qualifying groups (>=2 members and both classes) | **98** |

The effective number of independent units for the group-aware test is 98, not
2,165. This is the single most important number for interpreting every
p-value in document 08. A 0.028 AUROC difference is not surprising against 98
informative units, which is exactly why the first example in §2 of document 08
shows DeLong p = 2.627e-03 and group p = 0.55999 for the same comparison.

### 5.3 The kernel C search was asymmetric

| Track | C values searched |
|---|---|
| Quantum maps | 0.1, 1.0, 10.0, 100.0 |
| Classical kernels (`rbf`, `tanimoto`) | **1.0 only** |

Consequence: the "quantum with its own best C" comparison against classical is
asymmetric. Giving each quantum map its own best C:

| Partition | Quantum AUROC | Classical AUROC | Delta |
|---|---:|---:|---:|
| r0 | 0.729384 | 0.722560 | +0.006824 |
| r1 | 0.727212 | 0.722622 | +0.004590 |
| r2 | 0.712712 | 0.705576 | +0.007137 |
| r3 | 0.715439 | 0.706537 | +0.008902 |
| r4 | 0.751181 | 0.722227 | +0.028953 |
| **Mean** | | | **+0.011281** |

The +0.011281 figure is inflated by the four-fold C advantage the quantum side
was given. It should not be quoted as a fair comparison, and a classical
equivalent C sweep was not run.

### 5.4 The kernel margin depends entirely on how the map is selected

Three different selections produce three different answers from the same
250-row table. All are [KERNEL].

**Selection A - fixed map, C = 1.0**, mean over five partitions, against the
best classical kernel mean:

| Fixed projected map | Mean AUROC | Delta vs best classical | Positive partitions |
|---|---:|---:|---:|
| `projected_q10_r1_linear` | 0.716567 | +0.000662 | 3 of 5 |
| `projected_q12_r1_linear` | 0.715685 | -0.000219 | 3 of 5 |
| `projected_q8_r1_linear` | 0.687573 | -0.028331 | 0 of 5 |

For reference, the classical kernels at C = 1.0 are `rbf` 0.714280 and
`tanimoto` 0.714219.

**Selection B - best projected map chosen separately per partition:**

| Quantity | Value |
|---|---:|
| Mean best projected map | 0.722293 |
| Mean best classical kernel | 0.715904 |
| Difference | **+0.006389** |
| Partitions where quantum wins | 5 of 5 |

**Selection C - best of the four projected maps at a fixed C = 1.0:**

| Quantity | Value |
|---|---:|
| Best fixed projected map mean | 0.716567 |
| Best classical mean | 0.714280 |
| Difference | +0.002287 |

Three cautions:

1. The **+0.006389** headline is Selection B. It requires picking a different
   map on each partition after seeing that partition's result. A fixed
   configuration cannot reproduce it.
2. The best fixed-map margin (+0.002287) itself involves selecting the best
   fixed map *after* seeing the five-partition mean.
3. The margin is smaller than the same map's variation across partitions. At
   C = 1.0, `projected_q10_r1_linear` ranges 0.700817-0.729018 (range
   0.028201) and `projected_q12_r1_linear` ranges 0.707284-0.729384 (range
   0.022101). **Both within-map ranges exceed the +0.006389 margin.**

The defensible summary is: a corrected projected quantum kernel is
**competitive with** the best classical kernel on 512 molecules, and the
observed margins are within the across-partition variation of a single fixed
map. No quantum advantage is established.

### 5.5 The projected encoding result is configuration-dependent

Kernel diagnostics, r0 split:

| Split | Map | Qubits | Pearson vs Tanimoto | Spearman | SVM quantum | SVM Tanimoto | Random control |
|---|---|---:|---:|---:|---:|---:|---:|
| r0 | hamming | 8 | +0.0432 | -0.0124 | 0.4978 | 0.7456 | 0.5917 |
| r0 | projected | 10 | +0.9179 | 0.8843 | 0.7707 | 0.7456 | 0.5237 |
| r0 | projected | 12 | +0.1199 | 0.0936 | 0.3979 | 0.7456 | 0.3787 |
| r0 | projected | 16 | +0.0732 | 0.0264 | 0.6420 | 0.7456 | 0.6982 |
| r0 | projected | 8 | +0.7992 | 0.6902 | 0.7530 | 0.7456 | 0.5562 |
| r1 | projected | 10 | +0.9281 | 0.8923 | 0.7364 | 0.7344 | 0.5976 |

"The projected encoding restores Tanimoto-level kernel similarity" is true for
q8 and q10 and false for q12 and q16. At q16 the **random control scores
higher than the quantum map** (0.6982 versus 0.6420). The property is
configuration-specific, not a property of the encoding family, and should
never be stated without the qubit count attached.

---

## 6. Novelty-analysis limitations

### 6.1 The novel band is small

| Quantity | Value |
|---|---:|
| Novel band molecules | 291 |
| Novel band scaffold groups | 218 |
| Positives | 95 |
| Negatives | 196 |
| Positive rate | 0.32646048109965636 |
| Familiar band molecules | 1,416 |
| Groups spanning both familiar and novel | 5 |
| Groups spanning familiar and intermediate | 71 |
| Groups spanning intermediate and novel | 20 |
| Groups spanning more than one band | 90 |
| Band group counts | familiar 771, intermediate 286, novel 218 |
| Sum of band group counts | 1,275 |
| Sentinel-convention groups | 1,182 |

291 molecules in 218 groups is a small sample. No claim in this package rests
on a fine-grained reading of the novel band.

### 6.2 The novel band is underpowered for the comparisons that were run

Bootstrap CI widths (min / median / max) across models:

| Band | Min | Median | Max |
|---|---:|---:|---:|
| Whole test set | 0.046599 | 0.058713 | 0.068332 |
| Familiar | 0.054125 | 0.076855 | 0.085987 |
| Intermediate | 0.088496 | 0.112891 | 0.139604 |
| Novel | 0.127029 | 0.148839 | 0.174452 |

The novel-band median CI width is 0.148839. The smallest difference in
novel-band AUROC that this dataset can resolve is approximately 0.10 AUROC.
Some earlier project text states "roughly 0.15"; the measured range is
0.127029-0.174452, so both are within range, but a single threshold should
not be quoted as exact. **No reported novel-band difference smaller than
about 0.10 AUROC should be interpreted.**

### 6.3 Band membership is confounded with the label

| Test | Value |
|---|---|
| Class-balance chi-square | 32.359804 |
| Degrees of freedom | 2 |
| p | 9.400648e-08 |

The label is associated with the novelty band. AUROC is invariant to class
ratio, so the AUROC degradation measurements are **not** invalidated by this.
Threshold-dependent metrics are directly affected, and should not be
interpreted as pure generalisation effects in the novel band.

### 6.4 The novel band's class balance is unstable across partitions

| Partition | Novel n | Novel positive rate |
|---|---:|---:|
| r0 | 291 | 0.326460 |
| r1 | 291 | 0.295533 |
| r2 | 344 | 0.345930 |
| r3 | 336 | 0.297619 |
| r4 | 348 | 0.479885 |

The positive rate swings from 0.2955 to 0.4799 - a 0.184 range. The novel
band is not a stable population; it is whatever the particular scaffold
assignment happens to place there.

### 6.5 No difference-in-differences comparison is resolvable

All 13 degradation DiD comparisons are **inconclusive**. Every interval spans
zero. CI widths range from 0.022539 to 0.163992.

Selected rows:

| Comparison | DiD | CI |
|---|---:|---|
| `anova_4d` LR vs overlap s20261201 | +0.023800 | [-0.031601, +0.078684] |
| `anova_4d` LR vs overlap s20261202 | -0.009634 | [-0.045987, +0.029212] |
| `anova_4d` LR vs overlap s20261203 | -0.002220 | [-0.052734, +0.046387] |
| `anova_4d` LR vs sigmoid s20261201 | -0.006837 | [-0.030252, +0.017401] |
| `anova_4d` LR vs sigmoid s20261202 | -0.001005 | [-0.012698, +0.009841] |
| `anova_4d` LR vs sigmoid s20261203 | -0.004421 | [-0.021226, +0.010945] |
| `anova_8d` MLP vs overlap s20261201 | +0.008978 | [-0.073327, +0.089028] |
| `anova_8d` MLP vs overlap s20261202 | +0.034686 | [-0.046062, +0.117929] |
| `anova_8d` MLP vs overlap s20261203 | +0.004052 | [-0.074924, +0.079872] |
| `anova_8d` MLP vs sigmoid s20261201 | -0.011871 | [-0.073339, +0.045630] |
| `anova_8d` MLP vs sigmoid s20261202 | -0.036888 | [-0.102939, +0.025916] |
| `anova_8d` MLP vs sigmoid s20261203 | -0.010933 | [-0.067574, +0.042789] |
| `cls_768d` LightGBM vs `random_forest_combined` | -0.056761 | [-0.116363, +0.000147] |

**The single most interesting DiD row, `cls_768d` LightGBM versus
`random_forest_combined` at -0.056761 with CI [-0.116363, +0.000147], still
spans zero.** It is the largest effect measured and it is still not
resolvable. The honest conclusion is that this dataset cannot answer whether
SMILES-BERT representations degrade differently from fingerprints on novel
molecules.

### 6.6 The quantum arm's smaller degradation is a base effect

| Arm / model | Familiar AUROC | Novel AUROC | Degradation |
|---|---:|---:|---:|
| Fingerprint `random_forest_combined` | 0.883804 | 0.753142 | 0.130662 |
| SMILES-BERT `cls_768d` MLP | 0.798335 | 0.703826 | 0.094509 |
| Quantum `anova_4d` sigmoid s20261203 | 0.699497 | 0.654082 | 0.045415 |

The quantum arm degrades least, and it is also **worse in both bands**.
Reading its smaller drop as superior robustness is a base-effect error: a model
that starts near the base rate has less room to fall. The correct reading is
that the quantum arm is uniformly weaker.

### 6.7 Degradation is a robust qualitative finding; the fingerprint arm is the evidence

All 35 of 35 fingerprint model x partition cells show **positive** degradation,
from a minimum of 0.0486 to a maximum of 0.2142. The r0 values were validated
against the stored fingerprint-arm table: all 21 band sizes match and all 21
AUROCs match to a maximum deviation of 4.56e-07.

So "performance degrades on structurally unfamiliar molecules" is well
supported. The SMILES-BERT classical arm ranges -0.016920 to 0.095641 (median
0.044090) and the quantum arm 0.001321 to 0.072894 (median 0.044315), which
are much smaller and less consistent. Only the fingerprint arm's degradation
should be stated as a firm finding.

---

## 7. Environment and repository limitations

### 7.1 `requirements.txt` does not reproduce the environment that produced the results

| Package | `requirements.txt` pin | Installed in `.venv` |
|---|---|---|
| numpy | 2.4.6 | 1.26.4 |
| pandas | 3.1.0 | 2.2.3 |
| rdkit | 2026.9.1 | 2022.09.5 |

These are major-version mismatches on all three. A clean install from
`requirements.txt` would not reproduce this work. Correcting the file requires
approval and has **not** been done.

### 7.2 Six virtual environments exist

| Environment | Role |
|---|---|
| `.venv` | numpy 1.26.4, pandas 2.2.3, rdkit 2022.09.5, PennyLane 0.45.1 |
| `.venv-smilesbert` | has `torch` and `transformers`; `.venv` deliberately does not |
| `.venv-report` | **empty** |
| three others | auxiliary |

`torch` and `transformers` are absent from `.venv` **by design**, so any
script that needs the encoder must run under `.venv-smilesbert` while any
script that needs PennyLane must run under `.venv`. The two-model workflow is
not single-environment reproducible.

`.venv-report` being empty is a loose end: it is referenced as an environment
but contains nothing.

### 7.3 The load-bearing frozen-test artefacts are untracked

`git ls-files reports/` returns nothing. `git ls-files
results/smiles_bert_hybrid/final_test` returns nothing.

`git status --porcelain` reports 30 entries:

| Kind | Count | Paths |
|---|---:|---|
| Modified | 2 | `scripts/37_diagnose_quantum_kernel_signal.py`, `src/qktox/pennylane_kernel.py` |
| Untracked | 28 | `frontend/`; `paper/progress_reports/...audit.pdf`; `reports/`; `results/smiles_bert_hybrid/final_test/`; `results/smiles_bert_hybrid/fold_cv_independent_verification/`; `results/smiles_bert_hybrid/frozen_test_protocol/`; `results/smiles_bert_hybrid/methodology_audit/`; `scripts/audit_report_common.py`; `scripts/generate_model_inputs_audit_pdf.py`; `scripts/smiles_bert/12_...` through `27_band_spanning_addendum.py`; `src/qktox/smiles_bert/fold_cv.py`; `tests/test_pennylane_kernel_encoding_default.py`; `tests/test_smiles_bert_fold_cv_leakage.py` |

**Every artefact that supports the headline [TEST] result is untracked.**
This is the most urgent outstanding repository action, and it is
approval-gated: no commit has been made.

### 7.4 Tracked documentation is stale

`docs/limitations.md` contains several statements that are no longer true:

| Section | Stale claim | Current state |
|---|---|---|
| §4 | The quantum fidelity kernel is at chance, AUROC 0.4906 | Refers to the defective summation encoding; the corrected projected kernel reaches 0.716567-0.722293 |
| §5 | The frozen test partition was never read for the quantum arm | All 12 quantum [TEST] rows exist and were verified |
| §6 | A stale VQC-versus-classical table | Superseded by document 05 |
| §7 | No test-partition evaluation exists; every classical number is training-side | The 36-row [TEST] table exists |
| §8 | `anova_4d` was never swept | It has since been swept |
| §14 | Every classical and quantum number is training/validation-only | The [TEST] table exists |

`docs/reproducibility.md` and `docs/data_dictionary.md` are also stale or
incomplete. Correcting tracked documentation requires approval and has not been
done.

### 7.5 The current test-suite state

| Item | Value |
|---|---|
| Test files under `tests/` | 39 `.py` files |
| Verified run | **369 passed, 2 skipped, 7 warnings** |
| Skips | Qiskit is absent from `.venv` |
| Warnings | scikit-learn `penalty` deprecation; LightGBM feature-name warnings |

Older project documents report 357 passed or 311 passed. **The current verified
figure is 369 passed, 2 skipped.** The stale figures appear in older gap and
status documents; the current reproducibility documentation uses 369.

### 7.6 No LaTeX toolchain

`pdflatex`, `xelatex`, `latexmk` and `tectonic` are all absent. Any PDF output
must be produced by a non-LaTeX route. The existing PDF in
`paper/progress_reports/` was generated by a Python script
(`scripts/generate_model_inputs_audit_pdf.py`).

---

## 8. Statements in the existing package that need tighter wording

These are not errors of fact in the sense of a wrong number. They are
statements that are true under one reading and misleading under another. They
are listed here so that no reader of documents 01-09 is misled, and they are
the wording items that should be corrected before journal submission.

### 8.1 "Quantum costs 2-4x the classical models"

This is only approximately compatible with comparison against **random
forest**, and it is not a universal ratio. Measured quantum-minimum-fit
divided by classical-fit, by representation and estimator:

| Representation | Classical estimator | Ratio range |
|---|---|---|
| `anova_4d` | Logistic regression | 599.51 - 1270.64x |
| `anova_4d` | Random forest | 1.64 - 3.48x |
| `anova_4d` | LightGBM | 42.60 - 90.30x |
| `anova_4d` | MLP | 5.54 - 11.75x |
| `anova_8d` | Logistic regression | 572.15 - 1280.33x |
| `anova_8d` | Random forest | 1.48 - 3.31x |
| `anova_8d` | LightGBM | 18.09 - 40.48x |
| `anova_8d` | MLP | 3.99 - 8.94x |

The underlying fit times: `anova_4d` classical logistic regression 0.015084 s,
random forest 5.500922 s, LightGBM 0.212259 s, MLP 1.631632 s, against quantum
9.043147-19.166659 s; `anova_8d` classical 0.013402 / 5.186643 / 0.423868 /
1.920457 s against quantum 7.668060-17.159349 s.

**Correct wording:** the quantum arm costs between about 1.5x and about 1,280x
the classical arm depending on which classical estimator is the reference.
"2-4x" holds only against random forest.

### 8.2 "The quantum arm never beats the best classical model on matched features"

On [TEST], matched `anova_4d`:

| Arm | Model | AUROC |
|---|---|---:|
| Classical | Logistic regression | 0.685541 |
| Classical | Random forest | 0.665990 |
| Classical | LightGBM | 0.662908 |
| Classical | MLP | **0.686826** |
| Quantum | Best (sigmoid, seed 20261203) | **0.688789** |

Best classical minus best quantum = **-0.001963**. The raw quantum point
estimate is 0.001963 **higher**.

On matched `anova_8d` the sign reverses: best classical 0.695800 (random
forest) minus best quantum 0.673913 = **+0.021887**.

**Correct wording:** on matched features the quantum arm never beats the best
classical model by a statistically significant or practically meaningful
margin. The `anova_4d` point estimate is 0.001963 above the best classical
model, which is inside the 0.01 equivalence bound and is classified as
practically equivalent. Stating the raw comparison as "never beats" is
technically false for `anova_4d`.

Across all arms: mean test AUROC over the 12 quantum rows is 0.656615; over the
20 reduced classical rows it is 0.686652.

### 8.3 The q4 `zz` row is described as using four features

It uses three (§4.5). Existing investigation text should be corrected.

### 8.4 "`projected_q10_r1_linear` and `r2` are identical"

They are identical on 18 discrimination/classification metric columns and differ
on Brier/log-loss by up to 2.29e-06 (§4.6). "Identical in every stored column"
is wrong.

### 8.5 The `+0.006389` kernel margin

It is a **per-partition best-map** selection. Fixed-map margins are +0.000662,
-0.000219 and -0.028331 (§5.4). Any text quoting +0.006389 must also disclose
the selection structure.

### 8.6 The package index

`documentation_package/README.md` declared twelve documents while only ten
existed. Documents 10-12 are written as part of this final phase; the index is
correct as of this document's date.

---

## 9. The complete list of what this work cannot claim

1. It cannot state the IC50 threshold that defined the labels.
2. It cannot claim any potency, dose-response or rank-ordering result.
3. It cannot claim five independent replications; it has five views of one
   benchmark.
4. It cannot claim independent external validation; the only external set
   examined overlaps the benchmark by 74.7 per cent.
5. It cannot claim any result from quantum hardware.
6. It cannot claim anything about noise robustness on a real device.
7. It cannot claim fine-tuned transformer performance; the encoder is frozen.
8. It cannot claim a quantum advantage in any arm, at any representation, on
   any partition.
9. It cannot claim the quantum arm is cheaper; it is between 1.5x and 1,280x
   more expensive depending on the classical reference.
10. It cannot claim the quantum arm is more robust on novel molecules; it is
    uniformly weaker, and its smaller degradation is a base effect.
11. It cannot claim any novel-band difference smaller than about 0.10 AUROC.
12. It cannot claim that SMILES-BERT and fingerprint representations degrade
    differently on novel molecules; all 13 DiD intervals span zero.
13. It cannot claim the projection seed was varied; it was fixed at 20260913.
14. It cannot claim the across-seed spread is the full variability; it is a
    lower bound.
15. It cannot compare overlap and sigmoid readouts on any threshold-dependent
    metric.
16. It cannot claim a kernel-level p-value; no kernel OOF predictions exist.
17. It cannot claim the classical kernels had a fair C search; they received
    C = 1.0 only while quantum maps received four values.
18. It cannot claim the projected encoding restores Tanimoto similarity
    generally; it does so for q8 and q10 and not for q12 and q16.
19. It cannot claim the test suite verifies gradient correctness or
    information preservation; those were demonstrated once and not promoted.
20. It cannot claim the repository is reproducible from `requirements.txt`.
21. It cannot claim the frozen-test artefacts are under version control; they
    are untracked.
22. It cannot claim the tracked documentation is current; `docs/limitations.md`,
    `docs/reproducibility.md` and `docs/data_dictionary.md` are stale.
23. It cannot claim the corrected CV changed a selection; it did not.
24. It cannot claim the corrected statistics changed a p-value, an interval or
    a classification; they did not.

---

## 10. What was not done

- No experiment was run for this document. No model was trained. No
  configuration was changed.
- No branch was switched, merged, reset or pushed. No commit was made.
- No test label, test prediction or frozen artefact was read for the purpose
  of changing anything.
- No existing file in `reports/final/` was modified or overwritten.
- The four approval-gated repository actions remain **pending**:
  1. Commit the 30 untracked/modified paths.
  2. Correct `requirements.txt`.
  3. Edit the stale tracked documents.
  4. Apply the wording corrections in §8 to documents 01-09.
- No attempt was made to hide or soften a limitation. Every item above was
  measured, and the measurement is stated alongside it.
