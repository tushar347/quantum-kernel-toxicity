# Quantum Implementation Investigation

**Date:** 2026-12-17
**Phase:** 2.3 of the final-completion programme
**Scope:** the six quantum implementation issues named in the directive — the
`FeatureMapSpec.name` summation-encoding default, the diagnostic-script default,
overlap reference-state preparation, overlap readout calibration, the fixed
projection seed, and the gradient and input-sensitivity checks.
**Method:** measurement. Every claim below was produced by executing the code
and reading the result, not by reading the code alone.

**Nothing was retrained. No stored result, prediction, split or label was
modified. No quantum configuration was changed.**

This document supersedes the reasoning in `QUANTUM_IMPLEMENTATION_AUDIT.md`
where the two disagree. That file is retained unchanged; where it was wrong,
this file says so and shows the measurement that corrects it.

**Severity key**
- **P0** — affects the correctness of a reported number, or hands a future
  caller a silently wrong answer.
- **P1** — a reported number is real, but what it measures is narrower than a
  reader would assume.
- **P2** — a limitation to disclose that invalidates nothing.

---

## Summary

| # | Issue | Severity | Stored results affected? | Fixed here? |
|---|---|---|---|---|
| 1 | `reps` cannot move a projected fidelity kernel | **P1** | **Yes** — two of 12 stored kernel rows are the same measurement | No, and not fixable; documented |
| 2 | Reference-state cache key ignores matrix content | **P0** (latent) | No — no production call site triggers it | **Yes** |
| 3 | Summation-encoding default | **P0** (latent) | No — every caller passes `name` | **Yes** |
| 4 | Diagnostic-script default | **P0** (latent) | No | **Yes** |
| 5 | Overlap reference states use untrained theta | **P1** | No | No, and the audit's reasoning was wrong — corrected below |
| 6 | Overlap readout calibration | **P0** (reporting) | No | No — reporting rule, already in force |
| 7 | Fixed projection seed | **P1** | No | No — needs an experiment that was not approved |
| 8 | Gradient and input-sensitivity checks | **P2** | No — both are correct | No |
| 9 | RDKit + `lightning.qubit` segfault | **P0** (environment) | No | No — native, not fixable from Python |

Three defects were fixed. Six were characterised and left as they are, for
reasons given. One measured fact corrects an explanation in the earlier audit.

---

## 1. `reps` cannot move a projected fidelity kernel (P1, affects stored rows)

### What was measured

The stored kernel benchmark reports twelve quantum feature maps, two of which
are `projected_q10_r1_linear` and `projected_q10_r2_linear`. Across all 20
rows of each (5 splits × 4 values of `C`), they agree **exactly**:

| Metric group | Max absolute difference, r1 vs r2 |
|---|---|
| accuracy, precision, recall, F1, macro-F1, balanced accuracy, MCC, AUROC, AUPRC — mean and std | **0.0** on all 18 columns, 0 of 20 rows differ |
| brier_score_mean / std, log_loss_mean / std | 6.5e-07 to 2.3e-06 |

They are not two depths of the same map. They are the same measurement
reported twice.

### Why

`build_projected_feature_map` applies its extra layers after the encoding, and
those layers depend on neither the input nor any trainable parameter — the
rotation angles are the constants `0.25 * (wire + 1) * (layer + 1) * 0.1`. So
the circuit has the form

```
|psi(x, reps)> = W(reps) E(x) |0>
```

with `W` a fixed unitary. The fidelity kernel is then

```
|<W psi(x) | W psi(x')>|^2 = |<psi(x) | psi(x')>|^2
```

because `W` is unitary and cancels. `reps` is structurally invisible to this
kernel.

### Measured confirmation

| Quantity | reps=1 vs reps=2 |
|---|---|
| Prepared states, max absolute amplitude difference | **0.296** |
| State Gram matrices, max absolute difference | **6.7e-16** |
| Fidelity kernel matrices, max absolute difference | **1.3e-15** |

The states genuinely differ, so this is not a parameter that does nothing. The
inner products are preserved exactly, which is what makes the kernel identical.

### The contrast that makes it a property, not a bug

`hamming` does move the kernel under `reps` (max difference 0.0727), because
its extra layers carry input-dependent rotations. The invariance is specific to
`projected`.

### Why this is not fixable

The only way to make `reps` matter would be to interleave the encoding with the
rotation layers. That is a different circuit, and changing it would invalidate
every stored `projected` row. It is not a defect to be repaired; it is a
property of the map that must be described correctly.

### Consequence for the stored benchmark

The `projected_q10_r2_linear` row is redundant. Any comparison that reads it as
a depth effect is reading nothing. The `hamming_q4_r2_linear` and
`angle_q4_r2_linear` rows **are** genuine depth comparisons.

**Reporting rule:** a `projected` row with `reps != 1` is the same measurement
as `reps = 1` and must never be presented as a depth comparison.

---

## 2. Reference-state cache key ignores matrix content (P0, latent — **fixed**)

### What was found

`reference_states` cached prepared states under

```python
key = (spec.name, spec.qubits, spec.reps, spec.entanglement,
       int(reference.shape[0]), cache_token or "")
```

The key contains the reference matrix's **row count** but not its contents.
Two different reference matrices of the same length, passed under one token,
collided, and the second call silently received the first call's states.

### Measured before the fix

| Call | Fidelity |
|---|---|
| Molecule A vs B (one bit apart), token `x` | 1.000000 |
| Molecule A vs C (disjoint bits), token `x` | **1.000000** |
| Molecule A vs C, fresh token (correct) | **0.235306** |

The wrong answer is not a small perturbation. It is the identity.

### No stored result was affected

Every production call site passes a token that is unique per reference matrix:

- `31_benchmark_quantum_kernel.py` — `{split}_{spec.label()}_{len(sampled)}`;
  the reference is always the same `features` within one key, so a hit is
  correct. Verified: a reused token with the same reference and different
  queries reproduces a cache-bypassed computation to 1e-15.
- `34_run_ensembles.py` — `ens_train_{seed}` / `ens_pred_{seed}`, both against
  the same `x_train`.
- `37_diagnose_quantum_kernel_signal.py` — `-train`, `-valid`, `-rand-train`,
  `-rand-valid`; the prefix separates real from random reference matrices.

### The fix

The key now includes a SHA-256 digest of the reference matrix and its width.
Verified after the fix: the colliding pair returns 0.235306, matching the
correct value, and identical input still returns identical states, so the cache
still works.

### Why it was worth fixing anyway

The failure is silent, and a new caller has no way to know the key is unsound.
The cost of the fix is one hash pass over a matrix, negligible beside preparing
the states.

---

## 3 and 4. Summation-encoding default, and the diagnostic script (P0, latent — **fixed**)

### What was measured, more precisely than the earlier audit stated

The earlier audit described the summation defect as collapsing 2,048 bits into
eight angles. That is correct but incomplete. Measured directly:

| Map | Input bits that change the fidelity kernel (of 2,048) |
|---|---|
| `hamming` | 2,048 |
| `angle` | 2,048 |
| **`zz`** | **7** — indices `[0, 1, 2, 3, 4, 5, 6]` |
| `projected` | 2,048 |

`zz` is not a summation map at all. Its entangling layer rotates by
`2.0 * x[left]` for each `left` in the entanglement pairs, and linear
entanglement on eight qubits is `[(0,1), …, (6,7)]`. It reads exactly seven
input features and discards the other 2,041 before the circuit sees them.
Flipping any of them leaves the state bit-for-bit identical. 200 random
fingerprint pairs differing only in bits at index ≥ 8 produced **zero** state
difference in 200 of 200 cases.

The `zz_q4_r1_linear` row in the stored benchmark is therefore a kernel over
four input features, not over a fingerprint.

### The defect the default handed out

For a pair of fingerprints sharing every set bit but one:

| Map | Fidelity between the two different molecules |
|---|---|
| `hamming` | 1.000000 |
| `angle` | 1.000000 |
| `zz` | 1.000000 |
| **`projected`** | **0.807698** |

And for two molecules sharing no bits at all:

| Map | Fidelity |
|---|---|
| `hamming` | 0.746112 |
| `angle` | 0.960567 |
| `zz` | 0.007263 |
| **`projected`** | **0.000858** |

The summation maps cannot express dissimilarity for sparse fingerprints: the
per-qubit sums of two sparse vectors are both near zero, so both rotation
angles sit near zero and the fidelity stays high. The projected map uses the
whole range. This is the mechanism behind the measured kernel-versus-Tanimoto
correlation of 0.043 for summation against 0.918 for projected.

### The changes

1. `FeatureMapSpec.name` now defaults to `"projected"` instead of `"hamming"`.
2. `scripts/37_diagnose_quantum_kernel_signal.py` now defaults `--feature-map`
   to `projected`, and prints a warning naming the defect when a summation map
   is selected, and when `projected` is selected with `reps != 1`.
3. `tests/test_pennylane_kernel_encoding_default.py` pins all of the above.

### Why this changes no stored result

All 14 `FeatureMapSpec` constructions in the repository pass `name` explicitly
(13 on the same line, one on the following line). The default was unreachable
in-repo. Every stored artefact records its map name — `QUANTUM_KERNEL_BENCHMARK.csv`
carries a `feature_map` column with 14 distinct labels, the manifest lists each
spec in full, and every stored diagnostic JSON records `feature_map`. A reader
replaying a stored run passes the recorded name, so nothing becomes
unreproducible.

The summation maps are retained, because the stored benchmark reports them as
comparison rows.

---

## 5. Overlap reference states use untrained theta (P1 — the audit's reasoning was wrong)

### What the earlier audit said

> `select_reference_states` is deterministic given the data and the seed, so the
> reference set is identical for every seed. The across-seed spread therefore
> measures theta and head initialisation only.

The conclusion is right. The stated reason is wrong, and the difference matters.

### What was measured

| Quantity | Seed 20261201 | 20261202 | 20261203 |
|---|---|---|---|
| `theta0[0,0]` from `_initial_theta` | +0.083322 | −0.061032 | +0.168900 |
| Reference molecule indices (16) | identical across all three seeds | | |

So the seeds do produce different theta. Yet the selection is identical. The
audit assumed the selection was seed-determined; it is not — it is
**theta-invariant**, and that is a stronger statement.

### The mechanism

With `reuploads = 1`, `build_state_circuit` prepares
`|psi(x, theta)> = W(theta) E(x)|0>` — the encoding happens once, then the
variational layers. So for any two molecules,

```
<psi(x_i) | psi(x_j)> = <0| E(x_i)+ W+ W E(x_j) |0> = <0| E(x_i)+ E(x_j) |0>
```

which does not contain theta. `select_reference_states` ranks molecules by
their inner product with a class centroid, and every one of those inner
products is theta-invariant. The `theta` argument of that function therefore
**cannot change the selection, for any theta**.

### Verified directly

| Trial | Selection identical to baseline? | State max diff | Centroid-score Spearman vs baseline |
|---|---|---|---|
| theta = +1.0 | yes | 0.916 | 1.000000 |
| theta = −1.5 | yes | — | — |
| theta = zeros | yes | — | — |
| 5 random thetas in [−π, π] | yes, all 5 | 0.90 – 1.22 | 1.000000, all 5 |

The states move substantially (up to 1.22 in amplitude) and the ranking does
not move at all. The boundary of the effect is `reuploads`: with
`reuploads = 3`, the Gram matrix differs by 0.711, so interleaving the encoding
with theta does break the invariance. The production configuration uses
`reuploads = 1`, so the invariance holds exactly.

### What this changes about the interpretation

The audit's practical conclusion stands: the across-seed spread of the overlap
arm measures theta and head initialisation, not the reference set. But the
consequence is stronger than the audit implied.

- The reference **molecules** are a deterministic function of the training data
  alone, identical for every seed and every theta. They are not seed-dependent
  at all.
- The reference **states** do differ across seeds (max difference 0.168),
  because they are prepared with each run's `reference_theta`.
- The audit's proposed fix — re-selecting references with the trained theta —
  **cannot work**. Selection is theta-invariant, so re-selecting with the
  trained theta would return the same 16 molecules. The only change a second
  pass could make is to the reference *states*, not to which molecules are
  chosen.

### What remains true

The reference states are prepared by an untrained circuit, so the readout
measures the fidelity between a trained query state and an untrained reference
state. That is a genuine P1 limitation and it is correctly recorded in
`FROZEN_TEST_PROTOCOL.json` under
`inherited_defects.reference_states_prepared_with_untrained_theta`. The
corrected framing is: the reference *frame* is fixed and arbitrary, and it is
the same set of molecules for every run.

---

## 6. Overlap readout calibration (P0 — reporting rule, already in force)

### Measured on the frozen test predictions (n = 2,165 per row)

| Representation | Readout | Seed | Mean | Std | Width | Fraction ≥ 0.50 |
|---|---|---|---|---|---|---|
| anova_4d | overlap | 20261201 | 0.5351 | 0.0135 | 0.0660 | 0.9921 |
| anova_4d | overlap | 20261202 | 0.4703 | 0.1140 | 0.4202 | 0.4836 |
| anova_4d | overlap | 20261203 | 0.4916 | 0.0062 | 0.0224 | 0.1182 |
| anova_4d | sigmoid | 20261201 | 0.4889 | 0.1398 | 0.6079 | 0.4351 |
| anova_4d | sigmoid | 20261202 | 0.4906 | 0.1401 | 0.6336 | 0.4305 |
| anova_4d | sigmoid | 20261203 | 0.4832 | 0.1365 | 0.5712 | 0.4120 |
| anova_8d | overlap | 20261201 | 0.5259 | 0.0125 | 0.0573 | 0.9755 |
| anova_8d | overlap | 20261202 | 0.4703 | 0.0157 | 0.0706 | 0.0443 |
| anova_8d | overlap | 20261203 | 0.5201 | 0.0119 | 0.0527 | 0.9390 |
| anova_8d | sigmoid | 20261201 | 0.4941 | 0.1300 | 0.5569 | 0.4522 |
| anova_8d | sigmoid | 20261202 | 0.4905 | 0.1431 | 0.6436 | 0.4827 |
| anova_8d | sigmoid | 20261203 | 0.5000 | 0.1311 | 0.5627 | 0.4979 |

Mean standard deviation, sigmoid ÷ overlap: **3.1×** on anova_4d and **10.1×**
on anova_8d.

The mechanism is the same as the summation defect in §3, one level up. The
overlap readout's features are squared fidelities, which live in [0, 1] and
cluster tightly for a fixed reference frame, so the linear head's logits have
small variance and the sigmoid output is compressed. The AUROC is rank-based
and survives; a metric evaluated at a fixed 0.50 cut does not.

### The reporting rule

**An overlap-readout F1, MCC or balanced accuracy at a fixed 0.50 must never be
compared against a sigmoid-readout value at the same threshold.** Compare the
two readouts by AUROC, AUPRC, Brier score or log loss — all of which are in
`TEST_METRICS.csv`.

The evidence: anova_8d overlap seed 20261202 has AUROC 0.5875 and MCC 0.0083.
An MCC of 0.0083 is indistinguishable from a coin flip while the AUROC is
clearly above chance. The two are not contradicting each other; the threshold
lands arbitrarily relative to a 0.07-wide probability band.

---

## 7. Fixed projection seed (P1 — unchanged, needs an unapproved experiment)

### Measured

`build_state_circuit` calls `multi_projection_matrix(n_features, width)`
without a seed, so the module default 20260913 is used for every run.

| Check | Result |
|---|---|
| Encoding-only states, seed 20261201 vs 20261202 (theta zeroed) | max abs difference **0.0** |
| `multi_projection_matrix(4, 16, seed=20260913)` vs `seed=20260914` | matrices differ by 1.61 |
| `reduced_checksum` and `angle_checksum` across all 12 quantum rows | one value per representation, identical across 3 seeds and both readouts |

So the projection is genuinely fixed. The across-seed spread of the quantum arm
measures theta and head initialisation only.

### Measured boundary

| Quantity | Seed 20261201 vs 20261202 |
|---|---|
| Sigmoid readout observable matrix | differs by 0.233 |

So theta does move the sigmoid features, and the across-seed spread is real —
it is simply narrower than the spread of the whole configuration.

### Not fixed

Adding a `projection_seed` field with the current value as its default would
preserve every stored result bit-for-bit, and a five-seed sweep costs about four
minutes. It was **not** approved, so it was not run. Recorded in
`FROZEN_TEST_PROTOCOL.json` under
`inherited_defects.projection_seed_not_wired_to_run_seed`.

**Interpretation rule, already in force:** projection seeds are different
initialisations of a random-feature map, not independent dataset replicates. A
spread across them is the spread of the map, not evidence about the population.

---

## 8. Gradient and input-sensitivity checks (P2 — both correct)

Both gates are implemented as hard failures on training rows only
(`06_run_quantum.py:397-417`) and both pass on the stored manifest.

Stored results for anova_4d and anova_8d:

| Check | Result |
|---|---|
| Circuit parameters receiving gradient | 8 of 8, both representations |
| Head parameters receiving gradient | 8 of 8, both representations |
| Reduced dimensions influencing the circuit | 4 of 4 and 8 of 8 |
| Smallest per-dimension change | 2.5e-04 |

Two limitations stand, and are the same as the earlier audit recorded:

1. The gradient check verifies **existence**, not **correctness**. A circuit
   with a wrong analytic gradient would pass. A finite-difference cross-check is
   not present.
2. The sensitivity check confirms each dimension **reaches** the circuit, not
   that it carries distinguishable information. The PauliZ readout that lost the
   Tanimoto correlation entirely (−0.006) while the state fidelity kept it
   (+0.828) would pass an input-sensitivity gate.

Neither was changed. The existing gate is sound; these are extensions.

---

## 9. RDKit + `lightning.qubit` segfault (P0, environment — not fixable here)

### What was measured

Importing RDKit and then executing **any** `lightning.qubit` circuit segfaults
the interpreter. This is a native-library conflict, not a Python error.

| Condition | Result |
|---|---|
| `lightning.qubit` alone, 8 qubits, no RDKit | exit 0 |
| `default.qubit` with RDKit loaded, 8 qubits | exit 0 |
| `lightning.qubit` + RDKit, 8 qubits | **segfault (exit 139)** |
| `lightning.qubit` + RDKit, 4 qubits | **segfault** |
| `lightning.qubit` + RDKit, Hadamard + RZ gates | **segfault** |
| `lightning.qubit` + RDKit, AmplitudeEmbedding | **segfault** |
| RDKit imported before PennyLane | **segfault** |
| PennyLane imported before RDKit | **segfault** |
| `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, all three | **segfault** |
| Any RDKit submodule (`Chem`, `AllChem`, `rdFingerprintGenerator`, bare `rdkit`) | **segfault** |

### It predates this investigation

Reproduced with `src/qktox/pennylane_kernel.py` and
`scripts/37_diagnose_quantum_kernel_signal.py` stashed to their committed state.
The fault is unchanged. Nothing in this phase caused it.

### Scope

`build_feature_map` and `build_projected_feature_map` both hard-code
`qml.device("lightning.qubit", ...)`. Every caller that also imports RDKit —
which is all three production scripts, `31`, `34` and `37` — is affected.

**No stored result is affected**, because those results were computed on an
environment where the conflict did not occur. The stored benchmark is intact and
reproducible in principle; it is not reproducible on this machine by that route.

The SMILES-BERT quantum arm is **not** affected: `VQCSpec.device` defaults to
`default.qubit`, and that path was verified to execute with RDKit loaded.

### How the guard tests handle it

`tests/test_pennylane_kernel_encoding_default.py` redirects the device to
`default.qubit` for its own tests. The two devices are numerically identical
for an ideal simulation, and the repository already relies on that when it runs
the overlap readout on `default.qubit`. The assertions are about which gates a
map applies, not about the simulator, and the measured numbers match those taken
on `lightning.qubit` directly.

A test in that file runs the `lightning.qubit` probe in a subprocess, so a
segfault cannot take the session down, and fails if the conflict is ever fixed —
pointing at this note as stale.

### Why it is not fixed

It is a conflict between two prebuilt binary libraries. Resolving it needs an
environment change — a different RDKit or `pennylane-lightning` build — which is
outside what this investigation may do, and the earlier audit's standing rule
for this project is never to install packages.

---

## What was changed

| File | Change | Effect on stored results |
|---|---|---|
| `src/qktox/pennylane_kernel.py` | `FeatureMapSpec.name` default → `"projected"`; class docstring records the `reps` invariance; `build_projected_feature_map` docstring corrected from "trainable rotation layer" to "fixed rotation layer" and records the measured invariance | None — every caller passes `name` |
| `src/qktox/pennylane_kernel.py` | `reference_states` cache key now includes a SHA-256 digest and width of the reference matrix | None — verified identical for all three production call patterns |
| `scripts/37_diagnose_quantum_kernel_signal.py` | `--feature-map` default → `"projected"`; warnings added for summation maps and for `projected` with `reps != 1` | None — stored diagnostics record their own map |
| `tests/test_pennylane_kernel_encoding_default.py` | New, 12 tests | None |

## What was not changed

- No quantum experiment was run. The projection-seed sweep and the
  overlap-readout calibration study were not approved and were not started.
- No historical quantum configuration was altered.
- No stored result, prediction, split, label or novelty column was modified,
  overwritten or deleted.
- The overlap readout's reference-state preparation was **not** changed. The
  audit's proposed fix cannot work — see §5 — and the real limitation is
  already recorded in the frozen protocol.
- No package was installed.

## The two reporting rules this investigation adds

1. **A `projected` feature-map row with `reps != 1` is the same measurement as
   `reps = 1`.** The stored benchmark's `projected_q10_r1_linear` and
   `projected_q10_r2_linear` rows are numerically identical on every
   threshold-dependent metric and must never be read as a depth comparison.
2. **The `zz` map reads only `qubits − 1` of the 2,048 fingerprint bits.** Its
   stored row is a kernel over seven input features, not over a fingerprint.
