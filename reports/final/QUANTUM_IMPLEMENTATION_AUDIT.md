# Safe Quantum Implementation Audit

**Date:** 2026-12-17
**Scope:** Phase 5 of the master audit — the six known quantum implementation issues
**Method:** Code reading and analysis of already-computed results. **No experiment was
run. No quantum configuration was changed. No historical result was modified.**

**Severity key**
- **P0** — affects correctness of a reported number and can be fixed cheaply without
  invalidating stored results.
- **P1** — affects the *interpretation* of a reported number. The number is real; what it
  measures is narrower than a reader would assume.
- **P2** — a real limitation that should be disclosed but does not invalidate anything.

---

## Issue 1 — Overlap readout calibration (P0)

### What the code does

`train_vqc` (`src/qktox/pennylane_vqc.py:598-621`) builds 16 reference states from
training molecules, then a linear head maps the 16 overlap features to a logit, then a
sigmoid produces the probability. Nothing in the training loop calibrates where 0.50
falls on that probability scale.

### Measured effect

The test-set probability distributions show the problem directly
(`results/smiles_bert_hybrid/final_test/TEST_PREDICTIONS_quantum.csv`, n = 2,165):

| Representation | Readout | Seed | Mean | Std | Min | Max | Fraction ≥ 0.50 |
|---|---|---|---|---|---|---|---|
| anova_4d | **overlap** | 20261201 | 0.5351 | 0.0135 | 0.4957 | 0.5617 | **0.9921** |
| anova_4d | **overlap** | 20261202 | 0.4703 | 0.1140 | 0.1885 | 0.6087 | 0.4836 |
| anova_4d | **overlap** | 20261203 | 0.4916 | **0.0062** | 0.4812 | 0.5036 | **0.1182** |
| anova_4d | sigmoid | 20261201 | 0.4889 | 0.1398 | 0.2201 | 0.8281 | 0.4351 |
| anova_4d | sigmoid | 20261202 | 0.4906 | 0.1401 | 0.2101 | 0.8437 | 0.4305 |
| anova_4d | sigmoid | 20261203 | 0.4832 | 0.1365 | 0.2294 | 0.8005 | 0.4120 |
| anova_8d | **overlap** | 20261201 | 0.5259 | 0.0125 | 0.4937 | 0.5509 | **0.9755** |
| anova_8d | **overlap** | 20261202 | 0.4703 | 0.0157 | 0.4408 | 0.5114 | **0.0443** |
| anova_8d | **overlap** | 20261203 | 0.5201 | 0.0119 | 0.4906 | 0.5433 | **0.9390** |
| anova_8d | sigmoid | 20261201 | 0.4941 | 0.1300 | 0.2647 | 0.8216 | 0.4522 |
| anova_8d | sigmoid | 20261202 | 0.4905 | 0.1430 | 0.1647 | 0.8083 | 0.4827 |
| anova_8d | sigmoid | 20261203 | 0.5000 | 0.1311 | 0.2357 | 0.7984 | 0.4979 |

The overlap readout produces probability distributions **one to two orders of magnitude
narrower** than the sigmoid readout. Seed 20261203 on anova_4d has a standard deviation
of 0.0062 — the entire test set is compressed into a 0.022-wide band around 0.49.

The consequence at a fixed 0.50 threshold is catastrophic for the threshold-dependent
metrics:

| Model | Test AUROC | Test F1 | Test MCC |
|---|---|---|---|
| anova_4d overlap s20261201 | 0.6576 | 0.6497 | **0.0332** |
| anova_4d overlap s20261203 | 0.6714 | **0.2822** | 0.1715 |
| anova_8d overlap s20261201 | 0.6081 | 0.6483 | **0.0388** |
| anova_8d overlap s20261202 | 0.5875 | **0.0844** | **0.0083** |
| anova_4d sigmoid s20261203 | 0.6888 | 0.6022 | 0.2876 |

An MCC of 0.0083 is indistinguishable from a coin flip, yet the same model's AUROC is
0.5875 — clearly above chance. The two metrics are not contradicting each other. The
ranking is real; the *threshold placement* is arbitrary, because the probabilities sit
in a band that does not straddle 0.50 in a useful way.

### Why AUROC survives and F1/MCC do not

AUROC is rank-based, so it is invariant to any monotone rescaling. F1, MCC and balanced
accuracy are evaluated at a specific cut point. When the probability spread is 0.022 and
the cut point is fixed at 0.50, the cut falls almost anywhere relative to the
distribution — 99.2% above it for one seed, 4.4% above it for another. The metric is
measuring where 0.50 happens to land, not whether the model discriminates.

### Recommended correction

Do **not** change the stored results. Instead:

1. **Report the overlap readout's threshold-dependent metrics only alongside its
   probability spread**, and state explicitly that they are not comparable with the
   sigmoid readout's at a common threshold. The current `TEST_METRICS.csv` already
   carries `test_brier_score` and `test_log_loss`, which are the appropriate
   threshold-free calibration measures for this comparison.
2. **Add a training-side calibration step as a separate, new configuration** — fit a
   Platt or isotonic calibrator on the training-side out-of-fold predictions of the
   overlap readout, then apply it unchanged to test. This is a *new* configuration
   (`overlap_calibrated`), not a modification of the existing one.
3. **Never compare an overlap-readout F1 against a sigmoid-readout F1 at 0.50.** This is
   the single most important reporting rule from this audit.

---

## Issue 2 — Untrained reference states (P1)

### What the code does

`train_vqc` (`pennylane_vqc.py:606-613`):

```python
reference_theta = _initial_theta(spec, n_parameters)
reference_features = select_reference_states(
    spec, x_train, y_train, n_references=16, theta=reference_theta,
)
```

`_initial_theta` (line 377) draws a fresh `rng.uniform(-0.25, 0.25)` from `spec.seed` —
the *initial* circuit parameters, before any training. The 16 reference states are
therefore prepared by an **untrained** circuit.

`select_reference_states` (line 383) uses that untrained circuit to compute states for
every training molecule, picks the molecules nearest each class centroid *in that
untrained state space*, and returns their **feature vectors** (not their states). The
states are then prepared once, at line 614-620, again with `reference_theta`, and held
fixed for the whole training run.

### Effect

The overlap readout computes `|<psi(x; theta_trained) | ref_j; theta_untrained>|^2`. The
query state evolves during training; the reference states never do. So the readout
measures the fidelity between a *trained* state and an *untrained* state.

This is not a bug in the sense of producing a wrong number — the function is
deterministic and the references are training-only, so no leakage occurs. But it means:

- The 16 readout features are similarities against an arbitrary fixed frame, not
  against a learned one. The head can still learn a useful linear combination — and it
  does, since the overlap arm reaches AUROC 0.6576-0.6714 on anova_4d — but the
  features are not what the docstring implies ("the molecules closest to the class
  centroids in the encoded space" is true only of the *untrained* encoded space).
- `select_reference_states` is deterministic given the data and the seed, so the
  reference set is identical for every seed. The across-seed spread therefore measures
  theta and head initialisation only.
- The reference selection is class-balanced by construction (8 per class), which is a
  reasonable design choice and is not affected.

### Recommended correction

Treat this as a **new configuration**, never a fix to the existing one:

1. Add a `reference_theta_source` field to `VQCSpec` with values `"initial"` (current
   behaviour, the default) and `"trained"` (re-select references after training).
2. The `"trained"` variant needs a second training pass, because the references change
   the readout features which change the head which changes the loss. A single-pass
   approximation would be: train with initial references, then re-select references
   with the trained theta, then refit only the head.
3. Report both. The comparison of `"initial"` against `"trained"` is a legitimate
   ablation and would answer whether the untrained frame costs anything.
4. **Do not re-run the existing 12 quantum configurations.** Their results are correct
   for the configuration they declare; the configuration just needs to be *described*
   accurately, and it is — `FROZEN_TEST_PROTOCOL.json` records this under
   `inherited_defects.reference_states_prepared_with_untrained_theta`.

---

## Issue 3 — Fixed projection seed (P1)

### What the code does

`projection_matrix(n_features, n_outputs, seed=20260913)` (line 117) and
`multi_projection_matrix(..., seed=20260913)` (line 133) both default to seed
**20260913**.

`build_circuit` (lines 175-182) and `build_state_circuit` (lines 300-305) call them
**without passing a seed**:

```python
projection = multi_projection_matrix(
    n_features, spec.qubits * spec.projections_per_qubit
)
```

`VQCSpec.seed` defaults to 20261119 and is used for theta/head initialisation and for
`StratifiedGroupKFold`, but **never reaches the projection**. Every run seed and both
readouts therefore share one single random projection.

### Effect

This is confirmed empirically. All 12 quantum configurations share one
`reduced_checksum` and one `angle_checksum` per representation
(`SMILES_BERT_QUANTUM_RESULTS_full.csv`, `..._sigmoid.csv`):

| Representation | reduced_checksum | angle_checksum |
|---|---|---|
| anova_4d | `7641f46b64541a55…` | `85bf14b81dbeeebe…` |
| anova_8d | `b5c6607cce1ea323…` | `ad1bb63d117576e7…` |

Identical across all six runs per representation, across three seeds and two readouts.

Consequence: **the across-seed spread of the quantum arm measures theta and head
initialisation only, not the encoding.** The measured across-seed standard deviations
(0.0293 for overlap/anova_4d, 0.0142 for overlap/anova_8d, 0.0094 for
sigmoid/anova_4d, 0.0022 for sigmoid/anova_8d) are lower bounds on the true
configuration spread. The encoding is a fixed random feature map that was never varied.

This is recorded correctly in `FROZEN_TEST_PROTOCOL.json` under
`inherited_defects.projection_seed_not_wired_to_run_seed`.

### Recommended correction

This is the **projection-seed sweep** that was not approved. The correction itself is
one line per call site:

```python
projection = multi_projection_matrix(
    n_features,
    spec.qubits * spec.projections_per_qubit,
    seed=spec.projection_seed,   # new field, defaults to 20260913
)
```

Adding `projection_seed` as a **new** field with the current value as its default
preserves every stored result bit-for-bit. The sweep is then a separate experiment:
for `projection_seed` in, say, {20260913, 20260914, 20260915, 20260916, 20260917},
train the pre-registered primary configuration and report the spread.

**Critical interpretation rule, already stated in the protocol:** these are different
*initialisation seeds*, not independent dataset replicates. A spread across projection
seeds is the spread of the random-feature map, not evidence about the population.

Estimated cost: 5 seeds × ~17 s fit + ~35 s OOF ≈ 4 minutes. Cheap. But it is a new
quantum experiment and was not approved, so it was not run.

---

## Issue 4 — Summation encoding defaults (P0)

### What the code does

`src/qktox/pennylane_kernel.py:29-39`:

```python
FeatureMapName = Literal["hamming", "angle", "amplitude", "zz", "projected"]

@dataclass(frozen=True)
class FeatureMapSpec:
    name: FeatureMapName = "hamming"
```

`"hamming"` is a **summation** map. `build_feature_map` (line 67) sums the input
features belonging to a qubit and applies the sum as a single rotation.

### Why this is the defect

`build_projected_feature_map`'s own docstring (lines 159-165) states the problem
precisely:

> The `hamming`, `angle` and `zz` maps *sum* the input features that belong to a qubit
> and apply the sum as a single rotation. For a 2,048-bit fingerprint on eight qubits
> that collapses 2,048 binary values into eight rotation angles, and the only surviving
> information is how many bits are set in each block — not which bits are set.

This is the documented **quantum kernel encoding defect**: summation encoding collapsed
2,048 bits into 8 angles, and amplitude encoding of a random projection restores
Tanimoto-level AUROC. The fix exists and works. But the **default is still the
defective map.**

### Effect

Any caller that constructs `FeatureMapSpec()` without an explicit `name` silently gets
the defective summation encoding. This is a live trap, not a historical one. It is
aggravated by `scripts/37_diagnose_quantum_kernel_signal.py:90`, which defaults
`--feature-map hamming`.

**Nothing in the current SMILES-BERT results is affected.** The SMILES-BERT quantum arm
uses `pennylane_vqc.VQCSpec` with `encoding="multi_projected"`, which is a different
code path and is not a summation encoding. The defect is confined to the *quantum
kernel* arm and to any future caller of `FeatureMapSpec()`.

### Recommended correction

This is cheap and safe, and it changes no stored result if done as follows:

1. **Change the default** from `"hamming"` to `"projected"`. Every stored artefact
   records `spec.name` explicitly in its manifest, so no historical result becomes
   unreproducible — a reader replaying a stored run passes the recorded name.
2. **Keep `"hamming"` available** for reproducing historical kernel results. Do not
   delete it.
3. **Add a guard test** in `tests/`: assert `FeatureMapSpec().name == "projected"`, and
   assert that a summation map on a high-dimensional binary input cannot distinguish
   two molecules differing in one bit position within a block.
4. **Change the diagnostic script default** at `37_diagnose_quantum_kernel_signal.py:90`
   to `projected`, and add a printed warning when `hamming` is selected.

Changing a default is a behaviour change to a shared module, so it should be approved
before it is made. It was **not** made here.

---

## Issue 5 — Gradient verification (P2 — currently correct)

### What the code does

`verify_gradients` (`src/qktox/smiles_bert/quantum.py`, ~lines 260-315) computes the
Jacobian of the loss with respect to theta, head and bias via
`qml.jacobian(loss_fn, argnums=[0,1,2])`, and reports:

```python
"all_parameters_receive_gradient": bool(
    nonzero_theta == theta_grad.size and nonzero_head == head_grad.size
)
```

with `nonzero` counted at `|grad| > 1e-12`.

`scripts/smiles_bert/06_run_quantum.py:261-269` runs this on **training rows only**
(`payload["train_angles"]`), and lines 397-417 make it a **gate**: the run aborts if
`all_parameters_receive_gradient` is false, unless `--skip-verification` is passed.

### Assessment

This is correct and well-designed:

- The check is on training rows only. No validation or test molecule participates.
- It checks *every* parameter, not just the circuit's, so a dead head parameter would
  be caught.
- It is a hard gate, not a warning.
- The `qml.jacobian`-on-a-scalar workaround for PennyLane 0.45's dropped `argnum` is
  documented in a comment and is correct: the Jacobian of a scalar is the gradient with
  a leading axis of size one, which is squeezed away.

### Two limitations worth disclosing

1. **It verifies gradient *existence*, not gradient *correctness*.** A circuit with a
   wrong analytic gradient would pass this check as long as the gradient is nonzero. A
   finite-difference comparison against the analytic gradient would be a stronger check
   and is not present.
2. **The 1e-12 threshold is a magic number** that is not scale-aware. It happens to be
   appropriate for this loss, which is O(0.65), but it would be wrong for a loss
   scaled to O(1e6).

### Recommended correction

Add a finite-difference cross-check for a small sample (n = 8) comparing
`qml.jacobian` against central differences at `eps = 1e-6`, and require agreement to
`rtol = 1e-4`. This costs milliseconds and closes the gap. Do **not** change the
existing gate — extend it.

---

## Issue 6 — Input sensitivity (P2 — currently correct)

### What the code does

`verify_input_sensitivity` (`quantum.py:318-389`) perturbs each reduced input dimension
by `epsilon = 1e-3` in turn and measures the maximum absolute change in the readout
features, flagging a dimension as influencing the circuit when the change exceeds
1e-12. It returns `all_dimensions_influence_circuit` and `min_max_abs_change`.

`06_run_quantum.py:397-417` makes this a gate too, and the test
`tests/test_smiles_bert_quantum.py:217` exercises it.

### Assessment

This is the check that caught the original summation-encoding defect, and it is doing
its job. For the current 4D and 8D ANOVA inputs it is genuinely meaningful: with only
4 or 8 input dimensions and 16 projected coordinates, every dimension influences the
circuit, and the check confirms it.

### Two limitations worth disclosing

1. **The check is dimension-count dependent, not information dependent.** It confirms
   each dimension *reaches* the circuit. It does not confirm the dimension carries
   *distinguishable* information — a dimension could influence the circuit by the same
   amount as another dimension and be perfectly redundant. The measurement in memory
   (`project_vqc_readout_information_loss`) is the relevant precedent: the PauliZ
   readout lost the Tanimoto correlation entirely (-0.006) while the state fidelity
   kept it (+0.828), and both would pass an input-sensitivity gate.
2. **It samples only the first 16 rows** (`n_rows: int = 16`). A dimension that
   influences the circuit only for molecules outside that sample would pass. For a
   linear projection this is not a practical risk, but it is a sampling assumption.

### Recommended correction

Add a **state-similarity preservation** check alongside the sensitivity check: for a
sample of molecules, compute the Tanimoto similarity of the fingerprints (or the
Euclidean distance of the reduced features) and correlate it with the fidelity
`|<psi(x_i)|psi(x_j)>|^2` of the prepared states. Require Spearman rho above some
pre-registered threshold. This is what would have caught the readout information loss,
and it costs one batched state evaluation.

---

## Summary table

| # | Issue | Severity | Affects stored results? | Fix cost | New experiment? |
|---|---|---|---|---|---|
| 1 | Overlap readout calibration | **P0** | No — affects interpretation | Reporting rule now; calibration is a new config | Yes (calibrated variant) |
| 2 | Untrained reference states | **P1** | No — affects interpretation | Spec field + optional second pass | Yes (ablation) |
| 3 | Fixed projection seed | **P1** | No — affects interpretation | 1 line + new spec field | Yes (seed sweep, ~4 min) |
| 4 | Summation encoding default | **P0** | **No** — kernel arm only, not the SMILES-BERT arm | Change default + guard test | No |
| 5 | Gradient verification | **P2** | No — currently correct | Add finite-difference cross-check | No |
| 6 | Input sensitivity | **P2** | No — currently correct | Add similarity-preservation check | No |

## What was not done

- No quantum experiment was started. The projection-seed sweep and the overlap-readout
  study were **not approved** and were not run.
- No historical quantum configuration was changed.
- No stored result was modified, overwritten or deleted.
- No default was changed, including the P0 `FeatureMapSpec.name` default. Changing a
  shared-module default is a behaviour change that needs approval.

## The single most important reporting rule

**An overlap-readout F1 or MCC at a fixed 0.50 must never be compared against a
sigmoid-readout F1 or MCC at the same threshold.** The overlap probabilities occupy a
band up to 22× narrower than the sigmoid probabilities, so the cut point falls almost
arbitrarily relative to the distribution. Compare the two readouts by AUROC, AUPRC,
Brier score or log loss — all of which are in `TEST_METRICS.csv` already.
