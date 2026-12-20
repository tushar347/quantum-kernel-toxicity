"""The quantum-kernel feature map: its default, and what ``reps`` can move.

These tests pin two things that were measured rather than assumed.

**The default.** ``FeatureMapSpec`` used to default to ``"hamming"``, a
summation map that adds the input features belonging to a qubit into one
rotation angle. On a 2,048-bit fingerprint that leaves eight numbers, a bit
count per block, and the kernel stops tracking molecular similarity: the
measured kernel-versus-Tanimoto correlation was 0.043, against 0.918 for the
``projected`` map at ten qubits. The default is now ``"projected"``. The
summation maps are kept, because the stored kernel benchmark reports them as
comparison rows and must stay reproducible.

**``reps`` is invisible to a projected fidelity kernel.** The extra layers of
``build_projected_feature_map`` apply fixed rotations and a CNOT ladder that do
not depend on the input, so every prepared state receives the same unitary
``W``. The fidelity kernel is then

    |<W psi(x) | W psi(x')>|^2 = |<psi(x) | psi(x')>|^2

exactly. ``reps`` therefore cannot change the kernel matrix, which is why the
stored benchmark's ``projected_q10_r1_linear`` and ``projected_q10_r2_linear``
rows agree to 0.0 on every threshold-dependent metric. A test that only
asserted the two specs differ would pass while the measurement was still
vacuous, so the invariance is asserted directly and the state-level difference
is asserted alongside it.

The contrast with ``hamming`` matters: its extra layers carry input-dependent
rotations, so its ``reps`` does move the kernel. That is what makes the
projected invariance a property of the map rather than a broken parameter.

**Which device these tests run on.** ``build_feature_map`` and
``build_projected_feature_map`` hard-code ``lightning.qubit``. In this
environment, importing RDKit and then executing any ``lightning.qubit`` circuit
segfaults the interpreter (exit 139) — for every gate set, at every qubit
count, in either import order, and at any thread count. That is a native
conflict between two prebuilt libraries, it predates this file, and it cannot
be fixed from Python. So the device is redirected to ``default.qubit`` here.

That substitution does not weaken what is asserted. The defects under test live
in which gates the map applies, not in how the state vector is simulated, and
the two devices are numerically identical for an ideal simulation — the
repository already relies on that when it runs the overlap readout on
``default.qubit`` because ``lightning.qubit`` cannot backpropagate a
state-returning circuit. The numbers below match those measured on
``lightning.qubit`` directly.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

pytest.importorskip("pennylane")

import pennylane as qml  # noqa: E402

from qktox.pennylane_kernel import (  # noqa: E402
    FeatureMapSpec,
    _build_map,
    fidelity_kernel,
)

SUMMATION_MAPS = ("hamming", "angle", "zz")

_LIGHTNING_PROBE = """
from rdkit import Chem
import pennylane as qml
import numpy as np
dev = qml.device("lightning.qubit", wires=4, shots=None)

@qml.qnode(dev)
def circuit(x):
    qml.AmplitudeEmbedding(x, wires=range(4), pad_with=0.0)
    return qml.state()

circuit(np.ones(16) / 4)
print("ok")
"""


@pytest.fixture(autouse=True)
def run_on_default_qubit(monkeypatch):
    """Execute the maps on ``default.qubit`` instead of ``lightning.qubit``.

    See the module docstring. The redirect is confined to this module and is
    undone by monkeypatch when each test finishes.
    """
    original = qml.device

    def device(name, *args, **kwargs):
        return original("default.qubit" if name == "lightning.qubit" else name,
                        *args, **kwargs)

    monkeypatch.setattr("qktox.pennylane_kernel.qml.device", device)


@pytest.fixture(scope="module")
def fingerprints() -> np.ndarray:
    """A small binary matrix shaped like the ECFP4 inputs the kernel sees."""
    generator = np.random.default_rng(0)
    return generator.integers(0, 2, size=(24, 2048)).astype(np.float64)


def states_for(spec: FeatureMapSpec, matrix: np.ndarray) -> np.ndarray:
    feature_map, _ = _build_map(spec, matrix.shape[1])
    return np.asarray(
        [
            np.asarray(feature_map(row), dtype=np.complex128).reshape(-1)
            for row in matrix
        ]
    )


def fidelity_between(left: np.ndarray, right: np.ndarray, name: str) -> float:
    spec = FeatureMapSpec(name=name, qubits=8, reps=1, entanglement="linear")
    kernel, _ = fidelity_kernel(left, right, spec, cache_token=f"pair-{name}")
    return float(kernel[0, 0])


# ---------------------------------------------------------------------------
# the default
# ---------------------------------------------------------------------------


def test_the_default_feature_map_is_not_a_summation_encoding():
    assert FeatureMapSpec().name == "projected"
    assert FeatureMapSpec().name not in SUMMATION_MAPS


def test_every_historical_map_is_still_selectable():
    """Changing the default must not delete a stored comparison row."""
    for name in (*SUMMATION_MAPS, "amplitude", "projected"):
        assert FeatureMapSpec(name=name).name == name


def test_a_summation_map_cannot_separate_two_molecules_differing_in_one_bit():
    """The defect the default used to hand out silently.

    Two ECFP4 fingerprints that share every set bit but one are different
    molecules. The summation maps add the features belonging to a qubit into a
    single rotation angle, so one changed bit among 2,048 moves that angle by
    2*pi/2048 and the fidelity between them is 1.0 to floating-point noise:
    the kernel cannot tell the two molecules apart at all.

    The ``projected`` map weights every input bit separately, so the same pair
    is separated.
    """
    shared = [0, 1, 2, 3, 50, 100, 400, 1500, 2000]
    left = np.zeros((1, 2048), dtype=np.float64)
    right = np.zeros((1, 2048), dtype=np.float64)
    left[0, shared + [900]] = 1.0
    right[0, shared + [901]] = 1.0

    for name in SUMMATION_MAPS:
        fidelity = fidelity_between(left, right, name)
        assert fidelity > 1.0 - 1e-9, (
            f"{name} was expected to report these two different molecules as "
            f"identical, but their fidelity is {fidelity:.9f}"
        )

    fidelity = fidelity_between(left, right, "projected")
    assert fidelity < 0.99, (
        "the projected map must separate two molecules that differ in one bit "
        f"position, but their fidelity is {fidelity:.9f}"
    )


def test_the_summation_maps_compress_the_kernel_into_a_narrow_band():
    """Why the defect costs the kernel its similarity structure.

    For sparse fingerprints the summation maps' fidelity cannot fall far below
    1.0 even for molecules that share nothing, because the per-qubit sums of
    two sparse vectors are both near zero and the rotation angles therefore
    both sit near zero. The projected map uses the whole range.
    """
    near = np.zeros((1, 2048), dtype=np.float64)
    far = np.zeros((1, 2048), dtype=np.float64)
    near[0, [0, 1, 2, 3, 50, 100]] = 1.0
    far[0, [1000, 1001, 1002, 1003, 1004, 1005]] = 1.0

    for name in ("hamming", "angle"):
        fidelity = fidelity_between(near, far, name)
        assert fidelity > 0.5, (
            f"{name} was expected to keep unrelated molecules at a high "
            f"fidelity, but measured {fidelity:.6f}"
        )

    fidelity = fidelity_between(near, far, "projected")
    assert fidelity < 0.1, (
        "the projected map must separate two molecules that share no bits, "
        f"but their fidelity is {fidelity:.6f}"
    )


def test_the_zz_map_reads_only_the_first_qubits_minus_one_features():
    """``zz`` is worse than a summation map: it is not a summation at all.

    Its entangling layer rotates by ``2.0 * x[left]`` for each ``left`` in the
    entanglement pairs, so with linear entanglement on eight qubits it reads
    exactly seven of the 2,048 input bits. The other 2,041 are discarded
    before the circuit sees them. Flipping any of them leaves the state
    bit-for-bit identical.

    This pins the measured behaviour so that a reader of the stored
    benchmark's ``zz_q4_r1_linear`` row knows what that row measured.
    """
    reference = np.zeros(2048, dtype=np.float64)
    reference[[10, 500, 1500, 2000]] = 1.0

    spec = FeatureMapSpec(name="zz", qubits=8, reps=1, entanglement="linear")
    feature_map, _ = _build_map(spec, 2048)
    base = np.asarray(feature_map(reference), dtype=np.complex128).reshape(-1)

    moved: list[int] = []
    for index in range(2048):
        perturbed = reference.copy()
        perturbed[index] = 1.0 - perturbed[index]
        state = np.asarray(
            feature_map(perturbed), dtype=np.complex128
        ).reshape(-1)
        if np.abs(state - base).max() > 1e-12:
            moved.append(index)

    # Linear entanglement on eight qubits is [(0,1), ..., (6,7)].
    assert moved == [0, 1, 2, 3, 4, 5, 6]
    assert len(moved) == 7


# ---------------------------------------------------------------------------
# reps under a projected fidelity kernel
# ---------------------------------------------------------------------------


def test_reps_moves_the_projected_states_but_not_the_kernel(fingerprints):
    """The invariance is exact, and it is not an artefact of an inert test."""
    one = FeatureMapSpec(name="projected", qubits=8, reps=1, entanglement="linear")
    two = FeatureMapSpec(name="projected", qubits=8, reps=2, entanglement="linear")

    state_difference = np.abs(
        states_for(one, fingerprints) - states_for(two, fingerprints)
    ).max()
    assert state_difference > 1e-3, (
        "reps must change the prepared states, or this test cannot tell a "
        "unitary-invariant kernel apart from a parameter that does nothing"
    )

    kernel_one, _ = fidelity_kernel(fingerprints, fingerprints, one, cache_token="t1")
    kernel_two, _ = fidelity_kernel(fingerprints, fingerprints, two, cache_token="t2")
    assert np.abs(kernel_one - kernel_two).max() < 1e-12


def test_the_projected_state_gram_matrix_is_reps_invariant(fingerprints):
    """The mechanism: pairwise inner products are preserved, states are not."""
    one = states_for(
        FeatureMapSpec(name="projected", qubits=8, reps=1, entanglement="linear"),
        fingerprints,
    )
    three = states_for(
        FeatureMapSpec(name="projected", qubits=8, reps=3, entanglement="linear"),
        fingerprints,
    )
    assert np.abs(one - three).max() > 1e-3
    gram_one = one.conj() @ one.T
    gram_three = three.conj() @ three.T
    assert np.abs(gram_one - gram_three).max() < 1e-12


def test_a_summation_map_reps_does_move_the_kernel(fingerprints):
    """The contrast that makes the projected invariance a property, not a bug."""
    one = FeatureMapSpec(name="hamming", qubits=8, reps=1, entanglement="linear")
    two = FeatureMapSpec(name="hamming", qubits=8, reps=2, entanglement="linear")
    kernel_one, _ = fidelity_kernel(fingerprints, fingerprints, one, cache_token="h1")
    kernel_two, _ = fidelity_kernel(fingerprints, fingerprints, two, cache_token="h2")
    assert np.abs(kernel_one - kernel_two).max() > 1e-3


def test_the_fidelity_kernel_is_symmetric_with_a_unit_diagonal(fingerprints):
    spec = FeatureMapSpec(name="projected", qubits=8, reps=1, entanglement="linear")
    kernel, _ = fidelity_kernel(fingerprints, fingerprints, spec, cache_token="sym")
    assert np.abs(kernel - kernel.T).max() < 1e-12
    assert np.abs(np.diag(kernel) - 1.0).max() < 1e-12


# ---------------------------------------------------------------------------
# the reference-state cache
# ---------------------------------------------------------------------------


def test_the_state_cache_cannot_confuse_two_reference_matrices():
    """Two different references under one token must not share states.

    The cache key used to be ``(name, qubits, reps, entanglement, n_rows,
    token)``. Two unrelated reference matrices of the same length passed under
    one token collided, and the second call silently received the first call's
    states: the measured fidelity was 1.0 where the correct value was 0.235.

    No stored result was affected, because every production call site passes a
    distinct token per reference matrix. The failure is silent, though, and a
    new caller has no way to know the key is unsound.
    """
    first = np.zeros((1, 2048), dtype=np.float64)
    first[0, [0, 1, 2, 3, 50, 100, 400, 1500, 2000, 900]] = 1.0
    second = np.zeros((1, 2048), dtype=np.float64)
    second[0, [1000, 1001, 1002, 1003, 1004, 1005]] = 1.0

    spec = FeatureMapSpec(name="hamming", qubits=8, reps=1, entanglement="linear")
    reused, _ = fidelity_kernel(first, second, spec, cache_token="shared")
    distinct, _ = fidelity_kernel(first, second, spec, cache_token="distinct")
    assert abs(float(reused[0, 0]) - float(distinct[0, 0])) < 1e-15, (
        "a reused cache token changed the kernel value, so the cache key is "
        "still unsound"
    )


def test_the_state_cache_still_returns_the_same_states_for_the_same_input():
    """The fix must not disable the cache it was meant to make safe."""
    reference = np.zeros((8, 2048), dtype=np.float64)
    reference[:, [5, 50, 500, 1500]] = 1.0
    spec = FeatureMapSpec(name="projected", qubits=8, reps=1, entanglement="linear")

    first, _ = fidelity_kernel(reference, reference, spec, cache_token="repeat")
    second, _ = fidelity_kernel(reference, reference, spec, cache_token="repeat")
    assert np.array_equal(first, second)


# ---------------------------------------------------------------------------
# the environment defect this module works around
# ---------------------------------------------------------------------------


def test_the_lightning_rdkit_conflict_is_still_present_and_documented():
    """Record the native conflict so it is not mistaken for a passing guard.

    This runs the probe in a subprocess, so a segfault there cannot take the
    test session down. If the conflict is ever fixed, this test fails and
    points at the note that has become stale; the device redirect above could
    then be removed.
    """
    try:
        result = subprocess.run(
            [sys.executable, "-c", _LIGHTNING_PROBE],
            capture_output=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:  # pragma: no cover - defensive
        pytest.skip("the lightning.qubit probe timed out")

    if result.returncode == 0:
        pytest.fail(
            "A lightning.qubit circuit now executes with RDKit loaded. The "
            "device redirect in this module is no longer necessary and the "
            "note in reports/final/QUANTUM_IMPLEMENTATION_INVESTIGATION.md "
            "about the native conflict should be updated."
        )
    # 139 is POSIX SIGSEGV via a shell; -11 is the signal itself; and Windows
    # reports the same fault as the unsigned 0xC0000005 status.
    assert result.returncode in (139, -11, 3221225477), (
        "expected a segmentation fault from the RDKit/lightning.qubit "
        f"conflict, got exit {result.returncode}"
    )
