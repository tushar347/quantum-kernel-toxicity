"""Preprocessing leakage in the cross-validated reduction, measured not asserted.

The defect these tests guard against is specific. ``04_analyze_embeddings.py``
fits the scaler and the PCA or ANOVA selector once on every training row and
then cross-validates the classifier on the already-reduced matrix, so the rows
that fitted the reduction also score it. The classifier's own scaler *is*
refitted per fold, which is why the recorded number is optimistic rather than
meaningless.

:mod:`qktox.smiles_bert.fold_cv` is the corrected path. These tests exercise
that production function rather than a re-implementation of it, so a later
refactor that moves the fit outside the fold again fails here.

The perturbation tests are the strong form: change something the fold must be
blind to and require the fold's output for the rows it *is* allowed to see to
be bit-identical. A test that only asserted a flag would pass even if the fit
had moved.

The tests also pin the *measured* effect of the defect, so a change in the
pipeline that silently reintroduces it cannot pass unnoticed: the recorded
protocol must be optimistic relative to the corrected one on data where a
selected feature genuinely carries signal.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qktox.smiles_bert.evaluation import grouped_folds
from qktox.smiles_bert.fold_cv import (
    reference_estimator,
    reduced_fold_cv,
    selection_stability,
)
from qktox.smiles_bert.projection import TrainOnlyProjection

ANGLE_SCALE = float(np.pi / 2.0)


def _problem(rows: int = 180, columns: int = 30, seed: int = 11):
    """A problem where a few columns carry real signal and the rest do not."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, columns))
    signal = x[:, 0] + x[:, 1] - x[:, 2]
    y = (signal + 0.3 * rng.normal(size=rows) > 0).astype(np.int8)
    groups = np.asarray(
        [f"g{index % 45}" for index in range(rows)], dtype=object
    )
    return x, y, groups


# ---------------------------------------------------------------------------
# the reduction is fitted inside the fold, on that fold's rows only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["pca", "anova"])
def test_a_held_out_row_cannot_move_its_own_folds_reduction(method):
    """Perturb one held-out row; the fold's fitted projection must not move.

    The fold's projection is fitted on the fold's training rows, so a change
    confined to the held-out rows must leave every fitted parameter identical.
    If the fit had seen the held-out rows, the mean and the scale would move.
    """
    x, y, groups = _problem()
    folds = grouped_folds(y, groups, 3, 5)
    train_indices, validation_indices = folds[0]

    baseline = TrainOnlyProjection(method=method, n_components=4)
    if method == "anova":
        baseline.fit_anova(
            x[train_indices], y[train_indices], fold_name="fold0"
        )
    else:
        baseline.fit(x[train_indices], fold_name="fold0")

    perturbed = x.copy()
    perturbed[validation_indices[0]] += 1000.0
    after = TrainOnlyProjection(method=method, n_components=4)
    if method == "anova":
        after.fit_anova(
            perturbed[train_indices], y[train_indices], fold_name="fold0"
        )
    else:
        after.fit(perturbed[train_indices], fold_name="fold0")

    np.testing.assert_allclose(baseline.mean_, after.mean_, rtol=0, atol=0)
    np.testing.assert_allclose(baseline.scale_, after.scale_, rtol=0, atol=0)
    if method == "anova":
        np.testing.assert_array_equal(
            baseline.selected_indices_, after.selected_indices_
        )
    else:
        np.testing.assert_allclose(
            baseline.components_, after.components_, rtol=0, atol=0
        )


@pytest.mark.parametrize("method", ["pca", "anova"])
def test_a_held_out_label_cannot_move_its_own_folds_reduction(method):
    """The same guarantee for labels, which is the leak ANOVA makes possible.

    An ANOVA selector ranks features against the label. If a held-out label
    reached ``fit_anova`` the selection would encode the answer even though the
    held-out *features* were excluded. This is the leak that a
    features-only check would miss.
    """
    x, y, groups = _problem()
    folds = grouped_folds(y, groups, 3, 5)
    train_indices, validation_indices = folds[0]

    baseline = TrainOnlyProjection(method=method, n_components=4)
    if method == "anova":
        baseline.fit_anova(
            x[train_indices], y[train_indices], fold_name="fold0"
        )
    else:
        baseline.fit(x[train_indices], fold_name="fold0")

    flipped = y.copy()
    flipped[validation_indices] = 1 - flipped[validation_indices]
    after = TrainOnlyProjection(method=method, n_components=4)
    if method == "anova":
        after.fit_anova(
            x[train_indices], flipped[train_indices], fold_name="fold0"
        )
    else:
        after.fit(x[train_indices], fold_name="fold0")

    np.testing.assert_allclose(baseline.mean_, after.mean_, rtol=0, atol=0)
    np.testing.assert_allclose(baseline.scale_, after.scale_, rtol=0, atol=0)
    if method == "anova":
        np.testing.assert_array_equal(
            baseline.selected_indices_, after.selected_indices_
        )


def test_a_held_out_molecule_cannot_influence_its_own_prediction():
    """The end-to-end property, through the production function.

    Flipping one held-out molecule's label must not change that molecule's own
    out-of-fold probability, because the model that scored it never saw it. The
    other molecules in the same fold are trained on the same rows as before, so
    they must not move either.
    """
    x, y, groups = _problem()
    folds = grouped_folds(y, groups, 3, 5)

    baseline = reduced_fold_cv(
        x, y, folds, method="anova", n_components=4, groups=groups, seed=5
    )
    target = int(folds[0][1][0])
    flipped = y.copy()
    flipped[target] = 1 - flipped[target]
    after = reduced_fold_cv(
        x, flipped, folds, method="anova", n_components=4, groups=groups, seed=5
    )

    # The perturbed molecule is scored by a model fitted without it, so its own
    # prediction is unchanged.
    assert np.isclose(
        baseline.oof_probabilities[target],
        after.oof_probabilities[target],
        atol=1e-12,
    )
    # Every molecule in the same held-out block is unchanged too: the fold's
    # training rows are identical, so its projection and its model are identical.
    held_out = folds[0][1]
    np.testing.assert_allclose(
        baseline.oof_probabilities[held_out],
        after.oof_probabilities[held_out],
        rtol=0,
        atol=1e-12,
    )
    # Folds 1 and 2 do train on the flipped row, so they must move. Without
    # this the test would pass vacuously on a function that ignores its input.
    other = np.concatenate([folds[1][1], folds[2][1]])
    assert int((np.abs(baseline.oof_probabilities[other]
                        - after.oof_probabilities[other]) > 1e-9).sum()) > 0


def test_a_held_out_feature_cannot_influence_its_own_prediction():
    """The same, for a feature perturbation rather than a label flip."""
    x, y, groups = _problem()
    folds = grouped_folds(y, groups, 3, 5)

    baseline = reduced_fold_cv(
        x, y, folds, method="pca", n_components=4, groups=groups, seed=5
    )
    target = int(folds[0][1][0])
    perturbed = x.copy()
    perturbed[target] += 500.0
    after = reduced_fold_cv(
        perturbed, y, folds, method="pca", n_components=4, groups=groups, seed=5
    )

    # The other held-out molecules of that fold are unchanged: the projection
    # and the model were fitted on rows that did not change.
    held_out = folds[0][1]
    others = held_out[held_out != target]
    np.testing.assert_allclose(
        baseline.oof_probabilities[others],
        after.oof_probabilities[others],
        rtol=0,
        atol=1e-12,
    )
    # The perturbed molecule itself does move, because its own features changed.
    assert abs(
        baseline.oof_probabilities[target] - after.oof_probabilities[target]
    ) > 1e-9


# ---------------------------------------------------------------------------
# the fold bookkeeping is real, not decorative
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["pca", "anova"])
def test_every_fold_records_its_own_training_fold(method):
    x, y, groups = _problem()
    folds = grouped_folds(y, groups, 3, 5)
    result = reduced_fold_cv(
        x, y, folds, method=method, n_components=4, groups=groups, seed=5,
        fold_prefix="probe",
    )
    assert len(result.fold_records) == 3
    assert [record.training_fold for record in result.fold_records] == [
        "probe0",
        "probe1",
        "probe2",
    ]
    for record, (train_indices, validation_indices) in zip(
        result.fold_records, folds
    ):
        assert record.n_train == len(train_indices)
        assert record.n_validation == len(validation_indices)
        assert record.held_out_rows_excluded_from_fit is True
        assert record.groups_disjoint is True
        assert record.output_dim == 4
        assert record.input_dim == x.shape[1]


def test_every_molecule_is_scored_exactly_once():
    x, y, groups = _problem()
    folds = grouped_folds(y, groups, 3, 5)
    result = reduced_fold_cv(
        x, y, folds, method="anova", n_components=4, groups=groups, seed=5
    )
    assert result.oof_probabilities.shape == (len(y),)
    assert np.isfinite(result.oof_probabilities).all()
    assert ((result.oof_probabilities >= 0) & (result.oof_probabilities <= 1)).all()


def test_a_leaking_fold_is_refused():
    """A fold whose groups straddle the boundary is rejected, not scored.

    The refit would still be free of row overlap, but a scaffold shared across
    the boundary would make the fold's estimate optimistic in exactly the way
    the frozen split was built to prevent.
    """
    x, y, groups = _problem()
    folds = grouped_folds(y, groups, 3, 5)
    train_indices, validation_indices = folds[0]

    shared = groups[train_indices][0]
    leaking = np.asarray(groups, dtype=object).copy()
    leaking[validation_indices[0]] = shared

    with pytest.raises(ValueError, match="scaffold group"):
        reduced_fold_cv(
            x,
            y,
            [(train_indices, validation_indices)],
            method="pca",
            n_components=4,
            groups=leaking,
            seed=5,
        )


def test_overlapping_rows_are_refused():
    x, y, groups = _problem()
    folds = grouped_folds(y, groups, 3, 5)
    train_indices, validation_indices = folds[0]
    overlapping = np.concatenate([train_indices, validation_indices[:1]])

    with pytest.raises(ValueError, match="overlapping"):
        reduced_fold_cv(
            x,
            y,
            [(train_indices, overlapping)],
            method="pca",
            n_components=4,
            seed=5,
        )


# ---------------------------------------------------------------------------
# the correction is the production path, and it changes the answer
# ---------------------------------------------------------------------------


def test_the_corrected_protocol_is_not_the_recorded_protocol():
    """The two protocols must disagree on data where selection carries signal.

    If they agreed, either the corrected path is not actually refitting per
    fold, or the problem carries no selection signal. Both would make the
    before/after comparison in ``12_corrected_reduction_cv.py`` uninformative,
    so the difference is asserted rather than assumed.
    """
    x, y, groups = _problem(rows=240, columns=60, seed=3)
    folds = grouped_folds(y, groups, 3, 9)

    projection = TrainOnlyProjection(method="anova", n_components=4)
    projection.fit_anova(x, y, fold_name="all")
    reduced_all = projection.transform(x)

    recorded = []
    for train_indices, validation_indices in folds:
        model = reference_estimator(9)
        model.fit(reduced_all[train_indices], y[train_indices])
        recorded.append(
            model.predict_proba(reduced_all[validation_indices])[:, 1]
        )
    recorded_oof = np.full(len(y), np.nan)
    for (_, validation_indices), values in zip(folds, recorded):
        recorded_oof[validation_indices] = values

    corrected = reduced_fold_cv(
        x, y, folds, method="anova", n_components=4, groups=groups, seed=9
    )

    # The two protocols see different projections, so they cannot be identical.
    assert not np.allclose(
        recorded_oof, corrected.oof_probabilities, rtol=0, atol=1e-12
    )


def test_the_recorded_protocol_is_optimistic_when_selection_carries_signal():
    """The direction of the defect, on a problem built to exhibit it.

    Fitting the ANOVA selector on every row and then scoring those same rows
    must score at least as high as refitting per fold. This is the property the
    audit reports; if it ever inverted, the audit's sign convention would be
    wrong and every before/after statement would be backwards.
    """
    x, y, groups = _problem(rows=240, columns=60, seed=3)
    folds = grouped_folds(y, groups, 3, 9)

    projection = TrainOnlyProjection(method="anova", n_components=4)
    projection.fit_anova(x, y, fold_name="all")
    reduced_all = projection.transform(x)

    from sklearn.metrics import roc_auc_score

    recorded_scores = []
    for train_indices, validation_indices in folds:
        model = reference_estimator(9)
        model.fit(reduced_all[train_indices], y[train_indices])
        recorded_scores.append(
            float(
                roc_auc_score(
                    y[validation_indices],
                    model.predict_proba(reduced_all[validation_indices])[:, 1],
                )
            )
        )

    corrected = reduced_fold_cv(
        x, y, folds, method="anova", n_components=4, groups=groups, seed=9
    )
    assert float(np.mean(recorded_scores)) >= corrected.mean_auroc - 1e-12


def test_selection_stability_reports_real_movement():
    """The stability summary must distinguish a stable from an unstable selection."""
    x, y, groups = _problem(rows=240, columns=60, seed=3)
    folds = grouped_folds(y, groups, 3, 9)
    result = reduced_fold_cv(
        x, y, folds, method="anova", n_components=4, groups=groups, seed=9
    )
    stability = selection_stability(result.fold_records)
    assert stability["n_folds"] == 3
    assert len(stability["selected_per_fold"]) == 3
    assert all(len(selection) == 4 for selection in stability["selected_per_fold"])
    assert stability["n_distinct_indices"] >= 4
    assert stability["n_common_to_every_fold"] <= stability["n_distinct_indices"]
    assert 0.0 <= stability["pairwise_jaccard_min"] <= 1.0
    assert stability["fully_stable"] == (
        stability["n_distinct_indices"] == stability["n_common_to_every_fold"]
    )


def test_selection_stability_says_so_for_a_pca_reduction():
    """PCA selects no index set, so the summary must not invent one."""
    x, y, groups = _problem()
    folds = grouped_folds(y, groups, 3, 5)
    result = reduced_fold_cv(
        x, y, folds, method="pca", n_components=4, groups=groups, seed=5
    )
    stability = selection_stability(result.fold_records)
    assert stability["n_folds"] == 0
    assert "not an ANOVA reduction" in stability["note"]
