"""Per-fold refit of the dimension reduction inside cross-validation.

Why this module exists
----------------------
``scripts/smiles_bert/04_analyze_embeddings.py`` fits the scaler and the PCA or
ANOVA selector **once**, on every training row, and only then runs the grouped
cross-validation on the already-reduced matrix. The classifier's own scaler is
refitted per fold, but the reduction is not, so the same rows that fitted the
reducer also score it. The resulting ``reduced_train_mean_auroc`` is optimistic
by construction: it is not a held-out estimate.

This module provides the missing path. For every fold it

1. fits a fresh :class:`~qktox.smiles_bert.projection.TrainOnlyProjection` on
   that fold's **training rows only**, using that fold's training labels for
   ANOVA,
2. applies that fold's projection to the fold's training rows and to its
   held-out rows,
3. fits the classifier on the fold's reduced training rows,
4. predicts on the fold's reduced held-out rows.

The held-out rows therefore never influence the scaler, the principal
components, the ANOVA ranking, the selected indices or the angle map. That
holds for features *and* for labels: an ANOVA selector fitted on a fold that
contained a held-out label would leak the answer even though the features were
excluded.

The classifier and its hyperparameters are identical to the ones
``grouped_cv_auroc`` uses, so a before/after comparison of the two protocols
isolates the reduction refit and nothing else.

What is *not* changed
---------------------
This module does not touch the committed full-training projections, the
reduced ``.npz`` matrices, or any recorded result. It is a measurement path,
not a replacement for the artefacts the full-cohort validation experiment
consumes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from .projection import TrainOnlyProjection

#: The classifier used for the cross-validated score. It is deliberately the
#: same estimator, with the same hyperparameters, that
#: ``04_analyze_embeddings.grouped_cv_auroc`` fits, so the only difference
#: between the two protocols is where the reduction is fitted.
REFERENCE_MODEL = "logistic_regression"


def reference_estimator(seed: int) -> Any:
    """The fixed reference classifier: scaled logistic regression."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=2000,
                    random_state=seed,
                ),
            ),
        ]
    )


@dataclass
class FoldRecord:
    """Everything one fold did, so the refit is auditable after the fact."""

    fold: int
    training_fold: str
    n_train: int
    n_validation: int
    n_positive_train: int
    n_positive_validation: int
    auroc: float
    selected_indices: list[int] | None = None
    explained_variance_total: float | None = None
    angle_factor: float | None = None
    input_dim: int = 0
    output_dim: int = 0
    groups_disjoint: bool = True
    held_out_rows_excluded_from_fit: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold": int(self.fold),
            "training_fold": self.training_fold,
            "n_train": int(self.n_train),
            "n_validation": int(self.n_validation),
            "n_positive_train": int(self.n_positive_train),
            "n_positive_validation": int(self.n_positive_validation),
            "auroc": float(self.auroc),
            "selected_indices": self.selected_indices,
            "explained_variance_total": self.explained_variance_total,
            "angle_factor": self.angle_factor,
            "input_dim": int(self.input_dim),
            "output_dim": int(self.output_dim),
            "groups_disjoint": bool(self.groups_disjoint),
            "held_out_rows_excluded_from_fit": bool(
                self.held_out_rows_excluded_from_fit
            ),
        }


@dataclass
class ReducedFoldCVResult:
    """The combined out-of-fold predictions and the per-fold record."""

    oof_probabilities: np.ndarray
    fold_records: list[FoldRecord] = field(default_factory=list)
    method: str = ""
    n_components: int = 0

    @property
    def fold_aurocs(self) -> list[float]:
        return [float(record.auroc) for record in self.fold_records]

    @property
    def mean_auroc(self) -> float:
        values = self.fold_aurocs
        return float(np.mean(values)) if values else float("nan")

    @property
    def std_auroc(self) -> float:
        values = self.fold_aurocs
        return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

    def pooled_auroc(self, labels: Sequence[int]) -> float:
        """AUROC of the pooled out-of-fold predictions.

        This is a different statistic from :attr:`mean_auroc`, which averages
        the per-fold AUROCs. The two must never be compared with each other;
        this one is reported because it is what the quantum configuration
        ranking used.
        """
        from sklearn.metrics import roc_auc_score

        y = np.asarray(labels, dtype=np.int8)
        if len(np.unique(y)) < 2:
            return float("nan")
        return float(roc_auc_score(y, self.oof_probabilities))


def reduced_fold_cv(
    embeddings: np.ndarray,
    labels: Sequence[int],
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    method: str,
    n_components: int,
    groups: Sequence[Any] | None = None,
    scale: bool = True,
    angle_scale: float | None = None,
    random_state: int = 20261216,
    seed: int = 20261216,
    fold_prefix: str = "cvfold",
    estimator_factory: Callable[[int], Any] | None = None,
) -> ReducedFoldCVResult:
    """Cross-validate a reduced representation with the reduction refit per fold.

    Parameters
    ----------
    embeddings
        The unreduced ``(n_molecules, n_features)`` matrix. Every fold fits its
        reduction on a subset of these rows.
    labels
        Binary labels, aligned with ``embeddings``. Only a fold's *training*
        labels are passed to the ANOVA selector.
    folds
        ``(train_indices, validation_indices)`` pairs, as returned by
        :func:`~qktox.smiles_bert.evaluation.grouped_folds`.
    method
        ``"pca"`` or ``"anova"``.
    n_components
        The reduced dimension.
    groups
        Optional scaffold group per molecule. When supplied, the function
        refuses a fold whose groups straddle the boundary, so a caller cannot
        silently pass non-grouped folds.
    estimator_factory
        Optional classifier factory. Defaults to :func:`reference_estimator`.

    Returns
    -------
    ReducedFoldCVResult
        Combined out-of-fold probabilities plus one :class:`FoldRecord` per
        fold.
    """
    from sklearn.metrics import roc_auc_score

    x = np.asarray(embeddings, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int8)
    if x.ndim != 2:
        raise ValueError(f"Expected a 2-D embedding matrix, got {x.shape}")
    if len(y) != len(x):
        raise ValueError("Embeddings and labels are misaligned")
    if method not in ("pca", "anova"):
        raise ValueError(f"Unknown reduction method '{method}'")
    if not folds:
        raise ValueError("At least one fold is required")

    group_array = None if groups is None else np.asarray(groups, dtype=object)
    if group_array is not None and len(group_array) != len(y):
        raise ValueError("Groups and labels are misaligned")

    factory = estimator_factory or reference_estimator
    out = np.full(len(y), np.nan, dtype=np.float64)
    records: list[FoldRecord] = []

    for fold_number, (train_indices, validation_indices) in enumerate(folds):
        train_indices = np.asarray(train_indices, dtype=np.int64)
        validation_indices = np.asarray(validation_indices, dtype=np.int64)
        if len(train_indices) == 0 or len(validation_indices) == 0:
            raise ValueError(f"Fold {fold_number} has an empty partition")
        if np.intersect1d(train_indices, validation_indices).size:
            raise ValueError(
                f"Fold {fold_number} has overlapping train and validation rows"
            )

        groups_disjoint = True
        if group_array is not None:
            shared = set(group_array[train_indices].tolist()) & set(
                group_array[validation_indices].tolist()
            )
            groups_disjoint = not shared
            if not groups_disjoint:
                raise ValueError(
                    f"Fold {fold_number} leaks {len(shared)} scaffold group(s) "
                    "across the fold boundary, so the refit would not be "
                    "scaffold-disjoint"
                )

        fold_name = f"{fold_prefix}{fold_number}"
        projection = TrainOnlyProjection(
            method=method,
            n_components=int(n_components),
            scale=bool(scale),
            angle_scale=angle_scale,
            random_state=int(random_state),
        )
        # The reduction is fitted on this fold's training rows only. For ANOVA
        # the labels passed in are this fold's training labels, so a held-out
        # label can never influence the selected features.
        if method == "anova":
            projection.fit_anova(
                x[train_indices], y[train_indices], fold_name=fold_name
            )
        else:
            projection.fit(x[train_indices], fold_name=fold_name)

        reduced_train = projection.transform(x[train_indices])
        reduced_validation = projection.transform(x[validation_indices])

        model = factory(int(seed))
        model.fit(reduced_train, y[train_indices])
        probabilities = np.asarray(
            model.predict_proba(reduced_validation)[:, 1], dtype=np.float64
        )
        out[validation_indices] = probabilities

        records.append(
            FoldRecord(
                fold=int(fold_number),
                training_fold=projection.training_fold,
                n_train=int(len(train_indices)),
                n_validation=int(len(validation_indices)),
                n_positive_train=int(y[train_indices].sum()),
                n_positive_validation=int(y[validation_indices].sum()),
                auroc=float(
                    roc_auc_score(y[validation_indices], probabilities)
                ),
                selected_indices=(
                    projection.selected_indices_.tolist()
                    if projection.selected_indices_ is not None
                    else None
                ),
                explained_variance_total=(
                    float(projection.explained_variance_ratio_.sum())
                    if projection.explained_variance_ratio_ is not None
                    else None
                ),
                angle_factor=(
                    float(projection.angle_factor_)
                    if angle_scale is not None
                    else None
                ),
                input_dim=int(projection.input_dim),
                output_dim=int(projection.output_dim),
                groups_disjoint=groups_disjoint,
                held_out_rows_excluded_from_fit=True,
            )
        )

    if np.isnan(out).any():
        missing = np.flatnonzero(np.isnan(out))
        raise RuntimeError(
            f"Out-of-fold predictions do not cover every molecule "
            f"(missing {len(missing)}, first {missing[:5].tolist()})"
        )

    return ReducedFoldCVResult(
        oof_probabilities=out,
        fold_records=records,
        method=str(method),
        n_components=int(n_components),
    )


def selection_stability(records: Sequence[FoldRecord]) -> dict[str, Any]:
    """How much the ANOVA selection moved between folds.

    Reported because the before/after comparison has to say whether the
    correction changed *which* features are selected, not only the score. A
    selection that is identical in every fold is stable; a selection that
    changes a third of its indices per fold was never a fixed feature set.
    """
    selections = [
        record.selected_indices
        for record in records
        if record.selected_indices is not None
    ]
    if not selections:
        return {
            "n_folds": 0,
            "note": "not an ANOVA reduction; there is no selected index set",
        }

    sets = [set(int(index) for index in selection) for selection in selections]
    union = set().union(*sets)
    intersection = set(sets[0]).intersection(*sets[1:]) if len(sets) > 1 else sets[0]
    sizes = [len(selection) for selection in selections]

    # Pairwise Jaccard between folds, so a reader can see whether two folds
    # agree or merely share a few indices.
    jaccard: list[float] = []
    for left in range(len(sets)):
        for right in range(left + 1, len(sets)):
            denominator = len(sets[left] | sets[right])
            jaccard.append(
                len(sets[left] & sets[right]) / denominator if denominator else 1.0
            )

    return {
        "n_folds": int(len(sets)),
        "selected_per_fold": [sorted(selection) for selection in sets],
        "n_distinct_indices": int(len(union)),
        "n_common_to_every_fold": int(len(intersection)),
        "common_to_every_fold": sorted(intersection),
        "size_min": int(min(sizes)),
        "size_max": int(max(sizes)),
        "pairwise_jaccard_min": float(min(jaccard)) if jaccard else 1.0,
        "pairwise_jaccard_mean": float(np.mean(jaccard)) if jaccard else 1.0,
        "fully_stable": bool(len(union) == len(intersection)),
    }
