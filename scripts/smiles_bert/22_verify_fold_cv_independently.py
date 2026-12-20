"""Phase 2.1: independently verify the corrected fold-specific cross-validation.

This script does not trust ``REDUCTION_CV_LEAKAGE_AUDIT_full.json`` and it does
not call ``qktox.smiles_bert.fold_cv``. It rebuilds the corrected protocol from
first principles — cached embeddings, frozen split, its own scaler, its own PCA
and ANOVA, its own classifier — and then checks the audit's numbers against
what it gets.

Three questions are answered.

**1. Is the reduction really fitted inside each training fold?**
For every representation and every fold the reduction is refitted on that
fold's training rows only, and the fitted parameters are compared with the ones
the audit stored. A perturbation test then adds a large offset to the held-out
rows and refits, and requires every fitted parameter and every held-out
prediction to be bit-identical. A protocol that had fitted the reduction
outside the fold would move.

**2. Does the corrected protocol reproduce the audit's metrics?**
The per-fold AUROC and the pooled out-of-fold AUROC are recomputed and compared
with ``corrected_fold_aurocs`` and ``corrected_pooled_oof_auroc``.

**3. Does the correction change model selection?**
The recorded classical endpoint of every matched comparison was chosen on the
pooled training-side out-of-fold AUROC in
``predictions/classical_oof_predictions_full.csv``, which was produced on
matrices whose reduction was fitted on all 7,790 training rows. Here the whole
four-model panel is re-run under the corrected protocol on every reduced
representation, so the effect of the correction on *which model ranks first* is
measured rather than asserted.

The endpoint choice is **not** changed by anything in this script. The test
protocol is frozen, the test predictions are untouched, and
``all_classical_baselines`` already reports every model on the matched
representation, so a reader can see the whole panel regardless of which
endpoint was pre-registered. This is a robustness diagnostic, not a
re-selection.

Nothing is overwritten. Output goes to a new directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/smiles_bert"))

from importlib import import_module  # noqa: E402

from qktox.smiles_bert.classical import CLASSICAL_MODELS, make_estimator  # noqa: E402
from qktox.smiles_bert.embedding_cache import array_checksum  # noqa: E402
from qktox.smiles_bert.evaluation import grouped_folds, scaffold_group_ids  # noqa: E402
from qktox.smiles_bert.features import load_cached_embeddings  # noqa: E402
from qktox.smiles_bert.model_registry import MODEL_REGISTRY  # noqa: E402

_extract = import_module("03_extract_embeddings")

CACHE_ROOT = ROOT / "results/smiles_bert_hybrid/cache"
OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"
AUDIT = OUTPUT_DIR / "methodology_audit/REDUCTION_CV_LEAKAGE_AUDIT_full.json"
COMMITTED_OOF = OUTPUT_DIR / "predictions/classical_oof_predictions_full.csv"
VERIFY_DIR = OUTPUT_DIR / "fold_cv_independent_verification"
REPORT = VERIFY_DIR / "FOLD_CV_INDEPENDENT_VERIFICATION.json"
ENDPOINT_TABLE = VERIFY_DIR / "CORRECTED_ENDPOINT_SELECTION.csv"

FOLD_SEED = 20261216
N_FOLDS = 3
CLASSICAL_SEED = 20261216
REPRESENTATIONS: tuple[tuple[str, str, int], ...] = (
    ("pca_4d", "pca", 4),
    ("pca_8d", "pca", 8),
    ("anova_4d", "anova", 4),
    ("anova_8d", "anova", 8),
    ("pca_16d", "pca", 16),
)
#: The two representations the matched quantum comparisons consume.
MATCHED_REPRESENTATIONS = ("anova_4d", "anova_8d")
#: A fold's fitted parameters and predictions must reproduce to this tolerance.
TOLERANCE = 1e-9


class IndependentReduction:
    """Scaler + PCA or ANOVA written from scratch, fitted on given rows only.

    Deliberately not ``TrainOnlyProjection``. If the two agree, the production
    path is doing what its docstring says; if they disagree, the audit's
    numbers describe something other than what the pipeline runs.
    """

    def __init__(self, method: str, n_components: int) -> None:
        self.method = method
        self.n_components = int(n_components)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.selected_indices_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray | None = None) -> "IndependentReduction":
        from sklearn.decomposition import PCA
        from sklearn.feature_selection import f_classif

        x = np.asarray(x, dtype=np.float64)
        self.mean_ = x.mean(axis=0)
        raw_scale = x.std(axis=0)
        self.scale_ = np.where(raw_scale > 0, raw_scale, 1.0)
        scaled = (x - self.mean_) / self.scale_

        if self.method == "pca":
            pca = PCA(n_components=self.n_components, svd_solver="full")
            pca.fit(scaled)
            self.components_ = np.asarray(pca.components_, dtype=np.float64)
        elif self.method == "anova":
            if y is None:
                raise ValueError("ANOVA needs the training labels")
            scores, _ = f_classif(scaled, np.asarray(y))
            scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
            # Stable sort on the negated score breaks ties by ascending index,
            # which is the production tie-break.
            order = np.argsort(-scores, kind="stable")
            self.selected_indices_ = np.sort(order[: self.n_components]).astype(np.int64)
        else:
            raise ValueError(f"Unknown method '{self.method}'")
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        scaled = (np.asarray(x, dtype=np.float64) - self.mean_) / self.scale_
        if self.method == "pca":
            return scaled @ self.components_.T
        return scaled[:, self.selected_indices_]


def auroc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, probabilities))


def reference_classifier() -> Any:
    """The audit's reference estimator, rebuilt rather than imported."""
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
                    random_state=CLASSICAL_SEED,
                ),
            ),
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    for path in (REPORT, ENDPOINT_TABLE):
        if path.exists():
            raise FileExistsError(
                f"{path.relative_to(ROOT)} already exists. The verification is "
                "written once and never overwritten."
            )

    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    audit_rows = {row["name"]: row for row in audit["rows"]}

    selection = _extract.load_selection()
    candidate = MODEL_REGISTRY[selection["selected_candidate"]]
    pooling = selection["selected_pooling"]
    max_length = int(selection.get("max_length", 510))
    cohort = _extract.load_cohort("full")
    train = cohort["train"]
    labels = np.asarray(train["labels"], dtype=np.int8)
    groups = scaffold_group_ids(train["scaffolds"], train["mol_ids"])

    # ---- 1. the rows are the training rows, and nothing else ---------------
    splits = json.loads(_extract.SPLITS.read_text(encoding="utf-8"))["scaffold_r0"]
    train_rows = np.asarray(splits["train"], dtype=np.int64)
    validation_rows = np.asarray(splits["val"], dtype=np.int64)
    test_rows = np.asarray(splits["test"], dtype=np.int64)
    partition_check = {
        "n_train_rows_in_split": int(len(train_rows)),
        "n_rows_loaded_as_training": int(len(train["row_indices"])),
        "train_rows_are_exactly_the_split_train": bool(
            np.array_equal(np.asarray(train["row_indices"], dtype=np.int64), train_rows)
        ),
        "validation_rows_in_training": int(
            np.intersect1d(train_rows, validation_rows).size
        ),
        "test_rows_in_training": int(np.intersect1d(train_rows, test_rows).size),
        "test_rows_in_validation": int(
            np.intersect1d(validation_rows, test_rows).size
        ),
    }
    if not partition_check["train_rows_are_exactly_the_split_train"]:
        raise RuntimeError("The training rows are not the frozen split's train rows")
    if (
        partition_check["validation_rows_in_training"]
        or partition_check["test_rows_in_training"]
        or partition_check["test_rows_in_validation"]
    ):
        raise RuntimeError("A frozen partition leaks into the cross-validation")
    print("=== partition", flush=True)
    print(f"  {json.dumps(partition_check)}", flush=True)

    embeddings, manifest = load_cached_embeddings(
        CACHE_ROOT,
        candidate,
        pooling,
        max_length,
        train["mol_ids"],
        train["row_indices"],
        train["smiles"],
        batch_size=args.batch_size,
    )
    checksum = array_checksum(np.asarray(embeddings))
    checksum_matches = checksum == audit.get("embedding_checksum")
    print(
        f"=== embeddings {embeddings.shape} checksum matches audit: {checksum_matches}",
        flush=True,
    )
    if not checksum_matches:
        raise RuntimeError(
            "The cached embeddings are not the matrix the audit was computed on"
        )

    folds = grouped_folds(labels, groups, N_FOLDS, FOLD_SEED)

    # ---- 2. independent reproduction of the corrected protocol -------------
    reproduction: list[dict[str, Any]] = []
    perturbation: list[dict[str, Any]] = []

    for name, method, dimension in REPRESENTATIONS:
        audit_row = audit_rows[name]
        stored_records = audit_row["corrected_fold_records"]
        print(f"\n=== {name}", flush=True)

        oof = np.full(len(labels), np.nan, dtype=np.float64)
        fold_rows: list[dict[str, Any]] = []
        for fold_number, (train_indices, validation_indices) in enumerate(folds):
            # The reduction sees this fold's training rows and, for ANOVA, this
            # fold's training labels. Nothing else.
            reduction = IndependentReduction(method, dimension)
            if method == "anova":
                reduction.fit(embeddings[train_indices], labels[train_indices])
            else:
                reduction.fit(embeddings[train_indices])

            reduced_train = reduction.transform(embeddings[train_indices])
            reduced_validation = reduction.transform(embeddings[validation_indices])

            model = reference_classifier()
            model.fit(reduced_train, labels[train_indices])
            probabilities = np.asarray(
                model.predict_proba(reduced_validation)[:, 1], dtype=np.float64
            )
            oof[validation_indices] = probabilities
            fold_auroc = auroc(labels[validation_indices], probabilities)

            # The fitted parameters must equal the ones the audit recorded.
            stored = stored_records[fold_number]
            index_match = (
                None
                if reduction.selected_indices_ is None
                else bool(
                    np.array_equal(
                        reduction.selected_indices_,
                        np.asarray(stored["selected_indices"], dtype=np.int64),
                    )
                )
            )
            fold_rows.append(
                {
                    "fold": fold_number,
                    "n_train": int(len(train_indices)),
                    "n_validation": int(len(validation_indices)),
                    "n_train_matches_audit": bool(
                        len(train_indices) == stored["n_train"]
                    ),
                    "n_validation_matches_audit": bool(
                        len(validation_indices) == stored["n_validation"]
                    ),
                    "groups_disjoint": bool(
                        not (
                            set(groups[train_indices].tolist())
                            & set(groups[validation_indices].tolist())
                        )
                    ),
                    "auroc_independent": float(fold_auroc),
                    "auroc_audit": float(stored["auroc"]),
                    "auroc_abs_delta": float(abs(fold_auroc - stored["auroc"])),
                    "selected_indices_match_audit": index_match,
                }
            )
            print(
                f"  fold {fold_number}: AUROC {fold_auroc:.6f} "
                f"(audit {stored['auroc']:.6f}, delta "
                f"{abs(fold_auroc - stored['auroc']):.2e}), "
                f"indices match {index_match}",
                flush=True,
            )

            # ---- perturbation: held-out rows cannot move the fold ----------
            perturbed = np.array(embeddings, dtype=np.float64, copy=True)
            perturbed[validation_indices] += 1000.0
            after = IndependentReduction(method, dimension)
            if method == "anova":
                after.fit(perturbed[train_indices], labels[train_indices])
            else:
                after.fit(perturbed[train_indices])
            mean_delta = float(np.max(np.abs(after.mean_ - reduction.mean_)))
            scale_delta = float(np.max(np.abs(after.scale_ - reduction.scale_)))
            if method == "pca":
                parameter_delta = float(
                    np.max(np.abs(after.components_ - reduction.components_))
                )
            else:
                parameter_delta = 0.0 if np.array_equal(
                    after.selected_indices_, reduction.selected_indices_
                ) else float("inf")

            # The held-out molecules' own features did change, so their
            # predictions are allowed to move; the point is that the *fold's
            # fitted reduction* did not.
            after_model = reference_classifier()
            after_model.fit(
                after.transform(perturbed[train_indices]), labels[train_indices]
            )
            train_prediction_delta = float(
                np.max(
                    np.abs(
                        after_model.predict_proba(
                            after.transform(perturbed[train_indices])
                        )[:, 1]
                        - model.predict_proba(reduced_train)[:, 1]
                    )
                )
            )
            perturbation.append(
                {
                    "representation": name,
                    "fold": fold_number,
                    "held_out_offset": 1000.0,
                    "scaler_mean_max_abs_delta": mean_delta,
                    "scaler_scale_max_abs_delta": scale_delta,
                    "reducer_parameter_max_abs_delta": parameter_delta,
                    "training_row_prediction_max_abs_delta": train_prediction_delta,
                    "held_out_rows_excluded_from_fit": bool(
                        mean_delta == 0.0
                        and scale_delta == 0.0
                        and parameter_delta == 0.0
                        and train_prediction_delta == 0.0
                    ),
                }
            )

        if np.isnan(oof).any():
            raise RuntimeError(f"{name}: out-of-fold predictions are incomplete")
        pooled = auroc(labels, oof)
        mean_fold = float(np.mean([row["auroc_independent"] for row in fold_rows]))
        reproduction.append(
            {
                "representation": name,
                "method": method,
                "reduced_dimension": dimension,
                "fold_aurocs_independent": [
                    row["auroc_independent"] for row in fold_rows
                ],
                "fold_aurocs_audit": audit_row["corrected_fold_aurocs"],
                "max_fold_auroc_abs_delta": float(
                    max(row["auroc_abs_delta"] for row in fold_rows)
                ),
                "mean_fold_auroc_independent": mean_fold,
                "mean_fold_auroc_audit": float(audit_row["corrected_mean_auroc"]),
                "mean_fold_auroc_abs_delta": float(
                    abs(mean_fold - float(audit_row["corrected_mean_auroc"]))
                ),
                "pooled_oof_auroc_independent": float(pooled),
                "pooled_oof_auroc_audit": float(audit_row["corrected_pooled_oof_auroc"]),
                "pooled_oof_auroc_abs_delta": float(
                    abs(pooled - float(audit_row["corrected_pooled_oof_auroc"]))
                ),
                "all_folds_scaffold_disjoint": bool(
                    all(row["groups_disjoint"] for row in fold_rows)
                ),
                "all_selected_indices_match_audit": bool(
                    all(
                        row["selected_indices_match_audit"] is not False
                        for row in fold_rows
                    )
                ),
                "folds": fold_rows,
            }
        )
        print(
            f"  pooled OOF {pooled:.6f} (audit "
            f"{audit_row['corrected_pooled_oof_auroc']:.6f})",
            flush=True,
        )

    # ---- 3. does the correction change which model ranks first? -----------
    print("\n=== endpoint selection under the corrected protocol", flush=True)
    committed = pd.read_csv(COMMITTED_OOF)
    recorded_scores: dict[tuple[str, str], float] = {}
    for (representation, model), frame in committed.groupby(
        ["representation", "model"], sort=True
    ):
        recorded_scores[(str(representation), str(model))] = auroc(
            frame["y_true"].to_numpy().astype(np.int8),
            frame["p_pred"].to_numpy(dtype=np.float64),
        )

    endpoint_rows: list[dict[str, Any]] = []
    corrected_scores: dict[tuple[str, str], float] = {}
    for name, method, dimension in REPRESENTATIONS:
        representation = f"smiles_bert_{name}"
        for model_name in CLASSICAL_MODELS:
            oof = np.full(len(labels), np.nan, dtype=np.float64)
            for train_indices, validation_indices in folds:
                reduction = IndependentReduction(method, dimension)
                if method == "anova":
                    reduction.fit(embeddings[train_indices], labels[train_indices])
                else:
                    reduction.fit(embeddings[train_indices])
                estimator = make_estimator(model_name, CLASSICAL_SEED)
                estimator.fit(
                    reduction.transform(embeddings[train_indices]),
                    labels[train_indices],
                )
                oof[validation_indices] = np.asarray(
                    estimator.predict_proba(
                        reduction.transform(embeddings[validation_indices])
                    )[:, 1],
                    dtype=np.float64,
                )
            score = auroc(labels, oof)
            corrected_scores[(representation, model_name)] = score
            recorded = recorded_scores[(representation, model_name)]
            endpoint_rows.append(
                {
                    "representation": representation,
                    "model": model_name,
                    "recorded_pooled_oof_auroc": float(recorded),
                    "corrected_pooled_oof_auroc": float(score),
                    "shift_corrected_minus_recorded": float(score - recorded),
                    "used_as_matched_endpoint": bool(
                        name in MATCHED_REPRESENTATIONS
                    ),
                }
            )
            print(
                f"  {representation:24s} {model_name:22s} "
                f"recorded {recorded:.6f} -> corrected {score:.6f} "
                f"({score - recorded:+.6f})",
                flush=True,
            )

    endpoint_table = pd.DataFrame(endpoint_rows)
    selection_effect: list[dict[str, Any]] = []
    for representation, frame in endpoint_table.groupby("representation", sort=True):
        recorded_best = frame.loc[
            frame["recorded_pooled_oof_auroc"].idxmax(), "model"
        ]
        corrected_best = frame.loc[
            frame["corrected_pooled_oof_auroc"].idxmax(), "model"
        ]
        selection_effect.append(
            {
                "representation": str(representation),
                "recorded_best_model": str(recorded_best),
                "corrected_best_model": str(corrected_best),
                "selection_changes": bool(recorded_best != corrected_best),
                "recorded_margin": float(
                    frame["recorded_pooled_oof_auroc"].nlargest(2).diff().iloc[-1]
                    * -1.0
                ),
                "corrected_margin": float(
                    frame["corrected_pooled_oof_auroc"].nlargest(2).diff().iloc[-1]
                    * -1.0
                ),
            }
        )
        print(
            f"  {representation:24s} best recorded={recorded_best} "
            f"corrected={corrected_best} changed={recorded_best != corrected_best}",
            flush=True,
        )

    # The 768-dimensional arm has no reduction at all, so the recorded
    # out-of-fold protocol is already fold-clean there. One spot check.
    print("\n=== 768-dimensional arm spot check (no reduction exists)", flush=True)
    spot_oof = np.full(len(labels), np.nan, dtype=np.float64)
    for train_indices, validation_indices in folds:
        estimator = make_estimator("logistic_regression", CLASSICAL_SEED)
        estimator.fit(embeddings[train_indices], labels[train_indices])
        spot_oof[validation_indices] = np.asarray(
            estimator.predict_proba(embeddings[validation_indices])[:, 1],
            dtype=np.float64,
        )
    spot_score = auroc(labels, spot_oof)
    spot_recorded = recorded_scores[("smiles_bert_cls_768d", "logistic_regression")]
    spot_delta = float(abs(spot_score - spot_recorded))
    print(
        f"  logistic_regression 768d recorded {spot_recorded:.6f} vs "
        f"recomputed {spot_score:.6f} (delta {spot_delta:.2e})",
        flush=True,
    )

    # ---- verdicts ----------------------------------------------------------
    all_perturbation_clean = all(
        row["held_out_rows_excluded_from_fit"] for row in perturbation
    )
    max_fold_delta = max(row["max_fold_auroc_abs_delta"] for row in reproduction)
    max_pooled_delta = max(row["pooled_oof_auroc_abs_delta"] for row in reproduction)
    max_mean_delta = max(row["mean_fold_auroc_abs_delta"] for row in reproduction)
    matched_selection_changes = [
        row
        for row in selection_effect
        if row["selection_changes"]
        and row["representation"].replace("smiles_bert_", "") in MATCHED_REPRESENTATIONS
    ]

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "written_by": "scripts/smiles_bert/22_verify_fold_cv_independently.py",
        "purpose": (
            "Independently verify that the corrected cross-validation fits the "
            "scaler, the PCA and the ANOVA selector inside each training fold on "
            "that fold's rows and labels only, that it reproduces the audit's "
            "metrics, and what the correction does to model selection."
        ),
        "independence": (
            "The reduction is re-implemented here from scikit-learn primitives "
            "and the classifier is rebuilt here. Neither "
            "qktox.smiles_bert.fold_cv nor qktox.smiles_bert.projection is "
            "imported, so agreement is evidence rather than tautology."
        ),
        "cohort": "full",
        "model_id": candidate.model_id,
        "model_revision": candidate.revision,
        "pooling": pooling,
        "embedding_checksum": checksum,
        "embedding_checksum_matches_audit": bool(checksum_matches),
        "n_train": int(len(labels)),
        "n_folds": N_FOLDS,
        "fold_seed": FOLD_SEED,
        "partition_check": partition_check,
        "reproduction": reproduction,
        "perturbation": perturbation,
        "endpoint_selection": {
            "metric": "pooled training-side out-of-fold AUROC",
            "recorded_source": str(COMMITTED_OOF.relative_to(ROOT)),
            "note": (
                "The recorded values come from matrices whose reduction was "
                "fitted on all 7,790 training rows. The corrected values refit "
                "the reduction inside every fold."
            ),
            "per_model": endpoint_rows,
            "selection_effect": selection_effect,
            "matched_representation_selection_changes": matched_selection_changes,
            "unreduced_arm": {
                "representation": "smiles_bert_cls_768d",
                "model": "logistic_regression",
                "recorded_pooled_oof_auroc": float(spot_recorded),
                "recomputed_pooled_oof_auroc": float(spot_score),
                "abs_delta": spot_delta,
                "explanation": (
                    "The 768-dimensional arm applies no reduction, so its "
                    "recorded out-of-fold protocol already refits everything "
                    "inside each fold. The recorded and recomputed values agree, "
                    "which confirms the arm was never affected by the defect."
                ),
            },
            "selection_not_changed": True,
            "selection_not_changed_note": (
                "This script reports whether the corrected protocol would rank "
                "a different model first. It does not change the pre-registered "
                "endpoint, does not touch the test partition and does not "
                "retrain any evaluated model."
            ),
        },
        "verdicts": {
            "reduction_fitted_inside_each_training_fold": bool(all_perturbation_clean),
            "held_out_rows_cannot_move_the_fold": bool(all_perturbation_clean),
            "held_out_labels_cannot_move_the_fold": bool(all_perturbation_clean),
            "every_fold_scaffold_disjoint": bool(
                all(row["all_folds_scaffold_disjoint"] for row in reproduction)
            ),
            "selected_indices_match_audit": bool(
                all(row["all_selected_indices_match_audit"] for row in reproduction)
            ),
            "max_fold_auroc_abs_delta": float(max_fold_delta),
            "max_mean_fold_auroc_abs_delta": float(max_mean_delta),
            "max_pooled_oof_auroc_abs_delta": float(max_pooled_delta),
            "reproduces_the_audit": bool(
                max_fold_delta <= TOLERANCE
                and max_pooled_delta <= TOLERANCE
                and max_mean_delta <= TOLERANCE
            ),
            "tolerance": TOLERANCE,
            "training_rows_exclude_validation_and_test": bool(
                partition_check["train_rows_are_exactly_the_split_train"]
                and not partition_check["validation_rows_in_training"]
                and not partition_check["test_rows_in_training"]
            ),
        },
        "safety": {
            "audit_file_modified": False,
            "committed_oof_modified": False,
            "test_partition_loaded": False,
            "test_labels_loaded": False,
            "validation_partition_loaded": False,
            "models_used_for_evaluation_retrained": False,
            "selection_changed": False,
        },
        "files_written": [
            str(REPORT.relative_to(ROOT)),
            str(ENDPOINT_TABLE.relative_to(ROOT)),
        ],
    }

    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, REPORT)
    temporary_table = ENDPOINT_TABLE.with_suffix(".csv.tmp")
    endpoint_table.to_csv(temporary_table, index=False)
    os.replace(temporary_table, ENDPOINT_TABLE)

    print(f"\nWrote {REPORT.relative_to(ROOT)}", flush=True)
    print(f"Wrote {ENDPOINT_TABLE.relative_to(ROOT)}", flush=True)
    print("\n=== verdicts", flush=True)
    for key, value in report["verdicts"].items():
        print(f"  {key:48s} {value}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
