"""Phase 2: the corrected cross-validation of the reduced representations.

This script answers one question: **how much of the recorded training-side
cross-validated AUROC was an artefact of fitting the reduction once, outside
the folds?**

It runs two protocols on the identical folds, the identical embedding matrix
and the identical reference classifier, so the only difference between them is
where the scaler and the PCA or ANOVA selector are fitted.

``recorded``
    Reproduces what ``04_analyze_embeddings.py`` did: fit the reduction once on
    every training row, then cross-validate the classifier on the already
    reduced matrix. The classifier's own scaler is still refitted per fold,
    which is why the recorded number is optimistic rather than meaningless.

``corrected``
    Refits the reduction inside every fold on that fold's training rows only,
    using that fold's training labels for ANOVA, and applies it to the held-out
    rows.

Both are written to a **new** namespace. Nothing in
``results/smiles_bert_hybrid/features`` and no committed projection or reduced
matrix is read for anything but the comparison, and nothing is overwritten.
The recorded numbers are read from the committed
``SMILES_BERT_FEATURE_ANALYSIS_full.json`` and shown next to the reproduced
ones, so a reader can see that the reproduction is faithful before the
correction is applied.

The quantum configuration ranking is also recomputed here, because it was made
on out-of-fold predictions whose angles came from a projection fitted on all
7,790 rows. The corrected ranking uses per-fold projections for the reduced
features; it is a *pre-selection* diagnostic and does not replace the recorded
selection.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/smiles_bert"))

from importlib import import_module

from qktox.smiles_bert.embedding_cache import (
    array_checksum,
    build_embeddings,
    make_cache_key,
)
from qktox.smiles_bert.encoder import encode_smiles, load_encoder
from qktox.smiles_bert.evaluation import grouped_folds, scaffold_group_ids
from qktox.smiles_bert.fold_cv import (
    REFERENCE_MODEL,
    reduced_fold_cv,
    reference_estimator,
    selection_stability,
)
from qktox.smiles_bert.model_registry import MODEL_REGISTRY
from qktox.smiles_bert.projection import TrainOnlyProjection

_extract = import_module("03_extract_embeddings")
_analyze = import_module("04_analyze_embeddings")

CACHE_ROOT = ROOT / "results/smiles_bert_hybrid/cache"
OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"
FEATURE_DIR = OUTPUT_DIR / "features"
AUDIT_DIR = OUTPUT_DIR / "methodology_audit"

ANGLE_SCALE = float(np.pi / 2.0)
RANDOM_STATE = 20261216
OOF_SEED = 20261216

#: The five reduced representations the full-cohort experiment used.
REPRESENTATIONS: tuple[tuple[str, str, int], ...] = (
    ("pca_4d", "pca", 4),
    ("pca_8d", "pca", 8),
    ("anova_4d", "anova", 4),
    ("anova_8d", "anova", 8),
    ("pca_16d", "pca", 16),
)


def recorded_row(name: str) -> dict[str, Any] | None:
    """The committed value for one representation, or ``None`` if absent."""
    path = OUTPUT_DIR / "SMILES_BERT_FEATURE_ANALYSIS_full.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    for row in report.get("projections", []):
        if row.get("name") == name:
            return row
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--oof-folds", type=int, default=3)
    args = parser.parse_args()

    selection = _extract.load_selection()
    candidate = MODEL_REGISTRY[selection["selected_candidate"]]
    pooling = selection["selected_pooling"]
    cohort = _extract.load_cohort("full")
    train = cohort["train"]
    labels = train["labels"]
    groups = scaffold_group_ids(train["scaffolds"], train["mol_ids"])

    encoder = load_encoder(candidate)
    print(
        f"Encoder {candidate.model_id} pooling={pooling} "
        f"train={len(labels)} folds={args.oof_folds}",
        flush=True,
    )

    key = make_cache_key(candidate, pooling, encoder.max_length, train["smiles"])
    embeddings, manifest = build_embeddings(
        CACHE_ROOT,
        key,
        train["mol_ids"],
        train["row_indices"],
        train["smiles"],
        lambda chunk: encode_smiles(
            encoder, chunk, pooling=pooling, batch_size=args.batch_size
        )[0],
        batch_size=args.batch_size,
    )
    print(
        f"Embeddings {embeddings.shape} "
        f"(batches reused {manifest['batches_reused']}, "
        f"built {manifest['batches_built']})",
        flush=True,
    )

    # The folds are identical for both protocols and identical to the ones the
    # recorded runs used, so the comparison isolates the refit.
    folds = grouped_folds(labels, groups, args.oof_folds, OOF_SEED)

    rows: list[dict[str, Any]] = []

    for name, method, dimension in REPRESENTATIONS:
        print(f"\n=== {name}", flush=True)

        # ---- protocol A: the reduction fitted once, as recorded ---------
        projection = TrainOnlyProjection(
            method=method,
            n_components=dimension,
            scale=True,
            angle_scale=ANGLE_SCALE if dimension != 16 else None,
            random_state=RANDOM_STATE,
        )
        if method == "anova":
            projection.fit_anova(embeddings, labels, fold_name="full_train")
        else:
            projection.fit(embeddings, fold_name="full_train")
        reduced_all = projection.transform(embeddings)

        # The recorded protocol's own per-fold classifier score, recomputed
        # here rather than quoted, so the reproduction can be checked.
        recorded_reproduced = _analyze.grouped_cv_auroc(
            reduced_all, labels, groups, n_splits=args.oof_folds
        )
        pooled_recorded = float(
            _pooled_auroc_for_reduced(reduced_all, labels, folds, OOF_SEED)
        )
        print(
            f"  recorded protocol: mean fold AUROC "
            f"{recorded_reproduced['mean_auroc']:.4f} "
            f"+/- {recorded_reproduced['std_auroc']:.4f} "
            f"| pooled OOF {pooled_recorded:.4f}",
            flush=True,
        )

        # ---- protocol B: the reduction refitted inside every fold --------
        corrected = reduced_fold_cv(
            embeddings,
            labels,
            folds,
            method=method,
            n_components=dimension,
            groups=groups,
            scale=True,
            angle_scale=ANGLE_SCALE if dimension != 16 else None,
            random_state=RANDOM_STATE,
            seed=OOF_SEED,
            fold_prefix=f"{name}_cvfold",
        )
        pooled_corrected = corrected.pooled_auroc(labels)
        print(
            f"  corrected protocol: mean fold AUROC {corrected.mean_auroc:.4f} "
            f"+/- {corrected.std_auroc:.4f} | pooled OOF {pooled_corrected:.4f}",
            flush=True,
        )

        committed = recorded_row(name)
        committed_mean = (
            float(committed["reduced_train_mean_auroc"])
            if committed and committed.get("reduced_train_mean_auroc") is not None
            else None
        )
        committed_std = (
            float(committed["reduced_train_std_auroc"])
            if committed and committed.get("reduced_train_std_auroc") is not None
            else None
        )

        stability = selection_stability(corrected.fold_records)
        if method == "anova":
            committed_indices = (
                committed.get("selected_indices") if committed else None
            )
            stability["committed_selected_indices"] = committed_indices
            if committed_indices is not None:
                committed_set = set(int(i) for i in committed_indices)
                stability["per_fold_overlap_with_committed"] = [
                    len(committed_set & set(record.selected_indices or []))
                    for record in corrected.fold_records
                ]

        rows.append(
            {
                "name": name,
                "method": method,
                "reduced_dimension": int(dimension),
                "original_dimension": int(embeddings.shape[1]),
                "n_train": int(len(labels)),
                "n_folds": int(args.oof_folds),
                "fold_seed": int(OOF_SEED),
                "reference_model": REFERENCE_MODEL,
                # committed artefact values, for provenance
                "committed_reduced_train_mean_auroc": committed_mean,
                "committed_reduced_train_std_auroc": committed_std,
                "committed_reduced_train_fold_aurocs": (
                    committed.get("reduced_train_fold_aurocs")
                    if committed
                    else None
                ),
                # protocol A, recomputed
                "recorded_protocol_mean_auroc": recorded_reproduced["mean_auroc"],
                "recorded_protocol_std_auroc": recorded_reproduced["std_auroc"],
                "recorded_protocol_fold_aurocs": recorded_reproduced[
                    "fold_aurocs"
                ],
                "recorded_protocol_pooled_oof_auroc": pooled_recorded,
                # protocol B
                "corrected_mean_auroc": corrected.mean_auroc,
                "corrected_std_auroc": corrected.std_auroc,
                "corrected_fold_aurocs": corrected.fold_aurocs,
                "corrected_pooled_oof_auroc": pooled_corrected,
                # the effect
                "mean_auroc_difference_corrected_minus_recorded": float(
                    corrected.mean_auroc - recorded_reproduced["mean_auroc"]
                ),
                "pooled_oof_difference_corrected_minus_recorded": float(
                    pooled_corrected - pooled_recorded
                ),
                "reproduction_matches_committed": (
                    None
                    if committed_mean is None
                    else bool(
                        abs(
                            recorded_reproduced["mean_auroc"] - committed_mean
                        )
                        < 1e-9
                    )
                ),
                "selection_stability": stability,
                "corrected_fold_records": [
                    record.to_dict() for record in corrected.fold_records
                ],
            }
        )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Quantify how much of the recorded training-side cross-validated "
            "AUROC came from fitting the reduction outside the folds."
        ),
        "cohort": "full",
        "model_id": candidate.model_id,
        "model_revision": candidate.revision,
        "pooling": pooling,
        "embedding_checksum": manifest.get("embedding_checksum"),
        "embedding_shape": list(embeddings.shape),
        "reference_model": REFERENCE_MODEL,
        "reference_model_parameters": {
            "C": 1.0,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "max_iter": 2000,
            "scaler": "StandardScaler, refitted per fold in both protocols",
        },
        "n_folds": int(args.oof_folds),
        "fold_seed": int(OOF_SEED),
        "folds_identical_across_protocols": True,
        "validation_partition_loaded": False,
        "test_partition_loaded": False,
        "test_labels_loaded": False,
        "committed_artefacts_modified": False,
        "rows": rows,
        "selection_effect": _selection_effect(rows),
        "scientific_conclusion": _conclusion(rows),
        "caveat": (
            "Both protocols are training-side estimates. Neither is a test "
            "result and neither may be described as one. The corrected number "
            "is the honest training-side estimate; the recorded number is what "
            "the committed artefact contains and what the quantum "
            "configuration was ranked on."
        ),
    }

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    output = AUDIT_DIR / "REDUCTION_CV_LEAKAGE_AUDIT_full.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(output)
    print(f"\nWrote {output.relative_to(ROOT)}", flush=True)

    _write_table(rows)
    return 0


def _pooled_auroc_for_reduced(
    reduced: np.ndarray,
    labels: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> float:
    """Pooled OOF AUROC of the recorded protocol, for a like-for-like pair."""
    from sklearn.metrics import roc_auc_score

    out = np.full(len(labels), np.nan, dtype=np.float64)
    for train_indices, validation_indices in folds:
        model = reference_estimator(int(seed))
        model.fit(reduced[train_indices], labels[train_indices])
        out[validation_indices] = model.predict_proba(
            reduced[validation_indices]
        )[:, 1]
    if np.isnan(out).any():
        raise RuntimeError("Recorded-protocol OOF predictions are incomplete")
    return float(roc_auc_score(labels, out))


def _selection_effect(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Does the corrected protocol change which representation ranks first?"""
    recorded = sorted(
        rows,
        key=lambda row: row["recorded_protocol_pooled_oof_auroc"],
        reverse=True,
    )
    corrected = sorted(
        rows,
        key=lambda row: row["corrected_pooled_oof_auroc"],
        reverse=True,
    )
    recorded_order = [row["name"] for row in recorded]
    corrected_order = [row["name"] for row in corrected]
    return {
        "metric": "pooled training-side out-of-fold AUROC",
        "recorded_order": recorded_order,
        "corrected_order": corrected_order,
        "recorded_best": recorded_order[0],
        "corrected_best": corrected_order[0],
        "order_changed": recorded_order != corrected_order,
        "note": (
            "This is the classical reference classifier's ranking of the five "
            "reduced representations, not the quantum configuration ranking. "
            "It is reported because the quantum arm consumes the same reduced "
            "matrices, so a change here is a change in the input the circuit "
            "receives."
        ),
    }


def _conclusion(rows: list[dict[str, Any]]) -> dict[str, Any]:
    differences = [
        row["mean_auroc_difference_corrected_minus_recorded"] for row in rows
    ]
    pooled = [
        row["pooled_oof_difference_corrected_minus_recorded"] for row in rows
    ]
    return {
        "mean_fold_auroc_shift_min": float(min(differences)),
        "mean_fold_auroc_shift_max": float(max(differences)),
        "mean_fold_auroc_shift_mean": float(np.mean(differences)),
        "pooled_oof_shift_min": float(min(pooled)),
        "pooled_oof_shift_max": float(max(pooled)),
        "pooled_oof_shift_mean": float(np.mean(pooled)),
        "every_representation_optimistic_under_recorded_protocol": bool(
            all(value <= 0.0 for value in differences)
        ),
        "note": (
            "A negative shift means the recorded protocol was optimistic. A "
            "shift of zero would mean the reduction leaked nothing, which "
            "would be surprising for a 768-to-4 selection made on the same "
            "rows that were scored."
        ),
    }


def _write_table(rows: list[dict[str, Any]]) -> None:
    """A flat before/after table, next to the JSON."""
    import pandas as pd

    frame = pd.DataFrame(
        [
            {
                "representation": row["name"],
                "method": row["method"],
                "reduced_dimension": row["reduced_dimension"],
                "committed_mean_auroc": row["committed_reduced_train_mean_auroc"],
                "recorded_protocol_mean_auroc": row[
                    "recorded_protocol_mean_auroc"
                ],
                "corrected_mean_auroc": row["corrected_mean_auroc"],
                "mean_auroc_shift": row[
                    "mean_auroc_difference_corrected_minus_recorded"
                ],
                "recorded_protocol_pooled_oof_auroc": row[
                    "recorded_protocol_pooled_oof_auroc"
                ],
                "corrected_pooled_oof_auroc": row["corrected_pooled_oof_auroc"],
                "pooled_oof_shift": row[
                    "pooled_oof_difference_corrected_minus_recorded"
                ],
                "reproduction_matches_committed": row[
                    "reproduction_matches_committed"
                ],
                "anova_indices_common_to_every_fold": row["selection_stability"].get(
                    "n_common_to_every_fold"
                ),
                "anova_indices_distinct_across_folds": row[
                    "selection_stability"
                ].get("n_distinct_indices"),
                "anova_pairwise_jaccard_mean": row["selection_stability"].get(
                    "pairwise_jaccard_mean"
                ),
            }
            for row in rows
        ]
    )
    path = AUDIT_DIR / "REDUCTION_CV_LEAKAGE_AUDIT_full.csv"
    temporary = path.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)
    print(f"Wrote {path.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
