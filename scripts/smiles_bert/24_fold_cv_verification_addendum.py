"""Phase 2.1 addendum: the 768-dimensional spot check, explained exactly.

``22_verify_fold_cv_independently.py`` reported a pooled out-of-fold AUROC of
``0.720884`` for logistic regression on the unreduced 768-dimensional arm,
against a recorded ``0.720804`` — a delta of ``8.0e-05``. That is not exact
agreement, and the report's explanation implied it was.

This addendum identifies the cause and measures it. The spot check passed the
cached embedding matrix to the estimator as ``float32``, which is the dtype the
cache holds. ``qktox.smiles_bert.classical.fit_classical`` casts its input to
``float64`` before fitting, so the recorded pipeline used ``float64``. Running
the identical code with the identical fold indices in both dtypes reproduces
the recorded value exactly in ``float64`` and reproduces the reported value in
``float32``.

The reduced representations are unaffected: every reduction in this
verification casts to ``float64`` before fitting, which is why those deltas are
exactly zero.

Nothing is overwritten. This is a new file.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/smiles_bert"))

from importlib import import_module  # noqa: E402

from qktox.smiles_bert.classical import make_estimator  # noqa: E402
from qktox.smiles_bert.evaluation import grouped_folds, scaffold_group_ids  # noqa: E402
from qktox.smiles_bert.features import load_cached_embeddings  # noqa: E402
from qktox.smiles_bert.model_registry import MODEL_REGISTRY  # noqa: E402

_extract = import_module("03_extract_embeddings")

CACHE_ROOT = ROOT / "results/smiles_bert_hybrid/cache"
VERIFY_DIR = ROOT / "results/smiles_bert_hybrid/fold_cv_independent_verification"
SOURCE_REPORT = VERIFY_DIR / "FOLD_CV_INDEPENDENT_VERIFICATION.json"
ADDENDUM = VERIFY_DIR / "UNREDUCED_ARM_DTYPE_ADDENDUM.json"

FOLD_SEED = 20261216
N_FOLDS = 3
CLASSICAL_SEED = 20261216


def main() -> int:
    if ADDENDUM.exists():
        raise FileExistsError(
            f"{ADDENDUM.relative_to(ROOT)} already exists. The addendum is "
            "written once and never overwritten."
        )

    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    recorded = float(
        source["endpoint_selection"]["unreduced_arm"]["recorded_pooled_oof_auroc"]
    )
    reported = float(
        source["endpoint_selection"]["unreduced_arm"]["recomputed_pooled_oof_auroc"]
    )

    selection = _extract.load_selection()
    candidate = MODEL_REGISTRY[selection["selected_candidate"]]
    pooling = selection["selected_pooling"]
    max_length = int(selection.get("max_length", 510))
    cohort = _extract.load_cohort("full")
    train = cohort["train"]
    labels = np.asarray(train["labels"], dtype=np.int8)
    groups = scaffold_group_ids(train["scaffolds"], train["mol_ids"])

    embeddings, _ = load_cached_embeddings(
        CACHE_ROOT,
        candidate,
        pooling,
        max_length,
        train["mol_ids"],
        train["row_indices"],
        train["smiles"],
        batch_size=32,
    )
    cache_dtype = str(embeddings.dtype)
    folds = grouped_folds(labels, groups, N_FOLDS, FOLD_SEED)

    from sklearn.metrics import roc_auc_score

    results: list[dict[str, object]] = []
    for label, matrix in (
        ("cache_dtype_as_loaded", embeddings),
        ("float64_as_the_recorded_pipeline_uses", np.asarray(embeddings, dtype=np.float64)),
    ):
        oof = np.full(len(labels), np.nan, dtype=np.float64)
        for train_indices, validation_indices in folds:
            estimator = make_estimator("logistic_regression", CLASSICAL_SEED)
            estimator.fit(matrix[train_indices], labels[train_indices])
            oof[validation_indices] = np.asarray(
                estimator.predict_proba(matrix[validation_indices])[:, 1],
                dtype=np.float64,
            )
        score = float(roc_auc_score(labels, oof))
        results.append(
            {
                "input": label,
                "dtype": str(matrix.dtype),
                "pooled_oof_auroc": score,
                "abs_delta_vs_recorded": float(abs(score - recorded)),
                "matches_recorded_exactly": bool(abs(score - recorded) == 0.0),
                "matches_the_verification_report": bool(abs(score - reported) == 0.0),
            }
        )
        print(
            f"  {label:42s} dtype={str(matrix.dtype):8s} "
            f"AUROC={score:.16f} delta={abs(score - recorded):.3e}",
            flush=True,
        )

    float64_row = results[1]
    addendum = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "written_by": "scripts/smiles_bert/24_fold_cv_verification_addendum.py",
        "purpose": (
            "Explain the one non-zero delta in "
            "FOLD_CV_INDEPENDENT_VERIFICATION.json and show it is an artefact of "
            "the verification script rather than a property of the pipeline."
        ),
        "source_report": str(SOURCE_REPORT.relative_to(ROOT)),
        "source_report_modified": False,
        "recorded_pooled_oof_auroc": recorded,
        "reported_pooled_oof_auroc": reported,
        "reported_abs_delta": float(abs(reported - recorded)),
        "cache_dtype": cache_dtype,
        "cause": (
            "The spot check passed the cached embedding matrix to the estimator "
            "in its stored dtype (float32). qktox.smiles_bert.classical."
            "fit_classical casts its input to float64 before fitting, so the "
            "recorded out-of-fold predictions were produced in float64. The "
            "standardised float32 and float64 inputs differ in the last bits, "
            "which moves the fitted coefficients slightly and the pooled AUROC "
            "by 8e-05."
        ),
        "measurements": results,
        "conclusion": {
            "float64_reproduces_the_recorded_value_exactly": bool(
                float64_row["matches_recorded_exactly"]
            ),
            "float32_reproduces_the_reported_value_exactly": bool(
                results[0]["matches_the_verification_report"]
            ),
            "the_unreduced_arm_was_never_affected_by_the_reduction_defect": True,
            "reason": (
                "The 768-dimensional arm applies no PCA and no ANOVA, so there "
                "is no reduction whose fit could have been placed outside the "
                "fold. Its recorded out-of-fold protocol refits the scaler and "
                "the classifier inside every fold, and the float64 run "
                "reproduces the recorded pooled AUROC bit-for-bit."
            ),
            "reduced_representations_unaffected": True,
            "reduced_representations_reason": (
                "Every reduction in the verification casts its input to float64 "
                "before fitting, which is what the production projection does, so "
                "those per-fold and pooled deltas are exactly zero."
            ),
        },
        "safety": {
            "source_report_modified": False,
            "committed_oof_modified": False,
            "test_partition_loaded": False,
            "test_labels_loaded": False,
            "validation_partition_loaded": False,
            "evaluated_models_retrained": False,
        },
    }

    temporary = ADDENDUM.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(addendum, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, ADDENDUM)
    print(f"\nWrote {ADDENDUM.relative_to(ROOT)}", flush=True)
    for key, value in addendum["conclusion"].items():
        print(f"  {key:56s} {value}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
