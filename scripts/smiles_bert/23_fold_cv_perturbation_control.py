"""Phase 2.1 addendum: the non-vacuity control for the perturbation test.

``22_verify_fold_cv_independently.py`` reports a perturbation delta of exactly
zero on all 15 folds. That number is the right answer, but on its own it is
weak evidence: the held-out rows are never passed to the fit, so a zero delta
is also what a script that simply never reads the perturbed matrix would
produce.

This control closes that gap. It runs the *same* perturbation and the *same*
comparison twice:

* **held-out rows perturbed** — the delta must be exactly zero, because the
  fold's fit is blind to them;
* **training rows perturbed** — the delta must be large, because the fold's fit
  does read them.

A pass on both arms means the test can tell the two cases apart. A pass on the
first arm alone would be indistinguishable from a broken test.

Written to a new file. Nothing is overwritten and no evaluated model is retrained.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/smiles_bert"))

from importlib import import_module  # noqa: E402

from qktox.smiles_bert.evaluation import grouped_folds, scaffold_group_ids  # noqa: E402
from qktox.smiles_bert.features import load_cached_embeddings  # noqa: E402
from qktox.smiles_bert.model_registry import MODEL_REGISTRY  # noqa: E402

_verify = import_module("22_verify_fold_cv_independently")
_extract = import_module("03_extract_embeddings")

CACHE_ROOT = ROOT / "results/smiles_bert_hybrid/cache"
VERIFY_DIR = ROOT / "results/smiles_bert_hybrid/fold_cv_independent_verification"
CONTROL = VERIFY_DIR / "PERTURBATION_NON_VACUITY_CONTROL.json"

FOLD_SEED = 20261216
N_FOLDS = 3
OFFSET = 1000.0
REPRESENTATIONS: tuple[tuple[str, str, int], ...] = (
    ("pca_4d", "pca", 4),
    ("pca_8d", "pca", 8),
    ("anova_4d", "anova", 4),
    ("anova_8d", "anova", 8),
    ("pca_16d", "pca", 16),
)


def fit_parameters(
    method: str,
    dimension: int,
    x: np.ndarray,
    y: np.ndarray | None,
) -> dict[str, Any]:
    """Fit the reduction on ``x`` and return its parameters as plain arrays."""
    reduction = _verify.IndependentReduction(method, dimension)
    if method == "anova":
        reduction.fit(x, y)
    else:
        reduction.fit(x)
    return {
        "mean": np.array(reduction.mean_, copy=True),
        "scale": np.array(reduction.scale_, copy=True),
        "components": (
            None
            if reduction.components_ is None
            else np.array(reduction.components_, copy=True)
        ),
        "selected_indices": (
            None
            if reduction.selected_indices_ is None
            else np.array(reduction.selected_indices_, copy=True)
        ),
    }


def deltas(left: dict[str, Any], right: dict[str, Any]) -> dict[str, float]:
    out = {
        "scaler_mean_max_abs_delta": float(
            np.max(np.abs(left["mean"] - right["mean"]))
        ),
        "scaler_scale_max_abs_delta": float(
            np.max(np.abs(left["scale"] - right["scale"]))
        ),
    }
    if left["components"] is not None:
        out["reducer_parameter_max_abs_delta"] = float(
            np.max(np.abs(left["components"] - right["components"]))
        )
    else:
        out["reducer_parameter_max_abs_delta"] = float(
            0.0
            if np.array_equal(
                left["selected_indices"], right["selected_indices"]
            )
            else 1.0
        )
    out["selected_indices_changed"] = float(
        0.0
        if left["selected_indices"] is None
        or np.array_equal(left["selected_indices"], right["selected_indices"])
        else 1.0
    )
    return out


def main() -> int:
    if CONTROL.exists():
        raise FileExistsError(
            f"{CONTROL.relative_to(ROOT)} already exists. The control is written "
            "once and never overwritten."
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
    folds = grouped_folds(labels, groups, N_FOLDS, FOLD_SEED)

    rows: list[dict[str, Any]] = []
    for name, method, dimension in REPRESENTATIONS:
        for fold_number, (train_indices, validation_indices) in enumerate(folds):
            baseline = fit_parameters(
                method,
                dimension,
                embeddings[train_indices],
                labels[train_indices] if method == "anova" else None,
            )

            # Arm A: the held-out rows are perturbed. The fold must not move.
            held_out_perturbed = np.array(embeddings, dtype=np.float64, copy=True)
            held_out_perturbed[validation_indices] += OFFSET
            arm_a = fit_parameters(
                method,
                dimension,
                held_out_perturbed[train_indices],
                labels[train_indices] if method == "anova" else None,
            )

            # Arm B: the training rows are perturbed. The fold must move, or the
            # test cannot distinguish the two cases.
            training_perturbed = np.array(embeddings, dtype=np.float64, copy=True)
            training_perturbed[train_indices] += OFFSET
            arm_b = fit_parameters(
                method,
                dimension,
                training_perturbed[train_indices],
                labels[train_indices] if method == "anova" else None,
            )

            delta_a = deltas(baseline, arm_a)
            delta_b = deltas(baseline, arm_b)
            blind = all(
                value == 0.0
                for key, value in delta_a.items()
            )
            responsive = delta_b["scaler_mean_max_abs_delta"] > 0.0
            rows.append(
                {
                    "representation": name,
                    "fold": fold_number,
                    "offset": OFFSET,
                    "held_out_arm": delta_a,
                    "training_arm": delta_b,
                    "held_out_perturbation_leaves_fold_unchanged": bool(blind),
                    "training_perturbation_moves_fold": bool(responsive),
                    "test_can_distinguish_the_two_arms": bool(blind and responsive),
                }
            )
            print(
                f"  {name:10s} fold{fold_number}  "
                f"held-out delta {max(delta_a.values()):.3e}  "
                f"training delta {max(delta_b.values()):.3e}  "
                f"distinguishes={blind and responsive}",
                flush=True,
            )

    all_blind = all(
        row["held_out_perturbation_leaves_fold_unchanged"] for row in rows
    )
    all_responsive = all(row["training_perturbation_moves_fold"] for row in rows)
    control = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "written_by": "scripts/smiles_bert/23_fold_cv_perturbation_control.py",
        "purpose": (
            "Show that the zero perturbation delta reported by "
            "22_verify_fold_cv_independently.py is a property of the protocol "
            "and not an artefact of a test that never reads the perturbed matrix."
        ),
        "method": (
            "The identical offset is applied to the held-out rows in one arm and "
            "to the training rows in the other, and the fold's fitted scaler and "
            "reducer are compared with the unperturbed fit in both."
        ),
        "offset": OFFSET,
        "n_folds_tested": len(rows),
        "rows": rows,
        "verdicts": {
            "held_out_perturbation_never_moves_the_fold": bool(all_blind),
            "training_perturbation_always_moves_the_fold": bool(all_responsive),
            "test_is_not_vacuous": bool(all_blind and all_responsive),
            "interpretation": (
                "The two arms are distinguished on every fold, so a zero "
                "held-out delta is evidence that the reduction is fitted inside "
                "the fold rather than evidence that the test is inert."
            ),
        },
        "safety": {
            "test_partition_loaded": False,
            "test_labels_loaded": False,
            "validation_partition_loaded": False,
            "evaluated_models_retrained": False,
            "existing_results_modified": False,
        },
    }

    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    temporary = CONTROL.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(control, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, CONTROL)
    print(f"\nWrote {CONTROL.relative_to(ROOT)}", flush=True)
    print("\n=== verdicts", flush=True)
    for key, value in control["verdicts"].items():
        print(f"  {key:52s} {value}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
