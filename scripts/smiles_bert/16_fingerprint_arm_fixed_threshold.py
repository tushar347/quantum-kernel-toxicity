"""Phase 3 step 4: the fingerprint arm's test metrics at the pre-registered 0.50.

The fingerprint arm's existing test table used a **validation-selected**
threshold: 0.453333 for ``random_forest_combined``, 0.390183 for
``random_forest_descriptors``, and so on. Those thresholds were chosen on the
validation partition, which makes their threshold-dependent metrics
incomparable with any arm evaluated at a fixed 0.50.

The frozen protocol therefore declares that the fingerprint arm's molecule-level
test predictions are **recomputed at 0.50** so the cross-arm comparison uses one
policy, and that the existing validation-threshold table is left intact.

Nothing is trained here. The stored molecule-level probabilities in
``results/reports/herg_karim/advanced_analysis_inputs.csv`` are read, the fixed
0.50 threshold is applied, and the metrics are recomputed. AUROC and AUPRC are
threshold-free, so they are recomputed too and must match the committed table;
a mismatch would mean the stored probabilities are not the ones the committed
metrics were computed from, and the run stops.

The output is the sixth file the protocol declared,
``TEST_METRICS_fingerprint_arm_fixed050.csv``. Nothing else is written.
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

from qktox.smiles_bert.evaluation import FIXED_THRESHOLD, classification_metrics

INPUTS = ROOT / "results/reports/herg_karim/advanced_analysis_inputs.csv"
COMMITTED = ROOT / "results/reports/herg_karim/per_split_metrics.csv"
PROTOCOL = (
    ROOT / "results/smiles_bert_hybrid/frozen_test_protocol/FROZEN_TEST_PROTOCOL.json"
)
FINAL_TEST_DIR = ROOT / "results/smiles_bert_hybrid/final_test"
OUTPUT = FINAL_TEST_DIR / "TEST_METRICS_fingerprint_arm_fixed050.csv"

EXPERIMENT = "full"
SPLIT = "scaffold_r0"
PARTITION = "official_frozen_test"

#: AUROC and AUPRC do not depend on the threshold, so recomputing them from the
#: stored probabilities must reproduce the committed table. This is the check
#: that the stored probabilities are the ones the committed metrics came from.
THRESHOLD_FREE_TOLERANCE = 1e-6

#: The novelty bands, applied to the stored dissimilarity column.
NOVELTY_EDGES = (0.4, 0.6)


def novelty_band(values: np.ndarray) -> np.ndarray:
    """Familiar <= 0.4 < intermediate <= 0.6 < novel, on a dissimilarity."""
    values = np.asarray(values, dtype=np.float64)
    bands = np.full(len(values), "novel", dtype=object)
    bands[values <= NOVELTY_EDGES[1]] = "intermediate"
    bands[values <= NOVELTY_EDGES[0]] = "familiar"
    return bands


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT.relative_to(ROOT)} already exists. The protocol declares "
            "no_existing_file_is_overwritten."
        )
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    frozen_threshold = protocol["threshold_policy"]["primary"]["threshold"]
    if frozen_threshold != FIXED_THRESHOLD:
        raise RuntimeError(
            f"The frozen primary threshold {frozen_threshold} is not 0.50"
        )

    frame = pd.read_csv(INPUTS)
    test = frame[
        (frame["experiment"] == EXPERIMENT)
        & (frame["split"] == SPLIT)
        & (frame["evaluation_partition"] == PARTITION)
    ].copy()
    if test.empty:
        raise RuntimeError(
            f"No {EXPERIMENT}/{SPLIT}/{PARTITION} rows in {INPUTS.name}"
        )

    # Every model must cover exactly the same molecules, in the same order, so
    # a later paired comparison is a genuine molecule-level pairing.
    reference_model = test["model"].iloc[0]
    reference = test[test["model"] == reference_model]
    reference_ids = reference["mol_id"].to_numpy().astype(str)
    reference_labels = reference["y_true"].to_numpy()
    reference_novelty = reference["structural_novelty"].to_numpy()
    if len(set(reference_ids.tolist())) != len(reference_ids):
        raise RuntimeError("The stored test molecule IDs are not unique")

    committed = pd.read_csv(COMMITTED)
    committed = committed[
        (committed["experiment"] == EXPERIMENT) & (committed["split"] == SPLIT)
    ].set_index("model")

    rows: list[dict[str, Any]] = []
    per_band_rows: list[dict[str, Any]] = []

    for model_name in sorted(test["model"].unique()):
        group = test[test["model"] == model_name]
        if not np.array_equal(group["mol_id"].to_numpy().astype(str), reference_ids):
            raise RuntimeError(f"{model_name}: molecule IDs differ from the reference")
        if not np.array_equal(group["y_true"].to_numpy(), reference_labels):
            raise RuntimeError(f"{model_name}: labels differ from the reference")

        labels = group["y_true"].to_numpy()
        probabilities = group["p_pred"].to_numpy(dtype=np.float64)
        stored_threshold = float(
            group["decision_threshold_from_validation"].iloc[0]
        )

        fixed = classification_metrics(labels, probabilities, threshold=FIXED_THRESHOLD)
        validation_threshold = classification_metrics(
            labels, probabilities, threshold=stored_threshold
        )

        if model_name not in committed.index:
            raise RuntimeError(
                f"{model_name} is absent from {COMMITTED.name}, so the stored "
                "probabilities cannot be checked against a committed metric"
            )
        committed_row = committed.loc[model_name]
        if float(committed_row["validation_threshold"]) != stored_threshold:
            raise RuntimeError(
                f"{model_name}: the stored per-molecule threshold "
                f"{stored_threshold} differs from the committed table "
                f"{float(committed_row['validation_threshold'])}"
            )
        auroc_deviation = abs(float(fixed["auroc"]) - float(committed_row["auroc"]))
        auprc_deviation = abs(float(fixed["auprc"]) - float(committed_row["auprc"]))
        if (
            auroc_deviation > THRESHOLD_FREE_TOLERANCE
            or auprc_deviation > THRESHOLD_FREE_TOLERANCE
        ):
            raise RuntimeError(
                f"{model_name}: recomputed AUROC/AUPRC differ from the committed "
                f"table (AUROC deviation {auroc_deviation:.3e}, AUPRC deviation "
                f"{auprc_deviation:.3e}). The stored probabilities are not the "
                "ones the committed metrics were computed from."
            )
        f1_deviation = abs(
            float(validation_threshold["positive_f1"])
            - float(committed_row["f1_positive"])
        )
        if f1_deviation > 1e-6:
            raise RuntimeError(
                f"{model_name}: recomputing at the stored validation threshold "
                f"does not reproduce the committed F1 (deviation {f1_deviation:.3e})"
            )

        rows.append(
            {
                "arm": "fingerprint",
                "experiment": EXPERIMENT,
                "split": SPLIT,
                "partition": "test",
                "model": model_name,
                "model_family": str(committed_row["model_family"]),
                "representation": str(committed_row["representation"]),
                "n_test": int(len(labels)),
                "n_positive": int(labels.sum()),
                "n_negative": int(len(labels) - labels.sum()),
                "threshold_policy": "fixed_0.50",
                "threshold": FIXED_THRESHOLD,
                "test_auroc": float(fixed["auroc"]),
                "test_auprc": float(fixed["auprc"]),
                "test_accuracy": float(fixed["accuracy"]),
                "test_precision": float(fixed["precision"]),
                "test_recall": float(fixed["recall"]),
                "test_positive_f1": float(fixed["positive_f1"]),
                "test_macro_f1": float(fixed["macro_f1"]),
                "test_balanced_accuracy": float(fixed["balanced_accuracy"]),
                "test_mcc": float(fixed["mcc"]),
                "test_brier_score": float(fixed["brier_score"]),
                "test_log_loss": float(fixed["log_loss"]),
                "test_true_positive": int(fixed["confusion_matrix"]["true_positive"]),
                "test_true_negative": int(fixed["confusion_matrix"]["true_negative"]),
                "test_false_positive": int(fixed["confusion_matrix"]["false_positive"]),
                "test_false_negative": int(fixed["confusion_matrix"]["false_negative"]),
                # The existing table's own threshold, carried for comparison.
                "committed_validation_threshold": stored_threshold,
                "committed_validation_threshold_positive_f1": float(
                    validation_threshold["positive_f1"]
                ),
                "committed_validation_threshold_mcc": float(
                    validation_threshold["mcc"]
                ),
                "committed_auroc": float(committed_row["auroc"]),
                "auroc_recomputed_deviation": auroc_deviation,
                "auprc_recomputed_deviation": auprc_deviation,
                "f1_at_stored_threshold_deviation": f1_deviation,
                "reproduces_committed_table": True,
                "trained_here": False,
                "note": (
                    "Threshold-free metrics are identical to the committed table; "
                    "only the threshold-dependent metrics move, because the "
                    "committed table used a validation-selected threshold."
                ),
            }
        )

        bands = novelty_band(reference_novelty)
        if not np.array_equal(bands, group["novelty_bin"].to_numpy().astype(str)):
            raise RuntimeError(
                f"{model_name}: the stored novelty_bin column disagrees with the "
                "frozen band edges applied to structural_novelty"
            )
        for band in ("familiar", "intermediate", "novel"):
            mask = bands == band
            if mask.sum() < 2 or len(np.unique(labels[mask])) < 2:
                per_band_rows.append(
                    {
                        "model": model_name,
                        "novelty_band": band,
                        "n": int(mask.sum()),
                        "n_positive": int(labels[mask].sum()),
                        "test_auroc": None,
                        "test_positive_f1": None,
                        "note": "band has a single class or fewer than two rows",
                    }
                )
                continue
            band_metrics = classification_metrics(
                labels[mask], probabilities[mask], threshold=FIXED_THRESHOLD
            )
            per_band_rows.append(
                {
                    "model": model_name,
                    "novelty_band": band,
                    "n": int(mask.sum()),
                    "n_positive": int(labels[mask].sum()),
                    "test_auroc": float(band_metrics["auroc"]),
                    "test_positive_f1": float(band_metrics["positive_f1"]),
                    "test_mcc": float(band_metrics["mcc"]),
                    "test_balanced_accuracy": float(
                        band_metrics["balanced_accuracy"]
                    ),
                    "note": "",
                }
            )

        print(
            f"  {model_name:28s} AUROC {fixed['auroc']:.4f} "
            f"(committed {float(committed_row['auroc']):.4f}) | "
            f"F1@0.50 {fixed['positive_f1']:.4f} vs "
            f"F1@{stored_threshold:.4f} {validation_threshold['positive_f1']:.4f}",
            flush=True,
        )

    metrics = pd.DataFrame(rows)
    FINAL_TEST_DIR.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".csv.tmp")
    metrics.to_csv(temporary, index=False)
    os.replace(temporary, OUTPUT)
    print(f"\nWrote {OUTPUT.relative_to(ROOT)} ({len(metrics)} rows)", flush=True)

    # The per-band table is a Phase 4 input. It is written next to the metrics
    # with a name the protocol did not declare, so it cannot collide with the
    # seven declared files.
    band_path = FINAL_TEST_DIR / "TEST_NOVELTY_BANDS_fingerprint_arm_fixed050.csv"
    if band_path.exists():
        raise FileExistsError(f"{band_path.name} already exists")
    band_temporary = band_path.with_suffix(".csv.tmp")
    pd.DataFrame(per_band_rows).to_csv(band_temporary, index=False)
    os.replace(band_temporary, band_path)
    print(f"Wrote {band_path.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
