"""Task 3: independent verification of the frozen test results.

This script is deliberately *not* the script that produced the results. It
re-derives everything it can from the saved molecule-level prediction files and
the frozen inputs, and refuses to continue if any of it disagrees with the
committed ``TEST_METRICS.csv``.

What it proves, in the order the failures would matter most:

1. **The inputs have not moved.** Every checksum the frozen protocol recorded is
   recomputed and compared. A changed input would mean the test table no longer
   describes the frozen experiment.

2. **The test partition is the frozen one, and it is 2,165 molecules.** The
   molecule IDs in the prediction files are rebuilt from the split's ``test``
   row indices, not trusted as stored. The count, the IDs, the labels and the
   scaffolds must all match the curated table at those rows.

3. **No train or validation molecule reached the test set.** The ID sets must be
   disjoint and must union to the full curated cohort.

4. **Every model's reported metric is reproducible from its saved predictions.**
   ``classification_metrics`` is re-run at the fixed 0.50 from ``p_pred`` alone
   and compared with ``TEST_METRICS.csv`` column by column. The stored
   ``predicted_label_fixed050`` column is checked against ``p_pred >= 0.50``
   rather than trusted.

5. **Every model covers the same molecules in the same order**, so a later
   paired comparison is a genuine molecule-level pairing.

6. **The threshold was the fixed 0.50** for every model in both arms, and the
   secondary training-side OOF threshold is recorded but never substituted for
   the primary.

7. **The projections were applied, never refitted.** The committed projection
   JSONs must still carry ``training_fold == "full_train"`` and
   ``n_train == 7790``, and their checksums must still match the protocol.

Nothing is retrained, nothing is refitted, and no file is written except this
script's own report. The test set is locked: this script reads test labels only
to *score predictions that already exist*, and uses them for no decision.
"""

from __future__ import annotations

import hashlib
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

CURATED = ROOT / "data/processed/herg_karim.csv"
SPLITS = ROOT / "data/splits/herg_karim_scaffold.json"
PROTOCOL = (
    ROOT / "results/smiles_bert_hybrid/frozen_test_protocol/FROZEN_TEST_PROTOCOL.json"
)
FINAL_TEST = ROOT / "results/smiles_bert_hybrid/final_test"
METRICS = FINAL_TEST / "TEST_METRICS.csv"
CLASSICAL_PREDICTIONS = FINAL_TEST / "TEST_PREDICTIONS_classical.csv"
QUANTUM_PREDICTIONS = FINAL_TEST / "TEST_PREDICTIONS_quantum.csv"
CONFUSION = FINAL_TEST / "TEST_CONFUSION_MATRICES.csv"
FINGERPRINT_METRICS = FINAL_TEST / "TEST_METRICS_fingerprint_arm_fixed050.csv"
FINGERPRINT_INPUTS = ROOT / "results/reports/herg_karim/advanced_analysis_inputs.csv"
FINGERPRINT_COMMITTED = ROOT / "results/reports/herg_karim/per_split_metrics.csv"

REPORT = ROOT / "results/smiles_bert_hybrid/methodology_audit/TEST_RESULTS_VERIFICATION.json"

SPLIT_NAME = "scaffold_r0"
#: Metrics recomputed from the saved probabilities and compared to the table.
RECOMPUTED_METRICS = (
    "test_auroc",
    "test_auprc",
    "test_accuracy",
    "test_precision",
    "test_recall",
    "test_positive_f1",
    "test_macro_f1",
    "test_balanced_accuracy",
    "test_mcc",
    "test_brier_score",
    "test_log_loss",
)
#: The table stores probabilities at full float64 precision in the CSV, so the
#: recomputation is exact to rounding rather than merely close.
TOLERANCE = 1e-9
#: The fingerprint arm is read from a CSV written by a different pipeline, whose
#: probabilities carry fewer digits.
FINGERPRINT_TOLERANCE = 1e-6


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_inputs(protocol: dict[str, Any]) -> dict[str, Any]:
    """Recompute every protocol checksum and report any drift."""
    checked: list[dict[str, Any]] = []
    mismatched: list[str] = []
    for relative, expected in sorted(protocol["input_checksums"].items()):
        path = ROOT / relative
        if not path.exists():
            mismatched.append(f"{relative}: missing")
            checked.append({"path": relative, "expected": expected, "actual": None})
            continue
        actual = sha256(path)
        checked.append({"path": relative, "expected": expected, "actual": actual})
        if actual != expected:
            mismatched.append(f"{relative}: {actual} != {expected}")
    if mismatched:
        raise RuntimeError(
            "Frozen protocol inputs have changed since the freeze:\n  "
            + "\n  ".join(mismatched)
        )
    return {"n_checked": len(checked), "n_mismatched": 0, "inputs": checked}


def verify_partition(
    frame: pd.DataFrame, split: dict[str, Any]
) -> dict[str, Any]:
    """Rebuild the test molecule IDs from the split and check the cohort."""
    train_rows = np.asarray(split["train"], dtype=np.int64)
    val_rows = np.asarray(split["val"], dtype=np.int64)
    test_rows = np.asarray(split["test"], dtype=np.int64)

    if len(test_rows) != 2165:
        raise RuntimeError(f"The test partition has {len(test_rows)} molecules, not 2165")
    if len(set(test_rows.tolist())) != len(test_rows):
        raise RuntimeError("The test row indices are not unique")
    for name, rows in (("train", train_rows), ("val", val_rows)):
        overlap = np.intersect1d(rows, test_rows)
        if overlap.size:
            raise RuntimeError(f"{len(overlap)} {name} molecules appear in the test set")

    union = np.concatenate([train_rows, val_rows, test_rows])
    if len(np.unique(union)) != len(union):
        raise RuntimeError("The three partitions overlap somewhere")
    if len(union) != len(frame):
        raise RuntimeError(
            f"The partitions cover {len(union)} molecules but the curated table "
            f"has {len(frame)}"
        )

    mol_ids = np.asarray([f"herg_karim_{int(row):06d}" for row in test_rows])
    labels = frame["label"].to_numpy()[test_rows].astype(np.int8)
    scaffolds = frame["scaffold"].fillna("__acyclic__").astype(str).to_numpy()[test_rows]
    smiles = frame["smiles"].to_numpy()[test_rows].astype(str)

    return {
        "n_test": int(len(test_rows)),
        "n_train": int(len(train_rows)),
        "n_val": int(len(val_rows)),
        "partitions_disjoint": True,
        "partitions_cover_cohort": True,
        "n_test_positive": int(labels.sum()),
        "n_test_negative": int(len(labels) - labels.sum()),
        "n_test_scaffold_groups": int(len(np.unique(scaffolds))),
        "_mol_ids": mol_ids,
        "_labels": labels,
        "_scaffolds": scaffolds,
        "_smiles": smiles,
    }


def verify_prediction_file(
    path: Path, partition: dict[str, Any], key_columns: list[str]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Check alignment, coverage and the stored decision column for every model."""
    frame = pd.read_csv(path)
    mol_ids = partition["_mol_ids"]
    labels = partition["_labels"]
    scaffolds = partition["_scaffolds"]
    smiles = partition["_smiles"]

    if frame["partition"].nunique() != 1 or frame["partition"].iloc[0] != "test":
        raise RuntimeError(f"{path.name}: a row is not from the test partition")
    if frame["arm"].nunique() != 1:
        raise RuntimeError(f"{path.name}: more than one arm is present")

    problems: list[dict[str, Any]] = []
    for key, group in frame.groupby(key_columns, sort=True):
        group = group.sort_values("mol_id")
        name = "|".join(str(value) for value in key)
        if len(group) != len(mol_ids):
            problems.append({"model": name, "problem": f"{len(group)} rows"})
            continue
        if not np.array_equal(group["mol_id"].to_numpy().astype(str), mol_ids):
            problems.append({"model": name, "problem": "molecule IDs differ"})
            continue
        if not np.array_equal(group["y_true"].to_numpy().astype(np.int8), labels):
            problems.append({"model": name, "problem": "labels differ"})
            continue
        if not np.array_equal(
            group["scaffold"].fillna("__acyclic__").astype(str).to_numpy(), scaffolds
        ):
            problems.append({"model": name, "problem": "scaffolds differ"})
            continue
        if not np.array_equal(group["smiles"].to_numpy().astype(str), smiles):
            problems.append({"model": name, "problem": "SMILES differ"})
            continue
        probabilities = group["p_pred"].to_numpy(dtype=np.float64)
        if not np.isfinite(probabilities).all():
            problems.append({"model": name, "problem": "non-finite probability"})
            continue
        if ((probabilities < 0) | (probabilities > 1)).any():
            problems.append({"model": name, "problem": "probability outside [0,1]"})
            continue
        expected_decision = (probabilities >= FIXED_THRESHOLD).astype(np.int8)
        if not np.array_equal(
            group["predicted_label_fixed050"].to_numpy().astype(np.int8),
            expected_decision,
        ):
            problems.append(
                {"model": name, "problem": "stored decision is not p >= 0.50"}
            )
    if problems:
        raise RuntimeError(f"{path.name}: {len(problems)} alignment problem(s): {problems[:5]}")
    return frame, problems


def verify_metrics(
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    key_columns: list[str],
) -> dict[str, Any]:
    """Recompute every metric from the saved probabilities and compare."""
    rows: list[dict[str, Any]] = []
    worst = 0.0
    for key, group in predictions.groupby(key_columns, sort=True):
        group = group.sort_values("mol_id")
        labels = group["y_true"].to_numpy().astype(np.int8)
        probabilities = group["p_pred"].to_numpy(dtype=np.float64)
        recomputed = classification_metrics(
            labels, probabilities, threshold=FIXED_THRESHOLD
        )

        selector = np.ones(len(metrics), dtype=bool)
        for column, value in zip(key_columns, key):
            if isinstance(value, float) and np.isnan(value):
                selector &= metrics[column].isna()
            else:
                selector &= metrics[column].astype(str) == str(value)
        matched = metrics[selector]
        if len(matched) != 1:
            raise RuntimeError(
                f"{key}: expected exactly one row in TEST_METRICS.csv, found {len(matched)}"
            )
        recorded = matched.iloc[0]

        deviations: dict[str, float] = {}
        for metric in RECOMPUTED_METRICS:
            column = metric.replace("test_", "")
            deviation = abs(float(recorded[metric]) - float(recomputed[column]))
            deviations[metric] = deviation
            worst = max(worst, deviation)
        rows.append(
            {
                "key": "|".join(str(value) for value in key),
                "n": int(recomputed["n"]),
                "max_abs_deviation": max(deviations.values()),
                "deviations": deviations,
                "threshold_recorded": float(recorded["test_threshold"]),
                "threshold_policy": str(recorded["threshold_policy"]),
                "reproduces": bool(max(deviations.values()) <= TOLERANCE),
            }
        )

    failures = [row for row in rows if not row["reproduces"]]
    if failures:
        raise RuntimeError(
            f"{len(failures)} model(s) do not reproduce from their saved "
            f"predictions: {[row['key'] for row in failures[:5]]}"
        )
    return {"n_models": len(rows), "max_abs_deviation": worst, "rows": rows}


def verify_confusion(confusion: pd.DataFrame, metrics: pd.DataFrame) -> dict[str, Any]:
    """The confusion counts must be integers that sum to the test size."""
    if len(confusion) != len(metrics):
        raise RuntimeError(
            f"{CONFUSION.name} has {len(confusion)} rows but the metrics table has "
            f"{len(metrics)}"
        )
    columns = [
        column
        for column in confusion.columns
        if column.startswith("test_fixed050_true") or column.startswith("test_fixed050_false")
    ]
    if len(columns) != 4:
        raise RuntimeError(
            f"{CONFUSION.name}: expected 4 fixed-0.50 confusion columns, found {columns}"
        )
    totals = confusion[columns].to_numpy().sum(axis=1)
    if not (totals == 2165).all():
        raise RuntimeError(
            f"A confusion matrix does not sum to 2,165: {sorted(set(totals.tolist()))}"
        )
    secondary = [
        column
        for column in confusion.columns
        if column.startswith("test_oof_threshold_")
    ]
    return {
        "n_rows": int(len(confusion)),
        "fixed050_columns": columns,
        "all_sum_to_2165": True,
        "secondary_oof_columns": secondary,
    }


def verify_threshold_policy(metrics: pd.DataFrame) -> dict[str, Any]:
    """Every model must carry the fixed 0.50, and never a validation choice."""
    thresholds = sorted(metrics["test_threshold"].unique().tolist())
    if thresholds != [FIXED_THRESHOLD]:
        raise RuntimeError(f"Test thresholds are {thresholds}, not the fixed 0.50")
    policies = sorted(metrics["threshold_policy"].unique().tolist())
    if policies != ["fixed_0.50"]:
        raise RuntimeError(f"Threshold policies are {policies}, not fixed_0.50")
    if "validation_selected_threshold_used" in metrics.columns:
        if metrics["validation_selected_threshold_used"].any():
            raise RuntimeError("A validation-selected threshold was used on test")
    return {
        "thresholds": thresholds,
        "policies": policies,
        "all_fixed_0.50": True,
        "secondary_threshold_column_present": "oof_threshold" in metrics.columns,
    }


def verify_projections(protocol: dict[str, Any]) -> dict[str, Any]:
    """The committed projections must still be train-only, never refitted."""
    checked: list[dict[str, Any]] = []
    for name in protocol["representations"]["names"]:
        path = ROOT / f"results/smiles_bert_hybrid/features/full_{name}_projection.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["training_fold"] != "full_train":
            raise RuntimeError(f"{name}: training_fold is {payload['training_fold']}")
        if int(payload["n_train"]) != 7790:
            raise RuntimeError(f"{name}: n_train is {payload['n_train']}, not 7790")
        checked.append(
            {
                "name": name,
                "training_fold": payload["training_fold"],
                "n_train": int(payload["n_train"]),
                "input_dim": int(payload["input_dim"]),
                "reduced_dim": int(payload["reduced_dim"]),
            }
        )
    return {"n_projections": len(checked), "projections": checked}


def verify_fingerprint_arm(partition: dict[str, Any]) -> dict[str, Any]:
    """The fingerprint arm at 0.50, reproduced from its stored probabilities."""
    inputs = pd.read_csv(FINGERPRINT_INPUTS)
    inputs = inputs[
        (inputs["experiment"] == "full")
        & (inputs["split"] == SPLIT_NAME)
        & (inputs["evaluation_partition"] == "official_frozen_test")
    ]
    fixed = pd.read_csv(FINGERPRINT_METRICS)
    committed = pd.read_csv(FINGERPRINT_COMMITTED)
    committed = committed[
        (committed["experiment"] == "full") & (committed["split"] == SPLIT_NAME)
    ].set_index("model")

    if len(fixed) != 7:
        raise RuntimeError(f"Expected 7 fingerprint models, found {len(fixed)}")
    rows: list[dict[str, Any]] = []
    for model_name, group in inputs.groupby("model", sort=True):
        group = group.sort_values("mol_id")
        if len(group) != len(partition["_mol_ids"]):
            raise RuntimeError(f"fingerprint/{model_name}: {len(group)} rows")
        if not np.array_equal(
            group["mol_id"].to_numpy().astype(str), partition["_mol_ids"]
        ):
            raise RuntimeError(f"fingerprint/{model_name}: molecule IDs differ")
        if not np.array_equal(
            group["y_true"].to_numpy().astype(np.int8), partition["_labels"]
        ):
            raise RuntimeError(f"fingerprint/{model_name}: labels differ")

        recomputed = classification_metrics(
            group["y_true"].to_numpy().astype(np.int8),
            group["p_pred"].to_numpy(dtype=np.float64),
            threshold=FIXED_THRESHOLD,
        )
        recorded = fixed[fixed["model"] == model_name]
        if len(recorded) != 1:
            raise RuntimeError(f"fingerprint/{model_name}: not in the fixed-0.50 table")
        recorded = recorded.iloc[0]
        deviation = abs(float(recorded["test_auroc"]) - float(recomputed["auroc"]))
        auprc_deviation = abs(
            float(recorded["test_auprc"]) - float(recomputed["auprc"])
        )
        if deviation > FINGERPRINT_TOLERANCE or auprc_deviation > FINGERPRINT_TOLERANCE:
            raise RuntimeError(
                f"fingerprint/{model_name}: AUROC/AUPRC do not reproduce "
                f"({deviation:.3e}, {auprc_deviation:.3e})"
            )
        committed_auroc = float(committed.loc[model_name, "auroc"])
        rows.append(
            {
                "model": str(model_name),
                "test_auroc_at_050": float(recomputed["auroc"]),
                "test_auprc_at_050": float(recomputed["auprc"]),
                "test_positive_f1_at_050": float(recomputed["positive_f1"]),
                "test_mcc_at_050": float(recomputed["mcc"]),
                "committed_auroc": committed_auroc,
                "auroc_unchanged_by_threshold": bool(
                    abs(committed_auroc - float(recomputed["auroc"]))
                    <= FINGERPRINT_TOLERANCE
                ),
                "committed_validation_threshold": float(
                    recorded["committed_validation_threshold"]
                ),
            }
        )
    return {"n_models": len(rows), "rows": rows}


def main() -> int:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    print("=== 1. frozen inputs", flush=True)
    inputs = verify_inputs(protocol)
    print(f"  {inputs['n_checked']} checksums recomputed, all match", flush=True)

    frame = pd.read_csv(CURATED)
    split = json.loads(SPLITS.read_text(encoding="utf-8"))[SPLIT_NAME]

    print("=== 2. test partition", flush=True)
    partition = verify_partition(frame, split)
    print(
        f"  {partition['n_test']} test molecules "
        f"({partition['n_test_positive']} positive / "
        f"{partition['n_test_negative']} negative), "
        f"{partition['n_test_scaffold_groups']} scaffold groups",
        flush=True,
    )

    print("=== 3. projections applied, never refitted", flush=True)
    projections = verify_projections(protocol)
    print(f"  {projections['n_projections']} projections still train-only", flush=True)

    print("=== 4. prediction files", flush=True)
    classical, _ = verify_prediction_file(
        CLASSICAL_PREDICTIONS, partition, ["representation", "model"]
    )
    quantum, _ = verify_prediction_file(
        QUANTUM_PREDICTIONS, partition, ["representation", "readout", "seed"]
    )
    n_classical = classical.groupby(["representation", "model"]).ngroups
    n_quantum = quantum.groupby(["representation", "readout", "seed"]).ngroups
    print(
        f"  {n_classical} classical and {n_quantum} quantum configurations, "
        "all aligned to the frozen 2,165 molecules",
        flush=True,
    )
    if n_classical != 24 or n_quantum != 12:
        raise RuntimeError(
            f"Expected 24 classical and 12 quantum configurations, found "
            f"{n_classical} and {n_quantum}"
        )

    print("=== 5. metrics reproducible from saved predictions", flush=True)
    metrics = pd.read_csv(METRICS)
    classical_check = verify_metrics(
        classical, metrics[metrics["arm"] == "classical"], ["representation", "model"]
    )
    quantum_check = verify_metrics(
        quantum,
        metrics[metrics["arm"] == "quantum"],
        ["representation", "readout", "seed"],
    )
    worst = max(
        classical_check["max_abs_deviation"], quantum_check["max_abs_deviation"]
    )
    print(
        f"  {classical_check['n_models']} + {quantum_check['n_models']} models "
        f"reproduce, max abs deviation {worst:.3e}",
        flush=True,
    )

    print("=== 6. confusion matrices", flush=True)
    confusion = verify_confusion(pd.read_csv(CONFUSION), metrics)
    print(f"  {confusion['n_rows']} rows, every row sums to 2,165", flush=True)

    print("=== 7. threshold policy", flush=True)
    threshold = verify_threshold_policy(metrics)
    print(f"  every model at {threshold['thresholds']}", flush=True)

    print("=== 8. fingerprint arm at 0.50", flush=True)
    fingerprint = verify_fingerprint_arm(partition)
    print(f"  {fingerprint['n_models']} models reproduce at the fixed 0.50", flush=True)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "written_by": "scripts/smiles_bert/18_verify_test_results.py",
        "purpose": (
            "Independent verification of the frozen test evaluation. Nothing is "
            "retrained or refitted; every metric is re-derived from the saved "
            "molecule-level prediction files and compared with the committed table."
        ),
        "split": SPLIT_NAME,
        "frozen_inputs": {
            "n_checked": inputs["n_checked"],
            "n_mismatched": 0,
            "all_match": True,
        },
        "partition": {
            key: value for key, value in partition.items() if not key.startswith("_")
        },
        "projections": projections,
        "prediction_alignment": {
            "n_classical_configurations": int(n_classical),
            "n_quantum_configurations": int(n_quantum),
            "every_model_covers_the_same_2165_molecules": True,
            "ids_labels_scaffolds_smiles_rebuilt_from_split": True,
            "stored_decision_column_is_p_ge_050": True,
        },
        "metric_reproduction": {
            "tolerance": TOLERANCE,
            "classical_max_abs_deviation": classical_check["max_abs_deviation"],
            "quantum_max_abs_deviation": quantum_check["max_abs_deviation"],
            "all_models_reproduce": True,
            "classical": classical_check["rows"],
            "quantum": quantum_check["rows"],
        },
        "confusion_matrices": confusion,
        "threshold_policy": threshold,
        "fingerprint_arm": fingerprint,
        "test_used_for_selection": False,
        "test_used_for_tuning": False,
        "test_used_for_threshold": False,
        "preprocessing_refitted_on_test": False,
        "committed_artefacts_modified": False,
        "files_written": [str(REPORT.relative_to(ROOT))],
        "note": (
            "This script reads test labels only to score predictions that already "
            "exist. It uses them for no selection, tuning or threshold decision."
        ),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    if REPORT.exists():
        raise FileExistsError(f"{REPORT.relative_to(ROOT)} already exists")
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, REPORT)
    print(f"\nWrote {REPORT.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
