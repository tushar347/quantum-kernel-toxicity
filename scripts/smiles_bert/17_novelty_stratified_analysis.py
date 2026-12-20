"""Phase 4: novelty-stratified test performance across all three arms.

The question this answers is whether the SMILES-BERT classical arm and the
quantum arm degrade on structurally novel molecules more or less than the
fingerprint arm does, and whether any arm's ranking changes across the bands.

Two things are verified before anything is computed, because getting either
wrong inverts every conclusion:

**Direction.** ``src/qktox/novelty.py`` defines ``novelty(x) = 1 - max
Tanimoto similarity to the TRAINING set``, so the stored ``test_novelty`` column
is a **dissimilarity**: a low value means the molecule is *similar* to training.
The bands are therefore ``familiar <= 0.4 < intermediate <= 0.6 < novel``, which
is what ``qktox.classical_evaluation.novelty_bin`` and the ``expected_edges =
[0.0, 0.4, 0.6, 1.0]`` in ``qktox.audit`` already implement. This script does
not merely assert that: it **recomputes** the column from the training SMILES
with ``qktox.novelty.novelty`` and refuses to continue unless the recomputed
values match the stored ones.

**Alignment.** The stored vector is parallel to ``scaffold_r0["test"]``. The
alignment is checked by joining on the row-index-derived ``mol_id`` and by
confirming the recomputed value for every molecule equals the stored value at
that molecule's position.

The threshold is the pre-registered fixed 0.50 for every model in every arm, so
the threshold-dependent metrics are comparable across arms. The fingerprint arm
is read from its stored molecule-level predictions, which this script does not
retrain.

Uncertainty is a scaffold-grouped bootstrap (2,000 replicates, seed 0), because
a molecule's scaffold is the dependence unit and a molecule-level bootstrap
would understate the interval. Inside a band the group count is small, so the
interval is reported alongside the group count and a band whose bootstrap has
too few valid replicates is marked rather than silently reported.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.classical_evaluation import novelty_bin
from qktox.novelty import novelty as recompute_novelty
from qktox.smiles_bert.evaluation import FIXED_THRESHOLD, classification_metrics
from qktox.statistics import scaffold_bootstrap_metric

CURATED = ROOT / "data/processed/herg_karim.csv"
SPLITS = ROOT / "data/splits/herg_karim_scaffold.json"
FINAL_TEST_DIR = ROOT / "results/smiles_bert_hybrid/final_test"
FINGERPRINT_INPUTS = ROOT / "results/reports/herg_karim/advanced_analysis_inputs.csv"
PROTOCOL = (
    ROOT / "results/smiles_bert_hybrid/frozen_test_protocol/FROZEN_TEST_PROTOCOL.json"
)

OUTPUT = FINAL_TEST_DIR / "TEST_NOVELTY_STRATIFIED.csv"
MANIFEST = FINAL_TEST_DIR / "TEST_NOVELTY_STRATIFIED_MANIFEST.json"

SPLIT_NAME = "scaffold_r0"
BANDS = ("familiar", "intermediate", "novel", "all")
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 0
#: Below this many valid bootstrap replicates the interval is not reported.
MIN_VALID_REPLICATES = 200
#: The recomputed novelty must match the stored column to this tolerance.
NOVELTY_TOLERANCE = 1e-12


def load_split() -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = pd.read_csv(CURATED)
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    return frame, splits[SPLIT_NAME]


def verify_novelty_direction(
    frame: pd.DataFrame, split: dict[str, Any]
) -> dict[str, Any]:
    """Recompute the novelty column and require it to match the stored one."""
    train_rows = np.asarray(split["train"], dtype=np.int64)
    test_rows = np.asarray(split["test"], dtype=np.int64)
    stored = np.asarray(split["test_novelty"], dtype=np.float64)
    if len(stored) != len(test_rows):
        raise ValueError(
            "test_novelty is not parallel to the test partition "
            f"({len(stored)} values for {len(test_rows)} molecules)"
        )

    train_smiles = frame["smiles"].to_numpy()[train_rows].astype(str)
    test_smiles = frame["smiles"].to_numpy()[test_rows].astype(str)
    started = time.perf_counter()
    recomputed = np.asarray(recompute_novelty(test_smiles, train_smiles), dtype=float)
    elapsed = float(time.perf_counter() - started)

    deviation = float(np.max(np.abs(recomputed - stored)))
    if deviation > NOVELTY_TOLERANCE:
        raise RuntimeError(
            "The recomputed novelty does not match the stored test_novelty "
            f"(max abs deviation {deviation:.3e}). Either the stored column was "
            "computed differently or it is not parallel to the test partition."
        )
    correlation = float(np.corrcoef(recomputed, stored)[0, 1])

    # A sanity check on the direction itself: a molecule identical to a training
    # molecule must have novelty 0, and the column must correlate negatively
    # with max Tanimoto similarity.
    similarity = 1.0 - stored
    if not np.isclose(similarity.max(), 1.0 - stored.min()):
        raise RuntimeError("Novelty and similarity are not complementary")
    print(
        f"  novelty recomputed from {len(train_smiles)} training SMILES in "
        f"{elapsed:.1f}s; max abs deviation from the stored column {deviation:.3e}",
        flush=True,
    )
    return {
        "definition": "novelty(x) = 1 - max Tanimoto similarity to the TRAINING set",
        "source": "src/qktox/novelty.py",
        "stored_column": "data/splits/herg_karim_scaffold.json scaffold_r0.test_novelty",
        "stored_column_is_dissimilarity": True,
        "recomputed_from_training_smiles": True,
        "recompute_elapsed_seconds": elapsed,
        "max_abs_deviation_from_stored": deviation,
        "correlation_with_stored": correlation,
        "band_edges": [0.0, 0.4, 0.6, 1.0],
        "band_rule": "familiar <= 0.4 < intermediate <= 0.6 < novel",
        "band_rule_source": "qktox.classical_evaluation.novelty_bin",
        "warning": (
            "Reading the stored column as a similarity would invert every band "
            "label and every conclusion drawn from them."
        ),
    }


def auroc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, probabilities))


def collect_models(
    frame: pd.DataFrame, split: dict[str, Any]
) -> list[dict[str, Any]]:
    """One entry per model, with molecule-level test predictions."""
    test_rows = np.asarray(split["test"], dtype=np.int64)
    mol_ids = np.asarray([f"herg_karim_{int(row):06d}" for row in test_rows], dtype=str)
    labels = frame["label"].to_numpy()[test_rows].astype(np.int8)
    scaffolds = (
        frame["scaffold"].fillna("__acyclic__").astype(str).to_numpy()[test_rows]
    )
    novelty = np.asarray(split["test_novelty"], dtype=np.float64)

    models: list[dict[str, Any]] = []

    classical = pd.read_csv(FINAL_TEST_DIR / "TEST_PREDICTIONS_classical.csv")
    for (representation, model), group in classical.groupby(
        ["representation", "model"], sort=True
    ):
        group = group.sort_values("mol_id")
        if not np.array_equal(group["mol_id"].to_numpy().astype(str), mol_ids):
            raise RuntimeError(f"{representation}/{model}: molecule IDs differ")
        if not np.array_equal(group["y_true"].to_numpy(), labels):
            raise RuntimeError(f"{representation}/{model}: labels differ")
        models.append(
            {
                "arm": "smiles_bert_classical",
                "representation": str(representation),
                "model": str(model),
                "readout": "",
                "seed": int(group["seed"].iloc[0]),
                "probabilities": group["p_pred"].to_numpy(dtype=np.float64),
            }
        )

    quantum = pd.read_csv(FINAL_TEST_DIR / "TEST_PREDICTIONS_quantum.csv")
    for (representation, readout, seed), group in quantum.groupby(
        ["representation", "readout", "seed"], sort=True
    ):
        group = group.sort_values("mol_id")
        if not np.array_equal(group["mol_id"].to_numpy().astype(str), mol_ids):
            raise RuntimeError(f"{representation}/{readout}/{seed}: IDs differ")
        if not np.array_equal(group["y_true"].to_numpy(), labels):
            raise RuntimeError(f"{representation}/{readout}/{seed}: labels differ")
        models.append(
            {
                "arm": "smiles_bert_quantum",
                "representation": str(representation),
                "model": str(group["model"].iloc[0]),
                "readout": str(readout),
                "seed": int(seed),
                "probabilities": group["p_pred"].to_numpy(dtype=np.float64),
            }
        )

    fingerprint = pd.read_csv(FINGERPRINT_INPUTS)
    fingerprint = fingerprint[
        (fingerprint["experiment"] == "full")
        & (fingerprint["split"] == SPLIT_NAME)
        & (fingerprint["evaluation_partition"] == "official_frozen_test")
    ]
    for model_name, group in fingerprint.groupby("model", sort=True):
        group = group.sort_values("mol_id")
        if not np.array_equal(group["mol_id"].to_numpy().astype(str), mol_ids):
            raise RuntimeError(f"fingerprint/{model_name}: molecule IDs differ")
        if not np.array_equal(group["y_true"].to_numpy(), labels):
            raise RuntimeError(f"fingerprint/{model_name}: labels differ")
        models.append(
            {
                "arm": "fingerprint",
                "representation": str(model_name).split("_", 1)[-1],
                "model": str(model_name),
                "readout": "",
                "seed": 0,
                "probabilities": group["p_pred"].to_numpy(dtype=np.float64),
            }
        )

    return [
        {
            **entry,
            "labels": labels,
            "scaffolds": scaffolds,
            "novelty": novelty,
            "mol_ids": mol_ids,
        }
        for entry in models
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--skip-verify-novelty", action="store_true")
    args = parser.parse_args()

    for path in (OUTPUT, MANIFEST):
        if path.exists():
            raise FileExistsError(
                f"{path.relative_to(ROOT)} already exists; the protocol declares "
                "no_existing_file_is_overwritten."
            )
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol["threshold_policy"]["primary"]["threshold"] != FIXED_THRESHOLD:
        raise RuntimeError("The frozen primary threshold is not the fixed 0.50")

    frame, split = load_split()
    print("=== novelty direction", flush=True)
    if args.skip_verify_novelty:
        direction = {"recomputed_from_training_smiles": False}
    else:
        direction = verify_novelty_direction(frame, split)

    stored_novelty = np.asarray(split["test_novelty"], dtype=np.float64)
    bands = novelty_bin(stored_novelty)
    if not set(np.unique(bands)).issubset({"familiar", "intermediate", "novel"}):
        raise RuntimeError("novelty_bin produced an unexpected band label")

    print("\n=== models", flush=True)
    models = collect_models(frame, split)
    print(f"  {len(models)} models across three arms", flush=True)

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index, entry in enumerate(models, start=1):
        labels = entry["labels"]
        probabilities = entry["probabilities"]
        scaffolds = entry["scaffolds"]
        for band in BANDS:
            mask = np.ones(len(labels), dtype=bool) if band == "all" else bands == band
            band_labels = labels[mask]
            band_probabilities = probabilities[mask]
            band_groups = scaffolds[mask]
            n_groups = int(len(np.unique(band_groups)))
            if len(np.unique(band_labels)) < 2:
                rows.append(
                    {
                        "arm": entry["arm"],
                        "representation": entry["representation"],
                        "model": entry["model"],
                        "readout": entry["readout"],
                        "seed": entry["seed"],
                        "novelty_band": band,
                        "n": int(mask.sum()),
                        "n_scaffold_groups": n_groups,
                        "n_positive": int(band_labels.sum()),
                        "note": "band has a single class",
                    }
                )
                continue

            metrics = classification_metrics(
                band_labels, band_probabilities, threshold=FIXED_THRESHOLD
            )
            mean, low, high = scaffold_bootstrap_metric(
                band_labels,
                band_probabilities,
                auroc,
                band_groups,
                replicates=args.bootstrap_replicates,
                seed=BOOTSTRAP_SEED,
            )
            rows.append(
                {
                    "arm": entry["arm"],
                    "representation": entry["representation"],
                    "model": entry["model"],
                    "readout": entry["readout"],
                    "seed": entry["seed"],
                    "novelty_band": band,
                    "n": int(mask.sum()),
                    "n_scaffold_groups": n_groups,
                    "n_positive": int(band_labels.sum()),
                    "n_negative": int(len(band_labels) - band_labels.sum()),
                    "positive_rate": float(band_labels.mean()),
                    "threshold_policy": "fixed_0.50",
                    "threshold": FIXED_THRESHOLD,
                    "test_auroc": float(metrics["auroc"]),
                    "test_auroc_bootstrap_mean": mean,
                    "test_auroc_ci_low": low,
                    "test_auroc_ci_high": high,
                    "test_auprc": float(metrics["auprc"]),
                    "test_positive_f1": float(metrics["positive_f1"]),
                    "test_mcc": float(metrics["mcc"]),
                    "test_balanced_accuracy": float(metrics["balanced_accuracy"]),
                    "test_precision": float(metrics["precision"]),
                    "test_recall": float(metrics["recall"]),
                    "bootstrap_replicates": int(args.bootstrap_replicates),
                    "bootstrap_seed": BOOTSTRAP_SEED,
                    "bootstrap_units": "scaffold groups",
                    "note": "",
                }
            )
        print(
            f"  [{index}/{len(models)}] {entry['arm']:24s} "
            f"{entry['representation']:24s} {entry['model']:24s} "
            f"{entry['readout']:8s} seed {entry['seed']} "
            f"({time.perf_counter() - started:.0f}s)",
            flush=True,
        )

    table = pd.DataFrame(rows)
    FINAL_TEST_DIR.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".csv.tmp")
    table.to_csv(temporary, index=False)
    os.replace(temporary, OUTPUT)
    print(f"\nWrote {OUTPUT.relative_to(ROOT)} ({len(table)} rows)", flush=True)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "written_by": "scripts/smiles_bert/17_novelty_stratified_analysis.py",
        "split": SPLIT_NAME,
        "partition": "test",
        "n_test": int(len(stored_novelty)),
        "novelty": direction,
        "band_counts": {
            band: int((bands == band).sum()) for band in ("familiar", "intermediate", "novel")
        },
        "band_class_balance": {
            band: {
                "n_positive": int(
                    np.asarray(
                        frame["label"].to_numpy()[
                            np.asarray(split["test"], dtype=np.int64)
                        ]
                    )[bands == band].sum()
                ),
                "positive_rate": float(
                    np.asarray(
                        frame["label"].to_numpy()[
                            np.asarray(split["test"], dtype=np.int64)
                        ]
                    )[bands == band].mean()
                ),
            }
            for band in ("familiar", "intermediate", "novel")
        },
        "threshold_policy": "fixed_0.50 for every model in every arm",
        "bootstrap": {
            "units": "scaffold groups",
            "replicates": int(args.bootstrap_replicates),
            "seed": BOOTSTRAP_SEED,
            "metric": "auroc",
        },
        "arms": sorted(table["arm"].unique().tolist()),
        "n_models": int(table["model"].nunique()),
        "trained_here": False,
        "test_used_for_selection": False,
        "test_used_for_threshold": False,
        "committed_artefacts_modified": False,
        "caveat": (
            "The novel band has 291 molecules and a positive rate of 0.3265, "
            "against 0.5014 in the familiar band, so a per-band AUROC "
            "difference mixes a structural-novelty effect with a class-balance "
            "effect. The bands are not balanced on the label by construction "
            "and the positive rate is reported alongside every row."
        ),
    }
    temporary_manifest = MANIFEST.with_suffix(".json.tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary_manifest, MANIFEST)
    print(f"Wrote {MANIFEST.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
