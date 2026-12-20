"""Phase 3 step 3: evaluate the frozen configurations on the frozen test partition.

Everything this script does was decided in ``FROZEN_TEST_PROTOCOL.json`` before
the test partition was opened. Nothing here chooses anything.

The order matters and is enforced:

1. the frozen protocol is read and its input checksums are re-verified, so a
   projection or a results table that moved after the freeze stops the run;
2. the committed full-training projections are **loaded**, never refitted, and
   applied to the training, validation and test embeddings;
3. the loaded projection is checked to reproduce the committed reduced
   matrices bit-for-bit, so the test matrix is known to come from the same
   projection the validation experiment used;
4. every model is refitted on **training rows only**, with the recorded
   hyperparameters and seed, and its validation predictions are compared with
   the committed ones. A model that cannot reproduce its own recorded
   validation prediction is refused, not scored;
5. only then is the test partition scored, at the pre-registered fixed 0.50
   threshold, with the training-side OOF-selected threshold carried alongside
   as a secondary column.

What is *not* done
------------------
No preprocessing is refitted on test. No model is tuned. No run is dropped.
No validation number is written into a test column. No committed artefact is
read for anything but comparison, and nothing outside
``results/smiles_bert_hybrid/final_test/`` is written.
"""

from __future__ import annotations

import argparse
import hashlib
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
sys.path.insert(0, str(ROOT / "scripts/smiles_bert"))

from importlib import import_module

from qktox.smiles_bert.classical import CLASSICAL_MODELS, fit_classical
from qktox.smiles_bert.embedding_cache import array_checksum
from qktox.smiles_bert.evaluation import (
    FIXED_THRESHOLD,
    classification_metrics,
    scaffold_group_ids,
    select_oof_threshold,
)
from qktox.smiles_bert.features import load_cached_embeddings
from qktox.smiles_bert.model_registry import MODEL_REGISTRY
from qktox.smiles_bert.projection import TrainOnlyProjection
from qktox.smiles_bert.quantum import QuantumConfig, predict_quantum, train_quantum

_extract = import_module("03_extract_embeddings")

CACHE_ROOT = ROOT / "results/smiles_bert_hybrid/cache"
OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"
FEATURE_DIR = OUTPUT_DIR / "features"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
PROTOCOL = OUTPUT_DIR / "frozen_test_protocol/FROZEN_TEST_PROTOCOL.json"
FINAL_TEST_DIR = OUTPUT_DIR / "final_test"

SPLIT_NAME = "scaffold_r0"
CLASSICAL_SEED = 20261216
QUANTUM_SEEDS = (20261201, 20261202, 20261203)
REPRESENTATIONS = ("pca_4d", "pca_8d", "anova_4d", "anova_8d", "pca_16d")
QUANTUM_REPRESENTATIONS = ("anova_4d", "anova_8d")
READOUTS = ("overlap", "sigmoid")

#: A refit must reproduce its own recorded validation prediction to this
#: tolerance before the model is allowed to score the test partition.
REPRODUCTION_TOLERANCE = 1e-9

DECLARED_OUTPUTS = (
    "TEST_PREDICTIONS_classical.csv",
    "TEST_PREDICTIONS_quantum.csv",
    "TEST_METRICS.csv",
    "TEST_CONFUSION_MATRICES.csv",
    "TEST_MANIFEST.json",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_protocol_inputs(protocol: dict[str, Any]) -> dict[str, str]:
    """Refuse to score if an input moved after the protocol was frozen."""
    recorded = protocol["input_checksums"]
    verified: dict[str, str] = {}
    for relative, expected in recorded.items():
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"Frozen input is missing: {relative}")
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(
                f"{relative} changed after the protocol was frozen "
                f"(expected {expected}, found {actual})"
            )
        verified[relative] = actual
    return verified


def load_partition_embeddings(
    candidate: Any,
    pooling: str,
    max_length: int,
    cohort: dict[str, Any],
    batch_size: int,
) -> dict[str, Any]:
    """Training and validation embeddings, from the verified cache."""
    out: dict[str, Any] = {}
    for partition in ("train", "validation"):
        values, manifest = load_cached_embeddings(
            CACHE_ROOT,
            candidate,
            pooling,
            max_length,
            cohort[partition]["mol_ids"],
            cohort[partition]["row_indices"],
            cohort[partition]["smiles"],
            batch_size=batch_size,
        )
        out[partition] = values
        out[f"{partition}_manifest"] = manifest
    return out


def load_test_partition() -> dict[str, Any]:
    """The frozen test rows, now including labels.

    The labels are opened here and nowhere else, and only to score predictions
    that this script has already produced from training rows alone.
    """
    frame = pd.read_csv(_extract.CURATED)
    splits = json.loads(_extract.SPLITS.read_text(encoding="utf-8"))
    partition = splits[SPLIT_NAME]
    rows = np.asarray(partition["test"], dtype=np.int64)
    return {
        "row_indices": rows,
        "mol_ids": np.asarray(
            [f"herg_karim_{int(row):06d}" for row in rows], dtype=str
        ),
        "smiles": frame["smiles"].to_numpy()[rows].astype(str),
        "labels": frame["label"].to_numpy()[rows].astype(np.int8),
        "scaffolds": frame["scaffold"].fillna("").astype(str).to_numpy()[rows],
    }


def build_representations(
    train_embeddings: np.ndarray,
    validation_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
    train_ids: np.ndarray,
    validation_ids: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Apply the committed projections by load and prove they are unchanged.

    The loaded projection is applied to the training and validation embeddings
    and the result is compared with the committed ``.npz`` matrix. A mismatch
    would mean the test matrix came from a different projection than the one the
    validation experiment used, which would make the test number describe a
    different model.
    """
    out: dict[str, dict[str, Any]] = {}
    for name in REPRESENTATIONS:
        projection_path = FEATURE_DIR / f"full_{name}_projection.json"
        feature_path = FEATURE_DIR / f"full_{name}.npz"
        projection = TrainOnlyProjection.load(projection_path)
        if projection.training_fold != "full_train":
            raise RuntimeError(
                f"{name}: the projection was fitted on "
                f"'{projection.training_fold}', not on 'full_train'"
            )
        if projection.n_train != len(train_embeddings):
            raise RuntimeError(
                f"{name}: the projection was fitted on {projection.n_train} rows "
                f"but {len(train_embeddings)} training embeddings are loaded"
            )

        reduced_train = projection.transform(train_embeddings)
        reduced_validation = projection.transform(validation_embeddings)
        reduced_test = projection.transform(test_embeddings)

        with np.load(feature_path, allow_pickle=False) as archive:
            committed_train = np.asarray(archive["train"], dtype=np.float64)
            committed_validation = np.asarray(
                archive["validation"], dtype=np.float64
            )
            if not np.array_equal(archive["train_mol_id"].astype(str), train_ids):
                raise RuntimeError(f"{name}: committed training IDs do not match")
            if not np.array_equal(
                archive["validation_mol_id"].astype(str), validation_ids
            ):
                raise RuntimeError(f"{name}: committed validation IDs do not match")

        train_deviation = float(
            np.max(np.abs(reduced_train - committed_train))
        )
        validation_deviation = float(
            np.max(np.abs(reduced_validation - committed_validation))
        )
        if train_deviation > REPRODUCTION_TOLERANCE or (
            validation_deviation > REPRODUCTION_TOLERANCE
        ):
            raise RuntimeError(
                f"{name}: the loaded projection does not reproduce the committed "
                f"reduced matrix (train deviation {train_deviation:.3e}, "
                f"validation deviation {validation_deviation:.3e}). Refitting "
                "would be a different model, so the test number would not "
                "describe the model that was validated."
            )

        entry: dict[str, Any] = {
            "name": name,
            "method": projection.method,
            "reduced_dimension": int(projection.output_dim),
            "train": reduced_train,
            "validation": reduced_validation,
            "test": reduced_test,
            "train_reproduction_deviation": train_deviation,
            "validation_reproduction_deviation": validation_deviation,
            "selected_indices": (
                projection.selected_indices_.tolist()
                if projection.selected_indices_ is not None
                else None
            ),
            "angle_scale": projection.angle_scale,
            "angle_factor": float(projection.angle_factor_),
        }
        if projection.angle_scale is not None:
            entry["train_angles"] = projection.to_angles(reduced_train)
            entry["validation_angles"] = projection.to_angles(reduced_validation)
            entry["test_angles"] = projection.to_angles(reduced_test)
        out[name] = entry
        print(
            f"  {name:10s} loaded, reproduces the committed matrix "
            f"(deviation {train_deviation:.2e} train / "
            f"{validation_deviation:.2e} validation)",
            flush=True,
        )
    return out


def confusion_row(metrics: dict[str, Any], prefix: str) -> dict[str, int]:
    matrix = metrics["confusion_matrix"]
    return {
        f"{prefix}_true_positive": int(matrix["true_positive"]),
        f"{prefix}_true_negative": int(matrix["true_negative"]),
        f"{prefix}_false_positive": int(matrix["false_positive"]),
        f"{prefix}_false_negative": int(matrix["false_negative"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if not PROTOCOL.is_file():
        raise FileNotFoundError(
            "The frozen protocol is required. Run "
            "scripts/smiles_bert/13_freeze_test_protocol.py first."
        )
    for name in DECLARED_OUTPUTS:
        if (FINAL_TEST_DIR / name).exists():
            raise FileExistsError(
                f"results/smiles_bert_hybrid/final_test/{name} already exists. "
                "The protocol declares no_existing_file_is_overwritten."
            )

    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol["threshold_policy"]["primary"]["threshold"] != FIXED_THRESHOLD:
        raise RuntimeError("The frozen primary threshold is not the fixed 0.50")
    verified = verify_protocol_inputs(protocol)
    print(f"Verified {len(verified)} frozen inputs against the protocol", flush=True)

    selection = _extract.load_selection()
    candidate = MODEL_REGISTRY[selection["selected_candidate"]]
    pooling = selection["selected_pooling"]
    max_length = int(protocol["encoder"]["max_length"])

    cohort = _extract.load_cohort("full")
    train = cohort["train"]
    validation = cohort["validation"]
    embeddings = load_partition_embeddings(
        candidate, pooling, max_length, cohort, args.batch_size
    )
    test = load_test_partition()
    test_embeddings, test_manifest = load_cached_embeddings(
        CACHE_ROOT,
        candidate,
        pooling,
        max_length,
        test["mol_ids"],
        test["row_indices"],
        test["smiles"],
        batch_size=args.batch_size,
    )
    expected_checksum = json.loads(
        (FINAL_TEST_DIR / "TEST_EMBEDDING_MANIFEST.json").read_text(encoding="utf-8")
    )["embedding_checksum"]
    if array_checksum(test_embeddings) != expected_checksum:
        raise RuntimeError(
            "The loaded test embedding matrix does not match the checksum "
            "recorded when it was built."
        )
    print(
        f"Embeddings train {embeddings['train'].shape} "
        f"validation {embeddings['validation'].shape} "
        f"test {test_embeddings.shape} (checksum verified)",
        flush=True,
    )

    print("\n=== representations, loaded not refitted", flush=True)
    representations = build_representations(
        embeddings["train"],
        embeddings["validation"],
        test_embeddings,
        train["mol_ids"],
        validation["mol_ids"],
    )

    test_groups = scaffold_group_ids(test["scaffolds"], test["mol_ids"])
    print(
        f"Test partition: {len(test['labels'])} molecules, "
        f"{int(test['labels'].sum())} positive, "
        f"{len(set(test_groups.tolist()))} scaffold groups",
        flush=True,
    )

    labels_train = train["labels"]
    labels_validation = validation["labels"]
    labels_test = test["labels"]

    prediction_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    reproduction: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # classical arm
    # ------------------------------------------------------------------
    stored_classical_validation = pd.read_csv(
        PREDICTION_DIR / "classical_validation_predictions_full.csv"
    )
    stored_classical_oof = pd.read_csv(
        PREDICTION_DIR / "classical_oof_predictions_full.csv"
    )

    classical_inputs: list[dict[str, Any]] = [
        {
            "feature_regime": "full",
            "representation": "smiles_bert_cls_768d",
            "x_train": embeddings["train"],
            "x_validation": embeddings["validation"],
            "x_test": test_embeddings,
        }
    ]
    for name in REPRESENTATIONS:
        entry = representations[name]
        classical_inputs.append(
            {
                "feature_regime": "reduced",
                "representation": f"smiles_bert_{name}",
                "x_train": entry["train"],
                "x_validation": entry["validation"],
                "x_test": entry["test"],
            }
        )

    print("\n=== classical arm", flush=True)
    for entry in classical_inputs:
        representation = entry["representation"]
        x_train = np.asarray(entry["x_train"], dtype=np.float64)
        x_validation = np.asarray(entry["x_validation"], dtype=np.float64)
        x_test = np.asarray(entry["x_test"], dtype=np.float64)
        for model_name in CLASSICAL_MODELS:
            run = fit_classical(
                model_name,
                x_train,
                labels_train,
                feature_regime=entry["feature_regime"],
                representation=representation,
                seed=CLASSICAL_SEED,
            )
            validation_probabilities = run.predict_proba(x_validation)
            test_probabilities = run.predict_proba(x_test)

            stored = stored_classical_validation[
                (stored_classical_validation["representation"] == representation)
                & (stored_classical_validation["model"] == model_name)
            ].sort_values("mol_id")
            if len(stored) != len(validation_probabilities):
                raise RuntimeError(
                    f"{representation}/{model_name}: {len(stored)} stored "
                    f"validation predictions for "
                    f"{len(validation_probabilities)} recomputed"
                )
            order = np.argsort(validation["mol_ids"])
            recomputed = validation_probabilities[order]
            if not np.array_equal(
                stored["mol_id"].to_numpy().astype(str),
                validation["mol_ids"][order],
            ):
                raise RuntimeError(
                    f"{representation}/{model_name}: stored molecule IDs differ"
                )
            deviation = float(
                np.max(np.abs(recomputed - stored["p_pred"].to_numpy()))
            )
            reproduction.append(
                {
                    "arm": "classical",
                    "representation": representation,
                    "model": model_name,
                    "readout": None,
                    "seed": CLASSICAL_SEED,
                    "max_abs_validation_deviation": deviation,
                    "reproduced": bool(deviation <= REPRODUCTION_TOLERANCE),
                }
            )
            if deviation > REPRODUCTION_TOLERANCE:
                raise RuntimeError(
                    f"{representation}/{model_name}: the refit does not reproduce "
                    f"its recorded validation prediction (max deviation "
                    f"{deviation:.3e}). Refusing to score test with a model that "
                    "is not the recorded model."
                )

            oof = stored_classical_oof[
                (stored_classical_oof["representation"] == representation)
                & (stored_classical_oof["model"] == model_name)
            ].sort_values("mol_id")
            selection_result = select_oof_threshold(
                oof["y_true"].to_numpy(), oof["p_pred"].to_numpy()
            )

            fixed = classification_metrics(
                labels_test, test_probabilities, threshold=FIXED_THRESHOLD
            )
            tuned = classification_metrics(
                labels_test,
                test_probabilities,
                threshold=selection_result["threshold"],
            )
            recorded_validation = classification_metrics(
                labels_validation, validation_probabilities, threshold=FIXED_THRESHOLD
            )

            metric_rows.append(
                {
                    "arm": "classical",
                    "feature_regime": entry["feature_regime"],
                    "representation": representation,
                    "model": model_name,
                    "readout": None,
                    "seed": CLASSICAL_SEED,
                    "partition": "test",
                    "n_features": int(x_train.shape[1]),
                    "train_molecule_count": int(len(labels_train)),
                    "test_molecule_count": int(len(labels_test)),
                    "threshold_policy": "fixed_0.50",
                    "threshold": FIXED_THRESHOLD,
                    **{f"test_{key}": value for key, value in fixed.items()},
                    "oof_threshold": selection_result["threshold"],
                    "oof_threshold_metric": selection_result["threshold_metric"],
                    "oof_threshold_score": selection_result["oof_score"],
                    "threshold_selected_on": selection_result["selected_on"],
                    "test_oof_threshold_positive_f1": tuned["positive_f1"],
                    "test_oof_threshold_accuracy": tuned["accuracy"],
                    "test_oof_threshold_precision": tuned["precision"],
                    "test_oof_threshold_recall": tuned["recall"],
                    "test_oof_threshold_balanced_accuracy": tuned[
                        "balanced_accuracy"
                    ],
                    "test_oof_threshold_mcc": tuned["mcc"],
                    "validation_auroc_recorded_protocol": recorded_validation["auroc"],
                    "validation_partition": "validation",
                    "refit_reproduces_recorded_validation": True,
                    "max_abs_validation_deviation": deviation,
                }
            )
            confusion_rows.append(
                {
                    "arm": "classical",
                    "representation": representation,
                    "model": model_name,
                    "readout": None,
                    "seed": CLASSICAL_SEED,
                    "partition": "test",
                    "threshold_policy": "fixed_0.50",
                    "threshold": FIXED_THRESHOLD,
                    **confusion_row(fixed, "test_fixed050"),
                    **confusion_row(tuned, "test_oof_threshold"),
                }
            )
            for mol_id, smiles, scaffold, y_true, probability in zip(
                test["mol_ids"],
                test["smiles"],
                test["scaffolds"],
                labels_test,
                test_probabilities,
            ):
                prediction_rows.append(
                    {
                        "arm": "classical",
                        "representation": representation,
                        "model": model_name,
                        "readout": None,
                        "seed": CLASSICAL_SEED,
                        "partition": "test",
                        "mol_id": str(mol_id),
                        "smiles": str(smiles),
                        "scaffold": str(scaffold),
                        "y_true": int(y_true),
                        "p_pred": float(probability),
                        "predicted_label_fixed050": int(probability >= FIXED_THRESHOLD),
                    }
                )
            print(
                f"  {representation:24s} {model_name:20s} "
                f"reproduced (dev {deviation:.1e}) | test AUROC "
                f"{fixed['auroc']:.4f} F1 {fixed['positive_f1']:.4f} "
                f"MCC {fixed['mcc']:.4f}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # quantum arm
    # ------------------------------------------------------------------
    print("\n=== quantum arm", flush=True)
    stored_quantum_validation = {
        readout: pd.read_csv(
            PREDICTION_DIR
            / (
                "quantum_validation_predictions_full.csv"
                if readout == "overlap"
                else "quantum_validation_predictions_full_sigmoid.csv"
            )
        )
        for readout in READOUTS
    }
    stored_quantum_oof = {
        readout: pd.read_csv(
            PREDICTION_DIR
            / (
                "quantum_oof_predictions_full.csv"
                if readout == "overlap"
                else "quantum_oof_predictions_full_sigmoid.csv"
            )
        )
        for readout in READOUTS
    }

    quantum_prediction_rows: list[dict[str, Any]] = []
    for name in QUANTUM_REPRESENTATIONS:
        entry = representations[name]
        if "test_angles" not in entry:
            raise RuntimeError(f"{name}: no angle matrix, so it cannot feed a circuit")
        for readout in READOUTS:
            for seed in QUANTUM_SEEDS:
                config = QuantumConfig(
                    qubits=4,
                    layers=2,
                    encoding="multi_projected",
                    readout=readout,
                    projections_per_qubit=4,
                    learning_rate=0.1,
                    epochs=40,
                    patience=12,
                    batch_size=None,
                    seed=seed,
                )
                started = time.perf_counter()
                # No evaluation set: the circuit is fitted on the training rows
                # alone, exactly as the recorded run was, so neither validation
                # nor test can influence early stopping.
                result = train_quantum(
                    config,
                    entry["train_angles"],
                    labels_train.astype(np.float64),
                )
                validation_probabilities = predict_quantum(
                    config, result, entry["validation_angles"]
                )
                test_probabilities = predict_quantum(
                    config, result, entry["test_angles"]
                )
                elapsed = float(time.perf_counter() - started)

                stored = stored_quantum_validation[readout]
                stored = stored[
                    (stored["representation"] == f"smiles_bert_{name}")
                    & (stored["seed"] == seed)
                ].sort_values("mol_id")
                if len(stored) != len(validation_probabilities):
                    raise RuntimeError(
                        f"{name}/{readout}/{seed}: {len(stored)} stored validation "
                        f"predictions for {len(validation_probabilities)} recomputed"
                    )
                order = np.argsort(validation["mol_ids"])
                if not np.array_equal(
                    stored["mol_id"].to_numpy().astype(str),
                    validation["mol_ids"][order],
                ):
                    raise RuntimeError(
                        f"{name}/{readout}/{seed}: stored molecule IDs differ"
                    )
                deviation = float(
                    np.max(
                        np.abs(validation_probabilities[order] - stored["p_pred"].to_numpy())
                    )
                )
                reproduction.append(
                    {
                        "arm": "quantum",
                        "representation": f"smiles_bert_{name}",
                        "model": f"vqc_{config.label()}",
                        "readout": readout,
                        "seed": int(seed),
                        "max_abs_validation_deviation": deviation,
                        "reproduced": bool(deviation <= REPRODUCTION_TOLERANCE),
                    }
                )
                if deviation > REPRODUCTION_TOLERANCE:
                    raise RuntimeError(
                        f"{name}/{readout}/{seed}: the refit does not reproduce its "
                        f"recorded validation prediction (max deviation "
                        f"{deviation:.3e}). Refusing to score test with a circuit "
                        "that is not the recorded circuit."
                    )

                oof = stored_quantum_oof[readout]
                oof = oof[
                    (oof["representation"] == f"smiles_bert_{name}")
                    & (oof["seed"] == seed)
                ].sort_values("mol_id")
                selection_result = select_oof_threshold(
                    oof["y_true"].to_numpy(), oof["p_pred"].to_numpy()
                )

                fixed = classification_metrics(
                    labels_test, test_probabilities, threshold=FIXED_THRESHOLD
                )
                tuned = classification_metrics(
                    labels_test,
                    test_probabilities,
                    threshold=selection_result["threshold"],
                )
                recorded_validation = classification_metrics(
                    labels_validation,
                    validation_probabilities,
                    threshold=FIXED_THRESHOLD,
                )

                metric_rows.append(
                    {
                        "arm": "quantum",
                        "feature_regime": "reduced",
                        "representation": f"smiles_bert_{name}",
                        "model": f"vqc_{config.label()}",
                        "readout": readout,
                        "seed": int(seed),
                        "partition": "test",
                        "n_features": int(entry["train_angles"].shape[1]),
                        "train_molecule_count": int(len(labels_train)),
                        "test_molecule_count": int(len(labels_test)),
                        "qubits": config.qubits,
                        "layers": config.layers,
                        "encoding": config.encoding,
                        "projections_per_qubit": config.projections_per_qubit,
                        "learning_rate": config.learning_rate,
                        "epochs_completed": int(result["epochs_run"]),
                        "best_epoch": int(result["best_epoch"]),
                        "threshold_policy": "fixed_0.50",
                        "threshold": FIXED_THRESHOLD,
                        **{f"test_{key}": value for key, value in fixed.items()},
                        "oof_threshold": selection_result["threshold"],
                        "oof_threshold_metric": selection_result["threshold_metric"],
                        "oof_threshold_score": selection_result["oof_score"],
                        "threshold_selected_on": selection_result["selected_on"],
                        "test_oof_threshold_positive_f1": tuned["positive_f1"],
                        "test_oof_threshold_accuracy": tuned["accuracy"],
                        "test_oof_threshold_precision": tuned["precision"],
                        "test_oof_threshold_recall": tuned["recall"],
                        "test_oof_threshold_balanced_accuracy": tuned[
                            "balanced_accuracy"
                        ],
                        "test_oof_threshold_mcc": tuned["mcc"],
                        "validation_auroc_recorded_protocol": recorded_validation[
                            "auroc"
                        ],
                        "validation_partition": "validation",
                        "refit_reproduces_recorded_validation": True,
                        "max_abs_validation_deviation": deviation,
                    }
                )
                confusion_rows.append(
                    {
                        "arm": "quantum",
                        "representation": f"smiles_bert_{name}",
                        "model": f"vqc_{config.label()}",
                        "readout": readout,
                        "seed": int(seed),
                        "partition": "test",
                        "threshold_policy": "fixed_0.50",
                        "threshold": FIXED_THRESHOLD,
                        **confusion_row(fixed, "test_fixed050"),
                        **confusion_row(tuned, "test_oof_threshold"),
                    }
                )
                for mol_id, smiles, scaffold, y_true, probability in zip(
                    test["mol_ids"],
                    test["smiles"],
                    test["scaffolds"],
                    labels_test,
                    test_probabilities,
                ):
                    quantum_prediction_rows.append(
                        {
                            "arm": "quantum",
                            "representation": f"smiles_bert_{name}",
                            "model": f"vqc_{config.label()}",
                            "readout": readout,
                            "seed": int(seed),
                            "partition": "test",
                            "mol_id": str(mol_id),
                            "smiles": str(smiles),
                            "scaffold": str(scaffold),
                            "y_true": int(y_true),
                            "p_pred": float(probability),
                            "predicted_label_fixed050": int(
                                probability >= FIXED_THRESHOLD
                            ),
                        }
                    )
                print(
                    f"  {name:10s} {readout:8s} seed {seed} reproduced "
                    f"(dev {deviation:.1e}) | test AUROC {fixed['auroc']:.4f} "
                    f"F1 {fixed['positive_f1']:.4f} MCC {fixed['mcc']:.4f} "
                    f"[{elapsed:.0f}s]",
                    flush=True,
                )

    # ------------------------------------------------------------------
    # write, atomically, into the declared namespace only
    # ------------------------------------------------------------------
    FINAL_TEST_DIR.mkdir(parents=True, exist_ok=True)
    classical_predictions = pd.DataFrame(prediction_rows)
    quantum_predictions = pd.DataFrame(quantum_prediction_rows)
    metrics = pd.DataFrame(metric_rows)

    def write_csv(frame: pd.DataFrame, name: str) -> None:
        path = FINAL_TEST_DIR / name
        temporary = path.with_suffix(".csv.tmp")
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
        print(f"Wrote {path.relative_to(ROOT)} ({len(frame)} rows)", flush=True)

    write_csv(classical_predictions, "TEST_PREDICTIONS_classical.csv")
    write_csv(quantum_predictions, "TEST_PREDICTIONS_quantum.csv")
    write_csv(metrics, "TEST_METRICS.csv")
    write_csv(pd.DataFrame(confusion_rows), "TEST_CONFUSION_MATRICES.csv")

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "written_by": "scripts/smiles_bert/15_evaluate_frozen_test.py",
        "protocol_frozen_at_utc": protocol["frozen_at_utc"],
        "split": SPLIT_NAME,
        "partition": "test",
        "n_test": int(len(labels_test)),
        "n_test_positive": int(labels_test.sum()),
        "n_test_negative": int(len(labels_test) - labels_test.sum()),
        "n_test_scaffold_groups": int(len(set(test_groups.tolist()))),
        "test_embedding_checksum": expected_checksum,
        "test_embedding_cache_digest": test_manifest["cache_digest"],
        "verified_frozen_inputs": verified,
        "threshold_policy": protocol["threshold_policy"],
        "representations": {
            name: {
                "method": entry["method"],
                "reduced_dimension": entry["reduced_dimension"],
                "loaded_not_refitted": True,
                "selected_indices": entry["selected_indices"],
                "angle_scale": entry["angle_scale"],
                "angle_factor": entry["angle_factor"],
                "train_reproduction_deviation": entry[
                    "train_reproduction_deviation"
                ],
                "validation_reproduction_deviation": entry[
                    "validation_reproduction_deviation"
                ],
            }
            for name, entry in representations.items()
        },
        "classical_runs": int(len(classical_predictions) // len(labels_test)),
        "quantum_runs": int(len(quantum_predictions) // len(labels_test)),
        "reproduction_gate": {
            "tolerance": REPRODUCTION_TOLERANCE,
            "what": (
                "Every model was refitted on the training rows only and its "
                "validation predictions were compared with the committed "
                "validation predictions. A model that could not reproduce its "
                "own recorded validation prediction was refused, not scored."
            ),
            "n_models_checked": len(reproduction),
            "n_models_reproduced": int(
                sum(1 for row in reproduction if row["reproduced"])
            ),
            "max_abs_deviation": float(
                max(row["max_abs_validation_deviation"] for row in reproduction)
            ),
            "rows": reproduction,
        },
        "test_partition_loaded": True,
        "test_labels_loaded": True,
        "test_labels_used_for": "scoring only",
        "test_used_for_selection": False,
        "test_used_for_tuning": False,
        "test_used_for_threshold": False,
        "preprocessing_refitted_on_test": False,
        "validation_used_for_fitting": False,
        "validation_used_for_early_stopping": False,
        "validation_used_for_threshold": False,
        "committed_artefacts_modified": False,
        "files_written": list(DECLARED_OUTPUTS),
        "caveat": (
            "These are test-partition numbers for the frozen configurations. "
            "The validation numbers in the same table are labelled "
            "validation_* and are never a test result. Neither is a claim of "
            "quantum advantage."
        ),
    }
    path = FINAL_TEST_DIR / "TEST_MANIFEST.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)
    print(f"Wrote {path.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
