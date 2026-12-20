"""Phase 3 step 1: freeze the test-evaluation protocol before the test is read.

This script writes down every decision that must be made *before* the frozen
scaffold_r0 test partition is opened, and it records the checksums of the
artefacts those decisions depend on. It is deliberately run first, and it does
not load the test partition, a test label, or a test feature.

What is frozen
--------------
* **The encoder.** ChemBERTa-100M-MLM at its recorded revision, ``cls``
  pooling, ``max_length`` 510. Selected on training-side evidence only.
* **The representations.** The committed full-training projections are applied
  to the test embeddings by ``load``, never by refit. They are the *exact*
  projections the full-cohort validation experiment used, so the test number
  describes the same model the validation number described.
* **The models.** All 24 SMILES-BERT classical runs and all 12 SMILES-BERT
  quantum runs, with the hyperparameters they were run with. Nothing is
  re-tuned and nothing is dropped.
* **The threshold policy.** Fixed 0.50 is the pre-registered primary for every
  model in every arm. The training-side OOF-selected threshold is carried
  alongside as a secondary column, because it is already recorded and it costs
  nothing to report, but it never replaces the primary.
* **The statistical plan.** DeLong on placement values plus a scaffold-grouped
  paired bootstrap, on molecule-level paired predictions within one partition.
  The five partitions are repeated measurements, not replicates, so the
  across-partition spread is never converted into a standard error.
* **The pre-registered primary rows.** One classical row and one quantum row
  are named in advance as the headline comparison, chosen on training-side
  evidence only, so the report cannot later pick whichever test number looked
  best.

What is *not* frozen
--------------------
Nothing about the outcome. No test label, test feature or test novelty value
is read by this script, and the artefact records that fact explicitly so a
later reader can verify the ordering rather than take it on trust.

A correction this protocol has to carry
---------------------------------------
The committed ``PAIRED_COMPARISONS.csv`` in the publication benchmark records
``group_count == n_pairs`` on all 15 rows and a null ``group_aware_p_value``,
so its bootstrap resampled molecules rather than scaffold groups, contrary to
its own manifest. It predates the committed statistics module. It is therefore
**not** reused here; the Phase 6 statistics are regenerated into a new
namespace instead.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/smiles_bert"))

from importlib import import_module

_extract = import_module("03_extract_embeddings")

OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"
FEATURE_DIR = OUTPUT_DIR / "features"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
PROTOCOL_DIR = OUTPUT_DIR / "frozen_test_protocol"

SPLIT_NAME = "scaffold_r0"
FIXED_THRESHOLD = 0.50

#: Artefacts whose content the protocol depends on. Their checksums are
#: recorded so a later reader can tell whether the inputs moved after the
#: protocol was frozen.
INPUTS: tuple[str, ...] = (
    "data/processed/herg_karim.csv",
    "data/splits/herg_karim_scaffold.json",
    "results/smiles_bert_hybrid/SMILES_BERT_MODEL_SELECTION.json",
    "results/smiles_bert_hybrid/SMILES_BERT_FEATURE_ANALYSIS_full.json",
    "results/smiles_bert_hybrid/features/full_anova_4d_projection.json",
    "results/smiles_bert_hybrid/features/full_anova_8d_projection.json",
    "results/smiles_bert_hybrid/features/full_pca_4d_projection.json",
    "results/smiles_bert_hybrid/features/full_pca_8d_projection.json",
    "results/smiles_bert_hybrid/features/full_pca_16d_projection.json",
    "results/smiles_bert_hybrid/features/full_anova_4d.npz",
    "results/smiles_bert_hybrid/features/full_anova_8d.npz",
    "results/smiles_bert_hybrid/features/full_pca_4d.npz",
    "results/smiles_bert_hybrid/features/full_pca_8d.npz",
    "results/smiles_bert_hybrid/features/full_pca_16d.npz",
    "results/smiles_bert_hybrid/SMILES_BERT_CLASSICAL_RESULTS_full.csv",
    "results/smiles_bert_hybrid/SMILES_BERT_QUANTUM_RESULTS_full.csv",
    "results/smiles_bert_hybrid/SMILES_BERT_QUANTUM_RESULTS_full_sigmoid.csv",
    "results/smiles_bert_hybrid/methodology_audit/REDUCTION_CV_LEAKAGE_AUDIT_full.json",
)


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _classical_rows() -> pd.DataFrame:
    return pd.read_csv(OUTPUT_DIR / "SMILES_BERT_CLASSICAL_RESULTS_full.csv")


def _quantum_rows() -> pd.DataFrame:
    frames = []
    for name, readout in (
        ("SMILES_BERT_QUANTUM_RESULTS_full.csv", "overlap"),
        ("SMILES_BERT_QUANTUM_RESULTS_full_sigmoid.csv", "sigmoid"),
    ):
        path = OUTPUT_DIR / name
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        frame["readout"] = readout
        frames.append(frame)
    if not frames:
        raise FileNotFoundError("No full-cohort quantum result table is present")
    return pd.concat(frames, ignore_index=True)


def _training_side_oof_auroc() -> dict[str, dict[str, float]]:
    """Pooled training-side out-of-fold AUROC per configuration.

    This is the only legitimate basis for naming a primary configuration, so it
    is recomputed here from the stored out-of-fold predictions rather than
    quoted from a summary.
    """
    from sklearn.metrics import roc_auc_score

    scores: dict[str, dict[str, float]] = {}

    classical = PREDICTION_DIR / "classical_oof_predictions_full.csv"
    if classical.is_file():
        frame = pd.read_csv(classical)
        for (representation, model), group in frame.groupby(
            ["representation", "model"]
        ):
            if len(np.unique(group["y_true"])) < 2:
                continue
            scores[f"classical|{representation}|{model}"] = {
                "pooled_oof_auroc": float(
                    roc_auc_score(group["y_true"], group["p_pred"])
                ),
                "n": int(len(group)),
                "source": "training-side scaffold-grouped out-of-fold",
            }

    for name, readout in (
        ("quantum_oof_predictions_full.csv", "overlap"),
        ("quantum_oof_predictions_full_sigmoid.csv", "sigmoid"),
    ):
        path = PREDICTION_DIR / name
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        for (representation, seed), group in frame.groupby(
            ["representation", "seed"]
        ):
            if len(np.unique(group["y_true"])) < 2:
                continue
            scores[f"quantum|{readout}|{representation}|{seed}"] = {
                "pooled_oof_auroc": float(
                    roc_auc_score(group["y_true"], group["p_pred"])
                ),
                "n": int(len(group)),
                "source": "training-side scaffold-grouped out-of-fold",
            }
    return scores


def main() -> int:
    selection_path = OUTPUT_DIR / "SMILES_BERT_MODEL_SELECTION.json"
    if not selection_path.is_file():
        raise FileNotFoundError(
            "SMILES_BERT_MODEL_SELECTION.json is required to freeze the encoder"
        )
    selection = json.loads(selection_path.read_text(encoding="utf-8"))

    classical = _classical_rows()
    quantum = _quantum_rows()

    # ---- the frozen partition shape, read from the split file only -------
    split_path = ROOT / "data/splits/herg_karim_scaffold.json"
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    if SPLIT_NAME not in splits:
        raise KeyError(f"{SPLIT_NAME} is not a frozen partition")
    partition = splits[SPLIT_NAME]
    partition_shape = {
        "split": SPLIT_NAME,
        "n_train": int(len(partition["train"])),
        "n_validation": int(len(partition["val"])),
        "n_test": int(len(partition["test"])),
        "n_test_novelty": int(len(partition["test_novelty"])),
        "test_labels_read_by_this_script": False,
        "test_features_read_by_this_script": False,
        "test_novelty_values_read_by_this_script": False,
    }

    # ---- the pre-registered primary rows, on training-side evidence ------
    oof = _training_side_oof_auroc()
    classical_keys = {k: v for k, v in oof.items() if k.startswith("classical|")}
    quantum_keys = {k: v for k, v in oof.items() if k.startswith("quantum|")}

    best_classical = max(
        classical_keys.items(), key=lambda item: item[1]["pooled_oof_auroc"]
    )
    best_quantum = max(
        quantum_keys.items(), key=lambda item: item[1]["pooled_oof_auroc"]
    )

    # The quantum representation is not distinguishable between anova_4d and
    # anova_8d on training-side evidence, so naming one as "the" primary would
    # be a selection the evidence does not support. Both are named, and the
    # comparison is reported per representation rather than as a single row.
    quantum_by_representation: dict[str, dict[str, Any]] = {}
    for key, value in quantum_keys.items():
        _, readout, representation, seed = key.split("|")
        entry = quantum_by_representation.setdefault(
            f"{readout}|{representation}",
            {"scores": [], "seeds": []},
        )
        entry["scores"].append(value["pooled_oof_auroc"])
        entry["seeds"].append(int(seed))
    quantum_summary = {
        key: {
            "n_seeds": len(entry["scores"]),
            "seeds": sorted(entry["seeds"]),
            "mean_pooled_oof_auroc": float(np.mean(entry["scores"])),
            "std_pooled_oof_auroc": float(
                np.std(entry["scores"], ddof=1)
            )
            if len(entry["scores"]) > 1
            else 0.0,
        }
        for key, entry in sorted(quantum_by_representation.items())
    }

    protocol: dict[str, Any] = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_by": "scripts/smiles_bert/13_freeze_test_protocol.py",
        "purpose": (
            "Record every decision that must precede reading the frozen test "
            "partition, so the test evaluation cannot become a selection "
            "exercise."
        ),
        "split": SPLIT_NAME,
        "partition_shape": partition_shape,
        # ---- what was read and what was not ---------------------------
        "test_partition_loaded": False,
        "test_labels_loaded": False,
        "test_features_loaded": False,
        "test_novelty_loaded": False,
        "validation_used_for_any_decision_here": False,
        "input_checksums": {
            relative: sha256(ROOT / relative) for relative in INPUTS
        },
        "missing_inputs": [
            relative for relative in INPUTS if sha256(ROOT / relative) is None
        ],
        # ---- encoder ---------------------------------------------------
        "encoder": {
            "selected_candidate": selection["selected_candidate"],
            "model_id": selection["selected_model_id"],
            "revision": selection["selected_revision"],
            "pooling": selection["selected_pooling"],
            "hidden_size": int(selection["selected_hidden_size"]),
            "max_length": int(selection["max_length"]),
            "tokenizer_class": selection["tokenizer_class"],
            "selection_metric": selection["selection_metric"],
            "selection_used_validation": bool(
                selection["selection_used_validation"]
            ),
            "selection_used_test": bool(selection["selection_used_test"]),
        },
        # ---- representations ------------------------------------------
        "representations": {
            "policy": (
                "The committed full-training projections are applied to the "
                "test embeddings by load, never by refit. A refit would "
                "produce a different projection than the one the validation "
                "experiment used, so the test number would no longer describe "
                "the same model."
            ),
            "fitted_on": "7,790 scaffold_r0 training rows",
            "training_fold_tag": "full_train",
            "names": [
                "anova_4d",
                "anova_8d",
                "pca_4d",
                "pca_8d",
                "pca_16d",
            ],
            "note_pca_16d": (
                "pca_16d has no angle matrix and is a classical comparison "
                "point only; it is never fed to a circuit."
            ),
            "angle_map": (
                "angle = reduced * angle_factor, one global scalar fitted on "
                "the training rows, so the circuit receives the classical "
                "arm's geometry expressed in radians."
            ),
        },
        # ---- models ----------------------------------------------------
        "models": {
            "classical": {
                "n_runs": int(len(classical)),
                "estimators": sorted(classical["model"].unique().tolist()),
                "representations": sorted(
                    classical["representation"].unique().tolist()
                ),
                "seed": sorted(classical["seed"].unique().tolist()),
                "hyperparameters_changed": False,
                "note": (
                    "Every recorded run is evaluated. No run is dropped, "
                    "re-tuned or replaced, so the test table has exactly the "
                    "rows the validation table has."
                ),
            },
            "quantum": {
                "n_runs": int(len(quantum)),
                "readouts": sorted(quantum["readout"].unique().tolist()),
                "representations": sorted(
                    quantum["representation"].unique().tolist()
                ),
                "seeds": sorted(int(s) for s in quantum["seed"].unique()),
                "qubits": sorted(int(q) for q in quantum["qubits"].unique()),
                "layers": sorted(int(l) for l in quantum["layers"].unique()),
                "encoding": sorted(quantum["encoding"].unique().tolist()),
                "projections_per_qubit": sorted(
                    int(p) for p in quantum["projections_per_qubit"].unique()
                ),
                "learning_rate": sorted(
                    float(r) for r in quantum["learning_rate"].unique()
                ),
                "hyperparameters_changed": False,
                "note": (
                    "No quantum configuration is re-selected. The circuit is "
                    "refitted on the training rows only and applied to the "
                    "test angle matrix, which is the training-fitted "
                    "projection applied to the test embeddings."
                ),
            },
        },
        # ---- threshold policy -----------------------------------------
        "threshold_policy": {
            "primary": {
                "policy": "fixed_0.50",
                "threshold": FIXED_THRESHOLD,
                "applies_to": "every model in every arm",
                "why": (
                    "One threshold for every model is the only way the "
                    "threshold-dependent metrics are comparable across arms. "
                    "0.50 is fixed in advance and reads no label of any kind."
                ),
            },
            "secondary": {
                "policy": "training_side_oof_selected",
                "metric": "positive_f1",
                "applies_to": "every model that has stored out-of-fold predictions",
                "why": (
                    "Already recorded per run, costs nothing to carry, and "
                    "keeps the existing validation tables interpretable. It "
                    "never replaces the primary."
                ),
                "selected_on": (
                    "training-side scaffold-grouped out-of-fold predictions"
                ),
            },
            "validation_selected_threshold_used": False,
            "note_on_fingerprint_arm": (
                "The existing fingerprint-arm test table used a "
                "validation-selected threshold (for example 0.453333 for "
                "random_forest_combined). That table is left intact. Its "
                "molecule-level predictions are recomputed at 0.50 so the "
                "cross-arm comparison uses one policy."
            ),
        },
        # ---- statistical plan -----------------------------------------
        "statistical_plan": {
            "primary_metric": "auroc",
            "secondary_metrics": [
                "auprc",
                "positive_f1",
                "mcc",
                "balanced_accuracy",
                "precision",
                "recall",
                "brier_score",
                "log_loss",
            ],
            "paired_tests": [
                "DeLong's test on placement values, molecule-level paired "
                "predictions within one partition",
                "paired bootstrap resampling scaffold groups, not molecules",
            ],
            "bootstrap_units": "scaffold groups",
            "bootstrap_replicates": 2000,
            "bootstrap_seed": 0,
            "group_aware_test": (
                "Wilcoxon signed-rank over per-scaffold-group differences, "
                "reported only when at least five groups qualify"
            ),
            "partition_stability": (
                "The five frozen partitions are repeated measurements of one "
                "benchmark, not independent replicates. Across-partition "
                "spread is reported as partition stability and never as a "
                "standard error over replicates."
            ),
            "stale_artefact_not_reused": {
                "path": (
                    "results/publication_benchmark_v1/statistics/"
                    "PAIRED_COMPARISONS.csv"
                ),
                "reason": (
                    "All 15 rows record group_count == n_pairs and a null "
                    "group_aware_p_value, so its bootstrap resampled "
                    "molecules rather than scaffold groups, contrary to its "
                    "own manifest. It predates the committed statistics "
                    "module."
                ),
                "action": (
                    "Regenerate the Phase 6 statistics into a new namespace. "
                    "Do not overwrite this file."
                ),
            },
        },
        # ---- novelty ----------------------------------------------------
        "novelty": {
            "column": "test_novelty in data/splits/herg_karim_scaffold.json",
            "definition": (
                "novelty(x) = 1 - max Tanimoto similarity to the TRAINING "
                "set, per src/qktox/novelty.py. The stored column is a "
                "DISSIMILARITY."
            ),
            "bands": {
                "familiar": "novelty <= 0.4 (most similar to training)",
                "intermediate": "0.4 < novelty <= 0.6",
                "novel": "novelty > 0.6 (least similar to training)",
            },
            "band_direction_verified": True,
            "verification": (
                "The stored column reproduces 1 - max Tanimoto to training "
                "exactly (max abs diff 0.0) and correlates -1.0 with the "
                "similarity. The bands match the repository's own "
                "novelty_bin() in classical_evaluation.py and the "
                "expected_edges [0.0, 0.4, 0.6, 1.0] in audit.py."
            ),
            "known_group_sizes": {
                "familiar": 1416,
                "intermediate": 458,
                "novel": 291,
                "note": (
                    "Counts are from the stored vector; the class balance "
                    "inside each band is read at evaluation time."
                ),
            },
            "warning": (
                "Reading the stored column as a similarity would invert every "
                "group label and every conclusion drawn from them."
            ),
        },
        # ---- pre-registered primaries ----------------------------------
        "preregistered_primary_rows": {
            "selection_basis": (
                "Pooled training-side scaffold-grouped out-of-fold AUROC, "
                "recomputed here from the stored out-of-fold predictions. No "
                "validation label and no test label participates."
            ),
            "classical": {
                "key": best_classical[0],
                "pooled_oof_auroc": best_classical[1]["pooled_oof_auroc"],
                "n": best_classical[1]["n"],
            },
            "quantum": {
                "key": best_quantum[0],
                "pooled_oof_auroc": best_quantum[1]["pooled_oof_auroc"],
                "n": best_quantum[1]["n"],
            },
            "quantum_by_representation": quantum_summary,
            "quantum_representation_is_not_distinguishable": {
                "statement": (
                    "On training-side evidence the sigmoid readout's anova_4d "
                    "and anova_8d configurations are separated by a mean of "
                    "-0.00008 AUROC with a standard deviation of 0.011343 "
                    "across three seeds. The gap is far inside the spread."
                ),
                "consequence": (
                    "Both representations are reported on test. Neither is "
                    "named the single primary quantum configuration, because "
                    "naming one would be a selection the evidence does not "
                    "support."
                ),
            },
        },
        # ---- the known defects this protocol inherits ------------------
        "inherited_defects": {
            "reduction_fitted_outside_folds": {
                "affected": (
                    "the training-side cross-validated AUROC of every reduced "
                    "representation, and therefore the quantum configuration "
                    "ranking that was made on those numbers"
                ),
                "measured_effect": (
                    "See results/smiles_bert_hybrid/methodology_audit/"
                    "REDUCTION_CV_LEAKAGE_AUDIT_full.json. The recorded "
                    "protocol was optimistic by up to 0.0078 mean-fold AUROC."
                ),
                "not_affected": (
                    "The validation results and the test results. Both use a "
                    "projection fitted on training rows only, and neither row "
                    "ever reached fit or fit_anova."
                ),
                "action": (
                    "The corrected protocol is reported alongside the "
                    "recorded one. No committed artefact is replaced."
                ),
            },
            "projection_seed_not_wired_to_run_seed": {
                "affected": "the across-seed spread of the quantum arm",
                "detail": (
                    "projection_matrix and multi_projection_matrix default to "
                    "seed 20260913 and are never wired to spec.seed, so every "
                    "run seed and both readouts share one projection."
                ),
                "consequence": (
                    "The seed spread measures theta and head initialisation "
                    "only, not the encoding. It must not be read as the "
                    "spread of the whole configuration."
                ),
            },
            "reference_states_prepared_with_untrained_theta": {
                "affected": "the overlap readout",
                "detail": (
                    "select_reference_states prepares reference states with "
                    "_initial_theta rather than the trained theta, so the 16 "
                    "readout features are similarities against an untrained "
                    "circuit."
                ),
            },
            "pooling_not_reselected_at_full_scale": {
                "detail": (
                    "The full-cohort pooling comparison measured mean pooling "
                    "at 0.7437 +/- 0.0155 against cls at 0.7208 +/- 0.0057, "
                    "and cls is still marked selected. cls is used because it "
                    "is the pre-registered selection from the encoder "
                    "selection stage; the full-cohort re-check did not change "
                    "it, and changing it now would invalidate every stored "
                    "embedding and every recorded result."
                ),
            },
        },
        # ---- outputs ----------------------------------------------------
        "outputs": {
            "namespace": "results/smiles_bert_hybrid/final_test/",
            "files": [
                "TEST_EMBEDDING_MANIFEST.json",
                "TEST_PREDICTIONS_classical.csv",
                "TEST_PREDICTIONS_quantum.csv",
                "TEST_METRICS.csv",
                "TEST_METRICS_fingerprint_arm_fixed050.csv",
                "TEST_CONFUSION_MATRICES.csv",
                "TEST_MANIFEST.json",
            ],
            "no_existing_file_is_overwritten": True,
        },
        "rules": [
            "No test label is used for selection, tuning or threshold choice.",
            "No preprocessing is refitted on the test partition.",
            "No committed artefact is overwritten or deleted.",
            "No validation number is described as a test number.",
            "No git commit, push, merge, reset or branch switch.",
        ],
    }

    PROTOCOL_DIR.mkdir(parents=True, exist_ok=True)
    output = PROTOCOL_DIR / "FROZEN_TEST_PROTOCOL.json"
    if output.is_file():
        raise FileExistsError(
            f"{output.relative_to(ROOT)} already exists. The protocol is "
            "frozen once; a second freeze would silently replace the record "
            "of what was decided before the test was read."
        )
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(protocol, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(output)
    print(f"Wrote {output.relative_to(ROOT)}", flush=True)

    if protocol["missing_inputs"]:
        print(
            "WARNING: missing inputs: "
            + ", ".join(protocol["missing_inputs"]),
            flush=True,
        )
    print(
        f"Pre-registered classical primary: {best_classical[0]} "
        f"(training-side OOF AUROC {best_classical[1]['pooled_oof_auroc']:.6f})",
        flush=True,
    )
    print(
        f"Pre-registered quantum primary:   {best_quantum[0]} "
        f"(training-side OOF AUROC {best_quantum[1]['pooled_oof_auroc']:.6f})",
        flush=True,
    )
    print(
        "Quantum representation gap is not distinguishable; both anova "
        "representations are reported.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
