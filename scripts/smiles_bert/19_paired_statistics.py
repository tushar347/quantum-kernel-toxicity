"""Phase 6: the paired statistical comparison, regenerated on the frozen test set.

This script replaces nothing. ``results/publication_benchmark_v1/statistics/
PAIRED_COMPARISONS.csv`` is left exactly as it is, because the frozen protocol
records why it cannot be reused: all 15 of its rows report ``group_count ==
n_pairs`` and a null ``group_aware_p_value``, so its bootstrap resampled
*molecules* rather than scaffold groups, contrary to its own manifest. The
regenerated table goes into a new namespace under ``final_test/statistics/``.

The comparison design is constrained by one rule taken verbatim from the
master prompt: **do not compare the best 768-dimensional classical result
directly against a quantum model trained on ANOVA 4D and call it a matched
comparison.** Every comparison here therefore declares its ``matched`` flag,
and the unmatched ones are labelled as such in the output rather than being
quietly presented as fair.

Families of comparison
----------------------
``primary_matched`` (2 tests)
    The pre-registered quantum primary against the pre-registered-best
    classical model *on the same representation*. Both endpoints are chosen on
    training-side out-of-fold AUROC, never on a test number.

``secondary_matched`` (12 tests)
    Every quantum configuration against its own representation's best
    classical model.

``all_classical_baselines`` (8 tests)
    The pre-registered quantum primary against **every** classical estimator
    on the same representation. The training-side endpoint choice is a close
    call, so the whole panel is reported rather than one selected row.

``unmatched_reference`` (2 tests)
    The pre-registered quantum primary against the pre-registered classical
    primary (768-dimensional). Reported because the protocol pre-registered
    these two rows, and labelled unmatched because the feature dimension
    differs by a factor of 192.

``fingerprint_vs_smiles_bert`` (7 tests)
    Each fingerprint model against the pre-registered classical SMILES-BERT
    primary. Unmatched by construction: a fingerprint is a different feature
    space, not a different estimator on the same one.

Statistics
----------
* DeLong's test on **placement values** (``qktox.statistics.delong_roc_variance``),
  which is the paired estimator for two correlated ROC curves.
* A paired bootstrap resampling **scaffold groups**, 2,000 replicates, seed 0.
* Wilcoxon signed-rank over per-scaffold-group differences, reported only when
  at least five groups qualify (a group needs two members and both classes).
* Holm-Bonferroni correction **within each family**, never across families.

Classification
--------------
Every comparison is classified as ``significant``, ``practically_equivalent``
or ``inconclusive`` using a pre-declared practical-equivalence bound of
``|delta AUROC| < 0.01``. The raw interval is always reported, so a reader who
prefers a different bound can apply it. The bound is a reporting convention
chosen for this table, not a quantity the study was powered for.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.statistics import delong_roc_variance, paired_bootstrap

CURATED = ROOT / "data/processed/herg_karim.csv"
SPLITS = ROOT / "data/splits/herg_karim_scaffold.json"
PROTOCOL = (
    ROOT / "results/smiles_bert_hybrid/frozen_test_protocol/FROZEN_TEST_PROTOCOL.json"
)
FINAL_TEST = ROOT / "results/smiles_bert_hybrid/final_test"
CLASSICAL_PREDICTIONS = FINAL_TEST / "TEST_PREDICTIONS_classical.csv"
QUANTUM_PREDICTIONS = FINAL_TEST / "TEST_PREDICTIONS_quantum.csv"
FINGERPRINT_INPUTS = ROOT / "results/reports/herg_karim/advanced_analysis_inputs.csv"
SELECTION = ROOT / "results/smiles_bert_hybrid/SMILES_BERT_MODEL_SELECTION.json"

OUTPUT_DIR = FINAL_TEST / "statistics"
COMPARISONS = OUTPUT_DIR / "TEST_PAIRED_COMPARISONS.csv"
FAMILY_SUMMARY = OUTPUT_DIR / "TEST_PAIRED_FAMILY_SUMMARY.csv"
MANIFEST = OUTPUT_DIR / "TEST_PAIRED_STATISTICS_MANIFEST.json"

SPLIT_NAME = "scaffold_r0"
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 0
#: A difference smaller than this is treated as practically equivalent.
EQUIVALENCE_BOUND = 0.01
#: The Wilcoxon group test needs at least this many qualifying groups.
MIN_QUALIFYING_GROUPS = 5
#: Training-side out-of-fold predictions. The classical endpoint of every matched
#: comparison is chosen from these, so no test number can influence which
#: classical model a quantum model is compared against.
CLASSICAL_OOF = ROOT / "results/smiles_bert_hybrid/predictions/classical_oof_predictions_full.csv"


def auroc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, probabilities))


def load_partition() -> dict[str, Any]:
    """The frozen test partition, with the scaffold groups as the resampling unit."""
    frame = pd.read_csv(CURATED)
    split = json.loads(SPLITS.read_text(encoding="utf-8"))[SPLIT_NAME]
    test_rows = np.asarray(split["test"], dtype=np.int64)
    mol_ids = np.asarray([f"herg_karim_{int(row):06d}" for row in test_rows])
    labels = frame["label"].to_numpy()[test_rows].astype(np.int8)
    scaffolds = (
        frame["scaffold"].fillna("__acyclic__").astype(str).to_numpy()[test_rows]
    )
    return {
        "mol_ids": mol_ids,
        "labels": labels,
        "scaffolds": scaffolds,
        "n": int(len(test_rows)),
        "n_positive": int(labels.sum()),
        "n_negative": int(len(labels) - labels.sum()),
        "n_groups": int(len(np.unique(scaffolds))),
    }


def _check_alignment(group: pd.DataFrame, partition: dict[str, Any], name: str) -> None:
    if len(group) != partition["n"]:
        raise RuntimeError(f"{name}: {len(group)} rows, expected {partition['n']}")
    if not np.array_equal(group["mol_id"].to_numpy().astype(str), partition["mol_ids"]):
        raise RuntimeError(f"{name}: molecule IDs differ from the frozen partition")
    if not np.array_equal(
        group["y_true"].to_numpy().astype(np.int8), partition["labels"]
    ):
        raise RuntimeError(f"{name}: labels differ from the frozen partition")


def load_models(partition: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every model in all three arms, keyed by a stable identifier."""
    models: dict[str, dict[str, Any]] = {}

    classical = pd.read_csv(CLASSICAL_PREDICTIONS)
    for (representation, model), group in classical.groupby(
        ["representation", "model"], sort=True
    ):
        group = group.sort_values("mol_id")
        key = f"classical|{representation}|{model}"
        _check_alignment(group, partition, key)
        models[key] = {
            "arm": "smiles_bert_classical",
            "representation": str(representation),
            "model": str(model),
            "readout": "",
            "seed": int(group["seed"].iloc[0]),
            "probabilities": group["p_pred"].to_numpy(dtype=np.float64),
        }

    quantum = pd.read_csv(QUANTUM_PREDICTIONS)
    for (representation, readout, seed), group in quantum.groupby(
        ["representation", "readout", "seed"], sort=True
    ):
        group = group.sort_values("mol_id")
        key = f"quantum|{representation}|{readout}|{int(seed)}"
        _check_alignment(group, partition, key)
        models[key] = {
            "arm": "smiles_bert_quantum",
            "representation": str(representation),
            "model": str(group["model"].iloc[0]),
            "readout": str(readout),
            "seed": int(seed),
            "probabilities": group["p_pred"].to_numpy(dtype=np.float64),
        }

    fingerprint = pd.read_csv(FINGERPRINT_INPUTS)
    fingerprint = fingerprint[
        (fingerprint["experiment"] == "full")
        & (fingerprint["split"] == SPLIT_NAME)
        & (fingerprint["evaluation_partition"] == "official_frozen_test")
    ]
    for model_name, group in fingerprint.groupby("model", sort=True):
        group = group.sort_values("mol_id")
        key = f"fingerprint|{model_name}"
        _check_alignment(group, partition, key)
        models[key] = {
            "arm": "fingerprint",
            "representation": str(model_name).split("_", 1)[-1],
            "model": str(model_name),
            "readout": "",
            "seed": 0,
            "probabilities": group["p_pred"].to_numpy(dtype=np.float64),
        }

    return models


def load_training_oof() -> dict[str, dict[str, float]]:
    """Pooled training-side out-of-fold AUROC per classical model.

    Computed from the stored out-of-fold predictions rather than hard-coded, so
    the endpoint choice is reproducible and demonstrably independent of the
    test partition.
    """
    from sklearn.metrics import roc_auc_score

    frame = pd.read_csv(CLASSICAL_OOF)
    scores: dict[str, dict[str, float]] = {}
    for (representation, model), group in frame.groupby(
        ["representation", "model"], sort=True
    ):
        labels = group["y_true"].to_numpy().astype(np.int8)
        probabilities = group["p_pred"].to_numpy(dtype=np.float64)
        if len(np.unique(labels)) < 2:
            continue
        scores.setdefault(str(representation), {})[str(model)] = float(
            roc_auc_score(labels, probabilities)
        )
    return scores


def best_classical_for(representation: str, oof_scores: dict[str, dict[str, float]]) -> str:
    """The classical endpoint, chosen on training-side OOF AUROC only."""
    scores = oof_scores[representation]
    name = max(scores, key=lambda key: scores[key])
    return f"classical|{representation}|{name}"


def build_comparisons(
    models: dict[str, dict[str, Any]], oof_scores: dict[str, dict[str, float]]
) -> list[dict[str, Any]]:
    """The declared families of comparison."""
    comparisons: list[dict[str, Any]] = []

    quantum_primary = "quantum|smiles_bert_anova_4d|sigmoid|20261203"
    quantum_primary_8d = "quantum|smiles_bert_anova_8d|sigmoid|20261203"
    classical_768 = best_classical_for("smiles_bert_cls_768d", oof_scores)

    # --- primary matched -------------------------------------------------
    for representation, quantum_key in (
        ("smiles_bert_anova_4d", quantum_primary),
        ("smiles_bert_anova_8d", quantum_primary_8d),
    ):
        classical_key = best_classical_for(representation, oof_scores)
        comparisons.append(
            {
                "family": "primary_matched",
                "matched": True,
                "matched_reason": (
                    f"Both arms consume the identical {representation} matrix and "
                    "the identical training-fitted projection."
                ),
                "model_a": classical_key,
                "model_b": quantum_key,
                "endpoint_selection": (
                    "Both endpoints chosen on training-side out-of-fold AUROC. "
                    "No test number participated."
                ),
            }
        )

    # --- secondary matched ----------------------------------------------
    for representation in ("smiles_bert_anova_4d", "smiles_bert_anova_8d"):
        classical_key = best_classical_for(representation, oof_scores)
        for key in sorted(models):
            if not key.startswith("quantum|"):
                continue
            if models[key]["representation"] != representation:
                continue
            comparisons.append(
                {
                    "family": "secondary_matched",
                    "matched": True,
                    "matched_reason": (
                        f"Both arms consume the identical {representation} matrix."
                    ),
                    "model_a": classical_key,
                    "model_b": key,
                    "endpoint_selection": (
                        "Classical endpoint chosen on training-side OOF AUROC; "
                        "every quantum configuration is reported, none is dropped."
                    ),
                }
            )

    # --- all classical baselines on the matched representation -------------
    # The training-side endpoint choice is a close call on anova_4d (0.6622 for
    # logistic_regression against 0.6611 for mlp), so the pre-registered quantum
    # primary is also compared against *every* classical estimator on the same
    # representation. A reader who distrusts the endpoint choice can see the
    # whole panel instead of one selected row.
    for representation, quantum_key in (
        ("smiles_bert_anova_4d", quantum_primary),
        ("smiles_bert_anova_8d", quantum_primary_8d),
    ):
        for key in sorted(models):
            if not key.startswith("classical|"):
                continue
            if models[key]["representation"] != representation:
                continue
            comparisons.append(
                {
                    "family": "all_classical_baselines",
                    "matched": True,
                    "matched_reason": (
                        f"Both arms consume the identical {representation} matrix. "
                        "Every classical estimator on this representation is "
                        "reported, so the conclusion does not depend on which "
                        "baseline was selected."
                    ),
                    "model_a": key,
                    "model_b": quantum_key,
                    "endpoint_selection": (
                        "The quantum endpoint is the pre-registered primary; the "
                        "classical endpoint is enumerated exhaustively rather "
                        "than selected."
                    ),
                }
            )

    # --- unmatched reference --------------------------------------------
    for quantum_key in (quantum_primary, quantum_primary_8d):
        comparisons.append(
            {
                "family": "unmatched_reference",
                "matched": False,
                "matched_reason": (
                    "The classical endpoint consumes 768-dimensional CLS "
                    "embeddings; the quantum endpoint consumes a 4- or "
                    "8-dimensional ANOVA reduction of the same embeddings. The "
                    "feature dimension differs by a factor of 96 to 192, so this "
                    "is a reference point, not a matched comparison."
                ),
                "model_a": classical_768,
                "model_b": quantum_key,
                "endpoint_selection": (
                    "Both endpoints are the pre-registered primaries recorded in "
                    "the frozen protocol."
                ),
            }
        )

    # --- fingerprint vs SMILES-BERT --------------------------------------
    for key in sorted(models):
        if not key.startswith("fingerprint|"):
            continue
        comparisons.append(
            {
                "family": "fingerprint_vs_smiles_bert",
                "matched": False,
                "matched_reason": (
                    "A molecular fingerprint is a different feature space from a "
                    "SMILES-BERT embedding, not a different estimator on the same "
                    "one. The comparison is informative about absolute "
                    "performance, not about the representation being controlled."
                ),
                "model_a": classical_768,
                "model_b": key,
                "endpoint_selection": (
                    "The SMILES-BERT endpoint is the pre-registered classical "
                    "primary; every fingerprint model is reported."
                ),
            }
        )

    return comparisons


def run_comparison(
    comparison: dict[str, Any],
    models: dict[str, dict[str, Any]],
    partition: dict[str, Any],
    replicates: int,
) -> dict[str, Any]:
    """One paired comparison: DeLong, scaffold bootstrap and group Wilcoxon."""
    labels = partition["labels"]
    groups = partition["scaffolds"]
    a = models[comparison["model_a"]]
    b = models[comparison["model_b"]]
    probabilities_a = a["probabilities"]
    probabilities_b = b["probabilities"]

    auc_a, auc_b, delong_p = delong_roc_variance(labels, probabilities_a, probabilities_b)
    bootstrap = paired_bootstrap(
        labels,
        probabilities_a,
        probabilities_b,
        auroc,
        groups=groups,
        replicates=replicates,
        seed=BOOTSTRAP_SEED,
    )

    # The same paired bootstrap for AUPRC, so a difference in the primary
    # metric can be read against a difference in the secondary one.
    from sklearn.metrics import average_precision_score

    def auprc(y: np.ndarray, p: np.ndarray) -> float:
        return float(average_precision_score(y, p))

    auprc_bootstrap = paired_bootstrap(
        labels,
        probabilities_a,
        probabilities_b,
        auprc,
        groups=groups,
        replicates=replicates,
        seed=BOOTSTRAP_SEED,
    )

    interval = (
        float(bootstrap.confidence_low),
        float(bootstrap.confidence_high),
    )
    if (
        np.isfinite(delong_p)
        and delong_p < 0.05
        and (interval[0] > 0.0 or interval[1] < 0.0)
    ):
        classification = "significant"
    elif np.isfinite(interval[0]) and interval[0] >= -EQUIVALENCE_BOUND and interval[1] <= EQUIVALENCE_BOUND:
        classification = "practically_equivalent"
    else:
        classification = "inconclusive"

    return {
        "family": comparison["family"],
        "matched": bool(comparison["matched"]),
        "matched_reason": comparison["matched_reason"],
        "endpoint_selection": comparison["endpoint_selection"],
        "model_a": comparison["model_a"],
        "model_b": comparison["model_b"],
        "arm_a": a["arm"],
        "arm_b": b["arm"],
        "representation_a": a["representation"],
        "representation_b": b["representation"],
        "estimator_a": a["model"],
        "estimator_b": b["model"],
        "readout_a": a["readout"],
        "readout_b": b["readout"],
        "seed_a": a["seed"],
        "seed_b": b["seed"],
        "n_pairs": int(partition["n"]),
        "n_positive": int(partition["n_positive"]),
        "n_negative": int(partition["n_negative"]),
        "n_scaffold_groups": int(partition["n_groups"]),
        "auroc_a": float(auc_a),
        "auroc_b": float(auc_b),
        "auroc_difference_a_minus_b": float(auc_a - auc_b),
        "delong_p_value": float(delong_p),
        "bootstrap_mean_difference": float(bootstrap.mean_difference),
        "bootstrap_confidence_low": float(bootstrap.confidence_low),
        "bootstrap_confidence_high": float(bootstrap.confidence_high),
        "bootstrap_p_value": float(bootstrap.p_value),
        "group_aware_p_value": bootstrap.group_aware_p_value,
        "group_aware_test": "wilcoxon_signed_rank_over_scaffold_groups",
        "group_aware_qualifying_groups": int(bootstrap.group_count or 0),
        "group_aware_reported": bool(
            bootstrap.group_aware_p_value is not None
            and (bootstrap.group_count or 0) >= MIN_QUALIFYING_GROUPS
        ),
        "auprc_a": float(auprc(labels, probabilities_a)),
        "auprc_b": float(auprc(labels, probabilities_b)),
        "auprc_difference_a_minus_b": float(auprc_bootstrap.mean_difference),
        "auprc_confidence_low": float(auprc_bootstrap.confidence_low),
        "auprc_confidence_high": float(auprc_bootstrap.confidence_high),
        "bootstrap_replicates": int(replicates),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_units": "scaffold groups",
        "equivalence_bound": EQUIVALENCE_BOUND,
        "classification": classification,
        "note": (
            "A difference is positive when model A is better. The interval is "
            "the scaffold-grouped paired bootstrap, so it respects the scaffold "
            "dependence structure."
        ),
    }


def holm_bonferroni(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values, preserving the input order."""
    p_values = np.asarray(p_values, dtype=np.float64)
    n = len(p_values)
    order = np.argsort(p_values, kind="stable")
    adjusted = np.empty(n, dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, p_values[index] * (n - rank))
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def apply_correction(table: pd.DataFrame) -> pd.DataFrame:
    """Holm-Bonferroni within each family, never across families."""
    table = table.copy()
    table["delong_p_holm"] = np.nan
    table["bootstrap_p_holm"] = np.nan
    table["significant_after_holm"] = False
    for family, indices in table.groupby("family").groups.items():
        positions = np.asarray(list(indices), dtype=np.int64)
        delong = table.loc[positions, "delong_p_value"].to_numpy(dtype=np.float64)
        boot = table.loc[positions, "bootstrap_p_value"].to_numpy(dtype=np.float64)
        table.loc[positions, "delong_p_holm"] = holm_bonferroni(
            np.nan_to_num(delong, nan=1.0)
        )
        table.loc[positions, "bootstrap_p_holm"] = holm_bonferroni(
            np.nan_to_num(boot, nan=1.0)
        )
        table.loc[positions, "significant_after_holm"] = (
            (table.loc[positions, "delong_p_holm"] < 0.05)
            & (
                (table.loc[positions, "bootstrap_confidence_low"] > 0.0)
                | (table.loc[positions, "bootstrap_confidence_high"] < 0.0)
            )
        )
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    args = parser.parse_args()

    for path in (COMPARISONS, FAMILY_SUMMARY, MANIFEST):
        if path.exists():
            raise FileExistsError(
                f"{path.relative_to(ROOT)} already exists. The frozen protocol "
                "declares no_existing_file_is_overwritten."
            )

    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol["threshold_policy"]["primary"]["threshold"] != 0.50:
        raise RuntimeError("The frozen primary threshold is not the fixed 0.50")

    print("=== partition", flush=True)
    partition = load_partition()
    print(
        f"  {partition['n']} molecules "
        f"({partition['n_positive']} positive / {partition['n_negative']} negative), "
        f"{partition['n_groups']} scaffold groups",
        flush=True,
    )

    print("=== models", flush=True)
    models = load_models(partition)
    print(f"  {len(models)} models across three arms", flush=True)

    print("=== training-side endpoint selection", flush=True)
    oof_scores = load_training_oof()
    for representation in ("smiles_bert_cls_768d", "smiles_bert_anova_4d", "smiles_bert_anova_8d"):
        scores = oof_scores[representation]
        best = max(scores, key=lambda key: scores[key])
        print(
            f"  {representation:24s} best = {best:22s} "
            f"(pooled OOF AUROC {scores[best]:.6f})",
            flush=True,
        )

    comparisons = build_comparisons(models, oof_scores)
    print(f"  {len(comparisons)} declared comparisons", flush=True)
    for family in sorted({row["family"] for row in comparisons}):
        count = sum(1 for row in comparisons if row["family"] == family)
        print(f"    {family:28s} {count}", flush=True)

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index, comparison in enumerate(comparisons, start=1):
        row = run_comparison(
            comparison, models, partition, args.bootstrap_replicates
        )
        rows.append(row)
        print(
            f"  [{index}/{len(comparisons)}] {row['family']:26s} "
            f"{row['model_a'][:38]:38s} vs {row['model_b'][:38]:38s} "
            f"d={row['auroc_difference_a_minus_b']:+.4f} "
            f"p={row['delong_p_value']:.3e} "
            f"({time.perf_counter() - started:.0f}s)",
            flush=True,
        )

    table = apply_correction(pd.DataFrame(rows))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    temporary = COMPARISONS.with_suffix(".csv.tmp")
    table.to_csv(temporary, index=False)
    os.replace(temporary, COMPARISONS)
    print(f"\nWrote {COMPARISONS.relative_to(ROOT)} ({len(table)} rows)", flush=True)

    summary = (
        table.groupby(["family", "matched", "classification"], sort=True)
        .agg(
            n_comparisons=("model_a", "size"),
            mean_abs_difference=(
                "auroc_difference_a_minus_b",
                lambda values: float(np.mean(np.abs(values))),
            ),
            max_abs_difference=(
                "auroc_difference_a_minus_b",
                lambda values: float(np.max(np.abs(values))),
            ),
            n_significant_after_holm=("significant_after_holm", "sum"),
        )
        .reset_index()
    )
    temporary_summary = FAMILY_SUMMARY.with_suffix(".csv.tmp")
    summary.to_csv(temporary_summary, index=False)
    os.replace(temporary_summary, FAMILY_SUMMARY)
    print(f"Wrote {FAMILY_SUMMARY.relative_to(ROOT)} ({len(summary)} rows)", flush=True)

    counts = table["classification"].value_counts().to_dict()
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "written_by": "scripts/smiles_bert/19_paired_statistics.py",
        "split": SPLIT_NAME,
        "partition": "test",
        "n_test": int(partition["n"]),
        "n_positive": int(partition["n_positive"]),
        "n_negative": int(partition["n_negative"]),
        "n_scaffold_groups": int(partition["n_groups"]),
        "primary_metric": "auroc",
        "secondary_metric": "auprc",
        "statistics": {
            "delong": "DeLong's test on placement values, paired molecule-level",
            "bootstrap": "paired bootstrap resampling scaffold groups",
            "bootstrap_replicates": int(args.bootstrap_replicates),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_units": "scaffold groups",
            "group_aware": (
                "Wilcoxon signed-rank over per-scaffold-group differences, "
                f"reported only when at least {MIN_QUALIFYING_GROUPS} groups qualify"
            ),
            "multiple_comparison": (
                "Holm-Bonferroni within each family, never across families"
            ),
        },
        "families": {
            family: int(sum(1 for row in comparisons if row["family"] == family))
            for family in sorted({row["family"] for row in comparisons})
        },
        "endpoint_selection_training_oof": {
            representation: {
                "scores": scores,
                "selected": max(scores, key=lambda key: scores[key]),
            }
            for representation, scores in sorted(oof_scores.items())
            if representation
            in ("smiles_bert_cls_768d", "smiles_bert_anova_4d", "smiles_bert_anova_8d")
        },
        "endpoint_selection_note": (
            "The classical endpoint of every matched comparison is the model with "
            "the highest pooled training-side out-of-fold AUROC on that "
            "representation. No test number participates in that choice."
        ),
        "classification_counts": {key: int(value) for key, value in counts.items()},
        "equivalence_bound": EQUIVALENCE_BOUND,
        "equivalence_bound_note": (
            "The bound is a reporting convention for this table, not a quantity "
            "the study was powered for. Every raw interval is reported so a "
            "reader can apply a different bound."
        ),
        "matched_rule": (
            "A comparison is matched only when both arms consume the identical "
            "reduced matrix and the identical training-fitted projection. The "
            "unmatched comparisons are reported and labelled, never presented as "
            "matched."
        ),
        "stale_artefact": {
            "path": "results/publication_benchmark_v1/statistics/PAIRED_COMPARISONS.csv",
            "reused": False,
            "overwritten": False,
            "reason": (
                "All 15 of its rows record group_count == n_pairs and a null "
                "group_aware_p_value, so its bootstrap resampled molecules "
                "rather than scaffold groups, contrary to its own manifest."
            ),
        },
        "trained_here": False,
        "test_used_for_selection": False,
        "test_used_for_threshold": False,
        "committed_artefacts_modified": False,
        "quantum_advantage_claimed": False,
        "files_written": [
            str(COMPARISONS.relative_to(ROOT)),
            str(FAMILY_SUMMARY.relative_to(ROOT)),
            str(MANIFEST.relative_to(ROOT)),
        ],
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
