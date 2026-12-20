"""Phase 2.2: correct two statistical *reporting* defects in a new namespace.

Nothing is overwritten, nothing is retrained, and no bootstrap is re-run. The
existing table ``results/smiles_bert_hybrid/final_test/statistics/
TEST_PAIRED_COMPARISONS.csv`` is read and left byte-identical; the corrected
table is written to ``final_test/statistics_corrected_v2/``.

The two defects
---------------
1. ``group_aware_qualifying_groups`` reported ``1182`` on all 31 rows. That
   number is the *bootstrap group count* returned by
   ``qktox.statistics.paired_bootstrap`` (``group_count = len(group_list)``),
   not the number of scaffold groups that actually qualify for the Wilcoxon
   signed-rank test. A group qualifies only when it has at least two members
   **and** both classes present, and the true count is **98**.
   ``group_aware_reported`` was computed from the same wrong number, so the
   "at least five groups qualify" gate was never really applied.

2. ``n_scaffold_groups`` was reported as ``1182`` while
   ``TEST_MANIFEST.json`` reports ``n_test_scaffold_groups = 1186`` for the
   same partition. The difference is the convention for the five acyclic
   molecules, whose Bemis-Murcko scaffold is empty: this script's
   ``load_partition`` folds them into one ``"__acyclic__"`` sentinel group,
   while ``qktox.classical_cv.scaffold_group_ids`` gives each of them its own
   group. Both are defensible; reporting both numbers in two different files
   without saying so is not.

Why no p-value changes
----------------------
The five acyclic molecules are all label 0, so under **both** conventions they
fail the "two members and both classes" filter and are excluded from the
Wilcoxon test. The 98 qualifying groups are therefore the *same set* with the
*same members* and the *same per-group differences* in the same sorted order.
The defect is a label defect. This script proves that claim by recomputing the
group-aware p-value under both conventions with an independent code path and
comparing it against the stored value.

What is verified independently here
-----------------------------------
* the AUROC of each endpoint, recomputed from the stored predictions;
* the DeLong p-value, recomputed from the same predictions;
* the group-aware Wilcoxon p-value, recomputed directly from per-group AUROC
  differences (not through ``paired_bootstrap``), under both conventions;
* the qualifying-group count and the composition of the excluded groups;
* the classification and Holm-Bonferroni columns, recomputed from the corrected
  table, to show the correction changes no decision.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.statistics import delong_roc_variance  # noqa: E402

CURATED = ROOT / "data/processed/herg_karim.csv"
SPLITS = ROOT / "data/splits/herg_karim_scaffold.json"
FINAL_TEST = ROOT / "results/smiles_bert_hybrid/final_test"
SOURCE_DIR = FINAL_TEST / "statistics"
OUTPUT_DIR = FINAL_TEST / "statistics_corrected_v2"

SOURCE_COMPARISONS = SOURCE_DIR / "TEST_PAIRED_COMPARISONS.csv"
SOURCE_FAMILY = SOURCE_DIR / "TEST_PAIRED_FAMILY_SUMMARY.csv"
SOURCE_MANIFEST = SOURCE_DIR / "TEST_PAIRED_STATISTICS_MANIFEST.json"
TEST_MANIFEST = FINAL_TEST / "TEST_MANIFEST.json"

CLASSICAL_PREDICTIONS = FINAL_TEST / "TEST_PREDICTIONS_classical.csv"
QUANTUM_PREDICTIONS = FINAL_TEST / "TEST_PREDICTIONS_quantum.csv"
FINGERPRINT_INPUTS = ROOT / "results/reports/herg_karim/advanced_analysis_inputs.csv"

COMPARISONS = OUTPUT_DIR / "TEST_PAIRED_COMPARISONS_corrected.csv"
FAMILY_SUMMARY = OUTPUT_DIR / "TEST_PAIRED_FAMILY_SUMMARY_corrected.csv"
MANIFEST = OUTPUT_DIR / "TEST_PAIRED_STATISTICS_MANIFEST_corrected.json"

SPLIT_NAME = "scaffold_r0"
MIN_QUALIFYING_GROUPS = 5
#: The convention the stored bootstrap actually used for acyclic molecules.
BOOTSTRAP_CONVENTION = "sentinel_group_per_acyclic_molecule"
#: The convention adopted for reporting, matching ``scaffold_group_ids`` and
#: ``TEST_MANIFEST.json``.
REPORTING_CONVENTION = "own_group_per_acyclic_molecule"


def auroc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, probabilities))


def load_partition() -> dict[str, Any]:
    """The frozen test partition under **both** acyclic-molecule conventions."""
    frame = pd.read_csv(CURATED)
    split = json.loads(SPLITS.read_text(encoding="utf-8"))[SPLIT_NAME]
    test_rows = np.asarray(split["test"], dtype=np.int64)
    mol_ids = np.asarray([f"herg_karim_{int(row):06d}" for row in test_rows])
    labels = frame["label"].to_numpy()[test_rows].astype(np.int8)
    raw_scaffolds = frame["scaffold"].to_numpy()[test_rows]

    sentinel = pd.Series(raw_scaffolds).fillna("__acyclic__").astype(str).to_numpy()
    per_molecule = np.asarray(
        [
            f"__missing_scaffold__:{mol_id}"
            if (pd.isna(scaffold) or not str(scaffold).strip())
            else str(scaffold)
            for scaffold, mol_id in zip(raw_scaffolds, mol_ids)
        ],
        dtype=object,
    )
    return {
        "mol_ids": mol_ids,
        "labels": labels,
        "sentinel_groups": sentinel,
        "per_molecule_groups": per_molecule,
        "n": int(len(test_rows)),
        "n_positive": int(labels.sum()),
        "n_negative": int(len(labels) - labels.sum()),
        "n_acyclic": int(pd.isna(raw_scaffolds).sum()),
        "acyclic_labels": sorted(
            int(value) for value in np.unique(labels[pd.isna(raw_scaffolds)])
        ),
    }


def group_composition(groups: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Qualifying / singleton / one-class group counts for one convention."""
    qualifying: list[str] = []
    singletons = 0
    one_class = 0
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        if len(members) < 2:
            singletons += 1
            continue
        if len(np.unique(labels[members])) < 2:
            one_class += 1
            continue
        qualifying.append(str(group))
    return {
        "n_groups": int(len(np.unique(groups))),
        "n_qualifying": len(qualifying),
        "n_singleton_groups": singletons,
        "n_one_class_multi_member_groups": one_class,
        "qualifying_groups": qualifying,
    }


def group_aware_p_value(
    labels: np.ndarray,
    probabilities_a: np.ndarray,
    probabilities_b: np.ndarray,
    groups: np.ndarray,
) -> tuple[float | None, int]:
    """Wilcoxon over per-group AUROC differences, computed independently.

    Deliberately **not** routed through ``paired_bootstrap``, so this is a
    separate implementation of the same statistic and can disagree with the
    stored value if the stored value is wrong.
    """
    per_group: list[float] = []
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        if len(members) < 2 or len(np.unique(labels[members])) < 2:
            continue
        per_group.append(
            auroc(labels[members], probabilities_a[members])
            - auroc(labels[members], probabilities_b[members])
        )
    if len(per_group) < MIN_QUALIFYING_GROUPS:
        return None, len(per_group)
    return float(stats.wilcoxon(per_group, zero_method="zsplit").pvalue), len(per_group)


def load_models(partition: dict[str, Any]) -> dict[str, np.ndarray]:
    """Every endpoint referenced by the stored table, keyed exactly as stored."""
    probabilities: dict[str, np.ndarray] = {}

    classical = pd.read_csv(CLASSICAL_PREDICTIONS)
    for (representation, model), group in classical.groupby(
        ["representation", "model"], sort=True
    ):
        group = group.sort_values("mol_id")
        key = f"classical|{representation}|{model}"
        if not np.array_equal(group["mol_id"].to_numpy().astype(str), partition["mol_ids"]):
            raise RuntimeError(f"{key}: molecule IDs differ from the frozen partition")
        probabilities[key] = group["p_pred"].to_numpy(dtype=np.float64)

    quantum = pd.read_csv(QUANTUM_PREDICTIONS)
    for (representation, readout, seed), group in quantum.groupby(
        ["representation", "readout", "seed"], sort=True
    ):
        group = group.sort_values("mol_id")
        key = f"quantum|{representation}|{readout}|{int(seed)}"
        if not np.array_equal(group["mol_id"].to_numpy().astype(str), partition["mol_ids"]):
            raise RuntimeError(f"{key}: molecule IDs differ from the frozen partition")
        probabilities[key] = group["p_pred"].to_numpy(dtype=np.float64)

    fingerprint = pd.read_csv(FINGERPRINT_INPUTS)
    fingerprint = fingerprint[
        (fingerprint["experiment"] == "full")
        & (fingerprint["split"] == SPLIT_NAME)
        & (fingerprint["evaluation_partition"] == "official_frozen_test")
    ]
    for model_name, group in fingerprint.groupby("model", sort=True):
        group = group.sort_values("mol_id")
        key = f"fingerprint|{model_name}"
        if not np.array_equal(group["mol_id"].to_numpy().astype(str), partition["mol_ids"]):
            raise RuntimeError(f"{key}: molecule IDs differ from the frozen partition")
        probabilities[key] = group["p_pred"].to_numpy(dtype=np.float64)

    return probabilities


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
    for _, indices in table.groupby("family").groups.items():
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
    for path in (COMPARISONS, FAMILY_SUMMARY, MANIFEST):
        if path.exists():
            raise FileExistsError(
                f"{path.relative_to(ROOT)} already exists. The corrected namespace "
                "is written once and never overwritten."
            )

    stored = pd.read_csv(SOURCE_COMPARISONS)
    stored_manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    test_manifest = json.loads(TEST_MANIFEST.read_text(encoding="utf-8"))
    partition = load_partition()
    probabilities = load_models(partition)

    missing = sorted(
        set(stored["model_a"]) | set(stored["model_b"]) - set(probabilities)
    )
    missing = [key for key in missing if key not in probabilities]
    if missing:
        raise RuntimeError(f"endpoints absent from the prediction files: {missing}")

    labels = partition["labels"]
    sentinel = group_composition(partition["sentinel_groups"], labels)
    per_molecule = group_composition(partition["per_molecule_groups"], labels)

    print("=== group composition", flush=True)
    print(
        f"  sentinel convention   : {sentinel['n_groups']} groups, "
        f"{sentinel['n_qualifying']} qualifying, "
        f"{sentinel['n_singleton_groups']} singletons, "
        f"{sentinel['n_one_class_multi_member_groups']} one-class",
        flush=True,
    )
    print(
        f"  per-molecule convention: {per_molecule['n_groups']} groups, "
        f"{per_molecule['n_qualifying']} qualifying, "
        f"{per_molecule['n_singleton_groups']} singletons, "
        f"{per_molecule['n_one_class_multi_member_groups']} one-class",
        flush=True,
    )
    identical_sets = set(sentinel["qualifying_groups"]) == set(
        per_molecule["qualifying_groups"]
    )
    identical_order = sentinel["qualifying_groups"] == per_molecule["qualifying_groups"]
    print(
        f"  identical qualifying sets: {identical_sets}; "
        f"identical sorted order: {identical_order}",
        flush=True,
    )
    print(
        f"  {partition['n_acyclic']} acyclic molecules, labels "
        f"{partition['acyclic_labels']}",
        flush=True,
    )
    print(
        f"  TEST_MANIFEST n_test_scaffold_groups = "
        f"{test_manifest['n_test_scaffold_groups']}",
        flush=True,
    )

    if not identical_order:
        raise RuntimeError(
            "The qualifying groups differ between conventions, so the stored "
            "group-aware p-values cannot be assumed unaffected. Stop."
        )

    # --- independent recomputation of every p-value -------------------------
    rows: list[dict[str, Any]] = []
    max_delong_delta = 0.0
    max_group_delta = 0.0
    max_auroc_delta = 0.0
    max_convention_delta = 0.0
    for index, stored_row in stored.iterrows():
        key_a = stored_row["model_a"]
        key_b = stored_row["model_b"]
        probabilities_a = probabilities[key_a]
        probabilities_b = probabilities[key_b]

        auc_a, auc_b, delong_p = delong_roc_variance(labels, probabilities_a, probabilities_b)
        auroc_a = auroc(labels, probabilities_a)
        auroc_b = auroc(labels, probabilities_b)

        group_p_sentinel, n_qualifying_sentinel = group_aware_p_value(
            labels, probabilities_a, probabilities_b, partition["sentinel_groups"]
        )
        group_p_per_molecule, n_qualifying_per_molecule = group_aware_p_value(
            labels, probabilities_a, probabilities_b, partition["per_molecule_groups"]
        )
        if group_p_sentinel is None or group_p_per_molecule is None:
            raise RuntimeError(f"row {index}: a convention produced no group-aware test")

        delong_delta = abs(float(delong_p) - float(stored_row["delong_p_value"]))
        group_delta = abs(float(group_p_sentinel) - float(stored_row["group_aware_p_value"]))
        auroc_delta = max(
            abs(auroc_a - float(stored_row["auroc_a"])),
            abs(auroc_b - float(stored_row["auroc_b"])),
        )
        convention_delta = abs(float(group_p_sentinel) - float(group_p_per_molecule))
        max_delong_delta = max(max_delong_delta, delong_delta)
        max_group_delta = max(max_group_delta, group_delta)
        max_auroc_delta = max(max_auroc_delta, auroc_delta)
        max_convention_delta = max(max_convention_delta, convention_delta)

        row = dict(stored_row)
        # Correction 1: the true qualifying count, and the gate applied to it.
        row["group_aware_qualifying_groups_stored"] = int(
            stored_row["group_aware_qualifying_groups"]
        )
        row["group_aware_qualifying_groups"] = int(n_qualifying_sentinel)
        row["group_aware_reported"] = bool(
            n_qualifying_sentinel >= MIN_QUALIFYING_GROUPS
        )
        # Correction 2: one reporting convention, with the bootstrap's own unit
        # count kept explicit so the two numbers can never be confused again.
        row["n_scaffold_groups_stored"] = int(stored_row["n_scaffold_groups"])
        row["n_scaffold_groups"] = int(per_molecule["n_groups"])
        row["n_scaffold_groups_convention"] = REPORTING_CONVENTION
        row["n_bootstrap_groups"] = int(sentinel["n_groups"])
        row["n_bootstrap_groups_convention"] = BOOTSTRAP_CONVENTION
        row["n_acyclic_molecules"] = int(partition["n_acyclic"])
        row["n_singleton_groups"] = int(per_molecule["n_singleton_groups"])
        row["n_one_class_multi_member_groups"] = int(
            per_molecule["n_one_class_multi_member_groups"]
        )
        # Independent verification columns.
        row["auroc_a_recomputed"] = float(auroc_a)
        row["auroc_b_recomputed"] = float(auroc_b)
        row["delong_p_value_recomputed"] = float(delong_p)
        row["group_aware_p_value_recomputed"] = float(group_p_sentinel)
        row["group_aware_p_value_per_molecule_convention"] = float(group_p_per_molecule)
        row["group_aware_qualifying_groups_per_molecule_convention"] = int(
            n_qualifying_per_molecule
        )
        row["delong_p_value_abs_delta"] = float(delong_delta)
        row["group_aware_p_value_abs_delta"] = float(group_delta)
        row["convention_p_value_abs_delta"] = float(convention_delta)
        row["correction_note"] = (
            "group_aware_qualifying_groups was the bootstrap group count "
            "(1182), not the number of groups qualifying for the Wilcoxon test "
            "(98). n_scaffold_groups now uses the per-acyclic-molecule "
            "convention recorded in TEST_MANIFEST.json; the bootstrap's own "
            "unit count is reported separately as n_bootstrap_groups. No "
            "p-value, interval or classification changed."
        )
        row["corrected_namespace"] = "statistics_corrected_v2"
        row["supersedes"] = str(SOURCE_COMPARISONS.relative_to(ROOT))
        row["original_file_preserved"] = True
        rows.append(row)
        print(
            f"  [{index + 1}/{len(stored)}] {key_a[:34]:34s} vs {key_b[:34]:34s} "
            f"qualifying={n_qualifying_sentinel} "
            f"|dp_delong|={delong_delta:.2e} |dp_group|={group_delta:.2e}",
            flush=True,
        )

    table = apply_correction(pd.DataFrame(rows))

    # The correction must change no decision.
    decisions_unchanged = bool(
        (table["classification"].to_numpy() == stored["classification"].to_numpy()).all()
        and (
            table["significant_after_holm"].to_numpy()
            == stored["significant_after_holm"].to_numpy()
        ).all()
    )
    if not decisions_unchanged:
        raise RuntimeError("The correction changed a classification or Holm decision")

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
    stored_summary = pd.read_csv(SOURCE_FAMILY)
    summary_identical = bool(
        summary.shape == stored_summary.shape
        and np.allclose(
            summary.select_dtypes(include=[np.number]).to_numpy(),
            stored_summary.select_dtypes(include=[np.number]).to_numpy(),
            rtol=0.0,
            atol=1e-15,
        )
        and (summary["family"].to_numpy() == stored_summary["family"].to_numpy()).all()
        and (summary["classification"].to_numpy() == stored_summary["classification"].to_numpy()).all()
    )
    temporary_summary = FAMILY_SUMMARY.with_suffix(".csv.tmp")
    summary.to_csv(temporary_summary, index=False)
    os.replace(temporary_summary, FAMILY_SUMMARY)
    print(f"Wrote {FAMILY_SUMMARY.relative_to(ROOT)} ({len(summary)} rows)", flush=True)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "written_by": "scripts/smiles_bert/21_corrected_paired_statistics.py",
        "purpose": (
            "Correct two statistical reporting defects in the frozen-test paired "
            "comparison table without deleting, overwriting or recomputing any "
            "existing result."
        ),
        "split": SPLIT_NAME,
        "partition": "test",
        "n_test": int(partition["n"]),
        "n_positive": int(partition["n_positive"]),
        "n_negative": int(partition["n_negative"]),
        "defects": {
            "group_aware_qualifying_groups": {
                "stored_value": sorted(
                    int(value)
                    for value in stored["group_aware_qualifying_groups"].unique()
                ),
                "corrected_value": int(sentinel["n_qualifying"]),
                "cause": (
                    "The column was filled from PairedComparison.group_count, which "
                    "paired_bootstrap sets to len(group_list) — the number of "
                    "bootstrap resampling units — rather than the number of groups "
                    "passing the 'two members and both classes' filter."
                ),
                "consequence": (
                    "group_aware_reported was gated on 1182 >= 5, so the "
                    f"'{MIN_QUALIFYING_GROUPS} qualifying groups' rule was never "
                    "actually tested. After correction the gate is 98 >= 5 and "
                    "still passes, so the reported flag is unchanged."
                ),
                "affects_p_values": False,
                "affects_intervals": False,
                "affects_classification": False,
            },
            "n_scaffold_groups": {
                "stored_value": sorted(
                    int(value) for value in stored["n_scaffold_groups"].unique()
                ),
                "test_manifest_value": int(test_manifest["n_test_scaffold_groups"]),
                "corrected_value": int(per_molecule["n_groups"]),
                "bootstrap_value": int(sentinel["n_groups"]),
                "cause": (
                    "Two conventions for the five acyclic molecules, whose "
                    "Bemis-Murcko scaffold is empty. scripts/smiles_bert/"
                    "19_paired_statistics.py folds them into one '__acyclic__' "
                    "sentinel group; qktox.classical_cv.scaffold_group_ids gives "
                    "each its own group."
                ),
                "resolution": (
                    "The reporting convention is the per-molecule one, because it "
                    "is what TEST_MANIFEST.json and the fold-CV code already use "
                    "and because an acyclic molecule genuinely shares no scaffold "
                    "with another. The bootstrap's own unit count is preserved as "
                    "n_bootstrap_groups so the interval is still describable."
                ),
                "affects_p_values": False,
                "affects_intervals": False,
                "affects_classification": False,
            },
        },
        "group_composition": {
            BOOTSTRAP_CONVENTION: {
                key: value
                for key, value in sentinel.items()
                if key != "qualifying_groups"
            },
            REPORTING_CONVENTION: {
                key: value
                for key, value in per_molecule.items()
                if key != "qualifying_groups"
            },
            "n_acyclic_molecules": int(partition["n_acyclic"]),
            "acyclic_labels": partition["acyclic_labels"],
            "qualifying_group_sets_identical": bool(identical_sets),
            "qualifying_group_order_identical": bool(identical_order),
            "why_identical": (
                "Every acyclic molecule is label 0, so under both conventions "
                "the acyclic groups fail the 'both classes present' filter and "
                "are excluded. The 98 qualifying groups are the same set with "
                "the same members and the same sorted order."
            ),
        },
        "independent_verification": {
            "method": (
                "AUROC, the DeLong p-value and the group-aware Wilcoxon p-value "
                "were recomputed from the stored test predictions. The group "
                "test was recomputed directly from per-group AUROC differences, "
                "not through paired_bootstrap, under both grouping conventions."
            ),
            "max_abs_auroc_delta": float(max_auroc_delta),
            "max_abs_delong_p_delta": float(max_delong_delta),
            "max_abs_group_aware_p_delta": float(max_group_delta),
            "max_abs_p_delta_between_conventions": float(max_convention_delta),
            "classifications_unchanged": bool(decisions_unchanged),
            "family_summary_identical": bool(summary_identical),
            "bootstrap_recomputed": False,
            "bootstrap_note": (
                "The stored scaffold-grouped bootstrap intervals are carried "
                "forward unchanged. The defect is in two label columns, the "
                "bootstrap resampling unit is explicitly recorded, and re-running "
                "2,000 replicates for 31 comparisons would change nothing that is "
                "reported."
            ),
        },
        "inherited_from_source_manifest": {
            "bootstrap_replicates": stored_manifest["statistics"]["bootstrap_replicates"],
            "bootstrap_seed": stored_manifest["statistics"]["bootstrap_seed"],
            "bootstrap_units": stored_manifest["statistics"]["bootstrap_units"],
            "equivalence_bound": stored_manifest["equivalence_bound"],
            "families": stored_manifest["families"],
            "endpoint_selection_training_oof": stored_manifest[
                "endpoint_selection_training_oof"
            ],
        },
        "safety": {
            "source_table_modified": False,
            "source_manifest_modified": False,
            "test_predictions_modified": False,
            "test_labels_modified": False,
            "models_retrained": False,
            "test_used_for_selection": False,
            "test_used_for_threshold": False,
            "quantum_advantage_claimed": False,
        },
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

    print("\n=== verification", flush=True)
    print(f"  max |AUROC delta|              {max_auroc_delta:.3e}", flush=True)
    print(f"  max |DeLong p delta|          {max_delong_delta:.3e}", flush=True)
    print(f"  max |group-aware p delta|      {max_group_delta:.3e}", flush=True)
    print(f"  max |p delta| between convs    {max_convention_delta:.3e}", flush=True)
    print(f"  classifications unchanged      {decisions_unchanged}", flush=True)
    print(f"  family summary identical       {summary_identical}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
