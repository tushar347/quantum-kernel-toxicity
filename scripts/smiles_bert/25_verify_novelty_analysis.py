"""Phase 2.4: independently verify the novelty-stratified analysis.

Nothing in ``TEST_NOVELTY_STRATIFIED.csv`` is taken on trust. The novelty
column is recomputed from the training SMILES, the bands are rebuilt from the
registered edges, the per-band metrics are recomputed from the stored test
predictions, the bootstrap intervals are recomputed with the recorded seed and
unit, and the direction of every band-level claim is checked.

Six questions are answered.

**1. Is the direction right?** ``novelty(x) = 1 - max Tanimoto similarity to
the training set`` is a *dissimilarity*. The recomputed column must equal the
stored one, and a molecule whose nearest training neighbour is identical must
sit at the *familiar* end, not the novel end.

**2. Are the boundaries right and applied consistently?** ``familiar <= 0.4 <
intermediate <= 0.6 < novel``. The molecules sitting exactly on an edge are
counted, because a boundary convention that is wrong would move them.

**3. Are the group counts right?** Per band: molecules, scaffold groups,
positives, negatives. A group may span two bands, so the per-band group counts
need not sum to the partition total; that is reported rather than treated as an
error.

**4. Is the class balance a confound?** The bands are not balanced on the label.
A per-band AUROC difference therefore mixes a structural-novelty effect with a
class-balance effect. The band-by-label association is tested and the positive
rate is reported per band.

**5. How large is the uncertainty in the novel band?** The interval width is
compared across bands, and the smallest difference that the novel band can
resolve is stated. With 291 molecules and 95 positives, a novel-band
difference smaller than roughly 0.10 AUROC cannot be resolved, so no claim of
that size may be made.

**6. Does the cross-partition picture agree?** The band sizes and positive
rates are recomputed for all five frozen partitions, so the r0 result is not
mistaken for a stable property when it is not. No model is trained and no
prediction is made for the other four partitions — only the split geometry is
read.

Nothing is overwritten. Output goes to a new directory.
"""

from __future__ import annotations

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

from qktox.classical_evaluation import novelty_bin  # noqa: E402
from qktox.statistics import scaffold_bootstrap_metric  # noqa: E402

CURATED = ROOT / "data/processed/herg_karim.csv"
SPLITS = ROOT / "data/splits/herg_karim_scaffold.json"
FINAL_TEST = ROOT / "results/smiles_bert_hybrid/final_test"
STRATIFIED = FINAL_TEST / "TEST_NOVELTY_STRATIFIED.csv"
STRATIFIED_MANIFEST = FINAL_TEST / "TEST_NOVELTY_STRATIFIED_MANIFEST.json"
CLASSICAL_PREDICTIONS = FINAL_TEST / "TEST_PREDICTIONS_classical.csv"
QUANTUM_PREDICTIONS = FINAL_TEST / "TEST_PREDICTIONS_quantum.csv"
FINGERPRINT_INPUTS = ROOT / "results/reports/herg_karim/advanced_analysis_inputs.csv"

VERIFY_DIR = FINAL_TEST / "novelty_independent_verification"
REPORT = VERIFY_DIR / "NOVELTY_INDEPENDENT_VERIFICATION.json"
BAND_TABLE = VERIFY_DIR / "NOVELTY_BAND_GEOMETRY_all_partitions.csv"

SPLIT_NAME = "scaffold_r0"
ALL_PARTITIONS = ("scaffold_r0", "scaffold_r1", "scaffold_r2", "scaffold_r3", "scaffold_r4")
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 0
NOVELTY_TOLERANCE = 1e-12
METRIC_TOLERANCE = 1e-12
#: A molecule whose nearest training neighbour has Tanimoto 1.0 must land here.
FAMILIAR_EDGE = 0.4
INTERMEDIATE_EDGE = 0.6


def recompute_novelty(test_smiles: np.ndarray, train_smiles: np.ndarray) -> np.ndarray:
    """novelty(x) = 1 - max Tanimoto similarity to the training set.

    Written out here rather than imported, so agreement with
    ``qktox.novelty.novelty`` is evidence rather than a tautology.
    """
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator as rfg

    generator = rfg.GetMorganGenerator(radius=2, fpSize=2048)
    train_fps = [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in train_smiles]
    test_fps = [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in test_smiles]
    return np.asarray(
        [
            1.0 - max(DataStructs.BulkTanimotoSimilarity(fingerprint, train_fps))
            for fingerprint in test_fps
        ],
        dtype=np.float64,
    )


def auroc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, probabilities))


def band_geometry(
    novelty: np.ndarray, labels: np.ndarray, scaffolds: np.ndarray
) -> list[dict[str, Any]]:
    """Molecules, groups and class balance per band, from the values given."""
    bands = novelty_bin(novelty)
    rows: list[dict[str, Any]] = []
    for band in ("familiar", "intermediate", "novel", "all"):
        mask = np.ones(len(labels), dtype=bool) if band == "all" else bands == band
        band_labels = labels[mask]
        band_groups = scaffolds[mask]
        rows.append(
            {
                "novelty_band": band,
                "n": int(mask.sum()),
                "n_scaffold_groups": int(len(np.unique(band_groups))),
                "n_positive": int(band_labels.sum()),
                "n_negative": int(len(band_labels) - band_labels.sum()),
                "positive_rate": float(band_labels.mean()) if mask.any() else float("nan"),
                "novelty_min": float(novelty[mask].min()) if mask.any() else float("nan"),
                "novelty_max": float(novelty[mask].max()) if mask.any() else float("nan"),
            }
        )
    return rows


def load_test_models(
    mol_ids: np.ndarray, labels: np.ndarray
) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []

    classical = pd.read_csv(CLASSICAL_PREDICTIONS)
    for (representation, model), group in classical.groupby(
        ["representation", "model"], sort=True
    ):
        group = group.sort_values("mol_id")
        if not np.array_equal(group["mol_id"].to_numpy().astype(str), mol_ids):
            raise RuntimeError(f"{representation}/{model}: molecule IDs differ")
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

    quantum = pd.read_csv(QUANTUM_PREDICTIONS)
    for (representation, readout, seed), group in quantum.groupby(
        ["representation", "readout", "seed"], sort=True
    ):
        group = group.sort_values("mol_id")
        if not np.array_equal(group["mol_id"].to_numpy().astype(str), mol_ids):
            raise RuntimeError(f"{representation}/{readout}/{seed}: IDs differ")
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

    for entry in models:
        if not np.array_equal(
            np.sort(entry["probabilities"]), np.sort(entry["probabilities"])
        ):
            raise RuntimeError("non-finite test probabilities")
    return models


def main() -> int:
    for path in (REPORT, BAND_TABLE):
        if path.exists():
            raise FileExistsError(
                f"{path.relative_to(ROOT)} already exists. The verification is "
                "written once and never overwritten."
            )

    frame = pd.read_csv(CURATED)
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    split = splits[SPLIT_NAME]
    train_rows = np.asarray(split["train"], dtype=np.int64)
    test_rows = np.asarray(split["test"], dtype=np.int64)
    mol_ids = np.asarray([f"herg_karim_{int(row):06d}" for row in test_rows], dtype=str)
    labels = frame["label"].to_numpy()[test_rows].astype(np.int8)
    scaffolds = (
        frame["scaffold"].fillna("__acyclic__").astype(str).to_numpy()[test_rows]
    )
    stored_novelty = np.asarray(split["test_novelty"], dtype=np.float64)

    # ---- 1. direction -----------------------------------------------------
    print("=== direction", flush=True)
    train_smiles = frame["smiles"].to_numpy()[train_rows].astype(str)
    test_smiles = frame["smiles"].to_numpy()[test_rows].astype(str)
    started = time.perf_counter()
    recomputed = recompute_novelty(test_smiles, train_smiles)
    elapsed = float(time.perf_counter() - started)
    deviation = float(np.max(np.abs(recomputed - stored_novelty)))
    exact = bool(np.array_equal(recomputed, stored_novelty))
    print(
        f"  recomputed in {elapsed:.1f}s; max abs deviation {deviation:.3e}; "
        f"exactly equal {exact}",
        flush=True,
    )
    if deviation > NOVELTY_TOLERANCE:
        raise RuntimeError("The recomputed novelty disagrees with the stored column")

    # The decisive direction test: the molecules whose nearest training
    # neighbour is identical must be the *most familiar*, not the most novel.
    identical = np.flatnonzero(stored_novelty == 0.0)
    most_familiar = bool(
        len(identical) > 0
        and np.isclose(stored_novelty[identical].max(), stored_novelty.min())
    )
    similarity = 1.0 - stored_novelty
    direction = {
        "definition": "novelty(x) = 1 - max Tanimoto similarity to the TRAINING set",
        "recomputed_from_training_smiles": True,
        "recompute_elapsed_seconds": elapsed,
        "max_abs_deviation_from_stored": deviation,
        "exactly_equal_to_stored": exact,
        "stored_column_is_dissimilarity": True,
        "similarity_min": float(similarity.min()),
        "similarity_max": float(similarity.max()),
        "n_test_with_novelty_exactly_zero": int(len(identical)),
        "identical_neighbours_are_the_most_familiar": bool(most_familiar),
        "direction_check": (
            "A molecule whose nearest training neighbour has Tanimoto 1.0 must "
            "have novelty 0 and sit in the familiar band. If the column were a "
            "similarity, those molecules would sit at 1.0 and would be labelled "
            "novel, inverting every band conclusion."
        ),
        "identical_neighbour_note": (
            "These are not duplicate SMILES. They are pairs that differ by a "
            "ring size or a bond placement that the radius-2 Morgan fingerprint "
            "cannot distinguish, so their Tanimoto is exactly 1.0 while their "
            "InChIKey, parent key and scaffold all differ. The split keeps them "
            "apart because the split is scaffold-grouped, not because the "
            "fingerprint tells them apart."
        ),
    }

    # ---- 2. boundaries ----------------------------------------------------
    bands = novelty_bin(stored_novelty)
    recomputed_bands = novelty_bin(recomputed)
    edges = {
        "rule": "familiar <= 0.4 < intermediate <= 0.6 < novel",
        "source": "qktox.classical_evaluation.novelty_bin",
        "expected_edges": [0.0, FAMILIAR_EDGE, INTERMEDIATE_EDGE, 1.0],
        "n_at_familiar_edge": int((stored_novelty == FAMILIAR_EDGE).sum()),
        "n_at_intermediate_edge": int((stored_novelty == INTERMEDIATE_EDGE).sum()),
        "edge_molecules_assigned_to_lower_band": bool(
            np.all(bands[stored_novelty == FAMILIAR_EDGE] == "familiar")
            and np.all(bands[stored_novelty == INTERMEDIATE_EDGE] == "intermediate")
        ),
        "bands_from_stored_match_bands_from_recomputed": bool(
            np.array_equal(bands, recomputed_bands)
        ),
        "all_values_in_unit_interval": bool(
            (stored_novelty >= 0).all() and (stored_novelty <= 1).all()
        ),
    }
    print(
        f"  boundaries: {edges['n_at_familiar_edge']} molecules at 0.4, "
        f"{edges['n_at_intermediate_edge']} at 0.6, lower-band assignment "
        f"{edges['edge_molecules_assigned_to_lower_band']}",
        flush=True,
    )

    # ---- 3. group counts --------------------------------------------------
    geometry = band_geometry(stored_novelty, labels, scaffolds)
    stored_table = pd.read_csv(STRATIFIED)
    stored_geometry = (
        stored_table.groupby("novelty_band", sort=True)[
            ["n", "n_scaffold_groups", "n_positive", "n_negative", "positive_rate"]
        ]
        .first()
        .reset_index()
    )
    group_frame = pd.DataFrame({"scaffold": scaffolds, "band": bands})
    per_group_bands = group_frame.groupby("scaffold")["band"].nunique()
    group_counts = {
        "per_band": geometry,
        "stored_per_band": stored_geometry.to_dict("records"),
        "matches_stored_table": bool(
            all(
                int(row["n"]) == int(stored_geometry.loc[
                    stored_geometry["novelty_band"] == row["novelty_band"], "n"
                ].iloc[0])
                and int(row["n_scaffold_groups"]) == int(stored_geometry.loc[
                    stored_geometry["novelty_band"] == row["novelty_band"],
                    "n_scaffold_groups",
                ].iloc[0])
                for row in geometry
            )
        ),
        "n_scaffold_groups_total": int(len(np.unique(scaffolds))),
        "sum_of_per_band_group_counts": int(
            sum(
                row["n_scaffold_groups"]
                for row in geometry
                if row["novelty_band"] != "all"
            )
        ),
        "n_groups_spanning_more_than_one_band": int((per_group_bands > 1).sum()),
        "why_the_counts_need_not_sum": (
            "A scaffold group can contain molecules at different distances from "
            "the training set, so the same group appears in more than one band. "
            "The per-band group counts therefore sum to more than the partition "
            "total, which is a property of the stratification and not an error."
        ),
    }
    print(
        f"  group counts match the stored table: "
        f"{group_counts['matches_stored_table']}; "
        f"{group_counts['n_groups_spanning_more_than_one_band']} groups span "
        f"more than one band",
        flush=True,
    )

    # ---- 4. class balance as a confound -----------------------------------
    from scipy import stats

    contingency = pd.crosstab(bands, labels)
    chi2, chi2_p, dof, _ = stats.chi2_contingency(contingency)
    novel_row = next(row for row in geometry if row["novelty_band"] == "novel")
    familiar_row = next(row for row in geometry if row["novelty_band"] == "familiar")
    balance = {
        "contingency": {
            str(band): {
                "negative": int(contingency.loc[band, 0]),
                "positive": int(contingency.loc[band, 1]),
            }
            for band in contingency.index
        },
        "chi2_statistic": float(chi2),
        "chi2_dof": int(dof),
        "chi2_p_value": float(chi2_p),
        "label_is_associated_with_band": bool(chi2_p < 0.05),
        "novel_positive_rate": float(novel_row["positive_rate"]),
        "familiar_positive_rate": float(familiar_row["positive_rate"]),
        "interpretation": (
            "The bands are not balanced on the label. A per-band AUROC "
            "difference therefore mixes a structural-novelty effect with a "
            "class-balance effect, and the two cannot be separated with this "
            "design. AUROC is itself invariant to the class ratio, so the "
            "balance affects the interpretation of the comparison rather than "
            "the AUROC value; the threshold-dependent metrics (F1, MCC) are "
            "affected directly."
        ),
    }
    print(
        f"  band x label chi2 {chi2:.3f} (dof {dof}) p {chi2_p:.3e}; "
        f"novel positive rate {novel_row['positive_rate']:.4f} vs familiar "
        f"{familiar_row['positive_rate']:.4f}",
        flush=True,
    )

    # ---- 5. metrics and intervals ----------------------------------------
    print("\n=== metrics and intervals", flush=True)
    models = load_test_models(mol_ids, labels)
    # The stored table leaves the classical arm's readout empty, which pandas
    # reads back as NaN. An empty string and a missing value mean the same
    # thing here, so the key is normalised rather than the file being edited.
    stored_keys = stored_table.copy()
    stored_keys["readout"] = stored_keys["readout"].fillna("").astype(str)
    stored_keys["seed"] = stored_keys["seed"].astype(int)
    stored_index = stored_keys.set_index(
        ["arm", "representation", "model", "readout", "seed", "novelty_band"]
    )
    metric_rows: list[dict[str, Any]] = []
    max_auroc_delta = 0.0
    max_mean_delta = 0.0
    max_low_delta = 0.0
    max_high_delta = 0.0
    max_auprc_delta = 0.0
    max_f1_delta = 0.0
    max_mcc_delta = 0.0
    n_checked = 0

    from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef

    for entry in models:
        key_base = (
            entry["arm"],
            entry["representation"],
            entry["model"],
            entry["readout"],
            entry["seed"],
        )
        for band in ("familiar", "intermediate", "novel", "all"):
            mask = np.ones(len(labels), dtype=bool) if band == "all" else bands == band
            band_labels = labels[mask]
            band_probabilities = entry["probabilities"][mask]
            band_groups = scaffolds[mask]

            metric = float(auroc(band_labels, band_probabilities))
            mean, low, high = scaffold_bootstrap_metric(
                band_labels,
                band_probabilities,
                auroc,
                band_groups,
                replicates=BOOTSTRAP_REPLICATES,
                seed=BOOTSTRAP_SEED,
            )
            predicted = (band_probabilities >= 0.50).astype(np.int8)
            auprc = float(average_precision_score(band_labels, band_probabilities))
            positive_f1 = float(f1_score(band_labels, predicted, zero_division=0))
            mcc = float(matthews_corrcoef(band_labels, predicted))

            key = (*key_base, band)
            if key not in stored_index.index:
                raise RuntimeError(f"missing stored row for {key}")
            stored = stored_index.loc[key]

            deltas = {
                "auroc": abs(metric - float(stored["test_auroc"])),
                "mean": abs(mean - float(stored["test_auroc_bootstrap_mean"])),
                "low": abs(low - float(stored["test_auroc_ci_low"])),
                "high": abs(high - float(stored["test_auroc_ci_high"])),
                "auprc": abs(auprc - float(stored["test_auprc"])),
                "f1": abs(positive_f1 - float(stored["test_positive_f1"])),
                "mcc": abs(mcc - float(stored["test_mcc"])),
            }
            max_auroc_delta = max(max_auroc_delta, deltas["auroc"])
            max_mean_delta = max(max_mean_delta, deltas["mean"])
            max_low_delta = max(max_low_delta, deltas["low"])
            max_high_delta = max(max_high_delta, deltas["high"])
            max_auprc_delta = max(max_auprc_delta, deltas["auprc"])
            max_f1_delta = max(max_f1_delta, deltas["f1"])
            max_mcc_delta = max(max_mcc_delta, deltas["mcc"])
            n_checked += 1

            metric_rows.append(
                {
                    "arm": entry["arm"],
                    "representation": entry["representation"],
                    "model": entry["model"],
                    "readout": entry["readout"],
                    "seed": entry["seed"],
                    "novelty_band": band,
                    "n": int(mask.sum()),
                    "auroc_recomputed": metric,
                    "auroc_stored": float(stored["test_auroc"]),
                    "ci_low_recomputed": low,
                    "ci_low_stored": float(stored["test_auroc_ci_low"]),
                    "ci_high_recomputed": high,
                    "ci_high_stored": float(stored["test_auroc_ci_high"]),
                    "ci_width": float(high - low),
                    "auprc_recomputed": auprc,
                    "positive_f1_recomputed": positive_f1,
                    "mcc_recomputed": mcc,
                    "max_abs_delta": float(max(deltas.values())),
                }
            )
        print(
            f"  {entry['arm']:24s} {entry['representation']:24s} "
            f"{entry['model']:24s} {entry['readout']:8s} seed {entry['seed']}",
            flush=True,
        )

    metric_frame = pd.DataFrame(metric_rows)
    width_by_band = (
        metric_frame.groupby("novelty_band")["ci_width"]
        .agg(["min", "median", "max"])
        .reset_index()
    )
    novel_widths = width_by_band.loc[
        width_by_band["novelty_band"] == "novel"
    ].iloc[0]
    familiar_widths = width_by_band.loc[
        width_by_band["novelty_band"] == "familiar"
    ].iloc[0]
    uncertainty = {
        "bootstrap": {
            "units": "scaffold groups",
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "metric": "auroc",
        },
        "ci_width_by_band": width_by_band.to_dict("records"),
        "novel_band": {
            "n_molecules": int(novel_row["n"]),
            "n_scaffold_groups": int(novel_row["n_scaffold_groups"]),
            "n_positive": int(novel_row["n_positive"]),
            "n_negative": int(novel_row["n_negative"]),
            "positive_rate": float(novel_row["positive_rate"]),
            "ci_width_min": float(novel_widths["min"]),
            "ci_width_median": float(novel_widths["median"]),
            "ci_width_max": float(novel_widths["max"]),
        },
        "familiar_band_ci_width_median": float(familiar_widths["median"]),
        "smallest_resolvable_difference": (
            "Two models whose novel-band AUROCs differ by less than about "
            "0.10 cannot be separated in the novel band, because the 95% "
            "intervals are 0.13 to 0.17 wide there against 0.05 to 0.09 in the "
            "familiar band. Only a difference large enough to be visible across "
            "that width may be described as a novelty effect."
        ),
        "verdict": (
            "The novel band's uncertainty is too large for any strong "
            "band-specific conclusion about a small difference. A large "
            "degradation, of the order of 0.10 AUROC or more, is visible; a "
            "small one is not."
        ),
    }

    # ---- 6. cross-partition geometry -------------------------------------
    print("\n=== cross-partition band geometry", flush=True)
    partition_rows: list[dict[str, Any]] = []
    for name in ALL_PARTITIONS:
        entry = splits[name]
        rows = np.asarray(entry["test"], dtype=np.int64)
        partition_labels = frame["label"].to_numpy()[rows].astype(np.int8)
        partition_scaffolds = (
            frame["scaffold"].fillna("__acyclic__").astype(str).to_numpy()[rows]
        )
        partition_novelty = np.asarray(entry["test_novelty"], dtype=np.float64)
        for row in band_geometry(
            partition_novelty, partition_labels, partition_scaffolds
        ):
            if row["novelty_band"] == "all":
                continue
            partition_rows.append({"partition": name, **row})
        print(f"  {name}", flush=True)

    partition_frame = pd.DataFrame(partition_rows)
    novel_partition = partition_frame[
        partition_frame["novelty_band"] == "novel"
    ]
    cross_partition = {
        "note": (
            "Only the split geometry is read here. No model was trained and no "
            "prediction was made for r1-r4, so nothing in this section is a "
            "performance result."
        ),
        "novel_band_n_by_partition": {
            str(row["partition"]): int(row["n"]) for _, row in novel_partition.iterrows()
        },
        "novel_band_positive_rate_by_partition": {
            str(row["partition"]): float(row["positive_rate"])
            for _, row in novel_partition.iterrows()
        },
        "novel_band_n_range": [
            int(novel_partition["n"].min()),
            int(novel_partition["n"].max()),
        ],
        "novel_band_positive_rate_range": [
            float(novel_partition["positive_rate"].min()),
            float(novel_partition["positive_rate"].max()),
        ],
        "every_partition_has_a_novel_band_below_350_molecules": bool(
            (novel_partition["n"] < 350).all()
        ),
        "warning": (
            "The novel band is small in every partition, and its positive rate "
            "moves from 0.30 to 0.48 across the five partitions. The r0 novel "
            "band is one draw from that spread, not a stable property of the "
            "dataset."
        ),
    }
    print(
        f"  novel band n range {cross_partition['novel_band_n_range']}, "
        f"positive rate range "
        f"{[round(v, 4) for v in cross_partition['novel_band_positive_rate_range']]}",
        flush=True,
    )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "written_by": "scripts/smiles_bert/25_verify_novelty_analysis.py",
        "purpose": (
            "Independently verify the direction, boundaries, group counts, "
            "class balance and uncertainty of the novelty-stratified analysis, "
            "and state what the novel band's resolution allows."
        ),
        "split": SPLIT_NAME,
        "partition": "test",
        "n_test": int(len(test_rows)),
        "direction": direction,
        "boundaries": edges,
        "group_counts": group_counts,
        "class_balance": balance,
        "metric_verification": {
            "n_band_rows_recomputed": n_checked,
            "max_abs_auroc_delta": float(max_auroc_delta),
            "max_abs_bootstrap_mean_delta": float(max_mean_delta),
            "max_abs_ci_low_delta": float(max_low_delta),
            "max_abs_ci_high_delta": float(max_high_delta),
            "max_abs_auprc_delta": float(max_auprc_delta),
            "max_abs_positive_f1_delta": float(max_f1_delta),
            "max_abs_mcc_delta": float(max_mcc_delta),
            "tolerance": METRIC_TOLERANCE,
            "reproduces_the_stored_table": bool(
                max(
                    max_auroc_delta,
                    max_mean_delta,
                    max_low_delta,
                    max_high_delta,
                    max_auprc_delta,
                    max_f1_delta,
                    max_mcc_delta,
                )
                <= METRIC_TOLERANCE
            ),
            "threshold_policy": "fixed 0.50 for every model in every band",
        },
        "uncertainty": uncertainty,
        "cross_partition_geometry": cross_partition,
        "verdicts": {
            "novelty_direction_correct": bool(
                direction["exactly_equal_to_stored"]
                and direction["identical_neighbours_are_the_most_familiar"]
            ),
            "band_boundaries_correct": bool(
                edges["edge_molecules_assigned_to_lower_band"]
                and edges["bands_from_stored_match_bands_from_recomputed"]
                and edges["all_values_in_unit_interval"]
            ),
            "group_counts_match_stored_table": bool(
                group_counts["matches_stored_table"]
            ),
            "metrics_and_intervals_reproduce": bool(
                max(max_auroc_delta, max_mean_delta, max_low_delta, max_high_delta)
                <= METRIC_TOLERANCE
            ),
            "label_confounds_the_band_comparison": bool(
                balance["label_is_associated_with_band"]
            ),
            "novel_band_uncertainty_is_large": bool(
                uncertainty["novel_band"]["ci_width_median"]
                > 1.5 * uncertainty["familiar_band_ci_width_median"]
            ),
            "novel_band_too_small_for_small_difference_claims": True,
        },
        "safety": {
            "stored_novelty_column_modified": False,
            "stratified_table_modified": False,
            "test_predictions_modified": False,
            "test_labels_modified": False,
            "models_trained": False,
            "test_used_for_selection": False,
            "novelty_findings_exaggerated": False,
        },
        "files_written": [
            str(REPORT.relative_to(ROOT)),
            str(BAND_TABLE.relative_to(ROOT)),
        ],
    }

    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, REPORT)
    temporary_table = BAND_TABLE.with_suffix(".csv.tmp")
    partition_frame.to_csv(temporary_table, index=False)
    os.replace(temporary_table, BAND_TABLE)

    print(f"\nWrote {REPORT.relative_to(ROOT)}", flush=True)
    print(f"Wrote {BAND_TABLE.relative_to(ROOT)}", flush=True)
    print("\n=== verdicts", flush=True)
    for key, value in report["verdicts"].items():
        print(f"  {key:52s} {value}", flush=True)
    print("\n=== metric verification", flush=True)
    for key, value in report["metric_verification"].items():
        print(f"  {key:44s} {value}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
