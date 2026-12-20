"""Phase 2.4 addendum: how much each arm degrades on structurally novel molecules.

The research question asks whether quantum models help *especially on
structurally unfamiliar molecules*. Answering that needs a quantity the
per-band table does not contain: the **degradation** from the familiar band to
the novel band, and whether the degradation differs between two arms by more
than the novel band's noise.

The estimator is a difference-in-differences with a scaffold-grouped paired
bootstrap:

    degradation(model) = AUROC(familiar) - AUROC(novel)
    DiD(A, B)          = degradation(A) - degradation(B)

The bootstrap resamples scaffold groups over the **whole** test partition and
recomputes both bands inside each replicate. That matters: 5 of the 1,182
scaffold groups contain molecules in *both* the familiar and the novel band, so
the two AUROCs this estimator differences are not independent and a bootstrap
that resampled each band separately would understate the interval. (90 groups
span more than one band when the intermediate band is also counted; that wider
figure is the one that matters for the per-band table of
``17_novelty_stratified_analysis.py``, not for this two-band estimator.)

What this can and cannot show
-----------------------------
The novel band has 291 molecules and 95 positives, and its 95% intervals are
0.13 to 0.17 wide against 0.05 to 0.09 in the familiar band. A DiD whose
interval spans zero is **inconclusive**, and the interval is always reported so
a reader can see how much of the difference the band can resolve. No result
here may be described as a novelty effect unless its interval excludes zero.

Nothing is trained, nothing is selected and nothing is overwritten.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.classical_evaluation import novelty_bin  # noqa: E402

CURATED = ROOT / "data/processed/herg_karim.csv"
SPLITS = ROOT / "data/splits/herg_karim_scaffold.json"
FINAL_TEST = ROOT / "results/smiles_bert_hybrid/final_test"
CLASSICAL_PREDICTIONS = FINAL_TEST / "TEST_PREDICTIONS_classical.csv"
QUANTUM_PREDICTIONS = FINAL_TEST / "TEST_PREDICTIONS_quantum.csv"
FINGERPRINT_INPUTS = ROOT / "results/reports/herg_karim/advanced_analysis_inputs.csv"

VERIFY_DIR = FINAL_TEST / "novelty_independent_verification"
DEGRADATION = VERIFY_DIR / "NOVELTY_DEGRADATION.csv"
DID = VERIFY_DIR / "NOVELTY_DEGRADATION_DIFFERENCE_IN_DIFFERENCES.csv"
REPORT = VERIFY_DIR / "NOVELTY_DEGRADATION_REPORT.json"

SPLIT_NAME = "scaffold_r0"
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 0
#: The grouping convention the stored per-band intervals use.
GROUP_CONVENTION = (
    "acyclic molecules share one '__acyclic__' sentinel group, matching "
    "scripts/smiles_bert/17_novelty_stratified_analysis.py"
)


def auroc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, probabilities))


def load_models(mol_ids: np.ndarray) -> dict[str, dict[str, Any]]:
    models: dict[str, dict[str, Any]] = {}

    classical = pd.read_csv(CLASSICAL_PREDICTIONS)
    for (representation, model), group in classical.groupby(
        ["representation", "model"], sort=True
    ):
        group = group.sort_values("mol_id")
        if not np.array_equal(group["mol_id"].to_numpy().astype(str), mol_ids):
            raise RuntimeError(f"{representation}/{model}: molecule IDs differ")
        models[f"classical|{representation}|{model}"] = {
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
        if not np.array_equal(group["mol_id"].to_numpy().astype(str), mol_ids):
            raise RuntimeError(f"{representation}/{readout}/{seed}: IDs differ")
        models[f"quantum|{representation}|{readout}|{int(seed)}"] = {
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
        if not np.array_equal(group["mol_id"].to_numpy().astype(str), mol_ids):
            raise RuntimeError(f"fingerprint/{model_name}: molecule IDs differ")
        models[f"fingerprint|{model_name}"] = {
            "arm": "fingerprint",
            "representation": str(model_name).split("_", 1)[-1],
            "model": str(model_name),
            "readout": "",
            "seed": 0,
            "probabilities": group["p_pred"].to_numpy(dtype=np.float64),
        }

    return models


def degradation(
    labels: np.ndarray,
    probabilities: np.ndarray,
    familiar: np.ndarray,
    novel: np.ndarray,
) -> tuple[float, float, float]:
    """(familiar AUROC, novel AUROC, degradation) on the given rows."""
    familiar_auroc = auroc(labels[familiar], probabilities[familiar])
    novel_auroc = auroc(labels[novel], probabilities[novel])
    return familiar_auroc, novel_auroc, familiar_auroc - novel_auroc


def main() -> int:
    for path in (DEGRADATION, DID, REPORT):
        if path.exists():
            raise FileExistsError(
                f"{path.relative_to(ROOT)} already exists. The analysis is "
                "written once and never overwritten."
            )

    frame = pd.read_csv(CURATED)
    split = json.loads(SPLITS.read_text(encoding="utf-8"))[SPLIT_NAME]
    test_rows = np.asarray(split["test"], dtype=np.int64)
    mol_ids = np.asarray([f"herg_karim_{int(row):06d}" for row in test_rows], dtype=str)
    labels = frame["label"].to_numpy()[test_rows].astype(np.int8)
    scaffolds = (
        frame["scaffold"].fillna("__acyclic__").astype(str).to_numpy()[test_rows]
    )
    novelty = np.asarray(split["test_novelty"], dtype=np.float64)
    bands = novelty_bin(novelty)
    familiar_mask = bands == "familiar"
    novel_mask = bands == "novel"

    models = load_models(mol_ids)
    print(f"=== {len(models)} models", flush=True)

    # ---- 1. per-model degradation ---------------------------------------
    degradation_rows: list[dict[str, Any]] = []
    for key, entry in sorted(models.items()):
        familiar_auroc, novel_auroc, drop = degradation(
            labels, entry["probabilities"], familiar_mask, novel_mask
        )
        degradation_rows.append(
            {
                "model_key": key,
                "arm": entry["arm"],
                "representation": entry["representation"],
                "model": entry["model"],
                "readout": entry["readout"],
                "seed": entry["seed"],
                "familiar_auroc": familiar_auroc,
                "novel_auroc": novel_auroc,
                "degradation_familiar_minus_novel": drop,
                "n_familiar": int(familiar_mask.sum()),
                "n_novel": int(novel_mask.sum()),
            }
        )
    degradation_frame = pd.DataFrame(degradation_rows).sort_values(
        "degradation_familiar_minus_novel"
    )
    print("=== degradation by arm", flush=True)
    for arm, group in degradation_frame.groupby("arm"):
        print(
            f"  {arm:24s} n={len(group):3d} "
            f"min={group['degradation_familiar_minus_novel'].min():+.4f} "
            f"median={group['degradation_familiar_minus_novel'].median():+.4f} "
            f"max={group['degradation_familiar_minus_novel'].max():+.4f}",
            flush=True,
        )

    # ---- 2. difference-in-differences -----------------------------------
    # The pre-registered comparisons, plus every quantum configuration against
    # its own representation's best classical model so the conclusion does not
    # rest on one selected row.
    oof = pd.read_csv(
        ROOT / "results/smiles_bert_hybrid/predictions/classical_oof_predictions_full.csv"
    )
    best_classical: dict[str, str] = {}
    for representation, group in oof.groupby("representation"):
        scores = {}
        for model, frame_model in group.groupby("model"):
            scores[str(model)] = auroc(
                frame_model["y_true"].to_numpy().astype(np.int8),
                frame_model["p_pred"].to_numpy(dtype=np.float64),
            )
        best_classical[str(representation)] = max(scores, key=lambda k: scores[k])

    pairs: list[tuple[str, str, str]] = []
    for representation in ("smiles_bert_anova_4d", "smiles_bert_anova_8d"):
        classical_key = f"classical|{representation}|{best_classical[representation]}"
        for key in sorted(models):
            if not key.startswith("quantum|"):
                continue
            if models[key]["representation"] != representation:
                continue
            pairs.append(("matched_quantum_vs_classical", classical_key, key))
    # The representation comparison: the fingerprint primary against the
    # SMILES-BERT 768-dimensional primary. Unmatched by construction.
    pairs.append(
        (
            "unmatched_fingerprint_vs_smiles_bert",
            f"classical|smiles_bert_cls_768d|{best_classical['smiles_bert_cls_768d']}",
            "fingerprint|random_forest_combined",
        )
    )

    unique_groups = np.unique(scaffolds)
    group_members = {
        group: np.flatnonzero(scaffolds == group) for group in unique_groups
    }
    group_list = list(unique_groups)

    did_rows: list[dict[str, Any]] = []
    for family, key_a, key_b in pairs:
        a = models[key_a]
        b = models[key_b]
        familiar_a, novel_a, drop_a = degradation(
            labels, a["probabilities"], familiar_mask, novel_mask
        )
        familiar_b, novel_b, drop_b = degradation(
            labels, b["probabilities"], familiar_mask, novel_mask
        )
        did = drop_a - drop_b

        rng = np.random.default_rng(BOOTSTRAP_SEED)
        samples = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
        for index in range(BOOTSTRAP_REPLICATES):
            chosen = rng.choice(len(group_list), size=len(group_list), replace=True)
            selected = np.concatenate([group_members[group_list[c]] for c in chosen])
            selected_familiar = familiar_mask[selected]
            selected_novel = novel_mask[selected]
            if (
                len(np.unique(labels[selected][selected_familiar])) < 2
                or len(np.unique(labels[selected][selected_novel])) < 2
            ):
                samples[index] = np.nan
                continue
            _, _, sample_drop_a = degradation(
                labels[selected], a["probabilities"][selected],
                selected_familiar, selected_novel,
            )
            _, _, sample_drop_b = degradation(
                labels[selected], b["probabilities"][selected],
                selected_familiar, selected_novel,
            )
            samples[index] = sample_drop_a - sample_drop_b

        valid = samples[np.isfinite(samples)]
        low, high = np.quantile(valid, [0.025, 0.975])
        if low > 0.0 or high < 0.0:
            classification = "resolvable_difference"
        else:
            classification = "inconclusive"

        did_rows.append(
            {
                "family": family,
                "model_a": key_a,
                "model_b": key_b,
                "arm_a": a["arm"],
                "arm_b": b["arm"],
                "degradation_a": drop_a,
                "degradation_b": drop_b,
                "did_a_minus_b": did,
                "did_ci_low": float(low),
                "did_ci_high": float(high),
                "did_ci_width": float(high - low),
                "n_valid_replicates": int(len(valid)),
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_units": "scaffold groups resampled over the whole test partition",
                "classification": classification,
                "note": (
                    "A positive DiD means model A degrades more from familiar "
                    "to novel than model B does."
                ),
            }
        )
        print(
            f"  {family:36s} {key_a[:34]:34s} vs {key_b[:34]:34s} "
            f"DiD={did:+.4f} [{low:+.4f}, {high:+.4f}] {classification}",
            flush=True,
        )

    did_frame = pd.DataFrame(did_rows)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "written_by": "scripts/smiles_bert/26_novelty_degradation_analysis.py",
        "purpose": (
            "Quantify how much each arm degrades from the familiar band to the "
            "novel band, and whether the difference in degradation between two "
            "models is resolvable against the novel band's noise."
        ),
        "split": SPLIT_NAME,
        "partition": "test",
        "definition": {
            "degradation": "AUROC(familiar) - AUROC(novel)",
            "did": "degradation(A) - degradation(B); positive means A degrades more",
            "bands": "familiar <= 0.4 < intermediate <= 0.6 < novel",
            "novelty": "1 - max Tanimoto similarity to the training set",
        },
        "group_convention": GROUP_CONVENTION,
        "band_sizes": {
            "familiar": int(familiar_mask.sum()),
            "novel": int(novel_mask.sum()),
            "n_scaffold_groups": int(len(unique_groups)),
            "n_groups_spanning_familiar_and_novel": int(
                sum(
                    1
                    for group in unique_groups
                    if familiar_mask[group_members[group]].any()
                    and novel_mask[group_members[group]].any()
                )
            ),
            "n_groups_spanning_more_than_one_band": int(
                sum(
                    1
                    for group in unique_groups
                    if len(set(bands[group_members[group]].tolist())) > 1
                )
            ),
            "why_the_bootstrap_resamples_the_whole_partition": (
                "Five groups hold molecules in both the familiar and the novel "
                "band, so the two AUROCs this estimator differences are "
                "dependent. Resampling groups over the whole partition and "
                "recomputing both bands inside each replicate preserves that "
                "dependence; bootstrapping each band separately would understate "
                "the interval."
            ),
        },
        "degradation_by_arm": {
            str(arm): {
                "n_models": int(len(group)),
                "min": float(group["degradation_familiar_minus_novel"].min()),
                "median": float(group["degradation_familiar_minus_novel"].median()),
                "max": float(group["degradation_familiar_minus_novel"].max()),
            }
            for arm, group in degradation_frame.groupby("arm")
        },
        "difference_in_differences": did_rows,
        "resolvable": int(
            (did_frame["classification"] == "resolvable_difference").sum()
        ),
        "inconclusive": int((did_frame["classification"] == "inconclusive").sum()),
        "resolution_statement": (
            "The novel band's 95% intervals are 0.13 to 0.17 wide. A DiD whose "
            "interval spans zero means the novel band cannot tell the two models' "
            "degradation apart, and it must be reported as inconclusive rather "
            "than as evidence of equality or of a novelty effect."
        ),
        "safety": {
            "test_predictions_modified": False,
            "test_labels_modified": False,
            "models_trained": False,
            "test_used_for_selection": False,
            "novelty_findings_exaggerated": False,
        },
        "files_written": [
            str(DEGRADATION.relative_to(ROOT)),
            str(DID.relative_to(ROOT)),
            str(REPORT.relative_to(ROOT)),
        ],
    }

    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    for frame_out, path in (
        (degradation_frame, DEGRADATION),
        (did_frame, DID),
    ):
        temporary = path.with_suffix(".csv.tmp")
        frame_out.to_csv(temporary, index=False)
        os.replace(temporary, path)
    temporary_report = REPORT.with_suffix(".json.tmp")
    temporary_report.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary_report, REPORT)

    print(f"\nWrote {DEGRADATION.relative_to(ROOT)}", flush=True)
    print(f"Wrote {DID.relative_to(ROOT)}", flush=True)
    print(f"Wrote {REPORT.relative_to(ROOT)}", flush=True)
    print(
        f"\n  resolvable differences: {report['resolvable']}, "
        f"inconclusive: {report['inconclusive']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
