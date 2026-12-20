"""Phase 2.4 addendum: the exact number of scaffold groups that span bands.

``26_novelty_degradation_analysis.py`` justifies its whole-partition bootstrap
with a statement about groups spanning bands. Two different counts are true and
they are easy to confuse:

* **5** groups hold molecules in *both* the familiar and the novel band. These
  are the groups that make the two AUROCs the degradation estimator differences
  dependent, so this is the number the bootstrap argument needs.
* **90** groups hold molecules in more than one band once the intermediate band
  is counted. This is the number that matters for the per-band table of
  ``17_novelty_stratified_analysis.py``, whose band group counts sum to 1,275
  against a partition total of 1,182.

``NOVELTY_DEGRADATION_REPORT.json`` records the first count under the field name
``n_groups_spanning_both_bands``, which does not distinguish the two cases. That
file is not modified. This addendum records all three counts under unambiguous
names so a reader of either artefact can tell which figure is which.

Nothing is trained, nothing is selected and nothing is overwritten.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.classical_evaluation import novelty_bin  # noqa: E402

CURATED = ROOT / "data/processed/herg_karim.csv"
SPLITS = ROOT / "data/splits/herg_karim_scaffold.json"
VERIFY_DIR = (
    ROOT
    / "results/smiles_bert_hybrid/final_test/novelty_independent_verification"
)
SOURCE_REPORT = VERIFY_DIR / "NOVELTY_DEGRADATION_REPORT.json"
ADDENDUM = VERIFY_DIR / "BAND_SPANNING_GROUP_COUNTS_ADDENDUM.json"

SPLIT_NAME = "scaffold_r0"


def main() -> int:
    if ADDENDUM.exists():
        raise FileExistsError(
            f"{ADDENDUM.relative_to(ROOT)} already exists. The addendum is "
            "written once and never overwritten."
        )

    frame = pd.read_csv(CURATED)
    split = json.loads(SPLITS.read_text(encoding="utf-8"))[SPLIT_NAME]
    test_rows = np.asarray(split["test"], dtype=np.int64)
    scaffolds = (
        frame["scaffold"].fillna("__acyclic__").astype(str).to_numpy()[test_rows]
    )
    bands = novelty_bin(np.asarray(split["test_novelty"], dtype=np.float64))
    familiar = bands == "familiar"
    intermediate = bands == "intermediate"
    novel = bands == "novel"

    counts = {
        "n_scaffold_groups": int(len(np.unique(scaffolds))),
        "n_groups_spanning_familiar_and_novel": 0,
        "n_groups_spanning_familiar_and_intermediate": 0,
        "n_groups_spanning_intermediate_and_novel": 0,
        "n_groups_spanning_more_than_one_band": 0,
    }
    for group in np.unique(scaffolds):
        members = np.flatnonzero(scaffolds == group)
        has_familiar = bool(familiar[members].any())
        has_intermediate = bool(intermediate[members].any())
        has_novel = bool(novel[members].any())
        if has_familiar and has_novel:
            counts["n_groups_spanning_familiar_and_novel"] += 1
        if has_familiar and has_intermediate:
            counts["n_groups_spanning_familiar_and_intermediate"] += 1
        if has_intermediate and has_novel:
            counts["n_groups_spanning_intermediate_and_novel"] += 1
        if sum((has_familiar, has_intermediate, has_novel)) > 1:
            counts["n_groups_spanning_more_than_one_band"] += 1

    band_group_counts = {
        band: int(len(np.unique(scaffolds[bands == band])))
        for band in ("familiar", "intermediate", "novel")
    }

    addendum = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "written_by": "scripts/smiles_bert/27_band_spanning_addendum.py",
        "purpose": (
            "Disambiguate the two scaffold-group spanning counts that "
            "26_novelty_degradation_analysis.py and "
            "17_novelty_stratified_analysis.py each rely on."
        ),
        "split": SPLIT_NAME,
        "partition": "test",
        "group_convention": (
            "acyclic molecules share one '__acyclic__' sentinel group, matching "
            "scripts/smiles_bert/17_novelty_stratified_analysis.py"
        ),
        "counts": counts,
        "band_group_counts": band_group_counts,
        "sum_of_band_group_counts": int(sum(band_group_counts.values())),
        "why_the_sum_exceeds_the_partition_total": (
            "A group that spans two bands is counted in both band columns, so "
            "the band group counts sum to more than the number of groups in the "
            "partition. This is a property of the stratification and not an "
            "error."
        ),
        "which_count_supports_which_claim": {
            "n_groups_spanning_familiar_and_novel": (
                "This is the count the degradation estimator's bootstrap depends "
                "on: these groups make AUROC(familiar) and AUROC(novel) "
                "dependent, so both bands must be recomputed inside each "
                "replicate rather than bootstrapped separately."
            ),
            "n_groups_spanning_more_than_one_band": (
                "This is the count that explains why the per-band group columns "
                "of TEST_NOVELTY_STRATIFIED.csv sum to more than the partition "
                "group total. It includes the intermediate band and is not the "
                "figure the two-band degradation bootstrap rests on."
            ),
        },
        "source_report": str(SOURCE_REPORT.relative_to(ROOT)),
        "source_report_modified": False,
        "source_report_field_in_question": "band_sizes.n_groups_spanning_both_bands",
        "source_report_field_value": (
            int(
                json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))["band_sizes"][
                    "n_groups_spanning_both_bands"
                ]
            )
        ),
        "source_report_field_meaning": (
            "That field holds the familiar-and-novel count only. It does not "
            "include the intermediate band."
        ),
        "safety": {
            "source_report_modified": False,
            "test_predictions_modified": False,
            "test_labels_modified": False,
            "models_trained": False,
            "test_used_for_selection": False,
        },
    }

    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    temporary = ADDENDUM.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(addendum, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, ADDENDUM)

    print(f"Wrote {ADDENDUM.relative_to(ROOT)}", flush=True)
    for key, value in counts.items():
        print(f"  {key:46s} {value}", flush=True)
    print(f"  {'sum_of_band_group_counts':46s} {addendum['sum_of_band_group_counts']}", flush=True)
    print(
        f"  {'source report field value':46s} "
        f"{addendum['source_report_field_value']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
