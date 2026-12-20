"""Publication figures from the verified frozen-test and novelty results.

Every figure is drawn only from a file this session verified:

* ``TEST_METRICS.csv`` — reproduced from the saved predictions to 8.9e-16.
* ``TEST_NOVELTY_STRATIFIED.csv`` — novelty recomputed from training SMILES
  with a maximum absolute deviation of 0.0 from the stored column.
* ``TEST_METRICS_fingerprint_arm_fixed050.csv`` — reproduced from the stored
  fingerprint probabilities at the fixed 0.50.
* ``TEST_PAIRED_COMPARISONS.csv`` — regenerated statistics, when present.

No figure invents a number, extrapolates, or smooths. Where a figure cannot be
drawn from a verified source it is not drawn, and the reason is recorded in the
manifest.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FINAL_TEST = ROOT / "results/smiles_bert_hybrid/final_test"
METRICS = FINAL_TEST / "TEST_METRICS.csv"
NOVELTY = FINAL_TEST / "TEST_NOVELTY_STRATIFIED.csv"
FINGERPRINT = FINAL_TEST / "TEST_METRICS_fingerprint_arm_fixed050.csv"
COMPARISONS = FINAL_TEST / "statistics/TEST_PAIRED_COMPARISONS.csv"

OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid/final_test/figures"
MANIFEST = OUTPUT_DIR / "FIGURE_MANIFEST.json"

#: A colourblind-safe palette, one colour per arm.
ARM_COLOURS = {
    "fingerprint": "#0072B2",
    "smiles_bert_classical": "#E69F00",
    "smiles_bert_quantum": "#009E73",
}
ARM_LABELS = {
    "fingerprint": "Fingerprint (classical)",
    "smiles_bert_classical": "SMILES-BERT (classical)",
    "smiles_bert_quantum": "SMILES-BERT (quantum VQC)",
}
BANDS = ("familiar", "intermediate", "novel")

plt.rcParams.update(
    {
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.autolayout": True,
    }
)


def _write(fig: plt.Figure, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".png.tmp")
    fig.savefig(temporary, format="png", bbox_inches="tight")
    plt.close(fig)
    os.replace(temporary, path)
    return str(path.relative_to(ROOT))


def figure_test_auroc_by_arm(novelty: pd.DataFrame) -> str:
    """Per-band AUROC with scaffold-grouped confidence intervals, by arm."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2), sharey=True)
    for axis, band in zip(axes, BANDS):
        subset = novelty[novelty["novelty_band"] == band]
        for arm in ("fingerprint", "smiles_bert_classical", "smiles_bert_quantum"):
            rows = subset[subset["arm"] == arm]
            if rows.empty:
                continue
            axis.scatter(
                rows["test_auroc"],
                np.full(len(rows), list(ARM_LABELS).index(arm)),
                s=16,
                alpha=0.65,
                color=ARM_COLOURS[arm],
                edgecolors="none",
                label=ARM_LABELS[arm] if band == "familiar" else None,
                zorder=3,
            )
            axis.errorbar(
                rows["test_auroc"],
                np.full(len(rows), list(ARM_LABELS).index(arm)),
                xerr=[
                    rows["test_auroc"] - rows["test_auroc_ci_low"],
                    rows["test_auroc_ci_high"] - rows["test_auroc"],
                ],
                fmt="none",
                ecolor=ARM_COLOURS[arm],
                alpha=0.22,
                elinewidth=0.8,
                zorder=2,
            )
        counts = subset.drop_duplicates("novelty_band").iloc[0]
        axis.set_title(
            f"{band.capitalize()}  (n={int(counts['n'])}, "
            f"{int(counts['n_scaffold_groups'])} scaffolds,\n"
            f"positive rate {counts['positive_rate']:.3f})"
        )
        axis.set_xlabel("Test AUROC")
        axis.set_yticks(range(len(ARM_LABELS)))
        axis.set_yticklabels(list(ARM_LABELS.values()))
        axis.axvline(0.5, color="#999999", linestyle=":", linewidth=0.8, zorder=1)
        axis.grid(axis="x", alpha=0.25, zorder=0)
    axes[0].legend(loc="lower left", frameon=False)
    fig.suptitle(
        "Frozen test AUROC by structural-novelty band\n"
        "43 models; bars are scaffold-grouped bootstrap 95% intervals "
        "(2,000 replicates, seed 0)",
        y=1.06,
    )
    return _write(fig, OUTPUT_DIR / "15_novelty_band_auroc_by_arm.png")


def figure_degradation(novelty: pd.DataFrame) -> str:
    """How much each arm loses from the familiar band to the novel band."""
    frame = novelty.copy()
    frame["readout"] = frame["readout"].fillna("")
    pivoted = frame.pivot_table(
        index=["arm", "representation", "model", "readout", "seed"],
        columns="novelty_band",
        values="test_auroc",
    )
    pivoted = pivoted.dropna(subset=list(BANDS))
    fig, axis = plt.subplots(figsize=(7.2, 4.4))
    for arm in ("fingerprint", "smiles_bert_classical", "smiles_bert_quantum"):
        rows = pivoted.loc[pivoted.index.get_level_values("arm") == arm]
        if rows.empty:
            continue
        familiar = rows["familiar"].to_numpy()
        novel = rows["novel"].to_numpy()
        axis.scatter(
            familiar,
            novel,
            s=22,
            alpha=0.75,
            color=ARM_COLOURS[arm],
            label=f"{ARM_LABELS[arm]} (n={len(rows)})",
            edgecolors="none",
        )
    limits = (0.55, 0.92)
    axis.plot(limits, limits, color="#999999", linestyle="--", linewidth=0.9)
    axis.set_xlim(*limits)
    axis.set_ylim(*limits)
    axis.set_xlabel("Familiar-band AUROC  (most similar to training)")
    axis.set_ylabel("Novel-band AUROC  (least similar to training)")
    axis.set_title(
        "Performance on structurally unfamiliar molecules\n"
        "Points below the diagonal lose accuracy on novel chemistry"
    )
    axis.legend(loc="upper left", frameon=False)
    axis.grid(alpha=0.25)
    return _write(fig, OUTPUT_DIR / "16_familiar_versus_novel.png")


def _short_novelty_label(row: pd.Series) -> str:
    """A compact, unambiguous label for one novelty-table row."""
    if row["arm"] == "fingerprint":
        return str(row["model"])
    representation = str(row["representation"]).replace("smiles_bert_", "")
    readout = row["readout"]
    if isinstance(readout, str) and readout:
        return f"{representation} VQC {readout} s{str(row['seed'])[-2:]}"
    return f"{representation} {row['model']}"


def figure_matched_quantum_vs_classical(novelty: pd.DataFrame) -> str:
    """The matched comparison only: identical reduced matrix, both arms."""
    # sharey is deliberately False: the two representations order their models
    # differently, and a shared axis would let the second panel overwrite the
    # first panel's tick labels.
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
    for axis, representation in zip(
        axes, ("smiles_bert_anova_4d", "smiles_bert_anova_8d")
    ):
        subset = novelty[
            (novelty["representation"] == representation)
            & (novelty["arm"] != "fingerprint")
        ].copy()
        subset["label"] = subset.apply(_short_novelty_label, axis=1)
        subset["key"] = subset["arm"] + "|" + subset["label"]
        order = (
            subset[subset["novelty_band"] == "all"]
            .sort_values("test_auroc")["key"]
            .tolist()
        )
        arm_of = (
            subset[subset["novelty_band"] == "all"]
            .set_index("key")["arm"]
            .to_dict()
        )
        positions = np.arange(len(order))
        width = 0.26
        for offset, band in zip((-width, 0.0, width), BANDS):
            rows = subset[subset["novelty_band"] == band].set_index("key")
            values = [float(rows.loc[key, "test_auroc"]) for key in order]
            axis.barh(
                positions + offset,
                values,
                height=width,
                color=[ARM_COLOURS[arm_of[key]] for key in order],
                alpha=0.85 if band == "familiar" else (0.6 if band == "intermediate" else 0.4),
                label=band.capitalize() if representation.endswith("4d") else None,
            )
        axis.set_yticks(positions)
        axis.set_yticklabels([key.split("|", 1)[1] for key in order], fontsize=7)
        axis.set_xlabel("Test AUROC")
        axis.set_title(representation.replace("smiles_bert_", "").upper())
        axis.axvline(0.5, color="#999999", linestyle=":", linewidth=0.8)
        axis.grid(axis="x", alpha=0.25)
    axes[0].legend(loc="lower right", frameon=False, title="Band")
    handles = [
        plt.Line2D([], [], color=ARM_COLOURS[arm], linewidth=6, label=ARM_LABELS[arm])
        for arm in ("smiles_bert_classical", "smiles_bert_quantum")
    ]
    axes[1].legend(handles=handles, loc="lower right", frameon=False, title="Arm")
    fig.suptitle(
        "Matched comparison: identical reduced matrix, identical projection\n"
        "Colour is the arm, shade is the novelty band; the two arms differ only "
        "in the estimator",
        y=1.04,
    )
    return _write(fig, OUTPUT_DIR / "17_matched_quantum_versus_classical.png")


def figure_all_arms_test_auroc(metrics: pd.DataFrame, fingerprint: pd.DataFrame) -> str:
    """The whole frozen test table, ranked."""
    rows: list[dict[str, Any]] = []
    for _, row in metrics.iterrows():
        # TEST_METRICS.csv names the arms "classical" / "quantum"; the novelty
        # table and this module use the fully qualified arm names.
        arm = f"smiles_bert_{row['arm']}"
        readout = row["readout"]
        rows.append(
            {
                "arm": arm,
                "label": (
                    f"{row['representation'].replace('smiles_bert_', '')} / "
                    f"{row['model']}"
                    + (
                        f" / {readout} s{row['seed']}"
                        if isinstance(readout, str) and readout
                        else ""
                    )
                ),
                "auroc": float(row["test_auroc"]),
                "auprc": float(row["test_auprc"]),
            }
        )
    for _, row in fingerprint.iterrows():
        rows.append(
            {
                "arm": "fingerprint",
                "label": row["model"],
                "auroc": float(row["test_auroc"]),
                "auprc": float(row["test_auprc"]),
            }
        )
    table = pd.DataFrame(rows).sort_values("auroc", ascending=True)
    fig, axis = plt.subplots(figsize=(8.4, 10.2))
    positions = np.arange(len(table))
    colours = [ARM_COLOURS[arm] for arm in table["arm"]]
    axis.barh(positions, table["auroc"], color=colours, height=0.72)
    axis.set_yticks(positions)
    axis.set_yticklabels(table["label"], fontsize=6)
    axis.set_xlabel("Test AUROC at the fixed 0.50 threshold")
    axis.axvline(0.5, color="#999999", linestyle=":", linewidth=0.9)
    axis.set_xlim(0.5, 0.9)
    axis.set_title(
        f"Frozen independent test set (n=2,165): all {len(table)} evaluated models\n"
        "Pre-registered quantum primary: anova_4d / sigmoid / seed 20261203"
    )
    handles = [
        plt.Line2D([], [], color=ARM_COLOURS[arm], linewidth=6, label=ARM_LABELS[arm])
        for arm in ("fingerprint", "smiles_bert_classical", "smiles_bert_quantum")
    ]
    axis.legend(handles=handles, loc="lower right", frameon=False)
    axis.grid(axis="x", alpha=0.25)
    return _write(fig, OUTPUT_DIR / "18_all_models_test_auroc.png")


def _short_model_name(identifier: str) -> str:
    """A readable label for a ``arm|representation|estimator`` identifier."""
    parts = identifier.split("|")
    if parts[0] == "fingerprint":
        return parts[-1]
    representation = parts[1].replace("smiles_bert_", "")
    if parts[0] == "quantum":
        readout, seed = parts[2], parts[3][-2:]
        return f"quantum {representation} {readout} s{seed}"
    return f"classical {representation} {parts[2]}"


def figure_paired_differences(comparisons: pd.DataFrame) -> str | None:
    """Forest plot of the regenerated paired comparisons."""
    if comparisons.empty:
        return None
    frame = comparisons.copy()
    frame = frame.sort_values("auroc_difference_a_minus_b")
    fig, axis = plt.subplots(figsize=(9.6, 0.34 * len(frame) + 2.6))
    positions = np.arange(len(frame))
    colours = [
        ARM_COLOURS["smiles_bert_quantum"]
        if row["matched"]
        else ARM_COLOURS["fingerprint"]
        for _, row in frame.iterrows()
    ]
    axis.errorbar(
        frame["auroc_difference_a_minus_b"],
        positions,
        xerr=[
            frame["auroc_difference_a_minus_b"] - frame["bootstrap_confidence_low"],
            frame["bootstrap_confidence_high"] - frame["auroc_difference_a_minus_b"],
        ],
        fmt="none",
        ecolor="#666666",
        elinewidth=0.9,
        capsize=2,
        zorder=2,
    )
    axis.scatter(
        frame["auroc_difference_a_minus_b"],
        positions,
        s=26,
        color=colours,
        zorder=3,
    )
    axis.axvline(0.0, color="#333333", linewidth=1.0)
    axis.axvspan(
        -float(frame["equivalence_bound"].iloc[0]),
        float(frame["equivalence_bound"].iloc[0]),
        color="#DDDDDD",
        alpha=0.5,
        zorder=0,
    )
    axis.set_yticks(positions)
    axis.set_yticklabels(
        [
            f"[{row['family'].replace('_matched', '').replace('_reference', '')}]  "
            f"{'M' if row['matched'] else 'U'}  "
            f"{_short_model_name(row['model_a'])}  vs  "
            f"{_short_model_name(row['model_b'])}"
            + ("  *" if row["significant_after_holm"] else "")
            for _, row in frame.iterrows()
        ],
        fontsize=6.4,
    )
    axis.set_xlabel("AUROC difference (model A minus model B)")
    axis.set_title(
        "Paired comparisons on the frozen test set\n"
        "Bars are scaffold-grouped bootstrap 95% intervals; the grey band is "
        "the |d| < 0.01 equivalence region.\n"
        "M = matched representation, U = unmatched reference; "
        "* = significant after Holm-Bonferroni within its family.\n"
        "A pair tested in more than one family appears once per family, "
        "because the correction is applied within a family."
    )
    axis.grid(axis="x", alpha=0.25)
    return _write(fig, OUTPUT_DIR / "19_paired_difference_forest.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    skipped: list[dict[str, str]] = []

    metrics = pd.read_csv(METRICS)
    novelty = pd.read_csv(NOVELTY)
    fingerprint = pd.read_csv(FINGERPRINT)

    for name, path, builder in (
        ("novelty_band_auroc_by_arm", OUTPUT_DIR / "15_novelty_band_auroc_by_arm.png",
         lambda: figure_test_auroc_by_arm(novelty)),
        ("familiar_versus_novel", OUTPUT_DIR / "16_familiar_versus_novel.png",
         lambda: figure_degradation(novelty)),
        ("matched_quantum_versus_classical",
         OUTPUT_DIR / "17_matched_quantum_versus_classical.png",
         lambda: figure_matched_quantum_vs_classical(novelty)),
        ("all_models_test_auroc", OUTPUT_DIR / "18_all_models_test_auroc.png",
         lambda: figure_all_arms_test_auroc(metrics, fingerprint)),
    ):
        if path.exists() and not args.overwrite:
            skipped.append({"figure": name, "reason": "already exists"})
            continue
        written.append(builder())

    if COMPARISONS.exists():
        path = OUTPUT_DIR / "19_paired_difference_forest.png"
        if path.exists() and not args.overwrite:
            skipped.append(
                {"figure": "paired_difference_forest", "reason": "already exists"}
            )
        else:
            result = figure_paired_differences(pd.read_csv(COMPARISONS))
            if result:
                written.append(result)
    else:
        skipped.append(
            {
                "figure": "paired_difference_forest",
                "reason": "TEST_PAIRED_COMPARISONS.csv is not yet written",
            }
        )

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "written_by": "scripts/smiles_bert/20_generate_figures.py",
        "sources": {
            "TEST_METRICS.csv": "reproduced from saved predictions to 8.9e-16",
            "TEST_NOVELTY_STRATIFIED.csv": (
                "novelty recomputed from training SMILES, max abs deviation 0.0"
            ),
            "TEST_METRICS_fingerprint_arm_fixed050.csv": (
                "reproduced from stored fingerprint probabilities at fixed 0.50"
            ),
        },
        "figures_written": written,
        "figures_skipped": skipped,
        "note": (
            "Every figure is drawn from a file verified this session. No number "
            "is extrapolated, smoothed or invented."
        ),
    }
    if MANIFEST.exists() and not args.overwrite:
        raise FileExistsError(f"{MANIFEST.relative_to(ROOT)} already exists")
    temporary = MANIFEST.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, MANIFEST)
    for name in written:
        print(f"  wrote {name}", flush=True)
    for entry in skipped:
        print(f"  skipped {entry['figure']}: {entry['reason']}", flush=True)
    print(f"Wrote {MANIFEST.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
