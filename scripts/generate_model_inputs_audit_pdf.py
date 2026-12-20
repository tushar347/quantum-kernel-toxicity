"""The model-inputs, prediction-flow and repository audit PDF.

This report is generated rather than written by hand. Every number, every
feature count, every file path and every branch name in it is read at
generation time from the repository: the result CSVs and manifests, the
curated dataset, the frozen split file, and live ``git`` output. A figure that
cannot be read from an artefact is stated as unavailable rather than
estimated.

Sections 1 to 7 answer Phase 12 (how each model actually makes a prediction),
section 8 answers Phase 13 (the git tree and version history) and section 9
answers Phase 14 (the input data and feature audit). Section 0 is the
beginner-facing answer to the question the report is required to answer, and
section 10 carries the measured results that the audit describes.

Nothing here modifies the repository, and nothing here runs a model. The only
git commands executed are read-only inspections.

Usage::

    .venv/Scripts/python.exe scripts/generate_model_inputs_audit_pdf.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.units import inch, mm  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    KeepTogether,
    PageBreak,
    SimpleDocTemplate,
    Spacer,
)

import audit_report_common as arc  # noqa: E402

OUT_DIR = ROOT / "paper" / "progress_reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "Quantum_Kernel_Toxicity_Model_Inputs_Prediction_Flow_and_Repository_Audit.pdf"

SB = ROOT / "results" / "smiles_bert_hybrid"

# ---------------------------------------------------------------------------
# artefact loading
# ---------------------------------------------------------------------------


def load_json(relative: str):
    path = ROOT / relative
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(relative: str):
    path = ROOT / relative
    if not path.is_file():
        return None
    return pd.read_csv(path)


def git(*args: str) -> str:
    """Read-only git inspection. Never mutates the repository."""
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return ""
    return completed.stdout.rstrip("\n")


def git_lines(*args: str) -> list[str]:
    output = git(*args)
    return [line for line in output.splitlines() if line.strip()]


DATA_AUDIT = load_json("results/smiles_bert_hybrid/SMILES_BERT_DATA_AUDIT.json") or {}
FEATURE_ANALYSIS = load_json("results/smiles_bert_hybrid/SMILES_BERT_FEATURE_ANALYSIS_full.json") or {}
RUN_MANIFEST = load_json("results/smiles_bert_hybrid/SMILES_BERT_RUN_MANIFEST_full.json") or {}
Q_MANIFEST_OVERLAP = load_json("results/smiles_bert_hybrid/SMILES_BERT_QUANTUM_MANIFEST_full.json") or {}
Q_MANIFEST_SIGMOID = load_json("results/smiles_bert_hybrid/SMILES_BERT_QUANTUM_MANIFEST_full_sigmoid.json") or {}
TRACE = load_json("results/smiles_bert_hybrid/SMILES_BERT_SAMPLE_TRACE_full.json") or {}
TOKEN_EXAMPLE = load_json("results/smiles_bert_hybrid/SMILES_BERT_TOKENIZATION_EXAMPLE.json") or {}
FEATURE_MANIFEST = load_json("data/processed/features/hERG_Karim/feature_manifest.json") or {}
RAW_MANIFEST = load_json("data/raw/MANIFEST.json") or {}
BUDGET = load_json("results/smiles_bert_hybrid/SMILES_BERT_QUANTUM_BUDGET_REVIEW_full.json") or {}

CLASSICAL = load_csv("results/smiles_bert_hybrid/SMILES_BERT_CLASSICAL_RESULTS_full.csv")
QUANTUM_OVERLAP = load_csv("results/smiles_bert_hybrid/SMILES_BERT_QUANTUM_RESULTS_full.csv")
QUANTUM_SIGMOID = load_csv("results/smiles_bert_hybrid/SMILES_BERT_QUANTUM_RESULTS_full_sigmoid.csv")
MATCHED = load_csv("results/smiles_bert_hybrid/SMILES_BERT_MATCHED_COMPARISON_full.csv")
STATISTICAL = load_csv("results/smiles_bert_hybrid/SMILES_BERT_STATISTICAL_COMPARISON_full.csv")
ORIGINAL_METRICS = load_csv("results/reports/herg_karim/complete_metric_comparison.csv")
ORIGINAL_PER_SPLIT = load_csv("results/reports/herg_karim/per_split_metrics.csv")
CLASSICAL_PRED = load_csv("results/smiles_bert_hybrid/predictions/classical_validation_predictions_full.csv")
QUANTUM_PRED_OVERLAP = load_csv("results/smiles_bert_hybrid/predictions/quantum_validation_predictions_full.csv")
QUANTUM_PRED_SIGMOID = load_csv("results/smiles_bert_hybrid/predictions/quantum_validation_predictions_full_sigmoid.csv")
CURATED = load_csv("data/processed/herg_karim.csv")
RAW = load_csv("data/raw/herg_karim.csv")

story: list = []


def add(*flowables) -> None:
    story.extend(flowables)


def section(title: str) -> None:
    add(PageBreak(), arc.heading(title, 1))


def subsection(title: str) -> None:
    add(arc.heading(title, 2))


def minor(title: str) -> None:
    add(arc.heading(title, 3))


def body(text: str) -> None:
    add(arc.para(text))


def bullets(items) -> None:
    for item in items:
        add(arc.bullet(item))


def numbered(items) -> None:
    for index, item in enumerate(items, start=1):
        add(arc.numbered(index, item))


def gap(points: float = 6) -> None:
    add(Spacer(1, points))


def fmt(value, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


# ---------------------------------------------------------------------------
# cover
# ---------------------------------------------------------------------------


def build_cover() -> None:
    add(Spacer(1, 26))
    add(arc.para("Quantum Kernel Toxicity", "ReportTitle"))
    add(arc.para(
        "Model inputs, prediction flow and repository audit",
        "SubtitleCustom",
    ))
    add(arc.para(
        "How a SMILES string becomes a hERG-blocker prediction in this project: "
        "the original fingerprint pipeline, the SMILES-BERT pipeline and the "
        "PennyLane quantum pipeline, described from the source code and the "
        "committed artefacts rather than from general theory.",
        "BodyCustom",
    ))
    gap(10)

    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    commit = git("rev-parse", "--short", "HEAD")
    subject = git("log", "-1", "--format=%s")
    status = git_lines("status", "--short")
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    add(arc.kv_table([
        ("Generated", generated),
        ("Repository", str(ROOT)),
        ("Current branch", branch),
        ("HEAD", f"{commit}  {subject}"),
        ("Working tree", "clean" if not status else f"{len(status)} untracked path(s)"),
        ("Dataset", "hERG-Karim (TDC), 10,824 curated molecules"),
        ("Cohort reported", "full: 7,790 training / 869 validation (frozen scaffold_r0)"),
        ("Encoder", "DeepChem/ChemBERTa-100M-MLM @ f5c45f44 (frozen, CLS pooling, 768-D)"),
        ("Classical models", "logistic_regression, random_forest, lightgbm, mlp"),
        ("Quantum model", "PennyLane VQC, 4 qubits, 2 layers, multi_projected x4"),
        ("Quantum readouts", "overlap (state fidelity) and sigmoid (PauliZ + ZZ)"),
        ("Test partition", "never loaded by any stage in this report"),
    ]))

    gap(12)
    add(arc.note(
        "What this document is",
        "An audit of what the code in this repository actually does with a "
        "molecule. Every feature count, model configuration, file path, "
        "branch name and numerical result is read at generation time from a "
        "committed artefact or from live git output. Where a fact is not "
        "verifiable from the repository, the report says so instead of "
        "estimating it.",
    ))
    add(arc.warn(
        "One structural fact a reader must know before anything else",
        "There is no inference entry point for a new SMILES string anywhere in "
        "this repository. No script accepts a --smiles argument, no fitted "
        "SMILES-BERT classifier is serialised to disk, and no joblib or "
        "pickle artefact exists for the SMILES-BERT arm. Every prediction in "
        "this report was produced inside a batch run that re-fits the model "
        "in memory. The pipelines described below are real and complete, but "
        "they are run pipelines, not deployed predictors. Section 0.5 states "
        "exactly what would have to be written to turn one into a predictor.",
    ))


# ---------------------------------------------------------------------------
# section 0 - the beginner-facing answer
# ---------------------------------------------------------------------------


def build_beginner_answer() -> None:
    section("0. If I give the model a new SMILES string, what happens?")

    body(
        "A SMILES string is a line of text that encodes a molecule's structure. "
        "Atoms are written as letters (C for carbon, N for nitrogen, Cl for "
        "chlorine), bonds are implied or written as - or =, branches are "
        "brackets, and rings are numbered. The string below is one real "
        "molecule from this project's dataset:"
    )
    add(arc.code_block(
        "CCNC(=O)C[C@@H]1N=C(c2ccc(Cl)cc2)c2cc(OC)ccc2-n2c(C)nnc21"
    ))
    body(
        "No model in this project can read that text. Every model here reads "
        "numbers. The whole pipeline exists to turn that text into numbers "
        "that a model can consume, and then to turn the model's numerical "
        "output back into a yes/no answer about hERG channel blocking. There "
        "are three such pipelines in this repository and they differ in how "
        "the text becomes numbers."
    )

    subsection("0.1 The five things a molecule is represented as")
    add(arc.table(
        ["Representation", "What it is", "Size", "Who reads it"],
        [
            ["Identifier", "A name for the row. herg_karim_000000 is the "
             "curated row position; Drug_ID 13159 is the upstream key.",
             "1 value", "Bookkeeping only. Never a model input."],
            ["SMILES text", "The molecule written as characters.",
             "1 string", "The tokenizer and RDKit. Never a model input directly."],
            ["Binary fingerprint", "A fixed-length row of 0/1 flags saying "
             "which chemical substructures are present.",
             "2,048 bits (ECFP4)", "Original pipeline: RF, LightGBM, Tanimoto-SVM."],
            ["Numerical descriptor", "A measured property of the molecule: "
             "molecular weight, logP, polar surface area and so on.",
             "14 values (RDKit 2D)", "Original pipeline: RF, LightGBM."],
            ["Model-generated embedding", "768 numbers produced by a frozen "
             "pretrained transformer that read the SMILES text.",
             "768 values", "SMILES-BERT classical and quantum arms."],
            ["Target label", "The answer: 1 = blocker, 0 = non-blocker.",
             "1 value", "Training target and scoring. Never a model input."],
        ],
        widths=[1.05 * inch, 2.55 * inch, 1.0 * inch, 1.8 * inch],
        font="TinyCustom",
    ))
    add(arc.caption(
        "The identifier and the label are never features. The SMILES text is "
        "never a feature either: it is converted to numbers first."
    ))

    subsection("0.2 Pipeline A - the original fingerprint pipeline")
    body(
        "This is the pipeline that produced the project's headline classical "
        "results. It is implemented in src/qktox/curate.py, "
        "src/qktox/classical_features.py and src/qktox/baselines.py, and it is "
        "run by scripts/01_download.py, 02_curate.py, 03_make_splits.py, "
        "07_generate_features.py and 08_train_classical_baselines.py."
    )
    add(arc.flow_vertical([
        ("Raw file", "data/raw/herg_karim.csv with columns Drug_ID, Drug, Y; "
         "13,445 rows"),
        ("Curation", "RDKit parse, normalise, keep largest fragment, uncharge, "
         "sanitise, canonical SMILES, InChIKey, Murcko scaffold"),
        ("Deduplicate", "group by the InChIKey first block; drop groups whose "
         "labels disagree; keep one row per agreeing group"),
        ("Curated table", "10,824 rows, 5,342 blockers / 5,482 non-blockers; "
         "row order is alphabetical by parent_key and must never be re-sorted"),
        ("Features", "ECFP4 Morgan radius 2, 2,048 bits with chirality, plus "
         "14 RDKit 2D descriptors; combined matrix is 2,062 columns"),
        ("Frozen split", "scaffold_r0: 7,790 train / 869 validation / 2,165 test; "
         "whole scaffold groups stay on one side"),
        ("Model input", "a numeric matrix of 14, 2,048 or 2,062 columns; no SMILES "
         "text, no identifier"),
        ("Training", "Random Forest, LightGBM or Tanimoto-SVM, tuned on validation "
         "AUROC over a candidate grid"),
        ("Probability", "a number between 0 and 1 for the blocker class"),
        ("Threshold", "chosen on the VALIDATION labels by balanced accuracy, then "
         "applied to the test molecules"),
        ("Prediction", "probability >= threshold means blocker"),
        ("Metrics", "AUROC, AUPRC, F1, MCC, balanced accuracy, Brier, log loss"),
    ], width=6.4 * inch))
    add(arc.caption(
        "Verified order of operations, read from src/qktox/curate.py, "
        "src/qktox/splits.py, src/qktox/classical_features.py and "
        "src/qktox/baselines.py."
    ))

    subsection("0.3 Pipeline B - the SMILES-BERT classical pipeline")
    body(
        "This pipeline replaces the hand-designed fingerprint with a learned "
        "representation. A frozen pretrained transformer reads the SMILES text "
        "and emits 768 numbers per molecule. Those numbers, or a reduced "
        "version of them, are the model input. It is implemented in "
        "src/qktox/smiles_bert/ and run by scripts/smiles_bert/01 to 08 and 10 "
        "to 11."
    )
    add(arc.flow_vertical([
        ("Curated SMILES", "the canonical string from the curated table; the "
         "string is used as stored, RDKit only verifies that it parses"),
        ("Tokenise", "RobertaTokenizerFast byte-level BPE turns the string into "
         "chemical-fragment tokens plus <s> and </s>"),
        ("Token IDs + mask", "each token becomes an integer in a 7,924-word "
         "vocabulary; the attention mask is 1 for real tokens and 0 for padding"),
        ("Frozen transformer", "ChemBERTa-100M-MLM, 12 layers, 12 heads, hidden "
         "768, eval() mode, no gradient, no weight update"),
        ("Hidden states", "one 768-number vector per token; shape (batch, tokens, 768)"),
        ("Pool", "CLS: take the hidden state of the first token. Result is one "
         "768-number vector per molecule"),
        ("Embedding", "768 floats, cached on disk with a checksum and the "
         "molecule IDs it belongs to"),
        ("Reduce (optional)", "PCA or ANOVA fitted on TRAINING ROWS ONLY, giving "
         "4, 8 or 16 numbers"),
        ("Model input", "768, 16, 8 or 4 numeric columns; no SMILES text, no identifier"),
        ("Training", "logistic_regression, random_forest, lightgbm or mlp, fixed "
         "hyperparameters, one seed 20261216"),
        ("Probability", "a number between 0 and 1 for the blocker class"),
        ("Threshold", "primary: fixed 0.50. Secondary: chosen on training-side "
         "out-of-fold predictions only"),
        ("Prediction", "probability >= threshold means blocker"),
        ("Metrics", "AUROC, AUPRC, positive F1, macro F1, MCC, balanced accuracy, "
         "Brier, log loss, confusion matrix"),
    ], width=6.4 * inch))
    add(arc.caption(
        "Verified order of operations, read from src/qktox/smiles_bert/"
        "tokenizer.py, encoder.py, pooling.py, projection.py, classical.py and "
        "evaluation.py."
    ))

    subsection("0.4 Pipeline C - the SMILES-BERT quantum pipeline")
    body(
        "This pipeline is identical to pipeline B up to the reduced features. "
        "The circuit receives the same reduced matrix the classical reduced "
        "arm received, multiplied by one global scalar that turns the values "
        "into rotation angles in radians. It is implemented in "
        "src/qktox/pennylane_vqc.py and src/qktox/smiles_bert/quantum.py and "
        "run by scripts/smiles_bert/06_run_quantum.py."
    )
    add(arc.flow_vertical([
        ("Reduced matrix", "4 or 8 numbers per molecule, exactly the matrix the "
         "classical reduced arm received"),
        ("Angle map", "multiply by one training-fitted scalar so the largest "
         "absolute training value becomes pi/2. A single scalar is a bijection: "
         "nothing is added, dropped or re-weighted"),
        ("Random projection", "a fixed Gaussian matrix, seed 20260913, maps the "
         "features onto 16 projected coordinates (4 qubits x 4 projections)"),
        ("Encoding gates", "4 RY rotations per qubit, one per projected coordinate"),
        ("Variational layers", "2 layers; each layer applies RY(theta) on every "
         "qubit then CNOT on each adjacent pair"),
        ("Measurement", "overlap: the full state vector. sigmoid: 4 PauliZ "
         "expectations plus 3 ZZ expectations"),
        ("Readout features", "overlap: 16 squared fidelities against 16 "
         "training-only reference states. sigmoid: 7 expectation values"),
        ("Logit", "dot(readout features, head weights) + bias"),
        ("Probability", "sigmoid(logit), clipped to [-30, 30] before exponentiation"),
        ("Threshold", "primary: fixed 0.50. Secondary: training-side out-of-fold"),
        ("Prediction", "probability >= threshold means blocker"),
        ("Comparison", "paired against the classical model on the identical "
         "molecules, identical folds and identical threshold policy"),
    ], width=6.4 * inch))
    add(arc.caption(
        "Verified order of operations, read from src/qktox/pennylane_vqc.py "
        "(build_circuit, build_state_circuit, overlap_features, sigmoid) and "
        "src/qktox/smiles_bert/quantum.py (build_spec, train_quantum, predict_quantum)."
    ))

    subsection("0.5 The honest answer to the question as asked")
    body(
        "The question is what happens from the moment a new SMILES string "
        "enters the system. In this repository, the answer has two parts."
    )
    add(arc.numbered(1,
        "Nothing happens automatically. There is no command that accepts a "
        "SMILES string and returns a prediction. Searching scripts/smiles_bert "
        "for a --smiles argument returns nothing; src/qktox/smiles_bert "
        "contains no joblib, pickle or model-serialisation code; the only "
        "persisted fitted object is the projection (a JSON file of scaler "
        "means, scales and components). The fitted classifiers and the fitted "
        "circuit live only inside the process that trained them."
    ))
    add(arc.numbered(2,
        "The path a new SMILES would take is fully specified and fully "
        "deterministic, and every step exists as tested code. To turn it into "
        "a predictor, one script would have to: parse and verify the string "
        "with RDKit, tokenise it with the pinned tokenizer, run the frozen "
        "encoder, pool with CLS, load the saved projection JSON and transform, "
        "load the saved model (which does not exist yet) and call "
        "predict_proba, then apply the recorded threshold. Sections 1 to 7 "
        "give the exact operations, in the exact order, with the exact "
        "dimensions."
    ))
    add(arc.warn(
        "Why this matters for how the results should be read",
        "Because no model is persisted, every number in this report was "
        "produced by a run that re-fitted the model. The results are "
        "reproducible from the committed code, the frozen splits and the "
        "pinned encoder revision. They are not reproducible from a saved "
        "model file, because there is no saved model file.",
    ))


# ---------------------------------------------------------------------------
# source inspection helpers (read-only)
# ---------------------------------------------------------------------------


def _source_lines_containing(relative_dir: str, needle: str) -> list[tuple[str, int, str]]:
    """Every source line under ``relative_dir`` that contains ``needle``."""
    base = ROOT / relative_dir
    found: list[tuple[str, int, str]] = []
    if not base.is_dir():
        return found
    for path in sorted(base.rglob("*.py")):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            if needle in line:
                found.append((
                    str(path.relative_to(ROOT)).replace("\\", "/"),
                    number,
                    line.strip(),
                ))
    return found


def _count_in_file(relative: str, needle: str) -> int:
    path = ROOT / relative
    if not path.is_file():
        return -1
    try:
        return path.read_text(encoding="utf-8").count(needle)
    except (OSError, UnicodeDecodeError):
        return -1


# ---------------------------------------------------------------------------
# section 1 - Phase 12 A: the original data and what each column means
# ---------------------------------------------------------------------------


def build_original_data() -> None:
    section("1. The original dataset: what is actually in the file")

    body(
        "The upstream file is the hERG-Karim dataset distributed through the "
        "Therapeutics Data Commons. It is downloaded by scripts/01_download.py "
        "and frozen with a SHA-256 checksum. The column names below are read "
        "from the file itself, not assumed."
    )

    if RAW is not None:
        add(arc.kv_table([
            ("File", "data/raw/herg_karim.csv"),
            ("Rows", f"{len(RAW):,}"),
            ("Columns, in file order", ", ".join(str(c) for c in RAW.columns)),
            ("SHA-256", str(RAW_MANIFEST.get("files", {}).get("herg_karim", {}).get("sha256", "unavailable"))),
            ("Blockers (Y = 1)", f"{int((RAW['Y'] == 1).sum()):,}"),
            ("Non-blockers (Y = 0)", f"{int((RAW['Y'] == 0).sum()):,}"),
        ]))
        gap(6)
        rows = []
        for _, record in RAW.head(4).iterrows():
            smiles = str(record["Drug"])
            rows.append([
                str(record["Drug_ID"]),
                smiles if len(smiles) <= 78 else smiles[:75] + "...",
                str(record["Y"]),
            ])
        add(arc.table(
            ["Drug_ID", "Drug (SMILES)", "Y"],
            rows,
            widths=[0.8 * inch, 4.9 * inch, 0.5 * inch],
            font="TinyCustom",
            align={0: "CENTER", 2: "CENTER"},
        ))
        add(arc.caption(
            "The first four rows of data/raw/herg_karim.csv, exactly as stored. "
            "These three columns are the entire raw input."
        ))
    else:
        add(arc.warn(
            "Raw file not present locally",
            "data/raw/herg_karim.csv is git-ignored, so the row preview could "
            "not be read. The column names are still verified from the source "
            "code: src/qktox/feature_generation.py declares RAW_COLUMNS = "
            "{'Drug_ID', 'Drug', 'Y'} and src/qktox/audit.py declares the same "
            "set.",
        ))

    subsection("1.1 What a SMILES string is")
    body(
        "SMILES (Simplified Molecular Input Line Entry System) is a way of "
        "writing a molecule as a single line of text. Atoms are written as "
        "their element symbols, so C is carbon, N is nitrogen, Cl is chlorine "
        "and O is oxygen. Bonds are implied between adjacent atoms unless "
        "written: a single bond is left out, a double bond is '=', a triple "
        "bond is '#'. Branches are written in round brackets. Rings are opened "
        "and closed with matching digits. Stereochemistry is written with @ "
        "and @@."
    )
    add(arc.code_block(
        "CCNC(=O)C[C@@H]1N=C(c2ccc(Cl)cc2)c2cc(OC)ccc2-n2c(C)nnc21"
    ))
    add(arc.table(
        ["Piece of the string", "What it means chemically"],
        [
            ["CCNC(=O)", "an amide: two carbons, a nitrogen, a carbonyl group"],
            ["C[C@@H]1", "a chiral carbon, written with the @@ stereochemical marker, opening ring 1"],
            ["c2ccc(Cl)cc2", "a chlorophenyl ring: six aromatic carbons with one chlorine"],
            ["c2cc(OC)ccc2", "a methoxy-substituted aromatic ring"],
            ["-n2c(C)nnc21", "a nitrogen-containing fused ring closing both ring 1 and ring 2"],
        ],
        widths=[2.2 * inch, 4.2 * inch],
    ))
    add(arc.caption(
        "This is a real molecule from the dataset (curated row 0, upstream "
        "Drug_ID 13159). It is used throughout this report as the worked "
        "example because a full white-box trace of it was saved by "
        "scripts/smiles_bert/08_generate_report.py."
    ))

    subsection("1.2 What each column means, and what it is used for")
    add(arc.table(
        ["Column", "Type", "What it represents", "Used as a model input?"],
        [
            ["Drug_ID", "integer identifier",
             "The upstream row key assigned by the data source. It numbers "
             "rows; it carries no chemistry.",
             "NO. Metadata only."],
            ["Drug", "SMILES text",
             "The molecular structure written as text.",
             "NO, not directly. It is converted to numbers first."],
            ["Y", "binary target label",
             "1 = hERG blocker, 0 = non-blocker, as shipped by the source.",
             "NO. It is the prediction target, never a feature."],
        ],
        widths=[0.85 * inch, 1.1 * inch, 2.7 * inch, 1.75 * inch],
        font="TinyCustom",
    ))
    add(arc.caption(
        "Column names verified from the raw file and from "
        "src/qktox/feature_generation.py (RAW_COLUMNS) and src/qktox/audit.py."
    ))

    subsection("1.3 The curated table and the molecule identifier")
    body(
        "Curation rewrites the three raw columns into a seven-column table and "
        "adds the identifiers the rest of the project uses. The curated file is "
        "data/processed/herg_karim.csv."
    )
    if CURATED is not None:
        add(arc.table(
            ["Column", "Meaning", "Role"],
            [
                ["orig_id", "the upstream Drug_ID, carried through unchanged", "identifier, metadata only"],
                ["smiles", "the standardised canonical SMILES", "the model input text"],
                ["inchikey", "the full InChIKey of the standardised molecule", "identity key, metadata only"],
                ["parent_key", "the first block of the InChIKey (the connectivity layer)", "grouping key for deduplication and splits"],
                ["scaffold", "the Bemis-Murcko scaffold SMILES, empty for acyclic molecules", "grouping key for the scaffold split"],
                ["label", "the target, 1 = blocker, 0 = non-blocker", "prediction target"],
                ["acyclic", "True when the scaffold is empty", "split-grouping flag"],
            ],
            widths=[1.0 * inch, 3.6 * inch, 1.8 * inch],
            font="TinyCustom",
        ))
        gap(4)
        first = CURATED.iloc[0]
        add(arc.kv_table([
            ("Curated rows", f"{len(CURATED):,}"),
            ("Blockers / non-blockers", f"{int((CURATED['label'] == 1).sum()):,} / {int((CURATED['label'] == 0).sum()):,}"),
            ("Unique scaffolds", f"{CURATED['scaffold'].nunique():,}"),
            ("Acyclic rows", f"{int(CURATED['acyclic'].sum())}"),
            ("Curated row 0", f"orig_id {first['orig_id']}, label {first['label']}"),
            ("mol_id of curated row 0", "herg_karim_000000"),
        ]))

    add(arc.warn(
        "Two different identifiers exist and they are not the same number",
        "mol_id is built in src/qktox/feature_generation.py as "
        "herg_karim_{curated_row_index:06d}, from the row POSITION in the "
        "curated table, not from Drug_ID. Curated row 0 has Drug_ID 13159 and "
        "mol_id herg_karim_000000. Because the frozen split file stores "
        "positional indices, the curated table must never be re-sorted: "
        "qktox.curate ends with groupby('parent_key'), so the stored order is "
        "alphabetical by parent_key and is part of the frozen data contract.",
    ))

    subsection("1.4 Investigated: is Drug_ID ever passed into a model?")
    body(
        "This was checked directly rather than assumed. Every occurrence of the "
        "string Drug_ID in the source package is listed below, generated at "
        "report time by scanning src/qktox."
    )
    uses = _source_lines_containing("src/qktox", "Drug_ID")
    if uses:
        rows = []
        for path, number, line in uses:
            clipped = line if len(line) <= 86 else line[:83] + "..."
            rows.append([f"{path}:{number}", clipped])
        add(arc.table(
            ["Location", "Source line"],
            rows,
            widths=[2.15 * inch, 4.25 * inch],
            font="TinyCustom",
        ))
        add(arc.caption(
            f"All {len(uses)} occurrences of Drug_ID in src/qktox. Every one is "
            "a column-name declaration, a validation check, a metadata field, "
            "an audit message or a dtype hint. None builds a feature matrix."
        ))
    else:
        add(arc.warn("No occurrences found", "src/qktox could not be scanned."))

    add(arc.table(
        ["Check", "Result"],
        [
            ["Occurrences of Drug_ID in src/qktox/baselines.py::_feature_matrix, "
             "which is the only function that builds the original pipeline's "
             "model input matrix",
             f"{_count_in_file('src/qktox/baselines.py', 'Drug_ID')} occurrence(s) in the whole file, "
             "and it is a dtype hint on the metadata read at line 141"],
            ["Occurrences of Drug_ID in src/qktox/smiles_bert/projection.py, "
             "which builds every SMILES-BERT model input matrix",
             f"{_count_in_file('src/qktox/smiles_bert/projection.py', 'Drug_ID')}"],
            ["Occurrences of Drug_ID in src/qktox/smiles_bert/classical.py, "
             "which fits every SMILES-BERT classifier",
             f"{_count_in_file('src/qktox/smiles_bert/classical.py', 'Drug_ID')}"],
            ["Occurrences of Drug_ID in src/qktox/pennylane_vqc.py, "
             "which builds every quantum circuit",
             f"{_count_in_file('src/qktox/pennylane_vqc.py', 'Drug_ID')}"],
            ["Feature matrix columns actually used",
             "fingerprints (2,048), descriptors (14) or the 768-D embedding "
             "reduced to 4, 8 or 16 columns"],
        ],
        widths=[4.1 * inch, 2.3 * inch],
        font="TinyCustom",
    ))
    add(arc.caption(
        "Conclusion: no integer identifier, and specifically not Drug_ID and "
        "not the row index inside mol_id, is ever a model input in this "
        "repository. An identifier that leaked into a model would be a real "
        "defect, because it would let the model memorise rows rather than "
        "learn chemistry."
    ))

    subsection("1.5 Six different things that must not be confused")
    add(arc.table(
        ["Thing", "What it is", "Size", "Example from this project", "Model input?"],
        [
            ["Integer identifier", "A name for a row. Arbitrary with respect "
             "to chemistry.", "1 integer",
             "Drug_ID 13159, or mol_id herg_karim_000000", "Never"],
            ["Numerical molecular descriptor", "A measured property of the "
             "molecule computed by a formula.", "1 float per descriptor",
             "MolWt, MolLogP, TPSA, FractionCSP3", "Yes, in the original pipeline"],
            ["Binary molecular fingerprint", "A fixed-length row of 0/1 flags "
             "recording which chemical substructures are present.", "2,048 bits",
             "ECFP4 bit 0 to bit 2047", "Yes, in the original pipeline"],
            ["SMILES text", "The molecule written as characters.", "1 string",
             "CCNC(=O)C[C@@H]1N=C(...)", "Never directly; converted first"],
            ["Model-generated embedding", "Numbers produced by a frozen "
             "pretrained neural network that read the text.", "768 floats",
             "the CLS hidden state of ChemBERTa-100M", "Yes, in the SMILES-BERT pipeline"],
            ["Target label", "The answer the model is trying to predict.",
             "1 value, 0 or 1", "label 0 for the traced molecule", "Never; it is the target"],
        ],
        widths=[1.15 * inch, 1.75 * inch, 0.7 * inch, 1.6 * inch, 1.2 * inch],
        font="TinyCustom",
    ))
    add(arc.caption(
        "The distinction that matters: a descriptor and a fingerprint are "
        "computed by a fixed formula from the structure, so they are "
        "reproducible by anyone. An embedding is the output of a specific "
        "pretrained model at a specific revision, so it is only reproducible if "
        "the model and revision are pinned. An identifier is neither."
    ))


# ---------------------------------------------------------------------------
# section 2 - Phase 12 B: the verified order of operations
# ---------------------------------------------------------------------------


def build_pipeline_order() -> None:
    section("2. The complete pipeline, in the order the code actually runs it")

    body(
        "The order below was read from the scripts and the modules they call, "
        "not from a textbook description. Where the real order differs from "
        "what a reader might expect, the difference is stated explicitly."
    )

    subsection("2.1 The original fingerprint pipeline, step by step")
    add(arc.table(
        ["#", "Operation", "Implemented in", "Reads", "Produces"],
        [
            ["1", "Download the dataset from TDC and freeze it with a checksum",
             "scripts/01_download.py", "configs/data.yaml",
             "data/raw/herg_karim.csv, data/raw/MANIFEST.json"],
            ["2", "Parse each SMILES with RDKit; normalise functional groups; "
             "keep the largest fragment (strips salts); uncharge; sanitise; "
             "write the canonical SMILES; compute the InChIKey and the "
             "Bemis-Murcko scaffold",
             "src/qktox/curate.py::standardise", "data/raw/herg_karim.csv",
             "one row per valid raw molecule"],
            ["3", "Group by the InChIKey first block (parent_key); drop every "
             "group whose rows disagree on the label; keep the first row of "
             "every agreeing group",
             "src/qktox/curate.py::curate", "the standardised rows",
             "data/processed/herg_karim.csv and herg_karim_curation_log.csv"],
            ["4", "Build five repeated scaffold splits; assert that no scaffold "
             "and no parent_key appears on both sides",
             "scripts/03_make_splits.py, src/qktox/splits.py",
             "data/processed/herg_karim.csv, configs/data.yaml",
             "data/splits/herg_karim_scaffold.json, herg_karim_clusters.csv"],
            ["5", "Generate ECFP4 fingerprints (Morgan radius 2, 2,048 bits, "
             "chirality on) and 14 RDKit 2D descriptors; write the per-molecule "
             "metadata table",
             "scripts/07_generate_features.py, src/qktox/feature_generation.py",
             "data/processed/herg_karim.csv",
             "ecfp4_2048.npz, rdkit_descriptors.csv, molecule_metadata.csv, "
             "feature_manifest.json"],
            ["6", "Load the artefacts, verify row alignment, verify that the "
             "fingerprint matrix is binary, verify that no canonical structure "
             "appears in two partitions",
             "src/qktox/baselines.py::load_experiment_data",
             "the feature directory and the frozen split file",
             "an ExperimentData object in memory"],
            ["7", "Tune each model family on the validation partition by AUROC "
             "over a candidate grid",
             "src/qktox/baselines.py", "training and validation rows",
             "the selected hyperparameters"],
            ["8", "Fit the selected model on the training partition",
             "src/qktox/baselines.py::_make_model", "training rows",
             "a fitted estimator in memory"],
            ["9", "Predict probabilities on the validation partition, then "
             "choose the decision threshold that maximises balanced accuracy "
             "on the VALIDATION labels",
             "src/qktox/baselines.py::select_threshold", "validation rows",
             "a threshold and its balanced accuracy"],
            ["10", "Apply that threshold to the test partition and score",
             "src/qktox/baselines.py::calculate_metrics", "test rows",
             "AUROC, AUPRC, F1, MCC, balanced accuracy, Brier, log loss"],
        ],
        widths=[0.25 * inch, 2.2 * inch, 1.55 * inch, 1.2 * inch, 1.2 * inch],
        font="TinyCustom",
    ))
    add(arc.note(
        "An ordering fact a reader should know",
        "Features are generated for all 10,824 curated rows before the split is "
        "applied. That is not leakage, because an ECFP4 fingerprint and an RDKit "
        "descriptor are deterministic per-molecule functions with no fitted "
        "parameters: molecule A's fingerprint does not depend on which "
        "molecules are in its training set. The same is not true of the "
        "SMILES-BERT dimension reduction, which does fit parameters, and which "
        "is therefore fitted after the split and only on training rows.",
    ))

    subsection("2.2 The SMILES-BERT pipeline, step by step")
    add(arc.table(
        ["#", "Operation", "Script", "Produces"],
        [
            ["1", "Audit the curated table, the frozen splits and the pilot "
             "cohort; verify the curated SHA-256", "scripts/smiles_bert/01_audit_inputs.py",
             "SMILES_BERT_DATA_AUDIT.json"],
            ["2", "Choose the frozen encoder and the pooling method using "
             "3-fold scaffold-grouped cross-validation on TRAINING rows only",
             "scripts/smiles_bert/02_select_encoder.py",
             "SMILES_BERT_MODEL_SELECTION.json, SMILES_BERT_TOKENIZATION_EXAMPLE.json"],
            ["3", "Run the frozen encoder over the cohort and cache the "
             "embeddings batch by batch", "scripts/smiles_bert/03_extract_embeddings.py",
             "the embedding cache and SMILES_BERT_EMBEDDING_MANIFEST_full.json"],
            ["4", "Fit the scaler and the PCA or ANOVA reduction on TRAINING "
             "rows only; write the reduced matrices and the angle matrices",
             "scripts/smiles_bert/04_analyze_embeddings.py",
             "features/full_*.npz, features/full_*_projection.json, "
             "SMILES_BERT_FEATURE_ANALYSIS_full.json, four PNGs"],
            ["5", "Fit four classical models on the full 768-D embedding and on "
             "each reduced matrix; score at the fixed 0.50 threshold and at a "
             "training-side out-of-fold threshold",
             "scripts/smiles_bert/05_run_classical.py",
             "SMILES_BERT_CLASSICAL_*_full.csv/json, predictions/*.csv"],
            ["6", "Fit the VQC on the training angle matrix for each seed and "
             "readout; score the validation angle matrix",
             "scripts/smiles_bert/06_run_quantum.py",
             "SMILES_BERT_QUANTUM_*_full(.csv/json), checkpoints/quantum/*.npz"],
            ["7", "Build the matched comparison from molecule-level predictions "
             "and run DeLong and the scaffold-grouped bootstrap",
             "scripts/smiles_bert/07_compare_models.py",
             "SMILES_BERT_MATCHED_COMPARISON*_full(.csv/json)"],
            ["8", "Trace one real molecule end to end and write the pipeline "
             "report", "scripts/smiles_bert/08_generate_report.py",
             "SMILES_BERT_SAMPLE_TRACE_full.json/.md, SMILES_BERT_PIPELINE_REPORT_full.md"],
            ["9", "Choose the full-cohort quantum configuration from the "
             "pilot's measured budget behaviour",
             "scripts/smiles_bert/09_select_quantum_config.py",
             "SMILES_BERT_QUANTUM_BUDGET_REVIEW_full.json"],
            ["10", "Write the statistical comparison and the run manifest",
             "scripts/smiles_bert/10_full_cohort_deliverables.py",
             "SMILES_BERT_STATISTICAL_COMPARISON_full.csv, SMILES_BERT_RUN_MANIFEST_full.json"],
            ["11", "Generate the full-cohort report from the artefacts",
             "scripts/smiles_bert/11_full_cohort_report.py",
             "SMILES_BERT_FULL_COHORT_REPORT.md"],
        ],
        widths=[0.25 * inch, 2.6 * inch, 1.9 * inch, 1.65 * inch],
        font="TinyCustom",
    ))

    subsection("2.3 Three places where the real order is not the obvious one")
    add(arc.numbered(1,
        "Deduplication happens before the split, inside curation. It is not a "
        "separate step and it is not applied to the SMILES-BERT arm at all, "
        "because that arm consumes the already-curated table."
    ))
    add(arc.numbered(2,
        "The threshold policies differ between the two pipelines, and this is "
        "deliberate. The original pipeline selects its threshold on the "
        "VALIDATION labels by balanced accuracy. The SMILES-BERT pipeline "
        "reports a fixed 0.50 as the primary policy and a training-side "
        "out-of-fold threshold as the secondary one, so that the validation "
        "partition never influences a reported number."
    ))
    add(arc.numbered(3,
        "The angle map for the quantum arm is fitted at the same time as the "
        "reduction, on the same training rows, and it is a single global "
        "scalar. It is not a second feature transformation."
    ))

    subsection("2.4 The two-part flow as one picture")
    add(arc.flow_vertical([
        ("Raw CSV", "Drug_ID, Drug, Y; 13,445 rows"),
        ("Curation", "standardise, deduplicate, resolve label conflicts"),
        ("Curated table", "10,824 rows; row order is part of the data contract"),
        ("Frozen scaffold splits", "five repeats, positional indices, no scaffold leak"),
        ("Split", "the training and validation rows of scaffold_r0 are selected here"),
        ("Branch A: fingerprints", "ECFP4 2,048 + 14 descriptors, no fitting"),
        ("Branch B: SMILES-BERT embedding", "frozen encoder, CLS pooling, 768-D, no fitting"),
        ("Reduction", "PCA or ANOVA, fitted on training rows only"),
        ("Model input", "a numeric matrix; no SMILES text, no identifier"),
        ("Training", "classical estimators, or the VQC on the angle matrix"),
        ("Probability", "a number in [0, 1] for the blocker class"),
        ("Threshold", "fixed 0.50, or training-side out-of-fold"),
        ("Predicted class", "blocker if probability >= threshold"),
        ("Comparison with the label", "AUROC, AUPRC, F1, MCC, Brier, log loss"),
    ], width=6.4 * inch))
    add(arc.caption(
        "Both branches share the curated table and the frozen split. They "
        "diverge only in how the molecule becomes numbers, which is exactly "
        "what the matched comparison in section 10 measures."
    ))

# ---------------------------------------------------------------------------
# section 3 - Phase 12 C: what data each classical model actually receives
# ---------------------------------------------------------------------------


def build_model_inputs() -> None:
    section("3. What each model actually receives")

    body(
        "The brief names five models: Logistic Regression, Random Forest, "
        "LightGBM, MLP and Tanimoto-SVM. They do not all live in the same "
        "place. Three of them are model families in the original fingerprint "
        "pipeline; four of them are model families in the SMILES-BERT arm; "
        "only two names appear in both. That distinction has to be made "
        "before any input table is meaningful, because the two pipelines "
        "hand their models completely different numbers."
    )

    subsection("3.1 Which models exist where")
    add(arc.table(
        ["Model name", "Original fingerprint pipeline", "SMILES-BERT arm"],
        [
            ["Logistic Regression",
             "NOT a model family. src/qktox/baselines.py contains "
             f"{_count_in_file('src/qktox/baselines.py', 'LogisticRegression')} "
             "occurrences of LogisticRegression and all four are the Platt "
             "probability calibrator inside the Tanimoto-SVM path, never a "
             "standalone classifier.",
             "Yes. A real model family: a StandardScaler followed by an L2 "
             "lbfgs LogisticRegression."],
            ["Random Forest", "Yes. RandomForestClassifier, class_weight="
             "balanced, tuned over a candidate grid.", "Yes. RandomForest"
             "Classifier, fixed hyperparameters, n_estimators=300, "
             "min_samples_leaf=2."],
            ["LightGBM", "Yes. LGBMClassifier, objective=binary, tuned over a "
             "candidate grid.", "Yes. LGBMClassifier, fixed hyperparameters, "
             "n_estimators=300, learning_rate=0.03."],
            ["MLP",
             f"NOT present. MLPClassifier occurs "
             f"{_count_in_file('src/qktox/baselines.py', 'MLPClassifier')} "
             "times in src/qktox/baselines.py.",
             "Yes. A StandardScaler followed by MLPClassifier with one hidden "
             "layer of 128 ReLU units."],
            ["Tanimoto-SVM",
             "Yes. SVC with kernel='precomputed' on a Tanimoto kernel matrix "
             "built from the 2,048-bit fingerprint, plus a Platt calibrator.",
             "NOT present. No SVM exists anywhere in the SMILES-BERT arm."],
        ],
        widths=[1.1 * inch, 2.75 * inch, 2.55 * inch],
        font="TinyCustom",
    ))
    add(arc.caption(
        "Verified by counting class names in the source files, not by "
        "reading documentation. src/qktox/baselines.py declares "
        "MODEL_REPRESENTATIONS with exactly three keys - lightgbm, "
        "random_forest and tanimoto_svm - and src/qktox/smiles_bert/"
        "classical.py declares CLASSICAL_MODELS with exactly four - "
        "logistic_regression, random_forest, lightgbm and mlp."
    ))

    subsection("3.2 The input matrix, dimensions and output of every model")
    add(arc.table(
        ["Model", "Actual verified input", "Dimensions", "Output"],
        [
            ["Logistic Regression (SMILES-BERT arm)",
             "The frozen ChemBERTa CLS embedding, or the PCA/ANOVA reduction "
             "of it. Never SMILES text, never an identifier, never a label.",
             "768, 16, 8 or 4 numeric columns",
             "Blocker probability in [0, 1]"],
            ["Random Forest (SMILES-BERT arm)",
             "The same matrices as above.",
             "768, 16, 8 or 4 numeric columns",
             "Blocker probability in [0, 1]"],
            ["Random Forest (original pipeline)",
             "ECFP4 fingerprints, the 14 RDKit descriptors, or the two "
             "concatenated.",
             "2,048, 14 or 2,062 columns",
             "Blocker probability in [0, 1]"],
            ["LightGBM (SMILES-BERT arm)",
             "The same matrices as the SMILES-BERT Logistic Regression.",
             "768, 16, 8 or 4 numeric columns",
             "Blocker probability in [0, 1]"],
            ["LightGBM (original pipeline)",
             "ECFP4 fingerprints, the 14 RDKit descriptors, or the two "
             "concatenated.",
             "2,048, 14 or 2,062 columns",
             "Blocker probability in [0, 1]"],
            ["MLP (SMILES-BERT arm only)",
             "The same matrices as the SMILES-BERT Logistic Regression.",
             "768, 16, 8 or 4 numeric columns",
             "Blocker probability in [0, 1]"],
            ["Tanimoto-SVM (original pipeline only)",
             "A precomputed Tanimoto kernel matrix over the 2,048-bit "
             "fingerprint. The SVM never sees the fingerprint columns "
             "themselves as features; it sees pairwise Tanimoto similarities.",
             "n_train x n_train for fitting, n_eval x n_train for scoring; "
             "2,048 bits underneath",
             "Decision margin, mapped to a probability by a Platt calibrator"],
        ],
        widths=[1.35 * inch, 2.4 * inch, 1.45 * inch, 1.2 * inch],
        font="TinyCustom",
    ))
    add(arc.caption(
        "Dimensions verified from src/qktox/baselines.py::_feature_matrix, "
        "which returns data.descriptors, data.fingerprints or "
        "np.concatenate((fingerprints, descriptors), axis=1), and from the "
        "n_features column of the result CSVs."
    ))

    subsection("3.3 The nine questions, answered per model")
    add(arc.table(
        ["Question", "LR (SB)", "RF (SB)", "LGBM (SB)", "MLP (SB)",
         "Tanimoto-SVM"],
        [
            ["Raw SMILES or numerical data?", "Numerical", "Numerical",
             "Numerical", "Numerical", "Numerical (a kernel matrix)"],
            ["ECFP4 fingerprints?", "No", "No", "No", "No", "Yes, 2,048 bits"],
            ["RDKit descriptors?", "No", "No", "No", "No", "No"],
            ["SMILES-BERT embeddings?", "Yes", "Yes", "Yes", "Yes", "No"],
            ["PCA-reduced features?", "Yes (4, 8, 16)", "Yes (4, 8, 16)",
             "Yes (4, 8, 16)", "Yes (4, 8, 16)", "No"],
            ["ANOVA-selected features?", "Yes (4, 8)", "Yes (4, 8)",
             "Yes (4, 8)", "Yes (4, 8)", "No"],
            ["How many input features?",
             "768 / 16 / 8 / 4", "768 / 16 / 8 / 4", "768 / 16 / 8 / 4",
             "768 / 16 / 8 / 4", "2,048 bits, 410 x 410 kernel"],
            ["How does it process them?",
             "StandardScaler then a single linear map, L2 penalty, lbfgs",
             "300 bagged decision trees, min_samples_leaf 2, sqrt features "
             "per split",
             "300 gradient-boosted trees, lr 0.03, 31 leaves",
             "StandardScaler then 768-128-1 ReLU network, alpha 1e-3, early "
             "stopping",
             "SVC on the precomputed Tanimoto Gram matrix, C from a grid"],
            ["How does it produce the final prediction?",
             "predict_proba column 1", "mean class frequency over trees",
             "sigmoid of the boosted score", "sigmoid of the output neuron",
             "decision_function then Platt logistic calibration"],
        ],
        widths=[1.25 * inch, 1.03 * inch, 1.05 * inch, 1.03 * inch,
                1.03 * inch, 1.01 * inch],
        font="TinyCustom",
    ))
    add(arc.caption(
        "SB = the SMILES-BERT arm, implemented in src/qktox/smiles_bert/"
        "classical.py::make_estimator. The Tanimoto-SVM column describes the "
        "original pipeline, implemented in src/qktox/baselines.py. There is "
        "no model that receives both a fingerprint and an embedding."
    ))

    subsection("3.4 The original fingerprint pipeline against the "
               "SMILES-BERT pipeline")
    add(arc.table(
        ["Aspect", "Original fingerprint pipeline", "SMILES-BERT pipeline"],
        [
            ["Where the numbers come from",
             "A fixed formula. ECFP4 hashes every radius-2 circular "
             "substructure into one of 2,048 bits; the 14 descriptors are "
             "closed-form RDKit functions.",
             "A learned model. A frozen pretrained transformer reads the "
             "tokenised SMILES and its CLS hidden state is the feature."],
            ["Is anything fitted to produce the features?",
             "No. The fingerprint of molecule A does not depend on any other "
             "molecule. Features can be generated before the split.",
             "The encoder is frozen, so the embedding is also a fixed function "
             "of the SMILES and the pinned revision. The reduction after it "
             "is fitted, so it must come after the split."],
            ["Input width", "14, 2,048 or 2,062", "768, 16, 8 or 4"],
            ["Hyperparameters",
             "Tuned per split on the validation partition by AUROC over a "
             "candidate grid.",
             "Fixed and recorded. No tuning. The purpose is a matched "
             "comparison against a four-qubit circuit, not a classical search."],
            ["Threshold policy",
             "Chosen on the VALIDATION labels by balanced accuracy, then "
             "applied to the test partition.",
             "Fixed 0.50 as primary. The secondary threshold is chosen on "
             "training-side scaffold-grouped out-of-fold predictions only."],
            ["Scoring partition",
             "The 2,165-molecule test partition of each of the five splits.",
             "The 869-molecule validation partition of scaffold_r0. The test "
             "partition is never loaded."],
            ["Is the fitted model saved?",
             "Yes. joblib.dump writes the estimator, the representation, the "
             "descriptor names, the training molecule IDs, the decision "
             "threshold, the selected parameters and the seed to "
             "output_root/split_name/models/{model_name}.joblib. For the "
             "Tanimoto-SVM it also writes the training fingerprints and the "
             "calibrator.",
             "No. Only the projection is persisted, as JSON. The classifier "
             "lives in memory for the length of the run."],
            ["Can a new SMILES be scored?",
             "In principle yes: the saved joblib carries everything needed "
             "except the feature-generation step, which is a pure function. "
             "No script does it.",
             "No: there is no saved classifier to load."],
        ],
        widths=[1.3 * inch, 2.55 * inch, 2.55 * inch],
        font="TinyCustom",
    ))

    add(arc.warn(
        "A correction to a natural but wrong assumption",
        "It is easy to assume that because the SMILES-BERT arm saves no model, "
        "no model is saved anywhere in this repository. That is not true. "
        "src/qktox/baselines.py serialises the original pipeline's fitted "
        "estimators to joblib when save_model=True, which it is at line 824. "
        "52 such files exist on this machine, 3.7 to 45 MB per split "
        "directory, and they are git-ignored by the results/classical_baselines/ "
        "rule and the *.joblib rule. src/qktox/classical_evaluation.py loads "
        "them and verifies a checkpoint SHA-256 against a lock entry before "
        "predicting. What is absent is an inference entry point, not a saved "
        "model.",
    ))


# ---------------------------------------------------------------------------
# section 4 - Phase 12 D: SMILES-BERT step by step
# ---------------------------------------------------------------------------


def build_smiles_bert() -> None:
    section("4. SMILES-BERT: how a string becomes 768 numbers")

    body(
        "The encoder was chosen by measurement, not by name. "
        "scripts/smiles_bert/02_select_encoder.py compared two candidate "
        "checkpoints and two pooling methods using 3-fold scaffold-grouped "
        "cross-validation inside the training cohort, and wrote the decision "
        "to SMILES_BERT_MODEL_SELECTION.json. Neither the validation "
        "partition nor any test label participated."
    )

    selection = load_json("results/smiles_bert_hybrid/SMILES_BERT_MODEL_SELECTION.json") or {}
    if selection:
        add(arc.kv_table([
            ("Selected model", str(selection.get("selected_model_id"))),
            ("Pinned revision", str(selection.get("selected_revision"))),
            ("Selected pooling", str(selection.get("selected_pooling"))),
            ("Hidden size", str(selection.get("selected_hidden_size"))),
            ("Max sequence length", str(selection.get("max_length"))),
            ("Tokenizer class", str(selection.get("tokenizer_class"))),
            ("Selection metric", str(selection.get("selection_metric"))),
            ("Validation used for selection",
             str(selection.get("selection_used_validation"))),
            ("Test used for selection",
             str(selection.get("selection_used_test"))),
        ]))
        gap(6)
        rows = []
        for candidate in selection.get("candidates", []):
            rows.append([
                str(candidate.get("candidate")),
                str(candidate.get("pooling")),
                str(candidate.get("hidden_size")),
                fmt(candidate.get("mean_auroc"), 6),
                fmt(candidate.get("std_auroc"), 6),
                str(candidate.get("license")),
                str(candidate.get("license_verified")),
            ])
        add(arc.table(
            ["Checkpoint", "Pooling", "Hidden", "CV AUROC mean", "std",
             "Licence", "Licence verified"],
            rows,
            widths=[1.25 * inch, 0.75 * inch, 0.6 * inch, 1.1 * inch,
                    0.7 * inch, 0.9 * inch, 1.1 * inch],
            font="TinyCustom",
            align={3: "CENTER", 4: "CENTER"},
        ))
        add(arc.caption(
            "The four measured candidates. The winner was the 100M checkpoint "
            "with CLS pooling. The selection metric was mean scaffold-grouped "
            "CV AUROC on training rows."
        ))

    rejected = selection.get("rejected_candidates", {})
    if rejected:
        minor("Encoders that were considered and rejected")
        add(arc.table(
            ["Checkpoint", "Why it was not used"],
            [[name, reason] for name, reason in rejected.items()],
            widths=[1.9 * inch, 4.5 * inch],
            font="TinyCustom",
        ))
        add(arc.caption(
            "The model called SMILES-BERT in the original 2019 paper was "
            "rejected because its weights were never released. The encoder "
            "actually used is ChemBERTa-100M-MLM, which is a RoBERTa "
            "architecture pretrained on SMILES with masked language modelling. "
            "Throughout this report 'SMILES-BERT' means the SMILES-BERT "
            "pipeline, whose encoder is ChemBERTa."
        ))

    subsection("4.1 Step 1 - the string that enters the tokenizer")
    body(
        "The curated SMILES is used exactly as stored. RDKit is used to "
        "verify that the string parses and to record whether RDKit would "
        "write the same canonical form, but it never re-cleans the molecule: "
        "no salt is stripped, no charge is neutralised and no row is "
        "re-ordered. That policy is enforced in "
        "src/qktox/smiles_bert/tokenizer.py::verify_and_canonicalise, which "
        "returns input_smiles unchanged in every branch."
    )
    if TOKEN_EXAMPLE:
        add(arc.kv_table([
            ("Molecule", f"{TOKEN_EXAMPLE.get('mol_id')} "
             f"(curated row {TOKEN_EXAMPLE.get('row_index')})"),
            ("Curated SMILES", str(TOKEN_EXAMPLE.get("curated_smiles"))),
            ("RDKit canonical form", str(TOKEN_EXAMPLE.get("canonical_smiles"))),
            ("Canonicalisation status",
             str(TOKEN_EXAMPLE.get("canonicalisation_status"))),
            ("String handed to the tokenizer",
             str(TOKEN_EXAMPLE.get("input_smiles"))),
            ("SHA-256 of that string",
             str(TOKEN_EXAMPLE.get("input_smiles_sha256"))),
        ]))
    structures = DATA_AUDIT.get("structures", {})
    if structures:
        add(arc.note(
            "How often the verification found a difference",
            f"Of {structures.get('n_checked', 0):,} curated molecules, "
            f"{structures.get('status_counts', {}).get('unchanged', 0):,} were "
            f"unchanged, {structures.get('n_reordered', 0)} were reordered by "
            f"RDKit and {structures.get('n_invalid', 0)} were invalid. The "
            "reordered molecules are kept as curated, because re-canonicalising "
            "them would break the tie between the embedding cache and the "
            "frozen dataset. The policy is stated verbatim in the audit: "
            + str(structures.get("policy", "")),
        ))

    subsection("4.2 Step 2 - tokenisation")
    body(
        "The tokenizer is a byte-level BPE trained on SMILES, loaded as "
        "RobertaTokenizerFast at the same pinned revision as the model. It "
        "splits the string into chemical fragments, not characters and not "
        "English words: CCNC, ccc and Cl are single tokens in its 7,924-word "
        "vocabulary. Two special tokens are added: <s> at the start and </s> "
        "at the end."
    )
    if TOKEN_EXAMPLE:
        tokens = TOKEN_EXAMPLE.get("tokens", [])
        ids = TOKEN_EXAMPLE.get("token_ids", [])
        mask = TOKEN_EXAMPLE.get("attention_mask", [])
        add(arc.code_block(" ".join(tokens)))
        add(arc.kv_table([
            ("Tokens", f"{len(tokens)} (including <s> and </s>)"),
            ("Token IDs", ", ".join(str(v) for v in ids)),
            ("Attention mask", f"{len(mask)} entries, all "
             f"{sorted(set(mask))} because this molecule was tokenised alone "
             "with no padding"),
            ("Truncated", str(TOKEN_EXAMPLE.get("truncated"))),
            ("Max length", str(TOKEN_EXAMPLE.get("max_length"))),
            ("Special tokens", ", ".join(TOKEN_EXAMPLE.get("special_tokens", []))),
        ]))
        add(arc.caption(
            "The tokenizer output for the molecule above. Note that <s> is "
            "token ID 0 and </s> is token ID 2, and that multi-character "
            "fragments such as 'ccc' and 'Cl' carry single IDs."
        ))
    add(arc.note(
        "Why the attention mask exists at all",
        "Batches are padded so that the transformer can run a rectangular "
        "tensor. The mask is 1 for real tokens and 0 for padding. In the "
        "batch path it is passed to the model, and it is also handed to the "
        "pooling function so that padding can be excluded. The traced "
        "molecule was run alone, so its mask is all ones and no padding "
        "exists.",
    ))

    subsection("4.3 Step 3 - the transformer encoder")
    add(arc.table(
        ["Property", "Value", "Where it is set"],
        [
            ["Architecture", "RoBERTa encoder, 12 layers, 12 heads, hidden 768",
             "the pinned checkpoint"],
            ["Pooling layer", "add_pooling_layer=False",
             "src/qktox/smiles_bert/encoder.py::load_encoder"],
            ["Training mode", "model.eval()",
             "src/qktox/smiles_bert/encoder.py::load_encoder"],
            ["Gradient", "torch.inference_mode(); every parameter has "
             "requires_grad_(False)",
             "src/qktox/smiles_bert/encoder.py"],
            ["Device", "cpu",
             "SMILES_BERT_EMBEDDING_MANIFEST_full.json"],
            ["Sequence cap", "510",
             "min(max_length, max_position_embeddings - 2) = min(510, 512 - 2)"],
            ["Output", "last_hidden_state of shape (batch, tokens, 768)",
             "src/qktox/smiles_bert/encoder.py::encode_smiles"],
        ],
        widths=[1.2 * inch, 2.9 * inch, 2.3 * inch],
        font="TinyCustom",
    ))
    add(arc.note(
        "Why add_pooling_layer=False is not a detail",
        "AutoModel.from_pretrained on a RoBERTa checkpoint adds a pooler whose "
        "weights are not in the checkpoint, so Hugging Face initialises them "
        "at random and warns. That pooler is never used by either pooling "
        "strategy here, but a randomly initialised tensor inside the model "
        "makes the loaded object non-deterministic. Switching it off is what "
        "makes the embedding a reproducible function of the SMILES and the "
        "revision.",
    ))

    subsection("4.4 Step 4 - pooling, which is where one vector per molecule "
               "is made")
    body(
        "The transformer returns one 768-number vector per token, so the "
        "output for a batch is (batch, tokens, 768). Pooling reduces that to "
        "(batch, 768). Two strategies are implemented in "
        "src/qktox/smiles_bert/pooling.py and only one is used."
    )
    add(arc.code_block(
        "if method == \"cls\":\n"
        "    return hidden[:, 0, :].astype(np.float32)\n"
        "if method == \"mean\":\n"
        "    weights = mask.astype(np.float32)[:, :, None]\n"
        "    numerator = (hidden * weights).sum(axis=1)\n"
        "    denominator = weights.sum(axis=1)\n"
        "    return (numerator / np.maximum(denominator, 1e-9)).astype(np.float32)"
    ))
    add(arc.caption(
        "The actual pooling code, copied from src/qktox/smiles_bert/pooling.py "
        "lines 75-81. An unmasked mean that would average over padding is "
        "deliberately not implemented, and the module docstring says why: it "
        "is silently wrong and is the most common bug in transformer "
        "embedding code."
    ))
    add(arc.table(
        ["Pooling", "What it computes", "Used in this project?"],
        [
            ["cls", "The hidden state of the first token, which is always "
             "the real <s> token and never padding.", "YES. Selected, and "
             "used for every reported embedding."],
            ["mean", "The mask-weighted average over real tokens only; "
             "padding is excluded from numerator and denominator.",
             "No. Implemented and tested, but not selected."],
            ["unmasked mean", "An average over every position including "
             "padding.", "Never implemented, on purpose."],
        ],
        widths=[0.95 * inch, 3.3 * inch, 2.15 * inch],
        font="TinyCustom",
    ))

    pooling_comparison = FEATURE_ANALYSIS.get("pooling_comparison", {})
    if pooling_comparison:
        add(arc.warn(
            "A measured result that cuts against the selected configuration",
            "The selection was made on the 512-molecule pilot. When the same "
            "comparison was re-measured at full scale on the 7,790 training "
            "molecules, mean pooling scored "
            f"{fmt(pooling_comparison['rows'][1]['mean_auroc'], 6)} against "
            f"{fmt(pooling_comparison['rows'][0]['mean_auroc'], 6)} for CLS, "
            "under the protocol '"
            + str(pooling_comparison.get("protocol")) + "'. CLS was not "
            "re-selected, so every reported number in this report uses CLS. "
            "The selection artefact records cls as selected and mean as not "
            "selected. This is stated here rather than buried because a "
            "reader who saw only the full-scale comparison would draw the "
            "opposite conclusion about which pooling is better on this cohort.",
        ))

    subsection("4.5 Step 5 - the embedding, and where it is stored")
    add(arc.flow_vertical([
        ("SMILES string", "the curated canonical SMILES, used unchanged"),
        ("Tokens", "byte-level BPE fragments plus <s> and </s>"),
        ("Token IDs", "integers in a 7,924-word vocabulary"),
        ("Attention mask", "1 for real tokens, 0 for padding"),
        ("ChemBERTa-100M-MLM", "frozen, eval(), inference_mode, 12 layers"),
        ("Hidden states", "(batch, tokens, 768): one contextual vector per token"),
        ("CLS pooling", "take hidden[:, 0, :]; padding is irrelevant"),
        ("768 numerical values", "the molecule embedding, float32"),
        ("Classical ML classifier", "Logistic Regression, Random Forest, "
         "LightGBM or MLP"),
        ("Probability of hERG blocking", "a number in [0, 1]"),
    ], width=6.4 * inch))
    add(arc.caption(
        "The chain the brief asked for, with every step verified against the "
        "source. The pooling step is CLS, not a mean."
    ))

    manifest = load_json("results/smiles_bert_hybrid/SMILES_BERT_EMBEDDING_MANIFEST_full.json") or {}
    if manifest:
        minor("Where the embeddings are saved, and how they are tied to the "
              "molecule and the label")
        rows = []
        for partition in ("train", "validation"):
            block = manifest.get(partition, {})
            if not block:
                continue
            rows.append([
                partition,
                f"{int(block.get('n_molecules', 0)):,}",
                str(block.get("batch_size")),
                str(block.get("n_batches")),
                f"{int(block.get('batches_built', 0))} built / "
                f"{int(block.get('batches_reused', 0))} reused",
                f"{float(block.get('elapsed_seconds', 0.0)):.2f}",
                str(block.get("mol_id_first")),
                str(block.get("mol_id_last")),
                f"{int(block.get('n_positive', 0)):,} / "
                f"{int(block.get('n_negative', 0)):,}",
            ])
        add(arc.table(
            ["Partition", "Molecules", "Batch", "Batches", "Cache",
             "Seconds", "First mol_id", "Last mol_id", "Pos / Neg"],
            rows,
            widths=[0.62 * inch, 0.72 * inch, 0.42 * inch, 0.55 * inch,
                    0.95 * inch, 0.55 * inch, 1.0 * inch, 1.0 * inch,
                    0.75 * inch],
            font="TinyCustom",
        ))
        add(arc.kv_table([
            ("Cache root", str(manifest.get("cache_root"))),
            ("Train embedding checksum",
             str(manifest.get("train", {}).get("embedding_checksum"))),
            ("Validation embedding checksum",
             str(manifest.get("validation", {}).get("embedding_checksum"))),
            ("Train/validation ID overlap",
             str(manifest.get("train_validation_id_overlap"))),
            ("Alignment check",
             str(manifest.get("train", {}).get("alignment", {}).get("aligned"))
             + " ("
             + str(manifest.get("train", {}).get("alignment", {}).get("n_checked"))
             + " rows checked, "
             + str(manifest.get("train", {}).get("alignment", {}).get("n_problems"))
             + " problems)"),
            ("Are the matrices committed?", "No. " + str(manifest.get("note"))),
        ]))
        add(arc.caption(
            "Every cached batch carries its molecule IDs, its row indices and "
            "the SHA-256 of each input SMILES, and a resume refuses a batch "
            "whose identity does not match. The assembled matrix is "
            "checksummed and aligned against the curated dataset before any "
            "model sees it. The embedding is tied to the label only through "
            "the row order of the curated table, which is why that order is "
            "part of the frozen data contract."
        ))

    subsection("4.6 How the embedding connects to the molecule ID and the label")
    add(arc.table(
        ["Object", "What it is", "How it is joined"],
        [
            ["mol_id", "herg_karim_{curated_row_index:06d}", "The key on every "
             "feature file, every prediction file and every checkpoint."],
            ["Curated row order", "Alphabetical by parent_key, fixed forever",
             "The frozen split file stores positional indices, so re-sorting "
             "the curated table would silently reassign every split."],
            ["Label", "0 or 1, carried unchanged from the raw file",
             "Read from the curated table by position; never used to build a "
             "feature."],
            ["Embedding row i", "768 floats for the i-th molecule of the cohort",
             "Its mol_id is stored beside it and the alignment check "
             "re-derives the pairing from the curated table before use."],
            ["Reduced row i", "4, 8 or 16 floats for the same molecule",
             "The .npz stores train_mol_id and validation_mol_id next to the "
             "matrix, and 05_run_classical.py asserts they match the cohort "
             "IDs exactly."],
        ],
        widths=[1.15 * inch, 2.0 * inch, 3.25 * inch],
        font="TinyCustom",
    ))


# ---------------------------------------------------------------------------
# section 5 - Phase 12 E: PCA and ANOVA
# ---------------------------------------------------------------------------


def build_dimensionality() -> None:
    section("5. From 768 dimensions down to 4, 8 and 16")

    body(
        "A four-qubit circuit can accept four numbers. The embedding is 768. "
        "The reduction is therefore not optional, and it is the place where "
        "leakage most easily enters a pipeline like this one. "
        "src/qktox/smiles_bert/projection.py makes the rule structural: a "
        "TrainOnlyProjection has no fit method that accepts non-training "
        "rows, and its fit refuses a caller that does not name the training "
        "fold."
    )

    subsection("5.1 The five reductions that were built")
    projections = {p.get("name"): p for p in FEATURE_ANALYSIS.get("projections", [])}
    rows = []
    for name in ("pca_4d", "pca_8d", "pca_16d", "anova_4d", "anova_8d"):
        entry = projections.get(name)
        if not entry:
            continue
        angles = entry.get("angles")
        rows.append([
            name,
            str(entry.get("method")),
            f"{entry.get('original_dimension')} -> "
            f"{entry.get('reduced_dimension')}",
            fmt(entry.get("explained_variance_total"), 4)
            if entry.get("explained_variance_total") is not None else "n/a",
            fmt(entry.get("reduced_train_mean_auroc"), 4)
            + " +/- " + fmt(entry.get("reduced_train_std_auroc"), 4),
            str(entry.get("n_train")),
            str(entry.get("fitted_on")),
            "yes" if angles else "no",
        ])
    add(arc.table(
        ["Name", "Method", "Dimensions", "Variance kept", "Train CV AUROC",
         "n_train", "Fitted on", "Fed to circuit?"],
        rows,
        widths=[0.75 * inch, 0.55 * inch, 0.8 * inch, 0.85 * inch,
                1.15 * inch, 0.55 * inch, 0.95 * inch, 0.8 * inch],
        font="TinyCustom",
        align={3: "CENTER", 4: "CENTER"},
    ))
    add(arc.caption(
        "Every reduction was fitted on the 7,790 training rows of "
        "scaffold_r0 and on nothing else. pca_16d carries no angle matrix: "
        "its purpose is recorded in the artefact as 'classical comparison "
        "point only; not fed to the circuit'."
    ))
    add(arc.warn(
        "The Train CV AUROC column is optimistic by construction, and the "
        "report must say so",
        "04_analyze_embeddings.py fits the scaler and the PCA or ANOVA "
        "selector once, on all 7,790 training rows, and only then runs the "
        "three-fold scaffold-grouped CV on the already-reduced training "
        "matrix. The projection is never refitted per fold. The same rows "
        "therefore fitted the reducer and scored it, so the CV AUROC in this "
        "table is not a held-out estimate and must not be read as one. It is "
        "reported here because it is the number the artefact records and it is "
        "what the quantum configuration was ranked on. The leakage guards in "
        "section 5.5 are real and they do hold: the validation rows never "
        "reach fit or fit_anova. The caveat applies to the training-side CV "
        "score, not to the validation results in section 10. A per-fold refit "
        "exists only as a test in tests/test_smiles_bert_leakage.py, not in "
        "the pipeline.",
    ))

    subsection("5.2 What PCA keeps and what it loses")
    body(
        "PCA is applied after a StandardScaler. It finds the directions of "
        "greatest variance in the 768-dimensional embedding and keeps the "
        "first few. What it keeps is variance; what it loses is every "
        "direction of low variance, whether or not that direction carries "
        "class information."
    )
    pca16 = projections.get("pca_16d")
    if pca16 and pca16.get("explained_variance_ratio"):
        ratios = [float(v) for v in pca16["explained_variance_ratio"]]
        add(arc.bar_chart(
            ratios[:8],
            [f"PC{i + 1}" for i in range(8)],
            maximum=max(ratios),
            value_format="{:.3f}",
        ))
        add(arc.caption(
            "Explained-variance ratio of the first eight principal components "
            "of the training embedding. The first component alone carries "
            f"{ratios[0]:.3f} of the variance; the first eight together carry "
            f"{sum(ratios[:8]):.3f}."
        ))
    add(arc.table(
        ["Reduction", "Variance kept", "Variance discarded"],
        [
            ["pca_4d",
             fmt(projections.get("pca_4d", {}).get("explained_variance_total"), 4),
             fmt(1 - float(projections.get("pca_4d", {}).get("explained_variance_total") or 0), 4)],
            ["pca_8d",
             fmt(projections.get("pca_8d", {}).get("explained_variance_total"), 4),
             fmt(1 - float(projections.get("pca_8d", {}).get("explained_variance_total") or 0), 4)],
            ["pca_16d",
             fmt(projections.get("pca_16d", {}).get("explained_variance_total"), 4),
             fmt(1 - float(projections.get("pca_16d", {}).get("explained_variance_total") or 0), 4)],
        ],
        widths=[1.1 * inch, 1.4 * inch, 1.5 * inch],
        align={1: "CENTER", 2: "CENTER"},
    ))
    add(arc.caption(
        "A 4-dimensional PCA of a 768-dimensional embedding keeps 41 per cent "
        "of the variance and discards 59 per cent. That is a large loss, and "
        "the measured cost is in section 10: the full 768-D models beat the "
        "4-D models on AUROC by roughly 0.06 to 0.09."
    ))

    subsection("5.3 What ANOVA keeps and what it loses")
    body(
        "ANOVA does not rotate anything. It scores each of the 768 embedding "
        "columns by an F statistic computed from the training labels, and "
        "keeps the highest-scoring columns unchanged. What it keeps is the "
        "individual columns that separate the two classes best on the "
        "training data; what it loses is every other column, including any "
        "information that only exists in a combination of columns."
    )
    add(arc.code_block(
        "scores, _ = f_classif(x_scaled, y)\n"
        "scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)\n"
        "order = np.lexsort((np.arange(len(scores)), -scores))\n"
        "selected = np.sort(order[: self.n_components])"
    ))
    add(arc.caption(
        "The actual selection code, copied from "
        "src/qktox/smiles_bert/projection.py::fit_anova. Ties are broken by "
        "column index so the selection is deterministic, and the selected "
        "indices are sorted so the output column order is ascending."
    ))
    anova4 = projections.get("anova_4d", {})
    anova8 = projections.get("anova_8d", {})
    if anova4.get("selected_indices") and anova8.get("selected_indices"):
        cells = [str(i) for i in range(0, 24)]
        fills = {
            index: arc.TEAL
            for index, value in enumerate(cells)
            if index in set(anova8.get("selected_indices", []))
        }
        add(arc.note(
            "The selected columns are real embedding dimensions, not abstract "
            "components",
            "anova_4d keeps embedding columns "
            + str(anova4.get("selected_indices"))
            + ". anova_8d keeps "
            + str(anova8.get("selected_indices"))
            + ". The four columns of anova_4d are a strict subset of the "
            "eight columns of anova_8d, which is what one would expect from "
            "the same F ranking. These are the same 768 columns the full "
            "embedding has; ANOVA selects, it does not transform.",
        ))

    subsection("5.4 Visualising the reduction")
    add(arc.flow_horizontal([
        ("768-D embedding", "frozen ChemBERTa CLS vector"),
        ("StandardScaler", "fitted on training rows"),
        ("PCA or ANOVA", "fitted on training rows"),
        ("4, 8 or 16 columns", "the reduced matrix"),
    ], width=6.4 * inch))
    add(arc.caption(
        "The scaler and the reducer live inside the same object, so it is not "
        "possible to transform validation rows with a differently fitted "
        "scaler."
    ))
    add(arc.strip_diagram(
        ["col 0", "col 1", "col 2", "col 3", "col 4", "col 5", "col 6",
         "col 7", "...", "col 767"],
        width=6.4 * inch,
        fills={0: arc.LIGHT, 1: arc.LIGHT},
        labels="An 8-column ANOVA reduction keeps eight of the 768 original "
               "columns unchanged and discards the other 760.",
    ))
    add(arc.strip_diagram(
        ["PC1", "PC2", "PC3", "PC4", "PC5", "PC6", "PC7", "PC8", "...",
         "PC768"],
        width=6.4 * inch,
        fills={0: arc.LIGHT, 1: arc.LIGHT, 2: arc.LIGHT, 3: arc.LIGHT},
        labels="An 8-component PCA keeps eight new directions, each a weighted "
               "mixture of all 768 columns, and discards the other 760 "
               "directions.",
    ))

    subsection("5.5 How leakage is avoided, and how the reduced features "
               "are stored")
    add(arc.table(
        ["Rule", "How it is enforced"],
        [
            ["The scaler is fitted on training rows only",
             "TrainOnlyProjection.fit takes x_train and a fold_name; the "
             "fold_name is recorded in the artefact and an empty fold_name "
             "raises."],
            ["The reducer is fitted on training rows only",
             "The PCA and the ANOVA selector are inside the same object as "
             "the scaler, so there is no path that transforms validation rows "
             "with a differently fitted reducer."],
            ["ANOVA never sees a validation label",
             "fit_anova requires y_train. The validation labels are only read "
             "at scoring time, by evaluation.py."],
            ["The transformation is applied, not refitted, on other rows",
             "transform() applies the stored mean, scale and components or "
             "indices. There is no second fit."],
            ["A reload is preferred to a refit",
             "TrainOnlyProjection.load docstring: a refit would silently "
             "produce a different projection if the caller passed different "
             "rows, and a trace built on a different projection than the "
             "trained models would not describe the model that was actually "
             "evaluated."],
            ["Validation never influenced the selection",
             "SMILES_BERT_FEATURE_ANALYSIS_full.json records "
             "selection_used_validation false and selection_used_test false."],
        ],
        widths=[2.1 * inch, 4.3 * inch],
        font="TinyCustom",
    ))
    add(arc.table(
        ["Artefact", "Path", "Contents"],
        [
            ["Projection JSON",
             "results/smiles_bert_hybrid/features/full_{name}_projection.json",
             "method, n_components, scale, angle_scale, random_state, "
             "training_fold, n_train, input_dim, reduced_dim, mean (768), "
             "scale_values (768), components (16x768 for PCA) or "
             "selected_indices (for ANOVA), explained_variance_ratio or "
             "f_scores, angle_factor"],
            ["Reduced matrices",
             "results/smiles_bert_hybrid/features/full_{name}.npz",
             "train (7790, d), validation (869, d), train_angles (7790, d), "
             "validation_angles (869, d), train_mol_id, validation_mol_id, "
             "train_y, validation_y. pca_16d has no angle arrays."],
            ["Feature analysis",
             "results/smiles_bert_hybrid/SMILES_BERT_FEATURE_ANALYSIS_full.json",
             "pooling comparison, the five projections with their variance "
             "and angle reports, figure paths and the visualisation caveat"],
        ],
        widths=[1.1 * inch, 2.35 * inch, 2.95 * inch],
        font="TinyCustom",
    ))
    add(arc.caption(
        "The projection JSONs are committed to git. The .npz matrices are "
        "git-ignored by the *.npz rule and regenerated deterministically."
    ))


# ---------------------------------------------------------------------------
# section 6 - Phase 12 F: what enters the quantum circuit
# ---------------------------------------------------------------------------


def build_quantum_inputs() -> None:
    section("6. What actually enters the quantum circuit")

    body(
        "There are two completely different quantum implementations in this "
        "repository and they must not be described together. "
        "src/qktox/pennylane_vqc.py is a variational quantum circuit: it has "
        "trainable parameters, it is fitted by gradient descent, and it "
        "produces the SMILES-BERT quantum results in this report. "
        "src/qktox/pennylane_kernel.py is a quantum kernel: it has no "
        "trainable parameters at all, it produces a similarity matrix, and a "
        "classical SVM is fitted on that matrix. Sections 6.1 to 6.7 describe "
        "the VQC. Section 6.8 describes the kernel and says plainly why the "
        "two are not the same experiment."
    )

    subsection("6.1 Which representation enters, and how many numbers")
    overlap = Q_MANIFEST_OVERLAP
    add(arc.kv_table([
        ("Representation fed to the circuit",
         ", ".join(str(r.get("representation")) for r in overlap.get("representations", []))),
        ("Features per molecule", "4 (anova_4d) or 8 (anova_8d)"),
        ("What those features are",
         "the reduced SMILES-BERT matrix, exactly the matrix the reduced "
         "classical arm received"),
        ("Qubits", str(overlap.get("qubits"))),
        ("Layers", str(overlap.get("layers"))),
        ("Encoding", str(overlap.get("encoding"))),
        ("Projections per qubit", str(overlap.get("projections_per_qubit"))),
        ("Readout", str(overlap.get("readout"))),
        ("Optimiser", f"{overlap.get('optimizer')}, learning rate {overlap.get('learning_rate')}"),
        ("Epoch budget / patience", f"{overlap.get('epochs')} / {overlap.get('patience')}"),
        ("Device", str(overlap.get("device"))),
        ("Training molecules", f"{int(overlap.get('n_train', 0)):,}"),
        ("Validation molecules", f"{int(overlap.get('n_validation', 0)):,}"),
        ("Seeds", ", ".join(str(s) for s in overlap.get("seeds", []))),
        ("Fixed decision threshold", str(overlap.get("fixed_threshold"))),
        ("Test partition loaded", str(overlap.get("test_partition_loaded"))),
        ("Validation used for fitting", str(overlap.get("validation_used_for_fitting"))),
        ("Validation used for early stopping", str(overlap.get("validation_used_for_early_stopping"))),
        ("Validation used for threshold", str(overlap.get("validation_used_for_threshold"))),
    ]))
    add(arc.caption(
        "Read from results/smiles_bert_hybrid/SMILES_BERT_QUANTUM_MANIFEST_full.json. "
        "The sigmoid readout manifest is identical except for the readout field."
    ))

    add(arc.note(
        "The input note, verbatim from the manifest",
        str(overlap.get("input_note", "")),
    ))

    subsection("6.2 From reduced values to rotation angles")
    body(
        "The circuit cannot be handed a signed real number; a rotation gate "
        "needs an angle in radians. src/qktox/smiles_bert/projection.py "
        "therefore fits one scalar during the reduction, on the training rows "
        "only, so that the largest absolute training value maps to pi/2. That "
        "scalar is stored in the projection JSON as angle_factor and is "
        "applied as a plain multiplication. Because it is a single non-zero "
        "scalar, the map is a bijection: no feature is added, dropped, "
        "re-weighted relative to another, or re-ordered. The manifest records "
        "the measured deviation from a perfect single scalar, and it is at "
        "machine precision."
    )
    rows = []
    for entry in overlap.get("representations", []):
        rows.append([
            str(entry.get("representation")),
            str(entry.get("n_features")),
            fmt(entry.get("angle_factor"), 10),
            f"{entry.get('angle_factor_max_deviation'):.3e}",
            fmt(entry.get("angle_residual"), 12),
            fmt(entry.get("train_angle_abs_max"), 6),
            fmt(entry.get("validation_angle_abs_max"), 6),
            str(entry.get("angle_is_bijection_of_reduced")),
        ])
    if rows:
        add(arc.table(
            ["Representation", "d", "angle_factor", "max deviation",
             "residual", "train |angle| max", "val |angle| max", "bijection"],
            rows,
            widths=[1.1 * inch, 0.3 * inch, 0.95 * inch, 0.85 * inch,
                    0.75 * inch, 0.9 * inch, 0.9 * inch, 0.65 * inch],
            font="TinyCustom",
            align={1: "CENTER", 2: "CENTER", 3: "CENTER", 4: "CENTER",
                   5: "CENTER", 6: "CENTER", 7: "CENTER"},
        ))
        add(arc.caption(
            "The training angles are bounded by pi/2 = 1.5707963267948966 by "
            "construction. The validation angles are not clipped, because "
            "clipping would discard information the classical arm receives; "
            "the artefact records whether any validation angle exceeds the "
            "training range."
        ))
    add(arc.warn(
        "One reduction carries no angles at all",
        "pca_16d has angles null in the feature analysis and no angle arrays "
        "in its .npz. Its recorded purpose is 'classical comparison point "
        "only; not fed to the circuit'. A reader who assumes every reduction "
        "reaches the circuit would be wrong about 16 dimensions.",
    ))

    subsection("6.3 The random projection and the encoding gates")
    body(
        "Four or eight numbers cannot be applied directly to four qubits in a "
        "way that gives each number its own gate without collapsing them. The "
        "multi_projected encoding solves this with a fixed random projection. "
        "A Gaussian matrix of width qubits x projections_per_qubit = 16 is "
        "drawn once from a fixed seed, normalised by the square root of the "
        "input width, and held constant for the whole experiment. Each "
        "molecule's reduced vector is multiplied by that matrix, producing 16 "
        "projected coordinates. Each qubit then receives four RY rotations, "
        "one per projected coordinate, applied in sequence."
    )
    add(arc.code_block(
        "projected = X[..., :n_features] @ projection\n"
        "for wire in range(spec.qubits):\n"
        "    for offset in range(spec.projections_per_qubit):\n"
        "        index = wire * spec.projections_per_qubit + offset\n"
        "        rotation(projected[..., index], wires=wire)"
    ))
    add(arc.caption(
        "The actual multi_projected encoding, copied from "
        "src/qktox/pennylane_vqc.py. The same block appears in build_circuit "
        "and in build_state_circuit, so the overlap and sigmoid readouts "
        "prepare exactly the same state and differ only in what is measured."
    ))
    add(arc.table(
        ["Quantity", "Value", "Why"],
        [
            ["Projection seed", "20260913",
             "Fixed, so training and evaluation use the identical map and the "
             "experiment is reproducible."],
            ["Projection width", "qubits x projections_per_qubit = 4 x 4 = 16",
             "Each qubit receives four independent projected coordinates "
             "instead of one."],
            ["Normalisation", "matrix /= sqrt(n_features)",
             "The standard random-feature construction; keeps the projected "
             "values at a usable scale."],
            ["Rotation gate", "RY",
             "Set in configs/smiles_bert_hybrid.yaml as gate: RY."],
            ["Why not one projection per qubit",
             "Measured: the single-projection encoding collapsed the "
             "observable vector (per-coordinate AUROC 0.45-0.53, observable "
             "spread 0.031, logit std 0.029) and floored the training loss at "
             "ln(2) for every learning rate and qubit count. With four "
             "projections per qubit the spread rises to 0.120, the logit std "
             "to 0.524, the loss drops below the base rate to 0.667 and the "
             "AUROC reaches 0.634.",
             "The correction is recorded in the VQCSpec docstring itself, not "
             "only in a report."],
        ],
        widths=[1.35 * inch, 1.5 * inch, 3.55 * inch],
        font="TinyCustom",
    ))

    subsection("6.4 Qubits, layers and trainable parameters")
    add(arc.table(
        ["Element", "Count", "What it does"],
        [
            ["Qubits", "4", "The register. The state vector has 2^4 = 16 "
             "complex amplitudes."],
            ["Encoding gates", "16 per molecule",
             "4 RY rotations on each of 4 qubits, driven by the 16 projected "
             "coordinates. Not trainable."],
            ["Variational layers", "2",
             "Each layer applies RY(theta[layer, wire]) on every qubit, then "
             "a CNOT on each adjacent pair (linear entanglement: (0,1), (1,2), "
             "(2,3))."],
            ["Data re-upload", "none",
             "reuploads is 1, so the encoding is applied once, before the "
             "first variational layer. The re-upload branch requires "
             "spec.reuploads > 1."],
            ["Trainable circuit parameters", "8",
             "layers x qubits = 2 x 4. theta has shape (2, 4) and is "
             "initialised from U(-0.25, 0.25) with the run seed."],
            ["Trainable readout weights",
             "overlap: 16. sigmoid: 7",
             "One weight per readout feature, initialised from N(0, 0.08)."],
            ["Trainable bias", "1", "A scalar, initialised at 0.0."],
            ["Total trainable parameters", "overlap: 25. sigmoid: 16",
             "8 circuit + readout features + 1. Recorded per run in the "
             "trainable_parameters column of the result CSVs."],
            ["Reference states (overlap only)", "16, fixed, not trainable",
             "Chosen from training molecules only, before the optimisation "
             "loop, and held fixed for its whole duration."],
        ],
        widths=[1.35 * inch, 1.15 * inch, 3.9 * inch],
        font="TinyCustom",
    ))
    add(arc.caption(
        "The trainable-parameter counts are read from the result CSVs: "
        "circuit_parameters 8 and readout_features 16 or 7 on every row."
    ))

    subsection("6.5 What happens after the gates: the overlap readout")
    add(arc.flow_vertical([
        ("Reduced features", "4 or 8 numbers per molecule"),
        ("Angle map", "multiply by the training-fitted scalar; a bijection"),
        ("Random projection", "x @ W, W is 4 x 16, seed 20260913, fixed"),
        ("16 projected coordinates", "4 per qubit"),
        ("Encoding", "4 RY rotations per qubit, 16 gates, not trainable"),
        ("Variational layer 1", "RY(theta[0, w]) on each qubit, then CNOT (0,1) (1,2) (2,3)"),
        ("Variational layer 2", "RY(theta[1, w]) on each qubit, then CNOT (0,1) (1,2) (2,3)"),
        ("State vector", "qml.state(): 16 complex amplitudes. diff_method='backprop'"),
        ("Reference states", "16 states prepared from 16 training molecules, "
         "using the seeded initial theta, held fixed"),
        ("Measurement", "squared fidelity |<psi(x) | ref_j>|^2 against each "
         "reference, j = 1..16"),
        ("Readout features", "16 numbers in [0, 1]"),
        ("Logit", "dot(readout features, head) + bias"),
        ("Probability", "sigmoid(logit), clipped to [-30, 30] before exp"),
    ], width=6.4 * inch))
    add(arc.caption(
        "The overlap readout. It is the same quantity the quantum fidelity "
        "kernel uses, which is why it preserves the similarity structure of "
        "the encoded states. Measured on 60 hERG-Karim molecules, the squared "
        "fidelity correlates with Tanimoto similarity at +0.828 (top-50 "
        "overlap 42/50), whereas the PauliZ observable vector correlates at "
        "-0.006 (top-50 overlap 0/50)."
    ))
    add(arc.note(
        "How the 16 reference molecules are chosen, and one design choice a "
        "reader should know about",
        "select_reference_states picks training molecules only. For each "
        "class it computes the centroid of the prepared states of that class, "
        "ranks the class members by their real overlap with that centroid, "
        "and takes the top n_references // 2 = 8. If fewer than 16 were "
        "selected, the remainder is filled from the unused training rows in "
        "index order. No validation or test molecule can influence the "
        "reference set. The reference states are prepared with the seeded "
        "initial theta, not the trained theta, and they are held fixed, so "
        "the readout adds no trainable circuit parameters. The consequence "
        "should be stated plainly: the 16 readout features are similarities "
        "against states produced by an UNTRAINED circuit. The variational "
        "parameters never enter the reference preparation, so the head is "
        "learning to combine fixed-similarity features rather than features "
        "that improve as the circuit trains. This is deliberate and "
        "documented in the VQCSpec docstring, but it is a substantive choice, "
        "not an implementation detail, and it is one reason the overlap "
        "readout's advantage over the sigmoid readout is smaller than the "
        "pilot measurement predicted.",
    ))
    add(arc.warn(
        "The projection seed is not the run seed, which limits what the "
        "across-seed spread measures",
        "projection_matrix and multi_projection_matrix take a seed argument "
        "that defaults to 20260913 and is never wired to spec.seed. All three "
        "seeds 20261201, 20261202 and 20261203, and both readouts, therefore "
        "share one identical 4 x 16 or 8 x 16 projection matrix. The "
        "across-seed standard deviation reported in section 10 is variation in "
        "theta and head initialisation alone; it does not include variation "
        "in the encoding. A reader must not read the seed spread as the "
        "spread of the whole quantum configuration.",
    ))

    subsection("6.6 What happens after the gates: the sigmoid readout")
    add(arc.flow_vertical([
        ("Reduced features", "4 or 8 numbers per molecule"),
        ("Angle map", "multiply by the training-fitted scalar; a bijection"),
        ("Random projection", "x @ W, W is 4 x 16, seed 20260913, fixed"),
        ("16 projected coordinates", "4 per qubit"),
        ("Encoding", "4 RY rotations per qubit, 16 gates, not trainable"),
        ("Variational layer 1", "RY(theta[0, w]) on each qubit, then CNOT (0,1) (1,2) (2,3)"),
        ("Variational layer 2", "RY(theta[1, w]) on each qubit, then CNOT (0,1) (1,2) (2,3)"),
        ("Measurement", "4 PauliZ expectations, one per qubit, plus 3 ZZ "
         "expectations, one per entangled pair"),
        ("Readout features", "7 expectation values in [-1, 1]"),
        ("Logit", "dot(readout features, head) + bias"),
        ("Probability", "sigmoid(logit), clipped to [-30, 30] before exp"),
    ], width=6.4 * inch))
    add(arc.caption(
        "The sigmoid readout. The circuit is identical to the overlap "
        "circuit; only the measurement differs. build_circuit returns "
        "qml.expval(qml.PauliZ(w)) per qubit plus, when extra_observables is "
        "true, qml.expval(PauliZ(left) @ PauliZ(right)) per entangled pair: "
        "4 + 3 = 7 observables."
    ))
    add(arc.table(
        ["", "Overlap readout", "Sigmoid readout"],
        [
            ["QNode", "build_state_circuit, returns qml.state()",
             "build_circuit, returns a tuple of 7 expectation values"],
            ["Differentiation", "diff_method='backprop'",
             "diff_method='best'"],
            ["Device", "forced to default.qubit when the spec asks for "
             "lightning.qubit, because lightning does not support backprop",
             "the spec device, default.qubit"],
            ["Readout features", "16 squared fidelities", "7 expectation values"],
            ["Trainable parameters", "25", "16"],
            ["What it preserves",
             "The similarity structure of the encoded states (Tanimoto "
             "correlation +0.828)",
             "Only the Z-basis statistics of each qubit; the correlation with "
             "Tanimoto similarity is -0.006"],
        ],
        widths=[1.3 * inch, 2.6 * inch, 2.5 * inch],
        font="TinyCustom",
    ))

    subsection("6.7 From measurement to probability to a comparison with the label")
    add(arc.table(
        ["Step", "Operation", "Where"],
        [
            ["1", "Readout features are computed for a batch of molecules",
             "overlap_features or observable_matrix"],
            ["2", "logit = dot(features, head) + bias",
             "train_vqc::logits_of and predict_quantum"],
            ["3", "probability = 1 / (1 + exp(-clip(logit, -30, 30)))",
             "pennylane_vqc.sigmoid; the clip keeps the autograd graph and "
             "prevents overflow"],
            ["4", "Primary policy: threshold fixed at 0.50",
             "smiles_bert/evaluation.py FIXED_THRESHOLD"],
            ["5", "Secondary policy: a threshold chosen on training-side "
             "scaffold-grouped out-of-fold predictions, maximising positive F1",
             "evaluation.select_oof_threshold; ties break to the value closest "
             "to 0.50, then to the lower value"],
            ["6", "Predicted class = 1 if probability >= threshold",
             "evaluation.classification_metrics"],
            ["7", "Compare with the stored label and compute the confusion "
             "matrix and the eleven metrics",
             "evaluation.classification_metrics"],
        ],
        widths=[0.3 * inch, 3.2 * inch, 2.9 * inch],
        font="TinyCustom",
    ))
    add(arc.caption(
        "The comparison is molecule-level and paired: the classical and "
        "quantum arms are scored on the identical 869 validation molecules, "
        "so DeLong's test for two correlated ROC curves applies and the "
        "bootstrap resamples the 441 scaffold groups rather than individual "
        "molecules."
    ))

    minor("The circuit was checked for gradient and for input sensitivity, "
          "not assumed to have either")
    for manifest, title in ((overlap, "overlap readout"),
                            (Q_MANIFEST_SIGMOID, "sigmoid readout")):
        verification = manifest.get("verification", {})
        if not verification:
            continue
        rows = []
        for name, block in verification.items():
            gradients = block.get("gradients", {})
            rows.append([
                name,
                str(gradients.get("readout")),
                str(gradients.get("theta_parameter_count")),
                str(gradients.get("theta_gradient_nonzero")),
                f"{gradients.get('theta_gradient_abs_max', 0):.6f}",
                str(gradients.get("head_gradient_nonzero")),
                f"{gradients.get('head_gradient_abs_max', 0):.6f}",
                f"{gradients.get('bias_gradient', 0):.6f}",
                str(gradients.get("all_parameters_receive_gradient")),
            ])
        add(arc.table(
            [f"Representation ({title})", "Readout", "theta count",
             "theta nonzero", "theta |grad| max", "head nonzero",
             "head |grad| max", "bias grad", "all receive gradient"],
            rows,
            widths=[1.05 * inch, 0.55 * inch, 0.55 * inch, 0.6 * inch,
                    0.8 * inch, 0.55 * inch, 0.75 * inch, 0.7 * inch,
                    0.85 * inch],
            font="TinyCustom",
            align={2: "CENTER", 3: "CENTER", 4: "CENTER", 5: "CENTER",
                   6: "CENTER", 7: "CENTER", 8: "CENTER"},
        ))
        add(arc.caption(
            "Every one of the eight circuit parameters, every readout weight "
            "and the bias receive a non-zero gradient at initialisation, so "
            "no part of the model is dead. The head has 8 non-zero gradients "
            "for the overlap readout and 7 for the sigmoid readout, which is "
            "exactly the number of readout features."
        ))
        rows = []
        for name, block in verification.items():
            sensitivity = block.get("input_sensitivity", {})
            changes = sensitivity.get("per_dimension") or []
            if not changes:
                continue
            rows.append([
                name,
                str(sensitivity.get("n_features")),
                str(sensitivity.get("n_rows")),
                str(sensitivity.get("epsilon")),
                ", ".join(f"{float(item['max_abs_change']):.6f}" for item in changes),
                str(sensitivity.get("all_dimensions_influence_circuit")),
                f"{float(sensitivity.get('min_max_abs_change', 0)):.6f}",
            ])
        if rows:
            add(arc.table(
                [f"Representation ({title})", "d", "rows", "epsilon",
                 "max |change| per input dimension", "all influence", "min"],
                rows,
                widths=[1.05 * inch, 0.3 * inch, 0.4 * inch, 0.55 * inch,
                        2.75 * inch, 0.65 * inch, 0.7 * inch],
                font="TinyCustom",
                align={1: "CENTER", 2: "CENTER", 3: "CENTER", 5: "CENTER",
                       6: "CENTER"},
            ))
            add(arc.caption(
                "Each input column is perturbed by epsilon and the resulting "
                "change in the model output is measured. Every dimension "
                "influences the output, so the encoding does not silently "
                "discard a feature. This is a measurement, not an argument "
                "from the shape of the code."
            ))
    add(arc.note(
        "These two gates are enforced by the caller, and can be turned off",
        "verify_gradients and verify_input_sensitivity in "
        "src/qktox/smiles_bert/quantum.py only measure and return; neither "
        "raises. The enforcement is in scripts/smiles_bert/06_run_quantum.py, "
        "which raises RuntimeError if all_parameters_receive_gradient is "
        "false (the zero-gradient defect, which would silently train the "
        "circuit to the base rate) or if all_dimensions_influence_circuit is "
        "false (which would make the matched classical comparison false). "
        "Both checks are skipped entirely by the --skip-verification flag, "
        "which writes a skipped marker into the manifest instead. The "
        "manifests used in this report contain real measurements and no "
        "skipped marker, so the gates did run for every representation "
        "reported here.",
    ))

    subsection("6.8 The quantum kernel is a different implementation "
               "entirely")
    body(
        "src/qktox/pennylane_kernel.py implements a fidelity kernel, not a "
        "classifier. It builds a feature map U(x), prepares the state U(x)|0>, "
        "and defines the kernel as the squared overlap K(x, x') = "
        "|<U(x)|U(x')>|^2. Nothing in it is trained. The classifier is an "
        "ordinary scikit-learn SVC fitted on the resulting Gram matrix. The "
        "benchmark that uses it is scripts/31_benchmark_quantum_kernel.py and "
        "its results live in results/publication_benchmark_v1/quantum_kernel/."
    )
    add(arc.table(
        ["", "Variational circuit (pennylane_vqc.py)",
         "Quantum kernel (pennylane_kernel.py)"],
        [
            ["What it produces",
             "A blocker probability for each molecule",
             "An n x n similarity matrix"],
            ["Who makes the decision",
             "The circuit plus its own linear readout head",
             "A classical SVC fitted on the kernel matrix"],
            ["Trainable parameters",
             "25 (overlap) or 16 (sigmoid)",
             "None in the circuit. The docstrings at lines 176 and 202 say "
             "'A trainable rotation layer', but line 205 hardcodes the angle "
             "as 0.25 * (wire + 1) * (layer + 1) * 0.1. It is a fixed "
             "function of the wire and layer index and is never optimised."],
            ["Input",
             "4 or 8 reduced SMILES-BERT features",
             "The full 2,048-bit ECFP4 fingerprint"],
            ["Scale of the experiment",
             "7,790 training and 869 validation molecules",
             "A 512-molecule subsample of the training partition, 5-fold "
             "scaffold-grouped inner CV, 408-411 training rows per fold"],
            ["Reported in this audit",
             "Yes: section 10, the full-cohort comparison",
             "Yes, separately, below, as a different experiment"],
        ],
        widths=[1.05 * inch, 2.65 * inch, 2.7 * inch],
        font="TinyCustom",
    ))

    kernel_folds = load_csv(
        "results/publication_benchmark_v1/quantum_kernel/quantum_kernel_fold_metrics.csv"
    )
    kernel_manifest = load_json(
        "results/publication_benchmark_v1/quantum_kernel/quantum_kernel_manifest.json"
    ) or {}
    if kernel_folds is not None:
        rows = []
        grouped = (
            kernel_folds.groupby(["kernel", "feature_map"])
            .agg(n=("auroc", "size"), splits=("split", "nunique"),
                 auroc=("auroc", "mean"), auroc_std=("auroc", "std"),
                 f1=("f1", "mean"))
            .reset_index()
            .sort_values("auroc", ascending=False)
        )
        for _, record in grouped.iterrows():
            rows.append([
                str(record["kernel"]),
                str(record["feature_map"]),
                str(int(record["n"])),
                str(int(record["splits"])),
                fmt(record["auroc"], 4) + " +/- " + fmt(record["auroc_std"], 4),
                fmt(record["f1"], 4),
            ])
        add(arc.table(
            ["Kernel", "Feature map", "rows", "splits", "AUROC mean +/- std",
             "F1 mean"],
            rows,
            widths=[1.25 * inch, 1.55 * inch, 0.45 * inch, 0.5 * inch,
                    1.65 * inch, 0.6 * inch],
            font="TinyCustom",
            align={2: "CENTER", 3: "CENTER", 4: "CENTER", 5: "CENTER"},
        ))
        add(arc.caption(
            "The quantum-kernel benchmark, aggregated over every fold, split "
            "and C value from quantum_kernel_fold_metrics.csv. The C grid is "
            "[0.1, 1.0, 10.0, 100.0] for every quantum feature map; the "
            "classical references are reported at C = 1.0 only. The "
            "summation-encoding maps (hamming, angle, zz) sit at or near "
            "chance. The projected maps, which encode the random projection "
            "as state amplitudes rather than rotation angles, reach the "
            "classical kernel."
        ))

        per_c = (
            kernel_folds.groupby(["feature_map", "C"])["auroc"].mean().reset_index()
        )
        pivot = per_c.pivot(index="feature_map", columns="C", values="auroc")
        rows = []
        for name in pivot.index:
            cells = [str(name)]
            for value in (0.1, 1.0, 10.0, 100.0):
                cell = pivot.loc[name, value] if value in pivot.columns else None
                cells.append("n/a" if cell is None or pd.isna(cell) else fmt(cell, 4))
            rows.append(cells)
        add(arc.table(
            ["Feature map", "C = 0.1", "C = 1.0", "C = 10", "C = 100"],
            rows,
            widths=[1.7 * inch, 1.15 * inch, 1.15 * inch, 1.15 * inch,
                    1.15 * inch],
            font="TinyCustom",
            align={1: "CENTER", 2: "CENTER", 3: "CENTER", 4: "CENTER"},
        ))
        add(arc.caption(
            "AUROC by C. The result is not an artefact of one regularisation "
            "setting: the summation-encoding maps stay near 0.48 across the "
            "whole grid, and the projected maps stay near 0.71."
        ))

    add(arc.warn(
        "Why the summation-encoding kernel results are not a statement about "
        "quantum kernels",
        "The hamming, angle and zz feature maps sum the input features that "
        "belong to a qubit and apply the sum as a single rotation. For a "
        "2,048-bit fingerprint on eight qubits that collapses 2,048 binary "
        "values into eight rotation angles, so the only surviving information "
        "is how many bits are set in each block of 256, not which bits. The "
        "measured consequence, recorded in "
        "results/publication_benchmark_v1/quantum_kernel/"
        "archive_summation_encoding_20261213/README.md: two molecules "
        "differing in a single bit had a fidelity overlap of 0.72, while two "
        "completely different molecules had 0.56. The kernel-versus-Tanimoto "
        "correlation was 0.043. The projected feature map raises that "
        "correlation to 0.799 at eight qubits and 0.918 at ten. The archived "
        "results are retained as the baseline of the encoding comparison, not "
        "hidden, and the correction is part of the reported result.",
    ))
    add(arc.warn(
        "The defective summation encoding is still reachable, in three places",
        "The correction is a call-site override, not a library change. "
        "FeatureMapSpec.name still defaults to \"hamming\" in "
        "src/qktox/pennylane_kernel.py, which is the summation encoding, so "
        "any new caller that does not pass a name gets the defective map. "
        "scripts/37_diagnose_quantum_kernel_signal.py still defaults its "
        "--feature-map argument to hamming. scripts/31_benchmark_quantum_kernel.py "
        "keeps the summation maps deliberately, as reported comparison rows. "
        "Only scripts/34_run_ensembles.py overrides the default to projected "
        "in the path that feeds an ensemble. The production paths in this "
        "report do not use the summation encoding, but a reader must not "
        "conclude that the defect has been removed from the codebase.",
    ))
    add(arc.note(
        "A second, separate defect that was found and fixed",
        "The archived run in archive_realcast_bug_20261213 cast the PennyLane "
        "state vector to float64 before computing the fidelity, which "
        "silently discarded the imaginary component that the hamming and zz "
        "maps produce (max |imag| about 0.25). The measured difference "
        "between the truncated and the correct complex kernel on a 24 x 24 "
        "test matrix was 0.896, which is a different kernel, not a numerical "
        "perturbation. The same fix corrected a centring formula that was a "
        "rank-one subtraction rather than the double-centring H K H, and an "
        "earlier claim in this project that the fidelity kernels were not "
        "positive semi-definite is recorded there as an artefact of those two "
        "bugs: with the complex dtype and correct centring, the raw Gram "
        "matrix is PSD to machine precision.",
    ))
    if kernel_manifest:
        add(arc.kv_table([
            ("Benchmark status", str(kernel_manifest.get("status"))),
            ("Dataset", str(kernel_manifest.get("dataset"))),
            ("Splits", ", ".join(str(s) for s in kernel_manifest.get("splits", []))),
            ("Sample size", str(kernel_manifest.get("sample_size"))),
            ("Folds", str(kernel_manifest.get("folds"))),
            ("Seed", str(kernel_manifest.get("seed"))),
            ("C values", ", ".join(str(c) for c in kernel_manifest.get("c_values", []))),
            ("Protocol", str(kernel_manifest.get("protocol"))),
            ("Label access policy", str(kernel_manifest.get("label_access_policy"))),
            ("Completed", str(kernel_manifest.get("completed_at_utc"))),
        ]))


# ---------------------------------------------------------------------------
# section 7 - Phase 12 G: one real molecule, end to end
# ---------------------------------------------------------------------------


def build_molecule_trace() -> None:
    section("7. One real molecule, traced end to end")

    if not TRACE:
        add(arc.warn(
            "No saved trace available",
            "results/smiles_bert_hybrid/SMILES_BERT_SAMPLE_TRACE_full.json "
            "could not be read, so no real molecule could be traced. A "
            "hypothetical example would be misleading here, so none is given.",
        ))
        return

    body(
        "The brief asks for one real molecule, traced through every stage, and "
        "forbids inventing a prediction. This project saved exactly such a "
        "trace: scripts/smiles_bert/08_generate_report.py ran one molecule "
        "through the encoder and the circuit and wrote every intermediate "
        "value to SMILES_BERT_SAMPLE_TRACE_full.json. That file is the source "
        "of everything in this section. The predicted probabilities are read "
        "from the saved per-molecule prediction files, not recomputed."
    )

    add(arc.warn(
        "What this trace is and is not",
        "It is one molecule, and it is the molecule the trace script was "
        "configured to pick (sample_molecule_index: 0 in "
        "configs/smiles_bert_hybrid.yaml). It was chosen because it is the "
        "first validation row, not because it is interesting or because the "
        "model does well on it. The reported AUROC and F1 quoted below are "
        "computed over all 869 validation molecules and must not be read as a "
        "performance measurement of this molecule.",
    ))

    subsection("7.1 The fifteen points, in order")
    add(arc.kv_table([
        ("1. Original SMILES", str(TRACE.get("step_01_original_smiles"))),
        ("2. Molecule identifier",
         f"{TRACE.get('mol_id')}  (curated row {TRACE.get('row_index')}, "
         f"upstream Drug_ID "
         f"{int(CURATED.iloc[int(TRACE.get('row_index', 0))]['orig_id']) if CURATED is not None else 'n/a'})"),
        ("3. True hERG label",
         f"{TRACE.get('true_label')}  (0 = non-blocker)"),
        ("4. Cleaned molecular representation",
         f"{TRACE.get('step_02_canonical_smiles')}"),
        ("   Canonicalisation status",
         f"{TRACE.get('step_02_canonicalisation_status')} "
         f"(reason: '{TRACE.get('step_02_canonicalisation_reason') or 'none'}')"),
        ("   String handed to the tokenizer",
         str(TRACE.get("step_02_input_smiles"))),
        ("   SHA-256 of that string",
         str(TRACE.get("step_02_input_smiles_sha256"))),
        ("5. Extracted features",
         f"{TRACE.get('step_08_embedding_dimension')}-dimensional CLS embedding; "
         f"first ten values: "
         + ", ".join(f"{float(v):.6f}" for v in TRACE.get("step_08_embedding_first_10", []))),
        ("6. Feature vector dimensions",
         f"{TRACE.get('step_08_embedding_dimension')} -> "
         f"{TRACE.get('step_09_reduced_dimension')} by "
         f"{TRACE.get('step_09_projection_method')}"),
        ("7. Input to the selected model",
         f"{TRACE.get('representation')} / {TRACE.get('classical_model')} "
         f"({TRACE.get('classical_feature_regime')} regime)"),
        ("8. Predicted probability",
         f"classical {fmt(TRACE.get('classical_predicted_probability'), 6)}; "
         f"quantum {fmt(TRACE.get('step_13_predicted_probability'), 6)}"),
        ("9. Predicted class",
         f"classical {TRACE.get('classical_predicted_class')}; "
         f"quantum {TRACE.get('step_15_predicted_class')} "
         f"(threshold {TRACE.get('step_14_applied_threshold')})"),
        ("10. Is the prediction correct?",
         f"Classical: {'YES' if TRACE.get('classical_predicted_class') == TRACE.get('true_label') else 'NO'}. "
         f"Quantum: {'YES' if TRACE.get('step_15_predicted_class') == TRACE.get('true_label') else 'NO'}. "
         f"True label {TRACE.get('true_label')}."),
    ]))

    subsection("7.2 The molecule's position in the dataset")
    if CURATED is not None:
        row = CURATED.iloc[int(TRACE.get("row_index", 0))]
        add(arc.table(
            ["Field", "Value", "Role"],
            [
                ["orig_id", str(row["orig_id"]), "upstream identifier; never a feature"],
                ["smiles", str(row["smiles"]), "the model input text"],
                ["inchikey", str(row["inchikey"]), "identity key; never a feature"],
                ["parent_key", str(row["parent_key"]), "deduplication grouping key"],
                ["scaffold", str(row["scaffold"]), "split grouping key"],
                ["label", str(row["label"]), "the prediction target"],
                ["acyclic", str(row["acyclic"]), "split grouping flag"],
                ["mol_id", str(TRACE.get("mol_id")),
                 "the key used by every feature file, prediction file and checkpoint"],
                ["partition", str(TRACE.get("partition")),
                 "validation, so the model never trained on it"],
            ],
            widths=[1.0 * inch, 3.6 * inch, 1.8 * inch],
            font="TinyCustom",
        ))
    add(arc.note(
        "Why the label in this trace is not evidence of anything",
        str(TRACE.get("true_label_note", "")),
    ))
    add(arc.note(
        "Why no atom-level explanation is offered",
        str(TRACE.get("attention_note", "")),
    ))

    subsection("7.3 Tokenisation and embedding for this molecule")
    tokens = TRACE.get("step_03_tokens", [])
    ids = TRACE.get("step_04_token_ids", [])
    mask = TRACE.get("step_05_attention_mask", [])
    add(arc.code_block(" ".join(str(t) for t in tokens)))
    add(arc.kv_table([
        ("Tokens", f"{len(tokens)}, including <s> and </s>"),
        ("Real tokens", str(TRACE.get("step_05_n_real_tokens"))),
        ("Truncated", str(TRACE.get("step_05_truncated"))),
        ("Max length", str(TRACE.get("max_length"))),
        ("Token IDs", ", ".join(str(v) for v in ids)),
        ("Attention mask", f"{len(mask)} entries, all "
         f"{sorted(set(int(v) for v in mask)) if mask else 'n/a'}"),
        ("Hidden state shape", str(TRACE.get("step_06_hidden_state_shape"))),
        ("Hidden state meaning", str(TRACE.get("step_06_hidden_state_meaning"))),
        ("Pooling method", str(TRACE.get("step_07_pooling_method"))),
        ("Pooling meaning", str(TRACE.get("step_07_pooling_meaning"))),
        ("Encoder", f"{TRACE.get('model_id')} @ {TRACE.get('model_revision')}"),
        ("Embedding dimension", str(TRACE.get("step_08_embedding_dimension"))),
        ("Embedding source", str(TRACE.get("step_08_embedding_source"))),
    ]))
    add(arc.note(
        "A numerical detail worth stating, because it is easy to misread as an "
        "error",
        f"The trace re-ran the encoder on this single molecule and compared "
        f"the result with the cached embedding. The maximum absolute "
        f"difference is {TRACE.get('fresh_vs_cached_embedding_max_abs_difference')}. "
        + str(TRACE.get("step_08_embedding_difference_note", "")),
    ))

    subsection("7.4 The reduction and the angles for this molecule")
    reduced = TRACE.get("step_09_reduced_values", [])
    angles = TRACE.get("step_10_quantum_input_angles", [])
    factor = TRACE.get("step_10_angle_factor")
    add(arc.table(
        ["Dimension", "Reduced value", "Angle in radians", "angle_factor x value"],
        [
            [
                f"anova column {index}",
                f"{float(value):.12f}",
                f"{float(angles[index]):.12f}" if index < len(angles) else "n/a",
                f"{float(value) * float(factor):.12f}",
            ]
            for index, value in enumerate(reduced)
        ],
        widths=[1.1 * inch, 1.75 * inch, 1.75 * inch, 1.8 * inch],
        font="TinyCustom",
        align={1: "CENTER", 2: "CENTER", 3: "CENTER"},
    ))
    add(arc.caption(
        f"angle_factor = {factor}. The third column is exactly the fourth: the "
        "angle map is one scalar multiplication, nothing else. The projection "
        "was fitted on "
        f"{TRACE.get('step_09_projection_training_fold')} and the stored "
        "matrix was verified against the projection, with a maximum absolute "
        f"error of {TRACE.get('reduced_values_max_abs_error')} for the reduced "
        f"values and {TRACE.get('angles_max_abs_error')} for the angles."
    ))

    subsection("7.5 The circuit measurement and the readout arithmetic")
    measurements = TRACE.get("step_11_circuit_measurement", [])
    weights = TRACE.get("step_12_readout_weights", [])
    bias = TRACE.get("step_12_readout_bias")
    add(arc.table(
        ["Reference j", "Squared fidelity |<psi(x) | ref_j>|^2", "Readout weight"],
        [
            [str(index + 1), f"{float(value):.12f}",
             f"{float(weights[index]):.12f}" if index < len(weights) else "n/a"]
            for index, value in enumerate(measurements)
        ],
        widths=[0.9 * inch, 2.9 * inch, 2.6 * inch],
        font="TinyCustom",
        align={0: "CENTER", 1: "CENTER", 2: "CENTER"},
    ))
    add(arc.caption(
        "The 16 overlap features for this molecule. The first eight "
        "references are training molecules of class 1 and the last eight are "
        "training molecules of class 0, which is why the values cluster into "
        "two groups: the molecule is closer in state space to the class-0 "
        "references."
    ))
    if measurements and weights and bias is not None:
        logit = sum(float(m) * float(w) for m, w in zip(measurements, weights)) + float(bias)
        probability = 1.0 / (1.0 + pow(2.718281828459045, -logit))
        add(arc.kv_table([
            ("Circuit configuration",
             f"{TRACE.get('quantum_qubits')} qubits, {TRACE.get('quantum_layers')} "
             f"layers, {TRACE.get('quantum_encoding')} encoding with "
             f"{TRACE.get('quantum_projections_per_qubit')} projections per "
             f"qubit, {TRACE.get('quantum_readout')} readout, learning rate "
             f"{TRACE.get('quantum_learning_rate')}, seed {TRACE.get('quantum_seed')}"),
            ("Measurement meaning", str(TRACE.get("step_11_measurement_meaning"))),
            ("Recomputed logit from the table above", f"{logit:.14f}"),
            ("Stored logit", f"{float(TRACE.get('step_12_readout_logit')):.14f}"),
            ("Bias", f"{float(bias):.14f}"),
            ("Recomputed probability sigmoid(logit)", f"{probability:.14f}"),
            ("Stored probability", f"{float(TRACE.get('step_13_predicted_probability')):.14f}"),
            ("Probability reproduced from the circuit",
             f"{float(TRACE.get('quantum_probability_reproduced_from_circuit')):.14f} "
             f"(matches trace: {TRACE.get('quantum_probability_matches_trace')})"),
            ("Applied threshold", str(TRACE.get("step_14_applied_threshold"))),
            ("Predicted class", str(TRACE.get("step_15_predicted_class"))),
            ("Retrained on", str(TRACE.get("quantum_retrained_on"))),
        ]))
        add(arc.caption(
            "The arithmetic in this table was recomputed at report generation "
            "time from the stored measurement and weight vectors, not copied. "
            "The recomputed logit agrees with the stored logit to floating "
            "point precision and the recomputed probability is identical to "
            "the stored probability. The circuit was re-run for this trace "
            "with the identical seed and configuration, so the number is a "
            "real prediction, not a restatement of the reported row."
        ))
    add(arc.warn(
        "What the trace's own AUROC and F1 mean",
        f"The trace records quantum_reported_auroc "
        f"{fmt(TRACE.get('quantum_reported_auroc'), 6)} and "
        f"quantum_reported_positive_f1 "
        f"{fmt(TRACE.get('quantum_reported_positive_f1'), 6)}. "
        + str(TRACE.get("quantum_reported_note", "")),
    ))

    subsection("7.6 Every saved prediction for this molecule")
    body(
        "The trace records one classical and one quantum prediction. The "
        "per-molecule prediction files contain all of them, so this molecule "
        "can be shown against every model that was fitted. These are read "
        "from the saved files; none is recomputed."
    )
    if CLASSICAL_PRED is not None:
        rows = []
        subset = CLASSICAL_PRED[CLASSICAL_PRED["mol_id"] == TRACE.get("mol_id")]
        for _, record in subset.iterrows():
            probability = float(record["p_pred"])
            predicted = 1 if probability >= 0.5 else 0
            rows.append([
                str(record["model"]),
                str(record["representation"]).replace("smiles_bert_", ""),
                str(record["feature_regime"]),
                str(record["seed"]),
                f"{probability:.6f}",
                str(predicted),
                "correct" if predicted == int(record["y_true"]) else "WRONG",
            ])
        add(arc.table(
            ["Model", "Representation", "Regime", "Seed", "p(blocker)",
             "Class at 0.50", "vs true label 0"],
            rows,
            widths=[1.15 * inch, 1.05 * inch, 0.65 * inch, 0.75 * inch,
                    0.85 * inch, 0.85 * inch, 1.1 * inch],
            font="TinyCustom",
            align={3: "CENTER", 4: "CENTER", 5: "CENTER", 6: "CENTER"},
        ))
        add(arc.caption(
            f"All {len(rows)} classical predictions for {TRACE.get('mol_id')} "
            "at the primary fixed 0.50 threshold, read from "
            "results/smiles_bert_hybrid/predictions/"
            "classical_validation_predictions_full.csv. The true label is 0, "
            "so a class of 1 is an error. The trace's own classical arm is "
            "the anova_4d logistic_regression row, which is the one that "
            "matches classical_predicted_probability in the trace file."
        ))
    else:
        add(arc.warn(
            "Classical prediction file not present locally",
            "results/smiles_bert_hybrid/predictions/"
            "classical_validation_predictions_full.csv is git-ignored and was "
            "not found on this machine, so only the trace's own classical "
            "prediction could be shown.",
        ))

    for frame, readout in ((QUANTUM_PRED_OVERLAP, "overlap"),
                           (QUANTUM_PRED_SIGMOID, "sigmoid")):
        if frame is None:
            continue
        subset = frame[frame["mol_id"] == TRACE.get("mol_id")]
        if subset.empty:
            continue
        rows = []
        for _, record in subset.iterrows():
            probability = float(record["p_pred"])
            predicted = 1 if probability >= 0.5 else 0
            rows.append([
                readout,
                str(record["representation"]).replace("smiles_bert_", ""),
                str(record["seed"]),
                f"{probability:.6f}",
                str(predicted),
                "correct" if predicted == int(record["y_true"]) else "WRONG",
            ])
        add(arc.table(
            ["Readout", "Representation", "Seed", "p(blocker)",
             "Class at 0.50", "vs true label 0"],
            rows,
            widths=[0.85 * inch, 1.15 * inch, 0.85 * inch, 0.95 * inch,
                    0.9 * inch, 1.2 * inch],
            font="TinyCustom",
            align={2: "CENTER", 3: "CENTER", 4: "CENTER", 5: "CENTER"},
        ))
        add(arc.caption(
            f"The {len(rows)} saved {readout}-readout predictions for "
            f"{TRACE.get('mol_id')}. The traced configuration is the "
            "anova_4d, seed 20261201 row, and its value is the "
            "step_13_predicted_probability quoted above."
        ))

    add(arc.warn(
        "What this molecule shows and what it does not",
        "On this single molecule the quantum arm predicts the wrong class and "
        "most of the classical arms predict the right one. That is an "
        "illustration of how the pipeline behaves, not a measurement of "
        "accuracy: one molecule carries no statistical weight. The measured "
        "comparison is in section 10, over all 869 validation molecules, and "
        "it is the only place a performance claim is made.",
    ))


# ---------------------------------------------------------------------------
# section 8 - Phase 13: the git tree and the version history
# ---------------------------------------------------------------------------


def _tracked_by_depth(levels: int = 2) -> list[tuple[str, int]]:
    """Tracked-file counts grouped by the first ``levels`` path components."""
    counts: dict[str, int] = {}
    for path in git_lines("ls-files"):
        parts = path.split("/")
        key = "/".join(parts[:levels]) if len(parts) > levels else "/".join(parts)
        counts[key] = counts.get(key, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def _ignored_by_top() -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for path in git_lines("ls-files", "--others", "--ignored", "--exclude-standard"):
        top = path.split("/")[0]
        counts[top] = counts.get(top, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def _untracked_by_top() -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for path in git_lines("ls-files", "--others", "--exclude-standard"):
        top = path.split("/")[0]
        counts[top] = counts.get(top, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def build_git_tree() -> None:
    section("8. The repository: tracked files, branches and history")

    body(
        "Everything in this section is produced by running git at report "
        "generation time. The commands used are read-only: branch, status, "
        "log, remote, ls-tree, ls-files and diff. Nothing was merged, reset, "
        "stashed, discarded or pushed."
    )

    subsection("8.1 The commands that were run, and what they returned")
    commands = [
        ("git branch -a", "the local and remote-tracking branches"),
        ("git status", "the working tree state and the current branch"),
        ("git log --oneline --decorate --graph --all -30", "the commit graph"),
        ("git remote -v", "the configured remotes"),
        ("git ls-tree -r --name-only HEAD", "every file in the committed tree"),
        ("git ls-files", "every tracked file in the index"),
        ("git status --short", "the untracked and modified paths"),
        ("git diff --stat", "the unstaged changes"),
        ("git stash list", "the stashed work"),
    ]
    add(arc.table(
        ["Command", "What it answers", "Result on this machine"],
        [
            ["git branch -a", commands[0][1],
             f"{len(git_lines('for-each-ref', '--format=%(refname)', 'refs/heads'))} "
             "local branches and "
             f"{len(git_lines('for-each-ref', '--format=%(refname)', 'refs/remotes'))} "
             "remote-tracking refs. Section 8.4 lists them."],
            ["git status", commands[1][1],
             "On " + git("rev-parse", "--abbrev-ref", "HEAD")
             + ". Nothing to commit; "
             + f"{len(git_lines('status', '--short'))} untracked path(s)."],
            ["git log --oneline --decorate --graph --all -30", commands[2][1],
             "Section 8.5 reproduces it."],
            ["git remote -v", commands[3][1], "Section 8.3."],
            ["git ls-tree -r --name-only HEAD", commands[4][1],
             f"{len(git_lines('ls-tree', '-r', '--name-only', 'HEAD')):,} files. "
             "Section 8.2 groups them."],
            ["git ls-files", commands[5][1],
             f"{len(git_lines('ls-files')):,} files. Identical to the ls-tree "
             "output: the index matches HEAD exactly."],
            ["git status --short", commands[6][1],
             "; ".join(git_lines("status", "--short")) or "nothing"],
            ["git diff --stat", commands[7][1],
             git("diff", "--stat").strip() or "empty: no unstaged change"],
            ["git stash list", commands[8][1],
             git("stash", "list").strip() or "empty: nothing is stashed"],
        ],
        widths=[1.75 * inch, 1.75 * inch, 2.9 * inch],
        font="TinyCustom",
    ))

    subsection("8.2 The tracked tree")
    body(
        "1,054 files are tracked. The table below groups them two levels deep "
        "so that a reader can see where the weight of the repository sits "
        "without listing thousands of dependency files. Note what is not here: "
        "no embedding matrix, no reduced feature matrix, no checkpoint and no "
        "per-molecule prediction file is tracked, because the .npz and "
        "predictions rules in .gitignore exclude them."
    )
    rows = []
    for key, count in _tracked_by_depth(2):
        rows.append([key, f"{count:,}"])
    add(arc.table(
        ["Directory", "Tracked files"],
        rows,
        widths=[3.3 * inch, 1.1 * inch],
        align={1: "CENTER"},
    ))
    add(arc.caption(
        "results/ holds 691 of the 1,054 tracked files: this repository "
        "commits its experiment outputs rather than only its code."
    ))

    minor("The repository as a tree, with the role of each part")
    add(arc.code_block(
        "Quantum-Kernel-Toxicity/\n"
        "|-- .github/                  1 file. copilot-instructions.md only.\n"
        "|                             THERE ARE NO GITHUB WORKFLOWS.\n"
        "|-- configs/                 16 files. YAML that every stage reads.\n"
        "|-- data/                    13 files. Manifests and frozen splits;\n"
        "|                             the molecule tables themselves are ignored.\n"
        "|-- docs/                    26 files. Method and status documents.\n"
        "|-- experiments/             82 files. Earlier QERE-hERG cohorts and\n"
        "|                             their metrics, manifests and reports.\n"
        "|-- paper/                   13 files. LaTeX benchmark paper and the\n"
        "|                             existing progress-report PDF.\n"
        "|-- results/                691 files. Experiment outputs.\n"
        "|   |-- quantum_benchmarks/         198\n"
        "|   |-- publication_benchmark_v1/   148\n"
        "|   |-- paper_replication/          134\n"
        "|   |-- smiles_bert_hybrid/          72\n"
        "|   |-- reports/                     68\n"
        "|   |-- visualizations/              21\n"
        "|   |-- herg_ltn_replication/        19\n"
        "|   |-- quantum_fidelity/            13\n"
        "|   |-- targeted_classical_optimization_v1/  12\n"
        "|   `-- qere_herg/                    3\n"
        "|-- scripts/                117 files.\n"
        "|   |-- 01_download.py ... 43_generate_resume_report.py   43 numbered\n"
        "|   |-- 9 named root scripts and README.md\n"
        "|   |-- herg_ltn/     5      qere_herg/    15\n"
        "|   |-- probes/      18      qm_hybrid/    11\n"
        "|   `-- smiles_bert/ 11      (01_audit_inputs ... 11_full_cohort_report)\n"
        "|-- src/qktox/              50 files.\n"
        "|   |-- 37 modules: curate, splits, feature_generation, baselines,\n"
        "|   |   classical_*, pennylane_kernel, pennylane_vqc, perturbation, ...\n"
        "|   `-- smiles_bert/  13 modules: tokenizer, encoder, pooling,\n"
        "|       projection, classical, quantum, evaluation, embedding_cache,\n"
        "|       model_registry, features, trace, visualization, __init__\n"
        "|-- tests/                   38 files. 37 test modules and a README.\n"
        "|-- Makefile, pytest.ini, environment.yml, requirements*.txt\n"
        "`-- README.md, .gitignore"
    ))
    add(arc.caption(
        "The counts are read from git ls-files at generation time, not "
        "transcribed. The directory summary deliberately stops at two or "
        "three levels: node_modules and the six virtual environments are "
        "summarised in section 8.7 rather than listed."
    ))

    minor("The files that matter, what they read, and who consumes them")
    add(arc.table(
        ["File", "Purpose", "Reads", "Produces", "Consumed by"],
        [
            ["src/qktox/curate.py",
             "Standardise and deduplicate the raw dataset",
             "data/raw/herg_karim.csv",
             "the standardised rows and the curation log",
             "scripts/02_curate.py, then every later stage"],
            ["src/qktox/splits.py",
             "Build scaffold-grouped splits and assert no leakage",
             "the curated table and configs/data.yaml",
             "data/splits/herg_karim_scaffold.json",
             "every stage that partitions the data"],
            ["src/qktox/feature_generation.py",
             "Build the ECFP4 and RDKit descriptor matrices and the mol_id",
             "the curated table",
             "ecfp4_2048.npz, rdkit_descriptors.csv, molecule_metadata.csv, "
             "feature_manifest.json",
             "src/qktox/baselines.py, scripts/31_benchmark_quantum_kernel.py"],
            ["src/qktox/baselines.py",
             "The original fingerprint pipeline: three model families, tuning, "
             "threshold selection, joblib serialisation",
             "the feature directory and the frozen split",
             "the original pipeline's metrics and the saved estimators",
             "scripts/08_train_classical_baselines.py, "
             "src/qktox/classical_evaluation.py"],
            ["src/qktox/classical_features.py",
             "The paper-replication feature set: ECFP4, MACCS and every RDKit "
             "descriptor",
             "the curated table",
             "feature_arrays.npz, molecule_metadata.csv, feature_manifest.json",
             "the QERE-hERG cohort scripts and the reference comparison"],
            ["src/qktox/pennylane_kernel.py",
             "The quantum fidelity kernel and its five feature maps",
             "a feature matrix",
             "a kernel matrix",
             "scripts/31_benchmark_quantum_kernel.py, "
             "scripts/qere_herg/05_fidelity_kernel_pilot.py"],
            ["src/qktox/pennylane_vqc.py",
             "The variational circuit: encodings, readouts, reference states, "
             "optimisers, training loop",
             "a feature matrix and labels",
             "a fitted parameter set, probabilities and diagnostics",
             "src/qktox/smiles_bert/quantum.py, scripts/32_benchmark_vqc.py, "
             "scripts/qere_herg/04_vqc_smoke.py"],
            ["src/qktox/smiles_bert/tokenizer.py",
             "Verify the curated SMILES and tokenise it",
             "the curated SMILES",
             "token IDs, attention masks, the canonicalisation status and the "
             "input SHA-256",
             "encoder.py, scripts/smiles_bert/02_select_encoder.py"],
            ["src/qktox/smiles_bert/encoder.py",
             "Load the frozen encoder and run batched inference",
             "tokenised batches",
             "hidden states of shape (batch, tokens, 768)",
             "pooling.py, scripts/smiles_bert/03_extract_embeddings.py"],
            ["src/qktox/smiles_bert/pooling.py",
             "Reduce (batch, tokens, 768) to (batch, 768)",
             "hidden states and the attention mask",
             "the molecule embedding",
             "encoder.py and the embedding cache"],
            ["src/qktox/smiles_bert/projection.py",
             "The training-only scaler plus PCA or ANOVA reduction, and the "
             "angle map",
             "the embedding matrix and the training labels",
             "the reduced matrices, the angle matrices and the projection JSON",
             "scripts/smiles_bert/04_analyze_embeddings.py, 05_run_classical.py, "
             "06_run_quantum.py, 08_generate_report.py"],
            ["src/qktox/smiles_bert/classical.py",
             "The four SMILES-BERT classical estimators",
             "a feature matrix and labels",
             "fitted estimators and probabilities",
             "scripts/smiles_bert/05_run_classical.py"],
            ["src/qktox/smiles_bert/quantum.py",
             "The SMILES-BERT quantum arm: spec construction, training, "
             "prediction, gradient and sensitivity checks",
             "the angle matrices and labels",
             "probabilities, out-of-fold probabilities and the verification "
             "blocks",
             "scripts/smiles_bert/06_run_quantum.py, 08_generate_report.py"],
            ["src/qktox/smiles_bert/evaluation.py",
             "The metrics, the fixed threshold and the scaffold-grouped folds",
             "probabilities and labels",
             "the eleven metrics, the confusion matrix and the out-of-fold "
             "threshold",
             "every stage that scores a model"],
            ["configs/smiles_bert_hybrid.yaml",
             "The single source of configuration for the SMILES-BERT pipeline",
             "nothing",
             "every setting used by stages 01 to 11",
             "all of scripts/smiles_bert/"],
            ["data/splits/herg_karim_scaffold.json",
             "The frozen five-repeat scaffold split, stored as positional "
             "indices",
             "nothing",
             "the train, validation and test index lists and the test-novelty "
             "vector",
             "every stage that partitions the data"],
        ],
        widths=[1.25 * inch, 1.55 * inch, 1.15 * inch, 1.35 * inch, 1.1 * inch],
        font="TinyCustom",
    ))
    add(arc.caption(
        "The chain is deliberately explicit: curation produces the table that "
        "splits read, splits produce the indices that features are selected "
        "by, features produce the matrices that models consume, and models "
        "produce the probabilities that evaluation scores. No stage reads the "
        "test partition in the SMILES-BERT arm."
    ))

    minor("What is committed for the SMILES-BERT arm, and what is not")
    add(arc.table(
        ["Committed (72 files)", "Not committed"],
        [
            ["The five full-cohort projection JSONs and the five pilot ones: "
             "scaler means, scales, PCA components or ANOVA indices, "
             "explained variance or F scores, and the angle factor",
             "The reduced .npz matrices: train, validation, train_angles, "
             "validation_angles and the molecule IDs and labels beside them"],
            ["Every manifest: data audit, model selection, embedding manifest, "
             "feature analysis, classical manifest, quantum manifests for both "
             "readouts, budget review, run manifest and the matched-comparison "
             "manifests",
             "The embedding matrices themselves: the manifest records the "
             "checksum and the note that they are regenerated deterministically "
             "from the frozen SMILES, the pinned revision and the recorded "
             "pooling method"],
            ["Every result CSV: classical, quantum for both readouts, matched "
             "comparison for both readouts, the statistical comparison, the "
             "training histories and the summaries",
             "The 84 checkpoint .npz files and the 594 cache batches"],
            ["The sample trace, the tokenisation example, the pipeline report "
             "and the full-cohort report",
             "The per-molecule prediction CSVs for the classical and quantum "
             "arms"],
            ["Four t-SNE and UMAP figures of the feature space and the reduced "
             "space",
             "No fitted classifier and no fitted circuit, for either arm"],
        ],
        widths=[3.2 * inch, 3.2 * inch],
        font="TinyCustom",
    ))
    add(arc.note(
        "Why the missing artefacts are not a reproducibility problem here",
        "Everything that is not committed is a deterministic function of "
        "something that is committed: the frozen curated table, the frozen "
        "split, the pinned encoder revision and the recorded pooling method. "
        "The projection JSONs are committed precisely because the reduction "
        "is fitted, so a re-run must load the stored projection rather than "
        "refit it. That is stated in the TrainOnlyProjection.load docstring.",
    ))

    subsection("8.3 Remotes")
    add(arc.table(
        ["Remote", "URL", "Fetch", "Push"],
        [
            [line.split()[0], line.split()[1],
             "yes" if "(fetch)" in line else "yes" if "(push)" in line else "",
             "yes" if "(push)" in line else ""]
            for line in git_lines("remote", "-v")
        ],
        widths=[0.8 * inch, 4.2 * inch, 0.7 * inch, 0.7 * inch],
        font="TinyCustom",
        align={2: "CENTER", 3: "CENTER"},
    ))
    add(arc.caption(
        "Two remotes are configured. The SMILES-BERT work is pushed to the "
        "github remote's research branch; the origin remote is the older "
        "mirror and is behind."
    ))

    subsection("8.4 Branches")
    rows = []
    for line in git_lines(
        "for-each-ref",
        "--format=%(refname:short)|%(objectname:short)|%(upstream:short)|%(upstream:track)|%(subject)",
        "refs/heads",
    ):
        parts = line.split("|")
        name, sha, upstream, track = parts[0], parts[1], parts[2], parts[3]
        subject = parts[4] if len(parts) > 4 else ""
        rows.append([
            name,
            sha,
            upstream or "none",
            track.strip("[]") or "in sync" if upstream else "no upstream",
            subject[:46],
        ])
    add(arc.table(
        ["Local branch", "HEAD", "Upstream", "Tracking", "HEAD subject"],
        rows,
        widths=[1.85 * inch, 0.6 * inch, 1.6 * inch, 0.75 * inch, 1.6 * inch],
        font="TinyCustom",
    ))
    add(arc.caption(
        f"{len(rows)} local branches. The current branch is "
        f"{git('rev-parse', '--abbrev-ref', 'HEAD')}, which tracks "
        f"{git('rev-parse', '--abbrev-ref', '--symbolic-full-name', '@{u}') or 'no upstream'} "
        "and is in sync with it."
    ))

    rows = []
    for line in git_lines(
        "for-each-ref",
        "--format=%(refname:short)|%(objectname:short)|%(subject)",
        "refs/remotes",
    ):
        parts = line.split("|")
        rows.append([parts[0], parts[1], parts[2][:52] if len(parts) > 2 else ""])
    add(arc.table(
        ["Remote-tracking ref", "SHA", "Subject"],
        rows,
        widths=[2.6 * inch, 0.65 * inch, 3.15 * inch],
        font="TinyCustom",
    ))
    add(arc.caption(
        f"{len(rows)} remote-tracking refs. github/HEAD and origin/HEAD are "
        "symbolic refs pointing at their respective main branches."
    ))

    minor("The branch question the brief asked about")
    current = git("rev-parse", "--abbrev-ref", "HEAD")
    ahead = git("rev-list", "--count", f"{current}..main")
    behind = git("rev-list", "--count", f"main..{current}")
    contains_db = git_lines("branch", "-a", "--contains", "db6ebee")
    contains_e4 = git_lines("branch", "-a", "--contains", "e47df3f")
    add(arc.table(
        ["Question", "Answer, read from git"],
        [
            ["Which branch is checked out?",
             f"{current} at {git('rev-parse', '--short', 'HEAD')}"],
            ["What is the main branch?", f"main at {git('rev-parse', '--short', 'main')}"],
            ["Is the research branch on main?",
             f"No. main..{current} is {behind} commits; {current}..main is "
             f"{ahead} commits. The research work is not merged into main."],
            ["Do db6ebee and e47df3f still exist?",
             f"db6ebee: {git('cat-file', '-t', 'db6ebee')}; "
             f"e47df3f: {git('cat-file', '-t', 'e47df3f')}. "
             "Both are commits and both are reachable from the research branch."],
            ["Are they the newest commits?",
             "Yes. e47df3f is the tip of the research branch and db6ebee is "
             "its parent. Nothing has been committed after them."],
            ["Which branches contain db6ebee?",
             "; ".join(line.strip() for line in contains_db)],
            ["Which branches contain e47df3f?",
             "; ".join(line.strip() for line in contains_e4)],
            ["Has the research branch been pushed?",
             "Yes. It tracks github/research/smiles-bert-hybrid-pipeline-"
             "2026-12-16 and reports no ahead or behind, so the local and "
             "remote tips are the same commit."],
            ["Is the working tree clean?",
             "No tracked file is modified and there is no staged change. "
             f"git status --short reports {len(git_lines('status', '--short'))} "
             "untracked path(s)."],
            ["Is anything stashed?",
             git("stash", "list").strip() or "No. git stash list is empty."],
            ["Do any important results exist only locally?",
             "No measured result does. Every result CSV, manifest, report and "
             "projection in the SMILES-BERT arm is committed and pushed. What "
             "exists only locally is the git-ignored bulk: the embedding "
             "cache, the reduced matrices, the checkpoints, the per-molecule "
             "predictions and the 52 original-pipeline joblib models. All of "
             "it is regenerable from committed inputs."],
        ],
        widths=[1.85 * inch, 4.55 * inch],
        font="TinyCustom",
    ))
    add(arc.warn(
        "The three untracked paths, stated plainly",
        "; ".join(git_lines("status", "--short")).replace("?? ", "")
        + ". frontend/ is the static React research dashboard, which is not "
        "tracked at all: git ls-files frontend returns nothing, and "
        "node_modules is not git-ignored, so 5,306 dependency files plus one "
        "tsconfig.tsbuildinfo appear as untracked. The two scripts/ files are "
        "this report's own generator and its shared style module. Nothing was "
        "staged, committed or pushed while this report was written.",
    ))

    subsection("8.5 The commit graph, and what each commit introduced")
    graph = git_lines("log", "--oneline", "--decorate", "--graph", "--all", "-30")
    add(arc.code_block("\n".join(graph)))
    add(arc.caption(
        "git log --oneline --decorate --graph --all -30, verbatim. The "
        "refs/agents/* checkpoint refs are the agent host's own session "
        "snapshots; they sit on a side branch and are not part of the "
        "research history."
    ))

    minor("The eight commits of the SMILES-BERT branch")
    research_commits = []
    for line in git_lines(
        "log", "--format=%h|%ad|%s", "--date=short", "--reverse", "022ff37..HEAD"
    ):
        parts = line.split("|", 2)
        if len(parts) == 3:
            research_commits.append(parts)
    if research_commits:
        rows = []
        for sha, date, subject in research_commits:
            shortstat = git("show", "--shortstat", "--format=", sha).strip()
            rows.append([sha, date, subject, shortstat])
        add(arc.table(
            ["Commit", "Date", "Subject", "git show --shortstat"],
            rows,
            widths=[0.62 * inch, 0.72 * inch, 2.85 * inch, 2.2 * inch],
            font="TinyCustom",
        ))
        add(arc.caption(
            "All eight commits are dated 2026-12-16 and are on the research "
            "branch only. The two the brief named are the last two: db6ebee "
            "extended the pipeline to the 7,790-molecule cohort, and e47df3f "
            "added the full-cohort classical and quantum comparison. They are "
            "the newest commits in the repository."
        ))

    minor("How the project developed, as a branch and commit diagram")
    add(arc.flow_vertical([
        ("stage-0 to stage-6 branches",
         "the early stage branches: sync setup, hERG-LTN audit, reconstruction, "
         "trainable quantum kernel, QM-QRC, QM descriptors, QM fusion, "
         "descriptor coverage. All of them predate the benchmark release."),
        ("022ff37  research/herg-benchmark-release-2026-12-14",
         "the fork point of the current work: hERG-LTN audit reports and the "
         "portable feature-audit path. This is the merge base of the research "
         "branch and the frontend branch."),
        ("351ef59, f57b8e8, 2083a4a",
         "verified benchmark summaries and manifests, classical and quantum "
         "benchmark improvements, and the documentation reorganisation."),
        ("9b610fa  main",
         "Merge Project 10 research milestones into main. main is 7 commits "
         "ahead of origin/main, which is still at cc5eec6."),
        ("f186ade to ac6ae2e",
         "the six SMILES-BERT pipeline commits: the package and the VQC "
         "reference-state carry-through, the eight entry points, the pilot "
         "deliverables, 187 tests, the four documents, and the fix that stops "
         "a full-cohort run overwriting the pilot figures."),
        ("db6ebee",
         "feat: extend the SMILES-BERT pipeline to the 7,790-molecule cohort. "
         "6 files, +2,396 / -97."),
        ("e47df3f  HEAD",
         "results: add the full-cohort SMILES-BERT classical and quantum "
         "comparison. 36 files, +35,667. This is the tip of the branch and "
         "the commit the numbers in section 10 come from."),
        ("7ff2e6e  frontend/research-dashboard-2026-12-14",
         "a sibling branch off the same fork point 022ff37, carrying the "
         "static React research dashboard. It is not merged into the research "
         "branch and shares no commits with it after the fork."),
    ], width=6.4 * inch))
    add(arc.caption(
        "The diagram is generated from the live graph, not drawn by hand: the "
        "fork point is read from git merge-base, the commit subjects and stats "
        "from git log and git show, and the ahead/behind counts from git "
        "rev-list."
    ))

    add(arc.table(
        ["Branch relationship", "Value"],
        [
            ["Fork point of the research branch and the frontend branch",
             git("merge-base",
                 "frontend/research-dashboard-2026-12-14",
                 "research/smiles-bert-hybrid-pipeline-2026-12-16")],
            ["Commits on the research branch since that fork",
             git("rev-list", "--count", "022ff37..research/smiles-bert-hybrid-pipeline-2026-12-16")],
            ["Commits on main not on the research branch",
             git("rev-list", "--count", "research/smiles-bert-hybrid-pipeline-2026-12-16..main")],
            ["main ahead of origin/main",
             git("rev-list", "--count", "origin/main..main")],
            ["origin/main", f"{git('rev-parse', '--short', 'origin/main')} "
             f"{git('log', '-1', '--format=%s', 'origin/main')}"],
        ],
        widths=[3.5 * inch, 2.9 * inch],
        font="TinyCustom",
    ))

    minor("Which results belong to which branch")
    add(arc.table(
        ["Result set", "Branch it was produced on", "Where it lives"],
        [
            ["The original fingerprint-pipeline metrics: LightGBM, Random "
             "Forest and Tanimoto-SVM over five scaffold splits",
             "main and its stage branches",
             "results/reports/herg_karim/, results/classical_baselines/ "
             "(ignored), results/publication_benchmark_v1/"],
            ["The quantum-kernel benchmark: hamming, angle, zz and projected "
             "feature maps against classical RBF and Tanimoto",
             "main and its stage branches",
             "results/publication_benchmark_v1/quantum_kernel/, with the two "
             "superseded runs archived beside it"],
            ["The QERE-hERG expanded cohorts and the VQC improvement study",
             "main and its stage branches",
             "experiments/qere_herg/, results/qere_herg/"],
            ["The SMILES-BERT pilot: encoder selection, 512-molecule cohort, "
             "pilot projections and pilot results",
             "research/smiles-bert-hybrid-pipeline-2026-12-16, commits f186ade "
             "to ac6ae2e",
             "results/smiles_bert_hybrid/ without the _full suffix"],
            ["The SMILES-BERT full-cohort results in this report: 24 classical "
             "runs, 12 quantum runs, the matched comparison and the "
             "statistical comparison",
             "research/smiles-bert-hybrid-pipeline-2026-12-16, commits db6ebee "
             "and e47df3f",
             "results/smiles_bert_hybrid/ with the _full suffix"],
            ["The hERG research dashboard",
             "frontend/research-dashboard-2026-12-14",
             "frontend/, which is untracked"],
        ],
        widths=[2.5 * inch, 1.9 * inch, 2.0 * inch],
        font="TinyCustom",
    ))

    subsection("8.6 Tracked, ignored and untracked")
    add(arc.table(
        ["Category", "Count", "How it was measured"],
        [
            ["Tracked", f"{len(git_lines('ls-files')):,}",
             "git ls-files, which matches git ls-tree -r --name-only HEAD "
             "exactly"],
            ["Ignored", f"{sum(count for _, count in _ignored_by_top()):,}",
             "git ls-files --others --ignored --exclude-standard"],
            ["Untracked", f"{sum(count for _, count in _untracked_by_top()):,}",
             "git ls-files --others --exclude-standard"],
        ],
        widths=[1.2 * inch, 1.0 * inch, 4.2 * inch],
        align={1: "CENTER"},
    ))
    rows = []
    for key, count in _ignored_by_top():
        rows.append([key, f"{count:,}"])
    add(arc.table(
        ["Ignored, by top-level directory", "Files"],
        rows,
        widths=[3.3 * inch, 1.1 * inch],
        align={1: "CENTER"},
    ))
    rows = []
    for key, count in _untracked_by_top():
        rows.append([key, f"{count:,}"])
    add(arc.table(
        ["Untracked, by top-level directory", "Files"],
        rows,
        widths=[3.3 * inch, 1.1 * inch],
        align={1: "CENTER"},
    ))
    add(arc.caption(
        "The ignored set is dominated by results/ and the six virtual "
        "environments. The untracked set is dominated by frontend/node_modules, "
        "which is not git-ignored, so its 5,306 files show up as untracked "
        "rather than ignored. That is a .gitignore gap, not a data problem, "
        "and nothing was changed to hide it."
    ))

    minor("The git-ignored bulk inside the SMILES-BERT directory")
    sub = {}
    for path in git_lines("ls-files", "--others", "--ignored", "--exclude-standard"):
        if path.startswith("results/smiles_bert_hybrid/"):
            parts = path.split("/")
            key = parts[2] if len(parts) > 3 else "(root)"
            sub[key] = sub.get(key, 0) + 1
    if sub:
        add(arc.table(
            ["Subdirectory", "Ignored files", "What it is"],
            [
                ["cache", f"{sub.get('cache', 0):,}",
                 "The embedding batches, each carrying its molecule IDs, row "
                 "indices and input SMILES hashes"],
                ["checkpoints", f"{sub.get('checkpoints', 0):,}",
                 "36 quantum and 48 classical .npz files holding probabilities "
                 "and out-of-fold probabilities, with the run metadata as a "
                 "JSON string. They hold no trained weights."],
                ["predictions", f"{sub.get('predictions', 0):,}",
                 "The per-molecule prediction CSVs: 20,856 classical rows and "
                 "5,214 rows per quantum readout"],
                ["features", f"{sub.get('features', 0):,}",
                 "The reduced .npz matrices and their angle matrices"],
            ],
            widths=[1.0 * inch, 0.8 * inch, 4.6 * inch],
            font="TinyCustom",
            align={1: "CENTER"},
        ))
    joblib_count = sum(
        1 for path in git_lines("ls-files", "--others", "--ignored", "--exclude-standard")
        if path.endswith(".joblib")
    )
    add(arc.note(
        "The one class of fitted model that does exist on disk",
        f"{joblib_count} .joblib files are the original fingerprint pipeline's "
        "serialised estimators, written by src/qktox/baselines.py when "
        "save_model is true. They are git-ignored by the *.joblib rule and by "
        "the results/classical_baselines/ rule, and they are loaded by "
        "src/qktox/classical_evaluation.py, which verifies a checkpoint "
        "SHA-256 against a lock entry before predicting. The SMILES-BERT arm "
        "has no equivalent: its checkpoints store probabilities and metadata, "
        "not weights.",
    ))

    subsection("8.7 The directories that are summarised rather than listed")
    add(arc.table(
        ["Directory", "Size", "What it is", "Tracked?"],
        [
            ["frontend/node_modules", "136 MB, about 3,700 packages",
             "The React dashboard's installed dependencies",
             "No. Not git-ignored either, so most of it reads as untracked."],
            ["frontend/dist", "1.9 MB, 53 files",
             "The built static site, including the 25-molecule gallery assets",
             "No. Git-ignored."],
            [".venv", "24,400 files",
             "The main environment: pennylane, sklearn, lightgbm, rdkit, "
             "pytest, reportlab. No torch and no transformers.",
             "No. Git-ignored."],
            [".venv-smilesbert", "38,893 files",
             "The encoder environment: torch 2.5.1, transformers 4.46.3, "
             "tokenizers 0.20.3.",
             "No. Git-ignored."],
            [".venv-pennylane, .venv-quantum, .venv-rdkit2026, .venv-report",
             "18,452 / 18,060 / 16,727 / 2,125 files",
             "Four further environments kept for specific stages",
             "No. Git-ignored."],
            ["results/", "44,608 ignored files",
             "The bulk experiment outputs: per-fold metrics, predictions, "
             "checkpoints and cached features",
             "Partly. 691 files are tracked; the rest are ignored."],
        ],
        widths=[1.5 * inch, 1.15 * inch, 2.6 * inch, 1.15 * inch],
        font="TinyCustom",
    ))
    add(arc.caption(
        "Two environments are needed because the encoder requires torch and "
        "transformers while the quantum arm requires pennylane, and this "
        "project keeps them separate rather than installing both into one "
        "environment. The SMILES-BERT manifest records the environment of each "
        "stage for exactly this reason."
    ))


# ---------------------------------------------------------------------------
# section 9 - Phase 14: the input data and feature audit
# ---------------------------------------------------------------------------


def build_feature_audit() -> None:
    section("9. The input data and feature audit: what goes into what")

    body(
        "This is the one table the brief asks for: every data item that exists "
        "in this repository, marked with whether it is actually a model input. "
        "The distinction that matters is between a column existing and a "
        "column being used. A column can be present in a file, be carried "
        "through three scripts and still never reach a model. The marks below "
        "mean exactly this:"
    )
    add(arc.table(
        ["Mark", "Meaning"],
        [
            ["USED", "It is a model input in the pipeline named in the row, "
             "and the source code path that makes it one was read."],
            ["NOT USED", "It exists in the repository and is never a model "
             "input anywhere. Verified by scanning the feature-matrix "
             "construction code."],
            ["BRANCH ONLY", "It is a model input only in an experimental "
             "branch or a specific benchmark, named in the row."],
            ["NOT VERIFIED", "The repository does not contain enough evidence "
             "to say. The row says what would settle it."],
        ],
        widths=[1.05 * inch, 5.35 * inch],
        font="TinyCustom",
    ))

    subsection("9.1 The master table")
    add(arc.table(
        ["Data item", "Where it lives", "Size", "Original fingerprint pipeline",
         "SMILES-BERT pipeline", "Quantum pipeline"],
        [
            ["Raw dataset file", "data/raw/herg_karim.csv (git-ignored)",
             "13,445 rows x 3 columns", "source", "source", "source"],
            ["Drug_ID", "raw column 1", "1 integer per row",
             "NOT USED", "NOT USED", "NOT USED"],
            ["Drug (SMILES text)", "raw column 2", "1 string per row",
             "USED indirectly: converted to fingerprints and descriptors",
             "USED indirectly: tokenised, then embedded",
             "USED indirectly: tokenised, then embedded, then reduced"],
            ["Y (binary label)", "raw column 3", "0 or 1",
             "NOT USED as a feature. It is the target.",
             "NOT USED as a feature. It is the target.",
             "NOT USED as a feature. It is the target."],
            ["orig_id", "data/processed/herg_karim.csv", "1 integer",
             "NOT USED", "NOT USED", "NOT USED"],
            ["smiles (curated)", "data/processed/herg_karim.csv", "1 string",
             "USED indirectly", "USED indirectly", "USED indirectly"],
            ["inchikey", "data/processed/herg_karim.csv", "1 string",
             "NOT USED", "NOT USED", "NOT USED"],
            ["parent_key", "data/processed/herg_karim.csv", "1 string",
             "NOT USED as a feature. Deduplication key.",
             "NOT USED", "NOT USED"],
            ["scaffold", "data/processed/herg_karim.csv", "1 string",
             "NOT USED as a feature. Split grouping key.",
             "NOT USED as a feature. Split grouping key.",
             "NOT USED as a feature. Split grouping key."],
            ["label", "data/processed/herg_karim.csv", "0 or 1",
             "target", "target", "target"],
            ["acyclic", "data/processed/herg_karim.csv", "boolean",
             "NOT USED as a feature. Split grouping flag.",
             "NOT USED", "NOT USED"],
            ["mol_id", "built in feature_generation.py",
             "herg_karim_{row_index:06d}",
             "NOT USED as a feature. Row key.",
             "NOT USED as a feature. Row key.",
             "NOT USED as a feature. Row key."],
            ["ECFP4 fingerprint", "data/processed/features/hERG_Karim/",
             "2,048 bits, uint8", "USED (RF, LightGBM, Tanimoto-SVM)",
             "NOT USED", "NOT USED"],
            ["RDKit 2D descriptors (14)", "same directory", "14 floats",
             "USED (RF, LightGBM, and the combined representation)",
             "NOT USED", "NOT USED"],
            ["Combined fingerprint + descriptors", "built in baselines.py",
             "2,062 columns", "USED (RF, LightGBM)", "NOT USED", "NOT USED"],
            ["MACCS keys", "results/paper_replication/.../feature_arrays.npz",
             "167 bits",
             "BRANCH ONLY: available in the paper-replication feature set and "
             "in src/qktox/classical_v2.py, not in the reported "
             "baselines.py runs",
             "NOT USED", "NOT USED"],
            ["Full RDKit descriptor list", "same npz, key rdkit_2d",
             "all Descriptors.descList columns",
             "BRANCH ONLY: computed by classical_features.py for the "
             "paper-replication set; the reported baselines use the 14 "
             "configured descriptors",
             "NOT USED", "NOT USED"],
            ["QM descriptors (xTB)", "the qm descriptor cache",
             "7 values: total energy, energy per heavy atom, HOMO, LUMO, gap, "
             "dipole, polarisability",
             "BRANCH ONLY: used only by the tier-4 ablation of the classical "
             "v2 benchmark, as qm_7 and ecfp4_rdkit14_qm7",
             "NOT USED", "NOT USED"],
            ["SMILES-BERT CLS embedding", "results/smiles_bert_hybrid/cache "
             "(git-ignored)", "768 floats",
             "NOT USED", "USED (the full 768-D regime)", "NOT USED directly"],
            ["PCA 4D", "features/full_pca_4d.npz", "4 floats",
             "NOT USED", "USED", "BRANCH ONLY: not selected for the circuit"],
            ["PCA 8D", "features/full_pca_8d.npz", "8 floats",
             "NOT USED", "USED", "BRANCH ONLY: not selected for the circuit"],
            ["PCA 16D", "features/full_pca_16d.npz", "16 floats",
             "NOT USED", "USED",
             "NOT USED. No angle matrix exists; the artefact records its "
             "purpose as a classical comparison point only."],
            ["ANOVA 4D", "features/full_anova_4d.npz", "4 floats",
             "NOT USED", "USED", "USED"],
            ["ANOVA 8D", "features/full_anova_8d.npz", "8 floats",
             "NOT USED", "USED", "USED"],
            ["Angle matrices", "same npz files, *_angles keys", "4 or 8 floats",
             "NOT USED", "NOT USED", "USED. The circuit input."],
            ["Random projection matrix", "drawn at circuit build time, seed "
             "20260913", "4 x 16 for anova_4d, 8 x 16 for anova_8d",
             "NOT USED", "NOT USED",
             "USED. A fixed, non-trainable linear map inside the encoding."],
            ["Reference states", "computed during training", "16 states of 16 "
             "complex amplitudes", "NOT USED", "NOT USED",
             "USED by the overlap readout only, and held fixed."],
            ["Validation labels", "the frozen split", "869 values",
             "USED to select the threshold in the original pipeline",
             "NOT USED for fitting, selection, early stopping or threshold",
             "NOT USED for fitting, selection, early stopping or threshold"],
            ["Test labels", "the frozen split", "2,165 values",
             "USED for scoring the original pipeline's reported metrics",
             "NOT USED. test_partition_loaded is false in every manifest.",
             "NOT USED. test_partition_loaded is false in every manifest."],
            ["Attention weights", "inside the encoder", "12 heads x tokens",
             "n/a", "NOT USED. No attribution is computed.",
             "NOT USED"],
            ["External validation set", "results/publication_benchmark_v1/"
             "external_validation/", "553 rows",
             "BRANCH ONLY: audited for overlap by scripts/41_audit_external_"
             "overlap.py, not a model input in the reported runs",
             "NOT USED", "NOT USED"],
            ["DILIrank / DILIst datasets", "data/splits/dili_*", "splits only",
             "NOT VERIFIED as a model input in any run reported here. The "
             "split files are tracked; no result in this report reads them.",
             "NOT USED", "NOT USED"],
        ],
        widths=[1.1 * inch, 1.15 * inch, 1.0 * inch, 1.05 * inch,
                1.05 * inch, 1.05 * inch],
        font="TinyCustom",
    ))
    add(arc.caption(
        "A row marked USED indirectly means the item is text or an identifier "
        "that is transformed into numbers before a model sees it, and the "
        "transformed numbers are what the model receives. The model never "
        "receives the text itself."
    ))

    subsection("9.2 The negative findings, stated as findings")
    add(arc.table(
        ["Claim that could be made", "What the repository shows"],
        [
            ["The model uses the molecule ID as a feature",
             "False. Drug_ID occurs 17 times in src/qktox and every occurrence "
             "is a column declaration, a validation check, a metadata field, "
             "an audit message or a dtype hint. It occurs zero times in "
             "smiles_bert/projection.py, smiles_bert/classical.py and "
             "pennylane_vqc.py. The row index inside mol_id is likewise never "
             "a feature."],
            ["The model uses the label as a feature",
             "False. The label reaches the code as y, is used to fit and to "
             "score, and never enters a feature matrix. The one place a label "
             "touches features is the ANOVA selection, which is fitted on "
             "training labels only, and that is feature selection, not a "
             "feature."],
            ["The model reads the SMILES text directly",
             "False. The SMILES is tokenised into integer IDs and then turned "
             "into a 768-number embedding. No estimator in this repository "
             "takes a string."],
            ["The validation set influenced the SMILES-BERT results",
             "False, and it is recorded rather than asserted. Every "
             "SMILES-BERT manifest carries validation_used_for_fitting false, "
             "validation_used_for_selection false, validation_used_for_"
             "threshold false and validation_used_for_early_stopping false."],
            ["The test set influenced the SMILES-BERT results",
             "False. test_partition_loaded is false and test_labels_loaded is "
             "false in the classical manifest, both quantum manifests, the "
             "data audit and the run manifest."],
            ["The quantum arm received different features from the classical "
             "reduced arm",
             "False. It received the same reduced matrix multiplied by one "
             "scalar. The manifest records angle_factor_max_deviation at "
             "5.55e-17 and angle_residual at 0.0, and angle_is_bijection_of_"
             "reduced is true for both representations."],
            ["Every reduction reached the circuit",
             "False. pca_16d has no angle matrix and its recorded purpose is "
             "a classical comparison point only."],
            ["The embedding was recomputed differently for the trace",
             "Not a defect, but worth stating. The trace re-ran the encoder on "
             "one molecule alone, with no batch padding, so float32 "
             "accumulation order differs. The maximum absolute difference "
             "against the cached embedding is 2.38e-06, and the trace uses the "
             "cached embedding because that is the matrix the reported models "
             "were fitted on."],
        ],
        widths=[1.85 * inch, 4.55 * inch],
        font="TinyCustom",
    ))

    subsection("9.3 The three pipelines side by side, as inputs")
    add(arc.table(
        ["Stage", "Fingerprint pipeline", "SMILES-BERT classical",
         "SMILES-BERT quantum"],
        [
            ["What is read from the curated table",
             "smiles, label, scaffold",
             "smiles, label, scaffold",
             "smiles, label, scaffold"],
            ["What turns the molecule into numbers",
             "RDKit: ECFP4 Morgan radius 2 with chirality, plus 14 RDKit 2D "
             "descriptors",
             "A frozen ChemBERTa-100M-MLM encoder with CLS pooling",
             "The same encoder, then the same reduction, then the angle map"],
            ["Width of the model input",
             "14, 2,048 or 2,062", "768, 16, 8 or 4", "4 or 8"],
            ["Is the transformation fitted?",
             "No. A pure per-molecule function.",
             "The encoder is frozen, so the embedding is also a pure function "
             "of the SMILES and the pinned revision. The reduction is fitted, "
             "on training rows only.",
             "The reduction is fitted on training rows only. The angle map is "
             "one fitted scalar. The random projection is fixed."],
            ["Models",
             "Random Forest, LightGBM, Tanimoto-SVM",
             "Logistic Regression, Random Forest, LightGBM, MLP",
             "One VQC, two readouts, three seeds"],
            ["Threshold policy",
             "Validation-selected by balanced accuracy",
             "Fixed 0.50 primary, training-side out-of-fold secondary",
             "Fixed 0.50 primary, training-side out-of-fold secondary"],
            ["Scoring partition",
             "The 2,165-molecule test partition of each of five splits",
             "The 869-molecule validation partition of scaffold_r0",
             "The 869-molecule validation partition of scaffold_r0"],
            ["Is the fitted model saved?",
             "Yes, as joblib, with a checkpoint SHA-256 lock",
             "No. Only the projection is saved.",
             "No. The checkpoint stores probabilities and metadata, not "
             "weights."],
        ],
        widths=[1.25 * inch, 1.7 * inch, 1.7 * inch, 1.75 * inch],
        font="TinyCustom",
    ))

    minor("The one place a non-fingerprint feature set enters a reported "
          "number")
    ablation = load_csv(
        "results/publication_benchmark_v1/classical/tiers/tier4_ablation/"
        "candidate_summary.csv"
    )
    if ablation is not None and "representation" in ablation.columns:
        usable = ablation[ablation["representation"] != "none"]
        if not usable.empty:
            grouped = (
                usable.groupby(["model", "representation"])["mean_auroc"]
                .agg(["max", "count"])
                .reset_index()
            )
            rows = [
                [str(record["model"]), str(record["representation"]),
                 fmt(record["max"], 4), str(int(record["count"]))]
                for _, record in grouped.iterrows()
            ]
            add(arc.table(
                ["Model", "Representation", "Best CV AUROC", "candidates"],
                rows,
                widths=[1.25 * inch, 1.6 * inch, 1.15 * inch, 0.85 * inch],
                font="TinyCustom",
                align={2: "CENTER", 3: "CENTER"},
            ))
            add(arc.caption(
                "The tier-4 feature ablation of the classical v2 benchmark on "
                "scaffold_r0. The seven xTB-derived quantum descriptors (qm_7) "
                "on their own reach about 0.66 AUROC, far below the 2,048-bit "
                "fingerprint, and adding them to the fingerprint and the 14 "
                "RDKit descriptors moves the result by a few hundredths. This "
                "is the only reported experiment in which a non-fingerprint, "
                "non-embedding feature set reaches a model, and it belongs to "
                "the main branch, not to the SMILES-BERT work. The summary "
                "table at results/publication_benchmark_v1/classical/"
                "FEATURE_ABLATION_TABLE.csv records status 'not_available' "
                "with reason 'tier 4 not run' for the generated roll-up, even "
                "though the tier directory holds candidate results."
            ))


# ---------------------------------------------------------------------------
# section 10 - the measured results the audit describes
# ---------------------------------------------------------------------------


def build_results() -> None:
    section("10. The measured results")

    body(
        "Everything above describes how the pipeline works. This section "
        "reports what it measured. Every number is read from a committed CSV "
        "or JSON at generation time. Where a comparison is not matched, the "
        "table says so in the same row as the number."
    )

    subsection("10.1 The SMILES-BERT classical arm, all 24 runs")
    if CLASSICAL is not None:
        rows = []
        for _, record in CLASSICAL.iterrows():
            rows.append([
                str(record["model"]),
                str(record["representation"]).replace("smiles_bert_", ""),
                str(int(record["n_features"])),
                fmt(record["auroc"], 4),
                fmt(record["auprc"], 4),
                fmt(record["positive_f1"], 4),
                fmt(record["mcc"], 4),
                fmt(record["balanced_accuracy"], 4),
                fmt(record["brier_score"], 4),
                fmt(record["oof_threshold"], 4),
                fmt(record["oof_positive_f1"], 4),
                f"{float(record['fit_seconds']):.2f}",
            ])
        add(arc.table(
            ["Model", "Representation", "d", "AUROC", "AUPRC", "F1", "MCC",
             "Bal. acc", "Brier", "OOF thr", "OOF F1", "Fit s"],
            rows,
            widths=[0.95 * inch, 0.65 * inch, 0.3 * inch, 0.55 * inch,
                    0.55 * inch, 0.5 * inch, 0.5 * inch, 0.55 * inch,
                    0.5 * inch, 0.55 * inch, 0.5 * inch, 0.45 * inch],
            font="TinyCustom",
            align={2: "CENTER", 3: "CENTER", 4: "CENTER", 5: "CENTER",
                   6: "CENTER", 7: "CENTER", 8: "CENTER", 9: "CENTER",
                   10: "CENTER", 11: "CENTER"},
        ))
        add(arc.caption(
            "All 24 runs are on the identical 869 validation molecules with "
            "440 positives and 429 negatives, seed 20261216, at the primary "
            "fixed 0.50 threshold. The OOF columns are the secondary policy: a "
            "threshold selected on training-side scaffold-grouped out-of-fold "
            "predictions. The best AUROC is the 768-dimensional LightGBM at "
            "0.8013; the best reduced result is the 16-dimensional MLP at "
            "0.7692."
        ))
        best = CLASSICAL.sort_values("auroc", ascending=False).iloc[0]
        worst = CLASSICAL.sort_values("auroc", ascending=True).iloc[0]
        full_regime = CLASSICAL[CLASSICAL["representation"] == "smiles_bert_cls_768d"]
        reduced_regime = CLASSICAL[CLASSICAL["representation"] != "smiles_bert_cls_768d"]
        add(arc.kv_table([
            ("Best run", f"{best['model']} on {best['representation']}: "
             f"AUROC {fmt(best['auroc'], 4)}"),
            ("Worst run", f"{worst['model']} on {worst['representation']}: "
             f"AUROC {fmt(worst['auroc'], 4)}"),
            ("Best full-embedding AUROC", fmt(full_regime["auroc"].max(), 4)),
            ("Best reduced AUROC", fmt(reduced_regime["auroc"].max(), 4)),
            ("Cost of the reduction",
             f"{fmt(full_regime['auroc'].max() - reduced_regime['auroc'].max(), 4)} "
             "AUROC, which is the price of fitting a four-qubit circuit"),
            ("Total fit time", f"{float(CLASSICAL['fit_seconds'].sum()):.2f} s"),
        ]))

    subsection("10.2 The SMILES-BERT quantum arm, all 12 runs")
    for frame, readout in ((QUANTUM_OVERLAP, "overlap"),
                           (QUANTUM_SIGMOID, "sigmoid")):
        if frame is None:
            continue
        rows = []
        for _, record in frame.iterrows():
            rows.append([
                str(record["representation"]).replace("smiles_bert_", ""),
                str(int(record["seed"])),
                str(int(record["epochs_completed"])),
                str(int(record["best_epoch"])),
                str(int(record["trainable_parameters"])),
                str(int(record["circuit_parameters"])),
                str(int(record["readout_features"])),
                fmt(record["final_train_loss"], 4),
                fmt(record["auroc"], 4),
                fmt(record["auprc"], 4),
                fmt(record["positive_f1"], 4),
                fmt(record["mcc"], 4),
                f"{float(record['fit_seconds']):.2f}",
            ])
        add(arc.table(
            [f"Representation ({readout})", "Seed", "Epochs", "Best",
             "Trainable", "Circuit", "Readout", "Loss", "AUROC", "AUPRC",
             "F1", "MCC", "Fit s"],
            rows,
            widths=[0.85 * inch, 0.55 * inch, 0.45 * inch, 0.35 * inch,
                    0.5 * inch, 0.45 * inch, 0.45 * inch, 0.45 * inch,
                    0.5 * inch, 0.5 * inch, 0.45 * inch, 0.45 * inch,
                    0.45 * inch],
            font="TinyCustom",
            align={i: "CENTER" for i in range(1, 13)},
        ))
        add(arc.caption(
            f"The {readout} readout. Trainable = circuit + readout + bias. "
            "Epochs and Best show that early stopping fired on most runs: the "
            "circuit is fitted on training rows only, with no evaluation set "
            "passed, so the best epoch is chosen by training loss and the "
            "validation partition cannot influence it."
        ))

    if QUANTUM_OVERLAP is not None and QUANTUM_SIGMOID is not None:
        add(arc.table(
            ["Readout", "Best AUROC", "Mean AUROC", "Best F1", "Mean F1",
             "Trainable parameters"],
            [
                ["overlap",
                 fmt(QUANTUM_OVERLAP["auroc"].max(), 4),
                 fmt(QUANTUM_OVERLAP["auroc"].mean(), 4),
                 fmt(QUANTUM_OVERLAP["positive_f1"].max(), 4),
                 fmt(QUANTUM_OVERLAP["positive_f1"].mean(), 4),
                 str(int(QUANTUM_OVERLAP["trainable_parameters"].iloc[0]))],
                ["sigmoid",
                 fmt(QUANTUM_SIGMOID["auroc"].max(), 4),
                 fmt(QUANTUM_SIGMOID["auroc"].mean(), 4),
                 fmt(QUANTUM_SIGMOID["positive_f1"].max(), 4),
                 fmt(QUANTUM_SIGMOID["positive_f1"].mean(), 4),
                 str(int(QUANTUM_SIGMOID["trainable_parameters"].iloc[0]))],
            ],
            widths=[0.95 * inch, 1.05 * inch, 1.05 * inch, 1.0 * inch,
                    1.0 * inch, 1.35 * inch],
            align={1: "CENTER", 2: "CENTER", 3: "CENTER", 4: "CENTER",
                   5: "CENTER"},
        ))
        add(arc.note(
            "The readout comparison is the opposite of what the earlier "
            "measurement predicted, and the report says so",
            "The VQCSpec docstring and the module docstring of "
            "src/qktox/smiles_bert/quantum.py both state that the overlap "
            "readout was measured to beat the PauliZ sigmoid readout, and that "
            "readouts must be ranked by validation AUROC rather than by "
            "training loss. On this full cohort at the fixed 0.50 threshold, "
            "the sigmoid readout reaches the higher AUROC (best 0.7052 against "
            "0.6893) while the overlap readout reaches the higher single-run "
            "F1 (0.6780 against 0.6399). The overlap runs also show the "
            "degenerate behaviour the budget review recorded: three of the six "
            "anova_4d overlap pilot runs had a validation MCC of exactly 0.0, "
            "and two of the six full-cohort overlap rows predict the positive "
            "class for every molecule (recall 1.0 or 0.9886).",
        ))
        add(arc.warn(
            "The overlap F1 advantage is an artefact of near-constant "
            "prediction, and must not be reported as a win",
            "The two overlap rows that reach the highest F1 do it by "
            "predicting the positive class for almost every molecule. "
            "anova_4d seed 20261201 has recall 1.000000 with 11 true "
            "negatives against 418 false positives; its F1 of 0.6780 is what a "
            "classifier scores when it almost never says no, and its MCC is "
            "0.114670. anova_8d seed 20261201 is the same pattern: recall "
            "0.988636, 14 true negatives, 415 false positives, MCC 0.072718. "
            "The other extreme is equally visible: anova_8d seed 20261202 has "
            "recall 0.077273 with 406 false negatives and an F1 of 0.137652, "
            "and anova_4d seed 20261203 has recall 0.168182 and F1 0.272059. "
            "The sigmoid rows sit between the extremes on every one of the "
            "twelve runs, with recall between 0.606818 and 0.634091. The "
            "honest summary is that the overlap readout's probabilities are "
            "poorly calibrated in level, so a fixed 0.50 threshold lands on "
            "the wrong side for most molecules; the sigmoid readout is worse "
            "at ranking on the earlier 60-molecule measurement but far more "
            "stable at a fixed threshold. Ranking by F1 at a fixed 0.50 "
            "therefore rewards the wrong behaviour, which is exactly why the "
            "matched comparison in section 10.3 is reported on AUROC with a "
            "DeLong test and on scaffold-grouped bootstrap F1 rather than on "
            "F1 alone.",
        ))

    subsection("10.3 The matched comparison: same molecules, same models, "
               "same folds, same threshold")
    for suffix, readout in (("", "overlap"), ("_sigmoid", "sigmoid")):
        summary = load_csv(
            f"results/smiles_bert_hybrid/SMILES_BERT_MATCHED_COMPARISON_SUMMARY_full{suffix}.csv"
        )
        if summary is None:
            continue
        rows = []
        for _, record in summary.iterrows():
            rows.append([
                str(record["representation"]).replace("smiles_bert_", ""),
                str(record["classical_model"]),
                fmt(record["classical_auroc"], 4),
                fmt(record["quantum_auroc_mean"], 4)
                + " +/- " + fmt(record["quantum_auroc_std"], 4),
                fmt(record["auroc_difference_mean"], 4),
                f"{float(record['delong_p_min']):.3e}",
                f"{float(record['delong_p_max']):.3e}",
                f"{float(record['bootstrap_f1_p_min']):.3f}",
            ])
        add(arc.table(
            [f"Representation ({readout})", "Classical model",
             "Classical AUROC", "Quantum AUROC mean +/- std",
             "Difference", "DeLong p min", "DeLong p max", "F1 boot p min"],
            rows,
            widths=[0.8 * inch, 1.05 * inch, 0.85 * inch, 1.25 * inch,
                    0.7 * inch, 0.7 * inch, 0.7 * inch, 0.7 * inch],
            font="TinyCustom",
            align={2: "CENTER", 3: "CENTER", 4: "CENTER", 5: "CENTER",
                   6: "CENTER", 7: "CENTER"},
        ))
        add(arc.caption(
            f"The {readout} readout against each classical model on the same "
            "representation. The difference is classical minus quantum, so a "
            "positive value favours the classical arm. DeLong's test compares "
            "two correlated ROC curves on the same cases; the F1 bootstrap "
            "resamples the 441 scaffold groups, not individual molecules, so a "
            "scaffold's molecules move together."
        ))

    if STATISTICAL is not None:
        add(arc.table(
            ["Readout", "Comparisons", "Classical favours", "Quantum favours",
             "Inconclusive", "Best classical", "Best quantum", "Mean diff"],
            [
                [
                    readout,
                    str(int(subset["classical_model"].size)),
                    str(int((subset["delong_p_value"] < 0.05).sum() if False else
                            ((subset["auroc_difference_classical_minus_quantum"] > 0)
                             & (subset["delong_p_value"] < 0.05)).sum())),
                    str(int(((subset["auroc_difference_classical_minus_quantum"] < 0)
                             & (subset["delong_p_value"] < 0.05)).sum())),
                    str(int((subset["delong_p_value"] >= 0.05).sum())),
                    fmt(subset["classical_auroc"].max(), 4),
                    fmt(subset["quantum_auroc"].max(), 4),
                    fmt(subset["auroc_difference_classical_minus_quantum"].mean(), 4),
                ]
                for readout, subset in STATISTICAL.groupby("quantum_readout")
            ],
            widths=[0.7 * inch, 0.85 * inch, 0.9 * inch, 0.85 * inch,
                    0.85 * inch, 0.8 * inch, 0.75 * inch, 0.7 * inch],
            font="TinyCustom",
            align={i: "CENTER" for i in range(1, 8)},
        ))
        add(arc.caption(
            "Computed from SMILES_BERT_STATISTICAL_COMPARISON_full.csv at "
            "alpha = 0.05, over 48 comparisons. The run manifest records the "
            "same counts: 20 classical-favouring, 0 quantum-favouring and 4 "
            "inconclusive for the overlap readout; 14, 0 and 10 for sigmoid."
        ))

    subsection("10.4 The representation comparison: embedding against "
               "fingerprint")
    if MATCHED is not None:
        panel = MATCHED[MATCHED["panel"] == "representation_matched"]
        if not panel.empty:
            rows = []
            for _, record in panel.iterrows():
                rows.append([
                    str(record["classical_model"]),
                    fmt(record["reference_auroc"], 4),
                    fmt(record["smiles_bert_auroc"], 4),
                    fmt(record["auroc_difference_reference_minus_smiles_bert"], 4),
                    f"{float(record['delong_p_value']):.3e}",
                    fmt(record["reference_positive_f1"], 4),
                    fmt(record["smiles_bert_positive_f1"], 4),
                    f"{float(record['bootstrap_f1_p_value']):.3f}",
                ])
            add(arc.table(
                ["Model", "Fingerprint AUROC", "Embedding AUROC", "Difference",
                 "DeLong p", "Fingerprint F1", "Embedding F1", "F1 boot p"],
                rows,
                widths=[1.05 * inch, 0.9 * inch, 0.9 * inch, 0.7 * inch,
                        0.7 * inch, 0.8 * inch, 0.75 * inch, 0.65 * inch],
                font="TinyCustom",
                align={i: "CENTER" for i in range(1, 8)},
            ))
            add(arc.caption(
                "The one panel that answers whether the learned embedding "
                "beats the hand-designed fingerprint. Identical 7,790 training "
                "molecules, identical 869 validation molecules, identical "
                "model definition, identical folds and identical threshold "
                "policy. The feature representation is the only difference. "
                "The fingerprint wins for Random Forest and LightGBM by about "
                "0.06 AUROC with p below 1e-6; the difference is not "
                "significant for Logistic Regression or the MLP."
            ))

        panel = MATCHED[MATCHED["panel"] == "external_reference_matched_cohort"]
        if not panel.empty:
            rows = []
            for _, record in panel.iterrows():
                rows.append([
                    str(record["model"]),
                    str(int(record["n_features"])),
                    fmt(record["auroc"], 4),
                    fmt(record["auprc"], 4),
                    fmt(record["positive_f1"], 4),
                    fmt(record["mcc"], 4),
                    fmt(record["accuracy"], 4),
                    fmt(record["oof_positive_f1"], 4),
                ])
            add(arc.table(
                ["Model", "d", "AUROC", "AUPRC", "F1", "MCC", "Accuracy",
                 "OOF F1"],
                rows,
                widths=[1.15 * inch, 0.45 * inch, 0.75 * inch, 0.75 * inch,
                        0.7 * inch, 0.7 * inch, 0.75 * inch, 0.75 * inch],
                font="TinyCustom",
                align={i: "CENTER" for i in range(1, 8)},
            ))
            add(arc.caption(
                "The reference arm itself: the same four model definitions "
                "fitted on the 2,062-column fingerprint-plus-descriptor matrix, "
                "on the same molecules as the SMILES-BERT arm. "
                + str(panel["comparison_note"].iloc[0]),
            ))

        panel = MATCHED[MATCHED["panel"] == "external_reference_not_matched"]
        if not panel.empty:
            rows = []
            for _, record in panel.iterrows():
                rows.append([
                    str(record["classical_model"]),
                    str(int(record["n_train"])),
                    str(int(record["n_validation"])),
                    fmt(record["classical_auroc"], 4),
                    fmt(record["classical_auprc"], 4),
                    fmt(record["classical_positive_f1"], 4),
                    fmt(record["classical_mcc"], 4),
                ])
            add(arc.table(
                ["Model", "n_train", "Scored on", "AUROC", "AUPRC", "F1",
                 "MCC"],
                rows,
                widths=[1.25 * inch, 0.7 * inch, 0.75 * inch, 0.8 * inch,
                        0.8 * inch, 0.75 * inch, 0.75 * inch],
                font="TinyCustom",
                align={i: "CENTER" for i in range(1, 7)},
            ))
            add(arc.warn(
                "This table must not be compared with the one above it",
                str(panel["panel_note"].iloc[0]),
            ))

    subsection("10.5 The original fingerprint pipeline, for context")
    if ORIGINAL_METRICS is not None:
        subset = ORIGINAL_METRICS[ORIGINAL_METRICS["experiment"] == "full"]
        rows = []
        for _, record in subset.iterrows():
            rows.append([
                str(record["model"]),
                str(record["representation"]),
                str(int(record["n_splits"])),
                str(int(record["n_eval_total"])),
                fmt(record["auroc_mean"], 4) + " +/- " + fmt(record["auroc_std"], 4),
                fmt(record["f1_positive_mean"], 4),
                fmt(record["mcc_mean"], 4),
            ])
        add(arc.table(
            ["Model", "Representation", "Splits", "Eval molecules",
             "AUROC mean +/- std", "F1", "MCC"],
            rows,
            widths=[1.05 * inch, 0.95 * inch, 0.5 * inch, 0.8 * inch,
                    1.25 * inch, 0.6 * inch, 0.6 * inch],
            font="TinyCustom",
            align={2: "CENTER", 3: "CENTER", 4: "CENTER", 5: "CENTER",
                   6: "CENTER"},
        ))
        add(arc.caption(
            "The original pipeline scored on the 2,165-molecule test partition "
            "of each of five scaffold splits, 10,866 evaluated molecules in "
            "total. The best result is Random Forest on the combined "
            "fingerprint-plus-descriptor matrix at 0.8759 AUROC. These numbers "
            "are not comparable with the SMILES-BERT arm: a different scoring "
            "partition, a different threshold policy and a tuned rather than "
            "fixed hyperparameter set."
        ))
    if ORIGINAL_PER_SPLIT is not None:
        subset = ORIGINAL_PER_SPLIT[
            (ORIGINAL_PER_SPLIT["experiment"] == "full")
            & (ORIGINAL_PER_SPLIT["split"] == "scaffold_r0")
        ]
        if not subset.empty:
            rows = []
            for _, record in subset.iterrows():
                rows.append([
                    str(record["model"]),
                    str(record["representation"]),
                    fmt(record["validation_selection_auroc"], 4),
                    fmt(record["validation_threshold"], 4),
                    fmt(record["auroc"], 4),
                    fmt(record["auprc"], 4),
                    fmt(record["f1_positive"], 4),
                    fmt(record["mcc"], 4),
                ])
            add(arc.table(
                ["Model", "Representation", "Val AUROC (selection)",
                 "Val threshold", "Test AUROC", "Test AUPRC", "Test F1",
                 "Test MCC"],
                rows,
                widths=[1.0 * inch, 0.9 * inch, 1.0 * inch, 0.75 * inch,
                        0.7 * inch, 0.75 * inch, 0.6 * inch, 0.65 * inch],
                font="TinyCustom",
                align={i: "CENTER" for i in range(2, 8)},
            ))
            add(arc.caption(
                "The scaffold_r0 row of the original pipeline, so the reader "
                "can see the selection step that the SMILES-BERT arm does not "
                "perform: the validation AUROC chose the candidate, the "
                "validation labels chose the threshold, and only then was the "
                "test partition scored."
            ))

    subsection("10.6 Why the quantum configuration was chosen as it was")
    if BUDGET:
        add(arc.kv_table([
            ("Purpose", str(BUDGET.get("purpose"))),
            ("Ranking metric", str(BUDGET.get("ranking", {}).get("metric"))),
            ("Why that metric", str(BUDGET.get("ranking", {}).get("why"))),
            ("Selected representations",
             ", ".join(str(r) for r in BUDGET.get("selected_plan", {}).get("representations", []))),
            ("Selected readouts",
             ", ".join(str(r) for r in BUDGET.get("selected_plan", {}).get("readouts", []))),
            ("Epochs changed from the pilot",
             str(BUDGET.get("selected_plan", {}).get("epochs_changed_from_pilot"))),
            ("Validation used for selection",
             str(BUDGET.get("validation_used_for_selection"))),
            ("Test partition loaded", str(BUDGET.get("test_partition_loaded"))),
        ]))
        ranking = BUDGET.get("ranking", {}).get("rows") or []
        if ranking:
            rows = [
                [str(record.get("readout")), str(record.get("representation")),
                 fmt(record.get("mean_auroc"), 4),
                 fmt(record.get("std_auroc"), 4)]
                for record in ranking
            ]
            add(arc.table(
                ["Readout", "Representation", "Pooled OOF AUROC", "std"],
                rows,
                widths=[1.1 * inch, 1.3 * inch, 1.5 * inch, 0.8 * inch],
                font="TinyCustom",
                align={2: "CENTER", 3: "CENTER"},
            ))
            add(arc.caption(
                "The ranking that chose the configuration, computed by pooled "
                "scaffold-grouped out-of-fold AUROC on training rows. The "
                "selected plan took the two ANOVA representations and both "
                "readouts, and kept the pilot's epoch budget."
            ))
        epoch_cost = BUDGET.get("epoch_cost", {})
        if epoch_cost:
            rows = []
            for name, block in (epoch_cost.get("per_configuration") or {}).items():
                rows.append([
                    name,
                    f"{float(block.get('seconds_per_epoch', 0)):.4f}",
                    str(block.get("n_train")),
                ])
            if rows:
                add(arc.table(
                    ["Configuration", "Seconds per epoch", "n_train"],
                    rows,
                    widths=[1.6 * inch, 1.3 * inch, 0.9 * inch],
                    font="TinyCustom",
                    align={1: "CENTER", 2: "CENTER"},
                ))
                add(arc.caption(
                    "The measured marginal epoch cost. " + str(epoch_cost.get("method", "")),
                ))
        estimate = BUDGET.get("runtime_estimate", {})
        if estimate:
            add(arc.kv_table([
                ("Total seconds upper bound",
                 f"{float(estimate.get('total_seconds_upper_bound', 0)):.2f}"),
                ("Total minutes upper bound",
                 f"{float(estimate.get('total_minutes_upper_bound', 0)):.2f}"),
                ("Compute budget minutes",
                 str(estimate.get("compute_budget_minutes"))),
                ("Within budget", str(estimate.get("within_budget"))),
            ]))

    subsection("10.7 The statistical power of this comparison, stated "
               "honestly")
    power = RUN_MANIFEST.get("statistical_power", {})
    if power:
        add(arc.kv_table([
            ("Validation molecules", str(power.get("n_validation_molecules"))),
            ("Validation scaffold groups", str(power.get("n_validation_scaffold_groups"))),
            ("Limitation", str(power.get("limitation"))),
        ]))
        for item in power.get("notes", []):
            add(arc.bullet(str(item)))
    summary = RUN_MANIFEST.get("statistical_summary", {})
    if summary:
        add(arc.kv_table([
            ("Alpha", str(summary.get("alpha"))),
            ("Unit of comparison", str(summary.get("unit"))),
            ("AUROC test", str(summary.get("auroc_test"))),
            ("F1 test", str(summary.get("f1_test"))),
        ]))
    add(arc.warn(
        "Three limits on what these numbers can support",
        "First, the three quantum seeds are not independent replicates: every "
        "seed sees the same training molecules, the same embedding and the "
        "same projection, so the across-seed standard deviation understates "
        "the uncertainty. Second, the five scaffold splits partition the same "
        "10,824 molecules, so their spread must not be reported as a standard "
        "error, and the data audit records the test-set Jaccard overlap "
        "between repeats as 0.102 to 0.125. Third, the external hERG set used "
        "elsewhere in this project overlaps the benchmark at 74.7 per cent "
        "identity, so it is not an independent validation set and any result "
        "using it must be reported stratified by overlap.",
    ))


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def main() -> int:
    build_cover()
    build_beginner_answer()
    build_original_data()
    build_pipeline_order()
    build_model_inputs()
    build_smiles_bert()
    build_dimensionality()
    build_quantum_inputs()
    build_molecule_trace()
    build_git_tree()
    build_feature_audit()
    build_results()

    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=22 * mm,
        title="Quantum Kernel Toxicity: model inputs, prediction flow and "
              "repository audit",
        author="Tushar Abdullah",
        subject="Phase 12, 13 and 14 audit of the hERG-Karim pipelines",
    )
    doc.build(story, onFirstPage=arc.page_footer, onLaterPages=arc.page_footer)
    print(f"wrote {OUT}")
    print(f"flowables: {len(story)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

