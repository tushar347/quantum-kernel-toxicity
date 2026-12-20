# Final Research Gap Analysis

**Date:** 2026-12-17
**Branch:** `research/smiles-bert-hybrid-pipeline-2026-12-16` (no switch, no merge, no push)
**Scope:** Phase 1 of the master audit — what is genuinely unfinished, what is
scientifically essential, what can safely be skipped, and what should not be
pursued at all.

**Method.** Every claim below was re-derived from the repository in this
session, not carried forward from an earlier report. Where a prior report is
cited it is cited as a *claim to be checked*, and the check is recorded.
Nothing was written to disk outside this file.

**Classification**

| Class | Meaning |
|---|---|
| **A** | Critical scientific requirement. The research is not defensible without it. |
| **B** | Important publication improvement. Strengthens the work; does not change validity. |
| **C** | Optional research extension. A different, better paper; not this one. |
| **D** | Unnecessary work that should **not** be pursued. |

---

## 0. What this audit verified before classifying anything

These are independent re-derivations, not restatements. The counts matter
because they set the floor for what "complete" can mean.

| Check | Result |
|---|---|
| Test suite | **357 passed, 2 skipped, 0 failed** (2 skipped: `qiskit` absent) |
| Fold-CV leakage tests re-run in isolation | **15 passed, 0 failed** |
| Frozen protocol input checksums | **18 of 18 match**; `missing_inputs` empty |
| `data/raw/herg_karim.csv` SHA-256 | `554f5f6d…` — matches `data/raw/MANIFEST.json` |
| `data/processed/herg_karim.csv` SHA-256 | `33d946db…` — matches the frozen protocol's first checksum |
| `data/splits/herg_karim_scaffold.json` SHA-256 | `9445819e…` — matches the frozen protocol's second checksum |
| `pdflatex` / `xelatex` / `latexmk` / `tectonic` | **all absent** |
| `torch` / `transformers` in `.venv` | absent by design; present in `.venv-smilesbert` (2.5.1+cpu / 4.46.3) |
| SMILES-BERT frozen-test artefacts tracked in git | **0 of 6 paths tracked** — see item A1 |

---

# A. Critical scientific requirements

## A1 — The entire frozen-test result set is untracked and would be lost on a clean checkout

**What is missing.** Every file produced by the SMILES-BERT frozen-test phase
is untracked. `git ls-files` returns zero for all six paths:

| Path | Tracked files |
|---|---:|
| `results/smiles_bert_hybrid/final_test/` | 0 |
| `results/smiles_bert_hybrid/frozen_test_protocol/` | 0 |
| `results/smiles_bert_hybrid/methodology_audit/` | 0 |
| `src/qktox/smiles_bert/fold_cv.py` | 0 |
| `tests/test_smiles_bert_fold_cv_leakage.py` | 0 |
| `scripts/smiles_bert/12`–`20_*.py` (9 scripts) | 0 |
| `reports/final/` (3 reports) | 0 |

`git status --porcelain` shows **19 untracked paths**. The last commit
(`e47df3f`, 2026-12-16) predates the frozen-test work entirely.

**Why it matters.** The independent test evaluation, the frozen protocol, the
corrected cross-validation, the leakage tests and the two audit reports are the
load-bearing evidence for the paper's central claim. None of it is in version
control. The model checkpoints are additionally git-ignored
(`.gitignore:76 results/**/checkpoints/`), so even a commit would not preserve
the 84 `.npz` model files.

**Affects scientific validity?** Not the numbers — the files exist and verify.
It affects **reproducibility and auditability**, which is a validity condition
for a submission.

**How to complete.** Commit the 19 untracked paths. No computation. This
requires explicit approval under the safety rules ("never merge or push
without approval"); a commit is not a push but the rule is read conservatively
here.

**Cost.** Seconds. **Retraining required: no.**

---

## A2 — The repository's headline quantum-kernel claim is contradicted by its own data

**What is missing.** Nine documents state that the quantum fidelity kernel is
"at chance" at AUROC 0.4906:

`README.md:64`, `README.md:351-353`, `docs/limitations.md:85-91`,
`docs/quantum_methods.md:275-279`, `docs/results_summary.md:21-22`,
`docs/results_summary.md:79`, `docs/research_overview.md:63`,
`docs/research_overview.md:88-89`, `paper/quantum_benchmark/README.md:49`.

The figure 0.4906 is correct **for the table those documents cite**
(`QUANTUM_KERNEL_SUMMARY.csv`, 720 rows, defective summation maps only). But:

1. **`QUANTUM_KERNEL_SUMMARY.csv` contains zero `projected` rows.** The
   corrected-encoding results are present only in `QUANTUM_KERNEL_BENCHMARK.csv`
   (80 projected rows) and `quantum_kernel_fold_metrics.csv` (400 projected
   rows). The summary table the documents cite is missing them.
2. **On the corrected encoding the quantum kernel matches the classical
   kernels.** At the only regularisation the classical kernels received
   (C = 1.0), per-split best AUROC:

   | Split | Best projected | Best classical | Δ |
   |---|---:|---:|---:|
   | scaffold_r0 | 0.7294 (q12) | 0.7226 (tanimoto) | +0.0068 |
   | scaffold_r1 | 0.7272 (q10) | 0.7226 (tanimoto) | +0.0046 |
   | scaffold_r2 | 0.7104 (q12) | 0.7056 (rbf) | +0.0048 |
   | scaffold_r3 | 0.7154 (q12) | 0.7065 (rbf) | +0.0089 |
   | scaffold_r4 | 0.7290 (q10) | 0.7222 (rbf) | +0.0068 |
   | **mean** | | | **+0.0064** |

   Pooled over splits at C = 1.0: `projected_q10` 0.7166, `projected_q12`
   0.7157, `classical_rbf` 0.7143, `classical_tanimoto` 0.7142.
3. **The documents also misstate the coverage**: they say "3 splits, 5 folds".
   Both tables hold **5 splits** × 5 folds.

**Why it matters.** This is the single most consequential reporting error in
the repository. The project's own narrative is "the summation encoding was a
defect, the projected encoding fixes it, and the corrected kernel then matches
the classical kernel" — that is what
`archive_summation_encoding_20261213/README.md` says. But the documents that a
reader actually lands on report the *defective* number as the quantum result
and call it a negative finding about quantum kernels. The corrected result is
in the repository and is not reported anywhere.

**Affects scientific validity?** Yes, in the sense that a published number
would not match the repository's own data. It is fixable by documentation
alone; no computation is missing.

**How to complete.** Rewrite the nine passages to report the encoding
comparison as the result — defective map 0.4906, corrected map ~0.716, classical
~0.714 — and correct "3 splits" to "5 splits". Add a note that the summary
table omits the projected rows.

**Cost.** Writing only. **Retraining required: no.**

---

## A3 — `projected_q10_r2_linear` is a phantom configuration: `reps` has no effect on the projected feature map

**What is missing.** `QUANTUM_KERNEL_BENCHMARK.csv` reports 20 rows for
`projected_q10_r2_linear` and 20 for `projected_q10_r1_linear`. Their AUROC,
AUPRC, accuracy, F1 and MCC are **bit-identical** (max absolute difference
0.0); only `kernel_build_seconds`, `fit_seconds`, `brier_score` and `log_loss`
differ, and the latter two by ≤ 7.0e-06. By contrast, `hamming_q4` r1 vs r2
differ by up to **0.1113 AUROC**, so the comparison is not vacuous.

**Cause, confirmed by direct execution.** `build_projected_feature_map`
(`src/qktox/pennylane_kernel.py:190-209`) applies an `AmplitudeEmbedding`
followed by `spec.reps` layers of `RX` + `CNOT`. Because both the query and the
reference state pass through the **same** unitary, the fidelity
|⟨ψ(x)·U|ψ(x′)·U⟩|² = |⟨ψ(x)|ψ(x′)⟩|² is invariant to U. Verified directly:
reps 1, 2 and 3 give identical `K[0,1] = 0.306466030680` and
`K[2,5] = 0.002159535294`, while the summation map's kernel changes across the
same three values.

**Why it matters.** 20 of the 80 projected rows in the benchmark table are a
duplicate of another configuration, presented as a distinct depth comparison.
A reader comparing "r1 vs r2" on the projected map would conclude circuit depth
does not matter, when in fact depth was never varied in a way the kernel can
see. The defect is the same class as the summation-encoding defect: the circuit
as built cannot express what the configuration claims.

**Affects scientific validity?** The stored numbers are correct for the
configuration as built. The **configuration name overstates what was varied**.
The `reps` axis on the projected map is untested, not tested-and-found-flat.

**How to complete.** Two separate things:

1. **Reporting (no computation):** annotate the 20 `projected_q10_r2_linear`
   rows as a duplicate of `projected_q10_r1_linear` under a fidelity kernel,
   with the unitary-invariance reason. Do not delete them.
2. **A fix (new configuration, needs approval):** make the reps layer
   data-dependent (e.g. `RX(angle from x)` per layer) so depth is visible to
   the kernel. That is a new feature map, not a correction to the stored one.

**Cost.** Reporting: writing. Fix: a new map plus a benchmark re-run on the
quantum-kernel track (5 splits × 5 folds × 4 C values ≈ hours, based on the
recorded 5–60 s per kernel build). **Retraining required: no** for the
reporting fix; **yes** for the new map.

---

## A4 — `group_aware_qualifying_groups` reports 1182 where 98 groups qualified

**What is missing.** `scripts/smiles_bert/19_paired_statistics.py:466` writes
`int(bootstrap.group_count or 0)` into the `group_aware_qualifying_groups`
column. `PairedComparison.group_count` (`src/qktox/statistics.py:274`) is
`len(group_list)` — the number of **bootstrap** groups, not the number of groups
that qualified for the Wilcoxon test. All 31 rows of
`TEST_PAIRED_COMPARISONS.csv` therefore report 1182.

**Measured truth.** Recomputed on the 2,165 test molecules under both grouping
conventions:

| Convention | Total groups | Singletons | ≥2 members, one class | **Qualifying** |
|---|---:|---:|---:|---:|
| Per-molecule (`TEST_MANIFEST`) | 1186 | 861 | 227 | **98** |
| Sentinel (statistics) | 1182 | 856 | 228 | **98** |

The qualifying count is 98 either way, because all 5 acyclic molecules are
label 0 and contribute no qualifying group under either convention.

**Why it matters.** A reader checking whether the Wilcoxon test had enough
groups to be meaningful sees 1182 and concludes the test is well powered. It
had 98. The **p-values are correct** — `group_aware_p_value` is non-null on all
31 rows and reproduces to 1.11e-16 — but the sample size reported next to them
is 12× too large.

**Affects scientific validity?** The inference is unaffected. The reported
sample size is wrong, which is a reporting defect, not a statistical one.

**How to complete.** Add the true qualifying count as a new column in a **new
versioned namespace**; do not regenerate the existing table (that would delete
a result, which needs approval). The value is a pure recomputation from
`TEST_PREDICTIONS_classical.csv` and needs no bootstrap.

**Cost.** Seconds. **Retraining required: no.**

---

## A5 — `n_scaffold_groups` is 1182 in the statistics and 1186 in the manifest

**What is missing.** Two scripts group the 5 acyclic test molecules differently:

- `scripts/smiles_bert/15_evaluate_frozen_test.py:340` calls
  `scaffold_group_ids(scaffolds, mol_ids)`, which gives each missing-scaffold
  molecule its **own** group → 1186. Written to `TEST_MANIFEST.json` as
  `n_test_scaffold_groups`.
- `scripts/smiles_bert/19_paired_statistics.py:125` does
  `fillna("__acyclic__")`, collapsing all 5 into **one** sentinel group → 1182.
  Written to `TEST_PAIRED_COMPARISONS.csv` as `n_scaffold_groups`.

The dataset holds 1,181 distinct non-null scaffolds and 5 acyclic test
molecules.

**Why it matters.** Two files describing the same partition disagree on a
count. Neither is wrong in isolation; the inconsistency is what a reviewer
would flag. No interval is affected — the bootstrap resamples whichever
grouping it was given, and both were applied consistently within their own
script.

**Affects scientific validity?** No. **Affects auditability:** yes.

**How to complete.** Pick one convention, document it, and state both counts
with the reason. Recommend the per-molecule convention (it is the one used for
fold construction in `qktox.classical_cv`, so it is the one the benchmark's
splits are built on). Write the corrected column to a new namespace.

**Cost.** Seconds. **Retraining required: no.**

---

## A6 — The publication-benchmark paired statistics resampled molecules, not scaffold groups

**What is missing.** All 15 rows of
`results/publication_benchmark_v1/statistics/PAIRED_COMPARISONS.csv` report
`group_count == n_pairs` (7790, 7791, 7792, 7790, 7756) and a null
`group_aware_p_value`. The true scaffold-group counts for those same rows are
**4164, 4145, 4089, 4203, 4142**; the qualifying-group counts are 372, 370,
360, 366, 368.

The manifest states "the bootstrap resamples scaffold groups rather than
molecules", so the artefact contradicts its own manifest.

**This was already detected and correctly handled.** The frozen protocol
records it under `statistical_plan.stale_artefact_not_reused` and the SMILES-BERT
statistics were regenerated into `final_test/statistics/`. This audit confirms
the diagnosis independently and adds two facts the protocol did not record:

1. **`bootstrap_mean_difference` equals `auroc_difference` exactly on all 15
   rows** — i.e. the stored "bootstrap mean" is the point estimate, not a
   bootstrap mean. No bootstrap mean was stored.
2. **The stored confidence intervals do not reproduce** under any configuration
   tried: not molecule-level or scaffold-grouped, not 100 / 1,000 / 2,000
   replicates, not `default_rng` or `RandomState`, not `choice` or `integers`,
   not quantile or normal-approximation intervals. The stored p-values are all
   multiples of 0.02, consistent with 100 replicates, but the intervals do not
   match a 100-replicate run. The intervals are **unreproducible from the
   committed code and inputs**.

**Why it matters.** These 15 rows are the statistical evidence behind the
publication-benchmark classical model comparison. The AUROC values and DeLong
p-values reproduce exactly (max deviation 8.6e-17), so the **model ranking
survives**. The bootstrap intervals do not. A reviewer asking "show me the
bootstrap" cannot be answered from the committed code.

**Affects scientific validity?** The DeLong-based conclusions stand. The
bootstrap intervals in that file should not be quoted.

**How to complete.** Add a header note to the file (or a sibling note file)
recording that its bootstrap columns predate the committed statistics module and
do not reproduce, and that the authoritative scaffold-grouped statistics are in
`final_test/statistics/`. Do not overwrite the file. Optionally regenerate into
a new namespace using the current `paired_bootstrap` — the OOF predictions are
present, so this is a pure recomputation.

**Cost.** Note: writing. Regeneration: ~10 min for 15 comparisons at 2,000
replicates on 7,790 molecules. **Retraining required: no.**

---

## A7 — The submission report does not exist, and no document covers the full-cohort frozen-test results

**What is missing.** No file named or describing a submission report exists
anywhere in the repository — not in the working tree, not in `git log --all`.
The nearest candidates and why each fails:

| Path | Why it is not the submission report |
|---|---|
| `results/publication_benchmark_v1/reports/PUBLICATION_BENCHMARK_REPORT.md` (44 KB, 22 sections) | Scope is the 10,824-molecule benchmark. Contains two now-false statements (item B1). |
| `results/publication_benchmark_v1/RESUME_PROGRESS_REPORT.md` (15.6 KB) | A progress report from the same benchmark. |
| `paper/quantum_benchmark/` | A LaTeX stub: `main.tex` 35 lines, seven `sections/*.tex` totalling **360 words**, `references.bib` with **2 entries**. Never compiled; no toolchain. |
| `docs/smiles_bert_hybrid_pipeline.md` (22.8 KB) | Describes the **512-molecule pilot**, and lists "scale to the full 7,790-molecule partition" as future work — work that is now done. |
| `results/benchmark_summaries/RESULTS_INDEX.md` (187 lines) | Contains **zero** references to the SMILES-BERT work, the frozen test, or anything after 2026-12-13. Lists "Test-partition evaluation" as `not run`. |

**Why it matters.** The strongest evidence in the project — 43 models on a
pre-registered frozen test set of 2,165 molecules, with a corrected CV, a
verified novelty analysis and 31 paired comparisons — appears in **no
document** a reader would find. It exists only in `reports/final/`, which is
untracked (item A1) and is a status report, not a submission document.

**Affects scientific validity?** No. It is a deliverable gap.

**How to complete.** Write the Phase 7 documentation package. This is the
largest remaining writing task and is unavoidable for a university submission.

**Cost.** Writing. **Retraining required: no.**

---

# B. Important publication improvements

## B1 — `PUBLICATION_BENCHMARK_REPORT.md` contains two statements the repository now contradicts

| Line | Statement | Reality |
|---|---|---|
| 74-76 | "The final locked test-set evaluation has **not** been performed, because the model-selection protocol is not yet locked." | `MODEL_SELECTION_LOCK.json` has `status: "locked"`, selected `random_forest / ecfp4_rdkit_2d_14 / candidate 9`, mean inner-CV AUROC 0.8507947, and states "no frozen validation or test partition was opened". A locked test evaluation was then performed for the SMILES-BERT arm. |
| 797-806 | "What remains: 1. Complete classical tiers 2, 3 and 4. 2. Complete the VQC screening… 3. Run the perturbation, ensemble and learning-curve experiments. 4. Lock the model-selection protocol, then perform **one** final test-set evaluation. 5. Perform the external validation…" | Tiers 2-4 are `partial` but present; perturbation, ensemble and learning-curve outputs are present; the lock exists; a frozen test evaluation exists. The list is stale. |

**Why it matters.** A reviewer reading this report would conclude the project
is mid-flight. It is not.

**Affects scientific validity?** No. **How to complete:** add a dated addendum
at the top of the file pointing to the current state. Do not rewrite the
historical report — it is a record of what was true on 2026-12-13.

**Cost.** Writing. **Retraining required: no.**

---

## B2 — The quantum-kernel reporting rule must be added to every document that compares readouts

`reports/final/QUANTUM_IMPLEMENTATION_AUDIT.md` establishes a P0 rule: an
overlap-readout F1 or MCC at a fixed 0.50 must never be compared against a
sigmoid-readout F1 or MCC at the same threshold, because the overlap
probabilities occupy a band up to 22× narrower. This audit re-confirms the
underlying measurement on the stored test predictions:

| Representation | Readout | Seed | Test AUROC | Test F1 | Test MCC | Brier |
|---|---|---|---:|---:|---:|---:|
| anova_4d | overlap | 20261203 | 0.6714 | **0.2822** | 0.1715 | 0.2480 |
| anova_4d | sigmoid | 20261203 | 0.6888 | 0.6022 | 0.2876 | 0.2239 |
| anova_8d | overlap | 20261202 | 0.5875 | **0.0844** | **0.0083** | 0.2478 |
| anova_8d | sigmoid | 20261202 | 0.6654 | 0.6069 | 0.2415 | 0.2290 |

An MCC of 0.0083 beside an AUROC of 0.5875 is not a contradiction; it is a
threshold artefact. **The rule exists in one untracked report and in no
document.** `TEST_METRICS.csv` holds both readouts in a single table at
`test_threshold = 0.5` with no column carrying the warning.

**How to complete.** Add the rule to `docs/quantum_methods.md`,
`docs/limitations.md` and the Phase 7 evaluation report; add a
`readout_threshold_comparability` note column to a new copy of the metrics
table. **Cost.** Writing. **Retraining required: no.**

---

## B3 — The `FeatureMapSpec.name` default is still the defective summation encoding

`src/qktox/pennylane_kernel.py:36` defaults `name: FeatureMapName = "hamming"`.
`scripts/37_diagnose_quantum_kernel_signal.py:90` defaults
`--feature-map hamming`. The archive README documents the defect and its
correction; the default was never changed.

**Scope is bounded and was re-verified.** The SMILES-BERT quantum arm uses
`VQCSpec(encoding="multi_projected")`, a different code path, so **no
SMILES-BERT result is affected**. The defect is live only for a future caller
of `FeatureMapSpec()` and for the diagnostic script.

**Affects scientific validity?** No stored result. It is a trap for the next
caller.

**How to complete.** Change the default to `"projected"`, keep `"hamming"`
available for replaying historical results, add a guard test asserting
`FeatureMapSpec().name == "projected"`, and change the script default with a
printed warning when `hamming` is chosen. This is a **shared-module behaviour
change and needs approval**.

**Cost.** Small. **Retraining required: no.**

---

## B4 — Two verification checks are missing and both can be added without a new experiment

The quantum arm gates on gradient *existence* and input *reachability*. Neither
closes the gap the audits identified. Both prototypes were run in this session
and both pass:

| Check | Prototype result |
|---|---|
| Finite-difference gradient cross-check (n = 8, eps = 1e-6) | Analytic vs central differences: max relative error **4.7e-08** (theta), **2.6e-09** (head); bias agrees to 1e-10. Both readouts. |
| State-similarity preservation | State fidelity vs reduced-space similarity: Spearman **ρ = +0.5658** (p = 1.9e-96). The observable readout preserves less: **ρ = +0.3885**. |

The second is the check that would have caught the readout information loss the
sensitivity gate misses. Note the fidelity range is [3.8e-10, 0.983] with
diagonal exactly 1.0 — an earlier prototype using the observable QNode produced
values up to 15.06, which is impossible for a fidelity and was itself a bug.

**How to complete.** Promote both prototypes to tests in `tests/`. Do not change
the existing gates; extend them. **Cost.** Small. **Retraining required: no.**

---

## B5 — The quantum arm's across-seed spread is a lower bound

`projection_matrix` and `multi_projection_matrix` default to `seed=20260913`
and are called from `build_circuit` (lines 176, 180) and `build_state_circuit`
(lines 301, 305) **without passing a seed**. `VQCSpec.seed` never reaches the
projection. Confirmed: all 12 quantum runs share one `reduced_checksum` and one
`angle_checksum` per representation, across three seeds and two readouts.

So the recorded across-seed standard deviations measure θ and head
initialisation only, not the encoding. The one-line fix (add a
`projection_seed` field defaulting to 20260913, and pass it at the four call
sites) preserves every stored result bit-for-bit. The seed *sweep* is a new
experiment — see C1.

**Cost.** One line plus a spec field. **Retraining required: no** for the field;
**yes** for the sweep.

---

## B6 — Stale documents that a reviewer will read

| Document | Problem |
|---|---|
| `docs/EXPERIMENTAL_STATUS.md` (37 lines) | "Last updated: 24 November 2026" |
| `docs/RESEARCH_PROGRESS.md` (123 lines) | "Last updated: 24 November 2026" |
| `docs/limitations.md:182-185` | "No test-partition evaluation has been reported… Every classical number in this project is a training-partition measurement." — a frozen test evaluation now exists |
| `docs/limitations.md:121-122` | "The frozen test partition was never read for the quantum arm." — the SMILES-BERT quantum arm read it |
| `docs/limitations.md:295` | "The frozen test partitions \| Every classical and quantum number here is a training-partition or validation measurement." |
| `docs/classical_methods.md:176` | Same stale claim |
| `docs/smiles_bert_hybrid_pipeline.md:402` | Lists "scale to the full 7,790-molecule partition" as future work; it is done |
| `docs/supervisor_demo_2026-12-20.md:41` | Expects "311 passed, 2 skipped"; the suite is now 357 passed |
| `results/benchmark_summaries/RESULTS_INDEX.md` | Zero SMILES-BERT content; lists the test evaluation as `not run` |
| `docs/results_summary.md` | Headline table is pilot-era; the quantum-kernel row is wrong (item A2) |

**How to complete.** Add a dated "superseded by" note at the top of each rather
than rewriting history. **Cost.** Writing. **Retraining required: no.**

---

## B7 — The environment is not reproducible from the committed requirements

`requirements.txt` pins `numpy==2.4.6`, `pandas==3.1.0`, `rdkit==2026.9.1`.
The environment that produced the SMILES-BERT results has
**numpy 1.26.4, pandas 2.2.3, rdkit 2022.09.5**. Six virtual environments
exist with three different numpy/pandas/rdkit combinations:

| Env | numpy | pandas | rdkit | pennylane | torch |
|---|---|---|---|---|---|
| `.venv` | 1.26.4 | 2.2.3 | 2022.09.5 | 0.45.1 | — |
| `.venv-pennylane` | 2.4.6 | 3.1.1 | — | 0.45.1 | — |
| `.venv-quantum` | 2.4.6 | 3.1.1 | 2026.09.1 | — | — |
| `.venv-rdkit2026` | 2.4.6 | 3.1.0 | 2026.09.1 | — | — |
| `.venv-smilesbert` | 1.26.4 | 2.2.3 | 2022.09.5 | — | 2.5.1+cpu |

No document records which environment produced which result. PennyLane 0.45.1
emits a deprecation warning about NumPy < 2.0 in `.venv`.

**Why it matters.** A reviewer following `requirements.txt` gets a different
RDKit and a different NumPy from the ones that produced the numbers. RDKit
version changes can move fingerprints and descriptors.

**How to complete.** Write the actual per-environment package versions into the
Phase 7 reproducibility guide, with a table mapping each result family to the
environment that produced it. **Cost.** Small. **Retraining required: no.**

---

## B8 — The novel band cannot resolve small differences, and the documents do not say so quantitatively

The novel band holds 291 molecules in 218 scaffold groups with a positive rate
of 0.3265, against 0.5014 in the familiar band. Confidence-interval widths
measured on the stored table:

| Band | Min CI width | Median | Max |
|---|---:|---:|---:|
| familiar | 0.054 | 0.077 | 0.086 |
| novel | **0.127** | **0.149** | **0.174** |

**A difference below roughly 0.10 AUROC within the novel band is not
resolvable.** The per-band positive-rate gap means a novel-band AUROC drop
mixes a structural-novelty effect with a class-balance effect, and the two
cannot be separated with this design.

This is not a defect — it is a limit that must be stated. The current documents
state the band size but not the resolution.

**How to complete.** Add the CI-width table and the resolution statement to the
Phase 7 novelty report. **Cost.** Writing. **Retraining required: no.**

---

# C. Optional research extensions

These are legitimate experiments that would each make a *different* paper. None
is required for a defensible conclusion on the stated research question, and
the directive is explicit that the objective is completion, not an endless
research process.

## C1 — Projection-seed sweep (~4 min, needs approval)

Would convert the across-seed spread from a lower bound into a measurement
(item B5). Cheap. But it is a **new quantum experiment**, and the interpretation
is bounded: a spread across projection seeds is the spread of a random feature
map, not evidence about the population. It cannot change the primary conclusion
(the quantum arm is competitive-but-not-superior on anova_4d and inconclusive
on anova_8d).

## C2 — Overlap-readout calibration (~10 min, needs approval)

Would fit Platt or isotonic calibration on training-side out-of-fold predictions
and apply it unchanged to test, as a **new** configuration
`overlap_calibrated`. It addresses the P0 calibration issue. It cannot change
the AUROC ranking — calibration is monotone — so it affects only the
threshold-dependent metrics, which are already flagged as non-comparable
(item B2).

## C3 — Trained reference-state ablation (moderate, needs approval)

`reference_theta_source = "trained"` would re-select the 16 reference states
after training. Answers whether the untrained reference frame costs anything.
Needs a second training pass. Does not bear on the primary question.

## C4 — Cross-partition confirmation (expensive, needs approval)

Would re-run the SMILES-BERT arm on `scaffold_r1`–`r4`. The embeddings and
projections exist only for `full_` (scaffold_r0) and `pilot_`; the encoder would
have to re-embed four more partitions. **Must be reported as partition
stability, never as a standard error over replicates** — the five partitions
share molecules (pairwise test-set Jaccard ≈ 0.115).

Note the fingerprint arm already has all five partitions with molecule-level
predictions and novelty values (76,062 rows across 5 splits), so a
**fingerprint-only** cross-partition novelty confirmation is cheap and is
scoped as B9 below.

## C5 — External validation stratified by overlap (moderate, needs approval)

The external set is **not independent**: 413 of 553 molecules (74.68%) match
the benchmark by InChIKey exact or parent; 87.34% overlap at some level; 82
label conflicts among 483 overlapping molecules (16.98%). Per
`EXTERNAL_PARTITION_MEMBERSHIP.csv`, 67–93 external molecules sit inside each
partition's frozen test set:

| Split | In train | In validation | In test |
|---|---:|---:|---:|
| scaffold_r0 | 281 | 57 | 75 |
| scaffold_r1 | 300 | 45 | 68 |
| scaffold_r2 | 290 | 30 | 93 |
| scaffold_r3 | 288 | 38 | 87 |
| scaffold_r4 | 319 | 27 | 67 |

An unstratified external score would mostly re-score the test set. Stratified
scoring is the only defensible form. The overlap audit is complete; scoring is
deferred.

## C6 — Fine-tuning the encoder (expensive)

The whole SMILES-BERT arm uses a frozen, never-fine-tuned ChemBERTa. Fine-tuning
could close the gap to the fingerprint arm, but it invalidates every stored
embedding and is a different experiment with a different research question.

## C7 — Circuit-depth, qubit-count and SPSA axes on the VQC

`docs/limitations.md:186-196` records SPSA, three layers, `anova_4d` and the raw
2,048-bit fingerprint as unswept. `anova_4d` has since been swept in the
full-cohort SMILES-BERT work, so that line is stale. The rest remain untested,
not rejected. Note that C7's depth axis on the *projected kernel* is blocked by
item A3.

## B9 — Fingerprint-only cross-partition novelty confirmation (cheap, no new training)

Distinct from C4: the fingerprint arm already has molecule-level test
predictions **and** novelty values for all five partitions. Recomputing
per-band AUROC across partitions requires no model, no embedding and no
training — only a read of `advanced_analysis_inputs.csv`. It would answer
"is the familiar→novel degradation stable across partitions?" for the strongest
arm. Novel-band sizes per partition: 291, 291, 344, 336, 348. Positive rates
vary from 0.2955 to 0.4799, so the class-balance confound is itself unstable
across partitions and should be reported.

**Cost.** Minutes. **Retraining required: no.**

---

# D. Unnecessary work that should not be pursued

| # | Item | Why not |
|---|---|---|
| D1 | Re-running the corrected fold-specific CV | 15/15 leakage tests pass; the audit JSON records `reproduction_matches_committed: true` on all five representations; the before/after table is complete. The corrected numbers are training-side estimates only and were never used for selection. |
| D2 | Re-verifying the novelty computation | Recomputed from the 7,790 training SMILES; max absolute deviation **0.0**; correlation 1.0. All 172 rows verified. |
| D3 | Re-verifying the 36 test metrics | All reproduce from saved predictions to ≤ 8.88e-16; all 36 confusion matrices sum to 2,165; all thresholds are 0.50. |
| D4 | Re-verifying the 31 paired comparisons | AUROC, differences, DeLong p (max dev 9.9e-17), Wilcoxon p (1.1e-16), Holm-adjusted p (7.0e-16) and all classification logic verified. Only the reported sample size is wrong (item A4). |
| D5 | Re-ranking the quantum configurations on the corrected CV numbers | The ranking was made on the recorded numbers, before the protocol was frozen. Re-ranking now is a selection decision made after freezing. The frozen protocol records this and deliberately does not re-rank. |
| D6 | Re-selecting the pooling strategy (mean vs CLS) | Full-cohort CV measured mean pooling 0.7437 ± 0.0155 against CLS 0.7208 ± 0.0057, and CLS is still the pre-registered selection. Changing it invalidates every stored embedding and every recorded result. |
| D7 | Re-deriving the IC50 label rule | The TDC table has three columns (`Drug_ID`, `Drug`, `Y`) and no activity value. `docs/dataset_and_curation.md:29-63` documents this as an open provenance question. It cannot be resolved from the repository. |
| D8 | Compiling the LaTeX manuscript | No toolchain exists (`pdflatex`, `xelatex`, `latexmk`, `tectonic` all absent). Installing one is out of scope. Write the submission report in Markdown, which the repository already uses for every other document. |
| D9 | Re-running the 512-molecule pilot | It is a historical pilot. Its artefacts are intact and its scope is documented. It must never be mixed with the full-cohort results, which is a reporting rule, not a re-run. |
| D10 | Adding more classical model families | 36 models were evaluated on the frozen test set. The fingerprint arm already beats every SMILES-BERT model by a margin that survives Holm correction in 6 of 7 comparisons. A seventh classical family changes nothing. |
| D11 | Fixing `gradient_boosting`'s missing CV lock | Its candidate 4 carries `selected_by_cv = False` on every split and is documented as exploratory. It is not part of the primary comparison. |
| D12 | Generating an updated PDF | The repository's PDF generators write to fixed paths that already hold files, and a PDF would duplicate the Markdown without adding evidence. Available on request. |

---

## Summary

| Class | Count | Retraining needed | New experiment needed |
|---|---:|---|---|
| **A** — critical | 7 | 0 | 0 |
| **B** — important | 9 | 0 | 0 |
| **C** — optional | 7 | 3 of 7 | 6 of 7 |
| **D** — do not pursue | 12 | 0 | 0 |

**Every A and B item is completable without training a model.** The research
does not need another experiment to be defensible. It needs its existing
evidence committed, its reporting corrected in nine documents, two statistical
labels fixed in a new namespace, and a submission document written.

## The one-sentence finding of this audit

The project's central negative result is sound and well-evidenced, but the
repository currently **understates its own strongest quantum finding** (the
corrected projected kernel matches the classical kernels at +0.0064 AUROC) while
**overstating its statistical sample size** (98 qualifying groups reported as
1182) and **describing a phantom configuration** (20 `projected_q10_r2_linear`
rows identical to `r1`, because the reps layer is invisible to a fidelity
kernel).

## What was not done

- No file was created, modified, overwritten or deleted outside this document.
- No experiment was run. No model was trained. No configuration was changed.
- No branch was switched, merged, reset or pushed. No commit was made.
- No default was changed, including the P0 `FeatureMapSpec.name` default.
- The `group_aware_qualifying_groups` and `n_scaffold_groups` corrections were
  computed but **not written**, because the directive requires them in a new
  versioned namespace and that is Phase 2 work.

---

**Verification performed in this session, with the method used:**

| Claim | How it was checked |
|---|---|
| 18 frozen checksums | SHA-256 of each file recomputed and compared |
| Test suite | `pytest tests/ -q` → 357 passed, 2 skipped |
| Leakage tests | `pytest tests/test_smiles_bert_fold_cv_leakage.py -q` → 15 passed |
| Publication `group_count` defect | Scaffold groups recomputed from `molecule_metadata.csv` for all 15 rows |
| Publication DeLong p-values | `delong_roc_variance` re-run on all 15 rows; max dev 8.6e-17 |
| Publication bootstrap intervals | 20 configurations tried (2 groupings × 5 replicate counts × 2 seeds × 2 RNGs, plus normal-approximation); none reproduce |
| Qualifying-group count | Recomputed from `TEST_PREDICTIONS_classical.csv` under both grouping conventions |
| `reps` no-op on the projected map | Direct execution: reps 1/2/3 give identical kernel entries; summation map's kernel changes |
| Unitary-invariance cause | Direct execution on 4 random state pairs |
| Projected vs classical kernel AUROC | Recomputed from `QUANTUM_KERNEL_BENCHMARK.csv` at matched C = 1.0 |
| Summary-table omission | `QUANTUM_KERNEL_SUMMARY.csv` projected rows counted: 0 of 770 |
| Environment versions | All six venvs interrogated directly |
| LaTeX toolchain | `which pdflatex xelatex latexmk tectonic` — all absent |
| Git tracking | `git ls-files` on all six frozen-test paths: 0 each |
