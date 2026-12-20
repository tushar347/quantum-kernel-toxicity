# REPORT FACTS LEDGER

**Purpose.** Every number, hash, identifier and file reference that the updated plain-English
project status report may quote, with the exact artefact it came from, and a VERIFIED /
NOT VERIFIED mark.

**Scope.** Read-only audit. No existing file was modified, no result was recomputed into a
stored artefact, no git operation was performed. This ledger is the only file created.

**Audit date.** 2026-12-19.

**Protocol tags used throughout** (matching `configs/smiles_bert_hybrid.yaml` and the
documentation package):

| Tag | Meaning | Size |
|---|---|---|
| **[PILOT]** | Historical pilot | 128–512 molecules. Not evidence for any conclusion. |
| **[VAL]** | `scaffold_r0` validation partition | 869 molecules |
| **[CV]** | Corrected fold-specific training-side CV | 7,790 molecules |
| **[TEST]** | `scaffold_r0` frozen independent test partition | 2,165 molecules |
| **[KERNEL]** | 512-molecule scaffold-CV kernel track | 512 molecules |

**Marking convention.**

- **VERIFIED** — read directly from the named file, or recomputed from it, during this audit.
- **NOT VERIFIED** — could not be established from any file in the repository or from a run
  performed in this audit. Must not be asserted in the report.

---

## 0. Four things that must not be glossed over

1. **`git log e47df3f..HEAD` is empty because HEAD *is* `e47df3f`.** Everything the user asked
   about as "changed since e47df3f" exists only as **untracked working-tree files**. There is
   no commit after `e47df3f`. See §1.1.
2. **The t-SNE / visualisation work was added *by* `e47df3f` itself**, not after it. See §1.4.
3. **The old 17 Dec 2026 report is not in the repository.** It lives only at
   `C:\Users\USERAS\Downloads\Quantum_Kernel_Toxicity_Complete_Project_Report_UPDATED.pdf`.
   Every old-report quotation in §4 carries that source. See §2.18.
4. **Two internal count discrepancies exist and are already explained elsewhere** — the
   17-vs-43 model count and the 1186-vs-1182 scaffold-group count. See §5.

---

## 1. What changed since commit `e47df3f`

### 1.1 The commit range is empty

| Fact | Value | Source | Status |
|---|---|---|---|
| `git rev-parse HEAD` | `e47df3ff6b2f8708e1b3c2b8f8c2cc05843a9503` | git | VERIFIED |
| Current branch | `research/smiles-bert-hybrid-pipeline-2026-12-16` | git | VERIFIED |
| `git log e47df3f..HEAD --oneline` | **empty** | git | VERIFIED |
| `e47df3f` subject | `results: add the full-cohort SMILES-BERT classical and quantum comparison` | `git show -s` | VERIFIED |
| `e47df3f` author | Tushar Abdullah | `git show -s` | VERIFIED |
| `e47df3f` date | Wed Dec 16 23:39:19 2026 +0600 | `git show -s` | VERIFIED |
| `e47df3f` size | 36 files changed, 35,667 insertions(+) | `git show --stat` | VERIFIED |
| Preceding commit | `db6ebee9c30973c607463b324acf1b33f4884b8f` — "feat: extend the SMILES-BERT pipeline to the 7,790-molecule cohort" | `git rev-parse db6ebee` | VERIFIED |

**Consequence for the report:** there is no post-`e47df3f` commit to describe. All of the
final-test, novelty, freeze, verification and documentation work is uncommitted work in the
working tree.

### 1.2 Tracked modifications (uncommitted)

`git diff --stat` reports exactly two files:

| File | Change |
|---|---|
| `src/qktox/pennylane_kernel.py` | +54 / −8 |
| `scripts/37_diagnose_quantum_kernel_signal.py` | +30 / −1 |
| **Total** | **2 files changed, 76 insertions(+), 8 deletions(−)** |

VERIFIED by `git diff --stat` and by reading the diff. Substance of the change:

- `FeatureMapSpec.name` default changed `"hamming"` → `"projected"`.
- `reference_states` cache key now also includes `int(reference.shape[1])` and a
  `hashlib.sha256(np.ascontiguousarray(reference).tobytes()).hexdigest()` digest, so two
  different reference matrices of the same row count can no longer collide.
- `scripts/37_diagnose_quantum_kernel_signal.py` `--feature-map` default changed to
  `"projected"`, plus two new runtime warnings: one for summation maps (`hamming`, `angle`,
  `zz`), one for `projected` with `reps != 1`.
- The docstring now states the measured evidence that `reps` cannot move a projected fidelity
  kernel: prepared states at `reps=1` vs `reps=2` differ by 0.30 in maximum absolute
  amplitude while the kernel matrices agree to 1.3e-15.

### 1.3 Untracked working-tree additions

| Group | Files | Status |
|---|---:|---|
| `frontend/` | 5,307 | VERIFIED |
| `results/smiles_bert_hybrid/**` | 36 | VERIFIED |
| `reports/final/**` | 25 | VERIFIED |
| `scripts/smiles_bert/**` | 16 | VERIFIED |
| `tests/` | 2 | VERIFIED |
| `src/qktox/` | 1 | VERIFIED |
| `scripts/` (top level) | 2 | VERIFIED |
| `paper/progress_reports/` | 1 | VERIFIED |
| **Total excluding `frontend/`** | **83** | VERIFIED |
| **Total including `frontend/`** | **5,390** | VERIFIED |
| Top-level `git status --short` entries | 30 | VERIFIED |

Named untracked files:

- **Scripts (18):** `scripts/audit_report_common.py`, `scripts/generate_model_inputs_audit_pdf.py`,
  `scripts/smiles_bert/12_corrected_reduction_cv.py` through `27_band_spanning_addendum.py` (16 files).
- **Source (1):** `src/qktox/smiles_bert/fold_cv.py`.
- **Tests (2):** `tests/test_pennylane_kernel_encoding_default.py`,
  `tests/test_smiles_bert_fold_cv_leakage.py`.
- **Report (1):** `paper/progress_reports/Quantum_Kernel_Toxicity_Model_Inputs_Prediction_Flow_and_Repository_Audit.pdf`
  (203,580 B, mtime 2026-12-17 02:19).

### 1.4 t-SNE / visualisation work — provenance

**This work is tracked and was added by `e47df3f`, not after it.** `git show --name-only e47df3f`
lists all four full-cohort figures.

| Figure | Bytes | mtime | Added by | Status |
|---|---:|---|---|---|
| `results/smiles_bert_hybrid/SMILES_BERT_FEATURE_SPACE_TSNE_full.png` | 1,164,261 | 2026-12-16 22:44 | `e47df3f` | VERIFIED |
| `results/smiles_bert_hybrid/SMILES_BERT_FEATURE_SPACE_UMAP_full.png` | 864,728 | 2026-12-16 22:48 | `e47df3f` | VERIFIED |
| `results/smiles_bert_hybrid/SMILES_BERT_REDUCED_PCA_4D_TSNE_full.png` | 651,427 | 2026-12-16 22:48 | `e47df3f` | VERIFIED |
| `results/smiles_bert_hybrid/SMILES_BERT_REDUCED_PCA_8D_TSNE_full.png` | 675,991 | 2026-12-16 22:49 | `e47df3f` | VERIFIED |

Earlier pilot-scale counterparts (222,257 / 451,330 / 86,603 / 87,381 B, all mtime 2026-12-16 19:20)
also exist. Much older teacher-requirement figures:

| Figure | Bytes | mtime | Added by | Status |
|---|---:|---|---|---|
| `results/reports/herg_karim/teacher_requirements/figure2_classical_tsne.png` | 139,608 | 2026-11-24 00:04 | `43511dd` | VERIFIED |
| `results/reports/herg_karim/teacher_requirements/figure3_quantum_tsne.png` | 133,165 | 2026-11-24 00:04 | `43511dd` | VERIFIED |

`43511dd` = "Implement PennyLane hybrid QML research pipeline", Tue Nov 24 01:10:26 2026 +0600. VERIFIED.

**New, untracked test figures** (all mtime 2026-12-17 04:26, `results/smiles_bert_hybrid/final_test/figures/`):

| File | Bytes |
|---|---:|
| `15_novelty_band_auroc_by_arm.png` | 137,898 |
| `16_familiar_versus_novel.png` | 101,088 |
| `17_matched_quantum_versus_classical.png` | 151,683 |
| `18_all_models_test_auroc.png` | 235,409 |
| `19_paired_difference_forest.png` | 329,669 |
| `FIGURE_MANIFEST.json` | 1,067 |

`FIGURE_MANIFEST.json` — generated 2026-12-16T22:26:23.417100+00:00 by
`scripts/smiles_bert/20_generate_figures.py`; `figures_skipped: []`; sources note
"TEST_METRICS.csv reproduced from saved predictions to 8.9e-16",
"TEST_NOVELTY_STRATIFIED.csv novelty recomputed from training SMILES, max abs deviation 0.0",
"TEST_METRICS_fingerprint_arm_fixed050.csv reproduced from stored fingerprint probabilities at fixed 0.50".
VERIFIED.

### 1.5 Final test evaluation — new, untracked

`results/smiles_bert_hybrid/final_test/` (mtimes 2026-12-17 03:45–12:26):

| File | Bytes | mtime |
|---|---:|---|
| `TEST_PREDICTIONS_classical.csv` | 10,288,268 | 03:52 |
| `TEST_PREDICTIONS_quantum.csv` | 6,365,081 | 03:52 |
| `TEST_NOVELTY_STRATIFIED.csv` | 60,225 | 04:07 |
| `TEST_METRICS.csv` | 26,725 | 03:52 |
| `TEST_MANIFEST.json` | 17,716 | 03:52 |
| `TEST_CONFUSION_MATRICES.csv` | 4,643 | 03:52 |
| `TEST_METRICS_fingerprint_arm_fixed050.csv` | 4,866 | 03:49 |
| `TEST_NOVELTY_BANDS_fingerprint_arm_fixed050.csv` | 2,585 | 03:49 |
| `TEST_EMBEDDING_MANIFEST.json` | 2,210 | 03:45 |
| `TEST_NOVELTY_STRATIFIED_MANIFEST.json` | 2,181 | 04:07 |

Subdirectories: `statistics/` (3 files, 04:21), `statistics_corrected_v2/` (3 files, 11:45),
`novelty_independent_verification/` (7 files, 12:16–12:26), `figures/` (6 files, 04:26).

Prediction file shapes — VERIFIED: `TEST_PREDICTIONS_classical.csv` 51,960 × 12
(24 models × 2,165); `TEST_PREDICTIONS_quantum.csv` 25,980 × 12 (12 models × 2,165). Columns:
`arm, representation, model, readout, seed, partition, mol_id, smiles, scaffold, y_true, p_pred, predicted_label_fixed050`.

### 1.6 Novelty-stratified analysis — new, untracked

Scripts `17_novelty_stratified_analysis.py` (03:55), `25_verify_novelty_analysis.py` (12:01),
`26_novelty_degradation_analysis.py` (12:25), `27_band_spanning_addendum.py` (12:26).

Artefacts: `TEST_NOVELTY_STRATIFIED.csv`, `TEST_NOVELTY_STRATIFIED_MANIFEST.json`,
`TEST_NOVELTY_BANDS_fingerprint_arm_fixed050.csv`, and in
`novelty_independent_verification/`: `NOVELTY_INDEPENDENT_VERIFICATION.json`,
`NOVELTY_DEGRADATION.csv`, `NOVELTY_DEGRADATION_DIFFERENCE_IN_DIFFERENCES.csv`,
`NOVELTY_DEGRADATION_REPORT.json`, `NOVELTY_BAND_GEOMETRY_all_partitions.csv`,
`BAND_SPANNING_GROUP_COUNTS_ADDENDUM.json`. All VERIFIED.

### 1.7 Freeze — new, untracked

`results/smiles_bert_hybrid/frozen_test_protocol/FROZEN_TEST_PROTOCOL.json` (14,475 B, mtime
2026-12-17 03:38). `frozen_at_utc = 2026-12-16T21:38:05.885459+00:00`, written by
`scripts/smiles_bert/13_freeze_test_protocol.py`. VERIFIED.

### 1.8 Tests

| Fact | Value | Source | Status |
|---|---|---:|---|
| Tests collected | 369 | `pytest --collect-only -q` (this audit) | VERIFIED |
| Distinct test files on disk | 39 (37 tracked + 2 untracked) | `ls tests/*.py`, `git ls-files tests/` | VERIFIED |
| Distinct test files collected | 37 | `pytest --collect-only -q` | VERIFIED |
| Files not collected | `tests/test_quantum_reservoir.py`, `tests/test_vqc.py` (both `pytest.importorskip("qiskit")`) | VERIFIED |
| Tests in the 2 untracked files | 27 | `pytest --collect-only` on those two files | VERIFIED |
| Recorded full-suite result | **369 passed, 2 skipped, 7 warnings in 352.25s** | pytest run output read in this audit | VERIFIED as a recorded run; the full suite was **not re-executed** in this audit |

The two skips are the qiskit import failures above. `qiskit` is absent from `.venv` (VERIFIED).

### 1.9 Documentation package — new, untracked

`reports/final/` holds **25 markdown files, 844,963 bytes total** (VERIFIED:
`find reports/final -name "*.md" | wc -l` = 25; byte sum = 844,963). 12 are top-level, 13 are in
`documentation_package/` (12 numbered documents + `README.md`).

Top-level, by mtime:

| File | Bytes | mtime |
|---|---:|---|
| `CORRECTED_CV_BEFORE_AFTER.md` | 8,941 | 2026-12-17 04:04 |
| `QUANTUM_IMPLEMENTATION_AUDIT.md` | 19,416 | 2026-12-17 04:06 |
| `OVERNIGHT_RESEARCH_STATUS.md` | 55,510 | 2026-12-17 04:57 |
| `FINAL_RESEARCH_GAP_ANALYSIS.md` | 36,773 | 2026-12-17 11:34 |
| `QUANTUM_IMPLEMENTATION_INVESTIGATION.md` | 22,941 | 2026-12-17 13:36 |
| `FINAL_RESEARCH_NARRATIVE.md` | 16,130 | 2026-12-17 14:09 |
| `FINAL_EXPERIMENT_DECISION_MATRIX.md` | 27,982 | 2026-12-17 14:13 |
| `FINAL_SCIENTIFIC_EVALUATION.md` | 33,576 | 2026-12-17 14:13 |
| `FINAL_PROTOCOL_FREEZE.md` | 27,155 | 2026-12-17 14:24 |
| `FINAL_PUBLICATION_READINESS_ASSESSMENT.md` | 28,391 | 2026-12-19 02:46 |
| `FINAL_COMPLETION_FRAMEWORK.md` | 24,910 | 2026-12-19 02:47 |
| `FINAL_PROJECT_COMPLETION_REPORT.md` | 55,207 | 2026-12-19 02:57 |

`documentation_package/`:

| File | Bytes | mtime |
|---|---:|---|
| `01_SHORT_ACADEMIC_SUBMISSION_REPORT.md` | 17,878 | 2026-12-17 14:38 |
| `02_FULL_TECHNICAL_RESEARCH_REPORT.md` | 54,515 | 2026-12-17 14:42 |
| `03_FINAL_METHODOLOGY.md` | 57,916 | 2026-12-19 01:43 |
| `04_DATASET_AND_FEATURE_DICTIONARY.md` | 50,992 | 2026-12-19 02:02 |
| `05_MODEL_COMPARISON_TABLES.md` | 41,579 | 2026-12-17 15:35 |
| `06_INDEPENDENT_TEST_EVALUATION.md` | 26,804 | 2026-12-17 15:35 |
| `07_NOVELTY_ANALYSIS.md` | 32,432 | 2026-12-17 15:35 |
| `08_STATISTICAL_COMPARISON.md` | 21,710 | 2026-12-17 15:35 |
| `09_REPRODUCIBILITY_GUIDE.md` | 36,804 | 2026-12-19 02:07 |
| `10_RESEARCH_LIMITATIONS.md` | 39,608 | 2026-12-19 02:38 |
| `11_MANUSCRIPT.md` | 69,292 | 2026-12-19 02:43 |
| `12_PRESENTATION.md` | 32,997 | 2026-12-19 02:44 |
| `README.md` | 5,504 | 2026-12-19 02:45 |

`documentation_package/README.md` — VERIFIED:

- **Freeze ID:** `qk-tox-final-freeze-2026-12-17`
- **Head commit at freeze:** `e47df3ff6b2f8708e1b3c2b8f8c2cc05843a9503`
- **Branch:** `research/smiles-bert-hybrid-pipeline-2026-12-16` "(no switch, no merge, no push)"
- States "No branch was switched, merged, reset or pushed. No commit was made."

### 1.10 Other new work

- `src/qktox/smiles_bert/fold_cv.py` (13,948 B, 2026-12-17 03:28) — the corrected fold-specific
  reduction CV module.
- `results/smiles_bert_hybrid/methodology_audit/` — `REDUCTION_CV_LEAKAGE_AUDIT_full.csv` (1,204 B),
  `REDUCTION_CV_LEAKAGE_AUDIT_full.json` (20,772 B), `TEST_RESULTS_VERIFICATION.json` (31,037 B).
- `results/smiles_bert_hybrid/fold_cv_independent_verification/` —
  `CORRECTED_ENDPOINT_SELECTION.csv` (2,097 B), `FOLD_CV_INDEPENDENT_VERIFICATION.json` (27,016 B),
  `PERTURBATION_NON_VACUITY_CONTROL.json` (11,998 B), `UNREDUCED_ARM_DTYPE_ADDENDUM.json` (2,693 B).
- `frontend/` — untracked, contains only `dist`, `node_modules`, `tsconfig.tsbuildinfo`. Not
  git-ignored (`git check-ignore` returns nothing). VERIFIED.

---

## 2. Facts ledger

### 2.1 Git identity, branch and remotes

| Fact | Value | Source | Status |
|---|---|---|---|
| HEAD SHA | `e47df3ff6b2f8708e1b3c2b8f8c2cc05843a9503` | `git rev-parse HEAD` | VERIFIED |
| Branch | `research/smiles-bert-hybrid-pipeline-2026-12-16` | git | VERIFIED |
| Upstream | `github/research/smiles-bert-hybrid-pipeline-2026-12-16` | `git rev-parse --abbrev-ref @{u}` | VERIFIED |
| Ahead / behind upstream | 0 / 0 | `git rev-list --left-right --count @{u}...HEAD` | VERIFIED |
| Remote `github` | `https://github.com/leenyx-codedcharm/Quantum-Kernel-Toxicity.git` | `git remote -v` | VERIFIED |
| Remote `origin` | `https://github.com/tushar347/quantum-kernel-toxicity.git` | `git remote -v` | VERIFIED |
| Local `main` | `9b610fabc2627013e9f0ed9f1e8f395c5720f14c` | `git rev-parse main` | VERIFIED |
| `github/main` | `9b610fabc2627013e9f0ed9f1e8f395c5720f14c` (== local `main`) | `git rev-parse github/main` | VERIFIED |
| `origin/main` | `cc5eec6e3f5cabea0a8c1dc2984a4844c6d2a9f0` | `git rev-parse origin/main` | VERIFIED |
| `main` is an ancestor of HEAD | Yes | `git merge-base --is-ancestor main HEAD` | VERIFIED |
| Commits on `github/main` not on `origin/main` | 7 (`origin/main` is the merge base; `origin/main..github/main` = 7, `github/main..origin/main` = 0) | `git rev-list --count` | VERIFIED |
| Research branch merged into `main` | **No** | `main` is an ancestor of HEAD, i.e. HEAD is ahead of `main` | VERIFIED |

**Correction to a claim carried into earlier sessions:** `origin/main` is *behind* `github/main`
by 7 commits, not ahead. `git rev-list --count github/main..origin/main` = 0 and
`git rev-list --count origin/main..github/main` = 7, with `git merge-base github/main origin/main`
= `cc5eec6e3f5cabea0a8c1dc2984a4844c6d2a9f0` = `origin/main` itself. VERIFIED.

### 2.2 Repository structure at HEAD

`git ls-tree --name-only HEAD` (VERIFIED):
`.github`, `.gitignore`, `Makefile`, `README.md`, `configs`, `data`, `docs`, `environment.yml`,
`experiments`, `paper`, `pytest.ini`, `requirements-quantum.txt`, `requirements.txt`, `results`,
`scripts`, `src`, `tests`.

| Fact | Value | Source | Status |
|---|---|---|---|
| `.github/` tracked contents | `copilot-instructions.md` **only** | `git ls-tree -r --name-only HEAD -- .github` | VERIFIED |
| `.github/workflows` | **does not exist** | `ls .github/workflows` → no such directory | VERIFIED |
| `.github/modernize/` | exists on disk, **untracked** | `ls -la .github/`; `git ls-files .github/modernize` empty | VERIFIED |
| `Makefile` | exists, 125 B, mtime 2026-11-06 17:04 | `ls -la` | VERIFIED |
| `environment.yml` | exists, 261 B, mtime 2026-11-06 17:04 | `ls -la` | VERIFIED |
| `requirements-quantum.txt` | exists, tracked | `git ls-tree` | VERIFIED |
| `docs/` | 26 entries | `ls docs/` | VERIFIED |
| `experiments/` | tracked; contains `README.md`, `herg_ltn_replication`, `qere_herg` | `git ls-tree` | VERIFIED |
| `paper/protocol.md` | 21,611 B, mtime 2026-12-07 12:54 | `ls -la` | VERIFIED |
| `scripts/smiles_bert/` tracked | 11 files (`01_audit_inputs.py` … `11_full_cohort_report.py`) | `git ls-files` | VERIFIED |

### 2.3 Datasets and curation

| Fact | Value | Source | Status |
|---|---|---:|---|
| Raw `data/raw/herg_karim.csv` shape | 13,445 × 3 | `pd.read_csv` | VERIFIED |
| Raw columns | `Drug_ID`, `Drug`, `Y` | same | VERIFIED |
| Raw `Y` distribution | 0: 6,727 / 1: 6,718 | same | VERIFIED |
| Curation log shape | 2,103 × 4 (`row`, `action`, `reason`, `n`) | `data/processed/herg_karim_curation_log.csv` | VERIFIED |
| `drop` / `label_conflict` | 83 groups, `n` sum 202 | same | VERIFIED |
| `merge` / `duplicate_parent` | 2,020 groups, `n` sum 4,439 | same | VERIFIED |
| Rows removed by merging | 4,439 − 2,020 = 2,419 | arithmetic | VERIFIED |
| **Curation arithmetic** | **13,445 − 2,419 − 202 = 10,824** | recomputed | VERIFIED |
| `data/processed/herg_karim.csv` shape | 10,824 × 7 | `pd.read_csv` | VERIFIED |
| Curated columns | `orig_id, smiles, inchikey, parent_key, scaffold, label, acyclic` | same | VERIFIED |
| Curated label distribution | 0: 5,482 / 1: 5,342 | same | VERIFIED |
| Acyclic molecules (all data) | 17 | same | VERIFIED |
| Distinct scaffolds (all data) | 5,784; 17 NaN | same | VERIFIED |
| `data/processed/herg.csv` | 553 × 7; 371 positive / 182 negative | `pd.read_csv` | VERIFIED |
| `data/processed/dili.csv` | 474 × 7; 238 negative / 236 positive | `pd.read_csv` | VERIFIED |
| DILI tracked files in repo | 7, all data / scripts / feature-manifest; **no model results** | `git ls-files \| grep -i dili` | VERIFIED |
| DILI statement in the package | "The secondary DILI dataset. Not used in any result in this package." | `04_DATASET_AND_FEATURE_DICTIONARY.md` line 980 | VERIFIED |
| Label rule documented | `"IC50 < 10 uM = blocker"` | `configs/smiles_bert_hybrid.yaml` | VERIFIED |
| Label rule verifiable from artefacts | `false` | same | VERIFIED |

### 2.4 Scaffold splits

From `results/publication_benchmark_v1/split_audit/SCAFFOLD_SPLIT_AUDIT.csv` (5 × 27) — VERIFIED:

| Split | train | val | test | total | test distinct scaffolds | familiar (half-open) | intermediate | novel | leak_free |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `scaffold_r0` | 7,790 | 869 | 2,165 | 10,824 | 1,186 | 1,408 | 454 | 303 | True |
| `scaffold_r1` | 7,791 | 867 | 2,166 | 10,824 | 1,190 | 1,411 | 457 | 298 | True |
| `scaffold_r2` | 7,792 | 867 | 2,165 | 10,824 | 1,204 | 1,375 | 441 | 349 | True |
| `scaffold_r3` | 7,790 | 869 | 2,165 | 10,824 | 1,150 | 1,407 | 414 | 344 | True |
| `scaffold_r4` | 7,756 | 863 | 2,205 | 10,824 | 1,196 | 1,404 | 448 | 353 | True |
| **Sum of test** | | | **10,866** | | | | | | |

From `split_pairwise_independence.csv` (10 × 7) — VERIFIED:

| Fact | Value |
|---|---|
| Test-set Jaccard range | 0.102316 – 0.124968 |
| Test molecules shared | 402 – 481 |
| Train-set Jaccard range | 0.553329 – 0.571875 |
| Train molecules shared | 5,551 – 5,669 |
| `same_test_partition` | False for all 10 pairs |

**The five partitions are repeated measurements of one benchmark, not independent replicates.**
This is stated in `FROZEN_TEST_PROTOCOL.json` `statistical_plan.partition_stability`. VERIFIED.

Scaffold-group composition recomputed from `data/splits/herg_karim_scaffold.json` +
`data/processed/herg_karim.csv` — VERIFIED:

| Partition | n | acyclic | distinct non-NaN scaffolds | NaN scaffolds | groups (sentinel) | singletons (sentinel) |
|---|---:|---:|---:|---:|---:|---:|
| train | 7,790 | 11 | 4,163 | 11 | 4,164 | 3,077 |
| val | 869 | 1 | 440 | 1 | 441 | 317 |
| test | 2,165 | 5 | 1,181 | 5 | 1,182 | 856 |

Test-partition group conventions — VERIFIED by recomputation:

| Convention | groups | singletons | one-class multi-member | qualifying (≥2 members, both classes) |
|---|---:|---:|---:|---:|
| `own_group_per_acyclic_molecule` | 1,186 | 861 | 227 | **98** |
| `__acyclic__` sentinel | 1,182 | 856 | 228 | **98** |

All 5 acyclic test molecules have label 0 (VERIFIED: `acyclic labels [0, 0, 0, 0, 0]`), which is
why the qualifying sets are identical under both conventions.

### 2.5 Features and encoder

| Fact | Value | Source | Status |
|---|---|---|---|
| Fingerprint | ECFP4/Morgan radius 2, 2,048 bits, `use_chirality: true`, dtype uint8, shape [10824, 2048] | `results/paper_replication/classical/features/herg_karim/rdkit_2026091_33d946db18/feature_manifest.json` | VERIFIED |
| Selected encoder | `DeepChem/ChemBERTa-100M-MLM` | `SMILES_BERT_MODEL_SELECTION.json` | VERIFIED |
| Revision | `f5c45f44d3061f0346888f5c09db17ec1146d29d` | same | VERIFIED |
| Pooling | `cls` | same | VERIFIED |
| Hidden size | 768 | same | VERIFIED |
| `max_length` | 510 | same | VERIFIED |
| `tokenizer_class` | `RobertaTokenizerFast` | same | VERIFIED |
| License | MIT, `license_verified: true` | same | VERIFIED |
| Selection metric | "mean scaffold-grouped CV AUROC on training rows" | same | VERIFIED |
| `selection_used_validation` / `selection_used_test` | False / False | same | VERIFIED |
| Generated | 2026-12-16T13:23:50.241323+00:00 | same | VERIFIED |
| Candidate scores | chemberta_100m cls **0.6571846067845962** (sd 0.04506554472478622); chemberta_100m mean 0.5659018582614171 (sd 0.0670821902768457); chemberta_77m cls 0.6079527569907422 (sd 0.03249182677847551); chemberta_77m mean 0.6691180627240021 (sd 0.029956331219763734) | same | VERIFIED |
| chemberta_77m license | "undeclared", `license_verified: false` | same | VERIFIED |
| Full-cohort pooling re-check | cls **0.7207590268853102** (sd 0.005727688170804187, `selected: true`); mean **0.7437290448083659** (sd 0.01553535362620437, `selected: false`) | `SMILES_BERT_FEATURE_ANALYSIS_full.json` | VERIFIED |
| Pooling re-check protocol | "3-fold scaffold-grouped CV inside the training cohort; no validation molecule and no test label participates" | same | VERIFIED |
| Feature-analysis generated | 2026-12-16T16:36:08.195775+00:00 | same | VERIFIED |
| t-SNE parameters | perplexity 30.0, `random_state` 20261216, `n_iter` 1000, `n_rows` 7790, `fitted_on` "training rows only", `has_transform` false | same | VERIFIED |
| t-SNE 2-D separability | `cv_auroc_of_2d_projection` 0.6404217213524639, sd 0.012797789003699243, 5 folds | same | VERIFIED |
| t-SNE caveat | "…it must never be used to choose a model." | same | VERIFIED |
| UMAP parameters | `n_neighbors` 15, `min_dist` 0.1, `random_state` 20261216, `has_transform` true | same | VERIFIED |
| Projections fitted on | 7,790 `scaffold_r0` training rows, `training_fold_tag: full_train` | `FROZEN_TEST_PROTOCOL.json` `representations` | VERIFIED |
| Projection policy on test | applied **by load, never by refit** | same | VERIFIED |
| `angle_scale` | 1.5707963267948966 | `TEST_MANIFEST.json` `representations` | VERIFIED |
| `angle_factor` (ANOVA) | 0.3730011374115541 | same | VERIFIED |
| `angle_factor` (PCA) | 0.061639145860486126 | same | VERIFIED |
| `anova_4d` selected indices | `[117, 194, 394, 723]` | same | VERIFIED |
| `anova_8d` selected indices | `[117, 132, 194, 216, 330, 392, 394, 723]` | same | VERIFIED |
| `loaded_not_refitted` (all 5 representations) | True | same | VERIFIED |
| Train / validation reproduction deviation | 0.0 for all 5 | same | VERIFIED |
| `pca_16d` note | "has no angle matrix and is a classical comparison point only; it is never fed to a circuit" | `FROZEN_TEST_PROTOCOL.json` | VERIFIED |

### 2.6 Classical arm **[VAL]** — the old report's §10 table

Source: `results/smiles_bert_hybrid/SMILES_BERT_CLASSICAL_RESULTS_full.csv` (24 × 38) — VERIFIED.
All rows: `n_validation` 869, `seed` 20261216, `threshold_policy` `fixed_0.50`, `threshold` 0.5.

| Representation | logistic_regression | random_forest | lightgbm | mlp |
|---|---:|---:|---:|---:|
| `smiles_bert_cls_768d` | 0.760479 | 0.788912 | **0.801271** | 0.788271 |
| `smiles_bert_pca_16d` | 0.736973 | 0.765830 | 0.766063 | 0.769188 |
| `smiles_bert_pca_8d` | 0.724857 | 0.737487 | 0.730277 | 0.741714 |
| `smiles_bert_anova_8d` | 0.702050 | 0.722436 | 0.718987 | **0.724841** |
| `smiles_bert_anova_4d` | 0.703300 | 0.693298 | 0.699412 | 0.710622 |
| `smiles_bert_pca_4d` | 0.703226 | 0.698379 | 0.714934 | 0.720010 |

**Best classical [VAL]:** `smiles_bert_cls_768d` / `lightgbm` — AUROC **0.8012714558169104**,
positive F1 **0.7291666666666666**, MCC **0.4619277339876571**. VERIFIED.

**Best classical on any reduced matrix [VAL]:** `smiles_bert_pca_16d` / `mlp` — 0.769188.
**Best classical on the matched ANOVA matrices [VAL]:** `smiles_bert_anova_8d` / `mlp` — 0.724841. VERIFIED.

`SMILES_BERT_CLASSICAL_MANIFEST_full.json` — VERIFIED: generated
2026-12-16T16:56:04.985490+00:00; `n_train` 7790, `n_validation` 869, `oof_folds` 3,
`oof_split` "scaffold-grouped StratifiedGroupKFold", `seed` 20261216, `fixed_threshold` 0.5,
`oof_threshold_metric` `positive_f1`, `test_partition_loaded` False, `test_labels_loaded` False,
`validation_used_for_fitting` False, `validation_used_for_threshold` False, `n_metric_rows` 24.

**Classical hyperparameters — a material finding.** `src/qktox/smiles_bert/classical.py::make_estimator`
uses **fixed, recorded hyperparameters with no grid search at all**. VERIFIED by reading the file:

| Model | Fixed configuration |
|---|---|
| `logistic_regression` | `Pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=2000))` |
| `random_forest` | `n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample", random_state=seed` |
| `lightgbm` | `LGBMClassifier(n_estimators=300, learning_rate=0.03, class_weight="balanced", objective="binary", …)` |
| `mlp` | `Pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128,), activation="relu", alpha=1e-3, learning_rate_init=1e-3, max_iter=400, early_stopping=True, n_iter_no_change=20))` |

The module docstring states the intent explicitly: the classical side is a *matched comparison
against a four-qubit circuit*, "not a classical hyperparameter search". This directly contradicts
the old report's blanket §8 statement — see §4, item 7.

### 2.7 Quantum arm **[VAL]**

Source: `SMILES_BERT_QUANTUM_RESULTS_full.csv` (overlap, 6 × 57) and
`SMILES_BERT_QUANTUM_RESULTS_full_sigmoid.csv` (sigmoid, 6 × 57) — VERIFIED.

| Readout | Representation | Seed 20261201 | Seed 20261202 | Seed 20261203 | Mean | Raw sd (ddof=1) | trainable params |
|---|---|---:|---:|---:|---:|---:|---:|
| overlap | `anova_4d` | 0.651139 | **0.689256** | 0.674777 | 0.671724 | 0.019241 | 25 |
| overlap | `anova_8d` | 0.579911 | 0.600932 | 0.600895 | 0.593913 | 0.012126 | 25 |
| sigmoid | `anova_4d` | 0.694872 | 0.702686 | **0.705224** | 0.700927 | 0.005395 | 16 |
| sigmoid | `anova_8d` | 0.684965 | 0.671217 | 0.676134 | 0.677439 | 0.006966 | 16 |

Epochs completed / best epoch — VERIFIED:

| Readout | Representation | Seed | epochs_completed | best_epoch |
|---|---|---:|---:|---:|
| overlap | `anova_4d` | 20261201 | 19 | 7 |
| overlap | `anova_4d` | 20261202 | 40 | 39 |
| overlap | `anova_4d` | 20261203 | 20 | 8 |
| overlap | `anova_8d` | 20261201 | 19 | 7 |
| overlap | `anova_8d` | 20261202 | 19 | 7 |
| overlap | `anova_8d` | 20261203 | 19 | 7 |
| sigmoid | `anova_4d` | 20261201 | 40 | 36 |
| sigmoid | `anova_4d` | 20261202 | 40 | 40 |
| sigmoid | `anova_4d` | 20261203 | 40 | 38 |
| sigmoid | `anova_8d` | 20261201 | 40 | 39 |
| sigmoid | `anova_8d` | 20261202 | 40 | 40 |
| sigmoid | `anova_8d` | 20261203 | 29 | 17 |

**Best quantum [VAL]:** sigmoid readout, `anova_4d`, seed 20261203 — AUROC **0.705224**. VERIFIED.
**Budget-limited runs (best epoch == last epoch):** overlap 0 of 6; sigmoid 2 of 6. VERIFIED.

Circuit configuration — VERIFIED from `SMILES_BERT_QUANTUM_MANIFEST_full.json` /
`..._full_sigmoid.json` and `configs/smiles_bert_hybrid.yaml`: 4 qubits, 2 layers,
`multi_projected` encoding, 4 projections per qubit, Adam lr 0.1, 40 epochs, patience 12,
seeds 20261201/20261202/20261203, device `default.qubit`, `failures: []`, `n_metric_rows: 6`.

Gradient / sensitivity verification — VERIFIED:

| Manifest | Representation | `theta_gradient_nonzero` / `theta_parameter_count` | `all_parameters_receive_gradient` | `head_gradient_nonzero` | `all_dimensions_influence_circuit` |
|---|---|---|---|---|---|
| overlap | `anova_4d` | 8 / 8 | True | 8 | True |
| overlap | `anova_8d` | 8 / 8 | True | 8 | True |
| sigmoid | `anova_4d` | 8 / 8 | True | **7** | True |
| sigmoid | `anova_8d` | 8 / 8 | True | **7** | True |

### 2.8 Quantum budget review

`SMILES_BERT_QUANTUM_BUDGET_REVIEW_full.json` — VERIFIED:

| Fact | Value |
|---|---|
| Pilot grid | 4 representations × 3 seeds × 2 readouts = **24 runs**; `epoch_budget` 40; `patience` 12 |
| `test_partition_loaded` | False |
| `validation_used_for_selection` | False |
| Budget-limited pilot runs | overlap `anova_4d` 0, `anova_8d` 2, `pca_4d` 2, `pca_8d` 0; sigmoid `anova_4d` 2, `anova_8d` 3, `pca_4d` 1, `pca_8d` 2 → **12 of 24** |
| Degenerate pilot runs | 3, all on overlap / `anova_4d` |
| Ranking metric | "pooled scaffold-grouped out-of-fold AUROC on training rows" |
| Ranking (training-side OOF AUROC) | overlap `anova_8d` 0.6085453110279327 > overlap `pca_4d` 0.5711812186489446 > overlap `anova_4d` 0.5606854582028366 > overlap `pca_8d` 0.5397550479973519; sigmoid `anova_4d` 0.6398085198482418 > sigmoid `anova_8d` 0.6393807450411223 > sigmoid `pca_4d` 0.5910829322944516 > sigmoid `pca_8d` 0.5832607643928399 |
| `selected_plan` | qubits 4, layers 2, `multi_projected`, 4 projections/qubit, lr 0.1, epochs 40, patience 12, `epochs_changed_from_pilot: false` |
| Reason PCA was not run at full scale | "They rank below both ANOVA representations on training-side evidence for both readouts…" |

Measured per-epoch cost — VERIFIED: overlap `anova_4d` 0.5732352333337379 s,
overlap `anova_8d` 0.5851018333341926 s, sigmoid `anova_4d` 0.5916817333345534 s,
sigmoid `anova_8d` 0.632819999998901 s; method "one warm-up epoch discarded, then 3 epochs timed".

### 2.9 **[VAL]** statistical comparison (the old report's §12)

`SMILES_BERT_STATISTICAL_COMPARISON_full.csv` (48 × 41) — all counts recomputed. VERIFIED:

| Fact | Value |
|---|---|
| `n_train` / `n_validation` | 7,790 / 869 |
| `bootstrap_replicates` | 2,000 |
| `bootstrap_units` | "scaffold groups" |
| `bootstrap_group_count` | **441** |
| `same_molecules` / `same_training_rows` / `same_threshold_policy` | True / True / True |
| `validation_used_for_fitting` | False |
| `test_partition_loaded` | False |
| Rows by readout | overlap 24, sigmoid 24 |
| DeLong p < 0.05 | **34** — all 34 favour classical, **0** favour quantum |
| DeLong inconclusive | **14** |
| `group_aware_p_value` < 0.05 | 20 — all favour classical |
| `bootstrap_f1_p_value` < 0.05 | **11** — all favour classical |

By readout — VERIFIED (recomputed, matches `SMILES_BERT_RUN_MANIFEST_full.json` `statistical_summary`):

| Readout | comparisons | classical-favouring | quantum-favouring | inconclusive | F1-bootstrap significant | best classical | best quantum | mean difference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overlap | 24 | 20 | 0 | 4 | 8 | 0.7248410680228862 | 0.6892561983471075 | 0.07654980751571654 |
| sigmoid | 24 | 14 | 0 | 10 | 3 | 0.7248410680228862 | 0.7052235643144735 | 0.020185464787737414 |

`statistical_power` — VERIFIED: `n_validation_molecules` 869, `n_validation_scaffold_groups` 441.
Limitation text: "Three quantum seeds per representation quantify the circuit's own run-to-run
spread. They are not independent replicates of the experiment…"

Encoder checksums — VERIFIED from `SMILES_BERT_RUN_MANIFEST_full.json`:
`train_embedding_checksum` = `b905b039aa093176ed7335f3b3e61fe6d86ceda8247ff6f339a7f786333b8308`;
`validation_embedding_checksum` = `3489fcce8b3e2c2488f247cbfad69442c304bb8ceb9ca1f099fc895bd35556d5`.
`validation_used_for_selection` = False.

### 2.10 **[TEST]** frozen protocol

| Fact | Value | Source | Status |
|---|---|---|---|
| `frozen_at_utc` | 2026-12-16T21:38:05.885459+00:00 | `FROZEN_TEST_PROTOCOL.json` | VERIFIED |
| Written by | `scripts/smiles_bert/13_freeze_test_protocol.py` | same | VERIFIED |
| Input checksums | **18** | same | VERIFIED |
| `missing_inputs` | `[]` | same | VERIFIED |
| `test_partition_loaded` / `test_labels_loaded` / `test_features_loaded` / `test_novelty_loaded` at freeze time | False / False / False / False | same | VERIFIED |
| `validation_used_for_any_decision_here` | False | same | VERIFIED |
| Pre-registered classical primary row | `classical\|smiles_bert_cls_768d\|lightgbm`, pooled OOF AUROC **0.7433045071120916**, n = 7,790 | same | VERIFIED |
| Pre-registered quantum primary row | `quantum\|sigmoid\|smiles_bert_anova_4d\|20261203`, pooled OOF AUROC **0.6626984056355397**, n = 7,790 | same | VERIFIED |
| Pre-registration basis | "Pooled training-side scaffold-grouped out-of-fold AUROC… No validation label and no test label participates." | same | VERIFIED |
| Quantum OOF by representation | overlap `anova_4d` mean 0.6091019419262399 sd 0.02931600246706539; overlap `anova_8d` 0.6050943265671355 sd 0.014166208945816109; sigmoid `anova_4d` 0.6535707065103858 sd 0.009394312761693521 | same | VERIFIED |
| `equivalence_bound` | **0.01** | same / `TEST_PAIRED_STATISTICS_MANIFEST.json` | VERIFIED |
| Statistical plan | DeLong on placement values; bootstrap units "scaffold groups", 2,000 replicates, seed 0; group-aware Wilcoxon "reported only when at least five groups qualify" | same | VERIFIED |
| Stale artefact not reused | `results/publication_benchmark_v1/statistics/PAIRED_COMPARISONS.csv` — "All 15 rows record group_count == n_pairs and a null group_aware_p_value, so its bootstrap resampled molecules rather than scaffold groups" | same | VERIFIED |

The 18 frozen input checksums — VERIFIED:

| Path | SHA-256 |
|---|---|
| `data/processed/herg_karim.csv` | `33d946db181de43fb37cb0c6f64864684587c035b68ef32338e6ce3d5fc1f32c` |
| `data/splits/herg_karim_scaffold.json` | `9445819e21204de914fad5252a6a5db8c6c0d83c17e29c455cbed6ce85335ba3` |
| `results/smiles_bert_hybrid/SMILES_BERT_MODEL_SELECTION.json` | `9acdae7dc948d092203b35c192aa33c23ed675b67c0352546ad426e639c63160` |
| `results/smiles_bert_hybrid/SMILES_BERT_FEATURE_ANALYSIS_full.json` | `514d44c2f25fb65afd639bf48c5cf0d6e7a803dc51f3342a43cef7e85122a1f4` |
| `features/full_anova_4d_projection.json` | `b9db7828801be6f6a663afed9a9d848d33ad80386f3d1044a996977ef9804753` |
| `features/full_anova_8d_projection.json` | `b0213efe8fbbfb360bb9b45145c496b749428f4f1c71ef76d8cd89c57ba76158` |
| `features/full_pca_4d_projection.json` | `f1a5d3bf3ab2fd5b8b2439ef200a181f51def43878c0c92271a60ede6235d00f` |
| `features/full_pca_8d_projection.json` | `68249e802ca8ce4777773342183ae3cb8fcdf79ac5f19c8bab721362ec36dc16` |
| `features/full_pca_16d_projection.json` | `7ac7a934cf69798e287248b8411872b7bacb3b4d0218c0e0cc198e5478da868a` |
| `features/full_anova_4d.npz` | `6a9e5f5d4fc619787fcd69e5e69c257e02347468043c17f162ddc95e5334346d` |
| `features/full_anova_8d.npz` | `ef67502195d26ac48465e9b835a0eaa90638b367c64bfa2ea151918a53230197` |
| `features/full_pca_4d.npz` | `7a628b3ccc69de98ace8b127ac6da9d073f7675d4dd87bb8462ea7d4125dc67c` |
| `features/full_pca_8d.npz` | `937a658dcb8480397e9d8d33127cfbf844dd6a8cf07b944d1034640b55e252f3` |
| `features/full_pca_16d.npz` | `9fc5d7e0f007ab725614d618daa90675bbf65d10f50e3d5dadcd3ec2548d3439` |
| `SMILES_BERT_CLASSICAL_RESULTS_full.csv` | `e2c0b852d130723ec094ef3e03d3a0428d01e7fa4fd6309b655d485d7aa65473` |
| `SMILES_BERT_QUANTUM_RESULTS_full.csv` | `5a8419db221015bc120e873362e2d9ffa3c4d067de3c82a8cffba49e8f4bc301` |
| `SMILES_BERT_QUANTUM_RESULTS_full_sigmoid.csv` | `0ab10d93117bdc606e8402d3393cbc2581376c8288d6564fdc86811a26d1130a` |
| `methodology_audit/REDUCTION_CV_LEAKAGE_AUDIT_full.json` | `6a8f2e2a0c1a7650aaa41c7fe2ac70851b942711d759dce8b1e517faa11c3673` |

Four inherited defects recorded at freeze — VERIFIED:

1. `reduction_fitted_outside_folds` — affects training-side CV AUROC of every reduced
   representation and the quantum ranking made on those numbers; "optimistic by up to 0.0078
   mean-fold AUROC"; **not** the validation or test results.
2. `projection_seed_not_wired_to_run_seed` — projections default to seed 20260913 and are never
   wired to `spec.seed`, so every run seed and both readouts share one projection. The seed
   spread measures theta and head initialisation only.
3. `reference_states_prepared_with_untrained_theta` — the overlap readout's 16 features are
   similarities against an untrained circuit.
4. `pooling_not_reselected_at_full_scale` — full-cohort re-check measured mean 0.7437 ± 0.0155
   against cls 0.7208 ± 0.0057, and cls is still marked selected.

### 2.11 **[TEST]** embedding

`TEST_EMBEDDING_MANIFEST.json` — VERIFIED:

| Fact | Value |
|---|---|
| Generated | 2026-12-16T21:45:24.575336+00:00 by `scripts/smiles_bert/14_embed_test_partition.py` |
| `n_molecules` | 2,165 |
| `model_revision` / `tokenizer_revision` | `f5c45f44d3061f0346888f5c09db17ec1146d29d` |
| `pooling` / `hidden_size` / `max_length` | `cls` / 768 / 510 |
| `device` | `cpu` |
| `frozen_encoder` / `gradient_enabled` | True / False |
| `embedding_checksum` | `5cf75a210f21e938e7fe7d620486353b489c4f67ab90eef50040e2a50486d4ca` |
| `cache_digest` | `9735ebc575427c88` |
| `n_batches` / `batch_size` | 68 / 32 |
| `elapsed_seconds` | 110.5743300000031 |
| `alignment` | 2,165 checked, 0 problems, `aligned: true` |
| `train_id_overlap` / `validation_id_overlap` | 0 / 0 |
| `test_labels_loaded` / `test_novelty_loaded` / `test_fingerprints_loaded` / `test_descriptors_loaded` | False / False / False / False |
| Labels note | "This script reads the test SMILES only… Labels are opened by the evaluation script and only to score predictions that are already fixed." |

### 2.12 **[TEST]** metrics

`results/smiles_bert_hybrid/final_test/TEST_METRICS.csv` — 36 × 49. VERIFIED.
Invariants: every row `train_molecule_count` 7,790; `threshold_policy` `fixed_0.50`;
`test_threshold` 0.5; `test_n` 2,165; `refit_reproduces_recorded_validation` True.
Arms: classical 24 rows, quantum 12 rows. Seeds: 20261216 (classical), 20261201/2/3 (quantum).

**Top 6 by test AUROC — VERIFIED:**

| Arm | Representation | Model | test AUROC | AUPRC | pos F1 | macro F1 | MCC | bal. acc | accuracy | Brier | log loss | [VAL] AUROC |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| classical | `cls_768d` | mlp | **0.786378** | 0.766647 | 0.696694 | 0.707241 | 0.414490 | 0.707280 | 0.707621 | 0.209056 | 0.687476 | 0.788271 |
| classical | `cls_768d` | lightgbm | 0.778441 | 0.760126 | 0.683309 | 0.700203 | 0.400862 | 0.700023 | 0.701155 | — | 0.563800 | 0.801271 |
| classical | `cls_768d` | random_forest | 0.776709 | 0.756326 | 0.668660 | 0.691196 | 0.384067 | 0.691059 | 0.692841 | — | 0.577465 | 0.788912 |
| classical | `cls_768d` | logistic_regression | 0.749180 | 0.724201 | 0.670520 | 0.683530 | 0.367070 | 0.683493 | 0.684065 | — | 0.626847 | 0.760479 |
| classical | `pca_16d` | random_forest | 0.736048 | 0.717543 | 0.643781 | 0.667580 | 0.336650 | 0.667520 | 0.669284 | — | 0.601844 | 0.765830 |
| classical | `pca_16d` | lightgbm | 0.724701 | 0.716680 | 0.632512 | 0.654082 | 0.308924 | 0.653998 | 0.655427 | — | 0.607178 | 0.766063 |

**Best classical [TEST] confusion matrix** (`cls_768d` / mlp, threshold 0.50) — VERIFIED:
TP 727, TN 805, FP 319, FN 314.

**Best quantum [TEST] — VERIFIED:** `smiles_bert_anova_4d`,
`vqc_q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261203` — AUROC **0.688789**, AUPRC 0.650085,
positive F1 0.602173, macro F1 0.640678, MCC 0.287557, balanced accuracy 0.641639,
accuracy 0.644804, Brier 0.223881, log loss 0.639218, [VAL] AUROC 0.705224.
Confusion matrix: TP 582, TN 814, FP 310, FN 459.

**Worst model [TEST] — VERIFIED:** `smiles_bert_anova_8d`,
`vqc_q4_l2_multi_projected_p4_overlap_lr0.1_s20261202` — AUROC 0.587463, positive F1 0.084433,
MCC 0.008264, balanced accuracy 0.501702. Confusion matrix: TP 48, TN 1076, FP 48, FN 993.

**Arm aggregates [TEST] — VERIFIED (recomputed):**

| Group | n rows | mean test AUROC | min | max |
|---|---:|---:|---:|---:|
| classical (all) | 24 | 0.700990 | 0.649050 | 0.786378 |
| quantum (all) | 12 | 0.656615 | 0.587463 | 0.688789 |
| classical, reduced only | 20 | 0.6866522617179622 | — | — |
| classical, `cls_768d` only | 4 | 0.7726767907261358 | — | — |

**Quantum by representation × readout [TEST] — VERIFIED (recomputed):**

| Representation | Readout | n | mean | sd |
|---|---|---:|---:|---:|
| `anova_4d` | overlap | 3 | 0.665919 | 0.007348 |
| `anova_4d` | sigmoid | 3 | 0.682739 | 0.005924 |
| `anova_8d` | overlap | 3 | 0.607390 | 0.019574 |
| `anova_8d` | sigmoid | 3 | 0.670413 | 0.004447 |

**Matched comparisons [TEST] — VERIFIED (recomputed):**

| Representation | Best classical | Best quantum | Best classical − best quantum |
|---|---:|---:|---:|
| `anova_4d` | mlp 0.686826 | sigmoid s20261203 0.688789 | **−0.001963** |
| `anova_8d` | random_forest 0.695800 | sigmoid s20261203 0.673913 | **+0.021887** |

`TEST_MANIFEST.json` — VERIFIED:

| Fact | Value |
|---|---|
| Generated | 2026-12-16T21:52:09.207611+00:00 by `scripts/smiles_bert/15_evaluate_frozen_test.py` |
| `protocol_frozen_at_utc` | 2026-12-16T21:38:05.885459+00:00 |
| `n_test` / positive / negative | 2,165 / 1,041 / 1,124 |
| `n_test_scaffold_groups` | **1,186** |
| `test_embedding_checksum` | `5cf75a210f21e938e7fe7d620486353b489c4f67ab90eef50040e2a50486d4ca` |
| `test_embedding_cache_digest` | `9735ebc575427c88` |
| `classical_runs` / `quantum_runs` | 24 / 12 |
| Reproduction gate | tolerance 1e-09; 36 checked; **36 reproduced**; `max_abs_deviation` 1.1102230246251565e-16 |
| Threshold policy (primary) | `fixed_0.50`, threshold 0.5, "applies to every model in every arm" |
| Threshold policy (secondary) | `training_side_oof_selected` on `positive_f1`; "It never replaces the primary." |
| `validation_selected_threshold_used` | **False** |
| `test_labels_used_for` | "scoring only" |
| `test_used_for_selection` / `_tuning` / `_threshold` | False / False / False |
| `preprocessing_refitted_on_test` | False |
| `validation_used_for_fitting` / `_early_stopping` / `_threshold` | False / False / False |
| `committed_artefacts_modified` | False |
| Caveat | "These are test-partition numbers for the frozen configurations… Neither is a claim of quantum advantage." |

`TEST_CONFUSION_MATRICES.csv` — 36 × 16, VERIFIED. Carries both `test_fixed050_*` and
`test_oof_threshold_*` TP/TN/FP/FN per model.

### 2.13 **[TEST]** fingerprint arm at fixed 0.50

`TEST_METRICS_fingerprint_arm_fixed050.csv` — 7 × 37. VERIFIED. All rows: `n_test` 2,165,
`n_positive` 1,041, `n_negative` 1,124, `threshold_policy` `fixed_0.50`, `threshold` 0.5,
`reproduces_committed_table` True, `auroc_recomputed_deviation` 0.0, `auprc_recomputed_deviation` 0.0,
`f1_at_stored_threshold_deviation` 0.0, `trained_here` False.

| Model | test AUROC | AUPRC | accuracy | precision | recall | pos F1 | macro F1 | bal. acc | MCC | log loss | committed validation threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_forest_combined` | **0.866160** | 0.859850 | 0.785219 | 0.814410 | 0.716619 | 0.762391 | 0.783218 | 0.782687 | 0.571761 | 0.475116 | 0.453333 |
| `lightgbm_combined` | 0.853384 | 0.846837 | 0.777367 | 0.794521 | 0.724304 | 0.757789 | 0.775903 | 0.775408 | 0.554645 | 0.475553 | 0.546318 |
| `random_forest_fingerprints` | 0.843264 | 0.841400 | 0.760739 | 0.782703 | 0.695485 | 0.736521 | 0.758700 | 0.758330 | 0.521833 | 0.498223 | 0.456667 |
| `tanimoto_svm_fingerprints` | 0.842158 | 0.836277 | 0.769515 | 0.775407 | 0.732949 | 0.753580 | 0.768547 | 0.768165 | 0.538168 | 0.495514 | 0.575182 |
| `lightgbm_fingerprints` | 0.830324 | 0.829663 | 0.758430 | 0.775532 | 0.700288 | 0.735992 | 0.756672 | 0.756283 | 0.516685 | 0.504897 | 0.508182 |
| `random_forest_descriptors` | 0.799723 | 0.789181 | 0.724711 | 0.740541 | 0.658021 | 0.696846 | 0.722366 | 0.722249 | 0.448949 | 0.542393 | 0.390183 |
| `lightgbm_descriptors` | 0.769295 | 0.755730 | 0.696998 | 0.703704 | 0.638809 | 0.669688 | 0.694912 | 0.694849 | 0.392592 | 0.575188 | 0.494068 |

`random_forest_combined` extras — VERIFIED: Brier 0.154658; TP 746, TN 954, FP 170, FN 295;
at its committed validation threshold 0.453333 the committed positive F1 is 0.777132 and
committed MCC 0.574240. Row note: "Threshold-free metrics are identical to the committed table;
only the threshold-dependent metrics move, because the committed table used a validation-selected
threshold."

Cross-check — VERIFIED: `results/reports/herg_karim/per_split_metrics.csv` (42 × 21) `full` /
`scaffold_r0` rows reproduce this table's `test_auroc` and `committed_validation_threshold`
exactly (AUROC is threshold-free). E.g. `random_forest_combined` `auroc` 0.866160,
`validation_threshold` 0.453333, `f1_positive` 0.777132, `mcc` 0.574240.

Five-partition fingerprint summary — `results/reports/herg_karim/complete_metric_comparison.csv`
(14 × 50), 7 `full` rows with `n_splits` 5 and `n_eval_total` 10,866 — VERIFIED:

| Model | f1_positive_mean | f1_macro_mean | auroc_mean | auprc_mean | mcc_mean | balanced_accuracy_mean | log_loss_mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| `random_forest_combined` | 0.783268 | 0.793815 | **0.875850** | 0.876590 | 0.591749 | 0.794219 | 0.462348 |
| `lightgbm_combined` | 0.766632 | 0.777187 | 0.861560 | 0.863175 | 0.558486 | 0.777081 | 0.462301 |
| `tanimoto_svm_fingerprints` | 0.763092 | 0.776847 | 0.860494 | 0.863706 | 0.557501 | 0.777156 | 0.466438 |
| `random_forest_fingerprints` | 0.773615 | 0.775650 | 0.856250 | 0.857429 | 0.553082 | 0.775961 | 0.487598 |
| `lightgbm_fingerprints` | 0.733080 | 0.749830 | 0.845455 | 0.849082 | 0.515804 | 0.752432 | 0.484747 |
| `random_forest_descriptors` | 0.731073 | 0.720511 | 0.808953 | 0.808303 | 0.453829 | 0.722170 | 0.535180 |
| `lightgbm_descriptors` | 0.702236 | 0.699585 | 0.787297 | 0.789180 | 0.412046 | 0.700781 | 0.557584 |

### 2.14 **[TEST]** paired statistics

`statistics_corrected_v2/TEST_PAIRED_COMPARISONS_corrected.csv` — 31 × 67. All counts recomputed. VERIFIED:

| Fact | Value |
|---|---|
| Classifications | significant **18**, inconclusive **8**, practically_equivalent **5** |
| Families | secondary_matched 12, all_classical_baselines 8, fingerprint_vs_smiles_bert 7, primary_matched 2, unmatched_reference 2 |
| DeLong significant after Holm | **16** |
| Group-aware p < 0.05 | **5** |
| Both tests significant | **5** |
| Tests disagree | **11** |
| Tests agree | **20** |
| `n_scaffold_groups` | 1,186 |
| `group_aware_qualifying_groups` (corrected) | **98** |
| `group_aware_qualifying_groups_stored` | 1,182 |
| `n_bootstrap_groups` | 1,182 |
| `n_singleton_groups` | 861 |
| `n_pairs` | 2,165 |
| `equivalence_bound` | 0.01 |

Primary pre-registered rows — VERIFIED:

| Row | A | B | AUROC A | AUROC B | A − B | DeLong p | Holm | group-aware p | 95% CI | Classification |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `classical\|smiles_bert_anova_4d\|logistic_regression` | `quantum\|smiles_bert_anova_4d\|sigmoid\|20261203` | 0.685541 | 0.688789 | **−0.003248** | 0.057528 | 0.057838 | 0.922906 | [−0.007596, +0.000911] | `practically_equivalent` |
| 2 | `classical\|smiles_bert_anova_8d\|mlp` | `quantum\|smiles_bert_anova_8d\|sigmoid\|20261203` | 0.689045 | 0.673913 | **+0.015132** | 0.028919 | 0.057838 | 0.192522 | [−0.002801, +0.033761] | `inconclusive` |

The five rows surviving both tests — VERIFIED:

| Family | A | B | A − B | DeLong Holm | group-aware p |
|---|---|---|---:|---:|---:|
| unmatched_reference | `classical\|cls_768d\|lightgbm` | `quantum\|anova_8d\|sigmoid\|20261203` | **+0.104528** | 3.169608e-24 | 0.048306 |
| fingerprint_vs_smiles_bert | `classical\|cls_768d\|lightgbm` | `fingerprint\|lightgbm_combined` | −0.074943 | 6.440100e-17 | 0.002390 |
| fingerprint_vs_smiles_bert | `classical\|cls_768d\|lightgbm` | `fingerprint\|random_forest_combined` | −0.087719 | 1.308738e-22 | 0.000234 |
| fingerprint_vs_smiles_bert | `classical\|cls_768d\|lightgbm` | `fingerprint\|random_forest_fingerprints` | −0.064823 | 6.868884e-10 | 0.019570 |
| fingerprint_vs_smiles_bert | `classical\|cls_768d\|lightgbm` | `fingerprint\|tanimoto_svm_fingerprints` | −0.063718 | 1.792052e-09 | 0.003011 |

Fingerprint-vs-SMILES-BERT family — VERIFIED: **6 of 7** significant after Holm; **4 of 7**
significant group-aware. The two exceptions:

| Comparison | A − B | DeLong p | Holm | group-aware p | Classification |
|---|---:|---:|---:|---:|---|
| vs `lightgbm_descriptors` | +0.009145 | 0.3348634 | 0.3348634 | 0.882190 | `inconclusive` |
| vs `lightgbm_fingerprints` | −0.051883 | 2.075383e-07 | 6.226148e-07 | 0.176224 | `significant` |

`TEST_PAIRED_STATISTICS_MANIFEST_corrected.json` — generated 2026-12-17T05:45:04.244733+00:00
by `scripts/smiles_bert/21_corrected_paired_statistics.py`. VERIFIED:

- Defect corrected: `group_aware_qualifying_groups` stored value `[1182]` → corrected `98`.
  Cause: "The column was filled from `PairedComparison.group_count`, which `paired_bootstrap`
  sets to `len(group_list)`… rather than the number of groups passing the 'two members and both
  classes' filter." Consequence: "the '5 qualifying groups' rule was never actually tested."
- `group_composition` records both conventions and `qualifying_group_sets_identical: true`,
  `qualifying_group_order_identical: true`.
- `independent_verification`: max abs AUROC delta 2.220446049250313e-16, DeLong p delta
  9.90960785651751e-17, group-aware p delta 1.1102230246251565e-16, max p delta between
  conventions 0.0, `classifications_unchanged: true`.
- Safety: source table, source manifest, test predictions, test labels all unmodified;
  `models_retrained: false`; `test_used_for_selection: false`; `test_used_for_threshold: false`;
  `quantum_advantage_claimed: false`.

**The original, preserved table.** `statistics/TEST_PAIRED_COMPARISONS.csv` — 31 × 46. VERIFIED:
`group_aware_qualifying_groups` unique `[1182]`, `n_scaffold_groups` unique `[1182]`,
`group_aware_reported` `[True]`. Comparing the 46 common columns against the corrected table
gives differences in exactly four columns: `n_scaffold_groups` (max diff 4),
`group_aware_qualifying_groups` (max diff 1084), `delong_p_value` (2.07e-25) and
`delong_p_holm` (7.00e-16). **All 31 `classification` values are identical.** The two family
summary files (11 × 7 each) are numerically identical apart from a 9.71e-17 float difference in
`mean_abs_difference`. VERIFIED.

### 2.15 **[TEST]** novelty-stratified analysis

`TEST_NOVELTY_STRATIFIED.csv` — 172 × 27 = **43 unique configurations × 4 bands**. VERIFIED
(recomputed). Configurations by arm: fingerprint 7, `smiles_bert_classical` 24,
`smiles_bert_quantum` 12. Every row `bootstrap_replicates` 2,000, `bootstrap_seed` 0,
`bootstrap_units` "scaffold groups".

Band sizes and class balance for `scaffold_r0` **[TEST]** — VERIFIED:

| Band | n | scaffold groups | positive | negative | positive rate |
|---|---:|---:|---:|---:|---:|
| familiar | 1,416 | 771 | 710 | 706 | 0.501412 |
| intermediate | 458 | 286 | 236 | 222 | 0.515284 |
| novel | 291 | 218 | 95 | 196 | 0.326460 |
| all | 2,165 | 1,182 | 1,041 | 1,124 | 0.480831 |

Mean test AUROC by arm × band — VERIFIED (recomputed):

| Arm | all | familiar | intermediate | novel |
|---|---:|---:|---:|---:|
| fingerprint | 0.829187 | 0.848012 | 0.808474 | 0.728230 |
| `smiles_bert_classical` | 0.700990 | 0.706236 | 0.700634 | 0.662023 |
| `smiles_bert_quantum` | 0.656615 | 0.665764 | 0.652512 | 0.626240 |

95% CI widths (n = 43 configurations each) — VERIFIED (recomputed):

| Band | min | median | max |
|---|---:|---:|---:|
| all | 0.046599 | 0.058713 | 0.068332 |
| familiar | 0.054125 | 0.076855 | 0.085987 |
| intermediate | 0.088496 | 0.112891 | 0.139604 |
| novel | 0.127029 | 0.148839 | 0.174452 |

**"The familiar band's 95% CI contains the novel band's point estimate"** — recomputed: **13 of
43** configurations. By arm: `smiles_bert_classical` 9 of 24, `smiles_bert_quantum` 4 of 12,
fingerprint 0 of 7. VERIFIED. This matches the claim as stated in
`FINAL_SCIENTIFIC_EVALUATION.md`, `02_FULL_TECHNICAL_RESEARCH_REPORT.md` §13.3 and
`07_NOVELTY_ANALYSIS.md` §10.

`TEST_NOVELTY_STRATIFIED_MANIFEST.json` — generated 2026-12-16T22:07:41.344644+00:00 by
`scripts/smiles_bert/17_novelty_stratified_analysis.py`. VERIFIED: `n_models` **17**,
`trained_here` False, `test_used_for_selection` False, `test_used_for_threshold` False,
`committed_artefacts_modified` False. Caveat: "The novel band has 291 molecules and a positive
rate of 0.3265, against 0.5014 in the familiar band, so a per-band AUROC difference mixes a
structural-novelty effect with a class-balance effect." **See §5.1.**

`TEST_NOVELTY_BANDS_fingerprint_arm_fixed050.csv` — 21 × 9 (7 models × 3 bands). VERIFIED.
E.g. `random_forest_combined`: familiar 0.883804 / intermediate 0.851676 / novel 0.753142.

### 2.16 **[TEST]** novelty degradation and difference-in-differences

`novelty_independent_verification/NOVELTY_DEGRADATION.csv` — 43 × 11. VERIFIED:
**41 of 43** degradations are positive; the 2 negatives are
`classical|smiles_bert_pca_16d|mlp` (**−0.016920**) and
`classical|smiles_bert_pca_8d|mlp` (**−0.016518**). All rows `n_familiar` 1,416, `n_novel` 291.

`NOVELTY_DEGRADATION_DIFFERENCE_IN_DIFFERENCES.csv` — 13 × 17. VERIFIED: 12
`matched_quantum_vs_classical` + 1 `unmatched_fingerprint_vs_smiles_bert`; **all 13 classified
`inconclusive`**; `resolvable` 0; `n_valid_replicates` 2,000; `bootstrap_replicates` 2,000;
`bootstrap_seed` 0; `bootstrap_units` "scaffold groups resampled over the whole test partition".
The single unmatched row: `classical|smiles_bert_cls_768d|lightgbm` degradation 0.073901 vs
`fingerprint|random_forest_combined` 0.130662, DiD **−0.056761**, CI [−0.116363, +0.000147].

`NOVELTY_DEGRADATION_REPORT.json` — generated 2026-12-17T06:24:11.101919+00:00 by
`scripts/smiles_bert/26_novelty_degradation_analysis.py`. VERIFIED:

- `group_convention`: "acyclic molecules share one '__acyclic__' sentinel group, matching
  scripts/smiles_bert/17_novelty_stratified_analysis.py"
- `resolvable` 0, `inconclusive` 13
- `resolution_statement`: "The novel band's 95% intervals are 0.13 to 0.17 wide."
- `band_sizes`: familiar 1,416, novel 291, `n_scaffold_groups` 1,182,
  `n_groups_spanning_both_bands` 5
- Why the bootstrap resamples the whole partition: "Groups span both bands, so the two band
  AUROCs are dependent…"

`NOVELTY_INDEPENDENT_VERIFICATION.json` — generated 2026-12-17T06:16:53.334048+00:00 by
`scripts/smiles_bert/25_verify_novelty_analysis.py`. VERIFIED:

| Fact | Value |
|---|---|
| Direction | `novelty(x) = 1 − max Tanimoto similarity to the TRAINING set`; recomputed from training SMILES; `max_abs_deviation_from_stored` **0.0**; `exactly_equal_to_stored` True; `stored_column_is_dissimilarity` True; similarity range 0.1724137931034483 – 1.0 |
| Recompute elapsed | 6.311046700000588 s |
| Boundaries | rule `familiar <= 0.4 < intermediate <= 0.6 < novel`; source `qktox.classical_evaluation.novelty_bin`; `expected_edges` [0.0, 0.4, 0.6, 1.0]; `n_at_familiar_edge` **8**; `n_at_intermediate_edge` **12**; `edge_molecules_assigned_to_lower_band` True |
| Class balance | chi² 32.35980419227615, dof 2, p 9.400648232610647e-08; `label_is_associated_with_band` True |
| Metric verification | 172 band rows recomputed; max abs AUROC delta **0.0**; bootstrap mean / CI low / CI high delta 0.0; AUPRC delta 5.551115123125783e-17; positive-F1 delta 8.326672684688674e-17; MCC delta 9.8879238130678e-17; tolerance 1e-12; `reproduces_the_stored_table` True |
| Novel-band n by partition | r0 291, r1 291, r2 344, r3 336, r4 348 |
| Verdicts | `novelty_direction_correct`, `band_boundaries_correct`, `group_counts_match_stored_table`, `metrics_and_intervals_reproduce`, `label_confounds_the_band_comparison`, `novel_band_uncertainty_is_large`, `novel_band_too_small_for_small_difference_claims` — all True |

`BAND_SPANNING_GROUP_COUNTS_ADDENDUM.json` — generated 2026-12-17T06:26:36.079923+00:00 by
`scripts/smiles_bert/27_band_spanning_addendum.py`. VERIFIED:

| Count | Value |
|---|---:|
| `n_scaffold_groups` | 1,182 |
| `sum_of_band_group_counts` | 1,275 |
| `n_groups_spanning_familiar_and_novel` | **5** |
| `n_groups_spanning_familiar_and_intermediate` | 71 |
| `n_groups_spanning_intermediate_and_novel` | 20 |
| `n_groups_spanning_more_than_one_band` | **90** |
| Band group counts | familiar 771, intermediate 286, novel 218 |

Disambiguation: the report field `band_sizes.n_groups_spanning_both_bands = 5` holds the
**familiar-and-novel count only** and does not include the intermediate band. VERIFIED.

### 2.17 Novelty definition, direction and band convention

| Fact | Value | Source | Status |
|---|---|---|---|
| Column | `test_novelty` in `data/splits/herg_karim_scaffold.json` | `FROZEN_TEST_PROTOCOL.json` | VERIFIED |
| Definition | `novelty(x) = 1 − max Tanimoto similarity to the TRAINING set` | same | VERIFIED |
| **The stored column is a DISSIMILARITY** | yes; warning: "Reading the stored column as a similarity would invert every group label and every conclusion drawn from them." | same | VERIFIED |
| Bands (current, frozen) | `familiar: novelty <= 0.4`; `intermediate: 0.4 < novelty <= 0.6`; `novel: novelty > 0.6` | same | VERIFIED |
| `band_direction_verified` | True | same | VERIFIED |
| **[TEST]** novelty min / max | 0.0 / 0.8275862068965517 | recomputed from the split JSON | VERIFIED |
| Molecules at exactly 0.0 | 9 | same | VERIFIED |
| Molecules at exactly 0.4 | 8 | same | VERIFIED |
| Molecules at exactly 0.6 | 12 | same | VERIFIED |
| **Current convention counts** | `<=0.4 / (0.4,0.6] / >0.6` = **1,416 / 458 / 291** | recomputed | VERIFIED |
| **Half-open convention counts** | `<0.4 / [0.4,0.6) / >=0.6` = **1,408 / 454 / 303** | recomputed | VERIFIED |
| Half-open counts used by the split audit | r0 1,408 / 454 / 303 | `SCAFFOLD_SPLIT_AUDIT.csv` | VERIFIED |
| Cross-check | `advanced_analysis_inputs.csv` `novelty_bin` for r0 = 1,416 / 458 / 291 (closed-upper) | recomputed | VERIFIED |

### 2.18 Cross-partition novelty degradation (fingerprint arm, all five splits)

`results/reports/herg_karim/advanced_analysis_inputs.csv` — 76,958 × 11. VERIFIED:
`experiment` full 76,062 / pilot 896; `evaluation_partition` `official_frozen_test` 76,062 /
`pilot_holdout_within_frozen_train` 896.

**All 35 model × partition degradation cells independently recomputed. VERIFIED:**

| Statistic | Value |
|---|---:|
| Cells | 35 |
| Minimum degradation | **0.0485807277973761** |
| Maximum degradation | **0.2141737409105859** |
| Median degradation | **0.1098269375138132** |
| All positive | **True** |

Smallest three: r2 `lightgbm_descriptors` 0.048581 (familiar 0.850075, novel 0.801494, n 1386/344);
r2 `lightgbm_combined` 0.052066; r0 `lightgbm_descriptors` 0.056558.

Band sizes per split (summed over the 7 models) — VERIFIED:

| Split | familiar | intermediate | novel |
|---|---:|---:|---:|
| `scaffold_r0` | 9,912 | 3,206 | 2,037 |
| `scaffold_r1` | 9,912 | 3,213 | 2,037 |
| `scaffold_r2` | 9,702 | 3,045 | 2,408 |
| `scaffold_r3` | 9,877 | 2,926 | 2,352 |
| `scaffold_r4` | 9,863 | 3,136 | 2,436 |

### 2.19 Reduction-CV leakage audit and corrected endpoint selection

`methodology_audit/REDUCTION_CV_LEAKAGE_AUDIT_full.csv` — 5 × 14. VERIFIED:

| Representation | committed mean AUROC | recorded-protocol mean | corrected mean | mean shift | recorded pooled OOF | corrected pooled OOF | pooled shift | ANOVA indices common to every fold | distinct across folds | mean pairwise Jaccard |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pca_4d` | 0.657342 | 0.657342 | 0.657399 | **+0.000056** | 0.656787 | 0.656886 | +0.000099 | — | — | — |
| `pca_8d` | 0.670499 | 0.670499 | 0.668765 | **−0.001734** | 0.669239 | 0.668443 | −0.000795 | — | — | — |
| `anova_4d` | 0.662748 | 0.662748 | 0.654976 | **−0.007772** | 0.662249 | 0.654497 | −0.007752 | 1.0 | 7.0 | 0.358730 |
| `anova_8d` | 0.669129 | 0.669129 | 0.663829 | **−0.005300** | 0.668730 | 0.663499 | −0.005231 | 5.0 | 12.0 | 0.551515 |
| `pca_16d` | 0.680913 | 0.680913 | 0.680946 | **+0.000033** | 0.678948 | 0.678965 | +0.000016 | — | — | — |

`reproduction_matches_committed` True for all 5.

`fold_cv_independent_verification/CORRECTED_ENDPOINT_SELECTION.csv` — 20 × 6. VERIFIED.
`used_as_matched_endpoint` is **True for the 8 ANOVA rows only**:

| Representation | Model | recorded pooled OOF | corrected pooled OOF | shift | matched endpoint |
|---|---|---:|---:|---:|---|
| `anova_4d` | logistic_regression | 0.662249 | 0.654497 | −0.007752 | True |
| `anova_4d` | random_forest | 0.642891 | 0.631991 | −0.010900 | True |
| `anova_4d` | lightgbm | 0.648461 | 0.639568 | −0.008893 | True |
| `anova_4d` | mlp | 0.661090 | 0.654213 | −0.006876 | True |
| `anova_8d` | logistic_regression | 0.668730 | 0.663499 | −0.005231 | True |
| `anova_8d` | random_forest | 0.672845 | 0.665257 | −0.007588 | True |
| `anova_8d` | lightgbm | 0.664402 | 0.658993 | −0.005408 | True |
| `anova_8d` | mlp | 0.673821 | 0.670489 | −0.003333 | True |

`FOLD_CV_INDEPENDENT_VERIFICATION.json` — generated 2026-12-17T05:53:49.935237+00:00 by
`scripts/smiles_bert/22_verify_fold_cv_independently.py`. VERIFIED: `n_train` 7,790, `n_folds` 3,
`fold_seed` 20261216, `embedding_checksum` `b905b039…`, `embedding_checksum_matches_audit` True.
Independence statement: "The reduction is re-implemented here from scikit-learn primitives and the
classifier is rebuilt here. Neither `qktox.smiles_bert.fold_cv` nor `qktox.smiles_bert.projection`
is imported, so agreement is evidence rather than tautology."

`PERTURBATION_NON_VACUITY_CONTROL.json` — generated 2026-12-17T05:54:55.881719+00:00 by
`scripts/smiles_bert/23_fold_cv_perturbation_control.py`. VERIFIED: `offset` 1000.0,
`n_folds_tested` 15; verdicts `held_out_perturbation_never_moves_the_fold` True,
`training_perturbation_always_moves_the_fold` True, `test_is_not_vacuous` True.

`UNREDUCED_ARM_DTYPE_ADDENDUM.json` — generated 2026-12-17T05:56:07.416605+00:00 by
`scripts/smiles_bert/24_fold_cv_verification_addendum.py`. VERIFIED:
`recorded_pooled_oof_auroc` 0.7208041150520152, `reported_pooled_oof_auroc` 0.7208841091508437,
`reported_abs_delta` 7.999409882841757e-05, `cache_dtype` float32. Cause: the spot check passed
the cached matrix in float32 while `fit_classical` casts to float64. Conclusions:
`float64_reproduces_the_recorded_value_exactly` True, `float32_reproduces_the_reported_value_exactly`
True, `the_unreduced_arm_was_never_affected_by_the_reduction_defect` True.

`methodology_audit/TEST_RESULTS_VERIFICATION.json` — generated 2026-12-16T22:03:48.387983+00:00
by `scripts/smiles_bert/18_verify_test_results.py`. VERIFIED:

| Fact | Value |
|---|---|
| Frozen inputs | 18 checked, 0 mismatched, `all_match` True |
| Partition | n_test 2,165, n_train 7,790, n_val 869; `partitions_disjoint` True; `partitions_cover_cohort` True; 1,041 / 1,124 |
| `n_test_scaffold_groups` | **1,182** (see §5.2) |
| Projections | 5, all `training_fold: full_train`, `n_train` 7,790, `input_dim` 768 |
| Metric reproduction | tolerance 1e-09; classical max 8.881784197001252e-16; quantum max 1.1102230246251565e-16; `all_models_reproduce` True |

### 2.20 Kernel track **[KERNEL]**

`results/publication_benchmark_v1/quantum_kernel/QUANTUM_KERNEL_BENCHMARK.csv` — 250 × 29. VERIFIED:

| Fact | Value |
|---|---|
| `kernel` values | `classical_rbf`, `classical_tanimoto`, `quantum_fidelity` |
| Distinct `feature_map` values | 14 |
| Quantum rows | 240 (C ∈ {0.1, 1, 10, 100}) |
| Classical rows | 10 (C = 1.0 only, 2 per split) |
| AUROC column | `auroc_mean` |

**Best quantum vs best classical per split at C = 1.0** (best classical = max of rbf and tanimoto)
— VERIFIED (recomputed):

| Split | Best quantum map | Quantum AUROC | Best classical kernel | Classical AUROC | Margin |
|---|---|---:|---|---:|---:|
| `scaffold_r0` | `projected_q12_r1_linear` | 0.7293844133803702 | tanimoto | 0.7225600110764082 | +0.006824 |
| `scaffold_r1` | `projected_q10_r1_linear` | 0.7272116851901218 | tanimoto | 0.722622130290594 | +0.004590 |
| `scaffold_r2` | `projected_q12_r1_linear` | 0.7104123340265558 | **rbf** | 0.7055756257742722 | +0.004837 |
| `scaffold_r3` | `projected_q12_r1_linear` | 0.7154389276768836 | **rbf** | 0.7065371523014589 | +0.008902 |
| `scaffold_r4` | `projected_q10_r1_linear` | 0.7290180724154218 | **rbf** | 0.7222273347430581 | +0.006791 |
| **Mean** | | | | | **+0.006388635700712353** |

Against tanimoto alone the mean margin is **+0.008073937432202393**. VERIFIED.

**Fixed-map margins** (no per-partition map selection) — VERIFIED (recomputed):

| Feature map | mean margin vs best classical | per-split margins |
|---|---:|---|
| `projected_q8_r1_linear` | **−0.028331** | −0.029214, −0.035627, −0.056749, −0.012195, −0.007871 |
| `projected_q10_r1_linear` | **+0.000662** | −0.008050, +0.004590, −0.004759, +0.004738, +0.006791 |
| `projected_q12_r1_linear` | **−0.000219** | +0.006824, −0.015338, +0.004837, +0.008902, −0.006320 |

`10_RESEARCH_LIMITATIONS.md` §8.5 records exactly these three values and states that any text
quoting +0.006389 must also disclose the per-partition selection structure. VERIFIED.

Encoding-defect diagnostics — VERIFIED:

| Diagnostic | `projected_q10_r1_linear` (r0) | `hamming_q8_r1_linear` (r0) |
|---|---:|---:|
| Sample size / seed | 256 / 42 | 256 / 42 |
| n_train / n_valid | 204 / 52 | 204 / 52 |
| Pearson vs Tanimoto | **0.9178582507076095** | **0.04322499833304771** |
| Spearman vs Tanimoto | 0.884292741973277 | −0.012422890326316204 |
| Random-control Pearson | −0.003464787462869803 | −0.00040189274158887315 |
| Kernel-only AUROC: quantum | 0.7884615384615384 | 0.48372781065088755 |
| Kernel-only AUROC: tanimoto | 0.7943786982248521 | 0.7943786982248521 |
| Kernel-only AUROC: random control | 0.47633136094674555 | 0.5798816568047337 |
| SVM AUROC: quantum | 0.7707100591715976 (C=1.0) | 0.4977810650887574 (C=1.0) |
| SVM AUROC: tanimoto | 0.7455621301775148 (C=1.0) | 0.7455621301775148 (C=1.0) |
| SVM AUROC: random control | 0.5236686390532544 (C=0.1) | 0.591715976331361 (C=1.0) |
| `symmetry_max_abs_error` | 0.0 | 0.0 |
| `diagonal_mean` | 1.0000000000000007 | 0.9999999999999966 |
| `positive_semidefinite` | True | True |

Stale artefact — `results/publication_benchmark_v1/statistics/PAIRED_COMPARISONS.csv`
(15 × 15, mtime 2026-12-13 17:00). VERIFIED: `group_count == n_pairs` for all 15 rows, and
`group_aware_p_value` is null for all 15 rows.

### 2.21 Compute cost

Per-run fit seconds from `SMILES_BERT_RUN_MANIFEST_full.json` — VERIFIED:

- `classical_arm.fit_seconds_total` = **128.64161550000426**
- Quantum arm totals (recomputed): overlap fit 64.4 s, OOF 153.3 s; sigmoid fit 96.1 s, OOF 202.6 s.
  These match `SMILES_BERT_FULL_COHORT_REPORT.md` lines 70 and 87 exactly.

Cost-ratio table — **reproduced exactly** from stored `fit_seconds` / `wall_seconds`. VERIFIED:

| Representation | Classical estimator | Classical fit (s) | Quantum min (s) | Quantum max (s) | Ratio range |
|---|---|---:|---:|---:|---|
| `anova_4d` | logistic_regression | 0.015084 | 9.043147 | 19.166659 | **599.51 – 1270.64×** |
| `anova_4d` | random_forest | 5.500922 | 9.043147 | 19.166659 | **1.64 – 3.48×** |
| `anova_4d` | lightgbm | 0.212259 | 9.043147 | 19.166659 | **42.60 – 90.30×** |
| `anova_4d` | mlp | 1.631632 | 9.043147 | 19.166659 | **5.54 – 11.75×** |
| `anova_8d` | logistic_regression | 0.013402 | 7.668060 | 17.159349 | **572.15 – 1280.33×** |
| `anova_8d` | random_forest | 5.186643 | 7.668060 | 17.159349 | **1.48 – 3.31×** |
| `anova_8d` | lightgbm | 0.423868 | 7.668060 | 17.159349 | **18.09 – 40.48×** |
| `anova_8d` | mlp | 1.920457 | 7.668060 | 17.159349 | **3.99 – 8.94×** |

This reproduces `10_RESEARCH_LIMITATIONS.md` §8.1 exactly, including its conclusion that
"2–4×" holds only against random forest and that the true range is about 1.5× to about 1,280×.

### 2.22 External validation set

`results/publication_benchmark_v1/external_validation/EXTERNAL_OVERLAP_SUMMARY.json` — generated
2026-12-13T09:30:24.320790+00:00. VERIFIED:

| Fact | Value |
|---|---|
| Training dataset | `data/processed/herg_karim.csv`, 10,824 molecules (5,342 positive / 5,482 negative) |
| External dataset | `data/processed/herg.csv`, 553 molecules (371 positive / 182 negative) |
| Overlap levels | exact 293 / parent 120 / scaffold 70 / none 70 |
| Overlap percentages | exact 52.98, parent_or_exact **74.68**, any_identity 87.34 |
| Label conflicts | 82 among 483 overlapping molecules (16.98%) |
| Independent subset | 70 molecules (23 positive / 47 negative) |
| Verdict | "**NOT INDEPENDENT**" |

### 2.23 Sample trace

`SMILES_BERT_SAMPLE_TRACE_full.json` — VERIFIED:

| Fact | Value |
|---|---|
| `mol_id` / `row_index` | `herg_karim_000000` / 0 |
| SMILES | `CCNC(=O)C[C@@H]1N=C(c2ccc(Cl)cc2)c2cc(OC)ccc2-n2c(C)nnc21` |
| Canonicalisation status | `unchanged` |
| Input SMILES SHA-256 | `3ba2f44c0c6411832b9bb7b7a11aed30cc4c812dd4fd48cd4d4c371490455d9f` |
| Real tokens | 44, `step_05_truncated` False |
| Pooling | `cls` — "CLS token hidden state" |
| Embedding dimension | 768 |
| `step_08_embedding_max_abs_difference` | **2.384185791015625e-06** |
| Difference note | batched inference pads to a common length; this trace ran the molecule alone, so float32 accumulation order differs |
| Reduced dimension / method / fold | 4 / `anova` / `full_train` |
| `step_10_angle_factor` | 0.3730011374115541 |
| Classical model / regime | `logistic_regression` / `reduced` |
| Classical predicted probability / threshold / class | 0.4188571826640438 / 0.5 / 0 |
| `test_partition_loaded` | False |

### 2.24 Environment

Verified by importing each package in `.venv` — VERIFIED:

| Package | Installed |
|---|---|
| Python | 3.11.9 |
| numpy | 1.26.4 |
| pandas | 2.2.3 |
| scikit-learn | 1.9.1 |
| scipy | 1.17.1 |
| lightgbm | 4.6.0 |
| matplotlib | 3.11.2 |
| joblib | 1.6.0 |
| pyarrow | 19.0.1 |
| PyYAML | 6.0.3 |
| pytest | 9.1.1 |
| pennylane | 0.45.1 |
| torch | **absent** |
| transformers | **absent** |
| qiskit | **absent** |
| umap | **absent** |

**rdkit — must be stated precisely.** VERIFIED:

| Probe | Value |
|---|---|
| `rdkit.__version__` | **2022.09.5** |
| `rdBase.rdkitVersion` | **2022.09.5** |
| `importlib.metadata.version('rdkit')` | 2026.9.1 |
| `importlib.metadata.version('rdkit-pypi')` | 2022.9.5 |
| dist-info directories present | `rdkit-2026.9.1.dist-info` **and** `rdkit_pypi-2022.9.5.dist-info` |

**The functional rdkit version in `.venv` is 2022.09.5.** The 2026.9.1 figure is a metadata
artefact of two coexisting dist-info directories. `FINAL_PROTOCOL_FREEZE.md` §8.1 already
documents this correctly.

Virtual environments on disk — VERIFIED: `.venv`, `.venv-pennylane`, `.venv-quantum`,
`.venv-rdkit2026`, `.venv-report`, `.venv-smilesbert`.

`requirements.txt` — VERIFIED (281 B): pins `numpy==2.4.6`, `pandas==3.1.0`, `rdkit==2026.9.1`,
`PyYAML==6.0.3`, `PyTDC==0.4.1`, `pyarrow==19.0.1`, `scikit-learn==1.9.1`, `lightgbm==4.6.0`,
`matplotlib==3.11.2`, `joblib==1.6.0`, `pytest==9.1.1`. **`scipy` and `pennylane` are not listed.**

`requirements-quantum.txt` — VERIFIED: `qiskit==2.6.2`, `qiskit-machine-learning==0.9.1`,
`numpy==2.4.6`, `pandas==3.1.1`, `scikit-learn==1.9.1`, `PyYAML==6.0.3`,
`qiskit-algorithms==0.4.0`, `pytest==9.1.1`.

**Environment-of-record caveat.** `results/paper_replication/classical/features/herg_karim/rdkit_2026091_33d946db18/feature_manifest.json`
records `software_versions {"python": "3.11.9", "numpy": "2.4.6", "pandas": "3.1.0", "rdkit": "2026.09.1"}`
with `row_count` 10,824. VERIFIED. **That is `.venv-rdkit2026`, not `.venv`.** Any environment
claim must name which venv produced which artefact.

### 2.25 Old report provenance

| Fact | Value | Source | Status |
|---|---|---|---|
| Path | `C:\Users\USERAS\Downloads\Quantum_Kernel_Toxicity_Complete_Project_Report_UPDATED.pdf` | filesystem | VERIFIED |
| Size | 87,667 bytes | filesystem | VERIFIED |
| mtime | 2026-12-19 11:51 | filesystem | VERIFIED |
| Page objects | 24 | PDF `/Type /Page` count | VERIFIED |
| Extracted text | 48,960 bytes on disk; all of it read | `scratchpad/updated_report.txt` | VERIFIED |
| Title | "QUANTUM KERNEL TOXICITY — A plain-English research and project status report" | extracted text | VERIFIED |
| Status snapshot | "17 December 2026" | extracted text line 11 | VERIFIED |
| **Present in the repository** | **No.** `git ls-files` finds no matching file; `find` finds none outside `.venv` | git / filesystem | VERIFIED |
| Old report's own caveat | "It is not a fresh `git ls-tree` dump of the live remote; the exact current branch tree must be captured from the working repository." | extracted text §23 | VERIFIED |

---

## 3. NOT VERIFIED — must not be asserted

| Item | Why |
|---|---|
| The label rule `IC50 < 10 uM = blocker` as an empirical fact about the data | `configs/smiles_bert_hybrid.yaml` records `label_rule_verifiable_from_artefacts: false`. The rule is documented, not verifiable from any artefact. |
| The primary dataset's citation as given by the TDC `herg_karim` adapter | Deliberately left unasserted. Not checked against the adapter; not guessed. |
| Any post-`e47df3f` commit | None exists. `git log e47df3f..HEAD` is empty. |
| The current state of either remote beyond the locally cached refs | Only local refs and the cached remote-tracking refs were read. No network fetch was performed. |
| A fresh full-suite pytest run in this audit | Only collection (369) was re-run. The "369 passed, 2 skipped, 7 warnings in 352.25s" figure is a **recorded** run output read this session, not a re-execution. |
| The old report's SD column source convention | See §4 item 16 — three of four values match round-to-4-then-ddof=1 and one matches round-to-3. No single convention reproduces all four. |
| `results/paper_replication` artefacts as produced by `.venv` | Its `software_versions` block names `.venv-rdkit2026`. |
| The meaning of `.github/modernize/` | The directory exists and is untracked; its purpose was not investigated. |
| Whether `frontend/` is intended to be committed | It is untracked and not git-ignored. No intent was inferred. |

---

## 4. Contradictions between the old 17 Dec report and current results

Every old-report quotation below is from
`C:\Users\USERAS\Downloads\Quantum_Kernel_Toxicity_Complete_Project_Report_UPDATED.pdf`
(extracted to `scratchpad/updated_report.txt`). Every current figure is from the file named.

**1. Automated test count.** Old §1 and §16: "Automated tests **342 passed; 2 skipped**".
Current: **369 collected; recorded run 369 passed, 2 skipped** (`pytest --collect-only`).
Delta +27, of which 27 come from the two untracked test files. VERIFIED.

**2. Best classical AUROC is a validation number.** Old §1/§10/§17: "Best classical AUROC
**0.8013** — LightGBM on the full 768D embedding", AUROC 0.8013, positive F1 0.7292, MCC 0.4619.
That is the **[VAL]** figure and it is correct for [VAL]
(`SMILES_BERT_CLASSICAL_RESULTS_full.csv`). On **[TEST]** the same model scores **0.778441**, and
the best [TEST] model is a *different* one — `cls_768d` / `mlp` at **0.786378**
(`TEST_METRICS.csv`). The old report never presents a test number. VERIFIED.

**3. Best quantum AUROC is a validation number.** Old §1/§10/§17: "Best quantum AUROC **0.7052** —
sigmoid readout on ANOVA 4D". That is [VAL] and correct for [VAL]. On [TEST] the same
configuration scores **0.688789** (`TEST_METRICS.csv`). VERIFIED.

**4. The old report contains no frozen-test result at all.** Old §14: "**The full-cohort SMILES-BERT
test partition was not loaded.** All reported full-cohort results are validation results, not final
independent test performance." Old §16: "Independent full-cohort test evaluation — **Not completed
in record** — Test partition was not loaded." The entire [TEST] protocol (2,165 molecules, frozen
2026-12-16T21:38:05.885459+00:00) post-dates the old report. VERIFIED.

**5. Paper-roadmap items are now done.** Old §15 priority 4: "**Critical** — Run final evaluation
on the untouched test partition once." → **done** (`TEST_MANIFEST.json`, 36 models scored, 2,165
molecules). Priority 9: "**Medium** — Add novelty-stratified performance analysis using the fixed
novelty bins." → **done** (`TEST_NOVELTY_STRATIFIED.csv`, 172 rows). Priorities 1–3 (freeze ID,
dataset audit, pre-registered endpoint / equivalence bound / statistical plan) → **done**
(`FROZEN_TEST_PROTOCOL.json`, `documentation_package/README.md` freeze ID
`qk-tox-final-freeze-2026-12-17`). VERIFIED.

**6. Novelty band boundaries differ.** Old §7: "familiar 0.0–0.4, intermediate above 0.4 to 0.6,
and novel above 0.6 to 1.0" — the **half-open** convention, which yields r0 counts
**1,408 / 454 / 303** (`SCAFFOLD_SPLIT_AUDIT.csv`). The current frozen protocol uses
`familiar <= 0.4 < intermediate <= 0.6 < novel`, yielding **1,416 / 458 / 291**
(`FROZEN_TEST_PROTOCOL.json`, `NOVELTY_INDEPENDENT_VERIFICATION.json`). The difference is exactly
8 molecules at novelty 0.4 and 12 at 0.6. VERIFIED.

**7. Model-selection policy — a direct contradiction.** Old §8: "Each model family receives 12
validation candidates per repeat. Hyperparameters are selected by validation AUROC; the binary
threshold is selected by validation balanced accuracy." This is true of the *original fingerprint
baseline* (`configs/classical_benchmark.yaml`: `candidate_budget_per_model_representation_split: 12`,
`threshold_metric: balanced_accuracy`; `paper/protocol.md` line 8) and **false of the SMILES-BERT
arm**, which uses **fixed recorded hyperparameters with no grid search at all**
(`src/qktox/smiles_bert/classical.py::make_estimator`) and whose encoder, pooling and representation
choices were made on training-side scaffold-grouped CV only (`selection_used_validation: false`,
`validation_used_for_selection: false`). VERIFIED.

**8. Threshold policy.** Old §8 and §11: thresholds are selected on validation by balanced
accuracy. The [TEST] protocol fixes **0.50 for every model in every arm** and records the
validation-selected threshold only as a preserved secondary column
(`TEST_MANIFEST.json` `threshold_policy.validation_selected_threshold_used: false`). VERIFIED.

**9. The tuning-budget / minimum-meaningful-gain gap is closed.** Old §14: "the exact numeric
tuning budget and the minimum meaningful quantum gain were not yet specified in the pre-registered
protocol." Now resolved: `equivalence_bound: 0.01` and a complete `statistical_plan` block are
frozen in `FROZEN_TEST_PROTOCOL.json`. VERIFIED.

**10. Still-true limitations, now documented rather than pending.** Old §14: "Quantum stopping
monitored training loss, not validation generalisation" — still true
(`validation_used_for_early_stopping: false`). "Only 2 of 4 pilot representations ran at full
scale in QML" — still true; the reason is recorded in
`SMILES_BERT_QUANTUM_BUDGET_REVIEW_full.json` (PCA ranks below both ANOVA representations on
training-side evidence). "Only 3 seeds were used" and "Seeds share the same molecules, embedding
and projection" — still true and now *strengthened*: `FROZEN_TEST_PROTOCOL.json` adds the
`projection_seed_not_wired_to_run_seed` defect, so the seed spread does not even cover the
encoding. VERIFIED.

**11. The old report describes no kernel-track result.** Old §9 describes only "a trainable
quantum-circuit arm with two readout choices: overlap and sigmoid" and notes that "the project's
overall name and original protocol refer to quantum kernels, but the recorded full-cohort
architecture is a variational circuit". The repository's strongest quantum result is in fact the
**corrected projected fidelity kernel** (+0.006389 mean margin at C=1.0) together with its
encoding-defect provenance (`QUANTUM_KERNEL_BENCHMARK.csv`, diagnostics). VERIFIED.

**12. DILI is listed as active but has no results.** Old §3: `dili` — "Secondary toxicity dataset
… used to examine whether the workflow extends beyond hERG." There are **no DILI model results
anywhere in the repository** (7 tracked DILI files, all data / scripts / feature-manifest), and
`04_DATASET_AND_FEATURE_DICTIONARY.md` line 980 states "The secondary DILI dataset. Not used in
any result in this package." VERIFIED.

**13. The old report's git tree claims GitHub workflows.** Old §6 and §23: ".github/ — GitHub
workflows". `.github/` contains only `copilot-instructions.md` (tracked) and `modernize/`
(untracked). **There is no `.github/workflows` directory.** VERIFIED.

**14. The old report's git tree is incomplete.** It omits `docs/`, `experiments/`, `pytest.ini`
and `requirements-quantum.txt`, all of which are tracked at HEAD. It also omits the 16 untracked
`scripts/smiles_bert/12…27` files and the entire `results/smiles_bert_hybrid/final_test/`
subtree. VERIFIED.

**15. Branch-push status is unchanged, merge status is unchanged.** Old §16: "Research branch push
— Confirmed at checkpoint — Local and remote SHA both e47df3f." Still true against the `github`
remote (0 ahead / 0 behind). Old §16: "Merge to main — Not confirmed". Still not merged: local
`main` (`9b610fa`) is an ancestor of HEAD. VERIFIED.

**16. The old report's SD column has no single reproducible rounding convention.** Old §10 reports
0.0193 / 0.0121 / 0.0053 / 0.0070. Recomputed from the raw AUROCs: raw ddof=1 gives
0.019241 / 0.012126 / 0.005395 / 0.006966 → 0.0192 / 0.0121 / 0.0054 / 0.0070. Rounding each
AUROC to 4 decimals first then taking ddof=1 gives 0.019284 / 0.012124 / 0.005372 / 0.006996 →
0.0193 / 0.0121 / 0.0054 / 0.0070. Rounding to 3 decimals first gives
0.019218 / 0.012124 / 0.005292 / 0.007095. **Three of the four reported values match the
round-to-4 convention and one (0.0053) matches the round-to-3 convention.** All four are within
0.0001 of the raw ddof=1 value. The report should recompute the SDs from source rather than carry
them forward. VERIFIED.

**17. The [VAL] fairness counts are superseded by [TEST].** Old §12: "**48 paired DeLong
comparisons** … **34 favoured the classical arm, none favoured the quantum arm, and 14 were
inconclusive**. There were **441 validation scaffold groups** and **2,000 bootstrap replicates**."
All correct for [VAL] and confirmed. But the [TEST] table is a different 31-comparison table:
18 significant / 8 inconclusive / 5 practically equivalent; DeLong-Holm significant 16;
group-aware significant 5; **11 disagreements between the two tests**. VERIFIED.

**18. The group-aware test's qualifying-group count was wrong and is now corrected.** The old
report's §12 implies the group-aware machinery was sound. In fact the original
`TEST_PAIRED_COMPARISONS.csv` recorded `group_aware_qualifying_groups = 1182` — the number of
*bootstrap resampling units*, not the number of groups passing the "two members and both classes"
filter. The corrected table records **98**. As the corrected manifest states, "the '5 qualifying
groups' rule was never actually tested." Classifications are unchanged across all 31 rows, so no
conclusion moves. VERIFIED.

**19. "Fingerprint models can outperform the embedding" is now quantified.** Old §14 lists this as
a limitation. On the same 2,165 test molecules at the same fixed 0.50 threshold:
`fingerprint|random_forest_combined` **0.866160** vs the best SMILES-BERT classical model
**0.786378**. Six of seven fingerprint-vs-SMILES-BERT comparisons are significant after Holm.
VERIFIED.

**20. The old report's §25 "Verification notes" gaps are now filled.** Old §25: the terminal record
"does not include … tokenizer/pooling implementation". Both are now recorded:
`tokenizer_class: RobertaTokenizerFast`, `pooling: cls`, `max_length: 510`, `hidden_size: 768`
(`SMILES_BERT_MODEL_SELECTION.json`, `TEST_EMBEDDING_MANIFEST.json`). VERIFIED.

**21. `requirements.txt` disagrees with the installed `.venv`.** Pins numpy 2.4.6 (installed
1.26.4), pandas 3.1.0 (installed 2.2.3), rdkit 2026.9.1 (functional 2022.09.5). `scipy` 1.17.1
and `pennylane` 0.45.1 are used by the pipeline and are **not listed at all**. Already documented
in `FINAL_PROTOCOL_FREEZE.md` §8.1. VERIFIED.

**22. Environment-of-record ambiguity.** `results/paper_replication/.../feature_manifest.json`
records numpy 2.4.6 / pandas 3.1.0 / rdkit 2026.09.1 — that is `.venv-rdkit2026`, not `.venv`. Any
environment claim must name the venv that produced the artefact. VERIFIED.

**23. The old report's §3 caution about dataset counts is now resolvable.** Old §3: "The 7,790
training and 869 validation rows belong to the full-cohort SMILES-BERT experiment… The record does
not explicitly identify those counts as the original hERG_Karim curated population." They are now
identified: 7,790 / 869 / 2,165 are the `scaffold_r0` partition of the 10,824-molecule curated
`herg_karim` table, confirmed by `SCAFFOLD_SPLIT_AUDIT.csv` and by recomputation from
`data/splits/herg_karim_scaffold.json`. VERIFIED.

---

## 5. Two internal discrepancies that must be disclosed

### 5.1 `n_models: 17` vs 43 configurations

`TEST_NOVELTY_STRATIFIED_MANIFEST.json` reports `n_models: 17`, while
`TEST_NOVELTY_STRATIFIED.csv` holds **43 unique configurations** (172 rows = 43 × 4 bands).

Cause: `n_models` counts distinct `model` **name strings**, and `lightgbm`, `random_forest`, `mlp`
and `logistic_regression` each appear on several representations. Every count of 43 in the reports
means the configuration count: 7 fingerprint + 24 SMILES-BERT classical + 12 SMILES-BERT quantum.
VERIFIED by recomputation. Already explained in `OVERNIGHT_RESEARCH_STATUS.md` lines 283–288.

### 5.2 1,186 vs 1,182 test scaffold groups

| Artefact | Value |
|---|---:|
| `TEST_MANIFEST.json` `n_test_scaffold_groups` | 1,186 |
| `TEST_PAIRED_COMPARISONS_corrected.csv` `n_scaffold_groups` | 1,186 |
| `TEST_RESULTS_VERIFICATION.json` `partition.n_test_scaffold_groups` | 1,182 |
| `TEST_NOVELTY_STRATIFIED.csv` `n_scaffold_groups` (all band) | 1,182 |
| `NOVELTY_DEGRADATION_REPORT.json` `band_sizes.n_scaffold_groups` | 1,182 |
| `TEST_PAIRED_STATISTICS_MANIFEST.json` `n_scaffold_groups` | 1,182 |

Cause: two grouping conventions for the **5 acyclic test molecules**. Under
`own_group_per_acyclic_molecule` each acyclic molecule is its own group → **1,186** groups.
Under the `__acyclic__` sentinel they share one group → **1,182** groups.

Recomputed under both conventions — VERIFIED:

| Convention | groups | singletons | one-class multi-member | qualifying |
|---|---:|---:|---:|---:|
| own group per acyclic | 1,186 | 861 | 227 | **98** |
| `__acyclic__` sentinel | 1,182 | 856 | 228 | **98** |

All 5 acyclic test molecules have label 0, so the **qualifying sets are identical** and every
group-aware p-value is unchanged (`max_abs_p_delta_between_conventions: 0.0`). Any report quoting a
test scaffold-group count must state which convention it uses. VERIFIED.

---

## 6. Approval-gated actions — still pending, unchanged

None of the following was performed. Each requires explicit approval.

1. **Commit the working tree.** 2 modified files + 83 untracked files excluding `frontend/`'s
   5,307. (Note: the accurate counts are 2 modified + 83 untracked, not "29 of 30 paths" — 30 is
   the number of top-level `git status --short` entries.)
2. **Correct `requirements.txt`** to match the installed environment, and add the missing `scipy`
   and `pennylane` pins.
3. **Retire or update** `docs/limitations.md`, `docs/reproducibility.md`, `docs/data_dictionary.md`.
4. **Apply the four wording corrections** listed in `10_RESEARCH_LIMITATIONS.md` §8.1–§8.5 to
   documents 01, 02, 05 and 08.
5. **Verify the primary dataset citation** against the TDC `herg_karim` adapter. Deliberately left
   unasserted, not guessed.

Recommended but not blocking: run the classical-kernel `C` sweep; promote the two B4 verification
prototypes to tests; produce kernel OOF predictions.

---

## 7. Notes for the report author

- **Never blend [VAL] and [TEST].** Every quoted AUROC must carry its protocol tag. The single
  most common error available here is quoting 0.8013 / 0.7052 as if they were final performance.
- **Never quote +0.006389 without the selection structure.** It is a per-partition best-map
  selection. The fixed-map margins are +0.000662, −0.000219 and −0.028331.
- **Never say "the quantum arm never beats the best classical model on matched features".** On
  matched `anova_4d` the quantum point estimate is 0.001963 *above* the best classical model,
  inside the 0.01 equivalence bound and classified `practically_equivalent`.
- **Never say the quantum arm "costs 2–4×" the classical arm.** That holds only against random
  forest; the measured range is about 1.5× to about 1,280×.
- **State the rdkit version as 2022.09.5**, with the metadata-artefact explanation.
- **Name the venv** whenever quoting an environment or a `software_versions` block.
- **The strongest defensible claim remains the controlled evaluation framework, not quantum
  advantage.** `FROZEN_TEST_PROTOCOL.json`, `TEST_MANIFEST.json` and every corrected manifest
  carry an explicit no-advantage caveat.
