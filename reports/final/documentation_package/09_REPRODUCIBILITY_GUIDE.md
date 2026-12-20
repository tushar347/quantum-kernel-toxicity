# Reproducibility Guide

**Date:** 2026-12-17
**Branch:** `research/smiles-bert-hybrid-pipeline-2026-12-16` (no switch, no merge, no push)
**Freeze ID:** `qk-tox-final-freeze-2026-12-17`
**Head commit at freeze:** `e47df3ff6b2f8708e1b3c2b8f8c2cc05843a9503`

**Purpose.** Everything a reader needs to regenerate any number in this project:
the environments, the checksums, the exact commands, the order they must run in,
and — importantly — what a clean checkout will *not* contain.

**This guide is accurate; `docs/reproducibility.md` is not.** That file states
five environments (there are six), claims `.venv` holds numpy 2.4.6 / pandas 3.1.0
/ rdkit 2026.9.1 (it holds 1.26.4 / 2.2.3 / 2022.09.5), and says the test suite
reports "124 passed, 2 skipped" (it reports **369 passed, 2 skipped**). This
document supersedes it for every claim about the SMILES-BERT and frozen-test
work. See §10.

---

## 1. Hardware and operating system

| | |
|---|---|
| OS | Windows 11 Home Single Language, build 10.0.26200 |
| CPU | 11th Gen Intel Core i5-11400H @ 2.70 GHz, 6 cores / 12 threads |
| RAM | 16,867,045,376 bytes (15.7 GiB) |
| GPU | **none** — every circuit ran on a classical simulator |
| Python | 3.11.9 in every environment |

**No result in this project depends on a GPU.** Every quantum circuit was
simulated. This is a limitation for any claim about quantum hardware, and it is
stated as such in `10_RESEARCH_LIMITATIONS.md`.

---

## 2. The six environments

Six virtual environments exist, not five. They are separate because the RDKit
and quantum dependency sets do not resolve in a single interpreter.

### 2.1 Measured package versions, per environment

Every cell below was read from the environment itself in this session.

| Package | `.venv` | `.venv-pennylane` | `.venv-quantum` | `.venv-rdkit2026` | `.venv-report` | `.venv-smilesbert` |
|---|---|---|---|---|---|---|
| python | 3.11.9 | 3.11.9 | 3.11.9 | 3.11.9 | 3.11.9 | 3.11.9 |
| numpy | **1.26.4** | 2.4.6 | 2.4.6 | 2.4.6 | absent | **1.26.4** |
| pandas | **2.2.3** | 3.1.1 | 3.1.1 | 3.1.0 | absent | **2.2.3** |
| scikit-learn | 1.9.1 | 1.9.1 | 1.9.1 | 1.9.1 | absent | 1.9.1 |
| scipy | 1.17.1 | 1.17.1 | 1.17.1 | 1.17.1 | absent | 1.17.1 |
| lightgbm | 4.6.0 | absent | absent | 4.6.0 | absent | 4.6.0 |
| matplotlib | 3.11.2 | 3.11.2 | 3.11.2 | 3.11.2 | absent | 3.11.2 |
| joblib | 1.6.0 | 1.6.0 | 1.6.0 | 1.6.0 | absent | 1.6.0 |
| pyarrow | 19.0.1 | absent | absent | 19.0.1 | absent | **absent** |
| PyYAML | 6.0.3 | **absent** | 6.0.3 | 6.0.3 | absent | **6.0.5** |
| rdkit | **2022.09.5** | **absent** | 2026.09.1 | 2026.09.1 | absent | **2022.09.5** |
| pennylane | 0.45.1 | 0.45.1 | absent | absent | absent | absent |
| torch | absent | absent | absent | absent | absent | **2.5.1+cpu** |
| transformers | absent | absent | absent | absent | absent | **4.46.3** |
| pytest | 9.1.1 | absent | 9.1.1 | 9.1.1 | absent | absent |
| qiskit | absent | absent | **2.6.2** | absent | absent | absent |

**`.venv-report` is empty.** It contains a Python interpreter and no scientific
packages at all. It is a placeholder for report generation that was never
populated. Do not use it.

### 2.2 The rdkit metadata discrepancy

In `.venv`:

| Query | Returns |
|---|---|
| `importlib.metadata.version('rdkit')` | `2026.9.1` |
| `rdkit.__version__` | `2022.09.5` |
| `rdkit.rdBase.rdkitVersion` | `2022.09.5` |

**The functional version is 2022.09.5.** The 2026.9.1 value is a packaging
metadata artefact. Every manifest written by `.venv` records 2022.09.5, and that
is the number to cite for any result produced by `.venv`.

### 2.3 The two environments that produced this project's results

| Track | Environment | Why |
|---|---|---|
| SMILES-BERT classical + quantum, frozen test, statistics, verification | **`.venv`** | The only environment holding numpy 1.26.4 + pandas 2.2.3 + rdkit 2022.09.5 + pennylane 0.45.1 + lightgbm together |
| Encoder selection, embedding extraction, test embedding | **`.venv-smilesbert`** | The only environment with torch 2.5.1+cpu and transformers 4.46.3 |
| Kernel track **[KERNEL]** | **`.venv`** | `scripts/31_benchmark_quantum_kernel.py` runs under `.venv`, not `.venv-pennylane` |

**`.venv-pennylane` was not used for any result in this documentation package.**
It has no rdkit, no yaml and no lightgbm, so it cannot read the curated dataset
or run the classical arm.

### 2.4 The PennyLane / NumPy deprecation warning

`.venv` emits, on every import of PennyLane:

```
PennyLaneDeprecationWarning: PennyLane v0.44 has dropped maintainence support
for NumPy < 2.0.0. You have version 1.26.4 installed.
```

This is a **warning, not an error**, and the environment is deliberately pinned
to numpy 1.26.4 because the whole `.venv` result set was produced there. Do not
"fix" it by upgrading numpy — that would change the environment the results were
measured in.

### 2.5 The `.venv` design constraint that cannot be relaxed

**`.venv-pennylane` lacks `yaml` and `rdkit`.** Shared modules therefore import
`yaml` and `rdkit` **lazily** — inside the functions that need them, not at
module import time. A module-level import of either would break every quantum
script in that environment. This is a deliberate design constraint. **Never
install packages into an existing environment to make a script work**; use the
environment that already has the package.

---

## 3. The environment cannot be built from `requirements.txt`

This is gap-analysis item **B7**. It is recorded as a fact and **not fixed**,
because changing a dependency pin could change results.

| Package | `requirements.txt` pins | Actually installed in `.venv` |
|---|---|---|
| numpy | 2.4.6 | **1.26.4** |
| pandas | 3.1.0 | **2.2.3** |
| rdkit | 2026.9.1 | **2022.09.5** |

`requirements.txt` also pins `PyTDC==0.4.1`, which is not in the version table
above because it is a download dependency rather than an analysis one.

`requirements-quantum.txt` lists `qiskit==2.6.2`,
`qiskit-machine-learning==0.9.1` and `qiskit-algorithms==0.4.0`. **None is
installed in `.venv`**, and the quantum code uses PennyLane, not Qiskit. The two
tests that skip in the suite are the ones that require qiskit.

**Consequence.** A clean environment built from `requirements.txt` would **not**
reproduce the measured numbers. Reproduction requires pinning to the installed
versions:

```bash
.venv/Scripts/python.exe -m pip install \
    numpy==1.26.4 pandas==2.2.3 scikit-learn==1.9.1 scipy==1.17.1 \
    lightgbm==4.6.0 matplotlib==3.11.2 joblib==1.6.0 pyarrow==19.0.1 \
    PyYAML==6.0.3 rdkit==2022.09.5 pennylane==0.45.1 pytest==9.1.1
```

**Correction of `requirements.txt` requires approval and has not been done.**

### 3.1 Configuration file checksums

| File | Bytes | SHA-256 |
|---|---:|---|
| `requirements.txt` | 281 | `d24a7e07ad042720a059a1ddb220895df0edc500fee6799ec9bc5cf567c2476e` |
| `requirements-quantum.txt` | 153 | `96243eba9d5090d7d82122e7e99a9c1896caf54269a346006e3cacc9a670ec69` |
| `configs/pennylane_requirements_lock.txt` | 700 | `2a6a7e548aea2fbd2db547f71a21dd29439a64fc7e25132e02ef9a2d94d5dda1` |
| `pytest.ini` | 29 | `ddfcf6e0017476e9b9e8e55559c80e166c21f4f1ac242c7468dc85ad9dc69e52` |
| `Makefile` | 125 | `23c688a5e426b012982e408fe70dac37e91bd8c5ffaed2a05e22a0d9799ed2d7` |
| `environment.yml` | 261 | `815ac8c9a93d45fa873ba2151247b1638045e4b464f2990217c7323811b92e0e` |
| `.gitignore` | 5,071 | `886bbb91f95a98dbe569be38161217f42e1626d93ab54c94dbd50f044c9276a3` |

`configs/pennylane_requirements_lock.txt` pins `pennylane==0.45.1`,
`pennylane_lightning==0.45.0`, `autograd==1.8.0`, `numpy==2.4.6`,
`pandas==3.1.1`, `scikit-learn==1.9.1`, `scipy==1.17.1` and 30 transitive
dependencies. It is the lock for `.venv-pennylane`, **not** for `.venv`.

---

## 4. A native environment conflict that cannot be fixed here

Importing RDKit and then executing any `lightning.qubit` circuit **segfaults the
interpreter** (exit 139; Windows reports the same fault as 0xC0000005 =
3221225477).

| Property | Value |
|---|---|
| Reproduces for | every gate set, every qubit count, either import order, any thread count |
| Cause | a native conflict between two prebuilt libraries |
| Predates this work | **yes** |
| Fixable from Python | **no** |

`build_feature_map` and `build_projected_feature_map` hard-code
`lightning.qubit`. Two tests handle it:

- `tests/test_pennylane_kernel_encoding_default.py` redirects the device to
  `default.qubit` for the duration of each test.
- `test_the_lightning_rdkit_conflict_is_still_present_and_documented` runs the
  probe **in a subprocess**, so a segfault there cannot take the session down —
  and so that the redirect is removed if the conflict is ever fixed.

**The two devices are numerically identical for an ideal simulation**, and the
repository already relies on that: the state-returning overlap readout runs on
`default.qubit` because `lightning.qubit` cannot backpropagate it.

---

## 5. Frozen inputs and checksums

Every SHA-256 below was recomputed in this session.

### 5.1 The frozen pair

| File | Bytes | SHA-256 |
|---|---:|---|
| `data/processed/herg_karim.csv` | 1,675,272 | `33d946db181de43fb37cb0c6f64864684587c035b68ef32338e6ce3d5fc1f32c` |
| `data/splits/herg_karim_scaffold.json` | 532,785 | `9445819e21204de914fad5252a6a5db8c6c0d83c17e29c455cbed6ce85335ba3` |

The split file stores **positional indices into the curated CSV**, so the two are
valid only together. `data/README.md` carries the explicit warning: **never edit,
reorder or regenerate them.**

`results/publication_benchmark_v1/curation/data_sorting_manifest.json`
(SHA-256 `8933f5d2…15`, 2,081 bytes) records both hashes plus the row-order
contract.

### 5.2 All twelve data files

| Path | Bytes | SHA-256 |
|---|---:|---|
| `data/raw/herg_karim.csv` | 871,628 | `554f5f6db861de0c887c72e267fa5124e732536d1268808eb5095fd7ffc106d8` |
| `data/processed/herg_karim.csv` | 1,675,272 | `33d946db…1f32c` |
| `data/processed/herg_karim_curation_log.csv` | 85,995 | `806b567977d0de95bb076ac3e40947e3395dbec2de60c46eb2e936100477dedb` |
| `data/splits/herg_karim_scaffold.json` | 532,785 | `9445819e…35ba3` |
| `data/splits/herg_karim_clusters.csv` | 103,556 | `2637e0097e8733d29534f490da69bf0b3abbc5e06b17c49b8d708c33251470c2` |
| `…/features/hERG_Karim/feature_manifest.json` | 3,116 | `94ae51c3fec7afee275eb1c920620b24f3843ad6da565cd661679a1eed3dc1de` |
| `…/features/hERG_Karim/feature_generation_audit.txt` | 93,369 | `1bc103350f951a7c1eeca167a11f737852f8ee457dafa66002566b1ff026a925` |
| `…/features/hERG_Karim/rdkit_descriptors.csv` | 1,452,896 | `c46a599e638837e986da3f8cf3d1233c930b9d4c872bfa1158eaaba0777c34f0` |
| `…/features/hERG_Karim/ecfp4_2048.npz` | 924,997 | `6dc033d330597db42b8af68f54ff1bd7eb6a035803ff605cf3eb51353bec000b` |
| `…/features/hERG_Karim/molecule_metadata.csv` | 5,510,635 | `a40ac83d38995c7f467d24a72702c803cc1e226c82503437cfcbcdb5b6bb20b1` |
| `…/features/hERG_Karim/chemprop_input.csv` | 2,869,224 | `43819cbeb24cc7b573541e6f8099da41e0dcc236c6d1295deb19cd8e547880ec` |
| `…/features/hERG_Karim/molformer_input.csv` | 2,262,923 | `50f83c0584803cd6ead538019d5aa2bfbdfd1fe12c58d51171236b9ab858491e` |

### 5.3 The 18 frozen inputs verified by the test evaluation

`TEST_MANIFEST.json → verified_frozen_inputs` records 18 checksums.
`TEST_RESULTS_VERIFICATION.json` reports `frozen_inputs: {n_checked: 18,
n_mismatched: 0, all_match: true}`.

| Path | SHA-256 |
|---|---|
| `data/processed/herg_karim.csv` | `33d946db…1f32c` |
| `data/splits/herg_karim_scaffold.json` | `9445819e…35ba3` |
| `SMILES_BERT_MODEL_SELECTION.json` | `9acdae7dc948d092203b35c192aa33c23ed675b67c0352546ad426e639c63160` |
| `SMILES_BERT_FEATURE_ANALYSIS_full.json` | `514d44c2f25fb65afd639bf48c5cf0d6e7a803dc51f3342a43cef7e85122a1f4` |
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

All ten `features/full_*` entries were independently recomputed in this session
and matched.

### 5.4 The three embedding checksums

| Partition | `cache_digest` | `embedding_checksum` |
|---|---|---|
| train (7,790) | `a7ac04116ab43dbb` | `b905b039aa093176ed7335f3b3e61fe6d86ceda8247ff6f339a7f786333b8308` |
| validation (869) | `4c5175437f7600e6` | `3489fcce8b3e2c2488f247cbfad69442c304bb8ceb9ca1f099fc895bd35556d5` |
| test (2,165) | `9735ebc575427c88` | `5cf75a210f21e938e7fe7d620486353b489c4f67ab90eef50040e2a50486d4ca` |

The test embedding is regenerated deterministically: 68 batches, batch size 32,
110.574 s on CPU, `frozen_encoder: true`, `gradient_enabled: false`.

---

## 6. The test suite

```bash
.venv/Scripts/python.exe -m pytest tests/ -q
```

**Expected: 369 passed, 2 skipped, 7 warnings.** The two skips are `qiskit`
being absent. `pytest.ini` sets `testpaths = tests`, and there are **39 test
files** plus a `tests/qm_hybrid/` subdirectory.

The seven warnings are:

| Warning | Source |
|---|---|
| `FutureWarning: 'penalty' was deprecated in version 1.8` | scikit-learn logistic regression, in `test_classical_v2.py` |
| `UserWarning: X does not have valid feature names, but LGBMClassifier was fitted with feature names` (×4) | `test_smiles_bert_full_cohort.py` |
| Two further sklearn warnings | elsewhere in the suite |

`Makefile` provides `make test` (`pytest -q`) and `make data`
(`01_download.py && 02_curate.py && 03_make_splits.py`). **Note that `make data`
overwrites the two frozen files** — see §9.1.

---

## 7. The reproduction order

**Ordering is not optional.** `13_freeze_test_protocol.py` must run before
`14_embed_test_partition.py`, which must run before `15_evaluate_frozen_test.py`.
The freeze script reads no test label, no test feature and no test novelty value,
and records that fact so a later reader can verify the ordering rather than take
it on trust.

### 7.1 The full SMILES-BERT pipeline

```bash
# 1. Environment. Do NOT build from requirements.txt — the pins do not match
#    the installed environment (see §3). Pin to the versions in §2.1.
.venv/Scripts/python.exe -m pip install \
    numpy==1.26.4 pandas==2.2.3 scikit-learn==1.9.1 scipy==1.17.1 \
    lightgbm==4.6.0 matplotlib==3.11.2 joblib==1.6.0 pyarrow==19.0.1 \
    PyYAML==6.0.3 rdkit==2022.09.5 pennylane==0.45.1 pytest==9.1.1

# 2. Tests. 369 pass, 2 skip (qiskit absent).
.venv/Scripts/python.exe -m pytest tests/ -q

# 3. Verify the frozen inputs (§5.1). Stop if a hash differs.

# 4. Data preparation — ONLY if the frozen files are absent.
#    WARNING: this overwrites data/processed/herg_karim.csv and
#    data/splits/herg_karim_scaffold.json. Do not run it on a machine that
#    already holds the frozen pair.
.venv/Scripts/python.exe scripts/01_download.py
.venv/Scripts/python.exe scripts/02_curate.py
.venv/Scripts/python.exe scripts/03_make_splits.py
.venv/Scripts/python.exe scripts/07_generate_features.py

# 5. The SMILES-BERT pipeline, in order.
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/01_audit_inputs.py
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/02_select_encoder.py
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/03_extract_embeddings.py
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/04_analyze_embeddings.py
.venv/Scripts/python.exe          scripts/smiles_bert/05_run_classical.py
.venv/Scripts/python.exe          scripts/smiles_bert/06_run_quantum.py
.venv/Scripts/python.exe          scripts/smiles_bert/07_compare_models.py
.venv/Scripts/python.exe          scripts/smiles_bert/08_generate_report.py
.venv/Scripts/python.exe          scripts/smiles_bert/09_select_quantum_config.py
.venv/Scripts/python.exe          scripts/smiles_bert/10_full_cohort_deliverables.py
.venv/Scripts/python.exe          scripts/smiles_bert/11_full_cohort_report.py
.venv/Scripts/python.exe          scripts/smiles_bert/12_corrected_reduction_cv.py
.venv/Scripts/python.exe          scripts/smiles_bert/13_freeze_test_protocol.py
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/14_embed_test_partition.py
.venv/Scripts/python.exe          scripts/smiles_bert/15_evaluate_frozen_test.py
.venv/Scripts/python.exe          scripts/smiles_bert/16_fingerprint_arm_fixed_threshold.py
.venv/Scripts/python.exe          scripts/smiles_bert/17_novelty_stratified_analysis.py
.venv/Scripts/python.exe          scripts/smiles_bert/18_verify_test_results.py
.venv/Scripts/python.exe          scripts/smiles_bert/19_paired_statistics.py
.venv/Scripts/python.exe          scripts/smiles_bert/20_generate_figures.py
.venv/Scripts/python.exe          scripts/smiles_bert/21_corrected_paired_statistics.py
.venv/Scripts/python.exe          scripts/smiles_bert/22_verify_fold_cv_independently.py
.venv/Scripts/python.exe          scripts/smiles_bert/23_fold_cv_perturbation_control.py
.venv/Scripts/python.exe          scripts/smiles_bert/24_fold_cv_verification_addendum.py
.venv/Scripts/python.exe          scripts/smiles_bert/25_verify_novelty_analysis.py
.venv/Scripts/python.exe          scripts/smiles_bert/26_novelty_degradation_analysis.py
.venv/Scripts/python.exe          scripts/smiles_bert/27_band_spanning_addendum.py

# 6. The kernel track, a separate protocol at sample_size 512.
.venv/Scripts/python.exe scripts/31_benchmark_quantum_kernel.py
```

### 7.2 The five scripts missing from `FINAL_PROTOCOL_FREEZE.md` §11

The freeze document's reproduction list omits five scripts. They are listed above
in their correct positions. Each is documented here so a reader does not conclude
they are optional.

| Script | Lines | Stage flags | Reads | Writes |
|---|---:|---|---|---|
| `08_generate_report.py` | 1,387 | `encoder` (needs torch/transformers), `quantum` (needs PennyLane), `report` (needs neither) | `SMILES_BERT_DATA_AUDIT.json`, `SMILES_BERT_MODEL_SELECTION.json`, `*_projection.json`, `*_sigmoid.csv`, `vqc_readout_eval_summary.csv` | `SMILES_BERT_PIPELINE_REPORT.md` — the **512-molecule pilot** report |
| `10_full_cohort_deliverables.py` | 473 | — | the full-cohort run artefacts | `SMILES_BERT_STATISTICAL_COMPARISON_full.csv` (48 × 41: every paired classical-vs-quantum comparison on the identical reduced matrix, DeLong + scaffold-grouped F1 bootstrap, both readouts) and `SMILES_BERT_RUN_MANIFEST_full.json` |
| `11_full_cohort_report.py` | 470 | — | the full-cohort artefacts | `SMILES_BERT_FULL_COHORT_REPORT.md` — deliberately distinct from `SMILES_BERT_PIPELINE_REPORT.md` "so neither can overwrite the other"; generated, not hand-written, "so that no number in it can drift from the artefacts" |
| `20_generate_figures.py` | 464 | — | `TEST_METRICS.csv`, `TEST_NOVELTY_STRATIFIED.csv`, `TEST_METRICS_fingerprint_arm_fixed050.csv`, `TEST_PAIRED_COMPARISONS.csv` | the five PNGs and `FIGURE_MANIFEST.json` |
| `24_fold_cv_verification_addendum.py` | 194 | — | `FOLD_CV_INDEPENDENT_VERIFICATION.json` | `UNREDUCED_ARM_DTYPE_ADDENDUM.json` — explains the 8.0e-05 delta as a float32-vs-float64 artefact of the verification script |

**Where each goes:** `08` after `07`; `10` and `11` after `09`; `20` after `19`;
`24` after `23`.

### 7.3 What each script writes, for the ones a reader is most likely to run

| Script | Lines | Writes |
|---|---:|---|
| `12_corrected_reduction_cv.py` | 462 | `REDUCTION_CV_LEAKAGE_AUDIT_full.json`, `REDUCTION_CV_LEAKAGE_AUDIT_full.csv` |
| `13_freeze_test_protocol.py` | 626 | `FROZEN_TEST_PROTOCOL.json` |
| `14_embed_test_partition.py` | 337 | the test embedding cache + `TEST_EMBEDDING_MANIFEST.json` |
| `15_evaluate_frozen_test.py` | 862 | `TEST_MANIFEST.json`, `TEST_METRICS.csv`, `TEST_CONFUSION_MATRICES.csv`, `TEST_PREDICTIONS_classical.csv`, `TEST_PREDICTIONS_quantum.csv` |
| `16_fingerprint_arm_fixed_threshold.py` | 289 | `TEST_METRICS_fingerprint_arm_fixed050.csv`, `TEST_NOVELTY_BANDS_fingerprint_arm_fixed050.csv` |
| `17_novelty_stratified_analysis.py` | 417 | `TEST_NOVELTY_STRATIFIED.csv`, `TEST_NOVELTY_STRATIFIED_MANIFEST.json` |
| `18_verify_test_results.py` | 568 | `TEST_RESULTS_VERIFICATION.json` |
| `19_paired_statistics.py` | 708 | `statistics/TEST_PAIRED_COMPARISONS.csv`, `…_FAMILY_SUMMARY.csv`, `…_MANIFEST.json` |
| `21_corrected_paired_statistics.py` | 621 | `statistics_corrected_v2/` — the three corrected files |
| `22_verify_fold_cv_independently.py` | 661 | `FOLD_CV_INDEPENDENT_VERIFICATION.json`, `CORRECTED_ENDPOINT_SELECTION.csv` |
| `23_fold_cv_perturbation_control.py` | 260 | `PERTURBATION_NON_VACUITY_CONTROL.json` |
| `25_verify_novelty_analysis.py` | 712 | `NOVELTY_INDEPENDENT_VERIFICATION.json`, `NOVELTY_BAND_GEOMETRY_all_partitions.csv` |
| `26_novelty_degradation_analysis.py` | 428 | `NOVELTY_DEGRADATION.csv`, `…_DIFFERENCE_IN_DIFFERENCES.csv`, `…_REPORT.json` |
| `27_band_spanning_addendum.py` | 175 | `BAND_SPANNING_GROUP_COUNTS_ADDENDUM.json` |

### 7.4 The data-preparation scripts

| Script | Writes |
|---|---|
| `scripts/01_download.py` | `data/raw/herg_karim.csv` — **idempotent**: verifies against `data/raw/MANIFEST.json` and skips the download if the file already matches |
| `scripts/02_curate.py` | `data/processed/herg_karim.csv`, `herg_karim_curation_log.csv` — **overwrites** |
| `scripts/03_make_splits.py` | `data/splits/herg_karim_scaffold.json` — **overwrites** |
| `scripts/04_audit.py` | read-only; **exits non-zero on failure** |
| `scripts/07_generate_features.py` | `data/processed/features/hERG_Karim/` |
| `scripts/21_generate_classical_features.py` | the isolated per-representation stores (ECFP4 / RDKit-all / MACCS) |

### 7.5 The wider benchmark pipeline (not part of the frozen test)

```bash
.venv/Scripts/python.exe scripts/30_run_classical_tiered.py      # classical benchmark → results/publication_benchmark_v1/classical/tiers/
.venv/Scripts/python.exe scripts/31_benchmark_quantum_kernel.py  # kernel track [KERNEL]
.venv-pennylane/Scripts/python.exe scripts/32_benchmark_vqc.py
.venv-pennylane/Scripts/python.exe scripts/33_run_perturbation_experiments.py
```

`scripts/30b_run_classical_tiered_parallel.py` runs the same tiers in parallel
across partitions. The tiered runner writes a checkpoint per fold and skips folds
that are already complete.

---

## 8. Determinism

| Stage | Deterministic? | Notes |
|---|---|---|
| Curation | **Yes** | Row order is `pandas.groupby(sort=True)` on `parent_key`, independent of the label |
| Splits | **Yes** | Frozen and hashed |
| Feature generation | **Yes** | Cached and checksummed |
| QM descriptors | **Yes** | Deterministic conformer seed `sha256(f"{seed}:{molecule_id}:{smiles}")`; cached by composite identity |
| Encoder selection | **Yes** | Fixed model revision, fixed pooling, CPU |
| Embedding extraction | **Yes** | Checksummed; 68 batches, 110.6 s on CPU |
| Projection fitting | **Yes** | `random_state: 20261216` on all five |
| Classical models | **Yes** | `random_state: 20261216` on every estimator; `deterministic: true`, `force_col_wise: true` on LightGBM |
| VQC training | **Seeded, not bit-exact** | Floating-point accumulation order on the simulator differs between runs. This is why the quantum results are reported with a three-seed spread |
| Kernel construction | **Yes** | Every row records `symmetry_max_abs_error: 0.0`, `diagonal_mean: 1.0` |
| Bootstrap | **Yes** | `bootstrap_seed: 0`, `bootstrap_replicates: 2000` everywhere |

### 8.1 Seeds used

| Seed | Used by |
|---|---|
| `20261216` | All five projections; every classical estimator; the corrected-CV fold seed |
| `20261201`, `20261202`, `20261203` | The three quantum seeds, both readouts, both representations |
| `42` | The kernel track (5 folds, 5 partitions, sample 512) |
| `0` | Every scaffold-grouped bootstrap |
| `20260913` | The fixed projection matrix in `build_projected_feature_map` |
| `20261118` | The fidelity-kernel pilot (train/val/test samplers use `seed`, `seed+1`, `seed+2`) |
| `20261119` | The QM-QRC reservoir angle table and the classical reservoir control |
| `20261120` | The GFN2-xTB geometry seed base |

### 8.2 The quantum seed spread measures less than it appears to

`reduced_checksum` and `angle_checksum` are **identical across all three seeds**
within a representation. The three quantum seeds vary θ initialisation and the
readout head only — **never the encoding**, because the projection seed is not
wired to the run seed. The measured across-seed spread is therefore a **lower
bound** on the true variability. This is inherited defect
`projection_seed_not_wired_to_run_seed`, carried into the freeze and disclosed.
See `10_RESEARCH_LIMITATIONS.md`.

---

## 9. What a clean checkout will NOT contain

### 9.1 `.gitignore` exclusions

The `.gitignore` (5,071 bytes, SHA-256 `886bbb91…6a3`) excludes, among others:

| Excluded | Consequence |
|---|---|
| `.venv*/` | All six environments |
| `data/raw/*` | The raw TDC table |
| `data/processed/*` (except `.gitkeep`) | **The curated table, the splits, all feature files** — regenerate with §7.4 |
| `results/**/models/`, `results/**/checkpoints/`, `results/**/workers/` | Every model checkpoint |
| `*.joblib`, `*.pkl`, `*.pickle`, `*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`, `*.onnx` | Every serialised estimator |
| `*.npy`, `*.npz` | **Every feature array, including `ecfp4_2048.npz` and all ten `full_*.npz`** |
| `CLASSICAL_OOF_PREDICTIONS.csv`, `selected_oof_predictions.csv`, `out_of_fold_predictions.csv`, `ensemble_oof_predictions.csv`, `f1_oof_predictions.csv` | The named OOF prediction dumps |
| `results/smiles_bert_hybrid/cache/` | **The SMILES-BERT embedding matrices** (59 MB on disk) |
| `results/smiles_bert_hybrid/predictions/` | The per-molecule validation and OOF predictions (56 MB) |
| `results/classical_baselines/`, `results/herg_karim/` | Two whole result trees |
| `results/**/descriptor_cache/`, `results/**/xtb_cache/`, `results/**/qm_cache/` | The QM caches |
| `results/**/runtime_logs/`, `results/**/progress.json`, `*.log`, `*.out`, `*.err`, `nohup.out` | Runtime logs |
| `*.xyz` | Conformer files |
| `Quantum_Kernel_Toxicity_Results.zip`, `pre_quantum_readiness.txt`, `polish_research_repository.ps1`, `README.backup-*.md`, `*_inspection_full.txt` | Local artefacts |
| `.env*`, `*.pem`, `*.key`, `credentials.json` | Secrets (correctly) |

### 9.2 The 84 git-ignored checkpoints

`results/smiles_bert_hybrid/checkpoints/` holds **84 `.npz` files, 3,080,770 bytes
in total**, all git-ignored. **These are prediction archives, not serialised
estimators** — a clean checkout reproduces the models by re-running the training
scripts, not by loading them.

| Family | Count | Contents |
|---|---:|---|
| classical | 48 (24 `full__`, 24 `pilot__`) | `probabilities` (869), `oof` (7,790 or 512), `fit_seconds` |
| quantum | 36 (12 `full__`, 24 `pilot__`) | `probabilities` (869), `oof` (7,790 or 512), `metadata` (JSON: config, row, fold records, training history) |

Quantum checkpoint names encode the full configuration, e.g.
`full__anova_4d__q4_l2_multi_projected_p4_sigmoid_lr0.1_s20261201_e40_p12_bfull.npz`.

### 9.3 One file the benchmark writes that is absent from disk

`results/publication_benchmark_v1/quantum_kernel/quantum_kernel_oof_predictions.csv`
**is not present.** `scripts/31_benchmark_quantum_kernel.py` writes it, but it is
not on disk. **Any claim requiring molecule-level kernel predictions cannot be
checked.** This is recorded in `FINAL_PROTOCOL_FREEZE.md` §7.6.

### 9.4 The untracked result set — the single most urgent action

`git status --porcelain` reports **30 entries**: 2 modified, 28 untracked.

**Modified (2):**
- `scripts/37_diagnose_quantum_kernel_signal.py` (+30 lines: `projected` default,
  warnings for summation maps and for `reps ≠ 1` on a projected map)
- `src/qktox/pennylane_kernel.py` (+54/−8: default `projected`, content-digest
  cache key, `reps`-invariance documented)

**Untracked (28):**
- `frontend/`
- `paper/progress_reports/Quantum_Kernel_Toxicity_Model_Inputs_Prediction_Flow_and_Repository_Audit.pdf`
- `reports/` — the entire final documentation package, including this document
- `results/smiles_bert_hybrid/final_test/` — **the entire frozen-test result set**
- `results/smiles_bert_hybrid/fold_cv_independent_verification/`
- `results/smiles_bert_hybrid/frozen_test_protocol/`
- `results/smiles_bert_hybrid/methodology_audit/`
- `scripts/audit_report_common.py`
- `scripts/generate_model_inputs_audit_pdf.py`
- `scripts/smiles_bert/12_corrected_reduction_cv.py` … `27_band_spanning_addendum.py` (16 scripts)
- `src/qktox/smiles_bert/fold_cv.py`
- `tests/test_pennylane_kernel_encoding_default.py`
- `tests/test_smiles_bert_fold_cv_leakage.py`

**`git ls-files reports/` returns nothing. `git ls-files results/smiles_bert_hybrid/final_test` returns nothing.**

**This is gap-analysis item A1 and it is the single most urgent action in the
repository: the entire frozen-test result set, the corrected statistics, both
verification namespaces, the 16 scripts that produce them and every audit report
would be lost on a clean checkout. Committing requires approval and has not been
done.**

### 9.5 What *is* committed

`git ls-files` returns **1,054 tracked files**: 691 under `results/`, 117 under
`scripts/`, 82 under `experiments/`, 50 under `src/`, 38 under `tests/`, 26 under
`docs/`, 16 under `configs/`, 13 each under `paper/` and `data/`.

Within `results/smiles_bert_hybrid/`, **72 files are tracked** — the pilot and
full-cohort manifests, results, summaries, matched comparisons, training
histories and the two generated reports. The untracked part is the **frozen-test
layer and everything after it**.

---

## 10. Documents that are stale and must not be cited

| Document | Bytes | SHA-256 | What is wrong |
|---|---:|---|---|
| `docs/reproducibility.md` | 12,423 | `a9e7a09138af31545533495c5ae8880b5b4e8d29520fad58c810f54b67092b60` | Says "five separate virtual environments" (there are six). Lists `.venv` as numpy 2.4.6 / pandas 3.1.0 / rdkit 2026.9.1 (it is 1.26.4 / 2.2.3 / 2022.09.5). Says the suite reports "124 passed, 2 skipped" (it reports 369 passed, 2 skipped). Says the quantum scripts run in `.venv-pennylane` (the kernel track runs in `.venv`). Does not mention the frozen-test pipeline at all. |
| `docs/data_dictionary.md` | 11,097 | `d6ee18a570606ce542b1e0f4981b0a4f4308fa6121414f002752035d275dcda7` | Accurate as far as it goes, but predates the SMILES-BERT track: it does not describe the 768-d embeddings, the five reduced representations, the angle encoding, or the `test_novelty` column's direction. `04_DATASET_AND_FEATURE_DICTIONARY.md` supersedes it. |

`docs/limitations.md:186-196` records SPSA, three layers, `anova_4d` and the raw
2,048-bit fingerprint as unswept. `anova_4d` **has since been swept** in the
full-cohort SMILES-BERT work, so that line is stale. The rest remain untested,
not rejected.

**Correction of these documents requires approval and has not been done**,
because `docs/reproducibility.md` is a tracked file and editing it is a change to
committed documentation.

---

## 11. Verification checklist

| Check | Command | Expected |
|---|---|---|
| Test suite | `.venv/Scripts/python.exe -m pytest tests/ -q` | **369 passed, 2 skipped** |
| Curated dataset hash | recompute SHA-256 of `data/processed/herg_karim.csv` | `33d946db…1f32c` |
| Split hash | recompute SHA-256 of `data/splits/herg_karim_scaffold.json` | `9445819e…35ba3` |
| Feature manifest hash | recompute SHA-256 of `…/feature_manifest.json` | `94ae51c3…c1de` |
| Data audit | `.venv/Scripts/python.exe scripts/04_audit.py` | exit 0 |
| Feature alignment | the benchmark runner's own alignment check | passes, or the run aborts |
| Frozen inputs | `TEST_RESULTS_VERIFICATION.json → frozen_inputs` | `n_checked: 18, n_mismatched: 0, all_match: true` |
| Partition disjointness | `TEST_RESULTS_VERIFICATION.json → partition` | `partitions_disjoint: true`, `partitions_cover_cohort: true` |
| Metric reproduction | `TEST_RESULTS_VERIFICATION.json → metric_reproduction` | `all_models_reproduce: true`, tolerance 1e-09 |
| Reproduction gate | `TEST_MANIFEST.json → reproduction_gate` | 36 checked, 36 reproduced, max dev 1.11e-16 |
| Confusion matrices | `TEST_RESULTS_VERIFICATION.json → confusion_matrices` | 36 rows, `all_sum_to_2165: true` |
| Threshold policy | `TEST_RESULTS_VERIFICATION.json → threshold_policy` | `all_fixed_0.50: true` |
| Novelty recomputation | `NOVELTY_INDEPENDENT_VERIFICATION.json → direction` | `max_abs_deviation_from_stored: 0.0`, `exactly_equal_to_stored: true` |
| Fold-CV independence | `FOLD_CV_INDEPENDENT_VERIFICATION.json` | max fold AUROC delta 0.0; `all_folds_scaffold_disjoint: true` |
| Fold-CV non-vacuity | `PERTURBATION_NON_VACUITY_CONTROL.json` | 15 folds tested; held-out arm unchanged, training arm moves |
| Statistics recomputation | `TEST_PAIRED_STATISTICS_MANIFEST_corrected.json → independent_verification` | AUROC delta 2.2e-16, DeLong delta 9.9e-17, Wilcoxon delta 1.1e-16, `classifications_unchanged: true` |
| Kernel Gram sanity | `quantum_kernel_diagnostics.csv` | `symmetry_max_abs_error: 0.0`, `diagonal_mean: 1.0`, `positive_semidefinite: true` on all 60 rows |

---

## 12. Reproduction cost

| Stage | Wall time measured |
|---|---|
| Encoder selection (4 candidates, 3-fold CV) | ~ minutes |
| Train embedding (7,790 molecules, 244 batches) | 446.158 s |
| Test embedding (2,165 molecules, 68 batches) | 110.574 s |
| Validation embedding (869, 28 batches reused) | 0.064 s |
| Classical arm, 24 models, total fit | **128.642 s** |
| Quantum arm, 12 runs | budget upper bound **857.822 s** (14.297 min) against a 120-minute budget — `within_budget: true` |
| Per quantum configuration, per seed | overlap/anova_4d 68.788 s; overlap/anova_8d 70.212 s; sigmoid/anova_4d 71.002 s; sigmoid/anova_8d 75.938 s (fit + OOF) |
| Kernel track, per feature map per partition | 5.46–116.55 s build (mean 5.5–79.9 s) |
| Full test suite | 570.33 s (9 min 30 s) on this machine |

**The whole quantum arm fits in 15 minutes on a laptop CPU.** That is a
consequence of 4 qubits, 2 layers and 8 circuit parameters — and it is why the
"quantum is expensive" claim in this project is about *training cost per unit of
accuracy*, not about wall-clock feasibility. See `05_MODEL_COMPARISON_TABLES.md`
§13 and `10_RESEARCH_LIMITATIONS.md`.

---

## 13. What was not done

- No file was created, modified, overwritten or deleted outside this document.
- No experiment was run. No model was trained. No configuration was changed.
- No branch was switched, merged, reset or pushed. **No commit was made.**
- No artefact in §5 was touched; all checksums were computed read-only.
- `requirements.txt` was **not** corrected (item B7), because changing a
  dependency pin could change results and needs approval.
- The 30 untracked paths were **not** committed (item A1), because committing
  needs approval.
- `docs/reproducibility.md` and `docs/data_dictionary.md` were **not** edited,
  because they are tracked files and editing them changes committed
  documentation.

---

**Related documents.** `04_DATASET_AND_FEATURE_DICTIONARY.md` (what every file
and column is) · `03_FINAL_METHODOLOGY.md` (what each script does) ·
`06_INDEPENDENT_TEST_EVALUATION.md` (the reproduction gate in detail) ·
`10_RESEARCH_LIMITATIONS.md` (what cannot be reproduced and why) ·
`../FINAL_PROTOCOL_FREEZE.md` (the freeze record this guide extends).
