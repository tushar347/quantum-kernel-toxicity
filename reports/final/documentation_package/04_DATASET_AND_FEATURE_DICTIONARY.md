# Dataset and Feature Dictionary

**Date:** 2026-12-17
**Branch:** `research/smiles-bert-hybrid-pipeline-2026-12-16` (no switch, no merge, no push)
**Freeze ID:** `qk-tox-final-freeze-2026-12-17`
**Head commit at freeze:** `e47df3ff6b2f8708e1b3c2b8f8c2cc05843a9503`

**Purpose.** Every column of every data file, every feature set, every
representation and every identifier convention used anywhere in this project,
with the measurement each one was read from. This document reports **no model
results**. It is the reference the other eleven documents point at when they
name a column or a feature.

**Reading rule.** Every table carries a protocol tag where a table is a result
table. This document contains no result tables, so it carries none. The tags
**[PILOT]**, **[VAL]**, **[CV]**, **[TEST]** and **[KERNEL]** are defined in
`02_FULL_TECHNICAL_RESEARCH_REPORT.md` §0.

**How to read the "measured from" column.** Every number in this document was
read from a file on disk in this session. Where a file could not be read, the
document says so rather than estimating.

---

## 1. The file inventory, with checksums

Every SHA-256 below was recomputed in this session from the bytes on disk.

| # | Path | Rows × cols | Bytes | SHA-256 |
|---:|---|---|---:|---|
| 1 | `data/raw/herg_karim.csv` | 13,445 × 3 | 871,628 | `554f5f6db861de0c887c72e267fa5124e732536d1268808eb5095fd7ffc106d8` |
| 2 | `data/processed/herg_karim.csv` | 10,824 × 7 | 1,675,272 | `33d946db181de43fb37cb0c6f64864684587c035b68ef32338e6ce3d5fc1f32c` |
| 3 | `data/processed/herg_karim_curation_log.csv` | 2,103 × 4 | 85,995 | `806b567977d0de95bb076ac3e40947e3395dbec2de60c46eb2e936100477dedb` |
| 4 | `data/splits/herg_karim_scaffold.json` | 5 partitions | 532,785 | `9445819e21204de914fad5252a6a5db8c6c0d83c17e29c455cbed6ce85335ba3` |
| 5 | `data/splits/herg_karim_clusters.csv` | 10,824 × 2 | 103,556 | `2637e0097e8733d29534f490da69bf0b3abbc5e06b17c49b8d708c33251470c2` |
| 6 | `…/features/hERG_Karim/feature_manifest.json` | — | 3,116 | `94ae51c3fec7afee275eb1c920620b24f3843ad6da565cd661679a1eed3dc1de` |
| 7 | `…/features/hERG_Karim/feature_generation_audit.txt` | — | 93,369 | `1bc103350f951a7c1eeca167a11f737852f8ee457dafa66002566b1ff026a925` |
| 8 | `…/features/hERG_Karim/rdkit_descriptors.csv` | 10,824 × 15 | 1,452,896 | `c46a599e638837e986da3f8cf3d1233c930b9d4c872bfa1158eaaba0777c34f0` |
| 9 | `…/features/hERG_Karim/ecfp4_2048.npz` | (10,824, 2,048) | 924,997 | `6dc033d330597db42b8af68f54ff1bd7eb6a035803ff605cf3eb51353bec000b` |
| 10 | `…/features/hERG_Karim/molecule_metadata.csv` | 10,824 × 13 | 5,510,635 | `a40ac83d38995c7f467d24a72702c803cc1e226c82503437cfcbcdb5b6bb20b1` |
| 11 | `…/features/hERG_Karim/chemprop_input.csv` | 10,824 × 5 | 2,869,224 | `43819cbeb24cc7b573541e6f8099da41e0dcc236c6d1295deb19cd8e547880ec` |
| 12 | `…/features/hERG_Karim/molformer_input.csv` | 10,824 × 4 | 2,262,923 | `50f83c0584803cd6ead538019d5aa2bfbdfd1fe12c58d51171236b9ab858491e` |

Files 2 and 4 are the **frozen pair**. The split file stores positional indices
into file 2, so the two are valid only together. `data/README.md` carries the
explicit warning: *never edit, reorder or regenerate them.*

**The git position.** `data/raw/*` and `data/processed/*` are git-ignored
(`.gitignore` excludes both, keeping only `.gitkeep`). Files 1–12 are therefore
**not in the repository**; they exist on this machine only. A clean checkout
must regenerate them with `scripts/01_download.py` → `02_curate.py` →
`03_make_splits.py` → `07_generate_features.py`, which is exactly why the
checksums above matter.

---

## 2. The raw table — `data/raw/herg_karim.csv`

The hERG-Karim benchmark as distributed by the TDC `herg_karim` adapter.
13,445 rows, three columns.

| Column | Type | Meaning |
|---|---|---|
| `Drug_ID` | int | Positional record index assigned by the TDC loader, 0…13,444. **Not a registry accession**, and not stable across dataset versions. Unique in the raw table (0 duplicate values, per the generation audit). |
| `Drug` | str | The SMILES as supplied by the source. May be a salt, a mixture or an unnormalised stereochemical form. |
| `Y` | int | The binary label. `1` = hERG blocker, `0` = non-blocker. Raw counts: 6,718 positives, 6,727 negatives. |

### 2.1 The IC50 rule cannot be verified

There is **no IC50 column, no activity value, no unit column and no assay
metadata** in this file. The rule commonly cited in the hERG literature —
"IC50 < 10 µM ⇒ blocker" — therefore **cannot be checked against anything in
this repository**. The labels are carried through the whole pipeline unchanged
and the rule is recorded as an open provenance question, not as a confirmed
property. This is gap-analysis item D7: it is unresolvable from the artefacts,
and no amount of re-derivation will change that.

### 2.2 Raw-table integrity, as measured

Read from `feature_generation_audit.txt`:

| Check | Value |
|---|---:|
| Raw rows | 13,445 |
| Raw missing values | 0 |
| Duplicate `Drug_ID` values | 0 |
| Duplicate original SMILES values | 0 |
| Valid standardised raw structures | 13,445 |
| Invalid or unstandardisable raw structures | **0** |
| Raw structures without an InChIKey | 0 |

---

## 3. The curated table — `data/processed/herg_karim.csv`

10,824 rows, one per retained molecule. This is the table every feature row, every
split index and every prediction row ultimately refers to.

| # | Column | dtype | Nulls | Unique | Meaning |
|---:|---|---|---:|---:|---|
| 1 | `orig_id` | int64 | 0 | 10,824 | The original `Drug_ID` of the retained raw record. Traces each curated row back to exactly one raw row. |
| 2 | `smiles` | object | 0 | 10,824 | The **standardised canonical SMILES**: normalised, largest-fragment (salt-stripped), uncharged, canonicalised. **This is the structure every feature is generated from.** |
| 3 | `inchikey` | object | 0 | 10,824 | Full InChIKey of the standardised structure. |
| 4 | `parent_key` | object | 0 | 10,824 | The **first block of the InChIKey** — parent identity, ignoring stereochemistry and protonation. The grouping key for duplicate collapse, the split unit and the row-order sort key. |
| 5 | `scaffold` | object | **17** | 5,784 | Bemis–Murcko scaffold SMILES. Empty for the 17 acyclic molecules. The grouping unit for the scaffold-disjoint splits. |
| 6 | `label` | int64 | 0 | 2 | The binary label, unchanged from the raw table. `1` = 5,342, `0` = 5,482. Positive rate **0.493533**. |
| 7 | `acyclic` | bool | 0 | 2 | `True` for the 17 molecules with no scaffold. Grouped as singletons in the splits. |

**Row 0, verbatim:** `orig_id` 13159, `smiles`
`CCNC(=O)C[C@@H]1N=C(c2ccc(Cl)cc2)c2cc(OC)ccc2-n2c(C)nnc21`, `parent_key`
`AAAQFGUYHFJNHI`, `label` 0, `acyclic` False.

**Row order is a contract, not a convention.** The order is
`pandas.groupby(sort=True)` on `parent_key`, which is independent of the label.
The split file's positional indices are valid only against this exact file, which
is why `data_sorting_manifest.json` records its hash.

### 3.1 The curation arithmetic

`scripts/02_curate.py`, summarised in
`results/publication_benchmark_v1/curation/DATA_CURATION_FLOW.csv` (8 stages).

| Stage | In | Out | Removed | What happens |
|---|---:|---:|---:|---|
| 1 raw records | 13,445 | 13,445 | 0 | The raw TDC table |
| 2 valid structures | 13,445 | 13,445 | 0 | SMILES parse, empty-molecule check, sanitisation |
| 3 standardised structures | 13,445 | 13,445 | 0 | Normalise, strip salts, uncharge, canonical SMILES, InChIKey. **No row removed — only its representation changes** |
| 4 duplicate audit | 13,445 | 13,445 | 0 | 2,103 parent-identity groups hold more than one raw record |
| 5 parent-identity collapse | 13,445 | **10,824** | **2,621** | Merge repeated parents; exclude conflicting parents |
| 6 label verification | 10,824 | 10,824 | 0 | 83 parent identities (202 raw records) carried both labels and were **excluded**, not arbitrarily resolved |
| 7 scaffold assignment | 10,824 | 10,824 | 0 | Bemis–Murcko; 5,784 distinct scaffolds; 17 acyclic |
| 8 feature generation | 10,824 | 10,824 | 0 | ECFP4, descriptors, metadata, manifests |

**The reconciliation:** 13,445 − 2,619 (merged) − 202 (label-conflict rows
excluded) = 10,824. The curation log below accounts for 4,641 raw records
touching 2,103 parent groups.

### 3.2 The curation log — `herg_karim_curation_log.csv`

2,103 rows × 4 columns. One row per parent-identity group that was merged or
dropped.

| Column | dtype | Meaning |
|---|---|---|
| `row` | object | **A parent-key string, not an integer row number.** e.g. `AAAQFGUYHFJNHI`. This is a common misreading; the column is named `row` but holds the InChIKey first block of the group. |
| `action` | object | `merge` or `drop`. |
| `reason` | object | `duplicate_parent` or `label_conflict`. |
| `n` | int64 | The number of raw records in that group. |

Grouped, the log reads exactly:

| action | reason | groups (`count`) | raw records (`sum`) |
|---|---|---:|---:|
| `drop` | `label_conflict` | 83 | 202 |
| `merge` | `duplicate_parent` | 2,020 | 4,439 |
| **total** | | **2,103** | **4,641** |

The `merge` rows describe 4,439 raw records collapsing into 2,020 curated rows,
i.e. 2,419 excess rows removed. The manifest records the same figure as
`raw_rows_merged: 2419` and `same_label_parent_groups_merged: 2020`. Both are
consistent.

### 3.3 Curation quality, as measured

| Check | Value |
|---|---:|
| Canonical duplicate groups (standardised SMILES) | 285 |
| Rows in those groups | 578 |
| Excess rows in those groups | 293 |
| Original-input canonical duplicate groups | 0 |
| Raw-to-curated canonical SMILES differences | **2** |
| Rows with stored-vs-recomputed InChIKey/parent-key discrepancy | **1** |

**The 2 structural differences are documented individually** in
`SMILES_BERT_DATA_AUDIT.json`, and neither was re-cleaned:

| Row | mol_id | What differs |
|---:|---|---|
| 355 | `herg_karim_000355` | Gold compound. Curated `CC[P](CC)(CC)=[Au][S][C@@H]1O[C@H](COC(C)=O)[C@@H](OC(C)=O)[C@H](OC(C)=O)[C@H]1OC(C)=O` vs RDKit `CCP(CC)(CC)=[Au]S[C@@H]1O[C@H](COC(C)=O)[C@@H](OC(C)=O)[C@H](OC(C)=O)[C@H]1OC(C)=O` |
| 3275 | `herg_karim_003275` | Polyene. Curated `COc1cc(C)c(\C=C/C(C)=C/C=C\C(C)=C\C(=O)O)c(C)c1C` vs RDKit `COc1cc(C)c(/C=C\C(C)=C\C=C/C(C)=C/C(=O)O)c(C)c1C` — an E/Z re-canonicalisation |

**The policy, quoted from the audit:** *"The curated SMILES is used as the model
input. RDKit is used to verify that the molecule parses, not to re-clean it."*
Of 10,824 structures checked: 10,822 unchanged, 2 reordered, **0 invalid**.

---

## 4. Identifiers and the identity chain

### 4.1 The molecule ID

```
<dataset>_<row_index:06d>
```

`row_index` is the row position in `data/processed/<dataset>.csv`. Examples:
`herg_karim_000000`, `herg_karim_000355`, `herg_karim_010823`. The ID is a
`numpy` `<U17` string in the `.npz` archives.

### 4.2 The identity chain

```
row_index → orig_id → smiles → inchikey → parent_key → scaffold → label → feature row
```

This chain is one-to-one and is verified at run time. The benchmark runners
abort if any cached feature array, descriptor table or QM table is not aligned to
the curated row order. The embedding manifest records
`alignment: {n_checked: 7790, n_problems: 0, aligned: true}` for the training
partition and `{n_checked: 2165, n_problems: 0, aligned: true}` for the test
partition.

### 4.3 Which InChIKey column means what

`molecule_metadata.csv` (10,824 × 13) carries five structure columns and four
identity columns. Measured disagreements against the curated `inchikey`:

| Comparison | Rows differing | What it means |
|---|---:|---|
| `input_inchikey` vs `inchikey` | **288** | The directly-canonicalised form of the raw input differs from the fully standardised form for 288 molecules — mostly protonation and salt handling. |
| `standardized_input_inchikey` vs `inchikey` | **2** | The two structural edge cases of §3.3. |
| `source_inchikey` vs `inchikey` | **1** | One stored-vs-recomputed discrepancy, matching the manifest's `identity_discrepancies` entry for `Drug_ID` 7233. |
| `original_smiles` vs `canonical_smiles` | **490** | Salts stripped, charges neutralised, stereochemistry re-canonicalised. |
| `input_canonical_smiles` vs `canonical_smiles` | **293** | Same cause as the 288 above, expressed as SMILES rather than InChIKey. |
| `standardized_input_smiles` vs `canonical_smiles` | **2** | The same two molecules. |

**Consequence for a reader.** The curated `smiles`/`inchikey` columns are
authoritative. The other four columns are preserved for provenance and must
never be substituted for them.

### 4.4 The three manifest-recorded identity discrepancies

`feature_manifest.json → identity_discrepancies` lists three `Drug_ID`s:

| `Drug_ID` | Differences recorded |
|---|---|
| 6430 | `raw_vs_curated_canonical_smiles` |
| 2826 | (same field, different detail) |
| 7233 | `stored_vs_recomputed_inchikey`, `stored_vs_recomputed_parent_key` |

---

## 5. The frozen splits — `data/splits/herg_karim_scaffold.json`

Top-level keys `scaffold_r0` … `scaffold_r4`. Each holds four arrays.

```json
{
  "scaffold_r0": {
    "train":        [3, 5, 6, 8, 9, ...],
    "val":          [0, 2, 4, 19, 24, ...],
    "test":         [1, 7, 11, 14, 17, ...],
    "test_novelty": [0.18918918918918914, 0.19444444444444442, ...]
  }
}
```

**The arrays hold positional indices into the curated CSV — not molecule IDs.**
`test_novelty` aligns **positionally with `test`** and holds one float per test
molecule. The first five r0 test novelty values are 0.18918918918918914,
0.19444444444444442, 0.6176470588235294, 0.3908045977011494,
0.25396825396825395.

### 5.1 Partition sizes

| Partition | train | val | test | Acyclic in train / val / test | Train positives |
|---|---:|---:|---:|---|---:|
| `scaffold_r0` | **7,790** | **869** | **2,165** | 11 / 1 / 5 | 3,861 |
| `scaffold_r1` | 7,791 | 867 | 2,166 | 12 / 1 / 4 | 3,809 |
| `scaffold_r2` | 7,792 | 867 | 2,165 | 13 / 2 / 2 | 3,814 |
| `scaffold_r3` | 7,790 | 869 | 2,165 | 13 / 0 / 4 | 3,888 |
| `scaffold_r4` | 7,756 | 863 | 2,205 | — | — |

**`scaffold_r0` is the primary partition.** Every frozen-test result in this
project is on r0. The other four exist for partition-stability checks and are
never mixed into an r0 table.

### 5.2 Disjointness, verified

`SMILES_BERT_DATA_AUDIT.json` records, for every partition:
`covers_every_row_once: true`; `train_validation_index_overlap: 0`;
`train_test_index_overlap: 0`; `validation_test_index_overlap: 0`;
`train_validation_scaffold_overlap: 0`; `train_test_scaffold_overlap: 0`;
`validation_test_scaffold_overlap: 0`.

The audit's own note explains the one subtlety: *"Acyclic molecules have an empty
Murcko scaffold and are treated as singleton groups, so the empty string is
excluded from the overlap counts."*

### 5.3 A second, unused grouping — `herg_karim_clusters.csv`

| Property | Value |
|---|---|
| Columns | `Unnamed: 0` (row index), `cluster` |
| Rows | 10,824 |
| Distinct clusters | **2,006** |
| Largest cluster | 218 |
| Median cluster size | 1.0 |
| Singleton clusters | 1,052 |

This is a **butina-style structural-cluster file, not a split**. Nothing in the
frozen protocol reads it. It is documented here because a reader who finds it
will otherwise assume it is a fifth split scheme. It is not, and its 2,006
clusters are not comparable to the 5,784 scaffolds or to the 1,182/1,186 test
scaffold groups.

---

## 6. The scaffold-group convention: 1,182 vs 1,186

Two different group counts appear for the same test partition, and the
difference is **not an error**. It is two conventions for the 5 acyclic
molecules in the r0 test set.

| Convention | Groups | Singletons | One-class multi-member | Qualifying for Wilcoxon |
|---|---:|---:|---:|---:|
| `sentinel_group_per_acyclic_molecule` (all 5 acyclic in one group) | **1,182** | 856 | 228 | **98** |
| `own_group_per_acyclic_molecule` (each acyclic its own group) | **1,186** | 861 | 227 | **98** |

| | |
|---|---|
| Acyclic molecules in the r0 test set | 5 |
| Labels of those 5 molecules | all `0` |
| `qualifying_group_sets_identical` | **true** |
| `qualifying_group_order_identical` | **true** |
| Maximum p-value difference between the two conventions | **0.0** |

**Why the qualifying sets are identical:** a group qualifies for the Wilcoxon
signed-rank test only if it has ≥2 members **and** both classes present. Every
acyclic molecule is label 0, so under either convention the acyclic groups fail
the both-classes filter. The choice of convention changes the reported sample
size and nothing else.

**Which number supports which claim:**
- **1,186** is the per-molecule scaffold-group count and is what
  `TEST_MANIFEST.json` records as `n_test_scaffold_groups`.
- **1,182** is the bootstrap's own resampling-unit count (`n_bootstrap_groups`).
- **98** is the number of groups that qualified for the group-aware Wilcoxon
  test. It is the number the "minimum 5 qualifying groups" gate is tested
  against.

The corrected statistics namespace reports all three separately. See
`08_STATISTICAL_COMPARISON.md` §6 for the defect that this corrected.

---

## 7. The feature sets

Three distinct feature regimes are used in this project. They are never mixed
inside one model.

| Regime | Dims | Used by | Protocol |
|---|---:|---|---|
| ECFP4 fingerprints | 2,048 | Fingerprint arm, kernel track | **[TEST]**, **[KERNEL]** |
| 14 RDKit 2D descriptors | 14 | Fingerprint arm (`descriptors`, `combined`) | **[TEST]** |
| 217 RDKit 2D descriptors + MACCS-167 | 217 / 167 / 2,265 | Archive / paper-replication only | not in the frozen test |
| SMILES-BERT CLS embeddings | 768 | SMILES-BERT classical arm | **[TEST]** |
| Reduced SMILES-BERT | 4 / 8 / 16 | SMILES-BERT classical + quantum arms | **[TEST]** |

### 7.1 ECFP4 — `ecfp4_2048.npz`

| Property | Value |
|---|---|
| Type | Morgan / ECFP4 |
| Radius | 2 |
| Bits | 2,048 |
| Chirality | **enabled** (`useChirality: true`) |
| Shape | (10,824, 2,048) |
| dtype | `uint8` |
| `.npz` keys | `fingerprints`, `mol_ids` |
| `mol_ids` dtype | `<U17` |
| Bits set per molecule | mean **55.34**, min 3, max 95 |
| Columns ever set | **2,048 of 2,048** (no dead column) |

ECFP4 is a circular fingerprint: for each atom it records the environment within
2 bonds, hashed into a 2,048-bit vector. Two molecules sharing substructures
share set bits, so the fingerprint behaves like a sparse structural-similarity
encoding — which is exactly why a Tanimoto kernel on it works.

### 7.2 The 14 RDKit 2D descriptors — `rdkit_descriptors.csv`

10,824 rows × 15 columns (`mol_id` plus the 14 descriptors). **No nulls.** All
values are `float64`. Ranges measured on the curated cohort:

| # | Descriptor | Min | Median | Max | What it measures |
|---:|---|---:|---:|---:|---|
| 1 | `MolWt` | 74.147 | 434.547 | 837.058 | Average molecular weight |
| 2 | `ExactMolWt` | 74.096 | 434.195 | 836.525 | Monoisotopic exact mass |
| 3 | `MolLogP` | −3.585 | 3.811 | 12.606 | Wildman–Crippen octanol/water partition coefficient |
| 4 | `TPSA` | 0.000 | 74.770 | 247.110 | Topological polar surface area |
| 5 | `NumHDonors` | 0 | 1 | 8 | Hydrogen-bond donor count |
| 6 | `NumHAcceptors` | 0 | 5 | 17 | Hydrogen-bond acceptor count |
| 7 | `NumRotatableBonds` | 0 | 6 | 22 | Rotatable bond count |
| 8 | `HeavyAtomCount` | 4 | 31 | 58 | Non-hydrogen atom count |
| 9 | `RingCount` | 0 | 4 | 9 | Total ring count |
| 10 | `NumAromaticRings` | 0 | 3 | 7 | Aromatic ring count |
| 11 | `NumAliphaticRings` | 0 | 1 | 9 | Aliphatic ring count |
| 12 | `FractionCSP3` | 0.000 | 0.381 | 1.000 | Fraction of sp³ carbons — a 3-dimensionality proxy |
| 13 | `NumHeteroatoms` | 0 | 8 | 17 | Heteroatom count |
| 14 | `FormalCharge` | 0 | 0 | 3 | Net formal charge |

This 14-descriptor set is what the fingerprint arm's `descriptors` and `combined`
representations use. It is **not** the 217-descriptor set of §7.3.

### 7.3 The 217-descriptor archive set — a different environment

`results/paper_replication/classical/features/herg_karim/rdkit_2026091_33d946db18/`

| Property | Value |
|---|---|
| Source | `data/processed/herg_karim.csv` (same SHA-256 `33d946db…`) |
| Row count | 10,824 |
| `rdkit_2d` shape / dtype | (10,824, **217**) / `float32` |
| Missing values | **20** |
| `maccs_167` shape / dtype | (10,824, 167) / `uint8` |
| `ecfp4_2048` shape / dtype | (10,824, 2,048) / `uint8` |
| `combined_ecfp4_rdkit_2d` | column-wise concatenation, **2,265** dims |
| Generation seconds | 171.214 |
| `software_versions` | python **3.11.9**, numpy **2.4.6**, pandas **3.1.0**, rdkit **2026.09.1** |

**This resolves a provenance question that must be stated explicitly.** The
directory name encodes `rdkit_2026091` while
`data/processed/features/hERG_Karim/feature_manifest.json` records rdkit
**2022.09.5**. Both are correct: they are two different environments producing
two different feature stores from the same curated CSV.

| Store | Environment | numpy | pandas | rdkit | Descriptors |
|---|---|---|---|---|---|
| `data/processed/features/hERG_Karim/` | `.venv` | 1.26.4 | 2.2.3 | **2022.09.5** | 14 |
| `results/paper_replication/…/rdkit_2026091_33d946db18/` | `.venv-rdkit2026` | 2.4.6 | 3.1.0 | **2026.09.1** | 217 |

**Citing rule.** A number derived from the 14-descriptor table is a `.venv` /
rdkit-2022.09.5 number. A number derived from the 217-descriptor archive is a
`.venv-rdkit2026` / rdkit-2026.09.1 number. They are never combined in one table,
and neither is used in the frozen test evaluation.

**The 217 descriptor names, in exact archive index order** (132 non-fragment
descriptors at indices 0–131, then 85 `fr_*` fragment descriptors at 132–216):

```
  0 MaxAbsEStateIndex          1 MaxEStateIndex
  2 MinAbsEStateIndex          3 MinEStateIndex
  4 qed                        5 SPS
  6 MolWt                      7 HeavyAtomMolWt
  8 ExactMolWt                 9 NumValenceElectrons
 10 NumRadicalElectrons       11 MaxPartialCharge
 12 MinPartialCharge          13 MaxAbsPartialCharge
 14 MinAbsPartialCharge       15 FpDensityMorgan1
 16 FpDensityMorgan2          17 FpDensityMorgan3
 18 BCUT2D_MWHI               19 BCUT2D_MWLOW
 20 BCUT2D_CHGHI              21 BCUT2D_CHGLO
 22 BCUT2D_LOGPHI             23 BCUT2D_LOGPLOW
 24 BCUT2D_MRHI               25 BCUT2D_MRLOW
 26 AvgIpc                    27 BalabanJ
 28 BertzCT                   29 Chi0
 30 Chi0n                     31 Chi0v
 32 Chi1                      33 Chi1n
 34 Chi1v                     35 Chi2n
 36 Chi2v                     37 Chi3n
 38 Chi3v                     39 Chi4n
 40 Chi4v                     41 HallKierAlpha
 42 Ipc                       43 Kappa1
 44 Kappa2                    45 Kappa3
 46 LabuteASA
 47–60  PEOE_VSA1..PEOE_VSA14   (stored order: 1, 10, 11, 12, 13, 14, 2, 3, 4, 5, 6, 7, 8, 9)
 61–70  SMR_VSA1..SMR_VSA10
 71–82  SlogP_VSA1..SlogP_VSA12
 83 TPSA
 84–94  EState_VSA1..EState_VSA11 (stored order: 1, 10, 11, 2, 3, 4, 5, 6, 7, 8, 9)
 95–104 VSA_EState1..VSA_EState10
105 FractionCSP3              106 HeavyAtomCount
107 NHOHCount                 108 NOCount
109 NumAliphaticCarbocycles   110 NumAliphaticHeterocycles
111 NumAliphaticRings         112 NumAmideBonds
113 NumAromaticCarbocycles    114 NumAromaticHeterocycles
115 NumAromaticRings          116 NumAtomStereoCenters
117 NumBridgeheadAtoms        118 NumHAcceptors
119 NumHDonors                120 NumHeteroatoms
121 NumHeterocycles           122 NumRotatableBonds
123 NumSaturatedCarbocycles   124 NumSaturatedHeterocycles
125 NumSaturatedRings         126 NumSpiroAtoms
127 NumUnspecifiedAtomStereoCenters
128 Phi                       129 RingCount
130 MolLogP                   131 MolMR
```

The 85 fragment descriptors at indices 132–216, in stored (alphabetical) order:

```
fr_Al_COO, fr_Al_OH, fr_Al_OH_noTert, fr_ArN, fr_Ar_COO, fr_Ar_N, fr_Ar_NH,
fr_Ar_OH, fr_COO, fr_COO2, fr_C_O, fr_C_O_noCOO, fr_C_S, fr_HOCCN, fr_Imine,
fr_NH0, fr_NH1, fr_NH2, fr_N_O, fr_Ndealkylation1, fr_Ndealkylation2,
fr_Nhpyrrole, fr_SH, fr_aldehyde, fr_alkyl_carbamate, fr_alkyl_halide,
fr_allylic_oxid, fr_amide, fr_amidine, fr_aniline, fr_aryl_methyl, fr_azide,
fr_azo, fr_barbitur, fr_benzene, fr_benzodiazepine, fr_bicyclic, fr_diazo,
fr_dihydropyridine, fr_epoxide, fr_ester, fr_ether, fr_furan, fr_guanido,
fr_halogen, fr_hdrzine, fr_hdrzone, fr_imidazole, fr_imide, fr_isocyan,
fr_isothiocyan, fr_ketone, fr_ketone_Topliss, fr_lactam, fr_lactone,
fr_methoxy, fr_morpholine, fr_nitrile, fr_nitro, fr_nitro_arom,
fr_nitro_arom_nonortho, fr_nitroso, fr_oxazole, fr_oxime,
fr_para_hydroxylation, fr_phenol, fr_phenol_noOrthoHbond, fr_phos_acid,
fr_phos_ester, fr_piperdine, fr_piperzine, fr_priamide, fr_prisulfonamd,
fr_pyridine, fr_quatN, fr_sulfide, fr_sulfonamd, fr_sulfone,
fr_term_acetylene, fr_tetrazole, fr_thiazole, fr_thiocyan, fr_thiophene,
fr_unbrch_alkane, fr_urea
```

**Note the stored ordering quirk.** The `PEOE_VSA` and `EState_VSA` families are
stored in RDKit's own lexicographic order (`1, 10, 11, 12, 13, 14, 2, 3, …`), not
numeric order. Any code indexing these by position must use the list above, not
a numerically-sorted list.

The archive's companion `molecule_metadata.csv` has a **different column set**
from the hERG-Karim one: `row_index, mol_id, orig_id, smiles, scaffold` (5
columns, no identity-chain columns).

### 7.4 The two seven-column QM sets

GFN2-xTB descriptors on a single RDKit **ETKDGv3** conformer. **Two different
seven-column sets exist and are not interchangeable.**

**Set A** — `qktox.qm_qrc.QM_FEATURE_COLUMNS`, what the QM-QRC model consumes:
`total_energy_hartree_per_heavy_atom`, `homo_ev`, `lumo_ev`,
`homo_lumo_gap_ev`, `molecular_dipole_debye`, `molecular_polarizability_au`,
`heavy_atom_count`.

**Set B** — what the xTB parser produces (`qktox.qm_descriptors.parse_xtb_output`):
`total_energy_hartree`, `total_energy_hartree_per_heavy_atom`, `homo_ev`,
`lumo_ev`, `homo_lumo_gap_ev`, `molecular_dipole_debye`,
`molecular_polarizability_au`.

Set A includes the structural `heavy_atom_count` and omits the raw total energy;
Set B is the opposite. The parser enforces `|LUMO − HOMO − gap| ≤ 0.02` and that
every value is finite.

| Descriptor | Units | What it measures |
|---|---|---|
| `total_energy_hartree` | Hartree | Total GFN2-xTB electronic energy of the optimised conformer |
| `total_energy_hartree_per_heavy_atom` | Hartree / heavy atom | The same energy normalised by heavy-atom count, removing most size dependence |
| `homo_ev` | eV | Highest occupied molecular orbital energy |
| `lumo_ev` | eV | Lowest unoccupied molecular orbital energy |
| `homo_lumo_gap_ev` | eV | The HOMO–LUMO gap — a frontier-orbital reactivity proxy |
| `molecular_dipole_debye` | Debye | Molecular dipole moment — overall charge separation |
| `molecular_polarizability_au` | a.u. | Molecular polarizability — how easily the electron cloud distorts |
| `heavy_atom_count` | count | Non-hydrogen atom count (structural, not an xTB output) |

**No QM descriptor appears in the frozen test evaluation.** The QM sets are part
of the repository's wider feature inventory, not of the SMILES-BERT or
fingerprint arms.

---

## 8. The SMILES-BERT encoder

One frozen encoder produces every embedding in the project.

| Property | Value |
|---|---|
| `model_id` | `DeepChem/ChemBERTa-100M-MLM` |
| `model_revision` | `f5c45f44d3061f0346888f5c09db17ec1146d29d` |
| `tokenizer_revision` | `f5c45f44d3061f0346888f5c09db17ec1146d29d` |
| Pooling | **cls** |
| Hidden size | 768 |
| `max_length` | 510 |
| Device | cpu |
| `frozen_encoder` | **true** |
| `gradient_enabled` | **false** |
| Licence | MIT, verified |
| Batch size | 32 |

### 8.1 The four candidates and the selection

All four were scored by **mean scaffold-grouped CV AUROC on training rows only**
(3 folds). `selection_used_validation: false`, `selection_used_test: false`.

| Candidate | Model | Revision | Pooling | Hidden | max_len | Licence | Mean AUROC | SD | Fold AUROCs | Embedding checksum |
|---|---|---|---|---:|---:|---|---:|---:|---|---|
| **chemberta_100m** | ChemBERTa-100M-MLM | `f5c45f44…` | **cls** | 768 | 510 | MIT, verified | 0.657185 | 0.045066 | 0.607612 / 0.668265 / 0.695676 | `5dfde257…10b9b` |
| chemberta_100m | ChemBERTa-100M-MLM | `f5c45f44…` | mean | 768 | 510 | MIT | 0.565902 | 0.067082 | 0.491922 / 0.622773 / 0.583010 | `6d9bfde5…c4471` |
| chemberta_77m | ChemBERTa-77M-MLM | `ed8a5374…` | cls | 384 | 512 | **undeclared, not verified** | 0.607953 | 0.032492 | 0.570920 / 0.631680 / 0.621258 | `80f61037…be506` |
| chemberta_77m | ChemBERTa-77M-MLM | `ed8a5374…` | mean | 384 | 512 | undeclared | **0.669118** | 0.029956 | 0.636295 / 0.676076 / 0.694983 | `9debf2c7…b8373` |

**The selected encoder is candidate 1 (ChemBERTa-100M, CLS pooling), at
0.657185 — not the highest mean AUROC.** The selection was made at pilot scale
on a licence-and-verifiability rule: the 77M checkpoint has an undeclared
licence, and a model whose licence cannot be verified cannot be redistributed in
a submission. This is recorded, not hidden. See `10_RESEARCH_LIMITATIONS.md`.

### 8.2 The full-cohort pooling re-check

`SMILES_BERT_FEATURE_ANALYSIS_full.json → pooling_comparison`:

| Pooling | Mean AUROC | SD | Fold AUROCs | Selected |
|---|---:|---:|---|---|
| cls | 0.720759 | 0.005728 | 0.717881 / 0.717041 / 0.727355 | **true** |
| mean | **0.743729** | 0.015535 | 0.728612 / 0.742924 / 0.759651 | false |

**At full scale, mean pooling measures higher.** `cls` is retained because it is
the pre-registered selection; changing it now would invalidate every stored
embedding and every recorded result. This is an inherited defect
(`pooling_not_reselected_at_full_scale`) carried into the freeze and disclosed.
See `10_RESEARCH_LIMITATIONS.md`.

### 8.3 The five rejected candidates

| Candidate | Why rejected |
|---|---|
| `uta-smile/SMILES-BERT` | Weights never released |
| `JuIm/SMILES_BERT` | No licence; 52,000-token English-derived vocabulary |
| `unikei/bert-base-smiles` | BigScience OpenRAIL-M use-restricted licence; 438 MB |
| `nepp1d0/Bert-pretrained-smilesBindingDB` | No model card, no licence, no corpus statement |
| `Shoriful025/chemical_structure_smiles_bert` | No weights; custom tokenizer not shipped |

### 8.4 The three embedding sets

| Partition | n | Positives | Batches | Elapsed (s) | `cache_digest` | `embedding_checksum` |
|---|---:|---:|---:|---:|---|---|
| train | 7,790 | 3,861 | 244 built, 0 reused | 446.158 | `a7ac04116ab43dbb` | `b905b039aa093176ed7335f3b3e61fe6d86ceda8247ff6f339a7f786333b8308` |
| validation | 869 | 440 | 0 built, 28 reused | 0.064 | `4c5175437f7600e6` | `3489fcce8b3e2c2488f247cbfad69442c304bb8ceb9ca1f099fc895bd35556d5` |
| test | 2,165 | — (not loaded) | 68 built, 0 reused | 110.574 | `9735ebc575427c88` | `5cf75a210f21e938e7fe7d620486353b489c4f67ab90eef50040e2a50486d4ca` |

The test manifest additionally records `train_id_overlap: 0`,
`validation_id_overlap: 0`, `test_labels_loaded: false`,
`test_novelty_loaded: false`, `test_fingerprints_loaded: false`,
`test_descriptors_loaded: false`, `protocol_frozen_at_utc:
2026-12-16T21:38:05.885459+00:00`, `alignment: {n_checked: 2165, n_problems: 0,
aligned: true}`.

**The embedding matrices are not committed.** They are regenerated
deterministically from the frozen SMILES, the frozen model revision and the
recorded pooling method.

---

## 9. The five reduced representations

`results/smiles_bert_hybrid/features/full_*_projection.json`. All five share
`random_state: 20261216`, `training_fold: "full_train"`, `n_train: 7790`,
`input_dim: 768`, `scale: true`, `metadata: {}`.

| Name | Method | Components | Selected indices | Explained variance | `angle_scale` | `angle_factor` |
|---|---|---:|---|---:|---:|---:|
| `full_pca_4d` | pca | 4 | none | 0.412449 | 1.570796 | 0.061639 |
| `full_pca_8d` | pca | 8 | none | 0.558571 | 1.570796 | 0.061639 |
| `full_pca_16d` | pca | 16 | none | 0.700343 | **null** | **1.0** |
| `full_anova_4d` | anova | 4 | `[117, 194, 394, 723]` | null | 1.570796 | 0.373001 |
| `full_anova_8d` | anova | 8 | `[117, 132, 194, 216, 330, 392, 394, 723]` | null | 1.570796 | 0.373001 |

### 9.1 Projection JSON keys

Every projection file carries exactly these keys:

```
method, n_components, scale, angle_scale, random_state, training_fold,
n_train, input_dim, reduced_dim, mean (768), scale_values (768), components,
explained_variance_ratio, selected_indices, f_scores, angle_factor, metadata
```

`mean` first three values: `[0.7036005391247047, -0.1307964322541569,
-0.040957434734135906]`. `scale_values` first three: `[1.0038339955396722,
0.7033004170903102, 0.5542027067311978]`. `components` is `n_components × 768`
for PCA and `null` for ANOVA; `selected_indices` and `f_scores` are `null` for
PCA.

### 9.2 The PCA-16 explained-variance ratios, per component

```
0.179529, 0.096339, 0.083417, 0.053164, 0.043573, 0.039010, 0.034622,
0.028918, 0.026120, 0.023276, 0.018839, 0.017680, 0.017342, 0.013444,
0.012976, 0.012096        (sum 0.700343)
```

**16 components retain 70.0 % of the embedding variance; 4 retain 41.2 %.** A
4-dimensional projection discards more than half the encoder's variance, which is
the mechanical reason the quantum arm's ceiling is where it is.

### 9.3 The ANOVA f-scores at the selected indices

| Representation | f-scores at the selected indices |
|---|---|
| `anova_4d` | 419.464404, 446.974348, 427.541696, 419.169681 |
| `anova_8d` | 419.464404, 411.406963, 446.974348, 393.503340, 371.209991, 370.484658, 427.541696, 419.169681 |

The `f_scores` arrays are 768 long. `anova_4d`'s first three entries are
`[11.295034417874843, 5.896722024605728, 15.237858858082562]` — i.e. the top
f-scores are roughly 30–80× the median.

**ANOVA is a supervised selection.** The indices were chosen using the training
labels, which is legitimate inside the training partition but is the reason the
corrected fold-specific CV (§11) matters.

### 9.4 The angle encoding, and one range violation

`SMILES_BERT_FEATURE_ANALYSIS_full.json` records the reduced training-side AUROC
and the angle range of each projection.

| Representation | `reduced_train_mean_auroc` | SD | Train angle min | Train angle max | Other-partition min | Other-partition max | Exceeds scale |
|---|---:|---:|---:|---:|---:|---:|---|
| `pca_4d` | 0.657342 | 0.018116 | −1.301659 | 1.570796 | −1.223814 | **1.649419** | **true** |
| `pca_8d` | 0.670499 | 0.010816 | −1.397245 | 1.570796 | −1.333540 | **1.649419** | **true** |
| `anova_4d` | 0.662748 | 0.016928 | −1.372704 | 1.570796 | −1.084014 | 1.271614 | false |
| `anova_8d` | 0.669129 | 0.012448 | −1.384486 | 1.570796 | −1.392755 | 1.551125 | false |
| `pca_16d` | 0.680913 | 0.007536 | — | — | — | — | — |

**Both PCA projections with an `angle_factor` produce angles outside
`[−π/2, π/2]` on held-out molecules** (max 1.649419 > 1.570796 = π/2). This is
recorded as `other_exceeds_scale: true`. It is a property of applying a
train-fitted scaling to out-of-sample rows, not a bug. `pca_16d` has no angles at
all (`angles: null`) because it is a classical comparison point only — it is
never fed to a circuit.

### 9.5 The `.npz` arrays

| File | Bytes | Arrays present |
|---|---:|---|
| `full_anova_4d.npz` | 560,086 | `train`, `validation`, **`train_angles`**, **`validation_angles`**, `train_mol_id`, `validation_mol_id`, `train_y`, `validation_y` |
| `full_anova_8d.npz` | 1,091,557 | as above |
| `full_pca_4d.npz` | 561,404 | as above |
| `full_pca_8d.npz` | 1,095,774 | as above |
| `full_pca_16d.npz` | 1,103,427 | as above **except the two `*_angles` arrays, which are absent** |

Shapes: `train` (7,790, d) `float64`; `validation` (869, d) `float64`;
`train_mol_id`/`validation_mol_id` `<U17`; `train_y`/`validation_y` `int8`.
Five matching `pilot_*.npz` files (91,824 / 176,645 / 178,139 / 92,005 /
177,283 bytes) hold the 512-molecule historical pilot and are never mixed with
the full-cohort arrays.

### 9.6 The visualisation projections — not evidence

| Projection | Settings | `has_transform` | CV AUROC of the 2-D projection |
|---|---|---|---:|
| `tsne` | perplexity 30, `random_state` 20261216, `n_iter` 1000, 7,790 rows | **false** | 0.640422 ± 0.012798 |
| `umap` | `n_neighbors` 15, `min_dist` 0.1 | true | 0.540814 ± 0.013155 |
| `tsne_pca_4d` | — | — | 0.634213 ± 0.009122 |

The audit's own caveat is quoted in full because it is a reporting rule:

> *"t-SNE and UMAP are visualisation tools. A picture that looks separated does
> not show that a model generalises… No model, pooling method or projection was
> selected on the basis of these plots, and no test data was used to make them."*

`t-SNE` has **no `transform`** — it cannot embed a new molecule. `UMAP` can, but
its 2-D projection's CV AUROC (0.541) is barely above chance.

---

## 10. The twelve quantum-kernel feature maps

`results/publication_benchmark_v1/quantum_kernel/`, protocol **[KERNEL]**:
sample_size 512, 5 folds, seed 42, `C ∈ {0.1, 1.0, 10.0, 100.0}`, five frozen
partitions.

| # | Feature map | Family | Qubits | `reps` | Entanglement | Rows in benchmark |
|---:|---|---|---:|---:|---|---:|
| 1 | `hamming_q4_r1_linear` | summation | 4 | 1 | linear | 20 |
| 2 | `hamming_q4_r2_linear` | summation | 4 | 2 | linear | 20 |
| 3 | `hamming_q4_r1_ring` | summation | 4 | 1 | ring | 20 |
| 4 | `angle_q4_r1_linear` | summation | 4 | 1 | linear | 20 |
| 5 | `angle_q4_r2_linear` | summation | 4 | 2 | linear | 20 |
| 6 | `zz_q4_r1_linear` | summation | 4 | 1 | linear | 20 |
| 7 | `hamming_q6_r1_linear` | summation | 6 | 1 | linear | 20 |
| 8 | `hamming_q8_r1_linear` | summation | 8 | 1 | linear | 20 |
| 9 | `projected_q8_r1_linear` | **projected** | 8 | 1 | linear | 20 |
| 10 | `projected_q10_r1_linear` | **projected** | 10 | 1 | linear | 20 |
| 11 | `projected_q12_r1_linear` | **projected** | 12 | 1 | linear | 20 |
| 12 | `projected_q10_r2_linear` | **projected** | 10 | 2 | linear | 20 |

Plus two classical kernels with 5 rows each: `classical_rbf`,
`classical_tanimoto`.

**Feature map 12 is a phantom configuration.** For a fidelity kernel, a unitary
applied after the encoding leaves every pairwise inner product unchanged:
`|⟨Wψ|Wψ′⟩|² = |⟨ψ|ψ′⟩|²`. `projected_q10_r1_linear` and `projected_q10_r2_linear`
therefore produce kernel matrices agreeing to 1.3e-15, and the stored benchmark
records them as 20 identical rows. See `QUANTUM_IMPLEMENTATION_INVESTIGATION.md`
§1.

**`zz` is doubly defective.** It reads only `qubits − 1` bits (3 of 4), and its
off-diagonal kernel mean is 0.7007–0.7346 — a near-saturated Gram matrix. Its
AUROC is 0.4904, below chance.

**The naming families, from `src/qktox/pennylane_kernel.py`:**
`FeatureMapName = Literal["hamming", "angle", "amplitude", "zz", "projected"]`.
`hamming`, `angle` and `zz` are **summation** maps: they collapse a 2,048-bit
fingerprint into 4–8 rotation angles, destroying almost all molecular
information. They are retained only for historical reproducibility. The default
is now `"projected"`.

---

## 11. Feature-column contracts for derived tables

### 11.1 The standard prediction file

`results/<dataset>/<split>/<model>.csv` — exactly three columns:

| Column | Meaning |
|---|---|
| `mol_id` | The molecule identifier, `<dataset>_<row_index:06d>` |
| `y_true` | The true binary label |
| `p_pred` | The predicted probability of class 1 (the blocker class) |

Final prediction files contain **test molecules only**. A `.json` sidecar holds
the chosen parameters, the number of tuning trials and the package versions.

### 11.2 The frozen-test prediction files

`final_test/TEST_PREDICTIONS_classical.csv` (10,288,268 bytes) and
`final_test/TEST_PREDICTIONS_quantum.csv` (6,365,081 bytes) share a **wider**
contract — eleven columns:

```
arm, representation, model, readout, seed, partition, mol_id, smiles,
scaffold, y_true, p_pred, predicted_label_fixed050
```

`readout` is empty for the classical arm. `predicted_label_fixed050` is the
decision at the fixed 0.50 threshold. The verification records
`stored_decision_column_is_p_ge_050: true` for every row.

### 11.3 The benchmark summary grains

| Table | Grain | Key columns |
|---|---|---|
| `candidate_fold_metrics.csv` | one row per (model, representation, candidate, split, fold) | `auroc`, `f1`, `precision`, `recall`, `macro_f1`, `mcc`, `auprc`, `brier_score`, `log_loss` |
| `candidate_summary.csv` | one row per (model, representation, candidate, split), mean ± SD over folds | as above plus `selected_by_cv` |
| `CLASSICAL_BENCHMARK_SUMMARY.csv` | one row per (model, representation, candidate, split) for the **selected** candidate | `mean_auroc`, `mean_f1`, `fold_count` |
| `oof_threshold_analysis.csv` | threshold sweep over training-side out-of-fold predictions | threshold, F1 at that threshold |

**`selected_by_cv` is a flag that matters.** Where it is `False` for every row,
the model family was **not** locked by CV and its numbers are a best-by-AUROC
exploration, not a selection. `gradient_boosting` is in that state (gap item
D11) and is not part of any primary comparison.

`CLASSICAL_BENCHMARK_SUMMARY.csv` is 23 rows × 14 columns:
`split, model, representation, candidate_index, parameters, mean_auroc,
mean_f1, mean_macro_f1, mean_auprc, mean_mcc, mean_brier_score, mean_log_loss,
mean_fit_seconds, fold_count`. Every row uses representation
`ecfp4_rdkit_2d_14` except the `class_prior` rows, which use `none`.

### 11.4 The `advanced_analysis_inputs.csv` grain

`results/reports/herg_karim/advanced_analysis_inputs.csv` — 76,958 rows × 11
columns:

```
experiment, split, evaluation_partition, model, mol_id, y_true, p_pred,
decision_threshold_from_validation, y_pred, structural_novelty, novelty_bin
```

| `experiment` | `split` | `evaluation_partition` | Rows |
|---|---|---|---:|
| full | scaffold_r0 | official_frozen_test | 15,155 |
| full | scaffold_r1 | official_frozen_test | 15,162 |
| full | scaffold_r2 | official_frozen_test | 15,155 |
| full | scaffold_r3 | official_frozen_test | 15,155 |
| full | scaffold_r4 | official_frozen_test | 15,435 |
| pilot | pilot_scaffold_r0 | pilot_holdout_within_frozen_train | 896 |

Seven models × 2,165 test molecules = 15,155 rows per partition. **This file is
the fingerprint arm's molecule-level prediction store** and is what makes a
cross-partition novelty check possible without any retraining.

### 11.5 The frozen-test result tables

| File | Shape | Grain |
|---|---|---|
| `TEST_METRICS.csv` | 36 × 49 | one row per (arm, representation, model, readout, seed) |
| `TEST_METRICS_fingerprint_arm_fixed050.csv` | 7 × 37 | one row per fingerprint-arm model, fixed 0.50 threshold |
| `TEST_CONFUSION_MATRICES.csv` | 36 rows | one row per model, TP/TN/FP/FN |
| `TEST_NOVELTY_STRATIFIED.csv` | 172 × 27 | one row per (model, novelty band) |
| `TEST_NOVELTY_BANDS_fingerprint_arm_fixed050.csv` | 21 × 9 | one row per (fingerprint model, band) |
| `TEST_NOVELTY_STRATIFIED_MANIFEST.json` | — | the novelty definition and its verification |
| `TEST_PAIRED_COMPARISONS_corrected.csv` | 31 × 67 | one row per paired comparison |
| `TEST_PAIRED_FAMILY_SUMMARY_corrected.csv` | 11 × 7 | one row per (family, classification) |

The 49 columns of `TEST_METRICS.csv`:

```
arm, feature_regime, representation, model, readout, seed, partition,
n_features, train_molecule_count, test_molecule_count, threshold_policy,
threshold, test_n, test_n_positive, test_n_negative, test_threshold,
test_accuracy, test_precision, test_recall, test_positive_f1, test_macro_f1,
test_balanced_accuracy, test_auroc, test_auprc, test_mcc, test_brier_score,
test_log_loss, test_confusion_matrix, oof_threshold, oof_threshold_metric,
oof_threshold_score, threshold_selected_on, test_oof_threshold_positive_f1,
test_oof_threshold_accuracy, test_oof_threshold_precision,
test_oof_threshold_recall, test_oof_threshold_balanced_accuracy,
test_oof_threshold_mcc, validation_auroc_recorded_protocol,
validation_partition, refit_reproduces_recorded_validation,
max_abs_validation_deviation, qubits, layers, encoding, projections_per_qubit,
learning_rate, epochs_completed, best_epoch
```

**The last twelve columns are quantum-only** (`qubits` … `best_epoch`) and are
empty on every classical row. **Columns 28–37 are the secondary
training-side-OOF-threshold metrics**, which exist so the primary fixed-0.50
numbers and the threshold-tuned numbers are never confused.

---

## 12. Manifests and checksums

| File | Purpose |
|---|---|
| `data/raw/MANIFEST.json` | Source checksums and package versions at download time |
| `…/features/hERG_Karim/feature_manifest.json` | Feature provenance: input checksums, versions, the 14 descriptor names, split counts, curation accounting, identity discrepancies |
| `…/features/hERG_Karim/feature_generation_audit.txt` | The human-readable generation audit: invalid structures, canonical duplicates, curation merges and conflicts, identity discrepancies, input checksums, split counts |
| `results/publication_benchmark_v1/curation/data_sorting_manifest.json` | The row-order contract: the SHA-256 of the curated CSV the positional split indices refer to |
| `results/publication_benchmark_v1/manifests/REPRODUCIBILITY_MANIFEST.json` | Software versions, input checksums and output checksums for the publication benchmark |
| `results/publication_benchmark_v1/statistics/MODEL_SELECTION_LOCK.json` | The model-selection decision, written **before** any test label was read |
| `results/smiles_bert_hybrid/SMILES_BERT_DATA_AUDIT.json` | Dataset, structure and split audit for the SMILES-BERT track |
| `results/smiles_bert_hybrid/SMILES_BERT_MODEL_SELECTION.json` | The four encoder candidates, the runtime pilot, the rejected candidates |
| `results/smiles_bert_hybrid/SMILES_BERT_EMBEDDING_MANIFEST_full.json` | The three embedding sets with digests and checksums |
| `results/smiles_bert_hybrid/SMILES_BERT_FEATURE_ANALYSIS_full.json` | Reduced-representation AUROC, angle ranges, pooling comparison, visualisation projections |
| `results/smiles_bert_hybrid/SMILES_BERT_RUN_MANIFEST_full.json` | The full-cohort run: encoder, configurations, per-run records, statistical summary, budget review |
| `results/smiles_bert_hybrid/final_test/TEST_MANIFEST.json` | The frozen-test manifest: 32 keys, `n_test_scaffold_groups: 1186` |
| `results/smiles_bert_hybrid/final_test/TEST_EMBEDDING_MANIFEST.json` | The test-embedding provenance, alignment and the load-flag record |
| `results/smiles_bert_hybrid/final_test/TEST_NOVELTY_STRATIFIED_MANIFEST.json` | The novelty definition, band edges, and the recomputation verification |
| `results/smiles_bert_hybrid/frozen_test_protocol/FROZEN_TEST_PROTOCOL.json` | The protocol as frozen, before the test partition was opened |

### 12.1 The `feature_manifest.json` keys, in full

```
canonical_duplicate_excess_rows   293
canonical_duplicate_groups        285
canonical_duplicate_rows          578
curated_dataset_row_count         10824
curated_file                      data/processed/herg_karim.csv
curation {
  conflicting_parent_groups_excluded      83
  raw_rows_excluded_for_invalid_structures 0
  raw_rows_excluded_for_label_conflicts  202
  raw_rows_merged                        2419
  same_label_parent_groups_merged        2020
}
dataset                           hERG_Karim
dataset_key                       herg_karim
descriptor_names                  [the 14]
feature_molecule_count            10824
feature_structure_source          "frozen curated processed SMILES; raw originals
                                   and original-standardized identities are also
                                   preserved"
fingerprint { dtype uint8, n_bits 2048, npz_keys ["fingerprints","mol_ids"],
              radius 2, type "Morgan/ECFP4", use_chirality true }
generated_at_utc                  2026-12-13T21:50:20.484239+00:00
identity_discrepancies            [3 entries]
input_sha256 {
  curated_dataset  33d946db…
  curation_log     806b5679…
  feature_config   1162fb1718c539dcdad0cea3b098a4c6a206f43e8490cba7dd0abd0be3d6801d
  frozen_splits    9445819e…
  raw_dataset      554f5f6d…
}
invalid_raw_structures            0
original_canonical_duplicate_excess_rows  0
original_canonical_duplicate_groups       0
original_canonical_duplicate_rows         0
raw_structures_without_inchikey   0
source_dataset_row_count          13445
source_file                       data/raw/herg_karim.csv
split_counts { r0 7790/869/2165; r1 7791/867/2166; r2 7792/867/2165;
               r3 7790/869/2165; r4 7756/863/2205 }
valid_raw_structures              13445
versions { numpy 1.26.4, pandas 2.2.3, python 3.11.9, rdkit 2022.09.5 }
```

**`versions.rdkit: 2022.09.5` is the functional version.** In `.venv`,
`importlib.metadata.version('rdkit')` reports 2026.9.1 while `rdkit.__version__`
and `rdkit.rdBase.rdkitVersion` both report 2022.09.5. The manifest records the
functional value. See `09_REPRODUCIBILITY_GUIDE.md` §2.1.

---

## 13. Secondary datasets

| File | Rows | Notes |
|---|---:|---|
| `data/processed/herg.csv` | 553 | The external hERG cohort. **Not independent** — 74.68 % parent-or-exact overlap with the benchmark; 87.34 % overlap at some level; 82 label conflicts among 483 overlapping molecules (16.98 %). 67–93 of these molecules sit inside each partition's frozen test set. |
| `data/processed/dili.csv` | 474 | The secondary DILI dataset. Not used in any result in this package. |
| `data/processed/herg_curation_log.csv` | — | Curation decisions for `herg.csv`. |
| `data/processed/dili_curation_log.csv` | — | Curation decisions for `dili.csv`. |

**No result in this documentation package uses the external set.** The overlap
audit is complete; stratified scoring was deferred as gap item C5. An
unstratified external score would mostly re-score the test set, and that would
not be external validation.

---

## 14. What was not done

- No file was created, modified, overwritten or deleted outside this document.
- No experiment was run. No model was trained. No configuration was changed.
- No branch was switched, merged, reset or pushed. No commit was made.
- No test label, test prediction or frozen artefact was touched.
- All checksums were computed read-only from the bytes on disk.
- No existing file in `reports/final/` was modified.
- The 217-descriptor archive was read but **not** used to produce any number in
  this package; it is documented because a reader will find it.

---

**Related documents.** `03_FINAL_METHODOLOGY.md` (how these features are used) ·
`05_MODEL_COMPARISON_TABLES.md` (the results) ·
`09_REPRODUCIBILITY_GUIDE.md` (how to regenerate every file above) ·
`10_RESEARCH_LIMITATIONS.md` (what these features cannot support).
