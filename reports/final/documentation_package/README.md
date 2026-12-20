# Final Documentation Package — Index

**Date:** 2026-12-17
**Branch:** `research/smiles-bert-hybrid-pipeline-2026-12-16` (no switch, no merge, no push)
**Freeze ID:** `qk-tox-final-freeze-2026-12-17`
**Head commit at freeze:** `e47df3ff6b2f8708e1b3c2b8f8c2cc05843a9503`

This directory is the Phase 7 deliverable: the twelve documents required for a
university submission and a journal manuscript. Every number in every document
was read from a frozen artefact. No number was estimated, rounded by hand or
carried over from memory.

---

## The twelve documents

| # | File | What it is | Read it if you want |
|---|---|---|---|
| 1 | `01_SHORT_ACADEMIC_SUBMISSION_REPORT.md` | The ≤10-page submission report | The whole project in one sitting |
| 2 | `02_FULL_TECHNICAL_RESEARCH_REPORT.md` | The complete technical report | Every result with its method and its caveat |
| 3 | `03_FINAL_METHODOLOGY.md` | Dataset, splits, features, models, protocol | To re-implement the study |
| 4 | `04_DATASET_AND_FEATURE_DICTIONARY.md` | Every column, every feature, every file | To understand the data |
| 5 | `05_MODEL_COMPARISON_TABLES.md` | All model results, tagged by protocol | The numbers, in one place |
| 6 | `06_INDEPENDENT_TEST_EVALUATION.md` | The frozen test evaluation and its verification | To check the headline result |
| 7 | `07_NOVELTY_ANALYSIS.md` | Structurally unfamiliar molecules | The generalisation half of the question |
| 8 | `08_STATISTICAL_COMPARISON.md` | The 31 paired comparisons | To check whether differences are real |
| 9 | `09_REPRODUCIBILITY_GUIDE.md` | Environment, checksums, commands, order | To reproduce any number |
| 10 | `10_RESEARCH_LIMITATIONS.md` | What this work cannot claim | The honest boundaries |
| 11 | `11_MANUSCRIPT.md` | The research paper | The journal submission draft |
| 12 | `12_PRESENTATION.md` | Slide-by-slide defence material | The viva or supervisor meeting |

## The supporting documents (already written, in `reports/final/`)

| File | Phase | What it is |
|---|---|---|
| `FINAL_RESEARCH_GAP_ANALYSIS.md` | 1 | Every gap, classified A/B/C/D |
| `FINAL_EXPERIMENT_DECISION_MATRIX.md` | 3 | Ten candidate experiments, eight declined, two already done |
| `FINAL_SCIENTIFIC_EVALUATION.md` | 4 | The full evaluation, tagged by protocol |
| `FINAL_RESEARCH_NARRATIVE.md` | 5 | The strongest defensible story |
| `FINAL_PROTOCOL_FREEZE.md` | 6 | The freeze: checksums, manifests, environment |
| `FINAL_PUBLICATION_READINESS_ASSESSMENT.md` | 8 | The honest publication verdict |
| `FINAL_COMPLETION_FRAMEWORK.md` | 9 | The ten completion criteria and five statuses |
| `FINAL_PROJECT_COMPLETION_REPORT.md` | 10 | The closing report and the six answers |

## The five protocol tags

Every table in this package carries one of these tags. **Results from different
protocols are never placed in the same table**, and two numbers in different
tables must never be subtracted.

| Tag | Protocol | n | What it is |
|---|---|---:|---|
| **[PILOT]** | Historical pilot | 128–512 | Early exploration. Not evidence for any conclusion. |
| **[VAL]** | Validation partition | 869 | Training-side. Used for reporting only. |
| **[CV]** | Corrected fold-specific CV | 7,790 | Training-side estimate under the corrected protocol. |
| **[TEST]** | Independent frozen test set | 2,165 | **The only protocol that supports a conclusion.** |
| **[KERNEL]** | Kernel-track scaffold CV | 512 | A separate, smaller protocol on fingerprint features. |

## The one-sentence answer

> On a scaffold-split hERG benchmark of 10,824 molecules, quantum machine
> learning offers **no measurable predictive or generalisation benefit** over
> classical methods, at between 1.5× and 1,280× the training cost depending on
> which classical estimator is the reference — and the most interesting result
> in the project is that a quantum kernel which appeared to carry no molecular
> information was in fact broken by a two-line encoding choice.

**On the cost figure.** The earlier "2–4×" wording holds only against random
forest. Measured quantum-minimum-fit divided by classical-fit ranges from 1.48×
against random forest to 1,280× against logistic regression. See
`10_RESEARCH_LIMITATIONS.md` §8.1.

## Wording corrections pending in documents 01–09

Four statements in documents 01–09 are true under one reading and misleading
under another. They are catalogued in `10_RESEARCH_LIMITATIONS.md` §8 and are
**not yet corrected** — applying them is an approval-gated action.

| Document | Statement | Measured position |
|---|---|---|
| 01, 02 | Quantum costs "2–4×" the classical models | 1.5× to 1,280×, estimator-dependent (§8.1) |
| 08 | The quantum arm "never beats the best classical model on matched features" | On `anova_4d` the raw quantum point estimate is 0.001963 **higher**; the difference is inside the equivalence bound (§8.2) |
| Investigation text | The q4 `zz` row is "a kernel over four input features" | It reads **three** input bits; the rule is `qubits − 1` (§8.3) |
| 02, 05 | `projected_q10_r1_linear` and `r2` are "identical" | Identical on 18 discrimination metrics; Brier/log-loss differ by up to 2.29e-06 (§8.4) |

## What was not done

- No experiment was run. No model was trained. No configuration was changed.
- No branch was switched, merged, reset or pushed. No commit was made.
- No test label, test prediction or frozen artefact was touched.
- No existing file in `reports/final/` was modified or overwritten.
