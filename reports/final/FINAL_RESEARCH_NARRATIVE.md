# The Research Narrative

**Date:** 2026-12-17
**Branch:** `research/smiles-bert-hybrid-pipeline-2026-12-16` (no switch, no merge, no push)
**Scope:** Phase 5 of the master audit — the strongest honest narrative for the
research question, written so that it can be defended line by line against the
stored evidence.

**The question.**

> Do quantum machine-learning approaches offer a meaningful predictive or
> generalisation benefit over classical machine-learning methods for hERG
> potassium-channel blocking prediction, especially on structurally unfamiliar
> molecules?

**The answer this project can defend.**

> **No.** On a scaffold-split hERG benchmark of 10,824 molecules, a 4-qubit
> variational circuit and a 4-qubit fidelity kernel do not outperform classical
> methods on matched features, do not generalise better to structurally
> unfamiliar molecules, and cost more to train. The one place where the quantum
> arm looked competitive — a fidelity kernel matching the classical kernels at
> +0.0064 AUROC — exists only because a summation-encoding defect was found and
> corrected, and even then the margin sits inside the measurement's own noise.
> The contribution is a well-evidenced negative result with a documented
> encoding defect and a corrected, reproducible pipeline.

A negative result is an acceptable outcome here, and this one is unusually
well-supported: it is pre-registered, it is measured on a held-out test set that
was never used for any decision, it is reproduced to 1.11e-16, and it is
accompanied by a positive methodological finding that is genuinely useful to
anyone building quantum kernels on molecular fingerprints.

---

## 1. Why hERG matters

Blockade of the hERG potassium channel (Kv11.1) is the single most common
cause of drug-induced cardiotoxicity and of post-marketing drug withdrawal. The
channel's pore is unusually promiscuous — it binds a wide range of structurally
diverse lipophilic amines — which is exactly why it is hard to predict and why
it is worth predicting. A model that can flag a hERG liability early saves a
programme years of work, and a model that silently fails on chemistry the
training set never saw is worse than no model at all.

This is the framing that makes the *generalisation* half of the question matter
more than the *predictive* half. Anyone can fit hERG on a random split; the
useful question is whether the model survives contact with new scaffolds.

## 2. Why scaffold generalisation is the right test

A random split measures memorisation. Molecules sharing a Bemis-Murcko
scaffold share a core, and analogues in a medicinal chemistry series differ by
small substituents — so a random split leaks the answer through the scaffold.

This project splits on scaffold groups, so every test molecule's core is
unseen in training. It also groups every cross-validation fold, every bootstrap
resample and every statistical test on scaffold groups rather than molecules,
because molecules within a group are not independent observations. That single
discipline is what makes the group-aware statistical column (§7) the honest one,
and it is why the repository's most important correction was to report **98
qualifying scaffold groups** where the original artefact reported 1,182.

## 3. Why fingerprints are strong here

ECFP4 (Morgan radius 2, 2,048 bits) encodes circular substructures. hERG
binding is largely a matter of specific substructures — a basic amine at the
right distance from an aromatic system, a particular linker geometry — so a
substructure fingerprint is close to a purpose-built representation for this
endpoint. Combined with 14 RDKit 2D descriptors it reaches **0.866 AUROC** on
the held-out test set.

That is not a coincidence and it is not a ceiling: it is what the endpoint's
pharmacophore looks like. Any alternative representation has to beat a
representation that already encodes the right chemistry.

## 4. Why SMILES-BERT was investigated

ChemBERTa is trained on SMILES strings with a masked-language objective, so in
principle it can learn representations that a hand-designed fingerprint cannot:
stereochemistry, tautomer context, functional-group relationships that circular
substructures fragment. The hypothesis was reasonable and it is worth testing
properly.

The test was done properly. The encoder was selected on training-side
scaffold-grouped CV only (`SMILES_BERT_MODEL_SELECTION.json`:
`selection_used_validation: false`, `selection_used_test: false`). Four
candidates were compared — ChemBERTa-100M CLS, ChemBERTa-100M mean,
ChemBERTa-77M CLS, ChemBERTa-77M mean. ChemBERTa-100M CLS won at 0.6572 ± 0.0451
against 0.5659 ± 0.0671 for the same model's mean pooling.

**The hypothesis did not survive.** On the held-out test set the best
SMILES-BERT model reaches **0.786** against the fingerprint arm's **0.866** — a
0.080 gap that survives Holm correction and the group-aware test. A frozen
pretrained SMILES encoder, on this endpoint, does not beat a substructure
fingerprint.

That is itself a useful result: it says that for hERG, the chemistry that
matters is already captured by circular substructures, and a general-purpose
molecular language model adds nothing on top of it — at least without
fine-tuning, which was never done and would be a different experiment.

## 5. Why quantum was investigated

A 4-qubit circuit can hold 16 amplitudes. A 768-dimensional embedding cannot be
fed to it directly, so the quantum arm necessarily operates on a reduced
representation — 4 or 8 ANOVA-selected or PCA-projected dimensions. The
question was whether a quantum feature map on those few dimensions can extract
something a classical model on the same dimensions cannot.

The reason to ask is specific, not fashionable: a fidelity kernel
`K(x,x') = |<ψ(x)|ψ(x')>|²` is a genuinely different similarity measure from
Tanimoto or an RBF kernel, and if the quantum state encodes molecular structure
faithfully, the kernel could in principle capture a similarity that no classical
kernel expresses.

**Two things happened, and they need to be told in order.**

### 5.1 The encoding was broken, and finding that was the real work

The original feature map summed the input features belonging to each qubit into
a single rotation angle. On a 2,048-bit fingerprint over 8 qubits that collapses
2,048 binary values into 8 rotation angles, and the only surviving information
is *how many* bits are set in each block, not *which* bits.

Measured consequence: the kernel's correlation with Tanimoto similarity was
**0.043**, against 0.918 for the corrected projected map. The kernel was not
carrying molecular information at all. Two molecules differing in a single bit
position produced a fidelity of 1.0 to floating-point noise.

The `zz` map was worse than a summation map: its entangling layer reads exactly
`qubits − 1` of the 2,048 input bits and discards the other 2,041 before the
circuit sees them.

The corrected `projected` map puts a random projection of the full fingerprint
into the amplitude register instead of an angle, so every input bit carries its
own weight and every bit position changes the state. The default was changed
from `hamming` to `projected`; the summation maps were retained so the
historical benchmark rows stay reproducible.

**This is a genuine contribution and it is not a quantum result.** It is a
quantum-kernel-engineering result: the difference between a quantum kernel that
works and one that silently carries no information was a two-line encoding
choice, and it was invisible until the kernel was compared against Tanimoto.
Anyone building a quantum kernel on molecular fingerprints should run that
diagnostic before trusting anything else.

### 5.2 After the correction, the kernel is competitive — and that is not an advantage

With the corrected map, on the kernel track's 512-molecule protocol, the best
quantum map beats the best classical kernel on **all five splits**, by a mean of
**+0.0064 AUROC**.

Three facts stop that from being a quantum advantage:

1. **The margin is inside the noise.** The same map at the same `C` moves from
   0.7008 to 0.7290 across splits — a 0.028 range, four times the mean margin.
2. **The tuning effort was asymmetric.** The quantum rows got four `C` values;
   the classical rows got one.
3. **It is a 512-molecule subsample**, not the 2,165-molecule held-out test set
   on which the headline comparison is made.

The honest statement: a correctly encoded quantum fidelity kernel can be
competitive with classical kernels on this problem. It is not better.

### 5.3 The VQC, on the full cohort, is not competitive

On the 2,165-molecule test set with matched 4-dimensional features:

| | Test AUROC |
|---|---:|
| Classical `anova_4d` best (mlp) | 0.686826 |
| Quantum `anova_4d` best (sigmoid, s20261203) | 0.688789 |
| Difference | **+0.001963** |

The pre-registered primary comparison is `anova_4d` logistic_regression against
`anova_4d` sigmoid s20261203: difference −0.00325, DeLong Holm p = 0.05784 (not
significant), group-aware p = 0.92291 (not significant), inside the |d| < 0.01
equivalence bound. **Practically equivalent, and the group-aware test cannot
separate them at all.**

Against the strongest arm in the study — the fingerprint arm — the quantum arm
trails by 0.177.

### 5.4 A second quantum defect, and a second correction

The VQC's sigmoid readout collapses to the base rate when the encoding gives
each qubit a single random projection: the loss floors at ln(2) for every
learning rate and qubit count, because all molecules map to nearly the same
state. Four projections per qubit (`multi_projected`) raises the logit standard
deviation 18-fold, drops the loss below ln(2), and moves the AUROC from chance
to 0.634. An overlap readout — comparing against reference states rather than
measuring an observable — recovers the similarity structure that a PauliZ
readout destroys (Tanimoto correlation −0.006 for the observable readout against
+0.828 for the state fidelity).

Both corrections were made **before** the frozen test protocol was written, and
the frozen protocol records the inherited defects it could not fix
(`projection_seed_not_wired_to_run_seed`, `reference_states_prepared_with_untrained_theta`,
`pooling_not_reselected_at_full_scale`) rather than hiding them.

## 6. What the experiments demonstrate

1. **A strong, reproducible classical baseline.** 0.866 AUROC on 2,165 held-out
   molecules, with a fixed threshold, a reproduction gate at 1.11e-16, and five
   scaffold partitions showing a 0.012 stability range for random forest.
2. **A pre-registered null on matched features.** The quantum VQC and the
   classical model on the same 4 dimensions are practically equivalent, and the
   scaffold-group-aware test cannot distinguish them.
3. **A quantum kernel that is competitive once correctly encoded**, and the
   diagnostic that tells you whether your encoding is working.
4. **A leakage defect that was real, measured and harmless to the conclusion.**
   Fitting PCA/ANOVA outside the CV folds made the recorded numbers optimistic
   by up to 0.0078 AUROC; correcting it changed no selection on any of five
   representations.
5. **A novelty finding that is large, universal and honestly bounded.** Every
   arm degrades on unfamiliar molecules; 35 of 35 fingerprint model × partition
   cells show positive degradation; the difference-in-differences between arms
   is 0 resolvable out of 13.

## 7. What the experiments do not demonstrate

1. **No quantum advantage.** Not on any protocol, not in any sense.
2. **No claim that quantum generalises better to unfamiliar chemistry.** The
   quantum arm degrades *least* in absolute terms (median 0.0443 against the
   fingerprint arm's 0.1182) — but only because it starts from 0.6995 on
   familiar molecules against the fingerprint arm's 0.8838. **It is worse in
   both bands.** This is the most misreadable number in the repository and every
   document must present the degradation column next to the base column.
3. **No hardware quantum result.** Every circuit ran on a classical simulator.
4. **No fine-tuned-encoder result.** The ChemBERTa is frozen throughout.
5. **No external validation.** The external set is 74.68% overlapping with the
   benchmark; only the overlap audit is complete.
6. **No potency claim.** The label is binary and its IC50 threshold cannot be
   re-derived from the repository.
7. **No resolution in the novel band.** 291 molecules, CI widths 0.127–0.175.
   Differences smaller than about 0.15 AUROC are not resolvable there.

## 8. The genuine contribution

Stated as plainly as possible, in three parts:

**First — a rigorous negative result.** Quantum machine learning offers no
measurable predictive or generalisation benefit over classical methods for hERG
blockade prediction on this benchmark, at 2–4× the training cost. The result is
pre-registered, measured on a never-touched test set, reproduced to machine
precision, and reported with the scaffold-group-aware statistic that the
benchmark's own design demands. Negative results of this quality are rare in
the quantum ML literature, where the incentive runs the other way.

**Second — a transferable engineering finding.** The difference between a
quantum fidelity kernel that carries molecular information and one that carries
none was a two-line encoding choice — summing features into an angle rather than
projecting them into an amplitude. The failure is silent: the kernel is a valid
PSD matrix, the SVM trains, the AUROC comes back near chance, and nothing says
"your encoding discarded 2,048 of 2,048 bits." The kernel-versus-Tanimoto
correlation diagnostic (0.043 broken, 0.918 fixed) is the cheapest possible test
and it should be run before anything else is trusted. The `zz` map's behaviour —
reading 7 of 2,048 bits — is a sharper version of the same lesson.

**Third — a protocol-discipline result.** Fitting the dimensionality reduction
outside the cross-validation folds was a genuine leak, worth up to 0.0078 AUROC.
Correcting it changed no model selection. The lesson is not that leakage does not
matter; it is that leakage's *cost* depends on how close the candidates are, and
that the honest thing is to measure the correction rather than to assert either
direction. The repository measures it, publishes both sets of numbers, and
records that no selection moved.

## 9. Why this is not a weaker paper than a positive one

The strongest version of this work is not "we tried quantum and it did not
work." That would be unpublishable and uninteresting.

The strongest version is:

> We built a hERG benchmark that is hard to game — scaffold-split, scaffold-
> grouped in every resample, pre-registered, with a reproduction gate. We found
> that a quantum kernel's apparent failure was an encoding defect, fixed it, and
> showed the corrected kernel becomes competitive with classical kernels. We
> then showed, on a held-out test set the quantum arm never influenced, that
> competitiveness is not superiority: on matched features the quantum and
> classical models are practically equivalent, the scaffold-group-aware test
> cannot separate them, and every model degrades on unfamiliar chemistry. We
> report the degradation with the base rates attached, because the quantum arm's
> smaller drop is an artefact of starting lower, not evidence of robustness.

That is a paper a methods reader can use, because the encoding diagnostic
transfers to their problem and the negative result is trustworthy enough to
build on.

## 10. The sentence to remember

**A correctly encoded quantum kernel on hERG fingerprints is competitive with
classical kernels and no better; the interesting part was finding out that the
encoding, not the quantum mechanics, was what was broken.**

---

## 11. What was not done

- No file was created, modified, overwritten or deleted outside this document.
- No experiment was run. No model was trained. No configuration was changed.
- No branch was switched, merged, reset or pushed. No commit was made.

---
