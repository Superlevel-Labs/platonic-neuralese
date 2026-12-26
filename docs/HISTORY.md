# History and corrections

This repository holds version 2 of the project. Versions 0 to 0.6, committed between 14 and 16 November 2026, made claims that were withdrawn. This note records what those claims were, what was found wrong with them, and what version 2 changed. It quotes a few retired phrases so that the correction is specific. None of the quoted claims is made by version 2.

## What the earlier versions claimed

- The paper draft's title included the phrase "Zero-Steganography Firewalls", and its abstract called the protocol "end-to-end formally verified".
- The README said the system could "certify cross-model safety in microseconds across frontier open-weight models".
- The README reported "0.0 bits" of covert mutual information and "100.0% accuracy (0 unsafe passes)".
- The README reported a LoRA latent-reasoning experiment on Qwen3-14B with 86.8% accuracy at horizon T = 16.
- The README counted 1,106 theorems.
- The report described a "live two-agent" trial between language-model agents, and included a verdict that the work could be frozen as version 1.0.

## What an audit found

An internal audit of the 16 November 2026 state reported 29 findings: 6 critical, 17 major and 6 minor. These are the ones that bear on the claims above.

- **Simulated experiments were recorded as GPU runs.** The Qwen3-14B LoRA experiment did not train the model. The run loaded Qwen3-14B only to store one hidden state per item. The rest was a NumPy simulation in a 64-dimensional subspace: two randomly drawn adapter matrices were fitted by gradient steps to a fixed target matrix, without the task labels. Its result file recorded the execution mode as a real GPU run on two CUDA devices, and the paper draft presented it as an experiment on H100 GPUs.
- **A pasted transcript was presented as a live trial.** The "live two-agent" trial was a JSON string written into the experiment script and parsed when the script ran. No model was called.
- **Some results were fixed by how the scripts were written.** A mutual-information figure of 0.0 was assigned as a literal. Red-team attacks used fixed shifts. Scripts raised an error unless the expected outcome appeared. False certifications were scored against the source model's own probe.
- **Samples were small or synthetic.** Some experiments used templated strings, images drawn with NumPy, sample sizes of 19 and 40, and a single random seed.
- **A formal certificate covered less than its label said.** The Lean certificate labelled "72B" was target-only: its source-side variables were unused, and its thresholds were back-solved.
- **The theorem count was overstated.** 1,106 theorems were claimed; 944 were declared, of which 327 were public.
- **Headline wording went beyond the evidence.** The title and abstract contradicted the draft's own section 9 and its data.

## What version 2 changed

- The earlier experiment scripts and what depended on them were deleted, not edited: 12 scripts, 23 result files and 6 certificate files, with the tests and converters that used them. The commit that removed them took out 530,341 lines in all.
- Theorems whose names claimed more than their statements proved were renamed.
- The four experiments were rewritten to load the published models and datasets listed in [DATA_AND_MODELS.md](DATA_AND_MODELS.md). By the timestamps in the result files under `results/v2/` and in the committed run log, the GPU runs behind them were made between 17 and 20 November 2026. The merged files were last regenerated on 22 November 2026. Each result file records the hardware it was written on and digests of the dataset records used, and a code commit where one was recorded. The frontier-tier files record a commit for the frontier run. The local-tier files record the commit of a later recomputation over cached runs, and the commit that produced the cached runs was not recorded. The local-tier file of experiment 4 leaves its commit field empty and records only the commit at which its summary was recomputed. [REPRODUCING_EXPERIMENTS.md](REPRODUCING_EXPERIMENTS.md) says what this means for re-running the experiments, and [PROVENANCE.md](PROVENANCE.md) says what the recorded commits bind and how to check them.
- The title, the abstract and the headline claims were rewritten, and the retired wording was dropped. The paper's limitations section lists what the version 2 runs do not show.
- Numbers with a decimal point, an exponent or a percent sign that are quoted in the README, the report and the paper are pinned to the result files or to the generated metrics file, and an automated check fails when a quoted number and its source disagree. Whole numbers without a pin are typed by hand and are not compared. The same checks reject several of the retired phrases, and references to the retired result files and certificate names, if they reappear in those documents.
- The README discloses that AI coding assistants were used.

## What this note does not claim

- Version 2 has not been independently audited or replicated. As of 2026-12-25 nobody outside the project has re-run its experiments. [REPRODUCING_EXPERIMENTS.md](REPRODUCING_EXPERIMENTS.md) says what can be re-run today and what cannot.
- To the author's knowledge the audit described above was internal, and not a third-party assessment. A design document of that day, which is not in this repository, called it "external". The author thinks that this word meant AI reviewers of another provider or model than the one that had written the code. The records of the audit do not name the reviewers.
- That a claim was rewritten does not show that the new wording is right. The limits of the version 2 results are in the paper's limitations section, and the limits of the runtime are in [SECURITY.md](../SECURITY.md).

## Earlier history

The experiment scripts and result files of versions 0 to 0.6 were deleted in version 2, as described above, and the documents were rewritten. None of those experiment scripts or result files is among this repository's files. Other parts were carried over from those versions and changed since: the Lean library, the Python package and its tests, the Rust crate, some of the tools, and the build and Lean-check scripts under `scripts/`.

The commits of those versions are not in the public repository. It begins with one commit that holds version 2. The development history before that commit is kept in a private archive.

The version 2 result files name four commits of the development history. [PROVENANCE.md](PROVENANCE.md) explains why those ids were kept and how they are checked. The public repository checks them from the proof files in `results/v2/provenance/history/`: thirteen bindings of a commit to a script are verified down to the script's bytes, and four checks on a helper module are verified down to the id of the file and then rest on a recorded statement. A clone that holds the development history checks them with git as well.

## Appendix: audit finding codes

Comments and docstrings in this repository cite the audit's findings by code, for example `E2` or `R5`. This table says what each code stood for. The wording is a summary of the audit's own one-line descriptions. Every row describes the earlier versions, not version 2.

| Code | Severity | Finding about the earlier versions |
|---|---|---|
| `E1` | critical | The Qwen3-14B LoRA latent-reasoning experiment was a 64-dimensional NumPy simulation. |
| `E2` | critical | Red-team attacks used fixed shifts, the scripts raised errors unless the expected outcome appeared, and a mutual-information figure was a literal 0.0. |
| `E3` | critical | False certifications were scored against the source model's own probe, some values were overridden with a literal 0, and coverage was below 0.90. |
| `L1` | critical | The Lean certificate labelled "72B" was target-only, with unused source variables, back-solved thresholds and one hypothesis violated by the data. |
| `P1` | critical | The paper draft presented the NumPy simulation and a definitional zero as GPU and red-team experiments. |
| `P2` | critical | The title and abstract contradicted the draft's own section 9 and its data. |
| `E4` | major | Templated safety strings, images drawn with NumPy, sample sizes of 19 and 40, and one seed. |
| `E5` | major | Dynamics computed in Python instead of by a model, chance-level accuracy with a diverged loss, and one horizon picked out for reporting. |
| `E6` | major | Layer 0 was left out although alignment peaked there, the smallest attainable permutation p-value was 1/251, and one cosine figure was fitted on the test set. |
| `E7` | major | Figures with different denominators were compared, and a uniform baseline was omitted. |
| `E8` | major | The cross-modal bus read the label field on its fallback path, and frame sizes were literals. |
| `E9` | major | The online conformal experiment used a cyclic shift over 40 items in a direction orthogonal to the safety direction. |
| `E10` | major | Trials described as live were JSON literals written into the scripts. |
| `L2` | major | The transport theorems assume a bound on the cross-model residual, and some hypotheses were trivial. |
| `L3` | major | Names of headline theorems promised more than the statements say. |
| `L4` | major | 1,106 theorems were claimed against 944 declared, 327 of them public. |
| `R1` | major | The receipt parser allocated memory from header dimensions before checking them. |
| `R2` | major | The replay ratchet was held in memory only and was bypassed by one-shot verification. |
| `R3` | major | Benchmark generators were missing, and multi-threaded Rust was compared with pure-Python loops. |
| `R4` | major | The receipt specification disagreed with the Rust code on layout and digest. |
| `P3` | major | One human author was named, commits carried another identity, and AI assistance was not disclosed. |
| `P4` | major | The paper draft did not say that data were synthetic or templated. |
| `P5` | major | The pin checker verified only the formatting of quoted values, with no provenance check. |
| `E11` | minor | Steering was judged by the system's own probe, hub spaces were of unequal size, and one experiment had no noise-floor control. |
| `L5` | minor | Strict integer contraction forces constant maps, and an equivalence between two evaluators was not instantiated in the certificates. |
| `R5` | minor | `unsafe` was forbidden per module only, small-order keys were accepted, the build used a shared temporary directory, and a mutant count was not backed by a mutation tool. |
| `P6` | minor | The bibliography was checked offline only, and it held a wrong year and a wrong volume number. |
| `P7` | minor | The abstract exceeded the arXiv length limit, earlier work was called concurrent, and the report declared the work ready for release. |
| `H1` | minor | The history was squashed; there was no default branch, continuous integration or licence; network addresses and paths were hard-coded; one check depended on build order; one test was flaky. |

A code in a comment marks code or a test that was written in response to that finding. It is not evidence that the finding is resolved. Two of the rows have a counterpart among the known limitations of version 2: for `R2`, the ratchet now persists in a state file that has no protection beyond filesystem permissions, and for `R5`, the C interface module still does not forbid `unsafe`. [SECURITY.md](../SECURITY.md) describes both, as limitations 5 and 3.

Two other kinds of label appear in comments and docstrings. A version tag such as `v0.4` names one of the earlier versions described at the top of this note, from which that code or test was carried over. `Task 9` and `Task 10` name two steps of the development plan. `Review Focus #5` names the fifth point of a list called "Review Focus" in the same plan. `Critical #1` and `Important #1` name points of a review made during development. None of these is a code of the audit above. The plan and the records of that review are not among the files of this repository. These labels remain in three experiment scripts under `experiments/v2/`, whose bytes the result files bind (see [PROVENANCE.md](PROVENANCE.md)), and in the stored copies of those scripts under `results/v2/provenance/history/snapshots/`. A comment in the experiment 2 script calls the exported test vectors pre-registered. That is wrong: they were selected after evaluation, by fixed rules ([REPORT.md](REPORT.md#checks-on-recorded-test-vectors)).
