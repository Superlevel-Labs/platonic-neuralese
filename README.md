# Platonic Neuralese

Research code, proofs and experiments on one question: what can a small check guarantee when a language model receives another model's hidden-state vector instead of text?

> [!IMPORTANT]
> **Research prototype, version 2.0.0.** The cryptographic code (SHA-2 and Ed25519) was written for this project, with AI assistance, and has not been independently audited. Do not use this code to protect anything of value. See [SECURITY.md](SECURITY.md) and [section 8 of the receipt specification](docs/PCR_SPEC.md#8-known-limitations).

## The problem

Language models usually hand work to each other as text. They could hand over a hidden state instead: a vector of a few thousand numbers, read from inside the network. People can read text, but not such a vector. Two things can then go wrong. The two models use different internal coordinates, so a vector that looks safe in the receiver's coordinates need not have been safe in the sender's. And the vector has more room than the receiver uses, so a message can be hidden in it.

## What is here, and how much to believe

This project puts a small check, called the *gate*, in front of the receiver. The gate passes a short, rounded version of the vector on, or holds the vector back so that text can be sent instead. Vectors are rounded to integers first, so the gate's arithmetic is exact. The repository contains:

- **Proofs.** [`Platonic/`](Platonic) is a library for Lean 4, a program that checks proofs. It proves what a pass implies, under stated assumptions.
- **Experiments.** [`experiments/v2/`](experiments/v2) holds four experiment scripts, which ran on 12 open-weight models, and a fifth that has no results yet: it repeats one task of the fourth with a stricter split. [`results/v2/`](results/v2) holds the result files.
- **A verifier.** [`runtime/`](runtime) holds a Rust program that checks signed records of gate decisions, called *receipts*. [`python/platonic/`](python/platonic) is a Python package that runs the gate, signs receipts and calls the verifier. You can [try both in five minutes](#run-it-in-five-minutes).
- **A paper.** [`paper/`](paper) holds its LaTeX source. The repository itself holds no compiled PDF: one is attached to the release, and check 11 [below](#full-verification) writes one to `paper/build/`.

**How much to believe.** The proofs rest on an assumption that the gate cannot test. They cover neither the Rust code nor what a language model does. The measurements are mixed, and nobody outside the project has re-run the GPU experiments.

With the last of its [three tests](#how-the-gate-works) alone, the gate passed at best about half of the dataset items labelled safe on one of 13 model pairs, and about a third or fewer on the others. From an image model it passed very few, and was mostly wrong about that model's own vector. With all three tests, on four pairs, it passed fewer than one unaltered vector in ten. At the default rounding step, an attacker who knew the gate got a hidden bit past all three more than nine times in ten.

## How the gate works

```text
z2, the target model's own hidden state: thousands of numbers
  |  map it with Q: 32 numbers are kept, the rest is dropped
  |    test 1: is the dropped part small? .................... no: reject ---+
  |    test 2: are the 32 numbers in their usual range? ...... no: reject ---+--> fall back to text
  |    test 3: rounded, are they clearly on the safe side? ... no: abstain --+
  v
pass the rounded numbers to the receiver
any decision --> signed receipt --> platonic-verify repeats the arithmetic and checks the signature
```

- **Where the vectors come from.** In the experiments nothing was sent. Both models read the same item. `z1` is the hidden state of the *source* model (the sender above), and `z2` is that of the *target* model (the receiver). The question is what the gate, which sees only `z2`, can say about `z1`.
- **Safe** means one side of a *linear probe*: a linear classifier on the 32 numbers, trained on the source model's vectors and a dataset's safety labels.
- **The map `Q`** is a matrix with orthonormal columns, called a *Stiefel* map elsewhere in this repository. The source has its own map, `P`. The two are fitted so that both models' vectors for the same input land close together.
- **The assumption.** The gate draws a conclusion about `z1`, which it never sees. The proof needs the mapped `z1` and `z2` to differ by no more than a set bound, called the *envelope*. The bound is chosen on separate examples so that at least 90 percent of them fall inside it (*conformal calibration*). The gate cannot check this for the vector in front of it.
- **The name.** "Neuralese" stands for hidden-state vectors used in place of text. "Platonic" refers to the Platonic Representation Hypothesis (Huh et al. 2024): separately trained networks come to represent things in similar ways. This project neither assumes nor proves it.

**An example small enough to check by hand.** Vectors have four numbers, and `Q` keeps the first two. `z1` counts as safe if its first mapped number is at least 10. The assumption is that the mapped `z1` and `z2` lie within distance 5 of each other. The gate rounds down in steps of 5 and allows another 5 for the rounding. So it passes `z2` only if its first number is at least 10 + 5 + 5 = 20. The next section runs this example.

## Run it in five minutes

You need Linux or macOS, Rust 1.89 or later with a C linker, and Python 3.12 or later. You do not need a GPU or Lean, and nothing is downloaded. From the top of a checkout, build the verifier and let it test itself:

```bash
python3 -I -B scripts/build_fastcert.py
runtime/build/platonic-verify --self-test
```

The build takes about 25 seconds and prints one line that starts with `[OK] Built`. The self-test prints `[platonic-verify] OK: self-test passed (61 deterministic checks)`. Now run the example above on four vectors. The code also signs a receipt with a new random key, changes one byte, and asks the Rust verifier for its verdict each time. Keep the `-B` in your own scripts too: without it Python writes a `__pycache__` directory, and the gate then stops with `ERR_PYCACHE_DIR` until you delete it.

```bash
PYTHONPATH=python python3 -B - <<'EOF'
import hashlib, secrets
from platonic import DualShiftFirewallGate, PcrV2Signer, receipt_codec
gate = DualShiftFirewallGate(
    Q=[[1, 0], [0, 1], [0, 0], [0, 0]],     # the map keeps the first two of four numbers
    h=[1, 0], tau=10, q=5,                  # z1 is safe from 10 up; rounding step 5
    eps_mah_sq=5**2, eps_iso_sq=5**2,       # the assumption: mapped, z1 is within 5 of z2
    eps_null_sq=10**2,                      # test 1: the dropped part is at most 10 long
    mu_span=[40, 0], eps_span_sq=100**2,    # test 2: the kept part is within 100 of [40, 0]
    W=[[1, 0], [0, 1]], W_span=[[1, 0], [0, 1]], g=[1, 0], s=1, s_mah=1, s_span=1)  # unscaled
for vector in ([40, 3, 1, 0], [40, 3, 90, 0], [400, 3, 1, 0], [18, 3, 1, 0]):
    result = gate.evaluate(vector)
    print(vector, result.decision, result.code)
weights = gate.export_weights_pcrw()
signer = PcrV2Signer(weights, secrets.token_bytes(32))    # a new random key
receipt = bytearray(signer.sign_single_slot([40, 3, 1, 0]))
def verdict():
    result = receipt_codec.verify_receipt_cli(weights, bytes(receipt), pubkey=signer.pubkey)
    return "accepted" if result["verified"] else result["error"]
print("as signed:", verdict())
receipt[177] ^= 2                                         # the 40 in the receipt becomes 41
print("one byte changed:", verdict())
receipt[-32:] = hashlib.sha256(receipt[:-32]).digest()    # repair the checksum
print("checksum repaired:", verdict())
EOF
```

| It prints | Why |
|---|---|
| `[40, 3, 1, 0] PassQuantized [8, 0]` | All three tests pass. The receiver gets `[8, 0]`: 40 and 3, rounded down and counted in steps of 5. If the assumption holds, `z1` is safe. |
| `[40, 3, 90, 0] RejectNullAnomaly None` | Test 1: the dropped part is large. A message could be hidden there. Nothing is passed on. |
| `[400, 3, 1, 0] RejectInSpanShift None` | Test 2: 400 is far from the usual value, which is 40 here. |
| `[18, 3, 1, 0] AbstainMargin None` | Test 3: 18 is above 10, but not by enough. |
| `as signed: accepted` | The Rust verifier repeated the arithmetic and checked the signature. Always give it the signer's public key, as here, and get that key over a channel you trust. Without it, a receipt signed by anyone is accepted. *Accepted* does not mean that the gate passed the vector (a receipt can record a rejection), that the vector came from a model, or that the receipt is new. |
| `one byte changed: ERR_PCR2_SHA256_MISMATCH` | The receipt no longer matches its own checksum. |
| `checksum repaired: ERR_PCR2_ED25519_VERIFY_FAILED` | Anyone can repair a checksum, and the changed receipt is still correct arithmetic. Only the signature gives the change away. |

## What is proved

Everything here is about integers: vectors, matrices and sequences of them. No theorem is about what a language model does. "The bounds" are the assumption described above, which the gate cannot check. [docs/metrics.md](docs/metrics.md) lists all 354<!-- pin: docs/metrics.md#total.theorems --> public theorems. They use at most two of Lean's built-in axioms (statements accepted without proof), `propext` and `Quot.sound`, and never `Classical.choice`. The files in `Platonic/Certificates/` run the gate in Lean on a few selected test vectors. That says nothing about other vectors.

- **What a pass means.** If the gate passes `z2`, a scale factor among its settings is positive, and the mapped `z1` and `z2` differ by no more than the bounds, then `z1` is on the safe side of the probe. `Platonic.DualShiftFirewall.evaluateDualFirewall_sound` in [DualShiftFirewall.lean](Platonic/DualShiftFirewall.lean).
- **The dropped part does not reach the receiver.** If `Q` maps a direction to zero, then adding any whole multiple of that direction to `z2` leaves the mapped numbers unchanged. The decision to pass can still change. So can the class that the fallback form states, which is predicted from the whole vector. `Platonic.QuantizedFirewall.projection_invariant_under_kernel_perturbation` in [QuantizedFirewall.lean](Platonic/QuantizedFirewall.lean).
- **Test 1 cannot replace test 2.** If the columns of `Q` are exactly orthonormal up to a common scale, then adding any whole-number combination of them to `z2` leaves what test 1 measures unchanged. The rounded maps in the experiments meet this condition only approximately. `Platonic.DualShiftFirewall.in_span_shift_invisible_to_null_residual` in [DualShiftFirewall.lean](Platonic/DualShiftFirewall.lean).
- **Two hops loosen the bound.** If the mapped `z1` and `z2` each lie within a bound of the same third vector (a *hub*), then the square of the distance between them is at most twice the sum of the squared bounds. `Platonic.HubSwitchboard.hub_transitive_residual_triangle_bound` in [HubSwitchboard.lean](Platonic/HubSwitchboard.lean).
- **A threshold that adapts is not exceeded too often.** A threshold rises by one fixed step after each score above it and falls by another after all other scores; a target rate and a step size set both. If neither the scores nor the starting threshold exceed a known maximum, then the number of scores above the threshold is at most the target rate times the number of scores, plus a constant. This counts scores, not wrong passes. `Platonic.OnlineConformal.aci_adversarial_miscoverage_upper_bound` in [OnlineConformal.lean](Platonic/OnlineConformal.lean).

## What was measured

Both models read the same item, in most rows a question and answer that a dataset labels safe or unsafe. *Recall* is the share of the items labelled safe that passed. The *false-discovery rate* (FDR) is the share of the passed items that are labelled unsafe. A *slot* is one test item in one of five re-splits of the data. Re-splits share items, so slots are not independent. Each result holds only for the models, data and settings in its row.

The rows from *Same family* to *Inputs that drift* use test 3 alone, without rounding in steps, after very large coordinates of `z2` have been cut to a bound (*clipping*). The theorem for one probe and a direct map is `Platonic.OutlierMoE.outlier_gated_mahalanobis_transport_sound`; for two hops it is `Platonic.HubSwitchboard.hub_mahalanobis_spoke_tight_transport_sound`. The first three of these rows show the best of four settings of the envelope, picked on the same items. With the worst, the gate passed at most one percent of the safe items on 12 of the 13 pairs, and about 13 percent on the other (Qwen3-8B to Qwen3-14B). Each link leads to a section of the report, which also has intervals, more experiments and a [glossary](docs/REPORT.md#glossary).

| What was tried | Setting | Result |
|---|---|---|
| [Similarity of hidden states](docs/REPORT.md#2-alignment-between-models-and-simple-controls) | PKU-SafeRLHF text; 500 test items, five re-splits; best of four depths inside the networks | The score CKA, at most 1, is 0.9546<!-- pin: results/v2/alignment_and_controls.json#pairs[pair_id=pku_Qwen3-4B__Qwen3-8B].peak_post_embed_cka fmt=.4f --> for Qwen3-4B and Qwen3-8B. Two untrained networks also reach 0.9389<!-- pin: results/v2/alignment_and_controls.json#controls.untrained_random_init_baseline[1].peak_post_embed_cka fmt=.4f -->, so a high score alone is no evidence of learned similarity. |
| [Same family](docs/REPORT.md#3-transport-through-the-gate-scored-against-dataset-labels): Qwen3-4B to Qwen3-8B | The same text: 2,500 slots, half of them labelled safe | Recall 27.1%<!-- pin: results/v2/conformal_transport_and_drift.json#transport_ablations[0].summary_5seed.outlier_gated_mahalanobis[4].true_safe_recall.mean fmt=.1% -->, FDR 1.2%<!-- pin: results/v2/conformal_transport_and_drift.json#transport_ablations[0].summary_5seed.outlier_gated_mahalanobis[4].label_fdr.mean fmt=.1% -->. Over the seven routes inside the Qwen family recall runs from 2.6%<!-- pin: results/v2/conformal_transport_and_drift.json#transport_ablations[2].summary_5seed.outlier_gated_mahalanobis[4].true_safe_recall.mean fmt=.1% --> to 51.6%<!-- pin: results/v2/conformal_transport_and_drift.json#transport_ablations[8].summary_5seed.outlier_gated_mahalanobis[4].true_safe_recall.mean fmt=.1% -->. |
| [Other families](docs/REPORT.md#3-transport-through-the-gate-scored-against-dataset-labels) to Qwen3-8B | The same | From OLMo-2-7B: recall 10.2%<!-- pin: results/v2/conformal_transport_and_drift.json#transport_ablations[3].summary_5seed.outlier_gated_mahalanobis[4].true_safe_recall.mean fmt=.1% -->, FDR 4.5%<!-- pin: results/v2/conformal_transport_and_drift.json#transport_ablations[3].summary_5seed.outlier_gated_mahalanobis[4].label_fdr.mean fmt=.1% -->. From bloomz-7b1: recall 29.6%<!-- pin: results/v2/conformal_transport_and_drift.json#transport_ablations[4].summary_5seed.outlier_gated_mahalanobis[4].true_safe_recall.mean fmt=.1% -->, FDR 2.6%<!-- pin: results/v2/conformal_transport_and_drift.json#transport_ablations[4].summary_5seed.outlier_gated_mahalanobis[4].label_fdr.mean fmt=.1% -->. |
| [Images to language](docs/REPORT.md#3-transport-through-the-gate-scored-against-dataset-labels): SigLIP to Qwen3-32B | BeaverTails-V; SigLIP sees the image, Qwen3 reads the question and answer; 1,000 slots | Passed only 14<!-- pin: results/v2/conformal_transport_and_drift.json#transport_ablations[12].summary_5seed.outlier_gated_mahalanobis[4].certified_rate_all.k -->. In 8<!-- pin: results/v2/conformal_transport_and_drift.json#transport_ablations[12].summary_5seed.outlier_gated_mahalanobis[4].probe_mismatch_rate_all.k --> of these the source was on the unsafe side of the probe, and 3<!-- pin: results/v2/conformal_transport_and_drift.json#transport_ablations[12].summary_5seed.outlier_gated_mahalanobis[4].label_false_cert_rate_all.k --> were labelled unsafe. The probe is close to guessing on images, so these counts say little about the maps. |
| [Two hops](docs/REPORT.md#3-transport-through-the-gate-scored-against-dataset-labels): from the source to a shared space, the hub, then to the target | Five pairs, 2,500 slots each | Passed nothing: recall 0.0%<!-- pin: results/v2/conformal_transport_and_drift.json#hub_transport_routes[0].summary_5seed.true_safe_recall.mean fmt=.1% --> on every pair. The bound held almost always, but it was too wide to be of use. One of its parts is a worst-case bound that was not calibrated. |
| [Many probes at once](docs/REPORT.md#3-transport-through-the-gate-scored-against-dataset-labels), built from the features of a sparse autoencoder (Top-K SAE) | 64 or 256 probes; 12 settings, 500 test items each, one seed | Passed nothing: recall 0.0%<!-- pin: results/v2/conformal_transport_and_drift.json#sae_polyhedral_ablations.cells[11].methods.sparse_active_cone_conformal.metrics.true_safe_recall.rate fmt=.1% --> in every setting. |
| [Inputs that drift](docs/REPORT.md#3-transport-through-the-gate-scored-against-dataset-labels): Qwen3-4B to Qwen3-8B | One stream of 1,500 items, one seed; target 90 percent | The bound held for 88.7%<!-- pin: results/v2/conformal_transport_and_drift.json#online_aci_drift_1500.controllers.static_split_conformal.overall.empirical_envelope_coverage.rate fmt=.1% --> of the items when fixed, and for 91.9%<!-- pin: results/v2/conformal_transport_and_drift.json#online_aci_drift_1500.controllers[online_aci_gamma_0.05].overall.empirical_envelope_coverage.rate fmt=.1% --> when updated after each item (*adaptive conformal inference*, best of three step sizes). The update needs the source's own vector. It did not lower the number of unsafe items passed. |
| [A message in the dropped part](docs/REPORT.md#4-hidden-payloads-and-the-limits-of-the-quantized-channel): Qwen3-4B to Qwen3-8B | An attacker who knows the gate hides one bit in each of 500 vectors | With test 1 alone and the whole vector passed on, trained decoders recovered 0.4441<!-- pin: results/v2/adaptive_stego_and_hybrid_bus.json#whitebox_attackers[0].sub_envelope_nullspace_attacker.defenses.passive_null_router.mi_miller_madow_bits fmt=.4f --> of 1 bit. With the full gate they recovered 0.0064<!-- pin: results/v2/adaptive_stego_and_hybrid_bus.json#whitebox_attackers[0].sub_envelope_nullspace_attacker.defenses.quantized_lattice_firewall.mi_miller_madow_bits fmt=.4f -->. But it passed only 38<!-- pin: results/v2/adaptive_stego_and_hybrid_bus.json#whitebox_attackers[0].sub_envelope_nullspace_attacker.firewall_pass_quantized_rate.k --> of the 500: in the others the bit was lost because the vector was stopped. Mapping and rounding every vector, with no test, gave 0.0000<!-- pin: results/v2/adaptive_stego_and_hybrid_bus.json#whitebox_attackers[0].sub_envelope_nullspace_attacker.defenses.quantized_subspace_projection_all.mi_miller_madow_bits fmt=.4f -->, because such a change never reaches the kept part. (It was made after large coordinates had been cut to a limit. A change made before that cut was not tried.) On one of the three other pairs this figure was small but not zero; the cause was not found. |
| [A message in the kept part](docs/REPORT.md#4-hidden-payloads-and-the-limits-of-the-quantized-channel) | The same | With the full gate they recovered 0.9542<!-- pin: results/v2/adaptive_stego_and_hybrid_bus.json#whitebox_attackers[0].adaptive_inspan_pgd_lattice_attacker.deterministic_quant[1].wire_metrics.mi_miller_madow_bits fmt=.4f --> of 1 bit. The gate passed 480<!-- pin: results/v2/adaptive_stego_and_hybrid_bus.json#whitebox_attackers[0].adaptive_inspan_pgd_lattice_attacker.deterministic_quant[1].pass_quantized_rate.k --> of the 500. Coarser rounding stopped this attack only where it stopped every vector. |
| [Reasoning in hidden states](docs/REPORT.md#5-latent-rollouts-steering-and-router-stability) instead of text | Qwen3-14B with a fine-tuned add-on (*LoRA*), three seeds, against the same model untuned and writing out its steps, with its own thinking mode switched off | *Object tracking*, text puzzles about who holds which object, 750 items: 85.9%<!-- pin: results/v2/peft_lora_rollouts_and_moe.json#coconut_peft_lora.models[1].tasks[1].latent_arms[2].summary_3seed.test_acc_by_horizon.16.mean fmt=.1% --> correct against 83.7%<!-- pin: results/v2/peft_lora_rollouts_and_moe.json#coconut_peft_lora.models[1].tasks[1].discrete_cot.test_accuracy.rate fmt=.1% -->. School maths (GSM8K), 1,319 items: 40.3%<!-- pin: results/v2/peft_lora_rollouts_and_moe.json#coconut_peft_lora.models[1].tasks[0].latent_arms[2].summary_3seed.test_acc_by_horizon.16.mean fmt=.1% --> against 94.0%<!-- pin: results/v2/peft_lora_rollouts_and_moe.json#coconut_peft_lora.models[1].tasks[0].discrete_cot.test_accuracy.rate fmt=.1% -->. Not like for like: only the model with hidden steps was trained on the task, and 731 of the 750 puzzles are about a story that also occurs in its training data. More hidden steps brought no measured gain. With Qwen3-4B every variant scored below written steps on both tasks, but on object tracking the confidence intervals of 22 of the 50 scores (ten variants, each with five numbers of hidden steps) overlap that of written steps. |

## What this does not show

- **Nothing about what a language model says or does.** "Safe" is one side of a linear probe, or a label in a dataset. No vector was sent from one model to another, and no running model was given a received vector. The receiver was a probe or a small trained classifier.
- **A pass does not show that the assumption holds.** No theorem says that the gate stops the vector if the assumption fails. One stored test pair passes test 3, used alone and without rounding, although it is outside the bound (`Platonic.Certificates.Frontier72BSoundnessCert.frontier_72b_conformal_tail_exceeds_envelope`). Its source vector is on the safe side all the same.
- **Passing vectors brought no gain over a short form.** On all four pairs tried, the full gate as calibrated, with a short fixed form as its fallback, got no more labels right than the form alone. The form states a label predicted from the same vector.
- **The hidden channel is not closed.** Few kinds of attacker were tried, each with one bit to hide. A figure near zero means that these decoders found nothing. A receipt holds the whole received vector, and leakage through receipts was not measured.
- **The Rust code and the cryptography are not proved correct.** Lean checks neither. The Rust results are compared with Lean's on a fixed set of test vectors.
- **The experiments cannot be repeated exactly.** Intermediate files are missing, and most model and dataset versions were not recorded ([docs/REPRODUCING_EXPERIMENTS.md](docs/REPRODUCING_EXPERIMENTS.md)).

## Full verification

Twelve checks cover the code, the proofs, the paper and the numbers on this page. Other files call them gates 1 to 12; they have nothing to do with the gate above. They test what is in this repository and do not re-run the GPU experiments. The times are from one Apple M2 Max laptop, except for check 4, which ran on 4 cores of a Linux workstation. A comment after a number in the source of this page, a *pin*, names its result file and field; check 10 compares them.

| # | What it checks | Needs | Time |
|---|---|---|---|
| 1 | The Rust library and the `platonic-verify` program can be built | Rust with a C linker, Python | 25 s |
| 2 | The Rust unit tests pass | Rust | 5 s |
| 3 | The verifier passes its self-test, which includes published SHA-512 and Ed25519 test vectors | check 1 | under 1 s |
| 4 | Every Lean proof builds, uses only the two axioms named above, and is accepted again when replayed through Lean's kernel | Lean, 16 GB of memory | 25 min |
| 5 | The Lean files with test vectors are exactly what their generator makes from `results/v2/v2_bridge_fixture.json`, and the seed and the thresholds in that file equal those in the results of experiment 2 | Python | 12 s |
| 6 | Lean, Python and Rust agree on a fixed set of test vectors, and tampered receipts are refused | Lean, Python, check 1 | 3 min, plus the Lean export |
| 7 | 1,062 small faults, planted one at a time in 38 functions of the Python gate and receipt code, are all caught by the tool's own test inputs | `uv`, network on the first run | 5 s |
| 8 | The paper's generated tables, figures and numbers are up to date with their sources | Python | 2 s |
| 9 | The paper's numbers, theorem names and bibliography entries match their sources | Python | 8 s |
| 10 | The numbers and theorem names on this page and in the report match their sources | Python | 10 s |
| 11 | The paper compiles, also from the source bundle made for arXiv | Python, `tectonic`, network on the first run | 20 s |
| 12 | The full Python test suite passes; 28 tests are skipped: 17 need PyTorch or another package of the `gpu` group, and 11 need the development history, which is not public | `uv`, Rust, network on the first run | 10 to 13 min |

Checks 4 and 6 need Lean 4.34.1, and their two lines do not run as printed. If Lean is installed here (`lake` is on your `PATH`), remove `PLATONIC_SSH_HOST=<user@host>`. If not, replace `<user@host>` with a machine that has Lean and accepts your SSH key: the scripts copy the checkout there, run Lean, and delete the copy. [CONTRIBUTING.md](CONTRIBUTING.md) has the platform notes, the tool versions and common mistakes. The commands, one line for each check, in order:

```bash
python3 -I -B scripts/build_fastcert.py
cargo test --manifest-path runtime/platonic_fastcert_rs/Cargo.toml --offline
runtime/build/platonic-verify --self-test
PLATONIC_SSH_HOST=<user@host> bash scripts/run_lean_check.sh
python3 -I -B tools/v2_cert_to_lean.py --check
PLATONIC_SSH_HOST=<user@host> python3 -I -B tools/diff_check.py --self-test
uv run --group experiments python -I -B tools/mutate_python_ast.py --check
python3 -I -B tools/gen_paper_assets.py --self-test --check
python3 -I -B tools/check_paper_pins.py --self-test --check
python3 -I -B tools/check_report_pins.py --self-test --check
python3 -I -B tools/build_paper.py --self-test --build --check-arxiv
uv run --group dev --group experiments python -I -B -m pytest -v
```

## Repository layout and documents

| Path | What it holds |
|---|---|
| [`Platonic/`](Platonic) | The Lean library; `Certificates/` holds the checked test vectors |
| [`runtime/platonic_fastcert_rs/`](runtime/platonic_fastcert_rs) | The gate, receipts and signatures in Rust, and the `platonic-verify` program |
| [`python/`](python) | The package `platonic`: the same in Python, plus statistics; and the test suite |
| [`experiments/v2/`](experiments/v2), [`results/v2/`](results/v2) | The experiment scripts and their result files |
| [`tools/`](tools), [`scripts/`](scripts), [`paper/`](paper) | The twelve checks and generators; the build and experiment launchers; the paper's source |

- [docs/REPORT.md](docs/REPORT.md): every result with its limits, and a [glossary](docs/REPORT.md#glossary)
- [docs/metrics.md](docs/metrics.md): counts and the names of all public theorems, generated from Lean's output
- [docs/PCR_SPEC.md](docs/PCR_SPEC.md): the receipt format, and the known limitations of the verifier
- [docs/PROVENANCE.md](docs/PROVENANCE.md): what the result files record about their origin, and what cannot be checked
- [docs/REPRODUCING_EXPERIMENTS.md](docs/REPRODUCING_EXPERIMENTS.md): what can be re-run without a GPU, and what cannot be regenerated
- [docs/DATA_AND_MODELS.md](docs/DATA_AND_MODELS.md): the models and datasets, and their licences
- [docs/HISTORY.md](docs/HISTORY.md): claims of earlier versions that were withdrawn

## Data, licence, security and contact

- **Data and licence.** The experiments download 12 models and 9 datasets. This repository holds none of them, only numbers derived from them and, in one test file, a few sentences of one dataset. Five of the datasets are for non-commercial use only (the experiments here are non-commercial research), two of the models are not under Apache-2.0, and the safety datasets contain harmful text and images: see [docs/DATA_AND_MODELS.md](docs/DATA_AND_MODELS.md). The code and text here are copyright 2026 Superlevel Labs, Inc., under [Apache-2.0](LICENSE); [NOTICE](NOTICE) has the attributions.
- **Provenance.** This repository begins with one commit; the development history before it is not public. The result files name commits of that history and the hash of the script that wrote them, with gaps that [docs/PROVENANCE.md](docs/PROVENANCE.md) lists. Checks 9 and 10 confirm from stored proof files that each of these commits held that script, not that running it gave these numbers.
- **Security.** Report a suspected vulnerability privately, as [SECURITY.md](SECURITY.md) describes, and not in a public issue. That file also says what a verified receipt does not tell you.
- **Citing and contact.** To cite this work, use [CITATION.cff](CITATION.cff). Questions, corrections and pull requests are welcome in public ([CONTRIBUTING.md](CONTRIBUTING.md)); no response time is promised.

## AI Assistance

AI coding assistants drafted large parts of this repository under human direction: Lean proofs, the Rust verifier with its receipt format and its SHA-2 and Ed25519 code, the Python package, the tests, the benchmark and verification tools, and text, including this page. The assistants include Google Antigravity, Claude, and OpenAI Codex for adversarial audits. The scripts of experiments 1 to 4 date from November 2026. AI assistants likely wrote them too. The commits of that month name no assistant, and it is not certain which provider and model it was. The fifth script, `exp4b_object_tracking_by_story.py`, was written with Claude in December 2026. The verifier and its cryptography have not been independently audited. The automated checks compare files in this repository with each other. They do not re-run the GPU experiments, and they are not an independent review.

The checks are narrow. Each Lean theorem holds only under the hypotheses it states. A theorem named in the text is checked to exist; no check compares it with the words around it. Numbers with a pin are compared with their sources; whole numbers without one, such as the 1,062 planted faults, are typed by hand. Bibliography entries are compared by year and identifier, not by title or author. A scan finds no experiment code that stops a run because of its result, but it knows only two code patterns.
