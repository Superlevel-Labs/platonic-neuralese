# Security

## Status

This repository is a research prototype that accompanies a paper. This file describes version 2.0.0.

- The Rust verifier in `runtime/platonic_fastcert_rs/` and its SHA-256, SHA-512 and Ed25519 code were written for this project, with AI coding assistants. So was the pure-Python Ed25519 in `python/platonic/receipt_codec.py`. None of this code has been independently audited.
- The code is not an original design. It implements FIPS 180-4 and RFC 8032 and follows published public-domain implementations (the curve25519-donna field arithmetic, the ref10 addition chain) and the RFC's formulas. `NOTICE` lists them.
- The signing routines are not constant time.
- Do not use this code to protect anything of value. If you need SHA-2 or Ed25519, use an audited library.

## Reporting a vulnerability

Use the hosting platform's private vulnerability reporting for this repository. Please do not open a public issue for a suspected vulnerability.

Only version 2.0.0 is in scope. This is a research artifact with no support commitment, and no response time is promised.

The limitations listed below are already known. A report showing that one of them is worse than described here is useful. A report that restates one is not needed. In particular, the following are known and need no report:

- side channels on the signing routines (limitation 4);
- anything that needs write access to the directory that holds the state file, or read access to the lock file beside it (limitation 5);
- a receipt accepted by a verifier that was run without a pinned key (limitation 1);
- denial of service through a weights, keyring or state file that the operator supplied (limitation 8).

## What a verified receipt tells you

If a `PLATPCR2` receipt verifies under a producer key that you pinned yourself (`--pubkey` or `--keyring`), then the holder of that key signed the receipt, and the integer arithmetic recorded in it replays against the weights bundle whose digest it names.

It does not follow that:

- the gate passed the vector. A receipt can record any decision, and a receipt of a rejected vector verifies too: `platonic-verify` then prints `OK` with, for example, `decision=RejectNullAnomaly` and exits with code 0. Read the `decision` field before you use the vector;
- the vector in the receipt came from any model or forward pass. The signature covers a statement made by the key holder and nothing else;
- the receipt is fresh. Replay protection exists only in the form described under limitation 5;
- the receipt hides anything. A `PLATPCR2` receipt carries the complete ambient vector, including the component outside the projected subspace, so anyone who can read a receipt can read that vector. The covert-channel figures in the paper were measured on separate experiment frames, and none of those frames is a receipt. The figures for quantized projection and for the lattice firewall were measured on a compact frame that carries codes only. In the firewall arm, a vector that the firewall does not pass is replaced by a short halt frame that carries only a reason code. In the committed runs the firewall passed 38 of 500 and 10 of 500 of the attacker's vectors on the two text routes and none of 200 on each of the two routes that start from the vision encoder, so most frames in that arm are halt frames. The unfiltered-bus and passive-router figures were measured on a frame that carries the full ambient vector (for a vector it rejects, the passive router sends a halt frame too). For those two arms the paper's red-team table gives the best of a logistic receiver, a small neural-network receiver and the average of the two, which recovers the attacker's bit in 82% to 95% of episodes on the four routes, where guessing is right about half the time. No leakage figure was measured on receipt bytes;
- the Rust code is proved correct. Lean checks none of the Rust code and none of the cryptography. The link between the Lean definitions and the runtime is differential testing on a fixed set of vectors.

The SHA-256 trailer on a frame detects accidental corruption. Anyone can recompute it, so by itself it authenticates nothing.

The signature rule is the cofactorless RFC 8032 equation `[S]B = R + [k]A` with `S < L` and canonical encodings of `A` and `R`. The eight small-order public keys are rejected. A public key with a torsion component (mixed order) is accepted, and so is a small-order `R`, as in RFC 8032. None of the accepted cases is a forgery without the secret scalar.

## Known limitations

These are the nine limitations of Section 8 of `docs/PCR_SPEC.md`, in the same order and with the same opening sentences. That section gives the detail. Version 2.0.0 documents them and does not fix them.

Each item was observed on a build of version 2.0.0 with Rust 1.99.1 on macOS (arm64), in a pre-release review between 2026-12-19 and 2026-12-25, or was read in the source where the item says so. The review was not an independent audit. These observations were not repeated on another platform or with another compiler, and timing side channels were not measured.

### 1. Without `--pubkey` or `--keyring`, verification shows that a receipt is self-consistent and nothing more.

A signature is checked against the public key carried in the same frame, so anyone can produce a receipt that the verifier accepts. A receipt signed with an arbitrary key gave exit code 0 and `"ed25519_verified":true`. An unsigned `PLATPCR2` receipt and a `PLATPCR1` receipt also gave exit code 0. The text output says `OK` in all three cases and does not say that no key was pinned.

What to do: always pass `--pubkey <hex64>` or `--keyring <keyring.json>`, and obtain the key from the producer over a channel you trust. With a key pinned, the three receipts above were refused with exit code 1 (`ERR_PCR2_PUBKEY_MISMATCH`, `ERR_PCR2_MISSING_SIGNATURE`, `ERR_PCR_UNSIGNED_DOWNGRADE`). Read exit code 0 from a run without a pinned key as "well formed", never as "authentic".

### 2. A stream desynchronizes if the body of an oversize frame is sent.

When a length header exceeds `--max-frame-bytes`, the daemon writes `ERR_STREAM_FRAME_TOO_LARGE` and carries on without reading the frame's body. If the sender did send the body, its bytes are read as the length headers and frames that follow. Verdict lines carry no frame number. The line for an accepted frame carries `receipt_sha256`; the line for a refused frame carries no hash. In the test a sender wrote two frames, an oversize one and a tampered one, and the daemon wrote four lines, the second of which said `"verified":true`. A consumer that pairs lines with frames by position reads that acceptance as the verdict for the tampered frame. A frame hidden inside the oversize body must still carry a valid signature under the pinned key, so this pairs a verdict with the wrong frame. It does not get an unsigned or forged frame accepted.

The Python stream clients in this repository start the daemon with the default limit and send only the header of a frame above that limit, so they are not affected. They too pair lines with frames by position, with three safeguards. Calls from several threads take turns. After a call that did not finish, for example because it was interrupted, every later call raises `ERR_STREAM_DESYNCHRONIZED`. A line that accepts a frame must name the SHA-256 of the frame that was sent.

What to do: never send the body of a frame larger than the receiver's limit. Do not lower `--max-frame-bytes` on a daemon whose sender does not know the lower limit. Match accepted lines to frames by `receipt_sha256` and not by position (the daemon writes the same JSON lines with or without `--json`). Treat an `ERR_STREAM_FRAME_TOO_LARGE` line as a reason to end the stream and start a new daemon. The daemon exits with code 0 at a clean end of input even when every frame was refused, so read the verdict lines, not the exit code.

### 3. The C-FFI entry points trust the pointers they are given.

`src/lib.rs` exports 40 `extern "C"` functions. The 39 that take a pointer are marked `unsafe`, so Rust code can call them only inside an `unsafe` block. They reject null and misaligned pointers but cannot detect a dangling one. In a test, a call with a dangling pointer crashed the process (segmentation fault, exit status 139). `arith.rs`, `ed25519.rs`, `receipt.rs` and the command-line verifier forbid `unsafe`. `lib.rs` does not: outside its tests it holds 217 `unsafe` blocks, none with a safety comment of its own. Panics are caught at this boundary and returned as status -3. Aborts, such as allocation failure or stack overflow, are not caught and end the host process. In-process calls from the Python package pass through this layer. The standalone `platonic-verify` binary does not, including when the Python package runs it as a child process.

What to do: from Rust, call the modules `arith`, `ed25519` and `receipt` directly. From C or Python, keep to the pointer and length contract written at the top of `lib.rs`.

### 4. The signing routines are not constant time and do not erase secrets.

Signing code is shipped and exported: `ed25519_sign` and `ed25519_sign_slices` in Rust, `platonic_ed25519_sign` in the C interface, and `fast_ed25519_sign`, `PcrV2Signer` and `ed25519_sign_py` in Python. The first two of these Python names call the Rust code; `PlatonicHubSwitchboard` signs with the `PcrV2Signer` that a `HubSpokeRegistration` makes from its weights and its `signing_seed` and then keeps. `encode_receipt_pcr_v2_raw`, `mint_single_slot_receipt_pcr_v2` and `mint_multislot_receipt_pcr_v2`, and in Python also `encode_receipt_pcr_v2`, sign too when they get a `signing_seed`: with `ed25519_sign_slices` in Rust, and with `ed25519_sign_py` in Python. Four functions only compute the public key from a secret seed: `ed25519_pubkey_from_seed` in Rust, `platonic_ed25519_pubkey_from_seed` in the C interface, and `fast_ed25519_pubkey_from_seed` and `ed25519_pubkey_from_seed_py` in Python. In Rust, the arithmetic modulo the group order branches and loops on values derived from the nonce and the secret scalar. `ed25519_sign_py` and `ed25519_pubkey_from_seed_py` use plain double-and-add over big integers. No seed or scalar is cleared from memory after use, and `PcrV2Signer` keeps the seed for as long as the object lives. This was read in the source. No timing measurement was made.

What to do: use the bundled signing only with keys that protect nothing (tests, fixtures, experiments). For a key that matters, produce the Ed25519 signature over the signing transcript of Section 4 of `docs/PCR_SPEC.md` with an audited implementation.

### 5. Replay protection lasts only as long as the state file.

Replay protection is a strictly increasing epoch per producer key, kept by one verifier in the file given with `--state-file`.

- A missing state file is loaded as an empty one. After the file was deleted, the replay of an already accepted receipt gave exit code 0.
- The file has no integrity protection beyond filesystem permissions. After the recorded epoch was edited to a lower one, the replay was accepted.
- An error from the directory sync that follows a write is ignored, so a power loss can lose the newest epoch (read in `receipt.rs`).
- Each commit replaces the state file by a new one with default permissions. A file that was readable by its owner only did not stay so.
- A user who can read the lock file beside the state file can hold the lock, and the verifier then stops with `ERR_STATE_FILE_LOCKED`.
- A verifier that is killed while it writes can leave a file named like the state file with `.tmp.` in the name. Such files can be deleted while no verifier is running.
- On platforms other than Unix the state file is opened without `O_NOFOLLOW` (read in `receipt.rs`; not run on such a platform).
- One-shot `verify` without `--state-file` has no replay protection. The same receipt was accepted twice.
- The signed data names no intended verifier. A receipt consumed by one verifier is new to another verifier that keeps a different state file.

What to do: keep the state file on durable storage in a directory that only the verifier's account can read and write. Treat a missing state file as an incident and not as a first run, and restart with `--min-epoch` set above the last epoch known to have been accepted. Run the stateful modes on Unix. Do not rely on the ratchet across verifiers.

### 6. A `stdout` that cannot be written can consume a receipt without delivering a verdict.

One-shot `verify` commits the epoch to the state file and then prints its verdict. With `stdout` a pipe whose reader had gone away, the write failed and the process panicked and exited with status 101, which is not in the table of exit codes 0 to 3. The state file already held the new epoch, and a retry of the same receipt was refused with `ERR_PCR2_NON_MONOTONIC_EPOCH`. A Unix socket whose peer had closed gave the same result. If descriptor 1 is closed outright, the run exits with its normal code and writes nothing; the epoch is committed in that case too, and the exit code is all that is delivered. In `stream` mode write errors are ignored: with a `stdout` that could not be written, the daemon processed three frames, advanced the state file to the last epoch and exited with code 0 without delivering a line.

What to do: give the verifier a `stdout` that stays open and read it to the end. Treat any exit status of one-shot `verify` other than 0 to 3 as "no verdict", and after such a failure under `--state-file` assume the epoch was consumed. Exit code 1 also covers usage and file errors, so it does not by itself mean tampering.

### 7. The Rust toolchain is not pinned.

`Cargo.toml` declares `rust-version = "1.89"` because `receipt.rs` uses `std::fs::File::try_lock`, which the standard library documentation lists as stable since that release. Nothing pins an exact toolchain: there is no `rust-toolchain` file, so a build uses whatever Rust is installed on the machine, and `Cargo.lock` is not tracked (the crate has no dependencies). With Rust 1.89.0 only the crate's own tests and its self-test were run, and they passed (Linux, x86_64). The other checks of this repository were run with Rust 1.99.1 (macOS, arm64) and 1.100.1 (Linux, x86_64). Builds of the same source in different directories did not give the same files. In builds in eight directories, the shared library that the Python package loads differed between every two directories, and the `platonic-verify` binary was the same where the paths of the two directories had the same length and different where they did not. A second build in one of those directories gave the same two files as the first.

What to do: build with Rust 1.89 or later, and record `rustc --version` next to any binary or benchmark figure you keep.

### 8. Operator files are trusted input.

The files given with `--weights`, `--keyring` and `--state-file` are read in full with no size limit, and the keyring parser takes time quadratic in the length of a JSON string. With one string of 500,000 characters in the keyring, the verifier took about four seconds to answer.

The programs check the form of a weights file and not whether its values make sense. For example, the theorem behind a pass assumes that the scale factor `s_mah` is positive. Under a weights file with `s_mah = 0` a receipt can verify with `PassQuantized` and mean nothing. The SDK classes `DualShiftFirewallGate` and `HybridMultiSlotBus` refuse to write such a file. The function `encode_weights_pcrw` writes it, and the programs read it.

What to do: give the verifier only files you wrote yourself, and do not let another party choose them.

### 9. The Python verifier refuses more than the Rust program.

`verify_receipt_python` and `verify_receipt_keyring_python` stop with an overflow error (exit code 3) when an intermediate value does not fit 128 bits. The Rust program computes some of these values with 256 or 512 bits and gives a decision. The function that writes weights files, `encode_weights_pcrw`, has the same narrower limit. The two keyring readers also differ in small ways: the Python one insists on `schema_version`, and for some malformed files the error codes differ. In the review no receipt was found that Python accepts and the Rust program refuses under the same key, weights and settings.

What to do: treat the Rust program as the reference. Where the two disagree, its answer counts.

## Keys and seeds in this repository

No key in this repository protects anything.

- `experiments/v2/exp3_adaptive_stego_and_hybrid_bus.py` defines two hexadecimal constants near lines 117 to 122, `DEFAULT_SIGNING_SEED_HEX` (an Ed25519 signing seed) and `DEFAULT_DITHER_KEY_HEX` (a dither key). They are public test values. They exist so that the experiments give the same output on every run.
- The signing seed appears again in `scripts/run_cloud_pod_suite.sh` and, inside a traceback, in the committed run log `results/v2/provenance/cloud_pod_run.log`. Both constants are also in the two earlier copies of the experiment script that are kept for the provenance checks under `results/v2/provenance/history/snapshots/`, and in every earlier version of the script in the development history, which is not public.
- Because both values are published, nothing may rely on them being secret. That includes the dither key. In the committed experiment the attacker is never given the key, and what the dither achieved depended on the attack. At the base quantization step on the Qwen3-4B to Qwen3-8B route, the parity search carried 0.000 bits under dithering (best receiver 50.8%, where guessing is right about half the time). An antipodal step held to a local budget still carried 0.954 bits (best receiver 98.6%), and an antipodal step without that budget carried 0.967 bits. A secret dither key therefore stopped the parity search in that run and did not stop the other two attacks. With a published key, not even the first result may be assumed.
- The tests and tools use constant-byte seeds, seeds derived from fixed labels, and the RFC 8032 test vectors. These are public test data too.

Never reuse any of these values outside this repository's tests and experiments.

## What was tested and what was not

- The verifier's self-test (61 checks) compares full key and signature values for RFC 8032 section 7.1 TEST 1, TEST 2, TEST 3 and TEST SHA(abc), and checks the rejection cases named above. For the RFC's long test vector only the step from seed to public key is compared with the RFC. The message signed in that check is synthetic, and the RFC's signature for that vector is not compared.
- In the pre-release review, signatures on 3,111 seed and message pairs matched OpenSSL byte for byte, and about 7 million mutated frames, weight bundles, keyring files and arithmetic inputs produced no panic and no case in which one-shot and stream verification in the Rust program disagreed about accepting or refusing. The mutation run was short and deterministic and used no coverage feedback.
- Three outside tools were run by hand on 2026-12-23, the first on macOS and the other two on Linux:
  - The Ed25519 vectors of Project Wycheproof (210 vectors, commit `cb2308f`). Rust and Python gave the same answer on every vector. They accepted the 117 valid signatures and refused the 64 invalid ones. Of the 29 vectors that Wycheproof leaves open, they accepted the 21 with a mixed-order public key and refused the 8 with a small-order one, as Section 4.3 of `docs/PCR_SPEC.md` says.
  - Fuzzing with coverage feedback (libFuzzer with AddressSanitizer), five targets for three minutes each: the binary readers, the keyring and state file readers, the integer encoding, the gate against a second version in big-integer arithmetic, and the signature check against `curve25519-dalek`. There was no crash, and the programs never disagreed about accepting or refusing. For a receipt with two faults, one-shot `verify` and `stream` can name different errors.
  - Miri, on x86_64, i686 and s390x (a big-endian target). 21 of the crate's 23 tests finished without a report of undefined behaviour. One test syncs a directory, which Miri does not support, and one did not finish in 20 minutes.
- The harnesses for all of this are not part of this repository. Three minutes per target is well short of a fuzzing campaign: these runs found no fault, and they do not show that there is none.
- The Rust code was also compared, token by token, with twelve public implementations, and the Python Ed25519 with the RFC 8032 sample code and two other public Python implementations. No copied run of source text was found beyond single lines and short idioms that the algorithms force. That comparison measures similarity. It cannot show what was open while the code was being written.
- No outside test-vector suite is part of any check in this repository, and there are no fuzz targets in it. Its own tests have no case for a mixed-order public key. The only small-order `R` they use is the neutral point, and the only non-canonical encodings of `R` they use are the three of that point. Mutation testing covers 38 named functions in three Python certificate kernels and the codec only (`tools/mutate_python_ast.py` lists them), including the Python check for small-order public keys. It does not cover the other functions of those files or the other Python modules, it does not cover the Rust code, and it does not cover the Python field, curve and signature arithmetic.
- No constant-time analysis and no side-channel measurement has been done.
