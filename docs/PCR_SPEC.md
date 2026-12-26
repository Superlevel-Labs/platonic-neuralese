# Platonic Proof-Carrying Receipt Binary Wire Specification (`v2.0`)

> **Status: research prototype.** The SHA-256, SHA-512 and Ed25519 code described here was written for this project, with AI coding-assistant support, and has not been independently audited. It is not an original design: it implements FIPS 180-4 and RFC 8032 and follows published public-domain implementations (the curve25519-donna field arithmetic, the ref10 addition chain) and the RFC's formulas; the `NOTICE` file at the top of the repository lists these sources. A comparison made before the release found no copied run of source text beyond single lines and short idioms; `SECURITY.md` says what was compared and what this cannot show. The signing routines are not constant time. Do not use this code to protect anything of value. Section 8 lists the known limitations of the verifier and what a user can do about each.

This document specifies the deterministic little-endian binary wire formats, canonical variable-length integer encodings, RFC 8032 Ed25519 signing transcripts, pre-allocation frame bounds, persistent per-producer epoch ratcheting, and exit codes implemented by `runtime/platonic_fastcert_rs/src/receipt.rs`, `runtime/platonic_fastcert_rs/src/ed25519.rs`, `runtime/platonic_fastcert_rs/src/bin/platonic_verify.rs`, and `python/platonic/receipt_codec.py`.

All multi-byte fixed-width integers are serialized in **two's-complement little-endian** byte order (`i64_le`, `i128_le`, `u32_le`, `u64_le`). Every parser rejects truncated buffers, trailing bytes, non-zero reserved fields, out-of-range enum tags, small-order Ed25519 public keys, oversized dimensions/slot counts, and non-canonical variable-length integers before arithmetic replay. Header fields are checked before any allocation whose size they determine (Section 4, "Pre-Allocation Guards"). The frame itself (at most `64` MiB) is buffered and hashed first, and a decode without known weights can allocate up to `16` bytes per payload byte.

### Rust Modules & C-FFI Boundary (`Cargo.toml` `v2.0.0`)

- **Modules that forbid `unsafe` (`0` external crates):** `src/arith.rs`, `src/ed25519.rs`, `src/receipt.rs`, and `src/bin/platonic_verify.rs` each begin with `#![forbid(unsafe_code)]`. The standalone `platonic-verify` binary calls only these modules, so no `unsafe` block of this crate is reachable from its `main`. The Rust standard library, which it links, is outside that statement.
- **C-FFI Shim (`src/lib.rs`):** `src/lib.rs` does not forbid `unsafe`. There, `unsafe` is used for raw-pointer slice materialization (`core::slice::from_raw_parts` / `core::slice::from_raw_parts_mut`) and scalar output writes inside `extern "C"` shims for in-process Python `ctypes` batch acceleration (`platonic/fast_cert.py`). Every in-process call from Python into the crate, including the batch kernels timed by `tools/run_runtime_benchmarks.py`, goes through this shim. Callers crossing the C-FFI boundary must uphold: (1) every non-zero-element pointer is non-null, properly aligned for `i64`/`i32`/`u8`, and valid for the exact element count declared by dimension parameters; (2) mutable output buffers do not alias input slices or one another; and (3) pointers remain valid for the duration of the synchronous FFI call. Every FFI entry point rejects null and misaligned pointers and wraps execution in `std::panic::catch_unwind`, so an unwinding panic is returned as status `-3` instead of crossing the C ABI (this relies on `panic = "unwind"` in the release profile). Aborts (allocation failure, stack overflow, a panic while panicking) are not caught. They cannot check that a non-null, aligned pointer is valid, so the `39` entry points that take a pointer are marked `unsafe` (Section 8).

---

## 1. Operator Weights Bundle (`PLATWT01` / `.pcrw`)

A `.pcrw` bundle commits to the exact integer Stiefel frame, optional residual Mahalanobis and in-span shift whiteners, conformal squared-norm thresholds, and `1` or `n_heads` halfspace readout heads.

Two distinct FIPS 180-4 SHA-256 digests are associated with every `.pcrw` bundle:
- **`body_sha256` (`SHA-256(bytes[0 .. 40 + payload_len])`):** Stored in the trailing `32` bytes `[40 + payload_len .. 72 + payload_len)` of the `.pcrw` file and compared with the recomputed digest when loading the bundle (`ERR_PCRW_SHA256_MISMATCH`). This is an integrity check against corruption: anyone can recompute the digest, so it does not show who wrote the file.
- **`file_sha256` (`SHA-256(bytes[0 .. 72 + payload_len])`):** Computed over the complete `.pcrw` file (including its trailing `body_sha256` trailer). Both `PLATPCR1` and `PLATPCR2` receipts bind `weights_sha256 = file_sha256`.

### 1.1 Fixed 40-Byte Header (`[0 .. 40)`)

| Byte Offset | Width (Bytes) | Type | Field | Constraints |
| :--- | :--- | :--- | :--- | :--- |
| `0` | `8` | `[u8; 8]` | `magic` | Exact ASCII `"PLATWT01"` (`50 4c 41 54 57 54 30 31`) |
| `8` | `4` | `u32_le` | `format_version` | Must equal `2` (`v2` conditional `mu_span` omission when `r_span == 0`; `1` rejected with `ERR_PCRW_UNSUPPORTED_VERSION`) |
| `12` | `4` | `u32_le` | `d2` | Target ambient dimension (`>= 1`) |
| `16` | `4` | `u32_le` | `k` | Shared subspace rank (`>= 1`) |
| `20` | `4` | `u32_le` | `r` | Residual Mahalanobis whitener rows (`>= 0`; `0` disables Mahalanobis factor rows) |
| `24` | `4` | `u32_le` | `r_span` | In-span OOD whitener rows (`>= 0`; `0` disables in-span shift rows and omits `mu_span` wire bytes) |
| `28` | `4` | `u32_le` | `n_heads` | Readout head count (`>= 1`; `1` for single-slot, `1` or `n_slots` for multi-slot; a single-slot receipt checked against a bundle with several heads uses head `0`) |
| `32` | `8` | `u64_le` | `payload_len` | Exact byte length `120 + 8*(d2*k + r*k + r_span*k + n_heads*k + n_heads*r) + (0 if r_span == 0 else 16*n_heads*k) + 16*n_heads` |

### 1.2 Fixed 120-Byte Scalar Block (`[40 .. 160)`)

Immediately following the `40`-byte header, `8` signed fixed-width scalar parameters occupy bytes `[40 .. 160)` (`8 + 7 * 16 = 120` bytes, without padding or reserved words):

| Byte Offset | Width (Bytes) | Type | Field | Constraints |
| :--- | :--- | :--- | :--- | :--- |
| `40` | `8` | `i64_le` | `s` | Integer Stiefel scale factor (`s * s` and `s^4` checked in `i128`) |
| `48` | `16` | `i128_le` | `s_mah` | Mahalanobis dual-residual scale factor. The theorem behind a pass assumes it is `> 0`; the programs do not check this (Section 8, item 8) |
| `64` | `16` | `i128_le` | `s_span` | In-span shift scale factor. It should be `> 0` when `r_span > 0`; the programs do not check this (Section 8, item 8) |
| `80` | `16` | `i128_le` | `q_step` | Euclidean quantization step (`q`; `<= 0` abstains fail-closed) |
| `96` | `16` | `i128_le` | `eps_mah_sq` | Squared Mahalanobis radius budget |
| `112` | `16` | `i128_le` | `eps_iso_sq` | Squared isotropic dual-residual budget |
| `128` | `16` | `i128_le` | `eps_null_sq` | Squared orthogonal null-space residual threshold |
| `144` | `16` | `i128_le` | `eps_span_sq` | Squared in-span OOD shift threshold |

### 1.3 Contiguous Row-Major Tensors (`[160 .. 40 + payload_len)`) and Trailing Digest

| Order | Element Type | Element Count | Byte Width | Field | Constraints |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `1` | `i64_le` | `d2 * k` | `8 * d2 * k` | `Q` | Row-major Stiefel projection matrix (`d2 x k`) |
| `2` | `i64_le` | `r * k` | `8 * r * k` | `W` | Row-major Mahalanobis whitener (`0` bytes when `r == 0`) |
| `3` | `i64_le` | `r_span * k` | `8 * r_span * k` | `W_span` | Row-major in-span OOD whitener (`0` bytes when `r_span == 0`) |
| `4` | `i128_le` | `0` if `r_span == 0` else `n_heads * k` | `0` if `r_span == 0` else `16 * n_heads * k` | `mu_span` | Per-head in-span reference centroids. With `r_span == 0` nothing is on the wire; the Python decoder then gives an empty list, and the Rust decoder `n_heads * k` zeros |
| `5` | `i64_le` | `n_heads * k` | `8 * n_heads * k` | `H_heads` | Per-head linear readout normal vectors (`n_heads x k`) |
| `6` | `i64_le` | `n_heads * r` | `8 * n_heads * r` | `G_heads` | Per-head dual Mahalanobis witnesses (`0` bytes when `r == 0`) |
| `7` | `i128_le` | `n_heads` | `16 * n_heads` | `tau_heads` | Per-head decision thresholds |
| `8` | `[u8; 32]` | `1` | `32` | `body_sha256` | `SHA-256(bytes[0 .. 40 + payload_len])`, compared with the recomputed digest on load; `file_sha256 = SHA-256(bytes[0 .. 72 + payload_len])` |

---

## 2. Shared Enum Tags and Frame Bounds (`PLATPCR1` and `PLATPCR2`)

- **`mode: u8`**:
  - `0` (`PCR_MODE_SINGLE_SLOT`): requires `n_slots == 1`.
  - `1` (`PCR_MODE_MULTISLOT`): requires `1 <= n_slots <= MAX_PCR_SLOTS` (`4096`).
- **`MAX_PCR_SLOTS = 4096` and `MAX_STREAM_FRAME_BYTES = 67108864` (`64` MiB)**:
  - Any receipt exceeding `MAX_STREAM_FRAME_BYTES` (`64` MiB) or declaring `n_slots > 4096` is rejected before the decoded payload buffers (`z2_slots`, `claimed_codes`) are allocated (`ERR_PCR2_FRAME_TOO_LARGE` / `ERR_STREAM_FRAME_TOO_LARGE` / `ERR_PCR2_DIM_MISMATCH`). A frame within the size limit is read into memory in full before its header is examined.
- **`slot_decision: u8`**:
  - `0` (`PassQuantized`)
  - `1` (`AbstainMargin`)
  - `2` (`RejectNullAnomaly`)
  - `3` (`RejectInSpanShift`)
  - `255` (`0xFF`, `UnevaluatedAfterHalt`): valid only for slots strictly after `halted_slot` in `PCR_MODE_MULTISLOT`.
- **`overall_decision: u8`**:
  - When `mode == 0`: matches `slot_decisions[0]` in `{0, 1, 2, 3}`; `halted_slot` is `0xFFFFFFFF` (`NO_HALTED_SLOT`) iff `overall_decision == 0`, else `0`.
  - When `mode == 1`: `0` (`PassPacket`, `halted_slot == 0xFFFFFFFF`) or `1` (`HaltedSlot`, `halted_slot < n_slots`).

---

## 3. Fixed-Width Receipt (`PLATPCR1` / `.pcr` Version `1`)

`PLATPCR1` provides fixed-width little-endian framing for local unauthenticated workflows. Its SHA-256 trailer detects corruption only; anyone can recompute it. Under any verifier policy requiring an Ed25519 `pubkey`, `--keyring`, `--state-file`, or `min_epoch > 0`, `PLATPCR1` frames are deterministically rejected (`ERR_PCR_UNSIGNED_DOWNGRADE` or `ERR_PCR_STALE_EPOCH`, exit code `1`).

### 3.1 Fixed 72-Byte Header (`[0 .. 72)`)

| Byte Offset | Width (Bytes) | Type | Field | Constraints |
| :--- | :--- | :--- | :--- | :--- |
| `0` | `8` | `[u8; 8]` | `magic` | Exact ASCII `"PLATPCR1"` (`50 4c 41 54 50 43 52 31`) |
| `8` | `4` | `u32_le` | `format_version` | Must equal `1` |
| `12` | `1` | `u8` | `mode` | `0` or `1` |
| `13` | `1` | `u8` | `overall_decision` | Validated against `mode` |
| `14` | `2` | `u16_le` | `reserved` | Must equal `0` |
| `16` | `4` | `u32_le` | `halted_slot` | `0xFFFFFFFF` if passed, else halted slot index |
| `20` | `4` | `u32_le` | `d2` | Must match `.pcrw` `d2` (`>= 1`) |
| `24` | `4` | `u32_le` | `k` | Must match `.pcrw` `k` (`>= 1`) |
| `28` | `4` | `u32_le` | `n_slots` | `1` when `mode == 0`, `1 ..= 4096` when `mode == 1` |
| `32` | `8` | `u64_le` | `payload_len` | Must equal `n_slots + 8 * n_slots * d2 + 16 * n_slots * k` |
| `40` | `32` | `[u8; 32]` | `weights_sha256` | Must match `.pcrw` `file_sha256` |

### 3.2 Payload (`[72 .. 72 + payload_len)`) and Trailing Digest

- `slot_decisions`: `n_slots` bytes (`u8`)
- `z2_slots`: `n_slots * d2` signed `64`-bit integers (`i64_le`)
- `claimed_codes`: `n_slots * k` signed `128`-bit integers (`i128_le`; `0` on non-`PassQuantized` slots)
- `receipt_sha256`: `32` bytes (`SHA-256(bytes[0 .. 72 + payload_len])`)

---

## 4. Signed Compact Varint Receipt (`PLATPCR2` / `.pcr` Version `2`)

`PLATPCR2` provides canonical zigzag-LEB128 payload compression, online conformal `epoch_id` binding, pre-allocation header/body bounds validation, and an optional RFC 8032 PureEdDSA Ed25519 signature. The verifier checks the signature with the cofactorless RFC 8032 equation, `S < L`, canonical encodings of `A` and `R`, and rejection of small-order `A` (Section 4, "Signature Acceptance Rule"). The signature authenticates the producer only if the verifier is given the producer's key through `--pubkey` or `--keyring`. Without either, a signed frame is checked against the key carried in the frame itself, which shows that the frame is self-consistent and nothing about who produced it, and unsigned frames are accepted (Section 8).

### 4.1 Fixed 176-Byte Header (`[0 .. 176)`)

| Byte Offset | Width (Bytes) | Type | Field | Constraints |
| :--- | :--- | :--- | :--- | :--- |
| `0` | `8` | `[u8; 8]` | `magic` | Exact ASCII `"PLATPCR2"` (`50 4c 41 54 50 43 52 32`) |
| `8` | `4` | `u32_le` | `format_version` | Must equal `2` |
| `12` | `1` | `u8` | `mode` | `0` or `1` |
| `13` | `1` | `u8` | `overall_decision` | Validated against `mode` |
| `14` | `1` | `u8` | `auth_flags` | `0` (`PCR2_AUTH_UNSIGNED`) or `1` (`PCR2_AUTH_ED25519`) |
| `15` | `1` | `u8` | `reserved` | Must equal `0` |
| `16` | `4` | `u32_le` | `halted_slot` | `0xFFFFFFFF` if passed, else halted slot index |
| `20` | `4` | `u32_le` | `d2` | Validated `d2 == weights.d2` (`>= 1`) **before** `Vec::resize` |
| `24` | `4` | `u32_le` | `k` | Validated `k == weights.k` (`>= 1`) **before** `Vec::resize` |
| `28` | `4` | `u32_le` | `n_slots` | `1` when `mode == 0`, `1 ..= 4096` (`MAX_PCR_SLOTS`) when `mode == 1` |
| `32` | `8` | `u64_le` | `payload_len` | Exact byte length of variable-length payload (`176 + payload_len + 32 <= 64 MiB`) |
| `40` | `8` | `u64_le` | `epoch_id` | Online calibration/key epoch (`epoch_id >= policy.min_epoch` and `> prev_epoch` under `--state-file`) |
| `48` | `32` | `[u8; 32]` | `weights_sha256` | Must match `.pcrw` `file_sha256` |
| `80` | `32` | `[u8; 32]` | `producer_pubkey` | Canonically encoded Ed25519 public key that is not one of the `8` small-order points (`[8]A != neutral`); keys with a torsion component (mixed order) are accepted, as in RFC 8032; all `0x00` iff `auth_flags == 0` |
| `112` | `64` | `[u8; 64]` | `ed25519_sig` | Canonical RFC 8032 Ed25519 signature `R \|\| S` (all `0x00` iff `auth_flags == 0`) |

### 4.2 Pre-Allocation Guards and Canonical Zigzag-LEB128 Payload (`[176 .. 176 + payload_len)`)

The Rust decoder first applies the frame length limit, the fixed header checks (magic, version, reserved byte, flags, mode), the exact-length check, the SHA-256 trailer, the decision tags, the epoch floor and the signature policy to the buffered frame. (With `--keyring` the epoch floor comes after the signature and the authorization of the weights, because it depends on the producer.) Then, before allocating or resizing `z2_slots` or `claimed_codes`, every `PLATPCR2` decoder enforces:
1. When operator weights are known (`verify`, `stream`, or `--keyring` after matching `weights_sha256`), `d2 == weights.d2` and `k == weights.k` (`ERR_PCR2_DIM_MISMATCH`).
2. `n_slots <= MAX_PCR_SLOTS` (`4096`) and `checked_mul` non-overflow for `z_count = n_slots * d2` and `code_count = n_slots * k` (`ERR_PCR2_DIM_MISMATCH`).
3. Because every zigzag-LEB128 varint encodes in `>= 1` byte, `sd_end = 176 + n_slots <= body_end` and `z_count + code_count <= body_end - sd_end` (`ERR_PCR2_TRUNCATED_PAYLOAD`).

These checks bound the buffers sized from header fields by the length of the frame. When the weights are known, a frame with a wrong `d2` or `k` is refused before any such allocation. In a decode without known weights (`DecodedReceiptV2::from_bytes_verified`) check 1 does not apply, and the bound from check 3 is `8` bytes per `z2_slots` entry and `16` bytes per `claimed_codes` entry, each entry costing at least one payload byte: at most `16` bytes of buffer per payload byte, about `1` GiB for a frame at the `64` MiB limit.

Payload layout once pre-allocation bounds pass:
1. `slot_decisions`: `n_slots` raw `u8` tags (`[176 .. 176 + n_slots)`).
2. `z2_slots`: `n_slots * d2` signed `64`-bit integers encoded sequentially via **canonical `1..=10`-byte zigzag-LEB128**:
   - Zigzag bijection `i64 <-> u64`: `u = ((x << 1) ^ (x >> 63))`, inverse `x = ((u >> 1) ^ -(u & 1))`.
   - At most `10` bytes (`ERR_PCR2_VARINT_OVERFLOW_LEN`), 10th byte `<= 0x01` (`ERR_PCR2_VARINT_OVERFLOW_BITS`), and terminal byte `!= 0x00` on multi-byte values (`ERR_PCR2_NONCANONICAL_VARINT`).
3. `claimed_codes`: `n_slots * k` signed `128`-bit integers encoded sequentially via **canonical `1..=19`-byte zigzag-LEB128**:
   - Zigzag bijection `i128 <-> u128`: `u = ((x << 1) ^ (x >> 127))`.
   - At most `19` bytes (`ERR_PCR2_VARINT128_OVERFLOW_LEN`), 19th byte `<= 0x03` (`ERR_PCR2_VARINT128_OVERFLOW_BITS`), and terminal byte `!= 0x00` on multi-byte values (`ERR_PCR2_NONCANONICAL_VARINT`).
4. **Exact Cursor Termination & Trailing Digest:**
   - Decoding all `z_count + code_count` varints must land at exact offset `176 + payload_len` (`ERR_PCR2_PAYLOAD_TRAILING_BYTES`).
   - Bytes `[176 + payload_len .. 208 + payload_len)` store `receipt_sha256 = SHA-256(bytes[0 .. 176 + payload_len])`.

### 4.3 Domain-Separated RFC 8032 Ed25519 Signing Transcript & Signature Acceptance Rule

When `auth_flags == 1` (`PCR2_AUTH_ED25519`), `ed25519_sig` is computed over the concatenation of a fixed `74`-byte little-endian prefix and the raw `payload_len`-byte payload:

| Prefix Offset | Width (Bytes) | Value |
| :--- | :--- | :--- |
| `0` | `16` | `"PLATPCR2-SIG-V1\0"` (`50 4c 41 54 50 43 52 32 2d 53 49 47 2d 56 31 00`) |
| `16` | `32` | `weights_sha256` |
| `48` | `8` | `epoch_id` (`u64_le`) |
| `56` | `1` | `mode` (`u8`) |
| `57` | `1` | `overall_decision` (`u8`) |
| `58` | `4` | `halted_slot` (`u32_le`) |
| `62` | `4` | `d2` (`u32_le`) |
| `66` | `4` | `k` (`u32_le`) |
| `70` | `4` | `n_slots` (`u32_le`) |

Verification (`ed25519_verify_strict_slices` and `PrecomputedEd25519Pubkey::from_bytes` in Rust, `ed25519_verify_py` in Python) accepts a signature `(R, S)` on message `M` under public key `A` exactly when all four conditions hold over GF(`2^255 - 19`):
1. **Canonical scalar:** `S < L` where `L = 2^252 + 27742317777372353535851937790883648493`. The `S + L` form of a valid signature is rejected.
2. **Canonical encodings of `A` and `R`:** on both `producer_pubkey` and `R`, the field element satisfies `y < 2^255 - 19`, the encoding decodes to a curve point, and the negative-zero form (`x == 0` with `x_sign == 1`) is refused.
3. **Small-order public keys rejected (`is_small_order_pubkey`):** the `8` curve points with `[8]A == (0, 1)` are refused as `A` (`ERR_PCR2_SMALL_ORDER_PUBKEY` during receipt verification; `ERR_KEYRING_INVALID_PUBKEY` during keyring loading). Under such a key the pair `(R = (0, 1), S = 0)` would satisfy condition 4 for every message whose hash scalar `SHA-512(R || A || M) mod L` is a multiple of the order of `A`, for example any multiple of `8`.
4. **Cofactorless group equation:** `[S]B == R + [k]A` with `k = SHA-512(R || A || M) mod L`, checked exactly in projective coordinates, with no multiplication by the cofactor `8`. This is the equation RFC 8032 section 5.1.7 gives as sufficient.

What the rule does not reject:
- A public key of **mixed order** (a prime-order point plus a small-order point, that is, a key with a torsion component) is accepted as `A`. Only the `8` small-order points themselves are refused, so "not of small order" is the accurate description of an accepted key; "non-torsion" is not.
- An `R` of **small order** (the identity included) or of **mixed order** is accepted when condition 4 holds.

Because the equation is cofactorless, a signature that satisfies only the cofactored equation `[8][S]B == [8]R + [8][k]A` is rejected. A verifier that uses the cofactored equation can therefore disagree with this one. This can happen under a mixed-order key, and under a prime-order key when `R` is of small or mixed order.

What was tested: the Rust self-test compares public key and signature for the RFC 8032 section 7 test vectors TEST 1, TEST 2, TEST 3 and TEST SHA(abc), and checks rejection of the `S + L` form, of the `8` small-order keys, and of the two non-canonical point encodings. `tools/diff_check.py` and `python/tests/test_fast_cert.py` compare both the Rust and the Python implementation with the expected public keys and signatures of TEST 1, TEST 2 and TEST 3. The repository's tests contain no case for a mixed-order key. The only small-order `R` in them is the neutral point, and the only non-canonical encodings of `R` are the three of that point. No vector set other than these RFC 8032 vectors is part of any gate (none of the published edge-case sets for mixed-order keys or small-order `R`, for example); beyond those vectors the gates compare the Rust and Python implementations with each other. The Wycheproof vectors, which do contain such cases, were run once outside the repository: `SECURITY.md` gives the result.

Scalar multiplication selects table entries with branchless masks (`ct_select_affine_niels` / `ct_select_ext_point`). Verification handles public data only, so nothing depends on that. It is not a statement about the signing routines shipped beside the verifier, which are not constant time (Section 8).

---

## 5. Persistent Streaming Protocol (`platonic-verify stream`)

Command invocations:

```text
platonic-verify stream --weights <path.pcrw> [--pubkey <hex64>] [--min-epoch <u64>] [--monotonic-epochs] [--state-file <state.json>] [--max-frame-bytes <usize>] [--json]
platonic-verify stream --keyring <keyring.json> [--min-epoch <u64>] [--monotonic-epochs] [--state-file <state.json>] [--max-frame-bytes <usize>] [--json]
```

`--pubkey` is optional, as in the program's own usage text. Pass it, or use `--keyring`, whenever the signature is meant to show who produced a receipt: in `--weights` mode without `--pubkey` the daemon accepts `PLATPCR1` frames, unsigned `PLATPCR2` frames and `PLATPCR2` frames signed by any key (Section 8).

1. **Startup:** Checks the SHA-256 integrity trailer of `<path.pcrw>` (or of every spoke `.pcrw` in `<keyring.json>`), optionally acquires an OS-level exclusive advisory lock (`std::fs::File::try_lock`) on `<state.json>.lock` and validates `<state.json>` if it exists (a missing file is an empty ratchet, Section 8), pre-computes column-major projection tables and, with `--keyring`, the radix-`16` Ed25519 tables of the registered keys, and pre-allocates reusable scratch buffers. In `--weights` mode, passing `--monotonic-epochs` or `--state-file` without `--pubkey <hex64>` fails closed immediately (`ERR_CLI_RATCHET_REQUIRES_PINNED_KEY`, exit code `1`).
2. **Frame Wire Protocol (`stdin -> stdout`):**
   - Length-prefixed frames: `frame_len: u32_le` (`4` B) followed by `frame_len` raw `PLATPCR1` or `PLATPCR2` bytes.
   - Clean `EOF` at a `4`-byte frame boundary flushes `stdout`, closes `<state.json>.lock` (automatically releasing the OS-level advisory lock, which is also reclaimed by the kernel on `SIGTERM` or `SIGKILL`), and exits `0`.
   - Maximum allowed frame size defaults to `MAX_STREAM_FRAME_BYTES = 67108864` (`64` MiB, configurable downward via `--max-frame-bytes` in both `stream` and one-shot `verify`; one-shot `verify` enforces the bound via `fstat` + `Read::take(max_bytes + 1)` before allocating or reading full receipt files, rejecting oversized inputs with `ERR_PCR2_FRAME_TOO_LARGE`). In `stream`, the frame buffer is sized from the length header before the body is read, so a header within the limit brings the daemon to that many bytes of resident memory even if no body follows. Measured on the machine named in Section 8, as the peak resident set size the operating system reports for the daemon process (`ru_maxrss`, five runs of each case): about `69` MB for a `64` MiB header with no body, against `2` to `3` MB for small input (about `2` MB for a `1` KiB header with no body and for one unsigned frame; between `2` and `3` MB for one signed frame of `217` bytes and for `100` such frames). The limit is therefore also the amount of memory a sender can claim with `4` bytes.
   - If `frame_len == 0` (`ERR_STREAM_EMPTY_FRAME`) or `frame_len > max_frame_bytes` (`ERR_STREAM_FRAME_TOO_LARGE`), the daemon emits one error line (`exit_code = 1`), flushes `stdout`, and stays alive. It reads no payload bytes for that frame and does not skip any: the next `4` bytes on `stdin` are taken as the next length header.
   - **Sender obligation for oversize frames.** A sender MUST NOT transmit the body of a frame longer than the receiver's limit. It sends the `4`-byte length header alone, as the bundled Python client does, or it does not send the frame. A sender that does transmit the body desynchronizes the stream: the daemon parses the body's bytes as length headers and frames, and its later verdict lines no longer correspond to the sender's frames (Section 8).
   - **Pairing verdicts with frames.** The daemon writes one JSON line per length header it reads, in order, with or without `--json`: in `stream` the flag changes only how an error at start-up is reported (a JSON line on `stdout` with it, a text line on `stderr` without it). Lines carry no frame index. Lines for accepted frames include `receipt_sha256`; error lines do not.
   - **Exit status.** The daemon's own exit status says how the stream ended, not what the frames contained: it is `0` after a clean `EOF` even if every frame was rejected. Per-frame results are in the verdict lines.

---

## 6. Multi-Producer Ed25519 Keyring (`--keyring`) and Persistent Epoch Ratchet (`--state-file`)

### 6.1 Strict Keyring JSON Manifest Schema (`platonic_keyring_v1`)

```json
{
  "schema_version": "platonic_keyring_v1",
  "monotonic_epochs": false,
  "spokes": [
    {
      "spoke_id": "qwen25_72b",
      "pubkey": "<64-char hex canonically encoded Ed25519 public key, not of small order>",
      "weights_pcrw_path": "qwen25_72b.pcrw",
      "weights_sha256": "<optional 64-char hex file_sha256 pin>",
      "min_epoch": 1
    }
  ]
}
```

1. **Strict JSON & Key Checks:** Depth `<= 16`, no floats (`ERR_KEYRING_FLOAT_FORBIDDEN`), no duplicate keys (`ERR_KEYRING_DUPLICATE_JSON_KEY`), no unknown fields (`ERR_KEYRING_UNKNOWN_FIELD`), and public keys that are canonically encoded and not of small order (`ERR_KEYRING_INVALID_PUBKEY`; mixed-order keys are accepted, see Section 4, "Signature Acceptance Rule"). A producer with several weights files has the list `weights_pcrw_paths` in place of `weights_pcrw_path`. Its optional pins are then the list `allowed_weights_sha256`, with one digest per path in the same order.
2. **Producer-Weights Authorization:** `PLATPCR1` (`ERR_PCR_UNSIGNED_DOWNGRADE`), unsigned `PLATPCR2` (`ERR_PCR2_MISSING_SIGNATURE`), and small-order `producer_pubkey` (`ERR_PCR2_SMALL_ORDER_PUBKEY`) fail closed with exit code `1`. `weights_sha256` must belong to the `authorized_weights` set of the producer whose registered key verified the signature (`ERR_KEYRING_WEIGHTS_UNAUTHORIZED`).

The keyring is an operator file and is treated as trusted input: it is read without a size limit, and so are `--weights` and `--state-file`.

### 6.2 Persistent Atomic Epoch Ratchet (`EpochRatchetStore` / `--state-file`)

One-shot `platonic-verify verify` is stateless across process invocations unless `--state-file <path>` is supplied:
- Passing `--monotonic-epochs` to one-shot `platonic-verify verify`, **or** passing a `<keyring.json>` manifest with `"monotonic_epochs": true` to one-shot `platonic-verify verify`, **without** `--state-file` fails closed immediately with `ERR_CLI_MONOTONIC_REQUIRES_STATE_FILE` (exit code `1`).
- In `--weights` mode (both one-shot `verify` and `stream`), passing `--state-file` or `--monotonic-epochs` **without** `--pubkey <hex64>` fails closed immediately with `ERR_CLI_RATCHET_REQUIRES_PINNED_KEY` (exit code `1`). Otherwise a sender could evade the ratchet by signing each frame with a fresh key and could grow `<state.json>` with keys of its own choosing.
- When `--state-file <path>` is passed (with `--keyring`, or with `--weights --pubkey <hex64>`), the parent directory of `<path>` must be owned by and restricted to trusted principals and must not be writable by untrusted users. `EpochRatchetStore::load_locked` rejects symlinks and directories on both `<path>.lock` and `<path>` (`ERR_STATE_FILE_CORRUPT`) — combining `symlink_metadata` pre-checks with `O_NOFOLLOW` (`OpenOptionsExt::custom_flags`) on Unix platforms when opening `<path>.lock` and `<path>`, so that on Unix a symlink put in place after the pre-check is refused at open; other platforms run only the pre-checks, which leaves a window between check and open — acquires an OS-level exclusive advisory lock on `<path>.lock` via `std::fs::File::try_lock()` (retrying up to `50` times at `10 ms` intervals, returning `ERR_STATE_FILE_LOCKED` on contention), and never unlinks `<path>.lock` on drop (so `SIGTERM` or `SIGKILL` immediately releases the kernel lock for subsequent processes). It then strictly parses `<path>` if present:

```json
{"version":1,"producers":{"<64-char lowercase hex pubkey>":7}}
```

- **A missing state file is an empty ratchet.** If `<path>` does not exist, no epoch is recorded for any producer, and every epoch at or above `--min-epoch` is accepted again. Losing or deleting the file re-opens replay of every epoch accepted so far (Section 8).
- **Fail-Closed Corruption Handling:** Empty, truncated, non-JSON, wrong-version, float-valued, or small-order-pubkey state files fail closed with `ERR_STATE_FILE_CORRUPT` (exit code `1`) **without overwriting or modifying `<path>`**, automatically releasing the kernel advisory lock on `<path>.lock` upon process exit. The file has no integrity protection of its own: a well-formed file with a lowered epoch is accepted as it stands.
- **Cross-Restart Monotonicity & Staged Atomic Commit:** Every verified receipt from `producer_pubkey` must satisfy `epoch_id > prev_epoch` (`ERR_PCR2_NON_MONOTONIC_EPOCH` on replay or regression; `stream` can report it as `ERR_PCR2_STALE_EPOCH` when `--monotonic-epochs` or a monotonic keyring applies, so treat the two codes alike). `EpochRatchetStore::advance_and_commit_atomic` stages candidate producer state, writes `<path>.tmp.<pid>.<seq>`, flushes via `File::sync_all()`, and atomically commits via `fs::rename` over `<path>`, mutating in-memory `producers` **only after** `fs::rename` succeeds (`ERR_STATE_FILE_COMMIT` leaves in-memory state unchanged). After the rename the parent directory is synced on a best-effort basis: an error from that sync is ignored, so after a power loss the newest epoch may be missing from disk.

---

## 7. Exit Codes

The table gives the exit status of `--self-test` and of one-shot `verify`. `stream` reports the same codes per frame in its verdict lines; its own exit status is `0` after a clean end of input and `1` when the input ends inside a length header or a frame, or cannot be read, or when start-up fails (a bad flag, or a weights, keyring or state file that cannot be read or is invalid).

| Exit Code | Constant | Meaning |
| :--- | :--- | :--- |
| `0` | `EXIT_OK` | `.pcrw` SHA-256, `.pcr`/`PLATPCR2` SHA-256, Ed25519 / `--keyring` authorization, `--min-epoch` / `--state-file` ratchet policy, and exact `i128` + `u256`/`u512` arithmetic replay all succeeded, each as far as the given flags request it: without `--pubkey` or `--keyring` no producer key is checked, and replay across runs is detected only with `--state-file` |
| `1` | `EXIT_TAMPER_OR_CORRUPT` | Invalid CLI flag/IO/keyring/state-file JSON (`ERR_CLI_RATCHET_REQUIRES_PINNED_KEY`, `ERR_CLI_MONOTONIC_REQUIRES_STATE_FILE`, `ERR_STATE_FILE_CORRUPT`, `ERR_STATE_FILE_LOCKED`), truncated/oversized frame or pre-alloc dimension mismatch (`ERR_PCR2_DIM_MISMATCH`, `ERR_PCR2_TRUNCATED_PAYLOAD`), bad magic/version/reserved bits (`ERR_PCRW_UNSUPPORTED_VERSION`), non-canonical varint, SHA-256 mismatch, Ed25519 failure (`S >= L`, `y >= p`, `ERR_PCR2_SMALL_ORDER_PUBKEY`, unknown pubkey, unauthorized `.pcrw`, unsigned downgrade), stale/replayed `epoch_id` (`ERR_PCR2_STALE_EPOCH`, `ERR_PCR2_NON_MONOTONIC_EPOCH`), or `.pcrw` commitment mismatch |
| `2` | `EXIT_DECISION_MISMATCH` | Valid framing, digests, and signatures, but claimed `overall_decision`, `halted_slot`, `slot_decisions`, or `claimed_codes` disagrees with exact replay |
| `3` | `EXIT_OVERFLOW` | Valid framing, digests, and signatures, but an intermediate accumulator overflowed signed `128`-bit `i128` during replay |

Code `0` says that the receipt is valid as far as the given flags check it. It does not say that the gate passed the vector: a receipt that records a rejection or an abstention also gives code `0`. Read `decision`.

Code `1` covers both a rejected receipt and a usage or I/O error; the `error` field tells them apart.

`platonic-verify --help` prints all flags. `--help` counts only as the first word or directly after `verify` or `stream`, and `--self-test` only alone or with `--json`. Anywhere else each is an option's value or an unknown argument, so neither can turn a verification into a run that exits with `0`. `--repeat <N>` with `N` above `1` carries out the whole check `N` more times and reports the median times; it does not change the verdict. In the JSON line of one-shot `verify`, `verify_us` is the time of the arithmetic alone; in a line of `stream` it is the time of all checks on the frame.

Some runs end outside the table. An argument that is not valid UTF-8, or a `--repeat` value too large for memory, ends the process with code `101` or an abort before any verdict and before the state file is written. One-shot `verify` writes its verdict to `stdout` with `println!` (without `--json`, an error goes to `stderr` instead); if the write to `stdout` fails, as it does when `stdout` is a pipe or socket whose reader has gone away, the process panics and exits with code `101`, and under `--state-file` the epoch has already been committed by then (Section 8).

---

## 8. Known Limitations

Version `v2.0.0` has the limitations below. They are documented here and are not fixed in this version. Each paragraph gives the behaviour as it was observed on the release tree (macOS on arm64, rustc 1.99.1) and what a user can do about it. The observations were not repeated on another platform or with another compiler, and timing side channels were not measured.

1. **Without `--pubkey` or `--keyring`, verification shows that a receipt is self-consistent and nothing more.** In `--weights` mode without `--pubkey`, `verify` and `stream` accept `PLATPCR1` frames, unsigned `PLATPCR2` frames, and `PLATPCR2` frames signed by any key: the signature is checked against the `producer_pubkey` carried in the same frame. A receipt signed with an arbitrary key exits `0` and reports `"ed25519_verified":true`, and the text output does not say that the key was not pinned. Anyone can produce such a receipt. *What to do:* always pass `--pubkey <hex64>` or `--keyring <keyring.json>`. With a pinned key the same receipt is refused with `ERR_PCR2_PUBKEY_MISMATCH`, an unsigned `PLATPCR2` frame with `ERR_PCR2_MISSING_SIGNATURE`, and a `PLATPCR1` frame with `ERR_PCR_UNSIGNED_DOWNGRADE`.

2. **A stream desynchronizes if the body of an oversize frame is sent.** After `ERR_STREAM_FRAME_TOO_LARGE` the daemon does not consume the frame's body (Section 5). If the sender transmitted it, the body's bytes are read as the following length headers and frames. In a test with `--max-frame-bytes` set just above one honest frame, the sender wrote two frames (an oversize frame whose body contained a validly signed frame, then a tampered frame) and the daemon wrote four lines: `ERR_STREAM_FRAME_TOO_LARGE`, an accepted frame, `ERR_STREAM_EMPTY_FRAME`, `ERR_PCR2_SHA256_MISMATCH`. A consumer that pairs lines with frames by position reads the second line, an acceptance, as the verdict for the tampered frame. The embedded frame must itself verify under the pinned key, so this attributes a verdict to the wrong frame; it does not get an unsigned or forged frame accepted. *What to do:* never send the body of a frame larger than the receiver's limit (send the header alone, as the bundled Python clients do, or drop the frame); do not lower `--max-frame-bytes` on a daemon whose sender does not know the lower limit; match accepted lines to frames by `receipt_sha256` and not by position; treat an `ERR_STREAM_FRAME_TOO_LARGE` line as a reason to end the stream and start a new daemon. The bundled Python clients let calls from several threads take turns, raise `ERR_STREAM_DESYNCHRONIZED` on every call that follows an unfinished one, and compare the `receipt_sha256` of an accepting line with the frame they sent.

3. **The C-FFI entry points trust the pointers they are given.** `src/lib.rs` exports `40` `extern "C"` functions, and the `39` that take a pointer are marked `unsafe`. They reject null and misaligned pointers but cannot detect a dangling one: in a test, a call with a dangling pointer ended in a segmentation fault. The `217` `unsafe` blocks inside these functions and their helpers carry no per-block safety comments. In-process calls from Python (`ctypes`, `platonic/fast_cert.py`) reach the crate only through this shim, so "forbids `unsafe`" describes the arithmetic, parsing and signature modules and the standalone binary, not in-process calls made from Python. The Python package also runs the standalone binary as a child process (`verify_receipt_cli` and the stream verifier classes in `platonic/receipt_codec.py`); those runs do not pass through the shim. *What to do:* from Rust, call the modules `arith`, `ed25519` and `receipt` directly; from C or Python, uphold the pointer contract stated under "Rust Modules & C-FFI Boundary".

4. **The signing routines are not constant time and do not erase secrets.** The crate and the Python package export Ed25519 signing: `ed25519_sign` and `ed25519_sign_slices` in Rust, `platonic_ed25519_sign` in the C interface, and `fast_ed25519_sign`, `PcrV2Signer` and `ed25519_sign_py` in Python. The first two of these Python names call the Rust code; `PlatonicHubSwitchboard` signs with the `PcrV2Signer` that a `HubSpokeRegistration` makes from its weights and its `signing_seed` and then keeps. `encode_receipt_pcr_v2_raw`, `mint_single_slot_receipt_pcr_v2` and `mint_multislot_receipt_pcr_v2`, and in Python also `encode_receipt_pcr_v2`, sign too when they get a `signing_seed`: with `ed25519_sign_slices` in Rust, and with `ed25519_sign_py` in Python. Four functions only compute the public key from a secret seed: `ed25519_pubkey_from_seed` in Rust, `platonic_ed25519_pubkey_from_seed` in the C interface, and `fast_ed25519_pubkey_from_seed` and `ed25519_pubkey_from_seed_py` in Python. In Rust, the arithmetic modulo `L` branches and loops on values derived from the nonce and the secret scalar. `ed25519_sign_py` and `ed25519_pubkey_from_seed_py` use plain double-and-add on big integers. No seed or scalar is cleared from memory after use. This was established by reading the code; no timing measurement was made. *What to do:* use the bundled signing only with keys that protect nothing (tests, fixtures, experiments). For a key that matters, produce the Ed25519 signature over the signing transcript of Section 4 with an audited implementation.

5. **Replay protection lasts only as long as the state file.** A missing `<state.json>` is loaded as an empty ratchet. In a test, epoch `7` was accepted, its replay was refused with `ERR_PCR2_NON_MONOTONIC_EPOCH`, the state file was deleted, and the replay was then accepted with exit `0`. The same happened after the recorded epoch was edited from `7` to `6`. The file has no integrity protection beyond filesystem permissions. An error from the directory sync that follows a commit is ignored, so a power loss can lose the newest epoch. Each commit replaces the file by a new one with default permissions. A user who can read `<state.json>.lock` can hold the lock and so block the verifier (`ERR_STATE_FILE_LOCKED`). A verifier killed during a commit can leave a `<state.json>.tmp.*` file, which can be deleted while no verifier is running. On non-Unix platforms the files are opened without `O_NOFOLLOW` (read from the source; not run on such a platform). The ratchet is also local to one verifier: the signed transcript (Section 4) names no intended verifier, so a receipt consumed by one verifier is new to another verifier that keeps a different state file. *What to do:* keep the state file on durable storage in a directory that only the verifier's account can read and write; treat a missing state file as an incident and not as a first run, and restart with `--min-epoch` set above the last epoch known to have been accepted; run the stateful modes on Unix.

6. **A `stdout` that cannot be written can consume a receipt without delivering a verdict.** One-shot `verify` commits the epoch to the state file and then prints the verdict. With `stdout` a pipe whose reader had gone away, the write failed, the process panicked and exited with code `101`, the state file recorded the epoch, and a retry of the same receipt was refused with `ERR_PCR2_NON_MONOTONIC_EPOCH`; a Unix socket whose peer had closed gave the same result. If descriptor `1` is closed outright, the run exits with its normal code and writes nothing to `stdout`; the epoch is committed in that case too, and the exit code is all that is delivered. In `stream` mode write errors are ignored: with `stdout` a pipe whose reader had gone away, the daemon processed three frames, advanced the state file to the last epoch, and exited `0` without having delivered any line; with descriptor `1` closed the result was the same. *What to do:* give the verifier a `stdout` that stays open and read it to the end; treat any exit code of one-shot `verify` other than `0` to `3` as "no verdict"; after such a failure under `--state-file`, assume the epoch was consumed.

7. **The Rust toolchain is not pinned.** `Cargo.toml` declares `rust-version = "1.89"` because the ratchet uses `std::fs::File::try_lock`, which the standard library documentation lists as stable since that release; with an older compiler Cargo is expected to refuse the crate (not tried). With Rust 1.89.0 the crate's own tests and its self-test were run and passed (Linux, x86_64). Nothing pins an exact toolchain: there is no `rust-toolchain` file, and `Cargo.lock` is not committed (the crate has no dependencies). The observations in this section were made with rustc 1.99.1 only. Builds of the same source in different directories did not produce the same files: the shared library that the Python package loads differed between every two directories tried, and the `platonic-verify` binary differed where the paths of the two directories differed in length and was the same where they had the same length. Builds with different compilers should be expected to differ as well. *What to do:* build with Rust 1.89 or later and record `rustc --version` next to any binary or benchmark figure you keep.

8. **Operator files are trusted input.** `--weights`, `--keyring` and `--state-file` are read in full with no size limit, and the keyring parser takes time quadratic in the length of a JSON string: with one string of `500000` characters in the keyring, the verifier took about four seconds to answer. The programs check the form of a weights file, not whether its values make sense: with `s_mah = 0`, for example, a receipt can verify with `PassQuantized` and mean nothing, because the theorem behind a pass assumes `s_mah > 0`. *What to do:* give the verifier only files you wrote yourself, and do not let another party choose them.

9. **The Python verifier refuses more than the Rust program.** `verify_receipt_python`, `verify_receipt_keyring_python` and the encoder `encode_weights_pcrw` stop with `ERR_ARITHMETIC_OVERFLOW` (code `3`) when an intermediate value does not fit signed `128`-bit. The Rust program holds some of these values in `u256` or `u512` and gives a decision. The Python keyring reader insists on `schema_version`, which the Rust reader does not, and for some malformed files (nesting deeper than `16`, for example) the two report different error codes. In the pre-release review no receipt was found that Python accepts and the Rust program refuses under the same key, weights and settings. *What to do:* treat the Rust program as the reference; where the two disagree, its answer counts.
