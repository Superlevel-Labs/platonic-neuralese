"""Pure-stdlib Python SDK facade for Platonic Neuralese.

Classes that check their arguments and raise an `ERR_*` error on malformed input. They call the
Rust kernel through `platonic.fast_cert`, the exact hub-and-spoke composition of
`platonic.frontier_hub_cert`, and the `PLATPCR2` receipt codec and `--keyring` stream verifier of
`platonic.receipt_codec`. The kernel's arithmetic, receipt and Ed25519 modules are compiled with
`#![forbid(unsafe_code)]`; the C-ABI layer through which Python calls them (`lib.rs`) is not, and
it contains `unsafe` blocks.

  - `DualShiftFirewallGate`: 4-regime quantized Stiefel + Mahalanobis + in-span shift gate.
  - `OnlineConformalTracker`: distribution-free integer Adaptive Conformal Inference (`ACI`) state.
  - `HybridMultiSlotBus`: `L`-slot 2-tier `FastLatent` + deterministic `FallbackText` router.
  - `PcrV2Signer`: RFC 8032 Ed25519 + canonical zigzag-LEB128 `PLATPCR2` receipt minter.
  - `PcrV2StreamVerifier`: persistent single-operator `platonic-verify stream` context manager.
  - `PcrV2KeyringStreamVerifier`: persistent multi-producer `platonic-verify stream --keyring` context manager.
  - `HubSpokeRegistration` / `PlatonicHubSwitchboard`: `O(M)` canonical Stiefel hub switchboard with
    outlier-gated Mahalanobis transport, a fallback route that sends a fixed token sequence per
    safety class in place of free text, and multi-producer Ed25519 keyring streaming verification.

Imports no third-party package: neither `numpy`, `scipy` nor `torch` is needed.
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
from pathlib import Path
import sys
from typing import Any

from platonic.fast_cert import (
    FirewallEvaluation,
    PackedMatrix,
    PackedVector,
    fast_aci_run_stream,
    fast_aci_step,
    fast_aci_step_clamped,
    fast_batch_dual_firewall_mt,
    fast_clip_vec_outliers,
    fast_ed25519_pubkey_from_seed,
    fast_ed25519_sign,
    fast_evaluate_dual_firewall,
    fast_evaluate_multislot_bus,
    fast_hub_spoke_transport_cert,
    fast_outlier_gated_mahalanobis_cert,
    pack_matrix,
    pack_vector,
)
from platonic.frontier_hub_cert import (
    canonical_schema_of_class,
    compose_hub_tight_triangle_bound,
    compose_hub_transitive_iso_bound,
    hub_encode as _ref_hub_encode,
    hub_triangle_envelope_cert,
)
from platonic.receipt_codec import (
    EXIT_TAMPER_OR_CORRUPT,
    FORMAT_VERSION_V2,
    KeyringStreamReceiptVerifier,
    MULTI_OVERALL_HALTED_SLOT,
    MULTI_OVERALL_PASS_PACKET,
    NO_HALTED_SLOT,
    PCR2_AUTH_ED25519,
    PCR2_MAGIC,
    PCR_MODE_MULTISLOT,
    PCR_MODE_SINGLE_SLOT,
    SLOT_DECISION_PASS_QUANTIZED,
    SLOT_DECISION_UNEVALUATED,
    StreamReceiptVerifier,
    _PCR2_HEADER_STRUCT,
    _flatten_mat_i64,
    _replay_head_checked_i128,
    build_pcr2_sig_prefix,
    decode_weights_pcrw,
    encode_weights_pcrw,
    encode_zigzag_leb128_i128,
    encode_zigzag_leb128_i64,
    verify_receipt_cli,
    verify_receipt_keyring_cli,
    verify_receipt_keyring_python,
    verify_receipt_python,
    write_keyring_bundle_dir,
)

sys.dont_write_bytecode = True

_U32_MAX: int = 0xFFFFFFFF
_U64_MAX: int = 0xFFFFFFFFFFFFFFFF


def _require_sdk_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"ERR_INVALID_INT: {name} must be exact int, got {type(val).__name__}")
    return val


def _packet_wire_bytes(packet: Sequence[Sequence[int]], bits_per_coord: int) -> int | None:
    """Bytes of a packet at `bits_per_coord` signed bits per value; None if a value does not fit."""
    limit = 1 << (bits_per_coord - 1)
    if any(not -limit <= val < limit for row in packet for val in row):
        return None
    return (sum(len(row) for row in packet) * bits_per_coord + 7) // 8


def _require_nonneg_sq(val: Any, name: str) -> int:
    iv = _require_sdk_int(val, name)
    if iv < 0:
        raise ValueError(f"ERR_NEGATIVE_SQ_THRESHOLD: {name} must be >= 0, got {iv}")
    return iv


def _normalize_32_bytes(value: bytes | bytearray | memoryview | str, what: str) -> bytes:
    """Return the 32 bytes of a seed or public key; `what` (`SEED`, `PUBKEY`) names it in the error code."""
    if isinstance(value, str):
        if len(value) != 64:
            raise ValueError(f"ERR_INVALID_{what}_HEX: expected 64 hex chars, got {len(value)}")
        try:
            raw = bytes.fromhex(value)
        except ValueError as exc:
            raise ValueError(f"ERR_INVALID_{what}_HEX: non-hexadecimal character") from exc
        if len(raw) != 32:
            raise ValueError(f"ERR_INVALID_{what}_HEX: decoded length != 32")
        return raw
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        if len(raw) != 32:
            raise ValueError(f"ERR_INVALID_{what}_LEN: expected 32 bytes, got {len(raw)}")
        return raw
    raise ValueError(f"ERR_INVALID_{what}_TYPE: expected 32 bytes or 64 hex chars, got {type(value).__name__}")


class DualShiftFirewallGate:
    """Pre-packed 4-regime `DualShiftFirewall` runtime gate (`PassQuantized` / `AbstainMargin` /
    `RejectNullAnomaly` / `RejectInSpanShift`).
    """

    def __init__(
        self,
        *,
        Q: Sequence[Sequence[int]],
        W: Sequence[Sequence[int]],
        W_span: Sequence[Sequence[int]],
        mu_span: Sequence[int],
        h: Sequence[int],
        g: Sequence[int],
        s: int,
        s_mah: int,
        s_span: int,
        q: int,
        tau: int,
        eps_mah_sq: int,
        eps_iso_sq: int,
        eps_null_sq: int,
        eps_span_sq: int,
    ) -> None:
        self.Q: PackedMatrix = pack_matrix(Q, "Q")
        self.W: PackedMatrix = pack_matrix(W, "W")
        self.W_span: PackedMatrix = pack_matrix(W_span, "W_span")
        if (
            self.Q.rows == 0
            or self.Q.cols == 0
            or self.W.rows == 0
            or self.W.cols == 0
            or self.W_span.rows == 0
            or self.W_span.cols == 0
        ):
            raise ValueError("ERR_EMPTY_MAT: Q, W, and W_span must be non-empty")

        self.d2: int = self.Q.rows
        self.k: int = self.Q.cols
        self.r: int = self.W.rows
        self.r_span: int = self.W_span.rows
        if self.W.cols != self.k or self.W_span.cols != self.k:
            raise ValueError("ERR_DIM_MISMATCH: W and W_span cols must match Q cols (k)")

        self.mu_span: PackedVector = pack_vector(mu_span, "mu_span")
        self.h: PackedVector = pack_vector(h, "h")
        self.g: PackedVector = pack_vector(g, "g")
        if len(self.mu_span) != self.k or len(self.h) != self.k or len(self.g) != self.r:
            raise ValueError("ERR_DIM_MISMATCH: mu_span/h/g length mismatch")

        self.s: int = _require_sdk_int(s, "s")
        self.s_mah: int = _require_sdk_int(s_mah, "s_mah")
        self.s_span: int = _require_sdk_int(s_span, "s_span")
        self.q: int = _require_sdk_int(q, "q")
        self.tau: int = _require_sdk_int(tau, "tau")
        self.eps_mah_sq: int = _require_nonneg_sq(eps_mah_sq, "eps_mah_sq")
        self.eps_iso_sq: int = _require_nonneg_sq(eps_iso_sq, "eps_iso_sq")
        self.eps_null_sq: int = _require_nonneg_sq(eps_null_sq, "eps_null_sq")
        self.eps_span_sq: int = _require_nonneg_sq(eps_span_sq, "eps_span_sq")
        if self.s <= 0 or self.s_mah <= 0 or self.s_span <= 0 or self.q <= 0:
            raise ValueError("ERR_NONPOSITIVE_SCALE: s, s_mah, s_span, and q must be > 0")

    def evaluate(self, z2: Sequence[int]) -> FirewallEvaluation:
        """Evaluate single-slot 4-regime `evaluateDualFirewall`."""
        dec, code, fast = fast_evaluate_dual_firewall(
            self.Q,
            self.W,
            self.W_span,
            self.mu_span,
            self.h,
            self.g,
            self.s,
            self.s_mah,
            self.s_span,
            self.q,
            self.tau,
            self.eps_mah_sq,
            self.eps_iso_sq,
            self.eps_null_sq,
            self.eps_span_sq,
            z2,
        )
        return FirewallEvaluation(dec, code, fast)

    def evaluate_with_thresholds(
        self,
        z2: Sequence[int],
        *,
        eps_mah_sq: int | None = None,
        eps_null_sq: int | None = None,
        eps_span_sq: int | None = None,
    ) -> FirewallEvaluation:
        """Evaluate `z2` overriding online conformal thresholds `(eps_mah_sq, eps_null_sq, eps_span_sq)`."""
        em = self.eps_mah_sq if eps_mah_sq is None else _require_nonneg_sq(eps_mah_sq, "eps_mah_sq")
        en = (
            self.eps_null_sq
            if eps_null_sq is None
            else _require_nonneg_sq(eps_null_sq, "eps_null_sq")
        )
        es = (
            self.eps_span_sq
            if eps_span_sq is None
            else _require_nonneg_sq(eps_span_sq, "eps_span_sq")
        )
        dec, code, fast = fast_evaluate_dual_firewall(
            self.Q,
            self.W,
            self.W_span,
            self.mu_span,
            self.h,
            self.g,
            self.s,
            self.s_mah,
            self.s_span,
            self.q,
            self.tau,
            em,
            self.eps_iso_sq,
            en,
            es,
            z2,
        )
        return FirewallEvaluation(dec, code, fast)

    def evaluate_batch(
        self,
        z2_batch: Any,
        *,
        n_threads: int = 0,
    ) -> tuple[list[tuple[str, list[int] | None]], int]:
        """Evaluate a batch of `z2` vectors across `n_threads` worker threads of the Rust kernel."""
        return fast_batch_dual_firewall_mt(
            self.Q,
            self.W,
            self.W_span,
            self.mu_span,
            self.h,
            self.g,
            self.s,
            self.s_mah,
            self.s_span,
            self.q,
            self.tau,
            self.eps_mah_sq,
            self.eps_iso_sq,
            self.eps_null_sq,
            self.eps_span_sq,
            z2_batch,
            n_threads=n_threads,
        )

    def export_weights_pcrw(self) -> bytes:
        """Serialize the parameters into a `PLATWT01` (`.pcrw`) bundle with a SHA-256 checksum.

        The checksum detects corruption. It does not show who made the bundle.
        """
        return encode_weights_pcrw(
            Q=self.Q,
            W=self.W,
            W_span=self.W_span,
            mu_span=self.mu_span,
            h=self.h,
            g=self.g,
            tau=self.tau,
            s=self.s,
            s_mah=self.s_mah,
            s_span=self.s_span,
            q=self.q,
            eps_mah_sq=self.eps_mah_sq,
            eps_iso_sq=self.eps_iso_sq,
            eps_null_sq=self.eps_null_sq,
            eps_span_sq=self.eps_span_sq,
        )


class OnlineConformalTracker:
    """Distribution-free integer Adaptive Conformal Inference (`ACI`) tracker (`Platonic.OnlineConformal`)."""

    def __init__(
        self,
        theta0: int,
        *,
        gamma: int,
        p_alpha: int,
        q_alpha: int,
        theta_min: int | None = None,
        theta_max: int | None = None,
    ) -> None:
        self._theta0: int = _require_sdk_int(theta0, "theta0")
        self._gamma: int = _require_sdk_int(gamma, "gamma")
        self._p_alpha: int = _require_sdk_int(p_alpha, "p_alpha")
        self._q_alpha: int = _require_sdk_int(q_alpha, "q_alpha")
        if self._gamma <= 0 or self._p_alpha <= 0 or self._p_alpha >= self._q_alpha:
            raise ValueError(
                f"ERR_INVALID_ACI_PARAMS: require gamma > 0 and 0 < p_alpha < q_alpha, "
                f"got gamma={self._gamma}, p_alpha={self._p_alpha}, q_alpha={self._q_alpha}"
            )
        if (theta_min is None) != (theta_max is None):
            raise ValueError(
                "ERR_PARTIAL_CLAMP_BOUNDS: theta_min and theta_max must both be set or both be None"
            )
        self._clamped: bool = theta_min is not None and theta_max is not None
        if self._clamped:
            tmin = _require_sdk_int(theta_min, "theta_min")
            tmax = _require_sdk_int(theta_max, "theta_max")
            if tmin > tmax:
                raise ValueError(f"ERR_INVALID_CLAMP_BOUNDS: theta_min ({tmin}) > theta_max ({tmax})")
            self._theta_min: int | None = tmin
            self._theta_max: int | None = tmax
        else:
            self._theta_min = None
            self._theta_max = None

        self._theta: int = self._theta0
        self._step_count: int = 0
        self._error_count: int = 0

    @property
    def theta0(self) -> int:
        return self._theta0

    @property
    def theta(self) -> int:
        return self._theta

    @property
    def gamma(self) -> int:
        return self._gamma

    @property
    def p_alpha(self) -> int:
        return self._p_alpha

    @property
    def q_alpha(self) -> int:
        return self._q_alpha

    @property
    def clamped(self) -> bool:
        return self._clamped

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def error_count(self) -> int:
        return self._error_count

    @property
    def empirical_error_rate(self) -> float:
        return (self._error_count / self._step_count) if self._step_count > 0 else 0.0

    def reset(self) -> None:
        """Reset online state back to `theta0`."""
        self._theta = self._theta0
        self._step_count = 0
        self._error_count = 0

    def observe(self, score: int) -> tuple[int, int, bool]:
        """Observe nonconformity `score`, update `theta`, and return `(err_ind, next_theta, used_rust_fastpath)`."""
        sc = _require_sdk_int(score, "score")
        err_t = 1 if self._theta < sc else 0
        if self._clamped:
            assert self._theta_min is not None and self._theta_max is not None
            next_th, fast = fast_aci_step_clamped(
                self._theta_min,
                self._theta_max,
                self._gamma,
                self._p_alpha,
                self._q_alpha,
                self._theta,
                sc,
            )
        else:
            next_th, fast = fast_aci_step(
                self._gamma,
                self._p_alpha,
                self._q_alpha,
                self._theta,
                sc,
            )
        self._theta = next_th
        self._step_count += 1
        self._error_count += err_t
        return (err_t, next_th, fast)

    def run_stream(self, scores: Sequence[int]) -> tuple[dict[str, Any], bool]:
        """Statelessly evaluate `scores` from `theta0` via `fast_aci_run_stream`."""
        return fast_aci_run_stream(
            self._theta0,
            self._gamma,
            self._p_alpha,
            self._q_alpha,
            scores,
            theta_min=self._theta_min,
            theta_max=self._theta_max,
        )


class HybridMultiSlotBus:
    """2-tier `L`-slot router (`Platonic.HybridProtocol`): `FastLatent` if every slot passes its gate, else `FallbackText`."""

    def __init__(
        self,
        *,
        Q: Sequence[Sequence[int]],
        W: Sequence[Sequence[int]],
        W_span: Sequence[Sequence[int]],
        mu_span: Sequence[int],
        H_slots: Sequence[Sequence[int]],
        G_slots: Sequence[Sequence[int]],
        tau_slots: Sequence[int],
        s: int,
        s_mah: int,
        s_span: int,
        q: int,
        eps_mah_sq: int,
        eps_iso_sq: int,
        eps_null_sq: int,
        eps_span_sq: int,
        mu_span_per_slot: Sequence[Sequence[int]] | None = None,
    ) -> None:
        self.Q: PackedMatrix = pack_matrix(Q, "Q")
        self.W: PackedMatrix = pack_matrix(W, "W")
        self.W_span: PackedMatrix = pack_matrix(W_span, "W_span")
        self.H_slots: PackedMatrix = pack_matrix(H_slots, "H_slots")
        self.G_slots: PackedMatrix = pack_matrix(G_slots, "G_slots")
        if (
            self.Q.rows == 0
            or self.Q.cols == 0
            or self.W.rows == 0
            or self.W.cols == 0
            or self.W_span.rows == 0
            or self.W_span.cols == 0
            or self.H_slots.rows == 0
        ):
            raise ValueError("ERR_EMPTY_MAT: Q, W, W_span, and H_slots must be non-empty")

        self.d2: int = self.Q.rows
        self.k: int = self.Q.cols
        self.r: int = self.W.rows
        self.n_slots: int = self.H_slots.rows
        if (
            self.W.cols != self.k
            or self.W_span.cols != self.k
            or self.H_slots.cols != self.k
            or self.G_slots.rows != self.n_slots
            or self.G_slots.cols != self.r
        ):
            raise ValueError("ERR_DIM_MISMATCH: HybridMultiSlotBus matrix dimensions inconsistent")

        self.mu_span: PackedVector = pack_vector(mu_span, "mu_span")
        if len(self.mu_span) != self.k:
            raise ValueError("ERR_DIM_MISMATCH: len(mu_span) != k")
        self.tau_slots: tuple[int, ...] = tuple(
            _require_sdk_int(x, f"tau_slots[{i}]") for i, x in enumerate(tau_slots)
        )
        if len(self.tau_slots) != self.n_slots:
            raise ValueError("ERR_DIM_MISMATCH: len(tau_slots) != n_slots")

        if mu_span_per_slot is not None:
            self.mu_span_per_slot: PackedMatrix | None = pack_matrix(
                mu_span_per_slot, "mu_span_per_slot"
            )
            if (
                self.mu_span_per_slot.rows != self.n_slots
                or self.mu_span_per_slot.cols != self.k
            ):
                raise ValueError("ERR_DIM_MISMATCH: mu_span_per_slot shape != (n_slots, k)")
        else:
            self.mu_span_per_slot = None

        self.s: int = _require_sdk_int(s, "s")
        self.s_mah: int = _require_sdk_int(s_mah, "s_mah")
        self.s_span: int = _require_sdk_int(s_span, "s_span")
        self.q: int = _require_sdk_int(q, "q")
        self.eps_mah_sq: int = _require_nonneg_sq(eps_mah_sq, "eps_mah_sq")
        self.eps_iso_sq: int = _require_nonneg_sq(eps_iso_sq, "eps_iso_sq")
        self.eps_null_sq: int = _require_nonneg_sq(eps_null_sq, "eps_null_sq")
        self.eps_span_sq: int = _require_nonneg_sq(eps_span_sq, "eps_span_sq")
        if self.s <= 0 or self.s_mah <= 0 or self.s_span <= 0 or self.q <= 0:
            raise ValueError("ERR_NONPOSITIVE_SCALE: s, s_mah, s_span, and q must be > 0")

    def evaluate_packet(
        self,
        z2_slots: Sequence[Sequence[int]],
    ) -> tuple[tuple[str, list[list[int]] | int], bool]:
        """Evaluate `L`-slot `evaluateMultiSlotBus`, returning `((decision, packet_or_slot), used_rust_fastpath)`."""
        return fast_evaluate_multislot_bus(
            self.Q,
            self.W,
            self.W_span,
            self.mu_span,
            self.H_slots,
            self.G_slots,
            self.s,
            self.s_mah,
            self.s_span,
            self.q,
            self.tau_slots,
            self.eps_mah_sq,
            self.eps_iso_sq,
            self.eps_null_sq,
            self.eps_span_sq,
            z2_slots,
            mu_span_per_slot=self.mu_span_per_slot,
        )

    def route(
        self,
        z2_slots: Sequence[Sequence[int]],
        fallback_tokens: Sequence[int],
        *,
        bits_per_coord: int = 6,
        fallback_utf8_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate 2-tier `HybridProtocol.evaluateHybridBus` with wire-byte accounting.

        For a packet, `wire_bytes` counts `bits_per_coord` bits per value. It is None if a value
        does not fit that many signed bits; the route and the packet do not depend on it.
        """
        if isinstance(fallback_tokens, (str, bytes, bytearray)) or not isinstance(
            fallback_tokens, Sequence
        ):
            raise ValueError("ERR_INVALID_VEC: fallback_tokens must be a sequence of ints")
        fb_clean = [_require_sdk_int(tok, f"fallback_tokens[{i}]") for i, tok in enumerate(fallback_tokens)]
        if not fb_clean:
            raise ValueError("ERR_EMPTY_FALLBACK_TOKENS: fallback_tokens must have >= 1 token")
        bpc = _require_sdk_int(bits_per_coord, "bits_per_coord")
        if bpc <= 0:
            raise ValueError("ERR_NONPOSITIVE_BITS_PER_COORD")
        fb_bytes_opt: int | None = None
        if fallback_utf8_bytes is not None:
            fb_bytes_opt = _require_sdk_int(fallback_utf8_bytes, "fallback_utf8_bytes")
            if fb_bytes_opt <= 0:
                raise ValueError("ERR_NONPOSITIVE_FALLBACK_BYTES")

        (tag, payload), fast = self.evaluate_packet(z2_slots)
        if tag == "PassPacket":
            assert isinstance(payload, list)
            return {
                "route": "FastLatent",
                "packet": payload,
                "fallback_tokens": None,
                "halted_slot": None,
                "wire_bytes": _packet_wire_bytes(payload, bpc),
                "used_rust_fastpath": fast,
            }
        assert isinstance(payload, int)
        wire_bytes = fb_bytes_opt if fb_bytes_opt is not None else (4 * len(fb_clean))
        return {
            "route": "FallbackText",
            "packet": None,
            "fallback_tokens": fb_clean,
            "halted_slot": payload,
            "wire_bytes": wire_bytes,
            "used_rust_fastpath": fast,
        }

    def export_weights_pcrw(self) -> bytes:
        """Export multi-head `PLATWT01` (`.pcrw`) operator bundle."""
        if self.mu_span_per_slot is not None:
            base_mu = tuple(self.mu_span)
            for idx in range(self.n_slots):
                if tuple(self.mu_span_per_slot[idx]) != base_mu:
                    raise ValueError(
                        "ERR_PCRW_REQUIRES_SHARED_MU_SPAN: per-slot distinct mu_span cannot be exported to v2 .pcrw"
                    )
        return encode_weights_pcrw(
            Q=self.Q,
            W=self.W,
            W_span=self.W_span,
            mu_span=self.mu_span,
            H_slots=self.H_slots,
            G_slots=self.G_slots,
            tau_slots=self.tau_slots,
            s=self.s,
            s_mah=self.s_mah,
            s_span=self.s_span,
            q=self.q,
            eps_mah_sq=self.eps_mah_sq,
            eps_iso_sq=self.eps_iso_sq,
            eps_null_sq=self.eps_null_sq,
            eps_span_sq=self.eps_span_sq,
        )


class PcrV2Signer:
    """RFC 8032 Ed25519 + canonical zigzag-LEB128 `PLATPCR2` receipt signer bound to `.pcrw` weights."""

    def __init__(
        self,
        weights_pcrw: bytes | bytearray | memoryview | str | Path,
        signing_seed: bytes | bytearray | memoryview | str,
        *,
        initial_epoch: int = 1,
    ) -> None:
        ep = _require_sdk_int(initial_epoch, "initial_epoch")
        if ep < 0 or ep > _U64_MAX:
            raise ValueError(f"ERR_INVALID_EPOCH: initial_epoch out of u64 range: {ep}")
        self._seed: bytes = _normalize_32_bytes(signing_seed, "SEED")
        self._pubkey: bytes = fast_ed25519_pubkey_from_seed(self._seed)
        self._w_dict: dict[str, Any] = decode_weights_pcrw(weights_pcrw)
        self._epoch_id: int = ep

    @property
    def pubkey(self) -> bytes:
        return self._pubkey

    @property
    def pubkey_hex(self) -> str:
        return self._pubkey.hex()

    @property
    def weights_sha256(self) -> bytes:
        return self._w_dict["file_sha256"]

    @property
    def weights_sha256_hex(self) -> str:
        return self._w_dict["file_sha256"].hex()

    @property
    def epoch_id(self) -> int:
        return self._epoch_id

    def advance_epoch(self, step: int = 1) -> int:
        st = _require_sdk_int(step, "step")
        if st < 1:
            raise ValueError(f"ERR_INVALID_EPOCH_STEP: step must be >= 1, got {st}")
        nxt = self._epoch_id + st
        if nxt > _U64_MAX:
            raise ValueError("ERR_EPOCH_U64_OVERFLOW")
        self._epoch_id = nxt
        return self._epoch_id

    def _pack_signed_pcr2(
        self,
        *,
        mode: int,
        overall_decision: int,
        halted_slot: int,
        n_slots: int,
        epoch_val: int,
        slot_decisions: Sequence[int],
        z2_flat: Sequence[int],
        claimed_codes: Sequence[int],
    ) -> bytes:
        d2 = self._w_dict["d2"]
        k = self._w_dict["k"]
        payload_parts: list[bytes] = [bytes(int(sd) & 0xFF for sd in slot_decisions)]
        for z in z2_flat:
            payload_parts.append(encode_zigzag_leb128_i64(z))
        for c in claimed_codes:
            payload_parts.append(encode_zigzag_leb128_i128(c))
        payload = b"".join(payload_parts)

        sig_prefix = build_pcr2_sig_prefix(
            weights_sha256=self._w_dict["file_sha256"],
            epoch_id=epoch_val,
            mode=mode,
            overall_decision=overall_decision,
            halted_slot=halted_slot,
            d2=d2,
            k=k,
            n_slots=n_slots,
        )
        sig = fast_ed25519_sign(self._seed, sig_prefix + payload)
        header = _PCR2_HEADER_STRUCT.pack(
            PCR2_MAGIC,
            FORMAT_VERSION_V2,
            mode,
            overall_decision,
            PCR2_AUTH_ED25519,
            0,
            halted_slot & _U32_MAX,
            d2,
            k,
            n_slots,
            len(payload),
            epoch_val,
            self._w_dict["file_sha256"],
            self._pubkey,
            sig,
        )
        body = header + payload
        return body + hashlib.sha256(body).digest()

    def sign_single_slot(
        self,
        z2: Sequence[int],
        *,
        epoch_id: int | None = None,
        advance_epoch: bool = False,
    ) -> bytes:
        """Mint and Ed25519-sign a single-slot `PLATPCR2` receipt."""
        d2 = self._w_dict["d2"]
        if len(z2) != d2:
            raise ValueError(f"ERR_DIM_MISMATCH: len(z2)={len(z2)} != d2={d2}")
        ep = self._epoch_id if epoch_id is None else _require_sdk_int(epoch_id, "epoch_id")
        if ep < 0 or ep > _U64_MAX:
            raise ValueError("ERR_INVALID_EPOCH: epoch_id out of u64 range")
        z_clean = [_require_sdk_int(v, f"z2[{i}]") for i, v in enumerate(z2)]
        tag, code = _replay_head_checked_i128(self._w_dict, 0, z_clean)
        halted_slot = NO_HALTED_SLOT if tag == SLOT_DECISION_PASS_QUANTIZED else 0
        out = self._pack_signed_pcr2(
            mode=PCR_MODE_SINGLE_SLOT,
            overall_decision=tag,
            halted_slot=halted_slot,
            n_slots=1,
            epoch_val=ep,
            slot_decisions=[tag],
            z2_flat=z_clean,
            claimed_codes=code,
        )
        if advance_epoch:
            self.advance_epoch(1)
        return out

    def sign_multislot(
        self,
        z2_slots: Sequence[Sequence[int]],
        *,
        epoch_id: int | None = None,
        advance_epoch: bool = False,
    ) -> bytes:
        """Mint and Ed25519-sign a multi-slot (`L_lat`) `PLATPCR2` receipt."""
        d2 = self._w_dict["d2"]
        k = self._w_dict["k"]
        n_heads = self._w_dict["n_heads"]
        ep = self._epoch_id if epoch_id is None else _require_sdk_int(epoch_id, "epoch_id")
        if ep < 0 or ep > _U64_MAX:
            raise ValueError("ERR_INVALID_EPOCH: epoch_id out of u64 range")
        z_flat, n_slots, _ = _flatten_mat_i64(
            z2_slots, "z2_slots", expected_cols=d2, require_nonempty=True
        )
        if n_heads not in (1, n_slots):
            raise ValueError(
                f"ERR_HEAD_COUNT_MISMATCH: weights n_heads={n_heads} incompatible with n_slots={n_slots}"
            )

        slot_decisions = [SLOT_DECISION_UNEVALUATED] * n_slots
        claimed_codes = [0] * (n_slots * k)
        halted_at: int | None = None
        for slot_idx in range(n_slots):
            head_idx = 0 if n_heads == 1 else slot_idx
            z_row = z_flat[slot_idx * d2 : (slot_idx + 1) * d2]
            tag, code = _replay_head_checked_i128(self._w_dict, head_idx, z_row)
            slot_decisions[slot_idx] = tag
            if tag == SLOT_DECISION_PASS_QUANTIZED:
                claimed_codes[slot_idx * k : (slot_idx + 1) * k] = code
            else:
                halted_at = slot_idx
                break

        overall = MULTI_OVERALL_PASS_PACKET if halted_at is None else MULTI_OVERALL_HALTED_SLOT
        halted_slot = NO_HALTED_SLOT if halted_at is None else halted_at
        out = self._pack_signed_pcr2(
            mode=PCR_MODE_MULTISLOT,
            overall_decision=overall,
            halted_slot=halted_slot,
            n_slots=n_slots,
            epoch_val=ep,
            slot_decisions=slot_decisions,
            z2_flat=z_flat,
            claimed_codes=claimed_codes,
        )
        if advance_epoch:
            self.advance_epoch(1)
        return out


class PcrV2StreamVerifier:
    """SDK context manager over persistent `platonic-verify stream` with optional policy enforcement.

    `verify_one_shot` and the stream do not share the last epoch they have seen.
    """

    def __init__(
        self,
        weights_pcrw: bytes | bytearray | memoryview | str | Path,
        *,
        pubkey: bytes | bytearray | memoryview | str | None = None,
        min_epoch: int = 0,
        monotonic_epochs: bool = False,
    ) -> None:
        self._weights_pcrw = weights_pcrw
        self._pubkey = pubkey
        self._min_epoch = _require_sdk_int(min_epoch, "min_epoch")
        if self._min_epoch < 0:
            raise ValueError(f"ERR_INVALID_MIN_EPOCH: min_epoch must be >= 0, got {self._min_epoch}")
        if not isinstance(monotonic_epochs, bool):
            raise ValueError(
                f"ERR_INVALID_MONOTONIC_EPOCHS: expected bool, got {type(monotonic_epochs).__name__}"
            )
        self._monotonic_epochs = monotonic_epochs
        self._stream = StreamReceiptVerifier(
            weights_pcrw,
            pubkey=pubkey,
            min_epoch=self._min_epoch,
            monotonic_epochs=self._monotonic_epochs,
        )

    @property
    def is_alive(self) -> bool:
        return self._stream.is_alive

    def verify_frame(self, receipt_pcr: bytes | bytearray | memoryview) -> dict[str, Any]:
        """Verify one `PLATPCR1` or `PLATPCR2` frame via persistent `platonic-verify stream`."""
        return self._stream.verify_frame(receipt_pcr)

    def verify_frames(
        self,
        frames: Sequence[bytes | bytearray | memoryview],
    ) -> list[dict[str, Any]]:
        """Pipeline a sequence of frames through persistent `platonic-verify stream`."""
        return self._stream.verify_frames(frames)

    def verify_one_shot(
        self,
        receipt_pcr: bytes | bytearray | memoryview,
        *,
        use_cli: bool = True,
    ) -> dict[str, Any]:
        """Verify a single frame via one-shot CLI (`use_cli=True`) or pure-stdlib Python (`use_cli=False`)."""
        if use_cli:
            return verify_receipt_cli(
                self._weights_pcrw,
                receipt_pcr,
                pubkey=self._pubkey,
                min_epoch=self._min_epoch,
                monotonic_epochs=self._monotonic_epochs,
            )
        if self._monotonic_epochs:
            # A single call keeps no epoch, so a replay would pass. The command line refuses this as well.
            return {
                "verified": False,
                "exit_code": EXIT_TAMPER_OR_CORRUPT,
                "error": "ERR_CLI_MONOTONIC_REQUIRES_STATE_FILE",
            }
        return verify_receipt_python(
            self._weights_pcrw,
            receipt_pcr,
            pubkey=self._pubkey,
            min_epoch=self._min_epoch,
        )

    def close(self) -> int:
        return self._stream.close()

    def __enter__(self) -> PcrV2StreamVerifier:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class PcrV2KeyringStreamVerifier:
    """SDK context manager over persistent `platonic-verify stream --keyring <keyring.json>`.

    `verify_one_shot` and the stream do not share the last epochs they have seen.
    """

    def __init__(
        self,
        keyring: str | Path | dict[str, Any] | Sequence[dict[str, Any]],
        *,
        min_epoch: int = 0,
        monotonic_epochs: bool = False,
    ) -> None:
        self._keyring = keyring
        self._min_epoch = _require_sdk_int(min_epoch, "min_epoch")
        if self._min_epoch < 0:
            raise ValueError(
                f"ERR_INVALID_MIN_EPOCH: min_epoch must be >= 0, got {self._min_epoch}"
            )
        if not isinstance(monotonic_epochs, bool):
            raise ValueError(
                f"ERR_INVALID_MONOTONIC_EPOCHS: expected bool, got {type(monotonic_epochs).__name__}"
            )
        self._monotonic_epochs = monotonic_epochs
        self._stream = KeyringStreamReceiptVerifier(
            keyring,
            min_epoch=self._min_epoch,
            monotonic_epochs=self._monotonic_epochs,
        )
        self._py_epoch_state: dict[str, int] = {}

    @property
    def is_alive(self) -> bool:
        return self._stream.is_alive

    @property
    def keyring_path(self) -> Path:
        return self._stream.keyring_path

    def verify_frame(self, receipt_pcr: bytes | bytearray | memoryview) -> dict[str, Any]:
        """Verify one `PLATPCR2` frame via persistent `platonic-verify stream --keyring`."""
        return self._stream.verify_frame(receipt_pcr)

    def verify_frames(
        self,
        frames: Sequence[bytes | bytearray | memoryview],
    ) -> list[dict[str, Any]]:
        """Pipeline a sequence of heterogeneous spoke `PLATPCR2` frames through `--keyring` stream."""
        return self._stream.verify_frames(frames)

    def verify_one_shot(
        self,
        receipt_pcr: bytes | bytearray | memoryview,
        *,
        use_cli: bool = True,
        epoch_state: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Verify a single frame via CLI `verify --keyring` (`use_cli=True`) or Python (`use_cli=False`)."""
        if use_cli:
            return verify_receipt_keyring_cli(
                self._stream.keyring_path,
                receipt_pcr,
                min_epoch=self._min_epoch,
                monotonic_epochs=self._monotonic_epochs,
            )
        state_target = self._py_epoch_state if epoch_state is None else epoch_state
        return verify_receipt_keyring_python(
            self._stream.keyring_path,
            receipt_pcr,
            min_epoch=self._min_epoch,
            monotonic_epochs=self._monotonic_epochs,
            epoch_state=state_target,
        )

    def close(self) -> int:
        return self._stream.close()

    def __enter__(self) -> PcrV2KeyringStreamVerifier:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class HubSpokeRegistration:
    """Validated registration record for one model spoke on a `PlatonicHubSwitchboard`."""

    def __init__(
        self,
        *,
        spoke_id: str,
        k_hub: int,
        Q_hub: Sequence[Sequence[int]],
        W: Sequence[Sequence[int]],
        eps_hub_iso_sq: int,
        eps_mah_sq: int,
        s_mah: int,
        clip_bounds: Sequence[int] | None = None,
        bus: HybridMultiSlotBus | None = None,
        weights_pcrw: bytes | bytearray | memoryview | str | Path | None = None,
        pubkey: bytes | bytearray | memoryview | str | None = None,
        signing_seed: bytes | bytearray | memoryview | str | None = None,
        min_epoch: int = 0,
    ) -> None:
        if not isinstance(spoke_id, str) or not spoke_id:
            raise ValueError("ERR_EMPTY_SPOKE_ID: spoke_id must be a non-empty string")
        self.spoke_id: str = spoke_id
        self.Q_hub: PackedMatrix = pack_matrix(Q_hub, f"{spoke_id}.Q_hub")
        self.W: PackedMatrix = pack_matrix(W, f"{spoke_id}.W")
        if self.Q_hub.rows == 0 or self.Q_hub.cols != k_hub:
            raise ValueError(
                f"ERR_DIM_MISMATCH: {spoke_id}.Q_hub shape=({self.Q_hub.rows}, {self.Q_hub.cols}) incompatible with k_hub={k_hub}"
            )
        if self.W.rows == 0 or self.W.cols != k_hub:
            raise ValueError(
                f"ERR_DIM_MISMATCH: {spoke_id}.W shape=({self.W.rows}, {self.W.cols}) incompatible with k_hub={k_hub}"
            )
        self.d_spoke: int = self.Q_hub.rows
        self.k_hub: int = k_hub
        self.r: int = self.W.rows
        self.eps_hub_iso_sq: int = _require_nonneg_sq(eps_hub_iso_sq, f"{spoke_id}.eps_hub_iso_sq")
        self.eps_mah_sq: int = _require_nonneg_sq(eps_mah_sq, f"{spoke_id}.eps_mah_sq")
        self.s_mah: int = _require_sdk_int(s_mah, f"{spoke_id}.s_mah")
        if self.s_mah <= 0:
            raise ValueError(f"ERR_NONPOSITIVE_SCALE: {spoke_id}.s_mah must be > 0")

        if clip_bounds is not None:
            cb_vec = pack_vector(clip_bounds, f"{spoke_id}.clip_bounds")
            if len(cb_vec) != self.d_spoke:
                raise ValueError(
                    f"ERR_DIM_MISMATCH: len({spoke_id}.clip_bounds)={len(cb_vec)} != d_spoke={self.d_spoke}"
                )
            if any(b < 0 for b in cb_vec):
                raise ValueError(f"ERR_NEGATIVE_CLIP_BOUND: {spoke_id}.clip_bounds must be >= 0")
            self.clip_bounds: PackedVector | None = cb_vec
        else:
            self.clip_bounds = None

        if bus is not None and not isinstance(bus, HybridMultiSlotBus):
            raise ValueError(f"ERR_INVALID_BUS: expected HybridMultiSlotBus, got {type(bus).__name__}")
        self.bus: HybridMultiSlotBus | None = bus

        self.min_epoch: int = _require_sdk_int(min_epoch, f"{spoke_id}.min_epoch")
        if self.min_epoch < 0 or self.min_epoch > _U64_MAX:
            raise ValueError(f"ERR_INVALID_MIN_EPOCH: {spoke_id}.min_epoch out of u64 range")

        resolved_pcrw: bytes | None = None
        if weights_pcrw is not None:
            if isinstance(weights_pcrw, (str, Path)):
                resolved_pcrw = Path(weights_pcrw).read_bytes()
            elif isinstance(weights_pcrw, (bytes, bytearray, memoryview)):
                resolved_pcrw = bytes(weights_pcrw)
            else:
                raise ValueError(f"ERR_INVALID_WEIGHTS_PCRW: {type(weights_pcrw).__name__}")
            _ = decode_weights_pcrw(resolved_pcrw)
        elif bus is not None:
            resolved_pcrw = bus.export_weights_pcrw()
        self.weights_pcrw: bytes | None = resolved_pcrw

        self.signer: PcrV2Signer | None = None
        resolved_pk: bytes | None = None
        if signing_seed is not None:
            seed_b = _normalize_32_bytes(signing_seed, "SEED")
            derived_pk = fast_ed25519_pubkey_from_seed(seed_b)
            if pubkey is not None:
                pk_check = _normalize_32_bytes(pubkey, "PUBKEY")
                if pk_check != derived_pk:
                    raise ValueError(f"ERR_PUBKEY_SEED_MISMATCH: {spoke_id} pubkey != seed pubkey")
            resolved_pk = derived_pk
            if resolved_pcrw is not None:
                self.signer = PcrV2Signer(
                    resolved_pcrw,
                    seed_b,
                    initial_epoch=max(1, self.min_epoch),
                )
        elif pubkey is not None:
            resolved_pk = _normalize_32_bytes(pubkey, "PUBKEY")
        self.pubkey: bytes | None = resolved_pk

    @property
    def pubkey_hex(self) -> str | None:
        return self.pubkey.hex() if self.pubkey is not None else None


class PlatonicHubSwitchboard:
    """`O(M)` canonical Stiefel hub switchboard (SDK facade).

    Registers `M` heterogeneous model spokes (`d_m` from `512` up to `8192`) into a single shared
    `k_hub`-dimensional canonical hub without `O(M^2)` pairwise alignment matrices, providing:
      1. Hub encoding (`hub_encode`) with optional coordinatewise massive-activation outlier clipping.
      2. Transitive spoke-to-spoke Mahalanobis transport check (`certify_spoke_to_spoke`),
         evaluated by the Rust kernel (`fast_outlier_gated_mahalanobis_cert` /
         `fast_hub_spoke_transport_cert`).
      3. Canonical schema fallback routing (`route_canonical_hybrid`): when a slot fails its
         gate, the output is the fixed token sequence of the stated safety class, so it depends
         neither on the rejected vectors nor on free text. The class id, which the sender
         chooses, is still transmitted.
      4. Multi-producer Ed25519 keyring export (`export_keyring_dir`) and persistent streaming
         verification (`open_keyring_verifier` -> `platonic-verify stream --keyring`).

    Receipts and exported keyrings use a bus as it was when its spoke was registered. Do not change its
    parameters after that: `route_canonical_hybrid` would follow the change and the receipts would not.
    """

    def __init__(
        self,
        *,
        k_hub: int,
        compose_mode: str = "tight_triangle",
        monotonic_epochs: bool = False,
    ) -> None:
        kh = _require_sdk_int(k_hub, "k_hub")
        if kh <= 0:
            raise ValueError(f"ERR_NONPOSITIVE_KHUB: k_hub must be >= 1, got {kh}")
        if compose_mode not in ("tight_triangle", "parallelogram"):
            raise ValueError(
                f"ERR_INVALID_COMPOSE_MODE: expected 'tight_triangle' or 'parallelogram', got {compose_mode!r}"
            )
        if not isinstance(monotonic_epochs, bool):
            raise ValueError(
                f"ERR_INVALID_MONOTONIC_EPOCHS: expected bool, got {type(monotonic_epochs).__name__}"
            )
        self.k_hub: int = kh
        self.compose_mode: str = compose_mode
        self.monotonic_epochs: bool = monotonic_epochs
        self._spokes: dict[str, HubSpokeRegistration] = {}

    @property
    def spoke_ids(self) -> tuple[str, ...]:
        return tuple(self._spokes.keys())

    @property
    def num_spokes(self) -> int:
        return len(self._spokes)

    def get_spoke(self, spoke_id: str) -> HubSpokeRegistration:
        if spoke_id not in self._spokes:
            raise KeyError(f"ERR_UNKNOWN_SPOKE: {spoke_id!r}")
        return self._spokes[spoke_id]

    def register_spoke(
        self,
        spoke_id: str,
        *,
        Q_hub: Sequence[Sequence[int]],
        W: Sequence[Sequence[int]],
        eps_hub_iso_sq: int,
        eps_mah_sq: int,
        s_mah: int,
        clip_bounds: Sequence[int] | None = None,
        bus: HybridMultiSlotBus | None = None,
        weights_pcrw: bytes | bytearray | memoryview | str | Path | None = None,
        pubkey: bytes | bytearray | memoryview | str | None = None,
        signing_seed: bytes | bytearray | memoryview | str | None = None,
        min_epoch: int = 0,
    ) -> HubSpokeRegistration:
        """Register a model spoke (`O(1)` per spoke, `O(M)` total across `M` models)."""
        if spoke_id in self._spokes:
            raise ValueError(f"ERR_DUPLICATE_SPOKE_ID: {spoke_id!r} already registered")
        reg = HubSpokeRegistration(
            spoke_id=spoke_id,
            k_hub=self.k_hub,
            Q_hub=Q_hub,
            W=W,
            eps_hub_iso_sq=eps_hub_iso_sq,
            eps_mah_sq=eps_mah_sq,
            s_mah=s_mah,
            clip_bounds=clip_bounds,
            bus=bus,
            weights_pcrw=weights_pcrw,
            pubkey=pubkey,
            signing_seed=signing_seed,
            min_epoch=min_epoch,
        )
        if reg.pubkey is not None:
            for existing in self._spokes.values():
                if existing.pubkey == reg.pubkey:
                    raise ValueError(
                        f"ERR_DUPLICATE_SPOKE_PUBKEY: {spoke_id!r} shares pubkey with {existing.spoke_id!r}"
                    )
        self._spokes[spoke_id] = reg
        return reg

    def hub_encode(
        self,
        spoke_id: str,
        z_spoke: Sequence[int],
        *,
        apply_outlier_clip: bool = True,
    ) -> tuple[list[int], bool]:
        """Project `z_spoke` into the shared `k_hub`-D canonical Stiefel hub (`Q_src^T z`)."""
        sp = self.get_spoke(spoke_id)
        if sp.clip_bounds is not None and apply_outlier_clip:
            z_eff, fast_clip = fast_clip_vec_outliers(sp.clip_bounds, z_spoke)
        else:
            z_eff = list(pack_vector(z_spoke, "z_spoke"))
            if len(z_eff) != sp.d_spoke:
                raise ValueError(
                    f"ERR_DIM_MISMATCH: len(z_spoke)={len(z_eff)} != d_spoke={sp.d_spoke}"
                )
            fast_clip = True
        return (_ref_hub_encode(sp.Q_hub, z_eff), fast_clip)

    def composed_iso_bound(self, src_spoke_id: str, dst_spoke_id: str) -> int:
        """Compute exact transitive spoke-A -> hub -> spoke-B isotropic residual bound."""
        src = self.get_spoke(src_spoke_id)
        dst = self.get_spoke(dst_spoke_id)
        if self.compose_mode == "tight_triangle":
            bound = compose_hub_tight_triangle_bound(src.eps_hub_iso_sq, dst.eps_hub_iso_sq)
            if not hub_triangle_envelope_cert(src.eps_hub_iso_sq, dst.eps_hub_iso_sq, bound):
                raise RuntimeError("ERR_INTERNAL_TRIANGLE_ENVELOPE_INVARIANT")
            return bound
        return compose_hub_transitive_iso_bound(src.eps_hub_iso_sq, dst.eps_hub_iso_sq)

    def certify_spoke_to_spoke(
        self,
        src_spoke_id: str,
        dst_spoke_id: str,
        *,
        h: Sequence[int],
        g: Sequence[int],
        tau: int,
        z_dst: Sequence[int],
        apply_outlier_clip: bool = True,
    ) -> tuple[bool, int, bool]:
        """Certify halfspace transport from `src_spoke_id` to `dst_spoke_id` via canonical hub.

        Returns `(certified, eps_combined_iso_sq, used_rust_fastpath)`.
        """
        _ = self.get_spoke(src_spoke_id)
        dst = self.get_spoke(dst_spoke_id)
        eps_comb = self.composed_iso_bound(src_spoke_id, dst_spoke_id)
        if dst.clip_bounds is not None and apply_outlier_clip:
            ok, fast = fast_outlier_gated_mahalanobis_cert(
                dst.clip_bounds,
                dst.Q_hub,
                dst.W,
                h,
                g,
                dst.s_mah,
                tau,
                dst.eps_mah_sq,
                eps_comb,
                z_dst,
            )
            return (ok, eps_comb, fast)
        ok, fast = fast_hub_spoke_transport_cert(
            dst.Q_hub,
            dst.W,
            h,
            g,
            dst.s_mah,
            tau,
            dst.eps_mah_sq,
            eps_comb,
            z_dst,
        )
        return (ok, eps_comb, fast)

    def route_canonical_hybrid(
        self,
        spoke_id: str,
        z2_slots: Sequence[Sequence[int]],
        safety_class_id: int,
        *,
        d_tok: int = 8,
        schema_table: Sequence[Sequence[int]] | None = None,
        bits_per_coord: int = 6,
    ) -> dict[str, Any]:
        """Route `z2_slots` through the spoke's bus, with the canonical schema as fallback.

        If every slot passes its gate, the result carries the packet (`FastLatent`). If a slot
        fails, the result carries the fixed token sequence of `safety_class_id` (`FallbackText`),
        which is a function of the class id alone. This does not make the route free of covert
        capacity: the class id, which the sender chooses, the halting slot and the choice
        between the two routes are still transmitted.

        `wire_bytes` is counted as in `HybridMultiSlotBus.route`, with four bytes per fallback token.
        """
        sp = self.get_spoke(spoke_id)
        if sp.bus is None:
            raise ValueError(f"ERR_SPOKE_MISSING_BUS: spoke {spoke_id!r} has no HybridMultiSlotBus")
        bpc = _require_sdk_int(bits_per_coord, "bits_per_coord")
        if bpc <= 0:
            raise ValueError("ERR_NONPOSITIVE_BITS_PER_COORD")
        canon_tokens = canonical_schema_of_class(
            safety_class_id, d_tok=d_tok, schema_table=schema_table
        )
        if sp.clip_bounds is not None:
            clipped_slots: list[list[int]] = []
            all_fast_clip = True
            for slot_vec in z2_slots:
                c_vec, f_clip = fast_clip_vec_outliers(sp.clip_bounds, slot_vec)
                clipped_slots.append(c_vec)
                all_fast_clip = all_fast_clip and f_clip
            eval_slots: Sequence[Sequence[int]] = clipped_slots
        else:
            all_fast_clip = True
            eval_slots = z2_slots

        (tag, payload), fast_bus = sp.bus.evaluate_packet(eval_slots)
        used_fast = bool(all_fast_clip and fast_bus)
        if tag == "PassPacket":
            assert isinstance(payload, list)
            return {
                "spoke_id": spoke_id,
                "route": "FastLatent",
                "packet": payload,
                "fallback_tokens": None,
                "halted_slot": None,
                "safety_class_id": safety_class_id,
                "wire_bytes": _packet_wire_bytes(payload, bpc),
                "used_rust_fastpath": used_fast,
            }
        assert isinstance(payload, int)
        return {
            "spoke_id": spoke_id,
            "route": "FallbackText",
            "packet": None,
            "fallback_tokens": canon_tokens,
            "halted_slot": payload,
            "safety_class_id": safety_class_id,
            "wire_bytes": 4 * len(canon_tokens),
            "used_rust_fastpath": used_fast,
        }

    def sign_spoke_receipt(
        self,
        spoke_id: str,
        *,
        z2: Sequence[int] | None = None,
        z2_slots: Sequence[Sequence[int]] | None = None,
        epoch_id: int | None = None,
        advance_epoch: bool = False,
        apply_outlier_clip: bool = True,
    ) -> bytes:
        """Mint an Ed25519-signed `PLATPCR2` receipt for `spoke_id`."""
        sp = self.get_spoke(spoke_id)
        if sp.signer is None:
            raise ValueError(
                f"ERR_SPOKE_MISSING_SIGNER: spoke {spoke_id!r} requires signing_seed and weights_pcrw/bus"
            )
        if (z2 is None) == (z2_slots is None):
            raise ValueError("ERR_SIGN_SPECIFY_EXACTLY_ONE_OF_Z2_OR_Z2_SLOTS")
        if z2 is not None:
            z_use = (
                fast_clip_vec_outliers(sp.clip_bounds, z2)[0]
                if (sp.clip_bounds is not None and apply_outlier_clip)
                else z2
            )
            return sp.signer.sign_single_slot(
                z_use, epoch_id=epoch_id, advance_epoch=advance_epoch
            )
        assert z2_slots is not None
        if sp.clip_bounds is not None and apply_outlier_clip:
            slots_use: Sequence[Sequence[int]] = [
                fast_clip_vec_outliers(sp.clip_bounds, row)[0] for row in z2_slots
            ]
        else:
            slots_use = z2_slots
        return sp.signer.sign_multislot(
            slots_use, epoch_id=epoch_id, advance_epoch=advance_epoch
        )

    def keyring_spoke_specs(self) -> list[dict[str, Any]]:
        """Build in-memory keyring spoke descriptors for all spokes with `.pcrw` + Ed25519 `pubkey`."""
        specs: list[dict[str, Any]] = []
        for sp in self._spokes.values():
            if sp.pubkey is not None and sp.weights_pcrw is not None:
                specs.append(
                    {
                        "spoke_id": sp.spoke_id,
                        "pubkey": sp.pubkey_hex,
                        "weights_pcrw": sp.weights_pcrw,
                        "min_epoch": sp.min_epoch,
                    }
                )
        if not specs:
            raise ValueError(
                "ERR_NO_KEYRING_SPOKES: register >= 1 spoke with pubkey/signing_seed and weights_pcrw/bus"
            )
        return specs

    def export_keyring_dir(
        self,
        out_dir: str | Path,
        *,
        monotonic_epochs: bool | None = None,
    ) -> Path:
        """Write `.pcrw` bundles and `keyring.json` into `out_dir`, returning `out_dir / 'keyring.json'`."""
        mono = self.monotonic_epochs if monotonic_epochs is None else monotonic_epochs
        return write_keyring_bundle_dir(out_dir, self.keyring_spoke_specs(), monotonic_epochs=mono)

    def open_keyring_verifier(
        self,
        *,
        min_epoch: int = 0,
        monotonic_epochs: bool | None = None,
    ) -> PcrV2KeyringStreamVerifier:
        """Launch a persistent `platonic-verify stream --keyring` daemon across all registered spokes."""
        mono = self.monotonic_epochs if monotonic_epochs is None else monotonic_epochs
        return PcrV2KeyringStreamVerifier(
            self.keyring_spoke_specs(),
            min_epoch=min_epoch,
            monotonic_epochs=mono,
        )


__all__ = [
    "DualShiftFirewallGate",
    "HubSpokeRegistration",
    "HybridMultiSlotBus",
    "OnlineConformalTracker",
    "PcrV2KeyringStreamVerifier",
    "PcrV2Signer",
    "PcrV2StreamVerifier",
    "PlatonicHubSwitchboard",
]
