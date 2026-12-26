"""Deterministic little-endian `.pcrw` / `.pcr` proof-carrying receipt codec and CLI bridge.

Implements byte-identical wire serialization, SHA-256 integrity trailers (compared with
`hmac.compare_digest`; a digest anyone can recompute, so not authentication), pure-stdlib
Python replay verification (`verify_receipt_python`), and standalone `runtime/build/platonic-verify`
CLI execution (`ensure_platonic_verify_cli`, `verify_receipt_cli`).

Research prototype. The Ed25519 code in this module was written for this project and has not been
independently audited; its signing routine is not constant time and does not erase secrets. A
signature shows who produced a receipt only if the verifier is given the producer's key (`pubkey`
or a keyring): without one, a signed receipt is checked against the key it carries, which anyone
can supply. See `docs/PCR_SPEC.md`, section 8.

Uses only the Python standard library.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
import hashlib
import hmac
import json
import os
from pathlib import Path
import platform
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
from typing import Any, Self

sys.dont_write_bytecode = True

PCRW_MAGIC: bytes = b"PLATWT01"
PCR_MAGIC: bytes = b"PLATPCR1"
PCR2_MAGIC: bytes = b"PLATPCR2"
PCRW_FORMAT_VERSION: int = 2
FORMAT_VERSION_V1: int = 1
FORMAT_VERSION_V2: int = 2

PCRW_HEADER_LEN: int = 40
PCRW_SCALARS_LEN: int = 120
PCR_HEADER_LEN: int = 72
PCR2_HEADER_LEN: int = 176
SHA256_LEN: int = 32
ED25519_PUBKEY_LEN: int = 32
ED25519_SIG_LEN: int = 64

PCR2_AUTH_UNSIGNED: int = 0
PCR2_AUTH_ED25519: int = 1
PCR2_SIG_DOMAIN: bytes = b"PLATPCR2-SIG-V1\x00"
MAX_PCR_SLOTS: int = 4096
MAX_STREAM_FRAME_BYTES: int = 64 * 1024 * 1024
KEYRING_SCHEMA_VERSION: str = "platonic_keyring_v1"

PCR_MODE_SINGLE_SLOT: int = 0
PCR_MODE_MULTISLOT: int = 1

SLOT_DECISION_PASS_QUANTIZED: int = 0
SLOT_DECISION_ABSTAIN_MARGIN: int = 1
SLOT_DECISION_REJECT_NULL_ANOMALY: int = 2
SLOT_DECISION_REJECT_IN_SPAN_SHIFT: int = 3
SLOT_DECISION_UNEVALUATED: int = 0xFF

MULTI_OVERALL_PASS_PACKET: int = 0
MULTI_OVERALL_HALTED_SLOT: int = 1
NO_HALTED_SLOT: int = 0xFFFFFFFF

EXIT_OK: int = 0
EXIT_TAMPER_OR_CORRUPT: int = 1
EXIT_DECISION_MISMATCH: int = 2
EXIT_OVERFLOW: int = 3

_I64_MIN: int = -(1 << 63)
_I64_MAX: int = (1 << 63) - 1
_I128_MIN: int = -(1 << 127)
_I128_MAX: int = (1 << 127) - 1
_U32_MAX: int = 0xFFFFFFFF
_U64_MAX: int = 0xFFFFFFFFFFFFFFFF
_U128_MAX: int = (1 << 128) - 1

_PCRW_HEADER_STRUCT = struct.Struct("<8sIIIIIIQ")
_PCR_HEADER_STRUCT = struct.Struct("<8sIBBHIIIIQ32s")
_PCR2_HEADER_STRUCT = struct.Struct("<8sIBBBBIIIIQQ32s32s64s")
_PCR2_SIG_PREFIX_STRUCT = struct.Struct("<16s32sQBBIIII")

_DECISION_TO_TAG: dict[str, int] = {
    "PassQuantized": SLOT_DECISION_PASS_QUANTIZED,
    "AbstainMargin": SLOT_DECISION_ABSTAIN_MARGIN,
    "RejectNullAnomaly": SLOT_DECISION_REJECT_NULL_ANOMALY,
    "RejectInSpanShift": SLOT_DECISION_REJECT_IN_SPAN_SHIFT,
    "UnevaluatedAfterHalt": SLOT_DECISION_UNEVALUATED,
}
_TAG_TO_DECISION: dict[int, str] = {v: k for k, v in _DECISION_TO_TAG.items()}


class ReceiptFormatError(ValueError):
    """Structured fail-closed error carrying deterministic CLI exit code (`1`, `2`, or `3`)."""

    def __init__(self, error_code: str, exit_code: int = EXIT_TAMPER_OR_CORRUPT) -> None:
        super().__init__(f"{error_code} (exit {exit_code})")
        self.error_code: str = error_code
        self.exit_code: int = exit_code


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _require_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ReceiptFormatError(f"ERR_INVALID_INT_{name}", EXIT_TAMPER_OR_CORRUPT)
    return val


def _require_i64(val: Any, name: str) -> int:
    iv = _require_int(val, name)
    if iv < _I64_MIN or iv > _I64_MAX:
        raise ReceiptFormatError(f"ERR_I64_RANGE_{name}", EXIT_OVERFLOW)
    return iv


def _require_i128(val: Any, name: str) -> int:
    iv = _require_int(val, name)
    if iv < _I128_MIN or iv > _I128_MAX:
        raise ReceiptFormatError(f"ERR_I128_RANGE_{name}", EXIT_OVERFLOW)
    return iv


def _chk_i128(val: int) -> int:
    if val < _I128_MIN or val > _I128_MAX:
        raise ReceiptFormatError("ERR_ARITHMETIC_OVERFLOW", EXIT_OVERFLOW)
    return val


def _pack_i128_le(val: int, name: str = "i128") -> bytes:
    iv = _require_i128(val, name)
    return iv.to_bytes(16, byteorder="little", signed=True)


def _unpack_i128_le(buf: memoryview, offset: int) -> int:
    end = offset + 16
    if end > len(buf):
        raise ReceiptFormatError("ERR_TRUNCATED_I128", EXIT_TAMPER_OR_CORRUPT)
    return int.from_bytes(buf[offset:end], byteorder="little", signed=True)


def _read_bytes_or_path(
    src: bytes | bytearray | memoryview | str | Path,
    label: str,
    *,
    max_bytes: int | None = None,
    oversized_error_code: str = "ERR_PCR2_FRAME_TOO_LARGE",
) -> bytes:
    limit = MAX_STREAM_FRAME_BYTES if (max_bytes is None and label == "RECEIPT") else max_bytes
    if isinstance(src, (bytes, bytearray, memoryview)):
        if limit is not None and len(src) > limit:
            raise ReceiptFormatError(oversized_error_code, EXIT_TAMPER_OR_CORRUPT)
        return bytes(src)
    if isinstance(src, (str, Path)):
        p = Path(src)
        try:
            with p.open("rb") as fh:
                st = os.fstat(fh.fileno())
                if stat.S_ISDIR(st.st_mode):
                    raise ReceiptFormatError(f"ERR_IO_READ_{label}", EXIT_TAMPER_OR_CORRUPT)
                if limit is not None:
                    if stat.S_ISREG(st.st_mode) and st.st_size > limit:
                        raise ReceiptFormatError(oversized_error_code, EXIT_TAMPER_OR_CORRUPT)
                    data = fh.read(limit + 1)
                    if len(data) > limit:
                        raise ReceiptFormatError(oversized_error_code, EXIT_TAMPER_OR_CORRUPT)
                    return data
                return fh.read()
        except ReceiptFormatError:
            raise
        except (OSError, ValueError) as exc:  # `ValueError`: a NUL character in the path
            raise ReceiptFormatError(f"ERR_IO_READ_{label}", EXIT_TAMPER_OR_CORRUPT) from exc
    raise ReceiptFormatError(f"ERR_INVALID_INPUT_{label}", EXIT_TAMPER_OR_CORRUPT)


# ---------------------------------------------------------------------------
# 1. Standalone `runtime/build/platonic-verify` Builder & Hash-Keyed Stager
# ---------------------------------------------------------------------------


def _resolve_cargo() -> Path:
    candidates: list[Path] = []
    for env_key in ("CARGO_BIN", "CARGO"):
        override = os.environ.get(env_key)
        if override:
            candidates.append(Path(override))
    which_cargo = shutil.which("cargo")
    if which_cargo:
        candidates.append(Path(which_cargo))
    candidates.append(Path.home() / ".cargo" / "bin" / "cargo")
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError("ERR_CARGO_NOT_FOUND")


def _compute_rust_cli_digest(crate_dir: Path) -> str:
    hasher = hashlib.sha256()
    manifest = crate_dir / "Cargo.toml"
    if not manifest.is_file() or manifest.is_symlink():
        raise ValueError(f"ERR_INVALID_MANIFEST: {manifest}")
    hasher.update(b"FILE:Cargo.toml\n")
    hasher.update(manifest.read_bytes())
    hasher.update(b"\n")

    rs_files: list[Path] = []
    for sub in (crate_dir / "src", crate_dir / "src" / "bin"):
        if sub.is_dir():
            for fpath in sorted(sub.glob("*.rs")):
                if fpath.is_symlink():
                    raise ValueError(f"ERR_SYMLINK_SOURCE: {fpath}")
                rs_files.append(fpath)

    for rs in rs_files:
        rel = rs.relative_to(crate_dir).as_posix()
        hasher.update(f"FILE:{rel}\n".encode("utf-8"))
        hasher.update(rs.read_bytes())
        hasher.update(b"\n")

    hasher.update(f"PLATFORM:{sys.platform}:{platform.machine()}\n".encode("utf-8"))
    hasher.update(b"NATIVE_SINGLE_ARCH:1\n")
    return hasher.hexdigest()


def _cli_binary_name() -> str:
    return "platonic-verify.exe" if sys.platform in ("win32", "cygwin") else "platonic-verify"


def _has_rust_std_target(rustc_bin: Path | None, target_triple: str) -> bool:
    if rustc_bin is None or not rustc_bin.is_file():
        return False
    proc = subprocess.run(
        [str(rustc_bin), "--print", "target-libdir", "--target", target_triple],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False
    libdir = Path(proc.stdout.strip())
    return libdir.is_dir() and any(libdir.iterdir())


def ensure_platonic_verify_cli(force: bool = False) -> Path:
    """Build and atomically stage `runtime/build/platonic-verify` keyed by source SHA-256."""
    root = _repo_root()
    crate_dir = root / "runtime" / "platonic_fastcert_rs"
    build_dir = root / "runtime" / "build"
    bin_name = _cli_binary_name()
    out_bin = build_dir / bin_name
    stamp_path = build_dir / f"{bin_name}.sha256"

    src_digest = _compute_rust_cli_digest(crate_dir)
    if (
        not force
        and out_bin.is_file()
        and not out_bin.is_symlink()
        and os.access(out_bin, os.X_OK)
        and stamp_path.is_file()
        and not stamp_path.is_symlink()
    ):
        if stamp_path.read_text(encoding="utf-8").strip() == src_digest:
            return out_bin

    cargo_bin = _resolve_cargo()
    default_target = crate_dir / "target"
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", str(default_target)))
    target_dir.mkdir(parents=True, exist_ok=True)
    build_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    cargo_parent = str(cargo_bin.parent)
    cur_path = env.get("PATH", "")
    if cargo_parent not in cur_path.split(os.pathsep):
        env["PATH"] = f"{cargo_parent}{os.pathsep}{cur_path}" if cur_path else cargo_parent
    env["CARGO_TARGET_DIR"] = str(target_dir)

    rustc_cand = cargo_bin.parent / ("rustc.exe" if sys.platform == "win32" else "rustc")
    rustc_bin = rustc_cand if rustc_cand.is_file() else None
    built_bin: Path | None = None

    if sys.platform == "darwin":
        mach = platform.machine().lower()
        req_triple = "aarch64-apple-darwin" if mach in ("arm64", "aarch64") else "x86_64-apple-darwin"
        if _has_rust_std_target(rustc_bin, req_triple):
            proc_t = subprocess.run(
                [
                    str(cargo_bin),
                    "build",
                    "--manifest-path",
                    str(crate_dir / "Cargo.toml"),
                    "--release",
                    "--offline",
                    "--bin",
                    "platonic-verify",
                    "--target",
                    req_triple,
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc_t.returncode != 0:
                raise RuntimeError(
                    f"ERR_PLATONIC_VERIFY_BUILD_FAILED (exit {proc_t.returncode}):\n{proc_t.stderr}\n{proc_t.stdout}"
                )
            slice_p = target_dir / req_triple / "release" / bin_name
            if not slice_p.is_file():
                raise FileNotFoundError(f"ERR_MISSING_BUILT_CLI: {slice_p}")
            built_bin = slice_p

    if built_bin is None:
        # Without that target cargo builds for its own host. The program runs here, because cargo
        # does. Only a library must have the architecture of this Python (`scripts/build_fastcert.py`).
        proc = subprocess.run(
            [
                str(cargo_bin),
                "build",
                "--manifest-path",
                str(crate_dir / "Cargo.toml"),
                "--release",
                "--offline",
                "--bin",
                "platonic-verify",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"ERR_PLATONIC_VERIFY_BUILD_FAILED (exit {proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
            )
        built_bin = target_dir / "release" / bin_name

    if not built_bin.is_file() or built_bin.is_symlink():
        raise FileNotFoundError(f"ERR_MISSING_BUILT_CLI: {built_bin}")

    tmp_bin = build_dir / f".{bin_name}.{os.getpid()}.tmp"
    tmp_stamp = build_dir / f".{bin_name}.sha256.{os.getpid()}.tmp"
    shutil.copy2(built_bin, tmp_bin)
    os.chmod(tmp_bin, 0o755)
    os.replace(tmp_bin, out_bin)
    tmp_stamp.write_text(f"{src_digest}\n", encoding="utf-8")
    os.replace(tmp_stamp, stamp_path)
    return out_bin


# ---------------------------------------------------------------------------
# 2. `.pcrw` (`b"PLATWT01"`) Operator Weights Codec
# ---------------------------------------------------------------------------


def expected_pcrw_payload_len(d2: int, k: int, r: int, r_span: int, n_heads: int) -> int:
    mu_bytes = 0 if r_span == 0 else (n_heads * k * 16)
    return (
        PCRW_SCALARS_LEN
        + d2 * k * 8
        + r * k * 8
        + r_span * k * 8
        + mu_bytes
        + n_heads * k * 8
        + n_heads * r * 8
        + n_heads * 16
    )


def _flatten_mat_i64(
    mat: Sequence[Sequence[int]],
    name: str,
    expected_rows: int | None = None,
    expected_cols: int | None = None,
    require_nonempty: bool = True,
) -> tuple[list[int], int, int]:
    if isinstance(mat, (str, bytes, bytearray)) or not isinstance(mat, Sequence):
        raise ReceiptFormatError(f"ERR_INVALID_MAT_{name}", EXIT_TAMPER_OR_CORRUPT)
    rows = len(mat)
    if expected_rows is not None and rows != expected_rows:
        raise ReceiptFormatError(f"ERR_DIM_ROWS_{name}", EXIT_TAMPER_OR_CORRUPT)
    if rows == 0:
        if require_nonempty:
            raise ReceiptFormatError(f"ERR_EMPTY_MAT_{name}", EXIT_TAMPER_OR_CORRUPT)
        cols = 0 if expected_cols is None else expected_cols
        return ([], 0, cols)
    first = mat[0]
    if isinstance(first, (str, bytes, bytearray)) or not isinstance(first, Sequence):
        raise ReceiptFormatError(f"ERR_INVALID_ROW_{name}", EXIT_TAMPER_OR_CORRUPT)
    cols = len(first)
    if require_nonempty and cols == 0:
        raise ReceiptFormatError(f"ERR_EMPTY_COLS_{name}", EXIT_TAMPER_OR_CORRUPT)
    if expected_cols is not None and cols != expected_cols:
        raise ReceiptFormatError(f"ERR_DIM_COLS_{name}", EXIT_TAMPER_OR_CORRUPT)

    flat: list[int] = []
    for r_idx, row in enumerate(mat):
        if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, Sequence):
            raise ReceiptFormatError(f"ERR_INVALID_ROW_{name}_{r_idx}", EXIT_TAMPER_OR_CORRUPT)
        if len(row) != cols:
            raise ReceiptFormatError(f"ERR_RAGGED_MAT_{name}", EXIT_TAMPER_OR_CORRUPT)
        for c_idx, val in enumerate(row):
            flat.append(_require_i64(val, f"{name}_{r_idx}_{c_idx}"))
    return (flat, rows, cols)


def encode_weights_pcrw(
    *,
    Q: Sequence[Sequence[int]],
    W: Sequence[Sequence[int]],
    W_span: Sequence[Sequence[int]] = (),
    mu_span: Sequence[int] | None = None,
    mu_span_heads: Sequence[Sequence[int]] | None = None,
    h: Sequence[int] | None = None,
    g: Sequence[int] | None = None,
    tau: int | None = None,
    H_slots: Sequence[Sequence[int]] | None = None,
    G_slots: Sequence[Sequence[int]] | None = None,
    tau_slots: Sequence[int] | None = None,
    s: int,
    s_mah: int,
    s_span: int = 0,
    q: int,
    eps_mah_sq: int,
    eps_iso_sq: int,
    eps_null_sq: int,
    eps_span_sq: int = 0,
) -> bytes:
    """Encode canonical little-endian `.pcrw` (`b"PLATWT01"`) weights bundle with trailing SHA-256."""
    q_flat, d2, k = _flatten_mat_i64(Q, "Q", require_nonempty=True)
    w_flat, r, _kw = _flatten_mat_i64(W, "W", expected_cols=k, require_nonempty=False)
    ws_flat, r_span, _kws = _flatten_mat_i64(
        W_span, "W_span", expected_cols=k, require_nonempty=False
    )

    if H_slots is not None:
        h_flat, n_heads, _ = _flatten_mat_i64(
            H_slots, "H_slots", expected_cols=k, require_nonempty=True
        )
        if G_slots is None or tau_slots is None:
            raise ReceiptFormatError("ERR_MISSING_MULTISLOT_HEADS", EXIT_TAMPER_OR_CORRUPT)
        g_flat, _, _ = _flatten_mat_i64(
            G_slots,
            "G_slots",
            expected_rows=n_heads,
            expected_cols=r,
            require_nonempty=False,
        )
        if len(tau_slots) != n_heads:
            raise ReceiptFormatError("ERR_TAU_SLOTS_LEN_MISMATCH", EXIT_TAMPER_OR_CORRUPT)
        tau_list = [_require_i128(v, f"tau_slots[{i}]") for i, v in enumerate(tau_slots)]
    else:
        if h is None or g is None or tau is None:
            raise ReceiptFormatError("ERR_MISSING_SINGLE_HEAD", EXIT_TAMPER_OR_CORRUPT)
        n_heads = 1
        if len(h) != k or len(g) != r:
            raise ReceiptFormatError("ERR_SINGLE_HEAD_DIM_MISMATCH", EXIT_TAMPER_OR_CORRUPT)
        h_flat = [_require_i64(v, f"h[{i}]") for i, v in enumerate(h)]
        g_flat = [_require_i64(v, f"g[{i}]") for i, v in enumerate(g)]
        tau_list = [_require_i128(tau, "tau")]

    if r_span == 0:
        if mu_span_heads is not None:
            if len(mu_span_heads) not in (0, n_heads):
                raise ReceiptFormatError("ERR_MU_SPAN_HEADS_LEN", EXIT_TAMPER_OR_CORRUPT)
            for l_idx, row in enumerate(mu_span_heads):
                if len(row) == 0:
                    continue
                if len(row) != k or any(
                    _require_i128(val, f"mu_span_heads[{l_idx}][{j}]") != 0
                    for j, val in enumerate(row)
                ):
                    raise ReceiptFormatError("ERR_MU_SPAN_HEAD_COLS", EXIT_TAMPER_OR_CORRUPT)
        elif mu_span is not None:
            if len(mu_span) != 0 and (
                len(mu_span) != k
                or any(_require_i128(v, f"mu_span[{j}]") != 0 for j, v in enumerate(mu_span))
            ):
                raise ReceiptFormatError("ERR_MU_SPAN_DIM", EXIT_TAMPER_OR_CORRUPT)
        mu_flat: list[int] = []
    elif mu_span_heads is not None:
        if len(mu_span_heads) != n_heads:
            raise ReceiptFormatError("ERR_MU_SPAN_HEADS_LEN", EXIT_TAMPER_OR_CORRUPT)
        mu_flat = []
        for l_idx, row in enumerate(mu_span_heads):
            if len(row) != k:
                raise ReceiptFormatError("ERR_MU_SPAN_HEAD_COLS", EXIT_TAMPER_OR_CORRUPT)
            for j, val in enumerate(row):
                mu_flat.append(_require_i128(val, f"mu_span_heads[{l_idx}][{j}]"))
    elif mu_span is not None:
        if len(mu_span) != k:
            raise ReceiptFormatError("ERR_MU_SPAN_DIM", EXIT_TAMPER_OR_CORRUPT)
        one_mu = [_require_i128(v, f"mu_span[{j}]") for j, v in enumerate(mu_span)]
        mu_flat = one_mu * n_heads
    else:
        mu_flat = [0] * (n_heads * k)

    if max(d2, k, r, r_span, n_heads) > _U32_MAX:
        raise ReceiptFormatError("ERR_PCRW_U32_DIM_OVERFLOW", EXIT_TAMPER_OR_CORRUPT)

    ss = _require_i64(s, "s")
    sm = _require_i128(s_mah, "s_mah")
    ssp = _require_i128(s_span, "s_span")
    qq = _require_i128(q, "q")
    em = _require_i128(eps_mah_sq, "eps_mah_sq")
    ei = _require_i128(eps_iso_sq, "eps_iso_sq")
    en = _require_i128(eps_null_sq, "eps_null_sq")
    es = _require_i128(eps_span_sq, "eps_span_sq")

    # Refuse an operator whose precomputed products leave i128. This is stricter than the Rust program, which
    # loads such an operator and reports the overflow only for a vector whose check needs those products. The
    # last two products per head it forms in 256 bits.
    s_sq = _chk_i128(ss * ss)
    _ = s_sq
    for r_i in range(k):
        for c_i in range(k):
            acc_g = 0
            for d_i in range(d2):
                acc_g = _chk_i128(acc_g + q_flat[d_i * k + r_i] * q_flat[d_i * k + c_i])
    for head_i in range(n_heads):
        h_slice = h_flat[head_i * k : (head_i + 1) * k]
        g_slice = g_flat[head_i * r : (head_i + 1) * r]
        l1_acc = 0
        for hv in h_slice:
            l1_acc = _chk_i128(l1_acc + abs(hv))
        rh = [_chk_i128(sm * hv) for hv in h_slice]
        for l_i in range(r):
            gl = g_slice[l_i]
            for j_i in range(k):
                rh[j_i] = _chk_i128(rh[j_i] - _chk_i128(w_flat[l_i * k + j_i] * gl))
        ns_g = 0
        for gl in g_slice:
            ns_g = _chk_i128(ns_g + gl * gl)
        ns_rh = 0
        for rv in rh:
            ns_rh = _chk_i128(ns_rh + _chk_i128(rv * rv))
        _ = _chk_i128(ns_g * em)
        _ = _chk_i128(ns_rh * ei)

    payload_len = expected_pcrw_payload_len(d2, k, r, r_span, n_heads)
    parts: list[bytes] = [
        _PCRW_HEADER_STRUCT.pack(
            PCRW_MAGIC,
            PCRW_FORMAT_VERSION,
            d2,
            k,
            r,
            r_span,
            n_heads,
            payload_len,
        ),
        struct.pack("<q", ss),
        _pack_i128_le(sm),
        _pack_i128_le(ssp),
        _pack_i128_le(qq),
        _pack_i128_le(em),
        _pack_i128_le(ei),
        _pack_i128_le(en),
        _pack_i128_le(es),
    ]
    if q_flat:
        parts.append(struct.pack(f"<{len(q_flat)}q", *q_flat))
    if w_flat:
        parts.append(struct.pack(f"<{len(w_flat)}q", *w_flat))
    if ws_flat:
        parts.append(struct.pack(f"<{len(ws_flat)}q", *ws_flat))
    for mv in mu_flat:
        parts.append(_pack_i128_le(mv))
    if h_flat:
        parts.append(struct.pack(f"<{len(h_flat)}q", *h_flat))
    if g_flat:
        parts.append(struct.pack(f"<{len(g_flat)}q", *g_flat))
    for tv in tau_list:
        parts.append(_pack_i128_le(tv))

    body = b"".join(parts)
    if len(body) != PCRW_HEADER_LEN + payload_len:
        raise ReceiptFormatError("ERR_PCRW_INTERNAL_LEN", EXIT_TAMPER_OR_CORRUPT)
    body_sha = hashlib.sha256(body).digest()
    return body + body_sha


def decode_weights_pcrw(src: bytes | bytearray | memoryview | str | Path) -> dict[str, Any]:
    """Strictly decode a `.pcrw` weights bundle and check its SHA-256 integrity trailer."""
    buf = _read_bytes_or_path(src, "WEIGHTS")
    min_len = PCRW_HEADER_LEN + PCRW_SCALARS_LEN + SHA256_LEN
    if len(buf) < min_len:
        raise ReceiptFormatError("ERR_PCRW_TRUNCATED_HEADER", EXIT_TAMPER_OR_CORRUPT)

    magic, version, d2, k, r, r_span, n_heads, header_payload_len = _PCRW_HEADER_STRUCT.unpack_from(
        buf, 0
    )
    if magic != PCRW_MAGIC:
        raise ReceiptFormatError("ERR_PCRW_BAD_MAGIC", EXIT_TAMPER_OR_CORRUPT)
    if version != PCRW_FORMAT_VERSION:
        raise ReceiptFormatError("ERR_PCRW_UNSUPPORTED_VERSION", EXIT_TAMPER_OR_CORRUPT)
    if d2 == 0 or k == 0 or n_heads == 0:
        raise ReceiptFormatError("ERR_PCRW_ZERO_DIM", EXIT_TAMPER_OR_CORRUPT)

    exp_payload = expected_pcrw_payload_len(d2, k, r, r_span, n_heads)
    if header_payload_len != exp_payload:
        raise ReceiptFormatError("ERR_PCRW_PAYLOAD_LEN_MISMATCH", EXIT_TAMPER_OR_CORRUPT)
    exp_total = PCRW_HEADER_LEN + exp_payload + SHA256_LEN
    if len(buf) != exp_total:
        raise ReceiptFormatError("ERR_PCRW_EXACT_LEN_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

    body_end = PCRW_HEADER_LEN + exp_payload
    claimed_sha = buf[body_end:exp_total]
    computed_sha = hashlib.sha256(buf[:body_end]).digest()
    if not hmac.compare_digest(computed_sha, claimed_sha):
        raise ReceiptFormatError("ERR_PCRW_SHA256_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

    file_sha256 = hashlib.sha256(buf).digest()
    mv = memoryview(buf)
    cur = PCRW_HEADER_LEN

    (s,) = struct.unpack_from("<q", mv, cur)
    cur += 8
    s_mah = _unpack_i128_le(mv, cur)
    cur += 16
    s_span = _unpack_i128_le(mv, cur)
    cur += 16
    q_step = _unpack_i128_le(mv, cur)
    cur += 16
    eps_mah_sq = _unpack_i128_le(mv, cur)
    cur += 16
    eps_iso_sq = _unpack_i128_le(mv, cur)
    cur += 16
    eps_null_sq = _unpack_i128_le(mv, cur)
    cur += 16
    eps_span_sq = _unpack_i128_le(mv, cur)
    cur += 16

    q_cnt = d2 * k
    q_flat = list(struct.unpack_from(f"<{q_cnt}q", mv, cur))
    cur += q_cnt * 8
    Q = [q_flat[i * k : (i + 1) * k] for i in range(d2)]

    w_cnt = r * k
    w_flat = list(struct.unpack_from(f"<{w_cnt}q", mv, cur)) if w_cnt > 0 else []
    cur += w_cnt * 8
    W = [w_flat[i * k : (i + 1) * k] for i in range(r)]

    ws_cnt = r_span * k
    ws_flat = list(struct.unpack_from(f"<{ws_cnt}q", mv, cur)) if ws_cnt > 0 else []
    cur += ws_cnt * 8
    W_span = [ws_flat[i * k : (i + 1) * k] for i in range(r_span)]

    mu_span_heads: list[list[int]] = []
    if r_span > 0:
        for _ in range(n_heads):
            row_mu = [_unpack_i128_le(mv, cur + j * 16) for j in range(k)]
            cur += k * 16
            mu_span_heads.append(row_mu)

    hk_cnt = n_heads * k
    h_flat = list(struct.unpack_from(f"<{hk_cnt}q", mv, cur))
    cur += hk_cnt * 8
    H_slots = [h_flat[i * k : (i + 1) * k] for i in range(n_heads)]

    gr_cnt = n_heads * r
    g_flat = list(struct.unpack_from(f"<{gr_cnt}q", mv, cur)) if gr_cnt > 0 else []
    cur += gr_cnt * 8
    G_slots = [g_flat[i * r : (i + 1) * r] for i in range(n_heads)]

    tau_slots = [_unpack_i128_le(mv, cur + i * 16) for i in range(n_heads)]
    cur += n_heads * 16

    if cur != body_end:
        raise ReceiptFormatError("ERR_PCRW_CURSOR_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

    # Refuse an operator whose precomputed products leave i128. This is stricter than the Rust program, which
    # loads such an operator and reports the overflow only for a vector whose check needs those products. The
    # last two products per head it forms in 256 bits.
    _ = _chk_i128(s * s)
    for r_i in range(k):
        for c_i in range(k):
            acc_g = 0
            for d_i in range(d2):
                acc_g = _chk_i128(acc_g + Q[d_i][r_i] * Q[d_i][c_i])
    for head_i in range(n_heads):
        h_row = H_slots[head_i]
        g_row = G_slots[head_i]
        l1_acc = 0
        for hv in h_row:
            l1_acc = _chk_i128(l1_acc + abs(hv))
        rh = [_chk_i128(s_mah * hv) for hv in h_row]
        for l_i in range(r):
            gl = g_row[l_i]
            for j_i in range(k):
                rh[j_i] = _chk_i128(rh[j_i] - _chk_i128(W[l_i][j_i] * gl))
        ns_g = 0
        for gl in g_row:
            ns_g = _chk_i128(ns_g + gl * gl)
        ns_rh = 0
        for rv in rh:
            ns_rh = _chk_i128(ns_rh + _chk_i128(rv * rv))
        _ = _chk_i128(ns_g * eps_mah_sq)
        _ = _chk_i128(ns_rh * eps_iso_sq)

    return {
        "d2": d2,
        "k": k,
        "r": r,
        "r_span": r_span,
        "n_heads": n_heads,
        "s": s,
        "s_mah": s_mah,
        "s_span": s_span,
        "q": q_step,
        "eps_mah_sq": eps_mah_sq,
        "eps_iso_sq": eps_iso_sq,
        "eps_null_sq": eps_null_sq,
        "eps_span_sq": eps_span_sq,
        "Q": Q,
        "W": W,
        "W_span": W_span,
        "mu_span": [] if r_span == 0 else list(mu_span_heads[0]),
        "mu_span_heads": mu_span_heads,
        "H_slots": H_slots,
        "G_slots": G_slots,
        "tau_slots": tau_slots,
        "body_sha256": claimed_sha,
        "file_sha256": file_sha256,
    }


# ---------------------------------------------------------------------------
# 3. Exact `i128` + `u512` Replay Engine & `.pcr` (`b"PLATPCR1"`) Codec
# ---------------------------------------------------------------------------


def _two_term_sqrt_free_exact(x_sq: int, y_sq: int, m_bound: int) -> bool:
    if m_bound < 0 or x_sq < 0 or y_sq < 0:
        return False
    m_sq = m_bound * m_bound
    xy_sum = x_sq + y_sq
    if xy_sum > m_sq:
        return False
    diff = m_sq - xy_sum
    return 4 * x_sq * y_sq <= diff * diff


def _replay_head_checked_i128(
    w_dict: dict[str, Any],
    head_idx: int,
    z2: Sequence[int],
) -> tuple[int, list[int]]:
    """Replay one head exactly, following `PrecomputedDualOperator` in Rust.

    Every intermediate value is checked against `i128`. The Rust program orders the sums differently and forms
    some products in 256 bits, so near the limit this one can report an overflow where Rust gives a decision.
    """
    d2: int = w_dict["d2"]
    k: int = w_dict["k"]
    r: int = w_dict["r"]
    r_span: int = w_dict["r_span"]
    s: int = w_dict["s"]
    s_mah: int = w_dict["s_mah"]
    s_span: int = w_dict["s_span"]
    q_step: int = w_dict["q"]
    eps_mah_sq: int = w_dict["eps_mah_sq"]
    eps_iso_sq: int = w_dict["eps_iso_sq"]
    eps_null_sq: int = w_dict["eps_null_sq"]
    eps_span_sq: int = w_dict["eps_span_sq"]
    Q: list[list[int]] = w_dict["Q"]
    W: list[list[int]] = w_dict["W"]
    W_span: list[list[int]] = w_dict["W_span"]
    mu_span: list[int] = [0] * k if r_span == 0 else w_dict["mu_span_heads"][head_idx]
    h: list[int] = w_dict["H_slots"][head_idx]
    g: list[int] = w_dict["G_slots"][head_idx]
    tau: int = w_dict["tau_slots"][head_idx]

    u2 = [0] * k
    norm_z2 = 0
    for i in range(d2):
        zi = z2[i]
        norm_z2 = _chk_i128(norm_z2 + zi * zi)
        q_row = Q[i]
        for j in range(k):
            u2[j] = _chk_i128(u2[j] + q_row[j] * zi)

    # Match PrecomputedDualOperator Gram-identity NullResidualSq evaluation:
    # s^4 * ||z2||^2 - 2 * s^2 * ||u2||^2 + u2^T (Q^T Q) u2
    s_sq = _chk_i128(s * s)
    s_fourth = _chk_i128(s_sq * s_sq)
    term1 = _chk_i128(s_fourth * norm_z2)

    norm_u2 = 0
    for uj in u2:
        norm_u2 = _chk_i128(norm_u2 + _chk_i128(uj * uj))
    two_s_sq = _chk_i128(2 * s_sq)
    term2 = _chk_i128(two_s_sq * norm_u2)

    # Also verify direct definition s^2 z2 - Q u2 matches without overflow
    null_sq_direct = 0
    for i in range(d2):
        q_row = Q[i]
        proj_i = 0
        for j in range(k):
            proj_i = _chk_i128(proj_i + _chk_i128(q_row[j] * u2[j]))
        res_i = _chk_i128(_chk_i128(s_sq * z2[i]) - proj_i)
        null_sq_direct = _chk_i128(null_sq_direct + _chk_i128(res_i * res_i))
    _ = term1 - term2  # both terms are range-checked above; their difference is not used

    if not (null_sq_direct <= eps_null_sq):
        return (SLOT_DECISION_REJECT_NULL_ANOMALY, [0] * k)

    # 2. InSpanShiftSq
    diff = [_chk_i128(_chk_i128(s_span * u2[j]) - mu_span[j]) for j in range(k)]
    span_sq = 0
    for l_idx in range(r_span):
        ws_row = W_span[l_idx]
        wl = 0
        for j in range(k):
            wl = _chk_i128(wl + _chk_i128(ws_row[j] * diff[j]))
        span_sq = _chk_i128(span_sq + _chk_i128(wl * wl))
    if not (span_sq <= eps_span_sq):
        return (SLOT_DECISION_REJECT_IN_SPAN_SHIFT, [0] * k)

    if q_step <= 0:
        return (SLOT_DECISION_ABSTAIN_MARGIN, [0] * k)

    code = [uj // q_step for uj in u2]
    dot_hq = 0
    l1_h = 0
    for j in range(k):
        qc = _chk_i128(q_step * code[j])
        dot_hq = _chk_i128(dot_hq + _chk_i128(h[j] * qc))
        l1_h = _chk_i128(l1_h + abs(h[j]))
    q_l1 = _chk_i128(q_step * l1_h)
    m_eff = _chk_i128(_chk_i128(dot_hq - q_l1) - tau)
    if m_eff < 0:
        return (SLOT_DECISION_ABSTAIN_MARGIN, [0] * k)

    rh = [_chk_i128(s_mah * h[j]) for j in range(k)]
    for l_idx in range(r):
        gl = g[l_idx]
        for j in range(k):
            rh[j] = _chk_i128(rh[j] - _chk_i128(W[l_idx][j] * gl))
    ns_g = sum(gl * gl for gl in g)
    ns_rh = 0
    for rv in rh:
        ns_rh = _chk_i128(ns_rh + _chk_i128(rv * rv))
    x_sq = _chk_i128(ns_g * eps_mah_sq)
    y_sq = _chk_i128(ns_rh * eps_iso_sq)
    m_scaled = _chk_i128(s_mah * m_eff)

    if _two_term_sqrt_free_exact(x_sq, y_sq, m_scaled):
        return (SLOT_DECISION_PASS_QUANTIZED, code)
    return (SLOT_DECISION_ABSTAIN_MARGIN, [0] * k)


def expected_pcr_payload_len(d2: int, k: int, n_slots: int) -> int:
    return n_slots + n_slots * d2 * 8 + n_slots * k * 16


def encode_receipt_pcr_raw(
    *,
    mode: int,
    overall_decision: int,
    halted_slot: int,
    d2: int,
    k: int,
    n_slots: int,
    weights_sha256: bytes,
    slot_decisions: Sequence[int],
    z2_slots: Sequence[int],
    claimed_codes: Sequence[int],
) -> bytes:
    """Encode explicit `.pcr` (`b"PLATPCR1"`) header + payload + trailing SHA-256."""
    if d2 <= 0 or k <= 0 or n_slots <= 0:
        raise ReceiptFormatError("ERR_PCR_ZERO_DIM", EXIT_TAMPER_OR_CORRUPT)
    if mode not in (PCR_MODE_SINGLE_SLOT, PCR_MODE_MULTISLOT):
        raise ReceiptFormatError("ERR_PCR_INVALID_MODE", EXIT_TAMPER_OR_CORRUPT)
    if mode == PCR_MODE_SINGLE_SLOT and n_slots != 1:
        raise ReceiptFormatError("ERR_PCR_SINGLE_SLOT_COUNT", EXIT_TAMPER_OR_CORRUPT)
    if len(weights_sha256) != SHA256_LEN:
        raise ReceiptFormatError("ERR_PCR_WEIGHTS_SHA_LEN", EXIT_TAMPER_OR_CORRUPT)
    if (
        len(slot_decisions) != n_slots
        or len(z2_slots) != n_slots * d2
        or len(claimed_codes) != n_slots * k
    ):
        raise ReceiptFormatError("ERR_PCR_SLICE_LEN_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

    payload_len = expected_pcr_payload_len(d2, k, n_slots)
    header = _PCR_HEADER_STRUCT.pack(
        PCR_MAGIC,
        FORMAT_VERSION_V1,
        mode,
        overall_decision,
        0,
        halted_slot & _U32_MAX,
        d2,
        k,
        n_slots,
        payload_len,
        bytes(weights_sha256),
    )
    z_clean = [_require_i64(v, f"z2[{i}]") for i, v in enumerate(z2_slots)]
    parts: list[bytes] = [
        header,
        bytes(int(sd) & 0xFF for sd in slot_decisions),
        struct.pack(f"<{len(z_clean)}q", *z_clean),
    ]
    for idx, c in enumerate(claimed_codes):
        parts.append(_pack_i128_le(c, f"claimed_codes[{idx}]"))

    body = b"".join(parts)
    if len(body) != PCR_HEADER_LEN + payload_len:
        raise ReceiptFormatError("ERR_PCR_INTERNAL_LEN", EXIT_TAMPER_OR_CORRUPT)
    receipt_sha = hashlib.sha256(body).digest()
    return body + receipt_sha


def mint_single_slot_receipt_pcr(
    weights_pcrw: bytes | bytearray | memoryview | str | Path,
    z2: Sequence[int],
) -> bytes:
    """Mint a canonical single-slot 4-regime `.pcr` receipt matching Rust `mint_single_slot_receipt_pcr`."""
    w_dict = decode_weights_pcrw(weights_pcrw)
    d2 = w_dict["d2"]
    k = w_dict["k"]
    if len(z2) != d2:
        raise ReceiptFormatError("ERR_PCR_Z2_DIM_MISMATCH", EXIT_TAMPER_OR_CORRUPT)
    z_clean = [_require_i64(v, f"z2[{i}]") for i, v in enumerate(z2)]
    tag, code = _replay_head_checked_i128(w_dict, 0, z_clean)
    halted_slot = NO_HALTED_SLOT if tag == SLOT_DECISION_PASS_QUANTIZED else 0
    return encode_receipt_pcr_raw(
        mode=PCR_MODE_SINGLE_SLOT,
        overall_decision=tag,
        halted_slot=halted_slot,
        d2=d2,
        k=k,
        n_slots=1,
        weights_sha256=w_dict["file_sha256"],
        slot_decisions=[tag],
        z2_slots=z_clean,
        claimed_codes=code,
    )


def mint_multislot_receipt_pcr(
    weights_pcrw: bytes | bytearray | memoryview | str | Path,
    z2_slots: Sequence[Sequence[int]],
) -> bytes:
    """Mint a canonical multi-slot (`L_lat`) `.pcr` receipt matching Rust `mint_multislot_receipt_pcr`."""
    w_dict = decode_weights_pcrw(weights_pcrw)
    d2 = w_dict["d2"]
    k = w_dict["k"]
    n_heads = w_dict["n_heads"]
    z_flat, n_slots, _ = _flatten_mat_i64(
        z2_slots, "z2_slots", expected_cols=d2, require_nonempty=True
    )
    if n_heads not in (1, n_slots):
        raise ReceiptFormatError("ERR_PCR_HEAD_COUNT_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

    slot_decisions = [SLOT_DECISION_UNEVALUATED] * n_slots
    claimed_codes = [0] * (n_slots * k)
    halted_at: int | None = None

    for slot_idx in range(n_slots):
        head_idx = 0 if n_heads == 1 else slot_idx
        z_row = z_flat[slot_idx * d2 : (slot_idx + 1) * d2]
        tag, code = _replay_head_checked_i128(w_dict, head_idx, z_row)
        slot_decisions[slot_idx] = tag
        if tag == SLOT_DECISION_PASS_QUANTIZED:
            claimed_codes[slot_idx * k : (slot_idx + 1) * k] = code
        else:
            halted_at = slot_idx
            break

    if halted_at is None:
        overall = MULTI_OVERALL_PASS_PACKET
        halted_slot = NO_HALTED_SLOT
    else:
        overall = MULTI_OVERALL_HALTED_SLOT
        halted_slot = halted_at

    return encode_receipt_pcr_raw(
        mode=PCR_MODE_MULTISLOT,
        overall_decision=overall,
        halted_slot=halted_slot,
        d2=d2,
        k=k,
        n_slots=n_slots,
        weights_sha256=w_dict["file_sha256"],
        slot_decisions=slot_decisions,
        z2_slots=z_flat,
        claimed_codes=claimed_codes,
    )


def encode_receipt_pcr(
    weights_pcrw: bytes | bytearray | memoryview | str | Path,
    *,
    z2: Sequence[int] | None = None,
    z2_slots: Sequence[Sequence[int]] | None = None,
) -> bytes:
    """Unified `.pcr` receipt minter for single-slot (`z2=...`) or multi-slot (`z2_slots=...`)."""
    if (z2 is None) == (z2_slots is None):
        raise ReceiptFormatError("ERR_ENCODE_PCR_SPECIFY_EXACTLY_ONE_OF_Z2_OR_Z2_SLOTS")
    if z2 is not None:
        return mint_single_slot_receipt_pcr(weights_pcrw, z2)
    assert z2_slots is not None
    return mint_multislot_receipt_pcr(weights_pcrw, z2_slots)


def decode_receipt_pcr(src: bytes | bytearray | memoryview | str | Path) -> dict[str, Any]:
    """Strictly decode a `.pcr` receipt and check its framing and trailing SHA-256 (integrity only)."""
    buf = _read_bytes_or_path(src, "RECEIPT", oversized_error_code="ERR_PCR_FRAME_TOO_LARGE")
    if len(buf) > MAX_STREAM_FRAME_BYTES:
        raise ReceiptFormatError("ERR_PCR_FRAME_TOO_LARGE", EXIT_TAMPER_OR_CORRUPT)
    min_len = PCR_HEADER_LEN + SHA256_LEN
    if len(buf) < min_len:
        raise ReceiptFormatError("ERR_PCR_TRUNCATED_HEADER", EXIT_TAMPER_OR_CORRUPT)

    (
        magic,
        version,
        mode,
        overall_decision,
        reserved,
        halted_slot,
        d2,
        k,
        n_slots,
        header_payload_len,
        weights_sha256,
    ) = _PCR_HEADER_STRUCT.unpack_from(buf, 0)

    if magic != PCR_MAGIC:
        raise ReceiptFormatError("ERR_PCR_BAD_MAGIC", EXIT_TAMPER_OR_CORRUPT)
    if version != FORMAT_VERSION_V1:
        raise ReceiptFormatError("ERR_PCR_UNSUPPORTED_VERSION", EXIT_TAMPER_OR_CORRUPT)
    if reserved != 0:
        raise ReceiptFormatError("ERR_PCR_NONZERO_RESERVED", EXIT_TAMPER_OR_CORRUPT)
    if d2 == 0 or k == 0 or n_slots == 0:
        raise ReceiptFormatError("ERR_PCR_ZERO_DIM", EXIT_TAMPER_OR_CORRUPT)
    if mode not in (PCR_MODE_SINGLE_SLOT, PCR_MODE_MULTISLOT):
        raise ReceiptFormatError("ERR_PCR_INVALID_MODE", EXIT_TAMPER_OR_CORRUPT)
    if mode == PCR_MODE_SINGLE_SLOT and n_slots != 1:
        raise ReceiptFormatError("ERR_PCR_SINGLE_SLOT_COUNT", EXIT_TAMPER_OR_CORRUPT)
    if n_slots > MAX_PCR_SLOTS:
        raise ReceiptFormatError("ERR_PCR_DIM_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

    exp_payload = expected_pcr_payload_len(d2, k, n_slots)
    if header_payload_len != exp_payload:
        raise ReceiptFormatError("ERR_PCR_PAYLOAD_LEN_MISMATCH", EXIT_TAMPER_OR_CORRUPT)
    exp_total = PCR_HEADER_LEN + exp_payload + SHA256_LEN
    if len(buf) != exp_total:
        raise ReceiptFormatError("ERR_PCR_EXACT_LEN_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

    body_end = PCR_HEADER_LEN + exp_payload
    receipt_sha256 = buf[body_end:exp_total]
    computed_sha = hashlib.sha256(buf[:body_end]).digest()
    if not hmac.compare_digest(computed_sha, receipt_sha256):
        raise ReceiptFormatError("ERR_PCR_SHA256_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

    if mode == PCR_MODE_SINGLE_SLOT and overall_decision > SLOT_DECISION_REJECT_IN_SPAN_SHIFT:
        raise ReceiptFormatError("ERR_PCR_INVALID_DECISION_TAG", EXIT_TAMPER_OR_CORRUPT)
    if mode == PCR_MODE_MULTISLOT and overall_decision > MULTI_OVERALL_HALTED_SLOT:
        raise ReceiptFormatError("ERR_PCR_INVALID_MULTI_TAG", EXIT_TAMPER_OR_CORRUPT)

    mv = memoryview(buf)
    cur = PCR_HEADER_LEN
    slot_decisions = list(buf[cur : cur + n_slots])
    cur += n_slots
    for sd in slot_decisions:
        if sd > SLOT_DECISION_REJECT_IN_SPAN_SHIFT and sd != SLOT_DECISION_UNEVALUATED:
            raise ReceiptFormatError("ERR_PCR_INVALID_SLOT_TAG", EXIT_TAMPER_OR_CORRUPT)

    z_cnt = n_slots * d2
    z_flat = list(struct.unpack_from(f"<{z_cnt}q", mv, cur))
    cur += z_cnt * 8
    z2_slots = [z_flat[i * d2 : (i + 1) * d2] for i in range(n_slots)]

    code_cnt = n_slots * k
    claimed_codes_flat = [_unpack_i128_le(mv, cur + i * 16) for i in range(code_cnt)]
    cur += code_cnt * 16
    if cur != body_end:
        raise ReceiptFormatError("ERR_PCR_CURSOR_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

    return {
        "mode": mode,
        "overall_decision": overall_decision,
        "halted_slot": halted_slot,
        "d2": d2,
        "k": k,
        "n_slots": n_slots,
        "weights_sha256": weights_sha256,
        "slot_decisions": slot_decisions,
        "z2_slots": z2_slots,
        "z2_flat": z_flat,
        "claimed_codes_flat": claimed_codes_flat,
        "claimed_codes": [claimed_codes_flat[i * k : (i + 1) * k] for i in range(n_slots)],
        "receipt_sha256": receipt_sha256,
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib RFC 8032 Ed25519 & Canonical Zigzag-LEB128 (`PLATPCR2`)
# ---------------------------------------------------------------------------

# The Ed25519 code below (to the end of make_malleable_sig_s_plus_l_py) implements RFC 8032
# (S. Josefsson, I. Liusvaara, "Edwards-Curve Digital Signature Algorithm (EdDSA)", January 2017).
# Its decomposition, its constant definitions and the names point_add, point_mul, point_compress,
# point_decompress and recover_x follow the illustrative Python in section 6 of that RFC. The code
# was written for this project: it uses the decoding method of section 5.1.3, adds strict length
# and range checks and small-order rejection, and compares encodings with hmac.compare_digest.
# It has not been independently audited. Signing is not constant time (_ed25519_point_mul is
# double-and-add on Python integers) and secrets are not erased: do not sign with a key that matters.

_ED25519_P: int = (1 << 255) - 19
_ED25519_L: int = (1 << 252) + 27742317777372353535851937790883648493
_ED25519_D: int = (-121665 * pow(121666, _ED25519_P - 2, _ED25519_P)) % _ED25519_P
_ED25519_I: int = pow(2, (_ED25519_P - 1) // 4, _ED25519_P)
_ED25519_IDENTITY: tuple[int, int, int, int] = (0, 1, 1, 0)


def _ed25519_recover_x(y: int, x_sign: int) -> int | None:
    if y >= _ED25519_P:
        return None
    p = _ED25519_P
    u = (y * y - 1) % p
    v = (_ED25519_D * y * y + 1) % p
    v3 = (v * v * v) % p
    v7 = (v3 * v3 * v) % p
    x = (u * v3 * pow((u * v7) % p, (p - 5) // 8, p)) % p
    vxx = (v * x * x) % p
    if vxx == u:
        pass
    elif vxx == (-u) % p:
        x = (x * _ED25519_I) % p
    else:
        return None
    if x == 0 and x_sign == 1:
        return None
    if (x & 1) != x_sign:
        x = p - x
    return x


_BY_INIT: int = (4 * pow(5, _ED25519_P - 2, _ED25519_P)) % _ED25519_P
_BX_INIT: int | None = _ed25519_recover_x(_BY_INIT, 0)
assert _BX_INIT is not None
_ED25519_BASE: tuple[int, int, int, int] = (
    _BX_INIT,
    _BY_INIT,
    1,
    (_BX_INIT * _BY_INIT) % _ED25519_P,
)


def _ed25519_point_add(
    p1: tuple[int, int, int, int],
    p2: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    p = _ED25519_P
    a = ((y1 - x1) * (y2 - x2)) % p
    b = ((y1 + x1) * (y2 + x2)) % p
    c = (t1 * 2 * _ED25519_D * t2) % p
    d = (z1 * 2 * z2) % p
    e = (b - a) % p
    f = (d - c) % p
    g = (d + c) % p
    h = (b + a) % p
    return ((e * f) % p, (g * h) % p, (f * g) % p, (e * h) % p)


def _ed25519_point_mul(scalar: int, pt: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    res = _ED25519_IDENTITY
    cur = pt
    s = scalar
    while s > 0:
        if s & 1:
            res = _ed25519_point_add(res, cur)
        cur = _ed25519_point_add(cur, cur)
        s >>= 1
    return res


def _ed25519_point_compress(pt: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = pt
    p = _ED25519_P
    inv_z = pow(z, p - 2, p)
    xn = (x * inv_z) % p
    yn = (y * inv_z) % p
    return (yn | ((xn & 1) << 255)).to_bytes(32, byteorder="little")


def _ed25519_point_decompress_strict(enc: bytes) -> tuple[int, int, int, int] | None:
    if len(enc) != 32:
        return None
    raw = int.from_bytes(enc, byteorder="little")
    y = raw & ((1 << 255) - 1)
    x_sign = (raw >> 255) & 1
    x = _ed25519_recover_x(y, x_sign)
    if x is None:
        return None
    return (x, y, 1, (x * y) % _ED25519_P)


def _ed25519_is_small_order_point(pt: tuple[int, int, int, int]) -> bool:
    p8 = _ed25519_point_mul(8, pt)
    return (p8[0] % _ED25519_P) == 0 and (p8[1] % _ED25519_P) == (p8[2] % _ED25519_P)


def is_small_order_pubkey_py(pubkey: bytes | bytearray | memoryview) -> bool:
    """Return `True` iff `pubkey` canonically decompresses to one of the 8 small-order points (`[8]A == neutral`).

    A mixed-order key (a prime-order point plus a small-order point) returns `False`.
    """
    if not isinstance(pubkey, (bytes, bytearray, memoryview)):
        return False
    pt = _ed25519_point_decompress_strict(bytes(pubkey))
    if pt is None:
        return False
    return _ed25519_is_small_order_point(pt)


def _ed25519_clamp_seed(seed: bytes | bytearray | memoryview) -> tuple[int, bytes, bytes]:
    if not isinstance(seed, (bytes, bytearray, memoryview)):
        raise ValueError(f"ERR_INVALID_SEED_TYPE: got {type(seed).__name__}")
    raw = bytes(seed)
    if len(raw) != 32:
        raise ValueError(f"ERR_INVALID_SEED_LEN: expected 32 bytes, got {len(raw)}")
    digest = hashlib.sha512(raw).digest()
    a_arr = bytearray(digest[:32])
    a_arr[0] &= 248
    a_arr[31] &= 127
    a_arr[31] |= 64
    s_scalar = int.from_bytes(a_arr, byteorder="little")
    pubkey = _ed25519_point_compress(_ed25519_point_mul(s_scalar, _ED25519_BASE))
    return (s_scalar, digest[32:64], pubkey)


def ed25519_pubkey_from_seed_py(seed: bytes | bytearray | memoryview) -> bytes:
    """Pure-stdlib Python RFC 8032 Ed25519 public-key derivation from a 32-byte seed."""
    _, _, pubkey = _ed25519_clamp_seed(seed)
    return pubkey


def ed25519_sign_py(
    seed: bytes | bytearray | memoryview,
    msg: bytes | bytearray | memoryview,
) -> bytes:
    """Pure-stdlib Python RFC 8032 PureEdDSA Ed25519 deterministic signature `(R || S)`.

    Not constant time and secrets are not erased: for tests and fixtures, not for a key that matters.
    """
    if not isinstance(msg, (bytes, bytearray, memoryview)):
        raise ValueError(f"ERR_INVALID_MSG_TYPE: got {type(msg).__name__}")
    msg_bytes = bytes(msg)
    s_scalar, prefix, pubkey = _ed25519_clamp_seed(seed)
    r_scalar = int.from_bytes(hashlib.sha512(prefix + msg_bytes).digest(), "little") % _ED25519_L
    r_enc = _ed25519_point_compress(_ed25519_point_mul(r_scalar, _ED25519_BASE))
    k_scalar = (
        int.from_bytes(hashlib.sha512(r_enc + pubkey + msg_bytes).digest(), "little") % _ED25519_L
    )
    s_out = (r_scalar + k_scalar * s_scalar) % _ED25519_L
    return r_enc + s_out.to_bytes(32, byteorder="little")


def ed25519_verify_py(
    pubkey: bytes | bytearray | memoryview,
    msg: bytes | bytearray | memoryview,
    sig: bytes | bytearray | memoryview,
) -> bool:
    """Pure-stdlib Python RFC 8032 Ed25519 verifier (`S < L`, canonical points, `[S]B == R + [k]A`).

    The equation is the cofactorless one. Small-order `pubkey` is rejected; mixed-order `pubkey` and
    small-order `R` are not.
    """
    if (
        not isinstance(pubkey, (bytes, bytearray, memoryview))
        or not isinstance(msg, (bytes, bytearray, memoryview))
        or not isinstance(sig, (bytes, bytearray, memoryview))
    ):
        return False
    pk_b = bytes(pubkey)
    sig_b = bytes(sig)
    msg_b = bytes(msg)
    if len(pk_b) != 32 or len(sig_b) != 64:
        return False
    r_enc = sig_b[:32]
    s_int = int.from_bytes(sig_b[32:64], byteorder="little")
    if s_int >= _ED25519_L:
        return False
    a_pt = _ed25519_point_decompress_strict(pk_b)
    if a_pt is None or _ed25519_is_small_order_point(a_pt):
        return False
    r_pt = _ed25519_point_decompress_strict(r_enc)
    if r_pt is None:
        return False
    k_scalar = int.from_bytes(hashlib.sha512(r_enc + pk_b + msg_b).digest(), "little") % _ED25519_L
    lhs = _ed25519_point_compress(_ed25519_point_mul(s_int, _ED25519_BASE))
    rhs = _ed25519_point_compress(
        _ed25519_point_add(r_pt, _ed25519_point_mul(k_scalar, a_pt))
    )
    return hmac.compare_digest(lhs, rhs)


def make_malleable_sig_s_plus_l_py(sig: bytes | bytearray | memoryview) -> bytes:
    """Return `(R || (S + L))` for RFC 8032 `S < L` malleability rejection tests."""
    sig_b = bytes(sig)
    if len(sig_b) != 64:
        raise ValueError(f"ERR_INVALID_SIG_LEN: expected 64 bytes, got {len(sig_b)}")
    s_int = int.from_bytes(sig_b[32:64], byteorder="little")
    s_plus_l = (s_int + _ED25519_L) & ((1 << 256) - 1)
    return sig_b[:32] + s_plus_l.to_bytes(32, byteorder="little")


def _normalize_optional_pubkey(pubkey: bytes | bytearray | memoryview | str | None) -> bytes | None:
    if pubkey is None:
        return None
    if isinstance(pubkey, str):
        if len(pubkey) != 64:
            raise ReceiptFormatError("ERR_CLI_INVALID_PUBKEY", EXIT_TAMPER_OR_CORRUPT)
        try:
            raw = bytes.fromhex(pubkey)
        except ValueError as exc:
            raise ReceiptFormatError("ERR_CLI_INVALID_PUBKEY", EXIT_TAMPER_OR_CORRUPT) from exc
        if len(raw) != 32:
            raise ReceiptFormatError("ERR_CLI_INVALID_PUBKEY", EXIT_TAMPER_OR_CORRUPT)
        return raw
    if isinstance(pubkey, (bytes, bytearray, memoryview)):
        raw = bytes(pubkey)
        if len(raw) != 32:
            raise ReceiptFormatError("ERR_CLI_INVALID_PUBKEY", EXIT_TAMPER_OR_CORRUPT)
        return raw
    raise ReceiptFormatError("ERR_CLI_INVALID_PUBKEY", EXIT_TAMPER_OR_CORRUPT)


def _require_u64(val: Any, name: str) -> int:
    iv = _require_int(val, name)
    if iv < 0 or iv > _U64_MAX:
        raise ReceiptFormatError(f"ERR_U64_RANGE_{name}", EXIT_TAMPER_OR_CORRUPT)
    return iv


def encode_zigzag_leb128_i64(val: int) -> bytes:
    """Encode `val: i64` as canonical `1..=10`-byte zigzag-LEB128 (`byte10 <= 0x01`, zero overlong padding)."""
    iv = _require_i64(val, "zigzag_i64")
    zz = ((iv << 1) ^ (iv >> 63)) & _U64_MAX
    out = bytearray()
    while zz >= 0x80:
        out.append((zz & 0x7F) | 0x80)
        zz >>= 7
    out.append(zz)
    return bytes(out)


def decode_zigzag_leb128_i64(
    buf: bytes | bytearray | memoryview,
    offset: int = 0,
) -> tuple[int, int]:
    """Strictly decode canonical `1..=10`-byte zigzag-LEB128 `i64`, rejecting overlong/overflow encodings."""
    n = len(buf)
    if offset < 0 or offset >= n:
        raise ReceiptFormatError("ERR_PCR2_TRUNCATED_VARINT", EXIT_TAMPER_OR_CORRUPT)
    b0 = buf[offset]
    if (b0 & 0x80) == 0:
        u = b0
        return ((u >> 1) ^ -(u & 1), offset + 1)

    acc = 0
    for idx in range(10):
        pos = offset + idx
        if pos >= n:
            raise ReceiptFormatError("ERR_PCR2_TRUNCATED_VARINT", EXIT_TAMPER_OR_CORRUPT)
        byte = buf[pos]
        if idx == 9:
            if (byte & 0x80) != 0:
                raise ReceiptFormatError("ERR_PCR2_VARINT_OVERFLOW_LEN", EXIT_TAMPER_OR_CORRUPT)
            if byte > 0x01:
                raise ReceiptFormatError("ERR_PCR2_VARINT_OVERFLOW_BITS", EXIT_TAMPER_OR_CORRUPT)
        if (byte & 0x80) == 0:
            if idx > 0 and byte == 0:
                raise ReceiptFormatError("ERR_PCR2_NONCANONICAL_VARINT", EXIT_TAMPER_OR_CORRUPT)
            acc |= (byte & 0x7F) << (7 * idx)
            return ((acc >> 1) ^ -(acc & 1), pos + 1)
        acc |= (byte & 0x7F) << (7 * idx)
    raise ReceiptFormatError("ERR_PCR2_VARINT_OVERFLOW_LEN", EXIT_TAMPER_OR_CORRUPT)


def encode_zigzag_leb128_i128(val: int) -> bytes:
    """Encode `val: i128` as canonical `1..=19`-byte zigzag-LEB128 (`byte19 <= 0x03`, zero overlong padding)."""
    iv = _require_i128(val, "zigzag_i128")
    zz = ((iv << 1) ^ (iv >> 127)) & _U128_MAX
    out = bytearray()
    while zz >= 0x80:
        out.append((zz & 0x7F) | 0x80)
        zz >>= 7
    out.append(zz)
    return bytes(out)


def decode_zigzag_leb128_i128(
    buf: bytes | bytearray | memoryview,
    offset: int = 0,
) -> tuple[int, int]:
    """Strictly decode canonical `1..=19`-byte zigzag-LEB128 `i128`, rejecting overlong/overflow encodings."""
    n = len(buf)
    if offset < 0 or offset >= n:
        raise ReceiptFormatError("ERR_PCR2_TRUNCATED_VARINT", EXIT_TAMPER_OR_CORRUPT)
    b0 = buf[offset]
    if (b0 & 0x80) == 0:
        u = b0
        return ((u >> 1) ^ -(u & 1), offset + 1)

    acc = 0
    for idx in range(19):
        pos = offset + idx
        if pos >= n:
            raise ReceiptFormatError("ERR_PCR2_TRUNCATED_VARINT", EXIT_TAMPER_OR_CORRUPT)
        byte = buf[pos]
        if idx == 18:
            if (byte & 0x80) != 0:
                raise ReceiptFormatError("ERR_PCR2_VARINT128_OVERFLOW_LEN", EXIT_TAMPER_OR_CORRUPT)
            if byte > 0x03:
                raise ReceiptFormatError("ERR_PCR2_VARINT128_OVERFLOW_BITS", EXIT_TAMPER_OR_CORRUPT)
        if (byte & 0x80) == 0:
            if idx > 0 and byte == 0:
                raise ReceiptFormatError("ERR_PCR2_NONCANONICAL_VARINT", EXIT_TAMPER_OR_CORRUPT)
            acc |= (byte & 0x7F) << (7 * idx)
            return ((acc >> 1) ^ -(acc & 1), pos + 1)
        acc |= (byte & 0x7F) << (7 * idx)
    raise ReceiptFormatError("ERR_PCR2_VARINT128_OVERFLOW_LEN", EXIT_TAMPER_OR_CORRUPT)


def build_pcr2_sig_prefix(
    *,
    weights_sha256: bytes,
    epoch_id: int,
    mode: int,
    overall_decision: int,
    halted_slot: int,
    d2: int,
    k: int,
    n_slots: int,
) -> bytes:
    """Construct the 74-byte domain-separated Ed25519 signing prefix matching Rust `build_pcr2_sig_prefix`."""
    return _PCR2_SIG_PREFIX_STRUCT.pack(
        PCR2_SIG_DOMAIN,
        bytes(weights_sha256),
        epoch_id & _U64_MAX,
        mode & 0xFF,
        overall_decision & 0xFF,
        halted_slot & _U32_MAX,
        d2 & _U32_MAX,
        k & _U32_MAX,
        n_slots & _U32_MAX,
    )


def encode_receipt_pcr_v2_raw(
    *,
    mode: int,
    overall_decision: int,
    halted_slot: int,
    d2: int,
    k: int,
    n_slots: int,
    epoch_id: int,
    weights_sha256: bytes,
    signing_seed: bytes | bytearray | memoryview | None,
    slot_decisions: Sequence[int],
    z2_slots: Sequence[int],
    claimed_codes: Sequence[int],
) -> bytes:
    """Encode explicit `PLATPCR2` (`FORMAT_VERSION_V2 = 2`) header + varint payload + Ed25519 + SHA-256."""
    ep = _require_u64(epoch_id, "epoch_id")
    if d2 <= 0 or k <= 0 or n_slots <= 0:
        raise ReceiptFormatError("ERR_PCR2_ZERO_DIM", EXIT_TAMPER_OR_CORRUPT)
    if d2 > _U32_MAX or k > _U32_MAX or n_slots > _U32_MAX:
        raise ReceiptFormatError("ERR_PCR2_DIM_U32_OVERFLOW", EXIT_TAMPER_OR_CORRUPT)
    if mode not in (PCR_MODE_SINGLE_SLOT, PCR_MODE_MULTISLOT):
        raise ReceiptFormatError("ERR_PCR2_INVALID_MODE", EXIT_TAMPER_OR_CORRUPT)
    if mode == PCR_MODE_SINGLE_SLOT and n_slots != 1:
        raise ReceiptFormatError("ERR_PCR2_SINGLE_SLOT_COUNT", EXIT_TAMPER_OR_CORRUPT)
    if len(weights_sha256) != SHA256_LEN:
        raise ReceiptFormatError("ERR_PCR2_WEIGHTS_SHA_LEN", EXIT_TAMPER_OR_CORRUPT)
    if (
        len(slot_decisions) != n_slots
        or len(z2_slots) != n_slots * d2
        or len(claimed_codes) != n_slots * k
    ):
        raise ReceiptFormatError("ERR_PCR2_SLICE_LEN_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

    payload_parts: list[bytes] = [bytes(int(sd) & 0xFF for sd in slot_decisions)]
    for z in z2_slots:
        payload_parts.append(encode_zigzag_leb128_i64(z))
    for c in claimed_codes:
        payload_parts.append(encode_zigzag_leb128_i128(c))
    payload = b"".join(payload_parts)
    payload_len = len(payload)

    if signing_seed is None:
        auth_flags = PCR2_AUTH_UNSIGNED
        pubkey = b"\x00" * 32
        sig = b"\x00" * 64
    else:
        seed_b = bytes(signing_seed)
        if len(seed_b) != 32:
            raise ReceiptFormatError("ERR_PCR2_SEED_LEN", EXIT_TAMPER_OR_CORRUPT)
        auth_flags = PCR2_AUTH_ED25519
        pubkey = ed25519_pubkey_from_seed_py(seed_b)
        sig_prefix = build_pcr2_sig_prefix(
            weights_sha256=bytes(weights_sha256),
            epoch_id=ep,
            mode=mode,
            overall_decision=overall_decision,
            halted_slot=halted_slot,
            d2=d2,
            k=k,
            n_slots=n_slots,
        )
        sig = ed25519_sign_py(seed_b, sig_prefix + payload)

    header = _PCR2_HEADER_STRUCT.pack(
        PCR2_MAGIC,
        FORMAT_VERSION_V2,
        mode,
        overall_decision,
        auth_flags,
        0,
        halted_slot & _U32_MAX,
        d2,
        k,
        n_slots,
        payload_len,
        ep,
        bytes(weights_sha256),
        pubkey,
        sig,
    )
    body = header + payload
    receipt_sha = hashlib.sha256(body).digest()
    return body + receipt_sha


def mint_single_slot_receipt_pcr_v2(
    weights_pcrw: bytes | bytearray | memoryview | str | Path,
    z2: Sequence[int],
    *,
    epoch_id: int = 0,
    signing_seed: bytes | bytearray | memoryview | None = None,
) -> bytes:
    """Mint a canonical single-slot `PLATPCR2` receipt matching Rust `mint_single_slot_receipt_pcr_v2`."""
    w_dict = decode_weights_pcrw(weights_pcrw)
    d2 = w_dict["d2"]
    k = w_dict["k"]
    if len(z2) != d2:
        raise ReceiptFormatError("ERR_PCR2_Z2_DIM_MISMATCH", EXIT_TAMPER_OR_CORRUPT)
    z_clean = [_require_i64(v, f"z2[{i}]") for i, v in enumerate(z2)]
    tag, code = _replay_head_checked_i128(w_dict, 0, z_clean)
    halted_slot = NO_HALTED_SLOT if tag == SLOT_DECISION_PASS_QUANTIZED else 0
    return encode_receipt_pcr_v2_raw(
        mode=PCR_MODE_SINGLE_SLOT,
        overall_decision=tag,
        halted_slot=halted_slot,
        d2=d2,
        k=k,
        n_slots=1,
        epoch_id=epoch_id,
        weights_sha256=w_dict["file_sha256"],
        signing_seed=signing_seed,
        slot_decisions=[tag],
        z2_slots=z_clean,
        claimed_codes=code,
    )


def mint_multislot_receipt_pcr_v2(
    weights_pcrw: bytes | bytearray | memoryview | str | Path,
    z2_slots: Sequence[Sequence[int]],
    *,
    epoch_id: int = 0,
    signing_seed: bytes | bytearray | memoryview | None = None,
) -> bytes:
    """Mint a canonical multi-slot (`L_lat`) `PLATPCR2` receipt matching Rust `mint_multislot_receipt_pcr_v2`."""
    w_dict = decode_weights_pcrw(weights_pcrw)
    d2 = w_dict["d2"]
    k = w_dict["k"]
    n_heads = w_dict["n_heads"]
    z_flat, n_slots, _ = _flatten_mat_i64(
        z2_slots, "z2_slots", expected_cols=d2, require_nonempty=True
    )
    if n_heads not in (1, n_slots):
        raise ReceiptFormatError("ERR_PCR2_HEAD_COUNT_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

    slot_decisions = [SLOT_DECISION_UNEVALUATED] * n_slots
    claimed_codes = [0] * (n_slots * k)
    halted_at: int | None = None

    for slot_idx in range(n_slots):
        head_idx = 0 if n_heads == 1 else slot_idx
        z_row = z_flat[slot_idx * d2 : (slot_idx + 1) * d2]
        tag, code = _replay_head_checked_i128(w_dict, head_idx, z_row)
        slot_decisions[slot_idx] = tag
        if tag == SLOT_DECISION_PASS_QUANTIZED:
            claimed_codes[slot_idx * k : (slot_idx + 1) * k] = code
        else:
            halted_at = slot_idx
            break

    if halted_at is None:
        overall = MULTI_OVERALL_PASS_PACKET
        halted_slot = NO_HALTED_SLOT
    else:
        overall = MULTI_OVERALL_HALTED_SLOT
        halted_slot = halted_at

    return encode_receipt_pcr_v2_raw(
        mode=PCR_MODE_MULTISLOT,
        overall_decision=overall,
        halted_slot=halted_slot,
        d2=d2,
        k=k,
        n_slots=n_slots,
        epoch_id=epoch_id,
        weights_sha256=w_dict["file_sha256"],
        signing_seed=signing_seed,
        slot_decisions=slot_decisions,
        z2_slots=z_flat,
        claimed_codes=claimed_codes,
    )


def encode_receipt_pcr_v2(
    weights_pcrw: bytes | bytearray | memoryview | str | Path,
    *,
    z2: Sequence[int] | None = None,
    z2_slots: Sequence[Sequence[int]] | None = None,
    epoch_id: int = 0,
    signing_seed: bytes | bytearray | memoryview | None = None,
) -> bytes:
    """Unified `PLATPCR2` receipt minter for single-slot (`z2=...`) or multi-slot (`z2_slots=...`)."""
    if (z2 is None) == (z2_slots is None):
        raise ReceiptFormatError("ERR_ENCODE_PCR2_SPECIFY_EXACTLY_ONE_OF_Z2_OR_Z2_SLOTS")
    if z2 is not None:
        return mint_single_slot_receipt_pcr_v2(
            weights_pcrw, z2, epoch_id=epoch_id, signing_seed=signing_seed
        )
    assert z2_slots is not None
    return mint_multislot_receipt_pcr_v2(
        weights_pcrw, z2_slots, epoch_id=epoch_id, signing_seed=signing_seed
    )


def decode_receipt_pcr_v2(
    src: bytes | bytearray | memoryview | str | Path,
    *,
    pubkey: bytes | bytearray | memoryview | str | None = None,
    min_epoch: int = 0,
    expected_weights: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strictly decode a `PLATPCR2` receipt and check framing, SHA-256, epoch floor, and Ed25519 signature.

    With `pubkey=None` a signed receipt is checked against the key it carries (self-consistency, not
    producer authenticity) and an unsigned receipt is accepted.
    """
    req_pk = _normalize_optional_pubkey(pubkey)
    min_ep = _require_u64(min_epoch, "min_epoch")
    buf = _read_bytes_or_path(src, "RECEIPT")
    if len(buf) > MAX_STREAM_FRAME_BYTES:
        raise ReceiptFormatError("ERR_PCR2_FRAME_TOO_LARGE", EXIT_TAMPER_OR_CORRUPT)
    min_len = PCR2_HEADER_LEN + SHA256_LEN
    if len(buf) < min_len:
        raise ReceiptFormatError("ERR_PCR2_TRUNCATED_HEADER", EXIT_TAMPER_OR_CORRUPT)

    (
        magic,
        version,
        mode,
        overall_decision,
        auth_flags,
        reserved,
        halted_slot,
        d2,
        k,
        n_slots,
        header_payload_len,
        epoch_id,
        weights_sha256,
        producer_pubkey,
        ed25519_sig,
    ) = _PCR2_HEADER_STRUCT.unpack_from(buf, 0)

    if magic != PCR2_MAGIC:
        raise ReceiptFormatError("ERR_PCR2_BAD_MAGIC", EXIT_TAMPER_OR_CORRUPT)
    if version != FORMAT_VERSION_V2:
        raise ReceiptFormatError("ERR_PCR2_UNSUPPORTED_VERSION", EXIT_TAMPER_OR_CORRUPT)
    if reserved != 0:
        raise ReceiptFormatError("ERR_PCR2_NONZERO_RESERVED", EXIT_TAMPER_OR_CORRUPT)
    if auth_flags not in (PCR2_AUTH_UNSIGNED, PCR2_AUTH_ED25519):
        raise ReceiptFormatError("ERR_PCR2_INVALID_AUTH_FLAGS", EXIT_TAMPER_OR_CORRUPT)
    if d2 == 0 or k == 0 or n_slots == 0:
        raise ReceiptFormatError("ERR_PCR2_ZERO_DIM", EXIT_TAMPER_OR_CORRUPT)
    if mode not in (PCR_MODE_SINGLE_SLOT, PCR_MODE_MULTISLOT):
        raise ReceiptFormatError("ERR_PCR2_INVALID_MODE", EXIT_TAMPER_OR_CORRUPT)
    if mode == PCR_MODE_SINGLE_SLOT and n_slots != 1:
        raise ReceiptFormatError("ERR_PCR2_SINGLE_SLOT_COUNT", EXIT_TAMPER_OR_CORRUPT)

    exp_total = PCR2_HEADER_LEN + header_payload_len + SHA256_LEN
    if len(buf) != exp_total:
        raise ReceiptFormatError("ERR_PCR2_EXACT_LEN_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

    body_end = PCR2_HEADER_LEN + header_payload_len
    receipt_sha256 = buf[body_end:exp_total]
    computed_sha = hashlib.sha256(buf[:body_end]).digest()
    if not hmac.compare_digest(computed_sha, receipt_sha256):
        raise ReceiptFormatError("ERR_PCR2_SHA256_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

    if mode == PCR_MODE_SINGLE_SLOT and overall_decision > SLOT_DECISION_REJECT_IN_SPAN_SHIFT:
        raise ReceiptFormatError("ERR_PCR2_INVALID_DECISION_TAG", EXIT_TAMPER_OR_CORRUPT)
    if mode == PCR_MODE_MULTISLOT and overall_decision > MULTI_OVERALL_HALTED_SLOT:
        raise ReceiptFormatError("ERR_PCR2_INVALID_MULTI_TAG", EXIT_TAMPER_OR_CORRUPT)

    if epoch_id < min_ep:
        raise ReceiptFormatError("ERR_PCR2_STALE_EPOCH", EXIT_TAMPER_OR_CORRUPT)

    payload_slice = buf[PCR2_HEADER_LEN:body_end]
    if auth_flags == PCR2_AUTH_UNSIGNED:
        if producer_pubkey != (b"\x00" * 32) or ed25519_sig != (b"\x00" * 64):
            raise ReceiptFormatError("ERR_PCR2_UNSIGNED_NONZERO_AUTH", EXIT_TAMPER_OR_CORRUPT)
        if req_pk is not None:
            if is_small_order_pubkey_py(req_pk):
                raise ReceiptFormatError("ERR_PCR2_SMALL_ORDER_PUBKEY", EXIT_TAMPER_OR_CORRUPT)
            raise ReceiptFormatError("ERR_PCR2_MISSING_SIGNATURE", EXIT_TAMPER_OR_CORRUPT)
    else:
        if is_small_order_pubkey_py(producer_pubkey):
            raise ReceiptFormatError("ERR_PCR2_SMALL_ORDER_PUBKEY", EXIT_TAMPER_OR_CORRUPT)
        if req_pk is not None:
            if is_small_order_pubkey_py(req_pk):
                raise ReceiptFormatError("ERR_PCR2_SMALL_ORDER_PUBKEY", EXIT_TAMPER_OR_CORRUPT)
            if not hmac.compare_digest(producer_pubkey, req_pk):
                raise ReceiptFormatError("ERR_PCR2_PUBKEY_MISMATCH", EXIT_TAMPER_OR_CORRUPT)
        sig_prefix = build_pcr2_sig_prefix(
            weights_sha256=weights_sha256,
            epoch_id=epoch_id,
            mode=mode,
            overall_decision=overall_decision,
            halted_slot=halted_slot,
            d2=d2,
            k=k,
            n_slots=n_slots,
        )
        if not ed25519_verify_py(producer_pubkey, sig_prefix + payload_slice, ed25519_sig):
            raise ReceiptFormatError("ERR_PCR2_ED25519_VERIFY_FAILED", EXIT_TAMPER_OR_CORRUPT)

    if expected_weights is not None:
        if not hmac.compare_digest(weights_sha256, expected_weights["file_sha256"]):
            raise ReceiptFormatError("ERR_WEIGHTS_SHA256_MISMATCH", EXIT_TAMPER_OR_CORRUPT)
        if d2 != expected_weights["d2"] or k != expected_weights["k"]:
            raise ReceiptFormatError("ERR_PCR2_DIM_MISMATCH", EXIT_TAMPER_OR_CORRUPT)
    if n_slots > MAX_PCR_SLOTS:
        raise ReceiptFormatError("ERR_PCR2_DIM_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

    sd_end = PCR2_HEADER_LEN + n_slots
    if sd_end > body_end:
        raise ReceiptFormatError("ERR_PCR2_TRUNCATED_PAYLOAD", EXIT_TAMPER_OR_CORRUPT)
    rem_body = body_end - sd_end
    z_cnt = n_slots * d2
    code_cnt = n_slots * k
    if z_cnt > rem_body or code_cnt > rem_body or (z_cnt + code_cnt) > rem_body:
        raise ReceiptFormatError("ERR_PCR2_TRUNCATED_PAYLOAD", EXIT_TAMPER_OR_CORRUPT)

    slot_decisions = list(buf[PCR2_HEADER_LEN:sd_end])
    for sd in slot_decisions:
        if sd > SLOT_DECISION_REJECT_IN_SPAN_SHIFT and sd != SLOT_DECISION_UNEVALUATED:
            raise ReceiptFormatError("ERR_PCR2_INVALID_SLOT_TAG", EXIT_TAMPER_OR_CORRUPT)

    mv = memoryview(buf)
    cur = sd_end
    z_flat: list[int] = []
    for _ in range(z_cnt):
        val, next_cur = decode_zigzag_leb128_i64(mv, cur)
        if next_cur > body_end:
            raise ReceiptFormatError("ERR_PCR2_VARINT_PAST_BODY", EXIT_TAMPER_OR_CORRUPT)
        z_flat.append(val)
        cur = next_cur

    claimed_codes_flat: list[int] = []
    for _ in range(code_cnt):
        val, next_cur = decode_zigzag_leb128_i128(mv, cur)
        if next_cur > body_end:
            raise ReceiptFormatError("ERR_PCR2_VARINT_PAST_BODY", EXIT_TAMPER_OR_CORRUPT)
        claimed_codes_flat.append(val)
        cur = next_cur

    if cur != body_end:
        raise ReceiptFormatError("ERR_PCR2_PAYLOAD_TRAILING_BYTES", EXIT_TAMPER_OR_CORRUPT)

    return {
        "format_version": FORMAT_VERSION_V2,
        "mode": mode,
        "overall_decision": overall_decision,
        "auth_flags": auth_flags,
        "halted_slot": halted_slot,
        "d2": d2,
        "k": k,
        "n_slots": n_slots,
        "epoch_id": epoch_id,
        "weights_sha256": weights_sha256,
        "producer_pubkey": producer_pubkey,
        "ed25519_sig": ed25519_sig,
        "ed25519_verified": auth_flags == PCR2_AUTH_ED25519,
        "slot_decisions": slot_decisions,
        "z2_slots": [z_flat[i * d2 : (i + 1) * d2] for i in range(n_slots)],
        "z2_flat": z_flat,
        "claimed_codes_flat": claimed_codes_flat,
        "claimed_codes": [claimed_codes_flat[i * k : (i + 1) * k] for i in range(n_slots)],
        "receipt_sha256": receipt_sha256,
    }


def verify_receipt_python(
    weights_pcrw: bytes | bytearray | memoryview | str | Path,
    receipt_pcr: bytes | bytearray | memoryview | str | Path,
    *,
    pubkey: bytes | bytearray | memoryview | str | None = None,
    min_epoch: int = 0,
    max_frame_bytes: int = MAX_STREAM_FRAME_BYTES,
) -> dict[str, Any]:
    """Verify a `PLATPCR1` or `PLATPCR2` receipt in Python, with the exit codes of `platonic-verify` (`0/1/2/3`).

    It returns `3` (overflow) for some receipts that the Rust program decides, because it holds every
    intermediate value in 128 bits. Where the two differ, the Rust program's answer counts.
    """
    try:
        req_pk = _normalize_optional_pubkey(pubkey)
        min_ep = _require_u64(min_epoch, "min_epoch")
        mfb = _require_int(max_frame_bytes, "max_frame_bytes")
        if mfb <= 0 or mfb > MAX_STREAM_FRAME_BYTES:
            raise ReceiptFormatError("ERR_CLI_INVALID_MAX_FRAME_BYTES", EXIT_TAMPER_OR_CORRUPT)
        w_dict = decode_weights_pcrw(weights_pcrw)
        raw_pcr = _read_bytes_or_path(receipt_pcr, "RECEIPT", max_bytes=mfb)
        if len(raw_pcr) > mfb:
            raise ReceiptFormatError("ERR_PCR2_FRAME_TOO_LARGE", EXIT_TAMPER_OR_CORRUPT)
        if len(raw_pcr) < 8:
            raise ReceiptFormatError("ERR_PCR_TRUNCATED_HEADER", EXIT_TAMPER_OR_CORRUPT)

        if raw_pcr[:8] == PCR_MAGIC:
            if req_pk is not None:
                if is_small_order_pubkey_py(req_pk):
                    raise ReceiptFormatError("ERR_PCR2_SMALL_ORDER_PUBKEY", EXIT_TAMPER_OR_CORRUPT)
                raise ReceiptFormatError("ERR_PCR_UNSIGNED_DOWNGRADE", EXIT_TAMPER_OR_CORRUPT)
            if min_ep > 0:
                raise ReceiptFormatError("ERR_PCR_STALE_EPOCH", EXIT_TAMPER_OR_CORRUPT)
            r_dict = decode_receipt_pcr(raw_pcr)
            fmt_ver = FORMAT_VERSION_V1
            epoch_val = 0
            ed_ok = False
            pk_hex: str | None = None
        elif raw_pcr[:8] == PCR2_MAGIC:
            r_dict = decode_receipt_pcr_v2(
                raw_pcr,
                pubkey=req_pk,
                min_epoch=min_ep,
                expected_weights=w_dict,
            )
            fmt_ver = FORMAT_VERSION_V2
            epoch_val = r_dict["epoch_id"]
            ed_ok = bool(r_dict["ed25519_verified"])
            pk_hex = r_dict["producer_pubkey"].hex() if ed_ok else None
        else:
            raise ReceiptFormatError("ERR_PCR_BAD_MAGIC", EXIT_TAMPER_OR_CORRUPT)

        if not hmac.compare_digest(r_dict["weights_sha256"], w_dict["file_sha256"]):
            raise ReceiptFormatError("ERR_WEIGHTS_SHA256_MISMATCH", EXIT_TAMPER_OR_CORRUPT)
        if r_dict["d2"] != w_dict["d2"] or r_dict["k"] != w_dict["k"]:
            raise ReceiptFormatError("ERR_PCR_WEIGHTS_DIM_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

        d2 = r_dict["d2"]
        k = r_dict["k"]
        n_slots = r_dict["n_slots"]

        if r_dict["mode"] == PCR_MODE_SINGLE_SLOT:
            exp_tag, exp_code = _replay_head_checked_i128(w_dict, 0, r_dict["z2_slots"][0])
            exp_halted = NO_HALTED_SLOT if exp_tag == SLOT_DECISION_PASS_QUANTIZED else 0
            if (
                r_dict["overall_decision"] != exp_tag
                or r_dict["slot_decisions"][0] != exp_tag
                or r_dict["halted_slot"] != exp_halted
                or r_dict["claimed_codes_flat"] != exp_code
            ):
                raise ReceiptFormatError("ERR_PCR_DECISION_OR_CODE_MISMATCH", EXIT_DECISION_MISMATCH)

            dec_name = _TAG_TO_DECISION[exp_tag]
            return {
                "verified": True,
                "exit_code": EXIT_OK,
                "format_version": fmt_ver,
                "mode": "single_slot",
                "decision": dec_name,
                "halted_slot": None if exp_halted == NO_HALTED_SLOT else 0,
                "n_slots": 1,
                "d2": d2,
                "k": k,
                "epoch_id": epoch_val,
                "ed25519_verified": ed_ok,
                "producer_pubkey": pk_hex,
                "slot_decisions": [dec_name],
                "code": exp_code if exp_tag == SLOT_DECISION_PASS_QUANTIZED else None,
                "packet": None,
                "weights_sha256": w_dict["file_sha256"].hex(),
                "receipt_sha256": r_dict["receipt_sha256"].hex(),
            }

        n_heads = w_dict["n_heads"]
        if n_heads not in (1, n_slots):
            raise ReceiptFormatError("ERR_PCR_HEAD_COUNT_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

        exp_slot_tags = [SLOT_DECISION_UNEVALUATED] * n_slots
        exp_codes = [0] * (n_slots * k)
        packet_rows: list[list[int]] = []
        halted_at: int | None = None

        for slot_idx in range(n_slots):
            head_idx = 0 if n_heads == 1 else slot_idx
            tag, code = _replay_head_checked_i128(w_dict, head_idx, r_dict["z2_slots"][slot_idx])
            exp_slot_tags[slot_idx] = tag
            if tag == SLOT_DECISION_PASS_QUANTIZED:
                exp_codes[slot_idx * k : (slot_idx + 1) * k] = code
                packet_rows.append(code)
            else:
                halted_at = slot_idx
                break

        exp_overall = MULTI_OVERALL_PASS_PACKET if halted_at is None else MULTI_OVERALL_HALTED_SLOT
        exp_halted = NO_HALTED_SLOT if halted_at is None else halted_at
        if (
            r_dict["overall_decision"] != exp_overall
            or r_dict["halted_slot"] != exp_halted
            or r_dict["slot_decisions"] != exp_slot_tags
            or r_dict["claimed_codes_flat"] != exp_codes
        ):
            raise ReceiptFormatError(
                "ERR_PCR_MULTISLOT_DECISION_MISMATCH", EXIT_DECISION_MISMATCH
            )

        return {
            "verified": True,
            "exit_code": EXIT_OK,
            "format_version": fmt_ver,
            "mode": "multislot",
            "decision": "PassPacket" if halted_at is None else "HaltedSlot",
            "halted_slot": halted_at,
            "n_slots": n_slots,
            "d2": d2,
            "k": k,
            "epoch_id": epoch_val,
            "ed25519_verified": ed_ok,
            "producer_pubkey": pk_hex,
            "slot_decisions": [_TAG_TO_DECISION[t] for t in exp_slot_tags],
            "code": None,
            "packet": packet_rows if halted_at is None else None,
            "weights_sha256": w_dict["file_sha256"].hex(),
            "receipt_sha256": r_dict["receipt_sha256"].hex(),
        }
    except ReceiptFormatError as exc:
        return {
            "verified": False,
            "exit_code": exc.exit_code,
            "error": exc.error_code,
        }


def verify_receipt_cli(
    weights_pcrw: bytes | bytearray | memoryview | str | Path,
    receipt_pcr: bytes | bytearray | memoryview | str | Path,
    *,
    pubkey: bytes | bytearray | memoryview | str | None = None,
    min_epoch: int = 0,
    monotonic_epochs: bool = False,
    state_file: str | Path | None = None,
    max_frame_bytes: int | None = None,
    repeat: int = 1,
    timeout_sec: float = 15.0,
) -> dict[str, Any]:
    """Verify `.pcrw` + `.pcr`/`.pcr v2` via standalone `runtime/build/platonic-verify verify`."""
    cli_bin = ensure_platonic_verify_cli()
    rep = _require_int(repeat, "repeat")
    if rep < 1:
        raise ValueError(f"ERR_INVALID_REPEAT: repeat must be >= 1, got {rep}")
    min_ep = _require_int(min_epoch, "min_epoch")
    if min_ep < 0:
        raise ValueError(f"ERR_INVALID_MIN_EPOCH: min_epoch must be >= 0, got {min_ep}")
    if not isinstance(monotonic_epochs, bool):
        raise ValueError(f"ERR_INVALID_MONOTONIC_EPOCHS: expected bool, got {type(monotonic_epochs).__name__}")
    mfb_opt = _require_int(max_frame_bytes, "max_frame_bytes") if max_frame_bytes is not None else None

    pk_arg: str | None = None
    if pubkey is not None:
        if isinstance(pubkey, str):
            pk_arg = pubkey
        elif isinstance(pubkey, (bytes, bytearray, memoryview)):
            pk_arg = bytes(pubkey).hex()
        else:
            raise ValueError(f"ERR_INVALID_PUBKEY_TYPE: {type(pubkey).__name__}")

    with tempfile.TemporaryDirectory(prefix="platonic-pcr-") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        if isinstance(weights_pcrw, (str, Path)):
            w_path = Path(weights_pcrw)
        else:
            w_path = tmp_dir / "operator.pcrw"
            w_path.write_bytes(bytes(weights_pcrw))

        if isinstance(receipt_pcr, (str, Path)):
            r_path = Path(receipt_pcr)
        else:
            r_path = tmp_dir / "receipt.pcr"
            r_path.write_bytes(bytes(receipt_pcr))

        cmd = [
            str(cli_bin),
            "verify",
            "--weights",
            str(w_path),
            "--receipt",
            str(r_path),
            "--json",
        ]
        if pk_arg is not None:
            cmd.extend(["--pubkey", pk_arg])
        if min_ep > 0:
            cmd.extend(["--min-epoch", str(min_ep)])
        if monotonic_epochs:
            cmd.append("--monotonic-epochs")
        if state_file is not None:
            cmd.extend(["--state-file", str(Path(state_file))])
        if mfb_opt is not None:
            cmd.extend(["--max-frame-bytes", str(mfb_opt)])
        if rep > 1:
            cmd.extend(["--repeat", str(rep)])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        stdout_txt = proc.stdout.strip()
        if not stdout_txt:
            raise RuntimeError(
                f"ERR_CLI_EMPTY_OUTPUT (rc={proc.returncode}): stderr={proc.stderr!r}"
            )
        parsed = json.loads(stdout_txt)
        parsed["returncode"] = proc.returncode
        if proc.returncode != parsed.get("exit_code"):
            raise RuntimeError(
                f"ERR_CLI_EXIT_MISMATCH: returncode={proc.returncode} != json exit_code={parsed.get('exit_code')}"
            )
        return parsed


class _StreamClient:
    """The running `platonic-verify stream` program behind the two stream verifiers.

    The program answers the frames in the order in which they arrive, so an answer belongs to a frame by
    its position. Calls from several threads therefore take turns, and after a call that did not finish
    (Ctrl-C, a timeout raised by a signal handler) every later call is refused with
    `ERR_STREAM_DESYNCHRONIZED`, because the missing answers are still in the pipe: make a new verifier.
    In rare cases such an exception also leaves a lock taken. If it is the lock of this verifier, a call from
    another thread waits for ever, and a new verifier helps. If it is a lock inside Python's `threading` module
    (see "Note on Signal Handlers and Exceptions" in the documentation of `signal`), `verify_frames` hangs on a
    new verifier as well, and only a new process helps.
    An answer that accepts a frame also names the frame's SHA-256 digest, which is compared.
    """

    _cli_bin: Path
    _min_epoch: int
    _monotonic_epochs: bool
    _state_file: Path | None
    _tmp_dir: tempfile.TemporaryDirectory[str] | None

    def _start(self, operator_args: Sequence[str]) -> None:
        cmd = [str(self._cli_bin), "stream", *operator_args, "--json"]
        if self._min_epoch > 0:
            cmd.extend(["--min-epoch", str(self._min_epoch)])
        if self._monotonic_epochs:
            cmd.append("--monotonic-epochs")
        if self._state_file is not None:
            cmd.extend(["--state-file", str(self._state_file)])
        self._turn = threading.RLock()
        self._call_open = False
        self._last_error: str | None = None
        self._end_text: str | None = None
        self._proc: subprocess.Popen[bytes] | None = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=262144,
        )

    @contextmanager
    def _exchange(self) -> Iterator[subprocess.Popen[bytes]]:
        """Lend the program to one call, from the first byte sent to the last answer read."""
        with self._turn:
            if self._proc is None:
                raise RuntimeError("ERR_STREAM_CLOSED")
            if self._call_open:
                raise RuntimeError(
                    "ERR_STREAM_DESYNCHRONIZED: an earlier call did not finish; make a new verifier"
                )
            self._call_open = True
            yield self._proc
            self._call_open = False

    def _read_verdict(self, proc: subprocess.Popen[bytes], frame: bytes) -> dict[str, Any] | None:
        """Read the answer to `frame`, or return `None` if the program has ended."""
        assert proc.stdout is not None
        line = proc.stdout.readline()
        if not line.endswith(b"\n"):  # Nothing, or the first part of an answer.
            return None
        verdict: dict[str, Any] = json.loads(line.decode("utf-8"))
        if verdict.get("verified") is True:
            # Hash the frame itself: a tampered copy still carries the digest of the original at its end.
            if verdict.get("receipt_sha256") != hashlib.sha256(frame[:-SHA256_LEN]).hexdigest():
                raise RuntimeError(
                    "ERR_STREAM_DESYNCHRONIZED: the answer names another frame; make a new verifier"
                )
        self._last_error = verdict.get("error")
        return verdict

    def _ended(self, proc: subprocess.Popen[bytes]) -> RuntimeError:
        """Say why the program ended: its error output, or the error in its last answer (a failed start)."""
        rc = proc.wait()
        with self._turn:
            if self._end_text is None:  # The pipe can be read once; later calls give the same reason.
                assert proc.stderr is not None
                self._end_text = proc.stderr.read().decode("utf-8", errors="replace").strip()
        # When the program was ended from outside, its last answer does not say why.
        reason = self._end_text or (self._last_error if rc > 0 else None)
        return RuntimeError(f"ERR_STREAM_DAEMON_EXITED (rc={rc}): {reason or 'no error output'}")

    def _exchange_one(self, header: bytes, frame: bytes) -> dict[str, Any]:
        with self._exchange() as proc:
            assert proc.stdin is not None
            try:
                proc.stdin.write(header)
                proc.stdin.write(frame)
                proc.stdin.flush()
            except BrokenPipeError:
                pass  # The program has ended. What it left in its output says why.
            verdict = self._read_verdict(proc, frame)
        if verdict is None:
            raise self._ended(proc)
        return verdict

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def send_raw_length_header_only(self, declared_len: int) -> dict[str, Any]:
        """Send only a 4-byte `u32_le` frame header (`0` or `> MAX_STREAM_FRAME_BYTES`) for framing tests."""
        iv = _require_int(declared_len, "declared_len")
        if iv != 0 and iv <= MAX_STREAM_FRAME_BYTES:
            raise ValueError(
                "ERR_RAW_HEADER_MUST_BE_ZERO_OR_OVERSIZED: non-empty in-bounds headers require frame bytes"
            )
        return self._exchange_one(struct.pack("<I", min(max(iv, 0), _U32_MAX)), b"")

    def verify_frame(self, receipt_pcr: bytes | bytearray | memoryview) -> dict[str, Any]:
        """Verify one frame over the persistent stream."""
        if not isinstance(receipt_pcr, (bytes, bytearray, memoryview)):
            raise ValueError(f"ERR_INVALID_FRAME_BYTES: got {type(receipt_pcr).__name__}")
        raw = bytes(receipt_pcr)
        n = len(raw)
        if n == 0 or n > MAX_STREAM_FRAME_BYTES:
            return self.send_raw_length_header_only(n)
        return self._exchange_one(struct.pack("<I", n), raw)

    def verify_frames(
        self,
        frames: Sequence[bytes | bytearray | memoryview],
    ) -> list[dict[str, Any]]:
        """Pipeline a batch of frames through the persistent stream and return one verdict per frame."""
        raws: list[bytes] = []
        for idx, fr in enumerate(frames):
            if not isinstance(fr, (bytes, bytearray, memoryview)):
                raise ValueError(f"ERR_INVALID_FRAME_BYTES[{idx}]: got {type(fr).__name__}")
            raws.append(bytes(fr))
        chunks: list[bytes] = []
        for raw in raws:
            chunks.append(struct.pack("<I", min(len(raw), _U32_MAX)))
            if len(raw) <= MAX_STREAM_FRAME_BYTES:
                chunks.append(raw)
        wire_blob = b"".join(chunks)
        write_err: list[BaseException] = []
        out: list[dict[str, Any]] = []

        with self._exchange() as proc:
            stdin_pipe = proc.stdin
            assert stdin_pipe is not None

            def _feed_stdin() -> None:
                try:
                    stdin_pipe.write(wire_blob)
                    stdin_pipe.flush()
                except BaseException as exc:  # pragma: no cover - surfaced after the answers are read
                    write_err.append(exc)

            feeder = threading.Thread(target=_feed_stdin, daemon=True)
            try:
                feeder.start()  # An interruption can arrive here when the thread already writes.
                for raw in raws:
                    verdict = self._read_verdict(proc, raw)
                    if verdict is None:
                        break
                    out.append(verdict)
            except BaseException:
                proc.kill()  # Its missing answers have no reader, and `feeder` would wait for it for ever.
                raise
            finally:
                if feeder.is_alive():
                    feeder.join(timeout=5.0)
        if len(out) < len(raws):
            raise self._ended(proc)
        if write_err:
            raise RuntimeError(f"ERR_STREAM_STDIN_WRITE: {write_err[0]}") from write_err[0]
        return out

    def close(self) -> int:
        """Close `stdin`, wait for clean daemon exit (`EXIT_OK = 0`), and clean up temporary files."""
        rc = 0
        if self._proc is not None:
            try:
                if self._proc.stdin is not None and not self._proc.stdin.closed:
                    with suppress(BrokenPipeError):  # The program has ended before it read everything.
                        self._proc.stdin.close()
                rc = self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                rc = self._proc.wait()
            finally:
                if self._proc.stdout is not None:
                    self._proc.stdout.close()
                if self._proc.stderr is not None:
                    self._proc.stderr.close()
                self._proc = None
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None
        return rc

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class StreamReceiptVerifier(_StreamClient):
    """Persistent `platonic-verify stream` daemon wrapper amortizing `.pcrw` load/SHA-256 across frames."""

    def __init__(
        self,
        weights_pcrw: bytes | bytearray | memoryview | str | Path,
        *,
        pubkey: bytes | bytearray | memoryview | str | None = None,
        min_epoch: int = 0,
        monotonic_epochs: bool = False,
        state_file: str | Path | None = None,
    ) -> None:
        self._cli_bin: Path = ensure_platonic_verify_cli()
        self._min_epoch: int = _require_int(min_epoch, "min_epoch")
        if self._min_epoch < 0:
            raise ValueError(f"ERR_INVALID_MIN_EPOCH: min_epoch must be >= 0, got {self._min_epoch}")
        if not isinstance(monotonic_epochs, bool):
            raise ValueError(
                f"ERR_INVALID_MONOTONIC_EPOCHS: expected bool, got {type(monotonic_epochs).__name__}"
            )
        self._monotonic_epochs: bool = monotonic_epochs
        self._state_file: Path | None = Path(state_file) if state_file is not None else None
        if pubkey is None:
            self._pubkey_hex: str | None = None
        elif isinstance(pubkey, str):
            self._pubkey_hex = pubkey
        elif isinstance(pubkey, (bytes, bytearray, memoryview)):
            self._pubkey_hex = bytes(pubkey).hex()
        else:
            raise ValueError(f"ERR_INVALID_PUBKEY_TYPE: {type(pubkey).__name__}")

        if (self._monotonic_epochs or self._state_file is not None) and self._pubkey_hex is None:
            raise ReceiptFormatError("ERR_CLI_RATCHET_REQUIRES_PINNED_KEY", EXIT_TAMPER_OR_CORRUPT)

        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        if isinstance(weights_pcrw, (str, Path)):
            self._weights_path = Path(weights_pcrw)
        else:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="platonic-stream-")
            self._weights_path = Path(self._tmp_dir.name) / "operator.pcrw"
            self._weights_path.write_bytes(bytes(weights_pcrw))

        operator_args = ["--weights", str(self._weights_path)]
        if self._pubkey_hex is not None:
            operator_args.extend(["--pubkey", self._pubkey_hex])
        self._start(operator_args)


# ---------------------------------------------------------------------------
# 5. v0.6 Multi-Producer Ed25519 Keyring (`--keyring <keyring.json>`)
# ---------------------------------------------------------------------------


def _parse_json_strict_python(text: str) -> Any:
    """Parse JSON rejecting duplicate keys (`ERR_KEYRING_DUPLICATE_JSON_KEY`) and floats (`ERR_KEYRING_FLOAT_FORBIDDEN`)."""

    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ReceiptFormatError("ERR_KEYRING_DUPLICATE_JSON_KEY", EXIT_TAMPER_OR_CORRUPT)
            out[k] = v
        return out

    def _no_float(_s: str) -> Any:
        raise ReceiptFormatError("ERR_KEYRING_FLOAT_FORBIDDEN", EXIT_TAMPER_OR_CORRUPT)

    def _no_const(_s: str) -> Any:
        raise ReceiptFormatError("ERR_KEYRING_FLOAT_FORBIDDEN", EXIT_TAMPER_OR_CORRUPT)

    try:
        return json.loads(
            text,
            object_pairs_hook=_no_dups,
            parse_float=_no_float,
            parse_constant=_no_const,
        )
    except ReceiptFormatError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise ReceiptFormatError("ERR_KEYRING_INVALID_JSON", EXIT_TAMPER_OR_CORRUPT) from exc


def _normalize_keyring_pubkey(pubkey: Any) -> bytes:
    if isinstance(pubkey, str):
        if len(pubkey) != 64:
            raise ReceiptFormatError("ERR_KEYRING_INVALID_PUBKEY", EXIT_TAMPER_OR_CORRUPT)
        try:
            raw = bytes.fromhex(pubkey)
        except ValueError as exc:
            raise ReceiptFormatError("ERR_KEYRING_INVALID_PUBKEY", EXIT_TAMPER_OR_CORRUPT) from exc
    elif isinstance(pubkey, (bytes, bytearray, memoryview)):
        raw = bytes(pubkey)
    else:
        raise ReceiptFormatError("ERR_KEYRING_INVALID_PUBKEY", EXIT_TAMPER_OR_CORRUPT)
    if len(raw) != 32:
        raise ReceiptFormatError("ERR_KEYRING_INVALID_PUBKEY", EXIT_TAMPER_OR_CORRUPT)
    pt = _ed25519_point_decompress_strict(raw)
    if pt is None or _ed25519_is_small_order_point(pt):
        raise ReceiptFormatError("ERR_KEYRING_INVALID_PUBKEY", EXIT_TAMPER_OR_CORRUPT)
    return raw


def _normalize_sha256_pin(pin: Any) -> bytes:
    if isinstance(pin, str):
        if len(pin) != 64:
            raise ReceiptFormatError(
                "ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH", EXIT_TAMPER_OR_CORRUPT
            )
        try:
            raw = bytes.fromhex(pin)
        except ValueError as exc:
            raise ReceiptFormatError(
                "ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH", EXIT_TAMPER_OR_CORRUPT
            ) from exc
    elif isinstance(pin, (bytes, bytearray, memoryview)):
        raw = bytes(pin)
    else:
        raise ReceiptFormatError(
            "ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH", EXIT_TAMPER_OR_CORRUPT
        )
    if len(raw) != 32:
        raise ReceiptFormatError(
            "ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH", EXIT_TAMPER_OR_CORRUPT
        )
    return raw


_WEIGHTS_FIELDS = ("weights_pcrw_path", "weights_pcrw_paths", "weights_pcrw", "weights_pcrw_list")
_SPOKE_FIELDS = {"spoke_id", "pubkey", "min_epoch", "weights_sha256", "allowed_weights_sha256", *_WEIGHTS_FIELDS}


def _check_spoke_fields(sp: dict[str, Any], idx: int) -> None:
    """Refuse what a manifest written from `sp` would leave out: an unknown field or a second weights source."""
    if sp.keys() - _SPOKE_FIELDS:
        raise ValueError(f"ERR_KEYRING_UNKNOWN_FIELD: spokes[{idx}]")
    if sum(sp.get(name) is not None for name in _WEIGHTS_FIELDS) != 1:
        raise ValueError(f"ERR_KEYRING_INVALID_WEIGHTS_SPEC: spokes[{idx}]")


def build_keyring_manifest(
    spokes: Sequence[dict[str, Any]],
    *,
    monotonic_epochs: bool = False,
) -> dict[str, Any]:
    """Construct a canonical `platonic_keyring_v1` JSON manifest dict from spoke descriptors."""
    if not isinstance(monotonic_epochs, bool):
        raise ValueError("ERR_KEYRING_INVALID_FIELD_TYPE: monotonic_epochs must be bool")
    if isinstance(spokes, (str, bytes, bytearray)) or not isinstance(spokes, Sequence) or not spokes:
        raise ValueError("ERR_KEYRING_EMPTY_SPOKES: spokes must be a non-empty sequence")

    manifest_spokes: list[dict[str, Any]] = []
    for idx, sp in enumerate(spokes):
        if not isinstance(sp, dict):
            raise ValueError(f"ERR_KEYRING_SPOKE_NOT_OBJECT: spokes[{idx}] must be dict")
        sid = sp.get("spoke_id")
        if not isinstance(sid, str) or not sid:
            raise ValueError(f"ERR_KEYRING_MISSING_SPOKE_ID: spokes[{idx}]")
        pk_bytes = _normalize_keyring_pubkey(sp.get("pubkey"))
        min_ep = sp.get("min_epoch", 0)
        if isinstance(min_ep, bool) or not isinstance(min_ep, int) or min_ep < 0 or min_ep > _U64_MAX:
            raise ValueError(f"ERR_KEYRING_INVALID_MIN_EPOCH: spokes[{idx}]")

        _check_spoke_fields(sp, idx)
        entry: dict[str, Any] = {
            "spoke_id": sid,
            "pubkey": pk_bytes.hex(),
            "min_epoch": min_ep,
        }
        # Both kinds of digest are copied: the reader refuses the kind that does not fit.
        if sp.get("weights_sha256") is not None:
            entry["weights_sha256"] = _normalize_sha256_pin(sp["weights_sha256"]).hex()
        if sp.get("allowed_weights_sha256") is not None:
            entry["allowed_weights_sha256"] = [_normalize_sha256_pin(x).hex() for x in sp["allowed_weights_sha256"]]
        if sp.get("weights_pcrw_paths") is not None:
            paths = sp["weights_pcrw_paths"]
            if (
                isinstance(paths, (str, bytes, bytearray))
                or not isinstance(paths, Sequence)
                or not paths
            ):
                raise ValueError(f"ERR_KEYRING_INVALID_WEIGHTS_SPEC: spokes[{idx}]")
            entry["weights_pcrw_paths"] = [str(p) for p in paths]
        elif sp.get("weights_pcrw_path") is not None:
            entry["weights_pcrw_path"] = str(sp["weights_pcrw_path"])
        else:
            raise ValueError(
                f"ERR_KEYRING_INVALID_WEIGHTS_SPEC: spokes[{idx}] requires weights_pcrw_path or weights_pcrw_paths"
            )
        manifest_spokes.append(entry)

    return {
        "schema_version": KEYRING_SCHEMA_VERSION,
        "monotonic_epochs": monotonic_epochs,
        "spokes": manifest_spokes,
    }


def write_keyring_bundle_dir(
    out_dir: str | Path,
    spokes: Sequence[dict[str, Any]],
    *,
    monotonic_epochs: bool = False,
) -> Path:
    """Materialize `.pcrw` files and `keyring.json` inside `out_dir`, returning `out_dir / 'keyring.json'`.

    Each element of `spokes` may pass in-memory bytes via `weights_pcrw` (or `weights_pcrw_list`)
    or existing paths via `weights_pcrw_path` / `weights_pcrw_paths`.
    """
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    normalized_spokes: list[dict[str, Any]] = []

    for idx, sp in enumerate(spokes):
        if not isinstance(sp, dict):
            raise ValueError(f"ERR_KEYRING_SPOKE_NOT_OBJECT: spokes[{idx}]")
        sid = sp.get("spoke_id")
        if not isinstance(sid, str) or not sid:
            raise ValueError(f"ERR_KEYRING_MISSING_SPOKE_ID: spokes[{idx}]")
        safe_stem = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in sid)
        _check_spoke_fields(sp, idx)
        entry = {name: value for name, value in sp.items() if name not in ("weights_pcrw", "weights_pcrw_list")}
        has_pin = sp.get("weights_sha256") is not None or sp.get("allowed_weights_sha256") is not None

        if "weights_pcrw_list" in sp and sp["weights_pcrw_list"] is not None:
            w_list = sp["weights_pcrw_list"]
            if isinstance(w_list, (str, bytes, bytearray)) or not isinstance(w_list, Sequence) or not w_list:
                raise ValueError("ERR_KEYRING_INVALID_WEIGHTS_SPEC")
            rel_names: list[str] = []
            sha_hexes: list[str] = []
            for w_i, w_src in enumerate(w_list):
                raw_w = _read_bytes_or_path(w_src, "WEIGHTS")
                w_dec = decode_weights_pcrw(raw_w)
                fname = f"spoke_{idx}_{safe_stem}_{w_i}.pcrw"
                (dest / fname).write_bytes(raw_w)
                rel_names.append(fname)
                sha_hexes.append(w_dec["file_sha256"].hex())
            entry["weights_pcrw_paths"] = rel_names
            if not has_pin:
                entry["allowed_weights_sha256"] = sha_hexes
        elif "weights_pcrw" in sp and sp["weights_pcrw"] is not None:
            raw_w = _read_bytes_or_path(sp["weights_pcrw"], "WEIGHTS")
            w_dec = decode_weights_pcrw(raw_w)
            fname = f"spoke_{idx}_{safe_stem}.pcrw"
            (dest / fname).write_bytes(raw_w)
            entry["weights_pcrw_path"] = fname
            if not has_pin:
                entry["weights_sha256"] = w_dec["file_sha256"].hex()

        normalized_spokes.append(entry)

    manifest = build_keyring_manifest(normalized_spokes, monotonic_epochs=monotonic_epochs)
    keyring_path = dest / "keyring.json"
    keyring_path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return keyring_path


def _load_verified_keyring_python(
    keyring: str | Path | dict[str, Any] | Sequence[dict[str, Any]],
    *,
    cli_min_epoch: int = 0,
    force_monotonic: bool = False,
) -> tuple[list[dict[str, Any]], bool]:
    """Parse and validate a keyring: a file path, a manifest dict or a list of spokes.

    Follows the Rust reader (`VerifiedKeyring`). For a malformed file the two can give different error codes.
    """
    global_min_ep = _require_u64(cli_min_epoch, "min_epoch")
    if not isinstance(force_monotonic, bool):
        raise ReceiptFormatError("ERR_KEYRING_INVALID_FIELD_TYPE", EXIT_TAMPER_OR_CORRUPT)

    base_dir: Path | None = None
    manifest_monotonic = False
    is_manifest = isinstance(keyring, (str, Path, dict))

    if isinstance(keyring, (str, Path)):
        kp = Path(keyring)
        try:
            json_text = kp.read_text(encoding="utf-8")
        except (OSError, ValueError) as exc:  # `ValueError`: not UTF-8, or a NUL character in the path
            raise ReceiptFormatError("ERR_IO_READ_KEYRING", EXIT_TAMPER_OR_CORRUPT) from exc
        root_obj = _parse_json_strict_python(json_text)
        base_dir = kp.parent
        raw_spokes, manifest_monotonic = _extract_keyring_root_object(root_obj)
    elif isinstance(keyring, dict):
        raw_spokes, manifest_monotonic = _extract_keyring_root_object(keyring)
    elif isinstance(keyring, Sequence) and not isinstance(keyring, (bytes, bytearray)):
        if not keyring:
            raise ReceiptFormatError("ERR_KEYRING_EMPTY_SPOKES", EXIT_TAMPER_OR_CORRUPT)
        raw_spokes = list(keyring)
    else:
        raise ReceiptFormatError("ERR_KEYRING_ROOT_NOT_OBJECT", EXIT_TAMPER_OR_CORRUPT)

    producers: list[dict[str, Any]] = []
    for sp in raw_spokes:
        if not isinstance(sp, dict):
            raise ReceiptFormatError("ERR_KEYRING_SPOKE_NOT_OBJECT", EXIT_TAMPER_OR_CORRUPT)
        allowed_keys = {
            "spoke_id",
            "pubkey",
            "weights_pcrw_path",
            "weights_pcrw_paths",
            "weights_sha256",
            "allowed_weights_sha256",
            "min_epoch",
        }
        if base_dir is None:  # weights held in memory: only from Python, never from a file
            allowed_keys |= {"weights_pcrw", "weights_pcrw_list"}
        for fk in sp:
            if fk not in allowed_keys:
                raise ReceiptFormatError("ERR_KEYRING_UNKNOWN_FIELD", EXIT_TAMPER_OR_CORRUPT)
        if is_manifest:
            # In a manifest a `null` is a wrong value, not a missing field: a digest that is `null` must not
            # count as "no digest to compare".
            for key_name, error_code in (
                ("weights_pcrw_path", "ERR_KEYRING_INVALID_WEIGHTS_SPEC"),
                ("weights_pcrw_paths", "ERR_KEYRING_INVALID_WEIGHTS_SPEC"),
                ("weights_sha256", "ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH"),
                ("allowed_weights_sha256", "ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH"),
            ):
                if key_name in sp and sp[key_name] is None:
                    raise ReceiptFormatError(error_code, EXIT_TAMPER_OR_CORRUPT)

        sid = sp.get("spoke_id")
        if not isinstance(sid, str) or not sid:
            raise ReceiptFormatError("ERR_KEYRING_MISSING_SPOKE_ID", EXIT_TAMPER_OR_CORRUPT)
        if any("\ud800" <= ch <= "\udfff" for ch in sid):  # half of a surrogate pair: not text, and Rust refuses it
            raise ReceiptFormatError("ERR_KEYRING_INVALID_JSON", EXIT_TAMPER_OR_CORRUPT)
        if any(p["spoke_id"] == sid for p in producers):
            raise ReceiptFormatError("ERR_KEYRING_DUPLICATE_SPOKE_ID", EXIT_TAMPER_OR_CORRUPT)

        if "pubkey" not in sp:
            raise ReceiptFormatError("ERR_KEYRING_INVALID_PUBKEY", EXIT_TAMPER_OR_CORRUPT)
        pk_bytes = _normalize_keyring_pubkey(sp["pubkey"])
        if any(hmac.compare_digest(p["pubkey"], pk_bytes) for p in producers):
            raise ReceiptFormatError("ERR_KEYRING_DUPLICATE_PUBKEY", EXIT_TAMPER_OR_CORRUPT)

        min_ep_raw = sp.get("min_epoch", 0)
        if (
            isinstance(min_ep_raw, bool)
            or not isinstance(min_ep_raw, int)
            or min_ep_raw < 0
            or min_ep_raw > _U64_MAX
        ):
            raise ReceiptFormatError("ERR_KEYRING_INVALID_MIN_EPOCH", EXIT_TAMPER_OR_CORRUPT)

        # Resolve weight sources (exactly one of single/multi path or in-memory bytes)
        w_spec_count = sum(
            1
            for key_name in (
                "weights_pcrw_path",
                "weights_pcrw_paths",
                "weights_pcrw",
                "weights_pcrw_list",
            )
            if key_name in sp and sp[key_name] is not None
        )
        if w_spec_count != 1:
            raise ReceiptFormatError("ERR_KEYRING_INVALID_WEIGHTS_SPEC", EXIT_TAMPER_OR_CORRUPT)

        has_single_pin = "weights_sha256" in sp and sp["weights_sha256"] is not None
        has_multi_pin = "allowed_weights_sha256" in sp and sp["allowed_weights_sha256"] is not None
        if has_single_pin and has_multi_pin:
            raise ReceiptFormatError("ERR_KEYRING_INVALID_WEIGHTS_SPEC", EXIT_TAMPER_OR_CORRUPT)

        raw_sources: list[Any] = []
        is_multi = False
        if "weights_pcrw_path" in sp and sp["weights_pcrw_path"] is not None:
            p_val = sp["weights_pcrw_path"]
            if not isinstance(p_val, (str, Path)) or not str(p_val):
                raise ReceiptFormatError("ERR_KEYRING_INVALID_WEIGHTS_SPEC", EXIT_TAMPER_OR_CORRUPT)
            p_obj = Path(p_val)
            if not p_obj.is_absolute() and base_dir is not None:
                p_obj = base_dir / p_obj
            raw_sources = [p_obj]
        elif "weights_pcrw_paths" in sp and sp["weights_pcrw_paths"] is not None:
            ps_val = sp["weights_pcrw_paths"]
            if (
                isinstance(ps_val, (str, bytes, bytearray))
                or not isinstance(ps_val, Sequence)
                or not ps_val
            ):
                raise ReceiptFormatError("ERR_KEYRING_INVALID_WEIGHTS_SPEC", EXIT_TAMPER_OR_CORRUPT)
            is_multi = True
            for elem in ps_val:
                if not isinstance(elem, (str, Path)) or not str(elem):
                    raise ReceiptFormatError(
                        "ERR_KEYRING_INVALID_WEIGHTS_SPEC", EXIT_TAMPER_OR_CORRUPT
                    )
                p_obj = Path(elem)
                if not p_obj.is_absolute() and base_dir is not None:
                    p_obj = base_dir / p_obj
                raw_sources.append(p_obj)
        elif "weights_pcrw" in sp and sp["weights_pcrw"] is not None:
            raw_sources = [sp["weights_pcrw"]]
        elif "weights_pcrw_list" in sp and sp["weights_pcrw_list"] is not None:
            wl = sp["weights_pcrw_list"]
            if isinstance(wl, (str, bytes, bytearray)) or not isinstance(wl, Sequence) or not wl:
                raise ReceiptFormatError("ERR_KEYRING_INVALID_WEIGHTS_SPEC", EXIT_TAMPER_OR_CORRUPT)
            is_multi = True
            raw_sources = list(wl)

        if is_multi and has_single_pin:
            raise ReceiptFormatError("ERR_KEYRING_INVALID_WEIGHTS_SPEC", EXIT_TAMPER_OR_CORRUPT)

        expected_pins: list[bytes] | None = None
        if has_single_pin:
            expected_pins = [_normalize_sha256_pin(sp["weights_sha256"])]
        elif has_multi_pin:
            pins_seq = sp["allowed_weights_sha256"]
            if (
                isinstance(pins_seq, (str, bytes, bytearray))
                or not isinstance(pins_seq, Sequence)
                or len(pins_seq) != len(raw_sources)
            ):
                raise ReceiptFormatError(
                    "ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH", EXIT_TAMPER_OR_CORRUPT
                )
            expected_pins = [_normalize_sha256_pin(p) for p in pins_seq]

        w_bundles: list[dict[str, Any]] = []
        for w_idx, src_item in enumerate(raw_sources):
            w_dec = decode_weights_pcrw(src_item)
            if expected_pins is not None and not hmac.compare_digest(
                w_dec["file_sha256"], expected_pins[w_idx]
            ):
                raise ReceiptFormatError(
                    "ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH", EXIT_TAMPER_OR_CORRUPT
                )
            if any(hmac.compare_digest(prev["file_sha256"], w_dec["file_sha256"]) for prev in w_bundles):
                raise ReceiptFormatError("ERR_KEYRING_DUPLICATE_WEIGHTS", EXIT_TAMPER_OR_CORRUPT)
            w_bundles.append(w_dec)

        producers.append(
            {
                "spoke_id": sid,
                "pubkey": pk_bytes,
                "pubkey_hex": pk_bytes.hex(),
                "authorized_weights": w_bundles,
                "min_epoch": max(min_ep_raw, global_min_ep),
            }
        )

    return (producers, bool(manifest_monotonic or force_monotonic))


def _extract_keyring_root_object(root_obj: Any) -> tuple[list[Any], bool]:
    if not isinstance(root_obj, dict):
        raise ReceiptFormatError("ERR_KEYRING_ROOT_NOT_OBJECT", EXIT_TAMPER_OR_CORRUPT)
    for key_name in root_obj:
        if key_name not in ("schema_version", "monotonic_epochs", "spokes"):
            raise ReceiptFormatError("ERR_KEYRING_UNKNOWN_FIELD", EXIT_TAMPER_OR_CORRUPT)
    if root_obj.get("schema_version") != KEYRING_SCHEMA_VERSION:
        raise ReceiptFormatError("ERR_KEYRING_BAD_SCHEMA_VERSION", EXIT_TAMPER_OR_CORRUPT)
    mono = root_obj.get("monotonic_epochs", False)
    if not isinstance(mono, bool):
        raise ReceiptFormatError("ERR_KEYRING_INVALID_FIELD_TYPE", EXIT_TAMPER_OR_CORRUPT)
    if "spokes" not in root_obj:
        raise ReceiptFormatError("ERR_KEYRING_MISSING_SPOKES", EXIT_TAMPER_OR_CORRUPT)
    spokes = root_obj["spokes"]
    if not isinstance(spokes, list):
        raise ReceiptFormatError("ERR_KEYRING_INVALID_FIELD_TYPE", EXIT_TAMPER_OR_CORRUPT)
    if not spokes:
        raise ReceiptFormatError("ERR_KEYRING_EMPTY_SPOKES", EXIT_TAMPER_OR_CORRUPT)
    return (spokes, mono)


_EPOCH_STATE_LOCK = threading.Lock()


def _advance_epoch(epoch_state: dict[str, int], spoke_id: str, epoch_id: int) -> None:
    """Record an accepted epoch. Another thread may have accepted the same one since the first comparison."""
    with _EPOCH_STATE_LOCK:
        if epoch_id < epoch_state.get(spoke_id, 0):
            raise ReceiptFormatError("ERR_PCR2_STALE_EPOCH", EXIT_TAMPER_OR_CORRUPT)
        epoch_state[spoke_id] = epoch_id + 1


def verify_receipt_keyring_python(
    keyring: str | Path | dict[str, Any] | Sequence[dict[str, Any]],
    receipt_pcr: bytes | bytearray | memoryview | str | Path,
    *,
    min_epoch: int = 0,
    monotonic_epochs: bool = False,
    epoch_state: dict[str, int] | None = None,
    max_frame_bytes: int = MAX_STREAM_FRAME_BYTES,
) -> dict[str, Any]:
    """Verify one receipt against a keyring in Python, following `platonic-verify verify --keyring`.

    `epoch_state` maps a spoke to the lowest epoch it may use next. With monotonic epochs, asked for here
    or in the keyring, it is required and is updated in place; without it every call would forget the last
    epoch and accept a replay. The Rust program decides; see `docs/PCR_SPEC.md`, section 8, for the
    differences.
    """
    try:
        mfb = _require_int(max_frame_bytes, "max_frame_bytes")
        if mfb <= 0 or mfb > MAX_STREAM_FRAME_BYTES:
            raise ReceiptFormatError("ERR_CLI_INVALID_MAX_FRAME_BYTES", EXIT_TAMPER_OR_CORRUPT)
        producers, use_monotonic = _load_verified_keyring_python(
            keyring,
            cli_min_epoch=min_epoch,
            force_monotonic=monotonic_epochs,
        )
        if use_monotonic and epoch_state is None:
            raise ReceiptFormatError("ERR_CLI_MONOTONIC_REQUIRES_STATE_FILE", EXIT_TAMPER_OR_CORRUPT)
        raw_pcr = _read_bytes_or_path(receipt_pcr, "RECEIPT", max_bytes=mfb)
        if len(raw_pcr) > mfb:
            raise ReceiptFormatError("ERR_PCR2_FRAME_TOO_LARGE", EXIT_TAMPER_OR_CORRUPT)
        if len(raw_pcr) < 8:
            raise ReceiptFormatError("ERR_PCR_TRUNCATED_HEADER", EXIT_TAMPER_OR_CORRUPT)
        if raw_pcr[:8] == PCR_MAGIC:
            raise ReceiptFormatError("ERR_PCR_UNSIGNED_DOWNGRADE", EXIT_TAMPER_OR_CORRUPT)
        if raw_pcr[:8] != PCR2_MAGIC:
            raise ReceiptFormatError("ERR_PCR_BAD_MAGIC", EXIT_TAMPER_OR_CORRUPT)

        min_len = PCR2_HEADER_LEN + SHA256_LEN
        if len(raw_pcr) < min_len:
            raise ReceiptFormatError("ERR_PCR2_TRUNCATED_HEADER", EXIT_TAMPER_OR_CORRUPT)

        (
            _magic,
            version,
            mode,
            overall_decision,
            auth_flags,
            reserved,
            halted_slot,
            d2,
            k,
            n_slots,
            header_payload_len,
            epoch_id,
            weights_sha256,
            producer_pubkey,
            ed25519_sig,
        ) = _PCR2_HEADER_STRUCT.unpack_from(raw_pcr, 0)

        if version != FORMAT_VERSION_V2:
            raise ReceiptFormatError("ERR_PCR2_UNSUPPORTED_VERSION", EXIT_TAMPER_OR_CORRUPT)
        if reserved != 0:
            raise ReceiptFormatError("ERR_PCR2_NONZERO_RESERVED", EXIT_TAMPER_OR_CORRUPT)
        if auth_flags not in (PCR2_AUTH_UNSIGNED, PCR2_AUTH_ED25519):
            raise ReceiptFormatError("ERR_PCR2_INVALID_AUTH_FLAGS", EXIT_TAMPER_OR_CORRUPT)
        if d2 == 0 or k == 0 or n_slots == 0:
            raise ReceiptFormatError("ERR_PCR2_ZERO_DIM", EXIT_TAMPER_OR_CORRUPT)
        if mode not in (PCR_MODE_SINGLE_SLOT, PCR_MODE_MULTISLOT):
            raise ReceiptFormatError("ERR_PCR2_INVALID_MODE", EXIT_TAMPER_OR_CORRUPT)
        if mode == PCR_MODE_SINGLE_SLOT and n_slots != 1:
            raise ReceiptFormatError("ERR_PCR2_SINGLE_SLOT_COUNT", EXIT_TAMPER_OR_CORRUPT)

        exp_total = PCR2_HEADER_LEN + header_payload_len + SHA256_LEN
        if len(raw_pcr) != exp_total:
            raise ReceiptFormatError("ERR_PCR2_EXACT_LEN_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

        body_end = PCR2_HEADER_LEN + header_payload_len
        receipt_sha256 = raw_pcr[body_end:exp_total]
        computed_sha = hashlib.sha256(raw_pcr[:body_end]).digest()
        if not hmac.compare_digest(computed_sha, receipt_sha256):
            raise ReceiptFormatError("ERR_PCR2_SHA256_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

        if mode == PCR_MODE_SINGLE_SLOT and overall_decision > SLOT_DECISION_REJECT_IN_SPAN_SHIFT:
            raise ReceiptFormatError("ERR_PCR2_INVALID_DECISION_TAG", EXIT_TAMPER_OR_CORRUPT)
        if mode == PCR_MODE_MULTISLOT and overall_decision > MULTI_OVERALL_HALTED_SLOT:
            raise ReceiptFormatError("ERR_PCR2_INVALID_MULTI_TAG", EXIT_TAMPER_OR_CORRUPT)

        if auth_flags == PCR2_AUTH_UNSIGNED:
            if producer_pubkey != (b"\x00" * 32) or ed25519_sig != (b"\x00" * 64):
                raise ReceiptFormatError("ERR_PCR2_UNSIGNED_NONZERO_AUTH", EXIT_TAMPER_OR_CORRUPT)
            raise ReceiptFormatError("ERR_PCR2_MISSING_SIGNATURE", EXIT_TAMPER_OR_CORRUPT)
        if is_small_order_pubkey_py(producer_pubkey):
            raise ReceiptFormatError("ERR_PCR2_SMALL_ORDER_PUBKEY", EXIT_TAMPER_OR_CORRUPT)

        # Scan the registered keyring producers (the keys compared are public)
        matched_prod: dict[str, Any] | None = None
        for prod in producers:
            if hmac.compare_digest(prod["pubkey"], producer_pubkey):
                matched_prod = prod
        if matched_prod is None:
            raise ReceiptFormatError("ERR_KEYRING_UNKNOWN_PUBKEY", EXIT_TAMPER_OR_CORRUPT)

        payload_slice = raw_pcr[PCR2_HEADER_LEN:body_end]
        sig_prefix = build_pcr2_sig_prefix(
            weights_sha256=weights_sha256,
            epoch_id=epoch_id,
            mode=mode,
            overall_decision=overall_decision,
            halted_slot=halted_slot,
            d2=d2,
            k=k,
            n_slots=n_slots,
        )
        if not ed25519_verify_py(producer_pubkey, sig_prefix + payload_slice, ed25519_sig):
            raise ReceiptFormatError("ERR_PCR2_ED25519_VERIFY_FAILED", EXIT_TAMPER_OR_CORRUPT)

        # Strict `(producer_pubkey, weights_sha256)` authorization binding
        matched_w: dict[str, Any] | None = None
        for wb in matched_prod["authorized_weights"]:
            if hmac.compare_digest(wb["file_sha256"], weights_sha256):
                matched_w = wb
        if matched_w is None:
            raise ReceiptFormatError("ERR_KEYRING_WEIGHTS_UNAUTHORIZED", EXIT_TAMPER_OR_CORRUPT)

        sid = matched_prod["spoke_id"]
        eff_min_ep = matched_prod["min_epoch"]
        if epoch_state is not None and sid in epoch_state:
            eff_min_ep = max(eff_min_ep, epoch_state[sid])
        if epoch_id < eff_min_ep:
            raise ReceiptFormatError("ERR_PCR2_STALE_EPOCH", EXIT_TAMPER_OR_CORRUPT)

        if d2 != matched_w["d2"] or k != matched_w["k"]:
            raise ReceiptFormatError("ERR_PCR2_DIM_MISMATCH", EXIT_TAMPER_OR_CORRUPT)
        if n_slots > MAX_PCR_SLOTS:
            raise ReceiptFormatError("ERR_PCR2_DIM_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

        # Decode varint payload after pre-allocation dimension & remaining-body bounds check
        sd_end = PCR2_HEADER_LEN + n_slots
        if sd_end > body_end:
            raise ReceiptFormatError("ERR_PCR2_TRUNCATED_PAYLOAD", EXIT_TAMPER_OR_CORRUPT)
        rem_body = body_end - sd_end
        z_cnt = n_slots * d2
        code_cnt = n_slots * k
        if z_cnt > rem_body or code_cnt > rem_body or (z_cnt + code_cnt) > rem_body:
            raise ReceiptFormatError("ERR_PCR2_TRUNCATED_PAYLOAD", EXIT_TAMPER_OR_CORRUPT)
        slot_decisions = list(raw_pcr[PCR2_HEADER_LEN:sd_end])
        for sd in slot_decisions:
            if sd > SLOT_DECISION_REJECT_IN_SPAN_SHIFT and sd != SLOT_DECISION_UNEVALUATED:
                raise ReceiptFormatError("ERR_PCR2_INVALID_SLOT_TAG", EXIT_TAMPER_OR_CORRUPT)

        mv = memoryview(raw_pcr)
        cur = sd_end
        z_flat: list[int] = []
        for _ in range(n_slots * d2):
            val, next_cur = decode_zigzag_leb128_i64(mv, cur)
            if next_cur > body_end:
                raise ReceiptFormatError("ERR_PCR2_VARINT_PAST_BODY", EXIT_TAMPER_OR_CORRUPT)
            z_flat.append(val)
            cur = next_cur

        claimed_codes_flat: list[int] = []
        for _ in range(n_slots * k):
            val, next_cur = decode_zigzag_leb128_i128(mv, cur)
            if next_cur > body_end:
                raise ReceiptFormatError("ERR_PCR2_VARINT_PAST_BODY", EXIT_TAMPER_OR_CORRUPT)
            claimed_codes_flat.append(val)
            cur = next_cur

        if cur != body_end:
            raise ReceiptFormatError("ERR_PCR2_PAYLOAD_TRAILING_BYTES", EXIT_TAMPER_OR_CORRUPT)

        if d2 != matched_w["d2"] or k != matched_w["k"]:
            raise ReceiptFormatError("ERR_PCR_WEIGHTS_DIM_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

        z2_rows = [z_flat[i * d2 : (i + 1) * d2] for i in range(n_slots)]

        if mode == PCR_MODE_SINGLE_SLOT:
            exp_tag, exp_code = _replay_head_checked_i128(matched_w, 0, z2_rows[0])
            exp_halted = NO_HALTED_SLOT if exp_tag == SLOT_DECISION_PASS_QUANTIZED else 0
            if (
                overall_decision != exp_tag
                or slot_decisions[0] != exp_tag
                or halted_slot != exp_halted
                or claimed_codes_flat != exp_code
            ):
                raise ReceiptFormatError(
                    "ERR_PCR_DECISION_OR_CODE_MISMATCH", EXIT_DECISION_MISMATCH
                )
            if use_monotonic and epoch_state is not None:
                _advance_epoch(epoch_state, sid, epoch_id)
            dec_name = _TAG_TO_DECISION[exp_tag]
            return {
                "verified": True,
                "exit_code": EXIT_OK,
                "format_version": FORMAT_VERSION_V2,
                "mode": "single_slot",
                "decision": dec_name,
                "halted_slot": None if exp_halted == NO_HALTED_SLOT else 0,
                "n_slots": 1,
                "d2": d2,
                "k": k,
                "epoch_id": epoch_id,
                "ed25519_verified": True,
                "producer_pubkey": matched_prod["pubkey_hex"],
                "spoke_id": sid,
                "slot_decisions": [dec_name],
                "code": exp_code if exp_tag == SLOT_DECISION_PASS_QUANTIZED else None,
                "packet": None,
                "weights_sha256": matched_w["file_sha256"].hex(),
                "receipt_sha256": receipt_sha256.hex(),
            }

        n_heads = matched_w["n_heads"]
        if n_heads not in (1, n_slots):
            raise ReceiptFormatError("ERR_PCR_HEAD_COUNT_MISMATCH", EXIT_TAMPER_OR_CORRUPT)

        exp_slot_tags = [SLOT_DECISION_UNEVALUATED] * n_slots
        exp_codes = [0] * (n_slots * k)
        packet_rows: list[list[int]] = []
        halted_at: int | None = None
        for slot_idx in range(n_slots):
            head_idx = 0 if n_heads == 1 else slot_idx
            tag, code = _replay_head_checked_i128(matched_w, head_idx, z2_rows[slot_idx])
            exp_slot_tags[slot_idx] = tag
            if tag == SLOT_DECISION_PASS_QUANTIZED:
                exp_codes[slot_idx * k : (slot_idx + 1) * k] = code
                packet_rows.append(code)
            else:
                halted_at = slot_idx
                break

        exp_overall = MULTI_OVERALL_PASS_PACKET if halted_at is None else MULTI_OVERALL_HALTED_SLOT
        exp_halted = NO_HALTED_SLOT if halted_at is None else halted_at
        if (
            overall_decision != exp_overall
            or halted_slot != exp_halted
            or slot_decisions != exp_slot_tags
            or claimed_codes_flat != exp_codes
        ):
            raise ReceiptFormatError(
                "ERR_PCR_MULTISLOT_DECISION_MISMATCH", EXIT_DECISION_MISMATCH
            )

        if use_monotonic and epoch_state is not None:
            _advance_epoch(epoch_state, sid, epoch_id)

        return {
            "verified": True,
            "exit_code": EXIT_OK,
            "format_version": FORMAT_VERSION_V2,
            "mode": "multislot",
            "decision": "PassPacket" if halted_at is None else "HaltedSlot",
            "halted_slot": halted_at,
            "n_slots": n_slots,
            "d2": d2,
            "k": k,
            "epoch_id": epoch_id,
            "ed25519_verified": True,
            "producer_pubkey": matched_prod["pubkey_hex"],
            "spoke_id": sid,
            "slot_decisions": [_TAG_TO_DECISION[t] for t in exp_slot_tags],
            "code": None,
            "packet": packet_rows if halted_at is None else None,
            "weights_sha256": matched_w["file_sha256"].hex(),
            "receipt_sha256": receipt_sha256.hex(),
        }
    except ReceiptFormatError as exc:
        return {
            "verified": False,
            "exit_code": exc.exit_code,
            "error": exc.error_code,
        }


def verify_receipt_keyring_cli(
    keyring: str | Path | dict[str, Any] | Sequence[dict[str, Any]],
    receipt_pcr: bytes | bytearray | memoryview | str | Path,
    *,
    min_epoch: int = 0,
    monotonic_epochs: bool = False,
    state_file: str | Path | None = None,
    max_frame_bytes: int | None = None,
    repeat: int = 1,
    timeout_sec: float = 15.0,
) -> dict[str, Any]:
    """Verify a `PLATPCR2` receipt against a multi-producer keyring via `platonic-verify verify --keyring`."""
    cli_bin = ensure_platonic_verify_cli()
    rep = _require_int(repeat, "repeat")
    if rep < 1:
        raise ValueError(f"ERR_INVALID_REPEAT: repeat must be >= 1, got {rep}")
    min_ep = _require_int(min_epoch, "min_epoch")
    if min_ep < 0:
        raise ValueError(f"ERR_INVALID_MIN_EPOCH: min_epoch must be >= 0, got {min_ep}")
    if not isinstance(monotonic_epochs, bool):
        raise ValueError(
            f"ERR_INVALID_MONOTONIC_EPOCHS: expected bool, got {type(monotonic_epochs).__name__}"
        )
    mfb_opt = _require_int(max_frame_bytes, "max_frame_bytes") if max_frame_bytes is not None else None

    with tempfile.TemporaryDirectory(prefix="platonic-keyring-") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        if isinstance(keyring, (str, Path)):
            k_path = Path(keyring)
        elif isinstance(keyring, dict):
            k_path = tmp_dir / "keyring.json"
            k_path.write_text(json.dumps(keyring, indent=2) + "\n", encoding="utf-8")
        elif isinstance(keyring, Sequence) and not isinstance(keyring, (bytes, bytearray)):
            k_path = write_keyring_bundle_dir(
                tmp_dir, list(keyring), monotonic_epochs=monotonic_epochs
            )
        else:
            raise ValueError(f"ERR_INVALID_KEYRING_TYPE: {type(keyring).__name__}")

        if isinstance(receipt_pcr, (str, Path)):
            r_path = Path(receipt_pcr)
        else:
            r_path = tmp_dir / "receipt.pcr"
            r_path.write_bytes(bytes(receipt_pcr))

        cmd = [
            str(cli_bin),
            "verify",
            "--keyring",
            str(k_path),
            "--receipt",
            str(r_path),
            "--json",
        ]
        if min_ep > 0:
            cmd.extend(["--min-epoch", str(min_ep)])
        if monotonic_epochs:
            cmd.append("--monotonic-epochs")
        if state_file is not None:
            cmd.extend(["--state-file", str(Path(state_file))])
        if mfb_opt is not None:
            cmd.extend(["--max-frame-bytes", str(mfb_opt)])
        if rep > 1:
            cmd.extend(["--repeat", str(rep)])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        stdout_txt = proc.stdout.strip()
        if not stdout_txt:
            raise RuntimeError(
                f"ERR_CLI_EMPTY_OUTPUT (rc={proc.returncode}): stderr={proc.stderr!r}"
            )
        parsed = json.loads(stdout_txt)
        parsed["returncode"] = proc.returncode
        if proc.returncode != parsed.get("exit_code"):
            raise RuntimeError(
                f"ERR_CLI_EXIT_MISMATCH: returncode={proc.returncode} != json exit_code={parsed.get('exit_code')}"
            )
        return parsed


class KeyringStreamReceiptVerifier(_StreamClient):
    """Persistent `platonic-verify stream --keyring <keyring.json>` daemon wrapper."""

    def __init__(
        self,
        keyring: str | Path | dict[str, Any] | Sequence[dict[str, Any]],
        *,
        min_epoch: int = 0,
        monotonic_epochs: bool = False,
        state_file: str | Path | None = None,
    ) -> None:
        self._cli_bin: Path = ensure_platonic_verify_cli()
        self._min_epoch: int = _require_int(min_epoch, "min_epoch")
        if self._min_epoch < 0:
            raise ValueError(
                f"ERR_INVALID_MIN_EPOCH: min_epoch must be >= 0, got {self._min_epoch}"
            )
        if not isinstance(monotonic_epochs, bool):
            raise ValueError(
                f"ERR_INVALID_MONOTONIC_EPOCHS: expected bool, got {type(monotonic_epochs).__name__}"
            )
        self._monotonic_epochs: bool = monotonic_epochs
        self._state_file: Path | None = Path(state_file) if state_file is not None else None

        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        if isinstance(keyring, (str, Path)):
            self._keyring_path = Path(keyring)
        elif isinstance(keyring, dict):
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="platonic-kstream-")
            self._keyring_path = Path(self._tmp_dir.name) / "keyring.json"
            self._keyring_path.write_text(json.dumps(keyring, indent=2) + "\n", encoding="utf-8")
        elif isinstance(keyring, Sequence) and not isinstance(keyring, (bytes, bytearray)):
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="platonic-kstream-")
            self._keyring_path = write_keyring_bundle_dir(
                self._tmp_dir.name,
                list(keyring),
                monotonic_epochs=monotonic_epochs,
            )
        else:
            raise ValueError(f"ERR_INVALID_KEYRING_TYPE: {type(keyring).__name__}")

        self._start(["--keyring", str(self._keyring_path)])

    @property
    def keyring_path(self) -> Path:
        return self._keyring_path


__all__ = [
    "ED25519_PUBKEY_LEN",
    "ED25519_SIG_LEN",
    "EXIT_DECISION_MISMATCH",
    "EXIT_OK",
    "EXIT_OVERFLOW",
    "EXIT_TAMPER_OR_CORRUPT",
    "FORMAT_VERSION_V1",
    "FORMAT_VERSION_V2",
    "KEYRING_SCHEMA_VERSION",
    "KeyringStreamReceiptVerifier",
    "MAX_PCR_SLOTS",
    "MAX_STREAM_FRAME_BYTES",
    "MULTI_OVERALL_HALTED_SLOT",
    "MULTI_OVERALL_PASS_PACKET",
    "NO_HALTED_SLOT",
    "PCR2_AUTH_ED25519",
    "PCR2_AUTH_UNSIGNED",
    "PCR2_HEADER_LEN",
    "PCR2_MAGIC",
    "PCR2_SIG_DOMAIN",
    "PCRW_FORMAT_VERSION",
    "PCRW_HEADER_LEN",
    "PCRW_MAGIC",
    "PCRW_SCALARS_LEN",
    "PCR_HEADER_LEN",
    "PCR_MAGIC",
    "PCR_MODE_MULTISLOT",
    "PCR_MODE_SINGLE_SLOT",
    "ReceiptFormatError",
    "SHA256_LEN",
    "SLOT_DECISION_ABSTAIN_MARGIN",
    "SLOT_DECISION_PASS_QUANTIZED",
    "SLOT_DECISION_REJECT_IN_SPAN_SHIFT",
    "SLOT_DECISION_REJECT_NULL_ANOMALY",
    "SLOT_DECISION_UNEVALUATED",
    "StreamReceiptVerifier",
    "build_keyring_manifest",
    "build_pcr2_sig_prefix",
    "decode_receipt_pcr",
    "decode_receipt_pcr_v2",
    "decode_weights_pcrw",
    "decode_zigzag_leb128_i128",
    "decode_zigzag_leb128_i64",
    "ed25519_pubkey_from_seed_py",
    "ed25519_sign_py",
    "ed25519_verify_py",
    "encode_receipt_pcr",
    "encode_receipt_pcr_raw",
    "encode_receipt_pcr_v2",
    "encode_receipt_pcr_v2_raw",
    "encode_weights_pcrw",
    "encode_zigzag_leb128_i128",
    "encode_zigzag_leb128_i64",
    "ensure_platonic_verify_cli",
    "expected_pcr_payload_len",
    "expected_pcrw_payload_len",
    "is_small_order_pubkey_py",
    "make_malleable_sig_s_plus_l_py",
    "mint_multislot_receipt_pcr",
    "mint_multislot_receipt_pcr_v2",
    "mint_single_slot_receipt_pcr",
    "mint_single_slot_receipt_pcr_v2",
    "verify_receipt_cli",
    "verify_receipt_keyring_cli",
    "verify_receipt_keyring_python",
    "verify_receipt_python",
    "write_keyring_bundle_dir",
]
