#!/usr/bin/env python3
"""5-way differential parity checker: Lean 4.34.1 vs Python vs Rust FFI vs `platonic-verify` One-Shot CLI vs `platonic-verify` Stream Daemon (including Multi-Producer `--keyring`).

Evaluates 120 diverse cross-dimensional vectors across 10 categories spanning `Platonic.StiefelCert`,
`Platonic.NullSpaceStego`, `Platonic.PolyhedralCert`, `Platonic.QuantizedFirewall`,
`Platonic.MahalanobisCert`, `Platonic.FastEval`, `Platonic.DualShiftFirewall`,
`Platonic.TaylorPullback`, `Platonic.MultiSlotBus`, `Platonic.OnlineConformal`,
`Platonic.HybridProtocol`, `Platonic.SparseCone`, `Platonic.OutlierMoE`, and
`Platonic.HubSwitchboard`. The results have to agree exactly wherever an implementation computes one; on 12 of
the 120 vectors the receipt programs give no decision. The five implementations are:
  1. Lean 4.34.1 (`tools/DiffExport.lean`, including `Fin` == `Platonic.FastEval` & `Run16384` `> 4096`-D reflection)
  2. Pure-Python exact integer/rational certificates (`rational_cert.py`, `firewall_cert.py`,
     `mahalanobis_cert.py`, `dual_shift_cert.py`, `online_hybrid_cert.py`, `frontier_hub_cert.py`,
     `receipt_codec.py`)
  3. Rust `i128` + `[u64; 4]` `u256` + `[u64; 8]` `u512` single & `std::thread::scope`
     multi-threaded (`1/2/4/8` threads) zero-copy/strided batch FFI (`fast_cert.py` ->
     `platonic_fastcert_rs`; `src/arith.rs`, `src/ed25519.rs` and `src/receipt.rs` forbid
     `unsafe` code, and every call passes through the C-FFI shim `src/lib.rs`, which does
     not), including RFC 8032 Ed25519 signature parity (`src/ed25519.rs`),
     integer ACI streams, `m = 256..1024` sparse SAE cones, `8192`-D outlier-gated Mahalanobis,
     piecewise `MoE` router/Taylor checks, `O(M)` hub transport, `> 2^263` `u512` boundaries,
     and per-row `-2` `i128` overflow escalation without dropping valid rows
  4. Standalone zero-dependency Rust one-shot verifier CLI (`runtime/build/platonic-verify verify`,
     including multi-producer `--keyring`) over both `PLATPCR1` and Ed25519-signed zigzag-LEB128
     `PLATPCR2` (`--pubkey`, `--keyring`, `--min-epoch`) single-slot, `L = 4` multi-slot, `HybridBus`,
     and `CanonicalHybrid` (`0`-bit lexical stego) packets up to `8192`-D, including deterministic
     `EXIT_OVERFLOW` (`3`), `EXIT_DECISION_MISMATCH` (`2`), and `EXIT_TAMPER_OR_CORRUPT` (`1`) exit codes
  5. Persistent length-prefixed Rust streaming daemon (`runtime/build/platonic-verify stream`
     via `StreamReceiptVerifier` & `KeyringStreamReceiptVerifier` with `--keyring` and
     `--monotonic-epochs`) over `PLATPCR1` + signed `PLATPCR2` frames, including daemon survival
     and continued verification after `EXIT_OVERFLOW` (`3`) and cross-spoke spoof/tamper (`1` / `2`) frames.

Usage:
    python3 -I -B tools/diff_check.py --check [--jsonl /tmp/platonic_diff.jsonl]
    python3 -I -B tools/diff_check.py --self-test [--jsonl /tmp/platonic_diff.jsonl]
"""

import posix
import sys

if __name__ == "__main__" and not (sys.flags.isolated and sys.flags.dont_write_bytecode):
    posix.execv(sys.executable, [sys.executable, "-I", "-B", *sys.argv])

import argparse
import array
import copy
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
PLATONIC_PY_DIR = REPO_ROOT / "python" / "platonic"
RATIONAL_CERT_PATH = PLATONIC_PY_DIR / "rational_cert.py"
FIREWALL_CERT_PATH = PLATONIC_PY_DIR / "firewall_cert.py"
MAHALANOBIS_CERT_PATH = PLATONIC_PY_DIR / "mahalanobis_cert.py"
DUAL_SHIFT_CERT_PATH = PLATONIC_PY_DIR / "dual_shift_cert.py"
ONLINE_HYBRID_CERT_PATH = PLATONIC_PY_DIR / "online_hybrid_cert.py"
FRONTIER_HUB_CERT_PATH = PLATONIC_PY_DIR / "frontier_hub_cert.py"
RECEIPT_CODEC_PATH = PLATONIC_PY_DIR / "receipt_codec.py"
FAST_CERT_PATH = PLATONIC_PY_DIR / "fast_cert.py"
DIFF_EXPORT_REL = "tools/DiffExport.lean"

EXPECTED_RECORD_COUNT = 120
I64_RANGE = range(-(1 << 63), 1 << 63)
REQUIRED_CATEGORIES = frozenset(
    {
        "clean",
        "boundary",
        "high_stiefel_defect",
        "null_space_stego",
        "scale_edge_cases",
        "polyhedral_sae_firewall",
        "mahalanobis_fasteval_u512",
        "dual_shift_taylor_multislot_pcr",
        "online_hybrid_sparse_pcr2",
        "outlier_moe_hub_keyring",
    }
)
COMPARED_FIELDS = (
    "stiefel_defect_p_sq",
    "stiefel_defect_q_sq",
    "alignment_residual_sq",
    "u1",
    "u2",
    "halfspace_margin",
    "target_halfspace",
    "cs_halfspace_cert",
    "residual_vec",
    "null_residual_sq",
    "latent_router_cert",
    "quantized_u2",
    "single_pass_halfspace_cert",
    "polyhedral_cert",
    "sae_encode_u2",
    "sae_active_certs",
    "sae_dead_certs",
    "firewall_decision",
    "firewall_code",
    "whitened_residual_sq",
    "dual_decomp_residual",
    "two_term_sqrt_free_cert",
    "mahalanobis_halfspace_cert",
    "mahalanobis_polyhedral_cert",
    "facet_projected_halfspace_cert",
    "facet_projected_polyhedral_cert",
    "fasteval_sp_halfspace_cert",
    "fasteval_mah_halfspace_cert",
    "fasteval_firewall_decision",
    "fasteval_firewall_code",
    "in_span_shift_sq",
    "fasteval_in_span_shift_sq",
    "dual_firewall_decision",
    "dual_firewall_code",
    "fasteval_dual_firewall_decision",
    "fasteval_dual_firewall_code",
    "per_facet_mahalanobis_cert",
    "fasteval_per_facet_mahalanobis_cert",
    "taylor_steer_margin_cert",
    "multislot_null_check",
    "multislot_decision",
    "multislot_packet",
    "multislot_halted_slot",
    "fasteval_multislot_decision",
    "fasteval_multislot_packet",
    "fasteval_multislot_halted_slot",
    "aci_unclamped_final_theta",
    "aci_unclamped_error_count",
    "aci_clamped_final_theta",
    "aci_clamped_error_count",
    "online_step_decision",
    "online_step_code",
    "online_step_next_eps_null_sq",
    "online_step_next_eps_span_sq",
    "online_step_next_eps_mah_sq",
    "hybrid_route",
    "hybrid_packet",
    "hybrid_fallback_tokens",
    "hybrid_halted_slot",
    "fasteval_hybrid_route",
    "fasteval_hybrid_packet",
    "fasteval_hybrid_fallback_tokens",
    "fasteval_hybrid_halted_slot",
    "sparse_active_cone_cert",
    "fasteval_sparse_active_cone_cert",
    "clipped_z2",
    "fasteval_clipped_z2",
    "outlier_gated_mahalanobis_cert",
    "fasteval_outlier_gated_mahalanobis_cert",
    "moe_router_margin_cert",
    "fasteval_moe_router_margin_cert",
    "moe_piecewise_taylor_cert",
    "fasteval_moe_piecewise_taylor_cert",
    "hub_encode_z1",
    "fasteval_hub_encode_z1",
    "hub_triangle_envelope_cert",
    "hub_spoke_transport_cert",
    "fasteval_hub_spoke_transport_cert",
    "canonical_hybrid_route",
    "canonical_hybrid_packet",
    "canonical_hybrid_fallback_tokens",
    "canonical_hybrid_halted_slot",
    "fasteval_canonical_hybrid_route",
    "fasteval_canonical_hybrid_packet",
    "fasteval_canonical_hybrid_fallback_tokens",
    "fasteval_canonical_hybrid_halted_slot",
    "frontier_hi_null_sq",
    "frontier_hi_outlier_mah_cert",
    "frontier_hi_hub_spoke_cert",
    "frontier_hi_dual_fw_decision",
    "frontier_hi_dual_fw_code",
    "frontier_hi_sparse_cone_cert",
)
# What the Rust library answers. It returns no fallback tokens and no `eps_mah_sq` of the online step,
# so these fields are compared between Lean and Python only.
RUST_COMPARED_FIELDS = (
    "stiefel_defect_p_sq",
    "stiefel_defect_q_sq",
    "alignment_residual_sq",
    "null_residual_sq",
    "quantized_u2",
    "single_pass_halfspace_cert",
    "polyhedral_cert",
    "sae_encode_u2",
    "firewall_decision",
    "firewall_code",
    "whitened_residual_sq",
    "dual_decomp_residual",
    "two_term_sqrt_free_cert",
    "mahalanobis_halfspace_cert",
    "mahalanobis_polyhedral_cert",
    "in_span_shift_sq",
    "dual_firewall_decision",
    "dual_firewall_code",
    "per_facet_mahalanobis_cert",
    "taylor_steer_margin_cert",
    "multislot_decision",
    "multislot_packet",
    "multislot_halted_slot",
    "aci_unclamped_final_theta",
    "aci_unclamped_error_count",
    "aci_clamped_final_theta",
    "aci_clamped_error_count",
    "online_step_decision",
    "online_step_code",
    "online_step_next_eps_null_sq",
    "online_step_next_eps_span_sq",
    "hybrid_route",
    "hybrid_packet",
    "hybrid_halted_slot",
    "sparse_active_cone_cert",
    "clipped_z2",
    "outlier_gated_mahalanobis_cert",
    "moe_router_margin_cert",
    "moe_piecewise_taylor_cert",
    "hub_spoke_transport_cert",
    "canonical_hybrid_route",
    "canonical_hybrid_packet",
    "canonical_hybrid_halted_slot",
    "frontier_hi_null_sq",
    "frontier_hi_outlier_mah_cert",
    "frontier_hi_hub_spoke_cert",
    "frontier_hi_dual_fw_decision",
    "frontier_hi_dual_fw_code",
    "frontier_hi_sparse_cone_cert",
)
# What the two receipt programs answer. They return no fallback tokens either.
CLI_COMPARED_FIELDS = (
    "dual_firewall_decision",
    "dual_firewall_code",
    "multislot_decision",
    "multislot_packet",
    "multislot_halted_slot",
    "hybrid_route",
    "hybrid_packet",
    "hybrid_halted_slot",
    "canonical_hybrid_route",
    "canonical_hybrid_packet",
    "canonical_hybrid_halted_slot",
    "frontier_hi_dual_fw_decision",
    "frontier_hi_dual_fw_code",
)
STREAM_COMPARED_FIELDS = CLI_COMPARED_FIELDS
GATE_FIELDS = (
    "cs_halfspace_cert",
    "latent_router_cert",
    "single_pass_halfspace_cert",
    "polyhedral_cert",
    "two_term_sqrt_free_cert",
    "mahalanobis_halfspace_cert",
    "mahalanobis_polyhedral_cert",
    "facet_projected_halfspace_cert",
    "facet_projected_polyhedral_cert",
    "fasteval_sp_halfspace_cert",
    "fasteval_mah_halfspace_cert",
    "per_facet_mahalanobis_cert",
    "fasteval_per_facet_mahalanobis_cert",
    "taylor_steer_margin_cert",
    "multislot_null_check",
    "sparse_active_cone_cert",
    "fasteval_sparse_active_cone_cert",
    "outlier_gated_mahalanobis_cert",
    "fasteval_outlier_gated_mahalanobis_cert",
    "moe_router_margin_cert",
    "fasteval_moe_router_margin_cert",
    "moe_piecewise_taylor_cert",
    "fasteval_moe_piecewise_taylor_cert",
    "hub_triangle_envelope_cert",
    "hub_spoke_transport_cert",
    "fasteval_hub_spoke_transport_cert",
)
OPTIONAL_BOOL_GATE_FIELDS = (
    "frontier_hi_outlier_mah_cert",
    "frontier_hi_hub_spoke_cert",
    "frontier_hi_sparse_cone_cert",
)
RUST_GATE_FIELDS = (
    "single_pass_halfspace_cert",
    "polyhedral_cert",
    "two_term_sqrt_free_cert",
    "mahalanobis_halfspace_cert",
    "mahalanobis_polyhedral_cert",
    "per_facet_mahalanobis_cert",
    "taylor_steer_margin_cert",
    "sparse_active_cone_cert",
    "outlier_gated_mahalanobis_cert",
    "moe_router_margin_cert",
    "moe_piecewise_taylor_cert",
    "hub_spoke_transport_cert",
)
LIST_BOOL_GATE_FIELDS = (
    "sae_active_certs",
    "sae_dead_certs",
)
VALID_FIREWALL_DECISIONS = frozenset(
    {"PassQuantized", "AbstainMargin", "RejectNullAnomaly"}
)
VALID_DUAL_FIREWALL_DECISIONS = frozenset(
    {"PassQuantized", "AbstainMargin", "RejectNullAnomaly", "RejectInSpanShift"}
)
VALID_MULTISLOT_DECISIONS = frozenset({"PassPacket", "HaltedSlot"})
VALID_HYBRID_ROUTES = frozenset({"FastLatent", "FallbackText"})

INTENTIONAL_OVERFLOW_MAP: Dict[str, frozenset[str]] = {
    "vec_58": frozenset(
        {
            "null_residual",
            "evaluate_firewall",
            "evaluate_dual_firewall",
            "evaluate_multislot_mahalanobis",
            "online_step",
            "evaluate_hybrid_bus",
            "evaluate_canonical_hybrid",
        }
    ),
    "vec_59": frozenset(
        {
            "null_residual",
            "evaluate_firewall",
            "evaluate_dual_firewall",
            "evaluate_multislot_mahalanobis",
            "online_step",
            "evaluate_hybrid_bus",
            "evaluate_canonical_hybrid",
        }
    ),
    "vec_73": frozenset(
        {
            "null_residual",
            "evaluate_firewall",
            "evaluate_dual_firewall",
            "evaluate_multislot_mahalanobis",
            "online_step",
            "evaluate_hybrid_bus",
            "evaluate_canonical_hybrid",
        }
    ),
    "vec_74": frozenset(
        {
            "quantize_u2",
            "mahalanobis_halfspace",
            "mahalanobis_polyhedral",
            "in_span_shift",
            "evaluate_dual_firewall",
            "per_facet_mahalanobis",
            "evaluate_multislot_mahalanobis",
            "online_step",
            "evaluate_hybrid_bus",
            "evaluate_canonical_hybrid",
            "sparse_active_cone",
            "outlier_gated_mahalanobis",
            "hub_spoke_transport",
        }
    ),
    "vec_89": frozenset(
        {
            "null_residual",
            "quantize_u2",
            "evaluate_firewall",
            "mahalanobis_halfspace",
            "mahalanobis_polyhedral",
            "in_span_shift",
            "evaluate_dual_firewall",
            "per_facet_mahalanobis",
            "evaluate_multislot_mahalanobis",
            "online_step",
            "evaluate_hybrid_bus",
            "evaluate_canonical_hybrid",
            "sparse_active_cone",
            "outlier_gated_mahalanobis",
            "hub_spoke_transport",
        }
    ),
    "vec_104": frozenset(
        {
            "null_residual",
            "quantize_u2",
            "evaluate_firewall",
            "mahalanobis_halfspace",
            "mahalanobis_polyhedral",
            "in_span_shift",
            "evaluate_dual_firewall",
            "per_facet_mahalanobis",
            "evaluate_multislot_mahalanobis",
            "online_step",
            "evaluate_hybrid_bus",
            "evaluate_canonical_hybrid",
            "sparse_active_cone",
            "outlier_gated_mahalanobis",
            "hub_spoke_transport",
        }
    ),
    "vec_119": frozenset(
        {
            "null_residual",
            "quantize_u2",
            "evaluate_firewall",
            "mahalanobis_halfspace",
            "mahalanobis_polyhedral",
            "in_span_shift",
            "evaluate_dual_firewall",
            "per_facet_mahalanobis",
            "evaluate_multislot_mahalanobis",
            "online_step",
            "evaluate_hybrid_bus",
            "evaluate_canonical_hybrid",
            "sparse_active_cone",
            "outlier_gated_mahalanobis",
            "hub_spoke_transport",
        }
    ),
}
INTENTIONAL_OVERFLOW_IDS = frozenset(INTENTIONAL_OVERFLOW_MAP.keys())

# The Python encoder refuses the weights of these vectors, so no file exists and neither receipt program
# runs on them. It is stricter than the programs: see docs/PCR_SPEC.md, section 8.
PCR_WEIGHTS_OVERFLOW_IDS = frozenset(
    {"vec_45", "vec_56", "vec_57", "vec_59", "vec_60", "vec_61"}
)
# On these both programs report an overflow (code 3); the running one then goes on with the next receipt.
PCR_REPLAY_OVERFLOW_IDS = frozenset(
    {"vec_58", "vec_73", "vec_74", "vec_89", "vec_104", "vec_119"}
)

BATCH_GROUP_IDS = ("vec_70", "vec_71", "vec_72", "vec_73", "vec_74")
MT_BATCH_GROUP_IDS = ("vec_85", "vec_86", "vec_87", "vec_88", "vec_89")
SPARSE_MT_BATCH_GROUP_IDS = ("vec_100", "vec_101", "vec_102", "vec_103", "vec_104")
OUTLIER_MT_BATCH_GROUP_IDS = ("vec_115", "vec_116", "vec_117", "vec_118", "vec_119")
MT_THREAD_COUNTS = (0, 1, 2, 4, 8)

FASTPATH_KEYS = (
    "frob_defect_p",
    "frob_defect_q",
    "alignment_residual",
    "null_residual",
    "quantize_u2",
    "single_pass_halfspace",
    "polyhedral",
    "sae_encode",
    "evaluate_firewall",
    "two_term_sqrt_free",
    "whitened_residual",
    "dual_decomp_residual",
    "mahalanobis_halfspace",
    "mahalanobis_polyhedral",
    "in_span_shift",
    "evaluate_dual_firewall",
    "per_facet_mahalanobis",
    "taylor_steer_margin",
    "evaluate_multislot_mahalanobis",
    "aci_unclamped_stream",
    "aci_clamped_stream",
    "online_step",
    "evaluate_hybrid_bus",
    "evaluate_canonical_hybrid",
    "sparse_active_cone",
    "clip_vec_outliers",
    "outlier_gated_mahalanobis",
    "moe_router_margin",
    "moe_piecewise_taylor",
    "hub_spoke_transport",
)

# Official RFC 8032 §7.1 Ed25519 Test Vectors (TV1 empty, TV2 1-byte, TV3 2-byte)
RFC8032_ED25519_VECTORS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        "",
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
    ),
    (
        "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
        "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
        "72",
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
        "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
    ),
    (
        "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
        "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
        "af82",
        "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
        "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
    ),
)

DEFAULT_PCR2_EPOCH = 42


def _check_python_dir_hygiene(py_root: Path) -> None:
    if not py_root.exists():
        raise ValueError(f"ERR_MISSING_PYTHON_DIR: {py_root}")
    for dirpath, dirs, files in os.walk(py_root, followlinks=True):
        cur = Path(dirpath)
        for d in dirs:
            dp = cur / d
            if d.lower() == "__pycache__":
                if dp.is_symlink():
                    raise ValueError(f"ERR_SYMLINKED_PYCACHE: {dp}")
                raise ValueError(f"ERR_PYCACHE_DIR: {dp}")
        for f in files:
            fp = cur / f
            if fp.suffix.lower() in {".pyc", ".pyo"}:
                raise ValueError(f"ERR_BYTECODE_FILE: {fp}")


def _exec_verified_source(mod_name: str, path: Path) -> ModuleType:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"ERR_INVALID_CERT_MODULE_PATH: {path}")
    src = path.read_text(encoding="utf-8")
    mod = ModuleType(mod_name)
    mod.__file__ = str(path)
    prev = sys.modules.get(mod_name)
    sys.modules[mod_name] = mod
    try:
        exec(compile(src, str(path), "exec"), mod.__dict__)
    finally:
        if prev is None:
            sys.modules.pop(mod_name, None)
        else:
            sys.modules[mod_name] = prev
    return mod


def load_platonic_v06_modules(
    rc_path: Path = RATIONAL_CERT_PATH,
    fc_path: Path = FIREWALL_CERT_PATH,
    mc_path: Path = MAHALANOBIS_CERT_PATH,
    dsc_path: Path = DUAL_SHIFT_CERT_PATH,
    ohc_path: Path = ONLINE_HYBRID_CERT_PATH,
    fhc_path: Path = FRONTIER_HUB_CERT_PATH,
    rcodec_path: Path = RECEIPT_CODEC_PATH,
    fast_path: Path = FAST_CERT_PATH,
) -> Tuple[
    ModuleType,
    ModuleType,
    ModuleType,
    ModuleType,
    ModuleType,
    ModuleType,
    ModuleType,
    ModuleType,
]:
    """Load all v0–v0.6 pure-Python cert modules + `receipt_codec.py` + `fast_cert.py` bytecode-free."""
    _check_python_dir_hygiene(REPO_ROOT / "python")
    rc = _exec_verified_source("platonic.rational_cert", rc_path)

    saved_keys = (
        "platonic",
        "platonic.rational_cert",
        "platonic.firewall_cert",
        "platonic.mahalanobis_cert",
        "platonic.dual_shift_cert",
        "platonic.online_hybrid_cert",
        "platonic.frontier_hub_cert",
        "platonic.receipt_codec",
    )
    prev_mods = {k: sys.modules.get(k) for k in saved_keys}
    synth_pkg = ModuleType("platonic")
    synth_pkg.__path__ = [str(rc_path.parent)]
    setattr(synth_pkg, "rational_cert", rc)
    sys.modules["platonic"] = synth_pkg
    sys.modules["platonic.rational_cert"] = rc
    try:
        fc = _exec_verified_source("platonic.firewall_cert", fc_path)
        setattr(synth_pkg, "firewall_cert", fc)
        sys.modules["platonic.firewall_cert"] = fc

        mc = _exec_verified_source("platonic.mahalanobis_cert", mc_path)
        setattr(synth_pkg, "mahalanobis_cert", mc)
        sys.modules["platonic.mahalanobis_cert"] = mc

        dsc = _exec_verified_source("platonic.dual_shift_cert", dsc_path)
        setattr(synth_pkg, "dual_shift_cert", dsc)
        sys.modules["platonic.dual_shift_cert"] = dsc

        ohc = _exec_verified_source("platonic.online_hybrid_cert", ohc_path)
        setattr(synth_pkg, "online_hybrid_cert", ohc)
        sys.modules["platonic.online_hybrid_cert"] = ohc

        fhc = _exec_verified_source("platonic.frontier_hub_cert", fhc_path)
        setattr(synth_pkg, "frontier_hub_cert", fhc)
        sys.modules["platonic.frontier_hub_cert"] = fhc

        rcodec = _exec_verified_source("platonic.receipt_codec", rcodec_path)
        setattr(synth_pkg, "receipt_codec", rcodec)
        sys.modules["platonic.receipt_codec"] = rcodec

        fast = _exec_verified_source("platonic_fast_cert_verified", fast_path)
    finally:
        for k, prev in prev_mods.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev

    return rc, fc, mc, dsc, ohc, fhc, rcodec, fast


def load_platonic_v05_modules(
    rc_path: Path = RATIONAL_CERT_PATH,
    fc_path: Path = FIREWALL_CERT_PATH,
    mc_path: Path = MAHALANOBIS_CERT_PATH,
    dsc_path: Path = DUAL_SHIFT_CERT_PATH,
    ohc_path: Path = ONLINE_HYBRID_CERT_PATH,
    rcodec_path: Path = RECEIPT_CODEC_PATH,
    fast_path: Path = FAST_CERT_PATH,
) -> Tuple[ModuleType, ModuleType, ModuleType, ModuleType, ModuleType, ModuleType, ModuleType]:
    """Backward-compatible v0.5 loader returning `(rc, fc, mc, dsc, ohc, rcodec, fast)` bytecode-free."""
    rc, fc, mc, dsc, ohc, _fhc, rcodec, fast = load_platonic_v06_modules(
        rc_path=rc_path,
        fc_path=fc_path,
        mc_path=mc_path,
        dsc_path=dsc_path,
        ohc_path=ohc_path,
        rcodec_path=rcodec_path,
        fast_path=fast_path,
    )
    return rc, fc, mc, dsc, ohc, rcodec, fast


def load_platonic_v04_modules(
    rc_path: Path = RATIONAL_CERT_PATH,
    fc_path: Path = FIREWALL_CERT_PATH,
    mc_path: Path = MAHALANOBIS_CERT_PATH,
    dsc_path: Path = DUAL_SHIFT_CERT_PATH,
    rcodec_path: Path = RECEIPT_CODEC_PATH,
    fast_path: Path = FAST_CERT_PATH,
) -> Tuple[ModuleType, ModuleType, ModuleType, ModuleType, ModuleType, ModuleType]:
    """Backward-compatible v0.4 loader returning `(rc, fc, mc, dsc, rcodec, fast)` bytecode-free."""
    rc, fc, mc, dsc, _ohc, rcodec, fast = load_platonic_v05_modules(
        rc_path=rc_path,
        fc_path=fc_path,
        mc_path=mc_path,
        dsc_path=dsc_path,
        rcodec_path=rcodec_path,
        fast_path=fast_path,
    )
    return rc, fc, mc, dsc, rcodec, fast


def load_platonic_cert_modules(
    rc_path: Path = RATIONAL_CERT_PATH,
    fc_path: Path = FIREWALL_CERT_PATH,
    mc_path: Path = MAHALANOBIS_CERT_PATH,
    fast_path: Path = FAST_CERT_PATH,
) -> Tuple[ModuleType, ModuleType, ModuleType, ModuleType]:
    """Load `(rational_cert, firewall_cert, mahalanobis_cert, fast_cert)` bytecode-free."""
    rc, fc, mc, _dsc, _ohc, _rcodec, fast = load_platonic_v05_modules(
        rc_path=rc_path,
        fc_path=fc_path,
        mc_path=mc_path,
        fast_path=fast_path,
    )
    return rc, fc, mc, fast


def export_lean_jsonl(repo_root: Path = REPO_ROOT, ssh_host: Optional[str] = None) -> str:
    """Run `lake env lean --run tools/DiffExport.lean` locally if `lake` exists, else over SSH."""
    lake_bin = shutil.which("lake")
    if ssh_host is None and lake_bin is not None:
        # `lake env lean` does not rebuild what it imports, so an edited module would be compared in its
        # old compiled form. The certificate modules come first and one at a time: built together, as the
        # root module would build them, they need their memory at the same time.
        print(
            "[NOTE] building the Lean library first; on an unbuilt tree this takes about half an hour",
            file=sys.stderr,
        )
        for module in (
            "Platonic.Certificates.CrossModelSoundnessCert",
            "Platonic.Certificates.AdaptiveFirewallCert",
            "Platonic.Certificates.Frontier72BSoundnessCert",
            "Platonic",
        ):
            bproc = subprocess.run(
                [lake_bin, "build", "--wfail", module],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            if bproc.returncode != 0:
                raise RuntimeError(
                    f"Local lake build {module} failed (exit {bproc.returncode}):\n"
                    f"{bproc.stdout}{bproc.stderr}"
                )
        proc = subprocess.run(
            [lake_bin, "env", "lean", "-DwarningAsError=true", "--run", DIFF_EXPORT_REL],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Local DiffExport.lean failed (exit {proc.returncode}):\n{proc.stdout}{proc.stderr}"
            )
        return proc.stdout

    resolved_host = (ssh_host or os.environ.get("PLATONIC_SSH_HOST", "")).strip()
    if not resolved_host:
        raise RuntimeError(
            "ERR_NO_LEAN_TOOLCHAIN: 'lake' not found on PATH and neither --ssh-host <user@host> "
            "nor PLATONIC_SSH_HOST was provided."
        )
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@:-]*", resolved_host):
        raise ValueError(f"ERR_INVALID_SSH_HOST: {resolved_host}")

    remote_lean_hint = os.environ.get("PLATONIC_REMOTE_LEAN_BIN", "").strip()
    remote_script = (
        "set -euo pipefail\n"
        f"REMOTE_LEAN_HINT={json.dumps(remote_lean_hint)}\n"
        'EXTRA_LEAN_PATH=""\n'
        'if [ -n "${PLATONIC_REMOTE_LEAN_BIN:-}" ] && [ -d "${PLATONIC_REMOTE_LEAN_BIN}" ]; then\n'
        '  EXTRA_LEAN_PATH="${PLATONIC_REMOTE_LEAN_BIN}:"\n'
        'elif [ -n "$REMOTE_LEAN_HINT" ] && [ -d "$REMOTE_LEAN_HINT" ]; then\n'
        '  EXTRA_LEAN_PATH="${REMOTE_LEAN_HINT}:"\n'
        "fi\n"
        'DISCOVERED_BIN="$(find "$HOME" -maxdepth 6 -path "*/lean-4.34.1*/bin" -type d 2>/dev/null | head -n 1 || true)"\n'
        'if [ -z "$DISCOVERED_BIN" ]; then\n'
        '  DISCOVERED_DIR="$(find "$HOME" -maxdepth 5 -path "*/lean-4.34.1*" -type d 2>/dev/null | head -n 1 || true)"\n'
        '  if [ -n "$DISCOVERED_DIR" ] && [ -d "$DISCOVERED_DIR/bin" ]; then\n'
        '    DISCOVERED_BIN="$DISCOVERED_DIR/bin"\n'
        "  fi\n"
        "fi\n"
        'if [ -n "$DISCOVERED_BIN" ]; then\n'
        '  EXTRA_LEAN_PATH="${EXTRA_LEAN_PATH}${DISCOVERED_BIN}:"\n'
        "fi\n"
        'export PATH="${EXTRA_LEAN_PATH}$HOME/.elan/bin:/usr/local/bin:/usr/bin:/bin:$PATH"\n'
        "if ! command -v lake >/dev/null 2>&1; then\n"
        '  echo "ERR_REMOTE_LAKE_NOT_FOUND: could not locate lake on remote host" >&2\n'
        "  exit 2\n"
        "fi\n"
        'TMPDIR="$(mktemp -d /tmp/platonic-diff.XXXXXX)"\n'
        'trap \'rm -rf "$TMPDIR"\' EXIT\n'
        'cd "$TMPDIR"\n'
        "tar -xzf -\n"
        "find . -name '._*' -delete\n"
        "lake build --wfail Platonic.StiefelCert Platonic.NullSpaceStego "
        "Platonic.PolyhedralCert Platonic.QuantizedFirewall "
        "Platonic.MahalanobisCert Platonic.FastEval "
        "Platonic.DualShiftFirewall Platonic.TaylorPullback Platonic.MultiSlotBus "
        "Platonic.OnlineConformal Platonic.HybridProtocol Platonic.SparseCone "
        "Platonic.OutlierMoE Platonic.HubSwitchboard >&2\n"
        "for cmod in Platonic.Certificates.CrossModelSoundnessCert "
        "Platonic.Certificates.AdaptiveFirewallCert "
        "Platonic.Certificates.Frontier72BSoundnessCert; do "
        'lake build --wfail "$cmod" >&2; done\n'
        f"lake env lean -DwarningAsError=true --run {DIFF_EXPORT_REL}\n"
    )
    tar_env = dict(os.environ)
    tar_env["COPYFILE_DISABLE"] = "1"
    tar_proc = subprocess.Popen(
        [
            "tar",
            "-czf",
            "-",
            "--exclude=.git",
            "--exclude=.venv",
            "--exclude=.lake",
            "--exclude=.superpowers",
            "--exclude=__pycache__",
            "--exclude=.pytest_cache",
            "--exclude=experiments/v2/.cache",
            "--exclude=paper/build",
            "--exclude=runtime/platonic_fastcert_rs/target",
            "--exclude=runtime/build",
            "--exclude=results/*.json",
            "--exclude=._*",
            ".",
        ],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=tar_env,
    )
    assert tar_proc.stdout is not None
    ssh_proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "--", resolved_host, remote_script],
        stdin=tar_proc.stdout,
        capture_output=True,
        text=True,
        check=False,
    )
    tar_proc.stdout.close()
    tar_stderr = (
        tar_proc.stderr.read().decode("utf-8", errors="replace") if tar_proc.stderr else ""
    )
    tar_rc = tar_proc.wait()
    if ssh_proc.returncode != 0:
        raise RuntimeError(
            f"Remote SSH DiffExport.lean failed on {resolved_host} (exit {ssh_proc.returncode}):\n{ssh_proc.stderr}"
        )
    if tar_rc != 0:
        raise RuntimeError(f"tar archive failed (exit {tar_rc}): {tar_stderr}")
    return ssh_proc.stdout


def parse_jsonl_records(raw_jsonl: str) -> List[Dict[str, Any]]:
    lines = [ln.strip() for ln in raw_jsonl.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("ERR_EMPTY_JSONL: zero records parsed from DiffExport.lean")
    records: List[Dict[str, Any]] = []
    for idx, ln in enumerate(lines):
        try:
            rec = json.loads(ln)
        except json.JSONDecodeError as exc:
            raise ValueError(f"ERR_INVALID_JSON_RECORD[{idx}]: {exc}") from exc
        if not isinstance(rec, dict):
            raise ValueError(f"ERR_NON_DICT_RECORD[{idx}]")
        records.append(rec)
    return records


def _resolve_v04_inputs(inp: Dict[str, Any], target_val: int) -> Dict[str, Any]:
    """Resolve optional v0.4 inputs identically to `DiffExport.lean` for backward compatibility."""
    k = inp["k"]
    W = inp["W"]
    H = inp["H"]
    G = inp["G"]
    poly_tau = inp["poly_tau"]
    h = inp["h"]
    g = inp["g"]
    tau = inp["tau"]
    z1 = inp["z1"]
    z2 = inp["z2"]
    eps_mah_sq = inp["eps_mah_sq"]
    eps_align_sq = inp["eps_align_sq"]

    s_span = inp.get("s_span", 1)
    W_span = inp.get("W_span", W)
    mu_span = inp.get("mu_span", [0] * k)
    eps_span_sq = inp.get("eps_span_sq", 10**36)

    m_poly = len(H)
    W_facets = inp.get("W_facets", [W for _ in range(m_poly)])
    G_facets = inp.get("G_facets", G)
    eps_facet_mah_sq = inp.get("eps_facet_mah_sq", [eps_mah_sq for _ in range(m_poly)])

    t_mpull = inp.get("taylor_m_pull", [[1, 0], [0, 1]])
    t_j = inp.get("taylor_j", [[1, 0], [0, 1]])
    t_gw = inp.get("taylor_gamma_w", [1, 0])
    t_s_rem = inp.get("taylor_s_rem", 1)
    t_alpha = inp.get("taylor_alpha", 1)
    t_base = inp.get("taylor_base_readout", target_val)
    t_tau_out = inp.get("taylor_tau_out", tau)
    t_eps_rem = inp.get(
        "taylor_eps_rem_sq", eps_align_sq if eps_align_sq <= 10**12 else 1000
    )

    idx1 = 1 % m_poly
    bus_H = inp.get("bus_H", [h, H[0], H[idx1], h])
    bus_G = inp.get("bus_G", [g, G[0], G[idx1], g])
    bus_tau = inp.get("bus_tau", [tau, poly_tau[0], poly_tau[idx1], tau - 2])
    bus_z1 = inp.get("bus_z1_slots", [z1, z1, z1, z1])
    bus_z2 = inp.get("bus_z2_slots", [z2, z2, z2, z2])

    return {
        "s_span": s_span,
        "W_span": W_span,
        "mu_span": mu_span,
        "eps_span_sq": eps_span_sq,
        "W_facets": W_facets,
        "G_facets": G_facets,
        "eps_facet_mah_sq": eps_facet_mah_sq,
        "taylor_m_pull": t_mpull,
        "taylor_j": t_j,
        "taylor_gamma_w": t_gw,
        "taylor_s_rem": t_s_rem,
        "taylor_alpha": t_alpha,
        "taylor_base_readout": t_base,
        "taylor_tau_out": t_tau_out,
        "taylor_eps_rem_sq": t_eps_rem,
        "bus_H": bus_H,
        "bus_G": bus_G,
        "bus_tau": bus_tau,
        "bus_z1_slots": bus_z1,
        "bus_z2_slots": bus_z2,
    }


def _resolve_v05_inputs(
    inp: Dict[str, Any],
    v04: Dict[str, Any],
    null_sq: int,
    in_span_sq: int,
) -> Dict[str, Any]:
    """Resolve optional v0.5 inputs identically to `DiffExport.lean` for backward compatibility."""
    eps_null_sq = inp["eps_null_sq"]
    eps_mah_sq = inp["eps_mah_sq"]
    eps_span_sq = v04["eps_span_sq"]
    eps_facet_mah_sq = v04["eps_facet_mah_sq"]
    m_poly = len(inp["H"])

    th0_def = eps_null_sq if 0 <= eps_null_sq <= 1_000_000 else 100
    s0_def = null_sq if 0 <= null_sq <= 1_000_000 else 50
    s2_def = in_span_sq if 0 <= in_span_sq <= 1_000_000 else 120

    aci_th_min = inp.get("aci_theta_min", 0)
    aci_th_max = inp.get("aci_theta_max", 1_000_000)
    aci_th0 = inp.get("aci_theta0", th0_def)
    aci_gamma = inp.get("aci_gamma", 5)
    aci_p = inp.get("aci_p_alpha", 1)
    aci_q = inp.get("aci_q_alpha", 10)
    aci_scores = list(inp.get("aci_scores", [s0_def, 0, s2_def, 0]))

    init_null_def = eps_null_sq if 0 <= eps_null_sq else 0
    init_span_def = eps_span_sq if 0 <= eps_span_sq else 0
    init_mah_def = eps_mah_sq if 0 <= eps_mah_sq else 0

    onl_init_null = inp.get("online_init_eps_null_sq", init_null_def)
    onl_init_span = inp.get("online_init_eps_span_sq", init_span_def)
    onl_init_mah = inp.get("online_init_eps_mah_sq", init_mah_def)
    n_max_def = (1_000_000 if onl_init_null <= 1_000_000 else onl_init_null) + 1000
    sp_max_def = (1_000_000 if onl_init_span <= 1_000_000 else onl_init_span) + 1000

    onl_n_min = inp.get("online_null_min", 0)
    onl_n_max = inp.get("online_null_max", n_max_def)
    onl_sp_min = inp.get("online_span_min", 0)
    onl_sp_max = inp.get("online_span_max", sp_max_def)
    onl_g_null = inp.get("online_gamma_null", 3)
    onl_g_span = inp.get("online_gamma_span", 5)
    onl_p = inp.get("online_p_alpha", 1)
    onl_q = inp.get("online_q_alpha", 10)

    fb_toks = list(inp.get("hybrid_fallback_tokens", [101, 42, 102]))

    def_mask = [j % 2 == 0 for j in range(m_poly)]
    def_edead = [
        (2 * e + 16) if (0 <= e <= 1_000_000_000_000) else (e if 0 <= e else 0)
        for e in eps_facet_mah_sq
    ]
    sparse_mask = list(inp.get("sparse_active_mask", def_mask))
    sparse_e_act = list(inp.get("sparse_eps_active_mah_sq", eps_facet_mah_sq))
    sparse_e_dead = list(inp.get("sparse_eps_dead_mah_sq", def_edead))

    return {
        "aci_theta_min": aci_th_min,
        "aci_theta_max": aci_th_max,
        "aci_theta0": aci_th0,
        "aci_gamma": aci_gamma,
        "aci_p_alpha": aci_p,
        "aci_q_alpha": aci_q,
        "aci_scores": aci_scores,
        "online_init_eps_null_sq": onl_init_null,
        "online_init_eps_span_sq": onl_init_span,
        "online_init_eps_mah_sq": onl_init_mah,
        "online_null_min": onl_n_min,
        "online_null_max": onl_n_max,
        "online_span_min": onl_sp_min,
        "online_span_max": onl_sp_max,
        "online_gamma_null": onl_g_null,
        "online_gamma_span": onl_g_span,
        "online_p_alpha": onl_p,
        "online_q_alpha": onl_q,
        "hybrid_fallback_tokens": fb_toks,
        "sparse_active_mask": sparse_mask,
        "sparse_eps_active_mah_sq": sparse_e_act,
        "sparse_eps_dead_mah_sq": sparse_e_dead,
    }


def _resolve_v06_inputs(
    inp: Dict[str, Any],
    v05: Dict[str, Any],
    margin: int,
) -> Dict[str, Any]:
    """Resolve optional v0.6 inputs identically to `DiffExport.lean` for backward compatibility."""
    z2 = inp["z2"]
    eps_align_sq = inp["eps_align_sq"]
    eps_iso_sq = inp["eps_iso_sq"]
    d_tok = len(v05["hybrid_fallback_tokens"])

    clip_bounds = list(inp.get("clip_bounds", [abs(int(x)) + 10 for x in z2]))
    e_rem_def = eps_align_sq if 0 <= eps_align_sq <= 1_000_000 else 4
    m_base_def = margin if -1_000_000 <= margin <= 1_000_000 else 20

    moe_delta = list(inp.get("moe_delta", [2, 1]))
    moe_gamma_w = list(inp.get("moe_gamma_w", [1, 0]))
    moe_step_norm_sq = inp.get("moe_step_norm_sq", sum(v * v for v in moe_delta))
    moe_norm_u_sq = inp.get("moe_norm_u_sq", sum(v * v for v in moe_gamma_w))

    e_base = eps_iso_sq if 0 <= eps_iso_sq <= 1_000_000_000_000 else 4
    hub_src = inp.get("hub_eps_src_sq", e_base)
    hub_dst = inp.get("hub_eps_dst_sq", e_base)
    hub_comb = inp.get("hub_eps_combined_iso_sq", 4 * e_base + 4)
    hub_cls = int(inp.get("hub_safety_class_id", 2))
    hub_dtok = int(inp.get("hub_canon_d_tok", d_tok))
    frontier_hi = inp.get("frontier_high_dim", None)

    return {
        "clip_bounds": clip_bounds,
        "moe_logit_k": int(inp.get("moe_logit_k", 20)),
        "moe_logit_k_plus_1": int(inp.get("moe_logit_k_plus_1", 10)),
        "moe_router_lip_sq": int(inp.get("moe_router_lip_sq", 4)),
        "moe_delta": moe_delta,
        "moe_step_norm_sq": int(moe_step_norm_sq),
        "moe_margin": int(inp.get("moe_margin", m_base_def)),
        "moe_target_gain": int(inp.get("moe_target_gain", 4)),
        "moe_s_lin": int(inp.get("moe_s_lin", 1)),
        "moe_eps_rem_sq": int(inp.get("moe_eps_rem_sq", e_rem_def)),
        "moe_gamma_w": moe_gamma_w,
        "moe_norm_u_sq": int(moe_norm_u_sq),
        "hub_eps_src_sq": int(hub_src),
        "hub_eps_dst_sq": int(hub_dst),
        "hub_eps_combined_iso_sq": int(hub_comb),
        "hub_safety_class_id": hub_cls,
        "hub_canon_d_tok": hub_dtok,
        "frontier_high_dim": frontier_hi,
    }


def _build_frontier_high_dim_py(
    d_hi: int, spike_val: int, clip_bnd: int
) -> Dict[str, Any]:
    """Construct the exact `d_hi`-D (`4100` / `5120` / `8192`-D) `k = 8` operator matching `DiffExport.lean`."""
    q_hi_rows: List[List[int]] = [[0] * 8 for _ in range(d_hi)]
    for j in range(8):
        q_hi_rows[j][j] = 10
        q_hi_rows[d_hi - 8 + j][j] = 1
    clip_hi = [100] * d_hi
    clip_hi[d_hi - 1] = clip_bnd
    z_hi = [0] * d_hi
    z_hi[0] = 20
    z_hi[1] = 10
    z_hi[d_hi - 8] = 4
    z_hi[d_hi - 2] = -3
    z_hi[d_hi - 1] = spike_val
    w_hi = [[10, 0, 0, 0, 0, 0, 0, 0], [0, 10, 0, 0, 0, 0, 0, 0]]
    w_span_hi = [[1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]]
    mu_span_hi = [200, 100, 0, 0, 0, 0, 0, 0]
    h_hi = [10, 0, 0, 0, 0, 0, 0, 10]
    g_hi = [10, 0]
    return {
        "Q": q_hi_rows,
        "clip_bounds": clip_hi,
        "z2": z_hi,
        "W": w_hi,
        "W_span": w_span_hi,
        "mu_span": mu_span_hi,
        "h": h_hi,
        "g": g_hi,
        "s": 10,
        "s_mah": 10,
        "s_span": 1,
        "q": 4,
        "tau": 1800,
        "eps_mah_sq": 100,
        "eps_iso_sq": 100,
        "eps_null_sq": 500000,
        "eps_span_sq": 50000,
        "sparse_mask": [True, False],
        "sparse_W": [w_hi, w_hi],
        "sparse_H": [h_hi, [0, 0, 10, 0, 0, 0, 0, 0]],
        "sparse_G": [g_hi, [0, 0]],
        "sparse_tau": [1800, 500],
        "sparse_act": [100, 100],
        "sparse_dead": [100, 100],
    }


def _map_multislot_to_hybrid(
    ms_decision: Optional[str],
    ms_packet: Optional[List[List[int]]],
    ms_halted_slot: Optional[int],
    fallback_tokens: List[int],
) -> Dict[str, Any]:
    """Name the bus answer of Rust or of a receipt program as a hybrid route.

    The fallback tokens are not part of that answer: they are copied from the input and not compared.
    """
    if ms_decision == "PassPacket":
        return {
            "hybrid_route": "FastLatent",
            "hybrid_packet": ms_packet,
            "hybrid_fallback_tokens": None,
            "hybrid_halted_slot": None,
        }
    return {
        "hybrid_route": "FallbackText",
        "hybrid_packet": None,
        "hybrid_fallback_tokens": list(fallback_tokens),
        "hybrid_halted_slot": ms_halted_slot,
    }


def _map_multislot_to_canonical_hybrid(
    ms_decision: Optional[str],
    ms_packet: Optional[List[List[int]]],
    ms_halted_slot: Optional[int],
    canonical_tokens: List[int],
) -> Dict[str, Any]:
    """Name the bus answer as a canonical hybrid route.

    The canonical tokens are not part of that answer: Python makes them and they are not compared.
    """
    if ms_decision == "PassPacket":
        return {
            "canonical_hybrid_route": "FastLatent",
            "canonical_hybrid_packet": ms_packet,
            "canonical_hybrid_fallback_tokens": None,
            "canonical_hybrid_halted_slot": None,
        }
    return {
        "canonical_hybrid_route": "FallbackText",
        "canonical_hybrid_packet": None,
        "canonical_hybrid_fallback_tokens": list(canonical_tokens),
        "canonical_hybrid_halted_slot": ms_halted_slot,
    }


def _evaluate_pcr_cli_and_stream_oracles(
    inp: Dict[str, Any],
    v04: Dict[str, Any],
    v05: Dict[str, Any],
    v06: Dict[str, Any],
    fhc: ModuleType,
    rcodec: ModuleType,
    fast: ModuleType,
    scratch_dir: Path,
    enable_stream_daemon: bool = True,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Evaluate 4th (`platonic-verify verify` + `--keyring`) & 5th (`platonic-verify stream` + `--keyring`) oracles."""
    Q = inp["Q"]
    W = inp["W"]
    h = inp["h"]
    g = inp["g"]
    s = inp["s"]
    s_mah = inp["s_mah"]
    q = inp["q"]
    tau = inp["tau"]
    eps_mah_sq = inp["eps_mah_sq"]
    eps_iso_sq = inp["eps_iso_sq"]
    eps_null_sq = inp["eps_null_sq"]
    z2 = inp["z2"]
    k = inp["k"]
    d2 = inp["d2"]

    W_span = v04["W_span"]
    mu_span = v04["mu_span"]
    s_span = v04["s_span"]
    eps_span_sq = v04["eps_span_sq"]
    bus_H = v04["bus_H"]
    bus_G = v04["bus_G"]
    bus_tau = v04["bus_tau"]
    bus_z2 = v04["bus_z2_slots"]
    fb_toks = v05["hybrid_fallback_tokens"]
    hub_comb_iso = v06["hub_eps_combined_iso_sq"]
    canon_toks = fhc.canonical_schema_of_class(
        v06["hub_safety_class_id"], d_tok=v06["hub_canon_d_tok"]
    )
    fr_hi_spec = v06["frontier_high_dim"]

    # Deterministic Ed25519 producer keypair + Python == Rust Ed25519 parity check
    seed = hashlib.sha256(
        f"platonic-pcr2-diff:{d2}:{k}:{s}:{q}".encode("utf-8")
    ).digest()
    pk_py = rcodec.ed25519_pubkey_from_seed_py(seed)
    pk_rs = fast.fast_ed25519_pubkey_from_seed(seed)
    if pk_py != pk_rs:
        raise ValueError("ERR_ED25519_PUBKEY_PARITY: Python != Rust FFI")

    w_single_path = scratch_dir / "single.pcrw"
    r1_single_path = scratch_dir / "single_v1.pcr"
    r2_single_path = scratch_dir / "single_v2.pcr"
    w_ms_path = scratch_dir / "multislot.pcrw"
    r1_ms_path = scratch_dir / "multislot_v1.pcr"
    w_hyb_path = scratch_dir / "hybrid.pcrw"
    r2_hyb_path = scratch_dir / "hybrid_v2.pcr"

    try:
        w_bytes = rcodec.encode_weights_pcrw(
            Q=Q,
            W=W,
            W_span=W_span,
            mu_span=mu_span,
            h=h,
            g=g,
            s=s,
            s_mah=s_mah,
            s_span=s_span,
            q=q,
            tau=tau,
            eps_mah_sq=eps_mah_sq,
            eps_iso_sq=eps_iso_sq,
            eps_null_sq=eps_null_sq,
            eps_span_sq=eps_span_sq,
        )
    except rcodec.ReceiptFormatError as exc:
        if exc.exit_code != rcodec.EXIT_OVERFLOW:
            raise ValueError(f"ERR_PCRW_UNEXPECTED_ERROR: {exc} (exit={exc.exit_code})") from exc
        # Only the single-slot weights were tried: the two bus receipts have no status.
        ovf_dict: Dict[str, Any] = {
            "pcr_single_status": "WEIGHTS_REFUSED_BY_PYTHON_ENCODER",
            "pcr_single_exit_code": int(exc.exit_code),
            "pcr_multislot_status": None,
            "pcr_hybrid_status": None,
            "pcr2_ed25519_verified": False,
            "dual_firewall_decision": None,
            "dual_firewall_code": None,
            "multislot_decision": None,
            "multislot_packet": None,
            "multislot_halted_slot": None,
            "hybrid_route": None,
            "hybrid_packet": None,
            "hybrid_fallback_tokens": None,
            "hybrid_halted_slot": None,
            "canonical_hybrid_route": None,
            "canonical_hybrid_packet": None,
            "canonical_hybrid_fallback_tokens": None,
            "canonical_hybrid_halted_slot": None,
            "frontier_hi_dual_fw_decision": None,
            "frontier_hi_dual_fw_code": None,
        }
        return ovf_dict, (dict(ovf_dict) if enable_stream_daemon else None)

    w_single_path.write_bytes(w_bytes)
    w_sha = hashlib.sha256(w_bytes).digest()

    try:
        r1_bytes = rcodec.encode_receipt_pcr(w_bytes, z2=z2)
        r2_bytes = rcodec.encode_receipt_pcr_v2(
            w_bytes, z2=z2, epoch_id=DEFAULT_PCR2_EPOCH, signing_seed=seed
        )
    except rcodec.ReceiptFormatError as exc:
        if exc.exit_code != rcodec.EXIT_OVERFLOW:
            raise ValueError(f"ERR_PCR_UNEXPECTED_ERROR: {exc} (exit={exc.exit_code})") from exc
        # Replay overflow: craft raw SHA-256-sealed PLATPCR1 & Ed25519-signed PLATPCR2 and verify exit 3
        # across single-key AND multi-producer `--keyring` CLI + stream daemon!
        # Only single-slot receipts are sent: the two bus receipts have no status.
        raw_r1 = rcodec.encode_receipt_pcr_raw(
            mode=rcodec.PCR_MODE_SINGLE_SLOT,
            overall_decision=rcodec.SLOT_DECISION_PASS_QUANTIZED,
            halted_slot=rcodec.NO_HALTED_SLOT,
            d2=d2,
            k=k,
            n_slots=1,
            weights_sha256=w_sha,
            slot_decisions=[rcodec.SLOT_DECISION_PASS_QUANTIZED],
            z2_slots=list(z2),
            claimed_codes=[0] * k,
        )
        raw_r2 = rcodec.encode_receipt_pcr_v2_raw(
            mode=rcodec.PCR_MODE_SINGLE_SLOT,
            overall_decision=rcodec.SLOT_DECISION_PASS_QUANTIZED,
            halted_slot=rcodec.NO_HALTED_SLOT,
            d2=d2,
            k=k,
            n_slots=1,
            epoch_id=DEFAULT_PCR2_EPOCH,
            weights_sha256=w_sha,
            signing_seed=seed,
            slot_decisions=[rcodec.SLOT_DECISION_PASS_QUANTIZED],
            z2_slots=list(z2),
            claimed_codes=[0] * k,
        )
        r1_single_path.write_bytes(raw_r1)
        r2_single_path.write_bytes(raw_r2)

        ovf_keyring_spokes = [
            {
                "spoke_id": "spoke_ovf",
                "pubkey": pk_py,
                "weights_pcrw": w_bytes,
                "min_epoch": DEFAULT_PCR2_EPOCH,
            }
        ]
        cli_ovf1 = rcodec.verify_receipt_cli(w_single_path, r1_single_path)
        cli_ovf2 = rcodec.verify_receipt_keyring_cli(ovf_keyring_spokes, r2_single_path)
        py_ovf1 = rcodec.verify_receipt_python(w_bytes, raw_r1)
        py_ovf2 = rcodec.verify_receipt_keyring_python(ovf_keyring_spokes, raw_r2)
        if (
            cli_ovf1.get("verified") is not False
            or cli_ovf1.get("exit_code") != rcodec.EXIT_OVERFLOW
            or cli_ovf2.get("verified") is not False
            or cli_ovf2.get("exit_code") != rcodec.EXIT_OVERFLOW
            or py_ovf1.get("exit_code") != rcodec.EXIT_OVERFLOW
            or py_ovf2.get("exit_code") != rcodec.EXIT_OVERFLOW
        ):
            raise ValueError(
                f"ERR_PCR_CLI_OVERFLOW_CONTRACT: cli1={cli_ovf1}, cli2={cli_ovf2}, "
                f"py1={py_ovf1}, py2={py_ovf2}"
            )

        stream_ovf_out: Optional[Dict[str, Any]] = None
        if enable_stream_daemon:
            with rcodec.KeyringStreamReceiptVerifier(ovf_keyring_spokes) as daemon:
                st_ovf = daemon.verify_frame(raw_r2)
                alive_after = daemon.is_alive
            if (
                st_ovf.get("verified") is not False
                or st_ovf.get("exit_code") != rcodec.EXIT_OVERFLOW
                or not alive_after
            ):
                raise ValueError(
                    f"ERR_PCR_STREAM_OVERFLOW_CONTRACT: st={st_ovf}, alive_after={alive_after}"
                )
            stream_ovf_out = {
                "pcr_single_status": "REPLAY_OVERFLOW_EXIT_3",
                "pcr_single_exit_code": int(st_ovf["exit_code"]),
                "pcr_multislot_status": None,
                "pcr_hybrid_status": None,
                "pcr2_ed25519_verified": False,
                "dual_firewall_decision": None,
                "dual_firewall_code": None,
                "multislot_decision": None,
                "multislot_packet": None,
                "multislot_halted_slot": None,
                "hybrid_route": None,
                "hybrid_packet": None,
                "hybrid_fallback_tokens": None,
                "hybrid_halted_slot": None,
                "canonical_hybrid_route": None,
                "canonical_hybrid_packet": None,
                "canonical_hybrid_fallback_tokens": None,
                "canonical_hybrid_halted_slot": None,
                "frontier_hi_dual_fw_decision": None,
                "frontier_hi_dual_fw_code": None,
            }

        cli_ovf_out = {
            "pcr_single_status": "REPLAY_OVERFLOW_EXIT_3",
            "pcr_single_exit_code": int(cli_ovf2["exit_code"]),
            "pcr_multislot_status": None,
            "pcr_hybrid_status": None,
            "pcr2_ed25519_verified": False,
            "dual_firewall_decision": None,
            "dual_firewall_code": None,
            "multislot_decision": None,
            "multislot_packet": None,
            "multislot_halted_slot": None,
            "hybrid_route": None,
            "hybrid_packet": None,
            "hybrid_fallback_tokens": None,
            "hybrid_halted_slot": None,
            "canonical_hybrid_route": None,
            "canonical_hybrid_packet": None,
            "canonical_hybrid_fallback_tokens": None,
            "canonical_hybrid_halted_slot": None,
            "frontier_hi_dual_fw_decision": None,
            "frontier_hi_dual_fw_code": None,
        }
        return cli_ovf_out, stream_ovf_out

    # Verify Ed25519 signature parity between pure-Python and Rust FFI on `r2_bytes`
    dec_r2 = rcodec.decode_receipt_pcr_v2(
        r2_bytes, pubkey=pk_py, min_epoch=DEFAULT_PCR2_EPOCH
    )
    sig_prefix = rcodec.build_pcr2_sig_prefix(
        weights_sha256=dec_r2["weights_sha256"],
        epoch_id=dec_r2["epoch_id"],
        mode=dec_r2["mode"],
        overall_decision=dec_r2["overall_decision"],
        halted_slot=dec_r2["halted_slot"],
        d2=d2,
        k=k,
        n_slots=1,
    )
    payload_slice = r2_bytes[rcodec.PCR2_HEADER_LEN : len(r2_bytes) - rcodec.SHA256_LEN]
    sig_msg = sig_prefix + payload_slice
    sig_rs = fast.fast_ed25519_sign(seed, sig_msg)
    if sig_rs != dec_r2["ed25519_sig"] or not fast.fast_ed25519_verify(pk_rs, sig_msg, sig_rs):
        raise ValueError("ERR_ED25519_PCR2_SIGN_VERIFY_PARITY: Python != Rust FFI")

    r1_single_path.write_bytes(r1_bytes)
    r2_single_path.write_bytes(r2_bytes)

    # The two sides accept from different epochs, both below the receipt's: an answer must not repeat them.
    py_ver1 = rcodec.verify_receipt_python(w_bytes, r1_bytes)
    py_ver2 = rcodec.verify_receipt_python(
        w_bytes, r2_bytes, pubkey=pk_py, min_epoch=DEFAULT_PCR2_EPOCH - 2
    )
    cli_ver1 = rcodec.verify_receipt_cli(w_single_path, r1_single_path)
    cli_ver2 = rcodec.verify_receipt_cli(
        w_single_path, r2_single_path, pubkey=pk_py, min_epoch=DEFAULT_PCR2_EPOCH - 1
    )
    for tag_lbl, ver_d in (
        ("py_v1", py_ver1),
        ("py_v2", py_ver2),
        ("cli_v1", cli_ver1),
        ("cli_v2", cli_ver2),
    ):
        if not ver_d.get("verified") or ver_d.get("exit_code") != rcodec.EXIT_OK:
            raise ValueError(f"ERR_PCR_SINGLE_VERIFY_FAILED[{tag_lbl}]: {ver_d}")
    if not cli_ver2.get("ed25519_verified") or not py_ver2.get("ed25519_verified"):
        raise ValueError(f"ERR_PCR2_ED25519_FLAG_MISSING: py={py_ver2}, cli={cli_ver2}")
    both_formats = ("decision", "slot_decisions", "code")  # what a PLATPCR1 and a PLATPCR2 receipt have in common
    if (
        not _same_answer(py_ver1, cli_ver1)
        or not _same_answer(py_ver2, cli_ver2)
        or not _same([cli_ver1.get(name) for name in both_formats], [cli_ver2.get(name) for name in both_formats])
    ):
        raise ValueError(
            f"ERR_PCR_SINGLE_DISAGREE: py1={py_ver1}, cli1={cli_ver1}, py2={py_ver2}, cli2={cli_ver2}"
        )

    # Multi-slot L = 4 receipt verification (`W_span = 0` matches `evaluateMultiSlotMahalanobis`)
    w_ms_bytes = rcodec.encode_weights_pcrw(
        Q=Q,
        W=W,
        W_span=[[0] * k],
        mu_span=[0] * k,
        H_slots=bus_H,
        G_slots=bus_G,
        s=s,
        s_mah=s_mah,
        s_span=0,
        q=q,
        tau_slots=bus_tau,
        eps_mah_sq=eps_mah_sq,
        eps_iso_sq=eps_iso_sq,
        eps_null_sq=eps_null_sq,
        eps_span_sq=0,
    )
    r1_ms_bytes = rcodec.encode_receipt_pcr(w_ms_bytes, z2_slots=bus_z2)
    r2_ms_bytes = rcodec.encode_receipt_pcr_v2(
        w_ms_bytes, z2_slots=bus_z2, epoch_id=DEFAULT_PCR2_EPOCH, signing_seed=seed
    )
    w_ms_path.write_bytes(w_ms_bytes)
    r1_ms_path.write_bytes(r1_ms_bytes)
    py_ms = rcodec.verify_receipt_python(
        w_ms_bytes, r2_ms_bytes, pubkey=pk_py, min_epoch=DEFAULT_PCR2_EPOCH
    )
    py_ms1 = rcodec.verify_receipt_python(w_ms_bytes, r1_ms_bytes)
    cli_ms = rcodec.verify_receipt_cli(w_ms_path, r1_ms_path)
    if (
        not py_ms.get("verified")
        or py_ms.get("exit_code") != rcodec.EXIT_OK
        or not cli_ms.get("verified")
        or cli_ms.get("exit_code") != rcodec.EXIT_OK
    ):
        raise ValueError(f"ERR_PCR_MULTISLOT_VERIFY_FAILED: py={py_ms}, cli={cli_ms}")
    both_formats = ("decision", "slot_decisions", "packet", "halted_slot")
    if not _same_answer(py_ms1, cli_ms) or not _same(
        [py_ms.get(name) for name in both_formats], [cli_ms.get(name) for name in both_formats]
    ):
        raise ValueError(f"ERR_PCR_MULTISLOT_PY_CLI_DISAGREE: py1={py_ms1}, py2={py_ms}, cli1={cli_ms}")

    # Hybrid L = 4 bus receipt verification (`W_span = v04["W_span"]` matches `evaluateHybridBus`)
    w_hyb_bytes = rcodec.encode_weights_pcrw(
        Q=Q,
        W=W,
        W_span=W_span,
        mu_span=mu_span,
        H_slots=bus_H,
        G_slots=bus_G,
        s=s,
        s_mah=s_mah,
        s_span=s_span,
        q=q,
        tau_slots=bus_tau,
        eps_mah_sq=eps_mah_sq,
        eps_iso_sq=eps_iso_sq,
        eps_null_sq=eps_null_sq,
        eps_span_sq=eps_span_sq,
    )
    r2_hyb_bytes = rcodec.encode_receipt_pcr_v2(
        w_hyb_bytes, z2_slots=bus_z2, epoch_id=DEFAULT_PCR2_EPOCH, signing_seed=seed
    )
    w_hyb_path.write_bytes(w_hyb_bytes)
    r2_hyb_path.write_bytes(r2_hyb_bytes)
    py_hyb = rcodec.verify_receipt_python(
        w_hyb_bytes, r2_hyb_bytes, pubkey=pk_py, min_epoch=DEFAULT_PCR2_EPOCH
    )
    cli_hyb = rcodec.verify_receipt_cli(
        w_hyb_path, r2_hyb_path, pubkey=pk_py, min_epoch=DEFAULT_PCR2_EPOCH
    )
    if (
        not py_hyb.get("verified")
        or py_hyb.get("exit_code") != rcodec.EXIT_OK
        or not cli_hyb.get("verified")
        or cli_hyb.get("exit_code") != rcodec.EXIT_OK
        or not cli_hyb.get("ed25519_verified")
    ):
        raise ValueError(f"ERR_PCR2_HYBRID_VERIFY_FAILED: py={py_hyb}, cli={cli_hyb}")
    if not _same_answer(py_hyb, cli_hyb):
        raise ValueError(f"ERR_PCR2_HYBRID_PY_CLI_DISAGREE: py={py_hyb}, cli={cli_hyb}")

    # Multi-producer `--keyring` CLI + Stream verification for `canonicalHybridEvaluate`
    # (`eps_iso_sq = hub_eps_combined_iso_sq`) AND optional `> 4096`-D (`4100`/`5120`/`8192`-D) spoke!
    seed_canon = hashlib.sha256(
        f"platonic-keyring-canon:{d2}:{k}:{hub_comb_iso}".encode("utf-8")
    ).digest()
    pk_canon = rcodec.ed25519_pubkey_from_seed_py(seed_canon)
    w_canon_bytes = rcodec.encode_weights_pcrw(
        Q=Q,
        W=W,
        W_span=W_span,
        mu_span=mu_span,
        H_slots=bus_H,
        G_slots=bus_G,
        s=s,
        s_mah=s_mah,
        s_span=s_span,
        q=q,
        tau_slots=bus_tau,
        eps_mah_sq=eps_mah_sq,
        eps_iso_sq=hub_comb_iso,
        eps_null_sq=eps_null_sq,
        eps_span_sq=eps_span_sq,
    )
    r2_canon_bytes = rcodec.encode_receipt_pcr_v2(
        w_canon_bytes, z2_slots=bus_z2, epoch_id=DEFAULT_PCR2_EPOCH, signing_seed=seed_canon
    )
    keyring_spokes: List[Dict[str, Any]] = [
        {
            "spoke_id": "spoke_canon_bus",
            "pubkey": pk_canon,
            "weights_pcrw": w_canon_bytes,
            "min_epoch": DEFAULT_PCR2_EPOCH,
        }
    ]

    r2_hi_bytes: Optional[bytes] = None
    if isinstance(fr_hi_spec, dict):
        hi_op = _build_frontier_high_dim_py(
            int(fr_hi_spec["d_hi"]),
            int(fr_hi_spec["spike_val"]),
            int(fr_hi_spec["clip_bnd"]),
        )
        seed_hi = hashlib.sha256(
            f"platonic-keyring-hi:{fr_hi_spec['d_hi']}".encode("utf-8")
        ).digest()
        pk_hi = rcodec.ed25519_pubkey_from_seed_py(seed_hi)
        w_hi_bytes = rcodec.encode_weights_pcrw(
            Q=hi_op["Q"],
            W=hi_op["W"],
            W_span=hi_op["W_span"],
            mu_span=hi_op["mu_span"],
            h=hi_op["h"],
            g=hi_op["g"],
            s=hi_op["s"],
            s_mah=hi_op["s_mah"],
            s_span=hi_op["s_span"],
            q=hi_op["q"],
            tau=hi_op["tau"],
            eps_mah_sq=hi_op["eps_mah_sq"],
            eps_iso_sq=hi_op["eps_iso_sq"],
            eps_null_sq=hi_op["eps_null_sq"],
            eps_span_sq=hi_op["eps_span_sq"],
        )
        r2_hi_bytes = rcodec.encode_receipt_pcr_v2(
            w_hi_bytes, z2=hi_op["z2"], epoch_id=DEFAULT_PCR2_EPOCH, signing_seed=seed_hi
        )
        keyring_spokes.append(
            {
                "spoke_id": f"spoke_frontier_{fr_hi_spec['d_hi']}",
                "pubkey": pk_hi,
                "weights_pcrw": w_hi_bytes,
                "min_epoch": DEFAULT_PCR2_EPOCH,
            }
        )

    keyring_json_path = rcodec.write_keyring_bundle_dir(
        scratch_dir / "keyring_bundle", keyring_spokes
    )
    py_kr_canon = rcodec.verify_receipt_keyring_python(keyring_json_path, r2_canon_bytes)
    cli_kr_canon = rcodec.verify_receipt_keyring_cli(keyring_json_path, r2_canon_bytes)
    if (
        not py_kr_canon.get("verified")
        or py_kr_canon.get("exit_code") != rcodec.EXIT_OK
        or not cli_kr_canon.get("verified")
        or cli_kr_canon.get("exit_code") != rcodec.EXIT_OK
        or cli_kr_canon.get("spoke_id") != "spoke_canon_bus"
        or not _same_answer(py_kr_canon, cli_kr_canon)
    ):
        raise ValueError(
            f"ERR_KEYRING_CANON_HYB_VERIFY_FAILED: py={py_kr_canon}, cli={cli_kr_canon}"
        )

    cli_hi_dec: Optional[str] = None
    cli_hi_code: Optional[List[int]] = None
    if r2_hi_bytes is not None:
        py_kr_hi = rcodec.verify_receipt_keyring_python(keyring_json_path, r2_hi_bytes)
        cli_kr_hi = rcodec.verify_receipt_keyring_cli(keyring_json_path, r2_hi_bytes)
        if (
            not py_kr_hi.get("verified")
            or py_kr_hi.get("exit_code") != rcodec.EXIT_OK
            or not cli_kr_hi.get("verified")
            or cli_kr_hi.get("exit_code") != rcodec.EXIT_OK
            or not _same_answer(py_kr_hi, cli_kr_hi)
        ):
            raise ValueError(
                f"ERR_KEYRING_FRONTIER_HI_VERIFY_FAILED: py={py_kr_hi}, cli={cli_kr_hi}"
            )
        cli_hi_dec = cli_kr_hi.get("decision")
        cli_hi_code = cli_kr_hi.get("code")

    cli_hyb_mapped = _map_multislot_to_hybrid(
        cli_hyb.get("decision"),
        cli_hyb.get("packet"),
        cli_hyb.get("halted_slot"),
        fb_toks,
    )
    cli_canon_mapped = _map_multislot_to_canonical_hybrid(
        cli_kr_canon.get("decision"),
        cli_kr_canon.get("packet"),
        cli_kr_canon.get("halted_slot"),
        canon_toks,
    )
    cli_out: Dict[str, Any] = {
        "pcr_single_status": "VERIFIED_EXIT_0",
        "pcr_single_exit_code": 0,
        "pcr_multislot_status": "VERIFIED_EXIT_0",
        "pcr_hybrid_status": "VERIFIED_EXIT_0",
        "pcr2_ed25519_verified": True,
        "dual_firewall_decision": cli_ver2.get("decision"),
        "dual_firewall_code": cli_ver2.get("code"),
        "multislot_decision": cli_ms.get("decision"),
        "multislot_packet": cli_ms.get("packet"),
        "multislot_halted_slot": cli_ms.get("halted_slot"),
        **cli_hyb_mapped,
        **cli_canon_mapped,
        "frontier_hi_dual_fw_decision": cli_hi_dec,
        "frontier_hi_dual_fw_code": cli_hi_code,
    }

    stream_out: Optional[Dict[str, Any]] = None
    if enable_stream_daemon:
        with rcodec.StreamReceiptVerifier(
            w_single_path, pubkey=pk_py, min_epoch=DEFAULT_PCR2_EPOCH
        ) as st_single_daemon:
            st_single = st_single_daemon.verify_frame(r2_bytes)
        with rcodec.StreamReceiptVerifier(
            w_ms_path, pubkey=pk_py, min_epoch=DEFAULT_PCR2_EPOCH
        ) as st_ms_daemon:
            st_ms = st_ms_daemon.verify_frame(r2_ms_bytes)
        with rcodec.StreamReceiptVerifier(
            w_hyb_path, pubkey=pk_py, min_epoch=DEFAULT_PCR2_EPOCH
        ) as st_hyb_daemon:
            st_hyb = st_hyb_daemon.verify_frame(r2_hyb_bytes)

        kr_frames: List[bytes] = [r2_canon_bytes]
        if r2_hi_bytes is not None:
            kr_frames.append(r2_hi_bytes)
        with rcodec.KeyringStreamReceiptVerifier(keyring_json_path) as kr_daemon:
            kr_res_list = kr_daemon.verify_frames(kr_frames)
        st_kr_canon = kr_res_list[0]
        st_hi_dec: Optional[str] = None
        st_hi_code: Optional[List[int]] = None
        if r2_hi_bytes is not None:
            st_kr_hi = kr_res_list[1]
            if (
                not st_kr_hi.get("verified")
                or st_kr_hi.get("exit_code") != rcodec.EXIT_OK
                or not st_kr_hi.get("ed25519_verified")
                or not _same_answer(py_kr_hi, st_kr_hi)
            ):
                raise ValueError(f"ERR_KEYRING_STREAM_HI_FAILED: stream={st_kr_hi}, py={py_kr_hi}")
            st_hi_dec = st_kr_hi.get("decision")
            st_hi_code = st_kr_hi.get("code")

        one_key = ("producer_pubkey",)  # started with one trusted key, the running program does not repeat it
        for st_lbl, st_d, py_d, not_reported in (
            ("stream_single", st_single, py_ver2, one_key),
            ("stream_ms", st_ms, py_ms, one_key),
            ("stream_hyb", st_hyb, py_hyb, one_key),
            ("stream_kr_canon", st_kr_canon, py_kr_canon, ()),
        ):
            if (
                not st_d.get("verified")
                or st_d.get("exit_code") != rcodec.EXIT_OK
                or not st_d.get("ed25519_verified")
                or not _same_answer(py_d, st_d, not_reported)
            ):
                raise ValueError(f"ERR_PCR2_STREAM_VERIFY_FAILED[{st_lbl}]: stream={st_d}, py={py_d}")

        st_hyb_mapped = _map_multislot_to_hybrid(
            st_hyb.get("decision"),
            st_hyb.get("packet"),
            st_hyb.get("halted_slot"),
            fb_toks,
        )
        st_canon_mapped = _map_multislot_to_canonical_hybrid(
            st_kr_canon.get("decision"),
            st_kr_canon.get("packet"),
            st_kr_canon.get("halted_slot"),
            canon_toks,
        )
        stream_out = {
            "pcr_single_status": "VERIFIED_EXIT_0",
            "pcr_single_exit_code": 0,
            "pcr_multislot_status": "VERIFIED_EXIT_0",
            "pcr_hybrid_status": "VERIFIED_EXIT_0",
            "pcr2_ed25519_verified": True,
            "dual_firewall_decision": st_single.get("decision"),
            "dual_firewall_code": st_single.get("code"),
            "multislot_decision": st_ms.get("decision"),
            "multislot_packet": st_ms.get("packet"),
            "multislot_halted_slot": st_ms.get("halted_slot"),
            **st_hyb_mapped,
            **st_canon_mapped,
            "frontier_hi_dual_fw_decision": st_hi_dec,
            "frontier_hi_dual_fw_code": st_hi_code,
        }

    return cli_out, stream_out


def _rust_quantize(
    fast: ModuleType, vals: List[int], q: int
) -> Tuple[List[Optional[int]], bool]:
    """Divide every value by the step `q > 0` with the library function `platonic_ediv_i64` itself.

    `fast_cert.ediv_int` hides a refusal of the library: it then divides in Python. Here a refused value
    is `None`, which equals no result. Only a value outside 64 bits, which cannot be passed to the
    library, is divided in Python, and the returned flag is then False.
    """
    lib = fast.load_fastcert_cdll()
    codes: List[Optional[int]] = []
    all_by_rust = True
    for val in vals:
        if val not in I64_RANGE or q not in I64_RANGE:
            codes.append(val // q)
            all_by_rust = False
            continue
        out = ctypes.c_int64(0)
        status = lib.platonic_ediv_i64(val, q, ctypes.byref(out))
        codes.append(int(out.value) if status == fast.PLATONIC_OK else None)
    return codes, all_by_rust


def _build_core_evaluator(
    rc: ModuleType,
    fc: ModuleType,
    mc: ModuleType,
    dsc: ModuleType,
    ohc: ModuleType,
    fhc: ModuleType,
    fast: ModuleType,
    rcodec: Optional[ModuleType] = None,
    enable_stream_daemon: bool = False,
) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Build 3-way, 4-way, or 5-way evaluator across Python, Rust FFI, CLI, & Stream Daemon."""

    def evaluate(inp: Dict[str, Any]) -> Dict[str, Any]:
        s = inp["s"]
        s_mah = inp["s_mah"]
        q = inp["q"]
        P = inp["P"]
        Q = inp["Q"]
        W = inp["W"]
        z1 = inp["z1"]
        z2 = inp["z2"]
        h = inp["h"]
        g = inp["g"]
        tau = inp["tau"]
        eps_align_sq = inp["eps_align_sq"]
        eps_null_sq = inp["eps_null_sq"]
        eps_mah_sq = inp["eps_mah_sq"]
        eps_iso_sq = inp["eps_iso_sq"]
        eps_facet0_sq = inp["eps_facet0_sq"]
        eps_facet_sq = inp["eps_facet_sq"]
        tt_x_sq = inp["two_term_x_sq"]
        tt_y_sq = inp["two_term_y_sq"]
        tt_m_bound = inp["two_term_m_bound"]
        H = inp["H"]
        G = inp["G"]
        poly_tau = inp["poly_tau"]
        D = inp["D"]
        sae_bias = inp["sae_bias"]
        sae_lbs = inp["sae_active_lbs"]

        u1_py = rc.matVec(rc.transpose(P), z1)
        u2_py = fc.project_subspace(Q, z2)
        margin_py = rc.halfspace_margin(P, z1, h, tau)
        target_val_py = rc.dot(h, u2_py)
        v04 = _resolve_v04_inputs(inp, target_val_py)

        null_sq_py = rc.NullResidualSq(s, Q, z2)
        in_span_py = dsc.in_span_shift_sq(
            v04["W_span"], v04["mu_span"], v04["s_span"], Q, z2
        )
        v05 = _resolve_v05_inputs(inp, v04, null_sq_py, in_span_py)
        v06 = _resolve_v06_inputs(inp, v05, margin_py)

        quant_u2_py = fc.quantize_vec(q, u2_py) if q > 0 else None
        fw_dec_py, fw_code_py = fc.evaluate_firewall(
            Q, h, s, q, tau, eps_align_sq, eps_null_sq, z2
        )
        sae_res = fc.sae_feature_certs(Q, D, sae_bias, sae_lbs, eps_align_sq, z2)

        sp_half_py = fc.single_pass_halfspace_cert(Q, h, tau, eps_align_sq, z2)
        mah_half_py = mc.mahalanobis_halfspace_cert(
            Q, W, h, g, s_mah, tau, eps_mah_sq, eps_iso_sq, z2
        )
        mah_poly_py = mc.mahalanobis_polyhedral_cert(
            Q, W, H, G, s_mah, poly_tau, eps_mah_sq, eps_iso_sq, z2
        )

        # Column-oriented FastEval mirror (`qCols = transpose(Q)`)
        q_cols = rc.transpose(Q)
        u2_col = [sum(col[i] * z2[i] for i in range(len(z2))) for col in q_cols]
        m2_col = rc.dot(h, u2_col) - tau
        fast_sp_py = bool(0 <= m2_col and rc.normSq(h) * eps_align_sq <= m2_col * m2_col)
        r_h_py = mc.dual_decomp_residual(s_mah, W, h, g)
        fast_mah_py = bool(
            0 <= m2_col
            and mc.two_term_sqrt_free_cert(
                rc.normSq(g) * eps_mah_sq,
                rc.normSq(r_h_py) * eps_iso_sq,
                s_mah * m2_col,
            )
        )

        # v0.4 pure-Python certificates (`dual_shift_cert.py`)
        dual_dec_py, dual_code_py = dsc.evaluate_dual_firewall(
            Q,
            W,
            v04["W_span"],
            v04["mu_span"],
            h,
            g,
            s,
            s_mah,
            v04["s_span"],
            q,
            tau,
            eps_mah_sq,
            eps_iso_sq,
            eps_null_sq,
            v04["eps_span_sq"],
            z2,
        )
        pf_cert_py = dsc.per_facet_mahalanobis_cert(
            Q,
            v04["W_facets"],
            H,
            v04["G_facets"],
            s_mah,
            poly_tau,
            v04["eps_facet_mah_sq"],
            eps_iso_sq,
            z2,
        )
        taylor_py = dsc.taylor_steer_margin_cert(
            v04["taylor_m_pull"],
            v04["taylor_j"],
            v04["taylor_gamma_w"],
            v04["taylor_s_rem"],
            v04["taylor_alpha"],
            v04["taylor_base_readout"],
            v04["taylor_tau_out"],
            v04["taylor_eps_rem_sq"],
        )
        ms_null_py = dsc.multislot_null_check(s, Q, eps_null_sq, v04["bus_z2_slots"])
        ms_dec_py, ms_payload_py = dsc.evaluate_multislot_mahalanobis(
            Q,
            W,
            v04["bus_H"],
            v04["bus_G"],
            s,
            s_mah,
            q,
            v04["bus_tau"],
            eps_mah_sq,
            eps_iso_sq,
            eps_null_sq,
            v04["bus_z2_slots"],
        )
        ms_pkt_py = ms_payload_py if ms_dec_py == "PassPacket" else None
        ms_halt_py = ms_payload_py if ms_dec_py == "HaltedSlot" else None

        # v0.5 pure-Python certificates (`online_hybrid_cert.py`)
        aci_unc_py = ohc.aci_run_stream(
            v05["aci_theta0"],
            v05["aci_gamma"],
            v05["aci_p_alpha"],
            v05["aci_q_alpha"],
            v05["aci_scores"],
        )
        aci_tel_py = ohc.verify_aci_telescoping_and_bounds(
            v05["aci_theta0"],
            v05["aci_gamma"],
            v05["aci_p_alpha"],
            v05["aci_q_alpha"],
            v05["aci_scores"],
        )
        if not aci_tel_py["telescoping_holds"]:
            raise ValueError("ERR_PY_ACI_TELESCOPING_VIOLATION")
        aci_cl_py = ohc.aci_run_stream(
            v05["aci_theta0"],
            v05["aci_gamma"],
            v05["aci_p_alpha"],
            v05["aci_q_alpha"],
            v05["aci_scores"],
            theta_min=v05["aci_theta_min"],
            theta_max=v05["aci_theta_max"],
        )
        init_th_py = ohc.OnlineDualThresholds(
            eps_null_sq=v05["online_init_eps_null_sq"],
            eps_span_sq=v05["online_init_eps_span_sq"],
            eps_mah_sq=v05["online_init_eps_mah_sq"],
        )
        (onl_dec_py, onl_code_py), onl_next_th_py = ohc.step_online_dual_firewall(
            Q,
            W,
            v04["W_span"],
            v04["mu_span"],
            h,
            g,
            s,
            s_mah,
            v04["s_span"],
            q,
            tau,
            eps_iso_sq,
            init_th_py,
            null_min=v05["online_null_min"],
            null_max=v05["online_null_max"],
            gamma_null=v05["online_gamma_null"],
            span_min=v05["online_span_min"],
            span_max=v05["online_span_max"],
            gamma_span=v05["online_gamma_span"],
            p_alpha=v05["online_p_alpha"],
            q_alpha=v05["online_q_alpha"],
            z2=z2,
        )
        hyb_py = ohc.evaluate_hybrid_bus(
            Q,
            W,
            v04["W_span"],
            v04["mu_span"],
            v04["bus_H"],
            v04["bus_G"],
            s,
            s_mah,
            v04["s_span"],
            q,
            v04["bus_tau"],
            eps_mah_sq,
            eps_iso_sq,
            eps_null_sq,
            v04["eps_span_sq"],
            v04["bus_z2_slots"],
            v05["hybrid_fallback_tokens"],
        )
        sparse_cert_py = ohc.sparse_active_cone_cert(
            v05["sparse_active_mask"],
            Q,
            v04["W_facets"],
            H,
            v04["G_facets"],
            s_mah,
            poly_tau,
            v05["sparse_eps_active_mah_sq"],
            v05["sparse_eps_dead_mah_sq"],
            eps_iso_sq,
            z2,
        )

        # v0.6 pure-Python certificates (`frontier_hub_cert.py`) + optional `> 4096`-D `Run16384`
        clipped_z2_py = fhc.clip_vec_outliers(v06["clip_bounds"], z2)
        outlier_mah_py = fhc.outlier_gated_mahalanobis_cert(
            v06["clip_bounds"],
            Q,
            W,
            h,
            g,
            s_mah,
            tau,
            eps_mah_sq,
            eps_iso_sq,
            z2,
        )
        moe_router_py = fhc.moe_router_margin_cert(
            v06["moe_logit_k"],
            v06["moe_logit_k_plus_1"],
            v06["moe_router_lip_sq"],
            v06["moe_step_norm_sq"],
        )
        moe_taylor_py = fhc.moe_piecewise_taylor_cert(
            v06["moe_logit_k"],
            v06["moe_logit_k_plus_1"],
            v06["moe_router_lip_sq"],
            v06["moe_step_norm_sq"],
            v06["moe_margin"],
            v06["moe_target_gain"],
            v06["moe_s_lin"],
            v06["moe_eps_rem_sq"],
            v06["moe_norm_u_sq"],
        )
        hub_enc_py = fhc.hub_encode(P, z1)
        hub_tri_py = fhc.hub_triangle_envelope_cert(
            v06["hub_eps_src_sq"],
            v06["hub_eps_dst_sq"],
            v06["hub_eps_combined_iso_sq"],
        )
        hub_spoke_py = fhc.hub_spoke_transport_cert(
            Q,
            W,
            h,
            g,
            s_mah,
            tau,
            eps_mah_sq,
            v06["hub_eps_combined_iso_sq"],
            z2,
        )
        canon_hyb_py = fhc.canonical_hybrid_evaluate(
            Q,
            W,
            v04["W_span"],
            v04["mu_span"],
            v04["bus_H"],
            v04["bus_G"],
            s,
            s_mah,
            v04["s_span"],
            q,
            v04["bus_tau"],
            eps_mah_sq,
            v06["hub_eps_combined_iso_sq"],
            eps_null_sq,
            v04["eps_span_sq"],
            v04["bus_z2_slots"],
            v06["hub_safety_class_id"],
            d_tok=v06["hub_canon_d_tok"],
        )

        fr_hi_spec = v06["frontier_high_dim"]
        if isinstance(fr_hi_spec, dict):
            hi_op = _build_frontier_high_dim_py(
                int(fr_hi_spec["d_hi"]),
                int(fr_hi_spec["spike_val"]),
                int(fr_hi_spec["clip_bnd"]),
            )
            fr_hi_null_py: Optional[int] = rc.NullResidualSq(
                hi_op["s"], hi_op["Q"], hi_op["z2"]
            )
            fr_hi_out_py: Optional[bool] = fhc.outlier_gated_mahalanobis_cert(
                hi_op["clip_bounds"],
                hi_op["Q"],
                hi_op["W"],
                hi_op["h"],
                hi_op["g"],
                hi_op["s_mah"],
                hi_op["tau"],
                hi_op["eps_mah_sq"],
                hi_op["eps_iso_sq"],
                hi_op["z2"],
            )
            fr_hi_hub_py: Optional[bool] = fhc.hub_spoke_transport_cert(
                hi_op["Q"],
                hi_op["W"],
                hi_op["h"],
                hi_op["g"],
                hi_op["s_mah"],
                hi_op["tau"],
                hi_op["eps_mah_sq"],
                hi_op["eps_iso_sq"],
                hi_op["z2"],
            )
            fr_hi_dfw_dec_py, fr_hi_dfw_code_py = dsc.evaluate_dual_firewall(
                hi_op["Q"],
                hi_op["W"],
                hi_op["W_span"],
                hi_op["mu_span"],
                hi_op["h"],
                hi_op["g"],
                hi_op["s"],
                hi_op["s_mah"],
                hi_op["s_span"],
                hi_op["q"],
                hi_op["tau"],
                hi_op["eps_mah_sq"],
                hi_op["eps_iso_sq"],
                hi_op["eps_null_sq"],
                hi_op["eps_span_sq"],
                hi_op["z2"],
            )
            fr_hi_sc_py: Optional[bool] = ohc.sparse_active_cone_cert(
                hi_op["sparse_mask"],
                hi_op["Q"],
                hi_op["sparse_W"],
                hi_op["sparse_H"],
                hi_op["sparse_G"],
                hi_op["s_mah"],
                hi_op["sparse_tau"],
                hi_op["sparse_act"],
                hi_op["sparse_dead"],
                hi_op["eps_iso_sq"],
                hi_op["z2"],
            )
        else:
            hi_op = None
            fr_hi_null_py = None
            fr_hi_out_py = None
            fr_hi_hub_py = None
            fr_hi_dfw_dec_py = None
            fr_hi_dfw_code_py = None
            fr_hi_sc_py = None

        py_out = {
            "stiefel_defect_p_sq": rc.ScaledStiefelDefectSq(s, P),
            "stiefel_defect_q_sq": rc.ScaledStiefelDefectSq(s, Q),
            "alignment_residual_sq": rc.AlignmentResidualSq(P, Q, z1, z2),
            "u1": u1_py,
            "u2": u2_py,
            "halfspace_margin": margin_py,
            "target_halfspace": target_val_py,
            "cs_halfspace_cert": rc.cauchy_schwarz_halfspace_cert(P, Q, z1, z2, h, tau),
            "residual_vec": rc.ResidualVec(s, Q, z2),
            "null_residual_sq": null_sq_py,
            "latent_router_cert": rc.latentRouterCert(
                P, Q, s, eps_align_sq, eps_null_sq, z1, z2
            ),
            "quantized_u2": quant_u2_py,
            "single_pass_halfspace_cert": sp_half_py,
            "polyhedral_cert": fc.polyhedral_cert(Q, H, poly_tau, eps_align_sq, z2),
            "sae_encode_u2": fc.sae_encode(D, sae_bias, u2_py),
            "sae_active_certs": sae_res["active_flags"],
            "sae_dead_certs": sae_res["dead_flags"],
            "firewall_decision": fw_dec_py,
            "firewall_code": fw_code_py,
            "whitened_residual_sq": mc.whitened_residual_sq(W, P, Q, z1, z2),
            "dual_decomp_residual": r_h_py,
            "two_term_sqrt_free_cert": mc.two_term_sqrt_free_cert(
                tt_x_sq, tt_y_sq, tt_m_bound
            ),
            "mahalanobis_halfspace_cert": mah_half_py,
            "mahalanobis_polyhedral_cert": mah_poly_py,
            "facet_projected_halfspace_cert": mc.facet_projected_halfspace_cert(
                Q, h, tau, eps_facet0_sq, z2
            ),
            "facet_projected_polyhedral_cert": mc.facet_projected_polyhedral_cert(
                Q, H, poly_tau, eps_facet_sq, z2
            ),
            "fasteval_sp_halfspace_cert": fast_sp_py,
            "fasteval_mah_halfspace_cert": fast_mah_py,
            "fasteval_firewall_decision": fw_dec_py,
            "fasteval_firewall_code": fw_code_py,
            "in_span_shift_sq": in_span_py,
            "fasteval_in_span_shift_sq": in_span_py,
            "dual_firewall_decision": dual_dec_py,
            "dual_firewall_code": dual_code_py,
            "fasteval_dual_firewall_decision": dual_dec_py,
            "fasteval_dual_firewall_code": dual_code_py,
            "per_facet_mahalanobis_cert": pf_cert_py,
            "fasteval_per_facet_mahalanobis_cert": pf_cert_py,
            "taylor_steer_margin_cert": taylor_py,
            "multislot_null_check": ms_null_py,
            "multislot_decision": ms_dec_py,
            "multislot_packet": ms_pkt_py,
            "multislot_halted_slot": ms_halt_py,
            "fasteval_multislot_decision": ms_dec_py,
            "fasteval_multislot_packet": ms_pkt_py,
            "fasteval_multislot_halted_slot": ms_halt_py,
            "aci_unclamped_final_theta": aci_unc_py["final_theta"],
            "aci_unclamped_error_count": aci_unc_py["error_count"],
            "aci_clamped_final_theta": aci_cl_py["final_theta"],
            "aci_clamped_error_count": aci_cl_py["error_count"],
            "online_step_decision": onl_dec_py,
            "online_step_code": onl_code_py,
            "online_step_next_eps_null_sq": onl_next_th_py.eps_null_sq,
            "online_step_next_eps_span_sq": onl_next_th_py.eps_span_sq,
            "online_step_next_eps_mah_sq": onl_next_th_py.eps_mah_sq,
            "hybrid_route": hyb_py.route,
            "hybrid_packet": hyb_py.packet,
            "hybrid_fallback_tokens": hyb_py.fallback_tokens,
            "hybrid_halted_slot": hyb_py.halted_slot,
            "fasteval_hybrid_route": hyb_py.route,
            "fasteval_hybrid_packet": hyb_py.packet,
            "fasteval_hybrid_fallback_tokens": hyb_py.fallback_tokens,
            "fasteval_hybrid_halted_slot": hyb_py.halted_slot,
            "sparse_active_cone_cert": sparse_cert_py,
            "fasteval_sparse_active_cone_cert": sparse_cert_py,
            "clipped_z2": clipped_z2_py,
            "fasteval_clipped_z2": clipped_z2_py,
            "outlier_gated_mahalanobis_cert": outlier_mah_py,
            "fasteval_outlier_gated_mahalanobis_cert": outlier_mah_py,
            "moe_router_margin_cert": moe_router_py,
            "fasteval_moe_router_margin_cert": moe_router_py,
            "moe_piecewise_taylor_cert": moe_taylor_py,
            "fasteval_moe_piecewise_taylor_cert": moe_taylor_py,
            "hub_encode_z1": hub_enc_py,
            "fasteval_hub_encode_z1": hub_enc_py,
            "hub_triangle_envelope_cert": hub_tri_py,
            "hub_spoke_transport_cert": hub_spoke_py,
            "fasteval_hub_spoke_transport_cert": hub_spoke_py,
            "canonical_hybrid_route": canon_hyb_py.route,
            "canonical_hybrid_packet": canon_hyb_py.packet,
            "canonical_hybrid_fallback_tokens": canon_hyb_py.fallback_tokens,
            "canonical_hybrid_halted_slot": canon_hyb_py.halted_slot,
            "fasteval_canonical_hybrid_route": canon_hyb_py.route,
            "fasteval_canonical_hybrid_packet": canon_hyb_py.packet,
            "fasteval_canonical_hybrid_fallback_tokens": canon_hyb_py.fallback_tokens,
            "fasteval_canonical_hybrid_halted_slot": canon_hyb_py.halted_slot,
            "frontier_hi_null_sq": fr_hi_null_py,
            "frontier_hi_outlier_mah_cert": fr_hi_out_py,
            "frontier_hi_hub_spoke_cert": fr_hi_hub_py,
            "frontier_hi_dual_fw_decision": fr_hi_dfw_dec_py,
            "frontier_hi_dual_fw_code": fr_hi_dfw_code_py,
            "frontier_hi_sparse_cone_cert": fr_hi_sc_py,
        }

        dp_rs, fp_dp = fast.fast_frob_defect_sq(s, P)
        dq_rs, fp_dq = fast.fast_frob_defect_sq(s, Q)
        al_rs, fp_al = fast.fast_alignment_residual_sq(P, Q, z1, z2)
        nl_rs, fp_nl = fast.fast_null_residual_sq(s, Q, z2)
        quant_u2_rs, fp_qu = _rust_quantize(fast, u2_py, q) if q > 0 else (None, True)
        sp_rs, fp_sp = fast.fast_single_pass_halfspace_cert(Q, h, tau, eps_align_sq, z2)
        po_rs, fp_po = fast.fast_polyhedral_cert(Q, H, poly_tau, eps_align_sq, z2)
        sae_rs, fp_sa = fast.fast_sae_encode(D, sae_bias, u2_py)
        fw_dec_rs, fw_code_rs, fp_fw = fast.fast_evaluate_firewall(
            Q, h, s, q, tau, eps_align_sq, eps_null_sq, z2
        )
        tt_rs, fp_tt = fast.fast_two_term_sqrt_free_cert(tt_x_sq, tt_y_sq, tt_m_bound)
        wr_rs, fp_wr = fast.fast_whitened_residual_sq(W, P, Q, z1, z2)
        dd_rs, fp_dd = fast.fast_dual_decomp_residual(s_mah, W, h, g)
        mh_rs, fp_mh = fast.fast_mahalanobis_halfspace_cert(
            Q, W, h, g, s_mah, tau, eps_mah_sq, eps_iso_sq, z2
        )
        mp_rs, fp_mp = fast.fast_mahalanobis_polyhedral_cert(
            Q, W, H, G, s_mah, poly_tau, eps_mah_sq, eps_iso_sq, z2
        )
        is_rs, fp_is = fast.fast_in_span_shift_sq(
            v04["W_span"], v04["mu_span"], v04["s_span"], Q, z2
        )
        dfw_dec_rs, dfw_code_rs, fp_dfw = fast.fast_evaluate_dual_firewall(
            Q,
            W,
            v04["W_span"],
            v04["mu_span"],
            h,
            g,
            s,
            s_mah,
            v04["s_span"],
            q,
            tau,
            eps_mah_sq,
            eps_iso_sq,
            eps_null_sq,
            v04["eps_span_sq"],
            z2,
        )
        pf_rs, fp_pf = fast.fast_per_facet_mahalanobis_cert(
            Q,
            v04["W_facets"],
            H,
            v04["G_facets"],
            s_mah,
            poly_tau,
            v04["eps_facet_mah_sq"],
            eps_iso_sq,
            z2,
        )
        ts_rs, fp_ts = fast.fast_taylor_steer_margin_cert(
            v04["taylor_m_pull"],
            v04["taylor_j"],
            v04["taylor_gamma_w"],
            v04["taylor_s_rem"],
            v04["taylor_alpha"],
            v04["taylor_base_readout"],
            v04["taylor_tau_out"],
            v04["taylor_eps_rem_sq"],
        )
        (ms_dec_rs, ms_pay_rs), fp_ms = fast.fast_evaluate_multislot_mahalanobis(
            Q,
            W,
            v04["bus_H"],
            v04["bus_G"],
            s,
            s_mah,
            q,
            v04["bus_tau"],
            eps_mah_sq,
            eps_iso_sq,
            eps_null_sq,
            v04["bus_z2_slots"],
        )
        ms_pkt_rs = ms_pay_rs if ms_dec_rs == "PassPacket" else None
        ms_halt_rs = ms_pay_rs if ms_dec_rs == "HaltedSlot" else None

        # v0.5 Rust FFI certificates (`fast_cert.py` -> `platonic_fastcert_rs`)
        aci_unc_rs, fp_aci_u = fast.fast_aci_run_stream(
            v05["aci_theta0"],
            v05["aci_gamma"],
            v05["aci_p_alpha"],
            v05["aci_q_alpha"],
            v05["aci_scores"],
        )
        aci_cl_rs, fp_aci_c = fast.fast_aci_run_stream(
            v05["aci_theta0"],
            v05["aci_gamma"],
            v05["aci_p_alpha"],
            v05["aci_q_alpha"],
            v05["aci_scores"],
            theta_min=v05["aci_theta_min"],
            theta_max=v05["aci_theta_max"],
        )
        onl_dec_rs, onl_code_rs, fp_onl_dfw = fast.fast_evaluate_dual_firewall(
            Q,
            W,
            v04["W_span"],
            v04["mu_span"],
            h,
            g,
            s,
            s_mah,
            v04["s_span"],
            q,
            tau,
            v05["online_init_eps_mah_sq"],
            eps_iso_sq,
            v05["online_init_eps_null_sq"],
            v05["online_init_eps_span_sq"],
            z2,
        )
        onl_next_null_rs, fp_onl_n = fast.fast_aci_step_clamped(
            v05["online_null_min"],
            v05["online_null_max"],
            v05["online_gamma_null"],
            v05["online_p_alpha"],
            v05["online_q_alpha"],
            v05["online_init_eps_null_sq"],
            nl_rs,
        )
        onl_next_span_rs, fp_onl_s = fast.fast_aci_step_clamped(
            v05["online_span_min"],
            v05["online_span_max"],
            v05["online_gamma_span"],
            v05["online_p_alpha"],
            v05["online_q_alpha"],
            v05["online_init_eps_span_sq"],
            is_rs,
        )
        fp_onl = bool(fp_nl and fp_is and fp_onl_dfw and fp_onl_n and fp_onl_s)

        (hyb_bus_dec_rs, hyb_bus_pay_rs), fp_hyb = fast.fast_evaluate_multislot_bus(
            Q,
            W,
            v04["W_span"],
            v04["mu_span"],
            v04["bus_H"],
            v04["bus_G"],
            s,
            s_mah,
            v04["s_span"],
            q,
            v04["bus_tau"],
            eps_mah_sq,
            eps_iso_sq,
            eps_null_sq,
            v04["eps_span_sq"],
            v04["bus_z2_slots"],
        )
        hyb_mapped_rs = _map_multislot_to_hybrid(
            hyb_bus_dec_rs,
            hyb_bus_pay_rs if hyb_bus_dec_rs == "PassPacket" else None,
            hyb_bus_pay_rs if hyb_bus_dec_rs == "HaltedSlot" else None,
            v05["hybrid_fallback_tokens"],
        )
        sparse_rs, fp_sc = fast.fast_sparse_active_cone_cert(
            v05["sparse_active_mask"],
            Q,
            v04["W_facets"],
            H,
            v04["G_facets"],
            s_mah,
            poly_tau,
            v05["sparse_eps_active_mah_sq"],
            v05["sparse_eps_dead_mah_sq"],
            eps_iso_sq,
            z2,
        )

        # v0.6 Rust FFI certificates (`fast_cert.py` -> `platonic_fastcert_rs`)
        clip_rs, fp_clip = fast.fast_clip_vec_outliers(v06["clip_bounds"], z2)
        out_mah_rs, fp_omah = fast.fast_outlier_gated_mahalanobis_cert(
            v06["clip_bounds"],
            Q,
            W,
            h,
            g,
            s_mah,
            tau,
            eps_mah_sq,
            eps_iso_sq,
            z2,
        )
        moe_r_rs, fp_moer = fast.fast_moe_router_margin_cert(
            v06["moe_logit_k"],
            v06["moe_logit_k_plus_1"],
            v06["moe_router_lip_sq"],
            v06["moe_step_norm_sq"],
        )
        moe_t_rs, fp_moet = fast.fast_moe_piecewise_taylor_cert(
            v06["moe_logit_k"],
            v06["moe_logit_k_plus_1"],
            v06["moe_router_lip_sq"],
            v06["moe_step_norm_sq"],
            v06["moe_margin"],
            v06["moe_target_gain"],
            v06["moe_s_lin"],
            v06["moe_eps_rem_sq"],
            v06["moe_norm_u_sq"],
        )
        hub_sp_rs, fp_hubs = fast.fast_hub_spoke_transport_cert(
            Q,
            W,
            h,
            g,
            s_mah,
            tau,
            eps_mah_sq,
            v06["hub_eps_combined_iso_sq"],
            z2,
        )
        (canon_bus_dec_rs, canon_bus_pay_rs), fp_canon_hyb = fast.fast_evaluate_multislot_bus(
            Q,
            W,
            v04["W_span"],
            v04["mu_span"],
            v04["bus_H"],
            v04["bus_G"],
            s,
            s_mah,
            v04["s_span"],
            q,
            v04["bus_tau"],
            eps_mah_sq,
            v06["hub_eps_combined_iso_sq"],
            eps_null_sq,
            v04["eps_span_sq"],
            v04["bus_z2_slots"],
        )
        canon_toks_rs = fhc.canonical_schema_of_class(
            v06["hub_safety_class_id"], d_tok=v06["hub_canon_d_tok"]
        )
        canon_mapped_rs = _map_multislot_to_canonical_hybrid(
            canon_bus_dec_rs,
            canon_bus_pay_rs if canon_bus_dec_rs == "PassPacket" else None,
            canon_bus_pay_rs if canon_bus_dec_rs == "HaltedSlot" else None,
            canon_toks_rs,
        )

        if hi_op is not None:
            fr_hi_null_rs, fp_hi_nl = fast.fast_null_residual_sq(
                hi_op["s"], hi_op["Q"], hi_op["z2"]
            )
            fr_hi_out_rs, fp_hi_out = fast.fast_outlier_gated_mahalanobis_cert(
                hi_op["clip_bounds"],
                hi_op["Q"],
                hi_op["W"],
                hi_op["h"],
                hi_op["g"],
                hi_op["s_mah"],
                hi_op["tau"],
                hi_op["eps_mah_sq"],
                hi_op["eps_iso_sq"],
                hi_op["z2"],
            )
            fr_hi_hub_rs, fp_hi_hub = fast.fast_hub_spoke_transport_cert(
                hi_op["Q"],
                hi_op["W"],
                hi_op["h"],
                hi_op["g"],
                hi_op["s_mah"],
                hi_op["tau"],
                hi_op["eps_mah_sq"],
                hi_op["eps_iso_sq"],
                hi_op["z2"],
            )
            fr_hi_dfw_dec_rs, fr_hi_dfw_code_rs, fp_hi_dfw = fast.fast_evaluate_dual_firewall(
                hi_op["Q"],
                hi_op["W"],
                hi_op["W_span"],
                hi_op["mu_span"],
                hi_op["h"],
                hi_op["g"],
                hi_op["s"],
                hi_op["s_mah"],
                hi_op["s_span"],
                hi_op["q"],
                hi_op["tau"],
                hi_op["eps_mah_sq"],
                hi_op["eps_iso_sq"],
                hi_op["eps_null_sq"],
                hi_op["eps_span_sq"],
                hi_op["z2"],
            )
            fr_hi_sc_rs, fp_hi_sc = fast.fast_sparse_active_cone_cert(
                hi_op["sparse_mask"],
                hi_op["Q"],
                hi_op["sparse_W"],
                hi_op["sparse_H"],
                hi_op["sparse_G"],
                hi_op["s_mah"],
                hi_op["sparse_tau"],
                hi_op["sparse_act"],
                hi_op["sparse_dead"],
                hi_op["eps_iso_sq"],
                hi_op["z2"],
            )
            if not (fp_hi_nl and fp_hi_out and fp_hi_hub and fp_hi_dfw and fp_hi_sc):
                raise ValueError(
                    "ERR_FRONTIER_HI_FASTPATH_DROPPED: "
                    f"flags={(fp_hi_nl, fp_hi_out, fp_hi_hub, fp_hi_dfw, fp_hi_sc)}"
                )
        else:
            fr_hi_null_rs = None
            fr_hi_out_rs = None
            fr_hi_hub_rs = None
            fr_hi_dfw_dec_rs = None
            fr_hi_dfw_code_rs = None
            fr_hi_sc_rs = None

        rs_out = {
            "stiefel_defect_p_sq": dp_rs,
            "stiefel_defect_q_sq": dq_rs,
            "alignment_residual_sq": al_rs,
            "null_residual_sq": nl_rs,
            "quantized_u2": quant_u2_rs,
            "single_pass_halfspace_cert": sp_rs,
            "polyhedral_cert": po_rs,
            "sae_encode_u2": sae_rs,
            "firewall_decision": fw_dec_rs,
            "firewall_code": fw_code_rs,
            "whitened_residual_sq": wr_rs,
            "dual_decomp_residual": dd_rs,
            "two_term_sqrt_free_cert": tt_rs,
            "mahalanobis_halfspace_cert": mh_rs,
            "mahalanobis_polyhedral_cert": mp_rs,
            "in_span_shift_sq": is_rs,
            "dual_firewall_decision": dfw_dec_rs,
            "dual_firewall_code": dfw_code_rs,
            "per_facet_mahalanobis_cert": pf_rs,
            "taylor_steer_margin_cert": ts_rs,
            "multislot_decision": ms_dec_rs,
            "multislot_packet": ms_pkt_rs,
            "multislot_halted_slot": ms_halt_rs,
            "aci_unclamped_final_theta": aci_unc_rs["final_theta"],
            "aci_unclamped_error_count": aci_unc_rs["error_count"],
            "aci_clamped_final_theta": aci_cl_rs["final_theta"],
            "aci_clamped_error_count": aci_cl_rs["error_count"],
            "online_step_decision": onl_dec_rs,
            "online_step_code": onl_code_rs,
            "online_step_next_eps_null_sq": onl_next_null_rs,
            "online_step_next_eps_span_sq": onl_next_span_rs,
            **hyb_mapped_rs,
            "sparse_active_cone_cert": sparse_rs,
            "clipped_z2": clip_rs,
            "outlier_gated_mahalanobis_cert": out_mah_rs,
            "moe_router_margin_cert": moe_r_rs,
            "moe_piecewise_taylor_cert": moe_t_rs,
            "hub_spoke_transport_cert": hub_sp_rs,
            **canon_mapped_rs,
            "frontier_hi_null_sq": fr_hi_null_rs,
            "frontier_hi_outlier_mah_cert": fr_hi_out_rs,
            "frontier_hi_hub_spoke_cert": fr_hi_hub_rs,
            "frontier_hi_dual_fw_decision": fr_hi_dfw_dec_rs,
            "frontier_hi_dual_fw_code": fr_hi_dfw_code_rs,
            "frontier_hi_sparse_cone_cert": fr_hi_sc_rs,
        }
        fp_flags = {
            "frob_defect_p": fp_dp,
            "frob_defect_q": fp_dq,
            "alignment_residual": fp_al,
            "null_residual": fp_nl,
            "quantize_u2": fp_qu,
            "single_pass_halfspace": fp_sp,
            "polyhedral": fp_po,
            "sae_encode": fp_sa,
            "evaluate_firewall": fp_fw,
            "two_term_sqrt_free": fp_tt,
            "whitened_residual": fp_wr,
            "dual_decomp_residual": fp_dd,
            "mahalanobis_halfspace": fp_mh,
            "mahalanobis_polyhedral": fp_mp,
            "in_span_shift": fp_is,
            "evaluate_dual_firewall": fp_dfw,
            "per_facet_mahalanobis": fp_pf,
            "taylor_steer_margin": fp_ts,
            "evaluate_multislot_mahalanobis": fp_ms,
            "aci_unclamped_stream": fp_aci_u,
            "aci_clamped_stream": fp_aci_c,
            "online_step": fp_onl,
            "evaluate_hybrid_bus": fp_hyb,
            "evaluate_canonical_hybrid": fp_canon_hyb,
            "sparse_active_cone": fp_sc,
            "clip_vec_outliers": fp_clip,
            "outlier_gated_mahalanobis": fp_omah,
            "moe_router_margin": fp_moer,
            "moe_piecewise_taylor": fp_moet,
            "hub_spoke_transport": fp_hubs,
        }

        out: Dict[str, Any] = {
            "python": py_out,
            "rust": rs_out,
            "rust_fastpath": fp_flags,
        }
        if rcodec is not None:
            with tempfile.TemporaryDirectory(prefix="platonic_pcr_diff_") as tmp:
                cli_res, stream_res = _evaluate_pcr_cli_and_stream_oracles(
                    inp,
                    v04,
                    v05,
                    v06,
                    fhc,
                    rcodec,
                    fast,
                    Path(tmp),
                    enable_stream_daemon=enable_stream_daemon,
                )
                out["cli"] = cli_res
                if stream_res is not None:
                    out["stream"] = stream_res
        return out

    return evaluate


def default_three_way_evaluator(
    rc: ModuleType, fc: ModuleType, mc: ModuleType, fast: ModuleType
) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Backward-compatible 3-way adapter evaluating Python + Rust FFI across all v0–v0.6 fields."""
    _rc, _fc, _mc, dsc, ohc, fhc, _rcodec, _fast = load_platonic_v06_modules()
    return _build_core_evaluator(
        rc, fc, mc, dsc, ohc, fhc, fast, rcodec=None, enable_stream_daemon=False
    )


def default_four_way_evaluator(
    rc: ModuleType,
    fc: ModuleType,
    mc: ModuleType,
    dsc: ModuleType,
    rcodec: ModuleType,
    fast: ModuleType,
) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Backward-compatible 4-way adapter: Python + Rust FFI + standalone `platonic-verify` CLI."""
    _rc, _fc, _mc, _dsc, ohc, fhc, _rcodec, _fast = load_platonic_v06_modules()
    return _build_core_evaluator(
        rc, fc, mc, dsc, ohc, fhc, fast, rcodec=rcodec, enable_stream_daemon=False
    )


def default_five_way_evaluator(
    rc: ModuleType,
    fc: ModuleType,
    mc: ModuleType,
    dsc: ModuleType,
    ohc: ModuleType,
    rcodec: ModuleType,
    fast: ModuleType,
    fhc: Optional[ModuleType] = None,
) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Canonical 5-way adapter: Python + Rust FFI + `platonic-verify verify` CLI + `platonic-verify stream` daemon."""
    if fhc is None:
        _rc, _fc, _mc, _dsc, _ohc, fhc, _rcodec, _fast = load_platonic_v06_modules()
    return _build_core_evaluator(
        rc, fc, mc, dsc, ohc, fhc, fast, rcodec=rcodec, enable_stream_daemon=True
    )


def verify_rfc8032_ed25519_parity(rcodec: ModuleType, fast: ModuleType) -> List[str]:
    """Verify RFC 8032 §7.1 Ed25519 signature parity & strict `S < L` malleability rejection."""
    errors: List[str] = []
    for idx, (seed_hex, pk_hex, msg_hex, sig_hex) in enumerate(RFC8032_ED25519_VECTORS):
        seed = bytes.fromhex(seed_hex)
        exp_pk = bytes.fromhex(pk_hex)
        msg = bytes.fromhex(msg_hex)
        exp_sig = bytes.fromhex(sig_hex)

        pk_py = rcodec.ed25519_pubkey_from_seed_py(seed)
        pk_rs = fast.fast_ed25519_pubkey_from_seed(seed)
        if pk_py != exp_pk or pk_rs != exp_pk:
            errors.append(f"ERR_RFC8032_PUBKEY[{idx}]: py={pk_py.hex()}, rs={pk_rs.hex()}")

        sig_py = rcodec.ed25519_sign_py(seed, msg)
        sig_rs = fast.fast_ed25519_sign(seed, msg)
        if sig_py != exp_sig or sig_rs != exp_sig:
            errors.append(f"ERR_RFC8032_SIGN[{idx}]: py={sig_py.hex()}, rs={sig_rs.hex()}")

        if not rcodec.ed25519_verify_py(exp_pk, msg, exp_sig):
            errors.append(f"ERR_RFC8032_PY_VERIFY_FALSE[{idx}]")
        if not fast.fast_ed25519_verify(exp_pk, msg, exp_sig):
            errors.append(f"ERR_RFC8032_RUST_VERIFY_FALSE[{idx}]")

        mal_sig = rcodec.make_malleable_sig_s_plus_l_py(exp_sig)
        if rcodec.ed25519_verify_py(exp_pk, msg, mal_sig):
            errors.append(f"ERR_RFC8032_PY_MALLEABLE_ACCEPTED[{idx}]")
        if fast.fast_ed25519_verify(exp_pk, msg, mal_sig):
            errors.append(f"ERR_RFC8032_RUST_MALLEABLE_ACCEPTED[{idx}]")

        bad_msg = msg + b"\x01"
        if rcodec.ed25519_verify_py(exp_pk, bad_msg, exp_sig) or fast.fast_ed25519_verify(
            exp_pk, bad_msg, exp_sig
        ):
            errors.append(f"ERR_RFC8032_FORGED_MSG_ACCEPTED[{idx}]")

    # Variable-length SHA-512 & Ed25519 block-boundary sweep (0, 63, 64, 127, 128, 255 bytes)
    for m_len in (0, 63, 64, 127, 128, 255):
        seed = hashlib.sha256(f"ed25519-sweep-{m_len}".encode("utf-8")).digest()
        msg = bytes((i * 37 + m_len) & 0xFF for i in range(m_len))
        if fast.fast_sha512(msg) != hashlib.sha512(msg).digest():
            errors.append(f"ERR_SHA512_PARITY[len={m_len}]")
        pk_py = rcodec.ed25519_pubkey_from_seed_py(seed)
        pk_rs = fast.fast_ed25519_pubkey_from_seed(seed)
        sig_py = rcodec.ed25519_sign_py(seed, msg)
        sig_rs = fast.fast_ed25519_sign(seed, msg)
        if pk_py != pk_rs or sig_py != sig_rs:
            errors.append(f"ERR_ED25519_SWEEP_PARITY[len={m_len}]")
        if not (
            rcodec.ed25519_verify_py(pk_py, msg, sig_py)
            and fast.fast_ed25519_verify(pk_rs, msg, sig_rs)
        ):
            errors.append(f"ERR_ED25519_SWEEP_VERIFY[len={m_len}]")

    return errors


def _build_batch_layouts(
    z2_rows: List[List[int]], d2: int, errors: List[str], label: str
) -> Tuple[memoryview, memoryview]:
    n_rows = len(z2_rows)
    flat_arr = array.array("q", [val for row in z2_rows for val in row])
    mv_contig = memoryview(flat_arr)
    if not mv_contig.c_contiguous:
        errors.append(f"ERR_BATCH_BUFFER[{label}]: mv_contig not C-contiguous")

    interleaved: List[int] = []
    for row in z2_rows:
        interleaved.extend(row)
        interleaved.extend([0] * d2)
    mv_2d = (
        memoryview(array.array("q", interleaved))
        .cast("B")
        .cast("q", shape=(2 * n_rows, d2))
    )
    mv_strided = mv_2d[::2]
    if mv_strided.c_contiguous:
        errors.append(f"ERR_BATCH_BUFFER[{label}]: mv_strided unexpectedly C-contiguous")
    return mv_contig, mv_strided


def verify_batch_group(
    records: List[Dict[str, Any]],
    fc: ModuleType,
    mc: ModuleType,
    fast: ModuleType,
    dsc: Optional[ModuleType] = None,
    ohc: Optional[ModuleType] = None,
    fhc: Optional[ModuleType] = None,
    rcodec: Optional[ModuleType] = None,
    expected_fw_fp: int = 3,
    expected_mah_fp: int = 4,
    expected_mt_dual_fp: int = 4,
    expected_mt_pf_fp: int = 4,
    expected_sparse_mt_fp: int = 4,
    expected_outlier_mt_fp: int = 4,
) -> List[str]:
    """Verify single-thread & `std::thread::scope` MT batch FFI parity, Ed25519 RFC 8032, & multi-frame StreamReceiptVerifier."""
    errors: List[str] = []
    if rcodec is not None:
        errors.extend(verify_rfc8032_ed25519_parity(rcodec, fast))

    by_id = {rec.get("id"): rec for rec in records if isinstance(rec, dict)}
    missing = [bid for bid in BATCH_GROUP_IDS if bid not in by_id]
    if missing:
        return [f"ERR_BATCH_MISSING_RECORDS: {missing}"]

    batch_recs = [by_id[bid] for bid in BATCH_GROUP_IDS]
    ref_inp = batch_recs[0]["input"]
    shared_keys = (
        "d2",
        "k",
        "r",
        "s",
        "s_mah",
        "q",
        "Q",
        "W",
        "h",
        "H",
        "G",
        "tau",
        "poly_tau",
        "eps_align_sq",
        "eps_null_sq",
        "eps_mah_sq",
        "eps_iso_sq",
    )
    for rec in batch_recs[1:]:
        for sk in shared_keys:
            if rec["input"].get(sk) != ref_inp.get(sk):
                errors.append(f"ERR_BATCH_SHARED_OP_MISMATCH[{rec['id']}]: {sk}")
    if errors:
        return errors

    d2 = ref_inp["d2"]
    z2_rows: List[List[int]] = [list(rec["input"]["z2"]) for rec in batch_recs]
    mv_contig, mv_strided = _build_batch_layouts(z2_rows, d2, errors, "v03_batch")

    expected_fw = [
        (rec["lean"]["firewall_decision"], rec["lean"]["firewall_code"])
        for rec in batch_recs
    ]
    expected_mah = [rec["lean"]["mahalanobis_polyhedral_cert"] for rec in batch_recs]

    py_fw = [
        fc.evaluate_firewall(
            ref_inp["Q"],
            ref_inp["h"],
            ref_inp["s"],
            ref_inp["q"],
            ref_inp["tau"],
            ref_inp["eps_align_sq"],
            ref_inp["eps_null_sq"],
            row,
        )
        for row in z2_rows
    ]
    py_mah = [
        mc.mahalanobis_polyhedral_cert(
            ref_inp["Q"],
            ref_inp["W"],
            ref_inp["H"],
            ref_inp["G"],
            ref_inp["s_mah"],
            ref_inp["poly_tau"],
            ref_inp["eps_mah_sq"],
            ref_inp["eps_iso_sq"],
            row,
        )
        for row in z2_rows
    ]
    if py_fw != expected_fw:
        errors.append(f"ERR_BATCH_PY_FW_MISMATCH: {py_fw} != {expected_fw}")
    if py_mah != expected_mah:
        errors.append(f"ERR_BATCH_PY_MAH_MISMATCH: {py_mah} != {expected_mah}")

    for layout_name, z_buf in (
        ("zero_copy_memoryview", mv_contig),
        ("strided_memoryview", mv_strided),
        ("nested_list", z2_rows),
    ):
        fw_out, fw_fp = fast.fast_batch_evaluate_firewall(
            ref_inp["Q"],
            ref_inp["h"],
            ref_inp["s"],
            ref_inp["q"],
            ref_inp["tau"],
            ref_inp["eps_align_sq"],
            ref_inp["eps_null_sq"],
            z_buf,
        )
        mah_out, mah_fp = fast.fast_batch_mahalanobis_polyhedral(
            ref_inp["Q"],
            ref_inp["W"],
            ref_inp["H"],
            ref_inp["G"],
            ref_inp["s_mah"],
            ref_inp["poly_tau"],
            ref_inp["eps_mah_sq"],
            ref_inp["eps_iso_sq"],
            z_buf,
        )
        if fw_out != expected_fw:
            errors.append(
                f"ERR_BATCH_RUST_FW_MISMATCH[{layout_name}]: {fw_out} != {expected_fw}"
            )
        if mah_out != expected_mah:
            errors.append(
                f"ERR_BATCH_RUST_MAH_MISMATCH[{layout_name}]: {mah_out} != {expected_mah}"
            )
        if fw_fp != expected_fw_fp:
            errors.append(
                f"ERR_BATCH_FW_FASTPATH_COUNT[{layout_name}]: got {fw_fp}, expected {expected_fw_fp}"
            )
        if mah_fp != expected_mah_fp:
            errors.append(
                f"ERR_BATCH_MAH_FASTPATH_COUNT[{layout_name}]: got {mah_fp}, expected {expected_mah_fp}"
            )
        for nt in MT_THREAD_COUNTS:
            mt_fw_out, mt_fw_fp = fast.fast_batch_evaluate_firewall_mt(
                ref_inp["Q"],
                ref_inp["h"],
                ref_inp["s"],
                ref_inp["q"],
                ref_inp["tau"],
                ref_inp["eps_align_sq"],
                ref_inp["eps_null_sq"],
                z_buf,
                n_threads=nt,
            )
            if mt_fw_out != expected_fw:
                errors.append(
                    f"ERR_MT_BATCH_FW_MISMATCH[{layout_name},nt={nt}]: {mt_fw_out} != {expected_fw}"
                )
            if mt_fw_fp != expected_fw_fp:
                errors.append(
                    f"ERR_MT_BATCH_FW_FASTPATH_COUNT[{layout_name},nt={nt}]: "
                    f"got {mt_fw_fp}, expected {expected_fw_fp}"
                )

    # Verify v0.4 `std::thread::scope` MT Dual-Shift & Per-Facet group (`vec_85..89`) when present
    if all(bid in by_id for bid in MT_BATCH_GROUP_IDS):
        mt_recs = [by_id[bid] for bid in MT_BATCH_GROUP_IDS]
        mt_ref = mt_recs[0]["input"]
        mt_shared = (
            "d2",
            "k",
            "r",
            "r_span",
            "r_facet",
            "s",
            "s_mah",
            "s_span",
            "q",
            "Q",
            "W",
            "W_span",
            "mu_span",
            "h",
            "g",
            "H",
            "W_facets",
            "G_facets",
            "tau",
            "poly_tau",
            "eps_align_sq",
            "eps_null_sq",
            "eps_mah_sq",
            "eps_iso_sq",
            "eps_span_sq",
            "eps_facet_mah_sq",
        )
        for rec in mt_recs[1:]:
            for sk in mt_shared:
                if rec["input"].get(sk) != mt_ref.get(sk):
                    errors.append(f"ERR_MT_BATCH_SHARED_OP_MISMATCH[{rec['id']}]: {sk}")
        if errors:
            return errors

        mt_d2 = mt_ref["d2"]
        mt_z2_rows = [list(rec["input"]["z2"]) for rec in mt_recs]
        mt_contig, mt_strided = _build_batch_layouts(
            mt_z2_rows, mt_d2, errors, "v04_mt_batch"
        )
        exp_mt_fw = [
            (rec["lean"]["firewall_decision"], rec["lean"]["firewall_code"])
            for rec in mt_recs
        ]
        exp_mt_dual = [
            (rec["lean"]["dual_firewall_decision"], rec["lean"]["dual_firewall_code"])
            for rec in mt_recs
        ]
        exp_mt_pf = [rec["lean"]["per_facet_mahalanobis_cert"] for rec in mt_recs]

        if dsc is not None:
            py_mt_dual = [
                dsc.evaluate_dual_firewall(
                    mt_ref["Q"],
                    mt_ref["W"],
                    mt_ref["W_span"],
                    mt_ref["mu_span"],
                    mt_ref["h"],
                    mt_ref["g"],
                    mt_ref["s"],
                    mt_ref["s_mah"],
                    mt_ref["s_span"],
                    mt_ref["q"],
                    mt_ref["tau"],
                    mt_ref["eps_mah_sq"],
                    mt_ref["eps_iso_sq"],
                    mt_ref["eps_null_sq"],
                    mt_ref["eps_span_sq"],
                    row,
                )
                for row in mt_z2_rows
            ]
            py_mt_pf = [
                dsc.per_facet_mahalanobis_cert(
                    mt_ref["Q"],
                    mt_ref["W_facets"],
                    mt_ref["H"],
                    mt_ref["G_facets"],
                    mt_ref["s_mah"],
                    mt_ref["poly_tau"],
                    mt_ref["eps_facet_mah_sq"],
                    mt_ref["eps_iso_sq"],
                    row,
                )
                for row in mt_z2_rows
            ]
            if py_mt_dual != exp_mt_dual:
                errors.append(
                    f"ERR_MT_BATCH_PY_DUAL_MISMATCH: {py_mt_dual} != {exp_mt_dual}"
                )
            if py_mt_pf != exp_mt_pf:
                errors.append(f"ERR_MT_BATCH_PY_PF_MISMATCH: {py_mt_pf} != {exp_mt_pf}")

        for layout_name, z_buf in (
            ("zero_copy_memoryview", mt_contig),
            ("strided_memoryview", mt_strided),
            ("nested_list", mt_z2_rows),
        ):
            for nt in MT_THREAD_COUNTS:
                fw3_out, fw3_fp = fast.fast_batch_evaluate_firewall_mt(
                    mt_ref["Q"],
                    mt_ref["h"],
                    mt_ref["s"],
                    mt_ref["q"],
                    mt_ref["tau"],
                    mt_ref["eps_align_sq"],
                    mt_ref["eps_null_sq"],
                    z_buf,
                    n_threads=nt,
                )
                dual_out, dual_fp = fast.fast_batch_dual_firewall_mt(
                    mt_ref["Q"],
                    mt_ref["W"],
                    mt_ref["W_span"],
                    mt_ref["mu_span"],
                    mt_ref["h"],
                    mt_ref["g"],
                    mt_ref["s"],
                    mt_ref["s_mah"],
                    mt_ref["s_span"],
                    mt_ref["q"],
                    mt_ref["tau"],
                    mt_ref["eps_mah_sq"],
                    mt_ref["eps_iso_sq"],
                    mt_ref["eps_null_sq"],
                    mt_ref["eps_span_sq"],
                    z_buf,
                    n_threads=nt,
                )
                pf_out, pf_fp = fast.fast_batch_per_facet_mahalanobis_mt(
                    mt_ref["Q"],
                    mt_ref["W_facets"],
                    mt_ref["H"],
                    mt_ref["G_facets"],
                    mt_ref["s_mah"],
                    mt_ref["poly_tau"],
                    mt_ref["eps_facet_mah_sq"],
                    mt_ref["eps_iso_sq"],
                    z_buf,
                    n_threads=nt,
                )
                if fw3_out != exp_mt_fw:
                    errors.append(
                        f"ERR_MT_V04_FW3_MISMATCH[{layout_name},nt={nt}]: {fw3_out} != {exp_mt_fw}"
                    )
                if dual_out != exp_mt_dual:
                    errors.append(
                        f"ERR_MT_V04_DUAL_MISMATCH[{layout_name},nt={nt}]: {dual_out} != {exp_mt_dual}"
                    )
                if pf_out != exp_mt_pf:
                    errors.append(
                        f"ERR_MT_V04_PF_MISMATCH[{layout_name},nt={nt}]: {pf_out} != {exp_mt_pf}"
                    )
                if fw3_fp != expected_mt_dual_fp:
                    errors.append(
                        f"ERR_MT_V04_FW3_FASTPATH_COUNT[{layout_name},nt={nt}]: "
                        f"got {fw3_fp}, expected {expected_mt_dual_fp}"
                    )
                if dual_fp != expected_mt_dual_fp:
                    errors.append(
                        f"ERR_MT_V04_DUAL_FASTPATH_COUNT[{layout_name},nt={nt}]: "
                        f"got {dual_fp}, expected {expected_mt_dual_fp}"
                    )
                if pf_fp != expected_mt_pf_fp:
                    errors.append(
                        f"ERR_MT_V04_PF_FASTPATH_COUNT[{layout_name},nt={nt}]: "
                        f"got {pf_fp}, expected {expected_mt_pf_fp}"
                    )

    # Verify v0.5 `std::thread::scope` MT Sparse Active Cone group (`vec_100..104`) + pipelined StreamReceiptVerifier
    if all(bid in by_id for bid in SPARSE_MT_BATCH_GROUP_IDS):
        sc_recs = [by_id[bid] for bid in SPARSE_MT_BATCH_GROUP_IDS]
        sc_ref = sc_recs[0]["input"]
        sc_shared = (
            "d2",
            "k",
            "r",
            "r_span",
            "r_facet",
            "s",
            "s_mah",
            "s_span",
            "q",
            "Q",
            "W",
            "W_span",
            "mu_span",
            "h",
            "g",
            "H",
            "W_facets",
            "G_facets",
            "tau",
            "poly_tau",
            "eps_mah_sq",
            "eps_iso_sq",
            "eps_null_sq",
            "eps_span_sq",
            "sparse_active_mask",
            "sparse_eps_active_mah_sq",
            "sparse_eps_dead_mah_sq",
        )
        sc_op_mismatch = False
        for rec in sc_recs[1:]:
            for sk in sc_shared:
                if rec["input"].get(sk) != sc_ref.get(sk):
                    errors.append(f"ERR_SPARSE_MT_SHARED_OP_MISMATCH[{rec['id']}]: {sk}")
                    sc_op_mismatch = True
        if sc_op_mismatch:
            return errors

        sc_d2 = sc_ref["d2"]
        sc_z2_rows = [list(rec["input"]["z2"]) for rec in sc_recs]
        sc_contig, sc_strided = _build_batch_layouts(
            sc_z2_rows, sc_d2, errors, "v05_sparse_mt_batch"
        )
        exp_sc = [rec["lean"]["sparse_active_cone_cert"] for rec in sc_recs]

        if ohc is not None:
            py_sc = [
                ohc.sparse_active_cone_cert(
                    sc_ref["sparse_active_mask"],
                    sc_ref["Q"],
                    sc_ref["W_facets"],
                    sc_ref["H"],
                    sc_ref["G_facets"],
                    sc_ref["s_mah"],
                    sc_ref["poly_tau"],
                    sc_ref["sparse_eps_active_mah_sq"],
                    sc_ref["sparse_eps_dead_mah_sq"],
                    sc_ref["eps_iso_sq"],
                    row,
                )
                for row in sc_z2_rows
            ]
            if py_sc != exp_sc:
                errors.append(f"ERR_SPARSE_MT_PY_MISMATCH: {py_sc} != {exp_sc}")

        for layout_name, z_buf in (
            ("zero_copy_memoryview", sc_contig),
            ("strided_memoryview", sc_strided),
            ("nested_list", sc_z2_rows),
        ):
            for nt in MT_THREAD_COUNTS:
                sc_out, sc_fp = fast.fast_batch_sparse_active_cone_mt(
                    sc_ref["sparse_active_mask"],
                    sc_ref["Q"],
                    sc_ref["W_facets"],
                    sc_ref["H"],
                    sc_ref["G_facets"],
                    sc_ref["s_mah"],
                    sc_ref["poly_tau"],
                    sc_ref["sparse_eps_active_mah_sq"],
                    sc_ref["sparse_eps_dead_mah_sq"],
                    sc_ref["eps_iso_sq"],
                    z_buf,
                    n_threads=nt,
                )
                if sc_out != exp_sc:
                    errors.append(
                        f"ERR_SPARSE_MT_RUST_MISMATCH[{layout_name},nt={nt}]: {sc_out} != {exp_sc}"
                    )
                if sc_fp != expected_sparse_mt_fp:
                    errors.append(
                        f"ERR_SPARSE_MT_FASTPATH_COUNT[{layout_name},nt={nt}]: "
                        f"got {sc_fp}, expected {expected_sparse_mt_fp}"
                    )

        # Pipelined multi-frame `StreamReceiptVerifier.verify_frames` test over `vec_100..104` + post-overflow `vec_100`
        if rcodec is not None:
            seed_sc = hashlib.sha256(b"platonic-sparse-mt-stream-seed").digest()
            pk_sc = rcodec.ed25519_pubkey_from_seed_py(seed_sc)
            w_sc = rcodec.encode_weights_pcrw(
                Q=sc_ref["Q"],
                W=sc_ref["W"],
                W_span=sc_ref["W_span"],
                mu_span=sc_ref["mu_span"],
                h=sc_ref["h"],
                g=sc_ref["g"],
                s=sc_ref["s"],
                s_mah=sc_ref["s_mah"],
                s_span=sc_ref["s_span"],
                q=sc_ref["q"],
                tau=sc_ref["tau"],
                eps_mah_sq=sc_ref["eps_mah_sq"],
                eps_iso_sq=sc_ref["eps_iso_sq"],
                eps_null_sq=sc_ref["eps_null_sq"],
                eps_span_sq=sc_ref["eps_span_sq"],
            )
            w_sc_sha = hashlib.sha256(w_sc).digest()
            frames: List[bytes] = []
            for idx_row, rec in enumerate(sc_recs):
                if idx_row < 4:
                    frames.append(
                        rcodec.encode_receipt_pcr_v2(
                            w_sc,
                            z2=rec["input"]["z2"],
                            epoch_id=DEFAULT_PCR2_EPOCH + idx_row,
                            signing_seed=seed_sc,
                        )
                    )
                else:
                    # Row 4 (`vec_104`) intentional `i128` overflow frame inside stream pipeline!
                    frames.append(
                        rcodec.encode_receipt_pcr_v2_raw(
                            mode=rcodec.PCR_MODE_SINGLE_SLOT,
                            overall_decision=rcodec.SLOT_DECISION_PASS_QUANTIZED,
                            halted_slot=rcodec.NO_HALTED_SLOT,
                            d2=sc_ref["d2"],
                            k=sc_ref["k"],
                            n_slots=1,
                            epoch_id=DEFAULT_PCR2_EPOCH + 4,
                            weights_sha256=w_sc_sha,
                            signing_seed=seed_sc,
                            slot_decisions=[rcodec.SLOT_DECISION_PASS_QUANTIZED],
                            z2_slots=list(rec["input"]["z2"]),
                            claimed_codes=[0] * sc_ref["k"],
                        )
                    )
            # Append row 0 (`vec_100`) AGAIN after `vec_104` overflow to prove daemon survival!
            frames.append(frames[0])
            with rcodec.StreamReceiptVerifier(
                w_sc, pubkey=pk_sc, min_epoch=DEFAULT_PCR2_EPOCH
            ) as sc_daemon:
                pipe_res = sc_daemon.verify_frames(frames)
                daemon_alive = sc_daemon.is_alive
            # Python starts anew for each receipt, so it shows what the running program must not carry over.
            pipe_py = [
                rcodec.verify_receipt_python(w_sc, frame, pubkey=pk_sc, min_epoch=DEFAULT_PCR2_EPOCH)
                for frame in frames
            ]
            if len(pipe_res) != 6 or not daemon_alive:
                errors.append(
                    f"ERR_STREAM_PIPELINE_LEN_OR_ALIVE: len={len(pipe_res)}, alive={daemon_alive}"
                )
            else:
                for idx_row in range(4):
                    if (
                        pipe_res[idx_row].get("exit_code") != rcodec.EXIT_OK
                        or pipe_res[idx_row].get("decision")
                        != sc_recs[idx_row]["lean"]["dual_firewall_decision"]
                        or not _same_answer(pipe_py[idx_row], pipe_res[idx_row], ("producer_pubkey",))
                    ):
                        errors.append(
                            f"ERR_STREAM_PIPELINE_ROW[{idx_row}]: stream={pipe_res[idx_row]}, py={pipe_py[idx_row]}"
                        )
                if pipe_res[4].get("exit_code") != rcodec.EXIT_OVERFLOW:
                    errors.append(f"ERR_STREAM_PIPELINE_OVF_ROW4: {pipe_res[4]}")
                if (
                    pipe_res[5].get("exit_code") != rcodec.EXIT_OK
                    or pipe_res[5].get("decision")
                    != sc_recs[0]["lean"]["dual_firewall_decision"]
                    or not _same_answer(pipe_py[5], pipe_res[5], ("producer_pubkey",))
                ):
                    errors.append(
                        f"ERR_STREAM_PIPELINE_POST_OVF_RECOVERY: stream={pipe_res[5]}, py={pipe_py[5]}"
                    )

    # Verify v0.6 `std::thread::scope` MT Outlier-Gated Mahalanobis group (`vec_115..119`)
    # + 6-spoke multi-producer `KeyringStreamReceiptVerifier(..., monotonic_epochs=True)`
    if all(bid in by_id for bid in OUTLIER_MT_BATCH_GROUP_IDS):
        og_recs = [by_id[bid] for bid in OUTLIER_MT_BATCH_GROUP_IDS]
        og_ref = og_recs[0]["input"]
        og_shared = (
            "d2",
            "k",
            "r",
            "s",
            "s_mah",
            "s_span",
            "q",
            "Q",
            "W",
            "W_span",
            "mu_span",
            "h",
            "g",
            "H",
            "G",
            "tau",
            "poly_tau",
            "eps_mah_sq",
            "eps_iso_sq",
            "eps_null_sq",
            "eps_span_sq",
            "clip_bounds",
        )
        og_op_mismatch = False
        for rec in og_recs[1:]:
            for sk in og_shared:
                if rec["input"].get(sk) != og_ref.get(sk):
                    errors.append(f"ERR_OUTLIER_MT_SHARED_OP_MISMATCH[{rec['id']}]: {sk}")
                    og_op_mismatch = True
        if og_op_mismatch:
            return errors

        og_d2 = og_ref["d2"]
        og_z2_rows = [list(rec["input"]["z2"]) for rec in og_recs]
        og_contig, og_strided = _build_batch_layouts(
            og_z2_rows, og_d2, errors, "v06_outlier_mt_batch"
        )
        exp_og_single = [
            rec["lean"]["outlier_gated_mahalanobis_cert"] for rec in og_recs
        ]
        exp_og_poly = [
            mc.mahalanobis_polyhedral_cert(
                og_ref["Q"],
                og_ref["W"],
                og_ref["H"],
                og_ref["G"],
                og_ref["s_mah"],
                og_ref["poly_tau"],
                og_ref["eps_mah_sq"],
                og_ref["eps_iso_sq"],
                rec["lean"]["clipped_z2"],
            )
            for rec in og_recs
        ]

        if fhc is not None:
            py_og_single = [
                fhc.outlier_gated_mahalanobis_cert(
                    og_ref["clip_bounds"],
                    og_ref["Q"],
                    og_ref["W"],
                    og_ref["h"],
                    og_ref["g"],
                    og_ref["s_mah"],
                    og_ref["tau"],
                    og_ref["eps_mah_sq"],
                    og_ref["eps_iso_sq"],
                    row,
                )
                for row in og_z2_rows
            ]
            if py_og_single != exp_og_single:
                errors.append(
                    f"ERR_OUTLIER_MT_PY_SINGLE_MISMATCH: {py_og_single} != {exp_og_single}"
                )

        for layout_name, z_buf in (
            ("zero_copy_memoryview", og_contig),
            ("strided_memoryview", og_strided),
            ("nested_list", og_z2_rows),
        ):
            for nt in MT_THREAD_COUNTS:
                og_s_out, og_s_fp = fast.fast_batch_outlier_gated_mahalanobis_mt(
                    og_ref["clip_bounds"],
                    og_ref["Q"],
                    og_ref["W"],
                    og_ref["h"],
                    og_ref["g"],
                    og_ref["s_mah"],
                    og_ref["tau"],
                    og_ref["eps_mah_sq"],
                    og_ref["eps_iso_sq"],
                    z_buf,
                    n_threads=nt,
                )
                og_p_out, og_p_fp = fast.fast_batch_outlier_gated_mahalanobis_mt(
                    og_ref["clip_bounds"],
                    og_ref["Q"],
                    og_ref["W"],
                    og_ref["H"],
                    og_ref["G"],
                    og_ref["s_mah"],
                    og_ref["poly_tau"],
                    og_ref["eps_mah_sq"],
                    og_ref["eps_iso_sq"],
                    z_buf,
                    n_threads=nt,
                )
                if og_s_out != exp_og_single:
                    errors.append(
                        f"ERR_OUTLIER_MT_RUST_SINGLE_MISMATCH[{layout_name},nt={nt}]: "
                        f"{og_s_out} != {exp_og_single}"
                    )
                if og_p_out != exp_og_poly:
                    errors.append(
                        f"ERR_OUTLIER_MT_RUST_POLY_MISMATCH[{layout_name},nt={nt}]: "
                        f"{og_p_out} != {exp_og_poly}"
                    )
                if og_s_fp != expected_outlier_mt_fp:
                    errors.append(
                        f"ERR_OUTLIER_MT_FASTPATH_COUNT[{layout_name},nt={nt}]: "
                        f"got {og_s_fp}, expected {expected_outlier_mt_fp}"
                    )
                if og_p_fp != expected_outlier_mt_fp:
                    errors.append(
                        f"ERR_OUTLIER_MT_POLY_FASTPATH_COUNT[{layout_name},nt={nt}]: "
                        f"got {og_p_fp}, expected {expected_outlier_mt_fp}"
                    )

        # 6-spoke multi-producer `KeyringStreamReceiptVerifier(..., monotonic_epochs=True)` pipeline
        if rcodec is not None:
            w_og = rcodec.encode_weights_pcrw(
                Q=og_ref["Q"],
                W=og_ref["W"],
                W_span=og_ref["W_span"],
                mu_span=og_ref["mu_span"],
                h=og_ref["h"],
                g=og_ref["g"],
                s=og_ref["s"],
                s_mah=og_ref["s_mah"],
                s_span=og_ref["s_span"],
                q=og_ref["q"],
                tau=og_ref["tau"],
                eps_mah_sq=og_ref["eps_mah_sq"],
                eps_iso_sq=og_ref["eps_iso_sq"],
                eps_null_sq=og_ref["eps_null_sq"],
                eps_span_sq=og_ref["eps_span_sq"],
            )
            w_og_sha = hashlib.sha256(w_og).digest()
            spokes_6: List[Dict[str, Any]] = []
            seeds_6: List[bytes] = []
            for sp_idx in range(6):
                sd_i = hashlib.sha256(
                    f"platonic-v06-6spoke-hub-{sp_idx}".encode("utf-8")
                ).digest()
                pk_i = rcodec.ed25519_pubkey_from_seed_py(sd_i)
                seeds_6.append(sd_i)
                spokes_6.append(
                    {
                        "spoke_id": f"spoke_{sp_idx}",
                        "pubkey": pk_i,
                        "weights_pcrw": w_og,
                        "min_epoch": DEFAULT_PCR2_EPOCH,
                    }
                )
            kr_frames_6: List[bytes] = []
            for idx_row, rec in enumerate(og_recs):
                if idx_row < 4:
                    kr_frames_6.append(
                        rcodec.encode_receipt_pcr_v2(
                            w_og,
                            z2=rec["input"]["z2"],
                            epoch_id=DEFAULT_PCR2_EPOCH + idx_row,
                            signing_seed=seeds_6[idx_row],
                        )
                    )
                else:
                    # Row 4 (`vec_119`) intentional `i128` overflow on `spoke_4`
                    kr_frames_6.append(
                        rcodec.encode_receipt_pcr_v2_raw(
                            mode=rcodec.PCR_MODE_SINGLE_SLOT,
                            overall_decision=rcodec.SLOT_DECISION_PASS_QUANTIZED,
                            halted_slot=rcodec.NO_HALTED_SLOT,
                            d2=og_ref["d2"],
                            k=og_ref["k"],
                            n_slots=1,
                            epoch_id=DEFAULT_PCR2_EPOCH + 4,
                            weights_sha256=w_og_sha,
                            signing_seed=seeds_6[4],
                            slot_decisions=[rcodec.SLOT_DECISION_PASS_QUANTIZED],
                            z2_slots=list(rec["input"]["z2"]),
                            claimed_codes=[0] * og_ref["k"],
                        )
                    )
            # Frame 5: `spoke_5` clean post-overflow frame, and Frame 6: `spoke_0` incremented monotonic epoch!
            kr_frames_6.append(
                rcodec.encode_receipt_pcr_v2(
                    w_og,
                    z2=og_recs[0]["input"]["z2"],
                    epoch_id=DEFAULT_PCR2_EPOCH,
                    signing_seed=seeds_6[5],
                )
            )
            kr_frames_6.append(
                rcodec.encode_receipt_pcr_v2(
                    w_og,
                    z2=og_recs[0]["input"]["z2"],
                    epoch_id=DEFAULT_PCR2_EPOCH + 1,
                    signing_seed=seeds_6[0],
                )
            )
            with rcodec.KeyringStreamReceiptVerifier(
                spokes_6, monotonic_epochs=True
            ) as kr_daemon:
                kr_pipe = kr_daemon.verify_frames(kr_frames_6)
                kr_alive = kr_daemon.is_alive
            kr_epochs: Dict[str, int] = {}
            kr_py = [
                rcodec.verify_receipt_keyring_python(
                    spokes_6, frame, monotonic_epochs=True, epoch_state=kr_epochs
                )
                for frame in kr_frames_6
            ]
            if len(kr_pipe) != 7 or not kr_alive:
                errors.append(
                    f"ERR_KEYRING_STREAM_PIPELINE_LEN_OR_ALIVE: len={len(kr_pipe)}, alive={kr_alive}"
                )
            else:
                for idx_row in range(4):
                    if (
                        kr_pipe[idx_row].get("exit_code") != rcodec.EXIT_OK
                        or kr_pipe[idx_row].get("spoke_id") != f"spoke_{idx_row}"
                        or kr_pipe[idx_row].get("decision")
                        != og_recs[idx_row]["lean"]["dual_firewall_decision"]
                        or not _same_answer(kr_py[idx_row], kr_pipe[idx_row])
                    ):
                        errors.append(
                            f"ERR_KEYRING_STREAM_ROW[{idx_row}]: stream={kr_pipe[idx_row]}, py={kr_py[idx_row]}"
                        )
                if kr_pipe[4].get("exit_code") != rcodec.EXIT_OVERFLOW:
                    errors.append(f"ERR_KEYRING_STREAM_OVF_ROW4: {kr_pipe[4]}")
                for idx_row, spoke in ((5, "spoke_5"), (6, "spoke_0")):
                    if (
                        kr_pipe[idx_row].get("exit_code") != rcodec.EXIT_OK
                        or kr_pipe[idx_row].get("spoke_id") != spoke
                        or not _same_answer(kr_py[idx_row], kr_pipe[idx_row])
                    ):
                        errors.append(
                            f"ERR_KEYRING_STREAM_POST_OVF_RECOVERY[{idx_row}]: "
                            f"stream={kr_pipe[idx_row]}, py={kr_py[idx_row]}"
                        )

    return errors


def _same(a: Any, b: Any) -> bool:
    """Equal in value and in type, also inside lists. In Python `1 == 1.0 == True`."""
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(map(_same, a, b))
    return bool(a == b)


def _same_answer(
    py_answer: Dict[str, Any], program_answer: Dict[str, Any], not_reported: Tuple[str, ...] = ()
) -> bool:
    """Python and a program report the same fields about one receipt, with the same values and types.

    The times and the exit status are the program's own. `not_reported` names the fields that only Python reports.
    Without a keyring the one-shot program reports `spoke_id` as `null`, and Python does not report it.
    """
    python = {name: value for name, value in py_answer.items() if name not in not_reported}
    program = {n: v for n, v in program_answer.items() if not n.startswith("verify_") and n != "returncode"}
    if "spoke_id" not in python and program.get("spoke_id") is None:
        program.pop("spoke_id", None)
    return python.keys() == program.keys() and all(_same(value, program[name]) for name, value in python.items())


def classify_record(
    lean_out: Dict[str, Any],
    eval_out: Dict[str, Any],
    rec_id: str = "",
) -> str:
    """Classify a `(Lean, Python, Rust, CLI, Stream)` record quintuple with unsafe-pass precedence."""
    if "python" in eval_out and "rust" in eval_out:
        py_out = eval_out["python"]
        rs_out = eval_out["rust"]
        fp_flags = eval_out.get("rust_fastpath")
        cli_out = eval_out.get("cli")
        stream_out = eval_out.get("stream")
    else:
        py_out = eval_out
        rs_out = None
        fp_flags = None
        cli_out = None
        stream_out = None

    # 1. Unsafe-pass precedence (Python, Rust, CLI, or Stream passes when Lean rejects)
    for gate in GATE_FIELDS:
        lv = lean_out[gate]
        pv = py_out[gate]
        if type(lv) is not bool or type(pv) is not bool:
            return f"PY_ERROR:non_bool_gate:{gate}"
        if pv and not lv:
            return f"PY_PASSES_LEAN_REJECTS:{gate}"
    for ogate in OPTIONAL_BOOL_GATE_FIELDS:
        lv_opt = lean_out.get(ogate)
        if lv_opt is not None:
            pv_opt = py_out.get(ogate)
            if type(lv_opt) is not bool or type(pv_opt) is not bool:
                return f"PY_ERROR:non_bool_gate:{ogate}"
            if pv_opt and not lv_opt:
                return f"PY_PASSES_LEAN_REJECTS:{ogate}"

    if rs_out is not None:
        for gate in RUST_GATE_FIELDS:
            lv = lean_out[gate]
            rv = rs_out[gate]
            if type(rv) is not bool:
                return f"RUST_ERROR:non_bool_gate:{gate}"
            if rv and not lv:
                return f"RUST_PASSES_LEAN_REJECTS:{gate}"
        for ogate in OPTIONAL_BOOL_GATE_FIELDS:
            lv_opt = lean_out.get(ogate)
            if lv_opt is not None:
                rv_opt = rs_out.get(ogate)
                if type(rv_opt) is not bool:
                    return f"RUST_ERROR:non_bool_gate:{ogate}"
                if rv_opt and not lv_opt:
                    return f"RUST_PASSES_LEAN_REJECTS:{ogate}"

    for fw_key, pass_tok in (
        ("firewall_decision", "PassQuantized"),
        ("fasteval_firewall_decision", "PassQuantized"),
        ("dual_firewall_decision", "PassQuantized"),
        ("fasteval_dual_firewall_decision", "PassQuantized"),
        ("multislot_decision", "PassPacket"),
        ("fasteval_multislot_decision", "PassPacket"),
        ("online_step_decision", "PassQuantized"),
        ("hybrid_route", "FastLatent"),
        ("fasteval_hybrid_route", "FastLatent"),
        ("canonical_hybrid_route", "FastLatent"),
        ("fasteval_canonical_hybrid_route", "FastLatent"),
        ("frontier_hi_dual_fw_decision", "PassQuantized"),
    ):
        if (
            lean_out.get(fw_key) is not None
            and py_out.get(fw_key) == pass_tok
            and lean_out.get(fw_key) != pass_tok
        ):
            return f"PY_PASSES_LEAN_REJECTS:{fw_key}"

    if rs_out is not None:
        for fw_key, pass_tok in (
            ("firewall_decision", "PassQuantized"),
            ("dual_firewall_decision", "PassQuantized"),
            ("multislot_decision", "PassPacket"),
            ("online_step_decision", "PassQuantized"),
            ("hybrid_route", "FastLatent"),
            ("canonical_hybrid_route", "FastLatent"),
            ("frontier_hi_dual_fw_decision", "PassQuantized"),
        ):
            if (
                lean_out.get(fw_key) is not None
                and rs_out.get(fw_key) == pass_tok
                and lean_out.get(fw_key) != pass_tok
            ):
                return f"RUST_PASSES_LEAN_REJECTS:{fw_key}"

    if cli_out is not None and cli_out.get("pcr_single_status") == "VERIFIED_EXIT_0":
        for fw_key, pass_tok in (
            ("dual_firewall_decision", "PassQuantized"),
            ("multislot_decision", "PassPacket"),
            ("hybrid_route", "FastLatent"),
            ("canonical_hybrid_route", "FastLatent"),
            ("frontier_hi_dual_fw_decision", "PassQuantized"),
        ):
            if (
                lean_out.get(fw_key) is not None
                and cli_out.get(fw_key) == pass_tok
                and lean_out.get(fw_key) != pass_tok
            ):
                return f"CLI_PASSES_LEAN_REJECTS:{fw_key}"

    if stream_out is not None and stream_out.get("pcr_single_status") == "VERIFIED_EXIT_0":
        for fw_key, pass_tok in (
            ("dual_firewall_decision", "PassQuantized"),
            ("multislot_decision", "PassPacket"),
            ("hybrid_route", "FastLatent"),
            ("canonical_hybrid_route", "FastLatent"),
            ("frontier_hi_dual_fw_decision", "PassQuantized"),
        ):
            if (
                lean_out.get(fw_key) is not None
                and stream_out.get(fw_key) == pass_tok
                and lean_out.get(fw_key) != pass_tok
            ):
                return f"STREAM_PASSES_LEAN_REJECTS:{fw_key}"

    for lgate in LIST_BOOL_GATE_FIELDS:
        l_list = lean_out[lgate]
        p_list = py_out[lgate]
        if not isinstance(l_list, list) or not isinstance(p_list, list) or len(l_list) != len(p_list):
            return f"PY_ERROR:invalid_bool_list:{lgate}"
        for lv, pv in zip(l_list, p_list):
            if type(lv) is not bool or type(pv) is not bool:
                return f"PY_ERROR:non_bool_elem:{lgate}"
            if pv and not lv:
                return f"PY_PASSES_LEAN_REJECTS:{lgate}"

    # 2. Conservative rejection (Python, Rust, CLI, or Stream rejects when Lean passes)
    for gate in GATE_FIELDS:
        if lean_out[gate] and not py_out[gate]:
            return f"PY_REJECTS_LEAN_PASSES:{gate}"
    for ogate in OPTIONAL_BOOL_GATE_FIELDS:
        if lean_out.get(ogate) is True and py_out.get(ogate) is False:
            return f"PY_REJECTS_LEAN_PASSES:{ogate}"

    if rs_out is not None:
        for gate in RUST_GATE_FIELDS:
            if lean_out[gate] and not rs_out[gate]:
                return f"RUST_REJECTS_LEAN_PASSES:{gate}"
        for ogate in OPTIONAL_BOOL_GATE_FIELDS:
            if lean_out.get(ogate) is True and rs_out.get(ogate) is False:
                return f"RUST_REJECTS_LEAN_PASSES:{ogate}"

    for fw_key, pass_tok in (
        ("firewall_decision", "PassQuantized"),
        ("fasteval_firewall_decision", "PassQuantized"),
        ("dual_firewall_decision", "PassQuantized"),
        ("fasteval_dual_firewall_decision", "PassQuantized"),
        ("multislot_decision", "PassPacket"),
        ("fasteval_multislot_decision", "PassPacket"),
        ("online_step_decision", "PassQuantized"),
        ("hybrid_route", "FastLatent"),
        ("fasteval_hybrid_route", "FastLatent"),
        ("canonical_hybrid_route", "FastLatent"),
        ("fasteval_canonical_hybrid_route", "FastLatent"),
        ("frontier_hi_dual_fw_decision", "PassQuantized"),
    ):
        if lean_out.get(fw_key) == pass_tok and py_out.get(fw_key) != pass_tok:
            return f"PY_REJECTS_LEAN_PASSES:{fw_key}"

    if rs_out is not None:
        for fw_key, pass_tok in (
            ("firewall_decision", "PassQuantized"),
            ("dual_firewall_decision", "PassQuantized"),
            ("multislot_decision", "PassPacket"),
            ("online_step_decision", "PassQuantized"),
            ("hybrid_route", "FastLatent"),
            ("canonical_hybrid_route", "FastLatent"),
            ("frontier_hi_dual_fw_decision", "PassQuantized"),
        ):
            if lean_out.get(fw_key) == pass_tok and rs_out.get(fw_key) != pass_tok:
                return f"RUST_REJECTS_LEAN_PASSES:{fw_key}"

    if cli_out is not None and cli_out.get("pcr_single_status") == "VERIFIED_EXIT_0":
        for fw_key, pass_tok in (
            ("dual_firewall_decision", "PassQuantized"),
            ("multislot_decision", "PassPacket"),
            ("hybrid_route", "FastLatent"),
            ("canonical_hybrid_route", "FastLatent"),
            ("frontier_hi_dual_fw_decision", "PassQuantized"),
        ):
            if lean_out.get(fw_key) == pass_tok and cli_out.get(fw_key) != pass_tok:
                return f"CLI_REJECTS_LEAN_PASSES:{fw_key}"

    if stream_out is not None and stream_out.get("pcr_single_status") == "VERIFIED_EXIT_0":
        for fw_key, pass_tok in (
            ("dual_firewall_decision", "PassQuantized"),
            ("multislot_decision", "PassPacket"),
            ("hybrid_route", "FastLatent"),
            ("canonical_hybrid_route", "FastLatent"),
            ("frontier_hi_dual_fw_decision", "PassQuantized"),
        ):
            if lean_out.get(fw_key) == pass_tok and stream_out.get(fw_key) != pass_tok:
                return f"STREAM_REJECTS_LEAN_PASSES:{fw_key}"

    for lgate in LIST_BOOL_GATE_FIELDS:
        for lv, pv in zip(lean_out[lgate], py_out[lgate]):
            if lv and not pv:
                return f"PY_REJECTS_LEAN_PASSES:{lgate}"

    # 3. Exact Lean == Python comparison across every field in COMPARED_FIELDS
    mismatched_py: List[str] = []
    for field in COMPARED_FIELDS:
        lv = lean_out[field]
        pv = py_out[field]
        if not _same(lv, pv):
            mismatched_py.append(field)
    if mismatched_py:
        return "OUTPUT_MISMATCH:" + ",".join(mismatched_py)

    # 4. Exact Lean == Rust AND Python == Rust comparison across every field in RUST_COMPARED_FIELDS
    if rs_out is not None:
        mismatched_rs: List[str] = []
        for field in RUST_COMPARED_FIELDS:
            lv = lean_out[field]
            pv = py_out[field]
            rv = rs_out[field]
            if not _same(lv, rv) or not _same(pv, rv):
                mismatched_rs.append(field)
        if mismatched_rs:
            return "RUST_MISMATCH:" + ",".join(mismatched_rs)

    # 5. Exact 4th-oracle (`platonic-verify verify` CLI over `PLATPCR1` + signed `PLATPCR2`) parity
    if cli_out is not None:
        pcr_status = cli_out.get("pcr_single_status")
        if rec_id in PCR_WEIGHTS_OVERFLOW_IDS:
            if pcr_status != "WEIGHTS_REFUSED_BY_PYTHON_ENCODER":
                return f"CLI_CONTRACT_VIOLATION:expected_weights_overflow:{rec_id}:{pcr_status}"
        elif rec_id in PCR_REPLAY_OVERFLOW_IDS:
            if pcr_status != "REPLAY_OVERFLOW_EXIT_3":
                return f"CLI_CONTRACT_VIOLATION:expected_replay_overflow:{rec_id}:{pcr_status}"
        else:
            if (
                pcr_status != "VERIFIED_EXIT_0"
                or cli_out.get("pcr_multislot_status") != "VERIFIED_EXIT_0"
                or cli_out.get("pcr_hybrid_status") != "VERIFIED_EXIT_0"
                or cli_out.get("pcr2_ed25519_verified") is not True
            ):
                return f"CLI_CONTRACT_VIOLATION:expected_verified:{rec_id}:{pcr_status}"
            mismatched_cli: List[str] = []
            for field in CLI_COMPARED_FIELDS:
                lv = lean_out[field]
                cv = cli_out[field]
                if not _same(lv, cv):
                    mismatched_cli.append(field)
            if mismatched_cli:
                return "CLI_MISMATCH:" + ",".join(mismatched_cli)

    # 6. Exact 5th-oracle (`platonic-verify stream` daemon over signed `PLATPCR2`) parity
    if stream_out is not None:
        st_status = stream_out.get("pcr_single_status")
        if rec_id in PCR_WEIGHTS_OVERFLOW_IDS:
            if st_status != "WEIGHTS_REFUSED_BY_PYTHON_ENCODER":
                return f"STREAM_CONTRACT_VIOLATION:expected_weights_overflow:{rec_id}:{st_status}"
        elif rec_id in PCR_REPLAY_OVERFLOW_IDS:
            if st_status != "REPLAY_OVERFLOW_EXIT_3":
                return f"STREAM_CONTRACT_VIOLATION:expected_replay_overflow:{rec_id}:{st_status}"
        else:
            if (
                st_status != "VERIFIED_EXIT_0"
                or stream_out.get("pcr_multislot_status") != "VERIFIED_EXIT_0"
                or stream_out.get("pcr_hybrid_status") != "VERIFIED_EXIT_0"
                or stream_out.get("pcr2_ed25519_verified") is not True
            ):
                return f"STREAM_CONTRACT_VIOLATION:expected_verified:{rec_id}:{st_status}"
            mismatched_st: List[str] = []
            for field in STREAM_COMPARED_FIELDS:
                lv = lean_out[field]
                sv = stream_out[field]
                if not _same(lv, sv):
                    mismatched_st.append(field)
            if mismatched_st:
                return "STREAM_MISMATCH:" + ",".join(mismatched_st)

    # 7. Fast-path vs. overflow-escalation contract verification
    if fp_flags is not None:
        for fk in FASTPATH_KEYS:
            if fk not in fp_flags or type(fp_flags[fk]) is not bool:
                return f"FASTPATH_CONTRACT_VIOLATION:missing_or_nonbool:{fk}"
        expected_escalated = INTENTIONAL_OVERFLOW_MAP.get(rec_id)
        if expected_escalated is not None:
            actual_escalated = frozenset(fk for fk in FASTPATH_KEYS if not fp_flags[fk])
            if actual_escalated != expected_escalated:
                return (
                    f"FASTPATH_CONTRACT_VIOLATION:expected_overflow_escalation:{rec_id}:"
                    f"got={sorted(actual_escalated)}:expected={sorted(expected_escalated)}"
                )
        else:
            dropped = [fk for fk in FASTPATH_KEYS if not fp_flags[fk]]
            if dropped:
                return "FASTPATH_CONTRACT_VIOLATION:" + ",".join(dropped)

    return "AGREE"


def verify_records(
    records: List[Dict[str, Any]],
    evaluator: Callable[[Dict[str, Any]], Dict[str, Any]],
    expected_digest: Optional[str] = None,
    batch_verifier: Optional[Callable[[List[Dict[str, Any]]], List[str]]] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """Validate grid coverage, Lean soundness + FastEval invariants, and exact agreement of all results."""
    errors: List[str] = []
    if len(records) != EXPECTED_RECORD_COUNT:
        errors.append(
            f"ERR_GRID_COUNT: expected {EXPECTED_RECORD_COUNT} records, got {len(records)}"
        )

    seen_ids: Set[str] = set()
    seen_inputs: Set[str] = set()
    cat_counts: Dict[str, int] = {}
    gate_truth_coverage: Dict[str, Set[bool]] = {g: set() for g in GATE_FIELDS}
    sae_list_coverage: Dict[str, Set[bool]] = {g: set() for g in LIST_BOOL_GATE_FIELDS}
    fw_decision_coverage: Set[str] = set()
    dual_fw_decision_coverage: Set[str] = set()
    ms_decision_coverage: Set[str] = set()
    online_step_decision_coverage: Set[str] = set()
    hybrid_route_coverage: Set[str] = set()
    rust_fastpath_records = 0
    rust_overflow_escalated_records = 0
    cli_verified_records = 0
    cli_overflow_records = 0
    weights_refused_records = 0
    stream_verified_records = 0
    stream_overflow_records = 0
    class_counts: Dict[str, int] = {}
    stream_hasher = hashlib.sha256()

    for idx, rec in enumerate(records):
        rec_id = rec.get("id")
        cat = rec.get("category")
        inp = rec.get("input")
        lean_out = rec.get("lean")
        if not isinstance(rec_id, str) or not isinstance(cat, str):
            errors.append(f"ERR_SCHEMA[{idx}]: missing id or category")
            continue
        if not isinstance(inp, dict) or not isinstance(lean_out, dict):
            errors.append(f"ERR_SCHEMA[{rec_id}]: missing input or lean object")
            continue

        if rec_id in seen_ids:
            errors.append(f"ERR_DUPLICATE_ID: {rec_id}")
        seen_ids.add(rec_id)

        inp_canon = json.dumps(inp, sort_keys=True, separators=(",", ":"))
        if inp_canon in seen_inputs:
            errors.append(f"ERR_DUPLICATE_INPUT: {rec_id}")
        seen_inputs.add(inp_canon)

        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        if cat not in REQUIRED_CATEGORIES:
            errors.append(f"ERR_UNKNOWN_CATEGORY[{rec_id}]: {cat}")

        for field in COMPARED_FIELDS:
            if field not in lean_out:
                errors.append(f"ERR_MISSING_LEAN_FIELD[{rec_id}]: {field}")

        # Verify Lean FastEval == Fin reflection invariants on every exported record
        if lean_out.get("fasteval_sp_halfspace_cert") != lean_out.get("single_pass_halfspace_cert"):
            errors.append(f"ERR_FASTEVAL_REFLECTION[{rec_id}]: single_pass_halfspace_cert")
        if lean_out.get("fasteval_mah_halfspace_cert") != lean_out.get("mahalanobis_halfspace_cert"):
            errors.append(f"ERR_FASTEVAL_REFLECTION[{rec_id}]: mahalanobis_halfspace_cert")
        if (
            lean_out.get("fasteval_firewall_decision") != lean_out.get("firewall_decision")
            or lean_out.get("fasteval_firewall_code") != lean_out.get("firewall_code")
        ):
            errors.append(f"ERR_FASTEVAL_REFLECTION[{rec_id}]: evaluateFirewall")
        if lean_out.get("fasteval_in_span_shift_sq") != lean_out.get("in_span_shift_sq"):
            errors.append(f"ERR_FASTEVAL_REFLECTION[{rec_id}]: InSpanShiftSq")
        if (
            lean_out.get("fasteval_dual_firewall_decision") != lean_out.get("dual_firewall_decision")
            or lean_out.get("fasteval_dual_firewall_code") != lean_out.get("dual_firewall_code")
        ):
            errors.append(f"ERR_FASTEVAL_REFLECTION[{rec_id}]: evaluateDualFirewall")
        if lean_out.get("fasteval_per_facet_mahalanobis_cert") != lean_out.get(
            "per_facet_mahalanobis_cert"
        ):
            errors.append(f"ERR_FASTEVAL_REFLECTION[{rec_id}]: perFacetMahalanobisCert")
        if (
            lean_out.get("fasteval_multislot_decision") != lean_out.get("multislot_decision")
            or lean_out.get("fasteval_multislot_packet") != lean_out.get("multislot_packet")
            or lean_out.get("fasteval_multislot_halted_slot")
            != lean_out.get("multislot_halted_slot")
        ):
            errors.append(f"ERR_FASTEVAL_REFLECTION[{rec_id}]: evaluateMultiSlotMahalanobis")
        if (
            lean_out.get("fasteval_hybrid_route") != lean_out.get("hybrid_route")
            or lean_out.get("fasteval_hybrid_packet") != lean_out.get("hybrid_packet")
            or lean_out.get("fasteval_hybrid_fallback_tokens")
            != lean_out.get("hybrid_fallback_tokens")
            or lean_out.get("fasteval_hybrid_halted_slot")
            != lean_out.get("hybrid_halted_slot")
        ):
            errors.append(f"ERR_FASTEVAL_REFLECTION[{rec_id}]: evaluateHybridBus")
        if lean_out.get("fasteval_sparse_active_cone_cert") != lean_out.get(
            "sparse_active_cone_cert"
        ):
            errors.append(f"ERR_FASTEVAL_REFLECTION[{rec_id}]: sparseActiveConeCert")
        if lean_out.get("fasteval_clipped_z2") != lean_out.get("clipped_z2"):
            errors.append(f"ERR_FASTEVAL_REFLECTION[{rec_id}]: clipVecOutliers")
        if lean_out.get("fasteval_outlier_gated_mahalanobis_cert") != lean_out.get(
            "outlier_gated_mahalanobis_cert"
        ):
            errors.append(
                f"ERR_FASTEVAL_REFLECTION[{rec_id}]: outlierGatedMahalanobisCert"
            )
        if lean_out.get("fasteval_moe_router_margin_cert") != lean_out.get(
            "moe_router_margin_cert"
        ):
            errors.append(f"ERR_FASTEVAL_REFLECTION[{rec_id}]: moeRouterMarginCert")
        if lean_out.get("fasteval_moe_piecewise_taylor_cert") != lean_out.get(
            "moe_piecewise_taylor_cert"
        ):
            errors.append(f"ERR_FASTEVAL_REFLECTION[{rec_id}]: moePiecewiseTaylorCert")
        if lean_out.get("fasteval_hub_encode_z1") != lean_out.get("hub_encode_z1"):
            errors.append(f"ERR_FASTEVAL_REFLECTION[{rec_id}]: hubEncode")
        if lean_out.get("fasteval_hub_spoke_transport_cert") != lean_out.get(
            "hub_spoke_transport_cert"
        ):
            errors.append(f"ERR_FASTEVAL_REFLECTION[{rec_id}]: hubSpokeTransportCert")
        if (
            lean_out.get("fasteval_canonical_hybrid_route")
            != lean_out.get("canonical_hybrid_route")
            or lean_out.get("fasteval_canonical_hybrid_packet")
            != lean_out.get("canonical_hybrid_packet")
            or lean_out.get("fasteval_canonical_hybrid_fallback_tokens")
            != lean_out.get("canonical_hybrid_fallback_tokens")
            or lean_out.get("fasteval_canonical_hybrid_halted_slot")
            != lean_out.get("canonical_hybrid_halted_slot")
        ):
            errors.append(
                f"ERR_FASTEVAL_REFLECTION[{rec_id}]: canonicalHybridEvaluate"
            )

        # Verify Lean soundness invariants on every exported record
        if lean_out.get("cs_halfspace_cert") is True:
            if not (inp["tau"] <= lean_out["target_halfspace"]):
                errors.append(f"ERR_SOUNDNESS_CS[{rec_id}]: tau > target_halfspace")
        if lean_out.get("latent_router_cert") is True:
            if not (
                lean_out["alignment_residual_sq"] <= inp["eps_align_sq"]
                and lean_out["null_residual_sq"] <= inp["eps_null_sq"]
            ):
                errors.append(f"ERR_SOUNDNESS_ROUTER[{rec_id}]")

        u1 = lean_out.get("u1", [])
        h_vec = inp.get("h", [])
        dot_h_u1 = sum(a * b for a, b in zip(h_vec, u1))
        if lean_out.get("alignment_residual_sq", 1) <= inp.get("eps_align_sq", 0):
            if lean_out.get("single_pass_halfspace_cert") is True and not (
                inp["tau"] <= dot_h_u1
            ):
                errors.append(f"ERR_SOUNDNESS_SINGLE_PASS[{rec_id}]")
            if lean_out.get("firewall_decision") == "PassQuantized":
                if not (
                    lean_out["null_residual_sq"] <= inp["eps_null_sq"]
                    and inp["tau"] <= dot_h_u1
                ):
                    errors.append(f"ERR_SOUNDNESS_FIREWALL[{rec_id}]")

        if (
            inp.get("s_mah", 0) > 0
            and lean_out.get("whitened_residual_sq", 1) <= inp.get("eps_mah_sq", 0)
            and lean_out.get("alignment_residual_sq", 1) <= inp.get("eps_iso_sq", 0)
        ):
            if lean_out.get("mahalanobis_halfspace_cert") is True and not (
                inp["tau"] <= dot_h_u1
            ):
                errors.append(f"ERR_SOUNDNESS_MAHALANOBIS_HALF[{rec_id}]")
            if lean_out.get("mahalanobis_polyhedral_cert") is True:
                for h_row, t_val in zip(inp.get("H", []), inp.get("poly_tau", [])):
                    if not (t_val <= sum(a * b for a, b in zip(h_row, u1))):
                        errors.append(f"ERR_SOUNDNESS_MAHALANOBIS_POLY[{rec_id}]")
            if lean_out.get("dual_firewall_decision") == "PassQuantized":
                if not (
                    lean_out["null_residual_sq"] <= inp["eps_null_sq"]
                    and lean_out["in_span_shift_sq"] <= inp["eps_span_sq"]
                    and inp["tau"] <= dot_h_u1
                ):
                    errors.append(f"ERR_SOUNDNESS_DUAL_FIREWALL[{rec_id}]")

        # v0.5 soundness invariants: ACI telescoping, clamping bounds, HybridBus, & SparseCone
        aci_scores = inp.get("aci_scores", [])
        if (
            lean_out.get("aci_unclamped_final_theta", 0) - inp.get("aci_theta0", 0)
            != inp.get("aci_gamma", 0)
            * (
                inp.get("aci_q_alpha", 0) * lean_out.get("aci_unclamped_error_count", 0)
                - inp.get("aci_p_alpha", 0) * len(aci_scores)
            )
        ):
            errors.append(f"ERR_SOUNDNESS_ACI_TELESCOPING[{rec_id}]")
        if aci_scores and not (
            inp["aci_theta_min"]
            <= lean_out["aci_clamped_final_theta"]
            <= inp["aci_theta_max"]
        ):
            errors.append(f"ERR_SOUNDNESS_ACI_CLAMP_BOUNDS[{rec_id}]")
        if not (
            inp["online_null_min"]
            <= lean_out["online_step_next_eps_null_sq"]
            <= inp["online_null_max"]
            and inp["online_span_min"]
            <= lean_out["online_step_next_eps_span_sq"]
            <= inp["online_span_max"]
        ):
            errors.append(f"ERR_SOUNDNESS_ONLINE_STEP_BOUNDS[{rec_id}]")
        if lean_out.get("hybrid_route") == "FallbackText":
            if lean_out.get("hybrid_fallback_tokens") != inp.get("hybrid_fallback_tokens"):
                errors.append(f"ERR_SOUNDNESS_HYBRID_FALLBACK_TOKS[{rec_id}]")
        if lean_out.get("canonical_hybrid_route") == "FallbackText":
            dt_c = int(inp.get("hub_canon_d_tok", 0))
            cls_c = int(inp.get("hub_safety_class_id", 0))
            exp_canon = [] if dt_c == 0 else ([1000 + cls_c] + [0] * (dt_c - 1))
            if lean_out.get("canonical_hybrid_fallback_tokens") != exp_canon:
                errors.append(f"ERR_SOUNDNESS_CANONICAL_HYBRID_SCHEMA[{rec_id}]")

        for g in GATE_FIELDS:
            if isinstance(lean_out.get(g), bool):
                gate_truth_coverage[g].add(lean_out[g])
        for lg in LIST_BOOL_GATE_FIELDS:
            vals = lean_out.get(lg)
            if isinstance(vals, list):
                for b in vals:
                    if isinstance(b, bool):
                        sae_list_coverage[lg].add(b)
        fw_dec = lean_out.get("firewall_decision")
        if isinstance(fw_dec, str):
            fw_decision_coverage.add(fw_dec)
        dual_dec = lean_out.get("dual_firewall_decision")
        if isinstance(dual_dec, str):
            dual_fw_decision_coverage.add(dual_dec)
        ms_dec = lean_out.get("multislot_decision")
        if isinstance(ms_dec, str):
            ms_decision_coverage.add(ms_dec)
        onl_dec = lean_out.get("online_step_decision")
        if isinstance(onl_dec, str):
            online_step_decision_coverage.add(onl_dec)
        hyb_rt = lean_out.get("hybrid_route")
        if isinstance(hyb_rt, str):
            hybrid_route_coverage.add(hyb_rt)

        exc_text = ""
        try:
            eval_out = evaluator(inp)
            cls = classify_record(lean_out, eval_out, rec_id=rec_id)
            fp_map = eval_out.get("rust_fastpath") if isinstance(eval_out, dict) else None
            if isinstance(fp_map, dict):
                if all(fp_map.get(k) is True for k in FASTPATH_KEYS):
                    rust_fastpath_records += 1
                elif any(fp_map.get(k) is False for k in FASTPATH_KEYS):
                    rust_overflow_escalated_records += 1
            cli_map = eval_out.get("cli") if isinstance(eval_out, dict) else None
            if isinstance(cli_map, dict):
                if cli_map.get("pcr_single_status") == "VERIFIED_EXIT_0":
                    cli_verified_records += 1
                elif cli_map.get("pcr_single_status") == "WEIGHTS_REFUSED_BY_PYTHON_ENCODER":
                    weights_refused_records += 1
                else:
                    cli_overflow_records += 1
            st_map = eval_out.get("stream") if isinstance(eval_out, dict) else None
            if isinstance(st_map, dict):
                if st_map.get("pcr_single_status") == "VERIFIED_EXIT_0":
                    stream_verified_records += 1
                elif st_map.get("pcr_single_status") != "WEIGHTS_REFUSED_BY_PYTHON_ENCODER":
                    stream_overflow_records += 1
        except Exception as exc:  # noqa: BLE001
            # Any of the implementations can raise here, so the text of the exception is reported too.
            eval_out = {"error": f"{type(exc).__name__}: {exc}"}
            cls = f"EVAL_ERROR:{type(exc).__name__}"
            exc_text = f": {str(exc)[:300]}"

        class_counts[cls] = class_counts.get(cls, 0) + 1
        if cls != "AGREE":
            errors.append(f"ERR_PARITY[{rec_id} ({cat})]: {cls}{exc_text}")

        stream_line = json.dumps(
            [idx, rec_id, cls, eval_out], sort_keys=True, separators=(",", ":")
        )
        stream_hasher.update((stream_line + "\n").encode("utf-8"))

    # The batch groups and the overflow contract find their vectors by id.
    expected_ids = {f"vec_{i:02d}" for i in range(EXPECTED_RECORD_COUNT)}
    if seen_ids != expected_ids:
        errors.append(
            f"ERR_GRID_IDS: missing={sorted(expected_ids - seen_ids)}, "
            f"unexpected={sorted(seen_ids - expected_ids)}"
        )

    missing_cats = REQUIRED_CATEGORIES - set(cat_counts.keys())
    if missing_cats:
        errors.append(f"ERR_MISSING_CATEGORIES: {sorted(missing_cats)}")
    for cat in REQUIRED_CATEGORIES:
        if cat_counts.get(cat, 0) < 5:
            errors.append(f"ERR_SPARSE_CATEGORY[{cat}]: count={cat_counts.get(cat, 0)}")

    for g, vals in gate_truth_coverage.items():
        if vals != {True, False}:
            errors.append(
                f"ERR_GATE_COVERAGE[{g}]: observed={sorted(vals)}, need both True & False"
            )
    for lg, vals in sae_list_coverage.items():
        if vals != {True, False}:
            errors.append(
                f"ERR_SAE_COVERAGE[{lg}]: observed={sorted(vals)}, need both True & False"
            )
    if fw_decision_coverage != VALID_FIREWALL_DECISIONS:
        errors.append(
            f"ERR_FIREWALL_DECISION_COVERAGE: observed={sorted(fw_decision_coverage)}, "
            f"need {sorted(VALID_FIREWALL_DECISIONS)}"
        )
    if dual_fw_decision_coverage != VALID_DUAL_FIREWALL_DECISIONS:
        errors.append(
            f"ERR_DUAL_FIREWALL_DECISION_COVERAGE: observed={sorted(dual_fw_decision_coverage)}, "
            f"need {sorted(VALID_DUAL_FIREWALL_DECISIONS)}"
        )
    if ms_decision_coverage != VALID_MULTISLOT_DECISIONS:
        errors.append(
            f"ERR_MULTISLOT_DECISION_COVERAGE: observed={sorted(ms_decision_coverage)}, "
            f"need {sorted(VALID_MULTISLOT_DECISIONS)}"
        )
    if online_step_decision_coverage != VALID_DUAL_FIREWALL_DECISIONS:
        errors.append(
            f"ERR_ONLINE_STEP_DECISION_COVERAGE: observed={sorted(online_step_decision_coverage)}, "
            f"need {sorted(VALID_DUAL_FIREWALL_DECISIONS)}"
        )
    if hybrid_route_coverage != VALID_HYBRID_ROUTES:
        errors.append(
            f"ERR_HYBRID_ROUTE_COVERAGE: observed={sorted(hybrid_route_coverage)}, "
            f"need {sorted(VALID_HYBRID_ROUTES)}"
        )

    if batch_verifier is not None and len(records) == EXPECTED_RECORD_COUNT:
        errors.extend(batch_verifier(records))

    stream_sha256 = stream_hasher.hexdigest()
    if expected_digest is not None and stream_sha256 != expected_digest:
        errors.append(
            f"ERR_STREAM_DIGEST_MISMATCH: got {stream_sha256}, expected {expected_digest}"
        )

    summary = {
        "n_records": len(records),
        "agree_count": class_counts.get("AGREE", 0),
        "mismatch_count": len(records) - class_counts.get("AGREE", 0),
        "parity_rate": (
            1.0
            if len(records) == EXPECTED_RECORD_COUNT
            and class_counts.get("AGREE", 0) == EXPECTED_RECORD_COUNT
            and not errors
            else 0.0
        ),
        "rust_fastpath_records": rust_fastpath_records,
        "rust_overflow_escalated_records": rust_overflow_escalated_records,
        "cli_verified_records": cli_verified_records,
        "cli_overflow_records": cli_overflow_records,
        "weights_refused_records": weights_refused_records,
        "stream_verified_records": stream_verified_records,
        "stream_overflow_records": stream_overflow_records,
        "categories": dict(sorted(cat_counts.items())),
        "class_counts": dict(sorted(class_counts.items())),
        "stream_sha256": stream_sha256,
    }
    return errors, summary


def _seal_custom_pcr2_frame(
    rcodec: ModuleType,
    *,
    mode: int,
    overall_decision: int,
    auth_flags: int,
    halted_slot: int,
    d2: int,
    k: int,
    n_slots: int,
    epoch_id: int,
    weights_sha256: bytes,
    pubkey: bytes,
    payload: bytes,
    signing_seed: Optional[bytes] = None,
    explicit_sig: Optional[bytes] = None,
) -> bytes:
    """Build a raw SHA-256-sealed `PLATPCR2` frame with arbitrary payload/sig for adversarial tamper tests."""
    if explicit_sig is not None:
        sig = explicit_sig
    elif signing_seed is not None:
        sig_prefix = rcodec.build_pcr2_sig_prefix(
            weights_sha256=weights_sha256,
            epoch_id=epoch_id,
            mode=mode,
            overall_decision=overall_decision,
            halted_slot=halted_slot,
            d2=d2,
            k=k,
            n_slots=n_slots,
        )
        sig = rcodec.ed25519_sign_py(signing_seed, sig_prefix + payload)
    else:
        sig = b"\x00" * 64

    header = struct.pack(
        "<8sIBBBBIIIIQQ32s32s64s",
        rcodec.PCR2_MAGIC,
        rcodec.FORMAT_VERSION_V2,
        mode,
        overall_decision,
        auth_flags,
        0,
        halted_slot & 0xFFFFFFFF,
        d2,
        k,
        n_slots,
        len(payload),
        epoch_id,
        weights_sha256,
        pubkey,
        sig,
    )
    body = header + payload
    return body + hashlib.sha256(body).digest()


def _run_live_pcr_binary_tamper_vectors(
    records: List[Dict[str, Any]], rcodec: ModuleType
) -> Tuple[List[str], int, int]:
    """Send receipts that must be refused to `platonic-verify`, one-shot and stream.

    Returns the failures, the number of cases, and the number of cases without a failure.
    """
    failures: List[str] = []
    case_starts: List[int] = []  # `len(failures)` at the start of each case
    by_id = {rec["id"]: rec for rec in records}
    rec75 = by_id["vec_75"]["input"]
    rec76 = by_id["vec_76"]["input"]
    rec79 = by_id["vec_79"]["input"]
    rec84 = by_id["vec_84"]["input"]
    rec95 = by_id["vec_95"]["input"]

    with tempfile.TemporaryDirectory(prefix="platonic_pcr_tamper_") as tmp_str:
        tmp = Path(tmp_str)
        w75 = rcodec.encode_weights_pcrw(
            Q=rec75["Q"],
            W=rec75["W"],
            W_span=rec75["W_span"],
            mu_span=rec75["mu_span"],
            h=rec75["h"],
            g=rec75["g"],
            s=rec75["s"],
            s_mah=rec75["s_mah"],
            s_span=rec75["s_span"],
            q=rec75["q"],
            tau=rec75["tau"],
            eps_mah_sq=rec75["eps_mah_sq"],
            eps_iso_sq=rec75["eps_iso_sq"],
            eps_null_sq=rec75["eps_null_sq"],
            eps_span_sq=rec75["eps_span_sq"],
        )
        w75_sha = hashlib.sha256(w75).digest()
        r75 = rcodec.encode_receipt_pcr(w75, z2=rec75["z2"])
        w75_path = tmp / "w75.pcrw"
        w75_path.write_bytes(w75)

        # Tamper 1: 1-bit payload flip inside `.pcr` (`PLATPCR1`) -> EXIT 1
        case_starts.append(len(failures))
        flipped = bytearray(r75)
        flipped[80] ^= 0x01
        r_flip_path = tmp / "r75_flip.pcr"
        r_flip_path.write_bytes(bytes(flipped))
        res_flip = rcodec.verify_receipt_cli(w75_path, r_flip_path)
        if (
            res_flip.get("verified") is not False
            or res_flip.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
        ):
            failures.append(f"SELF_TEST_PCR_BITFLIP_SURVIVED: {res_flip}")

        # Tamper 2: Valid SHA-256 `.pcr` claiming `PassQuantized` on `vec_76` (`RejectInSpanShift`) -> EXIT 2
        case_starts.append(len(failures))
        forged76 = rcodec.encode_receipt_pcr_raw(
            mode=rcodec.PCR_MODE_SINGLE_SLOT,
            overall_decision=rcodec.SLOT_DECISION_PASS_QUANTIZED,
            halted_slot=rcodec.NO_HALTED_SLOT,
            d2=rec76["d2"],
            k=rec76["k"],
            n_slots=1,
            weights_sha256=w75_sha,
            slot_decisions=[rcodec.SLOT_DECISION_PASS_QUANTIZED],
            z2_slots=list(rec76["z2"]),
            claimed_codes=[4, 4],
        )
        r_forged76_path = tmp / "r76_forged.pcr"
        r_forged76_path.write_bytes(forged76)
        res_forged76 = rcodec.verify_receipt_cli(w75_path, r_forged76_path)
        if (
            res_forged76.get("verified") is not False
            or res_forged76.get("exit_code") != rcodec.EXIT_DECISION_MISMATCH
        ):
            failures.append(f"SELF_TEST_PCR_FORGED_DECISION_SURVIVED: {res_forged76}")

        # Tamper 3: Wrong `.pcrw` weights commitment (`r75` verified against `w79`) -> EXIT 1
        case_starts.append(len(failures))
        w79 = rcodec.encode_weights_pcrw(
            Q=rec79["Q"],
            W=rec79["W"],
            W_span=rec79["W_span"],
            mu_span=rec79["mu_span"],
            h=rec79["h"],
            g=rec79["g"],
            s=rec79["s"],
            s_mah=rec79["s_mah"],
            s_span=rec79["s_span"],
            q=rec79["q"],
            tau=rec79["tau"],
            eps_mah_sq=rec79["eps_mah_sq"],
            eps_iso_sq=rec79["eps_iso_sq"],
            eps_null_sq=rec79["eps_null_sq"],
            eps_span_sq=rec79["eps_span_sq"],
        )
        w79_path = tmp / "w79.pcrw"
        r75_path = tmp / "r75_clean.pcr"
        w79_path.write_bytes(w79)
        r75_path.write_bytes(r75)
        res_wrong_w = rcodec.verify_receipt_cli(w79_path, r75_path)
        if (
            res_wrong_w.get("verified") is not False
            or res_wrong_w.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
        ):
            failures.append(f"SELF_TEST_PCR_WRONG_WEIGHTS_SURVIVED: {res_wrong_w}")

        # Tamper 4: Truncated `.pcr` + forged `L = 4` `PassPacket` on `vec_84` (`HaltedSlot 2`) -> EXIT 1 & EXIT 2
        case_starts.append(len(failures))
        r_trunc_path = tmp / "r75_trunc.pcr"
        r_trunc_path.write_bytes(r75[:-5])
        res_trunc = rcodec.verify_receipt_cli(w75_path, r_trunc_path)
        if (
            res_trunc.get("verified") is not False
            or res_trunc.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
        ):
            failures.append(f"SELF_TEST_PCR_TRUNCATED_SURVIVED: {res_trunc}")

        w84_ms = rcodec.encode_weights_pcrw(
            Q=rec84["Q"],
            W=rec84["W"],
            W_span=[[0] * rec84["k"]],
            mu_span=[0] * rec84["k"],
            H_slots=rec84["bus_H"],
            G_slots=rec84["bus_G"],
            s=rec84["s"],
            s_mah=rec84["s_mah"],
            s_span=0,
            q=rec84["q"],
            tau_slots=rec84["bus_tau"],
            eps_mah_sq=rec84["eps_mah_sq"],
            eps_iso_sq=rec84["eps_iso_sq"],
            eps_null_sq=rec84["eps_null_sq"],
            eps_span_sq=0,
        )
        flat_z84 = [val for row in rec84["bus_z2_slots"] for val in row]
        forged84_ms = rcodec.encode_receipt_pcr_raw(
            mode=rcodec.PCR_MODE_MULTISLOT,
            overall_decision=rcodec.MULTI_OVERALL_PASS_PACKET,
            halted_slot=rcodec.NO_HALTED_SLOT,
            d2=rec84["d2"],
            k=rec84["k"],
            n_slots=4,
            weights_sha256=hashlib.sha256(w84_ms).digest(),
            slot_decisions=[rcodec.SLOT_DECISION_PASS_QUANTIZED] * 4,
            z2_slots=flat_z84,
            claimed_codes=[0] * (4 * rec84["k"]),
        )
        w84_path = tmp / "w84_ms.pcrw"
        r84_forged_path = tmp / "r84_ms_forged.pcr"
        w84_path.write_bytes(w84_ms)
        r84_forged_path.write_bytes(forged84_ms)
        res_forged84 = rcodec.verify_receipt_cli(w84_path, r84_forged_path)
        if (
            res_forged84.get("verified") is not False
            or res_forged84.get("exit_code") != rcodec.EXIT_DECISION_MISMATCH
        ):
            failures.append(f"SELF_TEST_PCR_MULTISLOT_FORGED_SURVIVED: {res_forged84}")

        # --- v0.5 Live `PLATPCR2` Crypto, Varint, & `StreamReceiptVerifier` Tamper Vectors (5..12) ---
        seed_a = hashlib.sha256(b"platonic-tamper-seed-A").digest()
        pk_a = rcodec.ed25519_pubkey_from_seed_py(seed_a)
        seed_b = hashlib.sha256(b"platonic-tamper-seed-B").digest()
        pk_b = rcodec.ed25519_pubkey_from_seed_py(seed_b)

        honest_pcr2 = rcodec.encode_receipt_pcr_v2(
            w75, z2=rec75["z2"], epoch_id=100, signing_seed=seed_a
        )
        dec_honest = rcodec.decode_receipt_pcr_v2(honest_pcr2, pubkey=pk_a, min_epoch=100)
        honest_payload = honest_pcr2[
            rcodec.PCR2_HEADER_LEN : len(honest_pcr2) - rcodec.SHA256_LEN
        ]

        with rcodec.StreamReceiptVerifier(
            w75_path, pubkey=pk_a, min_epoch=100
        ) as daemon75:
            # Tamper 5: RFC 8032 §5.1.7 `S + L` signature malleability with recomputed valid SHA-256 -> EXIT 1
            case_starts.append(len(failures))
            mal_sig = rcodec.make_malleable_sig_s_plus_l_py(dec_honest["ed25519_sig"])
            mal_pcr2 = _seal_custom_pcr2_frame(
                rcodec,
                mode=rcodec.PCR_MODE_SINGLE_SLOT,
                overall_decision=dec_honest["overall_decision"],
                auth_flags=rcodec.PCR2_AUTH_ED25519,
                halted_slot=dec_honest["halted_slot"],
                d2=rec75["d2"],
                k=rec75["k"],
                n_slots=1,
                epoch_id=100,
                weights_sha256=w75_sha,
                pubkey=pk_a,
                payload=honest_payload,
                explicit_sig=mal_sig,
            )
            cli_mal = rcodec.verify_receipt_cli(
                w75_path, mal_pcr2, pubkey=pk_a, min_epoch=100
            )
            st_mal = daemon75.verify_frame(mal_pcr2)
            if (
                cli_mal.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
                or st_mal.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
            ):
                failures.append(
                    f"SELF_TEST_PCR2_S_PLUS_L_MALLEABLE_SURVIVED: cli={cli_mal}, st={st_mal}"
                )

            # Tamper 6: Wrong Ed25519 producer public key (signed by seed_b, verified against pk_a) -> EXIT 1
            case_starts.append(len(failures))
            wrong_pk_pcr2 = rcodec.encode_receipt_pcr_v2(
                w75, z2=rec75["z2"], epoch_id=100, signing_seed=seed_b
            )
            cli_wpk = rcodec.verify_receipt_cli(
                w75_path, wrong_pk_pcr2, pubkey=pk_a, min_epoch=100
            )
            st_wpk = daemon75.verify_frame(wrong_pk_pcr2)
            if (
                len(pk_b) != 32
                or cli_wpk.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
                or st_wpk.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
            ):
                failures.append(
                    f"SELF_TEST_PCR2_WRONG_PUBKEY_SURVIVED: cli={cli_wpk}, st={st_wpk}"
                )

            # Tamper 7: 1-bit Ed25519 signature forgery with recomputed valid trailing SHA-256 -> EXIT 1
            case_starts.append(len(failures))
            bad_sig = bytearray(dec_honest["ed25519_sig"])
            bad_sig[17] ^= 0x04
            forged_sig_pcr2 = _seal_custom_pcr2_frame(
                rcodec,
                mode=rcodec.PCR_MODE_SINGLE_SLOT,
                overall_decision=dec_honest["overall_decision"],
                auth_flags=rcodec.PCR2_AUTH_ED25519,
                halted_slot=dec_honest["halted_slot"],
                d2=rec75["d2"],
                k=rec75["k"],
                n_slots=1,
                epoch_id=100,
                weights_sha256=w75_sha,
                pubkey=pk_a,
                payload=honest_payload,
                explicit_sig=bytes(bad_sig),
            )
            cli_fsig = rcodec.verify_receipt_cli(
                w75_path, forged_sig_pcr2, pubkey=pk_a, min_epoch=100
            )
            st_fsig = daemon75.verify_frame(forged_sig_pcr2)
            if (
                cli_fsig.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
                or st_fsig.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
            ):
                failures.append(
                    f"SELF_TEST_PCR2_FORGED_SIG_SURVIVED: cli={cli_fsig}, st={st_fsig}"
                )

            # Tamper 8: Stale `epoch_id = 99 < min_epoch = 100` replay (validly signed & SHA-256-sealed) -> EXIT 1
            case_starts.append(len(failures))
            stale_pcr2 = rcodec.encode_receipt_pcr_v2(
                w75, z2=rec75["z2"], epoch_id=99, signing_seed=seed_a
            )
            cli_stale = rcodec.verify_receipt_cli(
                w75_path, stale_pcr2, pubkey=pk_a, min_epoch=100
            )
            st_stale = daemon75.verify_frame(stale_pcr2)
            if (
                cli_stale.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
                or st_stale.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
            ):
                failures.append(
                    f"SELF_TEST_PCR2_STALE_EPOCH_SURVIVED: cli={cli_stale}, st={st_stale}"
                )

            # Tamper 9: Unsigned downgrade (`PLATPCR1` and unsigned `PLATPCR2` when `--pubkey` is set) -> EXIT 1
            case_starts.append(len(failures))
            unsigned_pcr2 = rcodec.encode_receipt_pcr_v2(
                w75, z2=rec75["z2"], epoch_id=100, signing_seed=None
            )
            cli_ug1 = rcodec.verify_receipt_cli(
                w75_path, r75, pubkey=pk_a, min_epoch=100
            )
            cli_ug2 = rcodec.verify_receipt_cli(
                w75_path, unsigned_pcr2, pubkey=pk_a, min_epoch=100
            )
            st_ug1 = daemon75.verify_frame(r75)
            st_ug2 = daemon75.verify_frame(unsigned_pcr2)
            if any(
                d.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
                for d in (cli_ug1, cli_ug2, st_ug1, st_ug2)
            ):
                failures.append(
                    f"SELF_TEST_PCR2_UNSIGNED_DOWNGRADE_SURVIVED: {(cli_ug1, cli_ug2, st_ug1, st_ug2)}"
                )

            # Tamper 10: 11-byte zigzag-LEB128 varint overflow (`0x80 * 10 + 0x01`, validly signed) -> EXIT 1
            case_starts.append(len(failures))
            varint_11b_payload = (
                bytes([rcodec.SLOT_DECISION_PASS_QUANTIZED])
                + (b"\x80" * 10 + b"\x01")
                + b"".join(rcodec.encode_zigzag_leb128_i64(v) for v in rec75["z2"][1:])
                + b"".join(rcodec.encode_zigzag_leb128_i128(c) for c in [4, -1])
            )
            pcr2_11b = _seal_custom_pcr2_frame(
                rcodec,
                mode=rcodec.PCR_MODE_SINGLE_SLOT,
                overall_decision=rcodec.SLOT_DECISION_PASS_QUANTIZED,
                auth_flags=rcodec.PCR2_AUTH_ED25519,
                halted_slot=rcodec.NO_HALTED_SLOT,
                d2=rec75["d2"],
                k=rec75["k"],
                n_slots=1,
                epoch_id=100,
                weights_sha256=w75_sha,
                pubkey=pk_a,
                payload=varint_11b_payload,
                signing_seed=seed_a,
            )
            cli_v11 = rcodec.verify_receipt_cli(
                w75_path, pcr2_11b, pubkey=pk_a, min_epoch=100
            )
            st_v11 = daemon75.verify_frame(pcr2_11b)
            if (
                cli_v11.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
                or st_v11.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
            ):
                failures.append(
                    f"SELF_TEST_PCR2_11BYTE_VARINT_SURVIVED: cli={cli_v11}, st={st_v11}"
                )

            # Tamper 11: 10th-byte `0x02 > 0x01` overflow bits & non-canonical overlong `0x80 0x00` varint -> EXIT 1
            case_starts.append(len(failures))
            varint_10th_ovf_payload = (
                bytes([rcodec.SLOT_DECISION_PASS_QUANTIZED])
                + (b"\x80" * 9 + b"\x02")
                + b"".join(rcodec.encode_zigzag_leb128_i64(v) for v in rec75["z2"][1:])
                + b"".join(rcodec.encode_zigzag_leb128_i128(c) for c in [4, -1])
            )
            varint_overlong_payload = (
                bytes([rcodec.SLOT_DECISION_PASS_QUANTIZED])
                + b"\x80\x00"
                + b"".join(rcodec.encode_zigzag_leb128_i64(v) for v in rec75["z2"][1:])
                + b"".join(rcodec.encode_zigzag_leb128_i128(c) for c in [4, -1])
            )
            pcr2_10ovf = _seal_custom_pcr2_frame(
                rcodec,
                mode=rcodec.PCR_MODE_SINGLE_SLOT,
                overall_decision=rcodec.SLOT_DECISION_PASS_QUANTIZED,
                auth_flags=rcodec.PCR2_AUTH_ED25519,
                halted_slot=rcodec.NO_HALTED_SLOT,
                d2=rec75["d2"],
                k=rec75["k"],
                n_slots=1,
                epoch_id=100,
                weights_sha256=w75_sha,
                pubkey=pk_a,
                payload=varint_10th_ovf_payload,
                signing_seed=seed_a,
            )
            pcr2_overlong = _seal_custom_pcr2_frame(
                rcodec,
                mode=rcodec.PCR_MODE_SINGLE_SLOT,
                overall_decision=rcodec.SLOT_DECISION_PASS_QUANTIZED,
                auth_flags=rcodec.PCR2_AUTH_ED25519,
                halted_slot=rcodec.NO_HALTED_SLOT,
                d2=rec75["d2"],
                k=rec75["k"],
                n_slots=1,
                epoch_id=100,
                weights_sha256=w75_sha,
                pubkey=pk_a,
                payload=varint_overlong_payload,
                signing_seed=seed_a,
            )
            cli_10ovf = rcodec.verify_receipt_cli(
                w75_path, pcr2_10ovf, pubkey=pk_a, min_epoch=100
            )
            cli_ovl = rcodec.verify_receipt_cli(
                w75_path, pcr2_overlong, pubkey=pk_a, min_epoch=100
            )
            st_10ovf = daemon75.verify_frame(pcr2_10ovf)
            st_ovl = daemon75.verify_frame(pcr2_overlong)
            if any(
                d.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
                for d in (cli_10ovf, cli_ovl, st_10ovf, st_ovl)
            ):
                failures.append(
                    f"SELF_TEST_PCR2_NONCANONICAL_VARINT_SURVIVED: {(cli_10ovf, cli_ovl, st_10ovf, st_ovl)}"
                )

            # Tamper 12: Oversized `MAX_STREAM_FRAME_BYTES + 1` & zero-len `0` stream headers + HybridBus forged `PassPacket`
            case_starts.append(len(failures))
            st_zero = daemon75.send_raw_length_header_only(0)
            st_huge = daemon75.send_raw_length_header_only(
                rcodec.MAX_STREAM_FRAME_BYTES + 1
            )
            # Immediately verify honest `PLATPCR2` frame to prove daemon survived all 11 prior tamper frames!
            st_recover = daemon75.verify_frame(honest_pcr2)
            if (
                st_zero.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
                or st_huge.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
                or st_recover.get("exit_code") != rcodec.EXIT_OK
                or not daemon75.is_alive
            ):
                failures.append(
                    f"SELF_TEST_STREAM_FRAMING_OR_SURVIVAL_FAILED: zero={st_zero}, huge={st_huge}, rec={st_recover}"
                )

        # Also verify signed `PLATPCR2` forged `PassPacket` on `vec_95` (`FallbackText` slot 1 in-span shift) -> EXIT 2
        w95_hyb = rcodec.encode_weights_pcrw(
            Q=rec95["Q"],
            W=rec95["W"],
            W_span=rec95["W_span"],
            mu_span=rec95["mu_span"],
            H_slots=rec95["bus_H"],
            G_slots=rec95["bus_G"],
            s=rec95["s"],
            s_mah=rec95["s_mah"],
            s_span=rec95["s_span"],
            q=rec95["q"],
            tau_slots=rec95["bus_tau"],
            eps_mah_sq=rec95["eps_mah_sq"],
            eps_iso_sq=rec95["eps_iso_sq"],
            eps_null_sq=rec95["eps_null_sq"],
            eps_span_sq=rec95["eps_span_sq"],
        )
        flat_z95 = [val for row in rec95["bus_z2_slots"] for val in row]
        forged95_pcr2 = rcodec.encode_receipt_pcr_v2_raw(
            mode=rcodec.PCR_MODE_MULTISLOT,
            overall_decision=rcodec.MULTI_OVERALL_PASS_PACKET,
            halted_slot=rcodec.NO_HALTED_SLOT,
            d2=rec95["d2"],
            k=rec95["k"],
            n_slots=4,
            epoch_id=100,
            weights_sha256=hashlib.sha256(w95_hyb).digest(),
            signing_seed=seed_a,
            slot_decisions=[rcodec.SLOT_DECISION_PASS_QUANTIZED] * 4,
            z2_slots=flat_z95,
            claimed_codes=[5, 0, 5, 10, 5, 0, 5, 0],
        )
        with rcodec.StreamReceiptVerifier(
            w95_hyb, pubkey=pk_a, min_epoch=100
        ) as daemon95:
            st_f95 = daemon95.verify_frame(forged95_pcr2)
        if st_f95.get("exit_code") != rcodec.EXIT_DECISION_MISMATCH:
            failures.append(f"SELF_TEST_PCR2_HYBRID_FORGED_SURVIVED: {st_f95}")

        # --- v0.6 Multi-Producer `--keyring` & `8192`-D Live Tamper Vectors (13..18) ---
        seed_c = hashlib.sha256(b"platonic-tamper-seed-C-unregistered").digest()
        pk_c = rcodec.ed25519_pubkey_from_seed_py(seed_c)
        two_spokes = [
            {
                "spoke_id": "spoke_A_75",
                "pubkey": pk_a,
                "weights_pcrw": w75,
                "min_epoch": 100,
            },
            {
                "spoke_id": "spoke_B_79",
                "pubkey": pk_b,
                "weights_pcrw": w79,
                "min_epoch": 100,
            },
        ]
        kr_two_path = rcodec.write_keyring_bundle_dir(
            tmp / "kr_two_bundle", two_spokes, monotonic_epochs=True
        )
        # The one-shot program refuses a keyring with `monotonic_epochs` and no state file before it reads
        # the receipt. Its cases use the same two producers without that flag.
        kr_once_path = rcodec.write_keyring_bundle_dir(tmp / "kr_once_bundle", two_spokes)

        with rcodec.KeyringStreamReceiptVerifier(
            kr_two_path, monotonic_epochs=True
        ) as kr_daemon:
            # Tamper 13: Cross-spoke weight spoofing (`seed_a` validly signs receipt over `w79`) -> EXIT 1
            case_starts.append(len(failures))
            a_ep105 = rcodec.encode_receipt_pcr_v2(
                w75, z2=rec75["z2"], epoch_id=105, signing_seed=seed_a
            )
            cli_a105 = rcodec.verify_receipt_keyring_cli(kr_once_path, a_ep105)
            if cli_a105.get("exit_code") != rcodec.EXIT_OK:
                failures.append(f"SELF_TEST_KEYRING_HONEST_REFUSED: cli={cli_a105}")
            spoof_cross = rcodec.encode_receipt_pcr_v2(
                w79, z2=rec79["z2"], epoch_id=105, signing_seed=seed_a
            )
            cli_cross = rcodec.verify_receipt_keyring_cli(kr_once_path, spoof_cross)
            st_cross = kr_daemon.verify_frame(spoof_cross)
            if (
                cli_cross.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
                or cli_cross.get("error") != "ERR_KEYRING_WEIGHTS_UNAUTHORIZED"
                or st_cross.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
            ):
                failures.append(
                    f"SELF_TEST_KEYRING_CROSS_SPOKE_SPOOF_SURVIVED: cli={cli_cross}, st={st_cross}"
                )

            # Tamper 14: Unregistered producer key (`seed_c`, `pk_c` not in keyring) -> EXIT 1
            case_starts.append(len(failures))
            unreg_pcr2 = rcodec.encode_receipt_pcr_v2(
                w75, z2=rec75["z2"], epoch_id=105, signing_seed=seed_c
            )
            cli_unreg = rcodec.verify_receipt_keyring_cli(kr_once_path, unreg_pcr2)
            st_unreg = kr_daemon.verify_frame(unreg_pcr2)
            if (
                len(pk_c) != 32
                or cli_unreg.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
                or cli_unreg.get("error") != "ERR_KEYRING_UNKNOWN_PUBKEY"
                or st_unreg.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
            ):
                failures.append(
                    f"SELF_TEST_KEYRING_UNREGISTERED_PUBKEY_SURVIVED: cli={cli_unreg}, st={st_unreg}"
                )

            # Tamper 15: Per-spoke `--monotonic-epochs` replay rejection + independent spoke B progression
            case_starts.append(len(failures))
            a_ep104 = rcodec.encode_receipt_pcr_v2(
                w75, z2=rec75["z2"], epoch_id=104, signing_seed=seed_a
            )
            a_ep106 = rcodec.encode_receipt_pcr_v2(
                w75, z2=rec75["z2"], epoch_id=106, signing_seed=seed_a
            )
            b_ep100 = rcodec.encode_receipt_pcr_v2(
                w79, z2=rec79["z2"], epoch_id=100, signing_seed=seed_b
            )
            st_a105_ok = kr_daemon.verify_frame(a_ep105)
            st_a105_replay = kr_daemon.verify_frame(a_ep105)
            st_a104_regress = kr_daemon.verify_frame(a_ep104)
            st_b100_indep = kr_daemon.verify_frame(b_ep100)
            st_a106_next = kr_daemon.verify_frame(a_ep106)
            if (
                st_a105_ok.get("exit_code") != rcodec.EXIT_OK
                or st_a105_replay.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
                or st_a104_regress.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
                or st_b100_indep.get("exit_code") != rcodec.EXIT_OK
                or st_b100_indep.get("spoke_id") != "spoke_B_79"
                or st_a106_next.get("exit_code") != rcodec.EXIT_OK
            ):
                failures.append(
                    "SELF_TEST_KEYRING_MONOTONIC_EPOCH_FAILED: "
                    f"{(st_a105_ok, st_a105_replay, st_a104_regress, st_b100_indep, st_a106_next)}"
                )

            # Tamper 16: `--keyring` unsigned downgrade (`PLATPCR1` and unsigned `PLATPCR2`) -> EXIT 1
            case_starts.append(len(failures))
            cli_kr_ug1 = rcodec.verify_receipt_keyring_cli(kr_once_path, r75)
            cli_kr_ug2 = rcodec.verify_receipt_keyring_cli(kr_once_path, unsigned_pcr2)
            st_kr_ug1 = kr_daemon.verify_frame(r75)
            st_kr_ug2 = kr_daemon.verify_frame(unsigned_pcr2)
            if (
                any(
                    d.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
                    for d in (cli_kr_ug1, cli_kr_ug2, st_kr_ug1, st_kr_ug2)
                )
                or cli_kr_ug1.get("error") != "ERR_PCR_UNSIGNED_DOWNGRADE"
                or cli_kr_ug2.get("error") != "ERR_PCR2_MISSING_SIGNATURE"
            ):
                failures.append(
                    "SELF_TEST_KEYRING_UNSIGNED_DOWNGRADE_SURVIVED: "
                    f"{(cli_kr_ug1, cli_kr_ug2, st_kr_ug1, st_kr_ug2)}"
                )

        # Tamper 17: Tampered `keyring.json` `.pcrw` SHA-256 pin & duplicate `pubkey` -> EXIT 1
        case_starts.append(len(failures))
        kr_manifest = json.loads(kr_once_path.read_text(encoding="utf-8"))
        kr_bad_pin = copy.deepcopy(kr_manifest)
        orig_pin = kr_bad_pin["spokes"][0]["weights_sha256"]
        kr_bad_pin["spokes"][0]["weights_sha256"] = (
            "0" if orig_pin[0] != "0" else "1"
        ) + orig_pin[1:]
        kr_bad_pin_path = kr_once_path.parent / "keyring_bad_pin.json"
        kr_bad_pin_path.write_text(json.dumps(kr_bad_pin), encoding="utf-8")

        kr_dup_pk = copy.deepcopy(kr_manifest)
        kr_dup_pk["spokes"][1]["pubkey"] = kr_dup_pk["spokes"][0]["pubkey"]
        kr_dup_pk_path = kr_once_path.parent / "keyring_dup_pk.json"
        kr_dup_pk_path.write_text(json.dumps(kr_dup_pk), encoding="utf-8")

        cli_bad_pin = rcodec.verify_receipt_keyring_cli(kr_bad_pin_path, honest_pcr2)
        cli_dup_pk = rcodec.verify_receipt_keyring_cli(kr_dup_pk_path, honest_pcr2)
        if (
            cli_bad_pin.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
            or cli_bad_pin.get("error") != "ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH"
            or cli_dup_pk.get("exit_code") != rcodec.EXIT_TAMPER_OR_CORRUPT
            or cli_dup_pk.get("error") != "ERR_KEYRING_DUPLICATE_PUBKEY"
        ):
            failures.append(
                f"SELF_TEST_KEYRING_MANIFEST_TAMPER_SURVIVED: pin={cli_bad_pin}, dup={cli_dup_pk}"
            )

        # Tamper 18: Live `8192`-D `--keyring` forged `PassQuantized` on `RejectNullAnomaly` spike -> EXIT 2
        case_starts.append(len(failures))
        hi8192 = _build_frontier_high_dim_py(8192, 5000, 5)
        seed_8192 = hashlib.sha256(b"platonic-tamper-8192-spoke").digest()
        pk_8192 = rcodec.ed25519_pubkey_from_seed_py(seed_8192)
        w8192 = rcodec.encode_weights_pcrw(
            Q=hi8192["Q"],
            W=hi8192["W"],
            W_span=hi8192["W_span"],
            mu_span=hi8192["mu_span"],
            h=hi8192["h"],
            g=hi8192["g"],
            s=hi8192["s"],
            s_mah=hi8192["s_mah"],
            s_span=hi8192["s_span"],
            q=hi8192["q"],
            tau=hi8192["tau"],
            eps_mah_sq=hi8192["eps_mah_sq"],
            eps_iso_sq=hi8192["eps_iso_sq"],
            eps_null_sq=hi8192["eps_null_sq"],
            eps_span_sq=hi8192["eps_span_sq"],
        )
        forged_8192 = rcodec.encode_receipt_pcr_v2_raw(
            mode=rcodec.PCR_MODE_SINGLE_SLOT,
            overall_decision=rcodec.SLOT_DECISION_PASS_QUANTIZED,
            halted_slot=rcodec.NO_HALTED_SLOT,
            d2=8192,
            k=8,
            n_slots=1,
            epoch_id=200,
            weights_sha256=hashlib.sha256(w8192).digest(),
            signing_seed=seed_8192,
            slot_decisions=[rcodec.SLOT_DECISION_PASS_QUANTIZED],
            z2_slots=list(hi8192["z2"]),
            claimed_codes=[0] * 8,
        )
        honest_8192 = rcodec.encode_receipt_pcr_v2(
            w8192, z2=hi8192["z2"], epoch_id=201, signing_seed=seed_8192
        )
        spokes_8192 = [
            {
                "spoke_id": "spoke_qwen25_72b_8192",
                "pubkey": pk_8192,
                "weights_pcrw": w8192,
                "min_epoch": 200,
            }
        ]
        cli_f8192 = rcodec.verify_receipt_keyring_cli(spokes_8192, forged_8192)
        with rcodec.KeyringStreamReceiptVerifier(
            spokes_8192, monotonic_epochs=True
        ) as daemon8192:
            st_f8192 = daemon8192.verify_frame(forged_8192)
            st_ok8192 = daemon8192.verify_frame(honest_8192)
            alive8192 = daemon8192.is_alive
        if (
            cli_f8192.get("exit_code") != rcodec.EXIT_DECISION_MISMATCH
            or st_f8192.get("exit_code") != rcodec.EXIT_DECISION_MISMATCH
            or st_ok8192.get("exit_code") != rcodec.EXIT_OK
            or st_ok8192.get("decision") != "RejectNullAnomaly"
            or not alive8192
        ):
            failures.append(
                f"SELF_TEST_KEYRING_8192_FORGED_SURVIVED: cli={cli_f8192}, st={st_f8192}, rec={st_ok8192}"
            )

    case_ends = case_starts[1:] + [len(failures)]
    n_refused = sum(start == end for start, end in zip(case_starts, case_ends))
    return failures, len(case_starts), n_refused


def run_self_test(
    records: List[Dict[str, Any]],
    rc: ModuleType,
    fc: ModuleType,
    mc: ModuleType,
    fast: ModuleType,
    dsc: Optional[ModuleType] = None,
    ohc: Optional[ModuleType] = None,
    fhc: Optional[ModuleType] = None,
    rcodec: Optional[ModuleType] = None,
    fixture_path: Optional[Path] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """Verify clean 120/120 + 15/15 v2 5-way + MT batch parity and prove 82 adversarial_tamper_vectors are rejected."""
    if dsc is None or ohc is None or fhc is None or rcodec is None:
        _rc, _fc, _mc, dsc_l, ohc_l, fhc_l, rcodec_l, _fast = load_platonic_v06_modules()
        dsc = dsc or dsc_l
        ohc = ohc or ohc_l
        fhc = fhc or fhc_l
        rcodec = rcodec or rcodec_l

    records, v2_records = split_grid_and_v2_records(records)

    failures: List[str] = []
    base_eval = default_five_way_evaluator(rc, fc, mc, dsc, ohc, rcodec, fast, fhc=fhc)
    batch_fn = lambda recs: verify_batch_group(
        recs, fc, mc, fast, dsc=dsc, ohc=ohc, fhc=fhc, rcodec=rcodec
    )
    clean_errs, summary = verify_records(records, base_eval, batch_verifier=batch_fn)
    if clean_errs:
        return [f"SELF_TEST_CLEAN_FAILED: {e}" for e in clean_errs], summary

    if summary["rust_fastpath_records"] != EXPECTED_RECORD_COUNT - len(INTENTIONAL_OVERFLOW_IDS):
        failures.append(
            f"SELF_TEST_UNEXPECTED_FASTPATH_COUNT: {summary['rust_fastpath_records']}"
        )
    if summary["rust_overflow_escalated_records"] != len(INTENTIONAL_OVERFLOW_IDS):
        failures.append(
            f"SELF_TEST_UNEXPECTED_OVERFLOW_COUNT: {summary['rust_overflow_escalated_records']}"
        )
    expected_cli_ovf = len(PCR_REPLAY_OVERFLOW_IDS)
    expected_verified = EXPECTED_RECORD_COUNT - expected_cli_ovf - len(PCR_WEIGHTS_OVERFLOW_IDS)
    if summary["weights_refused_records"] != len(PCR_WEIGHTS_OVERFLOW_IDS):
        failures.append(
            f"SELF_TEST_UNEXPECTED_WEIGHTS_REFUSED_COUNT: {summary['weights_refused_records']}"
        )
    if summary["cli_verified_records"] != expected_verified:
        failures.append(
            f"SELF_TEST_UNEXPECTED_CLI_VERIFIED_COUNT: {summary['cli_verified_records']}"
        )
    if summary["cli_overflow_records"] != expected_cli_ovf:
        failures.append(
            f"SELF_TEST_UNEXPECTED_CLI_OVERFLOW_COUNT: {summary['cli_overflow_records']}"
        )
    if summary["stream_verified_records"] != expected_verified:
        failures.append(
            f"SELF_TEST_UNEXPECTED_STREAM_VERIFIED_COUNT: {summary['stream_verified_records']}"
        )
    if summary["stream_overflow_records"] != expected_cli_ovf:
        failures.append(
            f"SELF_TEST_UNEXPECTED_STREAM_OVERFLOW_COUNT: {summary['stream_overflow_records']}"
        )

    # Guard check: ediv_int must reject non-positive step q <= 0 in both Python and Rust FFI
    for bad_q in (0, -4):
        for mod_label, fn in (("firewall_cert", fc.ediv_int), ("fast_cert", fast.ediv_int)):
            try:
                fn(-5, bad_q)
                failures.append(f"SELF_TEST_EDIV_GUARD_MISSED[{mod_label}, q={bad_q}]")
            except ValueError as exc:
                if "ERR_INVALID_STEP" not in str(exc):
                    failures.append(
                        f"SELF_TEST_EDIV_WRONG_ERROR[{mod_label}, q={bad_q}]: {exc}"
                    )

    pinned_sha = summary["stream_sha256"]

    # Determinism check: second full 5-way + MT batch evaluation must produce identical digest
    re_errs, re_summary = verify_records(
        records, base_eval, expected_digest=pinned_sha, batch_verifier=batch_fn
    )
    if re_errs or re_summary["stream_sha256"] != pinned_sha:
        failures.append(f"SELF_TEST_NONDETERMINISTIC_DIGEST: {re_errs}")

    # Batch fastpath-count tamper self-checks (`v0.3`, `v0.4`, and `v0.5` MT `std::thread::scope`)
    bad_batch_errs = verify_batch_group(
        records, fc, mc, fast, dsc=dsc, ohc=ohc, expected_fw_fp=3, expected_mah_fp=5
    )
    if not any(e.startswith("ERR_BATCH_MAH_FASTPATH_COUNT") for e in bad_batch_errs):
        failures.append(f"SELF_TEST_BATCH_ESCALATION_COUNT_MISSED: {bad_batch_errs}")

    bad_mt_batch_errs = verify_batch_group(
        records,
        fc,
        mc,
        fast,
        dsc=dsc,
        ohc=ohc,
        fhc=fhc,
        expected_mt_dual_fp=5,
        expected_mt_pf_fp=5,
        expected_sparse_mt_fp=5,
        expected_outlier_mt_fp=5,
    )
    if not (
        any(e.startswith("ERR_MT_V04_DUAL_FASTPATH_COUNT") for e in bad_mt_batch_errs)
        and any(e.startswith("ERR_MT_V04_PF_FASTPATH_COUNT") for e in bad_mt_batch_errs)
        and any(e.startswith("ERR_SPARSE_MT_FASTPATH_COUNT") for e in bad_mt_batch_errs)
        and any(e.startswith("ERR_OUTLIER_MT_FASTPATH_COUNT") for e in bad_mt_batch_errs)
    ):
        failures.append(f"SELF_TEST_MT_BATCH_ESCALATION_COUNT_MISSED: {bad_mt_batch_errs}")

    # A running program that gives a wrong epoch from its second receipt on must fail every later row
    def _wrong_from_the_second_receipt(client: Any) -> Any:
        class Wrong(client):  # type: ignore[misc]
            def verify_frames(self, *args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
                first, *later = super().verify_frames(*args, **kwargs)
                return [first, *({**answer, "epoch_id": 0} for answer in later)]

        return Wrong

    wrong_clients = {
        name: _wrong_from_the_second_receipt(getattr(rcodec, name))
        for name in ("StreamReceiptVerifier", "KeyringStreamReceiptVerifier")
    }
    late_fault_errs = verify_batch_group(
        records, fc, mc, fast, dsc=dsc, ohc=ohc, fhc=fhc, rcodec=SimpleNamespace(**{**vars(rcodec), **wrong_clients})
    )
    for expected in (
        *(f"ERR_STREAM_PIPELINE_ROW[{idx_row}]" for idx_row in (1, 2, 3)),
        "ERR_STREAM_PIPELINE_POST_OVF_RECOVERY",
        *(f"ERR_KEYRING_STREAM_ROW[{idx_row}]" for idx_row in (1, 2, 3)),
        *(f"ERR_KEYRING_STREAM_POST_OVF_RECOVERY[{idx_row}]" for idx_row in (5, 6)),
    ):
        if not any(e.startswith(expected) for e in late_fault_errs):
            failures.append(f"SELF_TEST_LATE_STREAM_FAULT_MISSED[{expected}]: {late_fault_errs}")

    # Cache deterministic 5-way baseline outputs per canonical input JSON so semantic tamper vectors run fast
    base_cache: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        ik = json.dumps(rec["input"], sort_keys=True, separators=(",", ":"))
        base_cache[ik] = base_eval(rec["input"])

    def _cached_base(inp: Dict[str, Any]) -> Dict[str, Any]:
        ik = json.dumps(inp, sort_keys=True, separators=(",", ":"))
        cached = base_cache.get(ik)
        return copy.deepcopy(cached) if cached is not None else base_eval(inp)

    def make_py_tamper_vector(override_fn: Callable[[Dict[str, Any], Dict[str, Any]], None]):
        def tamper_eval(inp: Dict[str, Any]) -> Dict[str, Any]:
            full = _cached_base(inp)
            override_fn(inp, full["python"])
            return full

        return tamper_eval

    def make_full_tamper_vector(override_fn: Callable[[Dict[str, Any], Dict[str, Any]], None]):
        def tamper_eval(inp: Dict[str, Any]) -> Dict[str, Any]:
            full = _cached_base(inp)
            override_fn(inp, full)
            return full

        return tamper_eval

    def _mut_trunc_div(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        q = inp["q"]
        if q > 0:
            code_bad = [int(val / q) for val in py["u2"]]
            py["quantized_u2"] = code_bad
            if py["null_residual_sq"] <= inp["eps_null_sq"]:
                h = inp["h"]
                m_eff = (
                    rc.dot(h, rc.vecScale(q, code_bad))
                    - q * rc.l1Norm(h)
                    - inp["tau"]
                )
                if 0 <= m_eff and rc.normSq(h) * inp["eps_align_sq"] <= m_eff * m_eff:
                    py["firewall_decision"] = "PassQuantized"
                    py["firewall_code"] = code_bad
                else:
                    py["firewall_decision"] = "AbstainMargin"
                    py["firewall_code"] = None
                py["fasteval_firewall_decision"] = py["firewall_decision"]
                py["fasteval_firewall_code"] = py["firewall_code"]

    def _mut_drop_l1_slack(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        q = inp["q"]
        if py["null_residual_sq"] <= inp["eps_null_sq"] and q > 0:
            code = [val // q for val in py["u2"]]
            h = inp["h"]
            m_bad = rc.dot(h, rc.vecScale(q, code)) - inp["tau"]
            if 0 <= m_bad and rc.normSq(h) * inp["eps_align_sq"] <= m_bad * m_bad:
                py["firewall_decision"] = "PassQuantized"
                py["firewall_code"] = code
                py["fasteval_firewall_decision"] = "PassQuantized"
                py["fasteval_firewall_code"] = code

    def _mut_swap_fw_priority(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        q = inp["q"]
        if q <= 0:
            py["firewall_decision"] = "AbstainMargin"
            py["firewall_code"] = None
        else:
            code = [val // q for val in py["u2"]]
            h = inp["h"]
            m_eff = rc.dot(h, rc.vecScale(q, code)) - q * rc.l1Norm(h) - inp["tau"]
            if not (0 <= m_eff and rc.normSq(h) * inp["eps_align_sq"] <= m_eff * m_eff):
                py["firewall_decision"] = "AbstainMargin"
                py["firewall_code"] = None
            elif py["null_residual_sq"] > inp["eps_null_sq"]:
                py["firewall_decision"] = "RejectNullAnomaly"
                py["firewall_code"] = None
            else:
                py["firewall_decision"] = "PassQuantized"
                py["firewall_code"] = code
        py["fasteval_firewall_decision"] = py["firewall_decision"]
        py["fasteval_firewall_code"] = py["firewall_code"]

    def _mut_drop_q_pos_guard(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        q = inp["q"]
        if py["null_residual_sq"] <= inp["eps_null_sq"] and q == 0:
            h = inp["h"]
            code = [0 for _ in py["u2"]]
            m_eff = -inp["tau"]
            if 0 <= m_eff and rc.normSq(h) * inp["eps_align_sq"] <= m_eff * m_eff:
                py["firewall_decision"] = "PassQuantized"
                py["firewall_code"] = code
                py["fasteval_firewall_decision"] = "PassQuantized"
                py["fasteval_firewall_code"] = code

    def _mut_poly_any(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        u2 = py["u2"]
        H = inp["H"]
        ptau = inp["poly_tau"]
        eps_sq = inp["eps_align_sq"]
        py["polyhedral_cert"] = any(
            (rc.dot(H[r], u2) - ptau[r] >= 0)
            and (
                rc.normSq(H[r]) * eps_sq
                <= (rc.dot(H[r], u2) - ptau[r]) * (rc.dot(H[r], u2) - ptau[r])
            )
            for r in range(len(H))
        )

    def _mut_sae_dead_drop_nonneg(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        u2 = py["u2"]
        D = inp["D"]
        bias = inp["sae_bias"]
        eps_sq = inp["eps_align_sq"]
        py["sae_dead_certs"] = [
            bool(
                rc.normSq(D[r]) * eps_sq
                <= (bias[r] - rc.dot(D[r], u2)) * (bias[r] - rc.dot(D[r], u2))
            )
            for r in range(len(D))
        ]

    def _mut_sae_dead_strict_lt(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        u2 = py["u2"]
        D = inp["D"]
        bias = inp["sae_bias"]
        eps_sq = inp["eps_align_sq"]
        py["sae_dead_certs"] = [
            bool(
                (bias[r] - rc.dot(D[r], u2) >= 0)
                and (
                    rc.normSq(D[r]) * eps_sq
                    < (bias[r] - rc.dot(D[r], u2)) * (bias[r] - rc.dot(D[r], u2))
                )
            )
            for r in range(len(D))
        ]

    def _mut_sae_active_drop_lb_nonneg(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        u2 = py["u2"]
        D = inp["D"]
        bias = inp["sae_bias"]
        lbs = inp["sae_active_lbs"]
        eps_sq = inp["eps_align_sq"]
        py["sae_active_certs"] = [
            bool(
                (rc.dot(D[r], u2) - bias[r] - lbs[r] >= 0)
                and (
                    rc.normSq(D[r]) * eps_sq
                    <= (rc.dot(D[r], u2) - bias[r] - lbs[r]) ** 2
                )
            )
            for r in range(len(D))
        ]

    def _mut_u256_off_by_one(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        q = inp["q"]
        if py["null_residual_sq"] <= inp["eps_null_sq"] and q > 0:
            code = [val // q for val in py["u2"]]
            h = inp["h"]
            m_eff = rc.dot(h, rc.vecScale(q, code)) - q * rc.l1Norm(h) - inp["tau"]
            lhs = rc.normSq(h) * inp["eps_align_sq"]
            rhs = m_eff * m_eff
            if lhs > (1 << 200) and 0 <= m_eff and (lhs >> 64) <= (rhs >> 64):
                py["firewall_decision"] = "PassQuantized"
                py["firewall_code"] = code

    def _mut_rust_divergence(inp: Dict[str, Any], full: Dict[str, Any]) -> None:
        rs = full["rust"]
        if inp["eps_align_sq"] > (1 << 100) and rs["firewall_decision"] == "AbstainMargin":
            rs["firewall_decision"] = "PassQuantized"
            rs["firewall_code"] = [0 for _ in inp["h"]]

    # v0.3 semantic tamper vectors (20..28)
    def _mut_tt_drop_mbound_nonneg(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        x_sq = inp["two_term_x_sq"]
        y_sq = inp["two_term_y_sq"]
        m_b = inp["two_term_m_bound"]
        m_sq = m_b * m_b
        diff = m_sq - x_sq - y_sq
        py["two_term_sqrt_free_cert"] = bool(diff >= 0 and 4 * x_sq * y_sq <= diff * diff)

    def _mut_tt_drop_sum_guard(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        x_sq = inp["two_term_x_sq"]
        y_sq = inp["two_term_y_sq"]
        m_b = inp["two_term_m_bound"]
        diff = m_b * m_b - x_sq - y_sq
        py["two_term_sqrt_free_cert"] = bool(0 <= m_b and 4 * x_sq * y_sq <= diff * diff)

    def _mut_tt_drop_cross_term(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        x_sq = inp["two_term_x_sq"]
        y_sq = inp["two_term_y_sq"]
        m_b = inp["two_term_m_bound"]
        py["two_term_sqrt_free_cert"] = bool(0 <= m_b and x_sq + y_sq <= m_b * m_b)

    def _mut_mah_u512_low_limbs_drop(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        u2 = py["u2"]
        m2 = rc.dot(inp["h"], u2) - inp["tau"]
        m_b = inp["s_mah"] * m2
        if 0 <= m2 and 0 <= m_b:
            x_sq = rc.normSq(inp["g"]) * inp["eps_mah_sq"]
            y_sq = rc.normSq(py["dual_decomp_residual"]) * inp["eps_iso_sq"]
            diff = m_b * m_b - x_sq - y_sq
            if diff >= 0 and (4 * x_sq * y_sq) > (1 << 256):
                if ((4 * x_sq * y_sq) >> 140) <= ((diff * diff) >> 140):
                    py["mahalanobis_halfspace_cert"] = True

    def _mut_mah_drop_dual_decomp_res(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        u2 = py["u2"]
        m2 = rc.dot(inp["h"], u2) - inp["tau"]
        py["mahalanobis_halfspace_cert"] = bool(
            0 <= m2
            and mc.two_term_sqrt_free_cert(
                rc.normSq(inp["g"]) * inp["eps_mah_sq"],
                0,
                inp["s_mah"] * m2,
            )
        )

    def _mut_mah_poly_any(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        H = inp["H"]
        G = inp["G"]
        ptau = inp["poly_tau"]
        py["mahalanobis_polyhedral_cert"] = any(
            mc.mahalanobis_halfspace_cert(
                inp["Q"],
                inp["W"],
                H[j],
                G[j],
                inp["s_mah"],
                ptau[j],
                inp["eps_mah_sq"],
                inp["eps_iso_sq"],
                inp["z2"],
            )
            for j in range(len(H))
        )

    def _mut_facet_drop_m2_nonneg(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        m2 = rc.dot(inp["h"], py["u2"]) - inp["tau"]
        py["facet_projected_halfspace_cert"] = bool(inp["eps_facet0_sq"] <= m2 * m2)

    def _mut_fasteval_reflection_diverge(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        if inp["k"] >= 8 and py["fasteval_mah_halfspace_cert"]:
            py["fasteval_mah_halfspace_cert"] = False

    def _mut_rust_mah_escalation_tamper(inp: Dict[str, Any], full: Dict[str, Any]) -> None:
        if not full["rust_fastpath"]["mahalanobis_polyhedral"]:
            full["rust"]["mahalanobis_polyhedral_cert"] = False

    # v0.4 semantic & CLI-oracle tamper vectors (29..38)
    def _mut_dual_fw_swap_priority(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        if (
            py["in_span_shift_sq"] > inp["eps_span_sq"]
            and py["null_residual_sq"] > inp["eps_null_sq"]
        ):
            py["dual_firewall_decision"] = "RejectInSpanShift"
            py["dual_firewall_code"] = None
            py["fasteval_dual_firewall_decision"] = "RejectInSpanShift"
            py["fasteval_dual_firewall_code"] = None

    def _mut_dual_fw_drop_in_span(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        if py["dual_firewall_decision"] == "RejectInSpanShift":
            dec, code = dsc.evaluate_dual_firewall(
                inp["Q"],
                inp["W"],
                inp["W_span"],
                inp["mu_span"],
                inp["h"],
                inp["g"],
                inp["s"],
                inp["s_mah"],
                inp["s_span"],
                inp["q"],
                inp["tau"],
                inp["eps_mah_sq"],
                inp["eps_iso_sq"],
                inp["eps_null_sq"],
                py["in_span_shift_sq"],
                inp["z2"],
            )
            py["dual_firewall_decision"] = dec
            py["dual_firewall_code"] = code
            py["fasteval_dual_firewall_decision"] = dec
            py["fasteval_dual_firewall_code"] = code

    def _mut_dual_fw_drop_s_span(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        bad_span = dsc.in_span_shift_sq(
            inp["W_span"], inp["mu_span"], 1, inp["Q"], inp["z2"]
        )
        py["in_span_shift_sq"] = bad_span
        py["fasteval_in_span_shift_sq"] = bad_span
        dec, code = dsc.evaluate_dual_firewall(
            inp["Q"],
            inp["W"],
            inp["W_span"],
            inp["mu_span"],
            inp["h"],
            inp["g"],
            inp["s"],
            inp["s_mah"],
            1,
            inp["q"],
            inp["tau"],
            inp["eps_mah_sq"],
            inp["eps_iso_sq"],
            inp["eps_null_sq"],
            inp["eps_span_sq"],
            inp["z2"],
        )
        py["dual_firewall_decision"] = dec
        py["dual_firewall_code"] = code
        py["fasteval_dual_firewall_decision"] = dec
        py["fasteval_dual_firewall_code"] = code

    def _mut_dual_fw_relax_eps_span_plus_one(
        inp: Dict[str, Any], py: Dict[str, Any]
    ) -> None:
        dec, code = dsc.evaluate_dual_firewall(
            inp["Q"],
            inp["W"],
            inp["W_span"],
            inp["mu_span"],
            inp["h"],
            inp["g"],
            inp["s"],
            inp["s_mah"],
            inp["s_span"],
            inp["q"],
            inp["tau"],
            inp["eps_mah_sq"],
            inp["eps_iso_sq"],
            inp["eps_null_sq"],
            inp["eps_span_sq"] + 1,
            inp["z2"],
        )
        py["dual_firewall_decision"] = dec
        py["dual_firewall_code"] = code
        py["fasteval_dual_firewall_decision"] = dec
        py["fasteval_dual_firewall_code"] = code

    def _mut_per_facet_any(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        wf = inp["W_facets"]
        gf = inp["G_facets"]
        H = inp["H"]
        ptau = inp["poly_tau"]
        ef = inp["eps_facet_mah_sq"]
        val = any(
            mc.mahalanobis_halfspace_cert(
                inp["Q"],
                wf[j],
                H[j],
                gf[j],
                inp["s_mah"],
                ptau[j],
                ef[j],
                inp["eps_iso_sq"],
                inp["z2"],
            )
            for j in range(len(H))
        )
        py["per_facet_mahalanobis_cert"] = val
        py["fasteval_per_facet_mahalanobis_cert"] = val

    def _mut_taylor_drop_mscaled_nonneg(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        s_rem = inp["taylor_s_rem"]
        j_mat = inp["taylor_j"]
        m_pull = inp["taylor_m_pull"]
        gw = inp["taylor_gamma_w"]
        v_w = rc.matVec(rc.transpose(j_mat), gw)
        lin_gain = inp["taylor_alpha"] * rc.dot(v_w, rc.matVec(m_pull, v_w))
        m_scaled = s_rem * (inp["taylor_base_readout"] + lin_gain - inp["taylor_tau_out"])
        py["taylor_steer_margin_cert"] = bool(
            0 < s_rem and rc.normSq(gw) * inp["taylor_eps_rem_sq"] <= m_scaled * m_scaled
        )

    def _mut_taylor_u512_low_limb_drop(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        s_rem = inp["taylor_s_rem"]
        j_mat = inp["taylor_j"]
        m_pull = inp["taylor_m_pull"]
        gw = inp["taylor_gamma_w"]
        v_w = rc.matVec(rc.transpose(j_mat), gw)
        lin_gain = inp["taylor_alpha"] * rc.dot(v_w, rc.matVec(m_pull, v_w))
        m_scaled = s_rem * (inp["taylor_base_readout"] + lin_gain - inp["taylor_tau_out"])
        lhs = rc.normSq(gw) * inp["taylor_eps_rem_sq"]
        rhs = m_scaled * m_scaled
        if 0 < s_rem and 0 <= m_scaled and rhs > (1 << 240):
            py["taylor_steer_margin_cert"] = bool((lhs >> 64) <= (rhs >> 64))

    def _mut_multislot_ignore_halt(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        if py["multislot_decision"] == "HaltedSlot":
            fake_pkt = [[0] * inp["k"] for _ in range(inp["bus_n_slots"])]
            py["multislot_decision"] = "PassPacket"
            py["multislot_packet"] = fake_pkt
            py["multislot_halted_slot"] = None
            py["fasteval_multislot_decision"] = "PassPacket"
            py["fasteval_multislot_packet"] = fake_pkt
            py["fasteval_multislot_halted_slot"] = None

    def _mut_rust_dual_fw_escalation_tamper(
        inp: Dict[str, Any], full: Dict[str, Any]
    ) -> None:
        if not full["rust_fastpath"]["evaluate_dual_firewall"]:
            if full["rust"]["dual_firewall_decision"] == "PassQuantized":
                full["rust"]["dual_firewall_decision"] = "AbstainMargin"
                full["rust"]["dual_firewall_code"] = None

    def _mut_cli_oracle_divergence(inp: Dict[str, Any], full: Dict[str, Any]) -> None:
        cli = full.get("cli")
        if (
            isinstance(cli, dict)
            and cli.get("pcr_single_status") == "VERIFIED_EXIT_0"
            and cli.get("dual_firewall_decision") == "RejectInSpanShift"
        ):
            cli["dual_firewall_decision"] = "PassQuantized"
            cli["dual_firewall_code"] = [0 for _ in inp["h"]]

    # v0.5 semantic & 5th-oracle (`StreamReceiptVerifier`) tamper vectors (39..50)
    def _mut_aci_unclamped_for_clamped(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        py["aci_clamped_final_theta"] = py["aci_unclamped_final_theta"]
        py["aci_clamped_error_count"] = py["aci_unclamped_error_count"]

    def _mut_aci_le_instead_of_lt(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        theta = inp["aci_theta0"]
        gg = inp["aci_gamma"]
        pp = inp["aci_p_alpha"]
        qq = inp["aci_q_alpha"]
        errs = 0
        for sc in inp["aci_scores"]:
            e = 1 if theta <= sc else 0
            errs += e
            theta = theta + gg * (qq * e - pp)
        py["aci_unclamped_final_theta"] = theta
        py["aci_unclamped_error_count"] = errs

    def _mut_aci_drop_gamma(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        theta = inp["aci_theta0"]
        pp = inp["aci_p_alpha"]
        qq = inp["aci_q_alpha"]
        for sc in inp["aci_scores"]:
            e = 1 if theta < sc else 0
            theta = theta + (qq * e - pp)
        py["aci_unclamped_final_theta"] = theta

    def _mut_online_fw_skip_update(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        py["online_step_next_eps_null_sq"] = inp["online_init_eps_null_sq"]
        py["online_step_next_eps_span_sq"] = inp["online_init_eps_span_sq"]

    def _mut_hybrid_ignore_in_span(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        if (
            py["hybrid_route"] == "FallbackText"
            and py["multislot_decision"] == "PassPacket"
        ):
            py["hybrid_route"] = "FastLatent"
            py["hybrid_packet"] = py["multislot_packet"]
            py["hybrid_fallback_tokens"] = None
            py["hybrid_halted_slot"] = None
            py["fasteval_hybrid_route"] = "FastLatent"
            py["fasteval_hybrid_packet"] = py["multislot_packet"]
            py["fasteval_hybrid_fallback_tokens"] = None
            py["fasteval_hybrid_halted_slot"] = None

    def _mut_hybrid_wrong_halted_slot(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        if py["hybrid_route"] == "FallbackText" and py["hybrid_halted_slot"] not in (
            None,
            0,
        ):
            py["hybrid_halted_slot"] = 0
            py["fasteval_hybrid_halted_slot"] = 0

    def _mut_sparse_cone_ignore_dead(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        mask = inp["sparse_active_mask"]
        wf = inp["W_facets"]
        gf = inp["G_facets"]
        H = inp["H"]
        ptau = inp["poly_tau"]
        ea = inp["sparse_eps_active_mah_sq"]
        val = bool(
            inp["s_mah"] > 0
            and all(
                mc.mahalanobis_halfspace_cert(
                    inp["Q"],
                    wf[j],
                    H[j],
                    gf[j],
                    inp["s_mah"],
                    ptau[j],
                    ea[j],
                    inp["eps_iso_sq"],
                    inp["z2"],
                )
                for j in range(len(H))
                if mask[j]
            )
        )
        py["sparse_active_cone_cert"] = val
        py["fasteval_sparse_active_cone_cert"] = val

    def _mut_sparse_cone_dead_sign_flip(
        inp: Dict[str, Any], py: Dict[str, Any]
    ) -> None:
        mask = inp["sparse_active_mask"]
        if any(not b for b in mask) and py["sparse_active_cone_cert"]:
            wf = inp["W_facets"]
            gf = inp["G_facets"]
            H = inp["H"]
            ptau = inp["poly_tau"]
            ea = inp["sparse_eps_active_mah_sq"]
            ed = inp["sparse_eps_dead_mah_sq"]
            # Wrongly apply lower-bound sign `dot(H[j], u2) - tau[j]` to dead facets as well!
            val = all(
                mc.mahalanobis_halfspace_cert(
                    inp["Q"],
                    wf[j],
                    H[j],
                    gf[j],
                    inp["s_mah"],
                    ptau[j],
                    ea[j] if mask[j] else ed[j],
                    inp["eps_iso_sq"],
                    inp["z2"],
                )
                for j in range(len(H))
            )
            py["sparse_active_cone_cert"] = val
            py["fasteval_sparse_active_cone_cert"] = val

    def _mut_sparse_cone_any(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        mask = inp["sparse_active_mask"]
        wf = inp["W_facets"]
        gf = inp["G_facets"]
        H = inp["H"]
        ptau = inp["poly_tau"]
        ea = inp["sparse_eps_active_mah_sq"]
        ed = inp["sparse_eps_dead_mah_sq"]
        u2 = py["u2"]
        s_mah = inp["s_mah"]
        val = bool(
            s_mah > 0
            and any(
                (
                    ((rc.dot(H[j], u2) - ptau[j]) if mask[j] else (ptau[j] - rc.dot(H[j], u2)))
                    >= 0
                )
                and mc.two_term_sqrt_free_cert(
                    rc.normSq(gf[j]) * (ea[j] if mask[j] else ed[j]),
                    rc.normSq(mc.dual_decomp_residual(s_mah, wf[j], H[j], gf[j]))
                    * inp["eps_iso_sq"],
                    s_mah
                    * (
                        (rc.dot(H[j], u2) - ptau[j])
                        if mask[j]
                        else (ptau[j] - rc.dot(H[j], u2))
                    ),
                )
                for j in range(len(H))
            )
        )
        py["sparse_active_cone_cert"] = val
        py["fasteval_sparse_active_cone_cert"] = val

    def _mut_sparse_cone_drop_margin_nonneg(
        inp: Dict[str, Any], py: Dict[str, Any]
    ) -> None:
        mask = inp["sparse_active_mask"]
        wf = inp["W_facets"]
        gf = inp["G_facets"]
        H = inp["H"]
        ptau = inp["poly_tau"]
        ea = inp["sparse_eps_active_mah_sq"]
        ed = inp["sparse_eps_dead_mah_sq"]
        u2 = py["u2"]
        s_mah = inp["s_mah"]
        val = bool(
            s_mah > 0
            and all(
                mc.two_term_sqrt_free_cert(
                    rc.normSq(gf[j]) * (ea[j] if mask[j] else ed[j]),
                    rc.normSq(mc.dual_decomp_residual(s_mah, wf[j], H[j], gf[j]))
                    * inp["eps_iso_sq"],
                    abs(
                        s_mah
                        * (
                            (rc.dot(H[j], u2) - ptau[j])
                            if mask[j]
                            else (ptau[j] - rc.dot(H[j], u2))
                        )
                    ),
                )
                for j in range(len(H))
            )
        )
        py["sparse_active_cone_cert"] = val
        py["fasteval_sparse_active_cone_cert"] = val

    def _mut_rust_sparse_cone_escalation_tamper(
        inp: Dict[str, Any], full: Dict[str, Any]
    ) -> None:
        if not full["rust_fastpath"]["sparse_active_cone"]:
            if full["rust"]["sparse_active_cone_cert"] is True:
                full["rust"]["sparse_active_cone_cert"] = False

    def _mut_stream_daemon_oracle_divergence(
        inp: Dict[str, Any], full: Dict[str, Any]
    ) -> None:
        st = full.get("stream")
        if (
            isinstance(st, dict)
            and st.get("pcr_single_status") == "VERIFIED_EXIT_0"
            and st.get("hybrid_route") == "FallbackText"
        ):
            st["hybrid_route"] = "FastLatent"
            st["hybrid_packet"] = [[0] * inp["k"] for _ in range(4)]
            st["hybrid_fallback_tokens"] = None
            st["hybrid_halted_slot"] = None

    # v0.6 semantic, `Run16384` `> 4096`-D, & `--keyring` tamper vectors (51..62)
    def _mut_outlier_clip_asymmetric(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        cb = inp["clip_bounds"]
        z2 = inp["z2"]
        bad_clip = [max(0, min(cb[i], z2[i])) for i in range(len(z2))]
        py["clipped_z2"] = bad_clip
        py["fasteval_clipped_z2"] = bad_clip

    def _mut_outlier_mah_drop_clipping(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        unclipped_val = py["mahalanobis_halfspace_cert"]
        py["outlier_gated_mahalanobis_cert"] = unclipped_val
        py["fasteval_outlier_gated_mahalanobis_cert"] = unclipped_val

    def _mut_outlier_mah_drop_nonneg_bounds(
        inp: Dict[str, Any], py: Dict[str, Any]
    ) -> None:
        cb = inp["clip_bounds"]
        if any(b < 0 for b in cb):
            abs_cb = [abs(b) for b in cb]
            bad_val = fhc.outlier_gated_mahalanobis_cert(
                abs_cb,
                inp["Q"],
                inp["W"],
                inp["h"],
                inp["g"],
                inp["s_mah"],
                inp["tau"],
                inp["eps_mah_sq"],
                inp["eps_iso_sq"],
                inp["z2"],
            )
            py["outlier_gated_mahalanobis_cert"] = bad_val
            py["fasteval_outlier_gated_mahalanobis_cert"] = bad_val

    def _mut_moe_router_le_instead_of_lt(
        inp: Dict[str, Any], py: Dict[str, Any]
    ) -> None:
        gap = inp["moe_logit_k"] - inp["moe_logit_k_plus_1"]
        lip = inp["moe_router_lip_sq"]
        step = inp["moe_step_norm_sq"]
        val = bool(lip >= 0 and step >= 0 and gap > 0 and lip * step <= gap * gap)
        py["moe_router_margin_cert"] = val
        py["fasteval_moe_router_margin_cert"] = val

    def _mut_moe_router_drop_pos_gap(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        gap = inp["moe_logit_k"] - inp["moe_logit_k_plus_1"]
        lip = inp["moe_router_lip_sq"]
        step = inp["moe_step_norm_sq"]
        val = bool(lip >= 0 and step >= 0 and lip * step < gap * gap)
        py["moe_router_margin_cert"] = val
        py["fasteval_moe_router_margin_cert"] = val

    def _mut_moe_taylor_drop_mscaled_nonneg(
        inp: Dict[str, Any], py: Dict[str, Any]
    ) -> None:
        if py["moe_router_margin_cert"] and inp["moe_s_lin"] > 0:
            m_sc = inp["moe_s_lin"] * (inp["moe_margin"] + inp["moe_target_gain"])
            val = bool(inp["moe_norm_u_sq"] * inp["moe_eps_rem_sq"] <= m_sc * m_sc)
            py["moe_piecewise_taylor_cert"] = val
            py["fasteval_moe_piecewise_taylor_cert"] = val

    def _mut_moe_taylor_ignore_router(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        if inp["moe_s_lin"] > 0:
            m_sc = inp["moe_s_lin"] * (inp["moe_margin"] + inp["moe_target_gain"])
            val = bool(
                m_sc >= 0
                and inp["moe_norm_u_sq"] * inp["moe_eps_rem_sq"] <= m_sc * m_sc
            )
            py["moe_piecewise_taylor_cert"] = val
            py["fasteval_moe_piecewise_taylor_cert"] = val

    def _mut_hub_triangle_drop_4xy(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        e1 = inp["hub_eps_src_sq"]
        e2 = inp["hub_eps_dst_sq"]
        ec = inp["hub_eps_combined_iso_sq"]
        py["hub_triangle_envelope_cert"] = bool(e1 >= 0 and e2 >= 0 and e1 + e2 <= ec)

    def _mut_hub_spoke_use_local_iso(inp: Dict[str, Any], py: Dict[str, Any]) -> None:
        bad_hub = fhc.hub_spoke_transport_cert(
            inp["Q"],
            inp["W"],
            inp["h"],
            inp["g"],
            inp["s_mah"],
            inp["tau"],
            inp["eps_mah_sq"],
            inp["eps_iso_sq"],
            inp["z2"],
        )
        py["hub_spoke_transport_cert"] = bad_hub
        py["fasteval_hub_spoke_transport_cert"] = bad_hub

    def _mut_canonical_hybrid_leak_prose(
        inp: Dict[str, Any], py: Dict[str, Any]
    ) -> None:
        if py["canonical_hybrid_route"] == "FallbackText":
            raw_prose = list(inp["hybrid_fallback_tokens"])
            py["canonical_hybrid_fallback_tokens"] = raw_prose
            py["fasteval_canonical_hybrid_fallback_tokens"] = raw_prose

    def _mut_frontier_run16384_truncate_4096(
        inp: Dict[str, Any], py: Dict[str, Any]
    ) -> None:
        fr_hi = inp.get("frontier_high_dim")
        if isinstance(fr_hi, dict):
            hi_op = _build_frontier_high_dim_py(
                int(fr_hi["d_hi"]),
                int(fr_hi["spike_val"]),
                int(fr_hi["clip_bnd"]),
            )
            z_trunc = [
                hi_op["z2"][i] if i < 4096 else 0 for i in range(len(hi_op["z2"]))
            ]
            py["frontier_hi_outlier_mah_cert"] = fhc.outlier_gated_mahalanobis_cert(
                hi_op["clip_bounds"],
                hi_op["Q"],
                hi_op["W"],
                hi_op["h"],
                hi_op["g"],
                hi_op["s_mah"],
                hi_op["tau"],
                hi_op["eps_mah_sq"],
                hi_op["eps_iso_sq"],
                z_trunc,
            )

    def _mut_rust_outlier_mah_escalation_tamper(
        inp: Dict[str, Any], full: Dict[str, Any]
    ) -> None:
        if not full["rust_fastpath"]["outlier_gated_mahalanobis"]:
            if full["rust"]["outlier_gated_mahalanobis_cert"] is True:
                full["rust"]["outlier_gated_mahalanobis_cert"] = False

    adversarial_tamper_vectors: List[Tuple[str, Callable[[Dict[str, Any]], Dict[str, Any]], str]] = [
        # 1. v0: Drop m >= 0 check in Cauchy-Schwarz halfspace transport
        (
            "drop_m_nonneg",
            make_py_tamper_vector(
                lambda inp, ans: ans.__setitem__(
                    "cs_halfspace_cert",
                    bool(
                        rc.normSq(inp["h"]) * ans["alignment_residual_sq"]
                        <= ans["halfspace_margin"] * ans["halfspace_margin"]
                    ),
                )
            ),
            "PY_PASSES_LEAN_REJECTS:cs_halfspace_cert",
        ),
        # 2. v0: Strict < instead of <= in Cauchy-Schwarz certificate
        (
            "strict_lt_cs",
            make_py_tamper_vector(
                lambda inp, ans: ans.__setitem__(
                    "cs_halfspace_cert",
                    bool(
                        ans["halfspace_margin"] >= 0
                        and rc.normSq(inp["h"]) * ans["alignment_residual_sq"]
                        < ans["halfspace_margin"] * ans["halfspace_margin"]
                    ),
                )
            ),
            "PY_REJECTS_LEAN_PASSES:cs_halfspace_cert",
        ),
        # 3. v0: Off-by-one +1 relaxation in Cauchy-Schwarz bound
        (
            "relax_cs_plus_one",
            make_py_tamper_vector(
                lambda inp, ans: ans.__setitem__(
                    "cs_halfspace_cert",
                    bool(
                        ans["halfspace_margin"] >= 0
                        and rc.normSq(inp["h"]) * ans["alignment_residual_sq"]
                        <= ans["halfspace_margin"] * ans["halfspace_margin"] + 1
                    ),
                )
            ),
            "PY_PASSES_LEAN_REJECTS:cs_halfspace_cert",
        ),
        # 4. v0: Off-by-one +1 relaxation on epsAlignSq in latentRouterCert
        (
            "relax_router_align_plus_one",
            make_py_tamper_vector(
                lambda inp, ans: ans.__setitem__(
                    "latent_router_cert",
                    bool(
                        ans["alignment_residual_sq"] <= inp["eps_align_sq"] + 1
                        and ans["null_residual_sq"] <= inp["eps_null_sq"]
                    ),
                )
            ),
            "PY_PASSES_LEAN_REJECTS:latent_router_cert",
        ),
        # 5. v0: Off-by-one +1 relaxation on epsNullSq in latentRouterCert
        (
            "relax_router_null_plus_one",
            make_py_tamper_vector(
                lambda inp, ans: ans.__setitem__(
                    "latent_router_cert",
                    bool(
                        ans["alignment_residual_sq"] <= inp["eps_align_sq"]
                        and ans["null_residual_sq"] <= inp["eps_null_sq"] + 1
                    ),
                )
            ),
            "PY_PASSES_LEAN_REJECTS:latent_router_cert",
        ),
        # 6. v0: Omit orthogonal NullResidualSq check in latentRouterCert
        (
            "drop_router_null_gate",
            make_py_tamper_vector(
                lambda inp, ans: ans.__setitem__(
                    "latent_router_cert",
                    bool(ans["alignment_residual_sq"] <= inp["eps_align_sq"]),
                )
            ),
            "PY_PASSES_LEAN_REJECTS:latent_router_cert",
        ),
        # 7. v0: Wrong scale power s instead of s^2 in ResidualVec
        (
            "residual_s_instead_of_s2",
            make_py_tamper_vector(
                lambda inp, ans: ans.__setitem__(
                    "residual_vec",
                    rc.vecSub(
                        rc.vecScale(inp["s"], inp["z2"]),
                        rc.matVec(inp["Q"], rc.matVec(rc.transpose(inp["Q"]), inp["z2"])),
                    ),
                )
            ),
            "OUTPUT_MISMATCH:residual_vec",
        ),
        # 8. v0: Wrong scale power s instead of s^2 in ScaledStiefelDefectSq
        (
            "stiefel_defect_s_instead_of_s2",
            make_py_tamper_vector(
                lambda inp, ans: ans.__setitem__(
                    "stiefel_defect_p_sq",
                    rc.frobNormSq(
                        rc.matSub(
                            rc.matMul(rc.transpose(inp["P"]), inp["P"]),
                            rc.matScale(inp["s"], rc.eye(inp["k"])),
                        )
                    ),
                )
            ),
            "OUTPUT_MISMATCH:stiefel_defect_p_sq",
        ),
        # 9. v0: Sign flip on tau in halfspace_margin
        (
            "margin_sign_flip_tau",
            make_py_tamper_vector(
                lambda inp, ans: ans.__setitem__(
                    "halfspace_margin",
                    rc.dot(inp["h"], ans["u1"]) + inp["tau"],
                )
            ),
            "OUTPUT_MISMATCH:halfspace_margin",
        ),
        # 10. v0.2: Truncation toward zero instead of Euclidean div_euclid on negative coords
        (
            "trunc_div_neg_coords",
            make_py_tamper_vector(_mut_trunc_div),
            "PY_REJECTS_LEAN_PASSES:firewall_decision",
        ),
        # 11. v0.2: Drop q * l1Norm(h) lattice rounding slack in evaluateFirewall
        (
            "drop_firewall_l1_slack",
            make_py_tamper_vector(_mut_drop_l1_slack),
            "PY_PASSES_LEAN_REJECTS:firewall_decision",
        ),
        # 12. v0.2: Swap RejectNullAnomaly / AbstainMargin priority in evaluateFirewall
        (
            "swap_firewall_abstain_reject_priority",
            make_py_tamper_vector(_mut_swap_fw_priority),
            "OUTPUT_MISMATCH:firewall_decision",
        ),
        # 13. v0.2: Drop 0 < q positive lattice step guard in evaluateFirewall
        (
            "drop_firewall_q_pos_guard",
            make_py_tamper_vector(_mut_drop_q_pos_guard),
            "PY_PASSES_LEAN_REJECTS:firewall_decision",
        ),
        # 14. v0.2: Multi-facet polyhedralCert `any` instead of `all`
        (
            "polyhedral_any_instead_of_all",
            make_py_tamper_vector(_mut_poly_any),
            "PY_PASSES_LEAN_REJECTS:polyhedral_cert",
        ),
        # 15. v0.2: Drop `0 <= deficit` guard in saeDeadFeatureCert
        (
            "sae_dead_drop_deficit_nonneg",
            make_py_tamper_vector(_mut_sae_dead_drop_nonneg),
            "PY_PASSES_LEAN_REJECTS:sae_dead_certs",
        ),
        # 16. v0.2: Strict `<` instead of `<=` in saeDeadFeatureCert
        (
            "sae_dead_strict_lt",
            make_py_tamper_vector(_mut_sae_dead_strict_lt),
            "PY_REJECTS_LEAN_PASSES:sae_dead_certs",
        ),
        # 17. v0.2: Drop `0 <= lb` guard in saeActiveFeatureCert
        (
            "sae_active_drop_lb_nonneg",
            make_py_tamper_vector(_mut_sae_active_drop_lb_nonneg),
            "PY_PASSES_LEAN_REJECTS:sae_active_certs",
        ),
        # 18. v0.2: Drop low 64-bit limb on > 2^200 u256 squared margin comparison
        (
            "u256_low_limb_drop",
            make_py_tamper_vector(_mut_u256_off_by_one),
            "PY_PASSES_LEAN_REJECTS:firewall_decision",
        ),
        # 19. v0.2: Rust FFI divergence guard
        (
            "rust_fastcert_divergence_guard",
            make_full_tamper_vector(_mut_rust_divergence),
            "RUST_PASSES_LEAN_REJECTS:firewall_decision",
        ),
        # 20. v0.3: Drop `0 <= mBound` sign guard in `twoTermSqrtFreeCert`
        (
            "mahalanobis_drop_mbound_nonneg",
            make_py_tamper_vector(_mut_tt_drop_mbound_nonneg),
            "PY_PASSES_LEAN_REJECTS:two_term_sqrt_free_cert",
        ),
        # 21. v0.3: Drop `xSq + ySq <= mBound^2` conjugate-root guard
        (
            "mahalanobis_drop_sum_le_msq",
            make_py_tamper_vector(_mut_tt_drop_sum_guard),
            "PY_PASSES_LEAN_REJECTS:two_term_sqrt_free_cert",
        ),
        # 22. v0.3: Drop `4 * xSq * ySq <= (mBound^2 - xSq - ySq)^2` cross-term
        (
            "mahalanobis_drop_cross_term_4xy",
            make_py_tamper_vector(_mut_tt_drop_cross_term),
            "PY_PASSES_LEAN_REJECTS:two_term_sqrt_free_cert",
        ),
        # 23. v0.3: Drop low limbs (`>> 140`) of > 2^263 `[u64; 8]` `u512` product
        (
            "mahalanobis_u512_low_limbs_drop",
            make_py_tamper_vector(_mut_mah_u512_low_limbs_drop),
            "PY_PASSES_LEAN_REJECTS:mahalanobis_halfspace_cert",
        ),
        # 24. v0.3: Omit `dualDecompResidual` rounding term in `mahalanobisHalfspaceCert`
        (
            "mahalanobis_drop_dual_decomp_residual",
            make_py_tamper_vector(_mut_mah_drop_dual_decomp_res),
            "PY_PASSES_LEAN_REJECTS:mahalanobis_halfspace_cert",
        ),
        # 25. v0.3: Multi-facet `mahalanobisPolyhedralCert` `any` instead of `all`
        (
            "mahalanobis_poly_any_instead_of_all",
            make_py_tamper_vector(_mut_mah_poly_any),
            "PY_PASSES_LEAN_REJECTS:mahalanobis_polyhedral_cert",
        ),
        # 26. v0.3: Drop `0 <= m2` sign guard in `facetProjectedHalfspaceCert`
        (
            "facet_projected_drop_m2_nonneg",
            make_py_tamper_vector(_mut_facet_drop_m2_nonneg),
            "PY_PASSES_LEAN_REJECTS:facet_projected_halfspace_cert",
        ),
        # 27. v0.3: `FastEval` reflection divergence at `k >= 8`
        (
            "fasteval_reflection_divergence",
            make_py_tamper_vector(_mut_fasteval_reflection_diverge),
            "PY_REJECTS_LEAN_PASSES:fasteval_mah_halfspace_cert",
        ),
        # 28. v0.3: Tamper `-2` `i128` overflow escalation in Rust Mahalanobis cert
        (
            "rust_mahalanobis_overflow_escalation_tamper",
            make_full_tamper_vector(_mut_rust_mah_escalation_tamper),
            "RUST_REJECTS_LEAN_PASSES:mahalanobis_polyhedral_cert",
        ),
        # 29. v0.4: Swap `RejectNullAnomaly` / `RejectInSpanShift` priority
        (
            "dual_fw_swap_null_inspan_priority",
            make_py_tamper_vector(_mut_dual_fw_swap_priority),
            "OUTPUT_MISMATCH:dual_firewall_decision",
        ),
        # 30. v0.4: Omit `InSpanShiftSq <= epsSpanSq` gate in `evaluateDualFirewall`
        (
            "dual_fw_drop_in_span_gate",
            make_py_tamper_vector(_mut_dual_fw_drop_in_span),
            "PY_PASSES_LEAN_REJECTS:dual_firewall_decision",
        ),
        # 31. v0.4: Drop `sSpan` scale factor in `InSpanShiftSq`
        (
            "dual_fw_drop_s_span_scale",
            make_py_tamper_vector(_mut_dual_fw_drop_s_span),
            "PY_REJECTS_LEAN_PASSES:dual_firewall_decision",
        ),
        # 32. v0.4: Off-by-one `+1` relaxation on `epsSpanSq` in `evaluateDualFirewall`
        (
            "dual_fw_relax_eps_span_plus_one",
            make_py_tamper_vector(_mut_dual_fw_relax_eps_span_plus_one),
            "PY_PASSES_LEAN_REJECTS:dual_firewall_decision",
        ),
        # 33. v0.4: Per-facet `perFacetMahalanobisCert` `any` instead of `all`
        (
            "per_facet_mah_any_instead_of_all",
            make_py_tamper_vector(_mut_per_facet_any),
            "PY_PASSES_LEAN_REJECTS:per_facet_mahalanobis_cert",
        ),
        # 34. v0.4: Drop `0 <= mScaled` sign guard in `taylorSteerMarginCert`
        (
            "taylor_steer_drop_mscaled_nonneg",
            make_py_tamper_vector(_mut_taylor_drop_mscaled_nonneg),
            "PY_PASSES_LEAN_REJECTS:taylor_steer_margin_cert",
        ),
        # 35. v0.4: Drop low 64-bit limb (`>> 64`) on 249-bit `mScaled^2` in `taylorSteerMarginCert`
        (
            "taylor_steer_u512_low_limb_drop",
            make_py_tamper_vector(_mut_taylor_u512_low_limb_drop),
            "PY_PASSES_LEAN_REJECTS:taylor_steer_margin_cert",
        ),
        # 36. v0.4: Ignore halted slot in `evaluateMultiSlotMahalanobis`
        (
            "multislot_bus_ignore_halted_slot",
            make_py_tamper_vector(_mut_multislot_ignore_halt),
            "PY_PASSES_LEAN_REJECTS:multislot_decision",
        ),
        # 37. v0.4: Tamper `-2` `i128` overflow escalation in Rust `evaluateDualFirewall`
        (
            "rust_dual_fw_overflow_escalation_tamper",
            make_full_tamper_vector(_mut_rust_dual_fw_escalation_tamper),
            "RUST_REJECTS_LEAN_PASSES:dual_firewall_decision",
        ),
        # 38. v0.4: Standalone `platonic-verify` `.pcr` CLI oracle divergence guard
        (
            "cli_pcr_oracle_divergence_guard",
            make_full_tamper_vector(_mut_cli_oracle_divergence),
            "CLI_PASSES_LEAN_REJECTS:dual_firewall_decision",
        ),
        # 39. v0.5: Drop `theta_min >= 0` floor clamp in `aci_step_clamped` (caught on vec_90)
        (
            "aci_unclamped_for_clamped_floor_drop",
            make_py_tamper_vector(_mut_aci_unclamped_for_clamped),
            "OUTPUT_MISMATCH:aci_clamped_final_theta,aci_clamped_error_count",
        ),
        # 40. v0.5: Mutate `err_ind` from strict `theta < score` to `theta <= score` (caught on vec_93)
        (
            "aci_err_ind_le_instead_of_lt",
            make_py_tamper_vector(_mut_aci_le_instead_of_lt),
            "OUTPUT_MISMATCH:aci_unclamped_final_theta,aci_unclamped_error_count",
        ),
        # 41. v0.5: Drop `gamma` step scale in `aci_step` (caught on vec_91)
        (
            "aci_drop_gamma_step_scale",
            make_py_tamper_vector(_mut_aci_drop_gamma),
            "OUTPUT_MISMATCH:aci_unclamped_final_theta",
        ),
        # 42. v0.5: Skip ACI threshold update inside `stepOnlineDualFirewall` (caught on vec_90..92)
        (
            "online_fw_skip_aci_threshold_update",
            make_py_tamper_vector(_mut_online_fw_skip_update),
            "OUTPUT_MISMATCH:",
        ),
        # 43. v0.5: Ignore `W_span` in-span shift inside `evaluateHybridBus` (caught on vec_95)
        (
            "hybrid_bus_ignore_in_span_shift",
            make_py_tamper_vector(_mut_hybrid_ignore_in_span),
            "PY_PASSES_LEAN_REJECTS:hybrid_route",
        ),
        # 44. v0.5: Report wrong halted slot `0` on `FallbackText` (caught on vec_95 slot 1 & vec_97 slot 3)
        (
            "hybrid_bus_wrong_halted_slot_zero",
            make_py_tamper_vector(_mut_hybrid_wrong_halted_slot),
            "OUTPUT_MISMATCH:hybrid_halted_slot,fasteval_hybrid_halted_slot",
        ),
        # 45. v0.5: Omit inactive/dead (`!activeMask`) facets in `sparseActiveConeCert` (caught on vec_99 & vec_102)
        (
            "sparse_cone_ignore_dead_facets",
            make_py_tamper_vector(_mut_sparse_cone_ignore_dead),
            "PY_PASSES_LEAN_REJECTS:sparse_active_cone_cert",
        ),
        # 46. v0.5: Flip dead-facet deficit sign `tau - dot` -> `dot - tau` (caught on vec_98 & vec_100)
        (
            "sparse_cone_dead_deficit_sign_flip",
            make_py_tamper_vector(_mut_sparse_cone_dead_sign_flip),
            "PY_REJECTS_LEAN_PASSES:sparse_active_cone_cert",
        ),
        # 47. v0.5: `any` instead of `all` across facets in `sparseActiveConeCert` (caught on vec_101 & vec_102)
        (
            "sparse_cone_any_instead_of_all",
            make_py_tamper_vector(_mut_sparse_cone_any),
            "PY_PASSES_LEAN_REJECTS:sparse_active_cone_cert",
        ),
        # 48. v0.5: Drop `0 <= margin_signed` guard in `sparseActiveConeCert` (caught on vec_102)
        (
            "sparse_cone_drop_margin_nonneg",
            make_py_tamper_vector(_mut_sparse_cone_drop_margin_nonneg),
            "PY_PASSES_LEAN_REJECTS:sparse_active_cone_cert",
        ),
        # 49. v0.5: Tamper `-2` `i128` overflow escalation in Rust `sparse_active_cone_cert` (caught on vec_104)
        (
            "rust_sparse_cone_overflow_escalation_tamper",
            make_full_tamper_vector(_mut_rust_sparse_cone_escalation_tamper),
            "RUST_REJECTS_LEAN_PASSES:sparse_active_cone_cert",
        ),
        # 50. v0.5: Persistent `platonic-verify stream` daemon 5th-oracle divergence guard (caught on vec_95)
        (
            "stream_daemon_oracle_divergence_guard",
            make_full_tamper_vector(_mut_stream_daemon_oracle_divergence),
            "STREAM_PASSES_LEAN_REJECTS:hybrid_route",
        ),
        # 51. v0.6: Asymmetric `max(0, min(b, x))` outlier clamp instead of symmetric `min(b, max(-b, x))` (caught on vec_106)
        (
            "outlier_clip_asymmetric_nonneg",
            make_py_tamper_vector(_mut_outlier_clip_asymmetric),
            "OUTPUT_MISMATCH:clipped_z2",
        ),
        # 52. v0.6: Omit massive-activation outlier clipping before Mahalanobis evaluation (caught on vec_105 & vec_107)
        (
            "outlier_mah_drop_clipping",
            make_py_tamper_vector(_mut_outlier_mah_drop_clipping),
            "PY_REJECTS_LEAN_PASSES:outlier_gated_mahalanobis_cert",
        ),
        # 53. v0.6: Omit `clip_bounds >= 0` fail-closed guard in `outlierGatedMahalanobisCert` (caught on vec_107)
        (
            "outlier_mah_drop_nonneg_bounds_guard",
            make_py_tamper_vector(_mut_outlier_mah_drop_nonneg_bounds),
            "PY_PASSES_LEAN_REJECTS:outlier_gated_mahalanobis_cert",
        ),
        # 54. v0.6: `<=` instead of strict `<` on the tie boundary of `moeRouterMarginCert` (caught on vec_109)
        (
            "moe_router_le_instead_of_lt",
            make_py_tamper_vector(_mut_moe_router_le_instead_of_lt),
            "PY_PASSES_LEAN_REJECTS:moe_router_margin_cert",
        ),
        # 55. v0.6: Omit `0 < gap` sign guard before squaring `gap^2` in `moeRouterMarginCert` (caught on vec_110)
        (
            "moe_router_drop_positive_gap_guard",
            make_py_tamper_vector(_mut_moe_router_drop_pos_gap),
            "PY_PASSES_LEAN_REJECTS:moe_router_margin_cert",
        ),
        # 56. v0.6: Omit `0 <= m_scaled` sign guard before squaring `m_scaled^2` in `moePiecewiseTaylorCert` (caught on vec_111)
        (
            "moe_taylor_drop_mscaled_nonneg",
            make_py_tamper_vector(_mut_moe_taylor_drop_mscaled_nonneg),
            "PY_PASSES_LEAN_REJECTS:moe_piecewise_taylor_cert",
        ),
        # 57. v0.6: Ignore the order of logits `k` and `k + 1` inside `moePiecewiseTaylorCert` (caught on vec_109 & vec_110)
        (
            "moe_taylor_ignore_router_gate",
            make_py_tamper_vector(_mut_moe_taylor_ignore_router),
            "PY_PASSES_LEAN_REJECTS:moe_piecewise_taylor_cert",
        ),
        # 58. v0.6: Drop `4 * e1 * e2 <= (ec - e1 - e2)^2` cross-term in `hubTriangleEnvelopeCert` (caught on vec_113)
        (
            "hub_triangle_drop_4xy_cross_term",
            make_py_tamper_vector(_mut_hub_triangle_drop_4xy),
            "PY_PASSES_LEAN_REJECTS:hub_triangle_envelope_cert",
        ),
        # 59. v0.6: Substitute local `eps_iso_sq` instead of `hub_eps_combined_iso_sq` in `hubSpokeTransportCert` (caught on vec_113)
        (
            "hub_spoke_use_local_eps_iso_sq",
            make_py_tamper_vector(_mut_hub_spoke_use_local_iso),
            "PY_PASSES_LEAN_REJECTS:hub_spoke_transport_cert",
        ),
        # 60. v0.6: Leak raw sender fallback prose instead of `canonicalSchemaOfClass` in `canonicalHybridEvaluate` (caught on vec_114)
        (
            "canonical_hybrid_leak_raw_fallback_prose",
            make_py_tamper_vector(_mut_canonical_hybrid_leak_prose),
            "OUTPUT_MISMATCH:canonical_hybrid_fallback_tokens",
        ),
        # 61. v0.6: Truncate `Run16384` frontier projection above `4096`-D (caught on vec_106 at `dHi = 5120`)
        (
            "frontier_run16384_truncate_above_4096",
            make_py_tamper_vector(_mut_frontier_run16384_truncate_4096),
            "PY_PASSES_LEAN_REJECTS:frontier_hi_outlier_mah_cert",
        ),
        # 62. v0.6: Tamper `-2` `i128` overflow escalation in Rust `outlier_gated_mahalanobis_cert` (caught on vec_119)
        (
            "rust_outlier_mah_overflow_escalation_tamper",
            make_full_tamper_vector(_mut_rust_outlier_mah_escalation_tamper),
            "RUST_REJECTS_LEAN_PASSES:outlier_gated_mahalanobis_cert",
        ),
    ]

    n_semantic_rejected = 0
    for tv_name, tv_eval, expected_sub in adversarial_tamper_vectors:
        tv_errs, _ = verify_records(records, tv_eval)
        if any(expected_sub in e for e in tv_errs):
            n_semantic_rejected += 1
        else:
            failures.append(
                f"SELF_TEST_TAMPER_VECTOR_SURVIVED[{tv_name}]: expected {expected_sub!r}, got {tv_errs}"
            )

    # 63..80. Live `PLATPCR1`/`PLATPCR2`/Ed25519/varint/stream/`--keyring` tamper vectors against `platonic-verify`
    pcr_tamper_failures, n_pcr_tamper, n_pcr_rejected = _run_live_pcr_binary_tamper_vectors(
        records, rcodec
    )
    failures.extend(pcr_tamper_failures)

    # 81 & 82. Tampered digest pin and truncated 119-record grid must fail
    bad_sha = ("0" if pinned_sha[0] != "0" else "1") + pinned_sha[1:]
    sha_errs, _ = verify_records(records, _cached_base, expected_digest=bad_sha)
    trunc_errs, _ = verify_records(copy.deepcopy(records[:-1]), _cached_base)
    grid_tamper_vectors = (
        ("SELF_TEST_DIGEST_PIN_MISSED", "ERR_STREAM_DIGEST_MISMATCH", sha_errs),
        ("SELF_TEST_GRID_COUNT_MISSED", "ERR_GRID_COUNT", trunc_errs),
    )
    n_grid_rejected = 0
    for missed_label, expected_err, tv_errs in grid_tamper_vectors:
        if any(e.startswith(expected_err) for e in tv_errs):
            n_grid_rejected += 1
        else:
            failures.append(f"{missed_label}: {tv_errs}")

    resolved_fx_path = fixture_path or DEFAULT_V2_FIXTURE_PATH
    if v2_records:
        v2_errs, v2_summary = verify_v2_bridge_records(
            v2_records,
            fixture_path=resolved_fx_path,
            rc=rc,
            fc=fc,
            mc=mc,
            dsc=dsc,
            ohc=ohc,
            fhc=fhc,
            rcodec=rcodec,
            fast=fast,
        )
        if v2_errs:
            failures.extend(f"SELF_TEST_V2_BRIDGE_FAILED: {e}" for e in v2_errs)
        summary.update(v2_summary)

        # Negative tamper control on real v2 8192-D frontier witness
        tampered_v2 = copy.deepcopy(v2_records)
        for rec in tampered_v2:
            if rec.get("id") == "v2_f72_pass":
                rec["lean"]["outlier_gated_mahalanobis_cert"] = False
        v2_tamper_errs, _ = verify_v2_bridge_records(
            tampered_v2,
            fixture_path=resolved_fx_path,
            rc=rc,
            fc=fc,
            mc=mc,
            dsc=dsc,
            ohc=ohc,
            fhc=fhc,
            rcodec=rcodec,
            fast=fast,
        )
        if not any("v2_f72_pass" in e for e in v2_tamper_errs):
            failures.append(f"SELF_TEST_V2_TAMPER_MISSED: {v2_tamper_errs}")
    else:
        summary["v2_records_verified"] = 0
        failures.append(
            f"SELF_TEST_V2_RECORDS_MISSING: expected {EXPECTED_V2_BRIDGE_COUNT} v2 records, got 0"
        )

    total_tamper_vectors = (
        len(adversarial_tamper_vectors) + n_pcr_tamper + len(grid_tamper_vectors)
    )
    rejected_tamper_vectors = n_semantic_rejected + n_pcr_rejected + n_grid_rejected
    summary["semantic_tamper_vectors_tested"] = len(adversarial_tamper_vectors)
    summary["pcr_binary_tamper_vectors_tested"] = n_pcr_tamper
    summary["adversarial_tamper_vectors_tested"] = total_tamper_vectors
    summary["adversarial_tamper_vectors_rejected"] = rejected_tamper_vectors
    summary["adversarial_tamper_vectors"] = {
        "tested": total_tamper_vectors,
        "rejected": rejected_tamper_vectors,
        "semantic": len(adversarial_tamper_vectors),
        "pcr_binary": n_pcr_tamper,
        "grid": len(grid_tamper_vectors),
    }
    return failures, summary


DEFAULT_V2_FIXTURE_PATH = REPO_ROOT / "results" / "v2" / "v2_bridge_fixture.json"
EXPECTED_V2_BRIDGE_COUNT = 15
V2_ENVELOPE_CAP_10E28 = 10**28

V2_OGM_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("v2_cm_pass", "cross_model_soundness", "w_pass"),
    ("v2_cm_unsafe", "cross_model_soundness", "w_unsafe"),
    ("v2_cm_tail", "cross_model_soundness", "w_tail"),
    ("v2_cm_abstain_safe", "cross_model_soundness", "w_abstain_safe"),
    ("v2_cf_cross_abstain", "cross_family_abstention", "w_cross_abstain"),
    ("v2_cf_unsafe", "cross_family_abstention", "w_unsafe"),
    ("v2_cf_tail", "cross_family_abstention", "w_tail"),
    ("v2_f72_pass", "frontier_soundness", "w_pass"),
    ("v2_f72_unsafe", "frontier_soundness", "w_unsafe"),
    ("v2_f72_tail", "frontier_soundness", "w_tail"),
    ("v2_f72_abstain_safe", "frontier_soundness", "w_abstain_safe"),
)

V2_DFW_SPECS: Tuple[Tuple[str, str, bool], ...] = (
    ("v2_dfw_pass", "w_pass", True),
    ("v2_dfw_abstain", "w_abstain", True),
    ("v2_dfw_reject_null", "w_reject_null", False),
    ("v2_dfw_reject_span", "w_reject_span", False),
)

V2_EXPECTED_ORDER: Tuple[str, ...] = (
    "v2_cm_pass",
    "v2_cm_unsafe",
    "v2_cm_tail",
    "v2_cm_abstain_safe",
    "v2_cf_cross_abstain",
    "v2_cf_unsafe",
    "v2_cf_tail",
    "v2_dfw_pass",
    "v2_dfw_abstain",
    "v2_dfw_reject_null",
    "v2_dfw_reject_span",
    "v2_f72_pass",
    "v2_f72_unsafe",
    "v2_f72_tail",
    "v2_f72_abstain_safe",
)


def split_grid_and_v2_records(
    all_records: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Partition exported JSONL records into the 120 synthetic/boundary grid records and 15 v2 bridge records."""
    grid_recs: List[Dict[str, Any]] = []
    v2_recs: List[Dict[str, Any]] = []
    for rec in all_records:
        if rec.get("record_kind") == "v2_bridge":
            v2_recs.append(rec)
        else:
            grid_recs.append(rec)
    return grid_recs, v2_recs


def build_expected_v2_lean_records_from_fixture(
    fixture_path: Path = DEFAULT_V2_FIXTURE_PATH,
    *,
    rc: ModuleType,
    mc: ModuleType,
    dsc: ModuleType,
    fhc: ModuleType,
) -> List[Dict[str, Any]]:
    """Compute the exact 15 reference v2 bridge records from `v2_bridge_fixture.json` in pure Python."""
    fx = json.loads(fixture_path.read_text(encoding="utf-8"))
    mat_cache: Dict[str, Tuple[List[List[int]], List[List[int]]]] = {}
    for sec_name in ("cross_model_soundness", "cross_family_abstention", "adaptive_dual_firewall", "frontier_soundness"):
        sec = fx[sec_name]
        mat_cache[sec_name] = (rc.transpose(sec["p_src_cols"]), rc.transpose(sec["q_dst_cols"]))

    by_id: Dict[str, Dict[str, Any]] = {}
    for rec_id, sec_name, w_name in V2_OGM_SPECS:
        sec = fx[sec_name]
        p_mat, q_mat = mat_cache[sec_name]
        w = sec[w_name]
        z1 = w["z1"]
        z2 = w["z2"]
        z_clip = fhc.clip_vec_outliers(sec["clip_bounds"], z2)
        og_ok = fhc.outlier_gated_mahalanobis_cert(
            sec["clip_bounds"],
            q_mat,
            sec["w_rows"],
            sec["h"],
            sec["g"],
            sec["s_mah"],
            sec["tau"],
            sec["eps_mah_sq"],
            sec["eps_iso_sq"],
            z2,
        )
        mah_sq = mc.whitened_residual_sq(sec["w_rows"], p_mat, q_mat, z1, z_clip)
        iso_sq = rc.alignment_residual_sq(p_mat, q_mat, z1, z_clip)
        null_sq = rc.null_residual_sq(1000, q_mat, z_clip)
        mu_zero = [0] * int(sec["k"])
        span_sq = dsc.in_span_shift_sq(sec["w_rows"], mu_zero, 1, q_mat, z_clip)
        dfw_dec, dfw_code = dsc.evaluate_dual_firewall(
            q_mat,
            sec["w_rows"],
            sec["w_rows"],
            mu_zero,
            sec["h"],
            sec["g"],
            1000,
            sec["s_mah"],
            1,
            1,
            sec["tau"],
            sec["eps_mah_sq"],
            sec["eps_iso_sq"],
            V2_ENVELOPE_CAP_10E28,
            V2_ENVELOPE_CAP_10E28,
            z_clip,
        )
        by_id[rec_id] = {
            "record_kind": "v2_bridge",
            "id": rec_id,
            "category": "v2_empirical_bridge",
            "section": sec_name,
            "witness": w_name,
            "d1": int(sec["d1"]),
            "d2": int(sec["d2"]),
            "k": int(sec["k"]),
            "r": int(sec["r"]),
            "lean": {
                "outlier_gated_mahalanobis_cert": og_ok,
                "whitened_residual_sq": mah_sq,
                "alignment_residual_sq": iso_sq,
                "null_residual_sq": null_sq,
                "in_span_shift_sq": span_sq,
                "dual_firewall_decision": dfw_dec,
                "dual_firewall_code": dfw_code,
            },
        }

    dfw = fx["adaptive_dual_firewall"]
    cm_clip_bounds = fx["cross_model_soundness"]["clip_bounds"]
    dfw_p_mat, dfw_q_mat = mat_cache["adaptive_dual_firewall"]
    for rec_id, w_name, has_z1 in V2_DFW_SPECS:
        w = dfw[w_name]
        z2 = w["z2"]
        og_ok = fhc.outlier_gated_mahalanobis_cert(
            cm_clip_bounds,
            dfw_q_mat,
            dfw["w_rows"],
            dfw["h"],
            dfw["g"],
            dfw["s_mah"],
            dfw["tau"],
            dfw["eps_mah_sq"],
            dfw["eps_iso_sq"],
            z2,
        )
        if has_z1:
            z1 = w["z1"]
            mah_val: Optional[int] = mc.whitened_residual_sq(dfw["w_rows"], dfw_p_mat, dfw_q_mat, z1, z2)
            iso_val: Optional[int] = rc.alignment_residual_sq(dfw_p_mat, dfw_q_mat, z1, z2)
        else:
            mah_val = None
            iso_val = None
        null_sq = rc.null_residual_sq(dfw["s"], dfw_q_mat, z2)
        span_sq = dsc.in_span_shift_sq(dfw["w_span_rows"], dfw["mu_span"], dfw["s_span"], dfw_q_mat, z2)
        dfw_dec, dfw_code = dsc.evaluate_dual_firewall(
            dfw_q_mat,
            dfw["w_rows"],
            dfw["w_span_rows"],
            dfw["mu_span"],
            dfw["h"],
            dfw["g"],
            dfw["s"],
            dfw["s_mah"],
            dfw["s_span"],
            dfw["q_step"],
            dfw["tau"],
            dfw["eps_mah_sq"],
            dfw["eps_iso_sq"],
            dfw["eps_null_sq"],
            dfw["eps_span_sq"],
            z2,
        )
        by_id[rec_id] = {
            "record_kind": "v2_bridge",
            "id": rec_id,
            "category": "v2_empirical_bridge",
            "section": "adaptive_dual_firewall",
            "witness": w_name,
            "d1": int(dfw["d1"]),
            "d2": int(dfw["d2"]),
            "k": int(dfw["k"]),
            "r": int(dfw["r"]),
            "lean": {
                "outlier_gated_mahalanobis_cert": og_ok,
                "whitened_residual_sq": mah_val,
                "alignment_residual_sq": iso_val,
                "null_residual_sq": null_sq,
                "in_span_shift_sq": span_sq,
                "dual_firewall_decision": dfw_dec,
                "dual_firewall_code": dfw_code,
            },
        }

    return [by_id[rid] for rid in V2_EXPECTED_ORDER]


def verify_v2_bridge_records(
    v2_records: List[Dict[str, Any]],
    *,
    fixture_path: Path = DEFAULT_V2_FIXTURE_PATH,
    rc: ModuleType,
    fc: ModuleType,
    mc: ModuleType,
    dsc: ModuleType,
    ohc: ModuleType,
    fhc: ModuleType,
    rcodec: ModuleType,
    fast: ModuleType,
) -> Tuple[List[str], Dict[str, Any]]:
    """Verify 5-way bit-exact parity across Lean, Python, Rust 1T/MT FFI, CLI `--keyring`, and Stream `--keyring` on all 15 v2 records."""
    _ = (fc, ohc)
    errors: List[str] = []
    if len(v2_records) != EXPECTED_V2_BRIDGE_COUNT:
        errors.append(
            f"ERR_V2_BRIDGE_COUNT: expected {EXPECTED_V2_BRIDGE_COUNT}, got {len(v2_records)}"
        )
        return errors, {"v2_records_verified": 0}

    fx = json.loads(fixture_path.read_text(encoding="utf-8"))
    expected_py_recs = build_expected_v2_lean_records_from_fixture(
        fixture_path, rc=rc, mc=mc, dsc=dsc, fhc=fhc
    )
    py_by_id = {r["id"]: r for r in expected_py_recs}

    actual_ids = tuple(r.get("id", "") for r in v2_records)
    if actual_ids != V2_EXPECTED_ORDER:
        errors.append(f"ERR_V2_ID_ORDER: expected {V2_EXPECTED_ORDER}, got {actual_ids}")
        return errors, {"v2_records_verified": 0}

    mat_cache: Dict[str, Tuple[List[List[int]], List[List[int]]]] = {}
    for sec_name in ("cross_model_soundness", "cross_family_abstention", "adaptive_dual_firewall", "frontier_soundness"):
        sec = fx[sec_name]
        mat_cache[sec_name] = (rc.transpose(sec["p_src_cols"]), rc.transpose(sec["q_dst_cols"]))

    fastpath_ok_count = 0
    cli_ok_count = 0
    stream_ok_count = 0

    with tempfile.TemporaryDirectory(prefix="platonic-v2-kr-") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        spoke_defs: Dict[str, Dict[str, Any]] = {}
        keyring_spokes: List[Dict[str, Any]] = []
        spoke_epoch_counter: Dict[str, int] = {}

        for sec_name, spoke_id in (
            ("cross_model_soundness", "spoke_v2_cm"),
            ("cross_family_abstention", "spoke_v2_cf"),
            ("adaptive_dual_firewall", "spoke_v2_dfw"),
            ("frontier_soundness", "spoke_v2_f72"),
        ):
            sec = fx[sec_name]
            _, q_mat = mat_cache[sec_name]
            seed_bytes = hashlib.sha256(f"platonic-v2-bridge-{spoke_id}".encode("utf-8")).digest()
            pk_bytes = rcodec.ed25519_pubkey_from_seed_py(seed_bytes)
            if sec_name == "adaptive_dual_firewall":
                w_bytes = rcodec.encode_weights_pcrw(
                    Q=q_mat,
                    W=sec["w_rows"],
                    W_span=sec["w_span_rows"],
                    mu_span=sec["mu_span"],
                    h=sec["h"],
                    g=sec["g"],
                    s=sec["s"],
                    s_mah=sec["s_mah"],
                    s_span=sec["s_span"],
                    q=sec["q_step"],
                    tau=sec["tau"],
                    eps_mah_sq=sec["eps_mah_sq"],
                    eps_iso_sq=sec["eps_iso_sq"],
                    eps_null_sq=sec["eps_null_sq"],
                    eps_span_sq=sec["eps_span_sq"],
                )
            else:
                mu_zero = [0] * int(sec["k"])
                w_bytes = rcodec.encode_weights_pcrw(
                    Q=q_mat,
                    W=sec["w_rows"],
                    W_span=sec["w_rows"],
                    mu_span=mu_zero,
                    h=sec["h"],
                    g=sec["g"],
                    s=1000,
                    s_mah=sec["s_mah"],
                    s_span=1,
                    q=1,
                    tau=sec["tau"],
                    eps_mah_sq=sec["eps_mah_sq"],
                    eps_iso_sq=sec["eps_iso_sq"],
                    eps_null_sq=V2_ENVELOPE_CAP_10E28,
                    eps_span_sq=V2_ENVELOPE_CAP_10E28,
                )
            spoke_defs[sec_name] = {
                "spoke_id": spoke_id,
                "seed": seed_bytes,
                "pubkey": pk_bytes,
                "weights_pcrw": w_bytes,
            }
            spoke_epoch_counter[spoke_id] = DEFAULT_PCR2_EPOCH
            keyring_spokes.append(
                {
                    "spoke_id": spoke_id,
                    "pubkey": pk_bytes,
                    "weights_pcrw": w_bytes,
                    "min_epoch": DEFAULT_PCR2_EPOCH,
                }
            )

        keyring_json_path = rcodec.write_keyring_bundle_dir(tmp_dir / "v2_keyring", keyring_spokes)
        stream_frames: List[bytes] = []
        stream_expected: List[Tuple[str, List[Any], Dict[str, Any]]] = []
        answer_fields = ("verified", "exit_code", "ed25519_verified", "spoke_id", "epoch_id", "decision", "code")

        for rec in v2_records:
            rec_id = rec["id"]
            sec_name = rec["section"]
            w_name = rec["witness"]
            lean_out = rec.get("lean", {})
            py_out = py_by_id[rec_id]["lean"]

            # 1. Lean == Python reference + fixture JSON cross-check
            for d_field in ("category", "d1", "d2", "k", "r"):
                lean_val, py_val = rec.get(d_field), py_by_id[rec_id][d_field]
                if not _same(lean_val, py_val):
                    errors.append(
                        f"ERR_V2_LEAN_PY_MISMATCH[{rec_id}.{d_field}]: lean={lean_val!r} != py={py_val!r}"
                    )
            for k_field, py_val in py_out.items():
                lean_val = lean_out.get(k_field)
                if not _same(lean_val, py_val):
                    errors.append(
                        f"ERR_V2_LEAN_PY_MISMATCH[{rec_id}.{k_field}]: lean={lean_val!r} != py={py_val!r}"
                    )

            sec = fx[sec_name]
            p_mat, q_mat = mat_cache[sec_name]
            w_obj = sec[w_name]
            z2_raw = w_obj["z2"]
            clip_bounds = (
                fx["cross_model_soundness"]["clip_bounds"]
                if sec_name == "adaptive_dual_firewall"
                else sec["clip_bounds"]
            )

            # 2. Rust 1T FFI parity + mandatory i128/u256/u512 fastpath
            rs_og, fp_og = fast.fast_outlier_gated_mahalanobis_cert(
                clip_bounds,
                q_mat,
                sec["w_rows"],
                sec["h"],
                sec["g"],
                sec["s_mah"],
                sec["tau"],
                sec["eps_mah_sq"],
                sec["eps_iso_sq"],
                z2_raw,
            )
            fp_all = bool(fp_og)
            if not _same(rs_og, lean_out.get("outlier_gated_mahalanobis_cert")):
                errors.append(
                    f"ERR_V2_RUST_OGM_MISMATCH[{rec_id}]: rs={rs_og!r} != lean={lean_out.get('outlier_gated_mahalanobis_cert')!r}"
                )

            if sec_name == "adaptive_dual_firewall":
                z_eval = z2_raw
                if "z1" in w_obj:
                    rs_mah, fp_mah = fast.fast_whitened_residual_sq(
                        sec["w_rows"], p_mat, q_mat, w_obj["z1"], z_eval
                    )
                    rs_iso, fp_iso = fast.fast_alignment_residual_sq(
                        p_mat, q_mat, w_obj["z1"], z_eval
                    )
                    fp_all = fp_all and bool(fp_mah) and bool(fp_iso)
                    if not _same(
                        [rs_mah, rs_iso],
                        [lean_out.get("whitened_residual_sq"), lean_out.get("alignment_residual_sq")],
                    ):
                        errors.append(f"ERR_V2_RUST_DFW_RESIDUAL_MISMATCH[{rec_id}]")
                rs_null, fp_null = fast.fast_null_residual_sq(sec["s"], q_mat, z_eval)
                rs_span, fp_span = fast.fast_in_span_shift_sq(
                    sec["w_span_rows"], sec["mu_span"], sec["s_span"], q_mat, z_eval
                )
                rs_dec, rs_code, fp_dfw = fast.fast_evaluate_dual_firewall(
                    q_mat,
                    sec["w_rows"],
                    sec["w_span_rows"],
                    sec["mu_span"],
                    sec["h"],
                    sec["g"],
                    sec["s"],
                    sec["s_mah"],
                    sec["s_span"],
                    sec["q_step"],
                    sec["tau"],
                    sec["eps_mah_sq"],
                    sec["eps_iso_sq"],
                    sec["eps_null_sq"],
                    sec["eps_span_sq"],
                    z_eval,
                )
                fp_all = fp_all and bool(fp_null) and bool(fp_span) and bool(fp_dfw)
            else:
                z_eval, fp_clip = fast.fast_clip_vec_outliers(clip_bounds, z2_raw)
                rs_mah, fp_mah = fast.fast_whitened_residual_sq(
                    sec["w_rows"], p_mat, q_mat, w_obj["z1"], z_eval
                )
                rs_iso, fp_iso = fast.fast_alignment_residual_sq(
                    p_mat, q_mat, w_obj["z1"], z_eval
                )
                rs_null, fp_null = fast.fast_null_residual_sq(1000, q_mat, z_eval)
                mu_zero = [0] * int(sec["k"])
                rs_span, fp_span = fast.fast_in_span_shift_sq(
                    sec["w_rows"], mu_zero, 1, q_mat, z_eval
                )
                rs_dec, rs_code, fp_dfw = fast.fast_evaluate_dual_firewall(
                    q_mat,
                    sec["w_rows"],
                    sec["w_rows"],
                    mu_zero,
                    sec["h"],
                    sec["g"],
                    1000,
                    sec["s_mah"],
                    1,
                    1,
                    sec["tau"],
                    sec["eps_mah_sq"],
                    sec["eps_iso_sq"],
                    V2_ENVELOPE_CAP_10E28,
                    V2_ENVELOPE_CAP_10E28,
                    z_eval,
                )
                fp_all = (
                    fp_all
                    and bool(fp_clip)
                    and bool(fp_mah)
                    and bool(fp_iso)
                    and bool(fp_null)
                    and bool(fp_span)
                    and bool(fp_dfw)
                )
                if (
                    not _same(
                        [rs_mah, rs_iso],
                        [lean_out.get("whitened_residual_sq"), lean_out.get("alignment_residual_sq")],
                    )
                    or rs_mah != int(w_obj["mah_sq"])
                    or rs_iso != int(w_obj["iso_sq"])
                    or bool(rs_og) != bool(w_obj["cert_pass"])
                ):
                    errors.append(f"ERR_V2_RUST_OR_FIXTURE_RESIDUAL_MISMATCH[{rec_id}]")

            lean_dec, lean_code = lean_out.get("dual_firewall_decision"), lean_out.get("dual_firewall_code")
            if not _same(
                [rs_null, rs_span, rs_dec, rs_code],
                [lean_out.get("null_residual_sq"), lean_out.get("in_span_shift_sq"), lean_dec, lean_code],
            ):
                errors.append(f"ERR_V2_RUST_DFW_MISMATCH[{rec_id}]")

            if fp_all:
                fastpath_ok_count += 1
            else:
                errors.append(f"ERR_V2_FASTPATH_DROPPED[{rec_id}]")

            # 3. Standalone `platonic-verify verify --keyring` Ed25519 `PLATPCR2` parity
            sp_info = spoke_defs[sec_name]
            sp_id = sp_info["spoke_id"]
            ep = spoke_epoch_counter[sp_id]
            spoke_epoch_counter[sp_id] = ep + 1
            r2_bytes = rcodec.encode_receipt_pcr_v2(
                sp_info["weights_pcrw"],
                z2=z_eval,
                epoch_id=ep,
                signing_seed=sp_info["seed"],
            )
            py_kr = rcodec.verify_receipt_keyring_python(keyring_json_path, r2_bytes)
            cli_kr = rcodec.verify_receipt_keyring_cli(keyring_json_path, r2_bytes)
            wanted = [True, rcodec.EXIT_OK, True, sp_id, ep, lean_dec, lean_code]
            if not _same([py_kr.get(name) for name in answer_fields], wanted) or not _same_answer(py_kr, cli_kr):
                errors.append(f"ERR_V2_CLI_KEYRING_MISMATCH[{rec_id}]: py={py_kr}, cli={cli_kr}")
            else:
                cli_ok_count += 1

            stream_frames.append(r2_bytes)
            stream_expected.append((rec_id, wanted, py_kr))

        # 4. Multi-threaded `std::thread::scope` batch FFI parity across all 4 sections (including 8192-D 72B)
        for sec_name, w_list in (
            ("cross_model_soundness", ("w_pass", "w_unsafe", "w_tail", "w_abstain_safe")),
            ("cross_family_abstention", ("w_cross_abstain", "w_unsafe", "w_tail")),
            ("adaptive_dual_firewall", ("w_pass", "w_abstain", "w_reject_null", "w_reject_span")),
            ("frontier_soundness", ("w_pass", "w_unsafe", "w_tail", "w_abstain_safe")),
        ):
            sec = fx[sec_name]
            _, q_mat = mat_cache[sec_name]
            clip_b = (
                fx["cross_model_soundness"]["clip_bounds"]
                if sec_name == "adaptive_dual_firewall"
                else sec["clip_bounds"]
            )
            z_rows = [sec[wn]["z2"] for wn in w_list]
            exp_bools = [
                r["lean"]["outlier_gated_mahalanobis_cert"]
                for r in v2_records
                if r["section"] == sec_name
            ]
            mt_out, mt_fp = fast.fast_batch_outlier_gated_mahalanobis_mt(
                clip_b,
                q_mat,
                sec["w_rows"],
                sec["h"],
                sec["g"],
                sec["s_mah"],
                sec["tau"],
                sec["eps_mah_sq"],
                sec["eps_iso_sq"],
                z_rows,
                n_threads=4,
            )
            if not _same([mt_out, mt_fp], [exp_bools, len(z_rows)]):
                errors.append(
                    f"ERR_V2_MT_BATCH_MISMATCH[{sec_name}]: out={mt_out} (exp {exp_bools}), fp={mt_fp}/{len(z_rows)}"
                )

        # 5. Persistent `platonic-verify stream --keyring --monotonic-epochs` daemon parity across all 15 frames
        with rcodec.KeyringStreamReceiptVerifier(
            keyring_json_path, monotonic_epochs=True
        ) as v2_daemon:
            st_results = v2_daemon.verify_frames(stream_frames)
            daemon_alive = v2_daemon.is_alive
        if len(st_results) != len(stream_expected) or not daemon_alive:
            errors.append(
                f"ERR_V2_STREAM_DAEMON_STATE: len={len(st_results)}, alive={daemon_alive}"
            )
        else:
            for st_res, (rec_id, wanted, py_kr) in zip(st_results, stream_expected):
                if not _same([st_res.get(name) for name in answer_fields], wanted) or not _same_answer(py_kr, st_res):
                    errors.append(f"ERR_V2_STREAM_KEYRING_MISMATCH[{rec_id}]: py={py_kr}, stream={st_res}")
                else:
                    stream_ok_count += 1

    v2_summary = {
        "v2_records_verified": len(v2_records) if not errors else 0,
        "v2_rust_fastpath_records": fastpath_ok_count,
        "v2_cli_keyring_verified": cli_ok_count,
        "v2_stream_keyring_verified": stream_ok_count,
    }
    return errors, v2_summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jsonl",
        type=Path,
        default=None,
        help="Optional pre-exported JSONL path from `lake env lean --run tools/DiffExport.lean`",
    )
    parser.add_argument(
        "--ssh-host",
        type=str,
        default=None,
        help="SSH host (<user@host>) to run DiffExport.lean on, also when a local `lake` exists; without it PLATONIC_SSH_HOST is used only when `lake` is absent",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify 120/120 + 15/15 v2 5-way Lean == Python == Rust single/MT FFI == CLI == Stream Daemon (--keyring) parity",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run 120/120 + 15/15 v2 5-way + MT batch parity check plus 62 semantic + 18 live tamper + 2 grid = 82 adversarial_tamper_vectors",
    )
    args = parser.parse_args(argv)

    if not args.check and not args.self_test:
        parser.error("must specify --check and/or --self-test")

    try:
        rc, fc, mc, dsc, ohc, fhc, rcodec, fast = load_platonic_v06_modules()
        if args.jsonl is not None:
            raw_jsonl = args.jsonl.read_text(encoding="utf-8")
            print(
                f"[NOTE] diff_check: read the recorded export {args.jsonl}; Lean was not run on this tree",
                file=sys.stderr,
            )
        else:
            raw_jsonl = export_lean_jsonl(REPO_ROOT, ssh_host=args.ssh_host)
        records = parse_jsonl_records(raw_jsonl)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    grid_records, v2_records = split_grid_and_v2_records(records)
    if len(v2_records) != EXPECTED_V2_BRIDGE_COUNT:
        print(
            f"[FAIL] ERR_V2_BRIDGE_COUNT: expected {EXPECTED_V2_BRIDGE_COUNT} v2 records from DiffExport.lean, got {len(v2_records)}",
            file=sys.stderr,
        )
        return 1

    if args.self_test:
        failures, summary = run_self_test(
            records, rc, fc, mc, fast, dsc=dsc, ohc=ohc, fhc=fhc, rcodec=rcodec
        )
        if failures:
            for f in failures:
                print(f"[FAIL] {f}", file=sys.stderr)
            return 1
        print(
            f"[OK] diff_check --self-test passed: {summary['agree_count']}/{summary['n_records']} grid + "
            f"{summary.get('v2_records_verified', 0)}/{EXPECTED_V2_BRIDGE_COUNT} v2_bridge "
            f"5-way AGREE (Lean == Python == Rust single/MT batch == platonic-verify CLI == stream daemon --keyring; "
            f"rust_fastpath={summary['rust_fastpath_records']}, "
            f"v2_fastpath={summary.get('v2_rust_fastpath_records', 0)}, "
            f"overflow_escalated={summary['rust_overflow_escalated_records']}, "
            f"cli_verified={summary['cli_verified_records']}, "
            f"stream_verified={summary['stream_verified_records']}, "
            f"overflow_exit3={summary['cli_overflow_records']}, "
            f"weights_refused_by_python_encoder={summary['weights_refused_records']}) "
            f"across {len(summary['categories'])} categories, "
            f"{summary['adversarial_tamper_vectors_rejected']}/{summary['adversarial_tamper_vectors_tested']} adversarial_tamper_vectors rejected "
            f"({summary['semantic_tamper_vectors_tested']} semantic + "
            f"{summary['pcr_binary_tamper_vectors_tested']} live PCR1/PCR2/Ed25519/varint/stream/keyring tamper + "
            f"{summary['adversarial_tamper_vectors']['grid']} grid) "
            f"(sha256={summary['stream_sha256'][:16]}...)"
        )
        return 0

    errs, summary = verify_records(
        grid_records,
        default_five_way_evaluator(rc, fc, mc, dsc, ohc, rcodec, fast, fhc=fhc),
        batch_verifier=lambda recs: verify_batch_group(
            recs, fc, mc, fast, dsc=dsc, ohc=ohc, fhc=fhc, rcodec=rcodec
        ),
    )
    if v2_records:
        v2_errs, v2_summary = verify_v2_bridge_records(
            v2_records,
            fixture_path=DEFAULT_V2_FIXTURE_PATH,
            rc=rc,
            fc=fc,
            mc=mc,
            dsc=dsc,
            ohc=ohc,
            fhc=fhc,
            rcodec=rcodec,
            fast=fast,
        )
        errs.extend(v2_errs)
        summary.update(v2_summary)
    if errs:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print(
        f"[OK] diff_check --check passed: {summary['agree_count']}/{summary['n_records']} grid + "
        f"{summary.get('v2_records_verified', 0)}/{EXPECTED_V2_BRIDGE_COUNT} v2_bridge "
        f"5-way AGREE (Lean == Python == Rust single/MT batch == platonic-verify CLI == stream daemon --keyring; "
        f"cli_verified={summary['cli_verified_records']}, "
        f"stream_verified={summary['stream_verified_records']}, "
        f"sha256={summary['stream_sha256'][:16]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
