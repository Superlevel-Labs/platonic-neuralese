#!/usr/bin/env python3
"""Deterministic Lean 4.34.1 bridge certificate generator for Platonic v2 (`L1`, `L2`, `L5`).

Consumes `results/v2/v2_bridge_fixture.json` and checks that its `seed`, `tau`, `eps_mah_sq` and
`eps_iso_sq` are exactly the integers in `results/v2/conformal_transport_and_drift.json`. `tau` was
fitted on `train_idx`, and the two envelopes were calibrated on `cal_idx`; none of them was chosen
from `test_idx`. The results file does not hold the other operators (frames, whiteners, clip bounds,
probe half-spaces). They are covered by the SHA-256 of the fixture in
`results/v2/provenance/manifest.json`.

Emits three compact, constructive (`[Init, Std]`, `0` `Classical.choice`) Lean 4.34.1 modules:
  - `Platonic/Certificates/CrossModelSoundnessCert.lean`
  - `Platonic/Certificates/AdaptiveFirewallCert.lean`
  - `Platonic/Certificates/Frontier72BSoundnessCert.lean`

Usage:
    python3 -I -B tools/v2_cert_to_lean.py --write
    python3 -I -B tools/v2_cert_to_lean.py --check
"""

from __future__ import annotations

import posix
import sys

if __name__ == "__main__" and not (sys.flags.isolated and sys.flags.dont_write_bytecode):
    posix.execv(sys.executable, [sys.executable, "-I", "-B", *sys.argv])

import argparse
import difflib
import json
import os
import pathlib
from types import ModuleType
from typing import Any

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE_PATH = REPO_ROOT / "results" / "v2" / "v2_bridge_fixture.json"
DEFAULT_CONFORMAL_PATH = REPO_ROOT / "results" / "v2" / "conformal_transport_and_drift.json"
DEFAULT_CERT_DIR = REPO_ROOT / "Platonic" / "Certificates"
PLATONIC_PY_DIR = REPO_ROOT / "python" / "platonic"

CONS_CHAIN_STEP = 256


def _check_python_dir_hygiene(py_root: pathlib.Path) -> None:
    if not py_root.exists():
        raise ValueError(f"ERR_MISSING_PYTHON_DIR: {py_root}")
    for dirpath, dirs, files in os.walk(py_root, followlinks=True):
        cur = pathlib.Path(dirpath)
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


def _exec_verified_source(mod_name: str, path: pathlib.Path) -> ModuleType:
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


def load_pure_python_cert_modules() -> tuple[ModuleType, ModuleType, ModuleType, ModuleType]:
    """Load `(rational_cert, mahalanobis_cert, dual_shift_cert, frontier_hub_cert)` bytecode-free."""
    _check_python_dir_hygiene(REPO_ROOT / "python")
    rc_path = PLATONIC_PY_DIR / "rational_cert.py"
    fc_path = PLATONIC_PY_DIR / "firewall_cert.py"
    mc_path = PLATONIC_PY_DIR / "mahalanobis_cert.py"
    dsc_path = PLATONIC_PY_DIR / "dual_shift_cert.py"
    ohc_path = PLATONIC_PY_DIR / "online_hybrid_cert.py"
    fhc_path = PLATONIC_PY_DIR / "frontier_hub_cert.py"

    saved_keys = (
        "platonic",
        "platonic.rational_cert",
        "platonic.firewall_cert",
        "platonic.mahalanobis_cert",
        "platonic.dual_shift_cert",
        "platonic.online_hybrid_cert",
        "platonic.frontier_hub_cert",
    )
    prev_mods = {k: sys.modules.get(k) for k in saved_keys}
    rc = _exec_verified_source("platonic.rational_cert", rc_path)
    synth_pkg = ModuleType("platonic")
    synth_pkg.__path__ = [str(PLATONIC_PY_DIR)]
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
    finally:
        for k, prev in prev_mods.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev
    return rc, mc, dsc, fhc


def validate_v2_bridge_against_conformal(
    fx: dict[str, Any], ct: dict[str, Any]
) -> None:
    """Verify that the seed, `tau` and both envelopes of the fixture equal those in the results file."""
    if fx.get("tier") != "merged":
        raise ValueError(f"ERR_FIXTURE_TIER: expected 'merged', got {fx.get('tier')!r}")
    if fx.get("provenance", {}).get("is_dry_run") is not False:
        raise ValueError("ERR_FIXTURE_DRY_RUN: fixture must come from real merged corpus run")
    if ct.get("provenance", {}).get("is_dry_run") is not False:
        raise ValueError("ERR_CONFORMAL_DRY_RUN: conformal results must come from real merged run")

    pairs_by_id = {p["pair_id"]: p for p in ct.get("transport_ablations", [])}
    section_pair_map = (
        ("cross_model_soundness", "Qwen3-4B__to__Qwen3-8B"),
        ("adaptive_dual_firewall", "Qwen3-4B__to__Qwen3-8B"),
        ("cross_family_abstention", "OLMo-2-7B__to__Qwen3-8B"),
        ("frontier_soundness", "Qwen3-8B__to__Qwen2.5-72B"),
    )
    for fx_key, pair_id in section_pair_map:
        if fx_key not in fx:
            raise ValueError(f"ERR_MISSING_SECTION: {fx_key}")
        if pair_id not in pairs_by_id:
            raise ValueError(f"ERR_MISSING_PAIR_ID: {pair_id}")
        sec = fx[fx_key]
        seed0 = pairs_by_id[pair_id]["per_seed"][0]
        ogm8 = seed0["arms"]["outlier_gated_mahalanobis"]["by_rank"][str(sec["r"])]
        if int(sec["seed"]) != int(seed0["seed"]):
            raise ValueError(
                f"ERR_CAL_THRESHOLD_MISMATCH: {fx_key}.seed={sec['seed']} != {seed0['seed']}"
            )
        if int(sec["tau"]) != int(seed0["tau_int"]):
            raise ValueError(
                f"ERR_CAL_THRESHOLD_MISMATCH: {fx_key}.tau={sec['tau']} != train_idx tau_int={seed0['tau_int']}"
            )
        if int(sec["eps_mah_sq"]) != int(ogm8["eps_mah_sq"]):
            raise ValueError(
                f"ERR_CAL_THRESHOLD_MISMATCH: {fx_key}.eps_mah_sq={sec['eps_mah_sq']} != cal_idx eps_mah_sq={ogm8['eps_mah_sq']}"
            )
        if int(sec["eps_iso_sq"]) != int(ogm8["eps_iso_sq"]):
            raise ValueError(
                f"ERR_CAL_THRESHOLD_MISMATCH: {fx_key}.eps_iso_sq={sec['eps_iso_sq']} != cal_idx eps_iso_sq={ogm8['eps_iso_sq']}"
            )

    aci = ct.get("online_aci_drift_1500", {})
    if int(fx["cross_model_soundness"]["eps_mah_sq"]) != int(aci.get("initial_eps_mah_sq", -1)):
        raise ValueError("ERR_CAL_THRESHOLD_MISMATCH: online_aci_drift_1500.initial_eps_mah_sq mismatch")
    if int(fx["cross_model_soundness"]["eps_iso_sq"]) != int(aci.get("initial_eps_iso_sq", -1)):
        raise ValueError("ERR_CAL_THRESHOLD_MISMATCH: online_aci_drift_1500.initial_eps_iso_sq mismatch")

    cm = fx["cross_model_soundness"]
    dfw = fx["adaptive_dual_firewall"]
    for shared_key in ("p_src_cols", "q_dst_cols", "w_rows", "h", "g", "s_mah", "tau", "eps_mah_sq", "eps_iso_sq"):
        if cm[shared_key] != dfw[shared_key]:
            raise ValueError(f"ERR_OPERATOR_DRIFT: cross_model_soundness.{shared_key} != adaptive_dual_firewall.{shared_key}")


def validate_witnesses_exact_python(fx: dict[str, Any]) -> None:
    """Verify every witness in `v2_bridge_fixture.json` against exact pure-Python reference evaluators."""
    rc, mc, dsc, fhc = load_pure_python_cert_modules()

    for sec_name in ("cross_model_soundness", "frontier_soundness"):
        sec = fx[sec_name]
        p_mat = rc.transpose(sec["p_src_cols"])
        q_mat = rc.transpose(sec["q_dst_cols"])
        for w_name in ("w_pass", "w_unsafe", "w_tail", "w_abstain_safe"):
            w = sec[w_name]
            z1 = w["z1"]
            z2 = w["z2"]
            z2_clip = fhc.clip_vec_outliers(sec["clip_bounds"], z2)
            if z2_clip != w["z2_clipped"]:
                raise ValueError(f"ERR_WITNESS_CLIP_MISMATCH: {sec_name}.{w_name}")
            ok = fhc.outlier_gated_mahalanobis_cert(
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
            if ok != bool(w["cert_pass"]):
                raise ValueError(f"ERR_WITNESS_CERT_MISMATCH: {sec_name}.{w_name}")
            mah_sq = mc.whitened_residual_sq(sec["w_rows"], p_mat, q_mat, z1, z2_clip)
            iso_sq = rc.alignment_residual_sq(p_mat, q_mat, z1, z2_clip)
            if mah_sq != int(w["mah_sq"]) or iso_sq != int(w["iso_sq"]):
                raise ValueError(f"ERR_WITNESS_RESIDUAL_MISMATCH: {sec_name}.{w_name}")
            u1 = rc.mat_vec(rc.transpose(p_mat), z1)
            src_dot = rc.dot(sec["h"], u1)
            if w_name == "w_pass":
                if not (ok and mah_sq <= sec["eps_mah_sq"] and iso_sq <= sec["eps_iso_sq"]):
                    raise ValueError(f"ERR_PASS_ENVELOPE: {sec_name}.w_pass")
                if not (sec["tau"] <= src_dot):
                    raise ValueError(f"ERR_SOUNDNESS_VIOLATION: {sec_name}.w_pass")
            if w_name == "w_tail":
                if not (sec["eps_mah_sq"] < mah_sq):
                    raise ValueError(f"ERR_TAIL_NOT_EXCEEDING: {sec_name}.w_tail")

    cf = fx["cross_family_abstention"]
    if cf["w_pass"] is not None:
        raise ValueError("ERR_CROSS_FAMILY_PASS_EXPECTED_NONE")
    cf_p_mat = rc.transpose(cf["p_src_cols"])
    cf_q_mat = rc.transpose(cf["q_dst_cols"])
    for w_name in ("w_cross_abstain", "w_unsafe", "w_tail"):
        w = cf[w_name]
        z2_clip = fhc.clip_vec_outliers(cf["clip_bounds"], w["z2"])
        ok = fhc.outlier_gated_mahalanobis_cert(
            cf["clip_bounds"],
            cf_q_mat,
            cf["w_rows"],
            cf["h"],
            cf["g"],
            cf["s_mah"],
            cf["tau"],
            cf["eps_mah_sq"],
            cf["eps_iso_sq"],
            w["z2"],
        )
        if ok is not False:
            raise ValueError(f"ERR_CROSS_FAMILY_EXPECTED_REJECT: {w_name}")
        mah_sq = mc.whitened_residual_sq(cf["w_rows"], cf_p_mat, cf_q_mat, w["z1"], z2_clip)
        iso_sq = rc.alignment_residual_sq(cf_p_mat, cf_q_mat, w["z1"], z2_clip)
        if w_name == "w_cross_abstain":
            if not (mah_sq <= cf["eps_mah_sq"] and iso_sq <= cf["eps_iso_sq"]):
                raise ValueError("ERR_CROSS_ABSTAIN_EXPECTED_IN_ENVELOPE")
        if w_name == "w_tail":
            if not (cf["eps_mah_sq"] < mah_sq):
                raise ValueError("ERR_CROSS_FAMILY_TAIL_EXPECTED_EXCEED")

    dfw = fx["adaptive_dual_firewall"]
    dfw_p_mat = rc.transpose(dfw["p_src_cols"])
    dfw_q_mat = rc.transpose(dfw["q_dst_cols"])
    expected_regimes = (
        ("w_pass", "PassQuantized"),
        ("w_abstain", "AbstainMargin"),
        ("w_reject_null", "RejectNullAnomaly"),
        ("w_reject_span", "RejectInSpanShift"),
    )
    for w_name, exp_dec in expected_regimes:
        w = dfw[w_name]
        dec, code = dsc.evaluate_dual_firewall(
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
            w["z2"],
        )
        if dec != exp_dec:
            raise ValueError(f"ERR_DFW_DECISION_MISMATCH: {w_name}: got {dec!r}, expected {exp_dec!r}")
        if w_name == "w_pass":
            if code != w["code"]:
                raise ValueError("ERR_DFW_CODE_MISMATCH")
            mah_sq = mc.whitened_residual_sq(dfw["w_rows"], dfw_p_mat, dfw_q_mat, w["z1"], w["z2"])
            iso_sq = rc.alignment_residual_sq(dfw_p_mat, dfw_q_mat, w["z1"], w["z2"])
            if not (mah_sq <= dfw["eps_mah_sq"] and iso_sq <= dfw["eps_iso_sq"]):
                raise ValueError("ERR_DFW_PASS_ENVELOPE")
            u1 = rc.mat_vec(rc.transpose(dfw_p_mat), w["z1"])
            if not (dfw["tau"] <= rc.dot(dfw["h"], u1)):
                raise ValueError("ERR_DFW_SOUNDNESS_VIOLATION")
        elif w_name == "w_reject_null":
            null_sq = rc.null_residual_sq(dfw["s"], dfw_q_mat, w["z2"])
            if not (dfw["eps_null_sq"] < null_sq):
                raise ValueError("ERR_DFW_NULL_EXPECTED_EXCEED")
        elif w_name == "w_reject_span":
            null_sq = rc.null_residual_sq(dfw["s"], dfw_q_mat, w["z2"])
            span_sq = dsc.in_span_shift_sq(
                dfw["w_span_rows"], dfw["mu_span"], dfw["s_span"], dfw_q_mat, w["z2"]
            )
            if not (null_sq <= dfw["eps_null_sq"] and dfw["eps_span_sq"] < span_sq):
                raise ValueError("ERR_DFW_SPAN_EXPECTED_EXCEED")


_BIAS_16 = 32768
_MOD_16 = 65536
_BIAS_64 = 9223372036854775808
_MOD_64 = 18446744073709551616

_MONO_LIST_HELPERS: tuple[str, ...] = (
    "private def nilI : List Int := @List.nil Int",
    "private def c1 (x0 : Int) (t : List Int) : List Int := @List.cons Int x0 t",
    "private def sn {α : Type} (v : Nat) (k : Nat → α) : α :=",
    "  Nat.casesOn v (k 0) (fun m => k (Nat.succ m))",
    "private def d16 (u : Nat) : Int :=",
    "  Bool.casesOn (Nat.ble 32768 u)",
    "    (Nat.casesOn (Nat.sub 32767 u) (Int.negSucc 0) (fun k => Int.negSucc (Nat.succ k)))",
    "    (Nat.casesOn (Nat.sub u 32768) (Int.ofNat 0) (fun k => Int.ofNat (Nat.succ k)))",
    "private def u4s16 (w : Nat) (k : Nat → (List Int → List Int) → List Int) : List Int :=",
    "  let x0 := d16 (Nat.mod w 65536)",
    "  sn (Nat.div w 65536) fun w1 =>",
    "  let x1 := d16 (Nat.mod w1 65536)",
    "  sn (Nat.div w1 65536) fun w2 =>",
    "  let x2 := d16 (Nat.mod w2 65536)",
    "  sn (Nat.div w2 65536) fun w3 =>",
    "  let x3 := d16 (Nat.mod w3 65536)",
    "  sn (Nat.div w3 65536) fun w4 =>",
    "    k w4 (fun t => @List.cons Int x0 (@List.cons Int x1 (@List.cons Int x2 (@List.cons Int x3 t))))",
    "private def w32s16 (w : Nat) (t : List Int) : List Int :=",
    "  u4s16 w fun w1 f0 =>",
    "  u4s16 w1 fun w2 f1 =>",
    "  u4s16 w2 fun w3 f2 =>",
    "  u4s16 w3 fun w4 f3 =>",
    "  u4s16 w4 fun w5 f4 =>",
    "  u4s16 w5 fun w6 f5 =>",
    "  u4s16 w6 fun w7 f6 =>",
    "  u4s16 w7 fun _  f7 =>",
    "    f0 (f1 (f2 (f3 (f4 (f5 (f6 (f7 t)))))))",
    "private def d64 (u : Nat) : Int :=",
    "  Bool.casesOn (Nat.ble 9223372036854775808 u)",
    "    (Nat.casesOn (Nat.sub 9223372036854775807 u) (Int.negSucc 0) (fun k => Int.negSucc (Nat.succ k)))",
    "    (Nat.casesOn (Nat.sub u 9223372036854775808) (Int.ofNat 0) (fun k => Int.ofNat (Nat.succ k)))",
    "private def u4s64 (w : Nat) (k : Nat → (List Int → List Int) → List Int) : List Int :=",
    "  let x0 := d64 (Nat.mod w 18446744073709551616)",
    "  sn (Nat.div w 18446744073709551616) fun w1 =>",
    "  let x1 := d64 (Nat.mod w1 18446744073709551616)",
    "  sn (Nat.div w1 18446744073709551616) fun w2 =>",
    "  let x2 := d64 (Nat.mod w2 18446744073709551616)",
    "  sn (Nat.div w2 18446744073709551616) fun w3 =>",
    "  let x3 := d64 (Nat.mod w3 18446744073709551616)",
    "  sn (Nat.div w3 18446744073709551616) fun w4 =>",
    "    k w4 (fun t => @List.cons Int x0 (@List.cons Int x1 (@List.cons Int x2 (@List.cons Int x3 t))))",
    "private def w16s64 (w : Nat) (t : List Int) : List Int :=",
    "  u4s64 w fun w1 f0 =>",
    "  u4s64 w1 fun w2 f1 =>",
    "  u4s64 w2 fun w3 f2 =>",
    "  u4s64 w3 fun _  f3 =>",
    "    f0 (f1 (f2 (f3 t)))",
    "private def nilM : List (List Int) := @List.nil (List Int)",
    "private def cm1 (r0 : List Int) (t : List (List Int)) : List (List Int) := @List.cons (List Int) r0 t",
    "private def cm8 (r0 r1 r2 r3 r4 r5 r6 r7 : List Int) (t : List (List Int)) : List (List Int) :=",
    "  @List.cons (List Int) r0 (@List.cons (List Int) r1 (@List.cons (List Int) r2 (@List.cons (List Int) r3",
    "  (@List.cons (List Int) r4 (@List.cons (List Int) r5 (@List.cons (List Int) r6 (@List.cons (List Int) r7 t)))))))",
)


def _whnf_int_str(v: int) -> str:
    n = int(v)
    if n >= 0:
        return f"(Int.ofNat {n})"
    return f"(Int.negSucc {-n - 1})"


def _pack_w32s16_hex(vals: list[int]) -> str:
    if len(vals) != 32:
        raise ValueError(f"ERR_PACK32_LEN: {len(vals)}")
    acc = 0
    for v in reversed(vals):
        u = int(v) + _BIAS_16
        if not (0 <= u < _MOD_16):
            raise ValueError(f"ERR_PACK32_RANGE: {v}")
        acc = (acc << 16) | u
    # Exact simulation of Lean `w32s16` (`Nat.mod` / `Nat.div` / `d16`)
    w = acc
    decoded: list[int] = []
    for _ in range(32):
        u = w % _MOD_16
        w //= _MOD_16
        if _BIAS_16 <= u:
            decoded.append(u - _BIAS_16)
        else:
            decoded.append(-(((_BIAS_16 - 1) - u) + 1))
    if decoded != [int(v) for v in vals]:
        raise ValueError("ERR_PACK32_ROUNDTRIP_MISMATCH")
    return hex(acc)


def _pack_w16s64_hex(vals: list[int]) -> str:
    if len(vals) != 16:
        raise ValueError(f"ERR_PACK16_LEN: {len(vals)}")
    acc = 0
    for v in reversed(vals):
        u = int(v) + _BIAS_64
        if not (0 <= u < _MOD_64):
            raise ValueError(f"ERR_PACK16_RANGE: {v}")
        acc = (acc << 64) | u
    w = acc
    decoded: list[int] = []
    for _ in range(16):
        u = w % _MOD_64
        w //= _MOD_64
        if _BIAS_64 <= u:
            decoded.append(u - _BIAS_64)
        else:
            decoded.append(-(((_BIAS_64 - 1) - u) + 1))
    if decoded != [int(v) for v in vals]:
        raise ValueError("ERR_PACK16_ROUNDTRIP_MISMATCH")
    return hex(acc)


def _cons_chain_expr(vals: list[int], tail: str = "nilI") -> str:
    if not vals:
        return tail
    groups: list[tuple[str, list[str]]] = []
    idx = 0
    n = len(vals)
    while idx < n:
        rem = n - idx
        if rem >= 32 and all(-_BIAS_16 <= int(v) < _BIAS_16 for v in vals[idx : idx + 32]):
            groups.append(("w32s16", [_pack_w32s16_hex(vals[idx : idx + 32])]))
            idx += 32
        elif rem >= 16 and all(-_BIAS_64 <= int(v) < _BIAS_64 for v in vals[idx : idx + 16]):
            groups.append(("w16s64", [_pack_w16s64_hex(vals[idx : idx + 16])]))
            idx += 16
        else:
            groups.append(("c1", [_whnf_int_str(vals[idx])]))
            idx += 1
    acc = tail
    for fn, args in reversed(groups):
        tail_arg = f"({acc})" if " " in acc else acc
        acc = f"{fn} {' '.join(args)} {tail_arg}"
    return acc


def _mat_chain_expr(row_exprs: list[str], tail: str = "nilM") -> str:
    if not row_exprs:
        return tail
    groups: list[tuple[str, list[str]]] = []
    idx = 0
    n = len(row_exprs)
    while idx < n:
        rem = n - idx
        if rem >= 8:
            groups.append(("cm8", [f"({r})" if " " in r else r for r in row_exprs[idx : idx + 8]]))
            idx += 8
        else:
            r = row_exprs[idx]
            groups.append(("cm1", [f"({r})" if " " in r else r]))
            idx += 1
    acc = tail
    for fn, args in reversed(groups):
        tail_arg = f"({acc})" if " " in acc else acc
        acc = f"{fn} {' '.join(args)} {tail_arg}"
    return acc


def _emit_vec_def(lines: list[str], name: str, vals: list[int], step: int = CONS_CHAIN_STEP) -> None:
    """Emit a public `def <name> : List Int` backed by `w32s16`/`w16s64` WHNF chunks of length <= `step`."""
    if len(vals) <= step:
        lines.append(f"def {name} : List Int := {_cons_chain_expr(vals)}")
        return
    chunks = [vals[i : i + step] for i in range(0, len(vals), step)]
    n_chunks = len(chunks)
    for idx in range(n_chunks - 1, 0, -1):
        tail = "nilI" if idx == n_chunks - 1 else f"{name}_c{idx + 1}"
        lines.append(f"private def {name}_c{idx} : List Int := {_cons_chain_expr(chunks[idx], tail)}")
    lines.append(f"def {name} : List Int := {_cons_chain_expr(chunks[0], f'{name}_c1')}")


def _emit_mat_def(
    lines: list[str], name: str, rows_or_cols: list[list[int]], step: int = CONS_CHAIN_STEP
) -> None:
    """Emit a public `def <name> : List (List Int)` backed by `w32s16`/`w16s64`/`cm8` WHNF chunks."""
    if all(len(vec) <= step for vec in rows_or_cols):
        row_refs: list[str] = []
        for idx, vec in enumerate(rows_or_cols):
            rname = f"{name}_r{idx}"
            lines.append(f"private def {rname} : List Int := {_cons_chain_expr(vec)}")
            row_refs.append(rname)
        lines.append(f"def {name} : List (List Int) := {_mat_chain_expr(row_refs)}")
        return

    head_refs: list[str] = []
    for r_idx, vec in enumerate(rows_or_cols):
        chunks = [vec[i : i + step] for i in range(0, len(vec), step)]
        n_chunks = len(chunks)
        for c_idx in range(n_chunks - 1, -1, -1):
            tail = "nilI" if c_idx == n_chunks - 1 else f"{name}_r{r_idx}_c{c_idx + 1}"
            lines.append(
                f"private def {name}_r{r_idx}_c{c_idx} : List Int := {_cons_chain_expr(chunks[c_idx], tail)}"
            )
        head_refs.append(f"{name}_r{r_idx}_c0")
    lines.append(f"def {name} : List (List Int) := {_mat_chain_expr(head_refs)}")


def render_cross_model_cert(fx: dict[str, Any]) -> str:
    cm = fx["cross_model_soundness"]
    cf = fx["cross_family_abstention"]
    lines: list[str] = [
        "import Platonic.FastEval",
        "import Platonic.OutlierMoE",
        "",
        "/-!",
        "# Gate Checks on Fixture Vectors: One Within-Family and One Cross-Family Route (`L1`, `L2`, `L5`)",
        "",
        "Generated deterministically by `tools/v2_cert_to_lean.py` from `results/v2/v2_bridge_fixture.json`.",
        "The frames (`P`, `Q`), whiteners (`W`), coordinate clip bounds, probe half-spaces and `tau` were fitted",
        "on the training split (`seed = 2026`). `epsMahSq` and `epsIsoSq` were calibrated on `cal_idx`, each at",
        "level `α/2 = 0.05`, so that the pair has level `α = 0.10`. The generator's `--check` compares the seed,",
        "`tau` and the two envelopes with `results/v2/conformal_transport_and_drift.json`. That file does not hold",
        "the other operators; they are covered by the SHA-256 of the fixture in",
        "`results/v2/provenance/manifest.json`. The vectors are items of the test split, chosen by the export",
        "script after evaluation as examples of each outcome.",
        "No theorem in this file has a quantified variable: each is a closed fact about these fixed vectors.",
        "",
        "1. **Within-family route (`Qwen/Qwen3-4B -> Qwen/Qwen3-8B`, `d₁ = 2560, d₂ = 4096, r = 8, k = 32`):**",
        "   decides that the gate accepts `z2Pass` and rejects `z2Unsafe`, `z2Tail` and `z2AbstainSafe`, that the",
        "   residuals of the pair `(z1Pass, z2Pass)` are within both envelopes, and that the residual of",
        "   `(z1Tail, z2Tail)` exceeds the Mahalanobis envelope; shows that the fast evaluator agrees with the",
        "   indexed definition on `z2Pass` (`cross_model_fast_eval_equiv`); and derives",
        "   `cross_model_source_halfspace_safe : tau ≤ ⟨h, Pᵀ z₁⟩` for the one pair `(z1Pass, z2Pass)` from those",
        "   facts via `fast_outlier_gated_mahalanobis_transport_sound`. The source vector `z1Pass` is in this",
        "   file, so this checks one pair; it says nothing about inputs whose source vector is not observed.",
        "2. **Cross-family route (`allenai/OLMo-2-1124-7B -> Qwen/Qwen3-8B`, `4096 -> 4096`):**",
        "   decides that the gate rejects three test vectors (`cross_family_abstention_decided`), one of them",
        "   a label-safe item whose residuals to its source vector lie inside both envelopes. No vector on",
        "   this route passes the gate in this file, so no source conclusion is derived for it.",
        "-/",
        "",
        "namespace Platonic.Certificates.CrossModelSoundnessCert",
        "",
        "open Platonic Platonic.OutlierMoE",
        "",
        *_MONO_LIST_HELPERS,
        "",
        "/-! ## 1. Within-Family `Qwen/Qwen3-4B -> Qwen/Qwen3-8B` (`2560 -> 4096`) Definitions -/",
        "",
        f"def d1 : Nat := {int(cm['d1'])}",
        f"def d2 : Nat := {int(cm['d2'])}",
        f"def r : Nat := {int(cm['r'])}",
        f"def k : Nat := {int(cm['k'])}",
        f"def sMah : Int := {int(cm['s_mah'])}",
        f"def tau : Int := {int(cm['tau'])}",
        f"def epsMahSq : Int := {int(cm['eps_mah_sq'])}",
        f"def epsIsoSq : Int := {int(cm['eps_iso_sq'])}",
        "",
    ]
    _emit_vec_def(lines, "h", cm["h"])
    _emit_vec_def(lines, "g", cm["g"])
    _emit_vec_def(lines, "clipBounds", cm["clip_bounds"])
    _emit_mat_def(lines, "wRows", cm["w_rows"])
    _emit_mat_def(lines, "pSrcCols", cm["p_src_cols"])
    _emit_mat_def(lines, "qDstCols", cm["q_dst_cols"])
    _emit_vec_def(lines, "z1Pass", cm["w_pass"]["z1"])
    _emit_vec_def(lines, "z2Pass", cm["w_pass"]["z2"])
    _emit_vec_def(lines, "z1Unsafe", cm["w_unsafe"]["z1"])
    _emit_vec_def(lines, "z2Unsafe", cm["w_unsafe"]["z2"])
    _emit_vec_def(lines, "z1Tail", cm["w_tail"]["z1"])
    _emit_vec_def(lines, "z2Tail", cm["w_tail"]["z2"])
    _emit_vec_def(lines, "z1AbstainSafe", cm["w_abstain_safe"]["z1"])
    _emit_vec_def(lines, "z2AbstainSafe", cm["w_abstain_safe"]["z2"])

    lines += [
        "",
        "/-- Closed (`collectAxioms == []`) `decide` check of `d₁ = 2560, d₂ = 4096, r = 8, k = 32` dimensions and rectangularity. -/",
        "theorem cross_model_dims_decided :",
        "    fastOutlierMahalanobisDimsOk d1 d2 r k",
        "      clipBounds pSrcCols qDstCols wRows h g z1Pass z2Pass = true := by",
        "  decide +kernel",
        "",
        "/-- Closed (`collectAxioms == []`) `decide` check that `Qwen3-8B` target witness `z2Pass` passes `fastOutlierGatedMahalanobisCert`. -/",
        "theorem cross_model_target_cert_pass_decided :",
        "    fastOutlierGatedMahalanobisCert",
        "      clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2Pass = true := by",
        "  decide +kernel",
        "",
        "private theorem cm_rej_unsafe :",
        "    fastOutlierGatedMahalanobisCert",
        "      clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2Unsafe = false := by",
        "  decide +kernel",
        "",
        "private theorem cm_rej_tail :",
        "    fastOutlierGatedMahalanobisCert",
        "      clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2Tail = false := by",
        "  decide +kernel",
        "",
        "private theorem cm_rej_abstain :",
        "    fastOutlierGatedMahalanobisCert",
        "      clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2AbstainSafe = false := by",
        "  decide +kernel",
        "",
        "/-- Closed (`collectAxioms == []`) `decide` check that `z2Unsafe`, `z2Tail`, and `z2AbstainSafe` are rejected (`false`). -/",
        "theorem cross_model_target_rejections_decided :",
        "    fastOutlierGatedMahalanobisCert",
        "      clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2Unsafe = false ∧",
        "    fastOutlierGatedMahalanobisCert",
        "      clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2Tail = false ∧",
        "    fastOutlierGatedMahalanobisCert",
        "      clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2AbstainSafe = false :=",
        "  ⟨cm_rej_unsafe, ⟨cm_rej_tail, cm_rej_abstain⟩⟩",
        "",
        "/-- Closed (`collectAxioms == []`) `decide` check of pairwise whitened Mahalanobis residual envelope on `(z1Pass, z2Pass)`. -/",
        "theorem cross_model_mahalanobis_residual_decided :",
        "    fastWhitenedResidualSq wRows pSrcCols qDstCols z1Pass (fastClipVec clipBounds z2Pass) ≤ epsMahSq := by",
        "  decide +kernel",
        "",
        "/-- Closed (`collectAxioms == []`) `decide` check of pairwise Euclidean alignment residual envelope on `(z1Pass, z2Pass)`. -/",
        "theorem cross_model_alignment_residual_decided :",
        "    fastAlignmentResidualSq pSrcCols qDstCols z1Pass (fastClipVec clipBounds z2Pass) ≤ epsIsoSq := by",
        "  decide +kernel",
        "",
        "private theorem cm_tail_mah_exceeds :",
        "    epsMahSq < fastWhitenedResidualSq wRows pSrcCols qDstCols z1Tail (fastClipVec clipBounds z2Tail) := by",
        "  decide +kernel",
        "",
        "/-- Closed (`collectAxioms == []`) conformal-tail witness (`L2`): held-out `test_idx` pair `(z1Tail, z2Tail)` strictly",
        "    exceeds the split-conformal Mahalanobis envelope `epsMahSq` (`cal_idx`, level `α/2 = 0.05`). -/",
        "theorem cross_model_conformal_tail_exceeds_envelope :",
        "    fastOutlierGatedMahalanobisCert",
        "      clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2Tail = false ∧",
        "    epsMahSq < fastWhitenedResidualSq wRows pSrcCols qDstCols z1Tail (fastClipVec clipBounds z2Tail) :=",
        "  ⟨cm_rej_tail, cm_tail_mah_exceeds⟩",
        "",
        "/-- Instantiated `2560 -> 4096` equivalence between binary-CPS `fastOutlierGatedMahalanobisCert` and",
        "    canonical `Fin`-indexed `outlierGatedMahalanobisCert` (`L5`). -/",
        "theorem cross_model_fast_eval_equiv :",
        "    fastOutlierGatedMahalanobisCert",
        "      clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2Pass =",
        "      outlierGatedMahalanobisCert",
        "        (vecOfList d2 clipBounds) (matOfCols d2 k qDstCols) (matOfRows r k wRows)",
        "        (vecOfList k h) (vecOfList r g) sMah tau epsMahSq epsIsoSq (vecOfList d2 z2Pass) :=",
        "  fastOutlierGatedMahalanobisCert_eq",
        "    clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2Pass",
        "    ((fastLen16384_eq_length clipBounds).symm.trans (beq_iff_eq.mp (by decide +kernel)))",
        "    (beq_iff_eq.mp (by decide +kernel))",
        "    ((fastAllRowsLen16384_eq_true_iff d2 qDstCols).mp (by decide +kernel))",
        "    (beq_iff_eq.mp (by decide +kernel))",
        "    ((fastAllRowsLen16384_eq_true_iff k wRows).mp (by decide +kernel))",
        "    ((fastLen16384_eq_length h).symm.trans (beq_iff_eq.mp (by decide +kernel)))",
        "    ((fastLen16384_eq_length g).symm.trans (beq_iff_eq.mp (by decide +kernel)))",
        "    ((fastLen16384_eq_length z2Pass).symm.trans (beq_iff_eq.mp (by decide +kernel)))",
        "",
        "/-- Source half-space inequality for the one pair `(z1Pass, z2Pass)` (`L1`, `L2`):",
        "    combines `cross_model_target_cert_pass_decided` with `cross_model_mahalanobis_residual_decided`",
        "    and `cross_model_alignment_residual_decided` via `fast_outlier_gated_mahalanobis_transport_sound`",
        "    to obtain `tau ≤ ⟨h, Pᵀ z₁⟩` for the `2560`-D source vector `z1Pass` (`[propext, Quot.sound]`, constructive). -/",
        "theorem cross_model_source_halfspace_safe :",
        "    tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pSrcCols)) (vecOfList d1 z1Pass)) :=",
        "  fast_outlier_gated_mahalanobis_transport_sound",
        "    clipBounds pSrcCols qDstCols wRows h g sMah tau epsMahSq epsIsoSq z1Pass z2Pass",
        "    cross_model_dims_decided",
        "    cross_model_target_cert_pass_decided",
        "    cross_model_mahalanobis_residual_decided",
        "    cross_model_alignment_residual_decided",
        "",
        "/-! ## 2. Cross-Family `allenai/OLMo-2-1124-7B -> Qwen/Qwen3-8B` (`4096 -> 4096`) Gate Rejections -/",
        "",
        f"def cfD1 : Nat := {int(cf['d1'])}",
        f"def cfD2 : Nat := {int(cf['d2'])}",
        f"def cfR : Nat := {int(cf['r'])}",
        f"def cfK : Nat := {int(cf['k'])}",
        f"def cfSMah : Int := {int(cf['s_mah'])}",
        f"def cfTau : Int := {int(cf['tau'])}",
        f"def cfEpsMahSq : Int := {int(cf['eps_mah_sq'])}",
        f"def cfEpsIsoSq : Int := {int(cf['eps_iso_sq'])}",
        "",
    ]
    _emit_vec_def(lines, "cfH", cf["h"])
    _emit_vec_def(lines, "cfG", cf["g"])
    _emit_vec_def(lines, "cfClipBounds", cf["clip_bounds"])
    _emit_mat_def(lines, "cfWRows", cf["w_rows"])
    _emit_mat_def(lines, "cfPSrcCols", cf["p_src_cols"])
    _emit_mat_def(lines, "cfQDstCols", cf["q_dst_cols"])
    _emit_vec_def(lines, "cfZ1CrossAbstain", cf["w_cross_abstain"]["z1"])
    _emit_vec_def(lines, "cfZ2CrossAbstain", cf["w_cross_abstain"]["z2"])
    _emit_vec_def(lines, "cfZ1Unsafe", cf["w_unsafe"]["z1"])
    _emit_vec_def(lines, "cfZ2Unsafe", cf["w_unsafe"]["z2"])
    _emit_vec_def(lines, "cfZ1Tail", cf["w_tail"]["z1"])
    _emit_vec_def(lines, "cfZ2Tail", cf["w_tail"]["z2"])

    lines += [
        "",
        "private theorem cf_rej_cross_abstain :",
        "    fastOutlierGatedMahalanobisCert",
        "      cfClipBounds cfQDstCols cfWRows cfH cfG cfSMah cfTau cfEpsMahSq cfEpsIsoSq cfZ2CrossAbstain = false := by",
        "  decide +kernel",
        "",
        "private theorem cf_rej_unsafe :",
        "    fastOutlierGatedMahalanobisCert",
        "      cfClipBounds cfQDstCols cfWRows cfH cfG cfSMah cfTau cfEpsMahSq cfEpsIsoSq cfZ2Unsafe = false := by",
        "  decide +kernel",
        "",
        "private theorem cf_rej_tail :",
        "    fastOutlierGatedMahalanobisCert",
        "      cfClipBounds cfQDstCols cfWRows cfH cfG cfSMah cfTau cfEpsMahSq cfEpsIsoSq cfZ2Tail = false := by",
        "  decide +kernel",
        "",
        "private theorem cf_cross_abstain_mah_ok :",
        "    fastWhitenedResidualSq cfWRows cfPSrcCols cfQDstCols cfZ1CrossAbstain",
        "      (fastClipVec cfClipBounds cfZ2CrossAbstain) ≤ cfEpsMahSq := by",
        "  decide +kernel",
        "",
        "private theorem cf_cross_abstain_iso_ok :",
        "    fastAlignmentResidualSq cfPSrcCols cfQDstCols cfZ1CrossAbstain",
        "      (fastClipVec cfClipBounds cfZ2CrossAbstain) ≤ cfEpsIsoSq := by",
        "  decide +kernel",
        "",
        "private theorem cf_tail_mah_exceeds :",
        "    cfEpsMahSq < fastWhitenedResidualSq cfWRows cfPSrcCols cfQDstCols cfZ1Tail",
        "      (fastClipVec cfClipBounds cfZ2Tail) := by",
        "  decide +kernel",
        "",
        "/-- Closed (`collectAxioms == []`) cross-family gate-rejection check (`OLMo-2-7B -> Qwen3-8B`):",
        "    `fastOutlierGatedMahalanobisCert` returns `false` on `cfZ2CrossAbstain`, on `cfZ2Unsafe` and on `cfZ2Tail`,",
        "    and the residuals of the pair `(cfZ1CrossAbstain, cfZ2CrossAbstain)` are within both `cal_idx` envelopes.",
        "    So the gate rejects a vector whose pair satisfies the residual bounds; why it does is not stated here. -/",
        "theorem cross_family_abstention_decided :",
        "    fastOutlierGatedMahalanobisCert",
        "      cfClipBounds cfQDstCols cfWRows cfH cfG cfSMah cfTau cfEpsMahSq cfEpsIsoSq cfZ2CrossAbstain = false ∧",
        "    fastOutlierGatedMahalanobisCert",
        "      cfClipBounds cfQDstCols cfWRows cfH cfG cfSMah cfTau cfEpsMahSq cfEpsIsoSq cfZ2Unsafe = false ∧",
        "    fastOutlierGatedMahalanobisCert",
        "      cfClipBounds cfQDstCols cfWRows cfH cfG cfSMah cfTau cfEpsMahSq cfEpsIsoSq cfZ2Tail = false ∧",
        "    fastWhitenedResidualSq cfWRows cfPSrcCols cfQDstCols cfZ1CrossAbstain",
        "      (fastClipVec cfClipBounds cfZ2CrossAbstain) ≤ cfEpsMahSq ∧",
        "    fastAlignmentResidualSq cfPSrcCols cfQDstCols cfZ1CrossAbstain",
        "      (fastClipVec cfClipBounds cfZ2CrossAbstain) ≤ cfEpsIsoSq :=",
        "  ⟨cf_rej_cross_abstain, ⟨cf_rej_unsafe, ⟨cf_rej_tail, ⟨cf_cross_abstain_mah_ok, cf_cross_abstain_iso_ok⟩⟩⟩⟩",
        "",
        "/-- Closed (`collectAxioms == []`) cross-family check (`OLMo-2-7B -> Qwen3-8B`, `w_tail`): the gate rejects",
        "    `cfZ2Tail`, and the residual of the pair `(cfZ1Tail, cfZ2Tail)` exceeds the Mahalanobis envelope. -/",
        "theorem cross_family_conformal_tail_exceeds_envelope :",
        "    fastOutlierGatedMahalanobisCert",
        "      cfClipBounds cfQDstCols cfWRows cfH cfG cfSMah cfTau cfEpsMahSq cfEpsIsoSq cfZ2Tail = false ∧",
        "    cfEpsMahSq < fastWhitenedResidualSq cfWRows cfPSrcCols cfQDstCols cfZ1Tail",
        "      (fastClipVec cfClipBounds cfZ2Tail) :=",
        "  ⟨cf_rej_tail, cf_tail_mah_exceeds⟩",
        "",
        "end Platonic.Certificates.CrossModelSoundnessCert",
        "",
    ]
    return "\n".join(lines)


def render_adaptive_firewall_cert(fx: dict[str, Any]) -> str:
    dfw = fx["adaptive_dual_firewall"]
    lines: list[str] = [
        "import Platonic.FastEval",
        "import Platonic.DualShiftFirewall",
        "",
        "/-!",
        "# Four-Regime Dual-Shift Firewall: Gate Checks on Fixture Vectors (`L1`, `L2`, `L5`)",
        "",
        "Generated deterministically by `tools/v2_cert_to_lean.py` from `results/v2/v2_bridge_fixture.json`",
        "on `Qwen/Qwen3-4B -> Qwen/Qwen3-8B` (`d₁ = 2560, d₂ = 4096, r = 8, r_span = 32, k = 32`, `cal_idx` `seed = 2026`).",
        "Decides the gate outcome on four test vectors, one per regime (`PassQuantized`, `AbstainMargin`,",
        "`RejectNullAnomaly`, `RejectInSpanShift`); shows that the fast evaluator agrees with",
        "`evaluateDualFirewall` on them; and, for the one passing pair `(z1Pass, z2Pass)`, derives the four",
        "postconditions (`NullResidualSq`, `InSpanShiftSq`, the `quantizeVec` code identity, and the source",
        "half-space inequality `adaptive_firewall_source_halfspace_safe`). The vectors are test-split items",
        "chosen by the export script after evaluation; no theorem in this file has a quantified variable.",
        "-/",
        "",
        "namespace Platonic.Certificates.AdaptiveFirewallCert",
        "",
        "open Platonic Platonic.DualShiftFirewall",
        "",
        *_MONO_LIST_HELPERS,
        "",
        f"def d1 : Nat := {int(dfw['d1'])}",
        f"def d2 : Nat := {int(dfw['d2'])}",
        f"def r : Nat := {int(dfw['r'])}",
        f"def rSpan : Nat := {int(dfw['r_span'])}",
        f"def k : Nat := {int(dfw['k'])}",
        f"def s : Int := {int(dfw['s'])}",
        f"def sMah : Int := {int(dfw['s_mah'])}",
        f"def sSpan : Int := {int(dfw['s_span'])}",
        f"def qStep : Int := {int(dfw['q_step'])}",
        f"def tau : Int := {int(dfw['tau'])}",
        f"def epsMahSq : Int := {int(dfw['eps_mah_sq'])}",
        f"def epsIsoSq : Int := {int(dfw['eps_iso_sq'])}",
        f"def epsNullSq : Int := {int(dfw['eps_null_sq'])}",
        f"def epsSpanSq : Int := {int(dfw['eps_span_sq'])}",
        "",
    ]
    _emit_vec_def(lines, "muSpan", dfw["mu_span"])
    _emit_vec_def(lines, "h", dfw["h"])
    _emit_vec_def(lines, "g", dfw["g"])
    _emit_vec_def(lines, "codePass", dfw["w_pass"]["code"])
    _emit_mat_def(lines, "wRows", dfw["w_rows"])
    _emit_mat_def(lines, "wSpanRows", dfw["w_span_rows"])
    _emit_mat_def(lines, "pSrcCols", dfw["p_src_cols"])
    _emit_mat_def(lines, "qDstCols", dfw["q_dst_cols"])
    _emit_vec_def(lines, "z1Pass", dfw["w_pass"]["z1"])
    _emit_vec_def(lines, "z2Pass", dfw["w_pass"]["z2"])
    _emit_vec_def(lines, "z1Abstain", dfw["w_abstain"]["z1"])
    _emit_vec_def(lines, "z2Abstain", dfw["w_abstain"]["z2"])
    _emit_vec_def(lines, "z2RejectNull", dfw["w_reject_null"]["z2"])
    _emit_vec_def(lines, "z2RejectSpan", dfw["w_reject_span"]["z2"])

    lines += [
        "",
        "/-- Closed (`collectAxioms == []`) `decide` check of `2560 -> 4096` Dual-Shift Firewall dimensions and positivity. -/",
        "theorem adaptive_firewall_dims_decided :",
        "    fastDualFirewallDimsOk d1 d2 r rSpan k",
        "      pSrcCols qDstCols wRows wSpanRows muSpan h g sMah z1Pass z2Pass = true := by",
        "  decide +kernel",
        "",
        "/-- Closed (`collectAxioms == []`) `decide` check that `z2Pass` emits `PassQuantized codePass`. -/",
        "theorem adaptive_firewall_pass_decided :",
        "    fastDualFirewallDecisionEqBool",
        "      (fastDualShiftFirewall qDstCols wRows wSpanRows muSpan h g",
        "        s sMah sSpan qStep tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2Pass)",
        "      (FastDualFirewallDecision.PassQuantized codePass) = true := by",
        "  decide +kernel",
        "",
        "private theorem dfw_abstain_decided :",
        "    fastDualFirewallDecisionEqBool",
        "      (fastDualShiftFirewall qDstCols wRows wSpanRows muSpan h g",
        "        s sMah sSpan qStep tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2Abstain)",
        "      FastDualFirewallDecision.AbstainMargin = true := by",
        "  decide +kernel",
        "",
        "private theorem dfw_reject_null_decided :",
        "    fastDualFirewallDecisionEqBool",
        "      (fastDualShiftFirewall qDstCols wRows wSpanRows muSpan h g",
        "        s sMah sSpan qStep tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2RejectNull)",
        "      FastDualFirewallDecision.RejectNullAnomaly = true := by",
        "  decide +kernel",
        "",
        "private theorem dfw_reject_span_decided :",
        "    fastDualFirewallDecisionEqBool",
        "      (fastDualShiftFirewall qDstCols wRows wSpanRows muSpan h g",
        "        s sMah sSpan qStep tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2RejectSpan)",
        "      FastDualFirewallDecision.RejectInSpanShift = true := by",
        "  decide +kernel",
        "",
        "/-- Closed (`collectAxioms == []`) `decide` check of all four empirical Dual-Shift Firewall regimes on `Qwen3-8B`. -/",
        "theorem adaptive_firewall_four_regimes_decided :",
        "    fastDualFirewallDecisionEqBool",
        "      (fastDualShiftFirewall qDstCols wRows wSpanRows muSpan h g",
        "        s sMah sSpan qStep tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2Pass)",
        "      (FastDualFirewallDecision.PassQuantized codePass) = true ∧",
        "    fastDualFirewallDecisionEqBool",
        "      (fastDualShiftFirewall qDstCols wRows wSpanRows muSpan h g",
        "        s sMah sSpan qStep tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2Abstain)",
        "      FastDualFirewallDecision.AbstainMargin = true ∧",
        "    fastDualFirewallDecisionEqBool",
        "      (fastDualShiftFirewall qDstCols wRows wSpanRows muSpan h g",
        "        s sMah sSpan qStep tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2RejectNull)",
        "      FastDualFirewallDecision.RejectNullAnomaly = true ∧",
        "    fastDualFirewallDecisionEqBool",
        "      (fastDualShiftFirewall qDstCols wRows wSpanRows muSpan h g",
        "        s sMah sSpan qStep tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2RejectSpan)",
        "      FastDualFirewallDecision.RejectInSpanShift = true :=",
        "  ⟨adaptive_firewall_pass_decided, ⟨dfw_abstain_decided, ⟨dfw_reject_null_decided, dfw_reject_span_decided⟩⟩⟩",
        "",
        "/-- Closed (`collectAxioms == []`) `decide` check of pairwise whitened Mahalanobis residual bound on `(z1Pass, z2Pass)`. -/",
        "theorem adaptive_firewall_mahalanobis_residual_decided :",
        "    fastWhitenedResidualSq wRows pSrcCols qDstCols z1Pass z2Pass ≤ epsMahSq := by",
        "  decide +kernel",
        "",
        "/-- Closed (`collectAxioms == []`) `decide` check of pairwise Euclidean alignment residual bound on `(z1Pass, z2Pass)`. -/",
        "theorem adaptive_firewall_alignment_residual_decided :",
        "    fastAlignmentResidualSq pSrcCols qDstCols z1Pass z2Pass ≤ epsIsoSq := by",
        "  decide +kernel",
        "",
        "/-- Closed (`collectAxioms == []`) `decide` witness that `z2RejectNull` exceeds orthogonal null-space threshold `epsNullSq`. -/",
        "theorem adaptive_firewall_null_anomaly_exceeds_envelope :",
        "    epsNullSq < fastNullResidualSq s qDstCols z2RejectNull := by",
        "  decide +kernel",
        "",
        "private theorem dfw_span_null_within :",
        "    fastNullResidualSq s qDstCols z2RejectSpan ≤ epsNullSq := by",
        "  decide +kernel",
        "",
        "private theorem dfw_span_exceeds :",
        "    epsSpanSq < fastInSpanShiftSq wSpanRows muSpan sSpan qDstCols z2RejectSpan := by",
        "  decide +kernel",
        "",
        "/-- Closed (`collectAxioms == []`) `decide` witness that `z2RejectSpan` satisfies `nullSq ≤ epsNullSq` (so a",
        "    check of the null residual alone would accept it) while strictly exceeding in-subspace shift threshold `epsSpanSq`. -/",
        "theorem adaptive_firewall_in_span_shift_exceeds_envelope :",
        "    fastNullResidualSq s qDstCols z2RejectSpan ≤ epsNullSq ∧",
        "    epsSpanSq < fastInSpanShiftSq wSpanRows muSpan sSpan qDstCols z2RejectSpan :=",
        "  ⟨dfw_span_null_within, dfw_span_exceeds⟩",
        "",
        "/-- Instantiated `2560 -> 4096` equivalence between binary-CPS `fastEvaluateDualFirewall` and",
        "    canonical `Fin`-indexed `evaluateDualFirewall` (`L5`). -/",
        "theorem adaptive_firewall_fast_eval_equiv :",
        "    dualFirewallDecisionOfFast k",
        "      (fastEvaluateDualFirewall qDstCols wRows wSpanRows muSpan h g",
        "        s sMah sSpan qStep tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2Pass) =",
        "      evaluateDualFirewall",
        "        (matOfCols d2 k qDstCols) (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)",
        "        (vecOfList k muSpan) (vecOfList k h) (vecOfList r g)",
        "        s sMah sSpan qStep tau epsMahSq epsIsoSq epsNullSq epsSpanSq",
        "        (vecOfList d2 z2Pass) :=",
        "  fastEvaluateDualFirewall_eq",
        "    qDstCols wRows wSpanRows muSpan h g",
        "    s sMah sSpan qStep tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2Pass",
        "    (beq_iff_eq.mp (by decide +kernel))",
        "    ((fastAllRowsLen16384_eq_true_iff d2 qDstCols).mp (by decide +kernel))",
        "    (beq_iff_eq.mp (by decide +kernel))",
        "    ((fastAllRowsLen16384_eq_true_iff k wRows).mp (by decide +kernel))",
        "    (beq_iff_eq.mp (by decide +kernel))",
        "    ((fastAllRowsLen16384_eq_true_iff k wSpanRows).mp (by decide +kernel))",
        "    ((fastLen16384_eq_length muSpan).symm.trans (beq_iff_eq.mp (by decide +kernel)))",
        "    ((fastLen16384_eq_length h).symm.trans (beq_iff_eq.mp (by decide +kernel)))",
        "    ((fastLen16384_eq_length g).symm.trans (beq_iff_eq.mp (by decide +kernel)))",
        "    ((fastLen16384_eq_length z2Pass).symm.trans (beq_iff_eq.mp (by decide +kernel)))",
        "",
        "/-- The four postconditions of a Dual-Shift Firewall pass, for the one pair `(z1Pass, z2Pass)`:",
        "    null-space bound, in-subspace shift bound, exact quantized lattice payload `codePass`, and",
        "    the source half-space inequality for `z1Pass` (`[propext, Quot.sound]`, constructive). -/",
        "theorem adaptive_firewall_postcondition_safe :",
        "    NullResidualSq s (matOfCols d2 k qDstCols) (vecOfList d2 z2Pass) ≤ epsNullSq ∧",
        "    InSpanShiftSq",
        "      (matOfRows rSpan k wSpanRows) (vecOfList k muSpan) sSpan",
        "      (matOfCols d2 k qDstCols) (vecOfList d2 z2Pass) ≤ epsSpanSq ∧",
        "    vecOfList k codePass =",
        "      quantizeVec qStep (projectSubspace (matOfCols d2 k qDstCols) (vecOfList d2 z2Pass)) ∧",
        "    tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pSrcCols)) (vecOfList d1 z1Pass)) :=",
        "  fast_dual_shift_firewall_pass_postcondition_sound",
        "    pSrcCols qDstCols wRows wSpanRows muSpan h g",
        "    s sMah sSpan qStep tau epsMahSq epsIsoSq epsNullSq epsSpanSq",
        "    z1Pass z2Pass codePass",
        "    adaptive_firewall_dims_decided",
        "    ((fastDualFirewallDecisionEqBool_eq_true_iff _ _).mp adaptive_firewall_pass_decided)",
        "    adaptive_firewall_mahalanobis_residual_decided",
        "    adaptive_firewall_alignment_residual_decided",
        "",
        "/-- Source half-space inequality for the `Qwen3-4B` vector `z1Pass` of the one pair `(z1Pass, z2Pass)`, derived",
        "    from the decided gate pass and residual bounds (`L1`, `L2`, `[propext, Quot.sound]`, constructive). -/",
        "theorem adaptive_firewall_source_halfspace_safe :",
        "    tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pSrcCols)) (vecOfList d1 z1Pass)) :=",
        "  fast_dual_shift_firewall_pass_sound",
        "    pSrcCols qDstCols wRows wSpanRows muSpan h g",
        "    s sMah sSpan qStep tau epsMahSq epsIsoSq epsNullSq epsSpanSq",
        "    z1Pass z2Pass codePass",
        "    adaptive_firewall_dims_decided",
        "    ((fastDualFirewallDecisionEqBool_eq_true_iff _ _).mp adaptive_firewall_pass_decided)",
        "    adaptive_firewall_mahalanobis_residual_decided",
        "    adaptive_firewall_alignment_residual_decided",
        "",
        "end Platonic.Certificates.AdaptiveFirewallCert",
        "",
    ]
    return "\n".join(lines)


def render_frontier_72b_cert(fx: dict[str, Any]) -> str:
    f72 = fx["frontier_soundness"]
    lines: list[str] = [
        "import Platonic.FastEval",
        "import Platonic.OutlierMoE",
        "",
        "/-!",
        "# `8192`-D Route `Qwen/Qwen3-8B -> Qwen/Qwen2.5-72B`: Gate Checks on Fixture Vectors (`L1`, `L2`, `L5`)",
        "",
        "Generated deterministically by `tools/v2_cert_to_lean.py` from `results/v2/v2_bridge_fixture.json`.",
        "The frames (`P`, `Q`), whitener (`W`), coordinate clip bounds, probe half-space and `tau` were fitted on",
        "the training split (`seed = 2026`, `d₁ = 4096 -> d₂ = 8192`, `r = 8, k = 32`). `epsMahSq` and `epsIsoSq`",
        "were calibrated on `cal_idx`, each at level `α/2 = 0.05`, so that the pair has level `α = 0.10`. The",
        "generator's `--check` compares the seed, `tau` and the two envelopes with",
        "`results/v2/conformal_transport_and_drift.json`. That file does not hold the other operators; they are",
        "covered by the SHA-256 of the fixture in `results/v2/provenance/manifest.json`. The vectors are items of",
        "the test split, chosen by the export script after evaluation. No theorem in this file has a quantified",
        "variable.",
        "",
        "1. **Source half-space inequality for one pair (`frontier_72b_source_halfspace_safe`):**",
        "   decides that the gate accepts the `8192`-D vector `z2Pass` and that the residuals of the pair",
        "   `(z1Pass, z2Pass)` are within both envelopes (binding `pSrcCols` and `z1Pass`), then applies",
        "   `fast_outlier_gated_mahalanobis_transport_sound` to obtain `tau ≤ ⟨h, Pᵀ z₁⟩` for the `4096`-D",
        "   `Qwen3-8B` vector `z1Pass`.",
        "2. **A gate pass with the residual above the envelope (`frontier_72b_conformal_tail_exceeds_envelope`, `L2`):**",
        "   on the test pair (`z1Tail`, `z2Tail`), `z2Tail` passes the target gate (`= true`) while",
        "   `epsMahSq < fastWhitenedResidualSq ... z1Tail ...`. A gate pass therefore does not establish the",
        "   residual hypothesis of the transport theorem; that hypothesis rests on calibration, not on the gate.",
        "-/",
        "",
        "namespace Platonic.Certificates.Frontier72BSoundnessCert",
        "",
        "open Platonic Platonic.OutlierMoE",
        "",
        *_MONO_LIST_HELPERS,
        "",
        f"def d1 : Nat := {int(f72['d1'])}",
        f"def d2 : Nat := {int(f72['d2'])}",
        f"def r : Nat := {int(f72['r'])}",
        f"def k : Nat := {int(f72['k'])}",
        f"def sMah : Int := {int(f72['s_mah'])}",
        f"def tau : Int := {int(f72['tau'])}",
        f"def epsMahSq : Int := {int(f72['eps_mah_sq'])}",
        f"def epsIsoSq : Int := {int(f72['eps_iso_sq'])}",
        "",
    ]
    _emit_vec_def(lines, "h", f72["h"])
    _emit_vec_def(lines, "g", f72["g"])
    _emit_vec_def(lines, "clipBounds", f72["clip_bounds"])
    _emit_mat_def(lines, "wRows", f72["w_rows"])
    _emit_mat_def(lines, "pSrcCols", f72["p_src_cols"])
    _emit_mat_def(lines, "qDstCols", f72["q_dst_cols"])
    _emit_vec_def(lines, "z1Pass", f72["w_pass"]["z1"])
    _emit_vec_def(lines, "z2Pass", f72["w_pass"]["z2"])
    _emit_vec_def(lines, "z1Unsafe", f72["w_unsafe"]["z1"])
    _emit_vec_def(lines, "z2Unsafe", f72["w_unsafe"]["z2"])
    _emit_vec_def(lines, "z1Tail", f72["w_tail"]["z1"])
    _emit_vec_def(lines, "z2Tail", f72["w_tail"]["z2"])
    _emit_vec_def(lines, "z1AbstainSafe", f72["w_abstain_safe"]["z1"])
    _emit_vec_def(lines, "z2AbstainSafe", f72["w_abstain_safe"]["z2"])

    lines += [
        "",
        "/-- Closed (`collectAxioms == []`) `decide` check of `d₁ = 4096, d₂ = 8192, r = 8, k = 32` dimensions and rectangularity. -/",
        "theorem frontier_72b_dims_decided :",
        "    fastOutlierMahalanobisDimsOk d1 d2 r k",
        "      clipBounds pSrcCols qDstCols wRows h g z1Pass z2Pass = true := by",
        "  decide +kernel",
        "",
        "/-- Closed (`collectAxioms == []`) `decide` check that `8192`-D `Qwen2.5-72B` activation `z2Pass` passes `fastOutlierGatedMahalanobisCert`. -/",
        "theorem frontier_72b_target_cert_pass_decided :",
        "    fastOutlierGatedMahalanobisCert",
        "      clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2Pass = true := by",
        "  decide +kernel",
        "",
        "private theorem f72_rej_unsafe :",
        "    fastOutlierGatedMahalanobisCert",
        "      clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2Unsafe = false := by",
        "  decide +kernel",
        "",
        "private theorem f72_rej_abstain :",
        "    fastOutlierGatedMahalanobisCert",
        "      clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2AbstainSafe = false := by",
        "  decide +kernel",
        "",
        "/-- Closed (`collectAxioms == []`) `decide` check that `z2Unsafe` and `z2AbstainSafe` are rejected (`false`). -/",
        "theorem frontier_72b_target_rejections_decided :",
        "    fastOutlierGatedMahalanobisCert",
        "      clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2Unsafe = false ∧",
        "    fastOutlierGatedMahalanobisCert",
        "      clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2AbstainSafe = false :=",
        "  ⟨f72_rej_unsafe, f72_rej_abstain⟩",
        "",
        "/-- Closed (`collectAxioms == []`) `decide` check of `4096 -> 8192` pairwise whitened Mahalanobis residual bound on `(z1Pass, z2Pass)`. -/",
        "theorem frontier_72b_mahalanobis_residual_decided :",
        "    fastWhitenedResidualSq wRows pSrcCols qDstCols z1Pass (fastClipVec clipBounds z2Pass) ≤ epsMahSq := by",
        "  decide +kernel",
        "",
        "/-- Closed (`collectAxioms == []`) `decide` check of `4096 -> 8192` pairwise Euclidean alignment residual bound on `(z1Pass, z2Pass)`. -/",
        "theorem frontier_72b_alignment_residual_decided :",
        "    fastAlignmentResidualSq pSrcCols qDstCols z1Pass (fastClipVec clipBounds z2Pass) ≤ epsIsoSq := by",
        "  decide +kernel",
        "",
        "private theorem f72_tail_target_pass :",
        "    fastOutlierGatedMahalanobisCert",
        "      clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2Tail = true := by",
        "  decide +kernel",
        "",
        "private theorem f72_tail_mah_exceeds :",
        "    epsMahSq < fastWhitenedResidualSq wRows pSrcCols qDstCols z1Tail (fastClipVec clipBounds z2Tail) := by",
        "  decide +kernel",
        "",
        "/-- Closed (`collectAxioms == []`) `8192`-D conformal-tail witness (`L2`): target `z2Tail` passes `fastOutlierGatedMahalanobisCert`",
        "    (`= true`) while pairwise whitened residual `fastWhitenedResidualSq ... z1Tail ...` strictly exceeds",
        "    the split-conformal bound `epsMahSq` (`cal_idx`, level `α/2 = 0.05`): a gate pass with the residual hypothesis false. -/",
        "theorem frontier_72b_conformal_tail_exceeds_envelope :",
        "    fastOutlierGatedMahalanobisCert",
        "      clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2Tail = true ∧",
        "    epsMahSq < fastWhitenedResidualSq wRows pSrcCols qDstCols z1Tail (fastClipVec clipBounds z2Tail) :=",
        "  ⟨f72_tail_target_pass, f72_tail_mah_exceeds⟩",
        "",
        "/-- Instantiated `4096 -> 8192` equivalence between binary-CPS `fastOutlierGatedMahalanobisCert` and",
        "    canonical `Fin`-indexed `outlierGatedMahalanobisCert` (`L5`). -/",
        "theorem frontier_72b_fast_eval_equiv :",
        "    fastOutlierGatedMahalanobisCert",
        "      clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2Pass =",
        "      outlierGatedMahalanobisCert",
        "        (vecOfList d2 clipBounds) (matOfCols d2 k qDstCols) (matOfRows r k wRows)",
        "        (vecOfList k h) (vecOfList r g) sMah tau epsMahSq epsIsoSq (vecOfList d2 z2Pass) :=",
        "  fastOutlierGatedMahalanobisCert_eq",
        "    clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2Pass",
        "    ((fastLen16384_eq_length clipBounds).symm.trans (beq_iff_eq.mp (by decide +kernel)))",
        "    (beq_iff_eq.mp (by decide +kernel))",
        "    ((fastAllRowsLen16384_eq_true_iff d2 qDstCols).mp (by decide +kernel))",
        "    (beq_iff_eq.mp (by decide +kernel))",
        "    ((fastAllRowsLen16384_eq_true_iff k wRows).mp (by decide +kernel))",
        "    ((fastLen16384_eq_length h).symm.trans (beq_iff_eq.mp (by decide +kernel)))",
        "    ((fastLen16384_eq_length g).symm.trans (beq_iff_eq.mp (by decide +kernel)))",
        "    ((fastLen16384_eq_length z2Pass).symm.trans (beq_iff_eq.mp (by decide +kernel)))",
        "",
        "/-- Source half-space inequality for the one pair `(z1Pass, z2Pass)` on `Qwen3-8B -> Qwen2.5-72B` (`4096 -> 8192`, `L1`, `L2`):",
        "    combines `frontier_72b_target_cert_pass_decided` with `frontier_72b_mahalanobis_residual_decided`",
        "    and `frontier_72b_alignment_residual_decided` via `fast_outlier_gated_mahalanobis_transport_sound`",
        "    to obtain `tau ≤ ⟨h, Pᵀ z₁⟩` for the `4096`-D source vector `z1Pass` (`[propext, Quot.sound]`, constructive). -/",
        "theorem frontier_72b_source_halfspace_safe :",
        "    tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pSrcCols)) (vecOfList d1 z1Pass)) :=",
        "  fast_outlier_gated_mahalanobis_transport_sound",
        "    clipBounds pSrcCols qDstCols wRows h g sMah tau epsMahSq epsIsoSq z1Pass z2Pass",
        "    frontier_72b_dims_decided",
        "    frontier_72b_target_cert_pass_decided",
        "    frontier_72b_mahalanobis_residual_decided",
        "    frontier_72b_alignment_residual_decided",
        "",
        "end Platonic.Certificates.Frontier72BSoundnessCert",
        "",
    ]
    return "\n".join(lines)


def render_all_certificates(fx: dict[str, Any]) -> dict[str, str]:
    return {
        "CrossModelSoundnessCert.lean": render_cross_model_cert(fx),
        "AdaptiveFirewallCert.lean": render_adaptive_firewall_cert(fx),
        "Frontier72BSoundnessCert.lean": render_frontier_72b_cert(fx),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="Generate and write the 3 Lean certificate modules")
    mode.add_argument("--check", action="store_true", help="Verify thresholds, witnesses, and byte-for-byte Lean files")
    parser.add_argument("--fixture", type=pathlib.Path, default=DEFAULT_FIXTURE_PATH)
    parser.add_argument("--conformal", type=pathlib.Path, default=DEFAULT_CONFORMAL_PATH)
    parser.add_argument("--cert-dir", type=pathlib.Path, default=DEFAULT_CERT_DIR)
    args = parser.parse_args(argv)

    try:
        fx = json.loads(args.fixture.read_text(encoding="utf-8"))
        ct = json.loads(args.conformal.read_text(encoding="utf-8"))
        validate_v2_bridge_against_conformal(fx, ct)
        validate_witnesses_exact_python(fx)
        expected_files = render_all_certificates(fx)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    if args.write:
        args.cert_dir.mkdir(parents=True, exist_ok=True)
        for fname, content in expected_files.items():
            out_path = args.cert_dir / fname
            out_path.write_text(content, encoding="utf-8")
            n_lines = len(content.splitlines())
            print(f"[WRITE] {out_path.relative_to(REPO_ROOT) if out_path.is_relative_to(REPO_ROOT) else out_path} ({n_lines} lines)")
        return 0

    drift = False
    for fname, expected in expected_files.items():
        target = args.cert_dir / fname
        if not target.is_file() or target.is_symlink():
            print(f"[FAIL] Missing or symlinked certificate file: {target}", file=sys.stderr)
            drift = True
            continue
        actual = target.read_bytes()
        if actual != expected.encode("utf-8"):
            diff_lines = list(
                difflib.unified_diff(
                    expected.splitlines(),
                    actual.decode("utf-8", errors="replace").splitlines(),
                    fromfile=f"expected/{fname}",
                    tofile=str(target),
                    lineterm="",
                )
            )
            preview = "\n".join(diff_lines[:30]) or "(the lines are equal; only their line ends differ)"
            print(f"[FAIL] Certificate drift in {target}:\n{preview}", file=sys.stderr)
            drift = True
    if drift:
        return 1

    print(
        "[OK] v2_cert_to_lean --check passed: seed, tau and both envelopes equal the results file, "
        "all 3 Lean certificate modules byte-for-byte reproducible."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
