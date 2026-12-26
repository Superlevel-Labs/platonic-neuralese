#!/usr/bin/env python3
"""Genuine 5-operator Python source-AST mutation tester (`R5`).

Applies five canonical AST mutation operators in memory (`exec(compile(...))`, zero `.pyc`):
  1. `RAISE_DEL` : replace `raise ValueError(...)` / `raise ReceiptFormatError(...)` with `pass`
  2. `CMP_ROR`   : 5-target relational replacement across `<, <=, >, >=, ==, !=`
  3. `BINOP`     : arithmetic operator replacement (`+ <-> -`, `* <-> //`)
  4. `BOOLOP`    : boolean connective swap (`and <-> or`)
  5. `NOT_DEL`   : unary negation deletion (`not x -> x`)

Targets guard and certificate decision functions across:
  - `python/platonic/firewall_cert.py`
  - `python/platonic/mahalanobis_cert.py`
  - `python/platonic/dual_shift_cert.py`
  - `python/platonic/receipt_codec.py`

Hand-written rules leave out some of these changes. They are meant for changes that do not alter what
the code does, or that cannot run. `--check` prints how many changes are left out (`left_out`).

Rules for counting a mutant as killed:
  - Malformed-AST or ill-typed crashes (`SyntaxError`, `NameError`, `TypeError`, `AttributeError`,
    `KeyError`, `SystemExit`, `UnboundLocalError`) and unguarded exceptions on interior vectors
    are classified as `INVALID_CRASH` — NEVER as valid kills.
  - Swaps compiled mutated functions directly into `base_mod.__dict__[fn_name]` inside a
    `try ... finally` block so intra-module `entry -> helper` calls resolve the mutated helper
    through shared `__globals__`.
  - Uses explicit runtime comparisons rather than Python `assert` statements so results are
    identical under default, `-O`, and `-OO` interpreter flags.
"""

from __future__ import annotations

import os
import sys

if __name__ == "__main__" and not (sys.flags.isolated and sys.flags.dont_write_bytecode):
    os.execv(sys.executable, [sys.executable, "-I", "-B", *sys.argv])

sys.dont_write_bytecode = True

import argparse
import ast
import copy
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct
import time
from types import ModuleType
from typing import Any, Callable, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
PLATONIC_DIR = REPO_ROOT / "python" / "platonic"

_REL_OP_TYPES: tuple[type[ast.cmpop], ...] = (
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Eq,
    ast.NotEq,
)

_BIN_SWAPS: dict[type[ast.operator], type[ast.operator]] = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.FloorDiv,
    ast.FloorDiv: ast.Mult,
}

_RAISE_TARGET_NAMES: frozenset[str] = frozenset({"ValueError", "ReceiptFormatError"})
_KNOWN_BYTES_IDENTIFIERS: frozenset[str] = frozenset(
    {"sig_prefix", "payload_slice", "body", "header", "r_enc", "prefix", "msg_bytes"}
)

TARGET_FUNCTIONS_BY_MODULE: dict[str, tuple[str, ...]] = {
    "firewall_cert.py": (
        "ediv_int",
        "project_subspace",
        "quantize_vec",
        "single_pass_halfspace_cert",
        "polyhedral_cert",
        "sae_active_feature_cert",
        "sae_dead_feature_cert",
        "evaluate_firewall",
        "assert_disjoint_splits",
        "calibrate_conformal_envelope",
    ),
    "mahalanobis_cert.py": (
        "whitened_residual_sq",
        "dual_decomp_residual",
        "two_term_sqrt_free_cert",
        "mahalanobis_halfspace_cert",
        "mahalanobis_polyhedral_cert",
        "facet_directional_residual_sq",
        "facet_projected_halfspace_cert",
    ),
    "dual_shift_cert.py": (
        "in_span_shift_sq",
        "evaluate_dual_firewall",
        "quadratic_remainder_sq_bound",
        "pullback_steer",
        "taylor_steer_margin_cert",
        "multislot_codebook_cardinality_bound",
        "multislot_null_check",
        "evaluate_multislot_mahalanobis",
    ),
    "receipt_codec.py": (
        "_require_int",
        "_require_i64",
        "_require_i128",
        "_chk_i128",
        "_require_u64",
        "_unpack_i128_le",
        "expected_pcr_payload_len",
        "_two_term_sqrt_free_exact",
        "_replay_head_checked_i128",
        "is_small_order_pubkey_py",
        "decode_zigzag_leb128_i64",
        "decode_zigzag_leb128_i128",
        "decode_receipt_pcr_v2",
    ),
}


@dataclass(frozen=True)
class MutantSpec:
    mutant_id: str
    module_label: str
    function_name: str
    operator: str
    lineno: int
    detail: str
    fn_tree: ast.Module


@dataclass(frozen=True)
class MutantVerdict:
    status: str  # "KILLED" | "SURVIVED" | "INVALID_CRASH"
    reason: str


def assert_clean_bytecode_hygiene(root: Path = REPO_ROOT) -> None:
    """Reject any `.pyc`/`.pyo` file (case-insensitive) or `__pycache__` dir (including symlinks)."""
    prune_top = {".git", ".venv", ".lake", ".pytest_cache"}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        cur = Path(dirpath)
        rel = cur.relative_to(root)
        if not rel.parts:
            dirnames[:] = [d for d in dirnames if d not in prune_top]
        for dname in list(dirnames):
            dpath = cur / dname
            if dname.lower() == "__pycache__":
                if dpath.is_symlink():
                    raise ValueError(f"ERR_SYMLINK_PYCACHE: {dpath}")
                raise ValueError(f"ERR_PYCACHE_DIR: {dpath}")
        for fname in filenames:
            fpath = cur / fname
            if fpath.suffix.lower() in (".pyc", ".pyo"):
                raise ValueError(f"ERR_BYTECODE_POLLUTION: {fpath}")


def _load_platonic_package_in_memory() -> dict[str, ModuleType]:
    """Load `platonic.*` modules purely from verified source text without `.pyc` or `importlib`."""
    assert_clean_bytecode_hygiene(REPO_ROOT)
    pkg = ModuleType("platonic")
    pkg.__path__ = [str(PLATONIC_DIR)]
    sys.modules["platonic"] = pkg

    loaded: dict[str, ModuleType] = {}
    load_order = (
        "rational_cert.py",
        "firewall_cert.py",
        "mahalanobis_cert.py",
        "dual_shift_cert.py",
        "receipt_codec.py",
    )
    for fname in load_order:
        fpath = PLATONIC_DIR / fname
        if not fpath.is_file() or fpath.is_symlink():
            raise ValueError(f"ERR_INVALID_MODULE_PATH: {fpath}")
        stem = fpath.stem
        fq_name = f"platonic.{stem}"
        src = fpath.read_text(encoding="utf-8")
        mod = ModuleType(fq_name)
        mod.__file__ = str(fpath)
        mod.__package__ = "platonic"
        sys.modules[fq_name] = mod
        exec(compile(src, str(fpath), "exec"), mod.__dict__)
        setattr(pkg, stem, mod)
        loaded[fname] = mod
    return loaded


def _collect_ast_paths(
    cur: ast.AST,
    path: tuple[tuple[str, int | None], ...],
    *,
    in_discard_assign: bool = False,
) -> list[tuple[tuple[tuple[str, int | None], ...], ast.AST]]:
    if isinstance(cur, ast.Assign) and len(cur.targets) == 1:
        tgt = cur.targets[0]
        if isinstance(tgt, ast.Name) and tgt.id == "_":
            return []
    out: list[tuple[tuple[tuple[str, int | None], ...], ast.AST]] = [(path, cur)]
    for field, val in ast.iter_fields(cur):
        if isinstance(val, list):
            for idx, item in enumerate(val):
                if isinstance(item, ast.AST):
                    out.extend(
                        _collect_ast_paths(
                            item, (*path, (field, idx)), in_discard_assign=in_discard_assign
                        )
                    )
        elif isinstance(val, ast.AST):
            out.extend(
                _collect_ast_paths(
                    val, (*path, (field, None)), in_discard_assign=in_discard_assign
                )
            )
    return out


def _replace_at_path(
    root_fn: ast.AST,
    path: tuple[tuple[str, int | None], ...],
    new_node: ast.AST,
) -> None:
    cur = root_fn
    for field, idx in path[:-1]:
        val = getattr(cur, field)
        cur = val[idx] if idx is not None else val
    last_field, last_idx = path[-1]
    if last_idx is not None:
        getattr(cur, last_field)[last_idx] = new_node
    else:
        setattr(cur, last_field, new_node)


def _is_target_value_error_raise(node: ast.Raise) -> bool:
    if node.exc is None:
        return False
    if isinstance(node.exc, ast.Call):
        func = node.exc.func
        if isinstance(func, ast.Name) and func.id in _RAISE_TARGET_NAMES:
            return True
    elif isinstance(node.exc, ast.Name) and node.exc.id in _RAISE_TARGET_NAMES:
        return True
    return False


def _wrap_fn_as_module(mut_fn: ast.FunctionDef) -> ast.Module:
    """Wrap `mut_fn` with `from __future__ import annotations` for Python 3.12+ compatibility."""
    future_imp = ast.ImportFrom(
        module="__future__",
        names=[ast.alias(name="annotations", asname=None)],
        level=0,
    )
    mod_ast = ast.Module(body=[future_imp, mut_fn], type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    return mod_ast


_ZERO_CONST_NAMES: set[str] = {
    "PCR_MODE_SINGLE_SLOT",
    "PCR2_AUTH_UNSIGNED",
}
_ONE_CONST_NAMES: set[str] = {
    "PCR_MODE_MULTISLOT",
    "PCR2_AUTH_ED25519",
}
_U8_MAX_CONST_NAMES: set[str] = {
    "SLOT_DECISION_UNEVALUATED",
}


def _is_zero_const(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Constant) and expr.value == 0 and not isinstance(expr.value, bool):
        return True
    if isinstance(expr, ast.Name) and expr.id in _ZERO_CONST_NAMES:
        return True
    return False


def _is_one_const(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Constant) and expr.value == 1 and not isinstance(expr.value, bool):
        return True
    if isinstance(expr, ast.Name) and expr.id in _ONE_CONST_NAMES:
        return True
    return False


def _is_u8_max_const(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Constant) and expr.value == 255 and not isinstance(expr.value, bool):
        return True
    if isinstance(expr, ast.Name) and expr.id in _U8_MAX_CONST_NAMES:
        return True
    return False


def _infer_function_domain_facts(fn_node: ast.FunctionDef) -> dict[str, Any]:
    """Infer provable AST domain invariants inside `fn_node` so algebraically identical
    relational/guard tautologies (e.g. `nonneg == 0 <-> <= 0`, `uint8 != 255 <-> < 255`,
    `{0,1} == 1 <-> >= 1`, post-loop unreachable type-checker raises) are excluded cleanly.
    """
    nonneg: set[str] = set()
    uint8_vars: set[str] = set()
    posint_vars: set[str] = set()
    binary_01_vars: set[str] = set()
    bytes_buf_vars: set[str] = {"buf"}
    bytes_list_vars: set[str] = set()
    range_upper: dict[str, int] = {}
    set_of_list: dict[str, str] = {}
    unit_step_pos_vars: set[str] = set()
    upper_bounded_pairs: set[tuple[str, str]] = set()
    leb_fastpath_cmp_ids: set[int] = set()
    leb_post_fastpath_idx_vars: set[str] = set()
    skip_raise_ids: set[int] = set()
    skip_cmp_pairs: set[tuple[int, type[ast.cmpop]]] = set()

    # Pass 1: buffer/list/header assignments and `for` loop ranges
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.For) and isinstance(sub.target, ast.Name):
            if (
                isinstance(sub.iter, ast.Call)
                and isinstance(sub.iter.func, ast.Name)
                and sub.iter.func.id == "range"
            ):
                if len(sub.iter.args) == 1:
                    nonneg.add(sub.target.id)
                    arg0 = sub.iter.args[0]
                    if (
                        isinstance(arg0, ast.Constant)
                        and isinstance(arg0.value, int)
                        and not isinstance(arg0.value, bool)
                    ):
                        range_upper[sub.target.id] = arg0.value - 1
                elif len(sub.iter.args) >= 2:
                    a0 = sub.iter.args[0]
                    if isinstance(a0, ast.Constant) and isinstance(a0.value, int) and a0.value >= 0:
                        nonneg.add(sub.target.id)
            elif isinstance(sub.iter, ast.Name) and sub.iter.id in bytes_list_vars:
                nonneg.add(sub.target.id)
                uint8_vars.add(sub.target.id)

        lhs_tgt: ast.AST | None = None
        rhs_val: ast.AST | None = None
        if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
            lhs_tgt = sub.targets[0]
            rhs_val = sub.value
        elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
            lhs_tgt = sub.target
            rhs_val = sub.value

        if isinstance(lhs_tgt, ast.Name) and rhs_val is not None:
            tname = lhs_tgt.id
            if isinstance(rhs_val, ast.Call) and isinstance(rhs_val.func, ast.Name):
                fname = rhs_val.func.id
                if fname == "len":
                    nonneg.add(tname)
                elif fname == "set" and len(rhs_val.args) == 1 and isinstance(rhs_val.args[0], ast.Name):
                    set_of_list[tname] = rhs_val.args[0].id
                elif fname == "_read_bytes_or_path":
                    bytes_buf_vars.add(tname)
                elif (
                    fname == "list"
                    and len(rhs_val.args) == 1
                    and isinstance(rhs_val.args[0], ast.Subscript)
                    and isinstance(rhs_val.args[0].value, ast.Name)
                    and rhs_val.args[0].value.id in bytes_buf_vars
                ):
                    bytes_list_vars.add(tname)
            elif (
                isinstance(rhs_val, ast.Subscript)
                and isinstance(rhs_val.value, ast.Name)
                and rhs_val.value.id == "w_dict"
                and isinstance(rhs_val.slice, ast.Constant)
                and rhs_val.slice.value in {"d2", "k", "r", "r_span", "n_heads"}
            ):
                nonneg.add(tname)
            elif (
                isinstance(rhs_val, ast.Subscript)
                and isinstance(rhs_val.value, ast.Name)
                and rhs_val.value.id in bytes_buf_vars
                and not isinstance(rhs_val.slice, ast.Slice)
            ):
                nonneg.add(tname)
                uint8_vars.add(tname)
            elif (
                isinstance(rhs_val, ast.BinOp)
                and isinstance(rhs_val.op, ast.Add)
                and isinstance(rhs_val.left, ast.Name)
                and isinstance(rhs_val.right, ast.Name)
                and rhs_val.right.id in range_upper
            ):
                unit_step_pos_vars.add(tname)

        elif isinstance(lhs_tgt, ast.Tuple) and isinstance(rhs_val, ast.Call):
            if (
                isinstance(rhs_val.func, ast.Attribute)
                and rhs_val.func.attr == "unpack_from"
                and isinstance(rhs_val.func.value, ast.Name)
                and rhs_val.func.value.id == "_PCR2_HEADER_STRUCT"
            ):
                for elt in lhs_tgt.elts:
                    if isinstance(elt, ast.Name) and elt.id in {
                        "version",
                        "mode",
                        "overall_decision",
                        "auth_flags",
                        "reserved",
                        "halted_slot",
                        "d2",
                        "k",
                        "n_slots",
                        "header_payload_len",
                        "epoch_id",
                    }:
                        nonneg.add(elt.id)

    # Pass 2: guard-established domain narrowing (`d2 == 0 or ...`, `x not in (0, 1)`, etc.)
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.If) and len(sub.body) == 1 and isinstance(sub.body[0], ast.Raise):
            test = sub.test
            # `if d2 == 0 or k == 0 or n_slots == 0: raise` -> `d2, k, n_slots >= 1`
            if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
                all_zero_eq = True
                cand_names: list[str] = []
                for v in test.values:
                    if (
                        isinstance(v, ast.Compare)
                        and len(v.ops) == 1
                        and isinstance(v.ops[0], ast.Eq)
                        and isinstance(v.left, ast.Name)
                        and v.left.id in nonneg
                        and _is_zero_const(v.comparators[0])
                    ):
                        cand_names.append(v.left.id)
                    else:
                        all_zero_eq = False
                if all_zero_eq:
                    posint_vars.update(cand_names)
            # `if x not in (ZERO, ONE): raise` -> `x in {0, 1}`
            elif (
                isinstance(test, ast.Compare)
                and len(test.ops) == 1
                and isinstance(test.ops[0], ast.NotIn)
                and isinstance(test.left, ast.Name)
                and isinstance(test.comparators[0], ast.Tuple)
                and len(test.comparators[0].elts) == 2
                and _is_zero_const(test.comparators[0].elts[0])
                and _is_one_const(test.comparators[0].elts[1])
            ):
                binary_01_vars.add(test.left.id)
            # `if next_cur > body_end: raise` inside loop followed by `cur = next_cur` -> `cur <= body_end`
            elif (
                isinstance(test, ast.Compare)
                and len(test.ops) == 1
                and isinstance(test.ops[0], ast.Gt)
                and isinstance(test.left, ast.Name)
                and test.left.id == "next_cur"
                and isinstance(test.comparators[0], ast.Name)
            ):
                upper_bounded_pairs.add(("cur", test.comparators[0].id))

    # Propagate `posint * posint -> posint` (`z_cnt = n_slots * d2`, `code_cnt = n_slots * k`)
    for sub in ast.walk(fn_node):
        if (
            isinstance(sub, ast.Assign)
            and len(sub.targets) == 1
            and isinstance(sub.targets[0], ast.Name)
            and isinstance(sub.value, ast.BinOp)
            and isinstance(sub.value.op, ast.Mult)
            and isinstance(sub.value.left, ast.Name)
            and isinstance(sub.value.right, ast.Name)
            and sub.value.left.id in posint_vars
            and sub.value.right.id in posint_vars
        ):
            posint_vars.add(sub.targets[0].id)
            nonneg.add(sub.targets[0].id)

    # Pass 3: statement-sequence structural equivalences
    stmts = fn_node.body
    for idx_s, stmt in enumerate(stmts):
        # 3a. 1-byte LEB128 fast-path `if (b0 & 0x80) == 0: return ...` before general `for idx in range(N):`
        if (
            isinstance(stmt, ast.If)
            and isinstance(stmt.test, ast.Compare)
            and len(stmt.test.ops) == 1
            and isinstance(stmt.test.ops[0], ast.Eq)
            and _is_zero_const(stmt.test.comparators[0])
            and isinstance(stmt.test.left, ast.BinOp)
            and isinstance(stmt.test.left.op, ast.BitAnd)
            and any(isinstance(b, ast.Return) for b in stmt.body)
        ):
            # Replacing `== 0` with `< 0` (`False`) falls through to `idx = 0` of general LEB128 loop
            leb_fastpath_cmp_ids.add(id(stmt.test))
            for later in stmts[idx_s + 1 :]:
                if isinstance(later, ast.For) and isinstance(later.target, ast.Name):
                    leb_post_fastpath_idx_vars.add(later.target.id)

        # 3b. Exhaustive `for idx in range(N):` followed by defensive unreachable `raise`
        if (
            isinstance(stmt, ast.For)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id in range_upper
            and idx_s + 1 < len(stmts)
            and isinstance(stmts[idx_s + 1], ast.Raise)
        ):
            has_hi_bit_raise = False
            has_lo_bit_return = False
            for inner in stmt.body:
                if isinstance(inner, ast.If):
                    if any(isinstance(n, ast.Raise) for n in ast.walk(inner)) and (
                        isinstance(inner.test, ast.Compare)
                        and isinstance(inner.test.left, ast.Name)
                        and inner.test.left.id == stmt.target.id
                    ):
                        has_hi_bit_raise = True
                    if any(isinstance(n, ast.Return) for n in inner.body):
                        has_lo_bit_return = True
            if has_hi_bit_raise and has_lo_bit_return:
                skip_raise_ids.add(id(stmts[idx_s + 1]))

        # 3c. Rust usize-overflow mirror: `if sd_end > body_end: raise ERR` followed by
        #     `rem_body = body_end - sd_end; ...; if z_cnt > rem_body or code_cnt > rem_body or (z_cnt + code_cnt) > rem_body: raise ERR`
        if (
            isinstance(stmt, ast.If)
            and isinstance(stmt.test, ast.BoolOp)
            and isinstance(stmt.test.op, ast.Or)
            and len(stmt.test.values) == 3
            and len(stmt.body) == 1
            and isinstance(stmt.body[0], ast.Raise)
        ):
            c0, c1, c2 = stmt.test.values
            if (
                all(
                    isinstance(c, ast.Compare) and len(c.ops) == 1 and isinstance(c.ops[0], ast.Gt)
                    for c in (c0, c1, c2)
                )
                and isinstance(c0.left, ast.Name)
                and isinstance(c1.left, ast.Name)
                and c0.left.id in posint_vars
                and c1.left.id in posint_vars
                and isinstance(c2.left, ast.BinOp)
                and isinstance(c2.left.op, ast.Add)
            ):
                # Since `z_cnt >= 1` and `code_cnt >= 1`, `z_cnt == rem_body` and `code_cnt == rem_body`
                # already make `(z_cnt + code_cnt) > rem_body` True!
                skip_cmp_pairs.add((id(c0), ast.GtE))
                skip_cmp_pairs.add((id(c0), ast.Eq))
                skip_cmp_pairs.add((id(c1), ast.GtE))
                skip_cmp_pairs.add((id(c1), ast.Eq))
                # Also check preceding `if sd_end > body_end: raise <same_err>` absorbed by `rem_body < 0 < z_cnt + code_cnt`
                for prev_s in stmts[max(0, idx_s - 5) : idx_s]:
                    if (
                        isinstance(prev_s, ast.If)
                        and isinstance(prev_s.test, ast.Compare)
                        and len(prev_s.test.ops) == 1
                        and isinstance(prev_s.test.ops[0], ast.Gt)
                        and len(prev_s.body) == 1
                        and isinstance(prev_s.body[0], ast.Raise)
                        and ast.dump(prev_s.body[0]) == ast.dump(stmt.body[0])
                    ):
                        skip_raise_ids.add(id(prev_s.body[0]))
                        skip_cmp_pairs.add((id(prev_s.test), ast.GtE))
                        skip_cmp_pairs.add((id(prev_s.test), ast.Eq))

    return {
        "nonneg": nonneg,
        "uint8_vars": uint8_vars,
        "posint_vars": posint_vars,
        "binary_01_vars": binary_01_vars,
        "range_upper": range_upper,
        "set_of_list": set_of_list,
        "unit_step_pos_vars": unit_step_pos_vars,
        "upper_bounded_pairs": upper_bounded_pairs,
        "leb_fastpath_cmp_ids": leb_fastpath_cmp_ids,
        "leb_post_fastpath_idx_vars": leb_post_fastpath_idx_vars,
        "skip_raise_ids": skip_raise_ids,
        "skip_cmp_pairs": skip_cmp_pairs,
    }


def _is_nonneg_expr(expr: ast.AST, nonneg_vars: set[str]) -> bool:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, int) and not isinstance(expr.value, bool):
        return expr.value >= 0
    if isinstance(expr, ast.Name) and expr.id in nonneg_vars:
        return True
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "len":
        return True
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitAnd):
        return _is_nonneg_expr(expr.left, nonneg_vars) or _is_nonneg_expr(expr.right, nonneg_vars)
    if (
        isinstance(expr, ast.Subscript)
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "w_dict"
        and isinstance(expr.slice, ast.Constant)
        and expr.slice.value in {"d2", "k", "r", "r_span", "n_heads"}
    ):
        return True
    return False


def _is_zero_bytes_repeat(expr: ast.AST) -> bool:
    return (
        isinstance(expr, ast.BinOp)
        and isinstance(expr.op, ast.Mult)
        and isinstance(expr.left, ast.Constant)
        and isinstance(expr.left.value, bytes)
        and len(expr.left.value) > 0
        and all(b == 0 for b in expr.left.value)
    )


def _is_equivalent_cmp_replacement(
    cmp_node: ast.Compare,
    left: ast.AST,
    orig_cls: type[ast.cmpop],
    repl_cls: type[ast.cmpop],
    right: ast.AST,
    *,
    facts: dict[str, Any],
) -> bool:
    nonneg_vars: set[str] = facts["nonneg"]
    uint8_vars: set[str] = facts["uint8_vars"]
    posint_vars: set[str] = facts["posint_vars"]
    binary_01_vars: set[str] = facts["binary_01_vars"]
    range_upper: dict[str, int] = facts["range_upper"]
    set_of_list: dict[str, str] = facts["set_of_list"]

    if (id(cmp_node), repl_cls) in facts["skip_cmp_pairs"]:
        return True
    if id(cmp_node) in facts["leb_fastpath_cmp_ids"] and orig_cls is ast.Eq and repl_cls is ast.Lt:
        return True

    # 1. `nonneg == 0 <-> <= 0` and `nonneg != 0 <-> > 0`
    if _is_zero_const(right):
        if _is_nonneg_expr(left, nonneg_vars):
            if orig_cls is ast.Eq and repl_cls is ast.LtE:
                return True
            if (orig_cls is ast.NotEq and repl_cls is ast.Gt) or (orig_cls is ast.Gt and repl_cls is ast.NotEq):
                return True
        if (
            isinstance(left, ast.Name)
            and left.id in facts["leb_post_fastpath_idx_vars"]
            and orig_cls is ast.Gt
            and repl_cls is ast.GtE
        ):
            return True
    if _is_zero_const(left):
        if _is_nonneg_expr(right, nonneg_vars):
            if orig_cls is ast.Eq and repl_cls is ast.GtE:
                return True
            if (orig_cls is ast.NotEq and repl_cls is ast.Lt) or (orig_cls is ast.Lt and repl_cls is ast.NotEq):
                return True

    # 2. `posint != 1 <-> posint > 1` (when `x >= 1` is established by prior guard)
    if (
        isinstance(left, ast.Name)
        and left.id in posint_vars
        and _is_one_const(right)
        and orig_cls is ast.NotEq
        and repl_cls is ast.Gt
    ):
        return True

    # 3. `binary_01 == 1 <-> binary_01 >= 1` (when `x in {0, 1}` is established by prior guard)
    if (
        isinstance(left, ast.Name)
        and left.id in binary_01_vars
        and _is_one_const(right)
        and orig_cls is ast.Eq
        and repl_cls is ast.GtE
    ):
        return True

    # 4. `uint8 != 255 <-> uint8 < 255`
    if (
        isinstance(left, ast.Name)
        and left.id in uint8_vars
        and _is_u8_max_const(right)
        and orig_cls is ast.NotEq
        and repl_cls is ast.Lt
    ):
        return True

    # 5. `idx == N - 1 <-> idx >= N - 1` when `idx` comes from `range(N)`
    if (
        isinstance(left, ast.Name)
        and left.id in range_upper
        and isinstance(right, ast.Constant)
        and right.value == range_upper[left.id]
        and orig_cls is ast.Eq
        and repl_cls is ast.GtE
    ):
        return True

    # 6. Unit-step loop index `pos = offset + idx` starting `< n`: first `pos >= n` has `pos == n`
    if (
        isinstance(left, ast.Name)
        and left.id in facts["unit_step_pos_vars"]
        and isinstance(right, ast.Name)
        and right.id in nonneg_vars
        and orig_cls is ast.GtE
        and repl_cls is ast.Eq
    ):
        return True

    # 7. Upper-bounded cursor `cur <= body_end`: `cur != body_end <-> cur < body_end`
    if (
        isinstance(left, ast.Name)
        and isinstance(right, ast.Name)
        and (left.id, right.id) in facts["upper_bounded_pairs"]
        and orig_cls is ast.NotEq
        and repl_cls is ast.Lt
    ):
        return True

    # 8. `len(set(L)) != len(L) <-> len(set(L)) < len(L)` (since |set(L)| <= |L| always)
    if (
        isinstance(left, ast.Call)
        and isinstance(left.func, ast.Name)
        and left.func.id == "len"
        and len(left.args) == 1
        and isinstance(left.args[0], ast.Name)
        and isinstance(right, ast.Call)
        and isinstance(right.func, ast.Name)
        and right.func.id == "len"
        and len(right.args) == 1
        and isinstance(right.args[0], ast.Name)
    ):
        s_name = left.args[0].id
        l_name = right.args[0].id
        if set_of_list.get(s_name) == l_name:
            if orig_cls is ast.NotEq and repl_cls is ast.Lt:
                return True

    # 9. Fixed-width bytes `b != b"\x00" * N <-> b > b"\x00" * N`
    if _is_zero_bytes_repeat(right) and orig_cls is ast.NotEq and repl_cls is ast.Gt:
        return True

    return False


def _is_sequence_or_zero_loop_binop(sub: ast.BinOp, range_zero_vars: set[str]) -> bool:
    for side in (sub.left, sub.right):
        if isinstance(side, (ast.List, ast.Tuple)):
            return True
        if isinstance(side, ast.Constant) and isinstance(side.value, (bytes, str)):
            return True
        if isinstance(side, ast.Name) and side.id in _KNOWN_BYTES_IDENTIFIERS:
            return True
    # Avoid `7 * idx -> 7 // idx` where `idx` starts at `0` in `for idx in range(...)`
    if isinstance(sub.op, ast.Mult) and isinstance(sub.right, ast.Name) and sub.right.id in range_zero_vars:
        return True
    return False


def _count_possible_changes(fn_node: ast.FunctionDef) -> int:
    """Count every change that the five operators can make in `fn_node`, with no rule applied."""
    total = 0
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Raise):
            total += _is_target_value_error_raise(sub)
        elif isinstance(sub, ast.Compare):
            total += (len(_REL_OP_TYPES) - 1) * sum(type(op) in _REL_OP_TYPES for op in sub.ops)
        elif isinstance(sub, ast.BinOp):
            total += type(sub.op) in _BIN_SWAPS
        elif isinstance(sub, ast.BoolOp):
            total += 1
        elif isinstance(sub, ast.UnaryOp):
            total += isinstance(sub.op, ast.Not)
    return total


def collect_function_mutants(
    base_tree: ast.Module,
    *,
    module_label: str,
    target_functions: Sequence[str],
) -> list[MutantSpec]:
    """Generate all 5-operator AST mutants across `target_functions` inside `base_tree`."""
    target_set = set(target_functions)
    found_funcs: set[str] = set()
    mutants: list[MutantSpec] = []

    for top_node in base_tree.body:
        if not (isinstance(top_node, ast.FunctionDef) and top_node.name in target_set):
            continue
        found_funcs.add(top_node.name)
        facts = _infer_function_domain_facts(top_node)
        range_zero_vars = {
            sub.target.id
            for sub in ast.walk(top_node)
            if isinstance(sub, ast.For)
            and isinstance(sub.target, ast.Name)
            and isinstance(sub.iter, ast.Call)
            and isinstance(sub.iter.func, ast.Name)
            and sub.iter.func.id == "range"
            and len(sub.iter.args) == 1
        }

        for path, sub in _collect_ast_paths(top_node, ()):
            if not path:
                continue
            lineno = getattr(sub, "lineno", top_node.lineno)

            # 1. RAISE_DEL: replace `raise ValueError(...)` with `pass`
            if isinstance(sub, ast.Raise) and _is_target_value_error_raise(sub):
                if id(sub) in facts["skip_raise_ids"]:
                    continue
                mut_fn = copy.deepcopy(top_node)
                _replace_at_path(mut_fn, path, ast.Pass())
                mid = f"{module_label}:{top_node.name}:L{lineno}:RAISE_DEL:{len(mutants)}"
                mutants.append(
                    MutantSpec(
                        mutant_id=mid,
                        module_label=module_label,
                        function_name=top_node.name,
                        operator="RAISE_DEL",
                        lineno=lineno,
                        detail="raise->pass",
                        fn_tree=_wrap_fn_as_module(mut_fn),
                    )
                )

            # 2. CMP_ROR: 5-target relational replacement across `<, <=, >, >=, ==, !=`
            elif isinstance(sub, ast.Compare):
                operands = [sub.left, *sub.comparators]
                for op_idx, op_node in enumerate(sub.ops):
                    op_cls = type(op_node)
                    if op_cls in _REL_OP_TYPES:
                        lhs = operands[op_idx]
                        rhs = operands[op_idx + 1]
                        for repl_cls in _REL_OP_TYPES:
                            if repl_cls is op_cls:
                                continue
                            if _is_equivalent_cmp_replacement(
                                sub,
                                lhs,
                                op_cls,
                                repl_cls,
                                rhs,
                                facts=facts,
                            ):
                                continue
                            mut_fn = copy.deepcopy(top_node)
                            new_cmp = copy.deepcopy(sub)
                            new_cmp.ops[op_idx] = repl_cls()
                            _replace_at_path(mut_fn, path, new_cmp)
                            detail = f"{op_cls.__name__}->{repl_cls.__name__}[{op_idx}]"
                            mid = f"{module_label}:{top_node.name}:L{lineno}:CMP_ROR:{detail}:{len(mutants)}"
                            mutants.append(
                                MutantSpec(
                                    mutant_id=mid,
                                    module_label=module_label,
                                    function_name=top_node.name,
                                    operator="CMP_ROR",
                                    lineno=lineno,
                                    detail=detail,
                                    fn_tree=_wrap_fn_as_module(mut_fn),
                                )
                            )

            # 3. BINOP: `+ <-> -`, `* <-> //`
            elif isinstance(sub, ast.BinOp) and type(sub.op) in _BIN_SWAPS:
                if _is_sequence_or_zero_loop_binop(sub, range_zero_vars):
                    continue
                orig_cls = type(sub.op)
                repl_cls = _BIN_SWAPS[orig_cls]
                mut_fn = copy.deepcopy(top_node)
                new_bin = copy.deepcopy(sub)
                new_bin.op = repl_cls()
                _replace_at_path(mut_fn, path, new_bin)
                detail = f"{orig_cls.__name__}->{repl_cls.__name__}"
                mid = f"{module_label}:{top_node.name}:L{lineno}:BINOP:{detail}:{len(mutants)}"
                mutants.append(
                    MutantSpec(
                        mutant_id=mid,
                        module_label=module_label,
                        function_name=top_node.name,
                        operator="BINOP",
                        lineno=lineno,
                        detail=detail,
                        fn_tree=_wrap_fn_as_module(mut_fn),
                    )
                )

            # 4. BOOLOP: `and <-> or`
            elif isinstance(sub, ast.BoolOp) and isinstance(sub.op, (ast.And, ast.Or)):
                orig_cls = type(sub.op)
                repl_cls = ast.Or if orig_cls is ast.And else ast.And
                mut_fn = copy.deepcopy(top_node)
                new_bool = copy.deepcopy(sub)
                new_bool.op = repl_cls()
                _replace_at_path(mut_fn, path, new_bool)
                detail = f"{orig_cls.__name__}->{repl_cls.__name__}"
                mid = f"{module_label}:{top_node.name}:L{lineno}:BOOLOP:{detail}:{len(mutants)}"
                mutants.append(
                    MutantSpec(
                        mutant_id=mid,
                        module_label=module_label,
                        function_name=top_node.name,
                        operator="BOOLOP",
                        lineno=lineno,
                        detail=detail,
                        fn_tree=_wrap_fn_as_module(mut_fn),
                    )
                )

            # 5. NOT_DEL: `not x -> x`
            elif isinstance(sub, ast.UnaryOp) and isinstance(sub.op, ast.Not):
                mut_fn = copy.deepcopy(top_node)
                _replace_at_path(mut_fn, path, copy.deepcopy(sub.operand))
                mid = f"{module_label}:{top_node.name}:L{lineno}:NOT_DEL:{len(mutants)}"
                mutants.append(
                    MutantSpec(
                        mutant_id=mid,
                        module_label=module_label,
                        function_name=top_node.name,
                        operator="NOT_DEL",
                        lineno=lineno,
                        detail="not_x->x",
                        fn_tree=_wrap_fn_as_module(mut_fn),
                    )
                )

    missing = target_set - found_funcs
    if missing:
        raise ValueError(f"ERR_MISSING_MUTATION_TARGETS in {module_label}: {sorted(missing)}")
    return mutants


def classify_mutant_execution(
    tree_obj: ast.Module,
    *,
    module_name: str,
    filename: str,
    oracle_fn: Callable[[dict[str, Any]], str | None],
    target_mod_dict: dict[str, Any] | None = None,
    function_name: str | None = None,
) -> MutantVerdict:
    """Compile and run `tree_obj` in memory against `oracle_fn`, rejecting crash kills.

    When `target_mod_dict` and `function_name` are provided, swaps the mutated function directly
    into `target_mod_dict` inside a `try ... finally` block so sibling callers in the same module
    resolve the mutated helper through their shared `__globals__`.
    """
    if target_mod_dict is not None and function_name is not None:
        orig_fn = target_mod_dict[function_name]
        alias_keys = [k for k, v in target_mod_dict.items() if v is orig_fn]
        try:
            code_obj = compile(tree_obj, filename, "exec")
            exec(code_obj, target_mod_dict)
            mut_fn_obj = target_mod_dict[function_name]
            for ak in alias_keys:
                target_mod_dict[ak] = mut_fn_obj
            kill_reason = oracle_fn(target_mod_dict)
        except ValueError as exc:
            return MutantVerdict(status="KILLED", reason=f"UNEXPECTED_VALUE_ERROR:{exc}")
        except BaseException as exc:
            return MutantVerdict(
                status="INVALID_CRASH",
                reason=f"{type(exc).__name__}:{exc}",
            )
        finally:
            for ak in alias_keys:
                target_mod_dict[ak] = orig_fn
            target_mod_dict[function_name] = orig_fn

        if kill_reason is not None:
            return MutantVerdict(status="KILLED", reason=kill_reason)
        return MutantVerdict(status="SURVIVED", reason="NO_DISCREPANCY")

    mod_obj = ModuleType(module_name)
    mod_obj.__file__ = filename
    mod_obj.__package__ = "platonic"
    prev = sys.modules.get(module_name)
    sys.modules[module_name] = mod_obj
    try:
        code_obj = compile(tree_obj, filename, "exec")
        exec(code_obj, mod_obj.__dict__)
        kill_reason = oracle_fn(mod_obj.__dict__)
    except ValueError as exc:
        return MutantVerdict(status="KILLED", reason=f"UNEXPECTED_VALUE_ERROR:{exc}")
    except BaseException as exc:
        return MutantVerdict(
            status="INVALID_CRASH",
            reason=f"{type(exc).__name__}:{exc}",
        )
    finally:
        if prev is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = prev

    if kill_reason is not None:
        return MutantVerdict(status="KILLED", reason=kill_reason)
    return MutantVerdict(status="SURVIVED", reason="NO_DISCREPANCY")


def evaluate_source_mutants_with_oracle(
    *,
    source_text: str,
    module_label: str,
    target_functions: Sequence[str],
    oracle_fn: Callable[[dict[str, Any]], str | None],
    filename: str = "<in_memory_module>",
) -> dict[str, Any]:
    """Parse `source_text`, verify unmutated baseline passes `oracle_fn`, and evaluate all mutants."""
    base_tree = ast.parse(source_text, filename=filename)
    base_mod_name = f"platonic._mut_base_{Path(module_label).stem}"
    base_mod = ModuleType(base_mod_name)
    base_mod.__file__ = filename
    base_mod.__package__ = "platonic"
    prev_mod = sys.modules.get(base_mod_name)
    sys.modules[base_mod_name] = base_mod
    try:
        exec(compile(base_tree, filename, "exec"), base_mod.__dict__)
        base_reason = oracle_fn(base_mod.__dict__)
        if base_reason is not None:
            raise RuntimeError(
                f"ERR_BASE_ORACLE_FAILED on unmutated {module_label}: {base_reason}"
            )

        mutants = collect_function_mutants(
            base_tree,
            module_label=module_label,
            target_functions=target_functions,
        )
        possible = sum(
            _count_possible_changes(node)
            for node in base_tree.body
            if isinstance(node, ast.FunctionDef) and node.name in target_functions
        )
        killed = 0
        survivors: list[str] = []
        crashes: list[str] = []
        by_op: dict[str, dict[str, int]] = {}

        for m in mutants:
            op_bucket = by_op.setdefault(
                m.operator, {"evaluated": 0, "killed": 0, "survivors": 0, "invalid_crashes": 0}
            )
            op_bucket["evaluated"] += 1
            verdict = classify_mutant_execution(
                m.fn_tree,
                module_name=base_mod_name,
                filename=filename,
                oracle_fn=oracle_fn,
                target_mod_dict=base_mod.__dict__,
                function_name=m.function_name,
            )
            if verdict.status == "KILLED":
                killed += 1
                op_bucket["killed"] += 1
            elif verdict.status == "SURVIVED":
                survivors.append(m.mutant_id)
                op_bucket["survivors"] += 1
            else:
                crashes.append(f"{m.mutant_id} ({verdict.reason})")
                op_bucket["invalid_crashes"] += 1
    finally:
        if prev_mod is None:
            sys.modules.pop(base_mod_name, None)
        else:
            sys.modules[base_mod_name] = prev_mod

    return {
        "module": module_label,
        "evaluated": len(mutants),
        "left_out": possible - len(mutants),
        "killed": killed,
        "survivors": len(survivors),
        "invalid_crashes": len(crashes),
        "survivor_ids": survivors,
        "crash_ids": crashes,
        "by_operator": by_op,
    }


# ---------------------------------------------------------------------------
# Explicit `assert`-free Oracle Helpers (immune to `-O` / `-OO`)
# ---------------------------------------------------------------------------


def _check_pos(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    expected: Any,
    label: str,
    kwargs: dict[str, Any] | None = None,
    *,
    allow_guarded_div_zero: bool = False,
    allow_guarded_empty_index: bool = False,
) -> str | None:
    kw = kwargs or {}
    try:
        actual = fn(*args, **kw)
    except ValueError as exc:
        return f"UNEXPECTED_VALUE_ERROR:{label}:{exc}"
    except ZeroDivisionError:
        if allow_guarded_div_zero:
            return f"STEP_ZERO_GUARD_BYPASSED:{label}"
        raise
    except IndexError:
        if allow_guarded_empty_index:
            return f"EMPTY_SHORT_CIRCUIT_BYPASSED:{label}"
        raise
    if type(actual) is not type(expected) or actual != expected:
        return f"OUTPUT_MISMATCH:{label}:got={actual!r},exp={expected!r}"
    return None


def _check_neg_err(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    err_code: str,
    label: str,
    kwargs: dict[str, Any] | None = None,
    *,
    allow_guarded_lookup_or_div: bool = False,
) -> str | None:
    kw = kwargs or {}
    try:
        val = fn(*args, **kw)
    except ValueError as exc:
        if err_code in str(exc):
            return None
        return f"WRONG_VALUE_ERROR:{label}:expected={err_code},got={exc}"
    except (ZeroDivisionError, IndexError, struct.error) as exc:
        if allow_guarded_lookup_or_div:
            return f"GUARD_BYPASSED_UNGUARDED_OP:{label}:{type(exc).__name__}"
        raise
    return f"GUARD_BYPASSED_RETURNED:{label}:returned={val!r}"


# ---------------------------------------------------------------------------
# Per-Module Behavioral & Boundary Oracles
# ---------------------------------------------------------------------------


def _oracle_firewall_cert(ns: dict[str, Any]) -> str | None:
    # 1. ediv_int
    ediv = ns["ediv_int"]
    for args, exp, lbl in (
        ((9, 4), 2, "ediv_pos"),
        ((-5, 4), -2, "ediv_neg"),
        ((-4, 4), -1, "ediv_exact_neg"),
        ((0, 3), 0, "ediv_zero"),
        ((7, 1), 7, "ediv_unit"),
    ):
        r = _check_pos(ediv, args, exp, lbl)
        if r is not None:
            return r
    for bad_q in (-3, 0):
        r = _check_neg_err(
            ediv, (5, bad_q), "ERR_INVALID_STEP", f"ediv_q_{bad_q}", allow_guarded_lookup_or_div=True
        )
        if r is not None:
            return r

    # 2. project_subspace
    proj = ns["project_subspace"]
    r = _check_pos(proj, ([[2, 1], [3, -1]], [4, 5]), [23, -1], "proj_ok")
    if r is not None:
        return r
    for bad_q, bad_z in (([[]], [4]), ([], [])):
        r = _check_neg_err(
            proj, (bad_q, bad_z), "ERR_EMPTY_MAT", "proj_empty", allow_guarded_lookup_or_div=True
        )
        if r is not None:
            return r

    # 3. quantize_vec
    qvec = ns["quantize_vec"]
    for args, exp, lbl in (
        ((4, [9, -5, -4, 0]), [2, -2, -1, 0], "qvec_4"),
        ((1, [3, -2]), [3, -2], "qvec_1"),
    ):
        r = _check_pos(qvec, args, exp, lbl)
        if r is not None:
            return r
    for bad_q in (-3, 0):
        r = _check_neg_err(
            qvec,
            (bad_q, [4, 5]),
            "ERR_INVALID_STEP",
            f"qvec_bad_{bad_q}",
            allow_guarded_lookup_or_div=True,
        )
        if r is not None:
            return r

    # 4. single_pass_halfspace_cert
    sph = ns["single_pass_halfspace_cert"]
    Q2 = [[1, 0], [0, 1]]
    h2 = [3, 4]
    z2 = [2, 1]
    for args, exp, lbl in (
        ((Q2, h2, 0, 4, z2), True, "sph_eq"),
        ((Q2, h2, 0, 5, z2), False, "sph_gt"),
        ((Q2, h2, 4, 1, z2), True, "sph_lt"),
        ((Q2, h2, 7, 2, z2), False, "sph_fail_pos_m"),
        ((Q2, h2, 20, 4, z2), False, "sph_neg_m"),
        ((Q2, h2, 10, 0, z2), True, "sph_zero_m"),
    ):
        r = _check_pos(sph, args, exp, lbl)
        if r is not None:
            return r
    for bad_q, bad_h, bad_z in (([[]], [], [5]), ([], [], [])):
        r = _check_neg_err(
            sph,
            (bad_q, bad_h, 0, 4, bad_z),
            "ERR_EMPTY_MAT",
            "sph_empty",
            allow_guarded_lookup_or_div=True,
        )
        if r is not None:
            return r

    # 5. polyhedral_cert
    pcert = ns["polyhedral_cert"]
    H_p = [[3, 4], [4, 3]]  # z2=[2,1] -> dot=[10, 11], normSq=[25, 25]
    for args, exp, lbl in (
        ((Q2, H_p, [0, 1], 4, z2), True, "pc_eq_both"),  # mr=[10, 10], 100<=100
        ((Q2, H_p, [0, 1], 5, z2), False, "pc_gt_both"),
        ((Q2, H_p, [4, 5], 1, z2), True, "pc_lt_both"),  # mr=[6, 6], 25<36
        ((Q2, H_p, [8, 1], 2, z2), False, "pc_fail_f0_only"),  # f0 mr=2 (50>4), f1 mr=10 (50<=100)
        ((Q2, H_p, [0, 9], 2, z2), False, "pc_fail_f1_only"),  # f0 mr=10, f1 mr=2
        ((Q2, H_p, [20, 1], 4, z2), False, "pc_neg_mr"),  # mr0=-10 < 0, 100<=100 -> False
        ((Q2, H_p, [10, 11], 0, z2), True, "pc_zero_mr"),
    ):
        r = _check_pos(pcert, args, exp, lbl)
        if r is not None:
            return r
    r = _check_pos(pcert, (Q2, [], [], 4, z2), True, "pc_m0", allow_guarded_empty_index=True)
    if r is not None:
        return r
    for bad_args, code, lbl in (
        (([[]], [[1]], [0], 4, [2]), "ERR_EMPTY_MAT", "pc_q_ec"),
        (([], [[1]], [0], 4, []), "ERR_EMPTY_MAT", "pc_q_e"),
        ((Q2, [[1]], [0], 4, z2), "ERR_DIM_MISMATCH: H cols", "pc_h_lt"),
        ((Q2, [[1, 2, 3]], [0], 4, z2), "ERR_DIM_MISMATCH: H cols", "pc_h_gt"),
    ):
        r = _check_neg_err(pcert, bad_args, code, lbl, allow_guarded_lookup_or_div=True)
        if r is not None:
            return r

    # 6. sae_active_feature_cert
    sae_act = ns["sae_active_feature_cert"]
    D2 = [[3, 4], [1, 2]]
    bias2 = [2, 1]
    z_sae = [4, 2]
    for args, exp, lbl in (
        ((Q2, D2, bias2, 0, 8, 4, z_sae), True, "sae_act_eq"),
        ((Q2, D2, bias2, 0, 8, 5, z_sae), False, "sae_act_gt"),
        ((Q2, D2, bias2, 0, 6, 4, z_sae), True, "sae_act_lt"),
        ((Q2, D2, bias2, 1, 3, 3, z_sae), True, "sae_act_r1"),
        ((Q2, D2, bias2, 0, 0, 4, z_sae), True, "sae_act_lb0"),
        ((Q2, D2, bias2, 0, -2, 4, z_sae), False, "sae_act_lb_neg"),
        ((Q2, D2, bias2, 0, 28, 4, z_sae), False, "sae_act_exc_neg"),
        ((Q2, D2, bias2, 0, 18, 0, z_sae), True, "sae_act_exc0"),
    ):
        r = _check_pos(sae_act, args, exp, lbl)
        if r is not None:
            return r
    for bad_r in (-1, 2, 3):
        r = _check_neg_err(
            sae_act,
            (Q2, D2, bias2, bad_r, 1, 4, z_sae),
            "ERR_FEATURE_INDEX_OOB",
            f"sae_act_oob_{bad_r}",
            allow_guarded_lookup_or_div=True,
        )
        if r is not None:
            return r
    for bad_q, bad_d, bad_z in (([[]], [[], []], [4]), ([], [[1, 2]], [])):
        r = _check_neg_err(
            sae_act,
            (bad_q, bad_d, [0, 0], 0, 1, 4, bad_z),
            "ERR_EMPTY_MAT",
            "sae_act_empty",
            allow_guarded_lookup_or_div=True,
        )
        if r is not None:
            return r

    # 7. sae_dead_feature_cert
    sae_dead = ns["sae_dead_feature_cert"]
    for args, exp, lbl in (
        ((Q2, D2, [30, 12], 0, 4, z_sae), True, "sae_dead_eq"),
        ((Q2, D2, [30, 12], 0, 5, z_sae), False, "sae_dead_gt"),
        ((Q2, D2, [32, 12], 0, 4, z_sae), True, "sae_dead_lt"),
        ((Q2, D2, [30, 12], 1, 3, z_sae), True, "sae_dead_r1"),
        ((Q2, D2, [10, 12], 0, 4, z_sae), False, "sae_dead_neg"),
        ((Q2, D2, [20, 12], 0, 0, z_sae), True, "sae_dead_zero"),
    ):
        r = _check_pos(sae_dead, args, exp, lbl)
        if r is not None:
            return r
    for bad_r in (-1, 2, 3):
        r = _check_neg_err(
            sae_dead,
            (Q2, D2, [30, 12], bad_r, 4, z_sae),
            "ERR_FEATURE_INDEX_OOB",
            f"sae_dead_oob_{bad_r}",
            allow_guarded_lookup_or_div=True,
        )
        if r is not None:
            return r
    for bad_q, bad_d, bad_z in (([[]], [[], []], [4]), ([], [[1, 2]], [])):
        r = _check_neg_err(
            sae_dead,
            (bad_q, bad_d, [0, 0], 0, 4, bad_z),
            "ERR_EMPTY_MAT",
            "sae_dead_empty",
            allow_guarded_lookup_or_div=True,
        )
        if r is not None:
            return r

    # 8. evaluate_firewall
    ev_fw = ns["evaluate_firewall"]
    Q3 = [[1, 0], [0, 1], [0, 0]]
    h_fw = [3, -4]
    z_fw = [9, -8, 3]
    for args, exp, lbl in (
        ((Q3, h_fw, 1, 2, 32, 4, 9, z_fw), ("PassQuantized", [4, -4]), "fw_pass_eq"),
        ((Q3, h_fw, 1, 2, 30, 4, 12, z_fw), ("PassQuantized", [4, -4]), "fw_pass_lt"),
        ((Q3, h_fw, 1, 2, 32, 5, 9, z_fw), ("AbstainMargin", None), "fw_abstain_eps"),
        ((Q3, h_fw, 1, 2, 52, 4, 9, z_fw), ("AbstainMargin", None), "fw_abstain_neg_m"),
        ((Q3, h_fw, 1, 2, 32, 4, 8, z_fw), ("RejectNullAnomaly", None), "fw_rej_null"),
        ((Q3, h_fw, 1, -2, 32, 4, 9, z_fw), ("AbstainMargin", None), "fw_qneg"),
        ((Q3, h_fw, 1, 2, 42, 0, 9, z_fw), ("PassQuantized", [4, -4]), "fw_m0"),
    ):
        r = _check_pos(ev_fw, args, exp, lbl)
        if r is not None:
            return r
    r = _check_pos(
        ev_fw, (Q3, h_fw, 1, 0, 32, 4, 9, z_fw), ("AbstainMargin", None), "fw_q0", allow_guarded_div_zero=True
    )
    if r is not None:
        return r
    for bad_q, bad_h, bad_z in (([[]], [], [5]), ([], [], [])):
        r = _check_neg_err(
            ev_fw,
            (bad_q, bad_h, 1, 2, 0, 4, 9, bad_z),
            "ERR_EMPTY_MAT",
            "fw_empty",
            allow_guarded_lookup_or_div=True,
        )
        if r is not None:
            return r

    # 9. assert_disjoint_splits
    ads = ns["assert_disjoint_splits"]
    r = _check_pos(ads, ([1, 2], [3, 4], [5, 6]), None, "ads_ok")
    if r is not None:
        return r
    for bad_args, code, lbl in (
        (([], [3], [5]), "ERR_EMPTY_SPLIT", "ads_tr_empty"),
        (([1], [], [5]), "ERR_EMPTY_SPLIT", "ads_ca_empty"),
        (([1], [3], []), "ERR_EMPTY_SPLIT", "ads_te_empty"),
        (([1, 1], [3], [5]), "duplicate item IDs", "ads_dup_tr"),
        (([1], [3, 3], [5]), "duplicate item IDs", "ads_dup_ca"),
        (([1], [3], [5, 5]), "duplicate item IDs", "ads_dup_te"),
        (([1, 2], [2, 3], [5]), "overlapping IDs", "ads_ov_tc"),
        (([1, 2], [3, 4], [1, 5]), "overlapping IDs", "ads_ov_tt"),
        (([1, 2], [3, 4], [4, 5]), "overlapping IDs", "ads_ov_ct"),
    ):
        r = _check_neg_err(ads, bad_args, code, lbl)
        if r is not None:
            return r

    # 10. calibrate_conformal_envelope
    cal = ns["calibrate_conformal_envelope"]
    kw_4 = {"train_ids": [0], "cal_ids": [1, 2, 3, 4], "test_ids": [5]}
    kw_2 = {"train_ids": [0], "cal_ids": [1, 2], "test_ids": [3]}
    for args, kw, exp, lbl in (
        (([30, 10, 40, 20], Fraction(3, 5)), kw_4, 20, "cal_low"),
        (([30, 10, 40, 20], Fraction(2, 5)), kw_4, 30, "cal_mid"),
        (([0, 15], Fraction(1, 3)), kw_2, 15, "cal_zero_and_top_rank"),
    ):
        r = _check_pos(cal, args, exp, lbl, kwargs=kw)
        if r is not None:
            return r
    for args, kw, code, lbl in (
        (([10], Fraction(1, 3)), kw_2, "ERR_CAL_LENGTH_MISMATCH", "cal_len_lt"),
        (([10, 20, 30], Fraction(1, 3)), kw_2, "ERR_CAL_LENGTH_MISMATCH", "cal_len_gt"),
        (([10, -1], Fraction(1, 3)), kw_2, "ERR_NEGATIVE_RESIDUAL", "cal_neg_res"),
        (([10, 20], 0), kw_2, "ERR_INVALID_ALPHA", "cal_alpha_0"),
        (([10, 20], Fraction(-1, 5)), kw_2, "ERR_INVALID_ALPHA", "cal_alpha_neg"),
        (([10, 20], 1), kw_2, "ERR_INVALID_ALPHA", "cal_alpha_1"),
        (([10, 20], Fraction(6, 5)), kw_2, "ERR_INVALID_ALPHA", "cal_alpha_gt1"),
        (([10, 20], Fraction(1, 100)), kw_2, "ERR_INSUFFICIENT_CAL_SAMPLES", "cal_insuff"),
    ):
        r = _check_neg_err(
            cal, args, code, lbl, kwargs=kw, allow_guarded_lookup_or_div=True
        )
        if r is not None:
            return r

    return None


def _oracle_mahalanobis_cert(ns: dict[str, Any]) -> str | None:
    # 1. whitened_residual_sq
    wrs = ns["whitened_residual_sq"]
    W = [[2, 0], [0, 3]]
    P = [[1, 0], [0, 1]]
    Q = [[1, 0], [0, 1], [0, 0]]
    r = _check_pos(wrs, (W, P, Q, [5, 2], [2, 6, 9]), 180, "wrs_ok")
    if r is not None:
        return r
    for args, code, lbl in (
        (([[]], P, Q, [1, 2], [1, 2, 3]), "ERR_EMPTY_MAT: W", "wrs_w_empty_cols"),
        (([], P, Q, [1, 2], [1, 2, 3]), "ERR_EMPTY_MAT: W", "wrs_w_empty"),
        ((W, [[]], Q, [1], [1, 2, 3]), "ERR_EMPTY_MAT: P and Q", "wrs_p_empty_cols"),
        ((W, [], Q, [], [1, 2, 3]), "ERR_EMPTY_MAT: P and Q", "wrs_p_empty"),
        ((W, P, [[]], [1, 2], [1]), "ERR_EMPTY_MAT: P and Q", "wrs_q_empty_cols"),
        ((W, P, [], [1, 2], []), "ERR_EMPTY_MAT: P and Q", "wrs_q_empty"),
        ((W, [[1], [0]], Q, [1, 2], [1, 2, 3]), "ERR_DIM_MISMATCH: W cols", "wrs_p_lt_k"),
        ((W, [[1, 0, 1], [0, 1, 1]], Q, [1, 2], [1, 2, 3]), "ERR_DIM_MISMATCH: W cols", "wrs_p_gt_k"),
        ((W, P, [[1], [0], [0]], [1, 2], [1, 2, 3]), "ERR_DIM_MISMATCH: W cols", "wrs_q_lt_k"),
        ((W, P, [[1, 0, 1], [0, 1, 1], [0, 0, 0]], [1, 2], [1, 2, 3]), "ERR_DIM_MISMATCH: W cols", "wrs_q_gt_k"),
    ):
        r = _check_neg_err(wrs, args, code, lbl, allow_guarded_lookup_or_div=True)
        if r is not None:
            return r

    # 2. dual_decomp_residual
    ddr = ns["dual_decomp_residual"]
    r = _check_pos(ddr, (3, [[2, 1], [0, 4]], [5, 6], [4, 2]), [7, 6], "ddr_ok")
    if r is not None:
        return r
    for bad_w, bad_h, bad_g in (([[]], [], [1]), ([], [], [])):
        r = _check_neg_err(
            ddr, (3, bad_w, bad_h, bad_g), "ERR_EMPTY_MAT: W", "ddr_empty", allow_guarded_lookup_or_div=True
        )
        if r is not None:
            return r

    # 3. two_term_sqrt_free_cert
    tt = ns["two_term_sqrt_free_cert"]
    for args, exp, lbl in (
        ((4, 9, 5), True, "tt_eq"),
        ((5, 9, 5), False, "tt_gt"),
        ((4, 9, 6), True, "tt_lt"),
        ((9, 9, 5), False, "tt_sum_lt_msq_fail_cross"),
        ((4, 25, 5), False, "tt_sum_gt_msq"),
        ((0, 26, 5), False, "tt_sum_gt_msq_zero_cross"),
        ((0, 25, 5), True, "tt_sum_eq_msq"),
        ((0, 0, 0), True, "tt_all_zero"),
        ((-1, 4, 5), False, "tt_x_neg"),
        ((4, -1, 5), False, "tt_y_neg"),
        ((4, 9, -5), False, "tt_m_neg"),
        ((-1, -1, -5), False, "tt_all_neg"),
    ):
        r = _check_pos(tt, args, exp, lbl)
        if r is not None:
            return r

    # 4. mahalanobis_halfspace_cert
    mhc = ns["mahalanobis_halfspace_cert"]
    Q2 = [[1, 0], [0, 1]]
    W2 = [[2, 0], [0, 1]]
    h2 = [3, 2]
    g2 = [2, 1]
    z_m = [4, 3]
    for args, exp, lbl in (
        ((Q2, W2, h2, g2, 2, 9, 5, 13, z_m), True, "mhc_eq"),
        ((Q2, W2, h2, g2, 2, 10, 5, 13, z_m), False, "mhc_gt"),
        ((Q2, W2, h2, g2, 2, 7, 5, 13, z_m), True, "mhc_lt"),
        ((Q2, W2, h2, g2, 2, 18, 0, 0, z_m), True, "mhc_m0"),
        ((Q2, W2, h2, g2, -2, 27, 5, 13, z_m), False, "mhc_neg_m_neg_s"),
    ):
        r = _check_pos(mhc, args, exp, lbl)
        if r is not None:
            return r
    for args, code, lbl in (
        (([[]], W2, h2, g2, 2, 0, 5, 13, [4]), "ERR_EMPTY_MAT: Q and W", "mhc_q_empty_c"),
        (([], W2, h2, g2, 2, 0, 5, 13, []), "ERR_EMPTY_MAT: Q and W", "mhc_q_empty"),
        ((Q2, [[]], h2, [1], 2, 0, 5, 13, z_m), "ERR_EMPTY_MAT: Q and W", "mhc_w_empty_c"),
        ((Q2, [], h2, [], 2, 0, 5, 13, z_m), "ERR_EMPTY_MAT: Q and W", "mhc_w_empty"),
        ((Q2, [[1], [0]], h2, g2, 2, 0, 5, 13, z_m), "ERR_DIM_MISMATCH: W cols", "mhc_w_lt_k"),
        ((Q2, [[1, 0, 1], [0, 1, 1]], h2, g2, 2, 0, 5, 13, z_m), "ERR_DIM_MISMATCH: W cols", "mhc_w_gt_k"),
    ):
        r = _check_neg_err(mhc, args, code, lbl, allow_guarded_lookup_or_div=True)
        if r is not None:
            return r

    # 5. mahalanobis_polyhedral_cert
    mpoly = ns["mahalanobis_polyhedral_cert"]
    H2 = [h2, [2, 3]]  # z_m=[4,3] -> dot=[18, 17]
    G2 = [g2, [1, 2]]  # for f1: s=2 -> [4,6] - [2,2] = [2,4], normSq(g)=5, normSq(rh)=20; with em=5, ei=13 -> sqrt(25)+sqrt(260) ~ 5 + 16.12 = 21.12
    for args, exp, lbl in (
        ((Q2, W2, [h2, h2], [g2, g2], 2, [9, 9], 5, 13, z_m), True, "mpoly_eq"),
        ((Q2, W2, [h2, h2], [g2, g2], 2, [7, 7], 5, 13, z_m), True, "mpoly_lt"),
        ((Q2, W2, [h2, h2], [g2, g2], 2, [10, 9], 5, 13, z_m), False, "mpoly_fail_f0"),
        ((Q2, W2, [h2, h2], [g2, g2], 2, [9, 10], 5, 13, z_m), False, "mpoly_fail_f1"),
        ((Q2, W2, [h2, h2], [g2, g2], 2, [18, 18], 0, 0, z_m), True, "mpoly_m0"),
        ((Q2, W2, [h2, h2], [g2, g2], -2, [27, 27], 5, 13, z_m), False, "mpoly_neg_mj_neg_s"),
    ):
        r = _check_pos(mpoly, args, exp, lbl)
        if r is not None:
            return r
    r = _check_pos(mpoly, (Q2, W2, [], [], 2, [], 5, 13, z_m), True, "mpoly_m_empty", allow_guarded_empty_index=True)
    if r is not None:
        return r
    for args, code, lbl in (
        (([[]], W2, H2, G2, 2, [9, 9], 5, 13, [4]), "ERR_EMPTY_MAT: Q and W", "mpoly_q_ec"),
        (([], W2, H2, G2, 2, [9, 9], 5, 13, []), "ERR_EMPTY_MAT: Q and W", "mpoly_q_e"),
        ((Q2, [[]], H2, G2, 2, [9, 9], 5, 13, z_m), "ERR_EMPTY_MAT: Q and W", "mpoly_w_ec"),
        ((Q2, [], H2, G2, 2, [9, 9], 5, 13, z_m), "ERR_EMPTY_MAT: Q and W", "mpoly_w_e"),
        ((Q2, [[1], [0]], H2, G2, 2, [9, 9], 5, 13, z_m), "ERR_DIM_MISMATCH: W cols", "mpoly_w_lt"),
        ((Q2, [[1, 0, 1], [0, 1, 1]], H2, G2, 2, [9, 9], 5, 13, z_m), "ERR_DIM_MISMATCH: W cols", "mpoly_w_gt"),
        ((Q2, W2, H2, [g2], 2, [9, 9], 5, 13, z_m), "ERR_DIM_MISMATCH: len(G)", "mpoly_g_lt"),
        ((Q2, W2, H2, [g2, g2, g2], 2, [9, 9], 5, 13, z_m), "ERR_DIM_MISMATCH: len(G)", "mpoly_g_gt"),
        ((Q2, W2, [[1], [1]], G2, 2, [9, 9], 5, 13, z_m), "ERR_DIM_MISMATCH: H cols", "mpoly_h_lt"),
        ((Q2, W2, [[1, 2, 3], [1, 2, 3]], G2, 2, [9, 9], 5, 13, z_m), "ERR_DIM_MISMATCH: H cols", "mpoly_h_gt"),
        ((Q2, W2, H2, [[1], [1]], 2, [9, 9], 5, 13, z_m), "ERR_DIM_MISMATCH: G cols", "mpoly_gc_lt"),
        ((Q2, W2, H2, [[1, 2, 3], [1, 2, 3]], 2, [9, 9], 5, 13, z_m), "ERR_DIM_MISMATCH: G cols", "mpoly_gc_gt"),
    ):
        r = _check_neg_err(mpoly, args, code, lbl, allow_guarded_lookup_or_div=True)
        if r is not None:
            return r

    # 6. facet_directional_residual_sq
    fdr = ns["facet_directional_residual_sq"]
    r = _check_pos(fdr, ([3, -2], P, Q, [5, 1], [2, 4, 7]), 225, "fdr_ok")
    if r is not None:
        return r
    for args, code, lbl in (
        (([3, -2], [[]], Q, [1], [2, 4, 7]), "ERR_EMPTY_MAT: P and Q", "fdr_p_empty_c"),
        (([3, -2], [], Q, [], [2, 4, 7]), "ERR_EMPTY_MAT: P and Q", "fdr_p_empty"),
        (([3, -2], P, [[]], [5, 1], [2]), "ERR_EMPTY_MAT: P and Q", "fdr_q_empty_c"),
        (([3, -2], P, [], [5, 1], []), "ERR_EMPTY_MAT: P and Q", "fdr_q_empty"),
        (([3, -2], P, [[1], [0], [0]], [5, 1], [2, 4, 7]), "ERR_DIM_MISMATCH: P cols", "fdr_q_lt_k"),
        (([3, -2], P, [[1, 0, 1], [0, 1, 1], [0, 0, 0]], [5, 1], [2, 4, 7]), "ERR_DIM_MISMATCH: P cols", "fdr_q_gt_k"),
    ):
        r = _check_neg_err(fdr, args, code, lbl, allow_guarded_lookup_or_div=True)
        if r is not None:
            return r

    # 7. facet_projected_halfspace_cert
    fph = ns["facet_projected_halfspace_cert"]
    for args, exp, lbl in (
        ((Q2, [3, 4], 8, 100, [4, 2]), True, "fph_lt"),
        ((Q2, [3, 4], 10, 100, [4, 2]), True, "fph_exact"),
        ((Q2, [3, 4], 10, 101, [4, 2]), False, "fph_gt"),
        ((Q2, [3, 4], 17, 20, [4, 2]), False, "fph_pos_m_fail"),
        ((Q2, [3, 4], 30, 100, [4, 2]), False, "fph_neg_m"),
        ((Q2, [3, 4], 20, 0, [4, 2]), True, "fph_m0"),
    ):
        r = _check_pos(fph, args, exp, lbl)
        if r is not None:
            return r
    for bad_q, bad_h, bad_z in (([[]], [], [4]), ([], [], [])):
        r = _check_neg_err(
            fph, (bad_q, bad_h, 0, 4, bad_z), "ERR_EMPTY_MAT: Q", "fph_empty", allow_guarded_lookup_or_div=True
        )
        if r is not None:
            return r

    return None


def _oracle_dual_shift_cert(ns: dict[str, Any]) -> str | None:
    # 1. in_span_shift_sq
    iss = ns["in_span_shift_sq"]
    Ws = [[2, 0], [0, 3]]
    Q = [[1, 0], [0, 1], [0, 0]]
    r = _check_pos(iss, (Ws, [5, 6], 2, Q, [4, 5, 9]), 180, "iss_ok")
    if r is not None:
        return r
    for args, code, lbl in (
        (([[]], [5, 6], 2, Q, [4, 5, 9]), "ERR_EMPTY_MAT: W_span", "iss_ws_empty_c"),
        (([], [5, 6], 2, Q, [4, 5, 9]), "ERR_EMPTY_MAT: W_span", "iss_ws_empty"),
        ((Ws, [5, 6], 2, [[]], [4]), "ERR_EMPTY_MAT: Q", "iss_q_empty_c"),
        ((Ws, [5, 6], 2, [], []), "ERR_EMPTY_MAT: Q", "iss_q_empty"),
        (([[2], [0]], [5, 6], 2, Q, [4, 5, 9]), "ERR_DIM_MISMATCH: W_span cols", "iss_ws_lt_k"),
        (([[2, 0, 1], [0, 3, 1]], [5, 6], 2, Q, [4, 5, 9]), "ERR_DIM_MISMATCH: W_span cols", "iss_ws_gt_k"),
    ):
        r = _check_neg_err(iss, args, code, lbl, allow_guarded_lookup_or_div=True)
        if r is not None:
            return r

    # 2. evaluate_dual_firewall
    edf = ns["evaluate_dual_firewall"]
    W = [[2, 0], [0, 1]]
    h = [3, 2]
    g = [2, 1]
    mu = [6, 6]
    z_df = [9, 8, 3]
    for args, exp, lbl in (
        ((Q, W, Ws, mu, h, g, 1, 2, 1, 2, 21, 5, 13, 9, 72, z_df), ("PassQuantized", [4, 4]), "edf_eq"),
        ((Q, W, Ws, mu, h, g, 1, 2, 1, 2, 19, 5, 13, 12, 80, z_df), ("PassQuantized", [4, 4]), "edf_lt"),
        ((Q, W, Ws, mu, h, g, 1, 2, 1, 2, 22, 5, 13, 9, 72, z_df), ("AbstainMargin", None), "edf_mah_fail"),
        ((Q, W, Ws, mu, h, g, 1, 2, 1, 2, 30, 0, 0, 9, 72, z_df), ("PassQuantized", [4, 4]), "edf_m0"),
        ((Q, W, Ws, mu, h, g, 1, -2, 1, 2, 39, 5, 13, 9, 72, z_df), ("AbstainMargin", None), "edf_neg_m"),
        ((Q, W, Ws, mu, h, g, 1, 2, 1, -2, 21, 5, 13, 9, 72, z_df), ("AbstainMargin", None), "edf_qneg"),
        ((Q, W, Ws, mu, h, g, 1, 2, 1, 2, 21, 5, 13, 8, 72, z_df), ("RejectNullAnomaly", None), "edf_null"),
        ((Q, W, Ws, mu, h, g, 1, 2, 1, 2, 21, 5, 13, 9, 71, z_df), ("RejectInSpanShift", None), "edf_span"),
        ((Q, W, Ws, mu, h, g, 1, 2, 1, 2, 21, 5, 13, 8, 71, z_df), ("RejectNullAnomaly", None), "edf_prio"),
    ):
        r = _check_pos(edf, args, exp, lbl)
        if r is not None:
            return r
    r = _check_pos(
        edf,
        (Q, W, Ws, mu, h, g, 1, 2, 1, 0, 21, 5, 13, 9, 72, z_df),
        ("AbstainMargin", None),
        "edf_q0",
        allow_guarded_div_zero=True,
    )
    if r is not None:
        return r
    for args, code, lbl in (
        (([[]], W, Ws, mu, h, g, 1, 2, 1, 2, 21, 5, 13, 9, 72, [9]), "ERR_EMPTY_MAT: Q, W, and W_span", "edf_q_ec"),
        (([], W, Ws, mu, h, g, 1, 2, 1, 2, 21, 5, 13, 9, 72, []), "ERR_EMPTY_MAT: Q, W, and W_span", "edf_q_e"),
        ((Q, [[]], Ws, mu, h, [1], 1, 2, 1, 2, 21, 5, 13, 9, 72, z_df), "ERR_EMPTY_MAT: Q, W, and W_span", "edf_w_ec"),
        ((Q, [], Ws, mu, h, [], 1, 2, 1, 2, 21, 5, 13, 9, 72, z_df), "ERR_EMPTY_MAT: Q, W, and W_span", "edf_w_e"),
        ((Q, W, [[]], mu, h, g, 1, 2, 1, 2, 21, 5, 13, 9, 72, z_df), "ERR_EMPTY_MAT: Q, W, and W_span", "edf_ws_ec"),
        ((Q, W, [], mu, h, g, 1, 2, 1, 2, 21, 5, 13, 9, 72, z_df), "ERR_EMPTY_MAT: Q, W, and W_span", "edf_ws_e"),
        ((Q, [[2], [0]], Ws, mu, h, g, 1, 2, 1, 2, 21, 5, 13, 9, 72, z_df), "ERR_DIM_MISMATCH: W cols", "edf_w_lt"),
        ((Q, [[2, 0, 1], [0, 1, 1]], Ws, mu, h, g, 1, 2, 1, 2, 21, 5, 13, 9, 72, z_df), "ERR_DIM_MISMATCH: W cols", "edf_w_gt"),
        ((Q, W, [[2], [0]], mu, h, g, 1, 2, 1, 2, 21, 5, 13, 9, 72, z_df), "ERR_DIM_MISMATCH: W_span cols", "edf_ws_lt"),
        ((Q, W, [[2, 0, 1], [0, 3, 1]], mu, h, g, 1, 2, 1, 2, 21, 5, 13, 9, 72, z_df), "ERR_DIM_MISMATCH: W_span cols", "edf_ws_gt"),
    ):
        r = _check_neg_err(edf, args, code, lbl, allow_guarded_lookup_or_div=True)
        if r is not None:
            return r

    # 3. quadratic_remainder_sq_bound
    qrb = ns["quadratic_remainder_sq_bound"]
    f_quad = lambda v: [v[0] * v[0], v[1]]
    J_zero = [[0, 0], [0, 1]]
    for er_val, exp, lbl in (
        (324, True, "qrb_eq"),
        (323, False, "qrb_lt"),
        (325, True, "qrb_gt"),
    ):
        r = _check_pos(qrb, (2, f_quad, J_zero, [0, 0], [3, 2], er_val), exp, lbl)
        if r is not None:
            return r

    # 4. pullback_steer
    pbs = ns["pullback_steer"]
    r = _check_pos(pbs, ([[2, 0], [0, 3]], [[1, 2]], [3], 2, [5, 7]), [17, 43], "pbs_ok")
    if r is not None:
        return r
    for args, code, lbl in (
        (([[]], [[1, 2]], [3], 2, [5, 7]), "ERR_EMPTY_MAT: M_pull and J", "pbs_mp_ec"),
        (([], [[1, 2]], [3], 2, [5, 7]), "ERR_EMPTY_MAT: M_pull and J", "pbs_mp_e"),
        (([[2, 0], [0, 3]], [[]], [3], 2, []), "ERR_EMPTY_MAT: M_pull and J", "pbs_j_ec"),
        (([[2, 0], [0, 3]], [], [], 2, [5, 7]), "ERR_EMPTY_MAT: M_pull and J", "pbs_j_e"),
        (([[2, 0]], [[1, 2]], [3], 2, [5, 7]), "ERR_DIM_MISMATCH: M_pull must be", "pbs_r_lt"),
        (([[2, 0], [0, 3], [0, 0]], [[1, 2]], [3], 2, [5, 7]), "ERR_DIM_MISMATCH: M_pull must be", "pbs_r_gt"),
        (([[2], [0]], [[1, 2]], [3], 2, [5, 7]), "ERR_DIM_MISMATCH: M_pull must be", "pbs_c_lt"),
        (([[2, 0, 1], [0, 3, 1]], [[1, 2]], [3], 2, [5, 7]), "ERR_DIM_MISMATCH: M_pull must be", "pbs_c_gt"),
    ):
        r = _check_neg_err(pbs, args, code, lbl, allow_guarded_lookup_or_div=True)
        if r is not None:
            return r

    # 5. taylor_steer_margin_cert
    tsm = ns["taylor_steer_margin_cert"]
    M_p = [[1, 0], [0, 1]]
    J_m = [[1, 0], [0, 1]]
    gw = [3, 4]
    for args, exp, lbl in (
        ((M_p, J_m, gw, 2, 2, 5, 50, 4), True, "tsm_eq"),
        ((M_p, J_m, gw, 2, 2, 5, 50, 5), False, "tsm_gt"),
        ((M_p, J_m, gw, 2, 2, 6, 50, 4), True, "tsm_lt"),
        ((M_p, J_m, gw, 2, 2, 5, 53, 3), False, "tsm_pos_m_fail"),
        ((M_p, J_m, gw, 2, 2, 5, 60, 4), False, "tsm_neg_m"),
        ((M_p, J_m, gw, 2, 2, 5, 55, 0), True, "tsm_m0"),
        ((M_p, J_m, gw, 0, 2, 5, 50, 0), False, "tsm_srem0"),
        ((M_p, J_m, gw, -2, 2, 5, 60, 4), False, "tsm_srem_neg"),
    ):
        r = _check_pos(tsm, args, exp, lbl)
        if r is not None:
            return r
    for args, code, lbl in (
        (([[]], J_m, gw, 2, 2, 5, 50, 4), "ERR_EMPTY_MAT: M_pull and J", "tsm_mp_ec"),
        (([], J_m, gw, 2, 2, 5, 50, 4), "ERR_EMPTY_MAT: M_pull and J", "tsm_mp_e"),
        ((M_p, [[]], gw, 2, 2, 5, 50, 4), "ERR_EMPTY_MAT: M_pull and J", "tsm_j_ec"),
        ((M_p, [], [], 2, 2, 5, 50, 4), "ERR_EMPTY_MAT: M_pull and J", "tsm_j_e"),
        (([[1, 0]], J_m, gw, 2, 2, 5, 50, 4), "ERR_DIM_MISMATCH: M_pull must be", "tsm_r_lt"),
        (([[1, 0], [0, 1], [0, 0]], J_m, gw, 2, 2, 5, 50, 4), "ERR_DIM_MISMATCH: M_pull must be", "tsm_r_gt"),
        (([[1], [0]], J_m, gw, 2, 2, 5, 50, 4), "ERR_DIM_MISMATCH: M_pull must be", "tsm_c_lt"),
        (([[1, 0, 0], [0, 1, 0]], J_m, gw, 2, 2, 5, 50, 4), "ERR_DIM_MISMATCH: M_pull must be", "tsm_c_gt"),
    ):
        r = _check_neg_err(tsm, args, code, lbl, allow_guarded_lookup_or_div=True)
        if r is not None:
            return r

    # 6. multislot_codebook_cardinality_bound
    mcb = ns["multislot_codebook_cardinality_bound"]
    for args, exp, lbl in (
        ((7, 3, 2, 3), 5**6, "mcb_nonzero"),
        ((0, 1, 2, 3), 1, "mcb_b0_q1"),
        ((5, 2, 0, 3), 1, "mcb_l0"),
        ((5, 2, 2, 0), 1, "mcb_k0"),
    ):
        r = _check_pos(mcb, args, exp, lbl)
        if r is not None:
            return r
    for bad_args, lbl in (
        ((-1, 2, 2, 3), "mcb_b_neg"),
        ((5, 0, 2, 3), "mcb_q0"),
        ((5, -2, 2, 3), "mcb_q_neg"),
        ((5, 2, -1, 3), "mcb_l_neg"),
        ((5, 2, 2, -1), "mcb_k_neg"),
    ):
        r = _check_neg_err(
            mcb, bad_args, "ERR_INVALID_CODEBOOK_PARAMS", lbl, allow_guarded_lookup_or_div=True
        )
        if r is not None:
            return r

    # 7. multislot_null_check
    mnc = ns["multislot_null_check"]
    for args, exp, lbl in (
        ((1, Q, 9, [[4, 5, 3], [1, 2, -3]]), True, "mnc_eq"),
        ((1, Q, 12, [[4, 5, 3], [1, 2, 2]]), True, "mnc_lt"),
        ((1, Q, 8, [[4, 5, 3], [1, 2, 0]]), False, "mnc_gt_slot0"),
        ((1, Q, 8, [[4, 5, 0], [1, 2, 3]]), False, "mnc_gt_slot1"),
        ((1, Q, 0, []), True, "mnc_empty_slots"),
    ):
        r = _check_pos(mnc, args, exp, lbl)
        if r is not None:
            return r
    for bad_q in ([[]], []):
        r = _check_neg_err(
            mnc, (1, bad_q, 9, []), "ERR_EMPTY_MAT: Q", "mnc_empty_q", allow_guarded_lookup_or_div=True
        )
        if r is not None:
            return r

    # 8. evaluate_multislot_mahalanobis
    emm = ns["evaluate_multislot_mahalanobis"]
    H_ms = [h, h]
    G_ms = [g, g]
    z_ms = [z_df, z_df]
    for args, exp, lbl in (
        ((Q, W, H_ms, G_ms, 1, 2, 2, [21, 21], 5, 13, 9, z_ms), ("PassPacket", [[4, 4], [4, 4]]), "emm_eq"),
        ((Q, W, H_ms, G_ms, 1, 2, 2, [19, 19], 5, 13, 12, z_ms), ("PassPacket", [[4, 4], [4, 4]]), "emm_lt"),
        ((Q, W, H_ms, G_ms, 1, 2, 2, [22, 21], 5, 13, 9, z_ms), ("HaltedSlot", 0), "emm_halt_s0_mah"),
        ((Q, W, H_ms, G_ms, 1, 2, 2, [21, 22], 5, 13, 9, z_ms), ("HaltedSlot", 1), "emm_halt_s1_mah"),
        ((Q, W, H_ms, G_ms, 1, 2, 2, [21, 21], 5, 13, 8, [[9, 8, 3], [9, 8, 0]]), ("HaltedSlot", 0), "emm_halt_s0_null"),
        ((Q, W, H_ms, G_ms, 1, 2, 2, [21, 21], 5, 13, 8, [[9, 8, 0], [9, 8, 3]]), ("HaltedSlot", 1), "emm_halt_s1_null"),
        ((Q, W, H_ms, G_ms, 1, 2, 2, [30, 30], 0, 0, 9, z_ms), ("PassPacket", [[4, 4], [4, 4]]), "emm_m0"),
        ((Q, W, H_ms, G_ms, 1, -2, 2, [39, 39], 5, 13, 9, z_ms), ("HaltedSlot", 0), "emm_neg_m_neg_s"),
        ((Q, W, H_ms, G_ms, 1, 2, -2, [21, 21], 5, 13, 9, z_ms), ("HaltedSlot", 0), "emm_qneg"),
    ):
        r = _check_pos(emm, args, exp, lbl)
        if r is not None:
            return r
    r = _check_pos(
        emm, (Q, W, [], [], 1, 2, 2, [], 5, 13, 9, []), ("PassPacket", []), "emm_ns0", allow_guarded_empty_index=True
    )
    if r is not None:
        return r
    r = _check_pos(
        emm,
        (Q, W, H_ms, G_ms, 1, 2, 0, [21, 21], 5, 13, 9, z_ms),
        ("HaltedSlot", 0),
        "emm_q0",
        allow_guarded_div_zero=True,
    )
    if r is not None:
        return r
    for args, code, lbl in (
        (([[]], W, H_ms, G_ms, 1, 2, 2, [21, 21], 5, 13, 9, [[9], [9]]), "ERR_EMPTY_MAT: Q and W", "emm_q_ec"),
        (([], W, H_ms, G_ms, 1, 2, 2, [21, 21], 5, 13, 9, [[], []]), "ERR_EMPTY_MAT: Q and W", "emm_q_e"),
        ((Q, [[]], H_ms, [[1], [1]], 1, 2, 2, [21, 21], 5, 13, 9, z_ms), "ERR_EMPTY_MAT: Q and W", "emm_w_ec"),
        ((Q, [], H_ms, [[], []], 1, 2, 2, [21, 21], 5, 13, 9, z_ms), "ERR_EMPTY_MAT: Q and W", "emm_w_e"),
        ((Q, [[2], [0]], H_ms, G_ms, 1, 2, 2, [21, 21], 5, 13, 9, z_ms), "ERR_DIM_MISMATCH: W cols", "emm_w_lt"),
        ((Q, [[2, 0, 1], [0, 1, 1]], H_ms, G_ms, 1, 2, 2, [21, 21], 5, 13, 9, z_ms), "ERR_DIM_MISMATCH: W cols", "emm_w_gt"),
        ((Q, W, [h], G_ms, 1, 2, 2, [21, 21], 5, 13, 9, z_ms), "ERR_SLOT_COUNT_MISMATCH", "emm_h_lt"),
        ((Q, W, [h, h, h], G_ms, 1, 2, 2, [21, 21], 5, 13, 9, z_ms), "ERR_SLOT_COUNT_MISMATCH", "emm_h_gt"),
        ((Q, W, H_ms, [g], 1, 2, 2, [21, 21], 5, 13, 9, z_ms), "ERR_SLOT_COUNT_MISMATCH", "emm_g_lt"),
        ((Q, W, H_ms, [g, g, g], 1, 2, 2, [21, 21], 5, 13, 9, z_ms), "ERR_SLOT_COUNT_MISMATCH", "emm_g_gt"),
        ((Q, W, [[1], [1]], G_ms, 1, 2, 2, [21, 21], 5, 13, 9, z_ms), "ERR_DIM_MISMATCH: H_slots/G_slots", "emm_hc_lt"),
        ((Q, W, [[1, 2, 3], [1, 2, 3]], G_ms, 1, 2, 2, [21, 21], 5, 13, 9, z_ms), "ERR_DIM_MISMATCH: H_slots/G_slots", "emm_hc_gt"),
        ((Q, W, H_ms, [[1], [1]], 1, 2, 2, [21, 21], 5, 13, 9, z_ms), "ERR_DIM_MISMATCH: H_slots/G_slots", "emm_gc_lt"),
        ((Q, W, H_ms, [[1, 2, 3], [1, 2, 3]], 1, 2, 2, [21, 21], 5, 13, 9, z_ms), "ERR_DIM_MISMATCH: H_slots/G_slots", "emm_gc_gt"),
    ):
        r = _check_neg_err(emm, args, code, lbl, allow_guarded_lookup_or_div=True)
        if r is not None:
            return r

    return None


_RFC8032_TV1_SEED = bytes.fromhex(
    "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"
)
_RFC8032_TV1_PUBKEY = bytes.fromhex(
    "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
)
_RFC8032_ALT_SEED = b"\x55" * 32
_ED25519_IDENTITY_TORSION = b"\x01" + (b"\x00" * 31)


def _pack_pcr2_frame(
    header_struct: struct.Struct,
    *,
    magic: bytes = b"PLATPCR2",
    version: int = 2,
    mode: int = 0,
    overall_decision: int = 0,
    auth_flags: int = 0,
    reserved: int = 0,
    halted_slot: int = 0xFFFFFFFF,
    d2: int = 2,
    k: int = 2,
    n_slots: int = 1,
    header_payload_len: int | None = None,
    epoch_id: int = 10,
    weights_sha256: bytes = b"\xaa" * 32,
    producer_pubkey: bytes = b"\x00" * 32,
    ed25519_sig: bytes = b"\x00" * 64,
    payload: bytes = b"\x00\x02\x04\x02\x04",
    tamper_sha: bool = False,
) -> bytes:
    plen = len(payload) if header_payload_len is None else header_payload_len
    hdr = header_struct.pack(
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
        plen,
        epoch_id,
        weights_sha256,
        producer_pubkey,
        ed25519_sig,
    )
    body = hdr + payload
    sha = hashlib.sha256(body).digest()
    if tamper_sha:
        sha = bytes([sha[0] ^ 0xFF]) + sha[1:]
    return body + sha


def _build_receipt_codec_fixtures() -> dict[str, Any]:
    """Prebuild reusable signed/unsigned `PLATPCR2` test frames once before mutation loop."""
    pkgs = _load_platonic_package_in_memory()
    rc = pkgs["receipt_codec.py"].__dict__
    hs = rc["_PCR2_HEADER_STRUCT"]
    alt_pk = rc["ed25519_pubkey_from_seed_py"](_RFC8032_ALT_SEED)

    w_bytes = rc["encode_weights_pcrw"](
        Q=[[1, 0], [0, 1], [0, 0]],
        W=[[2, 0], [0, 1]],
        W_span=[[2, 0], [0, 3]],
        mu_span=[6, 6],
        h=[3, 2],
        g=[2, 1],
        s=1,
        s_mah=2,
        s_span=1,
        q=2,
        tau=21,
        eps_mah_sq=5,
        eps_iso_sq=13,
        eps_null_sq=9,
        eps_span_sq=72,
    )
    w_dict = rc["decode_weights_pcrw"](w_bytes)
    w_rspan0_bytes = rc["encode_weights_pcrw"](
        Q=[[1, 0], [0, 1], [0, 0]],
        W=[[2, 0], [0, 1]],
        W_span=[],
        mu_span=None,
        h=[3, 2],
        g=[2, 1],
        s=1,
        s_mah=2,
        s_span=0,
        q=2,
        tau=21,
        eps_mah_sq=5,
        eps_iso_sq=13,
        eps_null_sq=9,
        eps_span_sq=0,
    )
    w_rspan0_dict = rc["decode_weights_pcrw"](w_rspan0_bytes)

    signed_single = rc["mint_single_slot_receipt_pcr_v2"](
        w_bytes, [9, 8, 3], signing_seed=_RFC8032_TV1_SEED, epoch_id=10
    )
    unsigned_single = rc["mint_single_slot_receipt_pcr_v2"](
        w_bytes, [9, 8, 3], signing_seed=None, epoch_id=10
    )
    unsigned_multi_halt = rc["mint_multislot_receipt_pcr_v2"](
        w_bytes, [[9, 8, 99], [9, 8, 3]], signing_seed=None, epoch_id=12
    )
    unsigned_multi_pass = rc["mint_multislot_receipt_pcr_v2"](
        w_bytes, [[9, 8, 3], [9, 8, 3]], signing_seed=None, epoch_id=12
    )

    def _unsigned_custom(
        *,
        d2: int = 3,
        k: int = 2,
        n_slots: int = 1,
        mode: int = 0,
        overall_decision: int = 0,
        halted_slot: int = 0xFFFFFFFF,
        epoch_id: int = 10,
        weights_sha256: bytes | None = None,
        payload: bytes,
    ) -> bytes:
        wsha = w_dict["file_sha256"] if weights_sha256 is None else weights_sha256
        return _pack_pcr2_frame(
            hs,
            mode=mode,
            overall_decision=overall_decision,
            auth_flags=0,
            halted_slot=halted_slot,
            d2=d2,
            k=k,
            n_slots=n_slots,
            epoch_id=epoch_id,
            weights_sha256=wsha,
            payload=payload,
        )

    valid_min_payload_3_2 = b"\x00" + b"\x02\x04\x06" + b"\x08\x08"
    trailing_payload_3_2 = valid_min_payload_3_2 + b"\x00"
    short_z_payload = b"\x00\x02"  # rem_body=1 < z_cnt=3
    short_code_payload_d1_k3 = b"\x00\x02\x04"  # d2=1, k=3 -> z_cnt=1<=2, code_cnt=3>2
    short_sum_payload_d2_k2 = b"\x00\x02\x04\x06"  # d2=2, k=2 -> z_cnt=2<=3, code_cnt=2<=3, sum=4>3

    return {
        "hs": hs,
        "alt_pk": alt_pk,
        "w_dict": w_dict,
        "w_rspan0_dict": w_rspan0_dict,
        "signed_single": signed_single,
        "unsigned_single": unsigned_single,
        "unsigned_single_dec3": _pack_pcr2_frame(
            hs, mode=0, overall_decision=3, auth_flags=0, halted_slot=0, d2=1, k=1, n_slots=1, payload=b"\x03\x02\x00"
        ),
        "unsigned_multi_halt": unsigned_multi_halt,
        "unsigned_multi_pass": unsigned_multi_pass,
        "unsigned_trailing": _unsigned_custom(payload=trailing_payload_3_2),
        "unsigned_bad_wsha": _unsigned_custom(weights_sha256=b"\xbb" * 32, payload=valid_min_payload_3_2),
        "unsigned_d2_lt": _unsigned_custom(d2=2, k=2, payload=b"\x00\x02\x04\x08\x08"),
        "unsigned_d2_gt": _unsigned_custom(d2=4, k=2, payload=b"\x00\x02\x04\x06\x08\x08\x08"),
        "unsigned_k_lt": _unsigned_custom(d2=3, k=1, payload=b"\x00\x02\x04\x06\x08"),
        "unsigned_k_gt": _unsigned_custom(d2=3, k=3, payload=b"\x00\x02\x04\x06\x08\x08\x08"),
        "unsigned_ns_over": _unsigned_custom(
            d2=1, k=1, n_slots=4097, mode=1, overall_decision=0, payload=b"\x00" * (4097 * 3)
        ),
        "unsigned_ns_exact_max": _pack_pcr2_frame(
            hs,
            mode=1,
            overall_decision=0,
            auth_flags=0,
            d2=1,
            k=1,
            n_slots=4096,
            payload=b"\x00" * (4096 * 3),
        ),
        "unsigned_sd_end_gt_body": _pack_pcr2_frame(
            hs, mode=1, overall_decision=0, auth_flags=0, d2=1, k=1, n_slots=4, payload=b"\x00\x00"
        ),
        "unsigned_z_gt_rem": _pack_pcr2_frame(
            hs, mode=0, overall_decision=0, auth_flags=0, d2=3, k=2, n_slots=1, payload=short_z_payload
        ),
        "unsigned_c_gt_rem": _pack_pcr2_frame(
            hs, mode=0, overall_decision=0, auth_flags=0, d2=1, k=3, n_slots=1, payload=short_code_payload_d1_k3
        ),
        "unsigned_sum_gt_rem": _pack_pcr2_frame(
            hs, mode=0, overall_decision=0, auth_flags=0, d2=2, k=2, n_slots=1, payload=short_sum_payload_d2_k2
        ),
        "unsigned_bad_slot_tag_4": _pack_pcr2_frame(
            hs, mode=0, overall_decision=0, auth_flags=0, d2=1, k=1, n_slots=1, payload=b"\x04\x02\x02"
        ),
        "unsigned_bad_slot_tag_254": _pack_pcr2_frame(
            hs, mode=0, overall_decision=0, auth_flags=0, d2=1, k=1, n_slots=1, payload=b"\xfe\x02\x02"
        ),
        # Deterministic varint boundary vectors:
        # - `epoch_id=65248`: sha[:3] == 66 80 00 (`z0` ends at `body_end + 1`, `code0` hits noncanonical `\x80\x00`)
        # - `epoch_id=32601`: sha[:2] == 80 00 (`z0` ends at exact `body_end`, `code0` hits noncanonical `\x80\x00`)
        "unsigned_z_spill_sha": _pack_pcr2_frame(
            hs,
            mode=0,
            overall_decision=0,
            auth_flags=0,
            d2=1,
            k=1,
            n_slots=1,
            epoch_id=65248,
            payload=b"\x00\x81\x81",
        ),
        "unsigned_z_exact_end_noncanon": _pack_pcr2_frame(
            hs,
            mode=0,
            overall_decision=0,
            auth_flags=0,
            d2=1,
            k=1,
            n_slots=1,
            epoch_id=32601,
            payload=b"\x00\x81\x01",
        ),
        "unsigned_c_spill_sha": _pack_pcr2_frame(
            hs, mode=0, overall_decision=0, auth_flags=0, d2=1, k=1, n_slots=1, payload=b"\x00\x02\x81"
        ),
        "ez64_max": rc["encode_zigzag_leb128_i64"](rc["_I64_MAX"]),
        "ez64_min": rc["encode_zigzag_leb128_i64"](rc["_I64_MIN"]),
        "ez64_mid": rc["encode_zigzag_leb128_i64"](-12345),
        "ez128_max": rc["encode_zigzag_leb128_i128"](rc["_I128_MAX"]),
        "ez128_min": rc["encode_zigzag_leb128_i128"](rc["_I128_MIN"]),
        "ez128_hi1": rc["encode_zigzag_leb128_i128"](1 << 126),
        "ez128_mid": rc["encode_zigzag_leb128_i128"](-(10**25)),
    }


_RC_FIXTURES: dict[str, Any] | None = None


def _get_rc_fixtures() -> dict[str, Any]:
    global _RC_FIXTURES
    if _RC_FIXTURES is None:
        _RC_FIXTURES = _build_receipt_codec_fixtures()
    return _RC_FIXTURES


def _oracle_receipt_codec(ns: dict[str, Any]) -> str | None:
    fx = _get_rc_fixtures()
    i64_min = ns["_I64_MIN"]
    i64_max = ns["_I64_MAX"]
    i128_min = ns["_I128_MIN"]
    i128_max = ns["_I128_MAX"]
    u64_max = ns["_U64_MAX"]

    # 1. _require_int
    req_i = ns["_require_int"]
    r = _check_pos(req_i, (42, "x"), 42, "req_i_ok")
    if r is not None:
        return r
    for bad_v, lbl in ((True, "req_i_bool"), ("42", "req_i_str")):
        r = _check_neg_err(req_i, (bad_v, "x"), "ERR_INVALID_INT_x", lbl)
        if r is not None:
            return r

    # 2. _require_i64
    req_64 = ns["_require_i64"]
    for v, lbl in ((0, "i64_0"), (i64_min, "i64_min"), (i64_max, "i64_max")):
        r = _check_pos(req_64, (v, "v"), v, lbl)
        if r is not None:
            return r
    for bad_v, lbl in ((i64_min - 1, "i64_under"), (i64_max + 1, "i64_over")):
        r = _check_neg_err(req_64, (bad_v, "v"), "ERR_I64_RANGE_v", lbl)
        if r is not None:
            return r

    # 3. _require_i128
    req_128 = ns["_require_i128"]
    for v, lbl in ((0, "i128_0"), (i128_min, "i128_min"), (i128_max, "i128_max")):
        r = _check_pos(req_128, (v, "v"), v, lbl)
        if r is not None:
            return r
    for bad_v, lbl in ((i128_min - 1, "i128_under"), (i128_max + 1, "i128_over")):
        r = _check_neg_err(req_128, (bad_v, "v"), "ERR_I128_RANGE_v", lbl)
        if r is not None:
            return r

    # 4. _chk_i128
    chk_128 = ns["_chk_i128"]
    for v, lbl in ((0, "chk_0"), (i128_min, "chk_min"), (i128_max, "chk_max")):
        r = _check_pos(chk_128, (v,), v, lbl)
        if r is not None:
            return r
    for bad_v, lbl in ((i128_min - 1, "chk_under"), (i128_max + 1, "chk_over")):
        r = _check_neg_err(chk_128, (bad_v,), "ERR_ARITHMETIC_OVERFLOW", lbl)
        if r is not None:
            return r

    # 5. _require_u64
    req_u64 = ns["_require_u64"]
    for v, lbl in ((0, "u64_0"), (7, "u64_7"), (u64_max, "u64_max")):
        r = _check_pos(req_u64, (v, "u"), v, lbl)
        if r is not None:
            return r
    for bad_v, lbl in ((-1, "u64_neg"), (u64_max + 1, "u64_over")):
        r = _check_neg_err(req_u64, (bad_v, "u"), "ERR_U64_RANGE_u", lbl)
        if r is not None:
            return r

    # 6. _unpack_i128_le
    unp = ns["_unpack_i128_le"]
    buf32 = memoryview(
        (12345).to_bytes(16, "little", signed=True) + (-6789).to_bytes(16, "little", signed=True)
    )
    r = _check_pos(unp, (buf32, 0), 12345, "unp_0")
    if r is not None:
        return r
    r = _check_pos(unp, (buf32, 16), -6789, "unp_16_exact_end")
    if r is not None:
        return r
    r = _check_neg_err(unp, (buf32, 17), "ERR_TRUNCATED_I128", "unp_trunc")
    if r is not None:
        return r

    # 7. expected_pcr_payload_len
    ep_len = ns["expected_pcr_payload_len"]
    r = _check_pos(ep_len, (3, 5, 2), 2 + 2 * 3 * 8 + 2 * 5 * 16, "ep_len_ok")
    if r is not None:
        return r

    # 8. _two_term_sqrt_free_exact
    tt_ex = ns["_two_term_sqrt_free_exact"]
    for args, exp, lbl in (
        ((4, 9, 5), True, "ttex_eq"),
        ((5, 9, 5), False, "ttex_gt"),
        ((4, 9, 6), True, "ttex_lt"),
        ((9, 9, 5), False, "ttex_cross"),
        ((0, 26, 5), False, "ttex_sum_gt"),
        ((0, 25, 5), True, "ttex_sum_eq"),
        ((0, 0, 0), True, "ttex_zero"),
        ((-1, 4, 5), False, "ttex_xneg"),
        ((4, -1, 5), False, "ttex_yneg"),
        ((4, 9, -5), False, "ttex_mneg"),
        ((-1, -1, -5), False, "ttex_all_neg"),
    ):
        r = _check_pos(tt_ex, args, exp, lbl)
        if r is not None:
            return r

    # 9. _replay_head_checked_i128
    rep_h = ns["_replay_head_checked_i128"]
    wd = fx["w_dict"]
    # Run all-nonzero `z` & all-nonzero `res_i` first so `res_i * res_i -> res_i // res_i` mismatches cleanly before any `res_i == 0`
    wd_nz_res = dict(wd, s=2, eps_null_sq=500)
    wd0_ovf_guard = dict(wd, r_span=0, W_span=[], s_span=2, mu_span_heads=[[i128_min, 0]])
    wd_g2 = dict(
        wd,
        r=1,
        W=[[1, 0]],
        G_slots=[[2]],
        H_slots=[[3, 2]],
        s_mah=1,
        tau_slots=[21],
        eps_mah_sq=9,
        eps_iso_sq=5,
    )
    for w_in, z_in, exp, lbl in (
        (wd_nz_res, [5, 4, 3], (2, [0, 0]), "reph_nz_res_rej"),
        (wd0_ovf_guard, [9, 8, 3], (0, [4, 4]), "reph_rspan0_guard"),
        (wd, [9, 8, 3], (0, [4, 4]), "reph_pass_eq"),
        (dict(wd, eps_span_sq=73), [9, 8, 3], (0, [4, 4]), "reph_span_lt"),
        (dict(wd, tau_slots=[19]), [9, 8, 3], (0, [4, 4]), "reph_pass_lt"),
        (dict(wd, tau_slots=[22]), [9, 8, 3], (1, [0, 0]), "reph_abstain_mah"),
        (wd_g2, [9, 8, 3], (1, [0, 0]), "reph_g2_abstain"),
        (dict(wd, tau_slots=[30], eps_mah_sq=0, eps_iso_sq=0), [9, 8, 3], (0, [4, 4]), "reph_m0"),
        (dict(wd, s_mah=-2, tau_slots=[39]), [9, 8, 3], (1, [0, 0]), "reph_neg_m_neg_s"),
        (dict(wd, q=-2), [9, 8, 3], (1, [0, 0]), "reph_q_neg"),
        (dict(wd, eps_null_sq=8), [9, 8, 3], (2, [0, 0]), "reph_rej_null"),
        (dict(wd, eps_span_sq=71), [9, 8, 3], (3, [0, 0]), "reph_rej_span"),
        (dict(wd, s=2, eps_null_sq=2000), [9, 8, 3], (0, [4, 4]), "reph_s2"),
    ):
        r = _check_pos(rep_h, (w_in, 0, z_in), exp, lbl)
        if r is not None:
            return r
    r = _check_pos(
        rep_h, (dict(wd, q=0), 0, [9, 8, 3]), (1, [0, 0]), "reph_q0", allow_guarded_div_zero=True
    )
    if r is not None:
        return r

    # Asymmetric +2^127 (`_I128_MAX + 1`) overflow vectors isolating `term1`, `term2`, and `wl`
    wd_term1_ovf = {
        "d2": 2,
        "k": 2,
        "r": 1,
        "r_span": 0,
        "s": 1 << 24,
        "s_mah": 1,
        "s_span": 0,
        "q": 1,
        "eps_mah_sq": 0,
        "eps_iso_sq": 0,
        "eps_null_sq": 1 << 126,
        "eps_span_sq": 0,
        "Q": [[1 << 23, 0], [0, 1 << 23]],
        "W": [[1, 0]],
        "W_span": [],
        "mu_span_heads": [],
        "H_slots": [[1, 1]],
        "G_slots": [[1]],
        "tau_slots": [0],
    }
    r = _check_neg_err(
        rep_h, (wd_term1_ovf, 0, [1 << 15, 1 << 15]), "ERR_ARITHMETIC_OVERFLOW", "reph_term1_ovf"
    )
    if r is not None:
        return r

    z_t2_base = 1 << 59
    wd_term2_ovf = {
        "d2": 8,
        "k": 4,
        "r": 1,
        "r_span": 0,
        "s": 2,
        "s_mah": 1,
        "s_span": 0,
        "q": 1,
        "eps_mah_sq": 0,
        "eps_iso_sq": 0,
        "eps_null_sq": 1024,
        "eps_span_sq": 0,
        "Q": [
            [2, 0, 0, 0],
            [2, 0, 0, 0],
            [0, 2, 0, 0],
            [0, 2, 0, 0],
            [0, 0, 2, 0],
            [0, 0, 2, 0],
            [0, 0, 0, 2],
            [0, 0, 0, 2],
        ],
        "W": [[1, 0, 0, 0]],
        "W_span": [],
        "mu_span_heads": [],
        "H_slots": [[1, 1, 1, 1]],
        "G_slots": [[1]],
        "tau_slots": [0],
    }
    z_t2 = [
        z_t2_base + 1,
        z_t2_base - 1,
        z_t2_base + 1,
        z_t2_base - 1,
        z_t2_base + 1,
        z_t2_base - 1,
        z_t2_base + 1,
        z_t2_base - 1,
    ]
    r = _check_neg_err(rep_h, (wd_term2_ovf, 0, z_t2), "ERR_ARITHMETIC_OVERFLOW", "reph_term2_ovf")
    if r is not None:
        return r

    wd_wl_ovf = {
        "d2": 3,
        "k": 3,
        "r": 1,
        "r_span": 1,
        "s": 1,
        "s_mah": 1,
        "s_span": 1,
        "q": 1,
        "eps_mah_sq": 0,
        "eps_iso_sq": 0,
        "eps_null_sq": 100,
        "eps_span_sq": 100,
        "Q": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
        "W": [[1, 0, 0]],
        "W_span": [[1, 1, -2]],
        "mu_span_heads": [[2 - (1 << 126), 2 - (1 << 126), 2 - (1 << 126)]],
        "H_slots": [[1, 1, 1]],
        "G_slots": [[1]],
        "tau_slots": [0],
    }
    r = _check_neg_err(rep_h, (wd_wl_ovf, 0, [1, 1, 1]), "ERR_ARITHMETIC_OVERFLOW", "reph_wl_ovf")
    if r is not None:
        return r

    # 10. is_small_order_pubkey_py
    iso_pk = ns["is_small_order_pubkey_py"]
    for arg, exp, lbl in (
        (_ED25519_IDENTITY_TORSION, True, "torsion_id"),
        (_RFC8032_TV1_PUBKEY, False, "torsion_valid"),
        ("not_bytes", False, "torsion_nonbytes"),
    ):
        r = _check_pos(iso_pk, (arg,), exp, lbl)
        if r is not None:
            return r

    # 11. decode_zigzag_leb128_i64
    dz64 = ns["decode_zigzag_leb128_i64"]
    padded64 = b"\xff\xff" + fx["ez64_mid"] + b"\x00"
    for args, exp, lbl in (
        (b"\x00", (0, 1), "dz64_0"),
        (b"\x01", (-1, 1), "dz64_n1"),
        (b"\x7f", (-64, 1), "dz64_n64"),
        ((b"\xaa\x00\x04", 2), (2, 3), "dz64_off2_1b"),
        (fx["ez64_mid"], (-12345, len(fx["ez64_mid"])), "dz64_mid"),
        ((padded64, 2), (-12345, 2 + len(fx["ez64_mid"])), "dz64_mid_off2"),
        (fx["ez64_max"], (i64_max, 10), "dz64_max"),
        (fx["ez64_min"], (i64_min, 10), "dz64_min"),
    ):
        call_args = args if isinstance(args, tuple) else (args, 0)
        r = _check_pos(dz64, call_args, exp, lbl)
        if r is not None:
            return r
    for bad_args, code, lbl in (
        ((b"\x02", -1), "ERR_PCR2_TRUNCATED_VARINT", "dz64_neg_off"),
        ((b"\x02", 1), "ERR_PCR2_TRUNCATED_VARINT", "dz64_eq_n"),
        ((b"\x02", 2), "ERR_PCR2_TRUNCATED_VARINT", "dz64_gt_n"),
        ((b"\x80", 0), "ERR_PCR2_TRUNCATED_VARINT", "dz64_trunc_mb"),
        ((b"\x80\x81", 0), "ERR_PCR2_TRUNCATED_VARINT", "dz64_trunc_mb2"),
        ((b"\x80\x00", 0), "ERR_PCR2_NONCANONICAL_VARINT", "dz64_overlong2"),
        ((b"\x80\x80\x00", 0), "ERR_PCR2_NONCANONICAL_VARINT", "dz64_overlong3"),
        ((b"\x80" * 9 + b"\x00", 0), "ERR_PCR2_NONCANONICAL_VARINT", "dz64_overlong10"),
        ((b"\x80" * 10, 0), "ERR_PCR2_VARINT_OVERFLOW_LEN", "dz64_ovf_len10"),
        ((b"\x80" * 9 + b"\x02", 0), "ERR_PCR2_VARINT_OVERFLOW_BITS", "dz64_ovf_bits10"),
    ):
        r = _check_neg_err(dz64, bad_args, code, lbl, allow_guarded_lookup_or_div=True)
        if r is not None:
            return r

    # 12. decode_zigzag_leb128_i128
    dz128 = ns["decode_zigzag_leb128_i128"]
    padded128 = b"\xff\xff" + fx["ez128_mid"] + b"\x00"
    for args, exp, lbl in (
        ((b"\x00", 0), (0, 1), "dz128_0"),
        ((b"\x01", 0), (-1, 1), "dz128_n1"),
        ((b"\x7f", 0), (-64, 1), "dz128_n64"),
        ((b"\xaa\x00\x04", 2), (2, 3), "dz128_off2_1b"),
        ((fx["ez128_mid"], 0), (-(10**25), len(fx["ez128_mid"])), "dz128_mid"),
        ((padded128, 2), (-(10**25), 2 + len(fx["ez128_mid"])), "dz128_mid_off2"),
        ((fx["ez128_hi1"], 0), (1 << 126, 19), "dz128_hi1"),
        ((fx["ez128_max"], 0), (i128_max, 19), "dz128_max"),
        ((fx["ez128_min"], 0), (i128_min, 19), "dz128_min"),
    ):
        r = _check_pos(dz128, args, exp, lbl)
        if r is not None:
            return r
    for bad_args, code, lbl in (
        ((b"\x02", -1), "ERR_PCR2_TRUNCATED_VARINT", "dz128_neg_off"),
        ((b"\x02", 1), "ERR_PCR2_TRUNCATED_VARINT", "dz128_eq_n"),
        ((b"\x02", 2), "ERR_PCR2_TRUNCATED_VARINT", "dz128_gt_n"),
        ((b"\x80", 0), "ERR_PCR2_TRUNCATED_VARINT", "dz128_trunc_mb"),
        ((b"\x80\x81", 0), "ERR_PCR2_TRUNCATED_VARINT", "dz128_trunc_mb2"),
        ((b"\x80\x00", 0), "ERR_PCR2_NONCANONICAL_VARINT", "dz128_overlong2"),
        ((b"\x80\x80\x00", 0), "ERR_PCR2_NONCANONICAL_VARINT", "dz128_overlong3"),
        ((b"\x80" * 18 + b"\x00", 0), "ERR_PCR2_NONCANONICAL_VARINT", "dz128_overlong19"),
        ((b"\x80" * 19, 0), "ERR_PCR2_VARINT128_OVERFLOW_LEN", "dz128_ovf_len19"),
        ((b"\x80" * 18 + b"\x04", 0), "ERR_PCR2_VARINT128_OVERFLOW_BITS", "dz128_ovf_bits19"),
    ):
        r = _check_neg_err(dz128, bad_args, code, lbl, allow_guarded_lookup_or_div=True)
        if r is not None:
            return r

    # 13. decode_receipt_pcr_v2
    dec_v2 = ns["decode_receipt_pcr_v2"]
    hs = fx["hs"]
    try:
        d_s = dec_v2(
            fx["signed_single"],
            pubkey=_RFC8032_TV1_PUBKEY,
            min_epoch=10,
            expected_weights=fx["w_dict"],
        )
        d_u = dec_v2(fx["unsigned_single"], min_epoch=9, expected_weights=fx["w_dict"])
        d_u3 = dec_v2(fx["unsigned_single_dec3"])
        d_mh = dec_v2(fx["unsigned_multi_halt"], min_epoch=12)
        d_mp = dec_v2(fx["unsigned_multi_pass"], min_epoch=12)
        d_max_ns = dec_v2(fx["unsigned_ns_exact_max"])
    except ValueError as exc:
        return f"UNEXPECTED_VALUE_ERROR:dec_v2_pos:{exc}"

    if (
        d_s["ed25519_verified"] is not True
        or d_s["z2_slots"] != [[9, 8, 3]]
        or d_s["claimed_codes"] != [[4, 4]]
        or d_u["epoch_id"] != 10
        or d_u["ed25519_verified"] is not False
        or d_u3["overall_decision"] != 3
        or d_u3["slot_decisions"] != [3]
        or d_mh["slot_decisions"] != [2, 0xFF]
        or d_mh["z2_slots"] != [[9, 8, 99], [9, 8, 3]]
        or d_mp["claimed_codes"] != [[4, 4], [4, 4]]
        or d_max_ns["n_slots"] != 4096
    ):
        return "OUTPUT_MISMATCH:dec_v2_fields"

    # Directly exercise `decode_receipt_pcr_v2`'s own `len(buf) > MAX_STREAM_FRAME_BYTES` guard
    orig_max_fb = ns["MAX_STREAM_FRAME_BYTES"]
    orig_read_bp = ns["_read_bytes_or_path"]
    try:
        ns["_read_bytes_or_path"] = lambda s, _lbl, **_kw: bytes(s)
        ns["MAX_STREAM_FRAME_BYTES"] = len(fx["unsigned_single"])
        try:
            _ = dec_v2(fx["unsigned_single"])
        except ValueError as exc:
            return f"UNEXPECTED_VALUE_ERROR:dec_v2_exact_max_fb:{exc}"
        ns["MAX_STREAM_FRAME_BYTES"] = len(fx["unsigned_single"]) - 1
        r = _check_neg_err(
            dec_v2, (fx["unsigned_single"],), "ERR_PCR2_FRAME_TOO_LARGE", "dec_v2_too_large"
        )
        if r is not None:
            return r
    finally:
        ns["MAX_STREAM_FRAME_BYTES"] = orig_max_fb
        ns["_read_bytes_or_path"] = orig_read_bp

    # Exact min_len = 208 (`d2=0` hits `ERR_PCR2_ZERO_DIM`, proving `len == min_len` passed `len < min_len`!)
    frame_208 = _pack_pcr2_frame(hs, d2=0, k=1, n_slots=1, payload=b"")
    bad_sig_single = bytearray(fx["signed_single"])
    bad_sig_single[140] ^= 0x01
    bad_sig_body = bytes(bad_sig_single[:-32])
    bad_sig_frame = bad_sig_body + hashlib.sha256(bad_sig_body).digest()

    torsion_signed_hdr = _pack_pcr2_frame(
        hs,
        auth_flags=1,
        d2=1,
        k=1,
        n_slots=1,
        producer_pubkey=_ED25519_IDENTITY_TORSION,
        ed25519_sig=b"\x11" * 64,
        payload=b"\x00\x02\x02",
    )

    neg_cases: tuple[tuple[tuple[Any, ...], dict[str, Any], str, str], ...] = (
        ((b"PLATPCR2" + b"\x00" * 199,), {}, "ERR_PCR2_TRUNCATED_HEADER", "v2_trunc_207"),
        ((frame_208,), {}, "ERR_PCR2_ZERO_DIM", "v2_len_208_zero_d2"),
        ((_pack_pcr2_frame(hs, magic=b"PLATPCR1"),), {}, "ERR_PCR2_BAD_MAGIC", "v2_magic_lt"),
        ((_pack_pcr2_frame(hs, magic=b"PLATPCR9"),), {}, "ERR_PCR2_BAD_MAGIC", "v2_magic_gt"),
        ((_pack_pcr2_frame(hs, version=1),), {}, "ERR_PCR2_UNSUPPORTED_VERSION", "v2_ver_1"),
        ((_pack_pcr2_frame(hs, version=3),), {}, "ERR_PCR2_UNSUPPORTED_VERSION", "v2_ver_3"),
        ((_pack_pcr2_frame(hs, reserved=1),), {}, "ERR_PCR2_NONZERO_RESERVED", "v2_res_1"),
        ((_pack_pcr2_frame(hs, auth_flags=2),), {}, "ERR_PCR2_INVALID_AUTH_FLAGS", "v2_af_2"),
        ((_pack_pcr2_frame(hs, d2=1, k=0, n_slots=1),), {}, "ERR_PCR2_ZERO_DIM", "v2_zero_k"),
        ((_pack_pcr2_frame(hs, d2=1, k=1, n_slots=0),), {}, "ERR_PCR2_ZERO_DIM", "v2_zero_ns"),
        ((_pack_pcr2_frame(hs, mode=2),), {}, "ERR_PCR2_INVALID_MODE", "v2_mode_2"),
        ((_pack_pcr2_frame(hs, mode=0, n_slots=2),), {}, "ERR_PCR2_SINGLE_SLOT_COUNT", "v2_ss_ns2"),
        ((fx["unsigned_single"] + b"\x00",), {}, "ERR_PCR2_EXACT_LEN_MISMATCH", "v2_len_gt"),
        (
            (_pack_pcr2_frame(hs, header_payload_len=6, payload=b"\x00\x02\x04\x02\x04"),),
            {},
            "ERR_PCR2_EXACT_LEN_MISMATCH",
            "v2_len_lt",
        ),
        ((_pack_pcr2_frame(hs, tamper_sha=True),), {}, "ERR_PCR2_SHA256_MISMATCH", "v2_bad_sha"),
        ((_pack_pcr2_frame(hs, mode=0, overall_decision=4),), {}, "ERR_PCR2_INVALID_DECISION_TAG", "v2_dec_4"),
        (
            (_pack_pcr2_frame(hs, mode=1, overall_decision=2, n_slots=2, payload=b"\x00\x00\x02\x04\x02\x04"),),
            {},
            "ERR_PCR2_INVALID_MULTI_TAG",
            "v2_multi_2",
        ),
        (
            (_pack_pcr2_frame(hs, mode=1, overall_decision=4, n_slots=2, payload=b"\x00\x00\x02\x04\x02\x04"),),
            {},
            "ERR_PCR2_INVALID_MULTI_TAG",
            "v2_multi_4",
        ),
        ((fx["unsigned_single"],), {"min_epoch": 11}, "ERR_PCR2_STALE_EPOCH", "v2_stale_ep"),
        (
            (_pack_pcr2_frame(hs, auth_flags=0, producer_pubkey=b"\x01" + b"\x00" * 31),),
            {},
            "ERR_PCR2_UNSIGNED_NONZERO_AUTH",
            "v2_unsig_pk",
        ),
        (
            (_pack_pcr2_frame(hs, auth_flags=0, ed25519_sig=b"\x01" + b"\x00" * 63),),
            {},
            "ERR_PCR2_UNSIGNED_NONZERO_AUTH",
            "v2_unsig_sig",
        ),
        (
            (fx["unsigned_single"],),
            {"pubkey": _ED25519_IDENTITY_TORSION},
            "ERR_PCR2_SMALL_ORDER_PUBKEY",
            "v2_unsig_torsion_req",
        ),
        (
            (fx["unsigned_single"],),
            {"pubkey": _RFC8032_TV1_PUBKEY},
            "ERR_PCR2_MISSING_SIGNATURE",
            "v2_unsig_missing_sig",
        ),
        ((torsion_signed_hdr,), {}, "ERR_PCR2_SMALL_ORDER_PUBKEY", "v2_sig_torsion_prod"),
        (
            (fx["signed_single"],),
            {"pubkey": _ED25519_IDENTITY_TORSION},
            "ERR_PCR2_SMALL_ORDER_PUBKEY",
            "v2_sig_torsion_req",
        ),
        (
            (fx["signed_single"],),
            {"pubkey": fx["alt_pk"]},
            "ERR_PCR2_PUBKEY_MISMATCH",
            "v2_pk_mismatch",
        ),
        ((bad_sig_frame,), {}, "ERR_PCR2_ED25519_VERIFY_FAILED", "v2_bad_ed25519"),
        (
            (fx["unsigned_bad_wsha"],),
            {"expected_weights": fx["w_dict"]},
            "ERR_WEIGHTS_SHA256_MISMATCH",
            "v2_bad_wsha",
        ),
        (
            (fx["unsigned_d2_lt"],),
            {"expected_weights": fx["w_dict"]},
            "ERR_PCR2_DIM_MISMATCH",
            "v2_d2_lt",
        ),
        (
            (fx["unsigned_d2_gt"],),
            {"expected_weights": fx["w_dict"]},
            "ERR_PCR2_DIM_MISMATCH",
            "v2_d2_gt",
        ),
        (
            (fx["unsigned_k_lt"],),
            {"expected_weights": fx["w_dict"]},
            "ERR_PCR2_DIM_MISMATCH",
            "v2_k_lt",
        ),
        (
            (fx["unsigned_k_gt"],),
            {"expected_weights": fx["w_dict"]},
            "ERR_PCR2_DIM_MISMATCH",
            "v2_k_gt",
        ),
        ((fx["unsigned_ns_over"],), {}, "ERR_PCR2_DIM_MISMATCH", "v2_ns_over"),
        ((fx["unsigned_sd_end_gt_body"],), {}, "ERR_PCR2_TRUNCATED_PAYLOAD", "v2_sd_gt_body"),
        ((fx["unsigned_z_gt_rem"],), {}, "ERR_PCR2_TRUNCATED_PAYLOAD", "v2_z_gt_rem"),
        ((fx["unsigned_c_gt_rem"],), {}, "ERR_PCR2_TRUNCATED_PAYLOAD", "v2_c_gt_rem"),
        ((fx["unsigned_sum_gt_rem"],), {}, "ERR_PCR2_TRUNCATED_PAYLOAD", "v2_sum_gt_rem"),
        ((fx["unsigned_bad_slot_tag_4"],), {}, "ERR_PCR2_INVALID_SLOT_TAG", "v2_slot_tag_4"),
        ((fx["unsigned_bad_slot_tag_254"],), {}, "ERR_PCR2_INVALID_SLOT_TAG", "v2_slot_tag_254"),
        ((fx["unsigned_z_spill_sha"],), {}, "ERR_PCR2_VARINT_PAST_BODY", "v2_z_spill"),
        (
            (fx["unsigned_z_exact_end_noncanon"],),
            {},
            "ERR_PCR2_NONCANONICAL_VARINT",
            "v2_z_exact_end_noncanon",
        ),
        ((fx["unsigned_c_spill_sha"],), {}, "ERR_PCR2_VARINT_PAST_BODY", "v2_c_spill"),
        ((fx["unsigned_trailing"],), {}, "ERR_PCR2_PAYLOAD_TRAILING_BYTES", "v2_trailing"),
    )
    for args, kw, code, lbl in neg_cases:
        r = _check_neg_err(dec_v2, args, code, lbl, kwargs=kw, allow_guarded_lookup_or_div=True)
        if r is not None:
            return r

    return None


ORACLES_BY_MODULE: dict[str, Callable[[dict[str, Any]], str | None]] = {
    "firewall_cert.py": _oracle_firewall_cert,
    "mahalanobis_cert.py": _oracle_mahalanobis_cert,
    "dual_shift_cert.py": _oracle_dual_shift_cert,
    "receipt_codec.py": _oracle_receipt_codec,
}


def run_all_ast_mutations() -> dict[str, Any]:
    """Run the complete 5-operator AST mutation suite across all 4 core modules in memory."""
    t0 = time.perf_counter()
    _load_platonic_package_in_memory()
    _get_rc_fixtures()

    total_evaluated = 0
    total_left_out = 0
    total_killed = 0
    total_survivors = 0
    total_crashes = 0
    all_survivor_ids: list[str] = []
    all_crash_ids: list[str] = []
    by_operator: dict[str, dict[str, int]] = {
        op: {"evaluated": 0, "killed": 0, "survivors": 0, "invalid_crashes": 0}
        for op in ("RAISE_DEL", "CMP_ROR", "BINOP", "BOOLOP", "NOT_DEL")
    }
    by_module: dict[str, dict[str, Any]] = {}

    for mod_fname, target_fns in TARGET_FUNCTIONS_BY_MODULE.items():
        mod_path = PLATONIC_DIR / mod_fname
        src = mod_path.read_text(encoding="utf-8")
        oracle_fn = ORACLES_BY_MODULE[mod_fname]
        mod_res = evaluate_source_mutants_with_oracle(
            source_text=src,
            module_label=mod_fname,
            target_functions=target_fns,
            oracle_fn=oracle_fn,
            filename=str(mod_path),
        )
        total_evaluated += mod_res["evaluated"]
        total_left_out += mod_res["left_out"]
        total_killed += mod_res["killed"]
        total_survivors += mod_res["survivors"]
        total_crashes += mod_res["invalid_crashes"]
        all_survivor_ids.extend(mod_res["survivor_ids"])
        all_crash_ids.extend(mod_res["crash_ids"])
        by_module[mod_fname] = {
            "evaluated": mod_res["evaluated"],
            "left_out": mod_res["left_out"],
            "killed": mod_res["killed"],
            "survivors": mod_res["survivors"],
            "invalid_crashes": mod_res["invalid_crashes"],
            "target_functions": list(target_fns),
        }
        for op_name, op_stats in mod_res["by_operator"].items():
            agg = by_operator[op_name]
            agg["evaluated"] += op_stats["evaluated"]
            agg["killed"] += op_stats["killed"]
            agg["survivors"] += op_stats["survivors"]
            agg["invalid_crashes"] += op_stats["invalid_crashes"]

    assert_clean_bytecode_hygiene(REPO_ROOT)
    elapsed_sec = round(time.perf_counter() - t0, 4)

    return {
        "schema_version": "platonic_python_ast_mutation_v2",
        "evaluated": total_evaluated,
        "left_out": total_left_out,
        "killed": total_killed,
        "survivors": total_survivors,
        "invalid_crashes": total_crashes,
        "elapsed_sec": elapsed_sec,
        "by_operator": by_operator,
        "by_module": by_module,
        "survivor_ids": all_survivor_ids,
        "crash_ids": all_crash_ids,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run 5-operator AST mutation across core platonic verifier modules and require 0 survivors",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON report to stdout",
    )
    args = parser.parse_args(argv)
    if not args.check:
        parser.error("must pass --check")

    report = run_all_ast_mutations()
    ok = (
        report["evaluated"] >= 60
        and report["killed"] == report["evaluated"]
        and report["survivors"] == 0
        and report["invalid_crashes"] == 0
        and all(v["evaluated"] > 0 and v["survivors"] == 0 for v in report["by_operator"].values())
        and all(v["evaluated"] > 0 and v["survivors"] == 0 for v in report["by_module"].values())
    )

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        status_tag = "OK" if ok else "FAIL"
        print(
            f"[{status_tag}] mutate_python_ast --check: "
            f"{report['killed']}/{report['evaluated']} AST mutants killed "
            f"(survivors={report['survivors']}, invalid_crashes={report['invalid_crashes']}, "
            f"left_out={report['left_out']}, elapsed={report['elapsed_sec']:.2f}s)"
        )
        if report["survivor_ids"]:
            for sid in report["survivor_ids"]:
                print(f"  SURVIVOR: {sid}", file=sys.stderr)
        if report["crash_ids"]:
            for cid in report["crash_ids"]:
                print(f"  INVALID_CRASH: {cid}", file=sys.stderr)

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
