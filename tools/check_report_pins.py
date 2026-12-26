#!/usr/bin/env python3
"""Mechanical report-pinning, Lean identifier, and repository hygiene gate.

Stdlib-only validator enforcing:
1. Repository bytecode & symlink hygiene: walks the repository with
   ``os.walk(..., followlinks=True)`` and fails if any ``.pyc``/``.pyo`` file
   (case-insensitive) or any ``__pycache__`` directory (symlinked or real,
   including broken symlinks) exists.
2. Lean identifier synchronization: verifies every backticked ``Platonic.*``
   identifier in ``README.md`` and ``docs/REPORT.md`` exists in ``docs/metrics.md``.
3. Empirical & formal metric pinning: resolves every inline HTML pin comment
   ``<!-- pin: <source>#<selector> [fmt=<spec>] -->`` against committed
   ``results/*.json`` and ``docs/metrics.md``, and rejects unpinned floating-point,
   scientific-notation, or percentage metrics in prose and tables.

Usage:
    python3 -I -B tools/check_report_pins.py --check [--root DIR]
    python3 -I -B tools/check_report_pins.py --self-test [--root DIR]
"""

import posix
import sys

if __name__ == "__main__" and not (sys.flags.isolated and sys.flags.dont_write_bytecode):
    posix.execv(sys.executable, [sys.executable, "-I", "-B", *sys.argv])

sys.dont_write_bytecode = True

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Set, Tuple

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from _pin_hygiene_shared import (
    DEFAULT_ROOT,
    FORBIDDEN_CLAIM_RE,
    MODEL_SIZE_NAME,
    PRIVATE_LEAK_RE,
    RETIRED_ARTIFACT_RE,
    UNPINNED_HEADER_DIM_RE,
    _rel,
    forbidden_claim_probe_failures,
    forbidden_claims_spanning_lines,
    format_proof_bundle_status_line,
    format_provenance_status_line,
    git_ignored_directories,
    git_tracked_directories,
    hygiene_walk_skips_dir,
    is_results_json,
    scan_experiments_outcome_guards,
    verify_v2_provenance,
    write_fixture_commit_proof,
)
from refresh_v2_manifest import check_manifest_parity

INFRA_PRUNE_DIRS = frozenset({".git", ".venv", ".lake", ".pytest_cache", ".superpowers"})
BYTECODE_SUFFIXES = frozenset({".pyc", ".pyo"})

PLATONIC_IDENT_RE = re.compile(r"\bPlatonic(?:\.[A-Za-z_][A-Za-z0-9_']*)+")
PLATONIC_WILDCARD_RE = re.compile(r"\bPlatonic\.\*")

RAW_PIN_COMMENT_RE = re.compile(r"<!--\s*pin\b.*?-->", re.DOTALL)
PIN_COMMENT_RE = re.compile(
    r"<!--\s*pin:\s*([^#>\s]+)#([^\s>]+)(?:\s+fmt=([^\s>]+))?\s*-->"
)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->")

VALUE_BEFORE_PIN_RE = re.compile(
    r"(?<![A-Za-z0-9_.\-+])"
    r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?%?|\btrue\b|\bfalse\b|\bTrue\b|\bfalse\b|\bFalse\b)"
    r"(\*\*|\*|`|\$)?[ \t]*$"
)
# A reader takes a digit, a sign, a dash or a percent sign directly beside a pinned value for a part
# of it, also when emphasis marks stand between. U+2010 to U+2013 are dashes, U+2212 is a minus.
JOINED_BEFORE_VALUE_RE = re.compile(r"[0-9.,+\-\u2010-\u2013\u2212]+[*_`$]*$")
JOINED_AFTER_PIN_RE = re.compile(r"[*_`$]*(?:[.,]?\d|[\s*_`$\\]*%|[eE][+-]?\d)")
RANGE_DASH_RE = re.compile(r"[*_`$]*\u2013[*_`$]*")  # all that stands between two pinned values

VALID_INT_FMT_RE = re.compile(r"^[+-]?,?d$")
VALID_FLOAT_FMT_RE = re.compile(r"^[+-]?,?\.(?:[0-9]|[1-9][0-9])[fFeE%]$")

INLINE_CODE_RE = re.compile(r"(`+)([^`\n]+?)\1")
MARKDOWN_LINK_TARGET_RE = re.compile(r"\]\([^)\n]*\)")
URL_RE = re.compile(r"\b(?:https?|file)://\S+")
# Lean 4, Python 3 and Rust 1: another number after the word is a measured value.
ALLOWED_VERSION_RE = re.compile(
    r"(?:\b(?:Lean\s*(?=4\.)|lean4:|Python\s*(?:>=|>|==)?\s*(?=3\.)"
    r"|(?:Rust\s*(?:>=|>|==)?|rustc|Cargo)\s*(?=1\.)|v"
    r"|rust-version\s*=\s*\")\d+\.\d+(?:\.\d+)?\b)"
)
HEADING_NUMBER_RE = re.compile(r"^(\s*#{1,6}\s+)\d+(?:\.\d+)*\.?\b")
# A number with a decimal point (also set as `0{.}5`), an exponent or a percent sign. The zero
# before the point may be missing, letters may follow (`0.81s`), and a space or emphasis marks may
# stand before `%`. Not matched: a number joined to a word before it (`v2.0`, `Qwen2.5`), a number
# directly before a full stop, and a commit id such as `83e00e4`.
UNPINNED_METRIC_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_.\-])|(?<=--))"
    r"(?!" + MODEL_SIZE_NAME + r")"
    r"[+-]?(?:\d*(?:\.|\{\.\})\d+(?:[eE][+-]?\d+)?%?(?![0-9.])"
    r"|\d+[eE][+-]?\d+%?(?![0-9a-f.])"
    r"|\d+[\s*_`$\\]*%(?!\.))"
)
EXPECTED_12_GATES = (
    "scripts/build_fastcert.py",
    "cargo test --manifest-path runtime/platonic_fastcert_rs/Cargo.toml --offline",
    "runtime/build/platonic-verify --self-test",
    "bash scripts/run_lean_check.sh",
    "tools/v2_cert_to_lean.py --check",
    "tools/diff_check.py --self-test",
    "tools/mutate_python_ast.py --check",
    "tools/gen_paper_assets.py --self-test --check",
    "tools/check_paper_pins.py --self-test --check",
    "tools/check_report_pins.py --self-test --check",
    "tools/build_paper.py --self-test --build --check-arxiv",
    "pytest -v",
)


def check_bytecode_hygiene(root: Path) -> list[str]:
    """Walk ``root`` with ``followlinks=True`` and flag any ``.pyc`` or ``__pycache__``.

    In a git working tree the walk does not descend into directories that an ignore rule
    names or into virtual environments under which git tracks no file (see
    ``hygiene_walk_skips_dir``); a ``__pycache__`` directory is reported wherever the walk
    meets one. Without ``.git`` every directory is walked.
    """
    errors: list[str] = []
    if not root.exists():
        return [f"ERR_MISSING_ROOT: {root} does not exist"]
    if root.is_symlink():
        return [f"ERR_SYMLINKED_ROOT: {root} must not be a symlink"]

    root_resolved = root.resolve()
    visited_inodes: set[tuple[int, int]] = set()
    ignored_dirs = git_ignored_directories(root)
    tracked_dirs = git_tracked_directories(root)

    for dirpath, dirs, files in os.walk(root, topdown=True, followlinks=True):
        cur_path = Path(dirpath)
        try:
            st = os.stat(cur_path)
            inode_key = (st.st_dev, st.st_ino)
        except OSError as exc:
            errors.append(f"ERR_STAT_FAILED: {cur_path}: {exc}")
            dirs[:] = []
            continue

        if inode_key in visited_inodes:
            rel_cycle = _rel(cur_path, root)
            errors.append(f"ERR_SYMLINK_CYCLE: {rel_cycle}")
            dirs[:] = []
            continue
        visited_inodes.add(inode_key)

        is_repo_top = cur_path.resolve() == root_resolved
        kept_dirs: list[str] = []

        for d in sorted(dirs):
            dpath = cur_path / d
            rel_d = _rel(dpath, root)
            if d.lower() == "__pycache__":
                if dpath.is_symlink():
                    errors.append(f"ERR_SYMLINKED_PYCACHE: {rel_d}")
                else:
                    errors.append(f"ERR_PYCACHE_DIR: {rel_d}")
                kept_dirs.append(d)
                continue

            if is_repo_top and d in INFRA_PRUNE_DIRS:
                if dpath.is_symlink():
                    errors.append(f"ERR_SYMLINKED_INFRA_DIR: {rel_d}")
                continue

            if hygiene_walk_skips_dir(dpath, rel_d, ignored_dirs, tracked_dirs):
                continue

            kept_dirs.append(d)

        dirs[:] = kept_dirs

        for f in sorted(files):
            fpath = cur_path / f
            rel_f = _rel(fpath, root)
            if f.lower() == "__pycache__":
                if fpath.is_symlink():
                    errors.append(f"ERR_SYMLINKED_PYCACHE: {rel_f}")
                else:
                    errors.append(f"ERR_PYCACHE_DIR: {rel_f}")
                continue
            if fpath.suffix.lower() in BYTECODE_SUFFIXES:
                errors.append(f"ERR_BYTECODE_FILE: {rel_f}")

    return errors


def _read_checked_file(root: Path, rel_path: str, errors: list[str]) -> Optional[str]:
    """Read a repository file, rejecting missing files, path traversal, or symlinks."""
    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts:
        errors.append(f"ERR_PIN_INVALID_SOURCE: {rel_path}")
        return None
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            errors.append(f"ERR_SYMLINKED_FILE: {rel_path}")
            return None
    if not cur.is_file():
        errors.append(f"ERR_MISSING_REQUIRED_FILE: {rel_path}")
        return None
    return cur.read_text(encoding="utf-8")


def _iter_non_fenced_lines(md_text: str) -> list[tuple[int, str]]:
    """Return ``(1-based line_no, line_text)`` outside fenced Markdown code blocks."""
    out: list[tuple[int, str]] = []
    in_fence = False
    fence_marker = ""
    for idx, line in enumerate(md_text.splitlines(), 1):
        stripped = line.lstrip()
        if not in_fence:
            m = re.match(r"^(`{3,}|~{3,})", stripped)
            if m:
                in_fence = True
                fence_marker = m.group(1)[0] * len(m.group(1))
                continue
            out.append((idx, line))
        else:
            if stripped.startswith(fence_marker) and stripped.rstrip() == fence_marker:
                in_fence = False
                fence_marker = ""
            elif re.match(rf"^{re.escape(fence_marker[0])}{{{len(fence_marker)},}}\s*$", stripped):
                in_fence = False
                fence_marker = ""
    if in_fence:
        out.append((len(md_text.splitlines()), "<!-- UNCLOSED_FENCE -->"))
    return out


def extract_metrics_identifiers(metrics_text: str) -> set[str]:
    """Return all ``Platonic.*`` qualified identifiers present in ``docs/metrics.md``."""
    return set(PLATONIC_IDENT_RE.findall(metrics_text))


def _present_optional_docs(root: Path, optional_doc_rels: tuple[str, ...]) -> list[str]:
    present: list[str] = []
    for opt_rel in optional_doc_rels:
        rel = Path(opt_rel)
        if rel.is_absolute() or ".." in rel.parts:
            present.append(opt_rel)
            continue
        cur = root
        exists_or_link = True
        for part in rel.parts:
            cur = cur / part
            if cur.is_symlink():
                present.append(opt_rel)
                exists_or_link = False
                break
            if not cur.exists():
                exists_or_link = False
                break
        if exists_or_link and cur.exists():
            present.append(opt_rel)
    return present


def check_lean_identifiers(
    root: Path,
    doc_rels: tuple[str, ...] = ("README.md", "docs/REPORT.md"),
    metrics_rel: str = "docs/metrics.md",
    optional_doc_rels: tuple[str, ...] = ("docs/PCR_SPEC.md",),
) -> list[str]:
    """Verify every backticked ``Platonic.*`` identifier in docs exists in ``docs/metrics.md``."""
    errors: list[str] = []
    metrics_text = _read_checked_file(root, metrics_rel, errors)
    if metrics_text is None:
        return errors

    known_idents = extract_metrics_identifiers(metrics_text)
    if not known_idents:
        errors.append(f"ERR_EMPTY_METRICS_IDENTS: no Platonic.* identifiers found in {metrics_rel}")
        return errors

    scan_rels = list(doc_rels) + [
        r for r in _present_optional_docs(root, optional_doc_rels) if r not in doc_rels
    ]
    for doc_rel in scan_rels:
        doc_text = _read_checked_file(root, doc_rel, errors)
        if doc_text is None:
            continue
        for line_no, line in _iter_non_fenced_lines(doc_text):
            if "<!-- UNCLOSED_FENCE -->" in line:
                errors.append(f"ERR_UNCLOSED_FENCE: {doc_rel}:{line_no}")
                continue
            clean_line = HTML_COMMENT_RE.sub("", line)
            for cm in INLINE_CODE_RE.finditer(clean_line):
                span = cm.group(2)
                if PLATONIC_WILDCARD_RE.search(span):
                    errors.append(
                        f"ERR_WILDCARD_LEAN_IDENT: {doc_rel}:{line_no}: wildcard `Platonic.*` forbidden"
                    )
                for ident in PLATONIC_IDENT_RE.findall(span):
                    if ident not in known_idents:
                        errors.append(
                            f"ERR_UNPINNED_LEAN_IDENT: {doc_rel}:{line_no}: `{ident}` not in {metrics_rel}"
                        )
    return errors


def parse_metrics_md(metrics_text: str) -> dict[str, Any]:
    """Extract structured counts from ``docs/metrics.md`` for ``docs/metrics.md#<selector>`` pins."""
    data: dict[str, Any] = {}
    mod_count = 0
    nonroot_mod_count = 0
    headline_sections = 0

    row4_re = re.compile(
        r"^\|\s*`?([A-Za-z0-9_.]+)`?\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|$"
    )
    row5_re = re.compile(
        r"^\|\s*`?([A-Za-z0-9_.]+)`?\s*\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|$"
    )
    row3_re = re.compile(r"^\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*[^|]+\|$")
    breakdown_keys = {
        "Public Mathematical Theorems": "breakdown.public_math",
        "Public Evaluator-Equivalence Lemmas": "breakdown.public_eval_equiv",
        "Public Certificate Witnesses": "breakdown.public_cert_witnesses",
        "Private Helper Theorems": "breakdown.private_helpers",
    }
    const_re = re.compile(
        r"Constants of any kind using `Classical\.choice`[^:]*:\s*(\d+)"
    )
    const_checked_re = re.compile(r"constants checked:\s*(\d+)", re.IGNORECASE)
    summary_re = re.compile(r"^(\d+)\s+headlines\s+in\s+(\d+)\s+cases\b")
    h4_re = re.compile(r"^####\s+`+([^`\n]+?)`+\s*$")
    meta_re = re.compile(
        r"\*\*(general|closed)\*\*\s*\(vars=(\d+),\s*insts=(\d+),\s*hyps=(\d+),\s*atoms=(\d+)"
    )

    current_headline: Optional[str] = None
    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()
        if m4 := row4_re.match(line):
            name, g, c, cl = m4.group(1), int(m4.group(2)), int(m4.group(3)), int(m4.group(4))
            if name == "TOTAL":
                data["total.general"] = g
                data["total.closed"] = c
                data["total.classical_choice"] = cl
                data["total.theorems"] = g + c
            elif "." in name:
                data[f"module.{name}.general"] = g
                data[f"module.{name}.closed"] = c
                data[f"module.{name}.classical_choice"] = cl
                data[f"module.{name}.total"] = g + c
                mod_count += 1
                nonroot_mod_count += 1
            else:
                data[f"library.{name}.general"] = g
                data[f"library.{name}.closed"] = c
                data[f"library.{name}.classical_choice"] = cl
                data[f"library.{name}.total"] = g + c
            continue

        if m5 := row5_re.match(line):
            name, _case, g, c, cl = (
                m5.group(1),
                m5.group(2).strip(),
                int(m5.group(3)),
                int(m5.group(4)),
                int(m5.group(5)),
            )
            if name == "TOTAL":
                data["total.general"] = g
                data["total.closed"] = c
                data["total.classical_choice"] = cl
                data["total.theorems"] = g + c
            else:
                data[f"module.{name}.general"] = g
                data[f"module.{name}.closed"] = c
                data[f"module.{name}.classical_choice"] = cl
                data[f"module.{name}.total"] = g + c
                mod_count += 1
                if "." in name:
                    nonroot_mod_count += 1
            continue

        if m3 := row3_re.match(line):
            cat_label = m3.group(1).strip()
            if cat_label in breakdown_keys:
                data[breakdown_keys[cat_label]] = int(m3.group(2))
            continue

        if mc := const_re.search(line):
            data["constants.classical_choice"] = int(mc.group(1))
            continue
        if mcc := const_checked_re.search(line):
            data["constants.checked"] = int(mcc.group(1))
            continue
        if ms := summary_re.match(line):
            data["headlines.count"] = int(ms.group(1))
            data["cases.count"] = int(ms.group(2))
            continue
        if mh := h4_re.match(line):
            current_headline = mh.group(1).strip()
            headline_sections += 1
            continue
        if current_headline is not None and (mm := meta_re.search(line)):
            data[f"headline.{current_headline}.label"] = mm.group(1)
            data[f"headline.{current_headline}.vars"] = int(mm.group(2))
            data[f"headline.{current_headline}.insts"] = int(mm.group(3))
            data[f"headline.{current_headline}.hyps"] = int(mm.group(4))
            data[f"headline.{current_headline}.atoms"] = int(mm.group(5))
            current_headline = None

    if mod_count > 0:
        data["modules.count"] = mod_count
        data["modules.submodules_count"] = nonroot_mod_count
    if "headlines.count" not in data and headline_sections > 0:
        data["headlines.count"] = headline_sections
    return data


_SELECTOR_STEP_RE = re.compile(r"\.?([^.\[\]]+)|\[([^\[\]]+)\]")


def resolve_json_selector(obj: Any, selector: str) -> tuple[bool, Any]:
    """Resolve a dotted/bracketed path (including ``[idx]`` and ``[field=val]``) in parsed JSON."""
    pos = 0
    cur = obj
    if not selector:
        return False, None

    while pos < len(selector):
        if selector[pos] == ".":
            if pos == 0:
                return False, None
            pos += 1
            if pos >= len(selector):
                return False, None
        m = _SELECTOR_STEP_RE.match(selector, pos)
        if not m:
            return False, None
        pos = m.end()
        dot_key, bracket_expr = m.group(1), m.group(2)
        if dot_key is not None:
            if isinstance(cur, dict) and dot_key in cur:
                cur = cur[dot_key]
            elif isinstance(cur, list) and dot_key.isdigit():
                idx = int(dot_key)
                if 0 <= idx < len(cur):
                    cur = cur[idx]
                else:
                    return False, None
            else:
                return False, None
        else:
            assert bracket_expr is not None
            if isinstance(cur, list):
                if "=" in bracket_expr:
                    k_field, k_val = bracket_expr.split("=", 1)
                    matches = [
                        item
                        for item in cur
                        if isinstance(item, dict) and str(item.get(k_field)) == k_val
                    ]
                    if len(matches) != 1:
                        return False, None
                    cur = matches[0]
                elif bracket_expr.isdigit():
                    idx = int(bracket_expr)
                    if 0 <= idx < len(cur):
                        cur = cur[idx]
                    else:
                        return False, None
                else:
                    return False, None
            elif isinstance(cur, dict) and bracket_expr in cur:
                cur = cur[bracket_expr]
            else:
                return False, None

    return True, cur


def format_pinned_value(val: Any, fmt_spec: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Format an authoritative JSON/metrics leaf into its exact expected Markdown string."""
    if val is None:
        return "---", None
    if isinstance(val, bool):
        if fmt_spec is None:
            return ("true" if val else "false"), None
        if fmt_spec == "pybool":
            return ("True" if val else "False"), None
        return None, f"unsupported bool fmt={fmt_spec!r}"

    if isinstance(val, int):
        if fmt_spec is None:
            return str(val), None
        if VALID_INT_FMT_RE.match(fmt_spec):
            return format(val, fmt_spec), None
        if VALID_FLOAT_FMT_RE.match(fmt_spec):
            return format(float(val), fmt_spec), None
        return None, f"invalid int fmt={fmt_spec!r}"

    if isinstance(val, float):
        if not math.isfinite(val):
            return None, f"non-finite float {val!r}"
        if fmt_spec is None:
            return None, "float pins require an explicit fmt=<spec> (e.g. fmt=.4f or fmt=.1%)"
        if not VALID_FLOAT_FMT_RE.match(fmt_spec):
            return None, f"invalid float fmt={fmt_spec!r}"
        return format(val, fmt_spec), None

    if isinstance(val, str):
        if fmt_spec is None:
            return val, None
        if VALID_FLOAT_FMT_RE.match(fmt_spec):
            try:
                frac = Fraction(val)
            except ValueError:
                return None, f"cannot apply float fmt={fmt_spec!r} to non-rational string {val!r}"
            return format(float(frac), fmt_spec), None
        return None, f"unsupported string fmt={fmt_spec!r}"

    return None, f"pin target is non-scalar {type(val).__name__}"


class PinOccurrence:
    """Location and metadata of a single ``<!-- pin: ... -->`` token in a Markdown file."""

    __slots__ = ("doc_rel", "line_no", "tok_start", "tok_end", "token", "source", "selector", "fmt")

    def __init__(
        self,
        doc_rel: str,
        line_no: int,
        tok_start: int,
        tok_end: int,
        token: str,
        source: str,
        selector: str,
        fmt: Optional[str],
    ) -> None:
        self.doc_rel = doc_rel
        self.line_no = line_no
        self.tok_start = tok_start
        self.tok_end = tok_end
        self.token = token
        self.source = source
        self.selector = selector
        self.fmt = fmt


def check_metric_pins(
    root: Path,
    doc_rels: tuple[str, ...] = ("README.md", "docs/REPORT.md"),
    optional_doc_rels: tuple[str, ...] = ("docs/PCR_SPEC.md",),
    preloaded_json_cache: Optional[dict[str, Any]] = None,
    preloaded_metrics_cache: Optional[dict[str, dict[str, Any]]] = None,
) -> tuple[list[str], list[PinOccurrence]]:
    """Verify all ``<!-- pin: ... -->`` values and reject unpinned empirical numbers."""
    errors: list[str] = []
    occurrences: list[PinOccurrence] = []
    json_cache: dict[str, Any] = preloaded_json_cache if preloaded_json_cache is not None else {}
    metrics_cache: dict[str, dict[str, Any]] = (
        preloaded_metrics_cache if preloaded_metrics_cache is not None else {}
    )

    def load_source(source_rel: str) -> tuple[Optional[str], Any]:
        rel = Path(source_rel)
        if rel.is_absolute() or ".." in rel.parts:
            return "ERR_PIN_INVALID_SOURCE", None
        norm = rel.as_posix()
        if norm == "docs/metrics.md":
            if norm not in metrics_cache:
                sub_errs: list[str] = []
                txt = _read_checked_file(root, norm, sub_errs)
                if txt is None:
                    return (sub_errs[0] if sub_errs else "ERR_MISSING_REQUIRED_FILE"), None
                metrics_cache[norm] = parse_metrics_md(txt)
            return None, metrics_cache[norm]

        if is_results_json(root, rel):
            if norm not in json_cache:
                sub_errs = []
                txt = _read_checked_file(root, norm, sub_errs)
                if txt is None:
                    return (sub_errs[0] if sub_errs else "ERR_MISSING_REQUIRED_FILE"), None
                try:
                    json_cache[norm] = json.loads(txt)
                except json.JSONDecodeError as exc:
                    return f"ERR_INVALID_JSON ({exc})", None
            return None, json_cache[norm]

        return "ERR_PIN_INVALID_SOURCE", None

    required_set = set(doc_rels)
    scan_rels = list(doc_rels) + [
        r for r in _present_optional_docs(root, optional_doc_rels) if r not in required_set
    ]
    for doc_rel in scan_rels:
        doc_text = _read_checked_file(root, doc_rel, errors)
        if doc_text is None:
            continue

        for raw_m in RAW_PIN_COMMENT_RE.finditer(doc_text):
            raw_comment = raw_m.group(0)
            if "\n" in raw_comment or not PIN_COMMENT_RE.fullmatch(raw_comment):
                line_no = doc_text.count("\n", 0, raw_m.start()) + 1
                errors.append(
                    f"ERR_MALFORMED_PIN: {doc_rel}:{line_no}: malformed pin directive {raw_comment!r}"
                )

        doc_pin_count = 0
        non_fenced = _iter_non_fenced_lines(doc_text)
        table_header_lines: Set[int] = set()
        sep_re = re.compile(r"^\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*$")
        for idx in range(1, len(non_fenced)):
            prev_no, prev_ln = non_fenced[idx - 1]
            cur_no, cur_ln = non_fenced[idx]
            if cur_no == prev_no + 1 and "|" in prev_ln and sep_re.match(cur_ln):
                table_header_lines.add(prev_no)

        for line_no, line in non_fenced:
            if "<!-- UNCLOSED_FENCE -->" in line:
                continue

            masked_spans: list[tuple[int, int]] = []
            prev_pin_end = 0

            for pm in PIN_COMMENT_RE.finditer(line):
                source_rel, selector, fmt_spec = pm.group(1), pm.group(2), pm.group(3)
                masked_spans.append((pm.start(), pm.end()))
                prefix_start, prev_pin_end = prev_pin_end, pm.end()
                prefix = line[prefix_start : pm.start()]
                vm = VALUE_BEFORE_PIN_RE.search(prefix)

                if vm is None:
                    errors.append(
                        f"ERR_ORPHAN_PIN: {doc_rel}:{line_no}: no numeric/bool literal immediately precedes {pm.group(0)}"
                    )
                    continue

                tok_start = prefix_start + vm.start(1)
                tok_end = prefix_start + vm.end(1)
                rendered_tok = vm.group(1)
                masked_spans.append((tok_start, tok_end))
                doc_pin_count += 1

                occurrences.append(
                    PinOccurrence(
                        doc_rel=doc_rel,
                        line_no=line_no,
                        tok_start=tok_start,
                        tok_end=tok_end,
                        token=rendered_tok,
                        source=source_rel,
                        selector=selector,
                        fmt=fmt_spec,
                    )
                )

                src_err, payload = load_source(source_rel)
                if src_err is not None:
                    errors.append(f"{src_err}: {doc_rel}:{line_no}: {source_rel}")
                    continue

                if source_rel == "docs/metrics.md":
                    if selector not in payload:
                        errors.append(
                            f"ERR_PIN_KEY_MISSING: {doc_rel}:{line_no}: {source_rel}#{selector}"
                        )
                        continue
                    target_val = payload[selector]
                else:
                    found, target_val = resolve_json_selector(payload, selector)
                    if not found:
                        errors.append(
                            f"ERR_PIN_KEY_MISSING: {doc_rel}:{line_no}: {source_rel}#{selector}"
                        )
                        continue

                expected_str, fmt_err = format_pinned_value(target_val, fmt_spec)
                if fmt_err is not None:
                    errors.append(
                        f"ERR_PIN_FORMAT: {doc_rel}:{line_no}: {source_rel}#{selector}: {fmt_err}"
                    )
                    continue

                if rendered_tok != expected_str:
                    errors.append(
                        f"ERR_PIN_VALUE_MISMATCH: {doc_rel}:{line_no}: rendered {rendered_tok!r} != "
                        f"pinned {expected_str!r} ({source_rel}#{selector})"
                    )
                    continue

                joined_before = JOINED_BEFORE_VALUE_RE.search(prefix[: vm.start(1)])
                if prefix_start > 0 and RANGE_DASH_RE.fullmatch(prefix[: vm.start(1)]):
                    joined_before = None
                joined_after = JOINED_AFTER_PIN_RE.match(line, pm.end())
                if joined_before or joined_after:
                    shown = (
                        (joined_before.group(0) if joined_before else "")
                        + rendered_tok
                        + (joined_after.group(0) if joined_after else "")
                    )
                    errors.append(
                        f"ERR_PIN_VALUE_MISMATCH: {doc_rel}:{line_no}: the text reads {shown!r} where "
                        f"{expected_str!r} is pinned ({source_rel}#{selector})"
                    )

            # Check for unpinned empirical metrics on the remainder of the line.
            chars = list(line)
            for s, e in masked_spans:
                for idx in range(s, e):
                    chars[idx] = " "
            residual = "".join(chars)
            residual = HTML_COMMENT_RE.sub(" ", residual)
            residual = HEADING_NUMBER_RE.sub(r"\1", residual)
            residual = MARKDOWN_LINK_TARGET_RE.sub("]( )", residual)
            residual = URL_RE.sub(" ", residual)
            residual = ALLOWED_VERSION_RE.sub(" ", residual)

            # Inline code is read like the text around it: `recall = 0.95` states a value as well.
            for um in UNPINNED_METRIC_RE.finditer(residual):
                errors.append(
                    f"ERR_UNPINNED_METRIC: {doc_rel}:{line_no}: unpinned empirical literal {um.group(0)!r}"
                )

            if line.lstrip().startswith("#") or line_no in table_header_lines:
                hdr_check = "".join(chars)
                hdr_check = HTML_COMMENT_RE.sub(" ", hdr_check)
                hdr_check = URL_RE.sub(" ", hdr_check)
                for hm in UNPINNED_HEADER_DIM_RE.finditer(hdr_check):
                    errors.append(
                        f"ERR_UNPINNED_HEADER_DIM: {doc_rel}:{line_no}: unpinned header dimension/size {hm.group(0)!r}"
                    )

        if doc_rel in required_set and doc_pin_count == 0:
            errors.append(f"ERR_NO_PINS_FOUND: {doc_rel} contains zero `<!-- pin: ... -->` directives")

    return errors, occurrences


def check_forbidden_and_disclosures(
    root: Path,
    doc_rels: tuple[str, ...],
    optional_doc_rels: tuple[str, ...],
) -> list[str]:
    """Enforce zero forbidden overclaims/leaks and require disclosures & 12-gate order on v2 repo."""
    errors: list[str] = []
    is_v2_repo = (root / "results" / "v2").is_dir()
    is_full_v2 = is_v2_repo and (root / "experiments" / "v2").is_dir()

    scan_rels = list(doc_rels) + [
        r for r in _present_optional_docs(root, optional_doc_rels) if r not in doc_rels
    ]
    doc_texts: Dict[str, str] = {}
    for rel in scan_rels:
        txt = _read_checked_file(root, rel, [])
        if txt is None:
            continue
        doc_texts[rel] = txt
        for span_line_no, span_txt in forbidden_claims_spanning_lines(txt):
            errors.append(f"ERR_FORBIDDEN_CLAIM: {rel}:{span_line_no}: {span_txt!r}")
        for line_no, raw_ln in enumerate(txt.splitlines(), 1):
            if m_fc := FORBIDDEN_CLAIM_RE.search(raw_ln):
                errors.append(f"ERR_FORBIDDEN_CLAIM: {rel}:{line_no}: {m_fc.group(0)!r}")
            if m_lk := PRIVATE_LEAK_RE.search(raw_ln):
                errors.append(f"ERR_PRIVATE_HOST_LEAK: {rel}:{line_no}: {m_lk.group(0)!r}")
            if is_v2_repo and (m_ret := RETIRED_ARTIFACT_RE.search(raw_ln)):
                errors.append(f"ERR_RETIRED_ARTIFACT: {rel}:{line_no}: {m_ret.group(0)!r}")

    if is_full_v2 and "README.md" in doc_texts:
        rm = doc_texts["README.md"]
        if not re.search(r"^#{1,4}\s+.*AI Assistance", rm, re.MULTILINE | re.IGNORECASE):
            errors.append("ERR_MISSING_DISCLOSURE: README.md missing AI Assistance disclosure section")
        prev_pos = -1
        for gate_cmd in EXPECTED_12_GATES:
            pos = rm.find(gate_cmd, prev_pos + 1)
            if pos <= prev_pos:
                errors.append(
                    f"ERR_REPRO_GATE_ORDER: README.md missing or out-of-order gate {gate_cmd!r}"
                )
                break
            prev_pos = pos

    return errors


def check_repo(
    root: Path,
    doc_rels: tuple[str, ...] = ("README.md", "docs/REPORT.md"),
    metrics_rel: str = "docs/metrics.md",
    optional_doc_rels: tuple[str, ...] = ("docs/PCR_SPEC.md",),
    provenance_stats: Optional[Dict[str, Any]] = None,
) -> list[str]:
    """Run hygiene, provenance, outcome-guard, Lean identifier, claim, and metric-pinning checks."""
    errors: list[str] = []
    errors.extend(check_bytecode_hygiene(root))
    # In a checkout with .git the committed proof files must also settle every binding.
    errors.extend(verify_v2_provenance(root, stats_out=provenance_stats, require_proof_bundle=True))
    errors.extend(check_manifest_parity(root))
    errors.extend(scan_experiments_outcome_guards(root))
    errors.extend(
        check_lean_identifiers(
            root,
            doc_rels=doc_rels,
            metrics_rel=metrics_rel,
            optional_doc_rels=optional_doc_rels,
        )
    )
    pin_errs, _ = check_metric_pins(
        root,
        doc_rels=doc_rels,
        optional_doc_rels=optional_doc_rels,
    )
    errors.extend(pin_errs)
    errors.extend(check_forbidden_and_disclosures(root, doc_rels, optional_doc_rels))
    return errors


def mutate_token_by_one_digit(token: str) -> str:
    """Deterministically perturb the least-significant mantissa/integer digit of ``token`` by 1."""
    if token == "true":
        return "false"
    if token == "false":
        return "true"
    if token == "True":
        return "False"
    if token == "False":
        return "True"

    # Locate mantissa end (before exponent 'e'/'E' or trailing '%').
    mantissa_end = len(token)
    for idx, ch in enumerate(token):
        if ch in "eE%":
            mantissa_end = idx
            break

    for idx in range(mantissa_end - 1, -1, -1):
        ch = token[idx]
        if ch.isdigit():
            new_digit = "8" if ch == "9" else str(int(ch) + 1)
            return token[:idx] + new_digit + token[idx + 1 :]

    raise ValueError(f"Cannot mutate non-numeric token {token!r}")


def _write_synthetic_fixture(base: Path) -> None:
    (base / "docs").mkdir(parents=True, exist_ok=True)
    (base / "results").mkdir(parents=True, exist_ok=True)

    (base / "docs" / "metrics.md").write_text(
        "# Metrics\n\n"
        "| Library | General | Closed | Using `Classical.choice` |\n"
        "| :--- | ---: | ---: | ---: |\n"
        "| `Platonic` | 9 | 3 | 0 |\n"
        "| TOTAL | 9 | 3 | 0 |\n\n"
        "Constants of any kind using `Classical.choice`, auto-generated ones included: 0.\n\n"
        "| Module | Case | General | Closed | Using `Classical.choice` |\n"
        "| :--- | :--- | ---: | ---: | ---: |\n"
        "| `Platonic.SoftmaxIdentifiability` | ident | 3 | 1 | 0 |\n"
        "| `Platonic.StiefelCert` | stiefel | 4 | 0 | 0 |\n"
        "| `Platonic.NullSpaceStego` | stego | 2 | 2 | 0 |\n\n"
        "2 headlines in 2 cases: 2 legacy.\n\n"
        "#### `Platonic.SoftmaxIdentifiability.softmax_linear_identifiability`\n\n"
        "legacy · scope — · **general** (vars=6, insts=0, hyps=2, atoms=3) · axioms: none\n\n"
        "#### `Platonic.NullSpaceStego.null_space_steganography_undetectable`\n\n"
        "legacy · scope — · **general** (vars=5, insts=0, hyps=3, atoms=3) · axioms: none\n",
        encoding="utf-8",
    )

    (base / "results" / "cross_model_probe.json").write_text(
        json.dumps(
            {
                "dataset": {"n_propositions": 160, "n_perm": 250},
                "pairs": {
                    "en_zh": {
                        "linear_cka": 0.94123,
                        "p_value": 0.004,
                    }
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    (base / "results" / "stego_redteam.json").write_text(
        json.dumps(
            {
                "router": {
                    "catch_rate": 1.0,
                    "translator_blind_rate": 1.0,
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    (base / "README.md").write_text(
        "# Platonic Neuralese (Lean 4.34.1)\n\n"
        "Verified **9** <!-- pin: docs/metrics.md#total.general --> general and "
        "**3** <!-- pin: docs/metrics.md#total.closed --> closed theorems (`0` choice: "
        "**0** <!-- pin: docs/metrics.md#constants.classical_choice -->) across "
        "`Platonic.SoftmaxIdentifiability.softmax_linear_identifiability` and "
        "`Platonic.NullSpaceStego.null_space_steganography_undetectable`.\n",
        encoding="utf-8",
    )

    (base / "docs" / "REPORT.md").write_text(
        "# Exploratory Report\n\n"
        "## 2.1 Cross-Lingual Probe\n\n"
        "Across **160** <!-- pin: results/cross_model_probe.json#dataset.n_propositions --> "
        "propositions (`n_perm` = **250** <!-- pin: results/cross_model_probe.json#dataset.n_perm -->), "
        "alignment in `Platonic.StiefelCert` reached CKA "
        "**0.9412** <!-- pin: results/cross_model_probe.json#pairs.en_zh.linear_cka fmt=.4f --> "
        "(p = **0.0040** <!-- pin: results/cross_model_probe.json#pairs.en_zh.p_value fmt=.4f -->).\n\n"
        "| Metric | Value |\n"
        "| :--- | ---: |\n"
        "| Router catch rate | 100.0% <!-- pin: results/stego_redteam.json#router.catch_rate fmt=.1% --> |\n",
        encoding="utf-8",
    )


def run_self_test(live_root: Optional[Path] = None) -> list[str]:
    """Run deterministic negative/positive probes + live 1-digit mutation sweep if docs exist."""
    failures: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "repo"
        _write_synthetic_fixture(base)

        clean_errs = check_repo(base)
        if clean_errs:
            failures.append(f"SELF_TEST_CLEAN_FAILED: {clean_errs}")
            return failures

        def expect_code(label: str, mutator, expected_prefix: str) -> None:
            with tempfile.TemporaryDirectory() as case_tmp:
                copy_root = Path(case_tmp) / "repo"
                _write_synthetic_fixture(copy_root)
                mutator(copy_root)
                errs = check_repo(copy_root)
                if not any(e.startswith(expected_prefix) for e in errs):
                    failures.append(
                        f"SELF_TEST_MISSED[{label}]: expected {expected_prefix}, got {errs}"
                    )

        # 1. 1-digit float drift in REPORT.md fails --check
        expect_code(
            "float_1digit_drift",
            lambda r: (r / "docs" / "REPORT.md").write_text(
                (r / "docs" / "REPORT.md").read_text(encoding="utf-8").replace("0.9412", "0.9413", 1),
                encoding="utf-8",
            ),
            "ERR_PIN_VALUE_MISMATCH",
        )

        # 2. 1-digit integer drift in REPORT.md fails --check
        expect_code(
            "int_1digit_drift",
            lambda r: (r / "docs" / "REPORT.md").write_text(
                (r / "docs" / "REPORT.md").read_text(encoding="utf-8").replace("**160**", "**161**", 1),
                encoding="utf-8",
            ),
            "ERR_PIN_VALUE_MISMATCH",
        )

        # 3. 1-digit percentage drift in table fails --check
        expect_code(
            "pct_1digit_drift",
            lambda r: (r / "docs" / "REPORT.md").write_text(
                (r / "docs" / "REPORT.md").read_text(encoding="utf-8").replace("100.0%", "100.1%", 1),
                encoding="utf-8",
            ),
            "ERR_PIN_VALUE_MISMATCH",
        )

        # 4. 1-digit theorem count drift vs docs/metrics.md fails --check
        expect_code(
            "metrics_md_1digit_drift",
            lambda r: (r / "README.md").write_text(
                (r / "README.md").read_text(encoding="utf-8").replace("**9**", "**8**", 1),
                encoding="utf-8",
            ),
            "ERR_PIN_VALUE_MISMATCH",
        )

        # 5. Unpinned float metric in prose fails --check
        expect_code(
            "unpinned_float_prose",
            lambda r: (r / "docs" / "REPORT.md").write_text(
                (r / "docs" / "REPORT.md").read_text(encoding="utf-8") + "\nUnpinned score 0.8765 here.\n",
                encoding="utf-8",
            ),
            "ERR_UNPINNED_METRIC",
        )

        # 6. Unpinned bare percentage in backticks fails --check
        expect_code(
            "unpinned_pct_backtick",
            lambda r: (r / "docs" / "REPORT.md").write_text(
                (r / "docs" / "REPORT.md").read_text(encoding="utf-8") + "\nLeakage `92.5%` unpinned.\n",
                encoding="utf-8",
            ),
            "ERR_UNPINNED_METRIC",
        )

        # 6b. Other ways to write an unpinned number, a sign or a digit joined to a pinned value, and
        # text that is fine: the two model names, versions, commit ids and correct pins. The number
        # is how many errors with that code each line gives.
        forms_pin = "<!-- pin: results/cross_model_probe.json#pairs.en_zh.linear_cka fmt=.4f -->"
        with tempfile.TemporaryDirectory() as forms_tmp:
            forms_root = Path(forms_tmp) / "repo"
            _write_synthetic_fixture(forms_root)
            forms_doc = forms_root / "docs" / "REPORT.md"
            forms_head = forms_doc.read_text(encoding="utf-8")
            for form_txt, form_code, form_count in (
                ("It is 238.5x faster and takes 0.81s or 12.5ms.", "ERR_UNPINNED_METRIC", 3),
                ("It reaches .8765 at best.", "ERR_UNPINNED_METRIC", 1),
                ("It prints `recall = 0.8765` and `rate=95%`.", "ERR_UNPINNED_METRIC", 2),
                ("It holds for 95 % and for **95** % of them.", "ERR_UNPINNED_METRIC", 2),
                (f"It is \u22120.9412{forms_pin} here.", "ERR_PIN_VALUE_MISMATCH", 1),
                (f"It is \u20130.9412{forms_pin} here.", "ERR_PIN_VALUE_MISMATCH", 1),
                (f"It is 1,0.9412{forms_pin} here.", "ERR_PIN_VALUE_MISMATCH", 1),
                (f"It is 1**0.9412**{forms_pin} here.", "ERR_PIN_VALUE_MISMATCH", 1),
                (f"It is -**0.9412**{forms_pin} here.", "ERR_PIN_VALUE_MISMATCH", 1),
                (f"It is 0.9412{forms_pin}7 here.", "ERR_PIN_VALUE_MISMATCH", 1),
                (f"It is 0.9412{forms_pin}% here.", "ERR_PIN_VALUE_MISMATCH", 1),
                (f"It is 0.9412{forms_pin}\\% here.", "ERR_PIN_VALUE_MISMATCH", 1),
                (f"It is 0.9412{forms_pin} **%** here.", "ERR_PIN_VALUE_MISMATCH", 1),
                (f"It is 0.9412{forms_pin}e3 here.", "ERR_PIN_VALUE_MISMATCH", 1),
                (f"It is 0.9412{forms_pin},0.9412{forms_pin} here.", "ERR_PIN_VALUE_MISMATCH", 2),
                (f"It is 0.9412{forms_pin}\u22120.9412{forms_pin} here.", "ERR_PIN_VALUE_MISMATCH", 1),
                (f"[0.9412{forms_pin}, **0.9412**{forms_pin}], 0.9412{forms_pin}x, 0.9412{forms_pin}.", "", 0),
                (f"0.9412{forms_pin}\u20130.9412{forms_pin}, **0.9412**{forms_pin}\u2013**0.9412**{forms_pin}", "", 0),
                ("0.6B, `Qwen/Qwen3-1.7B`, Qwen2.5-72B, `rust-version = \"1.89\"`, v2.0, `83e00e4`", "", 0),
                ("It needs Lean 4.34, Python 3.12 and Rust 1.89 or later.", "", 0),
                ("Python >= 3.12, rustc 1.99, Cargo 1.89 and lean4:v4.34.1 are fine.", "", 0),
                ("In Lean 12.5 seconds are enough, in Rust 36.6% are left.", "ERR_UNPINNED_METRIC", 2),
                ("In Python 0.8 remain. It takes rustc 36.6 s and Cargo 36.6 s.", "ERR_UNPINNED_METRIC", 3),
            ):
                forms_doc.write_text(f"{forms_head}\n{form_txt}\n", encoding="utf-8")
                form_errs = check_repo(forms_root)
                if len(form_errs) != form_count or not all(e.startswith(form_code) for e in form_errs):
                    failures.append(
                        f"SELF_TEST_NUMBER_FORM: {form_txt!r}: expected {form_count} x {form_code}, got {form_errs}"
                    )

        # 7. Hallucinated Platonic.* Lean identifier fails --check
        expect_code(
            "hallucinated_platonic_ident",
            lambda r: (r / "README.md").write_text(
                (r / "README.md").read_text(encoding="utf-8")
                + "\nSee `Platonic.GhostModule.nonexistent_thm`.\n",
                encoding="utf-8",
            ),
            "ERR_UNPINNED_LEAN_IDENT",
        )

        # 8. Uppercase .PYC file fails hygiene check
        def _add_upper_pyc(r: Path) -> None:
            (r / "python").mkdir(parents=True, exist_ok=True)
            (r / "python" / "spoof.PYC").write_bytes(b"\x00\x01\x02\x03")

        expect_code("uppercase_pyc", _add_upper_pyc, "ERR_BYTECODE_FILE")

        # 9. Symlinked __pycache__ directory fails hygiene check
        def _add_symlink_pycache(r: Path) -> None:
            ext = r.parent / "external_cache"
            ext.mkdir(parents=True, exist_ok=True)
            (r / "pkg").mkdir(parents=True, exist_ok=True)
            (r / "pkg" / "__pycache__").symlink_to(ext)

        expect_code("symlink_pycache", _add_symlink_pycache, "ERR_SYMLINKED_PYCACHE")

        # 10. Broken symlink named __pycache__ fails hygiene check
        def _add_broken_symlink_pycache(r: Path) -> None:
            (r / "pkg").mkdir(parents=True, exist_ok=True)
            (r / "pkg" / "__pycache__").symlink_to(r.parent / "does_not_exist_cache")

        expect_code("broken_symlink_pycache", _add_broken_symlink_pycache, "ERR_SYMLINKED_PYCACHE")

        # 11. Missing JSON selector fails --check
        expect_code(
            "missing_json_key",
            lambda r: (r / "docs" / "REPORT.md").write_text(
                (r / "docs" / "REPORT.md")
                .read_text(encoding="utf-8")
                .replace("dataset.n_propositions", "dataset.missing_key", 1),
                encoding="utf-8",
            ),
            "ERR_PIN_KEY_MISSING",
        )

        # 12. Path traversal in pin source fails --check
        expect_code(
            "path_traversal_pin",
            lambda r: (r / "docs" / "REPORT.md").write_text(
                (r / "docs" / "REPORT.md")
                .read_text(encoding="utf-8")
                .replace("results/cross_model_probe.json", "../outside.json", 1),
                encoding="utf-8",
            ),
            "ERR_PIN_INVALID_SOURCE",
        )

        # 12b. A pin source that is a directory fails --check and is named
        expect_code(
            "directory_as_pin_source",
            lambda r: (r / "docs" / "REPORT.md").write_text(
                (r / "docs" / "REPORT.md")
                .read_text(encoding="utf-8")
                .replace("results/cross_model_probe.json", ".", 1),
                encoding="utf-8",
            ),
            "ERR_PIN_INVALID_SOURCE",
        )

        # 13. Clean optional docs/PCR_SPEC.md passes; unpinned float or fake Platonic.* fails
        with tempfile.TemporaryDirectory() as pcr_tmp:
            pcr_root = Path(pcr_tmp) / "repo"
            _write_synthetic_fixture(pcr_root)
            (pcr_root / "docs" / "PCR_SPEC.md").write_text(
                "# Binary Wire Spec\n\nHeader size `176` bytes with `Platonic.StiefelCert`.\n",
                encoding="utf-8",
            )
            pcr_clean_errs = check_repo(pcr_root)
            if pcr_clean_errs:
                failures.append(f"SELF_TEST_PCR_SPEC_CLEAN_FAILED: {pcr_clean_errs}")

        expect_code(
            "pcr_spec_unpinned_float",
            lambda r: (r / "docs" / "PCR_SPEC.md").write_text(
                "# Binary Wire Spec\n\nCompression ratio 0.3199 unpinned.\n",
                encoding="utf-8",
            ),
            "ERR_UNPINNED_METRIC",
        )

        expect_code(
            "pcr_spec_hallucinated_ident",
            lambda r: (r / "docs" / "PCR_SPEC.md").write_text(
                "# Binary Wire Spec\n\nReferences `Platonic.GhostSpec.fake_thm`.\n",
                encoding="utf-8",
            ),
            "ERR_UNPINNED_LEAN_IDENT",
        )

        # 14. v2 provenance dry-run, outcome-guard, unpinned header dim, and forbidden claim probes
        def _add_v2_dry_run(r: Path) -> None:
            (r / "results" / "v2").mkdir(parents=True, exist_ok=True)
            (r / "results" / "v2" / "x.json").write_text(
                json.dumps(
                    {
                        "provenance": {
                            "is_dry_run": True,
                            "git_dirty": False,
                            "git_commit": "a" * 40,
                            "script_path": "experiments/v2/x.py",
                            "script_sha256": "b" * 64,
                            "dataset_hashes": {"d": "c" * 64},
                        }
                    }
                ),
                encoding="utf-8",
            )

        expect_code("v2_dry_run", _add_v2_dry_run, "ERR_DRY_RUN_ARTIFACT")

        def _add_outcome_guard(r: Path) -> None:
            (r / "experiments" / "v2").mkdir(parents=True, exist_ok=True)
            (r / "experiments" / "v2" / "bad.py").write_text(
                "def check(acc: float) -> None:\n    if acc < 0.9:\n        raise ValueError('bad')\n",
                encoding="utf-8",
            )

        expect_code("outcome_guard", _add_outcome_guard, "ERR_OUTCOME_GUARD")

        expect_code(
            "unpinned_header_dim",
            lambda r: (r / "docs" / "REPORT.md").write_text(
                (r / "docs" / "REPORT.md").read_text(encoding="utf-8")
                + "\n## Ablation at d=16 and N=200\n",
                encoding="utf-8",
            ),
            "ERR_UNPINNED_HEADER_DIM",
        )

        expect_code(
            "forbidden_claim",
            lambda r: (r / "README.md").write_text(
                (r / "README.md").read_text(encoding="utf-8") + "\nREADY TO FREEZE.\n",
                encoding="utf-8",
            ),
            "ERR_FORBIDDEN_CLAIM",
        )

        # "formally verified" in any case and with any spacing, a line break included
        for claim_lbl, claim_rel, claim_txt in (
            ("forbidden_claim_formally_verified", "README.md", "\nThe runtime is formally verified.\n"),
            ("forbidden_claim_formally_verified_case", "docs/REPORT.md", "\nA FORMALLY  Verified runtime.\n"),
            ("forbidden_claim_formally_verified_tab_and_hyphen", "README.md", "\nA formally\t-  verified runtime.\n"),
            ("forbidden_claim_formally_verified_line_break", "docs/REPORT.md", "\nThe runtime is formally\nverified.\n"),
            # markup between the two words
            ("forbidden_claim_formally_verified_bold", "README.md", "\nThe runtime is **formally** verified.\n"),
            ("forbidden_claim_formally_verified_tag", "docs/REPORT.md", "\nThe runtime is formally\n<em>verified</em>.\n"),
        ):
            expect_code(
                claim_lbl,
                lambda r, cr=claim_rel, ct=claim_txt: (r / cr).write_text(
                    (r / cr).read_text(encoding="utf-8") + ct, encoding="utf-8"
                ),
                "ERR_FORBIDDEN_CLAIM",
            )
        # a different word that only ends the same way is not a claim
        for plain_txt in ("checked informally; verified by hand", "informally verified", "formally stated and verified"):
            if FORBIDDEN_CLAIM_RE.search(plain_txt) or forbidden_claims_spanning_lines(plain_txt):
                failures.append(f"SELF_TEST_FALSE_POSITIVE[forbidden_claim]: {plain_txt!r}")
        # the pattern itself: every joint it knows, and a blank line, which splits a phrase
        failures.extend(forbidden_claim_probe_failures())

        # 15. Broadened UNPINNED_HEADER_DIM_RE probes (\in {64,256}, \le 1000, 64-D)
        for hdr_lbl, hdr_line in (
            ("header_dim_in_set", "\n## Facet sweep $m \\in \\{64,256\\}$\n"),
            ("header_dim_le", "\n## Calibration $N_{\\mathrm{cal}} \\le 1000$\n"),
            ("header_dim_dash_d", "\n## Subspace 64-D transport\n"),
        ):
            expect_code(
                hdr_lbl,
                lambda r, hl=hdr_line: (r / "docs" / "REPORT.md").write_text(
                    (r / "docs" / "REPORT.md").read_text(encoding="utf-8") + hl,
                    encoding="utf-8",
                ),
                "ERR_UNPINNED_HEADER_DIM",
            )

        # 16. Missing manifest-listed artifact and unmanifested results/v2/*.json probes
        def _setup_clean_v2_manifest_tree(
            r: Path, *, drop_log: bool = False, add_rogue: bool = False, with_proof: bool = True
        ) -> None:
            (r / "results" / "v2" / "provenance").mkdir(parents=True, exist_ok=True)
            (r / "experiments" / "v2").mkdir(parents=True, exist_ok=True)
            sp = r / "experiments" / "v2" / "exp_clean.py"
            sp.write_text("x = 1\n", encoding="utf-8")
            s_sha = hashlib.sha256(sp.read_bytes()).hexdigest()
            # The tree has no .git, so the commit binding is settled by a committed
            # git-object proof; without one the binding is an error (probe 18 below).
            fixture_commit = (
                write_fixture_commit_proof(r, ["experiments/v2/exp_clean.py"]) if with_proof else "a" * 40
            )
            art_path = r / "results" / "v2" / "clean.json"
            art_path.write_text(
                json.dumps(
                    {
                        "provenance": {
                            "is_dry_run": False,
                            "git_dirty": False,
                            "git_commit": fixture_commit,
                            "script_path": "experiments/v2/exp_clean.py",
                            "script_sha256": s_sha,
                            "dataset_hashes": {"d": "b" * 64},
                        }
                    }
                ),
                encoding="utf-8",
            )
            log_path = r / "results" / "v2" / "provenance" / "cloud_pod_run.log"
            log_bytes = b"ok\n"
            if not drop_log:
                log_path.write_bytes(log_bytes)
            art_bytes = art_path.read_bytes()
            man = {
                "artifacts": {
                    "results/v2/clean.json": {
                        "bytes": len(art_bytes),
                        "sha256": hashlib.sha256(art_bytes).hexdigest(),
                    },
                    "results/v2/provenance/cloud_pod_run.log": {
                        "bytes": len(log_bytes),
                        "sha256": hashlib.sha256(log_bytes).hexdigest(),
                    },
                }
            }
            (r / "results" / "v2" / "provenance" / "manifest.json").write_text(
                json.dumps(man), encoding="utf-8"
            )
            if add_rogue:
                (r / "results" / "v2" / "rogue.json").write_text(
                    art_path.read_text(encoding="utf-8"), encoding="utf-8"
                )

        with tempfile.TemporaryDirectory() as clean_v2_tmp:
            cv2 = Path(clean_v2_tmp) / "repo"
            _write_synthetic_fixture(cv2)
            _setup_clean_v2_manifest_tree(cv2)
            cv2_errs = verify_v2_provenance(cv2)
            if cv2_errs:
                failures.append(f"SELF_TEST_V2_MANIFEST_CLEAN_FAILED: {cv2_errs}")

        expect_code(
            "missing_manifest_artifact",
            lambda r: _setup_clean_v2_manifest_tree(r, drop_log=True),
            "ERR_MISSING_MANIFEST_ARTIFACT",
        )
        expect_code(
            "unmanifested_v2_json",
            lambda r: _setup_clean_v2_manifest_tree(r, add_rogue=True),
            "ERR_UNMANIFESTED_V2_ARTIFACT",
        )

        # 17. Shape-based PRIVATE_LEAK_RE & git-commit provenance binding probes
        expect_code(
            "private_host_leak_shape",
            lambda r: (r / "docs" / "REPORT.md").write_text(
                (r / "docs" / "REPORT.md").read_text(encoding="utf-8")
                + "\nHost: "
                + ".".join(("box", "local"))
                + "\n",
                encoding="utf-8",
            ),
            "ERR_PRIVATE_HOST_LEAK",
        )
        with tempfile.TemporaryDirectory() as git_tmp:
            gr = Path(git_tmp) / "repo"
            _write_synthetic_fixture(gr)
            (gr / "experiments" / "v2").mkdir(parents=True, exist_ok=True)
            (gr / "results" / "v2" / "provenance").mkdir(parents=True, exist_ok=True)
            sp = gr / "experiments" / "v2" / "exp_clean.py"
            sp.write_text("x = 1\n", encoding="utf-8")
            g_env = {
                **os.environ,
                "GIT_CONFIG_GLOBAL": "/dev/null",
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
            }
            subprocess.run(["git", "init", "-q"], cwd=str(gr), env=g_env, check=True)
            subprocess.run(["git", "add", "experiments/v2/exp_clean.py"], cwd=str(gr), env=g_env, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "c1"], cwd=str(gr), env=g_env, check=True)
            c1_sha = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=str(gr), env=g_env, capture_output=True, text=True, check=True
            ).stdout.strip()
            sp.write_text("x = 2\n", encoding="utf-8")
            subprocess.run(["git", "add", "experiments/v2/exp_clean.py"], cwd=str(gr), env=g_env, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "c2"], cwd=str(gr), env=g_env, check=True)
            s2_sha = hashlib.sha256(sp.read_bytes()).hexdigest()
            art_g = gr / "results" / "v2" / "clean.json"
            art_g.write_text(
                json.dumps(
                    {
                        "provenance": {
                            "is_dry_run": False,
                            "git_dirty": False,
                            "git_commit": c1_sha,
                            "script_path": "experiments/v2/exp_clean.py",
                            "script_sha256": s2_sha,
                            "dataset_hashes": {"d": "b" * 64},
                        }
                    }
                ),
                encoding="utf-8",
            )
            art_gb = art_g.read_bytes()
            log_gb = b"ok\n"
            (gr / "results" / "v2" / "provenance" / "cloud_pod_run.log").write_bytes(log_gb)
            (gr / "results" / "v2" / "provenance" / "manifest.json").write_text(
                json.dumps(
                    {
                        "artifacts": {
                            "results/v2/clean.json": {
                                "bytes": len(art_gb),
                                "sha256": hashlib.sha256(art_gb).hexdigest(),
                            },
                            "results/v2/provenance/cloud_pod_run.log": {
                                "bytes": len(log_gb),
                                "sha256": hashlib.sha256(log_gb).hexdigest(),
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            mismatch_errs = verify_v2_provenance(gr)
            if not any(e.startswith("ERR_PROVENANCE_COMMIT_SCRIPT_MISMATCH") for e in mismatch_errs):
                failures.append(f"SELF_TEST_MISSED_COMMIT_SCRIPT_MISMATCH: {mismatch_errs}")
            # The gates also put every binding that git history settled to the committed proof
            # files alone. This repository has none, and the second pass must say so.
            need_errs = verify_v2_provenance(gr, require_proof_bundle=True)
            if not any(e.startswith("ERR_PROVENANCE_PROOF_MISSING") for e in need_errs):
                failures.append(f"SELF_TEST_MISSED_PROOF_BUNDLE_REQUIREMENT: {need_errs}")

        # 18. Commit bindings in a tree with no .git: a commit that neither git history nor a
        #     committed proof holds, and a proof with one changed byte, must both fail.
        expect_code(
            "commit_binding_without_git_or_proof",
            lambda r: _setup_clean_v2_manifest_tree(r, with_proof=False),
            "ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT",
        )

        def _flip_first_byte(path: Path) -> None:
            raw_b = bytearray(path.read_bytes())
            raw_b[0] ^= 0x01
            path.write_bytes(bytes(raw_b))

        def _tamper_proof(r: Path, sub_dir: str) -> None:
            _setup_clean_v2_manifest_tree(r)
            hist_dir = r / "results" / "v2" / "provenance" / "history" / sub_dir
            _flip_first_byte(sorted(hist_dir.iterdir())[0])

        expect_code("proof_commit_object_tampered", lambda r: _tamper_proof(r, "commits"), "ERR_PROVENANCE_PROOF_INVALID")
        expect_code("proof_tree_object_tampered", lambda r: _tamper_proof(r, "trees"), "ERR_PROVENANCE_PROOF_INVALID")

        def _script_drifted_after_proof(r: Path) -> None:
            _setup_clean_v2_manifest_tree(r)
            (r / "experiments" / "v2" / "exp_clean.py").write_text("x = 3\n", encoding="utf-8")

        expect_code("proof_script_bytes_changed", _script_drifted_after_proof, "ERR_PROVENANCE_PROOF_INVALID")

    # If the live repository already has README.md, docs/REPORT.md, and docs/metrics.md,
    # run --check on live_root AND mutate every single live pin by 1 digit!
    if live_root is not None:
        required_live = [
            live_root / "README.md",
            live_root / "docs" / "REPORT.md",
            live_root / "docs" / "metrics.md",
        ]
        if all(p.is_file() for p in required_live):
            live_errs = check_repo(live_root)
            if live_errs:
                failures.append(f"LIVE_REPO_CHECK_FAILED: {live_errs}")
                return failures

            _, occurrences = check_metric_pins(live_root)
            if not occurrences:
                failures.append("LIVE_REPO_NO_OCCURRENCES")
                return failures

            with tempfile.TemporaryDirectory() as live_tmp:
                scratch = Path(live_tmp) / "live_copy"
                (scratch / "docs").mkdir(parents=True, exist_ok=True)
                (scratch / "results").mkdir(parents=True, exist_ok=True)
                for doc_rel in ("README.md", "docs/REPORT.md", "docs/PCR_SPEC.md", "docs/metrics.md"):
                    src_p = live_root / doc_rel
                    if src_p.is_file() and not src_p.is_symlink():
                        (scratch / doc_rel).write_bytes(src_p.read_bytes())
                referenced_sources = {
                    occ.source for occ in occurrences if occ.source.startswith("results/")
                }
                for src_rel in sorted(referenced_sources):
                    src_p = live_root / src_rel
                    if src_p.is_file() and not src_p.is_symlink():
                        dest_p = scratch / src_rel
                        dest_p.parent.mkdir(parents=True, exist_ok=True)
                        dest_p.write_bytes(src_p.read_bytes())

                shared_json_cache: dict[str, Any] = {}
                shared_metrics_cache: dict[str, dict[str, Any]] = {}
                orig_by_doc: dict[str, Tuple[str, List[str]]] = {}
                for doc_rel in {occ.doc_rel for occ in occurrences}:
                    t_file = scratch / doc_rel
                    o_text = t_file.read_text(encoding="utf-8")
                    orig_by_doc[doc_rel] = (o_text, o_text.splitlines(keepends=True))

                # Change every pinned number by one digit and require a report for each of them.
                # Lines are checked independently of each other, so one pass can change one pin on
                # each line: pass r of a document changes the r-th pin of every line that has one.
                # Each changed pin must be named in an error of its own, with its line, and no
                # unchanged pin may be reported. The first pin of each document is also changed alone.
                passes: list[list[PinOccurrence]] = []
                for doc_rel in sorted(orig_by_doc):
                    pins_by_line: dict[int, list[PinOccurrence]] = {}
                    for occ in occurrences:
                        if occ.doc_rel == doc_rel:
                            pins_by_line.setdefault(occ.line_no, []).append(occ)
                    passes.append([next(o for o in occurrences if o.doc_rel == doc_rel)])
                    for rank in range(max(len(pins) for pins in pins_by_line.values())):
                        passes.append([pins[rank] for pins in pins_by_line.values() if len(pins) > rank])

                changed_alone = len(orig_by_doc)
                if sum(len(changed) for changed in passes) != len(occurrences) + changed_alone:
                    failures.append("LIVE_PIN_PASSES_INCOMPLETE")

                for changed in passes:
                    doc_rel = changed[0].doc_rel
                    target_file = scratch / doc_rel
                    orig_text, orig_lines = orig_by_doc[doc_rel]
                    mut_lines = list(orig_lines)
                    want: dict[str, PinOccurrence] = {}
                    for occ in changed:
                        orig_line = orig_lines[occ.line_no - 1]
                        mut_tok = mutate_token_by_one_digit(occ.token)
                        mut_lines[occ.line_no - 1] = (
                            orig_line[: occ.tok_start] + mut_tok + orig_line[occ.tok_end :]
                        )
                        want[
                            f"ERR_PIN_VALUE_MISMATCH: {doc_rel}:{occ.line_no}: rendered {mut_tok!r} != "
                            f"pinned {occ.token!r} ({occ.source}#{occ.selector})"
                        ] = occ
                    target_file.write_text("".join(mut_lines), encoding="utf-8")
                    try:
                        mut_errs, _ = check_metric_pins(
                            scratch,
                            doc_rels=(doc_rel,),
                            optional_doc_rels=(),
                            preloaded_json_cache=shared_json_cache,
                            preloaded_metrics_cache=shared_metrics_cache,
                        )
                    finally:
                        target_file.write_text(orig_text, encoding="utf-8")
                    for message, occ in want.items():
                        if message not in mut_errs:
                            failures.append(
                                f"LIVE_PIN_SURVIVED: {occ.doc_rel}:{occ.line_no} {occ.token!r} "
                                f"({occ.source}#{occ.selector})"
                            )
                    for err in mut_errs:
                        if err not in want:
                            failures.append(f"LIVE_PIN_UNEXPECTED_ERROR: {err}")

    return failures


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Repository root path")
    parser.add_argument("--check", action="store_true", help="Verify repository hygiene and report pins")
    parser.add_argument("--self-test", action="store_true", help="Run negative-control & 1-digit drift self-tests")
    args = parser.parse_args(argv)

    if not args.check and not args.self_test:
        parser.error("must specify --check and/or --self-test")

    root = args.root.resolve()
    if args.self_test:
        st_failures = run_self_test(live_root=root)
        if st_failures:
            for f in st_failures:
                print(f"[FAIL] {f}", file=sys.stderr)
            return 1
        print("[OK] check_report_pins --self-test passed (synthetic probes + live 1-digit drift sweep)")

    if args.check:
        prov_stats: Dict[str, Any] = {}
        errs = check_repo(root, provenance_stats=prov_stats)
        print(format_provenance_status_line(prov_stats))
        bundle_line = format_proof_bundle_status_line(prov_stats)
        if bundle_line is not None:
            print(bundle_line)
        if errs:
            for e in errs:
                print(f"[FAIL] {e}", file=sys.stderr)
            return 1
        _, occs = check_metric_pins(root)
        print(f"[OK] check_report_pins --check passed ({len(occs)} pinned metrics verified, 0 bytecode/identifier issues)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
