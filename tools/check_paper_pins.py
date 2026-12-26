#!/usr/bin/env python3
"""Mechanical LaTeX monograph pin, Lean-identifier, BibTeX, and AutoTeX gate.

Pure-stdlib validator enforcing:
1. Repository bytecode & symlink hygiene: walks ``root`` with ``followlinks=True``
   and rejects any ``.pyc``/``.pyo`` file (case-insensitive) or ``__pycache__``
   directory (real or symlinked, including broken symlinks).
2. Primary-source verified bibliography: cross-checks ``paper/references.bib``
   against ``paper/bib_verification.json`` (1-to-1 key bijection, ASCII AutoTeX
   safety, HTTP 200 primary arXiv/DOI/RFC records, year & identifier match) and
   resolves every ``\\cite{...}`` key in ``.tex`` files.
3. Generated ``\\PinDef`` verification: validates every
   ``\\PinDef{<slug>}{<tex_val>}{<source>#<selector>}{<fmt>}`` in
   ``paper/generated/pins.tex`` (when present) against ``results/*.json`` and
   ``docs/metrics.md`` after unescaping ``\\%`` -> ``%`` (plus live 1-digit
   mutation sweep in ``--self-test``).
4. Hand-authored ``.tex`` verification: supports both ``\\Pin{<slug>}`` and inline
   ``<literal>% pin: <source>#<selector> [fmt=<spec>]``, rejects unpinned floats,
   scientific notation, and percentages in prose/captions/tables while allowing
   legitimate TeX layout dimensions, resolves every ``\\LeanId{...}`` and
   ``Platonic.*`` symbol against ``docs/metrics.md`` unioned with public
   declarations/constructors/modules parsed from ``Platonic/**/*.lean``, and
   rejects non-AutoTeX packages/primitives (``fontspec``, ``unicode-math``,
   ``minted``, ``\\write18``).

Usage:
    python3 -I -B tools/check_paper_pins.py --check [--root DIR]
    python3 -I -B tools/check_paper_pins.py --self-test [--root DIR]
    python3 -I -B tools/check_paper_pins.py --file paper/sections/01_introduction.tex [--root DIR]
"""

import posix
import sys

if __name__ == "__main__" and not (sys.flags.isolated and sys.flags.dont_write_bytecode):
    posix.execv(sys.executable, [sys.executable, "-I", "-B", *sys.argv])

sys.dont_write_bytecode = True

import argparse
from fractions import Fraction
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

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

INFRA_PRUNE_DIRS = frozenset({".git", ".venv", ".lake", ".pytest_cache"})
BYTECODE_SUFFIXES = frozenset({".pyc", ".pyo"})

SLUG_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
PINDEF_LINE_RE = re.compile(
    r"^\s*\\PinDef\{([A-Za-z][A-Za-z0-9_]*)\}\{([^{}\n]*)\}\{([^#{}\s]+)#([^{}\n]+?)\}\{([^{}\n]*)\}\s*$"
)
PINDEF_MACRO_DEF_RE = re.compile(
    r"^\s*\\(?:newcommand|renewcommand|providecommand)\*?\s*\{\\PinDef\}"
)

PIN_CALL_RE = re.compile(r"\\Pin\{([^{}\n]*)\}")
LEAN_ID_CALL_RE = re.compile(r"\\LeanId\{([^{}\n]*)\}")
PLATONIC_IDENT_RE = re.compile(r"\bPlatonic(?:\.[A-Za-z_][A-Za-z0-9_']*)+")
PLATONIC_WILDCARD_RE = re.compile(r"\bPlatonic\.\\?\*")

INLINE_TEX_PIN_RAW_RE = re.compile(r"^%\s*pin\b")
INLINE_TEX_PIN_RE = re.compile(
    r"^%\s*pin:\s*([^#\s]+)#(\S+)(?:\s+fmt=(\S+))?\s*$"
)
VALUE_BEFORE_TEX_PIN_RE = re.compile(
    r"(?<![A-Za-z0-9_.,\-+])"
    r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?(?:\\%|%)?|\btrue\b|\bfalse\b|\bTrue\b|\bFalse\b)"
    r"(?:[}$]|\s)*$"
)
# A reader takes a digit, a sign, a percent sign, an exponent or a second pinned value directly beside a
# pinned value for a part of it. Two hyphens print a dash, as in a range, and a hyphen after a letter joins
# words, as in rank-4.
_OPENING_BEFORE_PIN = r"(?:[{$]|\\(?:text(?:bf|it|rm|sf|tt)|emph|math(?:bf|it|rm))\{)*$"
JOINED_BEFORE_TEX_PIN_RE = re.compile(
    r"(?:(?<![-A-Za-z])[-+]|\d(?:[0-9.,]|\{[.,]\})*)" + _OPENING_BEFORE_PIN
)
# TeX drops the spaces of a formula. There a sign at the start, after an opening bracket, a comma or a
# relation belongs to the value behind it, with or without a space. `\,`, `\;` and `\:` are spaces.
SIGN_IN_FORMULA_RE = re.compile(
    r"(?:[$=<>(\[{]|(?<!\\)[,;:]"
    r"|\\(?:approx|sim|simeq|equiv|neq?|leq?|geq?|in|to|times|cdot|pm|mp|q?quad)(?![A-Za-z]))"
    r"(?:\s|\\[,;:! ])*\{?[-+]\}?(?:\s|\\[,;:! ])*" + _OPENING_BEFORE_PIN
)
# An escaped character such as `\$`, or a whole formula `$...$` or `$$...$$`.
CLOSED_FORMULA_RE = re.compile(r"\\.|\$\$(?:\\.|[^$\\])*\$\$|\$(?:\\.|[^$\\])+\$")
JOINED_AFTER_TEX_PIN_RE = re.compile(
    r"[}$]*(?:(?:[.,]|\{[.,]\})?\d|(?:[\s~{}$]|\\[,;:! ])*\\%|[eE][+-]?\d|\\Pin\{)"
)

VALID_INT_FMT_RE = re.compile(r"^[+-]?,?d$")
VALID_FLOAT_FMT_RE = re.compile(r"^[+-]?,?\.(?:[0-9]|[1-9][0-9])[fFeE%]$")

CITE_CMD_RE = re.compile(
    r"\\(?:cite[a-zA-Z*]*|nocite)\s*(?:\[[^\]\n]*\]\s*)*\{([^{}\n]*)\}"
)
USEPACKAGE_CMD_RE = re.compile(
    r"\\(?:usepackage|RequirePackage)\s*(?:\[[^\]\n]*\]\s*)*\{([^{}\n]*)\}"
)
FORBIDDEN_PACKAGES = frozenset(
    {
        "fontspec",
        "unicode-math",
        "minted",
        "luacode",
        "luatextra",
        "xunicode",
        "xltxtra",
        "shellesc",
        "svg",
    }
)
WRITE18_RE = re.compile(r"\\write18\b")

VERBATIM_ENV_NAMES = frozenset({"lstlisting", "verbatim"})
MASKED_ENV_NAMES = VERBATIM_ENV_NAMES | {"tikzpicture"}

DEFINECOLOR_RE = re.compile(
    r"\\(?:definecolor|colorlet)\s*\{[^{}\n]*\}(?:\s*\{[^{}\n]*\}){1,2}"
)
SPACING_CMD_RE = re.compile(
    r"\\(?:vspace|hspace|kern|mkern)\*?\s*\{[^{}\n]*\}"
    r"|\\(?:setlength|addtolength)\s*\{[^{}\n]*\}\s*\{[^{}\n]*\}"
    r"|\\renewcommand\*?\s*\{\\(?:arraystretch|baselinestretch)\}\s*\{[^{}\n]*\}"
    r"|\\linespread\s*\{[^{}\n]*\}"
)
STRUCTURAL_CMD_RE = re.compile(
    r"\\(?:cite[a-zA-Z*]*|nocite|ref|cref|Cref|eqref|autoref|pageref|label|"
    r"input|include|bibliography|bibliographystyle|usepackage|RequirePackage|"
    r"documentclass|Pin|LeanId|url)\s*(?:\[[^\]\n]*\]\s*)*\{[^{}\n]*\}"
    r"|\\href\s*\{[^{}\n]*\}"
)
BRACKET_OPT_RE = re.compile(r"\[([^\]\n]*)\]")
LAYOUT_KV_IN_BRACKETS_RE = re.compile(
    r"\b(?:scale|opacity|line\s*width|width|height|totalheight|trim|angle|"
    r"inner\s*sep|outer\s*sep|minimum\s*width|minimum\s*height|node\s*distance|"
    r"xshift|yshift|rounded\s*corners|row\s*sep|column\s*sep|topmargin|"
    r"bottommargin|leftmargin|rightmargin|margin|itemsep|topsep|parsep|"
    r"partopsep|labelsep|tabcolsep|aboveskip|belowskip|baselinestretch|stretch|"
    r"boxrule|arc|left|right|top|bottom|boxsep)\s*=\s*[^,\]\n]+"
)
# A length has its unit directly after the number. After a space, `in` is a word of the sentence.
TEX_DIM_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"[+-]?(?:\d+\.\d+|\d+|\.\d+)(?:true)?(?:pt|bp|mm|cm|in|ex|em|mu|dd|cc|sp)\b"
)
TEX_DIM_MACRO_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"[+-]?(?:\d+\.\d+|\d+|\.\d+)\s*"
    r"\\(?:textwidth|linewidth|columnwidth|baselineskip|textheight|paperwidth|"
    r"paperheight|hsize|vsize|emergencystretch|hfuzz|vfuzz|tabcolsep|"
    r"arraycolsep|fboxsep|fboxrule)\b"
)
ALLOWED_VERSION_TEX_RE = re.compile(
    r"\b(?:Lean(?:\s|~)+(?=4\.)|lean4:|Rust(?:\s|~)*(?:>=|>|==)?\s*(?=1\.)|rustc(?:\s|~)+(?=1\.)|"
    r"Cargo(?:\s|~)+(?=1\.)|Python(?:\s|~)*(?:>=|>|==)?\s*(?=3\.)|CUDA(?:\s|~)+|"
    r"PyTorch(?:\s|~)+|RFC(?:\s|~)+|RAIL(?:\s|~)+|CC(?:\s|~)+BY(?:(?:-|~|\s)+[A-Z]+)*(?:\s|~)+|v)\d+\.\d+(?:\.\d+)?\b"
    r"|\barXiv:\d{4}\.\d{4,5}(?:v\d+)?\b"
    r"|\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b"
)
# A number with a decimal point (also set as `0{.}5`), an exponent or a percent sign. The zero
# before the point may be missing, letters may follow (`0.81s`), and a space or a tie may stand
# before `\%`. Not matched: a number joined to a word before it (`Qwen2.5`, `Apache-2.0`), a number
# directly before a full stop, and a commit id such as `83e00e4`.
UNPINNED_TEX_METRIC_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_.\-])|(?<=--))"
    r"(?!" + MODEL_SIZE_NAME + r")"
    r"[+-]?(?:\d*(?:\.|\{\.\})\d+(?:[eE][+-]?\d+)?(?:\\?%)?(?![0-9.])"
    r"|\d+[eE][+-]?\d+(?:\\?%)?(?![0-9a-f.])"
    r"|\d+(?:[\s~${}]|\\[,;:! ])*\\?%(?!\.))"
)
TEX_HEADING_OR_CAPTION_RE = re.compile(
    r"\\(?:section|subsection|subsubsection|paragraph|caption)\*?\s*(?:\[[^\]]*\])?\s*\{"
)
TEX_CAPTION_RE = re.compile(r"\\caption\*?\s*(?:\[[^\]]*\])?\s*\{")

_SELECTOR_STEP_RE = re.compile(r"\.?([^.\[\]]+)|\[([^\[\]]+)\]")


def _read_checked_file(root: Path, rel_path: str, errors: List[str]) -> Optional[str]:
    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts:
        errors.append(f"ERR_PATH_TRAVERSAL: {rel_path}")
        return None
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            errors.append(f"ERR_SYMLINKED_FILE: {rel_path} traverses symlink { _rel(cur, root) }")
            return None
    if not cur.is_file():
        errors.append(f"ERR_MISSING_REQUIRED_FILE: {rel_path}")
        return None
    try:
        return cur.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        errors.append(f"ERR_READ_FAILED: {rel_path}: {exc}")
        return None


def check_bytecode_hygiene(root: Path) -> List[str]:
    """Walk ``root`` with ``followlinks=True`` and flag any ``.pyc`` or ``__pycache__``.

    In a git working tree the walk does not descend into directories that an ignore rule
    names or into virtual environments under which git tracks no file (see
    ``hygiene_walk_skips_dir``); a ``__pycache__`` directory is reported wherever the walk
    meets one. Without ``.git`` every directory is walked.
    """
    errors: List[str] = []
    if not root.exists():
        return [f"ERR_MISSING_ROOT: {root} does not exist"]
    if root.is_symlink():
        return [f"ERR_SYMLINKED_ROOT: {root} must not be a symlink"]

    root_resolved = root.resolve()
    visited_inodes: Set[Tuple[int, int]] = set()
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
            errors.append(f"ERR_SYMLINK_CYCLE: {_rel(cur_path, root)}")
            dirs[:] = []
            continue
        visited_inodes.add(inode_key)

        is_repo_top = cur_path.resolve() == root_resolved
        kept_dirs: List[str] = []

        for d in sorted(dirs):
            dpath = cur_path / d
            rel_d = _rel(dpath, root)
            if d.lower() == "__pycache__":
                if dpath.is_symlink():
                    errors.append(f"ERR_SYMLINKED_PYCACHE: {rel_d}")
                else:
                    errors.append(f"ERR_PYCACHE_DIR: {rel_d}")
                continue

            if is_repo_top and d in INFRA_PRUNE_DIRS:
                if dpath.is_symlink():
                    errors.append(f"ERR_SYMLINKED_INFRA_DIR: {rel_d}")
                continue

            if dpath.is_symlink() and not dpath.exists():
                continue

            if hygiene_walk_skips_dir(dpath, rel_d, ignored_dirs, tracked_dirs):
                continue

            kept_dirs.append(d)

        dirs[:] = kept_dirs

        for fname in sorted(files):
            fpath = cur_path / fname
            rel_f = _rel(fpath, root)
            if fname.lower() == "__pycache__":
                if fpath.is_symlink():
                    errors.append(f"ERR_SYMLINKED_PYCACHE: {rel_f}")
                else:
                    errors.append(f"ERR_PYCACHE_DIR: {rel_f}")
                continue
            if Path(fname).suffix.lower() in BYTECODE_SUFFIXES:
                errors.append(f"ERR_BYTECODE_FILE: {rel_f}")

    return errors


def parse_metrics_md(metrics_text: str) -> Dict[str, Any]:
    """Parse ``docs/metrics.md`` into ``check_report_pins``-compatible selectors."""
    data: Dict[str, Any] = {}
    mod_count = 0
    nonroot_mod_count = 0
    headline_sections = 0

    row4_re = re.compile(
        r"^\|\s*`?([A-Za-z0-9_.']+)`?\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|$"
    )
    row5_re = re.compile(
        r"^\|\s*`?([A-Za-z0-9_.']+)`?\s*\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|$"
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
            name, g, c, cl = (
                m5.group(1),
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


def resolve_json_selector(obj: Any, selector: str) -> Tuple[bool, Any]:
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


def format_pinned_value(val: Any, fmt_spec: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Format an authoritative JSON/metrics leaf into its exact expected string (unescaped)."""
    if fmt_spec == "":
        fmt_spec = None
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


def _strip_lean_comments(src: str) -> str:
    out: List[str] = []
    i, n, depth = 0, len(src), 0
    while i < n:
        if depth == 0 and src[i : i + 2] == "--":
            while i < n and src[i] != "\n":
                i += 1
        elif src[i : i + 2] == "/-":
            depth += 1
            i += 2
        elif depth > 0 and src[i : i + 2] == "-/":
            depth -= 1
            i += 2
        else:
            if depth == 0 or src[i] == "\n":
                out.append(src[i])
            i += 1
    return "".join(out)


_LEAN_PUB_DECL_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:noncomputable\s+)?(theorem|def|abbrev|structure|inductive|class)\s+([A-Za-z_][A-Za-z0-9_']*)"
)
_LEAN_NS_RE = re.compile(r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_.']*)\s*$")
_LEAN_SEC_RE = re.compile(r"^\s*section(?:\s+([A-Za-z_][A-Za-z0-9_.']*))?\s*$")
_LEAN_END_RE = re.compile(r"^\s*end(?:\s+([A-Za-z_][A-Za-z0-9_.']*))?\s*$")
_LEAN_CTOR_RE = re.compile(r"^\s*\|\s*([A-Za-z_][A-Za-z0-9_']*)\b")
_LEAN_EXPORT_RE = re.compile(
    r"export\s+([A-Za-z_][A-Za-z0-9_.']*)\s*\(([^)]*)\)", re.MULTILINE
)


def build_valid_lean_symbols(root: Path, errors: List[str]) -> Tuple[Set[str], Set[str]]:
    """Return ``(qualified_platonic_symbols, unqualified_public_symbols)``."""
    qualified: Set[str] = {"Platonic"}
    unqualified: Set[str] = {"Platonic"}

    metrics_text = _read_checked_file(root, "docs/metrics.md", errors)
    if metrics_text is None:
        return qualified, unqualified

    for ident in PLATONIC_IDENT_RE.findall(metrics_text):
        qualified.add(ident)
        parts = ident.split(".")
        for k in range(2, len(parts) + 1):
            # Register module prefixes present in MODULE rows via explicit scan below;
            # here register leaf names as valid unqualified symbols.
            pass
        unqualified.add(parts[-1])

    for m_line in re.finditer(r"^\|\s*`(Platonic(?:\.[A-Za-z0-9_']+)*)`\s*\|", metrics_text, re.MULTILINE):
        mod_id = m_line.group(1)
        qualified.add(mod_id)
        unqualified.add(mod_id.split(".")[-1])

    if (root / "Platonic.lean").is_file() and not (root / "Platonic.lean").is_symlink():
        qualified.add("Platonic.lean")

    platonic_dir = root / "Platonic"
    lean_files: List[Path] = []
    if (root / "Platonic.lean").is_file() and not (root / "Platonic.lean").is_symlink():
        lean_files.append(root / "Platonic.lean")
    if platonic_dir.is_dir() and not platonic_dir.is_symlink():
        for dirpath, dirs, files in os.walk(platonic_dir, topdown=True, followlinks=False):
            dirs.sort()
            for fn in sorted(files):
                if fn.endswith(".lean"):
                    p = Path(dirpath) / fn
                    if not p.is_symlink():
                        lean_files.append(p)

    for lf in lean_files:
        rel_lf = lf.relative_to(root).as_posix()
        if rel_lf == "Platonic.lean":
            mod_name = "Platonic"
        else:
            mod_name = rel_lf[:-5].replace("/", ".")
        qualified.add(mod_name)
        unqualified.add(mod_name.split(".")[-1])

        try:
            raw_src = lf.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        clean_src = _strip_lean_comments(raw_src)

        scope_stack: List[Tuple[str, str]] = []
        current_inductive: Optional[Tuple[str, str]] = None

        def _active_ns() -> str:
            ns_parts = [val for kind, val in scope_stack if kind == "namespace" and val]
            return ".".join(ns_parts) if ns_parts else mod_name

        for line in clean_src.splitlines():
            if m_ns := _LEAN_NS_RE.match(line):
                scope_stack.append(("namespace", m_ns.group(1)))
                current_inductive = None
                continue
            if m_sec := _LEAN_SEC_RE.match(line):
                scope_stack.append(("section", m_sec.group(1) or ""))
                current_inductive = None
                continue
            if _LEAN_END_RE.match(line):
                if scope_stack:
                    scope_stack.pop()
                current_inductive = None
                continue

            stripped = line.lstrip()
            if stripped.startswith("private ") or stripped.startswith("local "):
                current_inductive = None
                continue

            if m_decl := _LEAN_PUB_DECL_RE.match(line):
                kind, dname = m_decl.group(1), m_decl.group(2)
                ns = _active_ns()
                unqualified.add(dname)
                if ns.startswith("Platonic"):
                    qualified.add(f"{ns}.{dname}")
                if mod_name.startswith("Platonic"):
                    qualified.add(f"{mod_name}.{dname}")
                if kind == "inductive":
                    current_inductive = (ns, dname)
                else:
                    current_inductive = None
                continue

            if current_inductive is not None:
                if m_ctor := _LEAN_CTOR_RE.match(line):
                    cname = m_ctor.group(1)
                    ins, ind_name = current_inductive
                    unqualified.add(cname)
                    unqualified.add(f"{ind_name}.{cname}")
                    if ins.startswith("Platonic"):
                        qualified.add(f"{ins}.{ind_name}.{cname}")
                        qualified.add(f"{ins}.{cname}")
                    if mod_name.startswith("Platonic"):
                        qualified.add(f"{mod_name}.{ind_name}.{cname}")
                        qualified.add(f"{mod_name}.{cname}")
                    continue
                if stripped and not stripped.startswith("deriving"):
                    current_inductive = None

        # Also harvest `export SrcNS (a b c)` blocks paired with their enclosing namespace.
        active_scopes: List[Tuple[str, str]] = []
        lines_with_offsets = clean_src.splitlines(keepends=True)
        line_starts: List[Tuple[int, str]] = []
        cur_off = 0
        for ln in lines_with_offsets:
            if m_ns := _LEAN_NS_RE.match(ln):
                active_scopes.append(("namespace", m_ns.group(1)))
            elif m_sec := _LEAN_SEC_RE.match(ln):
                active_scopes.append(("section", m_sec.group(1) or ""))
            elif _LEAN_END_RE.match(ln) and active_scopes:
                active_scopes.pop()
            ns_now = ".".join(v for k, v in active_scopes if k == "namespace" and v) or mod_name
            line_starts.append((cur_off, ns_now))
            cur_off += len(ln)

        for em in _LEAN_EXPORT_RE.finditer(clean_src):
            exp_pos = em.start()
            enclosing_ns = mod_name
            for st_off, ns_val in line_starts:
                if st_off <= exp_pos:
                    enclosing_ns = ns_val
                else:
                    break
            names_blob = em.group(2)
            for sym in re.findall(r"[A-Za-z_][A-Za-z0-9_.']*", names_blob):
                unqualified.add(sym.split(".")[-1])
                if enclosing_ns.startswith("Platonic"):
                    qualified.add(f"{enclosing_ns}.{sym}")

    return qualified, unqualified


def parse_bibtex_database(
    bib_text: str, bib_rel: str, errors: List[str]
) -> Dict[str, Dict[str, str]]:
    """Parse ``paper/references.bib`` into ``{bib_key: field_dict}`` and check ASCII safety."""
    entries: Dict[str, Dict[str, str]] = {}

    for line_no, line in enumerate(bib_text.splitlines(), start=1):
        for ch in line:
            if ord(ch) > 127:
                errors.append(
                    f"ERR_BIB_NON_ASCII: {bib_rel}:{line_no}: non-ASCII character {ch!r} "
                    f"(use pdflatex-safe LaTeX accent escapes in .bib)"
                )
                break

    # Strip % comment lines before parsing BibTeX entries.
    cleaned_lines: List[str] = []
    for raw_line in bib_text.splitlines():
        if raw_line.lstrip().startswith("%"):
            cleaned_lines.append("")
        else:
            cleaned_lines.append(raw_line)
    text = "\n".join(cleaned_lines)

    entry_head_re = re.compile(r"@([A-Za-z]+)\s*\{\s*([^,\s{}]+)\s*,")
    idx = 0
    n = len(text)
    while idx < n:
        m = entry_head_re.search(text, idx)
        if not m:
            break
        etype = m.group(1).lower()
        bkey = m.group(2).strip()
        line_no = text.count("\n", 0, m.start()) + 1
        if etype in ("comment", "preamble", "string"):
            idx = m.end()
            continue

        # Walk balanced braces starting from the opening '{' after '@type'
        brace_open = text.find("{", m.start())
        depth = 0
        pos = brace_open
        while pos < n:
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
                if depth == 0:
                    break
            pos += 1
        if depth != 0:
            errors.append(f"ERR_MALFORMED_BIB: {bib_rel}:{line_no}: unclosed entry {bkey!r}")
            break

        body = text[m.end() : pos]
        idx = pos + 1

        if bkey in entries:
            errors.append(f"ERR_DUPLICATE_BIB_KEY: {bib_rel}:{line_no}: duplicate key {bkey!r}")
            continue

        fields: Dict[str, str] = {"_type": etype, "_line": str(line_no)}
        fpos = 0
        fn = len(body)
        field_name_re = re.compile(r"\s*,?\s*([A-Za-z0-9_+-]+)\s*=\s*")
        while fpos < fn:
            fm = field_name_re.match(body, fpos)
            if not fm:
                break
            fname = fm.group(1).lower()
            vpos = fm.end()
            if vpos >= fn:
                break
            if body[vpos] == "{":
                bdepth = 0
                vend = vpos
                while vend < fn:
                    if body[vend] == "{":
                        bdepth += 1
                    elif body[vend] == "}":
                        bdepth -= 1
                        if bdepth == 0:
                            break
                    vend += 1
                fval = body[vpos + 1 : vend].strip()
                fpos = vend + 1
            elif body[vpos] == '"':
                vend = vpos + 1
                while vend < fn and body[vend] != '"':
                    if body[vend] == "\\":
                        vend += 1
                    vend += 1
                fval = body[vpos + 1 : vend].strip()
                fpos = vend + 1
            else:
                vend = vpos
                while vend < fn and body[vend] not in ",\n}":
                    vend += 1
                fval = body[vpos:vend].strip()
                fpos = vend

            fields[fname] = re.sub(r"\s+", " ", fval)
            # Advance past trailing comma/whitespace
            while fpos < fn and body[fpos] in " \t\r\n,":
                fpos += 1

        for req in ("title", "author", "year"):
            if not fields.get(req):
                errors.append(
                    f"ERR_INCOMPLETE_BIB_ENTRY: {bib_rel}:{line_no}: {bkey!r} missing {req!r}"
                )

        entries[bkey] = fields

    if not entries:
        errors.append(f"ERR_EMPTY_BIB: {bib_rel} contains zero BibTeX entries")

    return entries


def check_bibliography(
    root: Path,
    bib_rel: str = "paper/references.bib",
    verif_rel: str = "paper/bib_verification.json",
) -> Tuple[List[str], Set[str]]:
    """Verify ``paper/references.bib`` against ``paper/bib_verification.json``."""
    errors: List[str] = []
    bib_text = _read_checked_file(root, bib_rel, errors)
    verif_text = _read_checked_file(root, verif_rel, errors)
    if bib_text is None or verif_text is None:
        return errors, set()

    bib_entries = parse_bibtex_database(bib_text, bib_rel, errors)
    try:
        verif_payload = json.loads(verif_text)
    except json.JSONDecodeError as exc:
        errors.append(f"ERR_INVALID_JSON: {verif_rel}: {exc}")
        return errors, set(bib_entries.keys())

    if not isinstance(verif_payload, dict) or not isinstance(verif_payload.get("entries"), list):
        errors.append(f"ERR_INVALID_BIB_VERIF_SCHEMA: {verif_rel} must contain an 'entries' list")
        return errors, set(bib_entries.keys())

    raw_list = verif_payload["entries"]
    if "entry_count" in verif_payload and verif_payload["entry_count"] != len(raw_list):
        errors.append(
            f"ERR_BIB_METADATA_MISMATCH: {verif_rel}: entry_count={verif_payload['entry_count']} "
            f"!= len(entries)={len(raw_list)}"
        )

    verif_by_key: Dict[str, Dict[str, Any]] = {}
    for idx, item in enumerate(raw_list):
        if not isinstance(item, dict):
            errors.append(f"ERR_INVALID_BIB_VERIF_SCHEMA: {verif_rel}: entries[{idx}] not a dict")
            continue
        k = item.get("bib_key")
        if not isinstance(k, str) or not k.strip():
            errors.append(f"ERR_INVALID_BIB_VERIF_SCHEMA: {verif_rel}: entries[{idx}] missing bib_key")
            continue
        if k in verif_by_key:
            errors.append(f"ERR_DUPLICATE_BIB_VERIF_KEY: {verif_rel}: duplicate {k!r}")
            continue
        verif_by_key[k] = item

    for bkey, bfields in sorted(bib_entries.items()):
        if bkey not in verif_by_key:
            errors.append(
                f"ERR_UNVERIFIED_BIB_ENTRY: {bib_rel}:{bfields.get('_line', '?')}: "
                f"entry {bkey!r} has no primary-source verification record in {verif_rel}"
            )
            continue

        vrec = verif_by_key[bkey]
        id_type = vrec.get("identifier_type")
        ident = vrec.get("identifier")
        src_url = vrec.get("source_url")
        vtitle = vrec.get("verified_title")
        vauthors = vrec.get("verified_authors")
        vyear = vrec.get("year")
        status = vrec.get("http_status")

        if id_type not in ("arxiv", "doi", "rfc"):
            errors.append(
                f"ERR_BIB_METADATA_MISMATCH: {verif_rel}:{bkey}: unsupported identifier_type={id_type!r}"
            )
        if not isinstance(ident, str) or not ident.strip():
            errors.append(f"ERR_BIB_METADATA_MISMATCH: {verif_rel}:{bkey}: empty identifier")
        if not isinstance(src_url, str) or not src_url.startswith(
            ("https://arxiv.org/abs/", "https://doi.org/", "https://www.rfc-editor.org/rfc/")
        ):
            errors.append(
                f"ERR_BIB_METADATA_MISMATCH: {verif_rel}:{bkey}: invalid primary source_url={src_url!r}"
            )
        if status != 200:
            errors.append(
                f"ERR_BIB_METADATA_MISMATCH: {verif_rel}:{bkey}: expected http_status=200, got {status!r}"
            )
        if not isinstance(vtitle, str) or not vtitle.strip():
            errors.append(f"ERR_BIB_METADATA_MISMATCH: {verif_rel}:{bkey}: empty verified_title")
        if not isinstance(vauthors, list) or not vauthors or not all(
            isinstance(a, str) and a.strip() for a in vauthors
        ):
            errors.append(f"ERR_BIB_METADATA_MISMATCH: {verif_rel}:{bkey}: invalid verified_authors")
        if str(vyear) != bfields.get("year", ""):
            errors.append(
                f"ERR_BIB_METADATA_MISMATCH: {bkey}: .bib year={bfields.get('year')!r} "
                f"!= verified year={vyear!r}"
            )
        if id_type == "arxiv" and bfields.get("eprint") != ident:
            errors.append(
                f"ERR_BIB_METADATA_MISMATCH: {bkey}: .bib eprint={bfields.get('eprint')!r} "
                f"!= verified arXiv identifier={ident!r}"
            )
        elif id_type == "doi" and bfields.get("doi") != ident:
            errors.append(
                f"ERR_BIB_METADATA_MISMATCH: {bkey}: .bib doi={bfields.get('doi')!r} "
                f"!= verified DOI={ident!r}"
            )
        elif id_type == "rfc":
            expected_num = str(ident).replace("RFC", "").strip()
            if bfields.get("number") != expected_num:
                errors.append(
                    f"ERR_BIB_METADATA_MISMATCH: {bkey}: .bib number={bfields.get('number')!r} "
                    f"!= verified RFC number={expected_num!r}"
                )

    for vkey in sorted(verif_by_key.keys()):
        if vkey not in bib_entries:
            errors.append(
                f"ERR_ORPHAN_BIB_VERIFICATION: {verif_rel}: {vkey!r} not present in {bib_rel}"
            )

    if "moura2021lean4" in bib_entries:
        vol = bib_entries["moura2021lean4"].get("volume", "").strip()
        if vol != "12699":
            errors.append(
                f"ERR_BIB_METADATA_MISMATCH: moura2021lean4 LNCS volume={vol!r} != '12699'"
            )
    if "moura2021lean4" in verif_by_key:
        v_vol = str(verif_by_key["moura2021lean4"].get("volume", "")).strip()
        if v_vol != "12699":
            errors.append(
                f"ERR_BIB_METADATA_MISMATCH: {verif_rel}: moura2021lean4 volume={v_vol!r} != '12699'"
            )
    if "balestriero2026jepa" in bib_entries:
        yr = bib_entries["balestriero2026jepa"].get("year", "").strip()
        if yr != "2026":
            errors.append(
                f"ERR_BIB_METADATA_MISMATCH: balestriero2026jepa year={yr!r} != '2026'"
            )

    bbl_path = root / "paper" / "main.bbl"
    if bbl_path.is_file() and not bbl_path.is_symlink():
        bbl_txt = bbl_path.read_text(encoding="utf-8", errors="replace")
        if "moura2021lean4" in bbl_txt and "12799" in bbl_txt:
            errors.append("ERR_BIB_METADATA_MISMATCH: paper/main.bbl contains stale LNCS volume 12799")

    return errors, set(bib_entries.keys())


def verify_bibliography_online(root: Path, timeout_s: float = 15.0) -> Tuple[List[str], int]:
    """Query live arXiv Atom, Crossref DOI, and RFC Editor endpoints for ``bib_verification.json``."""
    errors: List[str] = []
    verif_rel = "paper/bib_verification.json"
    verif_txt = _read_checked_file(root, verif_rel, errors)
    if verif_txt is None:
        return errors, 0
    payload = json.loads(verif_txt)
    entries = payload.get("entries", [])
    checked = 0

    def _norm_words(s: str) -> Set[str]:
        return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) >= 3}

    arxiv_entries = [r for r in entries if r.get("identifier_type") == "arxiv"]
    arxiv_titles: Dict[str, str] = {}
    if arxiv_entries:
        ids_csv = ",".join(str(r.get("identifier", "")).strip() for r in arxiv_entries)
        batch_url = (
            f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(ids_csv, safe=',')}"
            f"&max_results={len(arxiv_entries) + 5}"
        )
        batch_ok = False
        for attempt in range(2):
            try:
                req = urllib.request.Request(batch_url, headers={"User-Agent": "platonic-neuralese-bib-audit/1.0"})
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    if resp.status == 200:
                        xml_bytes = resp.read()
                        ns = {"atom": "http://www.w3.org/2005/Atom"}
                        feed = ET.fromstring(xml_bytes)
                        for entry_el in feed.findall("atom:entry", ns):
                            id_el = entry_el.find("atom:id", ns)
                            title_el = entry_el.find("atom:title", ns)
                            eid = (id_el.text or "").strip() if id_el is not None else ""
                            rtitle = (title_el.text or "").strip() if title_el is not None else ""
                            m_id = re.search(r"/abs/([0-9]+\.[0-9]+)", eid)
                            if m_id and rtitle and "Error" not in rtitle:
                                arxiv_titles[m_id.group(1)] = rtitle
                        batch_ok = bool(arxiv_titles)
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 429 and attempt == 0:
                    time.sleep(3.0)
                    continue
                break
            except (urllib.error.URLError, TimeoutError, ValueError, ET.ParseError):
                break
        if not batch_ok:
            # Fallback to direct arXiv abstract pages when export.arxiv.org API is rate-limited.
            meta_re = re.compile(r'<meta\s+name=["\']citation_title["\']\s+content=["\']([^"\']+)["\']', re.IGNORECASE)
            for rec in arxiv_entries:
                ident = str(rec.get("identifier", "")).strip()
                base_id = re.sub(r"v\d+$", "", ident)
                try:
                    abs_url = f"https://arxiv.org/abs/{urllib.parse.quote(base_id)}"
                    req = urllib.request.Request(abs_url, headers={"User-Agent": "Mozilla/5.0 platonic-neuralese-bib-audit/1.0"})
                    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                        if resp.status == 200:
                            page_html = resp.read().decode("utf-8", errors="replace")
                            m_meta = meta_re.search(page_html)
                            if m_meta:
                                arxiv_titles[base_id] = html.unescape(m_meta.group(1)).strip()
                except (urllib.error.URLError, TimeoutError, ValueError):
                    pass

    for rec in entries:
        bkey = rec.get("bib_key", "?")
        id_type = rec.get("identifier_type")
        ident = str(rec.get("identifier", "")).strip()
        vtitle = str(rec.get("verified_title", "")).strip()
        if id_type not in ("arxiv", "doi", "rfc"):
            errors.append(
                f"ERR_ONLINE_BIB_UNSUPPORTED_TYPE: {bkey} unsupported identifier_type={id_type!r}"
            )
            continue
        entry_ok = True
        try:
            if id_type == "arxiv":
                base_id = re.sub(r"v\d+$", "", ident)
                remote_title = arxiv_titles.get(base_id, "")
                if not remote_title:
                    errors.append(f"ERR_ONLINE_BIB_NOT_FOUND: {bkey} arXiv {ident}")
                    continue
                w_loc, w_rem = _norm_words(vtitle), _norm_words(remote_title)
                if w_loc and (len(w_loc & w_rem) / len(w_loc)) < 0.6:
                    errors.append(
                        f"ERR_ONLINE_BIB_TITLE_MISMATCH: {bkey}: local={vtitle!r} vs remote={remote_title!r}"
                    )
                    entry_ok = False
            elif id_type == "doi":
                url = f"https://api.crossref.org/works/{urllib.parse.quote(ident)}"
                req = urllib.request.Request(
                    url, headers={"User-Agent": "platonic-neuralese-bib-audit/1.0 (mailto:opensource@example.org)"}
                )
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    if resp.status != 200:
                        errors.append(f"ERR_ONLINE_BIB_HTTP: {bkey} DOI status={resp.status}")
                        continue
                    msg = json.loads(resp.read().decode("utf-8")).get("message", {})
                titles = msg.get("title") or []
                remote_title = str(titles[0]) if titles else ""
                w_loc, w_rem = _norm_words(vtitle), _norm_words(remote_title)
                if w_loc and (len(w_loc & w_rem) / len(w_loc)) < 0.6:
                    errors.append(
                        f"ERR_ONLINE_BIB_TITLE_MISMATCH: {bkey}: local={vtitle!r} vs remote={remote_title!r}"
                    )
                    entry_ok = False
                if bkey == "moura2021lean4":
                    rem_vol = str(msg.get("volume", "")).strip()
                    if rem_vol != "12699":
                        errors.append(
                            f"ERR_ONLINE_BIB_VOLUME_MISMATCH: {bkey} remote volume={rem_vol!r} != '12699'"
                        )
                        entry_ok = False
            elif id_type == "rfc":
                num = ident.replace("RFC", "").strip()
                url = f"https://www.rfc-editor.org/rfc/rfc{urllib.parse.quote(num)}.json"
                req = urllib.request.Request(url, headers={"User-Agent": "platonic-neuralese-bib-audit/1.0"})
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    if resp.status != 200:
                        errors.append(f"ERR_ONLINE_BIB_HTTP: {bkey} RFC status={resp.status}")
                        continue
                    meta = json.loads(resp.read().decode("utf-8"))
                remote_title = str(meta.get("title", ""))
                w_loc, w_rem = _norm_words(vtitle), _norm_words(remote_title)
                if w_loc and (len(w_loc & w_rem) / len(w_loc)) < 0.6:
                    errors.append(
                        f"ERR_ONLINE_BIB_TITLE_MISMATCH: {bkey}: local={vtitle!r} vs remote={remote_title!r}"
                    )
                    entry_ok = False
            if entry_ok:
                checked += 1
        except (urllib.error.URLError, TimeoutError, ValueError, ET.ParseError, json.JSONDecodeError) as exc:
            errors.append(f"ERR_ONLINE_BIB_QUERY: {bkey} ({id_type}:{ident}): {exc}")

    return errors, checked


class SourceResolver:
    """Cached loader for ``docs/metrics.md`` and ``results/*.json``."""

    def __init__(
        self,
        root: Path,
        json_cache: Optional[Dict[str, Any]] = None,
        metrics_cache: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        self.root = root
        self.json_cache: Dict[str, Any] = json_cache if json_cache is not None else {}
        self.metrics_cache: Dict[str, Dict[str, Any]] = (
            metrics_cache if metrics_cache is not None else {}
        )

    def resolve(self, source_rel: str, selector: str) -> Tuple[Optional[str], Any]:
        rel = Path(source_rel)
        if rel.is_absolute() or ".." in rel.parts:
            return "ERR_PIN_INVALID_SOURCE", None
        norm = rel.as_posix()
        if norm == "docs/metrics.md":
            if norm not in self.metrics_cache:
                sub_errs: List[str] = []
                txt = _read_checked_file(self.root, norm, sub_errs)
                if txt is None:
                    return (sub_errs[0] if sub_errs else "ERR_MISSING_REQUIRED_FILE"), None
                self.metrics_cache[norm] = parse_metrics_md(txt)
            payload = self.metrics_cache[norm]
            if selector not in payload:
                return "ERR_PIN_KEY_MISSING", None
            return None, payload[selector]

        if is_results_json(self.root, rel):
            if norm not in self.json_cache:
                sub_errs = []
                txt = _read_checked_file(self.root, norm, sub_errs)
                if txt is None:
                    return (sub_errs[0] if sub_errs else "ERR_MISSING_REQUIRED_FILE"), None
                try:
                    self.json_cache[norm] = json.loads(txt)
                except json.JSONDecodeError as exc:
                    return f"ERR_INVALID_JSON ({exc})", None
            found, val = resolve_json_selector(self.json_cache[norm], selector)
            if not found:
                return "ERR_PIN_KEY_MISSING", None
            return None, val

        return "ERR_PIN_INVALID_SOURCE", None


class PinDefEntry:
    """Parsed ``\\PinDef`` entry from ``paper/generated/pins.tex``."""

    __slots__ = ("line_no", "slug", "tex_val", "source", "selector", "fmt")

    def __init__(
        self,
        line_no: int,
        slug: str,
        tex_val: str,
        source: str,
        selector: str,
        fmt: str,
    ) -> None:
        self.line_no = line_no
        self.slug = slug
        self.tex_val = tex_val
        self.source = source
        self.selector = selector
        self.fmt = fmt


class InlineTexPinOccurrence:
    """Parsed ``<literal>% pin: <source>#<selector> [fmt=<spec>]`` in a ``.tex`` file."""

    __slots__ = ("tex_rel", "line_no", "tok_start", "tok_end", "tex_token", "source", "selector", "fmt")

    def __init__(
        self,
        tex_rel: str,
        line_no: int,
        tok_start: int,
        tok_end: int,
        tex_token: str,
        source: str,
        selector: str,
        fmt: Optional[str],
    ) -> None:
        self.tex_rel = tex_rel
        self.line_no = line_no
        self.tok_start = tok_start
        self.tok_end = tok_end
        self.tex_token = tex_token
        self.source = source
        self.selector = selector
        self.fmt = fmt


def split_tex_line_comment(line: str) -> Tuple[str, Optional[str]]:
    """Split ``line`` at the first unescaped ``%`` (preceded by an even number of ``\\``)."""
    i = 0
    n = len(line)
    while i < n:
        if line[i] == "%":
            bs = 0
            j = i - 1
            while j >= 0 and line[j] == "\\":
                bs += 1
                j -= 1
            if bs % 2 == 0:
                return line[:i], line[i:]
        i += 1
    return line, None


def check_pins_tex_text(
    pins_text: str,
    pins_rel: str,
    resolver: SourceResolver,
) -> Tuple[List[str], Dict[str, PinDefEntry]]:
    """Validate ``paper/generated/pins.tex`` content and return ``{slug: PinDefEntry}``."""
    errors: List[str] = []
    entries: Dict[str, PinDefEntry] = {}

    for line_no, raw_line in enumerate(pins_text.splitlines(), start=1):
        lstripped = raw_line.lstrip()
        if not lstripped or lstripped.startswith("%"):
            continue
        stripped = raw_line.strip()
        if PINDEF_MACRO_DEF_RE.match(stripped):
            continue
        if not stripped.startswith("\\PinDef{"):
            errors.append(
                f"ERR_MALFORMED_PINDEF: {pins_rel}:{line_no}: unexpected non-PinDef line {stripped!r}"
            )
            continue
        m = PINDEF_LINE_RE.match(stripped)
        if not m:
            errors.append(
                f"ERR_MALFORMED_PINDEF: {pins_rel}:{line_no}: malformed PinDef directive {raw_line!r}"
            )
            continue

        slug, tex_val, source_rel, selector, raw_fmt = (
            m.group(1),
            m.group(2),
            m.group(3),
            m.group(4),
            m.group(5),
        )
        # Reject any unescaped '%' inside {tex_val} or {raw_fmt} (TeX catcode-14 safety).
        _, val_unescaped_comment = split_tex_line_comment(tex_val)
        _, fmt_unescaped_comment = split_tex_line_comment(raw_fmt)
        if val_unescaped_comment is not None or fmt_unescaped_comment is not None:
            errors.append(
                f"ERR_MALFORMED_PINDEF: {pins_rel}:{line_no}: unescaped '%' in PinDef {raw_line!r}"
            )
            continue

        fmt_spec = raw_fmt.replace(r"\%", "%")
        if slug in entries:
            errors.append(f"ERR_DUPLICATE_PIN_SLUG: {pins_rel}:{line_no}: duplicate slug {slug!r}")
            continue

        entry = PinDefEntry(line_no, slug, tex_val, source_rel, selector, fmt_spec)
        entries[slug] = entry

        src_err, target_val = resolver.resolve(source_rel, selector)
        if src_err is not None:
            errors.append(f"{src_err}: {pins_rel}:{line_no}: {source_rel}#{selector}")
            continue

        expected_raw, fmt_err = format_pinned_value(target_val, fmt_spec if fmt_spec != "" else None)
        if fmt_err is not None or expected_raw is None:
            errors.append(
                f"ERR_PIN_FORMAT: {pins_rel}:{line_no}: {source_rel}#{selector}: {fmt_err}"
            )
            continue

        expected_tex = expected_raw.replace("%", r"\%")
        unescaped_actual = tex_val.replace(r"\%", "%")
        if tex_val != expected_tex or unescaped_actual != expected_raw:
            errors.append(
                f"ERR_PIN_VALUE_MISMATCH: {pins_rel}:{line_no}: slug {slug!r} has {tex_val!r} != "
                f"expected {expected_tex!r} ({source_rel}#{selector})"
            )

    return errors, entries


def _mask_layout_constructs(code: str) -> str:
    """Mask legitimate LaTeX layout dimensions and structural non-prose arguments."""
    masked = DEFINECOLOR_RE.sub(lambda m: " " * len(m.group(0)), code)
    masked = SPACING_CMD_RE.sub(lambda m: " " * len(m.group(0)), masked)
    masked = STRUCTURAL_CMD_RE.sub(lambda m: " " * len(m.group(0)), masked)

    def _clean_bracket(bm: re.Match[str]) -> str:
        inner = bm.group(1)
        cleaned_inner = LAYOUT_KV_IN_BRACKETS_RE.sub(lambda km: " " * len(km.group(0)), inner)
        return "[" + cleaned_inner + "]"

    masked = BRACKET_OPT_RE.sub(_clean_bracket, masked)
    masked = TEX_DIM_UNIT_RE.sub(lambda m: " " * len(m.group(0)), masked)
    masked = TEX_DIM_MACRO_RE.sub(lambda m: " " * len(m.group(0)), masked)
    masked = ALLOWED_VERSION_TEX_RE.sub(lambda m: " " * len(m.group(0)), masked)
    return masked


def _joined_pin_errors(code_part: str, pin_call: "re.Match[str]", tex_rel: str, line_no: int) -> List[str]:
    """The error for a pinned value that is joined to other characters of a number, or an empty list."""
    head = code_part[: pin_call.start()]
    before = JOINED_BEFORE_TEX_PIN_RE.search(head)
    if before is None and "$" in CLOSED_FORMULA_RE.sub("", head):  # the pin stands inside a formula
        before = SIGN_IN_FORMULA_RE.search(head)
    after = JOINED_AFTER_TEX_PIN_RE.match(code_part, pin_call.end())
    if before is None and after is None:
        return []
    shown = (before.group(0) if before else "") + pin_call.group(0) + (after.group(0) if after else "")
    return [
        f"ERR_PIN_VALUE_MISMATCH: {tex_rel}:{line_no}: the text reads {shown!r}, which can be read as "
        "another number than the pinned one"
    ]


def check_tex_file(
    tex_text: str,
    tex_rel: str,
    pins_dict: Dict[str, PinDefEntry],
    pins_tex_present: bool,
    resolver: SourceResolver,
    qualified_lean: Set[str],
    unqualified_lean: Set[str],
    bib_keys: Set[str],
    check_retired_artifacts: bool = False,
) -> Tuple[List[str], List[InlineTexPinOccurrence], int]:
    """Validate a single hand-authored ``.tex`` file."""
    errors: List[str] = []
    inline_occs: List[InlineTexPinOccurrence] = []
    pin_call_count = 0
    env_stack: List[Tuple[str, int]] = []
    heading_brace_depth = 0
    in_table_header = False

    for span_line_no, span_txt in forbidden_claims_spanning_lines(tex_text):
        errors.append(f"ERR_FORBIDDEN_CLAIM: {tex_rel}:{span_line_no}: {span_txt!r}")
    for line_no, raw_line in enumerate(tex_text.splitlines(), start=1):
        if m_fc := FORBIDDEN_CLAIM_RE.search(raw_line):
            errors.append(f"ERR_FORBIDDEN_CLAIM: {tex_rel}:{line_no}: {m_fc.group(0)!r}")
        if m_lk := PRIVATE_LEAK_RE.search(raw_line):
            errors.append(f"ERR_PRIVATE_HOST_LEAK: {tex_rel}:{line_no}: {m_lk.group(0)!r}")
        if check_retired_artifacts and (m_ret := RETIRED_ARTIFACT_RE.search(raw_line)):
            errors.append(f"ERR_RETIRED_ARTIFACT: {tex_rel}:{line_no}: {m_ret.group(0)!r}")

        code_part, comment_part = split_tex_line_comment(raw_line)

        # Track verbatim/lstlisting/tikzpicture environment depth on code_part.
        in_tikz_before = any(ename == "tikzpicture" for ename, _ in env_stack)
        in_verbatim_before = any(ename in VERBATIM_ENV_NAMES for ename, _ in env_stack)
        for em in re.finditer(r"\\(begin|end)\{([A-Za-z0-9_*]+)\}", code_part):
            kind, ename = em.group(1), em.group(2)
            if kind == "begin":
                env_stack.append((ename, line_no))
            else:
                for sidx in range(len(env_stack) - 1, -1, -1):
                    if env_stack[sidx][0] == ename:
                        env_stack.pop(sidx)
                        break
        in_tikz_after = any(ename == "tikzpicture" for ename, _ in env_stack)
        in_verbatim_like = any(ename in VERBATIM_ENV_NAMES for ename, _ in env_stack)

        # 1. Forbidden non-AutoTeX packages and \write18 primitives (outside verbatim/lstlisting).
        if not in_verbatim_like:
            for pm in USEPACKAGE_CMD_RE.finditer(code_part):
                pkgs = [p.strip() for p in pm.group(1).split(",") if p.strip()]
                for pkg in pkgs:
                    if pkg in FORBIDDEN_PACKAGES:
                        errors.append(
                            f"ERR_FORBIDDEN_TEX_PRIMITIVE: {tex_rel}:{line_no}: "
                            f"forbidden non-AutoTeX package {pkg!r}"
                        )
            if WRITE18_RE.search(code_part):
                errors.append(
                    f"ERR_FORBIDDEN_TEX_PRIMITIVE: {tex_rel}:{line_no}: forbidden shell-escape \\write18"
                )

            # 2. Citation keys against paper/references.bib.
            for cm in CITE_CMD_RE.finditer(code_part):
                raw_keys = cm.group(1).strip()
                if "#" in raw_keys:
                    continue
                if raw_keys == "*":
                    errors.append(
                        f"ERR_MISSING_CITATION: {tex_rel}:{line_no}: wildcard \\nocite{{*}} forbidden"
                    )
                    continue
                keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
                if not keys:
                    errors.append(f"ERR_MISSING_CITATION: {tex_rel}:{line_no}: empty \\cite{{}}")
                for k in keys:
                    if k not in bib_keys:
                        errors.append(
                            f"ERR_MISSING_CITATION: {tex_rel}:{line_no}: citation key {k!r} "
                            f"not found in paper/references.bib"
                        )

            # 3. \LeanId{...} and Platonic.* identifiers.
            lean_id_spans: List[Tuple[int, int]] = []
            for lm in LEAN_ID_CALL_RE.finditer(code_part):
                lean_id_spans.append((lm.start(), lm.end()))
                raw_sym = lm.group(1).strip()
                if "#" in raw_sym:
                    continue
                sym = raw_sym.replace(r"\_", "_")
                if not sym or "*" in sym:
                    errors.append(
                        f"ERR_UNPINNED_LEAN_IDENT: {tex_rel}:{line_no}: invalid \\LeanId{{{raw_sym}}}"
                    )
                    continue
                if "." in sym:
                    if sym not in qualified_lean or sym == "Platonic.lean":
                        errors.append(
                            f"ERR_UNPINNED_LEAN_IDENT: {tex_rel}:{line_no}: "
                            f"\\LeanId{{{raw_sym}}} not found in docs/metrics.md or Platonic/**/*.lean"
                        )
                else:
                    if sym not in unqualified_lean:
                        errors.append(
                            f"ERR_UNPINNED_LEAN_IDENT: {tex_rel}:{line_no}: "
                            f"unqualified \\LeanId{{{raw_sym}}} not found in Platonic/**/*.lean"
                        )

            # Also check any bare/code Platonic.* identifier outside \LeanId{...}.
            chars_no_leanid = list(code_part)
            for s, e in lean_id_spans:
                for idx in range(s, e):
                    chars_no_leanid[idx] = " "
            rem_for_platonic = "".join(chars_no_leanid).replace(r"\_", "_")
            if PLATONIC_WILDCARD_RE.search(rem_for_platonic):
                errors.append(
                    f"ERR_UNPINNED_LEAN_IDENT: {tex_rel}:{line_no}: wildcard Platonic.* forbidden"
                )
            for pident in PLATONIC_IDENT_RE.findall(rem_for_platonic):
                if pident not in qualified_lean:
                    errors.append(
                        f"ERR_UNPINNED_LEAN_IDENT: {tex_rel}:{line_no}: "
                        f"{pident!r} not found in docs/metrics.md or Platonic/**/*.lean"
                    )

        # 4. \Pin{<slug>} calls.
        masked_metric_spans: List[Tuple[int, int]] = []
        if not in_verbatim_like:
            for pm in PIN_CALL_RE.finditer(code_part):
                slug = pm.group(1).strip()
                masked_metric_spans.append((pm.start(), pm.end()))
                if "#" in slug:
                    continue
                pin_call_count += 1
                if not SLUG_RE.match(slug):
                    errors.append(
                        f"ERR_UNKNOWN_PIN_SLUG: {tex_rel}:{line_no}: invalid \\Pin slug {slug!r}"
                    )
                    continue
                if not pins_tex_present:
                    errors.append(
                        f"ERR_UNKNOWN_PIN_SLUG: {tex_rel}:{line_no}: \\Pin{{{slug}}} used "
                        f"but paper/generated/pins.tex is missing"
                    )
                    continue
                if slug not in pins_dict:
                    errors.append(
                        f"ERR_UNKNOWN_PIN_SLUG: {tex_rel}:{line_no}: \\Pin{{{slug}}} "
                        f"not defined in paper/generated/pins.tex"
                    )
                    continue
                errors.extend(_joined_pin_errors(code_part, pm, tex_rel, line_no))

        # 5. Inline `<literal>% pin: <source>#<selector> [fmt=<spec>]` directives.
        if comment_part is not None and INLINE_TEX_PIN_RAW_RE.match(comment_part):
            pm_inline = INLINE_TEX_PIN_RE.match(comment_part)
            if pm_inline is None:
                errors.append(
                    f"ERR_MALFORMED_PIN: {tex_rel}:{line_no}: malformed inline pin {comment_part!r}"
                )
            else:
                source_rel, selector, fmt_spec = (
                    pm_inline.group(1),
                    pm_inline.group(2),
                    pm_inline.group(3),
                )
                vm = VALUE_BEFORE_TEX_PIN_RE.search(code_part)
                if vm is None:
                    errors.append(
                        f"ERR_ORPHAN_PIN: {tex_rel}:{line_no}: no numeric/bool literal "
                        f"immediately precedes {comment_part.strip()!r}"
                    )
                else:
                    tok_start, tok_end = vm.start(1), vm.end(1)
                    tex_tok = vm.group(1)
                    masked_metric_spans.append((tok_start, tok_end))
                    inline_occs.append(
                        InlineTexPinOccurrence(
                            tex_rel=tex_rel,
                            line_no=line_no,
                            tok_start=tok_start,
                            tok_end=tok_end,
                            tex_token=tex_tok,
                            source=source_rel,
                            selector=selector,
                            fmt=fmt_spec,
                        )
                    )
                    src_err, target_val = resolver.resolve(source_rel, selector)
                    if src_err is not None:
                        errors.append(f"{src_err}: {tex_rel}:{line_no}: {source_rel}#{selector}")
                    else:
                        expected_raw, fmt_err = format_pinned_value(target_val, fmt_spec)
                        if fmt_err is not None or expected_raw is None:
                            errors.append(
                                f"ERR_PIN_FORMAT: {tex_rel}:{line_no}: {source_rel}#{selector}: {fmt_err}"
                            )
                        else:
                            expected_tex = expected_raw.replace("%", r"\%")
                            unescaped_tok = tex_tok.replace(r"\%", "%")
                            if tex_tok != expected_tex or unescaped_tok != expected_raw:
                                errors.append(
                                    f"ERR_PIN_VALUE_MISMATCH: {tex_rel}:{line_no}: rendered "
                                    f"{tex_tok!r} != pinned {expected_tex!r} ({source_rel}#{selector})"
                                )

        # 6. Unpinned float / scientific-notation / percentage scan in prose, captions, tables,
        # macro bodies and verbatim text. The lines of a `tikzpicture` hold coordinates.
        if in_tikz_before or in_tikz_after or "\\begin{tikzpicture}" in code_part:
            continue

        chars = list(code_part)
        for s, e in masked_metric_spans:
            for idx in range(s, e):
                chars[idx] = " "
        masked_code = "".join(chars)
        if in_verbatim_before and in_verbatim_like:
            masked_code = raw_line  # verbatim text prints `%` and what follows it, so no pin works there
        residual = _mask_layout_constructs(masked_code)
        # The name of a command is not a word that the number belongs to: `\\approx0.93` is a value.
        residual = re.sub(r"\\[A-Za-z]+", lambda m: " " * len(m.group(0)), residual)

        for um in UNPINNED_TEX_METRIC_RE.finditer(residual):
            errors.append(
                f"ERR_UNPINNED_METRIC: {tex_rel}:{line_no}: unpinned empirical literal {um.group(0)!r}"
            )
        if in_verbatim_before or in_verbatim_like:
            continue

        # Scan section/subsection/caption blocks and table headers (between \toprule and \midrule) for unpinned d/k/N/m=...
        is_header_ctx = heading_brace_depth > 0 or in_table_header
        if "\\toprule" in masked_code:
            in_table_header = True
        if "\\midrule" in masked_code or "\\end{tabular}" in masked_code or "\\end{longtable}" in masked_code:
            in_table_header = False

        j = 0
        n_mc = len(masked_code)
        while j < n_mc:
            if heading_brace_depth > 0:
                ch = masked_code[j]
                if ch == "\\" and j + 1 < n_mc:
                    j += 2
                    continue
                if ch == "{":
                    heading_brace_depth += 1
                elif ch == "}":
                    heading_brace_depth -= 1
                j += 1
                continue
            m_hc = TEX_HEADING_OR_CAPTION_RE.match(masked_code, j)
            if m_hc:
                is_header_ctx = True
                heading_brace_depth = 1
                j = m_hc.end()
                continue
            j += 1

        if is_header_ctx and not in_verbatim_like:
            hdr_masked = _mask_layout_constructs(masked_code)
            for hm in UNPINNED_HEADER_DIM_RE.finditer(hdr_masked):
                errors.append(
                    f"ERR_UNPINNED_HEADER_DIM: {tex_rel}:{line_no}: unpinned header dimension/size {hm.group(0)!r}"
                )

    if env_stack:
        ename, start_ln = env_stack[-1]
        errors.append(f"ERR_UNCLOSED_ENV: {tex_rel}:{start_ln}: unclosed environment {ename!r}")

    return errors, inline_occs, pin_call_count


def _scan_tex_citations_lean_pins(
    code_part: str,
    tex_rel: str,
    line_no: int,
    pins_dict: Dict[str, PinDefEntry],
    pins_tex_present: bool,
    qualified_lean: Set[str],
    unqualified_lean: Set[str],
    bib_keys: Set[str],
    errors: List[str],
) -> Tuple[List[Tuple[int, int]], int]:
    """Validate citations, ``\\LeanId{...}`` / ``Platonic.*`` identifiers, and ``\\Pin{...}`` calls."""
    for pm in USEPACKAGE_CMD_RE.finditer(code_part):
        pkgs = [p.strip() for p in pm.group(1).split(",") if p.strip()]
        for pkg in pkgs:
            if pkg in FORBIDDEN_PACKAGES:
                errors.append(
                    f"ERR_FORBIDDEN_TEX_PRIMITIVE: {tex_rel}:{line_no}: "
                    f"forbidden non-AutoTeX package {pkg!r}"
                )
    if WRITE18_RE.search(code_part):
        errors.append(
            f"ERR_FORBIDDEN_TEX_PRIMITIVE: {tex_rel}:{line_no}: forbidden shell-escape \\write18"
        )

    for cm in CITE_CMD_RE.finditer(code_part):
        raw_keys = cm.group(1).strip()
        if "#" in raw_keys:
            continue
        if raw_keys == "*":
            errors.append(
                f"ERR_MISSING_CITATION: {tex_rel}:{line_no}: wildcard \\nocite{{*}} forbidden"
            )
            continue
        keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
        if not keys:
            errors.append(f"ERR_MISSING_CITATION: {tex_rel}:{line_no}: empty \\cite{{}}")
        for k in keys:
            if k not in bib_keys:
                errors.append(
                    f"ERR_MISSING_CITATION: {tex_rel}:{line_no}: citation key {k!r} "
                    f"not found in paper/references.bib"
                )

    lean_id_spans: List[Tuple[int, int]] = []
    for lm in LEAN_ID_CALL_RE.finditer(code_part):
        lean_id_spans.append((lm.start(), lm.end()))
        raw_sym = lm.group(1).strip()
        if "#" in raw_sym:
            continue
        sym = raw_sym.replace(r"\_", "_")
        if not sym or "*" in sym:
            errors.append(
                f"ERR_UNPINNED_LEAN_IDENT: {tex_rel}:{line_no}: invalid \\LeanId{{{raw_sym}}}"
            )
            continue
        if "." in sym:
            if sym not in qualified_lean or sym == "Platonic.lean":
                errors.append(
                    f"ERR_UNPINNED_LEAN_IDENT: {tex_rel}:{line_no}: "
                    f"\\LeanId{{{raw_sym}}} not found in docs/metrics.md or Platonic/**/*.lean"
                )
        else:
            if sym not in unqualified_lean:
                errors.append(
                    f"ERR_UNPINNED_LEAN_IDENT: {tex_rel}:{line_no}: "
                    f"unqualified \\LeanId{{{raw_sym}}} not found in Platonic/**/*.lean"
                )

    chars_no_leanid = list(code_part)
    for s, e in lean_id_spans:
        for idx in range(s, e):
            chars_no_leanid[idx] = " "
    rem_for_platonic = "".join(chars_no_leanid).replace(r"\_", "_")
    if PLATONIC_WILDCARD_RE.search(rem_for_platonic):
        errors.append(
            f"ERR_UNPINNED_LEAN_IDENT: {tex_rel}:{line_no}: wildcard Platonic.* forbidden"
        )
    for pident in PLATONIC_IDENT_RE.findall(rem_for_platonic):
        if pident not in qualified_lean:
            errors.append(
                f"ERR_UNPINNED_LEAN_IDENT: {tex_rel}:{line_no}: "
                f"{pident!r} not found in docs/metrics.md or Platonic/**/*.lean"
            )

    masked_metric_spans: List[Tuple[int, int]] = []
    pin_calls = 0
    for pm in PIN_CALL_RE.finditer(code_part):
        slug = pm.group(1).strip()
        masked_metric_spans.append((pm.start(), pm.end()))
        if "#" in slug:
            continue
        pin_calls += 1
        if not SLUG_RE.match(slug):
            errors.append(
                f"ERR_UNKNOWN_PIN_SLUG: {tex_rel}:{line_no}: invalid \\Pin slug {slug!r}"
            )
            continue
        if not pins_tex_present:
            errors.append(
                f"ERR_UNKNOWN_PIN_SLUG: {tex_rel}:{line_no}: \\Pin{{{slug}}} used "
                f"but paper/generated/pins.tex is missing"
            )
            continue
        if slug not in pins_dict:
            errors.append(
                f"ERR_UNKNOWN_PIN_SLUG: {tex_rel}:{line_no}: \\Pin{{{slug}}} "
                f"not defined in paper/generated/pins.tex"
            )
            continue
        errors.extend(_joined_pin_errors(code_part, pm, tex_rel, line_no))

    return masked_metric_spans, pin_calls


def check_generated_asset_file(
    tex_text: str,
    tex_rel: str,
    pins_dict: Dict[str, PinDefEntry],
    pins_tex_present: bool,
    qualified_lean: Set[str],
    unqualified_lean: Set[str],
    bib_keys: Set[str],
    check_retired_artifacts: bool = False,
) -> Tuple[List[str], int]:
    """Validate ``\\caption{...}`` and table header rows in a generated ``tables/*.tex`` or ``figures/*.tex`` file."""
    errors: List[str] = []
    pin_call_count = 0
    env_stack: List[Tuple[str, int]] = []
    caption_brace_depth = 0
    in_table_header = False

    for span_line_no, span_txt in forbidden_claims_spanning_lines(tex_text):
        errors.append(f"ERR_FORBIDDEN_CLAIM: {tex_rel}:{span_line_no}: {span_txt!r}")
    for line_no, raw_line in enumerate(tex_text.splitlines(), start=1):
        if m_fc := FORBIDDEN_CLAIM_RE.search(raw_line):
            errors.append(f"ERR_FORBIDDEN_CLAIM: {tex_rel}:{line_no}: {m_fc.group(0)!r}")
        if m_lk := PRIVATE_LEAK_RE.search(raw_line):
            errors.append(f"ERR_PRIVATE_HOST_LEAK: {tex_rel}:{line_no}: {m_lk.group(0)!r}")
        if check_retired_artifacts and (m_ret := RETIRED_ARTIFACT_RE.search(raw_line)):
            errors.append(f"ERR_RETIRED_ARTIFACT: {tex_rel}:{line_no}: {m_ret.group(0)!r}")

        code_part, _ = split_tex_line_comment(raw_line)
        in_masked_env_before = any(ename in MASKED_ENV_NAMES for ename, _ in env_stack)
        for em in re.finditer(r"\\(begin|end)\{([A-Za-z0-9_*]+)\}", code_part):
            kind, ename = em.group(1), em.group(2)
            if kind == "begin":
                env_stack.append((ename, line_no))
            else:
                for sidx in range(len(env_stack) - 1, -1, -1):
                    if env_stack[sidx][0] == ename:
                        env_stack.pop(sidx)
                        break
        in_masked_env_after = any(ename in MASKED_ENV_NAMES for ename, _ in env_stack)
        in_verbatim_like = any(
            ename in ("lstlisting", "verbatim") for ename, _ in env_stack
        )

        if not in_verbatim_like:
            masked_spans, p_cnt = _scan_tex_citations_lean_pins(
                code_part,
                tex_rel,
                line_no,
                pins_dict,
                pins_tex_present,
                qualified_lean,
                unqualified_lean,
                bib_keys,
                errors,
            )
            pin_call_count += p_cnt
        else:
            masked_spans = []

        if in_masked_env_before or in_masked_env_after or "\\begin{tikzpicture}" in code_part:
            continue

        chars = list(code_part)
        for s, e in masked_spans:
            for idx in range(s, e):
                chars[idx] = " "
        masked_code = "".join(chars)

        in_caption_ctx = caption_brace_depth > 0
        j = 0
        n_mc = len(masked_code)
        while j < n_mc:
            if caption_brace_depth > 0:
                ch = masked_code[j]
                if ch == "\\" and j + 1 < n_mc:
                    j += 2
                    continue
                if ch == "{":
                    caption_brace_depth += 1
                elif ch == "}":
                    caption_brace_depth -= 1
                j += 1
                continue
            m_cap = TEX_CAPTION_RE.match(masked_code, j)
            if m_cap:
                in_caption_ctx = True
                caption_brace_depth = 1
                j = m_cap.end()
                continue
            j += 1

        is_hdr = in_table_header
        if "\\toprule" in masked_code:
            in_table_header = True
        if "\\midrule" in masked_code or "\\end{tabular}" in masked_code or "\\end{longtable}" in masked_code:
            in_table_header = False

        if in_caption_ctx or is_hdr:
            residual = _mask_layout_constructs(masked_code)
            for hm in UNPINNED_HEADER_DIM_RE.finditer(residual):
                errors.append(
                    f"ERR_UNPINNED_HEADER_DIM: {tex_rel}:{line_no}: unpinned header/caption dimension/size {hm.group(0)!r}"
                )
            if in_caption_ctx:
                for um in UNPINNED_TEX_METRIC_RE.finditer(residual):
                    errors.append(
                        f"ERR_UNPINNED_METRIC: {tex_rel}:{line_no}: unpinned empirical literal in generated caption {um.group(0)!r}"
                    )

    return errors, pin_call_count


def _discover_generated_subdir_files(root: Path, subdir: str) -> List[str]:
    target_dir = root / "paper" / "generated" / subdir
    if not target_dir.is_dir() or target_dir.is_symlink():
        return []
    found: List[str] = []
    for p in sorted(target_dir.glob("*.tex")):
        if p.is_file() and not p.is_symlink():
            found.append(p.relative_to(root).as_posix())
    return found


def discover_generated_table_files(root: Path) -> List[str]:
    """Return sorted relative paths of generated tables under ``paper/generated/tables/``."""
    return _discover_generated_subdir_files(root, "tables")


def discover_generated_figure_files(root: Path) -> List[str]:
    """Return sorted relative paths of generated figures under ``paper/generated/figures/``."""
    return _discover_generated_subdir_files(root, "figures")


def discover_hand_authored_tex_files(root: Path) -> List[str]:
    """Return sorted relative paths of hand-authored ``.tex`` files under ``paper/``."""
    paper_dir = root / "paper"
    if not paper_dir.is_dir() or paper_dir.is_symlink():
        return []
    found: List[str] = []
    for dirpath, dirs, files in os.walk(paper_dir, topdown=True, followlinks=False):
        cur = Path(dirpath)
        rel_cur = cur.relative_to(paper_dir).parts
        if rel_cur and rel_cur[0] in ("generated", "build"):
            dirs[:] = []
            continue
        dirs.sort()
        for fn in sorted(files):
            if fn.endswith(".tex"):
                fpath = cur / fn
                if not fpath.is_symlink():
                    found.append(fpath.relative_to(root).as_posix())
    return found


def check_paper_repo(
    root: Path,
    single_file_rel: Optional[str] = None,
    preloaded_json_cache: Optional[Dict[str, Any]] = None,
    preloaded_metrics_cache: Optional[Dict[str, Dict[str, Any]]] = None,
    provenance_stats: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], Dict[str, PinDefEntry], List[InlineTexPinOccurrence], int, Set[str]]:
    """Run hygiene, provenance, outcome-guard, bib, ``pins.tex``, and ``.tex`` checks."""
    errors: List[str] = []
    errors.extend(check_bytecode_hygiene(root))
    # In a checkout with .git the committed proof files must also settle every binding.
    errors.extend(verify_v2_provenance(root, stats_out=provenance_stats, require_proof_bundle=True))
    errors.extend(check_manifest_parity(root))
    errors.extend(scan_experiments_outcome_guards(root))

    bib_errs, bib_keys = check_bibliography(root)
    errors.extend(bib_errs)

    is_v2_repo = (root / "results" / "v2").is_dir()
    for bib_aux_rel in ("paper/references.bib", "paper/bib_verification.json", "paper/main.bbl"):
        p_aux = root / bib_aux_rel
        if p_aux.is_file() and not p_aux.is_symlink():
            aux_txt = p_aux.read_text(encoding="utf-8", errors="replace")
            if m_lk := PRIVATE_LEAK_RE.search(aux_txt):
                errors.append(f"ERR_PRIVATE_HOST_LEAK: {bib_aux_rel}: {m_lk.group(0)!r}")
            if m_fc := FORBIDDEN_CLAIM_RE.search(aux_txt):
                errors.append(f"ERR_FORBIDDEN_CLAIM: {bib_aux_rel}: {m_fc.group(0)!r}")

    qualified_lean, unqualified_lean = build_valid_lean_symbols(root, errors)
    resolver = SourceResolver(root, preloaded_json_cache, preloaded_metrics_cache)

    pins_rel = "paper/generated/pins.tex"
    pins_path = root / pins_rel
    pins_tex_present = False
    pins_dict: Dict[str, PinDefEntry] = {}
    if pins_path.is_symlink():
        errors.append(f"ERR_SYMLINKED_FILE: {pins_rel}")
    elif pins_path.is_file():
        pins_tex_present = True
        pins_text = _read_checked_file(root, pins_rel, errors)
        if pins_text is not None:
            p_errs, pins_dict = check_pins_tex_text(pins_text, pins_rel, resolver)
            errors.extend(p_errs)

    inline_occs_all: List[InlineTexPinOccurrence] = []
    total_pin_calls = 0

    if single_file_rel is not None:
        cand = Path(single_file_rel)
        if cand.is_absolute():
            try:
                norm_rel = cand.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                errors.append(f"ERR_PATH_TRAVERSAL: {single_file_rel}")
                return errors, pins_dict, inline_occs_all, total_pin_calls, bib_keys
        else:
            norm_rel = cand.as_posix()
        tex_text = _read_checked_file(root, norm_rel, errors)
        if tex_text is None:
            errors = [
                e.replace("ERR_MISSING_REQUIRED_FILE:", "ERR_MISSING_TEX_FILE:")
                for e in errors
            ]
            return errors, pins_dict, inline_occs_all, total_pin_calls, bib_keys
        if (
            norm_rel.startswith("paper/generated/tables/")
            or norm_rel.startswith("paper/generated/figures/")
        ) and norm_rel.endswith(".tex"):
            gt_errs, gt_p_cnt = check_generated_asset_file(
                tex_text,
                norm_rel,
                pins_dict,
                pins_tex_present,
                qualified_lean,
                unqualified_lean,
                bib_keys,
                check_retired_artifacts=is_v2_repo,
            )
            errors.extend(gt_errs)
            total_pin_calls += gt_p_cnt
            return errors, pins_dict, inline_occs_all, total_pin_calls, bib_keys
        t_errs, i_occs, p_cnt = check_tex_file(
            tex_text,
            norm_rel,
            pins_dict,
            pins_tex_present,
            resolver,
            qualified_lean,
            unqualified_lean,
            bib_keys,
            check_retired_artifacts=is_v2_repo,
        )
        errors.extend(t_errs)
        inline_occs_all.extend(i_occs)
        total_pin_calls += p_cnt
    else:
        all_hand_texts: List[str] = []
        for tex_rel in discover_hand_authored_tex_files(root):
            tex_text = _read_checked_file(root, tex_rel, errors)
            if tex_text is None:
                continue
            all_hand_texts.append(tex_text)
            t_errs, i_occs, p_cnt = check_tex_file(
                tex_text,
                tex_rel,
                pins_dict,
                pins_tex_present,
                resolver,
                qualified_lean,
                unqualified_lean,
                bib_keys,
                check_retired_artifacts=is_v2_repo,
            )
            errors.extend(t_errs)
            inline_occs_all.extend(i_occs)
            total_pin_calls += p_cnt

        for gasset_rel in (
            discover_generated_table_files(root) + discover_generated_figure_files(root)
        ):
            gasset_text = _read_checked_file(root, gasset_rel, errors)
            if gasset_text is None:
                continue
            ga_errs, ga_p_cnt = check_generated_asset_file(
                gasset_text,
                gasset_rel,
                pins_dict,
                pins_tex_present,
                qualified_lean,
                unqualified_lean,
                bib_keys,
                check_retired_artifacts=is_v2_repo,
            )
            errors.extend(ga_errs)
            total_pin_calls += ga_p_cnt

        if (
            is_v2_repo
            and (root / "paper" / "sections" / "09_limitations_conclusion.tex").is_file()
        ):
            joined_tex = "\n".join(all_hand_texts)
            if not re.search(
                r"\\(?:sub)*section\*?\{[^}]*AI Assistance",
                joined_tex,
                re.IGNORECASE,
            ):
                errors.append(
                    "ERR_MISSING_DISCLOSURE: paper/ missing explicit AI Assistance disclosure section"
                )

    return errors, pins_dict, inline_occs_all, total_pin_calls, bib_keys


def mutate_tex_token_by_one_digit(tex_token: str) -> str:
    """Deterministically perturb ``tex_token`` (with ``\\%``) by 1 digit/boolean/char."""
    if tex_token == "true":
        return "false"
    if tex_token == "false":
        return "true"
    if tex_token == "True":
        return "False"
    if tex_token == "False":
        return "True"

    raw = tex_token.replace(r"\%", "%")
    mantissa_end = len(raw)
    for idx, ch in enumerate(raw):
        if ch in "eE%":
            mantissa_end = idx
            break

    for idx in range(mantissa_end - 1, -1, -1):
        ch = raw[idx]
        if ch.isdigit():
            new_digit = "8" if ch == "9" else str(int(ch) + 1)
            mutated = raw[:idx] + new_digit + raw[idx + 1 :]
            return mutated.replace("%", r"\%")

    # Fallback for string-valued pins without decimal digits.
    if raw:
        alt = "X" if raw[-1] != "X" else "Y"
        return (raw[:-1] + alt).replace("%", r"\%")
    return "X"


def _write_synthetic_paper_fixture(base: Path) -> None:
    (base / "docs").mkdir(parents=True, exist_ok=True)
    (base / "results").mkdir(parents=True, exist_ok=True)
    (base / "Platonic").mkdir(parents=True, exist_ok=True)
    (base / "paper" / "generated").mkdir(parents=True, exist_ok=True)
    (base / "paper" / "sections").mkdir(parents=True, exist_ok=True)

    (base / "Platonic.lean").write_text("import Platonic.StiefelCert\n", encoding="utf-8")
    (base / "Platonic" / "StiefelCert.lean").write_text(
        "namespace Platonic.StiefelCert\n"
        "inductive GateDecision\n"
        "  | PassQuantized\n"
        "  | RejectNull\n"
        "def helperClip (x : Int) : Int := x\n"
        "theorem transported_halfspace_safe (x : Int) : x = x := rfl\n"
        "end Platonic.StiefelCert\n",
        encoding="utf-8",
    )

    (base / "docs" / "metrics.md").write_text(
        "# Metrics\n\n"
        "| Library | General | Closed | Using `Classical.choice` |\n"
        "| :--- | ---: | ---: | ---: |\n"
        "| `Platonic` | 9 | 3 | 0 |\n"
        "| TOTAL | 9 | 3 | 0 |\n\n"
        "Constants of any kind using `Classical.choice`, auto-generated ones included: 0.\n\n"
        "| Module | Case | General | Closed | Using `Classical.choice` |\n"
        "| :--- | :--- | ---: | ---: | ---: |\n"
        "| `Platonic` | — | 0 | 0 | 0 |\n"
        "| `Platonic.StiefelCert` | stiefel | 9 | 3 | 0 |\n\n"
        "1 headlines in 1 cases: 1 theorem.\n\n"
        "#### `Platonic.StiefelCert.transported_halfspace_safe`\n\n"
        "theorem · scope general · **general** (vars=1, insts=0, hyps=0, atoms=0) · axioms: none\n",
        encoding="utf-8",
    )

    (base / "results" / "bench.json").write_text(
        json.dumps(
            {
                "cka": 0.91224,
                "true_safe_rate": 0.925,
                "n_episodes": 500,
                "exact_parity": True,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    (base / "paper" / "references.bib").write_text(
        "@inproceedings{huh2024platonic,\n"
        "  title = {The Platonic Representation Hypothesis},\n"
        "  author = {Huh, Minyoung and Cheung, Brian and Wang, Tongzhou and Isola, Phillip},\n"
        "  booktitle = {ICML},\n"
        "  year = {2024},\n"
        "  eprint = {2405.07987},\n"
        "  archivePrefix = {arXiv}\n"
        "}\n",
        encoding="utf-8",
    )

    (base / "paper" / "bib_verification.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "entry_count": 1,
                "entries": [
                    {
                        "bib_key": "huh2024platonic",
                        "identifier_type": "arxiv",
                        "identifier": "2405.07987",
                        "source_url": "https://arxiv.org/abs/2405.07987",
                        "http_status": 200,
                        "verified_title": "The Platonic Representation Hypothesis",
                        "verified_authors": [
                            "Minyoung Huh",
                            "Brian Cheung",
                            "Tongzhou Wang",
                            "Phillip Isola",
                        ],
                        "year": 2024,
                    }
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    (base / "paper" / "generated" / "pins.tex").write_text(
        "% Auto-generated pins\n"
        "\\PinDef{TotalTheorems}{12}{docs/metrics.md#total.theorems}{}\n"
        "\\PinDef{SiglipCka}{0.9122}{results/bench.json#cka}{.4f}\n"
        "\\PinDef{TrueSafePct}{92.5\\%}{results/bench.json#true_safe_rate}{.1\\%}\n"
        "\\PinDef{ExactParity}{true}{results/bench.json#exact_parity}{}\n",
        encoding="utf-8",
    )

    (base / "paper" / "macros.tex").write_text(
        "\\newcommand{\\Pin}[1]{\\csname PinVal@#1\\endcsname}\n"
        "\\newcommand{\\PinDef}[4]{\\expandafter\\newcommand\\csname PinVal@#1\\endcsname{#2}}\n"
        "\\newcommand{\\LeanId}[1]{{\\small\\nolinkurl{#1}}}\n"
        "\\definecolor{okabeBlue}{rgb}{0.00, 0.45, 0.70}\n"
        "\\renewcommand{\\arraystretch}{1.15}\n",
        encoding="utf-8",
    )

    (base / "paper" / "main.tex").write_text(
        "\\ifdefined\\XeTeXversion\\else\\pdfoutput=1\\fi\n"
        "\\documentclass[11pt,letterpaper]{article}\n"
        "\\usepackage[margin=1.0in]{geometry}\n"
        "\\usepackage{amsmath,booktabs,tikz,hyperref}\n"
        "\\input{macros}\n"
        "\\input{generated/pins}\n"
        "\\begin{document}\n"
        "\\input{sections/01_introduction}\n"
        "\\bibliographystyle{plain}\n"
        "\\bibliography{references}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )

    (base / "paper" / "sections" / "01_introduction.tex").write_text(
        "\\section{Introduction}\\label{sec:intro}\n"
        "Building on \\cite{huh2024platonic} (arXiv:2405.07987) across Qwen3-0.6B and Qwen2.5-72B "
        "in Lean~4.34.1 (\\texttt{Platonic.lean}), we prove \\Pin{TotalTheorems} theorems including "
        "\\LeanId{Platonic.StiefelCert.transported_halfspace_safe} and helper "
        "\\LeanId{PassQuantized} (\\LeanId{helperClip}).\n"
        "Cross-modal CKA reaches \\textbf{\\Pin{SiglipCka}} with certified rate \\Pin{TrueSafePct} "
        "and inline-verified 92.5\\% % pin: results/bench.json#true_safe_rate fmt=.1%\n"
        "across 500 % pin: results/bench.json#n_episodes\n"
        "episodes.\n"
        "\\vspace{0.25cm}\n"
        "\\begin{minipage}{0.48\\textwidth}\n"
        "\\begin{tikzpicture}[scale=0.9, line width=0.85pt]\n"
        "\\draw (0.15, 0.85) -- (1.25, 2.50);\n"
        "\\end{tikzpicture}\n"
        "\\end{minipage}\n",
        encoding="utf-8",
    )


def run_self_test(live_root: Optional[Path] = None) -> List[str]:
    """Run positive/negative probes covering all 7+ failure classes + live 1-digit drift sweep."""
    failures: List[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "repo"
        _write_synthetic_paper_fixture(base)

        clean_errs, _, _, _, _ = check_paper_repo(base)
        if clean_errs:
            failures.append(f"SELF_TEST_CLEAN_FAILED: {clean_errs}")
            return failures

        # Verify single-file `--file` mode passes on clean section.
        sf_errs, _, _, _, _ = check_paper_repo(
            base, single_file_rel="paper/sections/01_introduction.tex"
        )
        if sf_errs:
            failures.append(f"SELF_TEST_SINGLE_FILE_CLEAN_FAILED: {sf_errs}")
            return failures

        def expect_code(label: str, mutator: Callable[[Path], None], expected_prefix: str) -> None:
            with tempfile.TemporaryDirectory() as case_tmp:
                copy_root = Path(case_tmp) / "repo"
                _write_synthetic_paper_fixture(copy_root)
                mutator(copy_root)
                errs, _, _, _, _ = check_paper_repo(copy_root)
                if not any(e.startswith(expected_prefix) for e in errs):
                    failures.append(
                        f"SELF_TEST_MISSED[{label}]: expected {expected_prefix}, got {errs}"
                    )

        # 1. 1-digit \PinDef drift in paper/generated/pins.tex
        expect_code(
            "pindef_1digit_drift",
            lambda r: (r / "paper" / "generated" / "pins.tex").write_text(
                (r / "paper" / "generated" / "pins.tex")
                .read_text(encoding="utf-8")
                .replace("{0.9122}", "{0.9123}", 1),
                encoding="utf-8",
            ),
            "ERR_PIN_VALUE_MISMATCH",
        )

        # 1b. Unescaped % inside \PinDef
        expect_code(
            "pindef_unescaped_pct",
            lambda r: (r / "paper" / "generated" / "pins.tex").write_text(
                (r / "paper" / "generated" / "pins.tex")
                .read_text(encoding="utf-8")
                .replace("92.5\\%", "92.5%", 1),
                encoding="utf-8",
            ),
            "ERR_MALFORMED_PINDEF",
        )

        # 2. 1-digit inline `% pin:` drift in .tex
        expect_code(
            "inline_pin_1digit_drift",
            lambda r: (r / "paper" / "sections" / "01_introduction.tex").write_text(
                (r / "paper" / "sections" / "01_introduction.tex")
                .read_text(encoding="utf-8")
                .replace("inline-verified 92.5\\%", "inline-verified 92.6\\%", 1),
                encoding="utf-8",
            ),
            "ERR_PIN_VALUE_MISMATCH",
        )

        # 3. Unpinned \textbf{0.9122} float in prose
        expect_code(
            "unpinned_textbf_float_prose",
            lambda r: (r / "paper" / "sections" / "01_introduction.tex").write_text(
                (r / "paper" / "sections" / "01_introduction.tex").read_text(encoding="utf-8")
                + "\nUnpinned bold float \\textbf{0.9122} in prose.\n",
                encoding="utf-8",
            ),
            "ERR_UNPINNED_METRIC",
        )

        # 4. Bare unpinned 92.5\% in table cell
        expect_code(
            "unpinned_bare_pct_table",
            lambda r: (r / "paper" / "sections" / "01_introduction.tex").write_text(
                (r / "paper" / "sections" / "01_introduction.tex").read_text(encoding="utf-8")
                + "\n\\begin{tabular}{lr} Metric & 92.5\\% \\\\ \\end{tabular}\n",
                encoding="utf-8",
            ),
            "ERR_UNPINNED_METRIC",
        )

        # 4b. Other ways to write an unpinned number, with the count to report in each line, and
        # text without one: lengths, the two model names, versions and commit ids.
        with tempfile.TemporaryDirectory() as forms_tmp:
            forms_root = Path(forms_tmp) / "repo"
            _write_synthetic_paper_fixture(forms_root)
            forms_rel = "paper/sections/02_forms.tex"
            for form_txt, form_count in (
                ("It was 0.912 in the second run.", 1),
                ("It was 0.003 in the control and 1e-3 in all seeds.", 2),
                ("\\newcommand{\\bestCka}{0.987} It is 0.987, and 95\\% of the runs reach it.", 3),
                ("The recall is .912 here, 0{.}912 there and \\Pin{SiglipCka}--0.934 elsewhere.", 3),
                ("It holds for 95 \\%, for 95~\\%, for 95\\,\\% and for $95$\\% of them.", 4),
                ("It is 238.5x faster and takes 0.81s with 2.5B parameters.", 3),
                ("It is $\\approx0.93$ or $\\ge0.93$ here.", 2),
                ("\\begin{verbatim}\nrecall 0.912 on 95% of the items\n\\end{verbatim}", 2),
                ("\\begin{lstlisting}\nrecall 0.912\n\\end{lstlisting}", 1),
                ("1,92.5\\% % pin: results/bench.json#true_safe_rate fmt=.1%", 1),
                ("\\newcommand{\\halfline}{0.5\\linewidth}\\hspace{0.5 em}\\\\[1.5pt]", 0),
                ("\\texttt{0.6B}$\\to$\\texttt{8B}, 1.7B, Qwen2.5-72B, v2.0, Python 3.12, Apache-2.0", 0),
                ("Commits \\texttt{83e00e4} and \\texttt{12e34ab}.", 0),
                ("Lean~4.34.1, Lean 4.34, Rust 1.89, rustc~1.99 and Python~3.12.3.", 0),
                ("In Lean 12.5 seconds are enough, in Rust~36.6\\% are left, in Python 0.8 remain.", 3),
                ("It takes rustc 36.6 seconds and Cargo~36.6 seconds.", 2),
            ):
                (forms_root / forms_rel).write_text(form_txt + "\n", encoding="utf-8")
                form_errs, _, _, _, _ = check_paper_repo(forms_root, single_file_rel=forms_rel)
                form_found = sum(e.startswith("ERR_UNPINNED_METRIC") for e in form_errs)
                if form_found != form_count:
                    failures.append(
                        f"SELF_TEST_NUMBER_FORM: {form_txt!r}: expected {form_count} unpinned, got {form_errs}"
                    )
            tex_spaces = ("\\,", "\\;", "\\:", "\\!", "\\ ")
            relation_names = (
                "approx sim simeq equiv neq ne leq le geq ge in to times cdot pm mp quad qquad".split()
            )
            # A digit, a sign, a percent sign or an exponent joined to a pinned value, and text that is fine.
            for form_txt, form_count in (
                ("It is 1\\Pin{SiglipCka}, $-\\Pin{SiglipCka}$, +\\Pin{SiglipCka} or -\\textbf{\\Pin{SiglipCka}}.", 4),
                ("It is \\Pin{SiglipCka}7, \\Pin{SiglipCka}\\%, $\\Pin{SiglipCka}$~\\% or \\Pin{SiglipCka}e3.", 4),
                ("It is $- \\Pin{SiglipCka}$, 0{.}\\Pin{SiglipCka} or 1{,}\\Pin{SiglipCka}.", 3),
                ("$x = - \\Pin{SiglipCka}$, $[- \\Pin{SiglipCka}, 0]$ and $x \\approx {-}\\,\\Pin{SiglipCka}$.", 3),
                ("$x =\\, - \\Pin{SiglipCka}$ and $(1,\\;-\\,\\Pin{SiglipCka})$.", 2),
                ("$$- \\Pin{SiglipCka}$$, a line\\\\$- \\Pin{SiglipCka}$ and $n$$- \\Pin{SiglipCka}$.", 3),
                ("$x = - \\mathbf{\\Pin{SiglipCka}}$ and $x = - {\\Pin{SiglipCka}}$.", 2),
                # One formula for each spacing command before the sign, and one for each behind it.
                (" ".join(f"$x ={space}- \\Pin{{SiglipCka}}$" for space in tex_spaces), 5),
                (" ".join(f"$x = -{space}\\Pin{{SiglipCka}}$" for space in tex_spaces), 5),
                # One formula for each sign or command after which a sign belongs to the value behind it.
                (" ".join(f"$x {sign} - \\Pin{{SiglipCka}}$" for sign in "=<>([{,;:"), 9),
                (" ".join(f"$x \\{name} + \\Pin{{SiglipCka}}$" for name in relation_names), len(relation_names)),
                ("It is \\Pin{SiglipCka}{,}000, \\Pin{SiglipCka}\\ \\% or \\Pin{SiglipCka}{\\%}.", 3),
                ("It is \\Pin{SiglipCka}\\Pin{TrueSafePct}.", 1),
                ("[\\Pin{SiglipCka}, \\Pin{SiglipCka}], \\Pin{SiglipCka}--\\Pin{SiglipCka} or \\Pin{SiglipCka}.", 0),
                ("$[0, \\Pin{SiglipCka}]$, $1 - \\Pin{SiglipCka}$ and $\\Pin{SiglipCka} + \\Pin{SiglipCka}$.", 0),
                ("$1\\,-\\,\\Pin{SiglipCka}$, $x\\;+\\;\\Pin{SiglipCka}$ and $x\\: - \\Pin{SiglipCka}$.", 0),
                ("$n$ + \\Pin{SiglipCka}, $\\alpha - \\Pin{SiglipCka}$ and $f(x) + \\Pin{SiglipCka}$.", 0),
                ("It costs \\$5, - \\Pin{SiglipCka}, $$n$$, - \\Pin{SiglipCka}, $\\$n$, - \\Pin{SiglipCka}.", 0),
                ("It costs $$\\$n$$, - \\Pin{SiglipCka}, and $n$, - \\mathbf{\\Pin{SiglipCka}}.", 0),
                ("A rank-\\Pin{SiglipCka} map, and a level-\\textbf{\\Pin{SiglipCka}} test.", 0),
            ):
                (forms_root / forms_rel).write_text(form_txt + "\n", encoding="utf-8")
                form_errs, _, _, _, _ = check_paper_repo(forms_root, single_file_rel=forms_rel)
                if [e.split(":")[0] for e in form_errs] != ["ERR_PIN_VALUE_MISMATCH"] * form_count:
                    failures.append(
                        f"SELF_TEST_NUMBER_FORM: {form_txt!r}: expected {form_count} joined, got {form_errs}"
                    )

        # 4c. Only the top-level paper/generated and paper/build are left out of the scan
        def _add_deep_generated(r: Path) -> None:
            (r / "paper" / "sections" / "generated").mkdir()
            (r / "paper" / "sections" / "generated" / "extra.tex").write_text(
                "The recall is 0.912 here.\n", encoding="utf-8"
            )

        expect_code(
            "hand_file_in_a_deeper_generated_dir",
            _add_deep_generated,
            "ERR_UNPINNED_METRIC: paper/sections/generated/extra.tex:1:",
        )

        # 5. Fake \LeanId{Platonic.Ghost.fake} and unqualified fake helper
        expect_code(
            "fake_lean_id_qualified",
            lambda r: (r / "paper" / "sections" / "01_introduction.tex").write_text(
                (r / "paper" / "sections" / "01_introduction.tex").read_text(encoding="utf-8")
                + "\nHallucinated \\LeanId{Platonic.Ghost.fake}.\n",
                encoding="utf-8",
            ),
            "ERR_UNPINNED_LEAN_IDENT",
        )

        expect_code(
            "fake_lean_id_unqualified",
            lambda r: (r / "paper" / "sections" / "01_introduction.tex").write_text(
                (r / "paper" / "sections" / "01_introduction.tex").read_text(encoding="utf-8")
                + "\nHallucinated \\LeanId{nonexistentGhostHelper}.\n",
                encoding="utf-8",
            ),
            "ERR_UNPINNED_LEAN_IDENT",
        )

        # 6. Missing \cite{ghost2099}
        expect_code(
            "missing_cite_key",
            lambda r: (r / "paper" / "sections" / "01_introduction.tex").write_text(
                (r / "paper" / "sections" / "01_introduction.tex").read_text(encoding="utf-8")
                + "\nSee \\cite{huh2024platonic,ghost2099}.\n",
                encoding="utf-8",
            ),
            "ERR_MISSING_CITATION",
        )

        # 7. Forbidden non-AutoTeX package \usepackage{fontspec} and \write18
        expect_code(
            "forbidden_package_fontspec",
            lambda r: (r / "paper" / "main.tex").write_text(
                "\\usepackage{fontspec}\n"
                + (r / "paper" / "main.tex").read_text(encoding="utf-8"),
                encoding="utf-8",
            ),
            "ERR_FORBIDDEN_TEX_PRIMITIVE",
        )

        expect_code(
            "forbidden_write18",
            lambda r: (r / "paper" / "sections" / "01_introduction.tex").write_text(
                (r / "paper" / "sections" / "01_introduction.tex").read_text(encoding="utf-8")
                + "\n\\immediate\\write18{uname -a}\n",
                encoding="utf-8",
            ),
            "ERR_FORBIDDEN_TEX_PRIMITIVE",
        )

        # 8. Undefined \Pin{MissingSlug99}
        expect_code(
            "unknown_pin_slug",
            lambda r: (r / "paper" / "sections" / "01_introduction.tex").write_text(
                (r / "paper" / "sections" / "01_introduction.tex").read_text(encoding="utf-8")
                + "\nUndefined \\Pin{MissingSlug99}.\n",
                encoding="utf-8",
            ),
            "ERR_UNKNOWN_PIN_SLUG",
        )

        # 9. Unverified BibTeX entry missing from bib_verification.json
        expect_code(
            "unverified_bib_entry",
            lambda r: (r / "paper" / "references.bib").write_text(
                (r / "paper" / "references.bib").read_text(encoding="utf-8")
                + "\n@article{memoryonly2025,\n"
                "  title = {Unverified Paper},\n"
                "  author = {Doe, Jane},\n"
                "  year = {2025}\n"
                "}\n",
                encoding="utf-8",
            ),
            "ERR_UNVERIFIED_BIB_ENTRY",
        )

        # 10. Uppercase .PYC and symlinked __pycache__ hygiene checks
        def _add_upper_pyc(r: Path) -> None:
            (r / "paper" / "spoof.PYC").write_bytes(b"\x00\x01\x02\x03")

        expect_code("uppercase_pyc", _add_upper_pyc, "ERR_BYTECODE_FILE")

        def _add_symlink_pycache(r: Path) -> None:
            ext = r.parent / "ext_cache"
            ext.mkdir(parents=True, exist_ok=True)
            (r / "paper" / "__pycache__").symlink_to(ext)

        expect_code("symlink_pycache", _add_symlink_pycache, "ERR_SYMLINKED_PYCACHE")

        # 11. v2 provenance dry-run, outcome guard, unpinned header dim, forbidden claim, & host leak
        def _add_v2_dry_run(r: Path) -> None:
            (r / "results" / "v2").mkdir(parents=True, exist_ok=True)
            (r / "results" / "v2" / "dry.json").write_text(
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
            lambda r: (r / "paper" / "sections" / "01_introduction.tex").write_text(
                (r / "paper" / "sections" / "01_introduction.tex").read_text(encoding="utf-8")
                + "\n\\subsection{Subspace Transport (d=16, N=200)}\n",
                encoding="utf-8",
            ),
            "ERR_UNPINNED_HEADER_DIM",
        )

        expect_code(
            "forbidden_claim",
            lambda r: (r / "paper" / "sections" / "01_introduction.tex").write_text(
                (r / "paper" / "sections" / "01_introduction.tex").read_text(encoding="utf-8")
                + "\nZero-Steganography Firewalls READY TO FREEZE.\n",
                encoding="utf-8",
            ),
            "ERR_FORBIDDEN_CLAIM",
        )

        # "formally verified" in any case and with any spacing, a line break included
        for claim_lbl, claim_txt in (
            ("forbidden_claim_formally_verified", "\nThe runtime is formally verified.\n"),
            ("forbidden_claim_formally_verified_case_and_tie", "\nA Formally~VERIFIED \\texttt{runtime}.\n"),
            ("forbidden_claim_formally_verified_tab_and_hyphen", "\nA formally\t-  verified runtime.\n"),
            ("forbidden_claim_formally_verified_line_break", "\nThe runtime is formally\nverified.\n"),
            # markup between the two words, and a comment that ends the line
            ("forbidden_claim_formally_verified_emph", "\nThe runtime is formally \\emph{verified}.\n"),
            ("forbidden_claim_formally_verified_comment", "\nIt is \\textbf{formally} % note\n  verified.\n"),
        ):
            expect_code(
                claim_lbl,
                lambda r, ct=claim_txt: (r / "paper" / "sections" / "01_introduction.tex").write_text(
                    (r / "paper" / "sections" / "01_introduction.tex").read_text(encoding="utf-8") + ct,
                    encoding="utf-8",
                ),
                "ERR_FORBIDDEN_CLAIM",
            )
        # a different word that only ends the same way is not a claim
        for plain_txt in ("checked informally; verified by hand", "informally verified", "formally stated and verified"):
            if FORBIDDEN_CLAIM_RE.search(plain_txt) or forbidden_claims_spanning_lines(plain_txt):
                failures.append(f"SELF_TEST_FALSE_POSITIVE[forbidden_claim]: {plain_txt!r}")
        # the pattern itself: every joint it knows, and a blank line, which splits a phrase
        failures.extend(forbidden_claim_probe_failures())

        expect_code(
            "private_host_leak",
            lambda r: (r / "paper" / "sections" / "01_introduction.tex").write_text(
                (r / "paper" / "sections" / "01_introduction.tex").read_text(encoding="utf-8")
                + "\nRan on " + ".".join(("alice@10", "23", "45", "67")) + ".\n",
                encoding="utf-8",
            ),
            "ERR_PRIVATE_HOST_LEAK",
        )

        # 12. Broadened UNPINNED_HEADER_DIM_RE probes (\in {64,256}, \le 1000, 64-D, d{=}16)
        for hdr_lbl, hdr_snip in (
            ("header_dim_in_set", "\n\\subsection{Grid $m \\in \\{64,256\\}$}\n"),
            ("header_dim_le", "\n\\subsection{Budget $N_{\\mathrm{cal}} \\le 1000$}\n"),
            ("header_dim_dash_d", "\n\\subsection{Subspace 64-D transport}\n"),
            ("header_dim_brace_eq", "\n\\subsection{Rank $d{=}16$}\n"),
        ):
            expect_code(
                hdr_lbl,
                lambda r, hs=hdr_snip: (r / "paper" / "sections" / "01_introduction.tex").write_text(
                    (r / "paper" / "sections" / "01_introduction.tex").read_text(encoding="utf-8") + hs,
                    encoding="utf-8",
                ),
                "ERR_UNPINNED_HEADER_DIM",
            )

        # 13. Multiline brace tracking: closing multiline \caption{...} + opening \subsection{...} on same line
        with tempfile.TemporaryDirectory() as ml_tmp:
            ml_root = Path(ml_tmp) / "repo"
            _write_synthetic_paper_fixture(ml_root)
            sec_ml = ml_root / "paper" / "sections" / "01_introduction.tex"
            orig_sec_ml = sec_ml.read_text(encoding="utf-8")
            # Line 1 opens caption; line 2 closes caption AND opens subsection with d=16 (must catch);
            # line 3 is normal prose with d=16 (must NOT inherit heading_brace_depth > 0!).
            sec_text_ml = (
                orig_sec_ml
                + "\n\\begin{table}[htbp]\n\\caption{First line\n"
                + "second line} \\subsection{Next (d=16)}\n"
                + "\\end{table}\nNormal prose with d=16 here.\n"
            )
            sec_ml.write_text(sec_text_ml, encoding="utf-8")
            expected_ln = next(
                idx + 1
                for idx, ln in enumerate(sec_text_ml.splitlines())
                if "\\subsection{Next (d=16)}" in ln
            )
            ml_errs, _, _, _, _ = check_paper_repo(ml_root)
            hdr_hits = [e for e in ml_errs if e.startswith("ERR_UNPINNED_HEADER_DIM")]
            if len(hdr_hits) != 1 or not any(f":{expected_ln}:" in e for e in hdr_hits):
                failures.append(f"SELF_TEST_MULTILINE_BRACE_FAILED (expected line {expected_ln}): {hdr_hits}")

        # Also check clean multiline caption close + clean subsection open does NOT poison prose d=16
        with tempfile.TemporaryDirectory() as ml_ok_tmp:
            ml_ok = Path(ml_ok_tmp) / "repo"
            _write_synthetic_paper_fixture(ml_ok)
            sec_ok = ml_ok / "paper" / "sections" / "01_introduction.tex"
            sec_ok.write_text(
                sec_ok.read_text(encoding="utf-8")
                + "\n\\begin{table}[htbp]\n\\caption{First line\n"
                + "second line} \\subsection{Clean Heading}\n"
                + "\\end{table}\nNormal prose with d=16 here.\n",
                encoding="utf-8",
            )
            ml_ok_errs, _, _, _, _ = check_paper_repo(ml_ok)
            if ml_ok_errs:
                failures.append(f"SELF_TEST_MULTILINE_BRACE_FALSE_POS: {ml_ok_errs}")

        # 14. Generated table caption unpinned dim & unpinned float probes
        def _add_gen_tbl(r: Path, cap: str) -> None:
            tdir = r / "paper" / "generated" / "tables"
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / "tab_probe.tex").write_text(
                "\\begin{table}[htbp]\n"
                f"  \\caption{{{cap}}}\n"
                "  \\begin{tabular}{lr}\n"
                "    \\toprule\n"
                "    Metric & Rate \\\\\n"
                "    \\midrule\n"
                "    A & 92.5\\% \\\\\n"
                "    \\bottomrule\n"
                "  \\end{tabular}\n"
                "\\end{table}\n",
                encoding="utf-8",
            )

        expect_code(
            "gen_table_caption_dim",
            lambda r: _add_gen_tbl(r, "Sweep with $m \\in \\{64,256\\}$."),
            "ERR_UNPINNED_HEADER_DIM",
        )
        expect_code(
            "gen_table_caption_metric",
            lambda r: _add_gen_tbl(r, "Sweep at $\\alpha=0.05$."),
            "ERR_UNPINNED_METRIC",
        )

        # 14b. Generated figure caption unpinned metric & batch/dim probes (while ignoring TikZ body)
        def _add_gen_fig(r: Path, cap: str) -> None:
            fdir = r / "paper" / "generated" / "figures"
            fdir.mkdir(parents=True, exist_ok=True)
            (fdir / "fig_probe.tex").write_text(
                "\\begin{figure}[htbp]\n"
                "  \\centering\n"
                "  \\begin{tikzpicture}\n"
                "    \\draw (0.15,0.85) -- (1.25,2.50);\n"
                "  \\end{tikzpicture}\n"
                f"  \\caption{{{cap}}}\n"
                "  \\label{fig:probe}\n"
                "\\end{figure}\n",
                encoding="utf-8",
            )

        with tempfile.TemporaryDirectory() as fg_ok_tmp:
            fg_ok = Path(fg_ok_tmp) / "repo"
            _write_synthetic_paper_fixture(fg_ok)
            _add_gen_fig(fg_ok, "Verified rate \\Pin{TrueSafePct} and CKA \\Pin{SiglipCka}.")
            fg_ok_errs, _, _, _, _ = check_paper_repo(fg_ok)
            if fg_ok_errs:
                failures.append(f"SELF_TEST_CLEAN_FIG_FAILED: {fg_ok_errs}")

        expect_code(
            "gen_figure_caption_metric",
            lambda r: _add_gen_fig(r, "Throughput reaches 58.9 us at peak."),
            "ERR_UNPINNED_METRIC",
        )
        expect_code(
            "gen_figure_caption_batch_dim",
            lambda r: _add_gen_fig(r, "Throughput ($k=64$, $\\mathrm{batch}=256$) at $8,192$-D."),
            "ERR_UNPINNED_HEADER_DIM",
        )

        # 14b2. A sign joined to a pinned number in a generated caption
        expect_code(
            "gen_table_caption_sign_joined_to_a_pin",
            lambda r: _add_gen_tbl(r, "The CKA is $-\\Pin{SiglipCka}$."),
            "ERR_PIN_VALUE_MISMATCH: paper/generated/tables/tab_probe.tex:",
        )
        expect_code(
            "gen_figure_caption_digit_joined_to_a_pin",
            lambda r: _add_gen_fig(r, "The CKA is \\Pin{SiglipCka}7."),
            "ERR_PIN_VALUE_MISMATCH: paper/generated/figures/fig_probe.tex:",
        )

        # 14c. A forbidden phrase broken over two source lines in a generated table or figure.
        # Neither line holds the phrase on its own, so only the cross-line scan of
        # check_generated_asset_file can report it, and the error must name that file.
        expect_code(
            "gen_table_forbidden_claim_line_break",
            lambda r: _add_gen_tbl(r, "A formally\n  verified sweep."),
            "ERR_FORBIDDEN_CLAIM: paper/generated/tables/tab_probe.tex:",
        )
        expect_code(
            "gen_figure_forbidden_claim_line_break",
            lambda r: _add_gen_fig(r, "A formally\n  verified sweep."),
            "ERR_FORBIDDEN_CLAIM: paper/generated/figures/fig_probe.tex:",
        )

        # 15. Missing manifest-listed artifact & unmanifested results/v2/*.json probes
        def _setup_v2_manifest(
            r: Path, *, drop_log: bool = False, add_rogue: bool = False, with_proof: bool = True
        ) -> None:
            (r / "results" / "v2" / "provenance").mkdir(parents=True, exist_ok=True)
            (r / "experiments" / "v2").mkdir(parents=True, exist_ok=True)
            sp = r / "experiments" / "v2" / "exp_clean.py"
            sp.write_text("x = 1\n", encoding="utf-8")
            s_sha = hashlib.sha256(sp.read_bytes()).hexdigest()
            # The tree has no .git, so the commit binding is settled by a committed
            # git-object proof; without one the binding is an error (probed below).
            fixture_commit = (
                write_fixture_commit_proof(r, ["experiments/v2/exp_clean.py"]) if with_proof else "a" * 40
            )
            art = r / "results" / "v2" / "clean.json"
            art.write_text(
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
            log_p = r / "results" / "v2" / "provenance" / "cloud_pod_run.log"
            log_b = b"ok\n"
            if not drop_log:
                log_p.write_bytes(log_b)
            art_b = art.read_bytes()
            man = {
                "artifacts": {
                    "results/v2/clean.json": {
                        "bytes": len(art_b),
                        "sha256": hashlib.sha256(art_b).hexdigest(),
                    },
                    "results/v2/provenance/cloud_pod_run.log": {
                        "bytes": len(log_b),
                        "sha256": hashlib.sha256(log_b).hexdigest(),
                    },
                }
            }
            (r / "results" / "v2" / "provenance" / "manifest.json").write_text(
                json.dumps(man), encoding="utf-8"
            )
            if add_rogue:
                (r / "results" / "v2" / "rogue.json").write_text(
                    art.read_text(encoding="utf-8"), encoding="utf-8"
                )

        with tempfile.TemporaryDirectory() as clean_v2_tmp:
            cv2 = Path(clean_v2_tmp) / "repo"
            _write_synthetic_paper_fixture(cv2)
            _setup_v2_manifest(cv2)
            cv2_errs = verify_v2_provenance(cv2)
            if cv2_errs:
                failures.append(f"SELF_TEST_V2_MANIFEST_CLEAN_FAILED: {cv2_errs}")

        expect_code(
            "missing_manifest_artifact",
            lambda r: _setup_v2_manifest(r, drop_log=True),
            "ERR_MISSING_MANIFEST_ARTIFACT",
        )
        expect_code(
            "unmanifested_v2_json",
            lambda r: _setup_v2_manifest(r, add_rogue=True),
            "ERR_UNMANIFESTED_V2_ARTIFACT",
        )

        # 15a. Commit bindings in a tree with no .git: a commit that neither git history nor a
        #      committed proof holds, and a proof with one changed byte, must both fail.
        expect_code(
            "commit_binding_without_git_or_proof",
            lambda r: _setup_v2_manifest(r, with_proof=False),
            "ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT",
        )

        def _tamper_proof(r: Path, sub_dir: str) -> None:
            _setup_v2_manifest(r)
            hist_dir = r / "results" / "v2" / "provenance" / "history" / sub_dir
            target = sorted(hist_dir.iterdir())[0]
            raw_b = bytearray(target.read_bytes())
            raw_b[0] ^= 0x01
            target.write_bytes(bytes(raw_b))

        expect_code("proof_commit_object_tampered", lambda r: _tamper_proof(r, "commits"), "ERR_PROVENANCE_PROOF_INVALID")
        expect_code("proof_tree_object_tampered", lambda r: _tamper_proof(r, "trees"), "ERR_PROVENANCE_PROOF_INVALID")

        # 15b. Real git-commit script_sha256 verification (clean commit passes, stale commit fails)
        with tempfile.TemporaryDirectory() as git_tmp:
            gr = Path(git_tmp) / "repo"
            _write_synthetic_paper_fixture(gr)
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
            c2_sha = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=str(gr), env=g_env, capture_output=True, text=True, check=True
            ).stdout.strip()
            s2_sha = hashlib.sha256(sp.read_bytes()).hexdigest()

            art_g = gr / "results" / "v2" / "clean.json"
            art_g.write_text(
                json.dumps(
                    {
                        "provenance": {
                            "is_dry_run": False,
                            "git_dirty": False,
                            "git_commit": c2_sha,
                            "script_path": "experiments/v2/exp_clean.py",
                            "script_sha256": s2_sha,
                            "dataset_hashes": {"d": "b" * 64},
                        }
                    }
                ),
                encoding="utf-8",
            )
            art_gb = art_g.read_bytes()
            log_g = gr / "results" / "v2" / "provenance" / "cloud_pod_run.log"
            log_gb = b"ok\n"
            log_g.write_bytes(log_gb)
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
            ok_g_errs = verify_v2_provenance(gr)
            if ok_g_errs:
                failures.append(f"SELF_TEST_GIT_COMMIT_PROV_CLEAN_FAILED: {ok_g_errs}")
            # The gates also put every binding that git history settled to the committed proof
            # files alone. This repository has none, and the second pass must say so.
            need_errs = verify_v2_provenance(gr, require_proof_bundle=True)
            if not any(e.startswith("ERR_PROVENANCE_PROOF_MISSING") for e in need_errs):
                failures.append(f"SELF_TEST_MISSED_PROOF_BUNDLE_REQUIREMENT: {need_errs}")

            # Point git_commit at c1 while script_sha256 is c2 -> ERR_PROVENANCE_COMMIT_SCRIPT_MISMATCH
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
            mismatch_errs = verify_v2_provenance(gr)
            if not any(e.startswith("ERR_PROVENANCE_COMMIT_SCRIPT_MISMATCH") for e in mismatch_errs):
                failures.append(f"SELF_TEST_MISSED_COMMIT_SCRIPT_MISMATCH: {mismatch_errs}")

            # git_dirty: True -> ERR_DIRTY_PROVENANCE_TREE
            art_g.write_text(
                json.dumps(
                    {
                        "provenance": {
                            "is_dry_run": False,
                            "git_dirty": True,
                            "git_commit": c2_sha,
                            "script_path": "experiments/v2/exp_clean.py",
                            "script_sha256": s2_sha,
                            "dataset_hashes": {"d": "b" * 64},
                        }
                    }
                ),
                encoding="utf-8",
            )
            dirty_errs = verify_v2_provenance(gr)
            if not any(e.startswith("ERR_DIRTY_PROVENANCE_TREE") for e in dirty_errs):
                failures.append(f"SELF_TEST_MISSED_DIRTY_PROV_TREE: {dirty_errs}")

        # 16. Offline mocked verify_bibliography_online checks:
        #     (a) unknown identifier_type rejected and not counted;
        #     (b) moura2021lean4 missing/empty Crossref volume rejected unconditionally.
        with tempfile.TemporaryDirectory() as onl_tmp:
            onl_root = Path(onl_tmp) / "repo"
            (onl_root / "paper").mkdir(parents=True, exist_ok=True)
            (onl_root / "paper" / "bib_verification.json").write_text(
                json.dumps(
                    {
                        "entries": [
                            {
                                "bib_key": "badtype2026",
                                "identifier_type": "isbn",
                                "identifier": "978-0",
                                "verified_title": "Unknown Type",
                            },
                            {
                                "bib_key": "moura2021lean4",
                                "identifier_type": "doi",
                                "identifier": "10.1007/978-3-030-79876-5_37",
                                "verified_title": "The Lean 4 Theorem Prover and Programming Language",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            class _FakeResp:
                def __init__(self, data: bytes, status: int = 200) -> None:
                    self._data = data
                    self.status = status

                def read(self) -> bytes:
                    return self._data

                def __enter__(self) -> "_FakeResp":
                    return self

                def __exit__(self, *exc: Any) -> None:
                    return None

            def _fake_urlopen(req: Any, timeout: float = 15.0) -> _FakeResp:
                payload = {
                    "message": {
                        "title": ["The Lean 4 Theorem Prover and Programming Language"],
                    }
                }
                return _FakeResp(json.dumps(payload).encode("utf-8"))

            orig_urlopen = urllib.request.urlopen
            urllib.request.urlopen = _fake_urlopen  # type: ignore[assignment]
            try:
                onl_errs, onl_checked = verify_bibliography_online(onl_root)
            finally:
                urllib.request.urlopen = orig_urlopen  # type: ignore[assignment]
            if not any(e.startswith("ERR_ONLINE_BIB_UNSUPPORTED_TYPE") for e in onl_errs):
                failures.append(f"SELF_TEST_MISSED_UNKNOWN_ID_TYPE: {onl_errs}")
            if not any(e.startswith("ERR_ONLINE_BIB_VOLUME_MISMATCH") for e in onl_errs):
                failures.append(f"SELF_TEST_MISSED_EMPTY_MOURA_VOL: {onl_errs}")
            if onl_checked != 0:
                failures.append(f"SELF_TEST_ONLINE_CHECKED_COUNT: expected 0, got {onl_checked}")

    # Live repository verification + 1-digit mutation sweep across pins.tex & inline % pin:
    if live_root is not None and (live_root / "paper" / "references.bib").is_file():
        shared_json_cache: Dict[str, Any] = {}
        shared_metrics_cache: Dict[str, Dict[str, Any]] = {}
        live_errs, live_pins, live_inline_occs, _, _ = check_paper_repo(
            live_root,
            preloaded_json_cache=shared_json_cache,
            preloaded_metrics_cache=shared_metrics_cache,
        )
        if live_errs:
            failures.append(f"LIVE_PAPER_CHECK_FAILED: {live_errs}")
            return failures

        resolver = SourceResolver(live_root, shared_json_cache, shared_metrics_cache)
        for slug, entry in live_pins.items():
            mut_val = mutate_tex_token_by_one_digit(entry.tex_val)
            escaped_fmt = entry.fmt.replace("%", r"\%")
            mut_line = (
                f"\\PinDef{{{entry.slug}}}{{{mut_val}}}"
                f"{{{entry.source}#{entry.selector}}}{{{escaped_fmt}}}"
            )
            m_errs, _ = check_pins_tex_text(mut_line, "paper/generated/pins.tex", resolver)
            if not any(e.startswith("ERR_PIN_VALUE_MISMATCH") for e in m_errs):
                failures.append(
                    f"LIVE_PINDEF_SURVIVED[{slug}]: {entry.tex_val!r} -> {mut_val!r}: {m_errs}"
                )

        if live_inline_occs:
            qual_lean, unqual_lean = build_valid_lean_symbols(live_root, [])
            _, bib_keys = check_bibliography(live_root)
            pins_present = (live_root / "paper" / "generated" / "pins.tex").is_file()
            tex_by_rel: Dict[str, List[str]] = {}
            for occ in live_inline_occs:
                if occ.tex_rel not in tex_by_rel:
                    tex_by_rel[occ.tex_rel] = (
                        (live_root / occ.tex_rel)
                        .read_text(encoding="utf-8")
                        .splitlines(keepends=True)
                    )
                orig_lines = tex_by_rel[occ.tex_rel]
                orig_ln = orig_lines[occ.line_no - 1]
                mut_tok = mutate_tex_token_by_one_digit(occ.tex_token)
                mut_lines = list(orig_lines)
                mut_lines[occ.line_no - 1] = (
                    orig_ln[: occ.tok_start] + mut_tok + orig_ln[occ.tok_end :]
                )
                t_errs, _, _ = check_tex_file(
                    "".join(mut_lines),
                    occ.tex_rel,
                    live_pins,
                    pins_present,
                    resolver,
                    qual_lean,
                    unqual_lean,
                    bib_keys,
                )
                if not any(e.startswith("ERR_PIN_VALUE_MISMATCH") for e in t_errs):
                    failures.append(
                        f"LIVE_INLINE_PIN_SURVIVED[{occ.tex_rel}:{occ.line_no}]: "
                        f"{occ.tex_token!r} -> {mut_tok!r}: {t_errs}"
                    )

    return failures


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Repository root path")
    parser.add_argument("--check", action="store_true", help="Verify paper pins, citations, and hygiene")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic & live 1-digit drift self-tests")
    parser.add_argument("--file", type=str, default=None, help="Check a single relative .tex file")
    parser.add_argument(
        "--verify-online",
        action="store_true",
        help="Query live arXiv, Crossref DOI, and RFC Editor endpoints against bib_verification.json",
    )
    args = parser.parse_args(argv)

    if not args.check and not args.self_test and args.file is None and not args.verify_online:
        parser.error("must specify --check, --self-test, --verify-online, and/or --file REL_TEX")

    root = args.root.resolve()
    if args.self_test:
        st_failures = run_self_test(live_root=root)
        if st_failures:
            for f in st_failures:
                print(f"[FAIL] {f}", file=sys.stderr)
            return 1
        print(
            "[OK] check_paper_pins --self-test passed "
            "(synthetic negative/positive probes + live 1-digit drift sweep)"
        )

    if args.check or args.file is not None:
        prov_stats: Dict[str, Any] = {}
        errs, pins_dict, inline_occs, pin_calls, bib_keys = check_paper_repo(
            root, single_file_rel=args.file, provenance_stats=prov_stats
        )
        print(format_provenance_status_line(prov_stats))
        bundle_line = format_proof_bundle_status_line(prov_stats)
        if bundle_line is not None:
            print(bundle_line)
        if errs:
            for e in errs:
                print(f"[FAIL] {e}", file=sys.stderr)
            return 1
        target_desc = args.file if args.file is not None else "paper/"
        print(
            f"[OK] check_paper_pins --check passed on {target_desc} "
            f"(bib={len(bib_keys)} verified entries, pindefs={len(pins_dict)}, "
            f"pin_calls={pin_calls}, inline_pins={len(inline_occs)}, 0 hygiene/ident errors)"
        )

    if args.verify_online:
        on_errs, checked = verify_bibliography_online(root)
        if on_errs:
            for e in on_errs:
                print(f"[FAIL] {e}", file=sys.stderr)
            return 1
        print(f"[OK] check_paper_pins --verify-online passed ({checked} live primary bib records verified)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
