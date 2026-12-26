#!/usr/bin/env python3
"""Validate docs/headlines.toml & tools/AxiomReport.lean and render/check docs/metrics.md.

Usage:
    python3 -I -B tools/gen_metrics.py --sync-lean
    python3 -I -B tools/gen_metrics.py [axiom_report.out]
    python3 -I -B tools/gen_metrics.py --write [--ssh-host <user@host>]
    python3 -I -B tools/gen_metrics.py [axiom_report.out] --check
    python3 -I -B tools/gen_metrics.py --self-test

Rules this tool applies (the file is adapted from lean-shields' gen_metrics.py; see NOTICE):
- Zero vanity counts (no control counts, no mutation-survivor counts, no replayed-constant totals).
- Strict parser over `AxiomReport.lean` output: rejects any unknown line, any `Classical.choice`
  usage (> 0), any axiom outside `{propext, Quot.sound}` (`[]` for `certificate` headlines),
  any mismatch between `MODULE` rows and library/TOTAL sums, or any binder/headline mismatch.
- `--check` verifies repo `.pyc`/symlink hygiene, `lakefile.toml` orphan-module coverage,
  `tools/AxiomReport.lean` synchronization with `docs/headlines.toml`, and byte-for-byte
  reproducibility of `docs/metrics.md`.
"""
from __future__ import annotations

import argparse
import collections
import difflib
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True

try:
    import tomllib as _tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.9/3.10 stdlib fallback
    _tomllib = None


def _ensure_isolated_no_bytecode() -> None:
    """Re-exec with `-I -B` if invoked without isolated or dont_write_bytecode flags."""
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        os.execv(
            sys.executable,
            [sys.executable, "-I", "-B", os.path.abspath(__file__), *sys.argv[1:]],
        )


class ReportError(ValueError):
    """Raised on any schema, soundness, hygiene, or metric-rendering discrepancy."""


def _strip_toml_comment(line: str) -> str:
    in_str = False
    esc = False
    for idx, ch in enumerate(line):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "#":
                return line[:idx]
    if in_str:
        raise ReportError(f"unterminated string in TOML line: {line!r}")
    return line


def _parse_toml_value(raw: str) -> object:
    s = raw.strip()
    if s.startswith('"') and s.endswith('"'):
        try:
            return json.loads(s)
        except json.JSONDecodeError as exc:
            raise ReportError(f"invalid TOML string {s!r}: {exc}") from exc
    if s in ("true", "false"):
        return s == "true"
    if re.fullmatch(r"-?[0-9]+", s):
        return int(s)
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        items: list[object] = []
        buf: list[str] = []
        in_str = False
        esc = False
        depth = 0
        for ch in inner:
            if in_str:
                buf.append(ch)
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                    buf.append(ch)
                elif ch == "[":
                    depth += 1
                    buf.append(ch)
                elif ch == "]":
                    depth -= 1
                    buf.append(ch)
                elif ch == "," and depth == 0:
                    tok = "".join(buf).strip()
                    if tok:
                        items.append(_parse_toml_value(tok))
                    buf = []
                else:
                    buf.append(ch)
        tail = "".join(buf).strip()
        if tail:
            items.append(_parse_toml_value(tail))
        return items
    raise ReportError(f"unsupported TOML value: {s!r}")


def _loads_toml_fallback(text: str) -> dict:
    """Minimal strict TOML parser supporting tables, array-of-tables, strings, ints, bools, and lists."""
    root: dict = {}
    cur: dict = root
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        cleaned = _strip_toml_comment(lines[i]).strip()
        i += 1
        if not cleaned:
            continue
        if cleaned.startswith("[[") and cleaned.endswith("]]"):
            path = [p.strip() for p in cleaned[2:-2].split(".")]
            if not all(path):
                raise ReportError(f"invalid TOML array-of-tables header: {cleaned!r}")
            target = root
            for part in path[:-1]:
                nxt = target.get(part)
                if isinstance(nxt, list):
                    if not nxt or not isinstance(nxt[-1], dict):
                        raise ReportError(f"invalid parent array-of-tables {part!r}")
                    target = nxt[-1]
                elif isinstance(nxt, dict):
                    target = nxt
                elif nxt is None:
                    new_d: dict = {}
                    target[part] = new_d
                    target = new_d
                else:
                    raise ReportError(f"key collision on {part!r}")
            last = path[-1]
            arr = target.setdefault(last, [])
            if not isinstance(arr, list):
                raise ReportError(f"expected array-of-tables at {cleaned!r}")
            entry: dict = {}
            arr.append(entry)
            cur = entry
            continue
        if cleaned.startswith("[") and cleaned.endswith("]"):
            path = [p.strip() for p in cleaned[1:-1].split(".")]
            if not all(path):
                raise ReportError(f"invalid TOML table header: {cleaned!r}")
            target = root
            for part in path:
                nxt = target.setdefault(part, {})
                if not isinstance(nxt, dict):
                    raise ReportError(f"expected table at {part!r}")
                target = nxt
            cur = target
            continue
        if "=" not in cleaned:
            raise ReportError(f"malformed TOML statement: {cleaned!r}")
        key, val_raw = cleaned.split("=", 1)
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ReportError(f"invalid TOML key: {key!r}")
        if key in cur:
            raise ReportError(f"duplicate TOML key: {key!r}")
        val_str = val_raw.strip()
        while val_str.startswith("[") and val_str.count("[") > val_str.count("]"):
            if i >= len(lines):
                raise ReportError(f"unclosed multiline array for key {key!r}")
            val_str += " " + _strip_toml_comment(lines[i]).strip()
            i += 1
        cur[key] = _parse_toml_value(val_str)
    return root


def loads_toml(text: str) -> dict:
    if _tomllib is not None:
        try:
            return _tomllib.loads(text)
        except Exception as exc:  # noqa: BLE001
            raise ReportError(f"invalid TOML: {exc}") from exc
    return _loads_toml_fallback(text)


ROOT = pathlib.Path(__file__).resolve().parent.parent
HEADLINES_PATH = ROOT / "docs" / "headlines.toml"
AXIOM_REPORT_PATH = ROOT / "tools" / "AxiomReport.lean"
OUT_PATH = ROOT / "docs" / "metrics.md"

HEADER = "Generated by tools/gen_metrics.py from tools/AxiomReport.lean output; do not edit."
EXCLUDED_TOP = frozenset({".git", ".lake", ".venv", ".pytest_cache", ".superpowers"})
EXCLUDED_LEAN_TOP = frozenset({".git", ".lake", ".venv", ".pytest_cache", ".superpowers", "tools"})
EXCLUDED_LEAN_REL = frozenset({("runtime", "platonic_fastcert_rs", "target"), ("runtime", "build")})

ROLES = ("theorem", "negative", "certificate")
SCOPES = ("general", "default")
CASE_KEYS = frozenset({"id", "headline"})
HEADLINE_KEYS = frozenset({"name", "role", "scope", "note"})
ALLOWED_AXIOMS = frozenset({"propext", "Quot.sound"})

CASE_ID_RE = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*")
LEAN_NAME_RE = re.compile(r"Platonic(?:\.[A-Za-z_][A-Za-z0-9_']*)+")
MODULE_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*")
CITATION_RE = re.compile(r"`(Platonic(?:\.[A-Za-z_][A-Za-z0-9_']*)+)`")

TABLE_HEADER = "library | general theorems | closed theorems | using Classical.choice"
LIBRARY_ROW = re.compile(r"([A-Za-z_][A-Za-z0-9_]*) \| ([0-9]+) \| ([0-9]+) \| ([0-9]+)")
CLASSICAL_ROW = re.compile(r"constants of any kind using Classical\.choice: ([0-9]+)")
CATEGORY_KEYS = (
    "public_math_theorems",
    "public_evaluator_equiv_theorems",
    "public_certificate_theorems",
    "private_helper_theorems",
)
CATEGORY_RE = re.compile(
    r"CATEGORY (public_math_theorems|public_evaluator_equiv_theorems|public_certificate_theorems|private_helper_theorems) ([0-9]+)"
)
MODULE_RE = re.compile(r"MODULE (\S+) ([0-9]+) ([0-9]+) ([0-9]+)")
DECL_RE = re.compile(r"DECL (\S+) (theorem|def) (\S+)")
HEADLINE_RE = re.compile(
    r"HEADLINE (\S+) module=(\S+) (general|closed) vars=([0-9]+) insts=([0-9]+) hyps=([0-9]+) "
    r"atoms=([0-9]+) levels=(\S+)"
)
BINDER_KINDS = ("VAR", "INST", "HYP", "FIELD", "LET")
RECORD_KINDS = ("CATEGORY", "MODULE", "DECL", "HEADLINE", *BINDER_KINDS, "CONCL", "AXIOMS", "END")
SSH_HOST_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.@:-]*$")
REMOTE_BIN_RE = re.compile(r"^[A-Za-z0-9_./+-]+$")
IMPLICIT_TYPE = re.compile(r"[{⦃][^ ]+[}⦄] : (?:Type|Sort)(?: \S+)?")
EMBEDDED_REPORT_RE = re.compile(
    r"<details>\n<summary>Verbatim <code>AxiomReport\.lean</code> output "
    r"\(SHA-256: <code>([0-9a-f]{64})</code>\)</summary>\n\n```text\n(.*?)\n```\n\n</details>\n?\Z",
    re.S,
)

CELL_MAX = 160
CONCL_MAX = 320


def check_repo_hygiene(root: pathlib.Path = ROOT) -> None:
    """Reject any `.pyc` file (case-insensitive) or symlinked `__pycache__` in repo trees."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        here = pathlib.Path(dirpath)
        rel_parts = here.relative_to(root).parts
        if not rel_parts:
            dirnames[:] = [d for d in dirnames if d not in EXCLUDED_TOP]
        for d in list(dirnames):
            dp = here / d
            if d == "__pycache__":
                kind = "symlinked __pycache__" if dp.is_symlink() else "__pycache__ directory"
                raise ReportError(f"bytecode hygiene failure: {kind} at {dp.relative_to(root)}")
        for f in filenames:
            fp = here / f
            if fp.suffix.lower() == ".pyc":
                raise ReportError(f"bytecode hygiene failure: .pyc file at {fp.relative_to(root)}")


def _inside(path: pathlib.Path, root: pathlib.Path) -> pathlib.Path:
    cur = root
    for part in path.relative_to(root).parts:
        cur = cur / part
        if cur.is_symlink():
            raise ReportError(f"{cur.relative_to(root).as_posix()} is a symlink; refused")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ReportError(f"{path.relative_to(root).as_posix()} resolves outside repository")
    return path


def _lean_files(top: pathlib.Path, root: pathlib.Path, skip: frozenset[str] = frozenset()) -> list[pathlib.Path]:
    _inside(top, root)
    found: list[pathlib.Path] = []
    for dirpath, dirnames, filenames in os.walk(top, followlinks=False):
        here = pathlib.Path(dirpath)
        rel_parts = here.relative_to(root).parts
        pruned = set(skip) if here == top else set()
        for d in dirnames:
            if (*rel_parts, d) in EXCLUDED_LEAN_REL:
                pruned.add(d)
        for name in [*dirnames, *filenames]:
            if name not in pruned and (here / name).is_symlink():
                raise ReportError(f"{(here / name).relative_to(root).as_posix()} is a symlink; refused")
        if pruned:
            dirnames[:] = [d for d in dirnames if d not in pruned]
        for fn in filenames:
            if fn.endswith(".lean"):
                found.append(_inside(here / fn, root))
    return sorted(found)


def load_lake_modules(root: pathlib.Path = ROOT) -> tuple[dict, list[str]]:
    """Load `lakefile.toml`, enumerate all built library modules, and reject orphan `.lean` files."""
    lake_path = _inside(root / "lakefile.toml", root)
    if not lake_path.is_file():
        raise ReportError("lakefile.toml is missing")
    data = loads_toml(lake_path.read_text(encoding="utf-8"))
    if data.get("srcDir", ".") != ".":
        raise ReportError(f"package srcDir {data.get('srcDir')!r} must be '.' or absent")
    libs = data.get("lean_lib", [])
    if not isinstance(libs, list) or not libs:
        raise ReportError("lakefile.toml declares no [[lean_lib]]")
    declared = [lib.get("name") for lib in libs]
    targets = data.get("defaultTargets", [])
    if sorted(targets) != sorted(declared):
        raise ReportError(f"defaultTargets {sorted(targets)} != declared libraries {sorted(declared)}")

    all_mods: set[str] = set()
    built_files: set[pathlib.Path] = set()
    for lib in libs:
        raw_src = lib.get("srcDir", ".")
        if raw_src != ".":
            raise ReportError(f"library srcDir {raw_src!r} must be '.'")
        src = _inside(root / raw_src, root)
        roots = lib.get("roots")
        globs = lib.get("globs")
        if roots is None:
            lib_name = lib.get("name", "")
            if (src / f"{lib_name}.lean").is_file() or not globs or lib_name in globs:
                roots = [lib_name]
            else:
                roots = []
        mods: set[str] = set()
        for r in roots:
            if not isinstance(r, str) or not MODULE_NAME_RE.fullmatch(r):
                raise ReportError(f"invalid root module name {r!r}")
            mods.add(r)
        for g in globs or []:
            if not isinstance(g, str):
                raise ReportError(f"invalid glob {g!r}")
            if g.endswith(".*") or g.endswith(".+"):
                base = g[:-2]
                if not MODULE_NAME_RE.fullmatch(base):
                    raise ReportError(f"invalid glob base {base!r}")
                if g.endswith(".*"):
                    mods.add(base)
                top = src / base.replace(".", "/")
                if top.exists() or top.is_symlink():
                    for f in _lean_files(top, root):
                        mod = ".".join(f.relative_to(src).with_suffix("").parts)
                        if not MODULE_NAME_RE.fullmatch(mod):
                            raise ReportError(f"invalid module file name {mod!r}")
                        mods.add(mod)
            else:
                if not MODULE_NAME_RE.fullmatch(g):
                    raise ReportError(f"invalid glob module name {g!r}")
                mods.add(g)
        for m in mods:
            fp = (src / (m.replace(".", "/") + ".lean")).resolve()
            if not fp.is_file():
                raise ReportError(f"library module {m} missing expected file {fp.relative_to(root.resolve())}")
            built_files.add(fp)
        all_mods |= mods

    orphans = [
        f.relative_to(root).as_posix()
        for f in _lean_files(root, root, skip=EXCLUDED_LEAN_TOP)
        if f.resolve() not in built_files
    ]
    if orphans:
        raise ReportError(f"orphan .lean files outside lakefile.toml libraries: {', '.join(orphans)}")
    if not all_mods:
        raise ReportError("no Lean modules enumerated from lakefile.toml")
    return data, sorted(all_mods)


def load_headlines(path: pathlib.Path = HEADLINES_PATH) -> list[dict]:
    """Validate `docs/headlines.toml` and return its list of `[[case]]` dicts."""
    if not path.is_file():
        raise ReportError(f"{path} does not exist")
    data = loads_toml(path.read_text(encoding="utf-8"))

    errors: list[str] = []
    if set(data) != {"case"} or not isinstance(data["case"], list) or not data["case"]:
        raise ReportError(f"top-level keys in {path.name} must be non-empty [[case]] tables, got {sorted(data)}")

    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    for i, case in enumerate(data["case"]):
        where = f"case {i + 1}"
        if extra := set(case) - CASE_KEYS:
            errors.append(f"{where}: unknown keys {sorted(extra)}")
        cid = case.get("id")
        if not isinstance(cid, str) or not CASE_ID_RE.fullmatch(cid):
            errors.append(f"{where}: invalid case id {cid!r}")
        elif cid in seen_ids:
            errors.append(f"{where}: duplicate case id {cid!r}")
        else:
            seen_ids.add(cid)
            where = cid
        heads = case.get("headline")
        if not isinstance(heads, list) or not heads:
            errors.append(f"{where}: needs at least one [[case.headline]]")
            continue
        for j, h in enumerate(heads):
            at = f"{where} headline {j + 1}"
            if extra := set(h) - HEADLINE_KEYS:
                errors.append(f"{at}: unknown keys {sorted(extra)}")
            name = h.get("name")
            if not isinstance(name, str) or not LEAN_NAME_RE.fullmatch(name):
                errors.append(f"{at}: name {name!r} must be a fully qualified Platonic.* name")
            elif name in seen_names:
                errors.append(f"{at}: duplicate headline name {name}")
            else:
                seen_names.add(name)
            if h.get("role") not in ROLES:
                errors.append(f"{at}: role {h.get('role')!r} is not one of {', '.join(ROLES)}")
            if "scope" in h and h["scope"] not in SCOPES:
                errors.append(f"{at}: scope {h['scope']!r} is not one of {', '.join(SCOPES)}")
            if "note" in h:
                note = h["note"]
                if not isinstance(note, str) or not note.strip() or "\n" in note:
                    errors.append(f"{at}: note must be a non-empty single line")
                elif not CITATION_RE.search(note):
                    errors.append(f"{at}: note cites no theorem (expected backticked `Platonic.*` name)")
    if errors:
        raise ReportError("\n".join(errors))
    return data["case"]


def extract_citations(cases: list[dict]) -> list[str]:
    return sorted({c for case in cases for h in case["headline"] for c in CITATION_RE.findall(h.get("note", ""))})


def _name_list_block(def_name: str, names: list[str]) -> str:
    if not names:
        return f"def {def_name} : List Name :=\n  []\n"
    body = ",\n   ".join(f"`{n}" for n in names)
    return f"def {def_name} : List Name :=\n  [{body}]\n"


def _replace_block(text: str, def_name: str, block: str) -> str:
    pattern = rf"def {def_name} : List Name :=\n  \[[^\]]*\]\n(?=\n(?:/--|def |#eval ))"
    new, count = re.subn(pattern, lambda _: block, text)
    if count != 1:
        raise ReportError(
            f"tools/AxiomReport.lean must contain exactly one `def {def_name}` block; found {count}"
        )
    return new


def render_axiom_report_lean(text: str, mods: list[str], cases: list[dict]) -> str:
    """Render updated imports, `reportLibs`, `headlines`, `certificateHeadlines`, and `citations`."""
    _head, sep, rest = text.partition("\n/-!")
    if not sep:
        raise ReportError("tools/AxiomReport.lean missing `/-!` module docstring delimiter")
    new_head = "import Lean\n" + "\n".join(f"import {m}" for m in mods) + "\n"
    roots = sorted({m.split(".")[0] for m in mods})
    libs_block = f"def reportLibs : List Name :=\n  [{', '.join(f'`{r}' for r in roots)}]\n"
    all_headlines = [h["name"] for c in cases for h in c["headline"]]
    cert_headlines = [h["name"] for c in cases for h in c["headline"] if h["role"] == "certificate"]
    cites = extract_citations(cases)
    rest = _replace_block(rest, "reportLibs", libs_block)
    rest = _replace_block(rest, "headlines", _name_list_block("headlines", all_headlines))
    rest = _replace_block(rest, "certificateHeadlines", _name_list_block("certificateHeadlines", cert_headlines))
    rest = _replace_block(rest, "citations", _name_list_block("citations", cites))
    return new_head + sep + rest


def parse(text: str) -> dict:
    """Strictly parse `AxiomReport.lean` stdout into structured library, category, module, decl, and headline data."""
    libraries: dict[str, tuple[int, int, int]] = {}
    total: tuple[int, int, int] | None = None
    classical_any: int | None = None
    categories: dict[str, int] = {}
    modules: dict[str, tuple[int, int, int]] = {}
    decls: dict[str, dict[str, list[str]]] = collections.defaultdict(lambda: {"theorem": [], "def": []})
    headlines: dict[str, dict] = {}
    cur: dict | None = None

    for n, line in enumerate(text.splitlines(), 1):
        def fail(msg: str) -> ReportError:
            return ReportError(f"line {n}: {msg}: {line[:120]!r}")

        if line == TABLE_HEADER:
            continue
        if m := LIBRARY_ROW.fullmatch(line):
            row = (int(m[2]), int(m[3]), int(m[4]))
            if row[2] != 0:
                raise fail(f"non-zero Classical.choice theorem count ({row[2]})")
            if m[1] == "TOTAL":
                if total is not None:
                    raise fail("duplicate TOTAL row")
                total = row
            elif m[1] in libraries:
                raise fail("duplicate library row")
            else:
                libraries[m[1]] = row
            continue
        if m := CLASSICAL_ROW.fullmatch(line):
            if classical_any is not None:
                raise fail("duplicate Classical.choice constants row")
            classical_any = int(m[1])
            if classical_any != 0:
                raise fail(f"Classical.choice used by {classical_any} constant(s); zero permitted")
            continue

        kind = line.split(" ", 1)[0]
        if kind not in RECORD_KINDS:
            raise fail(f"unknown record kind {kind!r}")
        if kind == "CATEGORY":
            if cur is not None:
                raise fail("CATEGORY inside a HEADLINE record")
            if not (m := CATEGORY_RE.fullmatch(line)):
                raise fail("malformed CATEGORY")
            if m[1] in categories:
                raise fail(f"duplicate CATEGORY {m[1]}")
            categories[m[1]] = int(m[2])
        elif kind == "MODULE":
            if cur is not None:
                raise fail("MODULE inside a HEADLINE record")
            if not (m := MODULE_RE.fullmatch(line)):
                raise fail("malformed MODULE")
            if m[1] in modules:
                raise fail("duplicate MODULE")
            mrow = (int(m[2]), int(m[3]), int(m[4]))
            if mrow[2] != 0:
                raise fail(f"module {m[1]} has non-zero Classical.choice count ({mrow[2]})")
            modules[m[1]] = mrow
        elif kind == "DECL":
            if cur is not None:
                raise fail("DECL inside a HEADLINE record")
            if not (m := DECL_RE.fullmatch(line)):
                raise fail("malformed DECL")
            mod_name, decl_kind, full_name = m[1], m[2], m[3]
            if full_name in decls[mod_name][decl_kind]:
                raise fail(f"duplicate DECL {full_name}")
            decls[mod_name][decl_kind].append(full_name)
        elif kind == "HEADLINE":
            if cur is not None:
                raise fail("HEADLINE before the previous record's END")
            if not (m := HEADLINE_RE.fullmatch(line)):
                raise fail("malformed HEADLINE")
            if m[1] in headlines:
                raise fail("duplicate HEADLINE")
            cur = {
                "name": m[1],
                "module": m[2],
                "label": m[3],
                "vars": int(m[4]),
                "insts": int(m[5]),
                "hyps": int(m[6]),
                "atoms": int(m[7]),
                "levels": m[8],
                "binders": [],
                "concl": None,
                "axioms": None,
            }
            headlines[m[1]] = cur
        elif cur is None:
            raise fail(f"{kind} outside a HEADLINE record")
        elif kind in BINDER_KINDS:
            if cur["concl"] is not None:
                raise fail(f"{kind} after CONCL")
            binder, sep, rest = line[len(kind) + 1 :].partition(" : ")
            if not sep or not binder:
                raise fail(f"malformed {kind}")
            if kind == "FIELD" and (not cur["binders"] or cur["binders"][-1][0] not in ("HYP", "FIELD")):
                raise fail("FIELD not after a HYP")
            cur["binders"].append((kind, binder, rest))
        elif kind == "CONCL":
            if cur["concl"] is not None:
                raise fail("second CONCL")
            cur["concl"] = line[len("CONCL ") :]
        elif kind == "AXIOMS":
            if cur["concl"] is None or cur["axioms"] is not None:
                raise fail("AXIOMS out of order")
            ax = line[len("AXIOMS ") :]
            axs = [] if ax == "-" else ax.split(",")
            bad_axs = [a for a in axs if a not in ALLOWED_AXIOMS]
            if bad_axs:
                raise fail(f"{cur['name']} depends on forbidden axiom(s): {', '.join(bad_axs)}")
            cur["axioms"] = axs
        elif kind == "END":
            if line != "END" or cur["axioms"] is None:
                raise fail("END out of order")
            counts = collections.Counter(k for k, _, _ in cur["binders"])
            if (counts["VAR"], counts["INST"], counts["HYP"]) != (cur["vars"], cur["insts"], cur["hyps"]):
                raise fail(f"{cur['name']}: binder lines do not match vars/insts/hyps")
            cur = None

    if cur is not None:
        raise ReportError(f"{cur['name']}: record has no END")
    if not libraries or total is None or classical_any is None:
        raise ReportError("the axiom report's library table is missing (did the soundness gate fail?)")
    if not modules:
        raise ReportError("no MODULE rows")

    sums: dict[str, list[int]] = {}
    for mod, row in modules.items():
        acc = sums.setdefault(mod.split(".")[0], [0, 0, 0])
        for i in range(3):
            acc[i] += row[i]
    if {k: tuple(v) for k, v in sums.items()} != libraries:
        raise ReportError("MODULE rows do not sum to the library rows")
    if tuple(map(sum, zip(*libraries.values()))) != total:
        raise ReportError("library rows do not sum to TOTAL")
    if set(categories) != set(CATEGORY_KEYS):
        missing_cats = sorted(set(CATEGORY_KEYS) - set(categories))
        raise ReportError(f"missing CATEGORY rows: {', '.join(missing_cats)}")
    public_sum = (
        categories["public_math_theorems"]
        + categories["public_evaluator_equiv_theorems"]
        + categories["public_certificate_theorems"]
    )
    if public_sum != total[0] + total[1]:
        raise ReportError(
            f"public CATEGORY sum ({public_sum}) != TOTAL public theorems ({total[0] + total[1]})"
        )
    for mod, mrow in modules.items():
        n_pub_decl_thms = len(decls.get(mod, {}).get("theorem", []))
        if mrow[0] + mrow[1] != n_pub_decl_thms:
            raise ReportError(
                f"MODULE {mod} count ({mrow[0] + mrow[1]}) != public DECL theorem count ({n_pub_decl_thms})"
            )

    return {
        "libraries": libraries,
        "total": total,
        "classical_any": classical_any,
        "categories": categories,
        "modules": modules,
        "decls": dict(decls),
        "headlines": headlines,
        "raw": text.rstrip("\n") + "\n",
    }


def code(s: str) -> str:
    """An inline Markdown code span that survives embedded backticks."""
    fence = "`" * (max((len(r) for r in re.findall(r"`+", s)), default=0) + 1)
    pad = " " if s.startswith("`") or s.endswith("`") else ""
    return f"{fence}{pad}{s}{pad}{fence}"


def cell(s: str, limit: int = CELL_MAX) -> str:
    """A Markdown table cell: truncated at `limit` with `…`, formatted as code, pipes escaped."""
    if len(s) > limit:
        s = s[: limit - 1] + "…"
    return code(s).replace("|", "\\|")


def binder_rows(binders: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """(binder, kind_label, type_str) per visible binder, hiding implicit sort/type variables."""
    rows: list[tuple[str, str, str]] = []
    for kind, binder, rest in binders:
        if kind == "VAR" and IMPLICIT_TYPE.fullmatch(f"{binder} : {rest}"):
            continue
        if kind == "HYP" and binder == "_":
            label = "unnamed hypothesis"
        else:
            label = {
                "VAR": "variable",
                "INST": "instance",
                "HYP": "hypothesis",
                "FIELD": "field",
                "LET": "let",
            }[kind]
        rows.append((binder, label, rest))
    return rows


def render(report: dict, cases: list[dict]) -> str:
    """Render `docs/metrics.md` deterministically from parsed `AxiomReport.lean` output and `cases`."""
    heads = report["headlines"]
    wanted = [h["name"] for c in cases for h in c["headline"]]
    if missing := [n for n in wanted if n not in heads]:
        raise ReportError(f"no HEADLINE record for {', '.join(missing)}")
    if extra := sorted(set(heads) - set(wanted)):
        raise ReportError(f"HEADLINE records not in docs/headlines.toml: {', '.join(extra)}")

    for c in cases:
        for h in c["headline"]:
            rec = heads[h["name"]]
            if h["role"] == "certificate":
                if rec["label"] != "closed":
                    raise ReportError(f"certificate headline {h['name']} must be closed, got {rec['label']}")
                if rec["axioms"]:
                    raise ReportError(
                        f"certificate headline {h['name']} must have zero axioms ([]), got {rec['axioms']}"
                    )

    module_cases: dict[str, set[str]] = collections.defaultdict(set)
    for c in cases:
        for h in c["headline"]:
            module_cases[heads[h["name"]]["module"]].add(c["id"])
    roles = collections.Counter(h["role"] for c in cases for h in c["headline"])

    out = [
        "# Metrics",
        "",
        f"> {HEADER}",
        "",
        "Regenerate with `python3 -I -B tools/gen_metrics.py --write`, which builds the library with Lean "
        "4.34.1 first; verify with "
        "`python3 -I -B tools/gen_metrics.py --check`, which needs `lake` on PATH or `--ssh-host`: "
        "without Lean it only compares this page with the report embedded in it. "
        "Headline selections and notes live in [`docs/headlines.toml`](headlines.toml). "
        "This page reports no control counts, no mutation-survivor counts and no replayed-constant totals.",
        "",
        "## Authored theorems per library",
        "",
        "**General** statements quantify over dimensions, vectors, matrices, or parameters; **closed** ones "
        "establish fixed concrete witnesses or `decide` bridge certificates (`isGeneral` in `tools/AxiomReport.lean`). "
        "Counts include **public authored theorems** only (`!Lean.isPrivateName`); module-private helpers and "
        "auto-generated structure/recursion lemmas are axiom-checked (`0` `Classical.choice`) and excluded from public totals.",
        "",
        "| Library | General | Closed | Using `Classical.choice` |",
        "| :--- | ---: | ---: | ---: |",
    ]
    tg = tc = tcl = 0
    for lib in sorted(report["libraries"]):
        g, c, cl = report["libraries"][lib]
        tg, tc, tcl = tg + g, tc + c, tcl + cl
        out.append(f"| `{lib}` | {g} | {c} | {cl} |")
    cats = report["categories"]
    out += [
        f"| TOTAL | {tg} | {tc} | {tcl} |",
        "",
        f"Constants of any kind using `Classical.choice`, auto-generated ones included: {report['classical_any']}.",
        "",
        "## Theorem accounting breakdown",
        "",
        "Public theorem totals (`Platonic` and `TOTAL` above, and every `MODULE` row below) partition cleanly into "
        "mathematical theorems, evaluator-equivalence bridge lemmas, and empirical certificate witnesses; "
        "module-private proof helpers are reported separately for transparency:",
        "",
        "| Category | Count | Scope |",
        "| :--- | ---: | :--- |",
        f"| Public Mathematical Theorems | {cats['public_math_theorems']} | Public theorems in the theory modules, basic linear algebra included (excluding `FastEval` and `fast*`/`list*` evaluator-equivalence lemmas) |",
        f"| Public Evaluator-Equivalence Lemmas | {cats['public_evaluator_equiv_theorems']} | `Platonic.FastEval` public lemmas and `fast*` / `list*` / `16384` binary-CPS reflection & soundness bridge lemmas |",
        f"| Public Certificate Witnesses | {cats['public_certificate_theorems']} | Empirical bridge certificates & instantiated source-safety soundness corollaries in `Platonic.Certificates` (`[]` on `decide` witnesses, `[propext, Quot.sound]` max, `0` `Classical.choice`) |",
        f"| Private Helper Theorems | {cats['private_helper_theorems']} | Module-private (`private theorem`) proof helpers; axiom-audited (`0` `Classical.choice`) and excluded from public totals |",
        "",
        "## Authored theorems per module",
        "",
        "The case column lists the cases in [`docs/headlines.toml`](headlines.toml) whose headlines live in each module.",
        "",
        "| Module | Case | General | Closed | Using `Classical.choice` |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for mod in sorted(report["modules"]):
        g, c, cl = report["modules"][mod]
        ids = ", ".join(sorted(module_cases.get(mod, ()))) or "—"
        out.append(f"| `{mod}` | {ids} | {g} | {c} | {cl} |")

    out += [
        "",
        "## Headline hypothesis inventory",
        "",
        f"{len(wanted)} headlines in {len(cases)} cases: "
        + ", ".join(f"{roles[r]} {r}" for r in ROLES) + ".",
        "",
        "- **Role:** `theorem` is a positive result, general or closed, `negative` an impossibility theorem, a "
        "counterexample or another closed worked example, and `certificate` a closed `decide` statement "
        "about recorded vectors (required to have `axioms: none`). "
        "**Scope:** `general` quantifies over arbitrary dimensions/parameters, `default` pins concrete "
        "dimensions or empirical bridge matrices.",
        "- **Label:** `AxiomReport.lean`'s `general`/`closed` classifier over the elaborated type. "
        "`vars` counts non-`Prop` binders; `insts` counts typeclass instance binders; `hyps` counts `Prop` "
        "binders; `atoms` counts their top-level `∧` conjuncts (or fields for a `Prop` structure) without unfolding.",
        f"- **Binders:** listed in exact binder order, hiding implicit universe-level type variables. "
        f"Types are truncated at {CELL_MAX} characters and conclusions at {CONCL_MAX} characters (`…`) "
        "in the Markdown table only; the verbatim report below records every binder in full.",
        "- **Note:** a single-line factual qualification citing at least one verified theorem in `Platonic`.",
    ]

    for case in cases:
        out += ["", f"### {case['id']}"]
        for h in case["headline"]:
            r = heads[h["name"]]
            axioms = ", ".join(f"`{a}`" for a in r["axioms"]) or "none"
            levels = f", universe levels {r['levels']}" if r["levels"] != "-" else ""
            out += [
                "",
                f"#### {code(h['name'])}",
                "",
                f"{h['role']} · scope {h.get('scope', '—')} · **{r['label']}** "
                f"(vars={r['vars']}, insts={r['insts']}, hyps={r['hyps']}, atoms={r['atoms']}{levels}) · "
                f"axioms: {axioms}",
                "",
            ]
            rows = binder_rows(r["binders"])
            if rows:
                out += ["| Binder | Kind | Type |", "| :--- | :--- | :--- |"]
                out += [f"| {cell(b)} | {k} | {cell(t)} |" for b, k, t in rows]
                out.append("")
            concl = r["concl"] if len(r["concl"]) <= CONCL_MAX else r["concl"][: CONCL_MAX - 1] + "…"
            out.append(f"**Conclusion:** {code(concl)}")
            if "note" in h:
                out += ["", f"**Note:** {h['note']}"]

    out += [
        "",
        "## Verified public declarations",
        "",
        "Every public user-authored theorem and definition verified by `tools/AxiomReport.lean` in `Platonic` "
        "(used by `tools/check_report_pins.py` to prevent stale or hallucinated Lean identifiers in reports):",
        "",
        "| Module | Authored Theorems | Public Definitions & Types |",
        "| :--- | :--- | :--- |",
    ]
    for mod in sorted(report["modules"]):
        mod_decls = report["decls"].get(mod, {"theorem": [], "def": []})
        thms = ", ".join(f"`{n}`" for n in sorted(mod_decls["theorem"])) or "—"
        defs = ", ".join(f"`{n}`" for n in sorted(mod_decls["def"])) or "—"
        out.append(f"| `{mod}` | {thms} | {defs} |")

    raw = report["raw"]
    if "```" in raw:
        raise ReportError("raw AxiomReport output unexpectedly contains triple backticks")
    raw_sha256 = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    out += [
        "",
        "<details>",
        f"<summary>Verbatim <code>AxiomReport.lean</code> output (SHA-256: <code>{raw_sha256}</code>)</summary>",
        "",
        "```text",
        raw.rstrip("\n"),
        "```",
        "",
        "</details>",
    ]
    return "\n".join(out) + "\n"


def _extract_embedded_report(md_text: str) -> str:
    m = EMBEDDED_REPORT_RE.search(md_text)
    if not m:
        raise ReportError(
            "docs/metrics.md is missing or has a malformed embedded Verbatim AxiomReport.lean block"
        )
    expected_sha, body = m.group(1), m.group(2) + "\n"
    actual_sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    if actual_sha != expected_sha:
        raise ReportError(
            f"embedded AxiomReport SHA-256 mismatch: header={expected_sha[:12]}… != body={actual_sha[:12]}…"
        )
    return body


def _validate_ssh_host(ssh_host: str) -> str:
    host = ssh_host.strip()
    if not host or not SSH_HOST_RE.fullmatch(host):
        raise ReportError(f"ERR_INVALID_SSH_HOST: {ssh_host!r}")
    return host


def _run_remote_axiom_report(root: pathlib.Path, ssh_host: str) -> str:
    host = _validate_ssh_host(ssh_host)
    remote_lean_hint = os.environ.get("PLATONIC_REMOTE_LEAN_BIN", "").strip()
    if remote_lean_hint and not REMOTE_BIN_RE.fullmatch(remote_lean_hint):
        raise ReportError(f"ERR_INVALID_REMOTE_LEAN_BIN: {remote_lean_hint!r}")

    remote_script = (
        f'REMOTE_LEAN_HINT="{remote_lean_hint}"\n'
        "set -euo pipefail\n"
        'EXTRA_LEAN_PATH=""\n'
        'if [ -n "${PLATONIC_REMOTE_LEAN_BIN:-}" ] && [ -d "${PLATONIC_REMOTE_LEAN_BIN}" ]; then\n'
        '  EXTRA_LEAN_PATH="${PLATONIC_REMOTE_LEAN_BIN}:"\n'
        'elif [ -n "$REMOTE_LEAN_HINT" ] && [ -d "$REMOTE_LEAN_HINT" ]; then\n'
        '  EXTRA_LEAN_PATH="$REMOTE_LEAN_HINT:"\n'
        "fi\n"
        'export PATH="${EXTRA_LEAN_PATH}$HOME/.elan/bin:/usr/local/bin:/usr/bin:/bin:$PATH"\n'
        "if ! command -v lake >/dev/null 2>&1; then\n"
        '  DISCOVERED_BIN="$(find "$HOME" -maxdepth 6 -path "*/lean-4.34.1*/bin" -type d 2>/dev/null | head -n 1 || true)"\n'
        '  if [ -z "$DISCOVERED_BIN" ]; then\n'
        '    DISCOVERED_DIR="$(find "$HOME" -maxdepth 5 -path "*/lean-4.34.1*" -type d 2>/dev/null | head -n 1 || true)"\n'
        '    if [ -n "$DISCOVERED_DIR" ] && [ -d "$DISCOVERED_DIR/bin" ]; then\n'
        '      DISCOVERED_BIN="$DISCOVERED_DIR/bin"\n'
        "    fi\n"
        "  fi\n"
        '  if [ -n "$DISCOVERED_BIN" ]; then\n'
        '    export PATH="$DISCOVERED_BIN:$PATH"\n'
        "  fi\n"
        "fi\n"
        "if ! command -v lake >/dev/null 2>&1; then\n"
        '  echo "ERR_REMOTE_LAKE_NOT_FOUND: could not locate lake on remote host" >&2\n'
        "  exit 2\n"
        "fi\n"
        'TMPDIR="$(mktemp -d /tmp/platonic-metrics.XXXXXX)"\n'
        'trap \'rm -rf "$TMPDIR"\' EXIT\n'
        'cd "$TMPDIR"\n'
        "tar -xzf -\n"
        'find . -name "._*" -delete\n'
        "for cert_file in Platonic/Certificates/*.lean; do\n"
        '  [ -f "$cert_file" ] || continue\n'
        '  cert_mod="$(printf \'%s\' "${cert_file%.lean}" | tr \'/\' \'.\')"\n'
        '  lake build --wfail "$cert_mod" >&2\n'
        "done\n"
        "lake build --wfail >&2\n"
        "lake env lean -DwarningAsError=true tools/AxiomReport.lean\n"
    )

    tar_env = dict(os.environ)
    tar_env["COPYFILE_DISABLE"] = "1"
    tar_cmd = [
        "tar",
        "--no-xattrs",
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
    ]
    ssh_cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "--",
        host,
        remote_script,
    ]
    tar_proc = subprocess.Popen(
        tar_cmd,
        cwd=root,
        env=tar_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert tar_proc.stdout is not None
    ssh_proc = subprocess.Popen(
        ssh_cmd,
        cwd=root,
        stdin=tar_proc.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=False,
    )
    tar_proc.stdout.close()
    ssh_out_bytes, ssh_err_bytes = ssh_proc.communicate()
    _, tar_err_bytes = tar_proc.communicate()
    if ssh_proc.returncode != 0:
        detail = (
            ssh_out_bytes.decode("utf-8", errors="replace")
            + "\n"
            + ssh_err_bytes.decode("utf-8", errors="replace")
        ).strip()
        raise ReportError(f"remote AxiomReport.lean failed (exit {ssh_proc.returncode}):\n{detail}")
    if tar_proc.returncode != 0:
        raise ReportError(
            f"local tar archive failed (exit {tar_proc.returncode}): "
            f"{tar_err_bytes.decode('utf-8', errors='replace').strip()}"
        )
    return ssh_out_bytes.decode("utf-8")


def _run_live_axiom_report(root: pathlib.Path = ROOT, ssh_host: str | None = None) -> str:
    cli_host = (ssh_host or "").strip()
    env_host = os.environ.get("PLATONIC_SSH_HOST", "").strip()
    if cli_host:
        return _run_remote_axiom_report(root, cli_host)
    lake = shutil.which("lake")
    if lake is not None:
        # One certificate module at a time: built together they need their memory at the same time.
        print(
            "[NOTE] building the Lean library first; on an unbuilt tree this takes about half an hour",
            file=sys.stderr,
        )
        certificates = sorted((root / "Platonic" / "Certificates").glob("*.lean"))
        for targets in [[f"Platonic.Certificates.{path.stem}"] for path in certificates] + [[]]:
            build_proc = subprocess.run(
                [lake, "build", "--wfail", *targets],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            if build_proc.returncode != 0:
                detail = (build_proc.stdout + "\n" + build_proc.stderr).strip()
                command = " ".join(["lake build --wfail", *targets])
                raise ReportError(f"`{command}` failed (exit {build_proc.returncode}):\n{detail}")
        proc = subprocess.run(
            [lake, "env", "lean", "-DwarningAsError=true", "tools/AxiomReport.lean"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stdout + "\n" + proc.stderr).strip()
            raise ReportError(f"`lake env lean tools/AxiomReport.lean` failed (exit {proc.returncode}):\n{detail}")
        return proc.stdout
    if env_host:
        return _run_remote_axiom_report(root, env_host)
    raise ReportError(
        "ERR_NO_LEAN_TOOLCHAIN: `lake` is not on PATH and neither <axiom-report-output>, "
        "--ssh-host <user@host>, nor PLATONIC_SSH_HOST was provided"
    )


def run_self_test() -> int:
    """Verify TOML parser, soundness invariants, note citation gates, and 1-char tamper rejection."""
    check_repo_hygiene(ROOT)
    loaded_cases = load_headlines(HEADLINES_PATH)
    if len(loaded_cases) < 5:
        raise AssertionError(f"expected >= 5 headline cases in docs/headlines.toml, got {len(loaded_cases)}")

    sample_cases = [
        {
            "id": "demo-case",
            "headline": [
                {
                    "name": "Platonic.Demo.gen_thm",
                    "role": "theorem",
                    "scope": "general",
                    "note": "Backed by closed witness `Platonic.Demo.cert_thm`.",
                },
                {
                    "name": "Platonic.Demo.cert_thm",
                    "role": "certificate",
                    "scope": "default",
                },
            ],
        }
    ]
    sample_out = "\n".join(
        [
            TABLE_HEADER,
            "Platonic | 1 | 1 | 0",
            "TOTAL | 1 | 1 | 0",
            "constants of any kind using Classical.choice: 0",
            "CATEGORY public_math_theorems 1",
            "CATEGORY public_evaluator_equiv_theorems 0",
            "CATEGORY public_certificate_theorems 1",
            "CATEGORY private_helper_theorems 2",
            "MODULE Platonic 0 0 0",
            "MODULE Platonic.Demo 1 1 0",
            "DECL Platonic.Demo def Platonic.Demo.myVec",
            "DECL Platonic.Demo theorem Platonic.Demo.cert_thm",
            "DECL Platonic.Demo theorem Platonic.Demo.gen_thm",
            "HEADLINE Platonic.Demo.gen_thm module=Platonic.Demo general vars=1 insts=0 hyps=1 atoms=1 levels=-",
            "VAR d : Nat",
            "HYP hPos : 0 < d",
            "CONCL d = d",
            "AXIOMS propext",
            "END",
            "HEADLINE Platonic.Demo.cert_thm module=Platonic.Demo closed vars=0 insts=0 hyps=0 atoms=0 levels=-",
            "CONCL true = true",
            "AXIOMS -",
            "END",
            "",
        ]
    )
    parsed = parse(sample_out)
    rendered = render(parsed, sample_cases)
    extracted = _extract_embedded_report(rendered)
    if render(parse(extracted), sample_cases) != rendered:
        raise AssertionError("round-trip render mismatch in self-test")

    # Negative control 0: public CATEGORY mismatch or leading-dash --ssh-host must be rejected
    bad_cat_sum = sample_out.replace(
        "CATEGORY public_math_theorems 1",
        "CATEGORY public_math_theorems 3",
    )
    try:
        parse(bad_cat_sum)
    except ReportError:
        pass
    else:
        raise AssertionError("failed to reject mismatched public CATEGORY partition")

    for bad_host in ("-V", "-oProxyCommand=evil", "--bad-flag", "bad host"):
        try:
            _validate_ssh_host(bad_host)
        except ReportError:
            pass
        else:
            raise AssertionError(f"failed to reject invalid ssh host {bad_host!r}")

    # Negative control 1: Classical.choice > 0 must be rejected
    bad_choice = sample_out.replace(
        "constants of any kind using Classical.choice: 0",
        "constants of any kind using Classical.choice: 1",
    )
    try:
        parse(bad_choice)
    except ReportError:
        pass
    else:
        raise AssertionError("failed to reject non-zero Classical.choice")

    # Negative control 2: sorryAx must be rejected
    bad_ax = sample_out.replace("AXIOMS propext", "AXIOMS sorryAx")
    try:
        parse(bad_ax)
    except ReportError:
        pass
    else:
        raise AssertionError("failed to reject sorryAx")

    # Negative control 3: certificate headline with propext must be rejected
    bad_cert_ax = sample_out.replace("AXIOMS -\nEND", "AXIOMS propext\nEND")
    try:
        render(parse(bad_cert_ax), sample_cases)
    except ReportError:
        pass
    else:
        raise AssertionError("failed to reject certificate headline with non-empty axioms")

    # Negative control 4: 1-digit edit to rendered Markdown fails round-trip / SHA-256 check
    tampered_md = rendered.replace("| `Platonic` | 1 | 1 | 0 |", "| `Platonic` | 2 | 1 | 0 |")
    if tampered_md == render(parse(_extract_embedded_report(tampered_md)), sample_cases):
        raise AssertionError("failed to catch 1-digit drift in rendered docs/metrics.md")

    # Negative control 5: note without backticked Platonic.* theorem citation must fail
    bad_toml = '[[case]]\nid = "demo"\n[[case.headline]]\nname = "Platonic.Demo.t"\nrole = "theorem"\nnote = "No theorem cited here."\n'
    try:
        tmp_data = _loads_toml_fallback(bad_toml)
        if CITATION_RE.search(tmp_data["case"][0]["headline"][0]["note"]):
            raise AssertionError("unexpected citation match")
    except ReportError as exc:
        raise AssertionError(f"unexpected TOML parse error: {exc}") from exc

    print("gen_metrics.py --self-test: PASS (all positive & negative controls verified)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate headlines/axioms and render docs/metrics.md.")
    parser.add_argument("report", nargs="?", help="path to recorded `lake env lean tools/AxiomReport.lean` output")
    parser.add_argument("--write", action="store_true", help="write regenerated docs/metrics.md from live or recorded report")
    parser.add_argument("--check", action="store_true", help="verify hygiene, sync, and docs/metrics.md without writing")
    parser.add_argument("--sync-lean", action="store_true", help="update generated lists/imports in tools/AxiomReport.lean")
    parser.add_argument("--self-test", action="store_true", help="run parser and tamper-detection self-tests")
    parser.add_argument(
        "--ssh-host",
        default=None,
        help="SSH host (<user@host>) to run AxiomReport.lean on; without it --write also reads PLATONIC_SSH_HOST",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    try:
        if args.write and args.check:
            raise ReportError("--write and --check are mutually exclusive")
        if args.ssh_host is not None:
            _validate_ssh_host(args.ssh_host)
        elif os.environ.get("PLATONIC_SSH_HOST", "").strip():
            _validate_ssh_host(os.environ["PLATONIC_SSH_HOST"])

        check_repo_hygiene(ROOT)
        cases = load_headlines(HEADLINES_PATH)
        _lake_data, mods = load_lake_modules(ROOT)
        axiom_text = _inside(AXIOM_REPORT_PATH, ROOT).read_text(encoding="utf-8")
        expected_axiom_text = render_axiom_report_lean(axiom_text, mods, cases)

        if args.sync_lean:
            if args.check or args.write:
                raise ReportError("--sync-lean is mutually exclusive with --check and --write")
            AXIOM_REPORT_PATH.write_text(expected_axiom_text, encoding="utf-8")
            return 0

        if expected_axiom_text != axiom_text:
            if args.check:
                raise ReportError(
                    "tools/AxiomReport.lean is out of sync with lakefile.toml / docs/headlines.toml; "
                    "run `python3 -I -B tools/gen_metrics.py --sync-lean`"
                )
            AXIOM_REPORT_PATH.write_text(expected_axiom_text, encoding="utf-8")

        if args.report is not None:
            raw_report = pathlib.Path(args.report).read_text(encoding="utf-8")
        elif args.ssh_host is not None:
            raw_report = _run_live_axiom_report(ROOT, ssh_host=args.ssh_host)
        elif shutil.which("lake") is not None:
            raw_report = _run_live_axiom_report(ROOT)
        elif args.check:
            if not OUT_PATH.is_file():
                raise ReportError("docs/metrics.md does not exist yet")
            raw_report = _extract_embedded_report(_inside(OUT_PATH, ROOT).read_text(encoding="utf-8"))
            print(
                "[NOTE] gen_metrics: no `lake` on PATH and no --ssh-host, so docs/metrics.md was compared "
                "with the report embedded in it, not with Lean",
                file=sys.stderr,
            )
        else:
            raw_report = _run_live_axiom_report(ROOT)

        new_md = render(parse(raw_report), cases)
        if not args.check:
            OUT_PATH.write_text(new_md, encoding="utf-8")
            return 0

        old_md = _inside(OUT_PATH, ROOT).read_text(encoding="utf-8") if OUT_PATH.is_file() else ""
        if old_md == new_md:
            return 0
        print("gen_metrics: docs/metrics.md is stale; regenerate from AxiomReport.lean output")
        sys.stdout.writelines(
            list(
                difflib.unified_diff(
                    old_md.splitlines(keepends=True),
                    new_md.splitlines(keepends=True),
                    "docs/metrics.md (committed)",
                    "docs/metrics.md (generated)",
                    n=1,
                )
            )[:60]
        )
        return 1
    except ReportError as exc:
        print(f"gen_metrics: FAIL: {exc}")
        return 1


if __name__ == "__main__":
    _ensure_isolated_no_bytecode()
    sys.exit(main())
