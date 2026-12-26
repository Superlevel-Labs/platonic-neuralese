#!/usr/bin/env python3
"""Deterministic LaTeX monograph builder, log gate, and standalone arXiv bundle verifier.

Pure-stdlib build and verification tool for ``paper/main.tex``:
1. ``--build``: Compiles ``paper/main.tex`` via ``tectonic -k --keep-logs``, syncs
   ``paper/build/main.bbl`` -> ``paper/main.bbl``, audits ``paper/build/main.log``
   for zero undefined references, zero undefined citations, zero multiply-defined
   labels, zero package/TeX errors, ``max_overfull_hbox_pt <= 10.0``, and
   ``page_count >= 35``, and only then writes
   ``paper/build/platonic_neuralese_monograph.pdf``. A build that fails leaves no such file.
2. ``--check-arxiv``: Builds a reproducible gzip archive
   ``paper/build/platonic_neuralese_arxiv.tar.gz`` containing only ``.tex`` sources
   and pre-built ``main.bbl`` (excluding ``references.bib``, ``bib_verification.json``,
   ``.aux``, ``.log``, and ``.pdf``), verifies zero private host paths leak inside
   archive members, extracts into an isolated ``/tmp`` directory, and compiles from
   ``main.bbl`` alone to prove standalone BibTeX-less arXiv AutoTeX readiness with
   identical page count.
3. ``--copy-pdf DEST``: Copies the verified monograph PDF to ``DEST`` and verifies
   byte-for-byte SHA-256 equality.
4. ``--self-test``: Unit-tests the TeX log parser and tarball leak detector against
   synthetic failure fixtures (undefined reference, undefined citation including
   79-column wrapped TeX log lines, multiply-defined label, ``Package platonic Error``,
   ``25.4pt`` ``Overfull \\hbox``, low page count, and private home-directory path leak).

Usage:
    python3 -I -B tools/build_paper.py --self-test [--root DIR]
    python3 -I -B tools/build_paper.py --build --check-arxiv [--copy-pdf DEST] [--root DIR]
"""

from __future__ import annotations

import posix
import sys

if __name__ == "__main__" and not (sys.flags.isolated and sys.flags.dont_write_bytecode):
    posix.execv(sys.executable, [sys.executable, "-I", "-B", *sys.argv])

import argparse
import ast
import gzip
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
from typing import Any, Optional

DEFAULT_ROOT = Path(__file__).resolve().parent.parent
INFRA_PRUNE_DIRS = frozenset({".git", ".venv", ".lake", ".pytest_cache", ".superpowers"})
BYTECODE_SUFFIXES = frozenset({".pyc", ".pyo"})

MAX_OVERFULL_HBOX_PT = 10.0
MIN_EXPECTED_PAGES = 35
MAX_ABSTRACT_CHARS = 1850

FORBIDDEN_ARCHIVE_SUFFIXES = frozenset(
    {".bib", ".json", ".aux", ".log", ".blg", ".out", ".toc", ".pdf", ".gz", ".pyc", ".pyo"}
)
PRIVATE_PATH_RE = re.compile(r"(?:/Users/[A-Za-z0-9_.\-]+|/home/[A-Za-z0-9_.\-]+)")

UNDEF_REF_RE = re.compile(
    r"LaTeX Warning:\s+Reference\s+[`']([^']+)'\s+on\s+page\s+\S+\s+undefined",
    re.DOTALL,
)
UNDEF_CREF_RE = re.compile(
    r"LaTeX Warning:\s+cref\s+reference\s+[`']([^']+)'\s+on\s+page\s+\S+\s+undefined",
    re.DOTALL,
)
UNDEF_CIT_RE = re.compile(
    r"LaTeX Warning:\s+Citation\s+[`']([^']+)'\s+on\s+page\s+\S+\s+undefined",
    re.DOTALL,
)
MULT_LABEL_RE = re.compile(
    r"LaTeX Warning:\s+Label\s+[`']([^']+)'\s+multiply\s+defined",
    re.DOTALL,
)
PLATONIC_PKG_ERR_RE = re.compile(
    r"(?:Package\s+platonic\s+Error:[^\n]*|Undefined\s+Pin\s+slug\s+[`'][^']+')"
)
LATEX_FATAL_ERR_RE = re.compile(
    r"^!\s+(?:LaTeX\s+Error:|Emergency\s+stop|Undefined\s+control\s+sequence|Missing\s+\$\s+inserted)",
    re.MULTILINE,
)
OVERFULL_HBOX_RE = re.compile(
    r"Overfull\s+\\hbox\s+\(([0-9]+(?:\.[0-9]+)?)pt\s+too\s+wide\)"
)
OUTPUT_PAGES_RE = re.compile(
    r"Output\s+written\s+on\s+\S+\s+\((\d+)\s+pages?\b"
)


def _git_ignored_directories(root: Path) -> Optional[set[str]]:
    """Directories whose own path a git ignore rule matches; None when ``root`` is not a git working tree.

    Same rule as ``git_ignored_directories`` in ``tools/_pin_hygiene_shared.py``; repeated here
    because this script imports the standard library only.
    """
    if not (root / ".git").exists():
        return None
    git_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    try:
        listed = subprocess.run(
            ["git", "ls-files", "--others", "--ignored", "--exclude-standard", "--directory", "-z"],
            cwd=str(root),
            env=git_env,
            capture_output=True,
            check=False,
        )
        if listed.returncode != 0:
            return None
        candidates = sorted(
            {
                entry.rstrip("/")
                for entry in listed.stdout.decode("utf-8", errors="replace").split("\0")
                if entry.endswith("/")
            }
        )
        if not candidates:
            return set()
        matched = subprocess.run(
            ["git", "check-ignore", "--stdin", "-z"],
            cwd=str(root),
            env=git_env,
            input="".join(c + "/\0" for c in candidates).encode("utf-8"),
            capture_output=True,
            check=False,
        )
    except OSError:
        return None
    if matched.returncode not in (0, 1):
        return None
    named = {entry.rstrip("/") for entry in matched.stdout.decode("utf-8", errors="replace").split("\0") if entry}
    return named & set(candidates)


def _git_tracked_directories(root: Path) -> Optional[set[str]]:
    """Directories that hold a file in git's index, at any depth; None when git cannot be asked.

    Same rule as ``git_tracked_directories`` in ``tools/_pin_hygiene_shared.py``.
    """
    if not (root / ".git").exists():
        return None
    git_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    try:
        listed = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=str(root),
            env=git_env,
            capture_output=True,
            check=False,
        )
    except OSError:
        return None
    if listed.returncode != 0:
        return None
    tracked: set[str] = set()
    for entry in listed.stdout.split(b"\0"):
        parts = os.fsdecode(entry).split("/")[:-1]
        for depth in range(1, len(parts) + 1):
            tracked.add("/".join(parts[:depth]))
    return tracked


def _hygiene_walk_skips_dir(
    dir_path: Path,
    rel_dir: str,
    ignored_dirs: Optional[set[str]],
    tracked_dirs: Optional[set[str]],
) -> bool:
    """In a git working tree, skip directories an ignore rule names and virtual environments
    (a ``pyvenv.cfg`` directory under which git tracks no file). A directory under which git
    tracks a file is always walked."""
    if ignored_dirs is None or dir_path.is_symlink():
        return False
    if rel_dir in ignored_dirs:
        return True
    if tracked_dirs is None or rel_dir in tracked_dirs:
        return False
    return (dir_path / "pyvenv.cfg").is_file()


def check_bytecode_hygiene(root: Path) -> list[str]:
    """Walk ``root`` with ``followlinks=True`` and flag any ``.pyc`` or ``__pycache__``.

    In a git working tree the walk does not descend into directories that an ignore rule
    names or into virtual environments under which git tracks no file; a ``__pycache__``
    directory is reported wherever the walk meets one. Without ``.git`` every directory is
    walked.
    """
    errors: list[str] = []
    if not root.exists():
        return [f"ERR_MISSING_ROOT: {root} does not exist"]
    if root.is_symlink():
        return [f"ERR_SYMLINKED_ROOT: {root} must not be a symlink"]

    root_resolved = root.resolve()
    visited_inodes: set[tuple[int, int]] = set()
    ignored_dirs = _git_ignored_directories(root)
    tracked_dirs = _git_tracked_directories(root)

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
            errors.append(f"ERR_SYMLINK_CYCLE: {cur_path}")
            dirs[:] = []
            continue
        visited_inodes.add(inode_key)

        is_repo_top = cur_path.resolve() == root_resolved
        kept_dirs: list[str] = []
        for d in sorted(dirs):
            dpath = cur_path / d
            if d.lower() == "__pycache__":
                kind = "ERR_SYMLINKED_PYCACHE" if dpath.is_symlink() else "ERR_PYCACHE_DIR"
                errors.append(f"{kind}: {dpath}")
                kept_dirs.append(d)
                continue
            if is_repo_top and d in INFRA_PRUNE_DIRS:
                if dpath.is_symlink():
                    errors.append(f"ERR_SYMLINKED_INFRA_DIR: {dpath}")
                continue
            try:
                rel_d = dpath.relative_to(root).as_posix()
            except ValueError:
                rel_d = str(dpath)
            if _hygiene_walk_skips_dir(dpath, rel_d, ignored_dirs, tracked_dirs):
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for f in sorted(files):
            fpath = cur_path / f
            if f.lower() == "__pycache__":
                kind = "ERR_SYMLINKED_PYCACHE" if fpath.is_symlink() else "ERR_PYCACHE_DIR"
                errors.append(f"{kind}: {fpath}")
                continue
            if fpath.suffix.lower() in BYTECODE_SUFFIXES:
                errors.append(f"ERR_BYTECODE_FILE: {fpath}")

    return errors


def find_tectonic_binary() -> Path:
    """Locate ``tectonic`` binary (preferring ``/opt/homebrew/bin/tectonic``)."""
    hb = Path("/opt/homebrew/bin/tectonic")
    if hb.is_file() and os.access(hb, os.X_OK):
        return hb
    which_hit = shutil.which("tectonic")
    if which_hit is not None:
        return Path(which_hit)
    raise FileNotFoundError("ERR_TECTONIC_NOT_FOUND: tectonic is not on PATH")


def _unwrap_tex_log_warnings(log_text: str) -> str:
    """Join 79-column hard-wrapped TeX warning continuation lines for reliable regex matching."""
    out_lines: list[str] = []
    lines = log_text.splitlines()
    idx = 0
    while idx < len(lines):
        cur = lines[idx]
        while (
            idx + 1 < len(lines)
            and len(cur) >= 78
            and lines[idx + 1]
            and not lines[idx + 1].startswith(("LaTeX Warning:", "Package ", "Overfull ", "Underfull ", "!", "[", "("))
        ):
            idx += 1
            cur = cur + lines[idx]
        out_lines.append(cur)
        idx += 1
    return "\n".join(out_lines)


def parse_tex_log(
    log_text: str,
    *,
    max_overfull_pt: float = MAX_OVERFULL_HBOX_PT,
    min_pages: int = MIN_EXPECTED_PAGES,
) -> dict[str, Any]:
    """Parse TeX ``.log`` content and collect all structural/layout gate errors."""
    unwrapped = _unwrap_tex_log_warnings(log_text)
    errors: list[str] = []

    undef_refs = sorted(set(UNDEF_REF_RE.findall(unwrapped)) | set(UNDEF_CREF_RE.findall(unwrapped)))
    for ref in undef_refs:
        errors.append(f"ERR_UNDEFINED_REFERENCE: {ref}")

    undef_cits = sorted(set(UNDEF_CIT_RE.findall(unwrapped)))
    for cit in undef_cits:
        errors.append(f"ERR_UNDEFINED_CITATION: {cit}")

    mult_labels = sorted(set(MULT_LABEL_RE.findall(unwrapped)))
    for lbl in mult_labels:
        errors.append(f"ERR_MULTIPLY_DEFINED_LABEL: {lbl}")

    for m in PLATONIC_PKG_ERR_RE.finditer(unwrapped):
        errors.append(f"ERR_LATEX_ERROR: {m.group(0).strip()}")

    for m in LATEX_FATAL_ERR_RE.finditer(log_text):
        errors.append(f"ERR_LATEX_ERROR: {m.group(0).strip()}")

    overfull_pts = [float(m.group(1)) for m in OVERFULL_HBOX_RE.finditer(unwrapped)]
    worst_overfull = max(overfull_pts) if overfull_pts else 0.0
    excessive = [pt for pt in overfull_pts if pt > max_overfull_pt]
    for pt in excessive:
        errors.append(
            f"ERR_OVERFULL_HBOX: {pt:.2f}pt exceeds ceiling {max_overfull_pt:.1f}pt"
        )

    page_matches = [int(m.group(1)) for m in OUTPUT_PAGES_RE.finditer(unwrapped)]
    page_count = page_matches[-1] if page_matches else 0
    if min_pages > 0 and page_count < min_pages:
        errors.append(
            f"ERR_PAGE_COUNT_TOO_LOW: got {page_count} pages, expected >= {min_pages}"
        )

    return {
        "errors": errors,
        "undefined_references": undef_refs,
        "undefined_citations": undef_cits,
        "multiply_defined_labels": mult_labels,
        "overfull_count": len(overfull_pts),
        "max_overfull_hbox_pt": worst_overfull,
        "page_count": page_count,
    }


_PINDEF_ABSTRACT_RE = re.compile(
    r"^\s*\\PinDef\{([A-Za-z][A-Za-z0-9_]*)\}\{([^{}\n]*)\}\{[^{}\n]*\}\{[^{}\n]*\}\s*$"
)
_ABSTRACT_ENV_RE = re.compile(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", re.DOTALL)


def _strip_tex_comments(tex: str) -> str:
    out_lines: list[str] = []
    for raw_line in tex.splitlines():
        i = 0
        n = len(raw_line)
        cut = n
        while i < n:
            if raw_line[i] == "%":
                bs = 0
                j = i - 1
                while j >= 0 and raw_line[j] == "\\":
                    bs += 1
                    j -= 1
                if bs % 2 == 0:
                    cut = i
                    break
            i += 1
        out_lines.append(raw_line[:cut])
    return "\n".join(out_lines)


def measure_expanded_abstract_chars(root: Path) -> tuple[int, str]:
    """Expand ``\\Pin{...}`` macros inside ``paper/metadata.tex`` abstract and return ``(char_len, plain_text)``."""
    meta_path = root / "paper" / "metadata.tex"
    if not meta_path.is_file() or meta_path.is_symlink():
        raise FileNotFoundError(f"ERR_MISSING_METADATA_TEX: {meta_path}")
    meta_text = _strip_tex_comments(meta_path.read_text(encoding="utf-8"))
    m_abs = _ABSTRACT_ENV_RE.search(meta_text)
    if m_abs is None:
        raise ValueError("ERR_MISSING_ABSTRACT_ENV: \\begin{abstract}...\\end{abstract} not found in paper/metadata.tex")

    pin_map: dict[str, str] = {}
    pins_path = root / "paper" / "generated" / "pins.tex"
    if pins_path.is_file() and not pins_path.is_symlink():
        for raw_line in pins_path.read_text(encoding="utf-8").splitlines():
            pm = _PINDEF_ABSTRACT_RE.match(raw_line.strip())
            if pm:
                pin_map[pm.group(1)] = pm.group(2).replace(r"\%", "%")

    body = m_abs.group(1)

    def _sub_pin(match: re.Match[str]) -> str:
        slug = match.group(1).strip()
        if slug not in pin_map:
            raise ValueError(f"ERR_UNKNOWN_PIN_SLUG_IN_ABSTRACT: \\Pin{{{slug}}}")
        return pin_map[slug]

    expanded = re.sub(r"\\Pin\{([^{}\n]+)\}", _sub_pin, body)

    expanded = expanded.replace(r"\{", "\x00LB\x00").replace(r"\}", "\x00RB\x00")
    expanded = re.sub(r"\\LeanId\{([^{}\n]*)\}", lambda m: m.group(1).replace(r"\_", "_"), expanded)
    expanded = expanded.replace(r"\textbackslash{}", "\\").replace(r"\textasciitilde{}", "~").replace(r"\textasciicircum{}", "^")
    expanded = expanded.replace(r"\%", "%").replace(r"\$", "$").replace(r"\_", "_").replace(r"\&", "&").replace(r"\#", "#")
    expanded = expanded.replace(r"\,", " ").replace(r"\;", " ").replace(r"\ ", " ").replace("~", " ")
    expanded = expanded.replace(r"\\", " ")
    for src_tok, dst_tok in (
        (r"\kerop", "ker"),
        (r"\spanop", "span"),
        (r"\top", "^T"),
        (r"\rightarrow", "->"),
        (r"\to", "->"),
        (r"\le", "<="),
        (r"\ge", ">="),
        (r"\neq", "!="),
        (r"\times", "x"),
        (r"\cdot", "*"),
        (r"\ell", "l"),
        (r"\alpha", "alpha"),
        (r"\beta", "beta"),
        (r"\gamma", "gamma"),
        (r"\delta", "delta"),
        (r"\varepsilon", "eps"),
        (r"\epsilon", "eps"),
        (r"\tau", "tau"),
        (r"\lambda", "lambda"),
        (r"\sigma", "sigma"),
        (r"\mu", "mu"),
        (r"\noindent", ""),
        (r"\small", ""),
        (r"\normalsize", ""),
    ):
        expanded = re.sub(re.escape(src_tok) + r"(?![A-Za-z])", dst_tok, expanded)

    for _ in range(4):
        expanded = re.sub(
            r"\\(?:texttt|textbf|emph|textit|text|mathrm|mathit|mathcal|operatorname|textsc|nolinkurl|url)\{([^{}]*)\}",
            r"\1",
            expanded,
        )
        expanded = re.sub(r"\\norm\{([^{}]*)\}", r"||\1||", expanded)
        expanded = re.sub(r"\\abs\{([^{}]*)\}", r"|\1|", expanded)

    expanded = expanded.replace("$", "")
    expanded = expanded.replace("{", "").replace("}", "")
    expanded = expanded.replace("\x00LB\x00", "{").replace("\x00RB\x00", "}")
    expanded = re.sub(r"\s+", " ", expanded).strip()
    return len(expanded), expanded


def check_abstract_length(root: Path, max_chars: int = MAX_ABSTRACT_CHARS) -> list[str]:
    """Verify expanded abstract length is strictly ``<= max_chars`` (``< 1920`` arXiv hard cap)."""
    try:
        char_len, _ = measure_expanded_abstract_chars(root)
    except (FileNotFoundError, ValueError) as exc:
        return [str(exc)]
    if char_len > max_chars:
        return [
            f"ERR_ABSTRACT_TOO_LONG: expanded abstract has {char_len} chars > ceiling {max_chars}"
        ]
    return []


def run_tectonic_compile(
    tex_file: Path,
    out_dir: Path,
    *,
    prefer_cached: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run ``tectonic -k --keep-logs`` (using ``-C`` offline cache first when available)."""
    tectonic_bin = find_tectonic_binary()
    out_dir.mkdir(parents=True, exist_ok=True)

    if prefer_cached:
        cmd_cached = [
            str(tectonic_bin),
            "-C",
            "-k",
            "--keep-logs",
            "-o",
            str(out_dir),
            str(tex_file),
        ]
        proc = subprocess.run(
            cmd_cached,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return proc

    cmd_online = [
        str(tectonic_bin),
        "-k",
        "--keep-logs",
        "-o",
        str(out_dir),
        str(tex_file),
    ]
    return subprocess.run(
        cmd_online,
        capture_output=True,
        text=True,
        check=False,
    )


def build_monograph(root: Path) -> dict[str, Any]:
    """Compile ``paper/main.tex``, sync ``paper/main.bbl``, audit ``main.log``, and write the final PDF."""
    paper_dir = root / "paper"
    build_dir = paper_dir / "build"
    main_tex = paper_dir / "main.tex"
    # ``--copy-pdf`` calls this file verified, so it must exist only after a build that passed.
    target_pdf = build_dir / "platonic_neuralese_monograph.pdf"
    target_pdf.unlink(missing_ok=True)
    if not main_tex.is_file():
        raise FileNotFoundError(f"ERR_MISSING_MAIN_TEX: {main_tex}")

    abs_errs = check_abstract_length(root)
    if abs_errs:
        raise RuntimeError("ERR_ABSTRACT_CHECK_FAILED:\n  " + "\n  ".join(abs_errs))
    abs_chars, _ = measure_expanded_abstract_chars(root)

    proc = run_tectonic_compile(main_tex, build_dir, prefer_cached=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ERR_TECTONIC_BUILD_FAILED (exit {proc.returncode}):\n{proc.stderr}\n{proc.stdout[-2000:]}"
        )

    built_pdf = build_dir / "main.pdf"
    built_bbl = build_dir / "main.bbl"
    built_log = build_dir / "main.log"
    for req in (built_pdf, built_bbl, built_log):
        if not req.is_file() or req.stat().st_size == 0:
            raise RuntimeError(f"ERR_MISSING_BUILD_ARTIFACT: {req}")

    bbl_text = built_bbl.read_text(encoding="utf-8")
    if "\\begin{thebibliography}" not in bbl_text or "\\bibitem" not in bbl_text:
        raise RuntimeError("ERR_INVALID_BBL: main.bbl missing \\begin{thebibliography} or \\bibitem")

    # Sync committed paper/main.bbl if changed
    committed_bbl = paper_dir / "main.bbl"
    if not committed_bbl.is_file() or committed_bbl.read_text(encoding="utf-8") != bbl_text:
        committed_bbl.write_text(bbl_text, encoding="utf-8")
        print("[NOTE] paper/main.bbl was out of date and has been rewritten; commit it", file=sys.stderr)

    log_text = built_log.read_text(encoding="utf-8", errors="replace")
    report = parse_tex_log(log_text)
    if report["errors"]:
        raise RuntimeError(
            "ERR_LOG_AUDIT_FAILED:\n  " + "\n  ".join(report["errors"])
        )

    shutil.copyfile(built_pdf, target_pdf)
    pdf_bytes = target_pdf.read_bytes()
    report["pdf_path"] = str(target_pdf)
    report["pdf_bytes"] = len(pdf_bytes)
    report["pdf_sha256"] = hashlib.sha256(pdf_bytes).hexdigest()
    report["bbl_entries"] = bbl_text.count("\\bibitem")
    report["expanded_abstract_chars"] = abs_chars
    return report


def collect_arxiv_bundle_files(paper_dir: Path) -> list[tuple[str, Path]]:
    """Return sorted ``(arcname, path)`` entries for the standalone BibTeX-less arXiv bundle."""
    entries: list[tuple[str, Path]] = []
    for top_name in ("main.tex", "main.bbl", "metadata.tex", "macros.tex"):
        p = paper_dir / top_name
        if not p.is_file() or p.is_symlink():
            raise FileNotFoundError(f"ERR_MISSING_ARXIV_INPUT: {p}")
        entries.append((top_name, p))

    for sub in ("sections", "appendices", "generated"):
        sub_dir = paper_dir / sub
        if not sub_dir.is_dir():
            raise FileNotFoundError(f"ERR_MISSING_ARXIV_SUBDIR: {sub_dir}")
        for p in sorted(sub_dir.rglob("*.tex")):
            if p.is_symlink():
                raise RuntimeError(f"ERR_SYMLINKED_ARXIV_INPUT: {p}")
            rel = p.relative_to(paper_dir).as_posix()
            entries.append((rel, p))

    entries.sort(key=lambda item: item[0])
    return entries


def write_deterministic_arxiv_tarball(paper_dir: Path, dest_tar_gz: Path) -> list[str]:
    """Create a reproducible ``.tar.gz`` archive for arXiv AutoTeX submission."""
    entries = collect_arxiv_bundle_files(paper_dir)
    dest_tar_gz.parent.mkdir(parents=True, exist_ok=True)

    raw_tar = io.BytesIO()
    with tarfile.open(fileobj=raw_tar, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for arcname, src_path in entries:
            data = src_path.read_bytes()
            ti = tarfile.TarInfo(name=arcname)
            ti.size = len(data)
            ti.mtime = 0
            ti.mode = 0o644
            ti.uid = 0
            ti.gid = 0
            ti.uname = ""
            ti.gname = ""
            tf.addfile(ti, io.BytesIO(data))

    tar_bytes = raw_tar.getvalue()
    gz_buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=gz_buf, mtime=0) as gzf:
        gzf.write(tar_bytes)
    dest_tar_gz.write_bytes(gz_buf.getvalue())
    return [arc for arc, _ in entries]


def audit_arxiv_tarball_bytes(tar_gz_bytes: bytes) -> list[str]:
    """Audit an arXiv ``.tar.gz`` payload for forbidden files or leaked host paths."""
    errors: list[str] = []
    seen_names: set[str] = set()
    with tarfile.open(fileobj=io.BytesIO(tar_gz_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            name = member.name
            seen_names.add(name)
            p_rel = Path(name)
            if p_rel.is_absolute() or ".." in p_rel.parts:
                errors.append(f"ERR_ARXIV_UNSAFE_MEMBER_PATH: {name}")
                continue
            if p_rel.suffix.lower() in FORBIDDEN_ARCHIVE_SUFFIXES:
                errors.append(f"ERR_ARXIV_FORBIDDEN_MEMBER: {name}")
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            content = fobj.read().decode("utf-8", errors="replace")
            m_priv = PRIVATE_PATH_RE.search(content)
            if m_priv is not None:
                errors.append(
                    f"ERR_ARXIV_PRIVATE_PATH_LEAK: {name} contains {m_priv.group(0)!r}"
                )

    for req in ("main.tex", "main.bbl", "metadata.tex", "macros.tex"):
        if req not in seen_names:
            errors.append(f"ERR_ARXIV_MISSING_REQUIRED: {req}")
    if "references.bib" in seen_names or "bib_verification.json" in seen_names:
        errors.append("ERR_ARXIV_FORBIDDEN_BIB_INCLUDED")
    return errors


def check_arxiv_bundle(
    root: Path,
    *,
    expected_pages: Optional[int] = None,
    probe_remote_pdflatex: bool = False,
) -> dict[str, Any]:
    """Build ``platonic_neuralese_arxiv.tar.gz``, audit contents, and compile standalone in ``/tmp``."""
    paper_dir = root / "paper"
    tar_path = paper_dir / "build" / "platonic_neuralese_arxiv.tar.gz"
    members = write_deterministic_arxiv_tarball(paper_dir, tar_path)

    tar_bytes = tar_path.read_bytes()
    audit_errs = audit_arxiv_tarball_bytes(tar_bytes)
    if audit_errs:
        raise RuntimeError("ERR_ARXIV_TARBALL_AUDIT:\n  " + "\n  ".join(audit_errs))

    with tempfile.TemporaryDirectory(prefix="platonic_arxiv_verify_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        src_extract = tmp_dir / "src"
        out_extract = tmp_dir / "out"
        src_extract.mkdir(parents=True, exist_ok=True)

        with tarfile.open(tar_path, mode="r:gz") as tf:
            try:
                tf.extractall(path=src_extract, filter="data")
            except TypeError:  # Python < 3.12 fallback
                tf.extractall(path=src_extract)

        if (src_extract / "references.bib").exists():
            raise RuntimeError("ERR_ARXIV_ISOLATION_BROKEN: references.bib present in extracted bundle")
        if not (src_extract / "main.bbl").is_file():
            raise RuntimeError("ERR_ARXIV_MISSING_BBL: main.bbl missing in extracted bundle")

        proc = run_tectonic_compile(src_extract / "main.tex", out_extract, prefer_cached=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"ERR_ARXIV_STANDALONE_COMPILE_FAILED (exit {proc.returncode}):\n{proc.stderr}\n{proc.stdout[-2000:]}"
            )

        log_text = (out_extract / "main.log").read_text(encoding="utf-8", errors="replace")
        log_report = parse_tex_log(log_text)
        if log_report["errors"]:
            raise RuntimeError(
                "ERR_ARXIV_STANDALONE_LOG_AUDIT:\n  " + "\n  ".join(log_report["errors"])
            )

        if expected_pages is not None and log_report["page_count"] != expected_pages:
            raise RuntimeError(
                f"ERR_ARXIV_PAGE_COUNT_MISMATCH: tarball compiled {log_report['page_count']} pages != main build {expected_pages}"
            )

        remote_pdflatex_status = "skipped"
        if probe_remote_pdflatex:
            ssh_host = os.environ.get("PLATONIC_SSH_HOST", "").strip()
            if not ssh_host:
                raise RuntimeError(
                    "ERR_MISSING_SSH_HOST: set PLATONIC_SSH_HOST=<user@host> when using --probe-remote-pdflatex"
                )
            if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@:-]*", ssh_host):
                raise ValueError(f"ERR_INVALID_SSH_HOST: {ssh_host}")
            remote_cmd = (
                "set -euo pipefail\n"
                "if ! command -v pdflatex >/dev/null 2>&1; then echo NO_PDFLATEX; exit 0; fi\n"
                'TMPD="$(mktemp -d /tmp/platonic-arxiv-pdflatex.XXXXXX)"\n'
                'trap \'rm -rf "$TMPD"\' EXIT\n'
                'cd "$TMPD"\n'
                "tar -xzf -\n"
                "pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null\n"
                "pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null\n"
                "echo PDFLATEX_OK\n"
            )
            ssh_proc = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "--", ssh_host, remote_cmd],
                input=tar_bytes,
                capture_output=True,
                check=False,
            )
            if ssh_proc.returncode != 0:
                raise RuntimeError(
                    f"ERR_REMOTE_PDFLATEX_FAILED (rc={ssh_proc.returncode}): "
                    f"{ssh_proc.stderr.decode('utf-8', errors='replace')}"
                )
            remote_pdflatex_status = ssh_proc.stdout.decode("utf-8", errors="replace").strip()

    return {
        "tar_path": str(tar_path),
        "tar_bytes": len(tar_bytes),
        "tar_sha256": hashlib.sha256(tar_bytes).hexdigest(),
        "member_count": len(members),
        "page_count": log_report["page_count"],
        "max_overfull_hbox_pt": log_report["max_overfull_hbox_pt"],
        "remote_pdflatex": remote_pdflatex_status,
    }


def copy_verified_pdf(root: Path, dest: Path) -> str:
    """Copy ``paper/build/platonic_neuralese_monograph.pdf`` to ``dest`` and verify SHA-256."""
    src_pdf = root / "paper" / "build" / "platonic_neuralese_monograph.pdf"
    if not src_pdf.is_file():
        raise FileNotFoundError(f"ERR_MISSING_BUILT_PDF: {src_pdf} (run --build first)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_pdf, dest)
    h_src = hashlib.sha256(src_pdf.read_bytes()).hexdigest()
    h_dst = hashlib.sha256(dest.read_bytes()).hexdigest()
    if h_src != h_dst:
        raise RuntimeError(f"ERR_PDF_COPY_SHA256_MISMATCH: {h_src} != {h_dst}")
    return h_dst


def run_self_test(root: Path) -> list[str]:
    """Run AST stdlib check and synthetic negative controls on log & tarball validators."""
    errors: list[str] = []

    stdlib_names = getattr(
        sys,
        "stdlib_module_names",
        frozenset(
            {
                "__future__",
                "argparse",
                "ast",
                "gzip",
                "hashlib",
                "io",
                "os",
                "pathlib",
                "posix",
                "re",
                "shutil",
                "subprocess",
                "sys",
                "tarfile",
                "tempfile",
                "typing",
            }
        ),
    )
    self_path = Path(__file__).resolve()
    self_src = self_path.read_text(encoding="utf-8")
    if "posix.execv" not in self_src:
        errors.append("ERR_SELFTEST_EXECV_GUARD_MISSING")
    tree = ast.parse(self_src, filename=str(self_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod0 = alias.name.split(".")[0]
                if mod0 not in stdlib_names:
                    errors.append(f"ERR_NON_STDLIB_IMPORT: {mod0}")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mod0 = node.module.split(".")[0]
            if mod0 not in stdlib_names:
                errors.append(f"ERR_NON_STDLIB_IMPORT: {mod0}")

    clean_log = (
        "This is XeTeX, Version 3.141592653\n"
        "Overfull \\hbox (8.46307pt too wide) in paragraph at lines 137--138\n"
        "Output written on main.xdv (52 pages, 1920000 bytes).\n"
    )
    rep_clean = parse_tex_log(clean_log)
    if rep_clean["errors"] or rep_clean["page_count"] != 52:
        errors.append(f"ERR_SELFTEST_CLEAN_LOG_REJECTED: {rep_clean}")

    # Negative Control 1: Undefined \ref
    rep_ref = parse_tex_log(
        clean_log + "LaTeX Warning: Reference `sec:missing_ghost' on page 4 undefined on input line 12.\n"
    )
    if not any("ERR_UNDEFINED_REFERENCE: sec:missing_ghost" in e for e in rep_ref["errors"]):
        errors.append(f"ERR_SELFTEST_MISSED_UNDEF_REF: {rep_ref}")

    # Negative Control 2: Undefined \cite wrapped across 79-char TeX log line
    wrapped_cit = (
        "LaTeX Warning: Citation `ghost_key_wrapped_across_seventy_nine_columns_2099' on"
        "\n page 19 undefined on input line 44.\n"
    )
    rep_cit = parse_tex_log(clean_log + wrapped_cit)
    if not any("ERR_UNDEFINED_CITATION: ghost_key_wrapped" in e for e in rep_cit["errors"]):
        errors.append(f"ERR_SELFTEST_MISSED_WRAPPED_UNDEF_CIT: {rep_cit}")

    # Negative Control 3: Multiply-defined label
    rep_dup = parse_tex_log(
        clean_log + "LaTeX Warning: Label `eq:duplicate_label' multiply defined.\n"
    )
    if not any("ERR_MULTIPLY_DEFINED_LABEL: eq:duplicate_label" in e for e in rep_dup["errors"]):
        errors.append(f"ERR_SELFTEST_MISSED_DUP_LABEL: {rep_dup}")

    # Negative Control 4: Package platonic Error (undefined \Pin)
    rep_pin = parse_tex_log(
        clean_log + "Package platonic Error: Undefined Pin slug `MissingSlug99'.\n"
    )
    if not any("ERR_LATEX_ERROR" in e for e in rep_pin["errors"]):
        errors.append(f"ERR_SELFTEST_MISSED_PIN_ERROR: {rep_pin}")

    # Negative Control 5: 10.5pt / 25.4pt Overfull \hbox > 10.0pt ceiling
    rep_ovf = parse_tex_log(
        clean_log + "Overfull \\hbox (25.40001pt too wide) in paragraph at lines 80--82\n"
    )
    if not any("ERR_OVERFULL_HBOX: 25.40pt" in e for e in rep_ovf["errors"]):
        errors.append(f"ERR_SELFTEST_MISSED_OVERFULL_HBOX: {rep_ovf}")
    rep_ovf10 = parse_tex_log(
        clean_log + "Overfull \\hbox (10.50000pt too wide) in paragraph at lines 80--82\n"
    )
    if not any("ERR_OVERFULL_HBOX: 10.50pt" in e for e in rep_ovf10["errors"]):
        errors.append(f"ERR_SELFTEST_MISSED_10PT_HBOX: {rep_ovf10}")

    # Negative Control 6: Low page count
    rep_short = parse_tex_log("Output written on main.xdv (5 pages, 10000 bytes).\n")
    if not any("ERR_PAGE_COUNT_TOO_LOW" in e for e in rep_short["errors"]):
        errors.append(f"ERR_SELFTEST_MISSED_LOW_PAGES: {rep_short}")

    # Negative Control 7: Synthetic 2,000-char expanded abstract > 1,850 limit
    with tempfile.TemporaryDirectory(prefix="platonic_abs_selftest_") as abs_tmp:
        abs_root = Path(abs_tmp) / "repo"
        (abs_root / "paper" / "generated").mkdir(parents=True, exist_ok=True)
        (abs_root / "paper" / "generated" / "pins.tex").write_text(
            "\\PinDef{Tot}{354}{docs/metrics.md#total.theorems}{}\n",
            encoding="utf-8",
        )
        (abs_root / "paper" / "metadata.tex").write_text(
            "\\begin{abstract}\n" + ("Token \\Pin{Tot} word " * 140) + "\n\\end{abstract}\n",
            encoding="utf-8",
        )
        abs_errs = check_abstract_length(abs_root)
        if not any(e.startswith("ERR_ABSTRACT_TOO_LONG") for e in abs_errs):
            errors.append(f"ERR_SELFTEST_MISSED_LONG_ABSTRACT: {abs_errs}")

    # Negative Control 8: Private path leak & forbidden .bib inside synthetic arXiv tarball
    raw_tar = io.BytesIO()
    with tarfile.open(fileobj=raw_tar, mode="w") as tf:
        for name, body in (
            ("main.tex", "% leaked " + "/" + "Users/alice/secret/repo\n\\documentclass{article}\n"),
            ("main.bbl", "\\begin{thebibliography}{1}\\bibitem{a} A.\\end{thebibliography}\n"),
            ("metadata.tex", "% ok\n"),
            ("macros.tex", "% ok\n"),
            ("references.bib", "@article{a, title={x}}\n"),
        ):
            data = body.encode("utf-8")
            ti = tarfile.TarInfo(name=name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    gz_buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=gz_buf, mtime=0) as gzf:
        gzf.write(raw_tar.getvalue())
    tar_errs = audit_arxiv_tarball_bytes(gz_buf.getvalue())
    if not any("ERR_ARXIV_PRIVATE_PATH_LEAK" in e for e in tar_errs):
        errors.append(f"ERR_SELFTEST_MISSED_PATH_LEAK: {tar_errs}")
    if not any("ERR_ARXIV_FORBIDDEN_MEMBER: references.bib" in e for e in tar_errs):
        errors.append(f"ERR_SELFTEST_MISSED_FORBIDDEN_BIB: {tar_errs}")

    errors.extend(check_bytecode_hygiene(root))
    return errors


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and mechanically audit the Platonic Neuralese arXiv monograph."
    )
    parser.add_argument("--build", action="store_true", help="Compile paper/main.tex and sync paper/main.bbl.")
    parser.add_argument(
        "--check-arxiv",
        action="store_true",
        help="Build platonic_neuralese_arxiv.tar.gz and verify standalone BibTeX-less compilation in /tmp.",
    )
    parser.add_argument(
        "--probe-remote-pdflatex",
        action="store_true",
        help="Also run 2-pass pdflatex over SSH (requires PLATONIC_SSH_HOST) if installed.",
    )
    parser.add_argument(
        "--copy-pdf",
        type=Path,
        default=None,
        help="Copy verified platonic_neuralese_monograph.pdf to destination path.",
    )
    parser.add_argument("--self-test", action="store_true", help="Run synthetic log & archive negative controls.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Repository root directory.")
    args = parser.parse_args(argv)

    if not (args.build or args.check_arxiv or args.copy_pdf or args.self_test):
        parser.error("Pass at least one of --build, --check-arxiv, --copy-pdf, or --self-test.")

    root = args.root.resolve()
    hygiene_errs = check_bytecode_hygiene(root)
    if hygiene_errs:
        for e in hygiene_errs:
            print(e, file=sys.stderr)
        return 1

    if args.self_test:
        st_errs = run_self_test(root)
        if st_errs:
            for e in st_errs:
                print(e, file=sys.stderr)
            return 1
        print("[OK] build_paper --self-test passed (8 synthetic log/tarball probes + AST stdlib check)")

    built_pages: Optional[int] = None
    if args.build:
        rep = build_monograph(root)
        built_pages = int(rep["page_count"])
        print(
            f"[OK] build_paper --build passed: {rep['page_count']} pages, "
            f"{rep['pdf_bytes']} bytes, {rep['bbl_entries']} bibitems, "
            f"abstract={rep['expanded_abstract_chars']}/{MAX_ABSTRACT_CHARS} chars, "
            f"max_overfull_hbox={rep['max_overfull_hbox_pt']:.2f}pt <= {MAX_OVERFULL_HBOX_PT:.1f}pt "
            f"(sha256={rep['pdf_sha256'][:16]}...)"
        )

    if args.check_arxiv:
        arx = check_arxiv_bundle(
            root,
            expected_pages=built_pages,
            probe_remote_pdflatex=args.probe_remote_pdflatex,
        )
        print(
            f"[OK] build_paper --check-arxiv passed: {arx['member_count']} members, "
            f"{arx['tar_bytes']} bytes, standalone={arx['page_count']} pages, "
            f"max_overfull_hbox={arx['max_overfull_hbox_pt']:.2f}pt, "
            f"remote_pdflatex={arx['remote_pdflatex']} (sha256={arx['tar_sha256'][:16]}...)"
        )

    if args.copy_pdf is not None:
        digest = copy_verified_pdf(root, args.copy_pdf.resolve())
        print(f"[OK] build_paper --copy-pdf copied verified PDF to {args.copy_pdf} (sha256={digest[:16]}...)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
