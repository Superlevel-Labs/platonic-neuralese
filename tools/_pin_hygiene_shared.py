#!/usr/bin/env python3
"""Shared pure-stdlib v2 provenance, AST outcome-guard, and hygiene helpers.

Imported by ``tools/check_paper_pins.py`` and ``tools/check_report_pins.py``
to enforce identical cryptographic provenance, AST guard scanning, and regex
hygiene rules across both LaTeX and Markdown validation gates.

Also holds the one resolver for commit bindings (git history first, then the
committed git-object proofs under ``results/v2/provenance/history/``) and the
pure-Python verification of those proofs, used by both gates, by
``tools/refresh_v2_manifest.py`` and by ``tools/provenance_proof.py``.

Compatible with both Python 3.9+ and Python 3.14+ under ``-I -B``.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import ModuleType
from typing import Any, Dict, List, Optional, Set, Tuple, Union

sys.dont_write_bytecode = True

DEFAULT_ROOT = Path(__file__).resolve().parent.parent

# Catch unpinned header/caption dataset or dimension literals:
#   - `d=16`, `d{=}16`, `N_{\mathrm{cal}} \le 1000`, `k \ge 4`
#   - `m \in \{64,256\}`, `d_{\mathrm{SAE}} \in \{4096, 16384\}`
#   - `64-D`, `8,192-D`, `` `16,384`-D ``, `$8,192$-D`
# Note: `\Pin{...}` spans are masked to spaces before scanning, so
# `\Pin{BridgeFrontierD2}-D` or `m \in \{\Pin{SaeM1},\Pin{SaeM2}\}` pass cleanly.
UNPINNED_HEADER_DIM_RE = re.compile(
    r"(?<![A-Za-z0-9_\\])"
    r"(?:[dkNm](?:_(?:\{(?:[^{}\n]|\{[^{}\n]{1,20}\}){1,32}\}|[A-Za-z0-9_]{1,12}))?|\\(?:mathrm|texttt|text)\{batch\}|batch)"
    r"(?:\s*(?:=|\{=\}|\\le(?:q)?(?![A-Za-z])|\\ge(?:q)?(?![A-Za-z]))\s*(?:\\textbf\{|\\mathbf\{|\*\*|\*)?\d[\d,]*(?![.\d])"
    r"|\s*\\in\s*\\?\{[^}\n]*\d[\d,]*[^}\n]*\\?\})"
    r"|(?<![A-Za-z0-9_.,\\-])\d[\d,]*(?:`|\}|\$)?\s*-\s*D(?![A-Za-z0-9_])"
)

# The paper and the documents call two models by their size alone: `0.6B` is Qwen3-0.6B and
# `1.7B` is Qwen3-1.7B. The pin checks read these two as names, and any other size as a number.
MODEL_SIZE_NAME = r"(?:0\.6|1\.7)B(?![A-Za-z0-9_])"

# Phrases that say more than this repository shows. Matching ignores case.
#
# The gates cut a document into lines the way `str.splitlines` does. A phrase broken over two
# source lines is one phrase in the rendered document, so the white space between two words of
# a phrase may hold one line break. It may not hold two: a blank line is a paragraph break, and
# the words on its two sides are not one phrase.
_FC_BREAKS = r"\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"  # where `str.splitlines` splits
_FC_BREAK = r"(?:\r\n|[" + _FC_BREAKS + r"])"
_FC_BLANK = r"[^\S" + _FC_BREAKS + r"]"  # one white-space character that is not a line break
_FC_GAP = (
    r"(?:" + _FC_BLANK + r"+(?:" + _FC_BREAK + _FC_BLANK + r"*)?|" + _FC_BREAK + _FC_BLANK + r"*)"
)
# For "formally verified" the two words may also be joined by nothing, or by markup that leaves
# them next to each other in the rendered document: hyphens, LaTeX ties (~), LaTeX spacing
# commands and command names (`\,` `\quad` `\emph`), braces, the Markdown marks `*` `_` and the
# backquote, HTML tags, and a TeX comment that ends the line. "informally verified" is not
# matched. Not recognised: the phrase with anything else between its two words (for example the
# bracket of a Markdown link, a LaTeX line break `\\`, a command that takes another argument
# first, or a comment on a line of its own), and a macro that expands to one of the words.
_FC_JOINT = (
    r"(?:" + _FC_BLANK
    + r"|[~\-*_`{}]"
    + r"|\\[ ,;:!/@>]"
    + r"|\\[A-Za-z]+"
    + r"|</?[A-Za-z][^<>" + _FC_BREAKS + r"]*>)"
)
_FC_FORMALLY_VERIFIED = (
    r"(?<![^\W_])formally" + _FC_JOINT + r"*"
    + r"(?:(?:%[^" + _FC_BREAKS + r"]*)?" + _FC_BREAK + _FC_JOINT + r"*)?verified"
)
FORBIDDEN_CLAIM_RE = re.compile(
    r"READY" + _FC_GAP + r"TO" + _FC_GAP + r"FREEZE"
    + r"|Zero-Steganography"
    + r"|end-to-end" + _FC_GAP + r"(?:formally" + _FC_GAP + r")?verified"
    + r"|" + _FC_FORMALLY_VERIFIED
    + r"|\b82[- ]mutant|\b82/82\b",
    re.IGNORECASE,
)


def forbidden_claims_spanning_lines(text: str) -> List[Tuple[int, str]]:
    """``(line number, matched text)`` of each forbidden claim that runs over a line break.

    The gates scan a document line by line, as ``str.splitlines`` cuts it, and a phrase broken
    across two source lines is one phrase in the rendered document. ``FORBIDDEN_CLAIM_RE``
    allows one line break between two words and no blank line, so words on the two sides of a
    paragraph break are not reported. The line number is that of the first word. A match
    inside one line is left to the per-line scan, so nothing is reported twice.
    """
    found: List[Tuple[int, str]] = []
    for m_fc in FORBIDDEN_CLAIM_RE.finditer(text):
        if len(m_fc.group(0).splitlines()) > 1:
            line_no = len((text[: m_fc.start()] + "x").splitlines())
            found.append((line_no, m_fc.group(0)))
    return found


def forbidden_claim_found(text: str) -> bool:
    """True where the gates report a forbidden claim in ``text``: in one line or over a line break."""
    return any(FORBIDDEN_CLAIM_RE.search(ln) for ln in text.splitlines()) or bool(
        forbidden_claims_spanning_lines(text)
    )


def forbidden_claim_probe_failures() -> List[str]:
    """Self-test of ``FORBIDDEN_CLAIM_RE`` as the gates apply it; one message per wrong probe."""
    refused = (
        "formally verified",
        "FORMALLY\t  Verified",
        "formally-verified",
        "formally~verified",
        "formally\\,verified",
        "formallyverified",
        "formally\nverified",
        "formally\r\nverified",
        "formally\rverified",
        "formally \n   verified",
        "formally \\emph{verified}",
        "\\emph{formally} verified",
        "\\textbf{formally}\n\\textbf{verified}",
        "formally\\quad verified",
        "formally{} verified",
        "formally%\nverified",
        "formally % a note\nverified",
        "formally **verified**",
        "**formally** verified",
        "formally *verified*",
        "_formally_ verified",
        "formally `verified`",
        "formally <b>verified</b>",
        "<em>formally</em> verified",
        "end-to-end\nverified",
        "READY TO\nFREEZE",
    )
    allowed = (
        "informally verified",
        "formally stated and verified",
        "verified formally",
        "ends formally\n\nVerified by hand",
        "ends formally \n \n verified by hand",
        "ends formally\r\n\r\nverified by hand",
        "end-to-end\n\nverified",
        "READY TO\n\nFREEZE",
        "formally % verified",
        "formally \\cite{key} verified",
        "stated formally \\\\ verified by test",
    )
    failures: List[str] = []
    for probe in refused:
        if not forbidden_claim_found(probe):
            failures.append(f"SELF_TEST_MISSED[forbidden_claim_probe]: {probe!r}")
    for probe in allowed:
        if forbidden_claim_found(probe):
            failures.append(f"SELF_TEST_FALSE_POSITIVE[forbidden_claim_probe]: {probe!r}")
    # A phrase inside one line is the per-line scan's to report; the cross-line scan reports the
    # rest once, with the line of the first word, also where an earlier match straddles a blank line.
    spans = forbidden_claims_spanning_lines("a\nformally verified\nb formally\nverified\n")
    if spans != [(3, "formally\nverified")]:
        failures.append(f"SELF_TEST_WRONG_SPAN[forbidden_claim_probe]: {spans!r}")
    spans = forbidden_claims_spanning_lines("end-to-end\n\nformally\nverified\n")
    if spans != [(3, "formally\nverified")]:
        failures.append(f"SELF_TEST_WRONG_SPAN[forbidden_claim_probe]: {spans!r}")
    # Lines are counted as the per-line scan counts them, whatever character ends a line.
    spans = forbidden_claims_spanning_lines("a\rb\x0cc formally\rverified\r")
    if spans != [(3, "formally\rverified")]:
        failures.append(f"SELF_TEST_WRONG_SPAN[forbidden_claim_probe]: {spans!r}")
    return failures

# Private addresses, `user@address`, local host names and home directories. A local host name is
# reported in any letter case and wherever it stands (in a URL, before a path, below a
# sub-domain). Left alone are a longer word, such as an attribute that begins with `local_`, and
# the usual names of files with local settings: `.env.local`, `settings.local.json`,
# `config.local.toml` and `docker-compose.local.yml` (each also with another of the three endings).
PRIVATE_LEAK_RE = re.compile(
    r"(?<!==)(?<!>=)(?<!<=)(?<!~=)(?<!!=)(?<!\d\.)(?<!\d)"
    r"(?:10(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}"
    r"|172\.(?:1[6-9]|2\d|3[01])(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}"
    r"|192\.168(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2})(?!(?:\.\d|\d))"
    r"|[A-Za-z0-9_.\-]+@(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?!(?:\.\d|\d))"
    r"|(?i:(?<![a-z0-9])(?!(?:docker-)?(?:settings|config|compose)\.local\.(?:json|toml|ya?ml)\b)"
    r"[a-z0-9][a-z0-9_-]*(?<!(?<![a-z0-9])\.env)\.local(?!_*[a-z0-9]))"
    r"|/(?:Users|home|root)/[A-Za-z0-9_.\-]+"
    r"|(?i:[a-z]:\\{1,2}Users\\{1,2}[a-z0-9_.\-]+)"
)

RETIRED_ARTIFACT_RE = re.compile(
    r"\b(?:EmpiricalBridge|RealWeightBridge|FullAmbientBridge|TrainedBusBridge|HybridOnlineBridge|FrontierScaleBridge)\b"
    r"|results/(?:cross_model_probe|stego_redteam|fastcert_bench|real_weight_alignment|real_firewall_redteam"
    r"|mahalanobis_and_ood|jacobian_and_rollout|dual_shift_and_bus|trained_coconut_and_taylor|runtime_receipt_bench"
    r"|online_conformal_and_hybrid_bus|lora_coconut_and_alignment_drift|pcr_v2_stream_bench|frontier_scaling_and_moe"
    r"|multimodal_and_large_n_sae|frontier_8192_keyring_bench|full_ambient_bridge_fixture|trained_bus_bridge_fixture"
    r"|hybrid_online_bridge_fixture|frontier_scale_bridge_fixture)\.json"
)

SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_HEX_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
ISO8601_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

MERGED_V2_ARTIFACT_NAMES = frozenset(
    {
        "alignment_and_controls.json",
        "conformal_transport_and_drift.json",
        "v2_bridge_fixture.json",
        "adaptive_stego_and_hybrid_bus.json",
        "peft_lora_rollouts_and_moe.json",
    }
)


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def git_env() -> Dict[str, str]:
    """The environment for a question to git: no configuration of the user or of the machine, and every
    object as it is stored, never one that ``git replace`` put in its place."""
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_NO_REPLACE_OBJECTS": "1",
    }


def is_results_json(root: Path, rel: Path) -> bool:
    """Whether a pin may take its value from ``rel``: a JSON file directly under ``results/v2/``.

    The provenance checks read that directory only. A tree without it, such as the fixtures of the
    self-tests, may keep its files directly under ``results/``.
    """
    if rel.parts[:1] != ("results",) or rel.suffix != ".json":
        return False
    if len(rel.parts) == 2:
        return not (root / "results" / "v2").is_dir()
    return len(rel.parts) == 3 and rel.parts[1] == "v2"


def _git_commit_exists(root: Path, git_commit: str) -> bool:
    proc = subprocess.run(
        ["git", "cat-file", "-e", f"{git_commit}^{{commit}}"],
        cwd=str(root),
        env=git_env(),
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


def git_ignored_directories(root: Path) -> Optional[Set[str]]:
    """Directories under ``root`` whose own path a git ignore rule matches (repo-relative POSIX paths).

    None when ``root`` is not a git working tree or git cannot be asked; callers then walk
    everything, as they did before. A directory that merely holds nothing but ignored files
    (say, one stray ``.pyc``) is not in the set: git lists it, but no rule names it, so
    ``git check-ignore`` drops it and the walk still visits it. A directory that holds a
    tracked file is never in the set, whatever the rules say. The rules consulted are the
    repository's ``.gitignore`` files and ``.git/info/exclude``; the caller's global ignore
    file is not, because git is run without ``HOME`` and with no global configuration.
    """
    if not (root / ".git").exists():
        return None
    try:
        listed = subprocess.run(
            ["git", "ls-files", "--others", "--ignored", "--exclude-standard", "--directory", "-z"],
            cwd=str(root),
            env=git_env(),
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
            env=git_env(),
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


def git_tracked_directories(root: Path) -> Optional[Set[str]]:
    """Directories under ``root`` that hold a file in git's index, at any depth (repo-relative
    POSIX paths; every ancestor of a tracked file is in the set).

    None when ``root`` is not a git working tree or git cannot be asked.
    """
    if not (root / ".git").exists():
        return None
    try:
        listed = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=str(root),
            env=git_env(),
            capture_output=True,
            check=False,
        )
    except OSError:
        return None
    if listed.returncode != 0:
        return None
    tracked: Set[str] = set()
    for entry in listed.stdout.split(b"\0"):
        parts = os.fsdecode(entry).split("/")[:-1]
        for depth in range(1, len(parts) + 1):
            tracked.add("/".join(parts[:depth]))
    return tracked


def hygiene_walk_skips_dir(
    dir_path: Path,
    rel_dir: str,
    ignored_dirs: Optional[Set[str]],
    tracked_dirs: Optional[Set[str]],
) -> bool:
    """Whether a hygiene walk of a git working tree should leave ``dir_path`` unvisited.

    In a git working tree (``ignored_dirs`` is not None) the walk does not descend into a
    directory that an ignore rule names, nor into a virtual environment: a directory that
    holds ``pyvenv.cfg`` and under which git tracks no file (``tracked_dirs``, from
    :func:`git_tracked_directories`). Both legitimately hold bytecode, and nothing in them is
    part of a commit. A directory under which git tracks a file is always walked, with or
    without a ``pyvenv.cfg`` in it, so bytecode beside tracked files is reported; so is a
    ``pyvenv.cfg`` directory when git could not list the tracked files. A ``__pycache__``
    directory is never skipped by this rule; callers report it before asking. Symlinked
    directories are never skipped, so the symlink checks still see them. Without ``.git``
    nothing is skipped.
    """
    if ignored_dirs is None or dir_path.is_symlink():
        return False
    if rel_dir in ignored_dirs:
        return True
    if tracked_dirs is None or rel_dir in tracked_dirs:
        return False
    return (dir_path / "pyvenv.cfg").is_file()


def _git_tracked_tiers(root: Path) -> Optional[Set[str]]:
    """Return tracked repo-relative paths under results/v2/tiers/, or None if none are tracked."""
    proc = subprocess.run(
        ["git", "ls-files", "--", "results/v2/tiers"],
        cwd=str(root),
        env=git_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    tracked = {line.strip() for line in proc.stdout.splitlines() if line.strip()}
    return tracked if tracked else None


# ---------------------------------------------------------------------------------------
# Commit bindings: git history first, then committed git-object inclusion proofs.
#
# A results file binds (git commit, script path, script sha256). In a clone that holds the
# commit, ``git show <commit>:<path>`` settles the binding. In a repository published without
# that commit (one new root commit, or an export with no ``.git``), the files under
# ``results/v2/provenance/history/`` settle it: the commit object, the tree objects on the
# path, and the script bytes, each of which must hash to the id that names it. The proof
# verification (``GitObjectProofs``, ``verify_provenance_history``) calls no git. Git is
# asked only by ``CommitBindingResolver`` and ``verify_capability_rows_against_git``, and
# only in a git checkout.
# ---------------------------------------------------------------------------------------

PROVENANCE_HISTORY_REL = "results/v2/provenance/history"
PROVENANCE_PROOF_SCHEMA = "platonic_git_object_proofs_v1"
PROVENANCE_CAPABILITY_PATH = "python/platonic/stats_and_provenance.py"
PROVENANCE_STATE_HISTORY = "history"
PROVENANCE_STATE_OBJECT_PROOF = "object-proof"
PROVENANCE_STATE_ATTESTED = "attested"
PROVENANCE_STATE_UNRESOLVED = "unresolved"

# Everything in ledger.json outside "bindings". The exporter writes exactly these values, and a
# ledger with any other top-level key or value is rejected.
_PROOF_LEDGER_HEADER = {
    "schema": PROVENANCE_PROOF_SCHEMA,
    "object_id_hash": "sha1 (git object ids)",
    "script_hash": "sha256",
}

_PROOF_TOP_FILES = frozenset({"README.md", ".gitattributes", "ledger.json"})
_FULL_SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
_PROOF_NAME_RE = re.compile(r"^[A-Za-z0-9_.+@=,-][A-Za-z0-9_.+@=, -]*$")
_PROOF_PATH_RE = re.compile(r"^[A-Za-z0-9_.+@=,-]+(?:/[A-Za-z0-9_.+@=,-]+)*$")
_TREE_MODE_KINDS = {
    "40000": "tree",
    "100644": "blob",
    "100755": "blob",
    "120000": "blob",
    "160000": "commit",
}


class ProvenanceProofError(Exception):
    """A committed git-object proof is present but does not verify."""


def _proof_row_order(row: Dict[str, Any]) -> Tuple[str, str, str]:
    """Sort key of a ledger row: the one order in which the exporter writes ``bindings``."""
    return (row["commit"], row["kind"], row["path"])


def git_object_id(kind: str, body: bytes) -> str:
    """Git's object id: ``sha1(b"<kind> <len>\\0" + body)`` as 40 lowercase hex digits."""
    header = kind.encode("ascii") + b" " + str(len(body)).encode("ascii") + b"\0"
    return hashlib.sha1(header + body).hexdigest()


def encode_git_tree(entries: List[Tuple[str, str, str]]) -> bytes:
    """Raw git tree object body from ``(mode, name, sha1hex)`` entries in stored order."""
    out: List[bytes] = []
    for mode, name, sha_hex in entries:
        out.append(mode.encode("ascii") + b" " + name.encode("utf-8") + b"\0" + bytes.fromhex(sha_hex))
    return b"".join(out)


def decode_git_tree(raw: bytes) -> List[Tuple[str, str, str]]:
    """Inverse of :func:`encode_git_tree` for a raw tree object body."""
    entries: List[Tuple[str, str, str]] = []
    pos = 0
    while pos < len(raw):
        sp = raw.index(b" ", pos)
        nul = raw.index(b"\0", sp)
        if nul + 21 > len(raw):
            raise ValueError("truncated tree entry")
        entries.append(
            (raw[pos:sp].decode("ascii"), raw[sp + 1 : nul].decode("utf-8"), raw[nul + 1 : nul + 21].hex())
        )
        pos = nul + 21
    return entries


def render_git_tree_text(entries: List[Tuple[str, str, str]]) -> bytes:
    """Text form of a tree object, one entry per line in the layout ``git ls-tree`` prints
    (``<mode> <type> <id><TAB><name>``), so ``git mktree --missing`` rebuilds the same id."""
    lines: List[str] = []
    for mode, name, sha_hex in entries:
        kind = _TREE_MODE_KINDS.get(mode)
        if kind is None:
            raise ValueError(f"unsupported tree entry mode {mode!r}")
        if not _PROOF_NAME_RE.match(name):
            raise ValueError(f"tree entry name {name!r} cannot be stored in text form")
        if not _FULL_SHA1_RE.match(sha_hex):
            raise ValueError(f"bad object id {sha_hex!r}")
        lines.append(f"{mode.rjust(6, '0')} {kind} {sha_hex}\t{name}\n")
    return "".join(lines).encode("utf-8")


def parse_git_tree_text(text_bytes: bytes) -> List[Tuple[str, str, str]]:
    """Parse :func:`render_git_tree_text` output; the bytes must be exactly the canonical rendering."""
    entries: List[Tuple[str, str, str]] = []
    try:
        text = text_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"not UTF-8 ({exc})")
    for line in text.splitlines():
        head, tab, name = line.partition("\t")
        fields = head.split(" ")
        if not tab or len(fields) != 3:
            raise ValueError(f"malformed tree line {line!r}")
        mode6, _kind, sha_hex = fields
        mode = mode6.lstrip("0")
        entries.append((mode, name, sha_hex))
    if render_git_tree_text(entries) != text_bytes:
        raise ValueError("not in canonical text form")
    return entries


def canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


def provenance_capability_flags(content: bytes) -> Tuple[bool, bool]:
    """Whether a version of ``python/platonic/stats_and_provenance.py`` measured ``git_dirty``
    and ``rosetta_translated`` (the same substring test the git-history path applies)."""
    txt = content.decode("utf-8", errors="replace")
    return ("git_dirty" in txt, "rosetta_translated" in txt)


class GitObjectProofs:
    """Read-only view of ``results/v2/provenance/history/`` verified in pure Python."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.dir = root.joinpath(*PROVENANCE_HISTORY_REL.split("/"))
        self.present = False
        self.load_error: Optional[str] = None
        self.rows: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        self.used_commits: Set[str] = set()
        self.used_trees: Set[str] = set()
        self.used_snapshots: Set[str] = set()
        self._commit_tree: Dict[str, str] = {}
        self._trees: Dict[str, Dict[str, Tuple[str, str]]] = {}
        self._load()

    # -- loading -------------------------------------------------------------------------
    def _load(self) -> None:
        cur = self.root
        for part in PROVENANCE_HISTORY_REL.split("/"):
            cur = cur / part
            if cur.is_symlink():
                self.present = True
                self.load_error = f"{_rel(cur, self.root)} is a symlink"
                return
        ledger_path = self.dir / "ledger.json"
        if not self.dir.is_dir():
            return
        self.present = True
        if ledger_path.is_symlink() or not ledger_path.is_file():
            self.load_error = f"{PROVENANCE_HISTORY_REL}/ledger.json is missing or a symlink"
            return
        try:
            raw = ledger_path.read_bytes()
            ledger = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            self.load_error = f"{PROVENANCE_HISTORY_REL}/ledger.json is not valid JSON ({exc})"
            return
        if not isinstance(ledger, dict) or ledger.get("schema") != PROVENANCE_PROOF_SCHEMA:
            self.load_error = f"{PROVENANCE_HISTORY_REL}/ledger.json: schema is not {PROVENANCE_PROOF_SCHEMA!r}"
            return
        if canonical_json_bytes(ledger) != raw:
            self.load_error = f"{PROVENANCE_HISTORY_REL}/ledger.json is not in canonical form"
            return
        header = {key: val for key, val in ledger.items() if key != "bindings"}
        if header != _PROOF_LEDGER_HEADER:
            odd = sorted(
                key
                for key in set(header) | set(_PROOF_LEDGER_HEADER)
                if key not in header or key not in _PROOF_LEDGER_HEADER or header[key] != _PROOF_LEDGER_HEADER[key]
            )
            self.load_error = (
                f"{PROVENANCE_HISTORY_REL}/ledger.json: top-level {', '.join(odd)} is not what the exporter writes"
            )
            return
        rows = ledger.get("bindings")
        if not isinstance(rows, list) or not rows:
            self.load_error = f"{PROVENANCE_HISTORY_REL}/ledger.json: empty or missing bindings"
            return
        for idx, row in enumerate(rows):
            problem = self._row_shape_problem(row)
            if problem is not None:
                self.load_error = f"{PROVENANCE_HISTORY_REL}/ledger.json: bindings[{idx}]: {problem}"
                return
            key = (row["kind"], row["commit"], row["path"])
            if key in self.rows:
                self.load_error = f"{PROVENANCE_HISTORY_REL}/ledger.json: duplicate binding {key!r}"
                return
            self.rows[key] = row
        # The exporter writes the rows in one order (render_proof_ledger). Any other order is
        # a ledger the exporter did not write, like any other layout that is not canonical.
        if rows != sorted(rows, key=_proof_row_order):
            self.load_error = (
                f"{PROVENANCE_HISTORY_REL}/ledger.json: bindings are not in the order the exporter "
                "writes (by commit, then kind, then path)"
            )

    @staticmethod
    def _row_shape_problem(row: Any) -> Optional[str]:
        if not isinstance(row, dict):
            return "not an object"
        kind = row.get("kind")
        if kind not in ("script", "capability"):
            return f"kind={kind!r}"
        for hex_key in ("commit", "blob_id"):
            val = row.get(hex_key)
            if not isinstance(val, str) or not _FULL_SHA1_RE.match(val):
                return f"{hex_key}={val!r}"
        path = row.get("path")
        if not isinstance(path, str) or not _PROOF_PATH_RE.match(path) or ".." in path.split("/"):
            return f"path={path!r}"
        sha = row.get("sha256")
        if not isinstance(sha, str) or not SHA256_HEX_RE.match(sha):
            return f"sha256={sha!r}"
        n_bytes = row.get("bytes")
        if not isinstance(n_bytes, int) or isinstance(n_bytes, bool) or n_bytes < 0:
            return f"bytes={n_bytes!r}"
        content = row.get("content")
        allowed = {"kind", "commit", "path", "blob_id", "sha256", "bytes", "content"}
        if kind == "script":
            # A script binding always needs the script bytes: a snapshot shipped with the
            # proof, or the file at the same path in the working tree. It can never be attested.
            if content == "snapshot":
                allowed = allowed | {"snapshot"}
                if row.get("snapshot") != f"snapshots/{row['commit']}/{path}.txt":
                    return f"snapshot={row.get('snapshot')!r}"
            elif content != "head":
                return f"content={content!r} for a script binding"
        else:
            if path != PROVENANCE_CAPABILITY_PATH:
                return f"capability path={path!r}"
            if content != "withheld":
                return f"content={content!r} for a capability row"
            allowed = allowed | {"attested"}
            flags = row.get("attested")
            if (
                not isinstance(flags, dict)
                or set(flags.keys()) != {"measures_git_dirty", "measures_rosetta_translated"}
                or not all(isinstance(v, bool) for v in flags.values())
            ):
                return f"attested={flags!r}"
        extra = set(row.keys()) - allowed
        if extra:
            return f"unexpected keys {sorted(extra)!r}"
        return None

    # -- objects -------------------------------------------------------------------------
    def _read_object_file(self, sub: str, name: str) -> bytes:
        rel = f"{PROVENANCE_HISTORY_REL}/{sub}/{name}"
        path = self.dir / sub / name
        if (self.dir / sub).is_symlink() or path.is_symlink():
            raise ProvenanceProofError(f"{rel} is a symlink")
        if not path.is_file():
            raise ProvenanceProofError(f"{rel} is missing")
        return path.read_bytes()

    def full_commit_id(self, commit: str) -> Optional[str]:
        """Map a 7-40 digit commit id from a results file to the 40-digit id of a ledger row."""
        low = commit.lower()
        matches = sorted({key[1] for key in self.rows if key[1].startswith(low)})
        return matches[0] if len(matches) == 1 else None

    def commit_root_tree(self, commit: str) -> str:
        if commit in self._commit_tree:
            return self._commit_tree[commit]
        body = self._read_object_file("commits", f"{commit}.txt")
        got = git_object_id("commit", body)
        if got != commit:
            raise ProvenanceProofError(
                f"{PROVENANCE_HISTORY_REL}/commits/{commit}.txt hashes to commit id {got}, not {commit}"
            )
        first_line = body.split(b"\n", 1)[0].decode("ascii", errors="replace")
        if not first_line.startswith("tree ") or not _FULL_SHA1_RE.match(first_line[5:]):
            raise ProvenanceProofError(f"commit object {commit} has no leading tree line")
        self._commit_tree[commit] = first_line[5:]
        self.used_commits.add(commit)
        return first_line[5:]

    def tree(self, tree_id: str) -> Dict[str, Tuple[str, str]]:
        if tree_id in self._trees:
            return self._trees[tree_id]
        text_bytes = self._read_object_file("trees", f"{tree_id}.txt")
        rel = f"{PROVENANCE_HISTORY_REL}/trees/{tree_id}.txt"
        try:
            entries = parse_git_tree_text(text_bytes)
        except ValueError as exc:
            raise ProvenanceProofError(f"{rel}: {exc}")
        got = git_object_id("tree", encode_git_tree(entries))
        if got != tree_id:
            raise ProvenanceProofError(f"{rel} hashes to tree id {got}, not {tree_id}")
        table = {name: (mode, sha_hex) for mode, name, sha_hex in entries}
        self._trees[tree_id] = table
        self.used_trees.add(tree_id)
        return table

    def blob_id_at(self, commit: str, rel_path: str) -> str:
        """Blob id the proven commit holds at ``rel_path`` (commit -> root tree -> subtrees -> entry)."""
        tree_id = self.commit_root_tree(commit)
        parts = rel_path.split("/")
        for idx, part in enumerate(parts):
            table = self.tree(tree_id)
            if part not in table:
                raise ProvenanceProofError(
                    f"tree {tree_id} on path {rel_path} of commit {commit} has no entry {part!r}"
                )
            mode, sha_hex = table[part]
            if idx == len(parts) - 1:
                if mode not in ("100644", "100755"):
                    raise ProvenanceProofError(f"{commit}:{rel_path} is not a regular file (mode {mode})")
                return sha_hex
            if mode != "40000":
                raise ProvenanceProofError(f"{commit}:{'/'.join(parts[: idx + 1])} is not a directory")
            tree_id = sha_hex
        raise ProvenanceProofError(f"empty path for commit {commit}")

    def _proven_row(self, kind: str, commit: str, rel_path: str) -> Optional[Dict[str, Any]]:
        if self.load_error is not None:
            raise ProvenanceProofError(self.load_error)
        full = commit if _FULL_SHA1_RE.match(commit) else self.full_commit_id(commit)
        row = self.rows.get((kind, full, rel_path)) if full is not None else None
        if row is None:
            return None
        blob_id = self.blob_id_at(row["commit"], rel_path)
        if blob_id != row["blob_id"]:
            raise ProvenanceProofError(
                f"ledger blob_id {row['blob_id']} for {row['commit']}:{rel_path} is not the id "
                f"{blob_id} that the commit's trees hold"
            )
        return row

    def _row_content(self, row: Dict[str, Any]) -> Optional[bytes]:
        """Bytes for a row whose content is in this tree; None when a ``head`` file is absent."""
        if row["content"] == "snapshot":
            snap_rel = row["snapshot"]
            cur = self.dir
            for part in snap_rel.split("/"):
                cur = cur / part
                if cur.is_symlink():
                    raise ProvenanceProofError(f"{PROVENANCE_HISTORY_REL}/{snap_rel} is a symlink")
            if not cur.is_file():
                raise ProvenanceProofError(f"{PROVENANCE_HISTORY_REL}/{snap_rel} is missing")
            self.used_snapshots.add(snap_rel)
            return cur.read_bytes()
        cur = self.root
        for part in row["path"].split("/"):
            cur = cur / part
            if cur.is_symlink():
                raise ProvenanceProofError(f"{row['path']} is a symlink")
        if not cur.is_file():
            return None
        return cur.read_bytes()

    def _check_content(self, row: Dict[str, Any], content: bytes) -> None:
        where = (
            f"{PROVENANCE_HISTORY_REL}/{row['snapshot']}" if row["content"] == "snapshot" else row["path"]
        )
        got_id = git_object_id("blob", content)
        if got_id != row["blob_id"] or len(content) != row["bytes"]:
            hint = (
                ""
                if row["content"] == "snapshot"
                else "; the working-tree file no longer has the bytes of that commit, so a snapshot must be exported"
            )
            raise ProvenanceProofError(
                f"{where} hashes to blob id {got_id}, not the id {row['blob_id']} that commit "
                f"{row['commit']} holds at {row['path']}{hint}"
            )
        got_sha = hashlib.sha256(content).hexdigest()
        if got_sha != row["sha256"]:
            raise ProvenanceProofError(
                f"{where} has sha256 {got_sha}, not the ledger value {row['sha256']}"
            )

    def script_sha256(self, commit: str, rel_path: str) -> Optional[str]:
        """sha256 of the script the proven commit holds at ``rel_path``.

        None when this proof set does not cover the binding (no ledger row, or a ``head`` row
        whose file is not in this tree). Raises :class:`ProvenanceProofError` when it covers
        the binding but an object, the snapshot or the ledger does not verify.
        """
        row = self._proven_row("script", commit, rel_path)
        if row is None:
            return None
        content = self._row_content(row)
        if content is None:
            return None
        self._check_content(row, content)
        return str(row["sha256"])

    def capability_flags(self, commit: str) -> Optional[Tuple[bool, bool]]:
        """``(measures_git_dirty, measures_rosetta_translated)`` recorded for the proven commit.

        The chain commit -> trees -> blob id is verified, so the commit provably held a file
        with that id at ``python/platonic/stats_and_provenance.py``. The file bytes are not
        shipped, so the two flags are the maintainer's record of what that file measured:
        the caller reports this state as ``attested``. None when there is no row.

        One case can be checked without the history: when the file at that path in this tree
        has exactly the proven blob id, it is that commit's file, and the recorded flags, size
        and sha256 must equal what its content shows. A difference raises
        :class:`ProvenanceProofError`. A checkout whose git can show the file checks the same
        three things for every row (:func:`verify_capability_rows_against_git`).
        """
        row = self._proven_row("capability", commit, PROVENANCE_CAPABILITY_PATH)
        if row is None:
            return None
        flags = row["attested"]
        recorded = (bool(flags["measures_git_dirty"]), bool(flags["measures_rosetta_translated"]))
        cur = self.root.joinpath(*PROVENANCE_CAPABILITY_PATH.split("/"))
        if cur.is_file() and not cur.is_symlink():
            content = cur.read_bytes()
            if git_object_id("blob", content) == row["blob_id"]:
                problem = capability_row_mismatch(row, content)
                if problem is not None:
                    raise ProvenanceProofError(
                        f"{PROVENANCE_HISTORY_REL}/ledger.json {problem} for commit {row['commit']}, but "
                        f"{PROVENANCE_CAPABILITY_PATH} in this tree has that commit's blob id {row['blob_id']}"
                    )
        return recorded


def capability_row_mismatch(row: Dict[str, Any], content: bytes) -> Optional[str]:
    """How a capability row differs from the bytes of the file it describes; None when it agrees.

    ``content`` must be the file the row's commit holds (the caller has matched the blob id, or
    read it from git at that commit). The row's flags are what the gates use in a checkout that
    has no such bytes, so they must be exactly what the bytes show; so must the size and sha256.
    """
    flags = row["attested"]
    recorded = (bool(flags["measures_git_dirty"]), bool(flags["measures_rosetta_translated"]))
    actual = provenance_capability_flags(content)
    if actual != recorded:
        return (
            f"attests measures_git_dirty={recorded[0]}, measures_rosetta_translated={recorded[1]} "
            f"where the file shows {actual[0]}, {actual[1]}"
        )
    if len(content) != row["bytes"]:
        return f"records bytes={row['bytes']} where the file has {len(content)}"
    got_sha = hashlib.sha256(content).hexdigest()
    if got_sha != row["sha256"]:
        return f"records sha256={row['sha256']} where the file has {got_sha}"
    return None


def verify_provenance_history(root: Path) -> List[str]:
    """Verify every file under ``results/v2/provenance/history/`` without git.

    Every commit and tree object must hash to the id in its file name, every ledger row must
    verify down to its blob id (and, for script rows, to the script bytes and their sha256),
    and no file may be present that no row uses. Returns ``[]`` when the directory is absent.
    """
    proofs = GitObjectProofs(root)
    if not proofs.present:
        return []
    code = "ERR_PROVENANCE_PROOF_INVALID"
    if proofs.load_error is not None:
        return [f"{code}: {proofs.load_error}"]
    errors: List[str] = []
    full_tree = (root / "experiments" / "v2").is_dir()
    for (kind, commit, rel_path), row in sorted(proofs.rows.items()):
        try:
            if kind == "script":
                if proofs.script_sha256(commit, rel_path) is None and full_tree:
                    errors.append(
                        f"{code}: {rel_path} is missing, so the proof for {commit}:{rel_path} has no content"
                    )
            else:
                proofs.capability_flags(commit)
        except ProvenanceProofError as exc:
            errors.append(f"{code}: {exc}")

    seen_commits: Set[str] = set()
    seen_trees: Set[str] = set()
    seen_snapshots: Set[str] = set()
    for dirpath, dirnames, filenames in os.walk(proofs.dir):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(proofs.dir).as_posix()
        for dname in list(dirnames):
            if (cur / dname).is_symlink():
                errors.append(f"{code}: {PROVENANCE_HISTORY_REL}/{rel_dir}/{dname} is a symlink")
                dirnames.remove(dname)
        for fname in sorted(filenames):
            rel_f = fname if rel_dir == "." else f"{rel_dir}/{fname}"
            if (cur / fname).is_symlink():
                errors.append(f"{code}: {PROVENANCE_HISTORY_REL}/{rel_f} is a symlink")
            elif rel_dir == "." and fname in _PROOF_TOP_FILES:
                continue
            elif rel_dir == "commits" and fname.endswith(".txt") and _FULL_SHA1_RE.match(fname[:-4]):
                seen_commits.add(fname[:-4])
            elif rel_dir == "trees" and fname.endswith(".txt") and _FULL_SHA1_RE.match(fname[:-4]):
                seen_trees.add(fname[:-4])
            elif rel_dir.startswith("snapshots/") and fname.endswith(".txt"):
                seen_snapshots.add(rel_f)
            else:
                errors.append(f"{code}: unexpected file {PROVENANCE_HISTORY_REL}/{rel_f}")
    for commit in sorted(seen_commits):
        try:
            proofs.commit_root_tree(commit)
        except ProvenanceProofError as exc:
            errors.append(f"{code}: {exc}")
    for tree_id in sorted(seen_trees):
        try:
            proofs.tree(tree_id)
        except ProvenanceProofError as exc:
            errors.append(f"{code}: {exc}")
    row_commits = {key[1] for key in proofs.rows}
    for commit in sorted(seen_commits - row_commits):
        errors.append(f"{code}: {PROVENANCE_HISTORY_REL}/commits/{commit}.txt is used by no ledger row")
    chain_trees: Set[str] = set()
    for (_kind, commit, rel_path) in proofs.rows:
        try:
            tree_id = proofs.commit_root_tree(commit)
            chain_trees.add(tree_id)
            for part in rel_path.split("/")[:-1]:
                tree_id = proofs.tree(tree_id)[part][1]
                chain_trees.add(tree_id)
        except (ProvenanceProofError, KeyError):
            continue
    for tree_id in sorted(seen_trees - chain_trees):
        errors.append(f"{code}: {PROVENANCE_HISTORY_REL}/trees/{tree_id}.txt is used by no ledger row")
    row_snapshots = {row["snapshot"] for row in proofs.rows.values() if row.get("content") == "snapshot"}
    for snap in sorted(seen_snapshots - row_snapshots):
        errors.append(f"{code}: {PROVENANCE_HISTORY_REL}/{snap} is used by no ledger row")
    return sorted(set(errors))


def _git_show_bytes(root: Path, git_commit: str, rel_path: str) -> Tuple[Optional[bytes], Optional[str]]:
    proc = subprocess.run(
        ["git", "show", f"{git_commit}:{rel_path}"],
        cwd=str(root),
        env=git_env(),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err_txt = proc.stderr.decode("utf-8", errors="replace").strip()
        return None, err_txt or f"exit={proc.returncode}"
    return proc.stdout, None


def _git_tree_lists_path(root: Path, git_commit: str, rel_path: str) -> Optional[bool]:
    """Whether the tree of ``git_commit`` has an entry at ``rel_path``.

    None when git cannot read the trees on the way (the commit object is present but one of
    its tree objects is not). This tells a commit that never held the file from a commit
    whose objects are only partly in this clone.
    """
    proc = subprocess.run(
        ["git", "ls-tree", "-z", git_commit, "--", rel_path],
        cwd=str(root),
        env={**git_env(), "GIT_LITERAL_PATHSPECS": "1"},
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return bool(proc.stdout.strip(b"\0"))


def verify_capability_rows_against_git(root: Path) -> List[str]:
    """Compare the capability rows of ``ledger.json`` with git's own objects, where git has them.

    The content behind a capability row is not shipped, so the proof files alone cannot show
    that the recorded flags, size and sha256 are right, and those flags are what a checkout
    without the commits relies on. A checkout whose git can show the module at a row's commit
    (a clone with the original history) therefore checks every such row against that blob, and
    reports a difference as ``ERR_PROVENANCE_PROOF_INVALID``. A row whose blob git cannot show
    is not examined here. Returns ``[]`` when ``root`` is not a git checkout or has no ledger.
    """
    if not (root / ".git").exists():
        return []
    proofs = GitObjectProofs(root)
    if not proofs.present or proofs.load_error is not None:
        return []
    code = "ERR_PROVENANCE_PROOF_INVALID"
    errors: List[str] = []
    for (kind, commit, rel_path), row in sorted(proofs.rows.items()):
        if kind != "capability" or not _git_commit_exists(root, commit):
            continue
        blob, _err = _git_show_bytes(root, commit, rel_path)
        if blob is None:
            continue
        got_id = git_object_id("blob", blob)
        if got_id != row["blob_id"]:
            problem: Optional[str] = f"records blob_id={row['blob_id']} where git holds {got_id}"
        else:
            problem = capability_row_mismatch(row, blob)
        if problem is not None:
            errors.append(
                f"{code}: {PROVENANCE_HISTORY_REL}/ledger.json {problem} for commit {commit} "
                f"(compared with git show {commit}:{rel_path})"
            )
    return errors


class CommitBindingResolver:
    """One place that decides how a ``(commit, path)`` binding is verified.

    For the tree under check the order is: its own git history, then its own committed
    proof files. A tree with no ``.git`` (an export, or a probe directory holding only
    ``results/``) may also be settled by the repository this tool lives in, in the same
    order. That trusts the objects of that repository, and it would hide a gap in the proof
    files of the tree. A check that asks for complete proof files passes ``tool_root=root``,
    and then nothing else is read.
    A proof that covers a binding but does not verify is an error, never a fallback.
    """

    def __init__(
        self,
        root: Path,
        sources: Tuple[str, ...] = ("history", "proof"),
        tool_root: Optional[Path] = None,
    ) -> None:
        self.root = root
        self.sources = tuple(sources)
        evidence: List[Path] = [root]
        base = tool_root if tool_root is not None else DEFAULT_ROOT
        if not (root / ".git").exists():
            try:
                same = base.resolve() == root.resolve()
            except OSError:
                same = False
            if not same:
                evidence.append(base)
        self._evidence = evidence
        self._has_git = {str(r): (r / ".git").exists() for r in evidence}
        self._proofs: Dict[str, GitObjectProofs] = {}
        self._commit_exists: Dict[Tuple[str, str], bool] = {}
        self._script_cache: Dict[Tuple[str, str], Tuple[str, Optional[str], str]] = {}
        self._cap_cache: Dict[str, Tuple[str, Optional[Tuple[bool, bool]], str]] = {}
        self.bindings: Dict[Tuple[str, str, str], str] = {}

    def _proofs_for(self, ev_root: Path) -> GitObjectProofs:
        key = str(ev_root)
        if key not in self._proofs:
            self._proofs[key] = GitObjectProofs(ev_root)
        return self._proofs[key]

    def _in_history(self, ev_root: Path, commit: str) -> bool:
        if "history" not in self.sources or not self._has_git[str(ev_root)]:
            return False
        key = (str(ev_root), commit)
        if key not in self._commit_exists:
            self._commit_exists[key] = _git_commit_exists(ev_root, commit)
        return self._commit_exists[key]

    def script(self, commit: str, rel_path: str) -> Tuple[str, Optional[str], str]:
        """Return ``(status, sha256, detail)``; status is ``history``, ``object-proof``,
        ``show-failed``, ``proof-invalid`` or ``missing``."""
        key = (commit, rel_path)
        if key not in self._script_cache:
            res = self._resolve_script(commit, rel_path)
            self._script_cache[key] = res
            self.bindings[("script", commit, rel_path)] = (
                res[0]
                if res[0] in (PROVENANCE_STATE_HISTORY, PROVENANCE_STATE_OBJECT_PROOF)
                else PROVENANCE_STATE_UNRESOLVED
            )
        return self._script_cache[key]

    def _resolve_script(self, commit: str, rel_path: str) -> Tuple[str, Optional[str], str]:
        show_failed: Optional[str] = None
        for ev_root in self._evidence:
            if self._in_history(ev_root, commit):
                blob, err = _git_show_bytes(ev_root, commit, rel_path)
                if blob is not None:
                    return (PROVENANCE_STATE_HISTORY, hashlib.sha256(blob).hexdigest(), "git show")
                if show_failed is None:
                    show_failed = err or "git show failed"
            if "proof" in self.sources:
                proofs = self._proofs_for(ev_root)
                if proofs.present:
                    try:
                        sha = proofs.script_sha256(commit, rel_path)
                    except ProvenanceProofError as exc:
                        return ("proof-invalid", None, str(exc))
                    if sha is not None:
                        return (PROVENANCE_STATE_OBJECT_PROOF, sha, "git-object proof")
        if show_failed is not None:
            return ("show-failed", None, show_failed)
        return ("missing", None, "")

    def capabilities(self, commit: str) -> Tuple[str, Optional[Tuple[bool, bool]], str]:
        """Return ``(status, (measures_git_dirty, measures_rosetta_translated), detail)``;
        status is ``history``, ``attested``, ``proof-invalid``, ``unreadable`` or ``missing``.

        ``unreadable``: git holds the commit object, its tree lists the module (or cannot be
        read), git cannot show the module's bytes, and no proof row covers the commit. That is
        not evidence of what the module contained, so it is never read as ``history``."""
        if commit not in self._cap_cache:
            res = self._resolve_capabilities(commit)
            self._cap_cache[commit] = res
            self.bindings[("capability", commit, PROVENANCE_CAPABILITY_PATH)] = (
                res[0]
                if res[0] in (PROVENANCE_STATE_HISTORY, PROVENANCE_STATE_ATTESTED)
                else PROVENANCE_STATE_UNRESOLVED
            )
        return self._cap_cache[commit]

    def _resolve_capabilities(self, commit: str) -> Tuple[str, Optional[Tuple[bool, bool]], str]:
        unshown: Optional[Tuple[bool, bool]] = None
        unreadable: Optional[str] = None
        for ev_root in self._evidence:
            if self._in_history(ev_root, commit):
                blob, err = _git_show_bytes(ev_root, commit, PROVENANCE_CAPABILITY_PATH)
                if blob is not None:
                    return (PROVENANCE_STATE_HISTORY, provenance_capability_flags(blob), "git show")
                listed = _git_tree_lists_path(ev_root, commit, PROVENANCE_CAPABILITY_PATH)
                if listed is False:
                    if unshown is None:
                        # The commit is here and its tree holds no such file. Unless a proof row
                        # settles it below, keep the earlier rule: a tree that has the module
                        # today is read as "that commit did not measure either field".
                        has_module = ev_root.joinpath(*PROVENANCE_CAPABILITY_PATH.split("/")).is_file()
                        unshown = (False, False) if has_module else (True, True)
                elif unreadable is None:
                    # The commit's tree lists the module, or cannot be read, and git cannot show
                    # the bytes: the objects of this commit are only partly here (for example
                    # after tools/provenance_proof.py --write-git-objects). Nothing can be read
                    # off that; only a proof row below can settle the check.
                    unreadable = err or "git show failed"
            if "proof" in self.sources:
                proofs = self._proofs_for(ev_root)
                if proofs.present:
                    try:
                        flags = proofs.capability_flags(commit)
                    except ProvenanceProofError as exc:
                        return ("proof-invalid", None, str(exc))
                    if flags is not None:
                        return (PROVENANCE_STATE_ATTESTED, flags, "git-object proof, content withheld")
        if unshown is not None:
            return (PROVENANCE_STATE_HISTORY, unshown, "git show")
        if unreadable is not None:
            return ("unreadable", None, unreadable)
        return ("missing", None, "")


def summarize_commit_bindings(bindings: Dict[Tuple[str, str, str], str]) -> Dict[str, int]:
    counts = {
        "total": len(bindings),
        "script": sum(1 for key in bindings if key[0] == "script"),
        "capability": sum(1 for key in bindings if key[0] == "capability"),
        PROVENANCE_STATE_HISTORY: 0,
        PROVENANCE_STATE_OBJECT_PROOF: 0,
        PROVENANCE_STATE_ATTESTED: 0,
        PROVENANCE_STATE_UNRESOLVED: 0,
    }
    for state in bindings.values():
        counts[state] = counts.get(state, 0) + 1
    return counts


def format_provenance_status_line(stats: Dict[str, Any]) -> str:
    """One line for the gates: how many commit bindings were verified, and by which source."""
    counts = summarize_commit_bindings(stats.get("bindings", {}))
    line = (
        f"provenance: {counts['total']} commit bindings ({counts['script']} script, "
        f"{counts['capability']} capability); {counts[PROVENANCE_STATE_HISTORY]} by git history, "
        f"{counts[PROVENANCE_STATE_OBJECT_PROOF]} by committed git-object proofs, "
        f"{counts[PROVENANCE_STATE_ATTESTED]} attested ({PROVENANCE_HISTORY_REL}/)"
    )
    if counts[PROVENANCE_STATE_UNRESOLVED]:
        line += f"; {counts[PROVENANCE_STATE_UNRESOLVED]} NOT verified"
    return line


def format_proof_bundle_status_line(stats: Dict[str, Any]) -> Optional[str]:
    """A second line for the gates, or None when there is nothing to add to the first.

    It is printed when bindings were read from git history and the gate also had to settle
    each of them from the committed proof files alone (``require_proof_bundle``). The first
    line counts each binding once, under the source that settled it, so on its own it would
    read as if the proof files had not been looked at.
    """
    info = stats.get("proof_bundle")
    if not info:
        return None
    line = (
        f"provenance: the {info['checked']} bindings read from git history were also checked against "
        f"the committed git-object proofs alone: {info[PROVENANCE_STATE_OBJECT_PROOF]} by proof, "
        f"{info[PROVENANCE_STATE_ATTESTED]} attested"
    )
    if info["uncovered"]:
        line += f"; {info['uncovered']} NOT covered"
    return line


def _proof_missing_error_msg(rel_j: str, commit: str, rel_path: str, history_settles: bool) -> str:
    """The committed proof files do not cover a binding (the question put to them alone)."""
    lead = (
        f"ERR_PROVENANCE_PROOF_MISSING: {rel_j}: {PROVENANCE_HISTORY_REL}/ holds no git-object proof "
        f"that covers {commit}:{rel_path}. "
    )
    if history_settles:
        return lead + (
            "This checkout's git history settles the binding; a checkout without that history could "
            "not. The proof files are written by 'tools/provenance_proof.py --export' in a clone that "
            "holds every commit named in results/v2/; commit what it writes there. A clone of the public "
            "repository does not hold them all. See docs/PROVENANCE.md, section 7"
        )
    return lead + (
        "This check reads the proof files only and asks git nothing. The proof files are written by "
        "'tools/provenance_proof.py --export' in a clone that holds every commit named in results/v2/. "
        "A clone of the public repository does not hold them all. See docs/PROVENANCE.md, section 7"
    )


def verify_proof_bundle_covers(
    root: Path,
    bindings: Dict[Tuple[str, str, str], Union[str, Tuple[bool, bool], None]],
    owners: Dict[Tuple[str, str, str], str],
) -> Tuple[List[str], Dict[str, int]]:
    """Settle ``bindings`` from the committed proof files of ``root`` alone, with no git.

    ``bindings`` holds what git showed: for a script binding the SHA-256 of the script, for a
    capability binding the pair ``(measures_git_dirty, measures_rosetta_translated)``.

    This is the question ``tools/provenance_proof.py --check`` puts, asked for bindings that
    git history has already settled, and it is answered with that tool's error codes:
    ``ERR_PROVENANCE_PROOF_MISSING`` when the directory is absent or no row covers a binding,
    ``ERR_PROVENANCE_PROOF_INVALID`` when a row covers it and does not verify or attests other
    flags than git showed, and ``ERR_PROVENANCE_COMMIT_SCRIPT_MISMATCH`` when it holds another
    script than git showed. The two can differ: git may show an object that does not match its
    id, and it takes a shortened id for the name of a tag when there is such a tag. A script
    binding must come out as ``object-proof`` and a capability binding as ``attested``.
    Returns the errors and the counts that :func:`format_proof_bundle_status_line` prints.
    """
    counts = {
        "checked": len(bindings),
        PROVENANCE_STATE_OBJECT_PROOF: 0,
        PROVENANCE_STATE_ATTESTED: 0,
        "uncovered": 0,
    }
    if not GitObjectProofs(root).present:
        counts["uncovered"] = len(bindings)
        return (
            [
                f"ERR_PROVENANCE_PROOF_MISSING: {PROVENANCE_HISTORY_REL}/ not found. This checkout's git "
                f"history settles the {len(bindings)} commit bindings that results/v2/ names; a checkout "
                "without that history could settle none of them. The proof files are written by "
                "'tools/provenance_proof.py --export' in a clone that holds every commit named in "
                "results/v2/; commit what it writes there. See docs/PROVENANCE.md, section 7"
            ],
            counts,
        )
    errors: List[str] = []
    proof_only = CommitBindingResolver(root, sources=("proof",), tool_root=root)
    for key, shown in bindings.items():
        kind, commit, rel_path = key
        owner = owners.get(key, "results/v2")
        proven: Union[str, Tuple[bool, bool], None]
        if kind == "script":
            status, proven, detail = proof_only.script(commit, rel_path)
            wanted = PROVENANCE_STATE_OBJECT_PROOF
        else:
            status, proven, detail = proof_only.capabilities(commit)
            wanted = PROVENANCE_STATE_ATTESTED
        if status == wanted and proven == shown:
            counts[wanted] += 1
            continue
        counts["uncovered"] += 1
        if status == wanted and kind == "script":
            errors.append(
                f"ERR_PROVENANCE_COMMIT_SCRIPT_MISMATCH: {owner}: git show {commit}:{rel_path} gives a "
                f"script with sha256={shown}, and the committed git-object proof of that commit holds "
                f"one with sha256={proven}. In this clone an object was changed or replaced, or a tag has "
                "the id as its name"
            )
        elif status == wanted:
            errors.append(
                f"ERR_PROVENANCE_PROOF_INVALID: {owner}: the module that git show {commit}:{rel_path} gives "
                f"has (measures_git_dirty, measures_rosetta_translated)={shown}, and the ledger row of that "
                f"commit attests {proven}"
            )
        elif status == "proof-invalid":
            errors.append(f"ERR_PROVENANCE_PROOF_INVALID: {owner}: {detail}")
        else:
            errors.append(_proof_missing_error_msg(owner, commit, rel_path, history_settles=True))
    return errors, counts


def unused_ledger_row_errors(root: Path, bindings: List[Tuple[str, str, str]]) -> List[str]:
    """``ERR_PROVENANCE_PROOF_INVALID`` for each row of ``ledger.json`` that is not one of ``bindings``.

    ``bindings`` are all the commit bindings that the results files name. A row for any other
    commit can come with a commit, trees and a script of its own that verify, and it is still
    evidence for no results file. ``tools/provenance_proof.py --export`` writes no such row.
    """
    proofs = GitObjectProofs(root)
    if proofs.load_error is not None:
        return []
    used = {(kind, proofs.full_commit_id(commit), rel_path) for kind, commit, rel_path in bindings}
    return [
        f"ERR_PROVENANCE_PROOF_INVALID: {PROVENANCE_HISTORY_REL}/ledger.json: the {kind} row for "
        f"{commit}:{rel_path} belongs to no results file ('tools/provenance_proof.py --export' writes "
        "only the rows that results files need)"
        for kind, commit, rel_path in sorted(proofs.rows)
        if (kind, commit, rel_path) not in used
    ]


def build_commit_proof_files(
    commit_body: bytes,
    trees: Dict[str, List[Tuple[str, str, str]]],
    snapshots: Dict[str, bytes],
) -> Dict[str, bytes]:
    """Files (relative to the history directory) for one commit's proof objects."""
    out: Dict[str, bytes] = {}
    out[f"commits/{git_object_id('commit', commit_body)}.txt"] = commit_body
    for tree_id, entries in trees.items():
        out[f"trees/{tree_id}.txt"] = render_git_tree_text(entries)
    for snap_rel, content in snapshots.items():
        out[snap_rel] = content
    return out


def render_proof_ledger(rows: List[Dict[str, Any]]) -> bytes:
    ordered = sorted(rows, key=_proof_row_order)
    return canonical_json_bytes({**_PROOF_LEDGER_HEADER, "bindings": ordered})


def write_fixture_commit_proof(
    root: Path,
    script_rel_paths: List[str],
    measures_git_dirty: bool = True,
    measures_rosetta_translated: bool = True,
) -> str:
    """Self-test helper: write a self-consistent proof for a made-up commit and return its id.

    The commit holds the named working-tree files plus a stand-in for
    ``python/platonic/stats_and_provenance.py`` whose content is withheld. It is not a commit
    of any repository; it lets a synthetic tree with no ``.git`` carry a binding that verifies.
    """
    files: Dict[str, bytes] = {}
    for rel in script_rel_paths:
        files[rel] = root.joinpath(*rel.split("/")).read_bytes()
    cap_words = []
    if measures_git_dirty:
        cap_words.append("git_dirty")
    if measures_rosetta_translated:
        cap_words.append("rosetta_translated")
    cap_content = ("# fixture: " + " ".join(cap_words) + "\n").encode("utf-8")
    files[PROVENANCE_CAPABILITY_PATH] = cap_content

    trees: Dict[str, List[Tuple[str, str, str]]] = {}

    def _build(prefix: str) -> str:
        names: Dict[str, Tuple[str, str]] = {}
        for rel, content in files.items():
            if prefix and not rel.startswith(prefix + "/"):
                continue
            rest = rel[len(prefix) + 1 :] if prefix else rel
            head, sep, _tail = rest.partition("/")
            if head in names:
                continue
            if sep:
                names[head] = ("40000", _build(f"{prefix}/{head}" if prefix else head))
            else:
                names[head] = ("100644", git_object_id("blob", content))
        entries = [
            (mode, name, sha_hex)
            for name, (mode, sha_hex) in sorted(
                names.items(),
                key=lambda kv: kv[0].encode("utf-8") + (b"/" if kv[1][0] == "40000" else b""),
            )
        ]
        tree_id = git_object_id("tree", encode_git_tree(entries))
        trees[tree_id] = entries
        return tree_id

    root_tree = _build("")
    commit_body = (
        f"tree {root_tree}\n"
        "author fixture <> 0 +0000\n"
        "committer fixture <> 0 +0000\n"
        "\n"
        "self-test fixture commit\n"
    ).encode("utf-8")
    commit = git_object_id("commit", commit_body)
    rows: List[Dict[str, Any]] = []
    for rel in script_rel_paths:
        rows.append(
            {
                "kind": "script",
                "commit": commit,
                "path": rel,
                "blob_id": git_object_id("blob", files[rel]),
                "sha256": hashlib.sha256(files[rel]).hexdigest(),
                "bytes": len(files[rel]),
                "content": "head",
            }
        )
    rows.append(
        {
            "kind": "capability",
            "commit": commit,
            "path": PROVENANCE_CAPABILITY_PATH,
            "blob_id": git_object_id("blob", cap_content),
            "sha256": hashlib.sha256(cap_content).hexdigest(),
            "bytes": len(cap_content),
            "content": "withheld",
            "attested": {
                "measures_git_dirty": bool(measures_git_dirty),
                "measures_rosetta_translated": bool(measures_rosetta_translated),
            },
        }
    )
    hist = root.joinpath(*PROVENANCE_HISTORY_REL.split("/"))
    ledger_path = hist / "ledger.json"
    if ledger_path.is_file():
        earlier = json.loads(ledger_path.read_text(encoding="utf-8")).get("bindings", [])
        rows = [r for r in earlier if r.get("commit") != commit] + rows
    out = build_commit_proof_files(commit_body, trees, {})
    out["ledger.json"] = render_proof_ledger(rows)
    for rel, content in out.items():
        dest = hist.joinpath(*rel.split("/"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
    return commit


def is_valid_tier_input_rel_path(rel_path: Path) -> bool:
    """Return True iff `rel_path` is a direct `.json` child of `results/v2/tiers/`."""
    return (
        not rel_path.is_absolute()
        and ".." not in rel_path.parts
        and len(rel_path.parts) == 4
        and rel_path.parts[:3] == ("results", "v2", "tiers")
        and rel_path.name.endswith(".json")
    )


def _tier_and_provenance_files(v2_dir: Path, root: Path) -> List[str]:
    """Files under ``tiers/`` and ``provenance/`` that the manifest must list.

    Left out: the manifest itself, the proof files under ``provenance/history/``, and the
    folder metadata that macOS writes and ``.gitignore`` names.
    """
    found: List[str] = []
    for sub in ("tiers", "provenance"):
        for path in sorted((v2_dir / sub).rglob("*")):
            if path.is_dir() and not path.is_symlink():
                continue
            if path.name == ".DS_Store" or path.name.startswith("._"):
                continue
            rel_sub = path.relative_to(v2_dir).as_posix()
            if rel_sub == "provenance/manifest.json" or rel_sub.startswith("provenance/history/"):
                continue
            found.append(_rel(path, root))
    return found


def _scan_payload_ci_hygiene(
    obj: Any,
    rel_j: str,
    path_prefix: str,
    errors: List[str],
) -> None:
    if isinstance(obj, dict):
        loc_str = path_prefix or "<root>"
        ci_m = obj.get("ci_method")
        if ci_m in ("bootstrap", "pooled_clopper_pearson") or "n_boot" in obj:
            errors.append(
                f"ERR_FORBIDDEN_CI_METHOD: {rel_j}:{loc_str}: ci_method={ci_m!r}"
            )
        elif ci_m == "student_t":
            eff_n = obj.get("n_seeds") if "n_seeds" in obj else obj.get("n", 2)
            df_val = obj.get("df")
            if (isinstance(eff_n, int) and not isinstance(eff_n, bool) and eff_n < 2) or (
                isinstance(df_val, int) and not isinstance(df_val, bool) and df_val < 1
            ):
                errors.append(
                    f"ERR_SINGLE_SEED_STUDENT_T: {rel_j}:{loc_str}: "
                    f"student_t interval requires n >= 2 (got n={eff_n!r}, df={df_val!r})"
                )

        n_raw = obj.get("n")
        is_int_n = isinstance(n_raw, int) and not isinstance(n_raw, bool)
        if "n_seeds" in obj and is_int_n and n_raw == 0:
            if obj.get("rate") is not None or ("rate" in obj and obj.get("mean") is not None):
                errors.append(
                    f"ERR_DEFINED_RATE_ON_ZERO_DENOM: {rel_j}:{loc_str}: "
                    f"multi-seed summary with n=0 has defined rate={obj.get('rate')!r}"
                )

        if "rate" in obj and is_int_n and int(n_raw) > 0:
            lo_v = obj.get("ci_low")
            hi_v = obj.get("ci_high")
            rate_v = obj.get("rate")
            bad_rate_ci = False
            if (
                lo_v is None
                or hi_v is None
                or isinstance(lo_v, bool)
                or isinstance(hi_v, bool)
                or not isinstance(lo_v, (int, float))
                or not isinstance(hi_v, (int, float))
            ):
                bad_rate_ci = True
            else:
                lo_f = float(lo_v)
                hi_f = float(hi_v)
                if lo_f >= hi_f:
                    bad_rate_ci = True
                elif rate_v is not None:
                    if isinstance(rate_v, bool) or not isinstance(rate_v, (int, float)):
                        bad_rate_ci = True
                    else:
                        r_f = float(rate_v)
                        if not (lo_f - 1e-12 <= r_f <= hi_f + 1e-12):
                            bad_rate_ci = True
            if bad_rate_ci:
                errors.append(
                    f"ERR_ZERO_WIDTH_RATE_CI: {rel_j}:{loc_str}: "
                    f"n={n_raw}, rate={rate_v!r}, ci=[{lo_v!r}, {hi_v!r}]"
                )

        for k, v in obj.items():
            sub_p = f"{path_prefix}.{k}" if path_prefix else str(k)
            _scan_payload_ci_hygiene(v, rel_j, sub_p, errors)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_payload_ci_hygiene(item, rel_j, f"{path_prefix}[{idx}]", errors)


def _is_tainted_reused_entry(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return True
    return (
        entry.get("legacy_untracked_provenance") is True
        or entry.get("same_script_sha256") is not True
        or entry.get("git_dirty") is not False
    )


def _valid_reused_entries_with_mtime(entries: Any) -> bool:
    if not isinstance(entries, list) or len(entries) == 0:
        return False
    for item in entries:
        if not isinstance(item, dict):
            return False
        mt = item.get("mtime_utc")
        if not isinstance(mt, str) or not ISO8601_UTC_RE.match(mt):
            return False
    return True


def _missing_commit_error_msg(rel_j: str, commit: str, rel_path: Optional[str] = None) -> str:
    """Neither source verified the binding: no git history holds the commit and no proof covers it."""
    what = f"{commit}:{rel_path}" if rel_path else f"commit {commit}"
    return (
        f"ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT: {rel_j}: commit {commit} is not in this clone's git "
        f"history and {PROVENANCE_HISTORY_REL}/ holds no git-object proof for {what}. "
        "In a shallow clone of a repository that contains the commit, run 'git fetch --unshallow' "
        "(fetch-depth: 0). In a repository published without that commit, the committed proof files "
        "must cover the binding; see docs/PROVENANCE.md"
    )


def _unreadable_commit_file_error_msg(rel_j: str, commit: str, rel_path: str, detail: str) -> str:
    """Git has the commit object but cannot show the file, and no proof covers the binding."""
    return (
        f"ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT: {rel_j}: git holds the commit object {commit} but "
        f"cannot show {commit}:{rel_path} ({detail}), and {PROVENANCE_HISTORY_REL}/ holds no git-object "
        "proof for it. The objects of that commit are only partly in this clone, as they are after "
        "'tools/provenance_proof.py --write-git-objects' in a repository published without the commit; "
        "the committed proof files must cover the binding; see docs/PROVENANCE.md"
    )


def _json_exact_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_json_exact_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(_json_exact_equal(x, y) for x, y in zip(a, b))
    return bool(a == b)


def _verify_merged_tier_provenance_parity(
    merged_prov: Dict[str, Any],
    tier_doc: Optional[Dict[str, Any]],
    tier_lbl: str,
    rel_owner: str,
    errors: List[str],
) -> None:
    """Cross-check merged ``{tier_lbl}_*`` provenance keys against parsed tier input ``provenance``."""
    if not isinstance(tier_doc, dict) or not isinstance(tier_doc.get("provenance"), dict):
        errors.append(
            f"ERR_MERGED_TIER_PROVENANCE_MISMATCH: {rel_owner}: "
            f"{tier_lbl} tier input missing provenance dict"
        )
        return

    tp: Dict[str, Any] = tier_doc["provenance"]
    expected: Dict[str, Any] = {}

    is_null_commit_reuse = (
        tp.get("provenance_legacy") is True
        or tp.get("provenance_mixed_reuse") is True
    ) and tp.get("git_commit") is None
    if is_null_commit_reuse:
        if tp.get("provenance_legacy") is True:
            expected[f"{tier_lbl}_provenance_legacy"] = True
        if tp.get("provenance_mixed_reuse") is True:
            expected[f"{tier_lbl}_provenance_mixed_reuse"] = True
        if "fresh_checkpoints_computed" in tp:
            expected[f"{tier_lbl}_fresh_checkpoints_computed"] = tp.get(
                "fresh_checkpoints_computed"
            )
        expected[f"{tier_lbl}_git_commit"] = None
        expected[f"{tier_lbl}_script_sha256"] = None
        expected[f"{tier_lbl}_git_dirty"] = None
        if "summary_recomputed_git_commit" in tp:
            expected[f"{tier_lbl}_summary_recomputed_git_commit"] = tp.get(
                "summary_recomputed_git_commit"
            )
        if "summary_recomputed_script_sha256" in tp:
            expected[f"{tier_lbl}_summary_recomputed_script_sha256"] = tp.get(
                "summary_recomputed_script_sha256"
            )
        if "summary_recomputed_git_dirty" in tp:
            expected[f"{tier_lbl}_summary_recomputed_git_dirty"] = tp.get(
                "summary_recomputed_git_dirty"
            )
    else:
        is_leg = tp.get("provenance_legacy") is True or "git_dirty" not in tp
        expected[f"{tier_lbl}_git_commit"] = tp.get("git_commit")
        expected[f"{tier_lbl}_script_sha256"] = (
            str(tp["script_sha256"]) if tp.get("script_sha256") is not None else None
        )
        if is_leg:
            expected[f"{tier_lbl}_provenance_legacy"] = True
            expected[f"{tier_lbl}_git_dirty"] = None
        else:
            expected[f"{tier_lbl}_git_dirty"] = tp["git_dirty"]

    if not isinstance(tp.get("hardware"), dict):
        errors.append(
            f"ERR_MERGED_TIER_PROVENANCE_MISMATCH: {rel_owner}: "
            f"{tier_lbl} tier input provenance missing hardware dict"
        )
    else:
        expected[f"{tier_lbl}_hardware"] = tp["hardware"]

    if (
        "cache_legacy" in tp
        or "cache_mixed_reuse" in tp
        or "reused_shards" in tp
    ):
        expected[f"{tier_lbl}_cache_legacy"] = bool(tp.get("cache_legacy", False))
        if "cache_mixed_reuse" in tp or tp.get("cache_mixed_reuse") is True:
            expected[f"{tier_lbl}_cache_mixed_reuse"] = bool(
                tp.get("cache_mixed_reuse", False)
            )
        if (
            "extraction_git_dirty" in tp
            or tp.get("cache_legacy") is True
            or tp.get("cache_mixed_reuse") is True
        ):
            expected[f"{tier_lbl}_extraction_git_dirty"] = tp.get("extraction_git_dirty")
        if "reused_shards_summary" in tp:
            expected[f"{tier_lbl}_reused_shards_summary"] = tp.get("reused_shards_summary")
        raw_sh = tp.get("reused_shards", [])
        expected[f"{tier_lbl}_reused_shards"] = (
            list(raw_sh) if isinstance(raw_sh, list) else raw_sh
        )

    if "reused_checkpoints" in tp or "reused_checkpoints_summary" in tp:
        if "reused_checkpoints_summary" in tp:
            expected[f"{tier_lbl}_reused_checkpoints_summary"] = tp.get(
                "reused_checkpoints_summary"
            )
        raw_ck = tp.get("reused_checkpoints", [])
        expected[f"{tier_lbl}_reused_checkpoints"] = (
            list(raw_ck) if isinstance(raw_ck, list) else raw_ck
        )
        if (
            "fresh_checkpoints_computed" in tp
            and f"{tier_lbl}_fresh_checkpoints_computed" not in expected
        ):
            expected[f"{tier_lbl}_fresh_checkpoints_computed"] = tp.get(
                "fresh_checkpoints_computed"
            )

    for ek, ev in sorted(expected.items()):
        if ek not in merged_prov:
            errors.append(
                f"ERR_MERGED_TIER_PROVENANCE_MISMATCH: {rel_owner}: missing merged key "
                f"{ek} (tier expected {ev!r})"
            )
        elif not _json_exact_equal(merged_prov[ek], ev):
            errors.append(
                f"ERR_MERGED_TIER_PROVENANCE_MISMATCH: {rel_owner}: "
                f"{ek}={merged_prov[ek]!r} != tier expected {ev!r}"
            )

    input_ref_keys = {
        f"{tier_lbl}_input_path",
        f"{tier_lbl}_input_bytes",
        f"{tier_lbl}_input_sha256",
        f"{tier_lbl}_bridge_input_path",
        f"{tier_lbl}_bridge_input_bytes",
        f"{tier_lbl}_bridge_input_sha256",
    }
    for mk in sorted(merged_prov.keys()):
        if mk.startswith(f"{tier_lbl}_") and mk not in input_ref_keys and mk not in expected:
            errors.append(
                f"ERR_MERGED_TIER_PROVENANCE_MISMATCH: {rel_owner}: unexpected merged key "
                f"{mk}={merged_prov[mk]!r} absent from {tier_lbl} tier provenance"
            )


def verify_v2_provenance(
    root: Path,
    stats_out: Optional[Dict[str, Any]] = None,
    binding_sources: Tuple[str, ...] = ("history", "proof"),
    require_proof_bundle: bool = False,
) -> List[str]:
    """Verify every ``results/v2/*.json`` has valid cryptographic provenance, ``is_dry_run is False``,
    clean tree / commit-to-script SHA-256 bindings, and an entry in
    ``results/v2/provenance/manifest.json``.

    The manifest must also list every file under ``results/v2/tiers/`` and
    ``results/v2/provenance/`` (not itself, and not the proof files under
    ``provenance/history/``, which :func:`verify_provenance_history` checks). Every file it
    lists must be there with the recorded size and SHA-256.

    Each commit binding is checked against git history when the commit is in the clone and
    against the committed git-object proofs otherwise (see :class:`CommitBindingResolver`); a
    missing ``.git`` never skips the check. ``stats_out["bindings"]`` receives the state of
    every binding looked at.

    ``binding_sources=("proof",)`` runs no git command: bindings are settled by the proof
    files only, and the check that tier inputs are tracked files (``ERR_UNTRACKED_TIER_INPUT``,
    which needs ``git ls-files``) is left to the gates. A binding that no proof row covers is
    then ``ERR_PROVENANCE_PROOF_MISSING``.

    ``require_proof_bundle=True`` is what gates 9 and 10 and the manifest check pass. In a
    checkout with ``.git``, every binding that git history settled must then also be settled
    by the committed proof files alone, with the same script
    (:func:`verify_proof_bundle_covers`), so a missing or
    incomplete ``results/v2/provenance/history/`` fails in the clone where the release is
    prepared and not only in an export of it. ``stats_out["proof_bundle"]`` receives the
    counts of that second pass when it ran. Without ``.git`` every binding is settled by the
    proof files in the first place.

    With that flag, and with ``binding_sources=("proof",)``, every row of ``ledger.json`` must
    also belong to a results file (:func:`unused_ledger_row_errors`). A caller that sets
    neither may run after a merge and before the proof files have been exported again, when
    rows for the earlier commits are still there.
    """
    errors: List[str] = []
    if stats_out is not None:
        stats_out["bindings"] = {}
        stats_out.pop("proof_bundle", None)
    res_dir = root / "results"
    if res_dir.is_symlink():
        return ["ERR_SYMLINKED_DIR: results"]
    v2_dir = res_dir / "v2"
    if v2_dir.is_symlink():
        return ["ERR_SYMLINKED_DIR: results/v2"]
    if not v2_dir.is_dir():
        has_flat = res_dir.is_dir() and any(p.suffix == ".json" for p in res_dir.iterdir() if p.is_file())
        if has_flat:
            return []
        return ["ERR_MISSING_V2_RESULTS: results/v2 directory not found"]

    tiers_dir = v2_dir / "tiers"
    if tiers_dir.is_symlink():
        return ["ERR_SYMLINKED_DIR: results/v2/tiers"]

    json_files = sorted(
        p for p in v2_dir.iterdir() if (p.is_file() or p.is_symlink()) and p.suffix.lower() == ".json"
    )
    if not json_files:
        return ["ERR_EMPTY_V2_RESULTS: results/v2 contains no .json artifacts"]

    has_git = (root / ".git").exists()
    # With binding_sources=("proof",) the caller asked for a check that runs no git command at
    # all (tools/provenance_proof.py --check), so the tracked-file question is not put to git.
    tracked_tiers = _git_tracked_tiers(root) if has_git and "history" in binding_sources else None
    require_script_exists = (root / "experiments" / "v2").is_dir()
    required_tier_inputs: Set[str] = set()
    parsed_tier_commits: Dict[str, Set[str]] = {"local": set(), "frontier": set()}
    merged_commits: Set[str] = set()
    merged_dataset_hashes: Dict[str, str] = {}

    errors.extend(verify_provenance_history(root))
    if has_git and "history" in binding_sources:
        errors.extend(verify_capability_rows_against_git(root))
    proof_only = "history" not in binding_sources
    resolver = CommitBindingResolver(
        root,
        sources=binding_sources,
        tool_root=root if require_proof_bundle or proof_only else None,
    )
    # the first results file that names each binding, for the messages of the second pass
    binding_owners: Dict[Tuple[str, str, str], str] = {}

    def _bind_script(rel_owner: str, commit: str, rel_path: str, recorded_sha: str, field: str, lbl: str = "") -> bool:
        """Check one (commit, script path, sha256) binding. False when no source holds the commit."""
        binding_owners.setdefault(("script", commit, rel_path), rel_owner)
        status, got_sha, detail = resolver.script(commit, rel_path)
        if status == "missing":
            if proof_only:
                errors.append(_proof_missing_error_msg(rel_owner, commit, rel_path, history_settles=False))
            else:
                errors.append(_missing_commit_error_msg(rel_owner, commit, rel_path))
            return False
        if status == "proof-invalid":
            errors.append(f"ERR_PROVENANCE_PROOF_INVALID: {rel_owner}: {detail}")
            return False
        pre = f"{lbl} " if lbl else ""
        if status == "show-failed":
            errors.append(
                f"ERR_PROVENANCE_COMMIT_SCRIPT_MISMATCH: {rel_owner}: "
                f"{pre}git show {commit}:{rel_path} failed ({detail})"
            )
        elif got_sha != recorded_sha:
            errors.append(
                f"ERR_PROVENANCE_COMMIT_SCRIPT_MISMATCH: {rel_owner}: "
                f"{pre}{detail} {commit}:{rel_path} sha256={got_sha} != {field}={recorded_sha}"
            )
        return True

    def _commit_capabilities(rel_owner: str, commit: str) -> Optional[Tuple[bool, bool]]:
        """Whether the provenance module at ``commit`` measured git_dirty / rosetta_translated."""
        binding_owners.setdefault(("capability", commit, PROVENANCE_CAPABILITY_PATH), rel_owner)
        status, flags, detail = resolver.capabilities(commit)
        if status == "missing":
            if proof_only:
                errors.append(
                    _proof_missing_error_msg(rel_owner, commit, PROVENANCE_CAPABILITY_PATH, history_settles=False)
                )
            else:
                errors.append(_missing_commit_error_msg(rel_owner, commit, PROVENANCE_CAPABILITY_PATH))
            return None
        if status == "unreadable":
            errors.append(
                _unreadable_commit_file_error_msg(rel_owner, commit, PROVENANCE_CAPABILITY_PATH, detail)
            )
            return None
        if status == "proof-invalid":
            errors.append(f"ERR_PROVENANCE_PROOF_INVALID: {rel_owner}: {detail}")
            return None
        return flags

    def _verify_merge_input_ref(
        prov_blk: Dict[str, Any], rel_owner: str, prefix: str
    ) -> Optional[Dict[str, Any]]:
        in_path_raw = prov_blk.get(f"{prefix}_input_path")
        in_bytes_raw = prov_blk.get(f"{prefix}_input_bytes")
        in_sha_raw = prov_blk.get(f"{prefix}_input_sha256")
        if (
            not isinstance(in_path_raw, str)
            or not in_path_raw.strip()
            or not isinstance(in_bytes_raw, int)
            or isinstance(in_bytes_raw, bool)
            or in_bytes_raw < 0
            or not isinstance(in_sha_raw, str)
            or not SHA256_HEX_RE.match(in_sha_raw)
        ):
            errors.append(
                f"ERR_MERGE_INPUT_DIGEST_MISMATCH: {rel_owner}: missing or invalid "
                f"{prefix}_input_{{path,bytes,sha256}}"
            )
            return None
        in_rel = Path(in_path_raw)
        if in_rel.is_absolute() or ".." in in_rel.parts:
            errors.append(
                f"ERR_MERGE_INPUT_DIGEST_MISMATCH: {rel_owner}: unsafe {prefix}_input_path={in_path_raw!r}"
            )
            return None
        if not is_valid_tier_input_rel_path(in_rel):
            errors.append(
                f"ERR_INVALID_TIER_INPUT_PATH: {rel_owner}: {prefix}_input_path={in_path_raw!r} "
                "must be directly under results/v2/tiers/*.json"
            )
            return None
        if tracked_tiers is not None and in_rel.as_posix() not in tracked_tiers:
            errors.append(
                f"ERR_UNTRACKED_TIER_INPUT: {rel_owner}: {prefix}_input_path={in_path_raw!r} "
                "is not tracked by git"
            )
            return None
        cur_p = root
        for part in in_rel.parts:
            cur_p = cur_p / part
            if cur_p.is_symlink():
                errors.append(f"ERR_SYMLINKED_FILE: {in_path_raw}")
                return None
        if not cur_p.is_file():
            errors.append(
                f"ERR_MERGE_INPUT_DIGEST_MISMATCH: {rel_owner}: missing tier input {in_path_raw}"
            )
            return None
        raw_in = cur_p.read_bytes()
        if len(raw_in) != in_bytes_raw or hashlib.sha256(raw_in).hexdigest() != in_sha_raw:
            errors.append(
                f"ERR_MERGE_INPUT_DIGEST_MISMATCH: {rel_owner}: {in_path_raw} digest or byte count mismatch"
            )
            return None
        required_tier_inputs.add(in_rel.as_posix())
        try:
            parsed_tier = json.loads(raw_in.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(
                f"ERR_MERGED_TIER_PROVENANCE_MISMATCH: {rel_owner}: "
                f"tier input {in_path_raw} invalid JSON ({exc})"
            )
            return None
        if not isinstance(parsed_tier, dict):
            errors.append(
                f"ERR_MERGED_TIER_PROVENANCE_MISMATCH: {rel_owner}: "
                f"tier input {in_path_raw} top-level JSON is not a dict"
            )
            return None
        tier_bucket = "local" if prefix.startswith("local") else "frontier"
        tier_prov = parsed_tier.get("provenance")
        if isinstance(tier_prov, dict):
            eff_commit = tier_prov.get("git_commit")
            if eff_commit is None:
                eff_commit = tier_prov.get("summary_recomputed_git_commit")
            if isinstance(eff_commit, str) and GIT_HEX_RE.match(eff_commit):
                parsed_tier_commits[tier_bucket].add(eff_commit)
        return parsed_tier
    for jf in json_files:
        rel_j = _rel(jf, root)
        if jf.is_symlink():
            errors.append(f"ERR_SYMLINKED_FILE: {rel_j}")
            continue
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"ERR_INVALID_JSON: {rel_j}: {exc}")
            continue
        if not isinstance(payload, dict):
            errors.append(f"ERR_MISSING_PROVENANCE: {rel_j}: top-level JSON is not a dict")
            continue
        prov = payload.get("provenance")
        if not isinstance(prov, dict):
            errors.append(f"ERR_MISSING_PROVENANCE: {rel_j}: missing provenance dict")
            continue
        if prov.get("is_dry_run") is not False:
            errors.append(
                f"ERR_DRY_RUN_ARTIFACT: {rel_j}: provenance.is_dry_run={prov.get('is_dry_run')!r} != False"
            )
        if "rosetta_translated" in prov and prov.get("rosetta_translated") is not False:
            errors.append(
                f"ERR_ROSETTA_EMULATION_PROVENANCE: {rel_j}: "
                f"provenance.rosetta_translated={prov.get('rosetta_translated')!r}"
            )
        hw = prov.get("hardware")
        if isinstance(hw, dict) and "rosetta_translated" in hw and hw.get("rosetta_translated") is not False:
            errors.append(
                f"ERR_ROSETTA_EMULATION_PROVENANCE: {rel_j}: "
                f"hardware.rosetta_translated={hw.get('rosetta_translated')!r}"
            )

        sp_raw = prov.get("script_path")
        sp_ok = False
        sp_path: Optional[Path] = None
        if not isinstance(sp_raw, str) or not sp_raw.strip():
            errors.append(f"ERR_INVALID_PROVENANCE_SCRIPT_PATH: {rel_j}: missing script_path")
        else:
            sp_rel = Path(sp_raw)
            if sp_rel.is_absolute() or ".." in sp_rel.parts:
                errors.append(f"ERR_INVALID_PROVENANCE_SCRIPT_PATH: {rel_j}: unsafe {sp_raw!r}")
            else:
                sp_ok = True
                sp_path = root / sp_rel
                if sp_path.is_symlink():
                    errors.append(f"ERR_SYMLINKED_FILE: {sp_raw}")
                elif require_script_exists and not sp_path.is_file():
                    errors.append(f"ERR_INVALID_PROVENANCE_SCRIPT_PATH: {rel_j}: missing {sp_raw}")

        top_is_legacy = prov.get("provenance_legacy") is True
        top_is_mixed = prov.get("provenance_mixed_reuse") is True
        if (top_is_legacy or top_is_mixed) and prov.get("git_commit") is None:
            marker_lbl = "provenance_legacy" if top_is_legacy else "provenance_mixed_reuse"
            if (
                prov.get("script_sha256") is not None
                or prov.get("git_dirty") is not None
            ):
                errors.append(
                    f"ERR_INVALID_LEGACY_PROVENANCE: {rel_j}: {marker_lbl}=True with null git_commit "
                    "requires null script_sha256 and git_dirty"
                )
            if not _valid_reused_entries_with_mtime(prov.get("reused_checkpoints")):
                errors.append(
                    f"ERR_INVALID_LEGACY_PROVENANCE: {rel_j}: {marker_lbl}=True requires "
                    "non-empty reused_checkpoints with ISO-8601 mtime_utc"
                )
            rec_dirty = prov.get("summary_recomputed_git_dirty")
            if rec_dirty is not False:
                errors.append(
                    f"ERR_DIRTY_PROVENANCE_TREE: {rel_j}: "
                    f"provenance.summary_recomputed_git_dirty={rec_dirty!r} != False"
                )
            rec_commit = prov.get("summary_recomputed_git_commit")
            rec_sha = prov.get("summary_recomputed_script_sha256")
            rc_ok = isinstance(rec_commit, str) and bool(GIT_HEX_RE.match(rec_commit))
            rs_ok = isinstance(rec_sha, str) and bool(SHA256_HEX_RE.match(rec_sha))
            if not rc_ok:
                errors.append(
                    f"ERR_INVALID_PROVENANCE_COMMIT: {rel_j}: summary_recomputed_git_commit={rec_commit!r}"
                )
            if not rs_ok:
                errors.append(
                    f"ERR_INVALID_PROVENANCE_SCRIPT_SHA: {rel_j}: summary_recomputed_script_sha256={rec_sha!r}"
                )
            elif sp_path is not None and sp_path.is_file() and not sp_path.is_symlink():
                actual_sha = hashlib.sha256(sp_path.read_bytes()).hexdigest()
                if actual_sha != rec_sha:
                    errors.append(
                        f"ERR_INVALID_PROVENANCE_SCRIPT_SHA: {rel_j}: expected {actual_sha}, got {rec_sha}"
                    )
            if rc_ok and rs_ok and sp_ok:
                assert isinstance(rec_commit, str) and isinstance(sp_raw, str) and isinstance(rec_sha, str)
                _bind_script(rel_j, rec_commit, sp_raw, rec_sha, "summary_recomputed_script_sha256")
        elif top_is_mixed and prov.get("git_commit") is not None:
            errors.append(
                f"ERR_INVALID_LEGACY_PROVENANCE: {rel_j}: provenance_mixed_reuse=True requires "
                "null git_commit, script_sha256, and git_dirty"
            )
        elif top_is_legacy and prov.get("git_commit") is not None:
            if prov.get("git_dirty") is not None:
                errors.append(
                    f"ERR_INVALID_LEGACY_PROVENANCE: {rel_j}: provenance_legacy=True "
                    f"requires git_dirty=None, got {prov.get('git_dirty')!r}"
                )
            git_commit = prov.get("git_commit")
            script_sha = prov.get("script_sha256")
            commit_ok = isinstance(git_commit, str) and bool(GIT_HEX_RE.match(git_commit))
            sha_ok = isinstance(script_sha, str) and bool(SHA256_HEX_RE.match(script_sha))
            if not commit_ok:
                errors.append(f"ERR_INVALID_PROVENANCE_COMMIT: {rel_j}: git_commit={git_commit!r}")
            if not sha_ok:
                errors.append(f"ERR_INVALID_PROVENANCE_SCRIPT_SHA: {rel_j}: script_sha256={script_sha!r}")
            if commit_ok and sha_ok and sp_ok:
                assert isinstance(git_commit, str) and isinstance(sp_raw, str) and isinstance(script_sha, str)
                top_caps = (
                    _commit_capabilities(rel_j, git_commit)
                    if _bind_script(rel_j, git_commit, sp_raw, script_sha, "script_sha256")
                    else None
                )
                if top_caps is not None:
                    has_d_cap, has_r_cap = top_caps
                    if has_d_cap:
                        errors.append(
                            f"ERR_UNJUSTIFIED_LEGACY_MARKER: {rel_j}: commit {git_commit} "
                            "already measures git_dirty; cannot set provenance_legacy=True"
                        )
                    if not has_r_cap and (
                        "rosetta_translated" in prov
                        or (isinstance(hw, dict) and "rosetta_translated" in hw)
                    ):
                        errors.append(
                            f"ERR_PROVENANCE_UNMEASURED_FIELD_FABRICATED: {rel_j}: "
                            f"git_commit {git_commit} predates rosetta_translated measurement"
                        )
        else:
            if prov.get("git_dirty") is not False:
                errors.append(
                    f"ERR_DIRTY_PROVENANCE_TREE: {rel_j}: provenance.git_dirty={prov.get('git_dirty')!r} != False"
                )
            git_commit = prov.get("git_commit")
            commit_ok = isinstance(git_commit, str) and bool(GIT_HEX_RE.match(git_commit))
            if not commit_ok:
                errors.append(f"ERR_INVALID_PROVENANCE_COMMIT: {rel_j}: git_commit={git_commit!r}")
            script_sha = prov.get("script_sha256")
            sha_ok = isinstance(script_sha, str) and bool(SHA256_HEX_RE.match(script_sha))
            if not sha_ok:
                errors.append(f"ERR_INVALID_PROVENANCE_SCRIPT_SHA: {rel_j}: script_sha256={script_sha!r}")
            elif sp_path is not None and sp_path.is_file() and not sp_path.is_symlink():
                actual_sha = hashlib.sha256(sp_path.read_bytes()).hexdigest()
                if actual_sha != script_sha:
                    errors.append(
                        f"ERR_INVALID_PROVENANCE_SCRIPT_SHA: {rel_j}: "
                        f"expected {actual_sha}, got {script_sha}"
                    )

            if commit_ok and sha_ok and sp_ok:
                assert isinstance(git_commit, str) and isinstance(sp_raw, str) and isinstance(script_sha, str)
                if _bind_script(rel_j, git_commit, sp_raw, script_sha, "script_sha256") and sp_raw.startswith(
                    "experiments/v2/"
                ):
                    top_caps = _commit_capabilities(rel_j, git_commit)
                    if top_caps is not None:
                        has_d_cap, has_r_cap = top_caps
                        if not has_d_cap:
                            errors.append(
                                f"ERR_PROVENANCE_UNMEASURED_FIELD_FABRICATED: {rel_j}: "
                                f"git_commit {git_commit} predates git_dirty measurement"
                            )
                        if not has_r_cap and (
                            "rosetta_translated" in prov
                            or (isinstance(hw, dict) and "rosetta_translated" in hw)
                        ):
                            errors.append(
                                f"ERR_PROVENANCE_UNMEASURED_FIELD_FABRICATED: {rel_j}: "
                                f"git_commit {git_commit} predates rosetta_translated measurement"
                            )

        if prov.get("cache_legacy") is True or prov.get("cache_mixed_reuse") is True:
            if prov.get("extraction_git_dirty") is False or not _valid_reused_entries_with_mtime(
                prov.get("reused_shards")
            ):
                errors.append(
                    f"ERR_INVALID_LEGACY_PROVENANCE: {rel_j}: cache_legacy/cache_mixed_reuse requires "
                    "non-false extraction_git_dirty and non-empty reused_shards with mtime_utc"
                )
            elif prov.get("cache_legacy") is True and prov.get("cache_mixed_reuse") is not True:
                if prov.get("extraction_git_dirty") is not None:
                    errors.append(
                        f"ERR_INVALID_LEGACY_PROVENANCE: {rel_j}: cache_legacy=True without mixed reuse "
                        "requires extraction_git_dirty=None"
                    )

        top_ckpts = prov.get("reused_checkpoints")
        if isinstance(top_ckpts, list) and any(_is_tainted_reused_entry(e) for e in top_ckpts):
            if not (
                (top_is_legacy or top_is_mixed)
                and prov.get("git_commit") is None
                and prov.get("git_dirty") is None
            ):
                errors.append(
                    f"ERR_TAINTED_CHECKPOINT_REUSE_UNMARKED: {rel_j}: reused_checkpoints contains "
                    "tainted entry without null-commit provenance_legacy/provenance_mixed_reuse"
                )
        top_shards = prov.get("reused_shards")
        if isinstance(top_shards, list) and any(_is_tainted_reused_entry(e) for e in top_shards):
            if not (
                (prov.get("cache_legacy") is True or prov.get("cache_mixed_reuse") is True)
                and prov.get("extraction_git_dirty") is not False
            ):
                errors.append(
                    f"ERR_TAINTED_SHARD_REUSE_UNMARKED: {rel_j}: reused_shards contains "
                    "tainted entry without cache_legacy/cache_mixed_reuse and non-false extraction_git_dirty"
                )

        has_per_tier_keys = any(
            isinstance(k, str) and (k.startswith("local_") or k.startswith("frontier_"))
            for k in prov
        )
        is_merged_artifact = (
            jf.name in MERGED_V2_ARTIFACT_NAMES
            or has_per_tier_keys
            or prov.get("tier") == "merged"
            or payload.get("tier") == "merged"
        )
        if is_merged_artifact:
            mc_top = prov.get("git_commit")
            if isinstance(mc_top, str) and GIT_HEX_RE.match(mc_top):
                merged_commits.add(mc_top)
            ds_m = prov.get("dataset_hashes")
            if isinstance(ds_m, dict):
                for dk, dv in ds_m.items():
                    if isinstance(dk, str) and isinstance(dv, str):
                        merged_dataset_hashes[dk] = dv
            if prov.get("tier") != "merged" or payload.get("tier") != "merged":
                errors.append(
                    f"ERR_INVALID_MERGED_TIER_LABEL: {rel_j}: merged artifact requires both "
                    f"provenance.tier=='merged' and top-level tier=='merged', got "
                    f"provenance.tier={prov.get('tier')!r}, tier={payload.get('tier')!r}"
                )
            loc_tier_doc = _verify_merge_input_ref(prov, rel_j, "local")
            frt_tier_doc = _verify_merge_input_ref(prov, rel_j, "frontier")
            if loc_tier_doc is not None:
                _verify_merged_tier_provenance_parity(prov, loc_tier_doc, "local", rel_j, errors)
            if frt_tier_doc is not None:
                _verify_merged_tier_provenance_parity(prov, frt_tier_doc, "frontier", rel_j, errors)
            has_bridge_refs = any(
                k.startswith("local_bridge_input_") or k.startswith("frontier_bridge_input_")
                for k in prov
            )
            if jf.name == "v2_bridge_fixture.json" or has_bridge_refs:
                loc_br_doc = _verify_merge_input_ref(prov, rel_j, "local_bridge")
                frt_br_doc = _verify_merge_input_ref(prov, rel_j, "frontier_bridge")
                if loc_br_doc is not None:
                    _verify_merged_tier_provenance_parity(prov, loc_br_doc, "local", rel_j, errors)
                if frt_br_doc is not None:
                    _verify_merged_tier_provenance_parity(
                        prov, frt_br_doc, "frontier", rel_j, errors
                    )

            for tier_lbl in ("local", "frontier"):
                is_leg = prov.get(f"{tier_lbl}_provenance_legacy") is True
                is_mix = prov.get(f"{tier_lbl}_provenance_mixed_reuse") is True
                t_dirty = prov.get(f"{tier_lbl}_git_dirty")
                t_commit = prov.get(f"{tier_lbl}_git_commit")
                t_sha = prov.get(f"{tier_lbl}_script_sha256")
                t_hw = prov.get(f"{tier_lbl}_hardware")

                if (is_leg or is_mix) and t_commit is None:
                    t_marker = (
                        f"{tier_lbl}_provenance_legacy"
                        if is_leg
                        else f"{tier_lbl}_provenance_mixed_reuse"
                    )
                    if t_dirty is not None or t_sha is not None:
                        errors.append(
                            f"ERR_INVALID_LEGACY_PROVENANCE: {rel_j}: {t_marker}=True "
                            f"with null commit requires null {tier_lbl}_git_dirty and {tier_lbl}_script_sha256"
                        )
                    if not _valid_reused_entries_with_mtime(prov.get(f"{tier_lbl}_reused_checkpoints")):
                        errors.append(
                            f"ERR_INVALID_LEGACY_PROVENANCE: {rel_j}: {tier_lbl}_reused_checkpoints "
                            "must be non-empty with ISO-8601 mtime_utc"
                        )
                    t_rec_commit = prov.get(f"{tier_lbl}_summary_recomputed_git_commit")
                    if t_rec_commit is not None:
                        t_rec_dirty = prov.get(f"{tier_lbl}_summary_recomputed_git_dirty")
                        t_rec_sha = prov.get(f"{tier_lbl}_summary_recomputed_script_sha256")
                        if t_rec_dirty is not None and t_rec_dirty is not False:
                            errors.append(
                                f"ERR_DIRTY_PROVENANCE_TREE: {rel_j}: "
                                f"{tier_lbl}_summary_recomputed_git_dirty={t_rec_dirty!r} != False"
                            )
                        trc_ok = isinstance(t_rec_commit, str) and bool(GIT_HEX_RE.match(t_rec_commit))
                        if not trc_ok:
                            errors.append(
                                f"ERR_INVALID_PROVENANCE_COMMIT: {rel_j}: "
                                f"{tier_lbl}_summary_recomputed_git_commit={t_rec_commit!r}"
                            )
                        if t_rec_sha is not None:
                            trs_ok = isinstance(t_rec_sha, str) and bool(SHA256_HEX_RE.match(t_rec_sha))
                            if not trs_ok:
                                errors.append(
                                    f"ERR_INVALID_PROVENANCE_SCRIPT_SHA: {rel_j}: "
                                    f"{tier_lbl}_summary_recomputed_script_sha256={t_rec_sha!r}"
                                )
                            elif trc_ok and sp_ok:
                                assert isinstance(t_rec_commit, str) and isinstance(sp_raw, str)
                                assert isinstance(t_rec_sha, str)
                                _bind_script(
                                    rel_j,
                                    t_rec_commit,
                                    sp_raw,
                                    t_rec_sha,
                                    f"{tier_lbl}_summary_recomputed_script_sha256",
                                )
                elif is_mix and t_commit is not None:
                    errors.append(
                        f"ERR_INVALID_LEGACY_PROVENANCE: {rel_j}: {tier_lbl}_provenance_mixed_reuse=True "
                        f"requires null {tier_lbl}_git_commit, {tier_lbl}_script_sha256, and {tier_lbl}_git_dirty"
                    )
                elif is_leg and t_commit is not None:
                    if t_dirty is not None:
                        errors.append(
                            f"ERR_INVALID_LEGACY_PROVENANCE: {rel_j}: {tier_lbl}_provenance_legacy=True "
                            f"requires {tier_lbl}_git_dirty=None, got {t_dirty!r}"
                        )
                    tc_ok = isinstance(t_commit, str) and bool(GIT_HEX_RE.match(t_commit))
                    ts_ok = isinstance(t_sha, str) and bool(SHA256_HEX_RE.match(t_sha))
                    if not tc_ok:
                        errors.append(
                            f"ERR_INVALID_PROVENANCE_COMMIT: {rel_j}: {tier_lbl}_git_commit={t_commit!r}"
                        )
                    if not ts_ok:
                        errors.append(
                            f"ERR_INVALID_PROVENANCE_SCRIPT_SHA: {rel_j}: {tier_lbl}_script_sha256={t_sha!r}"
                        )
                    if tc_ok and ts_ok and sp_ok:
                        assert isinstance(t_commit, str) and isinstance(sp_raw, str) and isinstance(t_sha, str)
                        t_caps = (
                            _commit_capabilities(rel_j, t_commit)
                            if _bind_script(rel_j, t_commit, sp_raw, t_sha, f"{tier_lbl}_script_sha256", tier_lbl)
                            else None
                        )
                        if t_caps is not None:
                            has_dirty_cap, has_rosetta_cap = t_caps
                            if has_dirty_cap:
                                errors.append(
                                    f"ERR_UNJUSTIFIED_LEGACY_MARKER: {rel_j}: commit {t_commit} "
                                    f"already measures git_dirty; cannot set provenance_legacy=True ({tier_lbl})"
                                )
                            if isinstance(t_hw, dict) and "rosetta_translated" in t_hw:
                                if not has_rosetta_cap:
                                    errors.append(
                                        f"ERR_PROVENANCE_UNMEASURED_FIELD_FABRICATED: {rel_j}: "
                                        f"{tier_lbl}_git_commit {t_commit} predates rosetta_translated measurement"
                                    )
                                elif t_hw.get("rosetta_translated") is not False:
                                    errors.append(
                                        f"ERR_ROSETTA_EMULATION_PROVENANCE: {rel_j}: "
                                        f"{tier_lbl}_hardware.rosetta_translated={t_hw.get('rosetta_translated')!r}"
                                    )
                else:
                    if t_dirty is not False:
                        errors.append(
                            f"ERR_DIRTY_PROVENANCE_TREE: {rel_j}: "
                            f"provenance.{tier_lbl}_git_dirty={t_dirty!r} != False"
                        )
                    tc_ok = isinstance(t_commit, str) and bool(GIT_HEX_RE.match(t_commit))
                    ts_ok = isinstance(t_sha, str) and bool(SHA256_HEX_RE.match(t_sha))
                    if not tc_ok:
                        errors.append(
                            f"ERR_INVALID_PROVENANCE_COMMIT: {rel_j}: {tier_lbl}_git_commit={t_commit!r}"
                        )
                    if not ts_ok:
                        errors.append(
                            f"ERR_INVALID_PROVENANCE_SCRIPT_SHA: {rel_j}: {tier_lbl}_script_sha256={t_sha!r}"
                        )
                    if tc_ok and ts_ok and sp_ok:
                        assert isinstance(t_commit, str) and isinstance(sp_raw, str) and isinstance(t_sha, str)
                        t_caps = (
                            _commit_capabilities(rel_j, t_commit)
                            if _bind_script(rel_j, t_commit, sp_raw, t_sha, f"{tier_lbl}_script_sha256", tier_lbl)
                            else None
                        )
                        if t_caps is not None:
                            has_dirty_cap, has_rosetta_cap = t_caps
                            if not has_dirty_cap:
                                errors.append(
                                    f"ERR_PROVENANCE_UNMEASURED_FIELD_FABRICATED: {rel_j}: "
                                    f"{tier_lbl}_git_commit {t_commit} predates git_dirty measurement"
                                )
                            if isinstance(t_hw, dict) and "rosetta_translated" in t_hw:
                                if not has_rosetta_cap:
                                    errors.append(
                                        f"ERR_PROVENANCE_UNMEASURED_FIELD_FABRICATED: {rel_j}: "
                                        f"{tier_lbl}_git_commit {t_commit} predates rosetta_translated measurement"
                                    )
                                elif t_hw.get("rosetta_translated") is not False:
                                    errors.append(
                                        f"ERR_ROSETTA_EMULATION_PROVENANCE: {rel_j}: "
                                        f"{tier_lbl}_hardware.rosetta_translated={t_hw.get('rosetta_translated')!r}"
                                    )

                t_cache_leg = prov.get(f"{tier_lbl}_cache_legacy") is True
                t_cache_mix = prov.get(f"{tier_lbl}_cache_mixed_reuse") is True
                if t_cache_leg or t_cache_mix:
                    if prov.get(f"{tier_lbl}_extraction_git_dirty") is False or not _valid_reused_entries_with_mtime(
                        prov.get(f"{tier_lbl}_reused_shards")
                    ):
                        errors.append(
                            f"ERR_INVALID_LEGACY_PROVENANCE: {rel_j}: {tier_lbl}_cache_legacy/{tier_lbl}_cache_mixed_reuse "
                            f"requires non-false {tier_lbl}_extraction_git_dirty and non-empty {tier_lbl}_reused_shards with mtime_utc"
                        )
                    elif t_cache_leg and not t_cache_mix:
                        if prov.get(f"{tier_lbl}_extraction_git_dirty") is not None:
                            errors.append(
                                f"ERR_INVALID_LEGACY_PROVENANCE: {rel_j}: {tier_lbl}_cache_legacy=True without mixed reuse "
                                f"requires null {tier_lbl}_extraction_git_dirty"
                            )

                t_ckpts = prov.get(f"{tier_lbl}_reused_checkpoints")
                if isinstance(t_ckpts, list) and any(_is_tainted_reused_entry(e) for e in t_ckpts):
                    if not (
                        (is_leg or is_mix)
                        and t_commit is None
                        and t_dirty is None
                    ):
                        errors.append(
                            f"ERR_TAINTED_CHECKPOINT_REUSE_UNMARKED: {rel_j}: {tier_lbl}_reused_checkpoints "
                            f"contains tainted entry without null-commit {tier_lbl}_provenance_legacy/{tier_lbl}_provenance_mixed_reuse"
                        )
                t_shards = prov.get(f"{tier_lbl}_reused_shards")
                if isinstance(t_shards, list) and any(_is_tainted_reused_entry(e) for e in t_shards):
                    if not (
                        (t_cache_leg or t_cache_mix)
                        and prov.get(f"{tier_lbl}_extraction_git_dirty") is not False
                    ):
                        errors.append(
                            f"ERR_TAINTED_SHARD_REUSE_UNMARKED: {rel_j}: {tier_lbl}_reused_shards "
                            f"contains tainted entry without {tier_lbl}_cache_legacy/{tier_lbl}_cache_mixed_reuse "
                            f"and non-false {tier_lbl}_extraction_git_dirty"
                        )

        _scan_payload_ci_hygiene(payload, rel_j, "", errors)

        d_hashes = prov.get("dataset_hashes")
        if not isinstance(d_hashes, dict) or not d_hashes:
            errors.append(f"ERR_INVALID_PROVENANCE_DATASET_HASHES: {rel_j}: empty or missing dataset_hashes")
        else:
            for dk, dv in d_hashes.items():
                if not isinstance(dk, str) or not dk.strip() or not isinstance(dv, str) or not SHA256_HEX_RE.match(dv):
                    errors.append(
                        f"ERR_INVALID_PROVENANCE_DATASET_HASHES: {rel_j}: invalid entry {dk!r}={dv!r}"
                    )

    manifest_path = v2_dir / "provenance" / "manifest.json"
    if manifest_path.is_symlink():
        errors.append("ERR_SYMLINKED_FILE: results/v2/provenance/manifest.json")
    elif manifest_path.is_file():
        try:
            man = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"ERR_INVALID_JSON: results/v2/provenance/manifest.json: {exc}")
            man = None
        else:
            if not isinstance(man, dict):
                errors.append("ERR_INVALID_MANIFEST: results/v2/provenance/manifest.json is not a JSON object")
        if isinstance(man, dict):
            arts = man.get("artifacts")
            if not isinstance(arts, dict) or not arts:
                errors.append("ERR_INVALID_MANIFEST: results/v2/provenance/manifest.json missing artifacts")
            else:
                for art_rel, art_meta in sorted(arts.items()):
                    if not isinstance(art_meta, dict):
                        errors.append(f"ERR_INVALID_MANIFEST: invalid metadata for {art_rel!r}")
                        continue
                    ap_rel = Path(art_rel)
                    if ap_rel.is_absolute() or ".." in ap_rel.parts:
                        errors.append(f"ERR_INVALID_MANIFEST: unsafe path {art_rel!r}")
                        continue
                    ap = root / ap_rel
                    if ap.is_symlink():
                        errors.append(f"ERR_SYMLINKED_FILE: {art_rel}")
                        continue
                    if ap.is_file():
                        raw_b = ap.read_bytes()
                        if (
                            len(raw_b) != art_meta.get("bytes")
                            or hashlib.sha256(raw_b).hexdigest() != art_meta.get("sha256")
                        ):
                            errors.append(f"ERR_MANIFEST_DIGEST_MISMATCH: {art_rel}")
                    else:
                        errors.append(f"ERR_MISSING_MANIFEST_ARTIFACT: {art_rel}")

                for jf in json_files:
                    rel_j = _rel(jf, root)
                    if jf.is_symlink():
                        continue
                    if rel_j not in arts:
                        errors.append(
                            f"ERR_UNMANIFESTED_V2_ARTIFACT: {rel_j} not listed in results/v2/provenance/manifest.json"
                        )
                for req_in in sorted(required_tier_inputs):
                    if req_in not in arts:
                        errors.append(
                            f"ERR_INVALID_MANIFEST: tier merge input {req_in} not listed in results/v2/provenance/manifest.json"
                        )
                for rel_side in _tier_and_provenance_files(v2_dir, root):
                    if rel_side not in arts and rel_side not in required_tier_inputs:
                        errors.append(
                            f"ERR_UNMANIFESTED_V2_ARTIFACT: {rel_side} not listed in results/v2/provenance/manifest.json"
                        )
            has_parsed_tiers = bool(parsed_tier_commits["local"] or parsed_tier_commits["frontier"])
            if has_parsed_tiers:
                if man.get("tier") != "merged":
                    errors.append(
                        f"ERR_INVALID_MANIFEST: results/v2/provenance/manifest.json: "
                        f"tier={man.get('tier')!r} != 'merged'"
                    )
                for tier_lbl in ("local", "frontier"):
                    key_name = f"{tier_lbl}_git_commit"
                    observed_commits = parsed_tier_commits[tier_lbl]
                    if not observed_commits:
                        continue
                    man_commit = man.get(key_name)
                    if len(observed_commits) == 1:
                        expected_commit = next(iter(observed_commits))
                        if not isinstance(man_commit, str) or man_commit != expected_commit:
                            errors.append(
                                f"ERR_MANIFEST_TIER_COMMIT_MISMATCH: results/v2/provenance/manifest.json: "
                                f"{key_name}={man_commit!r} != tier input commit {expected_commit!r}"
                            )
                    else:
                        if not isinstance(man_commit, str) or man_commit not in observed_commits:
                            errors.append(
                                f"ERR_MANIFEST_TIER_COMMIT_MISMATCH: results/v2/provenance/manifest.json: "
                                f"{key_name}={man_commit!r} not in tier input commits {sorted(observed_commits)!r}"
                            )
                if merged_commits:
                    man_top_commit = man.get("git_commit")
                    if not isinstance(man_top_commit, str) or man_top_commit not in merged_commits:
                        errors.append(
                            f"ERR_MANIFEST_COMMIT_MISMATCH: results/v2/provenance/manifest.json: "
                            f"git_commit={man_top_commit!r} not in merged artifact commits {sorted(merged_commits)!r}"
                        )
                if merged_dataset_hashes and (
                    "dataset_hashes" in man
                    or MERGED_V2_ARTIFACT_NAMES.issubset({jf.name for jf in json_files})
                ):
                    if man.get("dataset_hashes") != merged_dataset_hashes:
                        errors.append(
                            "ERR_MANIFEST_DATASET_HASHES_MISMATCH: results/v2/provenance/manifest.json: "
                            "dataset_hashes does not match merged artifact provenance.dataset_hashes"
                        )
    elif require_script_exists:
        errors.append("ERR_MISSING_REQUIRED_FILE: results/v2/provenance/manifest.json")

    if require_proof_bundle and has_git and "history" in binding_sources and "proof" in binding_sources:
        from_history = {
            key: (resolver.script(*key[1:]) if key[0] == "script" else resolver.capabilities(key[1]))[1]
            for key, state in sorted(resolver.bindings.items())
            if state == PROVENANCE_STATE_HISTORY
        }
        if from_history:
            bundle_errors, bundle_counts = verify_proof_bundle_covers(root, from_history, binding_owners)
            errors.extend(bundle_errors)
            if stats_out is not None:
                stats_out["proof_bundle"] = bundle_counts

    # Asked only when nothing else is wrong: after another error the bindings of a results file
    # may not have been read to the end, and a row that it needs would look unused.
    if not errors and "proof" in binding_sources and (require_proof_bundle or proof_only):
        errors.extend(unused_ledger_row_errors(root, list(resolver.bindings)))

    if stats_out is not None:
        stats_out["bindings"] = dict(resolver.bindings)
    return errors


def _load_stats_provenance_scanner(
    root: Path, default_root: Optional[Path] = None
) -> Tuple[Path, Any]:
    base_default = default_root if default_root is not None else DEFAULT_ROOT
    sp_path = root / "python" / "platonic" / "stats_and_provenance.py"
    if not sp_path.is_file():
        sp_path = base_default / "python" / "platonic" / "stats_and_provenance.py"
    if not sp_path.is_file() or sp_path.is_symlink():
        raise FileNotFoundError(f"ERR_MISSING_SCANNER: {sp_path}")
    mod = ModuleType("platonic_stats_and_provenance_gate")
    mod.__file__ = str(sp_path)
    exec(compile(sp_path.read_text(encoding="utf-8"), str(sp_path), "exec"), mod.__dict__)
    return sp_path, mod.scan_for_outcome_guards


def _find_python_ge_310(
    root: Path, default_root: Optional[Path] = None
) -> Optional[str]:
    base_default = default_root if default_root is not None else DEFAULT_ROOT
    candidates: List[str] = []
    for p in (
        root / ".venv" / "bin" / "python",
        base_default / ".venv" / "bin" / "python",
        Path("/opt/homebrew/bin/python3"),
    ):
        if p.is_file() and os.access(p, os.X_OK):
            candidates.append(str(p))
    for name in ("python3.14", "python3.13", "python3.12", "python3.11", "python3.10"):
        w = shutil.which(name)
        if w:
            candidates.append(w)
    for cand in candidates:
        probe = subprocess.run(
            [cand, "-I", "-B", "-c", "import sys; print(int(sys.version_info >= (3, 10)))"],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0 and probe.stdout.strip() == "1":
            return cand
    return None


def scan_experiments_outcome_guards(
    root: Path, default_root: Optional[Path] = None
) -> List[str]:
    """Run ``scan_for_outcome_guards`` across every script in ``experiments/v2/*.py``."""
    exp_v2 = root / "experiments" / "v2"
    if exp_v2.is_symlink():
        return ["ERR_SYMLINKED_DIR: experiments/v2"]
    if not exp_v2.is_dir():
        return []

    py_files = sorted(
        p for p in exp_v2.rglob("*.py") if p.is_file() or p.is_symlink()
    )
    if not py_files:
        return []

    try:
        sp_path, scanner_fn = _load_stats_provenance_scanner(root, default_root=default_root)
    except (FileNotFoundError, OSError) as exc:
        return [str(exc)]

    errors: List[str] = []
    py310_bin: Optional[str] = None
    for pf in py_files:
        rel_p = _rel(pf, root)
        if pf.is_symlink():
            errors.append(f"ERR_SYMLINKED_FILE: {rel_p}")
            continue
        try:
            findings = scanner_fn(pf)
        except SyntaxError as exc:
            if sys.version_info < (3, 10):
                if py310_bin is None:
                    py310_bin = _find_python_ge_310(root, default_root=default_root)
                if py310_bin is None:
                    errors.append(f"ERR_OUTCOME_GUARD_PARSE: {rel_p}: {exc}")
                    continue
                helper = (
                    "import json, pathlib, sys; from types import ModuleType; "
                    "sp = pathlib.Path(sys.argv[1]); target = pathlib.Path(sys.argv[2]); "
                    "m = ModuleType('sp'); m.__file__ = str(sp); "
                    "exec(compile(sp.read_text(encoding='utf-8'), str(sp), 'exec'), m.__dict__); "
                    "print(json.dumps(m.scan_for_outcome_guards(target)))"
                )
                sub = subprocess.run(
                    [py310_bin, "-I", "-B", "-c", helper, str(sp_path), str(pf)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if sub.returncode != 0:
                    errors.append(f"ERR_OUTCOME_GUARD_PARSE: {rel_p}: {sub.stderr.strip()}")
                    continue
                findings = json.loads(sub.stdout)
            else:
                errors.append(f"ERR_OUTCOME_GUARD_PARSE: {rel_p}: {exc}")
                continue
        for item in findings:
            errors.append(f"ERR_OUTCOME_GUARD: {rel_p}: {item}")
    return errors
