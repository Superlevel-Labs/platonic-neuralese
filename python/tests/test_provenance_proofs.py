"""Commit bindings without the original git history (see docs/PROVENANCE.md).

What is tested here:

* the pin gates (`tools/check_paper_pins.py`, `tools/check_report_pins.py`) and the manifest
  check (`tools/refresh_v2_manifest.py --check`) pass on an unmodified copy of the repository
  in three settings: with the original history, as one new root commit, and with no `.git`
  at all;
* in each of those settings all three fail when a recorded script hash is changed in the
  results files, when one byte of a shipped script snapshot, commit object or tree object is
  changed, when the ledger rows are put in another order, when the whole proof directory is
  moved away, when one ledger row is removed together with the files only it used, and when a
  row for a commit that no results file names is added together with files of its own;
* in a checkout with `.git` the three also settle, from the proof files alone, every binding
  that git history settled, and report a missing or uncovered proof with the error codes of
  `tools/provenance_proof.py --check`;
* a script binding can never be satisfied by an "attested" row, and a proof that does not
  verify is an error, not a fallback;
* a script that git shows under a commit id only because an object in `.git` was replaced or
  overwritten is refused, because the proof files hold the real one;
* the opt-in step that writes the proof objects into a git object store lets git answer for
  the historical commits, and a repository in that state is not taken for a clone with the
  original history, neither by the gates nor by these tests;
* a checkout whose git can show the provenance module at a commit compares the recorded
  flags, size and SHA-256 of that commit's capability row with git's own object;
* the hygiene walk leaves out directories that an ignore rule names and virtual environments
  only in a git working tree, and still reports bytecode everywhere else.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import zlib
from types import ModuleType
from typing import Any, Callable, Mapping

import pytest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
HISTORY_REL = "results/v2/provenance/history"
NEEDS_HISTORY_REASON = (
    "needs the original git history: this checkout does not hold the history of the commits "
    "named in results/v2/ (see docs/PROVENANCE.md)"
)
GATES = {
    "gate 9": "check_paper_pins.py",
    "gate 10": "check_report_pins.py",
}
# The three checks that must also find the committed proof files complete in a checkout with .git.
PROVENANCE_GATES = {**GATES, "manifest check": "refresh_v2_manifest.py"}
MISSING_PROOF = "ERR_PROVENANCE_PROOF_MISSING"
MISSING_COMMIT = "ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT"
INVALID_PROOF = "ERR_PROVENANCE_PROOF_INVALID"
_PRUNE_TOP = {".git", ".venv", ".lake", ".pytest_cache", ".superpowers"}
_PRUNE_REL = {
    ("runtime", "build"),
    ("runtime", "platonic_fastcert_rs", "target"),
    ("paper", "build"),
    ("experiments", "v2", ".cache"),
}


def _git_env() -> dict[str, str]:
    return {
        **os.environ,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "",
    }


def _load_source_module(mod_name: str, path: pathlib.Path) -> ModuleType:
    """Load a tool module from source without writing a `.pyc`."""
    assert path.is_file() and not path.is_symlink(), f"Invalid module path: {path}"
    mod = ModuleType(mod_name)
    mod.__file__ = str(path)
    tools_dir = str(path.parent)
    added = tools_dir not in sys.path
    if added:
        sys.path.insert(0, tools_dir)
    prev = sys.modules.get(mod_name)
    sys.modules[mod_name] = mod
    try:
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), mod.__dict__)
    finally:
        if prev is None:
            sys.modules.pop(mod_name, None)
        else:
            sys.modules[mod_name] = prev
        if added:
            sys.path.remove(tools_dir)
    return mod


def _shared(root: pathlib.Path = REPO_ROOT) -> ModuleType:
    return _load_source_module(
        f"_pin_hygiene_shared_proof_test_{abs(hash(str(root)))}", root / "tools" / "_pin_hygiene_shared.py"
    )


def _ledger_rows(root: pathlib.Path = REPO_ROOT) -> list[dict[str, Any]]:
    return json.loads((root / HISTORY_REL / "ledger.json").read_text(encoding="utf-8"))["bindings"]


def _holds_original_history(root: pathlib.Path = REPO_ROOT) -> bool:
    """Whether git at ``root`` has the history that the results files name.

    The commit objects alone are not that history. `tools/provenance_proof.py
    --write-git-objects` writes them, with the trees and the script blobs, into a repository
    that starts at a new root commit; it cannot write the parents of those commits or the
    versions of the provenance module whose content is withheld. So three things are asked of
    git here: each named commit exists, `git rev-list` can walk back from it, and
    `git cat-file -e <commit>:<path>` succeeds for every ledger row.
    """
    if not (root / ".git").exists():
        return False
    env = _git_env()

    def git_ok(*args: str) -> bool:
        return subprocess.run(["git", *args], cwd=str(root), env=env, capture_output=True, check=False).returncode == 0

    rows = _ledger_rows()
    for commit in sorted({row["commit"] for row in rows}):
        if not git_ok("cat-file", "-e", f"{commit}^{{commit}}") or not git_ok("rev-list", "--quiet", commit):
            return False
    return all(git_ok("cat-file", "-e", f"{row['commit']}:{row['path']}") for row in rows)


def _repository_files() -> list[str]:
    """Repo-relative paths of the files a release would hold (tracked files, or a pruned walk)."""
    if (REPO_ROOT / ".git").exists():
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=str(REPO_ROOT), env=_git_env(), capture_output=True, check=True
        ).stdout.decode("utf-8")
        return sorted(rel for rel in out.split("\0") if rel and (REPO_ROOT / rel).is_file())
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(REPO_ROOT):
        cur = pathlib.Path(dirpath)
        rel_parts = cur.relative_to(REPO_ROOT).parts
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d != "__pycache__"
            and not (not rel_parts and d in _PRUNE_TOP)
            and (*rel_parts, d) not in _PRUNE_REL
        )
        for fname in sorted(filenames):
            if fname == ".DS_Store" or fname.endswith((".pyc", ".pyo")):
                continue
            found.append((cur / fname).relative_to(REPO_ROOT).as_posix())
    return found


def _copy_repository_files(dst: pathlib.Path) -> None:
    for rel in _repository_files():
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, target)


_STAGED: dict[str, pathlib.Path] = {}


def _stage(flavour: str, tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """A private copy of the repository in one of the three settings."""
    if flavour in _STAGED:
        return _STAGED[flavour]
    dst = tmp_path_factory.mktemp(f"staged_{flavour}") / "repo"
    env = _git_env()
    if flavour == "full_history":
        if not _holds_original_history():
            pytest.skip(NEEDS_HISTORY_REASON)
        subprocess.run(["git", "clone", "-q", str(REPO_ROOT), str(dst)], env=env, check=True)
        _copy_repository_files(dst)  # the working tree's bytes, in case it is ahead of HEAD
    else:
        dst.mkdir()
        _copy_repository_files(dst)
        if flavour == "clean_root":
            subprocess.run(["git", "init", "-q"], cwd=str(dst), env=env, check=True)
            subprocess.run(["git", "add", "-A"], cwd=str(dst), env=env, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "one new root commit"], cwd=str(dst), env=env, check=True)
        else:
            assert flavour == "no_git" and not (dst / ".git").exists()
    _STAGED[flavour] = dst
    return dst


@pytest.fixture(scope="module", params=("full_history", "clean_root", "no_git"))
def staged(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple[str, pathlib.Path]:
    return request.param, _stage(request.param, tmp_path_factory)


def _run_tool(root: pathlib.Path, tool: str, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    """Run the copy's own tool, so the copy is judged by its own files only."""
    return subprocess.run(
        [sys.executable, "-I", "-B", str(root / "tools" / tool), *args],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _expected_status_fragment(flavour: str) -> str:
    rows = _ledger_rows()
    n_script = sum(1 for r in rows if r["kind"] == "script")
    n_cap = sum(1 for r in rows if r["kind"] == "capability")
    head = f"provenance: {n_script + n_cap} commit bindings ({n_script} script, {n_cap} capability); "
    if flavour == "full_history":
        return head + f"{n_script + n_cap} by git history, 0 by committed git-object proofs, 0 attested"
    return head + f"0 by git history, {n_script} by committed git-object proofs, {n_cap} attested"


SECOND_LINE_START = "provenance: the "


def _expected_second_line(flavour: str) -> str | None:
    """The line about the second pass over the proof files; None where no such pass runs."""
    if flavour != "full_history":
        return None
    rows = _ledger_rows()
    n_script = sum(1 for r in rows if r["kind"] == "script")
    n_cap = sum(1 for r in rows if r["kind"] == "capability")
    return (
        f"{SECOND_LINE_START}{n_script + n_cap} bindings read from git history were also checked against "
        f"the committed git-object proofs alone: {n_script} by proof, {n_cap} attested"
    )


# --------------------------------------------------------------------------------------
# Forgeries. Each returns the files it changed with their original bytes (None: the file is new).
# --------------------------------------------------------------------------------------


def _remember(path: pathlib.Path, undo: dict[pathlib.Path, bytes]) -> None:
    undo.setdefault(path, path.read_bytes())


def _put_back(undo: Mapping[pathlib.Path, bytes | None]) -> None:
    for path, original in undo.items():
        if original is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(original)
            continue
        path.unlink()
        for parent in path.parents:
            if any(parent.iterdir()):
                break
            parent.rmdir()


def _forge_recorded_script_hash(root: pathlib.Path) -> dict[pathlib.Path, bytes]:
    """Change one recorded script hash everywhere it appears and repair every digest that
    depends on it, so that the commit binding is the only thing left that can object."""
    undo: dict[pathlib.Path, bytes] = {}
    v2 = root / "results" / "v2"
    tier_path = v2 / "tiers" / "alignment_and_controls_frontier.json"
    old_sha = json.loads(tier_path.read_text(encoding="utf-8"))["provenance"]["script_sha256"]
    assert re.fullmatch(r"[0-9a-f]{64}", old_sha)
    new_sha = ("0" if old_sha[0] != "0" else "1") + old_sha[1:]
    json_files = sorted(p for p in v2.glob("*.json")) + sorted(p for p in (v2 / "tiers").glob("*.json"))
    for path in json_files:
        text = path.read_text(encoding="utf-8")
        if old_sha in text:
            _remember(path, undo)
            path.write_text(text.replace(old_sha, new_sha), encoding="utf-8")
    # merged artifacts record the digest of each tier input: bring those up to date
    for path in sorted(v2.glob("*.json")):
        text = path.read_text(encoding="utf-8")
        prov = json.loads(text).get("provenance", {})
        new_text = text
        for prefix in ("local", "frontier", "local_bridge", "frontier_bridge"):
            in_path = prov.get(f"{prefix}_input_path")
            in_sha = prov.get(f"{prefix}_input_sha256")
            if isinstance(in_path, str) and isinstance(in_sha, str):
                actual = hashlib.sha256((root / in_path).read_bytes()).hexdigest()
                if actual != in_sha:
                    new_text = new_text.replace(in_sha, actual)
        if new_text != text:
            _remember(path, undo)
            path.write_text(new_text, encoding="utf-8")
    manifest = v2 / "provenance" / "manifest.json"
    _remember(manifest, undo)
    proc = _run_tool(root, "refresh_v2_manifest.py", "--no-verify")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert undo, "the forgery changed nothing"
    return undo


def _swap_one_byte(path: pathlib.Path, offset: int) -> dict[pathlib.Path, bytes]:
    raw = path.read_bytes()
    assert 0 <= offset < len(raw)
    old = raw[offset : offset + 1]
    new = b"x" if old != b"x" else b"y"
    path.write_bytes(raw[:offset] + new + raw[offset + 1 :])
    return {path: raw}


def _forge_snapshot_byte(root: pathlib.Path) -> dict[pathlib.Path, bytes]:
    snap = sorted((root / HISTORY_REL / "snapshots").rglob("*.txt"))[0]
    return _swap_one_byte(snap, snap.stat().st_size // 2)


def _forge_commit_object_byte(root: pathlib.Path) -> dict[pathlib.Path, bytes]:
    commit_file = sorted((root / HISTORY_REL / "commits").glob("*.txt"))[0]
    # a byte of the message: the object still parses, only its hash changes
    return _swap_one_byte(commit_file, commit_file.stat().st_size - 2)


def _forge_tree_object_byte(root: pathlib.Path) -> dict[pathlib.Path, bytes]:
    tree_file = sorted((root / HISTORY_REL / "trees").glob("*.txt"))[0]
    raw = tree_file.read_bytes()
    # last hex digit of the first entry's object id: still canonical text, a different tree
    first_id = re.search(rb"[0-9a-f]{40}\t", raw)
    assert first_id is not None
    pos = first_id.end() - 2
    new_digit = b"0" if raw[pos : pos + 1] != b"0" else b"1"
    tree_file.write_bytes(raw[:pos] + new_digit + raw[pos + 1 :])
    return {tree_file: raw}


def _forge_ledger_rows_reordered(root: pathlib.Path) -> dict[pathlib.Path, bytes]:
    """The same rows, last first: canonical JSON still, and not what the exporter writes."""
    ledger_path = root / HISTORY_REL / "ledger.json"
    raw = ledger_path.read_bytes()
    ledger = json.loads(raw.decode("utf-8"))
    ledger["bindings"] = ledger["bindings"][::-1]
    ledger_path.write_bytes(_shared(root).canonical_json_bytes(ledger))
    return {ledger_path: raw}


def _forge_bundle_moved_away(root: pathlib.Path) -> dict[pathlib.Path, bytes]:
    """The whole proof directory gone, as if it had never been exported or committed."""
    hist = root / HISTORY_REL
    undo = {path: path.read_bytes() for path in sorted(hist.rglob("*")) if path.is_file()}
    assert undo
    shutil.rmtree(hist)
    return undo


def _drop_ledger_row(
    root: pathlib.Path,
    shared: ModuleType,
    wanted: Callable[[dict[str, Any]], bool],
    *,
    own_files_at_least: int = 0,
) -> dict[pathlib.Path, bytes]:
    """Remove the first ledger row that ``wanted`` accepts, and every file only that row used.

    What is left is a bundle with no fault of its own: every remaining file verifies and is
    used by a row. It only covers one binding fewer. Returns the changed files' old bytes;
    if anything goes wrong on the way, the files are put back before the error is raised.
    """
    hist = root / HISTORY_REL
    ledger_path = hist / "ledger.json"
    undo = {ledger_path: ledger_path.read_bytes()}
    try:
        ledger = json.loads(undo[ledger_path].decode("utf-8"))
        victim = next(row for row in ledger["bindings"] if wanted(row))
        ledger["bindings"] = [row for row in ledger["bindings"] if row is not victim]
        ledger_path.write_bytes(shared.canonical_json_bytes(ledger))
        for _round in range(8):
            errs = shared.verify_provenance_history(root)
            if not errs:
                break
            for err in errs:
                unused = re.search(rf"{re.escape(HISTORY_REL)}/(\S+) is used by no ledger row", err)
                assert unused is not None, err
                path = hist / unused.group(1)
                undo[path] = path.read_bytes()
                path.unlink()
        assert shared.verify_provenance_history(root) == []
        assert len(undo) - 1 >= own_files_at_least, f"the removed row had {len(undo) - 1} files of its own"
    except BaseException:
        for path, original in undo.items():
            path.write_bytes(original)
        raise
    return undo


def _forge_script_row_removed(root: pathlib.Path) -> dict[pathlib.Path, bytes]:
    """A script row whose bytes are shipped as a snapshot: the snapshot goes with it."""
    return _drop_ledger_row(
        root,
        _shared(root),
        lambda row: row["kind"] == "script" and row["content"] == "snapshot",
        own_files_at_least=1,
    )


def _forge_capability_row_removed(root: pathlib.Path) -> dict[pathlib.Path, bytes]:
    """A capability row whose version of the module no other row describes: the two tree
    objects on the way to that file go with it."""
    blob_ids = [row["blob_id"] for row in _ledger_rows(root) if row["kind"] == "capability"]
    return _drop_ledger_row(
        root,
        _shared(root),
        lambda row: row["kind"] == "capability" and blob_ids.count(row["blob_id"]) == 1,
        own_files_at_least=2,
    )


def _forge_ledger_row_added(root: pathlib.Path) -> dict[pathlib.Path, bytes | None]:
    """A row for a made-up commit, with a commit object, trees and a script of its own.

    Every new file verifies and is used by the new row. No results file names the commit.
    """
    shared = _shared(root)
    content = b"# this script never existed\n"
    blob_id = shared.git_object_id("blob", content)
    inner = [("100644", "run_runtime_benchmarks.py", blob_id)]
    inner_id = shared.git_object_id("tree", shared.encode_git_tree(inner))
    outer = [("40000", "tools", inner_id)]
    outer_id = shared.git_object_id("tree", shared.encode_git_tree(outer))
    body = f"tree {outer_id}\nauthor nobody <> 0 +0000\ncommitter nobody <> 0 +0000\n\nmade up\n".encode()
    commit = shared.git_object_id("commit", body)
    row = {
        "kind": "script",
        "commit": commit,
        "path": "tools/run_runtime_benchmarks.py",
        "blob_id": blob_id,
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
        "content": "snapshot",
        "snapshot": f"snapshots/{commit}/tools/run_runtime_benchmarks.py.txt",
    }
    files = shared.build_commit_proof_files(body, {inner_id: inner, outer_id: outer}, {row["snapshot"]: content})
    files["ledger.json"] = shared.render_proof_ledger([*_ledger_rows(root), row])
    undo: dict[pathlib.Path, bytes | None] = {}
    for rel, data in files.items():
        path = root / HISTORY_REL / rel
        undo[path] = path.read_bytes() if path.exists() else None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    assert shared.verify_provenance_history(root) == []
    return undo


# name -> (forgery, error code where git history holds the commits, error code where it does not)
FORGERIES: dict[str, tuple[Callable[[pathlib.Path], Mapping[pathlib.Path, bytes | None]], str, str]] = {
    "recorded_script_hash": (_forge_recorded_script_hash, "ERR_PROVENANCE_COMMIT_SCRIPT_MISMATCH", "ERR_PROVENANCE_COMMIT_SCRIPT_MISMATCH"),
    "snapshot_byte": (_forge_snapshot_byte, INVALID_PROOF, INVALID_PROOF),
    "commit_object_byte": (_forge_commit_object_byte, INVALID_PROOF, INVALID_PROOF),
    "tree_object_byte": (_forge_tree_object_byte, INVALID_PROOF, INVALID_PROOF),
    "ledger_rows_reordered": (_forge_ledger_rows_reordered, INVALID_PROOF, INVALID_PROOF),
    # Nothing in the bundle is wrong in itself, and it covers more than the results name.
    "ledger_row_added_with_its_files": (_forge_ledger_row_added, INVALID_PROOF, INVALID_PROOF),
    # Nothing left in the bundle is wrong in these three; it covers less than the results name.
    # With the history that is the proof tool's own code; without it the commit cannot be found.
    "bundle_moved_away": (_forge_bundle_moved_away, MISSING_PROOF, MISSING_COMMIT),
    "script_row_removed_with_its_files": (_forge_script_row_removed, MISSING_PROOF, MISSING_COMMIT),
    "capability_row_removed_with_its_files": (_forge_capability_row_removed, MISSING_PROOF, MISSING_COMMIT),
}


def test_gates_9_and_10_pass_in_each_setting(staged: tuple[str, pathlib.Path]) -> None:
    flavour, root = staged
    second_line = _expected_second_line(flavour)
    for gate_name, tool in PROVENANCE_GATES.items():
        proc = _run_tool(root, tool, "--check")
        where = f"{gate_name} in {flavour}"
        assert proc.returncode == 0, f"{where}: {proc.stdout}\n{proc.stderr}"
        lines = proc.stdout.splitlines()
        assert any(line.startswith(_expected_status_fragment(flavour)) for line in lines), f"{where}: {proc.stdout}"
        # with the history, the proof files are read as well, and the gate says so
        second = [line for line in lines if line.startswith(SECOND_LINE_START)]
        assert second == ([second_line] if second_line is not None else []), f"{where}: {proc.stdout}"


@pytest.mark.parametrize("forgery", sorted(FORGERIES))
def test_forgery_fails_gates_9_and_10_in_each_setting(staged: tuple[str, pathlib.Path], forgery: str) -> None:
    flavour, root = staged
    forge, code_with_history, code_without_history = FORGERIES[forgery]
    expected_code = code_with_history if flavour == "full_history" else code_without_history
    undo = forge(root)
    try:
        for gate_name, tool in PROVENANCE_GATES.items():
            proc = _run_tool(root, tool, "--check")
            where = f"{gate_name} in {flavour} after {forgery}"
            assert proc.returncode != 0, f"{where}: gate passed\n{proc.stdout}"
            assert expected_code in proc.stderr, f"{where}: {proc.stderr}"
            assert "[OK] check_" not in proc.stdout and "[OK] manifest" not in proc.stdout, f"{where}: {proc.stdout}"
            # the pin gates mark each error; the manifest check prints the bare error lines
            fail_lines = [
                line
                for line in proc.stderr.splitlines()
                if line.startswith("[FAIL]") or (tool == PROVENANCE_GATES["manifest check"] and line.startswith("ERR_"))
            ]
            assert fail_lines, f"{where}: {proc.stderr}"
            if (
                forgery in ("recorded_script_hash", "ledger_row_added_with_its_files")
                or expected_code == MISSING_PROOF
            ):
                # recorded_script_hash: every digest was repaired, so nothing but the commit
                # binding objects. An added row: nothing but that row. A bundle that only covers
                # less: nothing but the missing proof.
                assert all(expected_code in line for line in fail_lines), f"{where}: {proc.stderr}"
            if expected_code == MISSING_PROOF:
                # git history still settles every binding, and the first line still says so
                assert _expected_status_fragment(flavour) in proc.stdout, f"{where}: {proc.stdout}"
                assert "NOT covered" in proc.stdout, f"{where}: {proc.stdout}"
                assert ("not found" in proc.stderr) == (forgery == "bundle_moved_away"), f"{where}: {proc.stderr}"
            if expected_code in (MISSING_PROOF, MISSING_COMMIT):
                # the proof tool's own check gives the same verdict in every setting
                own = _run_tool(root, "provenance_proof.py", "--check")
                assert own.returncode != 0 and MISSING_PROOF in own.stderr, f"{where}: {own.stdout}\n{own.stderr}"
                assert MISSING_COMMIT not in own.stderr, f"{where}: {own.stderr}"
        if forgery == "ledger_row_added_with_its_files":
            own = _run_tool(root, "provenance_proof.py", "--check")
            assert own.returncode != 0 and INVALID_PROOF in own.stderr, f"{own.stdout}\n{own.stderr}"
    finally:
        _put_back(undo)
    # the copy is clean again (guards the next parametrized case against a leaked forgery)
    assert _shared(root).verify_v2_provenance(root, require_proof_bundle=True) == []


@pytest.mark.parametrize("flavour", ("no_git", "clean_root"))
def test_proof_check_needs_no_git_binary(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: pathlib.Path, flavour: str
) -> None:
    """`tools/provenance_proof.py --check` runs no git command: it passes with no git on PATH,
    in an export with no `.git` and in a git checkout alike."""
    root = _stage(flavour, tmp_path_factory)
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    proc = _run_tool(root, "provenance_proof.py", "--check", env={"PATH": str(empty_bin)})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "[OK] provenance_proof --check passed without git" in proc.stdout
    # the same counts in both: this mode never reads a binding from git history
    assert _expected_status_fragment("no_git") in proc.stdout
    rows = _ledger_rows()
    assert proc.stdout.count("\nproven ") + proc.stdout.startswith("proven ") == sum(
        1 for r in rows if r["kind"] == "script"
    )
    assert proc.stdout.count("attested   ") == sum(1 for r in rows if r["kind"] == "capability")


def test_shipped_bundle_holds_no_withheld_content_and_no_hygiene_hits() -> None:
    """The bundle ships no version of the provenance module, and its text is clean."""
    shared = _shared()
    hist = REPO_ROOT / HISTORY_REL
    rows = _ledger_rows()
    capability_rows = [r for r in rows if r["kind"] == "capability"]
    assert capability_rows and all(r["content"] == "withheld" and "snapshot" not in r for r in capability_rows)
    withheld_ids = {r["blob_id"] for r in capability_rows}
    withheld_sha = {r["sha256"] for r in capability_rows}
    for path in sorted(p for p in hist.rglob("*") if p.is_file()):
        raw = path.read_bytes()
        rel = path.relative_to(REPO_ROOT).as_posix()
        if path.parent != hist:
            assert shared.git_object_id("blob", raw) not in withheld_ids, f"{rel} is a withheld file"
            assert hashlib.sha256(raw).hexdigest() not in withheld_sha, f"{rel} is a withheld file"
        text = raw.decode("utf-8", errors="replace")
        for label, pattern in (
            ("private host/path", shared.PRIVATE_LEAK_RE),
            ("forbidden claim", shared.FORBIDDEN_CLAIM_RE),
            ("retired artifact", shared.RETIRED_ARTIFACT_RE),
        ):
            assert pattern.search(text) is None, f"{label} pattern matches in {rel}"
    assert not any("stats_and_provenance" in p.name for p in hist.rglob("*") if p.is_file())
    # the proof files are not part of the artifact manifest
    manifest = json.loads((REPO_ROOT / "results/v2/provenance/manifest.json").read_text(encoding="utf-8"))
    assert not any(key.startswith(HISTORY_REL) for key in manifest["artifacts"])


# --------------------------------------------------------------------------------------
# Unit-level checks on a small synthetic tree
# --------------------------------------------------------------------------------------


def _write_small_artifact(root: pathlib.Path, commit: str, **more: object) -> None:
    """A results file naming ``commit`` for ``experiments/v2/exp_small.py``, and its manifest.

    ``more`` changes or adds fields of its provenance block.
    """
    script = root / "experiments" / "v2" / "exp_small.py"
    art = root / "results" / "v2" / "small.json"
    art.parent.joinpath("provenance").mkdir(parents=True, exist_ok=True)
    art.write_text(
        json.dumps(
            {
                "provenance": {
                    "is_dry_run": False,
                    "git_dirty": False,
                    "git_commit": commit,
                    "script_path": "experiments/v2/exp_small.py",
                    "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
                    "dataset_hashes": {"d": "b" * 64},
                }
                | more
            }
        ),
        encoding="utf-8",
    )
    art_b = art.read_bytes()
    (root / "results" / "v2" / "provenance" / "manifest.json").write_text(
        json.dumps({"artifacts": {"results/v2/small.json": {"bytes": len(art_b), "sha256": hashlib.sha256(art_b).hexdigest()}}}),
        encoding="utf-8",
    )


def _synthetic_tree(root: pathlib.Path, shared: ModuleType, *, with_proof: bool = True) -> str:
    (root / "experiments" / "v2").mkdir(parents=True)
    script = root / "experiments" / "v2" / "exp_small.py"
    script.write_text("x = 1\n", encoding="utf-8")
    commit = shared.write_fixture_commit_proof(root, ["experiments/v2/exp_small.py"]) if with_proof else "a" * 40
    _write_small_artifact(root, commit)
    return commit


def test_resolver_states_and_never_skips_without_git(tmp_path: pathlib.Path) -> None:
    shared = _shared()

    # 1. no .git, proof present: script by object proof, capability attested
    proven = tmp_path / "proven"
    proven.mkdir()
    commit = _synthetic_tree(proven, shared)
    stats: dict[str, Any] = {}
    assert shared.verify_v2_provenance(proven, stats_out=stats) == []
    assert stats["bindings"] == {
        ("script", commit, "experiments/v2/exp_small.py"): "object-proof",
        ("capability", commit, "python/platonic/stats_and_provenance.py"): "attested",
    }
    assert shared.format_provenance_status_line(stats) == (
        "provenance: 2 commit bindings (1 script, 1 capability); 0 by git history, "
        "1 by committed git-object proofs, 1 attested (results/v2/provenance/history/)"
    )

    # 2. no .git, no proof: an error, never a check that is skipped
    bare = tmp_path / "bare"
    bare.mkdir()
    _synthetic_tree(bare, shared, with_proof=False)
    stats = {}
    errs = shared.verify_v2_provenance(bare, stats_out=stats)
    assert any(e.startswith("ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT") for e in errs), errs
    assert "NOT verified" in shared.format_provenance_status_line(stats)
    missing_msg = next(e for e in errs if e.startswith("ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT"))
    assert "docs/PROVENANCE.md" in missing_msg and "merge PRs" not in missing_msg

    # 3. recorded hash differs from the proven script: mismatch, not a pass
    art = proven / "results" / "v2" / "small.json"
    payload = json.loads(art.read_text(encoding="utf-8"))
    payload["provenance"]["script_sha256"] = "c" * 64
    art.write_text(json.dumps(payload), encoding="utf-8")
    errs = shared.verify_v2_provenance(proven)
    assert any(e.startswith("ERR_PROVENANCE_COMMIT_SCRIPT_MISMATCH") and "git-object proof" in e for e in errs), errs


def test_script_binding_can_never_be_attested_and_broken_proofs_are_errors(tmp_path: pathlib.Path) -> None:
    shared = _shared()
    code = "ERR_PROVENANCE_PROOF_INVALID"

    def fresh(name: str) -> tuple[pathlib.Path, pathlib.Path, dict[str, Any]]:
        root = tmp_path / name
        root.mkdir()
        _synthetic_tree(root, shared)
        ledger_path = root / HISTORY_REL / "ledger.json"
        return root, ledger_path, json.loads(ledger_path.read_text(encoding="utf-8"))

    # a script row rewritten as "content withheld, flags attested" is rejected outright
    root, ledger_path, ledger = fresh("downgrade")
    for row in ledger["bindings"]:
        if row["kind"] == "script":
            row["content"] = "withheld"
            row["attested"] = {"measures_git_dirty": True, "measures_rosetta_translated": True}
    ledger_path.write_bytes(shared.canonical_json_bytes(ledger))
    errs = shared.verify_v2_provenance(root)
    assert any(e.startswith(code) and "for a script binding" in e for e in errs), errs
    assert not any("attested" == state for state in shared.CommitBindingResolver(root).bindings.values())

    # a capability row cannot be promoted to a script path either
    root, ledger_path, ledger = fresh("capability_path")
    for row in ledger["bindings"]:
        if row["kind"] == "capability":
            row["path"] = "experiments/v2/exp_small.py"
    ledger_path.write_bytes(shared.canonical_json_bytes(ledger))
    assert any(e.startswith(code) for e in shared.verify_v2_provenance(root))

    # ledger blob id that the commit's trees do not hold
    root, ledger_path, ledger = fresh("blob_id")
    for row in ledger["bindings"]:
        if row["kind"] == "script":
            row["blob_id"] = "0" * 40
    ledger_path.write_bytes(shared.canonical_json_bytes(ledger))
    assert any(e.startswith(code) and "trees hold" in e for e in shared.verify_v2_provenance(root))

    # ledger not in canonical form (for example re-serialised by hand)
    root, ledger_path, ledger = fresh("non_canonical")
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
    assert any(e.startswith(code) and "canonical" in e for e in shared.verify_v2_provenance(root))

    # anything at the top level of the ledger other than what the exporter writes
    for name, change in (
        ("header_value", lambda led: led.update(object_id_hash=led["object_id_hash"] + "x")),
        ("header_script_hash", lambda led: led.update(script_hash="sha512")),
        ("header_extra_key", lambda led: led.update(note="x")),
        ("header_missing_key", lambda led: led.pop("script_hash")),
    ):
        root, ledger_path, ledger = fresh(name)
        change(ledger)
        ledger_path.write_bytes(shared.canonical_json_bytes(ledger))
        errs = shared.verify_v2_provenance(root)
        assert any(e.startswith(code) and "top-level" in e for e in errs), (name, errs)

    # a stray file, a missing tree object and a missing capability row
    root, ledger_path, ledger = fresh("stray")
    (root / HISTORY_REL / "trees" / "notes.txt").write_text("x\n", encoding="utf-8")
    assert any(e.startswith(code) and "unexpected file" in e for e in shared.verify_v2_provenance(root))

    root, ledger_path, ledger = fresh("missing_tree")
    sorted((root / HISTORY_REL / "trees").iterdir())[0].unlink()
    assert any(e.startswith(code) and "is missing" in e for e in shared.verify_v2_provenance(root))

    root, ledger_path, ledger = fresh("no_capability_row")
    ledger["bindings"] = [row for row in ledger["bindings"] if row["kind"] == "script"]
    ledger_path.write_bytes(shared.canonical_json_bytes(ledger))
    errs = shared.verify_v2_provenance(root)
    assert any(
        e.startswith("ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT") and "stats_and_provenance.py" in e for e in errs
    ), errs

    # the same rows in another order: not a ledger the exporter wrote
    root, ledger_path, ledger = fresh("rows_reordered")
    assert len(ledger["bindings"]) == 2
    ledger["bindings"] = ledger["bindings"][::-1]
    ledger_path.write_bytes(shared.canonical_json_bytes(ledger))
    errs = shared.verify_v2_provenance(root)
    assert any(e.startswith(code) and "order the exporter" in e for e in errs), errs
    assert "order the exporter" in (shared.GitObjectProofs(root).load_error or "")

    # A proof that covers a script binding and does not verify is an error of its own kind. It
    # is never read as "there is no proof": the resolver says so, and no error says the commit
    # is missing.
    script_rel = "experiments/v2/exp_small.py"

    def assert_invalid_and_never_missing(root: pathlib.Path, commit: str, word: str) -> None:
        errs = shared.verify_v2_provenance(root)
        assert any(e.startswith(code) and word in e for e in errs), errs
        assert not any(e.startswith("ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT") for e in errs), errs
        status, sha, _detail = shared.CommitBindingResolver(root).script(commit, script_rel)
        assert (status, sha) == ("proof-invalid", None)

    root, ledger_path, ledger = fresh("tampered_commit_object")
    commit = ledger["bindings"][0]["commit"]
    commit_file = root / HISTORY_REL / "commits" / f"{commit}.txt"
    _swap_one_byte(commit_file, commit_file.stat().st_size - 2)
    assert_invalid_and_never_missing(root, commit, "hashes to commit id")

    root, ledger_path, ledger = fresh("tampered_snapshot")
    commit = ledger["bindings"][0]["commit"]
    script_row = next(row for row in ledger["bindings"] if row["kind"] == "script")
    script_row["content"] = "snapshot"
    script_row["snapshot"] = f"snapshots/{commit}/{script_rel}.txt"
    snapshot = root / HISTORY_REL / script_row["snapshot"]
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes((root / script_rel).read_bytes())
    ledger_path.write_bytes(shared.canonical_json_bytes(ledger))
    assert shared.verify_v2_provenance(root) == []  # the snapshot row verifies before the change
    assert shared.CommitBindingResolver(root).script(commit, script_rel)[0] == "object-proof"
    _swap_one_byte(snapshot, 0)
    assert_invalid_and_never_missing(root, commit, "hashes to blob id")


def test_a_ledger_row_of_no_results_file_is_an_error_where_the_proofs_must_be_complete(tmp_path: pathlib.Path) -> None:
    """The gates (`require_proof_bundle`) and the proof tool's own check (proof files only) refuse
    such a row. The plain call does not: write mode of the manifest tool uses it before the proof
    files are exported again, when rows for the earlier commits are still there."""
    shared = _shared()
    root = tmp_path / "tree"
    root.mkdir()
    commit = _synthetic_tree(root, shared)
    complete: tuple[dict[str, Any], ...] = ({"require_proof_bundle": True}, {"binding_sources": ("proof",)})
    for kwargs in complete:
        assert shared.verify_v2_provenance(root, **kwargs) == []

    # a second commit, with rows that verify in themselves
    other = shared.write_fixture_commit_proof(root, ["experiments/v2/exp_small.py"], measures_rosetta_translated=False)
    assert other != commit and shared.verify_provenance_history(root) == []
    assert shared.verify_v2_provenance(root) == []
    for kwargs in complete:
        errs = shared.verify_v2_provenance(root, **kwargs)
        assert len(errs) == 2, errs
        for err, start in zip(errs, ("the capability row for ", "the script row for ")):
            assert err.startswith(f"{INVALID_PROOF}: {HISTORY_REL}/ledger.json: {start}{other}:"), err
            assert "belongs to no results file" in err, err

    # a results file that names the commit makes its rows used, also by the start of the commit id
    for named in (other, other[:12]):
        _write_small_artifact(root, named)
        errs = shared.verify_v2_provenance(root, require_proof_bundle=True)
        assert len(errs) == 2 and all(f" row for {commit}:" in e for e in errs), errs

    # nothing is said about rows when a results file could not be read
    (root / "results" / "v2" / "small.json").write_text("{", encoding="utf-8")
    errs = shared.verify_v2_provenance(root, require_proof_bundle=True)
    assert errs and not any("belongs to no results file" in e for e in errs), errs


def test_the_manifest_must_name_every_file_beside_the_results(tmp_path: pathlib.Path) -> None:
    """An unlisted file under `tiers/` or `provenance/` is an error, and so is a manifest that is
    not a JSON object. The manifest itself, the proof files and macOS folder metadata are left out."""
    shared = _shared()
    root = tmp_path / "tree"
    root.mkdir()
    _synthetic_tree(root, shared)
    v2 = root / "results" / "v2"
    (v2 / "tiers").mkdir()
    (v2 / "tiers" / ".DS_Store").write_bytes(b"\0")
    assert shared.verify_v2_provenance(root) == []
    for rel in ("tiers/extra.json", "tiers/below/notes.txt", "provenance/extra.json", "provenance/pod.log"):
        extra = v2 / rel
        extra.parent.mkdir(exist_ok=True)
        extra.write_text("{}\n", encoding="utf-8")
        assert shared.verify_v2_provenance(root) == [
            f"ERR_UNMANIFESTED_V2_ARTIFACT: results/v2/{rel} not listed in results/v2/provenance/manifest.json"
        ]
        extra.unlink()
    # A disk that ignores letter case finds this file under `other.json` as well.
    (v2 / "other.JSON").write_text("{}\n", encoding="utf-8")
    errs = shared.verify_v2_provenance(root)
    assert errs and all("results/v2/other.JSON" in e for e in errs), errs
    (v2 / "other.JSON").unlink()
    for text in ("[]", "null", '"artifacts"'):
        (v2 / "provenance" / "manifest.json").write_text(text, encoding="utf-8")
        assert shared.verify_v2_provenance(root) == [
            "ERR_INVALID_MANIFEST: results/v2/provenance/manifest.json is not a JSON object"
        ]


def test_git_history_is_used_first_and_a_commit_absent_from_git_falls_to_the_proof(tmp_path: pathlib.Path) -> None:
    shared = _shared()
    env = _git_env()
    root = tmp_path / "repo"
    root.mkdir()
    commit_fixture = _synthetic_tree(root, shared)
    subprocess.run(["git", "init", "-q"], cwd=str(root), env=env, check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(root), env=env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "one new root commit"], cwd=str(root), env=env, check=True)

    # the fixture commit is not in this repository's history: settled by the committed proof
    stats: dict[str, Any] = {}
    assert shared.verify_v2_provenance(root, stats_out=stats) == []
    assert stats["bindings"][("script", commit_fixture, "experiments/v2/exp_small.py")] == "object-proof"

    # a binding to a commit that is in history is settled by git, and the proof is not consulted
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(root), env=env, text=True).strip()
    art = root / "results" / "v2" / "small.json"
    payload = json.loads(art.read_text(encoding="utf-8"))
    payload["provenance"]["git_commit"] = head
    art.write_text(json.dumps(payload), encoding="utf-8")
    art_b = art.read_bytes()
    (root / "results" / "v2" / "provenance" / "manifest.json").write_text(
        json.dumps({"artifacts": {"results/v2/small.json": {"bytes": len(art_b), "sha256": hashlib.sha256(art_b).hexdigest()}}}),
        encoding="utf-8",
    )
    stats = {}
    assert shared.verify_v2_provenance(root, stats_out=stats) == []
    assert stats["bindings"][("script", head, "experiments/v2/exp_small.py")] == "history"

    # with the proof removed, the commit that git does not hold is an error again
    payload["provenance"]["git_commit"] = commit_fixture
    art.write_text(json.dumps(payload), encoding="utf-8")
    shutil.rmtree(root / HISTORY_REL)
    errs = shared.verify_v2_provenance(root)
    assert any(e.startswith("ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT") for e in errs), errs


def test_write_git_objects_lets_git_answer_for_the_named_commits(tmp_path: pathlib.Path) -> None:
    """The opt-in step: after it, plain git commands find each commit and each script."""
    env = _git_env()
    scratch = tmp_path / "scratch_repo"
    scratch.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=str(scratch), env=env, check=True)
    before = subprocess.run(
        ["git", "cat-file", "-e", f"{_ledger_rows()[0]['commit']}^{{commit}}"], cwd=str(scratch), env=env, capture_output=True
    )
    assert before.returncode != 0

    proc = _run_tool(REPO_ROOT, "provenance_proof.py", "--write-git-objects", "--into", str(scratch))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "No ref points at them" in proc.stdout

    for row in _ledger_rows():
        exists = subprocess.run(
            ["git", "cat-file", "-e", f"{row['commit']}^{{commit}}"], cwd=str(scratch), env=env, capture_output=True
        )
        assert exists.returncode == 0, row["commit"]
        shown = subprocess.run(
            ["git", "show", f"{row['commit']}:{row['path']}"], cwd=str(scratch), env=env, capture_output=True
        )
        if row["kind"] == "script":
            assert shown.returncode == 0, shown.stderr
            assert hashlib.sha256(shown.stdout).hexdigest() == row["sha256"]
        else:
            # the provenance module's bytes are not shipped, so git cannot show them
            assert shown.returncode != 0
    refs = subprocess.check_output(["git", "for-each-ref"], cwd=str(scratch), env=env, text=True)
    assert refs.strip() == ""

    no_repo = tmp_path / "not_a_repo"
    no_repo.mkdir()
    refused = _run_tool(REPO_ROOT, "provenance_proof.py", "--write-git-objects", "--into", str(no_repo))
    assert refused.returncode != 0 and "ERR_NO_GIT_DIR" in refused.stderr


def test_audit_matches_git_objects_and_catches_a_changed_attested_flag(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Full history only: the committed proofs equal git's own objects, flags included."""
    if not _holds_original_history():
        pytest.skip(NEEDS_HISTORY_REASON)
    root = _stage("full_history", tmp_path_factory)
    shared = _shared(root)
    ok = _run_tool(root, "provenance_proof.py", "--audit")
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "byte-identical" in ok.stdout

    ledger_path = root / HISTORY_REL / "ledger.json"
    original = ledger_path.read_bytes()
    ledger = json.loads(original.decode("utf-8"))
    head_blob_id = shared.git_object_id(
        "blob", (root / "python" / "platonic" / "stats_and_provenance.py").read_bytes()
    )
    # a commit whose version of the module is not the one in this tree: its content is withheld
    flipped = next(
        row for row in ledger["bindings"] if row["kind"] == "capability" and row["blob_id"] != head_blob_id
    )
    flipped["attested"]["measures_rosetta_translated"] = not flipped["attested"]["measures_rosetta_translated"]
    ledger_path.write_bytes(shared.canonical_json_bytes(ledger))
    try:
        # without the file content nobody can refute the flag from the proof files alone ...
        assert shared.verify_provenance_history(root) == []
        # ... but a clone with the history can: the audit does,
        bad = _run_tool(root, "provenance_proof.py", "--audit")
        assert bad.returncode != 0 and "ERR_PROOF_AUDIT_DIFFERS" in bad.stderr, bad.stdout + bad.stderr
        # and so do the gates, which read the module at that commit from git
        for tool in (*GATES.values(), "refresh_v2_manifest.py"):
            gate = _run_tool(root, tool, "--check")
            assert gate.returncode != 0, f"{tool} passed with a changed attested flag\n{gate.stdout}"
            assert "ERR_PROVENANCE_PROOF_INVALID" in gate.stderr and "attests" in gate.stderr, gate.stderr
    finally:
        ledger_path.write_bytes(original)
    assert shared.verify_v2_provenance(root) == []


def test_attested_flag_is_checked_where_the_tree_still_holds_that_file(tmp_path: pathlib.Path) -> None:
    """A capability row whose blob id is the id of the module in this tree needs no trust:
    the flags are read from the file, and a recorded flag that differs is an error."""
    shared = _shared()
    root = tmp_path / "tree"
    (root / "experiments" / "v2").mkdir(parents=True)
    (root / "experiments" / "v2" / "exp_small.py").write_text("x = 1\n", encoding="utf-8")
    commit = shared.write_fixture_commit_proof(
        root, ["experiments/v2/exp_small.py"], measures_git_dirty=True, measures_rosetta_translated=False
    )
    ledger_path = root / HISTORY_REL / "ledger.json"
    honest = ledger_path.read_bytes()
    ledger = json.loads(honest.decode("utf-8"))
    cap_row = next(row for row in ledger["bindings"] if row["kind"] == "capability")
    assert cap_row["attested"] == {"measures_git_dirty": True, "measures_rosetta_translated": False}
    cap_row["attested"]["measures_rosetta_translated"] = True
    forged = shared.canonical_json_bytes(ledger)

    # the tree does not hold the module: the forged flag cannot be refuted from the proof files
    ledger_path.write_bytes(forged)
    assert shared.verify_provenance_history(root) == []
    assert shared.CommitBindingResolver(root).capabilities(commit)[:2] == ("attested", (True, True))

    # the tree holds a file with exactly the proven blob id: now the flags are checked against it
    module = root / "python" / "platonic" / "stats_and_provenance.py"
    module.parent.mkdir(parents=True)
    module.write_bytes(b"# fixture: git_dirty\n")
    assert shared.git_object_id("blob", module.read_bytes()) == cap_row["blob_id"]
    errs = shared.verify_provenance_history(root)
    assert any(e.startswith("ERR_PROVENANCE_PROOF_INVALID") and "attests" in e for e in errs), errs
    assert shared.CommitBindingResolver(root).capabilities(commit)[0] == "proof-invalid"
    ledger_path.write_bytes(honest)
    assert shared.verify_provenance_history(root) == []
    # the recorded size and sha256 of that file are checked in the same way
    for key, wrong, word in (("sha256", "0" * 64, "records sha256"), ("bytes", cap_row["bytes"] + 1, "records bytes")):
        changed = json.loads(honest.decode("utf-8"))
        next(row for row in changed["bindings"] if row["kind"] == "capability")[key] = wrong
        ledger_path.write_bytes(shared.canonical_json_bytes(changed))
        errs = shared.verify_provenance_history(root)
        assert any(e.startswith("ERR_PROVENANCE_PROOF_INVALID") and word in e for e in errs), (key, errs)
    ledger_path.write_bytes(honest)
    assert shared.verify_provenance_history(root) == []

    # once the module changes, the row is about bytes this tree no longer has: attested again
    module.write_bytes(b"# fixture: git_dirty\n# edited since\n")
    ledger_path.write_bytes(forged)
    assert shared.verify_provenance_history(root) == []


def _small_repo_with_exported_proofs(root: pathlib.Path) -> tuple[str, str]:
    """A git repository with two commits and proof files exported from its own history.

    The first commit holds a script only; the second adds a provenance module that records
    `git_dirty` and not the other field. A results file names the second commit. Returns both
    commit ids, first commit first.
    """
    env = _git_env()
    (root / "experiments" / "v2").mkdir(parents=True)
    (root / "experiments" / "v2" / "exp_small.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=str(root), env=env, check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(root), env=env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "script only"], cwd=str(root), env=env, check=True)
    first = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(root), env=env, text=True).strip()
    module = root / "python" / "platonic" / "stats_and_provenance.py"
    module.parent.mkdir(parents=True)
    module.write_text("# this version records git_dirty\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(root), env=env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add the module"], cwd=str(root), env=env, check=True)
    second = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(root), env=env, text=True).strip()
    _write_small_artifact(root, second)
    exported = _run_tool(REPO_ROOT, "provenance_proof.py", "--export", "--root", str(root))
    assert exported.returncode == 0, exported.stdout + exported.stderr
    return first, second


def _drop_capability_row(root: pathlib.Path, shared: ModuleType, commit: str) -> None:
    """Remove the capability row of ``commit`` from the ledger, and the tree files only it used."""
    _drop_ledger_row(root, shared, lambda row: row["kind"] == "capability" and row["commit"] == commit)


def test_capability_rows_are_compared_with_git_where_git_holds_the_module(tmp_path: pathlib.Path) -> None:
    """The recorded flags, size and sha256 of a capability row describe a file that is not
    shipped. A checkout whose git can show that file must find them equal to it."""
    shared = _shared()
    root = tmp_path / "repo"
    root.mkdir()
    first, second = _small_repo_with_exported_proofs(root)
    ledger_path = root / HISTORY_REL / "ledger.json"
    honest = ledger_path.read_bytes()
    cap_row = next(row for row in json.loads(honest.decode("utf-8"))["bindings"] if row["kind"] == "capability")
    assert cap_row["commit"] == second and cap_row["content"] == "withheld"
    assert cap_row["attested"] == {"measures_git_dirty": True, "measures_rosetta_translated": False}
    stats: dict[str, Any] = {}
    assert shared.verify_v2_provenance(root, stats_out=stats) == []
    assert set(stats["bindings"].values()) == {"history"}

    # Edit the module in the working tree, so the tree no longer holds that commit's file and
    # only git can answer for it.
    module = root / "python" / "platonic" / "stats_and_provenance.py"
    module.write_text(module.read_text(encoding="utf-8") + "# edited since\n", encoding="utf-8")
    assert shared.verify_v2_provenance(root) == []

    def with_row(change: Callable[[dict[str, Any]], None]) -> None:
        ledger = json.loads(honest.decode("utf-8"))
        change(next(row for row in ledger["bindings"] if row["kind"] == "capability"))
        ledger_path.write_bytes(shared.canonical_json_bytes(ledger))

    for word, change in (
        ("attests", lambda row: row["attested"].update(measures_rosetta_translated=True)),
        ("attests", lambda row: row["attested"].update(measures_git_dirty=False)),
        ("records bytes", lambda row: row.update(bytes=row["bytes"] + 1)),
        ("records sha256", lambda row: row.update(sha256="0" * 64)),
    ):
        with_row(change)
        # the proof files alone cannot refute it: the content is not among them
        assert shared.verify_provenance_history(root) == []
        errs = shared.verify_capability_rows_against_git(root)
        assert len(errs) == 1 and errs[0].startswith("ERR_PROVENANCE_PROOF_INVALID") and word in errs[0], errs
        assert errs[0] in shared.verify_v2_provenance(root)
        # a check that was asked to run no git does not make the comparison
        assert not any("compared with git show" in e for e in shared.verify_v2_provenance(root, binding_sources=("proof",)))
    ledger_path.write_bytes(honest)
    assert shared.verify_capability_rows_against_git(root) == []
    assert shared.verify_v2_provenance(root) == []

    # The earlier rule still holds for a commit whose tree has no such file at all.
    assert shared.CommitBindingResolver(root).capabilities(first)[:2] == ("history", (False, False))


def test_gates_need_the_proof_files_to_cover_what_git_history_settled(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a checkout with `.git` the gates ask the proof files, alone, about every binding that
    git history settled, and answer with the codes of `tools/provenance_proof.py --check`."""
    shared = _shared()
    root = tmp_path / "repo"
    root.mkdir()
    _first, commit = _small_repo_with_exported_proofs(root)
    script_key = ("script", commit, "experiments/v2/exp_small.py")
    module_key = ("capability", commit, "python/platonic/stats_and_provenance.py")

    # complete bundle: both passes agree, and the second one is counted separately
    stats: dict[str, Any] = {}
    assert shared.verify_v2_provenance(root, stats_out=stats, require_proof_bundle=True) == []
    assert stats["bindings"] == {script_key: "history", module_key: "history"}
    assert stats["proof_bundle"] == {"checked": 2, "object-proof": 1, "attested": 1, "uncovered": 0}
    first_line = (
        "provenance: 2 commit bindings (1 script, 1 capability); 2 by git history, "
        "0 by committed git-object proofs, 0 attested (results/v2/provenance/history/)"
    )
    assert shared.format_provenance_status_line(stats) == first_line
    assert shared.format_proof_bundle_status_line(stats) == (
        "provenance: the 2 bindings read from git history were also checked against the committed "
        "git-object proofs alone: 1 by proof, 1 attested"
    )
    # a caller that does not ask for it gets the first pass only, as before
    stats = {}
    assert shared.verify_v2_provenance(root, stats_out=stats) == []
    assert "proof_bundle" not in stats and shared.format_proof_bundle_status_line(stats) is None

    def second_pass(tree: pathlib.Path) -> tuple[list[str], dict[str, Any]]:
        out: dict[str, Any] = {}
        return shared.verify_v2_provenance(tree, stats_out=out, require_proof_bundle=True), out

    # one row removed with the files only it used: nothing left is wrong, one binding is uncovered
    fewer = tmp_path / "fewer"
    shutil.copytree(root, fewer)
    _drop_capability_row(fewer, shared, commit)
    assert shared.verify_v2_provenance(fewer) == []  # git history alone still settles both
    errs, stats = second_pass(fewer)
    assert len(errs) == 1 and errs[0].startswith(f"{MISSING_PROOF}: results/v2/small.json: "), errs
    assert f"{commit}:python/platonic/stats_and_provenance.py" in errs[0] and "--export" in errs[0], errs
    assert stats["bindings"] == {script_key: "history", module_key: "history"}
    assert stats["proof_bundle"] == {"checked": 2, "object-proof": 1, "attested": 0, "uncovered": 1}
    assert shared.format_provenance_status_line(stats) == first_line
    assert shared.format_proof_bundle_status_line(stats).endswith("1 by proof, 0 attested; 1 NOT covered")
    # the proof tool's own check, which asks git nothing, reports the same code for the same row
    own = shared.verify_v2_provenance(fewer, binding_sources=("proof",))
    assert len(own) == 1 and own[0].startswith(f"{MISSING_PROOF}: results/v2/small.json: "), own
    assert f"{commit}:python/platonic/stats_and_provenance.py" in own[0]
    cli = _run_tool(REPO_ROOT, "provenance_proof.py", "--check", "--root", str(fewer))
    assert cli.returncode != 0 and MISSING_PROOF in cli.stderr and MISSING_COMMIT not in cli.stderr, cli.stderr
    # exporting again from the history brings the row back, and the gate passes again
    again = _run_tool(REPO_ROOT, "provenance_proof.py", "--export", "--root", str(fewer))
    assert again.returncode == 0, again.stdout + again.stderr
    assert second_pass(fewer)[0] == []

    # the whole directory gone: one error, and every binding uncovered
    gone = tmp_path / "gone"
    shutil.copytree(root, gone)
    shutil.rmtree(gone / HISTORY_REL)
    assert shared.verify_v2_provenance(gone) == []
    errs, stats = second_pass(gone)
    assert len(errs) == 1 and errs[0].startswith(f"{MISSING_PROOF}: {HISTORY_REL}/ not found"), errs
    assert stats["proof_bundle"] == {"checked": 2, "object-proof": 0, "attested": 0, "uncovered": 2}
    cli = _run_tool(REPO_ROOT, "provenance_proof.py", "--check", "--root", str(gone))
    assert cli.returncode != 0 and f"{MISSING_PROOF}: {HISTORY_REL}/ not found" in cli.stderr, cli.stderr

    # a proof that is there and does not verify is invalid, never missing
    broken = tmp_path / "broken"
    shutil.copytree(root, broken)
    commit_file = broken / HISTORY_REL / "commits" / f"{commit}.txt"
    _swap_one_byte(commit_file, commit_file.stat().st_size - 2)
    errs, stats = second_pass(broken)
    assert errs and all(e.startswith(INVALID_PROOF) for e in errs), errs
    assert any(e.startswith(f"{INVALID_PROOF}: results/v2/small.json: ") for e in errs), errs
    assert stats["proof_bundle"]["uncovered"] == 2

    # without .git every binding is settled by the proof files in the first place: no second pass
    export = tmp_path / "export"
    shutil.copytree(root, export, ignore=shutil.ignore_patterns(".git"))
    errs, stats = second_pass(export)
    assert errs == [] and "proof_bundle" not in stats
    assert stats["bindings"] == {script_key: "object-proof", module_key: "attested"}
    # and there a missing row is the first pass's own error, as before
    _drop_capability_row(export, shared, commit)
    errs, stats = second_pass(export)
    assert errs and all(e.startswith(MISSING_COMMIT) for e in errs) and "proof_bundle" not in stats, errs
    # which the repository of the tool does not fill, even when it holds that commit
    monkeypatch.setattr(shared, "DEFAULT_ROOT", root)
    assert second_pass(export)[0] == errs
    assert shared.verify_v2_provenance(export) == []  # a caller that does not ask for complete proofs
    own = shared.verify_v2_provenance(export, binding_sources=("proof",))
    assert len(own) == 1 and own[0].startswith(f"{MISSING_PROOF}: results/v2/small.json: "), own


@pytest.mark.parametrize("way", ("replaced", "overwritten"))
def test_a_script_that_only_changed_git_objects_show_is_refused(tmp_path: pathlib.Path, way: str) -> None:
    """Who can write to `.git` can make git show another script under a commit id.

    Here the tree holds that script and the results file records its SHA-256, so git alone would settle
    the binding. The real script is among the proof files, as a stored copy.
    """
    shared = _shared()
    root = tmp_path / "repo"
    root.mkdir()
    _first, commit = _small_repo_with_exported_proofs(root)
    script = root / "experiments" / "v2" / "exp_small.py"
    real, forged = script.read_bytes(), b"x = 2\n"

    def git(*args: str, stdin: bytes | None = None) -> bytes:
        return subprocess.run(
            ["git", *args], cwd=str(root), env=_git_env(), input=stdin, capture_output=True, check=True
        ).stdout

    blob_id = git("rev-parse", f"{commit}:experiments/v2/exp_small.py").decode().strip()
    if way == "replaced":
        git("replace", blob_id, git("hash-object", "-w", "--stdin", stdin=forged).decode().strip())
    else:
        loose = root / ".git" / "objects" / blob_id[:2] / blob_id[2:]
        loose.chmod(0o644)
        loose.write_bytes(zlib.compress(b"blob %d\0" % len(forged) + forged))
    shown = subprocess.run(
        ["git", "show", f"{commit}:experiments/v2/exp_small.py"], cwd=str(root), env=_git_env(), capture_output=True
    )
    # An older git compares the object with its id first and then shows nothing.
    assert shown.stdout == forged or (way == "overwritten" and shown.returncode != 0), shown
    script.write_bytes(forged)
    _write_small_artifact(root, commit)
    ledger_path = root / HISTORY_REL / "ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    row = next(r for r in ledger["bindings"] if r["kind"] == "script")
    row.update(content="snapshot", snapshot=f"snapshots/{commit}/{row['path']}.txt")
    ledger_path.write_bytes(shared.canonical_json_bytes(ledger))
    stored = root / HISTORY_REL / row["snapshot"]
    stored.parent.mkdir(parents=True)
    stored.write_bytes(real)

    errs = shared.verify_v2_provenance(root, require_proof_bundle=True)
    assert len(errs) == 1 and errs[0].startswith("ERR_PROVENANCE_COMMIT_SCRIPT_MISMATCH: results/v2/small.json: "), errs


def test_module_flags_that_git_reads_from_another_commit_are_refused(tmp_path: pathlib.Path) -> None:
    """A tag can have a shortened commit id as its name, and git then shows the commit of the tag.

    Here the module of that commit does not record `git_dirty`, so git alone would excuse the legacy mark.
    """
    shared = _shared()
    root = tmp_path / "repo"
    root.mkdir()
    _first, commit = _small_repo_with_exported_proofs(root)
    _write_small_artifact(root, commit[:9], git_dirty=None, provenance_legacy=True)
    errs = shared.verify_v2_provenance(root)
    assert len(errs) == 1 and errs[0].startswith("ERR_UNJUSTIFIED_LEGACY_MARKER: results/v2/small.json: "), errs
    module = root / "python" / "platonic" / "stats_and_provenance.py"
    recorded = module.read_bytes()
    module.write_text("# an older version\n", encoding="utf-8")
    for args in (("add", "-A"), ("commit", "-q", "-m", "older module"), ("tag", commit[:9])):
        subprocess.run(["git", *args], cwd=str(root), env=_git_env(), check=True)
    module.write_bytes(recorded)
    assert shared.verify_v2_provenance(root) == []
    errs = shared.verify_v2_provenance(root, require_proof_bundle=True)
    assert len(errs) == 1 and errs[0].startswith(f"{INVALID_PROOF}: results/v2/small.json: "), errs


def test_commit_object_without_the_module_blob_is_not_read_as_history(tmp_path: pathlib.Path) -> None:
    """Git holds a commit object and its trees but not the module's bytes (the state after
    `--write-git-objects`). With a proof row the check is attested; without one it is
    unresolved, and never settled "by git history" from a file git could not show."""
    shared = _shared()
    env = _git_env()
    source = tmp_path / "source"
    source.mkdir()
    _first, commit = _small_repo_with_exported_proofs(source)

    partial = tmp_path / "partial"
    shutil.copytree(source, partial, ignore=shutil.ignore_patterns(".git"))
    subprocess.run(["git", "init", "-q"], cwd=str(partial), env=env, check=True)
    wrote = _run_tool(REPO_ROOT, "provenance_proof.py", "--write-git-objects", "--root", str(source), "--into", str(partial))
    assert wrote.returncode == 0, wrote.stdout + wrote.stderr
    module_rel = "python/platonic/stats_and_provenance.py"

    def git_rc(*args: str) -> int:
        return subprocess.run(["git", *args], cwd=str(partial), env=env, capture_output=True, check=False).returncode

    assert git_rc("cat-file", "-e", f"{commit}^{{commit}}") == 0
    assert git_rc("show", f"{commit}:experiments/v2/exp_small.py") == 0
    assert git_rc("show", f"{commit}:{module_rel}") != 0
    assert shared._git_tree_lists_path(partial, commit, module_rel) is True
    assert shared._git_tree_lists_path(partial, commit, "no/such/file.py") is False

    stats: dict[str, Any] = {}
    assert shared.verify_v2_provenance(partial, stats_out=stats) == []
    assert stats["bindings"] == {
        ("script", commit, "experiments/v2/exp_small.py"): "history",
        ("capability", commit, module_rel): "attested",
    }

    _drop_capability_row(partial, shared, commit)
    assert shared.CommitBindingResolver(partial).capabilities(commit)[:2] == ("unreadable", None)
    stats = {}
    errs = shared.verify_v2_provenance(partial, stats_out=stats)
    unreadable = [e for e in errs if e.startswith("ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT")]
    assert unreadable and all("git holds the commit object" in e and module_rel in e for e in unreadable), errs
    assert stats["bindings"][("capability", commit, module_rel)] == "unresolved"
    assert "1 NOT verified" in shared.format_provenance_status_line(stats)


def test_clean_root_after_write_git_objects_is_not_taken_for_the_original_history(tmp_path: pathlib.Path) -> None:
    """The documented opt-in step in a repository that starts at a new root commit: the commit
    objects exist afterwards, the history does not. The tests that need the history must
    still skip there, and the gates must not count a withheld file as read from git."""
    shared = _shared()
    env = _git_env()
    root = tmp_path / "clean_root"
    root.mkdir()
    _copy_repository_files(root)
    subprocess.run(["git", "init", "-q"], cwd=str(root), env=env, check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(root), env=env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "one new root commit"], cwd=str(root), env=env, check=True)
    assert not _holds_original_history(root)

    wrote = _run_tool(root, "provenance_proof.py", "--write-git-objects")
    assert wrote.returncode == 0, wrote.stdout + wrote.stderr
    rows = _ledger_rows()
    for commit in sorted({row["commit"] for row in rows}):
        present = subprocess.run(
            ["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=str(root), env=env, capture_output=True, check=False
        )
        assert present.returncode == 0, commit
    # every commit object is there now, and this is still not the original history
    assert not _holds_original_history(root)
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(root), env=env, text=True)
    assert status == "", status

    # The gates read every script from git. A capability check is read from git only for a
    # commit whose version of the module is the file this tree holds; the rest stay attested.
    head_blob_id = shared.git_object_id("blob", (root / "python" / "platonic" / "stats_and_provenance.py").read_bytes())
    cap_rows = [row for row in rows if row["kind"] == "capability"]
    n_script = len(rows) - len(cap_rows)
    n_cap_in_git = sum(1 for row in cap_rows if row["blob_id"] == head_blob_id)
    expected = (
        f"{n_script + n_cap_in_git} by git history, 0 by committed git-object proofs, "
        f"{len(cap_rows) - n_cap_in_git} attested"
    )
    # This repository has a `.git` directory, so what git settled is resolved once more from
    # the proof files alone, and the gates say so on a second line.
    second_line = (
        f"{SECOND_LINE_START}{n_script + n_cap_in_git} bindings read from git history were also checked against "
        f"the committed git-object proofs alone: {n_script} by proof, {n_cap_in_git} attested"
    )
    for tool in (*GATES.values(), "refresh_v2_manifest.py"):
        proc = _run_tool(root, tool, "--check")
        assert proc.returncode == 0, f"{tool}: {proc.stdout}\n{proc.stderr}"
        assert expected in proc.stdout, f"{tool}: {proc.stdout}"
        assert second_line in proc.stdout.splitlines(), f"{tool}: {proc.stdout}"

    # With the proof row of such a commit removed, nothing shows what its module contained.
    withheld = next(row for row in cap_rows if row["blob_id"] != head_blob_id)
    _drop_capability_row(root, shared, withheld["commit"])
    for tool in (*GATES.values(), "refresh_v2_manifest.py"):
        proc = _run_tool(root, tool, "--check")
        where = f"{tool} without the capability row of {withheld['commit']}"
        assert proc.returncode != 0, f"{where}: passed\n{proc.stdout}"
        assert "ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT" in proc.stderr, f"{where}: {proc.stderr}"
        assert "git holds the commit object" in proc.stderr, f"{where}: {proc.stderr}"
        assert "1 NOT verified" in proc.stdout, f"{where}: {proc.stdout}"


def test_export_and_audit_refuse_without_the_history(tmp_path_factory: pytest.TempPathFactory) -> None:
    root = _stage("clean_root", tmp_path_factory)
    for mode in ("--audit", "--export"):
        proc = _run_tool(root, "provenance_proof.py", mode)
        assert proc.returncode != 0, proc.stdout
        assert "ERR_NO_GIT_HISTORY" in proc.stderr, proc.stderr
    assert _shared(root).verify_provenance_history(root) == []


# --------------------------------------------------------------------------------------
# Hygiene walk: what is left out in a git working tree, and what is still caught
# --------------------------------------------------------------------------------------


def _hygiene_fixture(root: pathlib.Path) -> None:
    (root / "src" / "__pycache__").mkdir(parents=True)
    (root / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (root / "src" / "__pycache__" / "mod.cpython-312.pyc").write_bytes(b"\0")
    (root / "ignored_build" / "__pycache__").mkdir(parents=True)
    (root / "ignored_build" / "__pycache__" / "gen.cpython-312.pyc").write_bytes(b"\0")
    (root / "ignored_build" / "stale.pyc").write_bytes(b"\0")
    # a tracked source directory into which a pyvenv.cfg was dropped: the tracked file sits one
    # level down, the bytecode beside it and at the top of the directory
    (root / "tracked_env" / "pkg" / "__pycache__").mkdir(parents=True)
    (root / "tracked_env" / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (root / "tracked_env" / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (root / "tracked_env" / "pkg" / "__pycache__" / "mod.cpython-312.pyc").write_bytes(b"\0")
    (root / "tracked_env" / "top_level.pyc").write_bytes(b"\0")
    # a directory that holds nothing but an ignored file, and that no ignore rule names
    (root / "stale").mkdir()
    (root / "stale" / "left_over.pyc").write_bytes(b"\0")
    # a directory that only .git/info/exclude names (the test writes that file after `git init`)
    (root / "local_notes" / "__pycache__").mkdir(parents=True)
    (root / "local_notes" / "todo.md").write_text("x\n", encoding="utf-8")
    (root / "local_notes" / "__pycache__" / "n.cpython-312.pyc").write_bytes(b"\0")
    # a directory an ignore rule names, but which holds a file the test adds with `git add -f`
    (root / "forced" / "__pycache__").mkdir(parents=True)
    (root / "forced" / "kept.py").write_text("x = 1\n", encoding="utf-8")
    (root / "forced" / "__pycache__" / "kept.cpython-312.pyc").write_bytes(b"\0")
    (root / ".gitignore").write_text("ignored_build/\nforced/\n__pycache__/\n*.py[cod]\n", encoding="utf-8")


def _hygiene_fixture_virtualenv(root: pathlib.Path) -> None:
    """What `python -m venv myenv` leaves: a directory with a pyvenv.cfg that no ignore rule
    names. In the git case the test makes it after the commit, so git tracks nothing in it."""
    (root / "myenv" / "lib" / "__pycache__").mkdir(parents=True)
    (root / "myenv" / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (root / "myenv" / "lib" / "__pycache__" / "site.cpython-312.pyc").write_bytes(b"\0")


@pytest.mark.parametrize("tool", ("check_report_pins.py", "check_paper_pins.py", "build_paper.py"))
def test_hygiene_walk_scope_with_and_without_git(tmp_path: pathlib.Path, tool: str) -> None:
    mod = _load_source_module(f"hygiene_walk_probe_{tool[:-3]}", REPO_ROOT / "tools" / tool)
    env = _git_env()

    no_git = tmp_path / "export"
    no_git.mkdir()
    _hygiene_fixture(no_git)
    _hygiene_fixture_virtualenv(no_git)
    errs = "\n".join(mod.check_bytecode_hygiene(no_git))
    # without .git nothing is left out: every place is reported, as before
    assert "src/__pycache__" in errs and "ignored_build" in errs and "myenv" in errs, errs
    assert "left_over.pyc" in errs and "local_notes" in errs and "forced" in errs, errs
    assert "tracked_env/pkg/__pycache__" in errs and "top_level.pyc" in errs, errs

    in_git = tmp_path / "clone"
    in_git.mkdir()
    _hygiene_fixture(in_git)
    subprocess.run(["git", "init", "-q"], cwd=str(in_git), env=env, check=True)
    with (in_git / ".git" / "info" / "exclude").open("a", encoding="utf-8") as handle:
        handle.write("local_notes/\n")
    subprocess.run(["git", "add", "-A"], cwd=str(in_git), env=env, check=True)
    subprocess.run(["git", "add", "-f", "forced/kept.py"], cwd=str(in_git), env=env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "c1"], cwd=str(in_git), env=env, check=True)
    _hygiene_fixture_virtualenv(in_git)
    tracked = subprocess.check_output(["git", "ls-files"], cwd=str(in_git), env=env, text=True).splitlines()
    assert "tracked_env/pyvenv.cfg" in tracked and "tracked_env/pkg/mod.py" in tracked
    assert not any(rel.startswith("myenv/") for rel in tracked)
    errs_list = mod.check_bytecode_hygiene(in_git)
    errs = "\n".join(errs_list)
    # bytecode in a source directory is still caught, although .gitignore names __pycache__/
    assert any(e.startswith("ERR_PYCACHE_DIR") and "src/__pycache__" in e for e in errs_list), errs
    # so is a stray .pyc in a directory that only the *.py[cod] rule touches
    assert any(e.startswith("ERR_BYTECODE_FILE") and "left_over.pyc" in e for e in errs_list), errs
    # and bytecode beside a tracked file, although an ignore rule names that directory
    assert any(e.startswith("ERR_PYCACHE_DIR") and "forced/__pycache__" in e for e in errs_list), errs
    # and bytecode in a directory that holds tracked files, although it also holds a pyvenv.cfg
    assert any(e.startswith("ERR_PYCACHE_DIR") and "tracked_env/pkg/__pycache__" in e for e in errs_list), errs
    assert any(e.startswith("ERR_BYTECODE_FILE") and "tracked_env/top_level.pyc" in e for e in errs_list), errs
    # the directories an ignore rule names (.gitignore or .git/info/exclude) and the virtual
    # environment, in which git tracks nothing, are not walked
    assert "ignored_build" not in errs and "myenv" not in errs and "local_notes" not in errs, errs


def test_conftest_turned_bytecode_writing_off() -> None:
    assert sys.dont_write_bytecode is True
    assert not (pathlib.Path(__file__).resolve().parent / "__pycache__").exists()


def test_conftest_rosetta_skip_reason_names_the_case(monkeypatch: pytest.MonkeyPatch) -> None:
    """The skip reason for `needs_native_python` tests says which translated case applies, and
    there is none when the benchmark tool's probe answers 0."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_conftest_under_test", pathlib.Path(__file__).resolve().parent / "conftest.py"
    )
    assert spec is not None and spec.loader is not None
    conftest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conftest)

    monkeypatch.setattr(conftest, "running_under_rosetta", lambda: False)
    monkeypatch.setattr(conftest.platform, "machine", lambda: "x86_64")
    assert conftest.rosetta_skip_reason() is None

    monkeypatch.setattr(conftest, "running_under_rosetta", lambda: True)
    assert conftest.rosetta_skip_reason() == "x86_64 Python under Rosetta; use a native arm64 interpreter"
    monkeypatch.setattr(conftest.platform, "machine", lambda: "arm64")
    reason = conftest.rosetta_skip_reason()
    assert reason == conftest.TRANSLATED_CHILDREN_SKIP_REASON
    assert "arm64 Python started by an x86_64 program" in reason
