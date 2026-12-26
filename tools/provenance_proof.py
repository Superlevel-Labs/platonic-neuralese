#!/usr/bin/env python3
"""Git-object inclusion proofs for the commit bindings in ``results/v2/``.

Each results file names a git commit, a script path and the script's SHA-256. The files
under ``results/v2/provenance/history/`` let a reader check those bindings in a repository
that does not hold the commits: a commit object, the tree objects on the path to the script,
and the script bytes, each of which must hash to the id that names it.

Modes (stdlib only; ``--check`` calls no git):

    python3 -I -B tools/provenance_proof.py --check
        Verify the committed proof files and every binding in results/v2/ against them.
        A missing proof directory, or a binding that no proof row covers, is
        ERR_PROVENANCE_PROOF_MISSING; a proof that does not verify, or a row that
        belongs to no results file, is ERR_PROVENANCE_PROOF_INVALID. In a checkout with
        .git, gates 9 and 10 and the manifest check put the same question, with the same
        codes, for every binding that git history settled.
    python3 -I -B tools/provenance_proof.py --audit
        Only in a clone that holds every commit named in results/v2/ (a clone of the public
        repository does not): rebuild the proof files from git's own objects and require the
        committed files to be byte-identical, including the attested capability flags.
    python3 -I -B tools/provenance_proof.py --export
        For the maintainer, only in such a clone: (re)write the proof files from git history
        (docs/PROVENANCE.md, section 7).
    python3 -I -B tools/provenance_proof.py --write-git-objects [--into OTHER_REPO]
        Opt-in: after verifying them, write the proof's commit, tree and script objects
        into this clone's .git/objects (or OTHER_REPO's) so that tools which ask git
        directly find them. No ref is created.

See docs/PROVENANCE.md.
"""

import posix
import sys

if __name__ == "__main__" and not (sys.flags.isolated and sys.flags.dont_write_bytecode):
    posix.execv(sys.executable, [sys.executable, "-I", "-B", *sys.argv])

sys.dont_write_bytecode = True

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Set, Tuple

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from _pin_hygiene_shared import (
    DEFAULT_ROOT,
    PROVENANCE_HISTORY_REL,
    PROVENANCE_STATE_UNRESOLVED,
    GitObjectProofs,
    ProvenanceProofError,
    build_commit_proof_files,
    decode_git_tree,
    encode_git_tree,
    format_provenance_status_line,
    git_env,
    git_object_id,
    provenance_capability_flags,
    render_proof_ledger,
    verify_provenance_history,
    verify_v2_provenance,
)

_HAND_WRITTEN = frozenset({"README.md", ".gitattributes"})


def _git_cat(root: Path, kind: str, obj_id: str) -> bytes:
    proc = subprocess.run(
        ["git", "cat-file", kind, obj_id],
        cwd=str(root),
        env=git_env(),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ERR_GIT_OBJECT_UNAVAILABLE: git cat-file {kind} {obj_id} failed "
            f"({proc.stderr.decode('utf-8', errors='replace').strip()})"
        )
    return proc.stdout


def _history_dir(root: Path) -> Path:
    return root.joinpath(*PROVENANCE_HISTORY_REL.split("/"))


def _bindings_named_by_results(root: Path) -> Tuple[List[Tuple[str, str, str]], List[str]]:
    """``(kind, commit, path)`` for every binding the gates look at, resolved from git history only."""
    stats: Dict[str, Any] = {}
    verify_v2_provenance(root, stats_out=stats, binding_sources=("history",))
    bindings = stats.get("bindings", {})
    unresolved = sorted(
        f"{commit}:{path}" for (_kind, commit, path), state in bindings.items() if state == PROVENANCE_STATE_UNRESOLVED
    )
    return sorted(bindings.keys()), unresolved


def build_proof_files(root: Path) -> Dict[str, bytes]:
    """Proof files (relative to the history directory) rebuilt from this clone's git objects."""
    if not (root / ".git").exists():
        raise RuntimeError(
            "ERR_NO_GIT_HISTORY: this mode needs a clone that holds every commit named in results/v2/ "
            "(docs/PROVENANCE.md, section 7)"
        )
    keys, unresolved = _bindings_named_by_results(root)
    if unresolved:
        raise RuntimeError(
            "ERR_NO_GIT_HISTORY: this clone's history does not hold every commit named in "
            f"results/v2/ (not found: {', '.join(unresolved)})"
        )
    if not keys:
        raise RuntimeError("ERR_NO_BINDINGS: results/v2/ names no commit binding")

    out: Dict[str, bytes] = {}
    rows: List[Dict[str, Any]] = []
    for kind, commit, rel_path in keys:
        if len(commit) != 40 or commit != commit.lower():
            raise RuntimeError(f"ERR_ABBREVIATED_COMMIT: results name commit {commit!r}; 40 lowercase hex digits needed")
        commit_body = _git_cat(root, "commit", commit)
        if git_object_id("commit", commit_body) != commit:
            raise RuntimeError(f"ERR_GIT_OBJECT_ID: commit {commit} does not hash to its id")
        first_line = commit_body.split(b"\n", 1)[0].decode("ascii")
        if not first_line.startswith("tree "):
            raise RuntimeError(f"ERR_GIT_OBJECT_FORMAT: commit {commit} has no leading tree line")
        tree_id = first_line[5:]
        trees: Dict[str, List[Tuple[str, str, str]]] = {}
        parts = rel_path.split("/")
        blob_id: Optional[str] = None
        for idx, part in enumerate(parts):
            raw_tree = _git_cat(root, "tree", tree_id)
            entries = decode_git_tree(raw_tree)
            if encode_git_tree(entries) != raw_tree or git_object_id("tree", raw_tree) != tree_id:
                raise RuntimeError(f"ERR_GIT_OBJECT_ID: tree {tree_id} does not round-trip to its id")
            trees[tree_id] = entries
            table = {name: (mode, sha_hex) for mode, name, sha_hex in entries}
            if part not in table:
                raise RuntimeError(f"ERR_PATH_NOT_IN_COMMIT: {commit}:{rel_path} (no entry {part!r})")
            mode, sha_hex = table[part]
            if idx == len(parts) - 1:
                if mode not in ("100644", "100755"):
                    raise RuntimeError(f"ERR_PATH_NOT_A_FILE: {commit}:{rel_path} has mode {mode}")
                blob_id = sha_hex
            else:
                tree_id = sha_hex
        assert blob_id is not None
        content = _git_cat(root, "blob", blob_id)
        if git_object_id("blob", content) != blob_id:
            raise RuntimeError(f"ERR_GIT_OBJECT_ID: blob {blob_id} does not hash to its id")
        row: Dict[str, Any] = {
            "kind": kind,
            "commit": commit,
            "path": rel_path,
            "blob_id": blob_id,
            "sha256": hashlib.sha256(content).hexdigest(),
            "bytes": len(content),
        }
        snapshots: Dict[str, bytes] = {}
        if kind == "capability":
            # The content of this module is not shipped: only its blob id, size and digest,
            # and what it measured, which --audit re-derives from the real file.
            d_cap, r_cap = provenance_capability_flags(content)
            row["content"] = "withheld"
            row["attested"] = {"measures_git_dirty": d_cap, "measures_rosetta_translated": r_cap}
        else:
            head_path = root.joinpath(*parts)
            if head_path.is_file() and not head_path.is_symlink() and head_path.read_bytes() == content:
                row["content"] = "head"
            else:
                snap_rel = f"snapshots/{commit}/{rel_path}.txt"
                row["content"] = "snapshot"
                row["snapshot"] = snap_rel
                snapshots[snap_rel] = content
        rows.append(row)
        out.update(build_commit_proof_files(commit_body, trees, snapshots))
    out["ledger.json"] = render_proof_ledger(rows)
    return out


def _on_disk_proof_files(root: Path) -> Dict[str, bytes]:
    hist = _history_dir(root)
    found: Dict[str, bytes] = {}
    if not hist.is_dir():
        return found
    for dirpath, dirnames, filenames in os.walk(hist):
        dirnames.sort()
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            rel = fpath.relative_to(hist).as_posix()
            if rel in _HAND_WRITTEN:
                continue
            found[rel] = b"" if fpath.is_symlink() else fpath.read_bytes()
    return found


def run_export(root: Path) -> int:
    files = build_proof_files(root)
    hist = _history_dir(root)
    stale = sorted(set(_on_disk_proof_files(root)) - set(files))
    written = 0
    for rel, content in sorted(files.items()):
        dest = hist.joinpath(*rel.split("/"))
        if dest.is_file() and not dest.is_symlink() and dest.read_bytes() == content:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        written += 1
    for rel in stale:
        hist.joinpath(*rel.split("/")).unlink()
    errs = verify_provenance_history(root)
    if errs:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print(
        f"[OK] export: {len(files)} proof files under {PROVENANCE_HISTORY_REL}/ "
        f"({written} written, {len(files) - written} unchanged, {len(stale)} stale removed)"
    )
    return 0


def run_audit(root: Path) -> int:
    expected = build_proof_files(root)
    actual = _on_disk_proof_files(root)
    problems: List[str] = []
    for rel in sorted(set(expected) | set(actual)):
        if rel not in actual:
            problems.append(f"ERR_PROOF_AUDIT_MISSING: {PROVENANCE_HISTORY_REL}/{rel} is not committed")
        elif rel not in expected:
            problems.append(f"ERR_PROOF_AUDIT_EXTRA: {PROVENANCE_HISTORY_REL}/{rel} is not derived from git history")
        elif expected[rel] != actual[rel]:
            problems.append(f"ERR_PROOF_AUDIT_DIFFERS: {PROVENANCE_HISTORY_REL}/{rel} differs from git's own object")
    problems.extend(verify_provenance_history(root))
    if problems:
        for e in problems:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    proofs = GitObjectProofs(root)
    n_att = sum(1 for key in proofs.rows if key[0] == "capability")
    print(
        f"[OK] audit: {len(expected)} proof files are byte-identical to an export from this clone's "
        f"git objects; {n_att} attested capability rows match the file content held by git"
    )
    return 0


def run_check(root: Path) -> int:
    hist = _history_dir(root)
    if not hist.is_dir():
        print(f"[FAIL] ERR_PROVENANCE_PROOF_MISSING: {PROVENANCE_HISTORY_REL}/ not found", file=sys.stderr)
        return 1
    proofs = GitObjectProofs(root)
    if proofs.load_error is not None:
        print(f"[FAIL] ERR_PROVENANCE_PROOF_INVALID: {proofs.load_error}", file=sys.stderr)
        return 1
    failed = False
    for (kind, commit, rel_path), row in sorted(proofs.rows.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
        try:
            if kind == "script":
                sha = proofs.script_sha256(commit, rel_path)
                if sha is None:
                    failed = True
                    print(f"[FAIL] script     {commit} {rel_path}: file is missing from this tree", file=sys.stderr)
                    continue
                where = "snapshot" if row["content"] == "snapshot" else "file in this tree"
                print(f"proven     {commit} {rel_path} sha256={sha} ({where})")
            else:
                flags = proofs.capability_flags(commit)
                assert flags is not None
                print(
                    f"attested   {commit} {rel_path} blob id {row['blob_id']} proven by the commit; "
                    f"content not shipped; recorded: git_dirty measured={flags[0]}, "
                    f"rosetta_translated measured={flags[1]}"
                )
        except ProvenanceProofError as exc:
            failed = True
            print(f"[FAIL] ERR_PROVENANCE_PROOF_INVALID: {exc}", file=sys.stderr)
    stats: Dict[str, Any] = {}
    errs = verify_v2_provenance(root, stats_out=stats, binding_sources=("proof",))
    print(format_provenance_status_line(stats))
    if errs or failed:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    n_script = sum(1 for key in proofs.rows if key[0] == "script")
    n_cap = len(proofs.rows) - n_script
    print(
        f"[OK] provenance_proof --check passed without git: {n_script} script bindings proven down to "
        f"the script bytes, {n_cap} capability rows proven down to a blob id (attested)"
    )
    return 0


def run_write_git_objects(root: Path, into: Optional[Path] = None) -> int:
    """Write the verified proof objects of ``root`` into the object store of ``into`` (default ``root``)."""
    target = into if into is not None else root
    if not (target / ".git").exists():
        print(f"[FAIL] ERR_NO_GIT_DIR: --write-git-objects needs a git repository at {target.name}/", file=sys.stderr)
        return 1
    errs = verify_provenance_history(root)
    if errs:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    proofs = GitObjectProofs(root)
    objects: List[Tuple[str, str, bytes]] = []
    seen: Set[str] = set()
    hist = _history_dir(root)
    for (kind, commit, rel_path), row in sorted(proofs.rows.items()):
        if commit not in seen:
            seen.add(commit)
            objects.append(("commit", commit, (hist / "commits" / f"{commit}.txt").read_bytes()))
        tree_id = proofs.commit_root_tree(commit)
        parts = rel_path.split("/")
        for idx, part in enumerate(parts):
            table = proofs.tree(tree_id)
            if tree_id not in seen:
                seen.add(tree_id)
                # dict order is the stored entry order of the verified text form
                objects.append(("tree", tree_id, encode_git_tree([(m, n, s) for n, (m, s) in table.items()])))
            if idx < len(parts) - 1:
                tree_id = table[part][1]
        if kind == "script" and row["blob_id"] not in seen:
            if proofs.script_sha256(commit, rel_path) is None:
                print(f"[FAIL] ERR_PROVENANCE_PROOF_INVALID: {rel_path} is missing from this tree", file=sys.stderr)
                return 1
            seen.add(row["blob_id"])
            src = hist.joinpath(*row["snapshot"].split("/")) if row["content"] == "snapshot" else root.joinpath(*parts)
            objects.append(("blob", row["blob_id"], src.read_bytes()))
    for kind, obj_id, body in objects:
        if git_object_id(kind, body) != obj_id:
            print(f"[FAIL] ERR_PROVENANCE_PROOF_INVALID: {kind} {obj_id} does not hash to its id", file=sys.stderr)
            return 1
    for kind, obj_id, body in objects:
        proc = subprocess.run(
            ["git", "hash-object", "-t", kind, "-w", "--stdin"],
            cwd=str(target),
            env=git_env(),
            input=body,
            capture_output=True,
            check=False,
        )
        got = proc.stdout.decode("ascii", errors="replace").strip()
        if proc.returncode != 0 or got != obj_id:
            print(
                f"[FAIL] ERR_GIT_HASH_OBJECT: {kind} {obj_id}: rc={proc.returncode} out={got!r} "
                f"err={proc.stderr.decode('utf-8', errors='replace').strip()!r}",
                file=sys.stderr,
            )
            return 1
    n_by_kind = {k: sum(1 for kind, _i, _b in objects if kind == k) for k in ("commit", "tree", "blob")}
    print(
        f"[OK] wrote {len(objects)} verified objects into .git/objects ({n_by_kind['commit']} commits, "
        f"{n_by_kind['tree']} trees, {n_by_kind['blob']} script blobs). No ref points at them: they are "
        "unreachable, git's garbage collection may delete them, and they are not sent by git push."
    )
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Repository root path")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify the committed proofs; needs no git")
    mode.add_argument("--audit", action="store_true", help="Compare the committed proofs with git's own objects")
    mode.add_argument("--export", action="store_true", help="Write the proof files from git history")
    mode.add_argument(
        "--write-git-objects",
        action="store_true",
        help="Write the verified proof objects into this clone's .git/objects (opt-in)",
    )
    parser.add_argument(
        "--into",
        type=Path,
        default=None,
        help="With --write-git-objects: write into the object store of this other git repository instead",
    )
    args = parser.parse_args(argv)
    if args.into is not None and not args.write_git_objects:
        parser.error("--into is only used with --write-git-objects")
    root = args.root.resolve()
    try:
        if args.check:
            return run_check(root)
        if args.audit:
            return run_audit(root)
        if args.export:
            return run_export(root)
        return run_write_git_objects(root, args.into.resolve() if args.into is not None else None)
    except RuntimeError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
