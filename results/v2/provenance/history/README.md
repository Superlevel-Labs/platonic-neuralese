# Git-object proofs for the commit bindings in `results/v2/`

The files in this directory are evidence. Nothing here is imported, executed or
collected by the test suite. The files under `snapshots/` are historical copies of
experiment scripts stored as text; they are not runnable from this location and are
not the scripts the repository runs today.

Each results file under `results/v2/` names a git commit, a script path and the SHA-256
of that script. This directory lets a reader check those three values against each other
in a repository that does not contain the named commits. The full description, with what
can and cannot be checked, is in `docs/PROVENANCE.md`.

## What is here

| Path | Content |
|---|---|
| `ledger.json` | One row per binding: commit id, path, git blob id, byte count, SHA-256, and where the bytes are. |
| `commits/<commit id>.txt` | A commit object, byte for byte as git stores it: tree id, parent id, author line, committer line, message. |
| `trees/<tree id>.txt` | A tree object, one entry per line in the layout `git ls-tree` prints. Only the trees on the path from a commit to a file named in the ledger are present; no whole historical tree is. |
| `snapshots/<commit id>/<path>.txt` | The bytes of a script at that commit, kept only where they differ from the file at the same path in this repository. No header or footer is added. |

## What a row shows

A `script` row is verified in four steps, each a hash comparison:

1. the commit file, hashed as git hashes a commit object (SHA-1 over `commit <length>`, a zero byte, and the file), gives the commit id;
2. each tree file, rebuilt into git's binary form and hashed the same way, gives the id by which the commit or the parent tree names it, and it lists the next path component;
3. the script bytes, hashed as a git blob, give the id listed in the last tree;
4. the SHA-256 of the same bytes equals the `script_sha256` that the results file records.

The script bytes are the snapshot in this directory when `content` is `snapshot`, and the
file at the same path in this repository when `content` is `head`.

A `capability` row concerns `python/platonic/stats_and_provenance.py`. The gates ask
whether that module, at a given commit, recorded `git_dirty` and `rosetta_translated`.
For these rows steps 1 and 2 are verified down to the blob id, and the row records the
size and SHA-256 of the file, but the file content at those commits is not shipped. The
two flags under `attested` are the maintainer's record of what that file contained. The
gates count these rows as "attested", separately from the rows proven down to the bytes.
Where the module in this repository has exactly the blob id of a row, the gates compare
the recorded size, SHA-256 and flags with that file. In a clone that has the original
history they compare every such row with the file git holds at its commit.

## Checking it

Without git:

    python3 -I -B tools/provenance_proof.py --check

With git, from the repository root (the second command writes one tree object into a
repository's object store, so `<scratch>` is an empty repository made with `git init`
in a new directory outside this one):

    git hash-object -t commit results/v2/provenance/history/commits/<commit id>.txt
    git -C <scratch> mktree --missing < results/v2/provenance/history/trees/<tree id>.txt
    git hash-object results/v2/provenance/history/snapshots/<commit id>/<path>.txt
    shasum -a 256 results/v2/provenance/history/snapshots/<commit id>/<path>.txt

The first prints the commit id, the second the tree id, the third the blob id that the
tree file lists for that path, and the fourth the script SHA-256 in the results file.

## Do not edit

`ledger.json` and the files under `commits/`, `trees/` and `snapshots/` are written by
`tools/provenance_proof.py --export`, which needs a clone that holds every commit named in
`results/v2/`. This `README.md` and `.gitattributes` are hand-written. The gates do not read
them; the test suite only searches them for private paths and forbidden words.

`tools/check_paper_pins.py --check`, `tools/check_report_pins.py --check` and
`tools/refresh_v2_manifest.py --check` fail after each of these changes, with or without
the original history:

- a changed byte in a file under `commits/`, `trees/` or `snapshots/`, or a file added
  anywhere in this directory that no row of `ledger.json` uses;
- `ledger.json` written in another layout or with its rows in another order, or a
  change to one of its three entries beside `bindings`;
- a row added to `ledger.json` that belongs to no results file, whether or not the
  commit, tree and script files it needs are added with it;
- a change to any field of a `script` row, with the one exception named below;
- a change to the kind, commit, path, blob id or `content` of a `capability` row;
- a removed row, whether or not the files only that row used are removed with it, and
  the removal of this whole directory. Without the original history the binding then
  has no source (`ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT`). In a clone that has the
  history the gates read the binding from git, then resolve it again from the files
  here alone, and fail because nothing here covers it (`ERR_PROVENANCE_PROOF_MISSING`).
  `tools/provenance_proof.py --check` fails in both. So does
  `tools/provenance_proof.py --audit`, which runs only in a clone that has the history.

Two kinds of change are not caught everywhere:

- The `content` of a `script` row can be changed from `head` to `snapshot` when a copy of
  the script is added under `snapshots/`. The copy must have the proven bytes, so what the
  row says stays true, and the three checks pass. Only
  `tools/provenance_proof.py --audit` reports this change.
- The `bytes`, `sha256` and `attested` values of a `capability` row describe a file that
  is not shipped. In a clone that has the original history the gates compare them with
  the file git holds at that commit, and a difference makes them fail. Without that
  history they are compared only for a row whose blob id is that of the module in this
  repository, and since that module was last edited there is no such row.
  For each of the four rows a changed `bytes` or `sha256` is then not noticed, and a
  changed flag is noticed only where a results file depends on it. Measured one change
  at a time: changing any one of seven of the eight flags made the gates fail, and
  changing `measures_rosetta_translated` for commit `abd329c` did not
  (`docs/PROVENANCE.md`, section 5, says why).
