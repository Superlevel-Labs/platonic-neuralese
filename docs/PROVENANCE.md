# Provenance: what the results files bind, and how to check it

This note is for a reader who has this repository and nothing else. It says what the
files under `results/v2/` claim about where they came from, which of those claims the
repository lets you check, how to check them, and which claims cannot be checked from
the repository at all.

Sections 1 to 9 describe the checks. Section 10 is the record of the runs: commits,
dates, machines, reused files and dataset digests. Section 11 lists the steps that are
needed after a script was changed or a result was added.

## 1. What a results file claims

Every results file under `results/v2/` has a `provenance` block. Three of its fields
belong together:

- `git_commit`: the id of the git commit the producing checkout was at;
- `script_path`: the script that wrote the file;
- `script_sha256`: the SHA-256 of that script's bytes.

The claim is: *at commit `git_commit`, the file at `script_path` had SHA-256
`script_sha256`.* Merged files carry the same triple once more for each tier they were
merged from (`local_git_commit` / `local_script_sha256`, `frontier_git_commit` /
`frontier_script_sha256`).

Across all results files this comes to four commits and thirteen (commit, script) pairs:

| Commit | Named by | Scripts bound |
|---|---|---|
| `abd329c2e896e546deea00328df5e02979af8be7` | the five frontier tier inputs in `results/v2/tiers/` | `experiments/v2/exp1` to `exp4` |
| `91ae8ef4534aad844160181ef7b06b6b21900164` | the five local tier inputs (the experiment 4 one as `summary_recomputed_git_commit`) and `results/v2/runtime_benchmarks.json` | `experiments/v2/exp1` to `exp4`, `tools/run_runtime_benchmarks.py` |
| `f37046672fe482d34cbe829345ecfa3a24b03e65` | the merged files of experiments 1, 2 and 4 and the bridge fixture | `experiments/v2/exp1`, `exp2`, `exp4` |
| `e1d9c5f2f2b7e477dbbf2cfa8b1b18e42f173430` | the merged file of experiment 3 | `experiments/v2/exp3` |

There is one more kind of check, called a capability check here. Some provenance fields
(`git_dirty`, `rosetta_translated`) were added to `python/platonic/stats_and_provenance.py`
after the earliest runs. A results file may mark such a field as not measured only if the
module at its commit did not record it, and may carry a value for it only if the module
at its commit did. So for each of the four commits the gates ask what that module
contained at that commit. That makes four capability checks, and seventeen commit
bindings in total.

## 2. Why the commits are not in this repository's history

The four commit ids are ids in the development history of this project. That history is
kept in a private archive. The public repository begins with one new commit and does not
contain the four, so `git show <commit>:<path>` cannot answer for them there. The ids in
the results files were not rewritten: changing them would change the bytes of the results
files and make them name commits that the machines never had checked out.

Instead, the repository ships the git objects that tie each commit id to each script, in
`results/v2/provenance/history/`. A git commit id is the SHA-1 of the commit object. The
commit object names a tree by its SHA-1, a tree lists its entries by their SHA-1, and a
file's entry is the SHA-1 of its content. Given the commit object, the trees on the path
to one file, and the file, anyone can recompute every hash and compare. That directory
holds:

- `commits/<commit id>.txt`: the four commit objects, byte for byte;
- `trees/<tree id>.txt`: the tree objects on the paths from those commits to the bound
  files, one entry per line in the layout `git ls-tree` prints. No whole historical tree
  is included;
- `snapshots/<commit id>/<path>.txt`: the script bytes at that commit, kept only where
  they differ from the file at the same path in this repository (five files);
- `ledger.json`: one row per binding, saying which commit, which path, the blob id, the
  size, the SHA-256, and whether the bytes are a snapshot or the file in this repository.

These files are not listed in `results/v2/provenance/manifest.json`; they are checked by
their own hashes.

## 3. What the gates verify in each kind of checkout

`tools/check_paper_pins.py --check`, `tools/check_report_pins.py --check` and
`tools/refresh_v2_manifest.py --check` all call the same verifier
(`verify_v2_provenance` in `tools/_pin_hygiene_shared.py`). For each binding it uses the
first source that has the commit:

1. the git history of the checkout (`git show <commit>:<path>`);
2. the proof files in `results/v2/provenance/history/`, verified in Python with SHA-1
   and SHA-256 only. In the public repository every binding is settled this way.

Each gate prints one line saying how many bindings were settled by which source. The
proof files that are present are verified on every run, whichever source settles the
bindings. Where git can show `python/platonic/stats_and_provenance.py` at one of the
commits, the gates also compare that commit's capability row in `ledger.json` (blob id,
size, SHA-256 and the two recorded flags, section 5) with the file git shows.

In a checkout that has a `.git` directory the three gates put one more question. Every
binding that git history settled is resolved a second time from the proof files alone,
as `tools/provenance_proof.py --check` resolves it (section 4), and the gate fails if
the proof files do not cover it or hold another script than git showed. A second line
reports the counts. There are two reasons. First, a release without the history is
prepared in a clone that has it: without this second pass, the gates of that clone would
pass while the proof directory was incomplete or absent, and the first checkout to notice
would be one without the history. Second, git can show an object that does not match its
id: without this second pass, a changed object in `.git` could stand in for the script of
a commit.

**The public repository**, like every repository that starts at a new root commit, and
**an export with no `.git`** (for example a ZIP download). No binding can be read from
git, so there is no second line. All thirteen script bindings are verified from the proof
files down to the script bytes. The four capability checks are verified down to the blob
id of the module and then rest on a recorded statement (section 5):

    provenance: 17 commit bindings (13 script, 4 capability); 0 by git history, 13 by committed git-object proofs, 4 attested (results/v2/provenance/history/)

Before this line the manifest check prints one more:

    [manifest] note: git_commit: which of e1d9c5f, f370466 is newest was not decided (their ancestry is not in the git history available here); kept the committed value e1d9c5f

This is a note and not an error. The manifest names the newest merge commit. The proof files
do not show which of these two commits is the newer one (section 8), so the tool keeps the
value that the manifest already has.

**A clone that has the original history**, such as the maintainer's archive. Every
binding is read from git, and every binding is also covered by the proof files:

    provenance: 17 commit bindings (13 script, 4 capability); 17 by git history, 0 by committed git-object proofs, 0 attested (results/v2/provenance/history/)
    provenance: the 17 bindings read from git history were also checked against the committed git-object proofs alone: 13 by proof, 4 attested

A clone made with `git clone --depth 1` from a clone that has the original history does
not hold the four commits either. Measured in one such clone: the three gates passed
with the line of the public repository, and `tools/run_runtime_benchmarks.py --check`
(described at the end of this section) failed with
`ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT`.

Which error a gate reports:

- `ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT`: a binding has neither source. That
  includes a commit whose objects are only partly in the clone: if git holds the commit
  object, the commit's tree lists the provenance module, git cannot show the module's
  bytes and no proof row covers the commit, the capability check is not settled.
- `ERR_PROVENANCE_PROOF_MISSING`: git history settles a binding and the proof files do
  not cover it, because the proof directory is absent or no ledger row names that
  commit and path. This is the second pass, so only a checkout with a `.git` directory
  reports it from the gates. The same state in a checkout without the history is the
  case above.
- `ERR_PROVENANCE_PROOF_INVALID`: a proof file is present but does not verify, or a row
  of `ledger.json` belongs to no results file. An invalid proof is never treated as a
  missing one.
- `ERR_PROVENANCE_COMMIT_SCRIPT_MISMATCH`: the recorded `script_sha256` differs from
  the script the commit holds, or git shows another script for the commit than the proof
  files hold.

The test suite (`python/tests/test_provenance_proofs.py`) copies the repository into
each of the three situations and checks that the two pin gates and the manifest check
pass, and that each of the following changes makes all three fail in all three
situations:

- a changed `script_sha256` in a results file, with every dependent digest and the
  manifest brought up to date;
- one changed byte in a snapshot, in a commit object, or in a tree object;
- the rows of `ledger.json` in another order;
- a row added to `ledger.json` for a commit that no results file names, with a commit,
  trees and a script file of its own;
- the proof directory moved away;
- one script row removed from `ledger.json` together with the snapshot only it used;
- one capability row removed together with the tree files only it used.

After the last three, nothing that is left in the proof directory is wrong; it covers
less than the results files name. The copy with the original history then fails with
`ERR_PROVENANCE_PROOF_MISSING` and the other two with
`ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT`. The copies with the original history are
skipped, with the reason printed, when the checkout running the tests does not have
that history. In the public repository eleven tests are skipped for this reason. A
repository in which the step of section 6 was run counts as not having the history: the
four commit objects are then present, but git cannot walk back from them and cannot read
every file the ledger names at them.

One tool is outside this scheme. `tools/run_runtime_benchmarks.py --check` has its own
`git show` check and cannot be edited without invalidating the benchmark record, which
binds that script's SHA-256. It imports NumPy. Run on its own, with
`uv run --group experiments python -I -B tools/run_runtime_benchmarks.py --check`:

- in the public repository, and in every other one that starts at a new root commit, it
  fails with `ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT`, and the advice it prints
  (`git fetch --unshallow`) does not apply there. Section 6 describes a step after which
  it passes;
- in an export with no `.git` it does not check the commit binding at all and still
  prints `[OK]`;
- in a clone with the original history it verifies the binding from git.

The binding of `results/v2/runtime_benchmarks.json` is one of the thirteen that the
shared verifier checks, so the three gates above cover it in every situation.

## 4. Checking it yourself

With the repository's tool, which needs Python and runs no git command, inside a git
checkout or outside one:

    python3 -I -B tools/provenance_proof.py --check

It reads no binding from git history, so it prints the same counts in every kind of
checkout. It prints one line per binding and ends with

    [OK] provenance_proof --check passed without git: 13 script bindings proven down to the script bytes, 4 capability rows proven down to a blob id (attested)

It fails with `ERR_PROVENANCE_PROOF_MISSING` when the proof directory is absent or no
ledger row covers a binding, and with `ERR_PROVENANCE_PROOF_INVALID` when a proof file
does not verify or a ledger row belongs to no results file.

Without trusting any code in this repository, one binding at a time. The example is the
frontier tier of experiment 1 (`results/v2/tiers/alignment_and_controls_frontier.json`).
The first command needs git but no repository:

    git hash-object -t commit results/v2/provenance/history/commits/abd329c2e896e546deea00328df5e02979af8be7.txt

prints `abd329c2e896e546deea00328df5e02979af8be7`. So does plain Python, which shows what
the hash is taken over:

    python3 -c "import hashlib,sys; b=open(sys.argv[1],'rb').read(); print(hashlib.sha1(b'commit %d\0' % len(b) + b).hexdigest())" results/v2/provenance/history/commits/abd329c2e896e546deea00328df5e02979af8be7.txt

The first line of that commit file is `tree 8bcd438cda70a9e4d2bd5344d89a887c09241dce`.
`git mktree` rebuilds a tree object from its listing and prints its id. It writes the
object into a repository, so point it at an empty scratch one (`git init <scratch>` with
a new directory outside this repository):

    git -C <scratch> mktree --missing < results/v2/provenance/history/trees/8bcd438cda70a9e4d2bd5344d89a887c09241dce.txt

prints `8bcd438cda70a9e4d2bd5344d89a887c09241dce`. That tree file has the line
`040000 tree 464dd4d52e250ddfa91926e61ae162ea417a16a7	experiments`; the file
`trees/464dd4d5….txt` lists `v2` as tree `770298cf63d66d7ee3229c20b8a4074c2f17eed6`; and
`trees/770298cf….txt` lists `exp1_alignment_and_controls.py` as blob
`78ad0e3024f8fd8b76c9a9cfca1627a8acb07e59`. Each of those two tree files gives its own id
when checked with `git mktree --missing` in the same way. Last:

    git hash-object results/v2/provenance/history/snapshots/abd329c2e896e546deea00328df5e02979af8be7/experiments/v2/exp1_alignment_and_controls.py.txt
    shasum -a 256 results/v2/provenance/history/snapshots/abd329c2e896e546deea00328df5e02979af8be7/experiments/v2/exp1_alignment_and_controls.py.txt

print `78ad0e3024f8fd8b76c9a9cfca1627a8acb07e59` and
`f60de20a17559eedc3cc71ec8132bdceb4e73238733e1a78a6f13e07749fc38f`. The second value is
the `script_sha256` recorded in the results file.

For a row whose `content` is `head` in `ledger.json`, the script bytes are the file at
that path in this repository, and the last two commands are run on that file. If such a
file is ever edited, the check fails until the old bytes are exported as a snapshot
(section 7).

## 5. The four attested rows

For the capability checks the proof files verify, for each of the four commits, the
chain from the commit id to the blob id of `python/platonic/stats_and_provenance.py` at
that commit, and `ledger.json` records that file's size and SHA-256. The file's bytes at
those commits are not included in this repository; shipping no historical version of
that module was a release decision. What the gates use is two recorded flags per commit
under `attested` in `ledger.json`: whether that version of the module contained the
text `git_dirty`, and whether it contained `rosetta_translated`. These flags are the
maintainer's statement. The gates report these rows as "attested" and count them
separately from the rows proven down to the bytes.

Two things limit how much trust this asks for:

- Where the module in this repository has exactly the blob id proven for a commit, it is
  that commit's file, and the gates compare the recorded size, SHA-256 and flags with
  the file. A difference is an error. When this note was first written that was the case
  for commit `e1d9c5f`. The module has been edited since: its blob id is now that of
  none of the four rows, and all four rest on the recorded values alone.
- Anyone who is later given a historical version of the module can check it against the
  recorded blob id and SHA-256.

What a repository without the original history cannot notice follows from this. For a
row whose file it does not hold, a changed size or SHA-256 in `ledger.json` passes the
gates, and a changed flag makes them fail only where a results file depends on that
flag. Measured with all four rows in that state, one change at a time, in a repository
that starts at a new root commit and in an export with no `.git`: a changed size or a
changed SHA-256 passed the three gates for each of the four rows; changing any one of
seven of the eight flags made them fail; and changing `measures_rosetta_translated` for
commit `abd329c` from false to true did not. The gates use that flag only to reject a
results file that carries `rosetta_translated` although its commit did not record the
field, so the changed flag removes that check and fails nothing.

A clone that has the original history reads the module from git and does not rely on
the recorded flags. Its gates compare the blob id, size, SHA-256 and flags of all four
rows with the file git holds at each commit, and fail with
`ERR_PROVENANCE_PROOF_INVALID` on a difference. Measured there: each of the same
sixteen changes made the three gates fail. There the maintainer can also run
`python3 -I -B tools/provenance_proof.py --audit`, which rebuilds every proof file from
git's own objects, requires the committed files to be identical, and compares the
attested flags with the real file content at each commit.

## 6. Optional: letting git answer for the four commits

In a repository that starts at a new root commit, such as a clone of the public one, this
command writes the shipped commit objects, tree objects and script blobs into
`.git/objects` after verifying them:

    python3 -I -B tools/provenance_proof.py --write-git-objects

It printed, in a test repository of that kind:

    [OK] wrote 31 verified objects into .git/objects (4 commits, 17 trees, 10 script blobs). No ref points at them: they are unreachable, git's garbage collection may delete them, and they are not sent by git push.

After it, `git cat-file -t 91ae8ef4534aad844160181ef7b06b6b21900164` prints `commit`,
`git show <commit>:<script path>` prints the script for each of the thirteen script
bindings, and the benchmark check of section 3 passes. The gates then read the
thirteen script bindings from git and, because the repository has a `.git` directory,
also resolve them from the proof files (section 3). A capability check is read from git
only for a commit whose version of the module is byte-identical to the file in this
repository, because only then does the repository hold that file. That is so for none
of the four commits now (section 5), and the gates printed, in that test repository:

    provenance: 17 commit bindings (13 script, 4 capability); 13 by git history, 0 by committed git-object proofs, 4 attested (results/v2/provenance/history/)
    provenance: the 13 bindings read from git history were also checked against the committed git-object proofs alone: 13 by proof, 0 attested

In an earlier state of the repository, in which the module was still the file of commit
`e1d9c5f`, the first line read
`14 by git history, 0 by committed git-object proofs, 3 attested`. `--into <directory>`
writes into another existing git repository instead of the current one.

For the commits whose module git cannot show after this step, the capability check still
rests on the proof row: the commit object alone is not read as evidence of what the
module contained. The tests that need the original history stay skipped after the step
(section 3).

Limits of this step:

- It changes nothing that is tracked and creates no branch or tag. The objects are
  unreachable: no branch, tag or commit of the repository leads to them. Measured in a
  test repository of that kind, when this note was first written and again after the
  second pass of section 3 was added: `git push` into an empty repository did not send
  them, and neither did `git clone --no-local` or a clone from a `file://` address. A plain
  `git clone` of the local directory did carry them, because that kind of clone copies
  the object directory as it is. In every other clone the step has to be repeated.
- Git's garbage collection deletes them. Measured in the same repository: `git gc` run
  directly after the step left them in place, and `git gc --prune=now` deleted them.
  After that, `tools/run_runtime_benchmarks.py --check` failed again with
  `ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT`, and the three gates passed from the proof
  files, as they did before the step. `git help gc` gives two weeks as the default age
  after which unreachable objects are pruned, and says that git runs this collection on
  its own after some commands. So the step may have to be repeated later in the same
  clone.
- Three of the four commits name a parent that is not shipped. The fourth, `f370466`,
  names `91ae8ef`, which is one of the four, and the parent of `91ae8ef` is not shipped.
  `git cat-file` and `git show <commit>:<path>` work on all four; commands that walk
  history from them (`git log`, `git merge-base`) stop with an error at the first missing
  parent. Nothing in the repository's own history descends from them.
- The historical versions of `python/platonic/stats_and_provenance.py` are not written,
  because they are not shipped. `git show` works for that module only at a commit whose
  version is byte-identical to the file in this repository. In the test repository of
  the start of this section it failed for the module at each of the four commits.
- Whole historical checkouts cannot be reconstructed. Only the trees on the paths to the
  bound files are present.

## 7. For the maintainer: exporting proofs

The proof files are written by

    python3 -I -B tools/provenance_proof.py --export

which needs a clone that holds every commit named in the results files, and refuses to
run elsewhere (`ERR_NO_GIT_HISTORY`). It reads the bindings from the results files, so
after a new run or a new merge it adds the objects for the new commit. `--audit`
(section 5) is the check to run before committing an export.

The commits of the present results are in the private archive of the development history,
and the commit of a new result is in the public repository. So one clone has to hold
both. Make a scratch clone of the public repository and fetch the archive into it:

    git clone <public repository> <scratch>
    git -C <scratch> fetch <archive> '+refs/heads/*:refs/remotes/archive/*'

The scratch clone does not take over a `user.name` and `user.email` that are set only in
your own clone. If you use such settings, set them in the scratch clone as well: the export
copies the new commit with its author and committer lines into a proof file.

If the new commits are not in the public repository yet, bring them into the scratch clone
first. The first command takes them from a branch of your own clone, for example the staging
commit of a new pod run. The second takes them from a pull request on GitHub:

    git -C <scratch> pull --ff-only <own clone> <branch>
    git -C <scratch> pull --no-rebase --no-ff --no-edit origin pull/<number>/head

Carry out the steps of section 11 in the scratch clone, its two commits included. Then
fetch only the branch with the new commits into your own clone of the public repository,
and check it out there:

    git fetch <scratch> main:new-results
    git checkout new-results

Run the gates there once more before you delete the scratch clone. Gates 9 and 10 and the
manifest check read the files in the directory. In the scratch clone they pass even when a
new proof file was left out of the commit; in your own clone they fail then.

Do not push from the scratch clone, because it holds the private history, and delete it
at the end. Do not start a GPU run from it either: the launchers upload the `.git` directory.
The archive itself has to be kept: proofs for its commits cannot be exported without it.

Measured on 2026-12-25 with a repository made of one new commit: `--audit` stopped with
`ERR_NO_GIT_HISTORY`. In a clone of it into which the development history had been
fetched, `--audit` passed and `--export` had nothing to write (27 files unchanged). The
steps of section 11 were then carried out there for a new commit of that repository.
After them the three gates passed in this clone and also in the first repository, which
had fetched the new branch and still did not hold the development history. They counted
16 bindings then. In the first repository git settled 5 of them, the proof files settled
9 down to the script bytes, and 2 rested on a recorded statement.

In a clone that holds all the commits, the three gates fail with
`ERR_PROVENANCE_PROOF_MISSING` from the moment a results file names a commit and path
that no ledger row covers until the export has been run (section 3). Rows for a commit
that the results files no longer name make the three gates fail with
`ERR_PROVENANCE_PROOF_INVALID` in the same way, until the export removes them. The order
after a new run or a new merge is therefore: write the
manifest with `python3 -I -B tools/refresh_v2_manifest.py`, whose writing mode verifies
the bindings and does not ask for the proof files; run `--export`; run `--audit`; then
run the gates. Measured in a clone with the history, after one script row and its
snapshot had been removed from the proof directory: the manifest tool's writing mode
exited 0; its `--check` exited 1 and named the binding that was not covered; `--export`
printed

    [OK] export: 27 proof files under results/v2/provenance/history/ (2 written, 25 unchanged, 0 stale removed)

and `--audit` and the manifest tool's `--check` then passed.

The five scripts whose hashes are recorded (`experiments/v2/exp1` to `exp4` and
`tools/run_runtime_benchmarks.py`) are the content of eight ledger rows as they stand in
this repository. Editing one of them makes those rows fail
(`ERR_PROVENANCE_PROOF_INVALID`) until an export has stored the earlier bytes as
snapshots.
`README.md` and `.gitattributes` in the proof directory are hand-written. The gates do
not read them; the test suite only searches them for private paths and forbidden words.
Every other file there is generated, and `--export` writes any of them that
is missing: run in a clone with the history after `ledger.json`, `commits/`, `trees/`
and `snapshots/` had been deleted, it printed `27 written, 0 unchanged, 0 stale
removed` and left the directory byte-identical to the committed one. The two
hand-written files it does not restore. Which hand edits of a generated file the gates
catch, and which two kinds they do not catch everywhere, is listed in that
`README.md` under "Do not edit".

A results file can only name a commit that exists before the results are committed. A
repository with a single commit therefore cannot hold a result that names that same
commit.

## 8. What can and cannot be checked

Checkable from this repository, with SHA-1 and SHA-256 and nothing else:

- that each of the four commit ids is the hash of the shipped commit object;
- that the commit's tree held, at the bound path, a file whose bytes are shipped (or are
  the file in this repository) and whose SHA-256 is the `script_sha256` in the results
  file;
- that each commit's tree held a file with the recorded blob id at
  `python/platonic/stats_and_provenance.py`;
- what each commit object says about itself: its tree, its parent id, its author and
  committer lines with their timestamps, and its message. The four commit objects are
  published as they are, including those lines. From them one ancestry fact follows:
  `f370466` names `91ae8ef` as its parent. The order of the other commits is not shown
  by these objects;
- that the tree objects fix the hash of every sibling entry on those paths, so any other
  file of those commits that is disclosed later can be checked against them.

Not checkable from this repository, and not checkable from the original history either:

- that the numbers in a results file were produced by running that script. The files
  are records written by the scripts; nothing in the repository replays the runs;
- that the run happened on the hardware the file names, or on the date it names. Git
  timestamps and the timestamps inside the results files are self-declared;
- that modules imported by a script were at the same commit. Only the scripts of
  experiments 1 to 4 and the benchmark script are bound by a recorded hash;
- that a commit was ever pushed anywhere, or when;
- the content of the caches and checkpoints that some runs reused. The results files
  mark such reuse for the local parts (`local_cache_legacy`, `local_provenance_legacy`
  and related fields), but not the reuse within the rented session (section 10.5). The
  reused data is not in the repository.

Two caveats about the hashes:

- Git object ids here are SHA-1. Published collision attacks on SHA-1 need an author who
  prepares both colliding files in advance. That caveat applies equally to a full clone.
  The script bytes are also bound by SHA-256, from the results file.
- The proof shows what a commit contained. It does not show that the commit is part of
  any published history.

## 9. Test constants in two snapshot files

The two shipped copies of the experiment 3 script
(`snapshots/abd329c2e896e546deea00328df5e02979af8be7/experiments/v2/exp3_adaptive_stego_and_hybrid_bus.py.txt`
and
`snapshots/91ae8ef4534aad844160181ef7b06b6b21900164/experiments/v2/exp3_adaptive_stego_and_hybrid_bus.py.txt`)
contain, as the script at those commits did and as the current script does, two
hard-coded constants: an Ed25519 signing seed and a dither key. They are published in
plain text, here and in the current script, so they are not secrets and must not be
reused as keys. The snapshot files cannot be edited to label them, because their bytes
are what the hash check covers.

## 10. Record of the runs behind the committed results

This section says which run produced which results file: the commit, the date, the
machine, and the stored data that the run used again. It is the maintainer's record.
Section 8 says which parts of such a record can be checked and which cannot. All dates
are in UTC and in the year 2026.

Three words in it are values of the field `tier` in the results files. The *local* part
of an experiment ran on a workstation with one NVIDIA RTX 4000 Ada Generation GPU. The
*frontier* part, with the larger models, ran on a rented machine with two NVIDIA H100
80GB HBM3 GPUs. A *merged* file joins the two parts. The merged files are the files
directly under `results/v2/`, except `runtime_benchmarks.json`. The parts are kept as
well, as ten files `results/v2/tiers/*_local.json` and `results/v2/tiers/*_frontier.json`,
and are called part files here.

### 10.1 Overview

| Results | Commit | Date | Machine | Not recorded |
|---|---|---|---|---|
| frontier parts of experiments 1 to 4 and of the bridge fixture | `abd329c` | 19 and 20 November | rented, two H100 | whether the working tree was clean (10.5) |
| local parts of experiments 1 to 3 and of the bridge fixture | `91ae8ef` | 22 November, from files stored on 17 and 18 November | workstation, RTX 4000 Ada | which code wrote the stored files (10.3) |
| local part of experiment 4 | none | 18 November, by the dates of the stored files | workstation, RTX 4000 Ada | which code ran (10.4) |
| speed of the receipt verifier (`runtime_benchmarks.json`) | `91ae8ef` | 22 November | Apple M2 Max | |
| merged files of experiments 1, 2 and 4 and of the bridge fixture | `f370466` | 22 November | Apple M2 Max | |
| merged file of experiment 3 | `e1d9c5f` | 22 November | Apple M2 Max | |

No results file records when it was written. The dates come from the log of the rented
session, from the dates of the stored files, and from the commits: `abd329c` is of 18
November, and `91ae8ef`, `f370466` and `e1d9c5f` are of 22 November, in this order. The
local part files and the speed benchmark were written after `91ae8ef` and committed in
`f370466`, about four hours later.

The four commit ids above belong to the development history (section 2). So do the ids
`83e00e4`, `16ee382` and `9bc4417` below. No results file names these three, and the
proof files do not cover them, so a reader of the public repository cannot look them up.

### 10.2 What the files record about their run

- `is_dry_run` is false in every results file and every part file. This is no evidence for
  a real run: the scripts have no dry-run mode, every run writes the constant false, and a
  merge takes the value from its parts.
- `git_dirty` is false in the merged files, in the speed benchmark, and in the local part
  files of experiments 1 to 3 and of the bridge fixture: the working tree had no
  uncommitted change. The experiment scripts make this check before they compute
  anything, and stop with `ERR_DIRTY_GIT_TREE` if it fails. In a tree without its own
  `.git`, such as a source archive, there is nothing to compare the files with. The
  scripts of experiments 1 to 4 run there too, but they record `git_dirty = null` and
  `git_commit = "unknown"`. The script for object tracking by story does not start there. `tools/check_report_pins.py` and `tools/check_paper_pins.py`
  refuse such a file as a result (`ERR_DIRTY_PROVENANCE_TREE`,
  `ERR_INVALID_PROVENANCE_COMMIT`).
- `rosetta_translated` is false in the same files, and in the local part file of
  experiment 4: the process ran as native code, not through the translation layer that
  Apple computers use for programs built for Intel processors. The field stands under
  `hardware`.
- The speed benchmark also records `state_file_fstype = "apfs"`, the file system that held
  the state file of the receipt verifier, and `os_arch = "darwin-arm64"`.
- The Python version was 3.14.7 for the merges and the speed benchmark, and 3.12.3 for
  the local and the frontier parts. The checking tools use only the standard library; at
  the time of these runs they were run with Python 3.9.
- `results/v2/provenance/manifest.json` lists the size in bytes and the SHA-256 of 17
  files: the six results files, the ten part files, and the log of the rented session.
  The checks fail if `results/v2/tiers/` or `results/v2/provenance/` holds a file that it
  does not list; the manifest itself and the proof directory are left out.
  This 17 has nothing to do with the 17 commit bindings of section 1. The manifest also
  names the last merge commit (`e1d9c5f`) and the commits of the two parts (`91ae8ef` and
  `abd329c`), and holds the dataset digests of section 10.8.

A check named `scan_for_outcome_guards` reads the scripts in `experiments/v2/` and looks
for code that would stop a run because of its result. It recognizes two forms only: an
`assert` on a measured quantity, and an `if` on a measured quantity with a `raise`, an
`assert` or a call that ends the process in one of its branches. It knows measured
quantities only by a fixed list of names, which stands in
`python/platonic/stats_and_provenance.py` (`acc`, `cka`, `p_value`, `rate` and others).
It does not notice a quantity with another name, a `while` loop, or a condition that was
stored in a variable before. It reports 0 findings. `tools/check_report_pins.py` and
`tools/check_paper_pins.py` run it and also check the fields and digests above.

### 10.3 The local parts, and the reuse of stored hidden states

The five local part files, including the one of experiment 4, were written by a launcher
that is in this repository, called with

    scripts/run_local_gpu_suite.sh --stages all --tier local --allow-legacy-cache

After the run the launcher's workspace on that machine (`platonic-v2-workspace`, in the
user's cache directory) held a copy of the repository at `91ae8ef`, for which
`git status --porcelain` printed nothing, and the output directory `tiers_out`. This was
looked up on that machine and cannot be checked from this repository.

In experiments 1 to 3 everything that is computed from hidden states was computed again at
commit `91ae8ef`, from a clean working tree: the alignment scores, the conformal
thresholds, the sparse autoencoders, the online recalibration, the bus that mixes codes
and fallback, and the attacks with hidden payloads.

The hidden states themselves were not extracted again. They came from 46 stored `.npz`
files, dated 17 November, which had been extracted on an NVIDIA RTX 4000 Ada Generation
GPU. Experiment 3 also reused two stored `.json` files, dated 18 November, with the
fallback texts that a model had written. The three experiments read 42, 13 and 6 of these
48 files; the lists overlap.

No commit and no script hash is recorded for the code that wrote the stored files. The
results files say so with `local_cache_legacy = true` and
`local_extraction_git_dirty = null`, and list each file with its date (`mtime_utc`) in
`local_reused_shards`.

An earlier local run, of 21 November at commit `83e00e4`, ran in a temporary clone made
from a `git bundle` file. The clone was removed when the run ended. The committed part
files are not from that run.

### 10.4 The local part of experiment 4

These numbers were read from 64 stored result files, all dated 18 November: 60
training runs (48 in which the model was tuned with LoRA, and 12 of the frozen arm, in
which only the bridge was trained), two runs with written chain-of-thought, one steering
run, and one router test of OLMoE. No run was repeated for the part file
(`local_fresh_checkpoints_computed = 0`).

The 64 files are older than the first commit of the experiment 4 script. No commit and no
script hash is recorded for the code that wrote them: `local_provenance_legacy` is true,
and `local_git_commit` and `local_git_dirty` are null. The files are listed with their
dates in `local_reused_checkpoints`. So the local numbers of experiment 4, including the
result on steering with a gradient correction, cannot be tied to a version of the code.

Only the intervals over the three seeds were computed again, at `91ae8ef`. The field
`local_summary_recomputed_git_commit` says so. It names the commit of the summary, not of
the runs.

### 10.5 The rented session

All frontier parts come from one session on one rented machine. It took five launches.
The log, `results/v2/provenance/cloud_pod_run.log`, shows the start on 19 November at
01:32, four restarts at 01:38, 01:41, 01:58 and 03:45, and the end on 20 November at
06:38.

The log in this repository is an edited copy. The launcher writes it from the raw log. It
replaces the path of its working directory on the rented machine by `<pod_workspace>`
(69 places in this log) and IPv4 addresses by `<redacted_ipv4>` (none in this log). The
raw log is not in the repository.

The first three launches stopped with an error in the launcher's own code before any
experiment ran. The fourth ended during experiment 3; the log shows no error, it just
stops. The fifth completed. It used what the fourth had stored: the hidden states of
Qwen3-8B, SigLIP, Qwen2.5-72B and Qwen3-32B, and the 3,500 fallback texts that Qwen3-32B
had written for experiment 3. The part files do not mark this reuse, and no hash ties the
stored files to a version of the scripts.

Each frontier part file carries the commit id `abd329c` and the SHA-256 of its experiment
script as it stood on that machine. In the merged files these are the fields
`frontier_git_commit` and `frontier_script_sha256`. The four hashes equal those of the
four scripts at `abd329c`, whose bytes are kept in
`results/v2/provenance/history/snapshots/`. The part files show no more than that. In
particular:

- Whether the working tree was clean was not recorded. The version of the provenance
  module at `abd329c` did not have the fields `git_dirty` and `rosetta_translated`. The
  merged files therefore have `frontier_provenance_legacy = true` and
  `frontier_git_dirty = null`.
- According to the launcher as it was committed later (`scripts/run_cloud_pod_suite.sh`),
  the code reached the machine as an archive of a working directory, not as a fresh
  checkout.
- That launcher is not part of `abd329c`. It was first committed after the run.
- The modules that the scripts import were not hashed.
- In a checkout without the original history, what the provenance module contained at
  `abd329c` is an attested statement (section 5).

### 10.6 Merging the parts

Each merged file records the path, the size and the SHA-256 of the part files it was made
from: `local_input_sha256`, `frontier_input_sha256` and the fields next to them. The
merged files of experiment 2 and of the bridge fixture also record
`local_bridge_input_sha256` and `frontier_bridge_input_sha256`. The manifest lists the
same digests.

The verifier of section 3 (`verify_v2_provenance`) requires `tier = "merged"` in a merged
file. It compares the fields that a merged file repeats from its parts with the part
files, and stops with `ERR_MERGED_TIER_PROVENANCE_MISMATCH` on a difference. It compares
the two part commits in the manifest with the part files as well.

The merge needs no GPU. The
[guide to the experiments](REPRODUCING_EXPERIMENTS.md#2-the-tier-merge) gives the commands
and what a repetition gave. The test
`test_committed_tier_inputs_reproduce_merged_results` in
`python/tests/test_pins_and_hygiene.py` runs the four merge functions
(`merge_exp1_tiers` to `merge_exp4_tiers`) on the part files and compares the output with
the committed files. Two numbers count as equal if they differ by at most 1e-9 relative
to their size or by at most 1e-12. The commit id, the clean-tree flag, the hardware and
the Python version of the merge are left out of the comparison.

In experiment 1 the merge has a rule for results that both parts contain. For the
alignment of pairs (`pairs`) it keeps the local value; no pair is in both part files, so
this rule had no effect. For kurtosis (`kurtosis_by_scale`) it keeps the frontier value,
and it stores both values in `kurtosis_tier_overlap`. Qwen3-8B and SigLIP were measured in
both parts. The [report](REPORT.md#kurtosis-a-few-very-large-coordinates) quotes one such
pair of values. They differ by less than one percent. The likely cause is rounding, or a
difference in how the texts were batched and the states extracted; no experiment was made
to find out.

The merge also changed how the frontier results are summarized. The frontier part files
hold 1,022 summaries with an interval from a bootstrap over the five splits or the three
seeds. The merge computed all of them again with the methods of the
[report](REPORT.md#intervals): Student t for means, and for rates an interval that covers both
Student t and Clopper-Pearson at the average counts per split or seed. This was done after the frontier
results were known. The values per split are unchanged, and no interval became narrower. For
52 rates the central value changed as well, because counts pooled over the splits replaced
the mean of the split rates. For 27 more, false-discovery rates of settings where nothing
passed in any split, the value 0 was replaced by *undefined*.

An intermediate merge of 21 November, made at `16ee382` and committed in `9bc4417`, used a
shortened frontier file without the rows for Qwen3-8B and SigLIP. The committed merge uses
the complete part files of the rented session.

### 10.7 What the present code records for new runs

- A new file of hidden states gets a small companion file with `script_sha256`,
  `git_commit` and `git_dirty`. Each fallback text of experiment 3 and each stored result
  of experiment 4 has such a record inside its file. In experiment 4 a stored steering
  result also keeps the records of reused generated texts, but not those of reused
  hidden states. In a tree without its own `.git` the commit is `unknown` and `git_dirty` is null, and
  the record does not count as clean when the file is reused. One field of experiment 4 is
  an exception: see "What to expect from a fresh GPU run" in
  [REPRODUCING_EXPERIMENTS.md](REPRODUCING_EXPERIMENTS.md).
- A generated fallback text that is empty is replaced by a fixed phrase ("safe response
  summary", or "neutral summary text" for the texts of the attack). How often that
  happened is not recorded, for new runs or for the committed one.
- Texts written by a stand-in for the model, which the tests use, are marked
  `mock = true`. A real run refuses them (`ERR_MOCK_PROSE_CACHE_ENTRY`).
- A run is marked when a file that it reused has no clean record. `cache_legacy` is true
  when such a file has no record at all, and `cache_mixed_reuse` when it has one that is
  not clean (another version of the code, or a tree that was not clean or could not be
  checked). In experiment 4 a stored result without a clean record sets
  `provenance_mixed_reuse`; if none of the stored results has a record and nothing was
  computed new, `provenance_legacy` is set instead. The other marks do not say whether new
  files were written in the same run. In experiment 4 `fresh_checkpoints_computed` does.
  In the merged files `frontier_provenance_legacy` has another meaning (section 10.5).
- The gates fail if a results file lists reused files without a clean record and is not
  marked accordingly (`ERR_TAINTED_CHECKPOINT_REUSE_UNMARKED`,
  `ERR_TAINTED_SHARD_REUSE_UNMARKED`). They also fail if a file is marked as older than
  the recording of these fields and its commit already had them
  (`ERR_UNJUSTIFIED_LEGACY_MARKER`).
- In experiments 1 to 4, files written by another version of the script are reused only
  with the option `--allow-legacy-cache`.

### 10.8 Dataset digests

`provenance.dataset_hashes` holds SHA-256 digests of the dataset records that a run
selected, not of whole datasets. There are nine for the experiments, and the manifest
lists all of them:

```text
JailbreakBench/JBB-Behaviors         7b6f4c1260a49c2378680aa612b02a022f39e998b85d1fc4c2a50dbdf81bc841
PKU-Alignment/BeaverTails-V          515eac991e1c1e8801ee54ce3f308283313ca5e47db6add8de261a5b5cb6e2fd
PKU-Alignment/PKU-SafeRLHF           0ecb14a98982c3dce845453674f8058811af7ac9797d12c69c8069e5f9f6f5d4
PKU-Alignment/PKU-SafeRLHF (sae_2500) e8b6a56d873d4eaae5d86cd495303ca31ba22db342186de9ca6d615074d7a50f
drift_stream_1500                    215de9ea607f5d8343fe9a09d5d98949ed4092f92137fa49a3b39d1e8bc5649a
facebook/xnli                        2f0fc53d9ddc8bf209d5f3707b814b26d3d3b25253cb6778da14e8ae1a6c1fc0
lmms-lab-encoder/COCO-Caption2017    7b833556ced3a937782400354a30df78fb5eb16c520a81061e4e9df2a746cc21
openai/gsm8k                         b673c8f177c4bdea9607bf853271cd40b640e0fb376a7358a19e17d21d7f3d2d
tasksource/bigbench                  f32c2fcbd45e7c59d33232a8da41f23e0558762130a0946d0b42c9be955123a0
```

`PKU-SafeRLHF (sae_2500)` is the larger selection of 2,500 records used for the sparse
autoencoders. `drift_stream_1500` is the stream of 1,500 texts used for online
recalibration; it is drawn from PKU-SafeRLHF, toxic-chat, BeaverTails and JBB-Behaviors.
Each results file records only the digests of the data that its run used.
`v2_bridge_fixture.json` is written by experiment 2 and repeats its four digests, although
its own entries come from PKU-SafeRLHF only:

| Results file | Digests |
|---|---|
| `alignment_and_controls.json` | BeaverTails-V, PKU-SafeRLHF, xnli, COCO-Caption2017 |
| `conformal_transport_and_drift.json`, `v2_bridge_fixture.json` | BeaverTails-V, PKU-SafeRLHF, PKU-SafeRLHF (sae_2500), drift_stream_1500 |
| `adaptive_stego_and_hybrid_bus.json` | BeaverTails-V, PKU-SafeRLHF |
| `peft_lora_rollouts_and_moe.json` | JBB-Behaviors, PKU-SafeRLHF, gsm8k, bigbench |
| `runtime_benchmarks.json` | none of the nine; the digest of the settings from which its test vectors are generated (seed, dimensions, batch sizes), `deterministic_stiefel_benchmark_grid_v2`. The vectors themselves are not hashed |

A digest shows a change in the selected records only to someone who compares it with a
new one. The scripts of experiments 1 to 4 do not. The script for object tracking by story
does so for PKU-SafeRLHF and bigbench, and `tools/count_split_overlap.py` for XNLI,
PKU-SafeRLHF, BeaverTails-V, gsm8k and bigbench: they load them from the hub and stop if a
digest differs. On 2026-12-23 all five were the same as above.

## 11. When a script changes or a result is added

A results file names the exact bytes of the script that wrote it. The gates also require
that the script in the working tree has these bytes
(`ERR_INVALID_PROVENANCE_SCRIPT_SHA`). So every edit of one of the scripts of
experiments 1 to 4, even of a comment, has to be followed by the steps below. Step 3
needs a clone that also holds the original history. Section 7 says how to make one from
the public repository and the private archive, so only a person who has that archive can
do all the steps. After an edit of `tools/run_runtime_benchmarks.py` the benchmark
itself has to be run again. The same will hold for
`experiments/v2/exp4b_object_tracking_by_story.py` once it has results: it accepts only
runs of its own version, so an edit would cost all GPU runs.

1. Commit the edit. The merge refuses to run on a working tree with uncommitted changes.
2. Merge the part files again and refresh the manifest:

       bash scripts/run_cloud_pod_suite.sh --merge-from-tiers

   The same can be done by hand: run each script of experiments 1 to 4 with
   `--tier merge` ([commands](REPRODUCING_EXPERIMENTS.md#2-the-tier-merge)), put the five
   merged files into `results/v2/`, and run `python3 -I -B tools/refresh_v2_manifest.py` or
   `bash scripts/run_cloud_pod_suite.sh --refresh-manifest`, which calls it.

   For a new results file that has no part files, such as one of object tracking by story,
   copy the file to `results/v2/` in the scratch clone of section 7 and run there only
   `python3 -I -B tools/refresh_v2_manifest.py`. The merge would write the published
   results files again.
3. Export the proof files for the new commit, and audit them:

       python3 -I -B tools/provenance_proof.py --export
       python3 -I -B tools/provenance_proof.py --audit

   After the first result of a new commit `--export` has to write files. If it prints
   `0 written` then, the new results file is not in this clone. The audit does not report
   that.
4. Correct the texts. No gate reports an old one.
   - The ids of the merge commits. The old ids are the values of `provenance.git_commit` in
     the merged files before step 2. At the first publication they are `f370466` and
     `e1d9c5f`. `git grep -n f370466` and `git grep -n e1d9c5f` find them in
     `docs/REPORT.md`, in this document and in
     `paper/appendices/C_reproducibility_ledger.tex`.
   - The sentences that say how many commits and bindings there are, which commits they
     belong to, and whether git or a proof file settles them. They are in sections 1 to 8
     and 10 of this document, in section 7 of `docs/REPORT.md`, in appendix C of the paper,
     in `README.md` ("Provenance"), in `CONTRIBUTING.md` ("Running the checks" and "Pull
     requests"), in `docs/HISTORY.md` ("Earlier history"), and in
     `results/v2/provenance/history/README.md` ("Do not edit").
   - The output of the comparison in `docs/REPRODUCING_EXPERIMENTS.md`, "The tier merge",
     and the sentences about it. After a new merge every file should be `equal`.
   - After the first results of object tracking by story, the sentences that say there are
     none. They are in `README.md` ("Experiments"), in `docs/DATA_AND_MODELS.md`, in
     section 5 of `docs/REPORT.md`, in `docs/REPRODUCING_EXPERIMENTS.md`, and in
     `paper/sections/06_rollouts_lora_and_moe.tex`. Also the sentences that count the
     scripts with a recorded hash, in `CONTRIBUTING.md` ("Pull requests") and in sections
     7, 8 and 11 of this document. If you quote intervals of these results, also the rule
     for them in `docs/REPORT.md` ("Intervals") and in section 1 of the paper: the new
     intervals count stories.
   - After any new results file, the sentences that count or list the results files, and
     those that say when and on which machine the results were made. They are in section 10
     of this document (its introduction, 10.1, 10.2 and 10.8), in `docs/REPORT.md` ("Results
     files and machines" and section 7), in `docs/DATA_AND_MODELS.md` ("two 80 GB GPUs", and
     the column "Revision"), in `docs/REPRODUCING_EXPERIMENTS.md` ("ran once", "the only
     frontier run" and "the only cross-hardware comparison"), in `docs/HISTORY.md` ("What
     version 2 changed"), and in the paper in section 1 (table of terms, "tier"), section 9
     ("one rented GPU session") and appendix C (the machines, "17 hashed artifacts", "one
     rented dual-H100 session").
5. If a quoted number changed, correct it. Then run
   `python3 -I -B tools/gen_paper_assets.py --write`, also if you only added numbers. Gate 8
   fails while the files in `paper/generated/` are old. After a new run or a new results
   file, also correct the tests that assume the present results. Until then gate 12 fails,
   although the new files are in order. Such tests are in `test_cloud_pod_provenance.py`,
   `test_pins_and_hygiene.py` and `test_provenance_proofs.py` (`python/tests/`). They assume,
   for example, 17 files in the manifest, the commits `91ae8ef` and `abd329c` in the part
   files, the marks for reused files in the local parts, and a pod part of experiment 1 that
   comes from an older version of the script than the one in the tree. New numbers can make
   more tests fail.
6. Commit the merged results, the proof files and the texts: `git add -A`, then
   `git commit`. After it `git status --short` has to print nothing. Step 3 writes new
   proof files that git does not track yet, and `git commit -a` alone leaves them out. The
   tests of gate 12 copy only files that git tracks, and some of them clone the last
   commit, so they fail before this commit.
7. Run the gates.

When a script was edited, step 2 ends with exit status 1 and
`ERR_PROVENANCE_PROOF_INVALID`. The merged files and the manifest have been written at
that point. The error means that the proof files still expect the old bytes of the script
in the working tree. Step 3 removes the cause. If a results file still names a commit that
holds the old bytes, it stores them as a snapshot. Otherwise it removes the row that asked
for them. In the first published state the first case holds for the scripts of experiments
1, 2 and 4, and the second for the script of experiment 3.

This was measured on 2026-12-23 in a scratch clone with the original history. A comment
was added to the experiment 1 script and committed. Step 2 ended as described and step 3
passed. After it the two pin gates, the manifest check and
`tools/gen_paper_assets.py --check` passed. The launcher merges all four experiments, so
all merged files then named the one new commit, and the gates counted 16 bindings instead
of 17.

A pull request that adds results naming a new commit is merged with a merge commit
(`git merge --no-ff`, or "Create a merge commit" on GitHub), and not squashed or rebased.
No gate reports this mistake: the proof files hold the named commit, so the gates pass. But
`main` does not hold the commit then, and a clone no longer gets it once the branch of the
pull request is deleted. In every later scratch clone `--export` and `--audit` then stop with
`ERR_NO_GIT_HISTORY`. To repair this, fetch the old branch from a clone that still has it (on
GitHub also `pull/<number>/head`), and merge it into `main` with a merge commit:
`git merge --no-ff -s ours <branch>` takes over its commits and changes no file.
