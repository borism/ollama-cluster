# Syncing to an upstream Ollama tag

`scripts/sync-upstream.sh` does the mechanical part of moving this fork to a
new upstream tag; `.github/workflows/sync-upstream.yaml` runs it weekly and
opens a **draft** PR. Releasing and everything below "What stays manual" is
still a person's job.

## What the script does

1. Fetches the tag (read-only, by URL, into refs/upstream-tags/; the fork never gets
   upstream's tags) and branches `sync/upstream-<tag>` off `origin/main`. If an
   unmerged `sync/upstream-<earlier tag of the same release>` branch exists on
   origin (an rc), it merges `origin/main` and then the new tag into that
   branch instead.
2. `git merge --no-ff <tag>`: upstream commit hashes are kept, so the PR must
   be merged with a merge commit, never squashed or rebased.
3. Resolves conflicts from the table at the top of the script (each rule says
   why). A Go file or `go.mod` where the fork only changed the import path, or
   whose edits do not overlap upstream's (import blocks), is re-merged with the
   path normalized and upstream wins. `envconfig/config.go` keeps the fork's
   `OLLAMA_NO_PROJECTOR` line. Anything else stops the script.
4. Rewrites `github.com/ollama/ollama` to this module's path in every Go file
   and `go.mod`, and gofmts the files whose import order that changes, all in
   the merge commit.
5. If `LLAMA_CPP_VERSION` changed, regenerates `cluster/rpcproto_gen.go`
   (`gen_rpcproto.go`, needs network) in a second commit.
6. Runs `go build ./...`, `go vet ./...`, `gofmt -l .`, `go mod tidy -diff`, the
   old-module-path grep and `go test ./...` (and the CI "patches" job commands
   when `llama/` changed and `cmake` is installed), then writes
   `<out>/pr-body.md`: what upstream changed, conflicts and resolutions, checks,
   and what was not verified.
7. Pushes the branch to `origin` (plain push, never forced, no tags) unless
   `--dry-run`.

It never merges, tags, releases or writes to the upstream repository.

## Running it by hand

```shell
git fetch origin
git worktree add --detach ../sync origin/main && cd ../sync
scripts/sync-upstream.sh --next-tag            # newest upstream tag not yet merged, if any
scripts/sync-upstream.sh v0.40.22-rc0 --dry-run   # local merge commit only, no push
scripts/sync-upstream.sh v0.40.22-rc0          # push the branch; then:
gh pr create --draft --base main --head sync/upstream-v0.40.22-rc0 \
  --title "Sync upstream Ollama v0.40.22-rc0" --body-file <out>/pr-body.md
```

Needs `git`, `go` (the version in `go.mod`), `gofmt`, network. Exit codes: 0
merged and checked; 2 usage or precondition (dirty tree, branch exists); 3 a
conflict with no rule (merge left in progress, files in `<out>/conflicts.txt`);
4 merged but a check failed (see the PR body); 5 tag already merged.

When a new conflict recurs, add a row to `RULES` in the script with a comment
saying why, rather than resolving it by hand a third time.

## The workflow

`sync-upstream.yaml` runs Mondays and on `workflow_dispatch` (optional `tag`
input). It picks the newest upstream tag, rc tags included, that is in neither
`main` nor any `sync/upstream-*` branch, runs the script, and then opens a draft
PR (or, on a conflict, an issue listing the files, once per tag).

**CI does not start on PRs the default `GITHUB_TOKEN` opens**, and it cannot
push a branch that changes `.github/workflows/`. Lowest-effort fix: add a
repository secret `SYNC_TOKEN` (a fine-grained personal access token for this
repository: Contents, Pull requests, Issues and Workflows read/write); the
workflow uses it when present. Without it the PR body says CI has not run, and
pushing any commit to the branch starts it. The repository setting "Allow
GitHub Actions to create and approve pull requests" must also be on.

## What stays manual

- **The release**: tag `v<upstream>-cluster.N` and the release workflow
  (`docs/releasing.md`).
- **Node upgrades.** A protocol major change (the PR body says so) means every
  node in a cluster must be upgraded together; say it in the release notes.
- **Reading `supports_op`** when `LLAMA_CPP_VERSION` moved: update
  `unsupportedWeights` and `weightsTableTag` in `cluster/capability.go`
  (`TestUnsupportedWeightsMatchesPin` fails until then; the script skips it
  and says so), and the llama.cpp tag, protocol numbers and table in
  `docs/cluster.mdx`.
- Anything in the PR's "Not verified" list: no GPU, MLX, Metal or RPC
  head+worker run, and darwin/windows-only code that hosted CI covers.
- Conflicts the script has no rule for (`release.yaml`, `Dockerfile`,
  `scripts/install.sh`, `app/**/*.m` are the usual ones).
