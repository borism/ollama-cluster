#!/usr/bin/env bash
# Sync this fork to an upstream Ollama tag. Mechanical part only: merge, module
# path, pin regeneration, checks, PR body. Releasing, node upgrades and reading
# llama.cpp's supports_op stay manual. See docs/upstream-sync.md.
#
#   scripts/sync-upstream.sh <tag> [--dry-run] [--out DIR]
#   scripts/sync-upstream.sh --next-tag
#
# Run it in a clean checkout of this repository (a throwaway `git worktree` is
# ideal). It creates sync/upstream-<tag> off origin/main (or, when an unmerged
# sync branch for an earlier tag of the same release exists on origin, merges
# the new tag into that branch), does a plain `git merge --no-ff` of the tag so
# upstream commit hashes are kept, and writes <out>/pr-body.md. Without
# --dry-run it then pushes the branch to origin (plain push: never --force,
# never tags, never any other remote). It does not open the PR.
#
# Exit codes: 0 merged, checks passed; 2 usage or precondition; 3 conflict with
# no rule (tree left as is, files in <out>/conflicts.txt); 4 merged but a check
# failed (branch still pushed unless --dry-run; the PR body says which);
# 5 tag already merged, nothing to do.
#
# Env: SYNC_BASE (default origin/main), SYNC_NO_FETCH=1 (skip `git fetch
# origin`, for offline tests), SYNC_BRANCH (branch name instead of
# sync/upstream-<tag>; for test runs), SYNC_CI_NOTE (text added to the PR body),
# SYNC_UPSTREAM_URL (default https://github.com/ollama/ollama.git, fetched
# read-only by URL, no remote needed).

set -euo pipefail

UPSTREAM_URL=${SYNC_UPSTREAM_URL:-https://github.com/ollama/ollama.git}
UPSTREAM_MOD=github.com/ollama/ollama
BASE=${SYNC_BASE:-origin/main}
TAG_RE='^v[0-9]+\.[0-9]+\.[0-9]+(-rc[0-9]+)?$'
EXIT_CONFLICT=3 EXIT_CHECKS=4 EXIT_NOTHING=5

# Appended to every PR body (the repo's PRs end this way).
PR_FOOTER='🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_019eiDSNTPyJ5RvtGaxkC2Ds'

# ---------------------------------------------------------------------------
# CONFLICT RULES. A conflicted file is resolved by the first rule that applies;
# anything else stops the script (exit 3) for a human.
#
# Built in, for Go files and go.mod (the module path is the only thing the
# fork rewrites there):
#  1. Normalized three-way merge. Rewrite the upstream path to the fork's in
#     base, ours and theirs, then merge again. Where the fork only changed
#     the import path, or its edits do not overlap upstream's (import blocks
#     are the usual case), the conflict disappears: upstream's version wins.
#  2. Deleted upstream, and the fork's copy equals base once normalized (the
#     fork only changed the import path): delete it too.
#
# Per file, below: applied when the normalized merge still conflicts.
#   fork-additions: take upstream's side of each conflicting hunk and keep the
#   lines only the fork added (not present in base). For both-sides-append
#   spots. Add a row when a new one recurs; keep the "why".
RULES=(
  'envconfig/config.go|fork-additions|the fork appends OLLAMA_NO_PROJECTOR to the env table next to lines upstream edits (OLLAMA_NOPRUNE text in v0.40.22-rc0); upstream wins, the fork line stays'
)
# Not given a rule on purpose (stop and look): .github/workflows/release.yaml,
# Dockerfile, scripts/install.sh, app/**/*.m. The fork rewrote these, so what
# to take from upstream is a judgment call (see the v0.40.21 sync).
# ---------------------------------------------------------------------------

die() { echo "sync-upstream: $*" >&2; exit 2; }
log() { echo "sync-upstream: $*" >&2; }

DRY=0 NEXT=0 TAG='' OUT=${SYNC_OUT:-}
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY=1 ;;
    --next-tag) NEXT=1 ;;
    --out) [ $# -ge 2 ] || die "--out needs a directory"; OUT=$2; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d;s/^# \{0,1\}//'; exit 0 ;;
    -*) die "unknown option $1" ;;
    *) [ -z "$TAG" ] || die "one tag only"; TAG=$1 ;;
  esac
  shift
done

git rev-parse --show-toplevel >/dev/null 2>&1 || die "not in a git checkout"
cd "$(git rev-parse --show-toplevel)"

[ "${SYNC_NO_FETCH:-}" = 1 ] || git fetch -q origin '+refs/heads/main:refs/remotes/origin/main' '+refs/heads/sync/*:refs/remotes/origin/sync/*'

# Upstream tags worth syncing (releases and rcs), oldest first. The ~ makes
# sort -V put v1.2.3-rc0 before v1.2.3.
upstream_tags() {
  git ls-remote --tags --refs "$UPSTREAM_URL" 'v*' | sed 's#.*refs/tags/##' |
    grep -E "$TAG_RE" | sed 's/-rc/~rc/' | sort -V | sed 's/~rc/-rc/'
}

# Fetch a tag into refs/upstream-tags/ (not refs/tags: the fork must not grow
# upstream's tags, and nothing here ever pushes tags).
fetch_tag() {
  git fetch -q --no-tags "$UPSTREAM_URL" "+refs/tags/$1:refs/upstream-tags/$1"
  git rev-parse "refs/upstream-tags/$1^{commit}"
}

# Is commit $1 already in main or in any sync branch on origin?
already_synced() {
  local ref
  for ref in "$BASE" $(git for-each-ref --format='%(refname)' 'refs/remotes/origin/sync/'); do
    git merge-base --is-ancestor "$1" "$ref" && return 0
  done
  return 1
}

if [ $NEXT = 1 ]; then
  tag=$(upstream_tags | tail -1)
  [ -n "$tag" ] || die "no upstream tags found"
  already_synced "$(fetch_tag "$tag")" || echo "$tag"
  exit 0
fi

[ -n "$TAG" ] || die "usage: $0 <tag> [--dry-run] [--out DIR] | --next-tag"
[[ $TAG =~ $TAG_RE ]] || die "tag must look like v1.2.3 or v1.2.3-rc0, got '$TAG'"
git diff --quiet && git diff --cached --quiet || die "working tree is not clean"
[ -z "$(git ls-files --others --exclude-standard | head -1)" ] || die "untracked files present"
OUT=${OUT:-$(mktemp -d)}
mkdir -p "$OUT"
rm -f "$OUT/conflicts.txt"

tagc=$(fetch_tag "$TAG")
if git merge-base --is-ancestor "$tagc" "$BASE"; then
  log "$TAG is already in $BASE"; exit $EXIT_NOTHING
fi

# Branch choice. An unmerged sync branch for an earlier tag of the same release
# (v1.2.3-rc0 for v1.2.3-rc1 or v1.2.3) is extended; otherwise start off BASE.
branch=${SYNC_BRANCH:-sync/upstream-$TAG} # SYNC_BRANCH: for test runs only
git show-ref -q --verify "refs/remotes/origin/$branch" && die "origin/$branch exists; merge $TAG into it by hand"
release=${TAG%-rc*}
start=$BASE prior=''
for t in $(upstream_tags | awk -v t="$TAG" '$0==t{exit} {print}' | grep -E "^${release//./\\.}(-rc[0-9]+)?$" || true); do
  ref=refs/remotes/origin/sync/upstream-$t
  git show-ref -q --verify "$ref" || continue
  git merge-base --is-ancestor "$ref" "$BASE" && continue # its PR was merged
  start=origin/sync/upstream-$t prior=$t
done
if [ -n "$prior" ] && [ -z "${SYNC_BRANCH:-}" ]; then branch=sync/upstream-$prior; fi
git show-ref -q --verify "refs/heads/$branch" && die "local branch $branch exists; delete it first"
if git merge-base --is-ancestor "$tagc" "$start"; then log "$TAG is already in $start"; exit $EXIT_NOTHING; fi
git switch -q --no-track -c "$branch" "$start"
log "branch $branch off $start"

conflict_exit() {
  git status --short | grep -E '^(UU|UD|DU|AA|DD|AU|UA) ' > "$OUT/conflicts.txt" || true
  log "stopping: conflicts with no rule in:"
  sed 's/^/  /' "$OUT/conflicts.txt" >&2
  log "tree left as is in $PWD (merge in progress on $branch); resolve by hand or git merge --abort"
  exit $EXIT_CONFLICT
}

# Fold main into an existing sync branch first, as the earlier syncs did.
if [ "$start" != "$BASE" ] && ! git merge-base --is-ancestor "$BASE" HEAD; then
  git merge -q --no-ff -m "Merge main into $branch" "$BASE" >/dev/null || conflict_exit
fi
first_parent=$(git rev-parse HEAD)
pin_before=$(cat LLAMA_CPP_VERSION)
proto_before=$(grep -hE '^\s+RPCProto(Major|Minor)\s+=' cluster/rpcproto_gen.go | awk '{print $3}' | paste -sd.)
FORK_MOD=$(awk '$1=="module"{print $2; exit}' go.mod)
[ -n "$FORK_MOD" ] && [ "$FORK_MOD" != "$UPSTREAM_MOD" ] || die "go.mod module is '$FORK_MOD', expected the fork's path"

git merge --no-ff --no-commit "$tagc" >/dev/null 2>&1 || true
git rev-parse -q --verify MERGE_HEAD >/dev/null || die "merge did not start"

# ---- resolve conflicts ----------------------------------------------------
RESOLVED=() rewrite=() unformatted=() # RESOLVED: "file|how"
is_go() { case $1 in *.go|go.mod) return 0 ;; esac; return 1; }
has_rule() { local r glob; for r in "${RULES[@]}"; do glob=${r%%|*}; case $1 in $glob) return 0 ;; esac; done; return 1; }
norm() { if is_go "$1"; then sed "s#$UPSTREAM_MOD#$FORK_MOD#g"; else cat; fi; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

fork_additions() { # merged-with-markers base: upstream's side + lines the fork added
  awk 'FILENAME==ARGV[1] { merged[FNR]=$0; next }
       { base[$0]=1 }
       END {
         for (i=1; i<=length(merged); i++) { l=merged[i]
           if (l ~ /^<<<<<<< /) { s=1; continue }
           if (s==1 && l=="=======") { s=2; continue }
           if (s==2 && l ~ /^>>>>>>> /) { s=0; printf "%s%s", theirs, add; theirs=add=""; continue }
           if (s==1) { if (!(l in base)) add=add l "\n"; continue }
           if (s==2) { theirs=theirs l "\n"; continue }
           print l } }' "$1" "$2"
}

for f in $(git diff --name-only --diff-filter=U); do
  stages=$(git ls-files -u -- "$f" | awk '{print $3}' | paste -sd,)
  how=''
  case $stages in
    1,2) # modified by the fork, deleted upstream
      if is_go "$f" && [ "$(git show ":1:$f" | norm "$f")" = "$(git show ":2:$f" | norm "$f")" ]; then
        git rm -q -f -- "$f"; how='deleted upstream; the fork only changed its import path'
      fi ;;
    1,2,3)
      if is_go "$f" || has_rule "$f"; then
        git show ":1:$f" | norm "$f" > "$tmp/base"
        git show ":2:$f" | norm "$f" > "$tmp/ours"
        git show ":3:$f" | norm "$f" > "$tmp/theirs"
        rc=0; git merge-file -p -L ours -L base -L theirs "$tmp/ours" "$tmp/base" "$tmp/theirs" > "$tmp/merged" || rc=$?
        if [ $rc -eq 0 ]; then
          how='three-way merge with the module path normalized (upstream wins; the fork only changed the import path there)'
        elif [ $rc -lt 128 ]; then
          for r in "${RULES[@]}"; do
            IFS='|' read -r glob strat why <<<"$r"
            # shellcheck disable=SC2254
            case $f in $glob) [ "$strat" = fork-additions ] || continue
              fork_additions "$tmp/merged" "$tmp/base" > "$tmp/resolved"; mv "$tmp/resolved" "$tmp/merged"
              how="rule $strat: $why"; break ;; esac
          done
        fi
        if [ -n "$how" ]; then cp "$tmp/merged" "$f"; git add -- "$f"; fi
      fi ;;
  esac
  if [ -n "$how" ]; then RESOLVED+=("$f|$how"); fi
done
[ -z "$(git diff --name-only --diff-filter=U)" ] || conflict_exit

# ---- module path, gofmt, commit -------------------------------------------
mapfile -d '' rewrite < <(git grep -lz "$UPSTREAM_MOD" -- '*.go' go.mod || true)
if [ ${#rewrite[@]} -gt 0 ]; then
  sed -i "s#$UPSTREAM_MOD#$FORK_MOD#g" "${rewrite[@]}"
  # Import order changes when the path does; gofmt only what it flags.
  gofiles=(); for f in "${rewrite[@]}"; do [ "$f" = go.mod ] || gofiles+=("$f"); done
  mapfile -t unformatted < <(gofmt -l "${gofiles[@]}")
  [ ${#unformatted[@]} -eq 0 ] || gofmt -w "${unformatted[@]}"
fi
git add -u

upstream_commits=$(git rev-list --count --no-merges "$(git merge-base "$first_parent" "$tagc")..$tagc")
nfiles=$(git diff --cached --name-only "$first_parent" | wc -l)
# Upstream PR numbers (#123) would cross-link into this repo; @names would notify.
clean() { sed -E 's/\(#([0-9]+)\)/(upstream PR \1)/g; s/@([A-Za-z0-9])/@ \1/g'; }
{
  echo "Merge tag '$TAG' into $branch"
  echo
  echo "Upstream $TAG, $upstream_commits commits past the last upstream commit already here, $nfiles files."
  if [ ${#RESOLVED[@]} -gt 0 ]; then
    echo; echo "Conflicts resolved by scripts/sync-upstream.sh:"
    for r in "${RESOLVED[@]}"; do echo "- ${r%%|*}: ${r#*|}"; done
  fi
  echo; echo "Every Go file and go.mod use $FORK_MOD again."
} | clean > "$tmp/msg"
git commit -q -F "$tmp/msg"
merge_commit=$(git rev-parse HEAD)

# ---- llama.cpp pin --------------------------------------------------------
pin_after=$(cat LLAMA_CPP_VERSION)
PIN_CHANGED=0 proto_after=$proto_before GEN_OK=1
if [ "$pin_before" != "$pin_after" ]; then
  PIN_CHANGED=1
  log "LLAMA_CPP_VERSION $pin_before -> $pin_after: regenerating cluster/rpcproto_gen.go"
  # shellcheck disable=SC2015
  (cd cluster && go run gen_rpcproto.go) && GEN_OK=1 || GEN_OK=0
  proto_after=$(grep -hE '^\s+RPCProto(Major|Minor)\s+=' cluster/rpcproto_gen.go | awk '{print $3}' | paste -sd.)
  if ! git diff --quiet -- cluster/rpcproto_gen.go; then
    git add cluster/rpcproto_gen.go
    git commit -q -m "cluster: pin RPC protocol $proto_after for llama.cpp $pin_after

Regenerated by scripts/sync-upstream.sh with go generate ./cluster (gen_rpcproto.go)."
  fi
fi

# ---- checks ---------------------------------------------------------------
CHECKS=() FAILED=0 n=0
run_check() { # label cmd...
  local label=$1; shift; n=$((n+1))
  local logf="$OUT/check-$n.log"
  log "check: $label"
  if "$@" > "$logf" 2>&1; then CHECKS+=("- ok: $label")
  else CHECKS+=("- **FAILED**: $label (tail below)" '```' "$(tail -n 15 "$logf")" '```'); FAILED=1; tail -n 15 "$logf" >&2; fi
}
no_unformatted() { local l; l=$(gofmt -l .); [ -z "$l" ] || { echo "$l"; return 1; }; }
no_old_path() { ! git grep -n "$UPSTREAM_MOD" -- '*.go' go.mod; }
patches_check() { # the "patches" job of .github/workflows/test.yaml
  local dir src p
  dir=$(mktemp -d)
  cmake -S llama/server -B "$dir/check" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_CPU_ALL_VARIANTS=ON -DOLLAMA_RUNNER_DIR= || return 1
  src=$dir/check/_deps/llama_cpp-src
  for p in llama/rpc-patches/*.patch; do
    git -C "$src" apply --cached --check "$PWD/$p" && git -C "$src" apply --reverse --check "$PWD/$p" || return 1
    echo "$p: applies to $(cat LLAMA_CPP_VERSION) and is applied"
  done
  rm -rf "$dir"
}

run_check 'go build ./...' go build ./...
run_check 'go vet ./...' go vet ./...
run_check 'gofmt -l . is empty' no_unformatted
run_check 'go mod tidy leaves the tree clean (go mod tidy -diff)' go mod tidy -diff
run_check "git grep $UPSTREAM_MOD -- '*.go' go.mod is empty" no_old_path
skip=()
# weightsTableTag must be re-read by a human; the test fails until they do.
[ $PIN_CHANGED = 0 ] || skip=(-skip '^TestUnsupportedWeightsMatchesPin$')
run_check "go test -count=1 ${skip[*]:+${skip[*]} }./..." go test -count=1 "${skip[@]}" ./...
if [[ ${CHECKS[-1]} == "- ok:"* ]]; then CHECKS[-1]+=" ($(grep -c '^ok' "$OUT/check-$n.log") packages ok)"; fi
[ $GEN_OK = 1 ] || { CHECKS+=("- **FAILED**: go run gen_rpcproto.go (needs network)"); FAILED=1; }
PATCHES=skipped
if git diff --name-only "$first_parent" "$merge_commit" | grep -qE '^(llama/|LLAMA_CPP_VERSION$)'; then
  if command -v cmake >/dev/null; then run_check 'CI "patches" job: llama/server configure and llama/rpc-patches apply' patches_check; PATCHES=ran
  else CHECKS+=('- not run: CI "patches" job (llama/ changed but cmake is not installed)'); fi
fi

# ---- PR body --------------------------------------------------------------
BODY=$OUT/pr-body.md
{
  echo "Sync of upstream Ollama $TAG (commit $(git rev-parse --short "$tagc")) onto \`$start\` ($(git rev-parse --short "$first_parent"))."
  echo "A plain \`--no-ff\` merge of the upstream tag, so upstream commit hashes are kept: **merge it with a merge commit, not squash.**"
  echo "$upstream_commits upstream commits, $nfiles files. Made by \`scripts/sync-upstream.sh\` (docs/upstream-sync.md)."
  echo
  if [ $PIN_CHANGED = 1 ]; then
    echo "## llama.cpp pin changed: needs a human"
    echo
    echo "\`LLAMA_CPP_VERSION\` $pin_before -> **$pin_after**. RPC protocol $proto_before -> **$proto_after** (\`cluster/rpcproto_gen.go\` regenerated from the header at $pin_after)."
    if [ "${proto_before%%.*}" != "${proto_after%%.*}" ]; then
      echo
      echo "**The protocol major changed: builds from this branch do not pair with earlier fork releases. All nodes in a cluster must be upgraded together;** say so in the release notes (see docs/cluster.mdx, \"Incompatible peers\")."
    fi
    echo
    echo "Still to do by hand (not done by the script):"
    echo "- Re-read \`supports_op\` in the llama.cpp backends at $pin_after and update \`cluster/capability.go\` (\`unsupportedWeights\`, then \`weightsTableTag\`). \`TestUnsupportedWeightsMatchesPin\` fails until this is done, and was skipped in the check below."
    echo "- Update \`docs/cluster.mdx\` where it names the llama.cpp tag, the protocol numbers or the unsupported-weights table."
    echo "- Re-read the RPC code between the two tags (HELLO layout, \`-c\` cache naming, runner log lines) as in the v0.40.21 sync."
    echo
  else
    echo "## No llama.cpp change"
    echo
    echo "\`LLAMA_CPP_VERSION\` is still $pin_after, so the RPC pin (protocol $proto_after) is unchanged."
    echo
  fi
  echo "## What upstream changed"
  echo
  echo "Upstream commit subjects (merges left out):"
  echo
  git log --no-merges --format='- %s' "$(git merge-base "$first_parent" "$tagc")..$tagc" | clean | head -n 80
  [ "$upstream_commits" -le 80 ] || echo "- ... and $((upstream_commits - 80)) more"
  echo
  echo "## Conflicts and resolutions"
  echo
  if [ ${#RESOLVED[@]} -eq 0 ]; then echo "None."; else
    echo "${#RESOLVED[@]} files conflicted; each resolved by a rule in the script:"
    echo
    for r in "${RESOLVED[@]}"; do echo "- \`${r%%|*}\`: ${r#*|}"; done
  fi
  echo
  echo "Module path: re-applied in the merge commit to ${#rewrite[@]} Go files and \`go.mod\`; gofmt rewrote ${#unformatted[@]} files for import order."
  echo
  echo "## Checks"
  echo
  echo "Measured by the script on $(uname -s) $(uname -m), $(go version | awk '{print $3}'):"
  echo
  printf '%s\n' "${CHECKS[@]}"
  echo
  echo "## Not verified"
  echo
  echo "- No GPU, MLX runtime, RPC head+worker run, or Metal hardware."
  echo "- Darwin-only and Windows-only code (cgo, \`app/\`, \`discover/*_darwin.go\`, the MLX packages) was not compiled; hosted CI covers what it covers."
  [ "$PATCHES" = ran ] || echo "- C++ and the CI \"patches\" job were not run (\`llama/\` unchanged, or no cmake)."
  [ "$PATCHES" = skipped ] || echo "- C++ was configured but not compiled or run."
  echo "- The release, node upgrades and the protocol-pairing check on real nodes stay manual."
  if [ -n "${SYNC_CI_NOTE:-}" ]; then echo; echo "## CI"; echo; echo "$SYNC_CI_NOTE"; fi
  case $TAG in *-rc*)
    echo; echo "## Plan"; echo
    echo "This is an rc tag. When the next tag of this release is out, run the script again; it merges that tag into this branch (still \`--no-ff\`, no squash, no rebase) and re-checks \`LLAMA_CPP_VERSION\`." ;;
  esac
  echo
  echo "$PR_FOOTER"
} > "$BODY"
echo "$branch" > "$OUT/branch"

# ---- push ------------------------------------------------------------------
if [ $DRY = 1 ]; then
  log "dry run: not pushing. Branch $branch at $(git rev-parse --short HEAD) in $PWD"
else
  # Plain push to the fork: no --force, no --tags, no other remote.
  git push origin "HEAD:refs/heads/$branch"
fi
log "PR body: $BODY"
[ $DRY = 1 ] || log "open the PR: gh pr create --draft --base main --head $branch --title 'Sync upstream Ollama $TAG' --body-file $BODY"
[ $FAILED = 0 ] || { log "a check failed, see $BODY"; exit $EXIT_CHECKS; }
