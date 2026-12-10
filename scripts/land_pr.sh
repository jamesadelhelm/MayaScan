#!/usr/bin/env bash
# Land a pull request: wait for its checks, fast-forward main and develop to its head, delete its branch.
# Usage: scripts/land_pr.sh PR_NUMBER
set -euo pipefail
pr=${1:?usage: scripts/land_pr.sh PR_NUMBER}
repo=$(gh repo view --json nameWithOwner -q .nameWithOwner 2>/dev/null)
IFS=$'\t' read -r head branch base < <(gh api "repos/$repo/pulls/$pr" -q '[.head.sha, .head.ref, .base.ref] | @tsv')
[[ "$base" == main ]] || { echo "PR #$pr targets $base, not main" >&2; exit 1; }

for _ in $(seq 1 30); do  # checks take a moment to register after a push
  [[ -n "$(gh api "repos/$repo/commits/$head/check-runs" -q '.check_runs[].name' 2>/dev/null)" ]] && break
  sleep 10
done
if ! gh pr checks "$pr" --watch --fail-fast --interval 30 >/dev/null 2>&1; then
  gh pr checks "$pr" 2>/dev/null || true
  echo "PR #$pr: checks did not pass; not landing" >&2
  exit 1
fi
[[ "$(gh api "repos/$repo/pulls/$pr" -q .head.sha)" == "$head" ]] || { echo "PR #$pr changed while waiting; rerun" >&2; exit 1; }

git fetch -q origin
git merge-base --is-ancestor origin/main "$head" || { echo "PR #$pr is behind main: rebase it, push, rerun" >&2; exit 1; }
git push -q origin "${head}:refs/heads/main" "${head}:refs/heads/develop"
git push -q origin --delete "$branch" || true
git fetch -q --prune origin

current=$(git symbolic-ref --short HEAD 2>/dev/null || echo "")
if [[ "$current" == "$branch" ]]; then git checkout -q main; fi
if [[ "$(git symbolic-ref --short HEAD)" == main ]]; then git merge -q --ff-only origin/main; else git branch -f main origin/main; fi
git branch -f develop origin/develop
git branch -D "$branch" >/dev/null 2>&1 || true
echo "PR #$pr landed: main and develop at ${head:0:7}"
