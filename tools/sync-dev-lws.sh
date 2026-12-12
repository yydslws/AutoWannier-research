#!/usr/bin/env bash
# Run from a checkout with separate research and rj remotes.
set -euo pipefail
if (( $# > 1 )); then
  echo "Expected one mode" >&2
  exit 2
fi
mode=${1:---check}
case "$mode" in
  --check|--sync|--publish) ;;
  *) echo "Usage: $0 [--check|--sync|--publish]" >&2; exit 2 ;;
esac
ref=refs/heads/dev-lws
fail() { echo "$*" >&2; exit 1; }
remote_head() {
  git ls-remote --exit-code "$1" "$ref" | cut -f1
}
check_heads() {
  source_sha=$(remote_head research)
  mirror_sha=$(remote_head rj)
  printf 'research %s\nrj       %s\n' "$source_sha" "$mirror_sha"
  [[ "$source_sha" == "$mirror_sha" ]]
}
if [[ "$mode" == --check ]]; then
  check_heads
  exit
fi
for remote in research rj; do
  url=$(git remote get-url "$remote")
  [[ $(git remote get-url --push --all "$remote") == "$url" ]] ||
    fail "$remote must have a single matching fetch/push URL"
  git fetch --no-tags "$remote" "$ref"
  sha=$(git rev-parse FETCH_HEAD)
  if [[ "$remote" == research ]]; then source_sha=$sha; else mirror_sha=$sha; fi
done
git merge-base --is-ancestor "$mirror_sha" "$source_sha" ||
  fail 'rj has independent commits. Review both histories before syncing.'
target=$source_sha
if [[ "$mode" == --publish ]]; then
  [[ $(git branch --show-current) == dev-lws && -z $(git status --porcelain) ]] ||
    fail 'Publish from a clean dev-lws checkout.'
  target=$(git rev-parse HEAD)
  git merge-base --is-ancestor "$source_sha" "$target" ||
    fail 'Integrate research/dev-lws first.'
  git push research "$target:$ref"
fi
[[ $(remote_head research) == "$target" ]] || fail 'research changed. Retry after review.'
git push rj "$target:$ref"
check_heads
[[ "$source_sha" == "$target" ]] || fail 'Remote changed during sync.'
