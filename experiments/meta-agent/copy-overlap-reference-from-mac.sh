#!/bin/bash
# Run on the Mac with existing papp-gpu-bz and cmt SSH aliases.
# Source is read-only. Copy archived CODE/JSON first, not unknown PAO/model data.
set -euo pipefail
if [ "$#" -gt 1 ]; then
  echo 'Usage: bash copy-overlap-reference-from-mac.sh [/absolute/old/git/root]' >&2
  exit 2
fi
source_root=${1:-AUTO}
case "$source_root" in
  /*|AUTO) ;;
  *) echo 'Source must be an absolute Git root' >&2; exit 2;;
esac
if [[ "$source_root" != AUTO && ! "$source_root" =~ ^/[a-zA-Z0-9_./-]+$ ]]; then
  echo 'This helper requires a path with letters/numbers/_/./-/ and no spaces' >&2
  exit 2
fi
stamp=$(date +%Y%m%d-%H%M%S)
destination=/home/public/dftcourse3/liwensheng/autowannier-data/meta-agent/overlap-investigation/incoming-archive-$stamp
scratch_dir=$(mktemp -d "${TMPDIR:-/tmp}/aw-overlap-ref.XXXXXX")
trap 'rm -rf "$scratch_dir"' EXIT
ssh papp-gpu-bz "bash -s -- '$source_root'" > "$scratch_dir/reference.tar" <<'REMOTE'
set -euo pipefail
root=$1
commit=847755274ce45746656e9ce188a18ebbc4c8f02f
if [ "$root" = AUTO ]; then
  root=
  listing=$(timeout 55 find /share/lws -maxdepth 6 -name .git -print -prune 2>/dev/null || true)
  while IFS= read -r dotgit; do
    candidate=${dotgit%/.git}
    if [ -n "$candidate" ] && git -C "$candidate" cat-file -e "$commit^{commit}" 2>/dev/null; then
      root=$candidate
      break
    fi
  done <<< "$listing"
  if [ -z "$root" ]; then echo 'No checkout with the pinned archive commit found; supply its Git root explicitly' >&2; exit 1; fi
fi
echo "Reading pinned archive from $root" >&2
test "$(git -C "$root" rev-parse "$commit^{commit}")" = "$commit"
paths=()
for p in archive results experiments/ablation docs/final-results.md docs/regression-investigation.md; do
  if git -C "$root" cat-file -e "$commit:$p" 2>/dev/null; then paths+=("$p"); fi
done
if [ "${#paths[@]}" -eq 0 ]; then echo 'No requested reference paths exist' >&2; exit 1; fi
git -C "$root" archive "$commit" "${paths[@]}"
REMOTE
archive_sha=$(shasum -a 256 "$scratch_dir/reference.tar" | cut -d ' ' -f 1)
ssh cmt "test ! -e '$destination' && mkdir -p '$destination'"
ssh cmt "cat > '$destination/reference.tar'" < "$scratch_dir/reference.tar"
ssh cmt "cd '$destination' && echo '$archive_sha  reference.tar' | sha256sum -c - && tar -xf reference.tar && printf '%s\\n' '847755274ce45746656e9ce188a18ebbc4c8f02f' > source-commit.txt"
echo "Copied archive code/JSON to: $destination"
echo "Archive SHA256: $archive_sha"
echo 'PAO radial functions and historical model matrices have not yet been copied.'
