#!/bin/bash
# Run on Mac; needs existing papp-gpu-bz and cmt SSH aliases. No credentials in script.
set -euo pipefail
stage=$(mktemp -d "${TMPDIR:-/tmp}/aw-inputs.XXXXXX")
trap 'rm -rf "$stage"' EXIT
root=/home/public/dftcourse3/liwensheng/autowannier-data/frozen-scdm-extension-20261119/incoming
for material in MoS2 SnSe2; do
  case "$material" in
    MoS2) src=/share/lws/projects/autowannier/pilots-20261105/full-valence-five-materials-20261108/MoS2/preprocessed ;;
    SnSe2) src=/share/lws/projects/autowannier/pilots-20261105/trusted-five-20261109/SnSe2/preprocessed ;;
  esac
  mkdir "$stage/$material"
  # A source-side receipt prevents undetected changes during the copy.
  ssh -o ConnectTimeout=10 papp-gpu-bz "cd '$src' && sha256sum hamiltonians_pred.h5 overlaps.h5 lat.dat rlat.dat site_positions.dat orbital_types.dat element.dat info.json" > "$stage/$material/SHA256SUMS"
  for file in hamiltonians_pred.h5 overlaps.h5 lat.dat rlat.dat site_positions.dat orbital_types.dat element.dat info.json; do
    scp -o ConnectTimeout=10 "papp-gpu-bz:$src/$file" "$stage/$material/$file"
  done
  (cd "$stage/$material" && shasum -a 256 -c SHA256SUMS)
  printf '%s\n' "$src" > "$stage/$material/SOURCE.txt"
  ssh -o ConnectTimeout=10 cmt "mkdir -p '$root'; test ! -e '$root/$material'"
  scp -r -o ConnectTimeout=10 "$stage/$material" "cmt:$root/"
done
