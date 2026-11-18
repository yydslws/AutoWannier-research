#!/usr/bin/env bash
# Run on the user's Mac, where both SSH aliases already work.
set -euo pipefail
src_host=${AW_SOURCE_HOST:-papp-gpu-bz}
dst_host=${AW_DEST_HOST:-cmt}
root=/home/public/dftcourse3/liwensheng/autowannier-data/meta-agent/incoming
files=(hamiltonians_pred.h5 overlaps.h5 lat.dat rlat.dat site_positions.dat orbital_types.dat element.dat info.json)
work=$(mktemp -d /tmp/aw-transfer.XXXXXX)
printf 'Transfer manifests: %s\n' "$work"
ssh -n -o BatchMode=yes "$src_host" true
ssh -n -o BatchMode=yes "$dst_host" true
for material in ZrS2 GaS; do
    case "$material" in
        ZrS2) source=/share/lws/projects/autowannier/control/rerun-20261110/outputs/benchmark-method/15/data/ZrS2/preprocessed ;;
        GaS) source=/share/lws/projects/autowannier/control/rerun-20261110/outputs/benchmark-method/7/data/GaS/preprocessed ;;
    esac
    dest="$root/$material"
    printf 'Copying %s\n' "$material"
    ssh -n "$dst_host" mkdir -p "$dest"
    # Do not overwrite different existing inputs or partial files silently.
    if ssh -n "$dst_host" test -e "$dest/hamiltonians_pred.h5"; then
        printf 'Destination already contains input; preserve it and request an audit: %s\n' "$dest" >&2
        exit 2
    fi
    ssh -n "$src_host" "cd $source && sha256sum ${files[*]}" > "$work/$material.before.sha256"
    ssh -n "$src_host" tar -C "$source" -cf - "${files[@]}" |
        ssh "$dst_host" tar -C "$dest" -xf -
    ssh -n "$src_host" "cd $source && sha256sum ${files[*]}" > "$work/$material.after.sha256"
    ssh -n "$dst_host" "cd $dest && sha256sum ${files[*]}" > "$work/$material.received.sha256"
    cmp "$work/$material.before.sha256" "$work/$material.after.sha256"
    cmp "$work/$material.before.sha256" "$work/$material.received.sha256"
    scp "$work/$material.before.sha256" "$dst_host:$dest/source.sha256"
    printf 'Verified: %s (all eight SHA256 values match)\n' "$material"
done
printf 'Both inputs transferred and verified. Tell Codex: 拷好了\n'
