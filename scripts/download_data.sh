#!/bin/bash
# Fetch the course archives (about 10.6 GB) into $ARCHIVE_DIR. Run from the
# repository root on a node with internet access:
#   bash scripts/download_data.sh
# Safe to re-run: complete files are skipped, partial files are resumed.
set -eo pipefail
source slurm/env.sh
mkdir -p "$ARCHIVE_DIR"
command -v ml >/dev/null && ml WebProxy

# name  Google-Drive-id (from the course notebook)  size-in-bytes
FILES="
clip_train.tar.gz        142xxRoMaHxX3BIfCw_1b_G_dgu-02Yq3  4061323
cc3m_subset_100k.tar.gz  142zQjlOw0Xw4tKzXMrQjYE6NtGRTeasT  3065314291
mscoco_val.tar.gz        142tMsnclHTTPpnTXHSeNgTUlBk4She6o  818528257
val.tar                  1NXhfhwFy-nhdABACkodgYqm9pomDKE39  6745180160
"

echo "$FILES" | while read -r name id size; do
    [ -z "$name" ] && continue
    target="$ARCHIVE_DIR/$name"
    have=0
    [ -f "$target" ] && have=$(wc -c < "$target")
    if [ "$have" -eq "$size" ]; then
        echo "ok       $name"
        continue
    fi
    echo "download $name"
    curl -fL --retry 5 -C - -o "$target" \
        "https://drive.usercontent.google.com/download?id=${id}&export=download&confirm=t"
    have=$(wc -c < "$target")
    if [ "$have" -ne "$size" ]; then
        echo "$name is $have bytes, expected $size." >&2
        echo "Google Drive may be rate limiting. Delete the file and retry later, or download it" >&2
        echo "in a browser and copy it to $ARCHIVE_DIR through the HPRC portal." >&2
        exit 1
    fi
done
echo "all archives present in $ARCHIVE_DIR"
