#!/usr/bin/env bash
# Copy the four-qubit outputs and logs from Baldur to this workstation (run on the workstation).
#
# Usage: playground/baldur/fetch.sh [--light]
#   BALDUR=<ssh host>        ssh host or alias of Baldur (default: baldur)
#   REMOTE_REPO=<path>       repository on Baldur (default: iqm-benchmarks, relative to the remote home)
#   --light                  skip the npz arrays (JSON summaries and logs only)
# Copies data/design_4q/, data/rehearsal_4q/, data/device/ and logs/ of identifiability_and_cramer_rao/; existing local
# files are updated, nothing local is deleted.
set -euo pipefail

BALDUR="${BALDUR:-baldur}"
REMOTE_REPO="${REMOTE_REPO:-iqm-benchmarks}"
LOCAL_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
FOLDER="playground/gauge/identifiability_and_cramer_rao"
EXCLUDE=()
if [[ "${1:-}" == "--light" ]]; then EXCLUDE=(--exclude '*.npz'); fi

for part in data/design_4q data/rehearsal_4q data/device logs; do
    if ssh "$BALDUR" "test -d $REMOTE_REPO/$FOLDER/$part"; then
        mkdir -p "$LOCAL_REPO/$FOLDER/$part"
        rsync -az ${EXCLUDE[@]+"${EXCLUDE[@]}"} "$BALDUR:$REMOTE_REPO/$FOLDER/$part/" "$LOCAL_REPO/$FOLDER/$part/"
        echo "fetched $part"
    fi
done
