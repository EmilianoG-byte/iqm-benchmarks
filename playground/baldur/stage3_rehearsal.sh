#!/usr/bin/env bash
# Stage 3 of FOUR_QUBIT_DEVICE.md on Baldur: the rehearsal, two simulated fits at the design proposed at checkpoint 1.
# Each process runs in its own tmux session through run.sh; the cores are split evenly between the processes of a step.
#
# Usage: playground/baldur/stage3_rehearsal.sh <step>   (DESIGN_RUN_DIR=..., REHEARSAL_DIR=... to change the folders)
#   setup    rehearsal folder: the design run's settings with noise seed 42 (the truth) and its selection.json   seconds
#   truth    the truth: rough prior x2 with noise seed 42                                                         ~10-20 min
#   run      the two fits (datasets 0 and 1) and, alongside, the van Trees widths at the truth
#            (tau_0 at the reference design, then the selected design)                                            one fit time
#   status   running sessions and finished fits
set -euo pipefail

STEP="${1:-status}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERE="$REPO/playground/baldur"
SCRIPTS="$REPO/playground/gauge/identifiability_and_cramer_rao/scripts"
DESIGN_RUN_DIR="${DESIGN_RUN_DIR:-../data/design_4q/2026-12-03_provisional}"     # relative to the scripts folder
REHEARSAL_DIR="${REHEARSAL_DIR:-../data/rehearsal_4q/2026-12-03_provisional}"
TOTAL_CORES="$(nproc)"
PYTHON="${VENV:-$HOME/venvs/qcvv-env}/bin/python"

launch_all() {   # launch_all "<name>|<command>" ... : every job on its own contiguous block of cores
    local count=$# index=0 per_job
    per_job=$(( TOTAL_CORES / count )); if (( per_job < 1 )); then per_job=1; fi
    for job in "$@"; do
        local name="${job%%|*}" command="${job#*|}"
        # shellcheck disable=SC2086
        CORES="$(( index * per_job ))-$(( index * per_job + per_job - 1 ))" "$HERE/run.sh" "$name" $command
        index=$(( index + 1 ))
    done
}

field() {   # field <python expression on run.json as r>
    (cd "$SCRIPTS" && "$PYTHON" -c "import json; r = json.load(open('$REHEARSAL_DIR/run.json')); print($1)")
}

case "$STEP" in
    setup)
        (cd "$SCRIPTS" && "$PYTHON" 35_rehearsal_4q.py setup --design-run-dir "$DESIGN_RUN_DIR" --rehearsal-dir "$REHEARSAL_DIR")
        ;;
    truth)
        launch_all "truth_x2|python 34_device_design_4q.py prior --run-dir $REHEARSAL_DIR --scale 2"
        ;;
    run)
        N="$(field "r['selection']['N']")"; L="$(field "r['selection']['L_max']")"
        RN="$(field "r['reference']['N']")"; RL="$(field "r['reference']['L']")"
        jobs=("rehearsal_fit_d0|python 35_rehearsal_4q.py fit --rehearsal-dir $REHEARSAL_DIR --dataset 0"
              "rehearsal_fit_d1|python 35_rehearsal_4q.py fit --rehearsal-dir $REHEARSAL_DIR --dataset 1"
              "truth_point_N${N}_L${L}|python 34_device_design_4q.py point --run-dir $REHEARSAL_DIR --N $N --L $L --scale 2")
        if [[ "$N" != "$RN" || "$L" != "$RL" ]]; then
            jobs+=("truth_tau0|python 34_device_design_4q.py point --run-dir $REHEARSAL_DIR --N $RN --L $RL --scale 2 --tau0-only")
        fi
        launch_all "${jobs[@]}"
        ;;
    status)
        tmux ls 2>/dev/null || echo "no tmux sessions running"
        echo "finished fits:"; ls "$SCRIPTS/$REHEARSAL_DIR/fits" 2>/dev/null | grep json || true
        ;;
    *)
        sed -n '2,12p' "$0"; exit 1
        ;;
esac
