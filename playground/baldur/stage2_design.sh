#!/usr/bin/env bash
# Stages 1 and 2 of FOUR_QUBIT_DEVICE.md on Baldur (run stage0_check.sh first): the rough priors (Stage 1), then the
# three rounds of design evaluations and the fit probe (Stage 2). Each evaluation is one process (scripts 34 and 35)
# started with run.sh in its own tmux session; the allowed cores are split evenly between the processes of a step.
# Every script skips outputs that exist, so a step can be relaunched safely.
#
# Usage: playground/baldur/stage2_design.sh <step>
#   environment: RUN_DIR=... output folder; MAX_CORES=n, FIRST_CORE=k use only cores k..k+n-1 (shared machine);
#                DRY_RUN=1 prints the jobs and their cores without starting them
#   setup    Stage 1: snapshot (2026-11-30 calibration, QB1 QB2 QB4 QB5) and run settings            seconds
#   priors   Stage 1: rough priors x1, x2, x4 in parallel (3 processes)                              ~10-20 min
#   round1   (N, L_max) = (2300, 24), (2300, 40), (2300, 64) at x1 and x2, and fit probes at
#            (2300, 24) and (2300, 64) on data from the x2 prior                                       ~30-60 min
#   round1a  first wave of round1: L_max 24 and 64 at x1 and x2 (4 processes)
#   round1b  second wave of round1: L_max 40 at x1 and x2, and the two fit probes (4 processes)
#   select   requirements table and proposed design (run after every round)                         seconds
#   round2   N = 1750 and 3500 at the depth proposed by `select` after round 1, at x1 and x2           ~30 min
#            (ROUND2_N="1400 1750" and ROUND2_L=... choose other N values and another depth)
#   round3   at the design proposed after round 2 (or ROUND3_N=..., ROUND3_L=...): the x4 prior (tau_0 at
#            the reference, then the design) and the rare-outcome check at x2 and x1                ~30 min
#   deep     N = 2300 at L_max 96 and 128 (DEEP_N, DEEP_L choose others), priors x1 and x2: the information against
#            depth beyond 64 (FOUR_QUBIT_DEVICE.md 7.23); 4 processes, ~30-60 min, ~7 GB each [Inferred from 24-64].
#            Analysis with the depth-64 fits: python 51_depth_and_shots_4q.py. Do not run `select` afterwards unless
#            the design is to be re-chosen: it rewrites selection.json.
#   status   running sessions and finished evaluations
set -euo pipefail

STEP="${1:-status}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERE="$REPO/playground/baldur"
RUN_DIR="${RUN_DIR:-../data/design_4q/2026-12-03_provisional}"    # relative to the scripts folder
SCRIPTS="$REPO/playground/gauge/identifiability_and_cramer_rao/scripts"
CALIBRATION="../data/device/2026-11-30_garnet_QB1_QB2"
TOTAL_CORES="$(nproc)"
PYTHON="${VENV:-$HOME/venvs/qcvv-env}/bin/python"

# Cores used by this step: MAX_CORES of them starting at FIRST_CORE (default: all). Set MAX_CORES on a shared machine.
for variable in MAX_CORES FIRST_CORE; do
    if [[ -n "${!variable:-}" && ! "${!variable}" =~ ^[0-9]+$ ]]; then
        echo "$variable must be a whole number of cores (got '${!variable}'), e.g. MAX_CORES=24" >&2; exit 1
    fi
done
FIRST_CORE="${FIRST_CORE:-0}"
MAX_CORES="${MAX_CORES:-$(( TOTAL_CORES - FIRST_CORE ))}"
if (( FIRST_CORE + MAX_CORES > TOTAL_CORES )); then MAX_CORES=$(( TOTAL_CORES - FIRST_CORE )); fi

# launch_all "<name>|<command>" ... : every job on its own contiguous block of the allowed cores (DRY_RUN=1: print only).
launch_all() {
    local count=$# index=0 per_job
    per_job=$(( MAX_CORES / count ))
    if (( per_job < 1 )); then
        echo "only $MAX_CORES cores for $count jobs: raise MAX_CORES or run fewer jobs at once" >&2; exit 1
    fi
    for job in "$@"; do
        local name="${job%%|*}" command="${job#*|}"
        local first=$(( FIRST_CORE + index * per_job ))
        local last=$(( first + per_job - 1 ))
        if [[ "${DRY_RUN:-0}" == "1" ]]; then
            echo "would start $name on cores $first-$last: $command"
        else
            # shellcheck disable=SC2086
            CORES="$first-$last" "$HERE/run.sh" "$name" $command
        fi
        index=$(( index + 1 ))
    done
}

selected() {   # selected <key>: a field of selection.json
    (cd "$SCRIPTS" && "$PYTHON" -c "import json,sys; print(json.load(open('$RUN_DIR/selection.json'))['$1'])")
}

reference() {  # reference <N|L>: the reference design of run.json
    (cd "$SCRIPTS" && "$PYTHON" -c "import json; print(json.load(open('$RUN_DIR/run.json'))['reference']['$1'])")
}

case "$STEP" in
    setup)
        (cd "$SCRIPTS" && "$PYTHON" 34_device_design_4q.py setup --run-dir "$RUN_DIR" \
            --calibration-raw "$CALIBRATION/calibration_raw.json" --metric-keys "$CALIBRATION/metric_keys.json" \
            --qubits QB1 QB2 QB4 QB5 --pairs QB1-QB2 QB4-QB5)
        ;;
    priors)
        launch_all "prior_x1|python 34_device_design_4q.py prior --run-dir $RUN_DIR --scale 1" \
                   "prior_x2|python 34_device_design_4q.py prior --run-dir $RUN_DIR --scale 2" \
                   "prior_x4|python 34_device_design_4q.py prior --run-dir $RUN_DIR --scale 4"
        ;;
    round1|round1a|round1b)
        # round1 starts all 8 processes at once. round1a and round1b split them in two waves of 4 when memory is short
        # (Baldur, 2026-12-04: 70 GB available, 8 physical cores). round1a holds the reference L_max = 24 (it computes
        # tau_0) and L_max = 64, the two ends of the depth range; round1b the middle depth and the two fit probes.
        jobs=()
        case "$STEP" in round1) depths="24 40 64";; round1a) depths="24 64";; round1b) depths="40";; esac
        for L in $depths; do
            for scale in 1 2; do
                jobs+=("point_N2300_L${L}_x${scale}|python 34_device_design_4q.py point --run-dir $RUN_DIR --N 2300 --L $L --scale $scale")
            done
        done
        if [[ "$STEP" != "round1a" ]]; then
            for L in 24 64; do
                jobs+=("probe_N2300_L${L}_x2|python 35_rehearsal_4q.py probe --design-run-dir $RUN_DIR --N 2300 --L $L --scale 2")
            done
        fi
        launch_all "${jobs[@]}"
        ;;
    select)
        (cd "$SCRIPTS" && "$PYTHON" 34_device_design_4q.py select --run-dir "$RUN_DIR")
        ;;
    round2)
        L="${ROUND2_L:-$(selected L_max)}"
        jobs=()
        for N in ${ROUND2_N:-1750 3500}; do
            for scale in 1 2; do
                jobs+=("point_N${N}_L${L}_x${scale}|python 34_device_design_4q.py point --run-dir $RUN_DIR --N $N --L $L --scale $scale")
            done
        done
        launch_all "${jobs[@]}"
        ;;
    deep)
        jobs=()
        for L in ${DEEP_L:-96 128}; do
            for scale in 1 2; do
                jobs+=("point_N${DEEP_N:-2300}_L${L}_x${scale}|python 34_device_design_4q.py point --run-dir $RUN_DIR --N ${DEEP_N:-2300} --L $L --scale $scale")
            done
        done
        launch_all "${jobs[@]}"
        ;;
    round3)
        N="${ROUND3_N:-$(selected N)}"; L="${ROUND3_L:-$(selected L_max)}"
        jobs=("point_N${N}_L${L}_x4|python 34_device_design_4q.py point --run-dir $RUN_DIR --N $N --L $L --scale 4"
              "merged_N${N}_L${L}_x2|python 34_device_design_4q.py merged --run-dir $RUN_DIR --N $N --L $L --scale 2"
              "merged_N${N}_L${L}_x1|python 34_device_design_4q.py merged --run-dir $RUN_DIR --N $N --L $L --scale 1")
        if [[ "$N" != "$(reference N)" || "$L" != "$(reference L)" ]]; then
            jobs+=("tau0_x4|python 34_device_design_4q.py point --run-dir $RUN_DIR --N $(reference N) --L $(reference L) --scale 4 --tau0-only")
        fi
        launch_all "${jobs[@]}"
        ;;
    status)
        tmux ls 2>/dev/null || echo "no tmux sessions running"
        echo "finished evaluations:"; ls "$SCRIPTS/$RUN_DIR/points" 2>/dev/null | grep json || true
        echo "probes:"; ls "$SCRIPTS/$RUN_DIR/probe" 2>/dev/null | grep json || true
        ;;
    *)
        sed -n '2,25p' "$0"; exit 1
        ;;
esac
