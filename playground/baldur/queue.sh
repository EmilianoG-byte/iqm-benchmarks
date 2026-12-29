#!/usr/bin/env bash
# A job queue on Baldur: keeps MAX_CORES / CORES_PER_JOB jobs running, each through run.sh on its own block of cores,
# and starts the next job of a list as soon as a block is free. Started by stage3_rehearsal.sh cqueue inside a tmux
# session of its own; it can also be run by hand inside tmux.
#
# Usage: MAX_CORES=8 [FIRST_CORE=0] [CORES_PER_JOB=2] [POLL_SECONDS=120] playground/baldur/queue.sh <queue name> <jobs file>
#
# The jobs file has one job per line, "name|output|requires|command" (paths relative to the scripts folder; "-" for
# none); blank lines and lines starting with # are ignored. Jobs start in the order of the file:
# - a job whose output exists is skipped (finished earlier), and so is a job whose tmux session is already running
#   (started outside the queue);
# - a job whose required file does not exist yet waits until it appears (it is the output of an earlier job that is
#   still running), and later jobs that are ready start before it; if nothing is running any more and a job still
#   waits, the queue stops with an error;
# - the file is read again before every job, so lines appended while the queue runs are picked up. Only append: the
#   queue remembers how many lines it has started.
# The queue ends when every job has started and every job it started has finished. Each finished job's exit code
# (from logs/<name>.cmd, written by run.sh) is reported in the queue's log.
set -uo pipefail                       # no -e: a job that fails to start must not stop the queue

if [[ $# -ne 2 ]]; then sed -n '2,19p' "$0"; exit 1; fi
QUEUE_NAME="$1"
JOBS_FILE="$2"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
SCRIPTS="$REPO/playground/gauge/identifiability_and_cramer_rao/scripts"
LOGS="$REPO/playground/gauge/identifiability_and_cramer_rao/logs"
FIRST_CORE="${FIRST_CORE:-0}"
CORES_PER_JOB="${CORES_PER_JOB:-2}"
POLL_SECONDS="${POLL_SECONDS:-120}"
if [[ -z "${MAX_CORES:-}" ]]; then echo "set MAX_CORES (e.g. MAX_CORES=8)" >&2; exit 1; fi
NUM_SLOTS=$(( MAX_CORES / CORES_PER_JOB ))
if (( NUM_SLOTS < 1 )); then echo "MAX_CORES=$MAX_CORES is less than CORES_PER_JOB=$CORES_PER_JOB" >&2; exit 1; fi
if [[ ! -f "$JOBS_FILE" ]]; then echo "no jobs file $JOBS_FILE" >&2; exit 1; fi

slot_job=()                            # name of the job last started in each slot ("" if none)
for (( slot = 0; slot < NUM_SLOTS; slot++ )); do slot_job[slot]=""; done

say() { echo "[$(date '+%Y-%m-%dT%H:%M:%S%z')] $*"; }

slot_is_busy() {   # slot_is_busy <slot>: true while the job last started in that slot is running
    local name="${slot_job[$1]}"
    [[ -n "$name" ]] && tmux has-session -t "$name" 2>/dev/null
}

any_slot_busy() {
    local slot
    for (( slot = 0; slot < NUM_SLOTS; slot++ )); do slot_is_busy "$slot" && return 0; done
    return 1
}

report_finished_jobs() {   # report and clear every slot whose job has ended
    local slot name
    for (( slot = 0; slot < NUM_SLOTS; slot++ )); do
        name="${slot_job[slot]}"
        if [[ -n "$name" ]] && ! tmux has-session -t "$name" 2>/dev/null; then
            say "finished $name: $(grep '^finished:' "$LOGS/$name.cmd" 2>/dev/null | tail -1 || echo 'no end time in its .cmd file')"
            slot_job[slot]=""
        fi
    done
}

first_free_slot() {
    local slot
    for (( slot = 0; slot < NUM_SLOTS; slot++ )); do
        if ! slot_is_busy "$slot"; then echo "$slot"; return 0; fi
    done
    return 1
}

say "queue $QUEUE_NAME: $NUM_SLOTS slots of $CORES_PER_JOB cores from core $FIRST_CORE; jobs from $JOBS_FILE"
handled=()                             # handled[i] = 1 once line i of the jobs file has started or been skipped
announced_wait=()                      # announced_wait[i] = 1 once the wait of line i has been reported
while true; do
    report_finished_jobs
    jobs=()
    while IFS= read -r line; do jobs+=("$line"); done < <(grep -v -e '^[[:space:]]*#' -e '^[[:space:]]*$' "$JOBS_FILE")
    # the first job in file order that can start now; jobs waiting for a required file are counted, not started
    ready=-1
    num_waiting=0
    for (( index = 0; index < ${#jobs[@]}; index++ )); do
        [[ -n "${handled[index]:-}" ]] && continue
        IFS='|' read -r name output requires command <<< "${jobs[index]}"
        if [[ "$output" != "-" && -e "$SCRIPTS/$output" ]]; then
            say "skip $name: $output exists"; handled[index]=1; continue
        fi
        if tmux has-session -t "$name" 2>/dev/null; then
            say "skip $name: a tmux session of that name is already running (started outside the queue)"; handled[index]=1; continue
        fi
        if [[ "$requires" != "-" && ! -e "$SCRIPTS/$requires" ]]; then
            if [[ -z "${announced_wait[index]:-}" ]]; then say "$name waits for $requires"; announced_wait[index]=1; fi
            num_waiting=$(( num_waiting + 1 )); continue
        fi
        ready=$index
        break
    done
    if (( ready < 0 )); then
        if any_slot_busy; then sleep "$POLL_SECONDS"; continue; fi
        if (( num_waiting > 0 )); then
            say "stop: $num_waiting job(s) wait for files that do not exist, and no job of the queue is running"; exit 1
        fi
        say "queue $QUEUE_NAME: every job has started and finished"
        break
    fi
    if ! slot=$(first_free_slot); then sleep "$POLL_SECONDS"; continue; fi
    IFS='|' read -r name output requires command <<< "${jobs[ready]}"
    first=$(( FIRST_CORE + slot * CORES_PER_JOB ))
    last=$(( first + CORES_PER_JOB - 1 ))
    # shellcheck disable=SC2086
    if CORES="$first-$last" "$HERE/run.sh" "$name" $command; then
        slot_job[slot]="$name"
        say "started $name on cores $first-$last (slot $slot)"
    else
        say "could not start $name (run.sh failed); continuing with the next job"
    fi
    handled[ready]=1
    sleep 5
done
