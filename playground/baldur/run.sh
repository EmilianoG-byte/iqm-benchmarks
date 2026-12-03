#!/usr/bin/env bash
# Run one long computation on Baldur in a detached tmux session, pinned to a set of cores, with a log.
#
# Usage (from anywhere on Baldur):
#   CORES=0-15 playground/baldur/run.sh <name> <command...>
#   e.g. CORES=0-15 playground/baldur/run.sh point_N2300_L24_x2 python 34_device_design_4q.py point --run-dir ... --N 2300 --L 24 --scale 2
#
# What it does:
# - runs <command> in playground/gauge/identifiability_and_cramer_rao/scripts with the qcvv-env virtual environment
#   (override with VENV=...);
# - pins the process to CORES with taskset (all threads: BLAS/LAPACK, XLA and Python) and sets the BLAS/OpenMP thread
#   counts to the number of cores in CORES, so that parallel runs do not oversubscribe the machine (CORES unset: all);
# - writes logs/<name>.log (output, plus wall time and peak memory from GNU time when available), logs/<name>.cmd
#   (command, cores, start and end time, exit code, git commit) and logs/<name>.job.sh (the exact job that ran);
# - refuses to start if a tmux session <name> is still running.
# Watch: tail -f logs/<name>.log, or tmux attach -t <name> (detach with Ctrl-b d). List running jobs: tmux ls.
set -euo pipefail

if [[ $# -lt 2 ]]; then
    sed -n '2,17p' "$0"; exit 1
fi
NAME="$1"; shift
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPTS="$REPO/playground/gauge/identifiability_and_cramer_rao/scripts"
LOGS="$REPO/playground/gauge/identifiability_and_cramer_rao/logs"
VENV="${VENV:-$HOME/venvs/qcvv-env}"
mkdir -p "$LOGS"

if tmux has-session -t "$NAME" 2>/dev/null; then
    echo "tmux session $NAME is still running; choose another name or wait." >&2; exit 1
fi

if [[ -n "${CORES:-}" ]]; then
    PIN=(taskset -c "$CORES")
    THREADS="$(taskset -c "$CORES" nproc)"
else
    PIN=()
    THREADS="$(nproc)"
fi
TIMER=()
if [[ -x /usr/bin/time ]] && /usr/bin/time -v true >/dev/null 2>&1; then
    TIMER=(/usr/bin/time -v)
fi

{
    echo "name:    $NAME"
    echo "command: $*"
    echo "cores:   ${CORES:-all} ($THREADS threads)"
    echo "started: $(date -Iseconds)"
    echo "commit:  $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)$(git -C "$REPO" diff --quiet 2>/dev/null || echo ' (with local changes)')"
} > "$LOGS/$NAME.cmd"

JOB="$LOGS/$NAME.job.sh"
{
    echo "#!/usr/bin/env bash"
    echo "source $(printf %q "$VENV/bin/activate")"
    echo "cd $(printf %q "$SCRIPTS")"
    echo "export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1"
    printf '%q ' ${PIN[@]+"${PIN[@]}"} ${TIMER[@]+"${TIMER[@]}"} "$@"
    echo "> $(printf %q "$LOGS/$NAME.log") 2>&1"
    echo "status=\$?"
    echo "echo \"finished: \$(date -Iseconds), exit code \$status\" >> $(printf %q "$LOGS/$NAME.cmd")"
} > "$JOB"
chmod +x "$JOB"
tmux new-session -d -s "$NAME" "bash $(printf %q "$JOB")"
echo "started $NAME on cores ${CORES:-all} ($THREADS threads); log: $LOGS/$NAME.log"
