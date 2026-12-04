#!/usr/bin/env bash
# Stage 0 of FOUR_QUBIT_DEVICE.md: read-only check of Baldur before any long run. Nothing is installed or changed.
#
# Usage (on Baldur): playground/baldur/stage0_check.sh            (QUICK=1 skips the eigendecomposition benchmark)
# Prints, and saves to logs/stage0_check_<host>_<date>.log:
#   1. the machine: cores, sockets and memory domains (NUMA), free memory and disk, load and the heaviest processes
#      (is anybody else using the machine?);
#   2. the tools the runner needs: tmux, taskset, GNU time (optional), rsync;
#   3. the Python environment: versions, the BLAS/LAPACK behind numpy/scipy, jax with 64-bit floats;
#   4. a benchmark of the step that dominates a design evaluation: the symmetric eigendecomposition (scipy eigh, driver
#      "evr") of a random 4000 x 4000 matrix with 1, 4, 8, 16, ... threads, scaled by (18047 / 4000)^3 to the four-qubit
#      Fisher information (D = 18 047; 9.1 min on the M2 Pro laptop, VALIDITY 8.3). The scaling shows how many design
#      points to run in parallel: if 16 threads are not much faster than 4, run several points on 4 cores each.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOGS="$REPO/playground/gauge/identifiability_and_cramer_rao/logs"
VENV="${VENV:-$HOME/venvs/qcvv-env}"
mkdir -p "$LOGS"
LOG="$LOGS/stage0_check_$(hostname -s)_$(date +%Y-%m-%d_%H%M).log"
TOTAL_CORES="$(nproc)"

{
echo "=== 1. machine ($(hostname), $(date -Iseconds))"
echo "cores available to this shell (nproc): $TOTAL_CORES"
lscpu 2>/dev/null | grep -E "^(Model name|Socket\(s\)|Core\(s\) per socket|Thread\(s\) per core|NUMA node\(s\)|NUMA node[0-9]+ CPU)" || echo "lscpu not available"
echo "logical CPUs sharing one physical core (thread siblings):"
cat /sys/devices/system/cpu/cpu*/topology/thread_siblings_list 2>/dev/null | sort -u -t- -n | tr '\n' ' ' || echo "not available"
echo
echo; free -g 2>/dev/null || echo "free not available"
echo; df -h "$REPO" | tail -1 | awk '{print "disk at the repository: " $4 " free of " $2}'
echo; echo "load average (1, 5, 15 min): $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null || uptime)"
echo "logged-in users: $(who | awk '{print $1}' | sort -u | tr '\n' ' ')"
echo "heaviest processes:"; ps -eo user,pcpu,pmem,etime,comm --sort=-pcpu 2>/dev/null | head -8
echo "tmux sessions: $(tmux ls 2>/dev/null | wc -l)"

echo; echo "=== 2. tools"
for tool in tmux taskset rsync git; do
    printf "%-8s %s\n" "$tool" "$(command -v "$tool" || echo 'MISSING')"
done
if [[ -x /usr/bin/time ]] && /usr/bin/time -v true >/dev/null 2>&1; then
    echo "GNU time /usr/bin/time -v: available (wall time and peak memory go into every log)"
else
    echo "GNU time: not available (optional; the scripts record their own times and peak memory)"
fi

echo; echo "=== 3. python environment ($VENV)"
if [[ ! -x "$VENV/bin/python" ]]; then
    echo "MISSING: $VENV/bin/python"
else
    echo "git commit: $(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet || echo ' (with local changes)')"
    "$VENV/bin/python" - <<'PYTHON'
import importlib, sys
print("python", sys.version.split()[0])
for name in ("numpy", "scipy", "jax", "jaxlib", "qiskit", "iqm.qiskit_iqm", "nbformat"):
    try:
        module = importlib.import_module(name)
        print(f"{name:12s} {getattr(module, '__version__', '?')}")
    except Exception as error:
        print(f"{name:12s} MISSING ({error.__class__.__name__})")
try:
    from threadpoolctl import threadpool_info
    for pool in threadpool_info():
        print(f"thread pool: {pool.get('internal_api')} ({pool.get('user_api')}), {pool.get('num_threads')} threads, {pool.get('filepath')}")
except ImportError:
    import numpy, io, contextlib
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        numpy.show_config()
    lines = [line.strip() for line in buffer.getvalue().splitlines() if any(key in line.lower() for key in ("name", "openblas", "mkl", "blas", "lapack"))]
    print("numpy BLAS/LAPACK (threadpoolctl not installed):", "; ".join(lines[:8]))
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
print("jax devices:", jax.devices(), "| 64-bit floats:", jnp.ones(1).dtype == jnp.float64)
import mGST.simulate, iqm.benchmarks
print("mGST from:", mGST.simulate.__file__)
PYTHON
fi

if [[ "${QUICK:-0}" != "1" && -x "$VENV/bin/python" ]]; then
    echo; echo "=== 4. eigendecomposition benchmark (4000 x 4000, scaled to D = 18 047)"
    for threads in 1 4 8 16 32 64 128; do
        (( threads > TOTAL_CORES )) && break
        OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads MKL_NUM_THREADS=$threads taskset -c "0-$((threads - 1))" "$VENV/bin/python" - "$threads" <<'PYTHON'
import sys, time
import numpy as np, scipy.linalg
size = 4000
matrix = np.random.default_rng(0).standard_normal((size, size))
matrix = matrix @ matrix.T
start = time.perf_counter()
scipy.linalg.eigh(matrix, driver="evr", overwrite_a=True, check_finite=False)
seconds = time.perf_counter() - start
print(f"{int(sys.argv[1]):4d} threads: {seconds:6.1f} s at n = 4000 -> about {seconds * (18047 / size) ** 3 / 60:5.1f} min at D = 18 047")
PYTHON
    done
    echo "(laptop reference: 9.1 min for D = 18 047 on an M2 Pro, VALIDITY 8.3)"
fi
} 2>&1 | tee "$LOG"
echo "saved $LOG"
