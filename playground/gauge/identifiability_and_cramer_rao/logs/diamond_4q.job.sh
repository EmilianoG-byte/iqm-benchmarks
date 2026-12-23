#!/usr/bin/env bash
source /home/qemigod/venvs/qcvv-env/bin/activate
cd /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/scripts
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1
taskset -c 0-7 python 58_diamond_distances_4q.py run --fit-dir ../data/rehearsal_4q/2026-12-10_N2300_L64 --workers 8 > /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/logs/diamond_4q.log 2>&1
status=$?
echo "finished: $(date -Iseconds), exit code $status" >> /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/logs/diamond_4q.cmd
