#!/usr/bin/env bash
source /home/qemigod/venvs/qcvv-env/bin/activate
cd /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/scripts
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1
taskset -c 0-1 python 35_rehearsal_4q.py fit --dataset 0 --freeze-outer 1 --keep-trajectory --rehearsal-dir ../data/rehearsal_4q/2026-12-10_N2300_L24 > /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/logs/depth_L24.log 2>&1
status=$?
echo "finished: $(date -Iseconds), exit code $status" >> /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/logs/depth_L24.cmd
