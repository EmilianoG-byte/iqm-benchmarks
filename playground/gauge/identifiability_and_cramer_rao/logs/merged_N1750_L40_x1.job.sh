#!/usr/bin/env bash
source /home/qemigod/venvs/qcvv-env/bin/activate
cd /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/scripts
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1
taskset -c 4-5 python 34_device_design_4q.py merged --run-dir ../data/design_4q/2026-12-03_provisional --N 1750 --L 40 --scale 1 > /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/logs/merged_N1750_L40_x1.log 2>&1
status=$?
echo "finished: $(date -Iseconds), exit code $status" >> /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/logs/merged_N1750_L40_x1.cmd
