#!/usr/bin/env bash
source /home/qemigod/venvs/qcvv-env/bin/activate
cd /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/scripts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1
taskset -c 7-7 python 34_device_design_4q.py point --run-dir ../data/rehearsal_4q/2026-12-03_provisional --N 2300 --L 40 --scale 2 > /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/logs/truth_point_N2300_L40.log 2>&1
status=$?
echo "finished: $(date -Iseconds), exit code $status" >> /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/logs/truth_point_N2300_L40.cmd
