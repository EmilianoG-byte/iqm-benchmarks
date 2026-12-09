#!/usr/bin/env bash
source /home/qemigod/venvs/qcvv-env/bin/activate
cd /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/scripts
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1
taskset -c 6-7 python 34_device_design_4q.py point --run-dir ../data/rehearsal_4q/2026-12-09_N3500_L40 --N 3500 --L 40 --scale 2 > /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/logs/budget_truth_point_N3500.log 2>&1
status=$?
echo "finished: $(date -Iseconds), exit code $status" >> /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/logs/budget_truth_point_N3500.cmd
