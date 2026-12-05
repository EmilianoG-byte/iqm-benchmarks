#!/usr/bin/env bash
source /home/qemigod/venvs/qcvv-env/bin/activate
cd /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/scripts
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1
taskset -c 0-7 python 34_device_design_4q.py prior --run-dir ../data/rehearsal_4q/2026-12-03_provisional --scale 2 > /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/logs/truth_x2.log 2>&1
status=$?
echo "finished: $(date -Iseconds), exit code $status" >> /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/logs/truth_x2.cmd
