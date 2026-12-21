#!/usr/bin/env bash
source /home/qemigod/venvs/qcvv-env/bin/activate
cd /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/scripts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1
taskset -c 6-6 python 57_reported_quantity_widths_4q.py d2 > /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/logs/bias_d2.log 2>&1
status=$?
echo "finished: $(date -Iseconds), exit code $status" >> /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/logs/bias_d2.cmd
