#!/usr/bin/env bash
source /home/qemigod/venvs/qcvv-env/bin/activate
cd /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/scripts
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1
taskset -c 6-7 python 35_rehearsal_4q.py bootstrap --keep-trajectory --rehearsal-dir ../data/rehearsal_4q/2026-12-10_N2300_L64 --source d0_T3_m10x_fz1 --replicate 11 > /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/logs/boot64_r11.log 2>&1
status=$?
echo "finished: $(date -Iseconds), exit code $status" >> /home/qemigod/iqm-benchmarks/playground/gauge/identifiability_and_cramer_rao/logs/boot64_r11.cmd
