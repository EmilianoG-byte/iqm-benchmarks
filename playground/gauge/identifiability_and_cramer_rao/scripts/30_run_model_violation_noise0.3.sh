#!/bin/zsh
# Runs of model_violation_rank_2q_noise0.3.ipynb: the model-violation test at the noise-0.3 design
# (L_max 28, N 600, m 2200; truths of Kraus rank k from ptm_design.controlled_rank_gate_set; the fit keeps rank 4).
# Usage: zsh 30_run_model_violation_noise0.3.sh <chain>. The chains are independent and can run in parallel, except that
# "warm16" needs the pseudo-truth of "pseudo16" (it runs it first if missing). Existing files are skipped.
#   pseudo16:  pseudo-truth k = 16 from the truncated truth, then warm-start refits k = 16 around it (10 datasets)
#   pseudo8:   pseudo-truth k = 8 from the truncated truth, then pseudo-truth k = 16 from the perturbed target (check)
#   target:    target-start refits (the pipeline's settings) for k = 4, 16, 8, 2 (10 datasets each)
#   warm4:     warm-start refits k = 4 around the truth (10 datasets)
#   warm8:     optional: warm-start refits k = 8 around its pseudo-truth
#   shots4x:   optional: k = 16 and k = 4 at m = 8800, target start and warm start
set -e
cd "$(dirname $0)"
DESIGN="--noise-strength 0.3 --N 600 --L-max 28"
TIGHT="--absolute-tolerance 0.02 --relative-precision 1e-6 --num-outer 60"
PSEUDO=../data/model_violation
pseudo_truth() { python 28_pseudo_truth_fit.py ${=DESIGN} --truth-rank $1 --init $2; }
pseudo_file() { echo $PSEUDO/pseudo_truth_s0.3_k$1_N600_L28_d12345_truncated.npz; }
case $1 in
  pseudo16)
    [[ -f $(pseudo_file 16) ]] || pseudo_truth 16 truncated
    python 17_ptm_refit_runner.py ${=DESIGN} --m 2200 --truth-rank 16 ${=TIGHT} --init file --init-file $(pseudo_file 16) --tag warm --first 0 --last 10 ;;
  pseudo8)
    [[ -f $(pseudo_file 8) ]] || pseudo_truth 8 truncated
    [[ -f $PSEUDO/pseudo_truth_s0.3_k16_N600_L28_d12345_target.npz ]] || pseudo_truth 16 target ;;
  target)
    for k in 4 16 8 2; do python 17_ptm_refit_runner.py ${=DESIGN} --m 2200 --truth-rank $k --first 0 --last 10; done ;;
  warm4)
    python 17_ptm_refit_runner.py ${=DESIGN} --m 2200 --truth-rank 4 ${=TIGHT} --init truth --tag warm --first 0 --last 10 ;;
  warm8)
    python 17_ptm_refit_runner.py ${=DESIGN} --m 2200 --truth-rank 8 ${=TIGHT} --init file --init-file $(pseudo_file 8) --tag warm --first 0 --last 10 ;;
  shots4x)
    python 17_ptm_refit_runner.py ${=DESIGN} --m 8800 --truth-rank 16 ${=TIGHT} --init file --init-file $(pseudo_file 16) --tag warm --first 0 --last 10
    python 17_ptm_refit_runner.py ${=DESIGN} --m 8800 --truth-rank 4 ${=TIGHT} --init truth --tag warm --first 0 --last 10 ;;
  *) echo "unknown chain $1"; exit 1 ;;
esac
echo "30 $1 DONE"
