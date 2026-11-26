#!/bin/zsh
# Refits of warm_start_2q.ipynb (OPTIMIZATION.md). Usage: zsh 29_run_warm_start.sh [warm|oracle|controls|all]
# The chains are independent and can run in parallel. Existing files are skipped.
#   warm:     noise 0.3 design, warm start around the truth, displacement c = 1 (10 datasets)
#   oracle:   the same, c = 0: start exactly at the truth (10 datasets)
#   controls: noise 0.05 design, warm start c = 1 (10 datasets; its cold fits converge, so they are the reference);
#             noise 0.3 design, cold start with the warm-start optimizer settings and saved cost histories (2 datasets)
# Optimizer of all warm and control fits: 60 outer iterations, absolute tolerance 0.02 nat, relative precision 1e-6.
set -e
cd "$(dirname $0)"
NOISE03="--noise-strength 0.3 --N 600 --m 2200 --L-max 28"
NOISE005="--noise-strength 0.05 --N 400 --m 150 --L-max 32"
TIGHT="--absolute-tolerance 0.02 --relative-precision 1e-6 --num-outer 60"
chain=${1:-all}
if [[ $chain == warm || $chain == all ]]; then
  python 17_ptm_refit_runner.py ${=NOISE03} ${=TIGHT} --init truth --init-scale 1 --tag warm --first 0 --last 10
fi
if [[ $chain == oracle || $chain == all ]]; then
  python 17_ptm_refit_runner.py ${=NOISE03} ${=TIGHT} --init truth --init-scale 0 --tag oracle --first 0 --last 10
fi
if [[ $chain == controls || $chain == all ]]; then
  python 17_ptm_refit_runner.py ${=NOISE005} ${=TIGHT} --init truth --init-scale 1 --tag warm --first 0 --last 10
  python 17_ptm_refit_runner.py ${=NOISE03} ${=TIGHT} --init target --tag cold60 --first 0 --last 2
fi
echo "29 $chain DONE"
