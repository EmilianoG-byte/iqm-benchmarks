#!/usr/bin/env bash
# Stage 3 of FOUR_QUBIT_DEVICE.md on Baldur: the rehearsal, two simulated fits at the design proposed at checkpoint 1.
# Each process runs in its own tmux session through run.sh; the cores are split evenly between the processes of a step.
#
# Usage: playground/baldur/stage3_rehearsal.sh <step>   (DESIGN_RUN_DIR=..., REHEARSAL_DIR=... to change the folders;
#        MAX_CORES, FIRST_CORE and DRY_RUN as in stage2_design.sh)
#   setup    rehearsal folder: the design run's settings with noise seed 42 (the truth) and its selection.json   seconds
#   truth    the truth: rough prior x2 with noise seed 42                                                         ~10-20 min
#   run      the two fits (datasets 0 and 1) and, alongside, the van Trees widths at the truth
#            (tau_0 at the reference design, then the selected design)                                            one fit time
#            With MAX_CORES=8: fit d0 on 2 cores, fit d1 on 4 cores (measures how the fit time scales with cores,
#            for the bootstrap layout), the two truth evaluations on 1 core each. Fewer cores: an even split.
#   rank     tests A and B of FOUR_QUBIT_DEVICE.md 7.9: the rank-4 fit on data from truths outside the model, dataset 0,
#            2 cores each (cores FIRST_CORE..FIRST_CORE+3)                                                         one fit time
#              A  rank_gates       every gate at Kraus rank 16, state and POVM of the rehearsal truth (rank 4)
#              B  rank_gates_spam  as A, plus full-rank product state and POVM from the calibration at x2
#   freeze   the fits of checkpoint 2 (datasets 0, 1) and of tests A and B (dataset 0) again, with freeze of 1 outer
#            iteration (STATE_COLLAPSE.md 7, item 1); 2 cores each (cores FIRST_CORE..FIRST_CORE+7); outputs and
#            logs get the suffix _fz1, so the earlier fits and logs stay                                       one fit time
#   diagnostic  the two diagnostic fits for the systematic error of the one-qubit gates (FOUR_QUBIT_DEVICE.md 7.8),
#            freeze 1 as the reference fits d0/d1_T3_fz1; 2 cores each (cores FIRST_CORE..FIRST_CORE+3)    2-4.5 h
#              1  diag_exact      the truth's exact probabilities, m = 430 in the cost -> fits/exact_T3_fz1
#              2  diag_shots_4x   sampled data at 4 x 430 = 1720 shots per circuit     -> fits/d0_T3_m4x_fz1
#            Test 1 may run to the cap of 20 outer iterations: with exact data the relative stopping rule is stricter.
#            Analysis on the laptop after fetch.sh: python 45_diagnostic_fits_4q.py
#   bootcheck  the bootstrap check of the one-qubit bias correction (FOUR_QUBIT_DEVICE.md 7.12): replicates simulated
#            from the estimates of d0_T3_fz1 and d1_T3_fz1 and fitted like them, 2 per source, 2 cores each
#            (cores FIRST_CORE..FIRST_CORE+7; the device bootstrap layout of D1)           -> fits/bootstrap/   ~2.5-3.5 h
#            BOOTSTRAP_SOURCES="..." and BOOTSTRAP_REPLICATES="0 1" choose other sources and replicate indices.
#            Analysis on the laptop after fetch.sh: python 46_bootstrap_check_4q.py
#   budgetsetup  the rehearsal folder of the budget scan (FOUR_QUBIT_DEVICE.md 7.16) at the design BUDGET_N, BUDGET_L
#            (default 3500, 40; it must have an x2 evaluation in the design run), truth and tau_0 copied from
#            REHEARSAL_DIR (same settings and seed, checked)                  -> BUDGET_DIR                     seconds
#   budget   the one-qubit bias at larger shot budgets, dataset 0, freeze 1, 2 cores each (cores FIRST_CORE..+7):
#              budget_N2300_m10x   (2300, 40) at 10 x 430 = 4300 shots per circuit (9.9e6 in all) -> REHEARSAL_DIR/fits/d0_T3_m10x_fz1
#              budget_N2300_m5x    (2300, 40) at  5 x 430 = 2150 (4.9e6 in all)                   -> REHEARSAL_DIR/fits/d0_T3_m5x_fz1
#              budget_N3500_m10x   (3500, 40) at 10 x 280 = 2800 (9.8e6 in all)                   -> BUDGET_DIR/fits/d0_T3_m10x_fz1
#              budget_truth_point  widths at the truth for (3500, 40) (34 point, ~35 min)          -> BUDGET_DIR/points
#            Fits 3-6.5 h (more iterations than at m_run are possible). Analysis on the laptop after fetch.sh (not
#            --light): python 48_budget_bias_4q.py
#   budget10x  only the two fits at 10 x the shots of the budget step (budget_N2300_m10x, budget_N3500_m10x), 2 cores
#            each (cores FIRST_CORE..+3); they were killed by Baldur's reboot of 2026-12-09 06:14 (7.17). The m5x fit
#            took 17 outer iterations of ~860 s: expect ~4.3-4.8 h at (2300, 40) and ~6-7.5 h at (3500, 40)
#            (time per iteration about proportional to N), cap 20 iterations
#   truthstart  the truth-start test (FOUR_QUBIT_DEVICE.md 7.19): the cold-start fits repeated on the same data, started
#            from the rank-4 truth (35 fit --start truth, label suffix _ts), freeze 1, 2 cores each (cores FIRST_CORE..+5):
#              ts_d0_m430    dataset 0, m 430                       -> REHEARSAL_DIR/fits/d0_T3_ts_fz1       ~2-4.5 h
#              ts_d1_m430    dataset 1, m 430                       -> REHEARSAL_DIR/fits/d1_T3_ts_fz1       ~2-4.5 h
#              ts_d0_m10x    dataset 0, m 4300 (10 x 430)           -> REHEARSAL_DIR/fits/d0_T3_m10x_ts_fz1  ~3-4.8 h
#            The upper times are the cap of 20 outer iterations. Analysis on the laptop after fetch.sh (not --light):
#            python 49_truth_start_4q.py
#   depth    the depth test (FOUR_QUBIT_DEVICE.md 7.21): cold-start fits at (2300, 24) and (2300, 64), 430 shots per
#            circuit (1e6 shots), dataset 0, freeze 1, T3, trajectory kept, 2 cores each (cores FIRST_CORE..+3). Sets up each folder
#            DEPTH_DIR_<L> (35 setup --design 2300 <L> --copy-truth-from REHEARSAL_DIR) unless its run.json exists:
#              depth_L24    -> ../data/rehearsal_4q/2026-12-10_N2300_L24/fits/d0_T3_fz1    ~1.5-2.5 h (cap), 3.8 GB
#              depth_L64    -> ../data/rehearsal_4q/2026-12-10_N2300_L64/fits/d0_T3_fz1    ~3.5-6.3 h (cap), 8.7 GB
#   strict   the stopping-rule check (FOUR_QUBIT_DEVICE.md 7.21): dataset 0 at (2300, 40), m 430, settings strict
#            (relative rule 1e-4, cap 40), freeze 1, 2 cores each (cores FIRST_CORE..+3); with FIRST_CORE=4 it runs
#            beside the depth step:
#              strict_d0_cold   perturbed-target start  -> REHEARSAL_DIR/fits/d0_strict_fz1      ~3-5 h, up to ~8.5 h
#              strict_d0_ts     truth start             -> REHEARSAL_DIR/fits/d0_strict_ts_fz1   ~2.5-4 h, up to ~8.5 h
#            Analysis of both steps on the laptop after fetch.sh (not --light): python 50_depth_and_stopping_4q.py
#   depth64  depth and shots together (FOUR_QUBIT_DEVICE.md 7.23): two more cold-start fits at (2300, 64), freeze 1,
#            T3, trajectory kept, 2 cores each (cores FIRST_CORE..+3), in DEPTH_DIR_64 (set up by the depth step):
#              depth64_d1     dataset 1, 430 shots per circuit (1e6)         -> .../2026-12-10_N2300_L64/fits/d1_T3_fz1       ~3.3 h, 8.7 GB
#              depth64_m10x   dataset 0, 10 x 430 = 4300 per circuit (9.9e6) -> .../2026-12-10_N2300_L64/fits/d0_T3_m10x_fz1  ~5.5-7 h (cap 20), 8.7 GB
#            The Fisher evaluations at depth 96 and 128 run beside it: stage2_design.sh deep with FIRST_CORE=4.
#            Analysis on the laptop after fetch.sh (not --light): python 51_depth_and_shots_4q.py
#   boot64   the bootstrap at the new operating point (FOUR_QUBIT_DEVICE.md 7.27): parametric replicates of the
#            depth-64 fit at 10 x the shots (DEPTH_DIR_64/fits/d0_T3_m10x_fz1: (2300, 64), 4300 per circuit, 9.9e6 shots),
#            each simulated from its estimate at 4300 shots per circuit and fitted like it (perturbed-target start, T3,
#            freeze 1, cap 20), trajectory kept, 2 cores each (cores FIRST_CORE..; at most MAX_CORES / 2 at once)
#            -> DEPTH_DIR_64/fits/bootstrap/d0_T3_m10x_fz1_r<r>          ~7-9 h per batch of 4, 8.7 GB each
#            BOOT64_REPLICATES chooses the replicate indices (default "0 1 2 3", the first batch). The 20 replicates of
#            the plan are r = 0..19: the later batches are BOOT64_REPLICATES="4 5 6 7", "8 9 10 11", "12 13 14 15",
#            "16 17 18 19". A replicate whose output exists is skipped by script 35, so a batch can be relaunched.
#            Analysis on the laptop after fetch.sh (not --light): python 54_bootstrap_depth64_4q.py
#   biassetup  the three rehearsal folders of UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md (A1, A2), seconds, each skipped
#            if its run.json exists; truth copied from DEPTH_DIR_64 (design (2300, 64)):
#              BIAS_DIR_INC05  incoherent part of the truth x0.5 (35 setup --incoherent-scale 0.5; refuses if a check fails)
#              BIAS_DIR_INC2   incoherent part of the truth x2
#              BIAS_DIR_SEED   circuits of design seed BIAS_DESIGN_SEED (default 3, chosen by 56_bias_causes_4q.py seeds)
#   bias     the four fits of A1-A3, dataset 0, 10 x 430 = 4300 shots per circuit, T3, 2 cores each (8 cores, FIRST_CORE..+7),
#            trajectory kept (automatic at shot factor 10):
#              bias_a1_inc05    BIAS_DIR_INC05/fits/d0_T3_m10x_fz1                         ~7.5 h, 8.7 GB
#              bias_a1_inc2     BIAS_DIR_INC2/fits/d0_T3_m10x_fz1                          ~7.5 h, 8.7 GB
#              bias_a2_seed     BIAS_DIR_SEED/fits/d0_T3_m10x_fz1                          ~7.5 h, 8.7 GB
#              bias_a3_spam     DEPTH_DIR_64/fits/d0_T3_m10x_ts_fz20: truth start, state and POVM held at the truth for
#                               all 20 outer iterations (stopping suspended while held, so it runs to the cap)
#            Analysis on the laptop after fetch.sh (not --light): python 56_bias_causes_4q.py analyse
#   biasd1   D1: the Fisher information at (2300, 64) and the widths of the per-gate infidelity and total decay, for the
#            x1 and x2 design priors and the rehearsal truth, 2 cores each (6 cores, FIRST_CORE..+5)
#            -> DESIGN_RUN_DIR/reported_widths/N2300_L64_<gate set>.json         ~20-30 min, ~7 GB each
#            Analysis on the laptop after fetch.sh: python 57_reported_quantity_widths_4q.py d1-report
#   biasd2   D2: relative widths of single Pauli decay rates from the stored design points, 1 core (FIRST_CORE)  ~1 min
#            -> DESIGN_RUN_DIR/reported_widths/decay_rate_widths.json and figures/4q_decay_rate_widths.png
#   diamond  diamond distances of the depth-64 reference fit (DEPTH_DIR_64/fits/d0_T3_m10x_fz1), per gate: estimate vs truth,
#            truth vs target, estimate vs target (27 SDPs, script 58), single-threaded workers on MAX_CORES cores from
#            FIRST_CORE; an SDP whose output exists is skipped   -> DEPTH_DIR_64/diamond/<pair>_g<gate>.json  ~15-25 min on 8 cores, ~0.4 GB each
#            Analysis on the laptop after fetch.sh --light: estimate_errors_4q (diamond section of the report)
#   C, the validation of the error bars (UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md, section C; plan of 2026-12-29).
#            Every fit as the reference fit d0_T3_m10x_fz1: (2300, 64), design seed 0, 10 x 430 = 4300 shots per circuit,
#            perturbed-target start, T3, freeze 1, cap 20, trajectory kept; 2 cores and ~8.7 GB each, ~7.5 h.
#   cx1setup the rehearsal folder C_X1_DIR of the x1 truth: the depth-64 settings with --truth-scale 1 (same noise seed 42,
#            so the same noise directions at the calibration infidelities), seconds; skipped if its run.json exists
#   cqueue   runs the jobs of the groups in C_STEPS through queue.sh, in that order, keeping MAX_CORES / 2 jobs running
#            (2 cores each): the next job starts as soon as a job ends. The queue runs in the tmux session C_QUEUE
#            (default c_queue; log logs/<C_QUEUE>.log, job list logs/<C_QUEUE>.jobs). If that queue is still running,
#            the jobs are appended to it instead. A job whose output exists is skipped, so a group can be queued again.
#            DRY_RUN=1 prints the job list only. Groups (default C_STEPS="cboot cdata cx1truth cx1source"):
#              cboot      replicates C_BOOT_REPLICATES (default 4..19) of DEPTH_DIR_64's d0_T3_m10x_fz1 (sessions
#                         boot64_r<r>, as the boot64 step)          -> DEPTH_DIR_64/fits/bootstrap/d0_T3_m10x_fz1_r<r>
#              cdata      new datasets C_DATASETS (default 1..10) of the x2 truth, sampling seeds 1000 + k
#                                                                   -> DEPTH_DIR_64/fits/d<k>_T3_m10x_fz1
#              cx1truth   the x1 truth (script 34 prior --scale 1)  -> C_X1_DIR/priors/x1.npz       ~10-20 min
#              cx1source  the x1 source fit, dataset C_X1_SOURCE (default 20: seeds apart from the x2 truth's datasets
#                         and replicates)                           -> C_X1_DIR/fits/d20_T3_m10x_fz1
#              cx1boot    replicates C_X1_REPLICATES of the x1 source (no default: give the indices, e.g. "0 1 ... 11")
#                                                                   -> C_X1_DIR/fits/bootstrap/d20_T3_m10x_fz1_r<r>
#              cx1data    new datasets C_X1_DATASETS of the x1 truth (no default, e.g. "21 22 ... 28")
#                                                                   -> C_X1_DIR/fits/d<k>_T3_m10x_fz1
#            A job that needs the output of an earlier one (x1 truth -> x1 fits, x1 source -> its replicates) waits for it.
#   status   running sessions and finished fits
set -euo pipefail

STEP="${1:-status}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERE="$REPO/playground/baldur"
SCRIPTS="$REPO/playground/gauge/identifiability_and_cramer_rao/scripts"
DESIGN_RUN_DIR="${DESIGN_RUN_DIR:-../data/design_4q/2026-12-03_provisional}"     # relative to the scripts folder
REHEARSAL_DIR="${REHEARSAL_DIR:-../data/rehearsal_4q/2026-12-03_provisional}"
BUDGET_N="${BUDGET_N:-3500}"
BUDGET_L="${BUDGET_L:-40}"
BUDGET_DIR="${BUDGET_DIR:-../data/rehearsal_4q/2026-12-09_N${BUDGET_N}_L${BUDGET_L}}"
DEPTH_DIR_24="${DEPTH_DIR_24:-../data/rehearsal_4q/2026-12-10_N2300_L24}"
DEPTH_DIR_64="${DEPTH_DIR_64:-../data/rehearsal_4q/2026-12-10_N2300_L64}"
BIAS_DESIGN_SEED="${BIAS_DESIGN_SEED:-3}"
BIAS_DIR_INC05="${BIAS_DIR_INC05:-../data/rehearsal_4q/2026-12-18_N2300_L64_inc0.5}"
BIAS_DIR_INC2="${BIAS_DIR_INC2:-../data/rehearsal_4q/2026-12-18_N2300_L64_inc2}"
BIAS_DIR_SEED="${BIAS_DIR_SEED:-../data/rehearsal_4q/2026-12-18_N2300_L64_seed${BIAS_DESIGN_SEED}}"
C_X1_DIR="${C_X1_DIR:-../data/rehearsal_4q/2026-12-29_N2300_L64_x1}"
C_QUEUE="${C_QUEUE:-c_queue}"
C_X1_SOURCE="${C_X1_SOURCE:-20}"
TOTAL_CORES="$(nproc)"
PYTHON="${VENV:-$HOME/venvs/qcvv-env}/bin/python"

# Cores used by this step: MAX_CORES of them starting at FIRST_CORE (default: all). Set MAX_CORES on a shared machine.
for variable in MAX_CORES FIRST_CORE; do
    if [[ -n "${!variable:-}" && ! "${!variable}" =~ ^[0-9]+$ ]]; then
        echo "$variable must be a whole number of cores (got '${!variable}'), e.g. MAX_CORES=24" >&2; exit 1
    fi
done
FIRST_CORE="${FIRST_CORE:-0}"
MAX_CORES="${MAX_CORES:-$(( TOTAL_CORES - FIRST_CORE ))}"
if (( FIRST_CORE + MAX_CORES > TOTAL_CORES )); then MAX_CORES=$(( TOTAL_CORES - FIRST_CORE )); fi

# launch_all "<name>|<command>" ... : every job on its own contiguous block of the allowed cores (DRY_RUN=1: print only).
launch_all() {
    local count=$# index=0 per_job
    per_job=$(( MAX_CORES / count ))
    if (( per_job < 1 )); then
        echo "only $MAX_CORES cores for $count jobs: raise MAX_CORES or run fewer jobs at once" >&2; exit 1
    fi
    for job in "$@"; do
        local name="${job%%|*}" command="${job#*|}"
        local first=$(( FIRST_CORE + index * per_job ))
        local last=$(( first + per_job - 1 ))
        if [[ "${DRY_RUN:-0}" == "1" ]]; then
            echo "would start $name on cores $first-$last: $command"
        else
            # shellcheck disable=SC2086
            CORES="$first-$last" "$HERE/run.sh" "$name" $command
        fi
        index=$(( index + 1 ))
    done
}

# launch_on "<name>|<first core>|<last core>|<command>" ... : every job on the given cores (DRY_RUN=1: print only).
launch_on() {
    for job in "$@"; do
        IFS='|' read -r name first last command <<< "$job"
        if [[ "${DRY_RUN:-0}" == "1" ]]; then
            echo "would start $name on cores $first-$last: $command"
        else
            # shellcheck disable=SC2086
            CORES="$first-$last" "$HERE/run.sh" "$name" $command
        fi
    done
}

# c_jobs <group>: the queue lines "name|output|requires|command" of one group of the validation C (header).
c_jobs() {
    local fit="python 35_rehearsal_4q.py fit --shot-factor 10 --freeze-outer 1 --keep-trajectory"
    local boot="python 35_rehearsal_4q.py bootstrap --keep-trajectory"
    local x1_source="d${C_X1_SOURCE}_T3_m10x_fz1" index
    case "$1" in
        cboot)
            for index in ${C_BOOT_REPLICATES:-$(seq 4 19)}; do
                echo "boot64_r$index|$DEPTH_DIR_64/fits/bootstrap/d0_T3_m10x_fz1_r$index.npz|$DEPTH_DIR_64/fits/d0_T3_m10x_fz1.npz|$boot --rehearsal-dir $DEPTH_DIR_64 --source d0_T3_m10x_fz1 --replicate $index"
            done ;;
        cdata)
            for index in ${C_DATASETS:-$(seq 1 10)}; do
                if (( index == 0 )); then echo "cdata: dataset 0 is the source fit" >&2; return 1; fi
                echo "c_x2_d$index|$DEPTH_DIR_64/fits/d${index}_T3_m10x_fz1.npz|-|$fit --rehearsal-dir $DEPTH_DIR_64 --dataset $index"
            done ;;
        cx1truth)
            echo "c_x1_truth|$C_X1_DIR/priors/x1.npz|$C_X1_DIR/run.json|python 34_device_design_4q.py prior --run-dir $C_X1_DIR --scale 1" ;;
        cx1source)
            echo "c_x1_d$C_X1_SOURCE|$C_X1_DIR/fits/$x1_source.npz|$C_X1_DIR/priors/x1.npz|$fit --rehearsal-dir $C_X1_DIR --dataset $C_X1_SOURCE" ;;
        cx1boot)
            if [[ -z "${C_X1_REPLICATES:-}" ]]; then echo "cx1boot: give the replicate indices, e.g. C_X1_REPLICATES=\"\$(seq 0 11)\"" >&2; return 1; fi
            for index in $C_X1_REPLICATES; do
                echo "c_x1_boot_r$index|$C_X1_DIR/fits/bootstrap/${x1_source}_r$index.npz|$C_X1_DIR/fits/$x1_source.npz|$boot --rehearsal-dir $C_X1_DIR --source $x1_source --replicate $index"
            done ;;
        cx1data)
            if [[ -z "${C_X1_DATASETS:-}" ]]; then echo "cx1data: give the dataset indices, e.g. C_X1_DATASETS=\"\$(seq 21 28)\"" >&2; return 1; fi
            for index in $C_X1_DATASETS; do
                if (( index == C_X1_SOURCE )); then echo "cx1data: dataset $index is the x1 source fit" >&2; return 1; fi
                echo "c_x1_d$index|$C_X1_DIR/fits/d${index}_T3_m10x_fz1.npz|$C_X1_DIR/priors/x1.npz|$fit --rehearsal-dir $C_X1_DIR --dataset $index"
            done ;;
        *)
            echo "unknown group $1 in C_STEPS (cboot cdata cx1truth cx1source cx1boot cx1data)" >&2; return 1 ;;
    esac
}

field() {   # field <python expression on run.json as r>
    (cd "$SCRIPTS" && "$PYTHON" -c "import json; r = json.load(open('$REHEARSAL_DIR/run.json')); print($1)")
}

case "$STEP" in
    setup)
        (cd "$SCRIPTS" && "$PYTHON" 35_rehearsal_4q.py setup --design-run-dir "$DESIGN_RUN_DIR" --rehearsal-dir "$REHEARSAL_DIR")
        ;;
    truth)
        launch_all "truth_x2|python 34_device_design_4q.py prior --run-dir $REHEARSAL_DIR --scale 2"
        ;;
    run)
        N="$(field "r['selection']['N']")"; L="$(field "r['selection']['L_max']")"
        RN="$(field "r['reference']['N']")"; RL="$(field "r['reference']['L']")"
        fit0="python 35_rehearsal_4q.py fit --rehearsal-dir $REHEARSAL_DIR --dataset 0"
        fit1="python 35_rehearsal_4q.py fit --rehearsal-dir $REHEARSAL_DIR --dataset 1"
        point="python 34_device_design_4q.py point --run-dir $REHEARSAL_DIR --N $N --L $L --scale 2"
        tau0="python 34_device_design_4q.py point --run-dir $REHEARSAL_DIR --N $RN --L $RL --scale 2 --tau0-only"
        if [[ "$N" == "$RN" && "$L" == "$RL" ]]; then tau0=""; fi
        if (( MAX_CORES >= 8 )) && [[ -n "$tau0" ]]; then
            c=$FIRST_CORE
            launch_on "rehearsal_fit_d0|$c|$((c + 1))|$fit0" \
                      "rehearsal_fit_d1|$((c + 2))|$((c + 5))|$fit1" \
                      "truth_tau0|$((c + 6))|$((c + 6))|$tau0" \
                      "truth_point_N${N}_L${L}|$((c + 7))|$((c + 7))|$point"
        else
            jobs=("rehearsal_fit_d0|$fit0" "rehearsal_fit_d1|$fit1" "truth_point_N${N}_L${L}|$point")
            if [[ -n "$tau0" ]]; then jobs+=("truth_tau0|$tau0"); fi
            launch_all "${jobs[@]}"
        fi
        ;;
    rank)
        if (( MAX_CORES < 4 )); then echo "the rank step needs 4 cores (2 per fit); got MAX_CORES=$MAX_CORES" >&2; exit 1; fi
        c=$FIRST_CORE
        base="python 35_rehearsal_4q.py fit --rehearsal-dir $REHEARSAL_DIR --dataset 0 --truth-gate-rank 16"
        launch_on "rank_gates|$c|$((c + 1))|$base --truth gates" \
                  "rank_gates_spam|$((c + 2))|$((c + 3))|$base --truth gates_spam"
        ;;
    freeze)
        if (( MAX_CORES < 8 )); then echo "the freeze step needs 8 cores (2 per fit); got MAX_CORES=$MAX_CORES" >&2; exit 1; fi
        c=$FIRST_CORE
        base="python 35_rehearsal_4q.py fit --rehearsal-dir $REHEARSAL_DIR --freeze-outer 1"
        launch_on "rehearsal_fit_d0_fz1|$c|$((c + 1))|$base --dataset 0" \
                  "rehearsal_fit_d1_fz1|$((c + 2))|$((c + 3))|$base --dataset 1" \
                  "rank_gates_fz1|$((c + 4))|$((c + 5))|$base --dataset 0 --truth-gate-rank 16 --truth gates" \
                  "rank_gates_spam_fz1|$((c + 6))|$((c + 7))|$base --dataset 0 --truth-gate-rank 16 --truth gates_spam"
        ;;
    diagnostic)
        if (( MAX_CORES < 4 )); then echo "the diagnostic step needs 4 cores (2 per fit); got MAX_CORES=$MAX_CORES" >&2; exit 1; fi
        c=$FIRST_CORE
        base="python 35_rehearsal_4q.py fit --rehearsal-dir $REHEARSAL_DIR --dataset 0 --freeze-outer 1"
        launch_on "diag_exact|$c|$((c + 1))|$base --exact" \
                  "diag_shots_4x|$((c + 2))|$((c + 3))|$base --shot-factor 4"
        ;;
    bootcheck)
        jobs=()
        for source in ${BOOTSTRAP_SOURCES:-d0_T3_fz1 d1_T3_fz1}; do
            for replicate in ${BOOTSTRAP_REPLICATES:-0 1}; do
                jobs+=("boot_${source}_r${replicate}|python 35_rehearsal_4q.py bootstrap --rehearsal-dir $REHEARSAL_DIR --source $source --replicate $replicate")
            done
        done
        if (( MAX_CORES < 2 * ${#jobs[@]} )); then
            echo "the bootcheck step needs 2 cores per replicate (${#jobs[@]} replicates); got MAX_CORES=$MAX_CORES" >&2; exit 1
        fi
        launch_all "${jobs[@]}"
        ;;
    budgetsetup)
        (cd "$SCRIPTS" && "$PYTHON" 35_rehearsal_4q.py setup --design-run-dir "$DESIGN_RUN_DIR" --rehearsal-dir "$BUDGET_DIR" \
            --design "$BUDGET_N" "$BUDGET_L" --copy-truth-from "$REHEARSAL_DIR")
        ;;
    budget)
        if (( MAX_CORES < 8 )); then echo "the budget step needs 8 cores (2 per job); got MAX_CORES=$MAX_CORES" >&2; exit 1; fi
        if ! (cd "$SCRIPTS" && test -f "$BUDGET_DIR/run.json"); then echo "no $BUDGET_DIR/run.json: run the budgetsetup step first" >&2; exit 1; fi
        c=$FIRST_CORE
        base="python 35_rehearsal_4q.py fit --dataset 0 --freeze-outer 1"
        launch_on "budget_N2300_m10x|$c|$((c + 1))|$base --rehearsal-dir $REHEARSAL_DIR --shot-factor 10" \
                  "budget_N2300_m5x|$((c + 2))|$((c + 3))|$base --rehearsal-dir $REHEARSAL_DIR --shot-factor 5" \
                  "budget_N${BUDGET_N}_m10x|$((c + 4))|$((c + 5))|$base --rehearsal-dir $BUDGET_DIR --shot-factor 10" \
                  "budget_truth_point_N${BUDGET_N}|$((c + 6))|$((c + 7))|python 34_device_design_4q.py point --run-dir $BUDGET_DIR --N $BUDGET_N --L $BUDGET_L --scale 2"
        ;;
    budget10x)
        if (( MAX_CORES < 4 )); then echo "the budget10x step needs 4 cores (2 per fit); got MAX_CORES=$MAX_CORES" >&2; exit 1; fi
        if ! (cd "$SCRIPTS" && test -f "$BUDGET_DIR/run.json"); then echo "no $BUDGET_DIR/run.json: run the budgetsetup step first" >&2; exit 1; fi
        c=$FIRST_CORE
        base="python 35_rehearsal_4q.py fit --dataset 0 --freeze-outer 1"
        launch_on "budget_N2300_m10x|$c|$((c + 1))|$base --rehearsal-dir $REHEARSAL_DIR --shot-factor 10" \
                  "budget_N${BUDGET_N}_m10x|$((c + 2))|$((c + 3))|$base --rehearsal-dir $BUDGET_DIR --shot-factor 10"
        ;;
    truthstart)
        if (( MAX_CORES < 6 )); then echo "the truthstart step needs 6 cores (2 per fit); got MAX_CORES=$MAX_CORES" >&2; exit 1; fi
        c=$FIRST_CORE
        base="python 35_rehearsal_4q.py fit --freeze-outer 1 --start truth --rehearsal-dir $REHEARSAL_DIR"
        launch_on "ts_d0_m430|$c|$((c + 1))|$base --dataset 0" \
                  "ts_d1_m430|$((c + 2))|$((c + 3))|$base --dataset 1" \
                  "ts_d0_m10x|$((c + 4))|$((c + 5))|$base --dataset 0 --shot-factor 10"
        ;;
    depth)
        if (( MAX_CORES < 4 )); then echo "the depth step needs 4 cores (2 per fit); got MAX_CORES=$MAX_CORES" >&2; exit 1; fi
        for length in 24 64; do
            directory_variable="DEPTH_DIR_$length"; directory="${!directory_variable}"
            if (cd "$SCRIPTS" && test -f "$directory/run.json"); then
                echo "$directory/run.json exists; setup skipped"
            elif [[ "${DRY_RUN:-0}" == "1" ]]; then
                echo "would set up $directory: 35_rehearsal_4q.py setup --design 2300 $length --copy-truth-from $REHEARSAL_DIR"
            else
                (cd "$SCRIPTS" && "$PYTHON" 35_rehearsal_4q.py setup --design-run-dir "$DESIGN_RUN_DIR" --rehearsal-dir "$directory" \
                    --design 2300 "$length" --copy-truth-from "$REHEARSAL_DIR")
            fi
        done
        c=$FIRST_CORE
        base="python 35_rehearsal_4q.py fit --dataset 0 --freeze-outer 1 --keep-trajectory"
        launch_on "depth_L24|$c|$((c + 1))|$base --rehearsal-dir $DEPTH_DIR_24" \
                  "depth_L64|$((c + 2))|$((c + 3))|$base --rehearsal-dir $DEPTH_DIR_64"
        ;;
    strict)
        if (( MAX_CORES < 4 )); then echo "the strict step needs 4 cores (2 per fit); got MAX_CORES=$MAX_CORES" >&2; exit 1; fi
        c=$FIRST_CORE
        base="python 35_rehearsal_4q.py fit --dataset 0 --freeze-outer 1 --settings strict --rehearsal-dir $REHEARSAL_DIR"
        launch_on "strict_d0_cold|$c|$((c + 1))|$base" \
                  "strict_d0_ts|$((c + 2))|$((c + 3))|$base --start truth"
        ;;
    depth64)
        if (( MAX_CORES < 4 )); then echo "the depth64 step needs 4 cores (2 per fit); got MAX_CORES=$MAX_CORES" >&2; exit 1; fi
        if ! (cd "$SCRIPTS" && test -f "$DEPTH_DIR_64/run.json"); then echo "no $DEPTH_DIR_64/run.json: run the depth step first" >&2; exit 1; fi
        c=$FIRST_CORE
        base="python 35_rehearsal_4q.py fit --freeze-outer 1 --keep-trajectory --rehearsal-dir $DEPTH_DIR_64"
        launch_on "depth64_d1|$c|$((c + 1))|$base --dataset 1" \
                  "depth64_m10x|$((c + 2))|$((c + 3))|$base --dataset 0 --shot-factor 10"
        ;;
    boot64)
        if ! (cd "$SCRIPTS" && test -f "$DEPTH_DIR_64/fits/d0_T3_m10x_fz1.npz"); then
            echo "no $DEPTH_DIR_64/fits/d0_T3_m10x_fz1.npz: the source fit (depth64 step) is missing" >&2; exit 1
        fi
        jobs=()
        for replicate in ${BOOT64_REPLICATES:-0 1 2 3}; do
            jobs+=("boot64_r${replicate}|python 35_rehearsal_4q.py bootstrap --rehearsal-dir $DEPTH_DIR_64 --source d0_T3_m10x_fz1 --replicate $replicate --keep-trajectory")
        done
        if (( MAX_CORES < 2 * ${#jobs[@]} )); then
            echo "the boot64 step needs 2 cores per replicate (${#jobs[@]} replicates); got MAX_CORES=$MAX_CORES" >&2; exit 1
        fi
        c=$FIRST_CORE
        on_cores=()
        for job in "${jobs[@]}"; do
            on_cores+=("${job%%|*}|$c|$((c + 1))|${job#*|}")
            c=$((c + 2))
        done
        launch_on "${on_cores[@]}"
        ;;
    biassetup)
        setup="35_rehearsal_4q.py setup --design-run-dir $DESIGN_RUN_DIR --design 2300 64 --copy-truth-from $DEPTH_DIR_64"
        for entry in "$BIAS_DIR_INC05|--incoherent-scale 0.5" "$BIAS_DIR_INC2|--incoherent-scale 2" "$BIAS_DIR_SEED|--design-seed $BIAS_DESIGN_SEED"; do
            directory="${entry%%|*}"; option="${entry#*|}"
            if (cd "$SCRIPTS" && test -f "$directory/run.json"); then
                echo "$directory/run.json exists; setup skipped"
            elif [[ "${DRY_RUN:-0}" == "1" ]]; then
                echo "would set up $directory: $setup --rehearsal-dir $directory $option"
            else
                # shellcheck disable=SC2086
                (cd "$SCRIPTS" && "$PYTHON" $setup --rehearsal-dir "$directory" $option)
            fi
        done
        ;;
    bias)
        if (( MAX_CORES < 8 )); then echo "the bias step needs 8 cores (2 per fit); got MAX_CORES=$MAX_CORES" >&2; exit 1; fi
        for directory in "$BIAS_DIR_INC05" "$BIAS_DIR_INC2" "$BIAS_DIR_SEED" "$DEPTH_DIR_64"; do
            if ! (cd "$SCRIPTS" && test -f "$directory/run.json"); then
                if [[ "${DRY_RUN:-0}" == "1" ]]; then echo "(dry run) no $directory/run.json yet: run the biassetup step first"
                else echo "no $directory/run.json: run the biassetup step first" >&2; exit 1; fi
            fi
        done
        c=$FIRST_CORE
        base="python 35_rehearsal_4q.py fit --dataset 0 --shot-factor 10"
        launch_on "bias_a1_inc05|$c|$((c + 1))|$base --freeze-outer 1 --rehearsal-dir $BIAS_DIR_INC05" \
                  "bias_a1_inc2|$((c + 2))|$((c + 3))|$base --freeze-outer 1 --rehearsal-dir $BIAS_DIR_INC2" \
                  "bias_a2_seed|$((c + 4))|$((c + 5))|$base --freeze-outer 1 --rehearsal-dir $BIAS_DIR_SEED" \
                  "bias_a3_spam|$((c + 6))|$((c + 7))|$base --start truth --freeze-outer 20 --rehearsal-dir $DEPTH_DIR_64"
        ;;
    biasd1)
        if (( MAX_CORES < 6 )); then echo "the biasd1 step needs 6 cores (2 per evaluation); got MAX_CORES=$MAX_CORES" >&2; exit 1; fi
        c=$FIRST_CORE
        base="python 57_reported_quantity_widths_4q.py d1 --gate-set"
        launch_on "bias_d1_x1|$c|$((c + 1))|$base x1" \
                  "bias_d1_x2|$((c + 2))|$((c + 3))|$base x2" \
                  "bias_d1_truth|$((c + 4))|$((c + 5))|$base truth"
        ;;
    biasd2)
        launch_on "bias_d2|$FIRST_CORE|$FIRST_CORE|python 57_reported_quantity_widths_4q.py d2"
        ;;
    diamond)
        launch_on "diamond_4q|$FIRST_CORE|$((FIRST_CORE + MAX_CORES - 1))|python 58_diamond_distances_4q.py run --fit-dir $DEPTH_DIR_64 --workers $MAX_CORES"
        ;;
    cx1setup)
        if (cd "$SCRIPTS" && test -f "$C_X1_DIR/run.json"); then
            echo "$C_X1_DIR/run.json exists; setup skipped"
        elif [[ "${DRY_RUN:-0}" == "1" ]]; then
            echo "would set up $C_X1_DIR: 35_rehearsal_4q.py setup --design-run-dir $DESIGN_RUN_DIR --design 2300 64 --rehearsal-dir $C_X1_DIR --truth-scale 1"
        else
            (cd "$SCRIPTS" && "$PYTHON" 35_rehearsal_4q.py setup --design-run-dir "$DESIGN_RUN_DIR" --design 2300 64 --rehearsal-dir "$C_X1_DIR" --truth-scale 1)
        fi
        ;;
    cqueue)
        lines=()
        for group in ${C_STEPS:-cboot cdata cx1truth cx1source}; do
            output="$(c_jobs "$group")" || exit 1
            while IFS= read -r line; do lines+=("$line"); done <<< "$output"
            if [[ "$group" == cx1* ]]; then needs_x1_folder=1; fi
        done
        if [[ -n "${needs_x1_folder:-}" ]] && ! (cd "$SCRIPTS" && test -f "$C_X1_DIR/run.json"); then
            if [[ "${DRY_RUN:-0}" == "1" ]]; then echo "(dry run) no $C_X1_DIR/run.json yet: run the cx1setup step first"
            else echo "no $C_X1_DIR/run.json: run the cx1setup step first" >&2; exit 1; fi
        fi
        if (( MAX_CORES < 2 )); then echo "the queue needs at least 2 cores; got MAX_CORES=$MAX_CORES" >&2; exit 1; fi
        LOGS="$REPO/playground/gauge/identifiability_and_cramer_rao/logs"
        jobs_file="$LOGS/$C_QUEUE.jobs"
        if [[ "${DRY_RUN:-0}" == "1" ]]; then
            echo "would queue ${#lines[@]} jobs in $C_QUEUE, $(( MAX_CORES / 2 )) at a time on cores $FIRST_CORE-$(( FIRST_CORE + MAX_CORES / 2 * 2 - 1 )) (2 each):"
            printf '  %s\n' "${lines[@]}"
            exit 0
        fi
        mkdir -p "$LOGS"
        if tmux has-session -t "$C_QUEUE" 2>/dev/null; then
            printf '%s\n' "${lines[@]}" >> "$jobs_file"
            echo "queue $C_QUEUE is running: ${#lines[@]} jobs appended to $jobs_file"
        else
            { echo "# queue $C_QUEUE, written $(date -Iseconds) by stage3_rehearsal.sh cqueue (C_STEPS=${C_STEPS:-cboot cdata cx1truth cx1source})"
              printf '%s\n' "${lines[@]}"; } > "$jobs_file"
            tmux new-session -d -s "$C_QUEUE" "MAX_CORES=$MAX_CORES FIRST_CORE=$FIRST_CORE CORES_PER_JOB=2 bash $(printf %q "$HERE/queue.sh") $C_QUEUE $(printf %q "$jobs_file") >> $(printf %q "$LOGS/$C_QUEUE.log") 2>&1"
            echo "started queue $C_QUEUE (${#lines[@]} jobs, $(( MAX_CORES / 2 )) at a time); log: $LOGS/$C_QUEUE.log"
        fi
        ;;
    status)
        tmux ls 2>/dev/null || echo "no tmux sessions running"
        echo "finished fits:"; ls "$SCRIPTS/$REHEARSAL_DIR/fits" 2>/dev/null | grep json || true
        echo "finished bootstrap replicates:"; ls "$SCRIPTS/$REHEARSAL_DIR/fits/bootstrap" 2>/dev/null | grep json || true
        echo "budget scan at N $BUDGET_N:"; (cd "$SCRIPTS" && ls "$BUDGET_DIR/fits" "$BUDGET_DIR/points" 2>/dev/null | grep json) || true
        echo "depth test:"; (cd "$SCRIPTS" && ls "$DEPTH_DIR_24/fits" "$DEPTH_DIR_64/fits" 2>/dev/null | grep json) || true
        echo "depth-64 bootstrap:"; (cd "$SCRIPTS" && ls "$DEPTH_DIR_64/fits/bootstrap" 2>/dev/null | grep json) || true
        echo "bias avenues A1-A3:"; (cd "$SCRIPTS" && ls "$BIAS_DIR_INC05/fits" "$BIAS_DIR_INC2/fits" "$BIAS_DIR_SEED/fits" 2>/dev/null | grep json; ls "$DEPTH_DIR_64/fits" 2>/dev/null | grep fz20) || true
        echo "diamond distances:"; (cd "$SCRIPTS" && "$PYTHON" 58_diamond_distances_4q.py status --fit-dir "$DEPTH_DIR_64") || true
        echo "bias avenues D1-D2:"; (cd "$SCRIPTS" && ls "$DESIGN_RUN_DIR/reported_widths" 2>/dev/null | grep json) || true
        echo "validation C, x2 truth (datasets d1..):"; (cd "$SCRIPTS" && ls "$DEPTH_DIR_64/fits" 2>/dev/null | grep -E '^d([1-9]|[1-9][0-9])_T3_m10x_fz1.json') || true
        echo "validation C, x1 truth:"; (cd "$SCRIPTS" && ls "$C_X1_DIR/priors" "$C_X1_DIR/fits" "$C_X1_DIR/fits/bootstrap" 2>/dev/null | grep -E 'json$') || true
        echo "queue $C_QUEUE:"; tail -3 "$REPO/playground/gauge/identifiability_and_cramer_rao/logs/$C_QUEUE.log" 2>/dev/null || echo "  no queue log"
        ;;
    *)
        sed -n '2,123p' "$0"; exit 1
        ;;
esac
