# Running the four-qubit design on Baldur: commands in order

This README lists the commands for Stages 0–3 of
[FOUR_QUBIT_DEVICE.md](../gauge/identifiability_and_cramer_rao/FOUR_QUBIT_DEVICE.md) in the order you run them. That
document explains why each stage exists. Run every Baldur command from the repository root, `~/iqm-benchmarks`.

**Placeholders.** Text in angle brackets must be replaced before running. For example, `BALDUR=<ssh host>` becomes
`BALDUR=baldur` if that is your ssh name for it. The shell cannot read `...` or `<n>`, and the launchers stop if they get one.

**Waiting for a step.** Each long step starts its processes in the background (one tmux session each) and returns at
once. A step has finished when:
- `playground/baldur/stage2_design.sh status` lists no session of that step; and
- every `logs/<name>.cmd` of that step ends with `finished: …, exit code 0`.

The logs are in `playground/gauge/identifiability_and_cramer_rao/logs/`. To follow one job:
`tail -f playground/gauge/identifiability_and_cramer_rao/logs/<name>.log`. If a job ends with a nonzero exit code,
send me its `.log`. Relaunching a step is safe: outputs that already exist are skipped.

**Cores.** `MAX_CORES=<n>` lets a step use only `<n>` cores, split evenly between its processes. `FIRST_CORE=<k>` makes
them start at core `<k>` (default 0). `DRY_RUN=1` prints the processes and their cores without starting anything.

---

## Step 0. On the laptop: push the code

```bash
git push                      # after committing; branch automatic-gst
```

## Step 1. On Baldur: get the code (seconds)

```bash
cd ~/iqm-benchmarks
git pull
```

## Step 2. Stage 0: check the machine (about 5 min, read-only) — done 2026-12-04

```bash
playground/baldur/stage0_check.sh
```

Result (`logs/stage0_check_baldur_2026-12-04_1618.log`):
- **Cores.** One AMD EPYC 7262: 8 physical cores, each running 2 threads, so `nproc` shows 16.
- **Memory.** 70 GB available; other users hold 180 GB.
- **Load.** Low: 0.7, with other users' Python processes running.
- **Eigendecomposition** (the slowest step of a design evaluation), scaled to the four-qubit matrix:

  | threads | 1 | 4 | 8 | 16 |
  |---|---|---|---|---|
  | minutes | 17.1 | 7.4 | 6.3 | 36.0 |

  With all 16 logical CPUs it is **5.7× slower** than with 8 (36.0 against 6.3 min), because two threads share each physical core (and other
  users' processes). So **use at most 8 cores, one per physical core: `MAX_CORES=8`**.

**One more check** (seconds), so that the 8 cores are 8 different physical cores. Done 2026-12-04: it printed `0,8` … `7,15`, so CPUs 0–7 are 8 different physical cores and `MAX_CORES=8` with `FIRST_CORE=0` is right.

```bash
cat /sys/devices/system/cpu/cpu*/topology/thread_siblings_list | sort -u -t- -n
```

- If it prints pairs such as `0,8`, `1,9`, …, then CPUs 0–7 are 8 different physical cores. Use
  `MAX_CORES=8` (with the default `FIRST_CORE=0`) everywhere below.
- If it prints pairs such as `0-1`, `2-3`, …, then two neighbouring CPUs share a core. Tell me before going on; the
  launchers then need a small change.

## Step 3. Stage 1a: snapshot and run settings (seconds) — done 2026-12-04

```bash
playground/baldur/stage2_design.sh setup
```

This creates `data/design_4q/2026-12-03_provisional/run.json` and `snapshot.json`. Their targets match the plan
(FOUR_QUBIT_DEVICE.md 3.1): 3.0e-3 per one-qubit slot, 9.0e-3 for CZ–CZ, 1.8e-2 for the state, 7.5e-2 for the POVM.

## Step 4. Stage 1b: the three rough priors (10–20 min)

Three light processes, 2 cores each.

```bash
DRY_RUN=1 MAX_CORES=8 playground/baldur/stage2_design.sh priors    # check the core split
MAX_CORES=8 playground/baldur/stage2_design.sh priors
```

Wait until `prior_x1`, `prior_x2` and `prior_x4` have finished (see "Waiting for a step" above). Each prior's log
ends with its report: the infidelity reached for every operator, next to the target.

## Step 5. Stage 1 done: priors exist

```bash
ls playground/gauge/identifiability_and_cramer_rao/data/design_4q/2026-12-03_provisional/priors/
# expect x1.npz x1.json x2.npz x2.json x4.npz x4.json
```

## Step 6. Stage 2, round 1, in two waves of four processes

Round 1 has eight processes at about 6–7 GB each. Eight at once would use 1 core and about 55 of the 70 available GB
each, which leaves little room for the other users. So it runs in two waves of four, 2 cores each (about 28 GB per
wave). The first wave also measures the time of one evaluation on Baldur; send me its logs.

**Wave a**: L_max 24 (the reference design, which computes τ₀) and 64, at ×1 and ×2.

```bash
DRY_RUN=1 MAX_CORES=8 playground/baldur/stage2_design.sh round1a   # check the core split
MAX_CORES=8 playground/baldur/stage2_design.sh round1a
```

The L_max = 64 points wait for τ₀ from the L_max = 24 points of the same prior; that is expected. Wait until the four
sessions `point_N2300_L24_x*` and `point_N2300_L64_x*` have finished.

**Wave b**: L_max 40 at ×1 and ×2, and the two fit probes.

```bash
MAX_CORES=8 playground/baldur/stage2_design.sh round1b
```

Wait until `point_N2300_L40_x*` and `probe_N2300_L*_x2` have finished.

## Step 7. Proposed depth after round 1 (seconds)

```bash
playground/baldur/stage2_design.sh select
```

It prints the requirements table and writes `selection.json`. Round 2 uses the depth proposed there. Since 2026-12-04 the
proposal is the feasible design with the smallest predicted worst-element error at the full budget (column
`worst_error_at_run`); `margin_is_lower_limit` marks margins whose m_vT sat at the bottom of the shot grid.

## Step 8. Stage 2, round 2: N = 1750 and 3500 at that depth (about one wave of round 1)

Four processes.

```bash
MAX_CORES=8 playground/baldur/stage2_design.sh round2
```

Wait until the four sessions have finished, then:

```bash
playground/baldur/stage2_design.sh select
```

## Step 9. Stage 2, round 3: ×4 prior and rare-outcome check at the proposed design (about one wave of round 1)

Two or three processes.

```bash
MAX_CORES=8 playground/baldur/stage2_design.sh round3
```

Wait until they have finished, then:

```bash
playground/baldur/stage2_design.sh select
```

## Step 10. On the laptop: fetch the results

Replace `<ssh host>` with the name you use for Baldur in `ssh` (for example, the `Host` entry in `~/.ssh/config`).

```bash
BALDUR=<ssh host> playground/baldur/fetch.sh
```

**Checkpoint 1.** Stop here. We run `playground/gauge/device_design_4q.ipynb` on the fetched data, write the design
report, and fix the design together.

---

## After checkpoint 1: Stage 3, the rehearsal

Run on Baldur only after the design is fixed.

```bash
playground/baldur/stage3_rehearsal.sh setup                   # seconds
MAX_CORES=8 playground/baldur/stage3_rehearsal.sh truth      # 10–20 min; wait until truth_x2 has finished
MAX_CORES=8 playground/baldur/stage3_rehearsal.sh run       # two fits and the widths at the truth; one fit time
playground/baldur/stage3_rehearsal.sh status
```

Then fetch again (Step 10). **Checkpoint 2.**

---

## The files in this folder

| File | What it does |
|---|---|
| `stage0_check.sh` | Stage 0: read-only check of the machine, tools, Python environment, and eigendecomposition speed |
| `stage2_design.sh` | Stages 1 and 2: `setup`, `priors`, `round1`, `select`, `round2`, `round3`, `status` |
| `stage3_rehearsal.sh` | Stage 3: `setup`, `truth`, `run`, `status` |
| `run.sh` | starts one process in its own tmux session, pinned to its cores, with a log (used by the launchers) |
| `fetch.sh` | on the laptop: copies the results and logs back from Baldur with rsync |
| `qcvv-requirements*.txt` | the Python environment `~/venvs/qcvv-env` |
