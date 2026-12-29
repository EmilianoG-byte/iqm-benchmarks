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

## Step 8. Stage 2, round 2: fewer circuits at that depth (about 30 min) — done 2026-12-04

Four processes. Run as: N = 1400 and 1750 at L_max = 40 (fewer circuits, more shots each, since circuits cost more on
the device than shots; the default N = 1750 and 3500 is the original plan).

```bash
MAX_CORES=8 ROUND2_N="1400 1750" playground/baldur/stage2_design.sh round2
```

Wait until the four sessions have finished, then:

```bash
playground/baldur/stage2_design.sh select
```

## Step 9. Stage 2, round 3: ×4 prior and rare-outcome checks at the candidate designs (about 30 min per design) — done 2026-12-04

Four processes per design: the ×4 prior at the design (and τ₀ of ×4 at the reference design, skipped once it exists)
and the rare-outcome check at ×2 and ×1. Run as: at both candidates, (1750, 40) then (2300, 40), one after the other.

```bash
MAX_CORES=8 ROUND3_N=1750 ROUND3_L=40 playground/baldur/stage2_design.sh round3
# after it has finished:
MAX_CORES=8 ROUND3_N=2300 ROUND3_L=40 playground/baldur/stage2_design.sh round3
```

Wait until they have finished, then:

```bash
playground/baldur/stage2_design.sh select
```

## Step 10. On the laptop: fetch the results

`fetch.sh` runs **on the laptop**. It logs in to Baldur with ssh and copies `data/design_4q/`, `data/rehearsal_4q/`,
`data/device/` and `logs/` with rsync into the same places in the laptop's repository. It starts no computation and
changes nothing on Baldur or in git. The JSON summaries and logs can also go through git (commit on Baldur, pull on the
laptop); the per-element arrays (`*.npz`, about 30 MB per evaluation) are git-ignored and come only through `fetch.sh`.
It needs the laptop to log in to Baldur with ssh (see "Connecting the laptop to Baldur" below).

```bash
cd ~/Documents/phd/iqm-benchmarks
BALDUR=qemigod@baldur playground/baldur/fetch.sh
```

Wait for the prompt to come back (it prints `fetched <folder>` per folder). Running it again copies only what is
missing, so an interrupted fetch is finished by running it once more. Check that every evaluation has its array:

```bash
ls playground/gauge/identifiability_and_cramer_rao/data/design_4q/2026-12-03_provisional/points/*.npz | wc -l
ls playground/gauge/identifiability_and_cramer_rao/data/design_4q/2026-12-03_provisional/points/*.json | wc -l   # the same number
```

**Checkpoint 1.** Stop here. We run `playground/gauge/device_design_4q.ipynb` on the fetched data, write the design
report, and fix the design together.

---

## Stage 3: the rehearsal at the chosen design (2300, 40) (about 5 h)

Decided at checkpoint 1 (D2, 2026-12-04): N = 2300, L_max = 40, m_run = 430. This is the design in
`data/design_4q/2026-12-03_provisional/selection.json`, which `setup` copies; check that `setup` prints
`selected design N 2300, L_max 40, m_run 430`.

The rehearsal simulates the device run on a known truth: the rough prior ×2 with a different noise seed (42, against 7
for the design prior), two datasets from it at the chosen design, and two fits with the T3 settings from the perturbed
target. It answers whether the four-qubit fit converges, in how long, and whether its errors match the predicted widths.

### Step 11. Rehearsal folder (seconds)

```bash
git pull                                                        # the launcher changes of 2026-12-04
playground/baldur/stage3_rehearsal.sh setup
```

### Step 12. The truth (about 5 min)

One process.

```bash
MAX_CORES=8 playground/baldur/stage3_rehearsal.sh truth
```

Wait until `truth_x2` has finished (`playground/baldur/stage3_rehearsal.sh status`, and `logs/truth_x2.cmd` ends with
`exit code 0`). `data/rehearsal_4q/2026-12-03_provisional/priors/x2.json` then holds the truth's infidelities.

### Step 13. The two fits and the widths at the truth (about 4 h)

Four processes on the 8 cores, placed so that the run also measures how the fit time scales with cores (for the
bootstrap layout, decision D1):

| process | cores | what | expected |
|---|---|---|---|
| `rehearsal_fit_d0` | 0–1 (2) | fit of dataset 0 | about 4 h (the probes' estimate for 2 cores) |
| `rehearsal_fit_d1` | 2–5 (4) | fit of dataset 1 | unknown: this is the measurement |
| `truth_tau0` | 6 (1) | τ₀ of the truth at the reference design (2300, 24) | about 1 h |
| `truth_point_N2300_L40` | 7 (1) | van Trees widths at the truth at the chosen design | about 1 h; waits for τ₀ |

```bash
DRY_RUN=1 MAX_CORES=8 playground/baldur/stage3_rehearsal.sh run    # check the layout above
MAX_CORES=8 playground/baldur/stage3_rehearsal.sh run
```

Memory: about 26 GB together. While it runs, `tail -f playground/gauge/identifiability_and_cramer_rao/logs/rehearsal_fit_d0.log`
shows the optimizer's progress. Wait until all four sessions have finished; `status` lists the finished fits
(`d0_T3.json`, `d1_T3.json`). If a fit is still running after about 10 h, send me its log rather than stopping it.

### Step 14. On the laptop: fetch, then checkpoint 2

```bash
BALDUR=qemigod@baldur playground/baldur/fetch.sh
ls playground/gauge/identifiability_and_cramer_rao/data/rehearsal_4q/2026-12-03_provisional/fits/   # d0_T3 and d1_T3, .json and .npz
```

**Checkpoint 2.** Stop here. We run `playground/gauge/rehearsal_4q.ipynb` (convergence trajectories, errors against
the predicted widths, timing), write the rehearsal report, and decide together whether to go to the device (D3) and
the bootstrap size (D1).

---

## The two diagnostic fits for the one-qubit systematic error (about 2.5–5 h)

Why (FOUR_QUBIT_DEVICE.md 7.8): the rehearsal fits put about 1.42 times the truth's incoherent weight on the one-qubit
gates. These two simulated fits tell whether that comes from the estimator (sampling noise inflates a squared norm) or
from the optimizer. Same truth, design, start and settings as the reference fits `d0_T3_fz1` and `d1_T3_fz1`.

| process | cores | what | output |
|---|---|---|---|
| `diag_exact` | 0–1 (2) | test 1: the truth's exact probabilities, m = 430 in the cost | `fits/exact_T3_fz1` |
| `diag_shots_4x` | 2–3 (2) | test 2: sampled data at 1720 shots per circuit (simulation only) | `fits/d0_T3_m4x_fz1` |

```bash
git pull                                                          # script 35 options --exact, --shot-factor
DRY_RUN=1 MAX_CORES=8 playground/baldur/stage3_rehearsal.sh diagnostic    # check the layout above
MAX_CORES=8 playground/baldur/stage3_rehearsal.sh diagnostic
```

Cores 4–7 stay free. Memory: about 6 GB per fit. Time: the reference fits took 2.1–2.3 h for 10–11 outer iterations.
Test 1 will probably run longer, up to the cap of 20 outer iterations (about 4.5–5 h): with exact data the cost floor is
reached at the truth, so the relative stopping rule asks for ever smaller steps. Test 2 may also need more iterations,
because the likelihood is sharper. Progress: `tail -f playground/gauge/identifiability_and_cramer_rao/logs/diag_exact.log`.
If a fit is still running after about 8 h, send me its log rather than stopping it.

Then on the laptop:

```bash
BALDUR=qemigod@baldur playground/baldur/fetch.sh
cd playground/gauge/identifiability_and_cramer_rao/scripts && python 45_diagnostic_fits_4q.py
```

It prints the comparison table and writes `figures/4q_diagnostic_fits.png`. **Checkpoint.** Stop there and read it
together.

## The bootstrap check of the one-qubit bias correction (about 2.5–3.5 h)

Why (FOUR_QUBIT_DEVICE.md 7.12): on the device the bias of the one-qubit incoherent weight will be measured and removed
with the bootstrap (replicate mean minus estimate). This checks, in simulation, that the bootstrap sees the same bias as
the one between estimate and truth. Each replicate is simulated from the estimate of a rehearsal fit and fitted exactly
like it. It needs the source fits `d0_T3_fz1` and `d1_T3_fz1`, which are already on Baldur.

| process | cores | what | output |
|---|---|---|---|
| `boot_d0_T3_fz1_r0`, `_r1` | 0–1, 2–3 | replicates 0 and 1 from the estimate of `d0_T3_fz1` | `fits/bootstrap/d0_T3_fz1_r*` |
| `boot_d1_T3_fz1_r0`, `_r1` | 4–5, 6–7 | replicates 0 and 1 from the estimate of `d1_T3_fz1` | `fits/bootstrap/d1_T3_fz1_r*` |

```bash
git pull                                                          # script 35 mode bootstrap, launcher step bootcheck
DRY_RUN=1 MAX_CORES=8 playground/baldur/stage3_rehearsal.sh bootcheck     # check the layout above
MAX_CORES=8 playground/baldur/stage3_rehearsal.sh bootcheck
```

All 8 cores, as the device bootstrap will use them (4 workers × 2 cores), so the fit times also tell how much 4 fits at
once slow each other down. Memory: about 6 GB per fit, 23 GB in total. Time: the source fits took 2.1–2.3 h alone;
expect up to about 20 % more. Progress: `tail -f playground/gauge/identifiability_and_cramer_rao/logs/boot_d0_T3_fz1_r0.log`.
Every replicate skips its output if it exists, so the step can be relaunched; more replicates later with
`BOOTSTRAP_REPLICATES="2 3"`.

Then on the laptop:

```bash
BALDUR=qemigod@baldur playground/baldur/fetch.sh
cd playground/gauge/identifiability_and_cramer_rao/scripts && python 46_bootstrap_check_4q.py
```

It prints the gate and element tables and writes `figures/4q_bootstrap_check.png`. **Checkpoint.** Stop there and
compare with the expectation written in FOUR_QUBIT_DEVICE.md 7.12 before the run.

## Design evaluations with more circuits (about 40 min per wave) — wave 1 done 2026-12-08, wave 2 not proposed (FOUR_QUBIT_DEVICE.md 7.15)

Why (FOUR_QUBIT_DEVICE.md 7.13): at the fixed $10^6$ shots, more circuits resolved the one-qubit rates better up to
N = 2300. Wave 1 tests whether that continues. No fits, only design evaluations (script 34), into the Stage 2 folder.

```bash
git pull
DRY_RUN=1 MAX_CORES=8 ROUND2_N="3500 4600" ROUND2_L=40 playground/baldur/stage2_design.sh round2   # 4 evaluations, cores 0-7
MAX_CORES=8 ROUND2_N="3500 4600" ROUND2_L=40 playground/baldur/stage2_design.sh round2
```

Wave 2 only if wave 1 shows a gain, after we have read it: `ROUND2_N="4600 6900" ROUND2_L=24`. **Do not run
`stage2_design.sh select` afterwards**: it would rewrite `selection.json`, the record of decision D2. Each evaluation
takes 30–45 min and 7 GB on 2 cores. It does not share cores with the bootstrap check, so run one after the other.
Analysis on the laptop after `fetch.sh`: `python 47_design_rate_resolution_4q.py` (table and
`figures/4q_design_rate_resolution.png`).

---

## The one-qubit bias at larger shot budgets (done 2026-12-09; results in FOUR_QUBIT_DEVICE.md 7.17–7.18)

**Status 2026-12-09** (FOUR_QUBIT_DEVICE.md 7.17): the point and the 5× fit finished. A reboot of Baldur at 06:14 (kernel
update) killed the two 10× fits after 4.3 h, without output. Relaunch only those two:

```bash
git pull
DRY_RUN=1 MAX_CORES=8 playground/baldur/stage3_rehearsal.sh budget10x     # budget_N2300_m10x on 0-1, budget_N3500_m10x on 2-3
MAX_CORES=8 playground/baldur/stage3_rehearsal.sh budget10x
```

Measured: 4.55 h at (2300, 40) (cap of 20 iterations, 5.7 GB) and 5.16 h at (3500, 40) (16 iterations, 8.0 GB).
Predicted beforehand: about 4.3–4.8 h and 6–7.5 h. The 5× fit took 17 outer iterations of about 860 s;
the time per iteration grows about with $N$, and the cap is 20 iterations [Inferred]. Cores 4–7 stay free.

The original step, as run:

Why (FOUR_QUBIT_DEVICE.md 7.16): no design within $10^6$ shots removes the one-qubit bias (7.15). Would a budget of
up to $10^7$ do it, and at which design? Three fits on the rehearsal truth, dataset 0, freeze 1, like the diagnostic fit
at 4× the shots, plus the widths at the truth for the new design (needed by the analysis):

| process | cores | what | output |
|---|---|---|---|
| `budget_N2300_m10x` | 0–1 | (2300, 40) at 4300 shots per circuit, 9.9 × 10⁶ in all | `rehearsal_4q/2026-12-03_provisional/fits/d0_T3_m10x_fz1` |
| `budget_N2300_m5x` | 2–3 | (2300, 40) at 2150 shots per circuit, 4.9 × 10⁶ in all | `rehearsal_4q/2026-12-03_provisional/fits/d0_T3_m5x_fz1` |
| `budget_N3500_m10x` | 4–5 | (3500, 40) at 2800 shots per circuit, 9.8 × 10⁶ in all | `rehearsal_4q/2026-12-09_N3500_L40/fits/d0_T3_m10x_fz1` |
| `budget_truth_point_N3500` | 6–7 | design evaluation of (3500, 40) at the truth (script 34 point) | `rehearsal_4q/2026-12-09_N3500_L40/points/` |

```bash
git pull                                                          # script 35 setup --design / --copy-truth-from, launcher steps budget*
playground/baldur/stage3_rehearsal.sh budgetsetup                 # seconds: new rehearsal folder for (3500, 40), truth copied
DRY_RUN=1 MAX_CORES=8 playground/baldur/stage3_rehearsal.sh budget        # check the layout above
MAX_CORES=8 playground/baldur/stage3_rehearsal.sh budget
```

- `budgetsetup` copies the truth and $\tau_0$ from the (2300, 40) rehearsal instead of rebuilding them; it refuses if
  the settings or the truth seed differ, and if the new folder already has a `run.json`.
- Time: the point took 31 min; the 5× fit 3.77 h (17 iterations). The estimate of 3.5–6.5 h at (3500, 40) was too low;
  see the status above.
- Memory: measured 5.7 GB for the 5× fit and 7.1 GB for the point; probably about 8 GB for the fit at (3500, 40) [Inferred].
- Progress: `tail -f playground/gauge/identifiability_and_cramer_rao/logs/budget_N3500_m10x.log`. Every job skips its
  output if it exists, so the step can be relaunched.
- Another design: `BUDGET_N=4600 BUDGET_L=40` for both steps (it needs its ×2 evaluation in the design run).

Then on the laptop, **without** `--light` (the analysis needs the arrays):

```bash
BALDUR=qemigod@baldur playground/baldur/fetch.sh
cd playground/gauge/identifiability_and_cramer_rao/scripts && python 48_budget_bias_4q.py
```

It prints the table with the reading of each fit and writes `figures/4q_budget_bias.png`. **Checkpoint.** Compare
with the expectation written in its docstring and in FOUR_QUBIT_DEVICE.md 7.16 before the run.

## The truth-start test: do the fits reach the maximum of the likelihood? (about 4.5 h)

**Status: run 2026-12-10 13:04–16:31 (commit c240961).** 1.56 h and 1.57 h (7 iterations each) at $m = 430$, 3.45 h
(15) at 10×, 5.7 GB each; all stopped on the tolerance. Reading: "estimator" (FOUR_QUBIT_DEVICE.md 7.20).

Why (FOUR_QUBIT_DEVICE.md 7.19): every biased rehearsal fit started from the perturbed target and ended on a plateau.
The same fits, on the same data, started from the truth tell whether that plateau is the likelihood's maximum (the
bias is the estimator's) or a point short of it (the bias is the optimizer's). Three fits, 2 cores each:

| process | cores | data (same as the cold-start fit) | output |
|---|---|---|---|
| `ts_d0_m430` | 0–1 | dataset 0, $m$ = 430 (as `d0_T3_fz1`) | `rehearsal_4q/2026-12-03_provisional/fits/d0_T3_ts_fz1` |
| `ts_d1_m430` | 2–3 | dataset 1, $m$ = 430 (as `d1_T3_fz1`) | `.../fits/d1_T3_ts_fz1` |
| `ts_d0_m10x` | 4–5 | dataset 0, $m$ = 4300 (as `d0_T3_m10x_fz1`) | `.../fits/d0_T3_m10x_ts_fz1` |

```bash
git pull                                                          # script 35 fit --start truth, launcher step truthstart
DRY_RUN=1 MAX_CORES=8 playground/baldur/stage3_rehearsal.sh truthstart    # check the layout above
MAX_CORES=8 playground/baldur/stage3_rehearsal.sh truthstart
```

- **Time:** the cold starts took 2.1–2.3 h at $m = 430$ and 4.55 h at 10× (the cap). A start at the truth may need
  fewer or more iterations. At the cap of 20 the fits take about 4.2 h ($m = 430$) and 4.7 h (10×) [Inferred: about 760
  and 845 s per iteration]. So the whole step takes at most about 4.7 h.
- **Memory:** about 6 GB per fit, about 18 GB in all. Cores 6–7 stay free.
- **Progress:** `tail -f playground/gauge/identifiability_and_cramer_rao/logs/ts_d0_m10x.log`. Every job skips its
  output if it exists.

Then on the laptop, **without** `--light`:

```bash
BALDUR=qemigod@baldur playground/baldur/fetch.sh
cd playground/gauge/identifiability_and_cramer_rao/scripts && python 49_truth_start_4q.py
```

Script 49 prints the deviances of both starts, $\Lambda/n_{\rm id}$, the ratios, and the pre-registered reading per
pair. It writes `figures/4q_truth_start.png`. **Checkpoint:** fetch, analyse, and decide before any other run.

## The depth test and the stopping-rule check (depth first; about 6.5 h, up to 8.5 h)

*Ran 2026-12-10/11 (data in commit 3a888a8): depth fits 1.6 h and 3.3 h, strict fits 3.9 h and 3.3 h, all stopped on
tolerance. Results in FOUR_QUBIT_DEVICE.md 7.22.*

Why (FOUR_QUBIT_DEVICE.md 7.21): the truth start showed that the cold-start fits reach the same biased point as a
start at the truth (7.20). Two questions remain: does the maximum sequence length change the one-qubit bias at
$10^6$ shots, and does a 10× stricter stopping rule move the end points? Four fits, 2 cores each:

| process | cores | fit | output |
|---|---|---|---|
| `depth_L24` | 0–1 | (2300, 24), dataset 0, m 430, T3 | `rehearsal_4q/2026-12-10_N2300_L24/fits/d0_T3_fz1` |
| `depth_L64` | 2–3 | (2300, 64), dataset 0, m 430, T3 | `rehearsal_4q/2026-12-10_N2300_L64/fits/d0_T3_fz1` |
| `strict_d0_cold` | 4–5 | (2300, 40), dataset 0, m 430, strict, cold start | `rehearsal_4q/2026-12-03_provisional/fits/d0_strict_fz1` |
| `strict_d0_ts` | 6–7 | as above, truth start | `.../fits/d0_strict_ts_fz1` |

```bash
git pull                                                          # settings strict, --keep-trajectory, steps depth and strict
DRY_RUN=1 MAX_CORES=8 playground/baldur/stage3_rehearsal.sh depth                 # check the layout above
MAX_CORES=8 playground/baldur/stage3_rehearsal.sh depth                           # sets up both folders, then the two fits
DRY_RUN=1 FIRST_CORE=4 MAX_CORES=4 playground/baldur/stage3_rehearsal.sh strict
FIRST_CORE=4 MAX_CORES=4 playground/baldur/stage3_rehearsal.sh strict             # beside depth, or later on cores 0-3
```

- **Time** [Inferred: probes and the earlier fits]:
  - `depth_L24` 1.5–2.5 h and `depth_L64` 3.5–6.3 h (cap of 20);
  - the strict fits about 3–5 h, up to 8.5 h at their cap of 40.
- **Memory:** 3.8 and 8.7 GB for the depth fits (probes), about 6 GB per strict fit, about 25 GB in all.
- **Progress:** `tail -f playground/gauge/identifiability_and_cramer_rao/logs/depth_L64.log`.
- Every job skips its output if it exists. The `depth` step skips the setup of a folder whose `run.json` exists.

Then on the laptop, **without** `--light` (script 50 reads whatever has arrived, so the depth fits can be analysed
before the strict ones finish):

```bash
BALDUR=qemigod@baldur playground/baldur/fetch.sh
cd playground/gauge/identifiability_and_cramer_rao/scripts && python 50_depth_and_stopping_4q.py
```

## Depth and shots together: depth 64 at 10⁷ shots, a second dataset, Fisher at depth 96 and 128 (about 7 h)

*Ran 2026-12-12/13 (data in commit 014d7e3): A 3.3 h (tolerance), the 10× fit 6.9 h (cap 20), the four
design evaluations 52–54 min each on 1 core, 6.9 GB. Results in FOUR_QUBIT_DEVICE.md 7.24.*

Why (FOUR_QUBIT_DEVICE.md 7.23): the device budget is now about $10^7$ shots, and depth 64 halved the one-qubit
bias at $10^6$ (7.22). Does that gain survive at $10^7$? Does CZ–CZ get worse with depth? Does a second dataset
confirm depth 64? Two fits and four design evaluations:

| process | cores | job | output |
|---|---|---|---|
| `depth64_d1` | 0–1 | (2300, 64), dataset 1, m 430, T3 | `rehearsal_4q/2026-12-10_N2300_L64/fits/d1_T3_fz1` |
| `depth64_m10x` | 2–3 | (2300, 64), dataset 0, m 4300 (9.9e6), T3 | `.../fits/d0_T3_m10x_fz1` |
| `point_N2300_L96_x1`, `_x2`, `point_N2300_L128_x1`, `_x2` | 4, 5, 6, 7 | Fisher design evaluations | `design_4q/2026-12-03_provisional/points/` |

```bash
git pull                                                                          # script 51, steps depth64 and deep
DRY_RUN=1 MAX_CORES=4 playground/baldur/stage3_rehearsal.sh depth64               # check the layout above
MAX_CORES=4 playground/baldur/stage3_rehearsal.sh depth64                         # the two fits on cores 0-3
DRY_RUN=1 FIRST_CORE=4 MAX_CORES=4 playground/baldur/stage2_design.sh deep
FIRST_CORE=4 MAX_CORES=4 playground/baldur/stage2_design.sh deep                  # four evaluations on cores 4-7
```

- **Time** [Inferred]: `depth64_d1` about 3.3 h (as d0); `depth64_m10x` 5.5–7 h (cap of 20 at about 1270 s per
  iteration); each evaluation 30–60 min on 1 core.
- **Memory:** 8.7 GB per fit and about 7 GB per evaluation, about 46 GB in all.
- **Do not run `stage2_design.sh select` afterwards:** it would rewrite `selection.json`.
- **Progress:** `tail -f playground/gauge/identifiability_and_cramer_rao/logs/depth64_m10x.log`.

Then on the laptop, **without** `--light` (script 51 reads whatever has arrived; the evaluations finish first):

```bash
BALDUR=qemigod@baldur playground/baldur/fetch.sh
cd playground/gauge/identifiability_and_cramer_rao/scripts && python 51_depth_and_shots_4q.py
```

## The bootstrap at depth 64 and 10⁷ shots (about 7–9 h per batch of four; 20 replicates in five batches)

Why (FOUR_QUBIT_DEVICE.md 7.27): at (2300, 64) with 4300 shots per circuit the decay is off by one shift per gate class
(7.26). Does the parametric bootstrap measure the two shifts from the data alone? The first batch of four answers that;
four more batches complete the 20 replicates for the experimental side. Each replicate is simulated from the estimate of
`d0_T3_m10x_fz1` and fitted like it (perturbed-target start, T3, freeze 1, cap 20), trajectory kept.

| process | cores | output (in `rehearsal_4q/2026-12-10_N2300_L64/fits/bootstrap/`) |
|---|---|---|
| `boot64_r0` … `boot64_r3` | 0–1, 2–3, 4–5, 6–7 | `d0_T3_m10x_fz1_r0` … `_r3` (seeds 95 000–95 003) |

```bash
git pull                                                                          # script 35 bootstrap update, step boot64
DRY_RUN=1 MAX_CORES=8 playground/baldur/stage3_rehearsal.sh boot64                # check the layout above
MAX_CORES=8 playground/baldur/stage3_rehearsal.sh boot64                          # first batch, r = 0-3
```

Later batches, after the checkpoint on the first (one at a time; a replicate whose output exists is skipped):

```bash
MAX_CORES=8 BOOT64_REPLICATES="4 5 6 7" playground/baldur/stage3_rehearsal.sh boot64
MAX_CORES=8 BOOT64_REPLICATES="8 9 10 11" playground/baldur/stage3_rehearsal.sh boot64
MAX_CORES=8 BOOT64_REPLICATES="12 13 14 15" playground/baldur/stage3_rehearsal.sh boot64
MAX_CORES=8 BOOT64_REPLICATES="16 17 18 19" playground/baldur/stage3_rehearsal.sh boot64
```

- **Time** [Inferred]: 7–9 h per batch (the source took 6.92 h to the cap of 20; in 7.14 replicates ran 27 % longer
  per iteration than their sources). All 20: 35–45 h.
- **Memory:** 8.7 GB per replicate, about 35 GB per batch (87 GB were free on 2026-12-15).
- **Fewer cores:** `MAX_CORES=6` runs three replicates (give `BOOT64_REPLICATES` three indices), leaving two cores for
  another 2-core job.
- **Progress:** `tail -f playground/gauge/identifiability_and_cramer_rao/logs/boot64_r0.log`;
  `playground/baldur/stage3_rehearsal.sh status` lists finished replicates.

Then on the laptop, **without** `--light` (script 54 reads whatever replicates have arrived):

```bash
BALDUR=qemigod@baldur playground/baldur/fetch.sh
cd playground/gauge/identifiability_and_cramer_rao/scripts && python 54_bootstrap_depth64_4q.py
```

## The cause of the bias and the widths of the reported quantities (D1 about 30 min, then the fits about 7.5 h)

Why ([UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md](../gauge/identifiability_and_cramer_rao/UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md),
Sections 4–5): A1 asks whether the bias scales with the incoherent noise, A2 whether the per-gate offsets belong to the
gates or to the circuit draw, A3 whether the CZ–CZ deficit is a trade with SPAM (state preparation and measurement).
D1 computes the Fisher widths of the per-gate infidelity, D2 those of single Pauli decay rates. All at (2300, 64), dataset
0, 4300 shots per circuit; the readings are pre-registered in the plan.

**First, D1 and D2 (about 30 min).** D1 needs the cores that the fits take, so it runs before them.

| process | cores | output (in `design_4q/2026-12-03_provisional/reported_widths/`) |
|---|---|---|
| `bias_d1_x1`, `bias_d1_x2`, `bias_d1_truth` | 0–1, 2–3, 4–5 | `N2300_L64_x1.json`, `_x2`, `_truth` (and `.npz`), about 20–30 min and 7 GB each |
| `bias_d2` | 6 | `decay_rate_widths.json`, `figures/4q_decay_rate_widths.png`, about 1 min |

```bash
git pull                                                                     # scripts 35, 56, 57; steps bias*
DRY_RUN=1 MAX_CORES=8 playground/baldur/stage3_rehearsal.sh biasd1          # check the layout above
MAX_CORES=6 playground/baldur/stage3_rehearsal.sh biasd1
FIRST_CORE=6 MAX_CORES=1 playground/baldur/stage3_rehearsal.sh biasd2
```

**Then the three folders and the four fits (about 7.5 h).** `biassetup` takes seconds and prints the checks of the
scaled truths; it writes nothing for a truth whose checks fail. Look at its output before starting the fits.

| process | cores | output |
|---|---|---|
| `bias_a1_inc05` | 0–1 | `rehearsal_4q/2026-12-18_N2300_L64_inc0.5/fits/d0_T3_m10x_fz1` |
| `bias_a1_inc2` | 2–3 | `rehearsal_4q/2026-12-18_N2300_L64_inc2/fits/d0_T3_m10x_fz1` |
| `bias_a2_seed` | 4–5 | `rehearsal_4q/2026-12-18_N2300_L64_seed3/fits/d0_T3_m10x_fz1` (design seed 3) |
| `bias_a3_spam` | 6–7 | `rehearsal_4q/2026-12-10_N2300_L64/fits/d0_T3_m10x_ts_fz20` (truth start, SPAM held for all 20 iterations) |

```bash
playground/baldur/stage3_rehearsal.sh biassetup                              # three folders, checks printed
DRY_RUN=1 MAX_CORES=8 playground/baldur/stage3_rehearsal.sh bias            # check the layout above
MAX_CORES=8 playground/baldur/stage3_rehearsal.sh bias
```

- **Time** [Inferred]: 7.4–7.5 h per fit, as the boot64 wave; A3 runs to the cap of 20 (its stopping rules stay
  suspended while SPAM is held), but its SPAM blocks cost nothing.
- **Memory:** about 8.7 GB per fit, about 35 GB for the four; D1 about 21 GB for the three.
- **Progress:** `tail -f playground/gauge/identifiability_and_cramer_rao/logs/bias_a1_inc05.log`;
  `playground/baldur/stage3_rehearsal.sh status`.

Then on the laptop, **without** `--light`:

```bash
BALDUR=qemigod@baldur playground/baldur/fetch.sh
cd playground/gauge/identifiability_and_cramer_rao/scripts
python 57_reported_quantity_widths_4q.py d1-report
python 56_bias_causes_4q.py analyse
```

## The validation of the error bars, C (steps 1–2 about 2.2 days; steps 3–4 after a decision)

Why ([UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md](../gauge/identifiability_and_cramer_rao/UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md),
Section 6, C): repeat the simulated experiment with fresh shot noise, so that the actual errors (estimate − truth) can be
compared with the bootstrap error bars. Every fit is like the reference fit `d0_T3_m10x_fz1`: (2300, 64), design seed 0,
4300 shots per circuit, perturbed-target start, T3, freeze 1, cap 20, trajectory kept, 2 cores and about 8.7 GB.

The fits run through a **queue** (`queue.sh`, started by the `cqueue` step in its own tmux session `c_queue`). It keeps
four fits running on cores 0–7 and starts the next one as soon as one ends, so no wave waits for its slowest fit or for
a manual relaunch.

| order | group | jobs (tmux sessions) | output |
|---|---|---|---|
| 1 | `cboot` | `boot64_r4` … `boot64_r19`: replicates of the ×2 source | `rehearsal_4q/2026-12-10_N2300_L64/fits/bootstrap/d0_T3_m10x_fz1_r<r>` |
| 2 | `cdata` | `c_x2_d1` … `c_x2_d10`: new datasets of the ×2 truth (seeds 1001–1010) | `rehearsal_4q/2026-12-10_N2300_L64/fits/d<k>_T3_m10x_fz1` |
| — | `cx1truth` | `c_x1_truth`: the ×1 truth, noise seed 42 (about 10–20 min) | `rehearsal_4q/2026-12-29_N2300_L64_x1/priors/x1.npz` |
| — | `cx1source` | `c_x1_d20`: the ×1 source fit, dataset 20 (starts when the truth exists) | `rehearsal_4q/2026-12-29_N2300_L64_x1/fits/d20_T3_m10x_fz1` |
| 3 | `cx1boot` | `c_x1_boot_r<r>`: replicates of the ×1 source, indices in `C_X1_REPLICATES` | `…_x1/fits/bootstrap/d20_T3_m10x_fz1_r<r>` |
| 4 | `cx1data` | `c_x1_d<k>`: new datasets of the ×1 truth, indices in `C_X1_DATASETS` (21 onward) | `…_x1/fits/d<k>_T3_m10x_fz1` |

**Now: steps 1 and 2, plus the ×1 truth and source fit** (these fill the two free slots of the last wave):

```bash
git pull                                                                    # script 35 --truth-scale, queue.sh, steps cx1setup/cqueue
playground/baldur/stage3_rehearsal.sh cx1setup                             # the x1 folder, seconds
DRY_RUN=1 MAX_CORES=8 playground/baldur/stage3_rehearsal.sh cqueue         # lists the 28 jobs (16 + 10 + truth + source)
MAX_CORES=8 playground/baldur/stage3_rehearsal.sh cqueue                   # starts the queue in tmux session c_queue
```

To run only step 1 first: `MAX_CORES=8 C_STEPS="cboot" playground/baldur/stage3_rehearsal.sh cqueue`. Further groups
can be added later with another `cqueue` call: while the queue runs they are appended, and once it has ended a new
queue starts.

**Later: steps 3 and 4**, once x and y are decided (for example x = 12 replicates and y = 8 datasets):

```bash
MAX_CORES=8 C_STEPS="cx1boot cx1data" C_X1_REPLICATES="$(seq 0 11)" C_X1_DATASETS="$(seq 21 28)" \
    playground/baldur/stage3_rehearsal.sh cqueue
```

- **Time** [Inferred: 7.44–7.53 h per fit in the boot64 wave]: about 7.5 h per wave of four.
  - Steps 1–2 with the ×1 truth and source: 28 jobs in 7 waves, about 52 h.
  - Steps 3–4: (x + y) / 4 waves more.
  - The ×1 fit time is not known yet; the ×1 source measures it.
- **Memory:** about 35 GB for four fits.
- **Progress:**
  - `tail -f playground/gauge/identifiability_and_cramer_rao/logs/c_queue.log` shows each start, skip, wait and end, with the exit code.
  - `tail -f …/logs/boot64_r4.log` shows one fit.
  - `playground/baldur/stage3_rehearsal.sh status` lists the finished outputs and the end of the queue log.
- **Stopping and restarting:**
  - `tmux kill-session -t c_queue` stops the queue from starting new jobs. The running fits continue in their own sessions.
  - Restart with the same `cqueue` command only **after those fits have ended**. A new queue does not know which cores they hold and would start four more on the same cores. Finished outputs are skipped.
- **A failed job** is reported in the queue log with its exit code and is not retried. A job that needs its output (for example the ×1 replicates need the ×1 source) waits. If nothing else is running, the queue stops with a message.

Then on the laptop, **without** `--light`. The analysis script for C is written after the pre-registration.

```bash
BALDUR=qemigod@baldur playground/baldur/fetch.sh
cd playground/gauge/identifiability_and_cramer_rao/scripts && python 54_bootstrap_depth64_4q.py   # the R = 20 bootstrap
```

## Connecting the laptop to Baldur (once)

Needed for `fetch.sh` and plain `ssh`/`rsync` from the laptop. Working in the VS Code window connected to Baldur does not
need it. Baldur accepts only ssh keys, and the account there is **`qemigod`**, not the laptop's user name, so
`ssh baldur` alone fails with `Permission denied (publickey)` until the laptop's key is registered (done 2026-12-04).

1. **Laptop terminal**: print the public key and copy the single line it shows (`ssh-ed25519 AAAA…`). Only the `.pub`
   file is ever copied; the file without `.pub` is the private key and stays on the laptop.
   ```bash
   cat ~/.ssh/id_ed25519.pub
   ```
2. **Baldur terminal** (for example in the VS Code window connected to Baldur): add that line to the accepted keys.
   ```bash
   mkdir -p ~/.ssh && chmod 700 ~/.ssh
   echo 'PASTE-THE-LINE-HERE' >> ~/.ssh/authorized_keys
   chmod 600 ~/.ssh/authorized_keys
   ```
3. **Laptop terminal**: test.
   ```bash
   ssh qemigod@baldur true && echo works
   ```

To diagnose a failure, `ssh -v qemigod@baldur true` lists the keys the laptop offers (`Offering public key: …`) and
whether Baldur accepts one. If the key is in `authorized_keys` and it still fails, keys are managed centrally: send the
`.pub` line to whoever administers Baldur. Optional: with these lines in the laptop's `~/.ssh/config`, `ssh baldur` and
`playground/baldur/fetch.sh` (without `BALDUR=`) work too:

```
Host baldur
  User qemigod
  IdentityFile ~/.ssh/id_ed25519
```

## The files in this folder

| File | What it does |
|---|---|
| `stage0_check.sh` | Stage 0: read-only check of the machine, tools, Python environment, and eigendecomposition speed |
| `stage2_design.sh` | Stages 1 and 2: `setup`, `priors`, `round1`, `select`, `round2`, `round3`, `deep`, `status` |
| `stage3_rehearsal.sh` | Stage 3: `setup`, `truth`, `run` (fits on 2 and 4 cores, truth widths on 1 each), `rank`, `freeze`, `diagnostic`, `bootcheck`, `budgetsetup`, `budget`, `budget10x`, `truthstart`, `depth`, `strict`, `depth64`, `boot64`, `biassetup`, `bias`, `biasd1`, `biasd2`, `diamond`, `cx1setup`, `cqueue`, `status` |
| `queue.sh` | keeps MAX_CORES / 2 jobs of a list running, each through `run.sh` (used by `stage3_rehearsal.sh cqueue`) |
| `run.sh` | starts one process in its own tmux session, pinned to its cores, with a log (used by the launchers) |
| `fetch.sh` | on the laptop: copies the results and logs back from Baldur with rsync |
| `qcvv-requirements*.txt` | the Python environment `~/venvs/qcvv-env` |
