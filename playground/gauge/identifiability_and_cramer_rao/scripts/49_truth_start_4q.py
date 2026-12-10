"""The truth-start test (FOUR_QUBIT_DEVICE.md 7.19): do the four-qubit rehearsal fits reach the maximum of the likelihood?
Runs on the laptop in seconds, on fits fetched from Baldur (fetch.sh without --light); no fit is run here.

The question. Every sampled rehearsal fit so far started from the perturbed target and ended on a plateau with the
one-qubit incoherent weight too high (1.42 at 1e6 shots, 1.16 at 1e7), CZ-CZ about 10 % low, the SPAM error a few
percent low, and Lambda / n_id = 0.47-0.77 instead of about 1 (7.11, 7.17, 7.18). Two explanations fit:
    optimizer   the cold-start fits stop at a stationary point that is not the maximum of the likelihood;
    estimator   the maximum itself is biased this way at these sample sizes.
The exact-data fit of 7.11 reached the truth, but without noise the truth is the maximum, so it cannot separate them.

The test. Each cold-start fit is repeated on the same data (same dataset, shots, settings, freeze 1, stopping rule),
started from the rank-4 truth (`35_rehearsal_4q.py fit --start truth`, label suffix _ts):

    cold start (existing)        truth start (new)              data
    fits/d0_T3_fz1               fits/d0_T3_ts_fz1              (2300, 40), m = 430, dataset 0
    fits/d1_T3_fz1               fits/d1_T3_ts_fz1              (2300, 40), m = 430, dataset 1
    fits/d0_T3_m10x_fz1          fits/d0_T3_m10x_ts_fz1         (2300, 40), m = 4300, dataset 0

The data are identical by construction (same sampling seed and shots); this script checks it on the stored frequencies.

Pre-registered reading per pair (2026-12-10, before the run). Delta D = D(truth start) - D(cold start), deviances at the
two end points on the same data; n_id = 17 376; "excess" = one-qubit ratio - 1 of the cold start.
    "optimizer"   Delta D < -0.02 n_id (the truth start ends more likely by more than about 350 deviance units) and the
                  truth start's one-qubit ratio keeps less than half of the cold start's excess: the cold-start fits
                  stop short of the maximum, and most of the bias is the optimizer's.
    "estimator"   |Delta D| <= 0.02 n_id and the truth start's one-qubit ratio is within a quarter of the cold-start
                  excess of the cold start's: both starts end at the same biased point, which is the maximum.
    "cold start better"  Delta D > +0.02 n_id: the truth start ends less likely than the cold start. The biased point
                  is the better maximum, and the truth start got stuck near the truth: estimator, and the optimizer
                  cannot leave the truth's neighbourhood within the stopping rule.
    "mixed"       anything else (a likelier end point that is still biased, or the same deviance at a different point).
Why 0.02 n_id: the cold starts fall short of the LAN expectation by 0.23-0.53 n_id (7.18), so a gain of 0.02 n_id is
small against the shortfall but well above the stopping rule's resolution (it stops below about 13 nats = 26 deviance
units per outer iteration, 7.8) [Inferred].

Also reported per fit: Lambda / n_id, the one-qubit and CZ-CZ ratios, the SPAM error ratio (gauge-invariant: the empty
circuit's error probability 1 - tr(E_0000 rho)), coverage of the one-qubit survival entries (as script 48), outer
iterations and stop, and the distance between the two estimates: rms over all PTM elements of (e_ts - e_cold) / sigma_vT.

Terms. Deviance D = 2 (f - f_0) (the cost f, f_0 that of the saturated model); Lambda = D(truth) - D(estimate), about
n_id at the maximum under LAN (local asymptotic normality); n_id: number of identifiable parameters. Incoherent weight
w = 1 - mu_1 (Choi eigenvalues); ratio = w(estimate) / w(truth). Survival entries: PTM elements where the target maps
a Pauli to +- a Pauli. vT: van Trees width at the design prior, scaled to the fit's m as in script 48.

Outputs: a table on stdout and figures/4q_truth_start.png:
(a) D - D(truth) at the end of every block against its outer iteration, cold start (dashed) and truth start (solid);
(b) one-qubit mean ratio after every outer iteration (truth starts; the cold starts' end values as markers);
(c) the same for CZ-CZ. Shaded in (b) and (c): outer iteration 0, in which only the gates move (freeze 1), so a truth
start's first point shows the gates' own move with the state and POVM still at the truth.

Usage:
    python 49_truth_start_4q.py [--rehearsal-dir ../data/rehearsal_4q/2026-12-03_provisional]
"""
import argparse
import importlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import device_prior

budget = importlib.import_module("48_budget_bias_4q")
rehearsal = budget.rehearsal

STUDY_DIRECTORY = Path(__file__).resolve().parent.parent
FIGURE_PATH = STUDY_DIRECTORY / "figures" / "4q_truth_start.png"
NUM_CIRCUITS = 2300
DEVIANCE_THRESHOLD_PER_N_ID = 0.02
ONE_QUBIT, CZ_GATE = slice(0, budget.NUM_ONE_QUBIT_GATES), budget.CZ_GATE
# (cold-start stem, truth-start stem, shots per circuit, label)
PAIRS = [("d0_T3_fz1", "d0_T3_ts_fz1", 430, "d0, m 430"), ("d1_T3_fz1", "d1_T3_ts_fz1", 430, "d1, m 430"),
         ("d0_T3_m10x_fz1", "d0_T3_m10x_ts_fz1", 4300, "d0, m 4300")]
PAIR_COLORS = ["#257de0", "#f47230", "#00b894"]        # reference palette, categorical slots 1-3
INK, SECONDARY_INK, GRID, AXIS = budget.INK, budget.SECONDARY_INK, budget.GRID, budget.AXIS


def empty_circuit_error(state_vectors, povm_kraus):
    """1 - tr(E_0 rho) with rho = S S^dagger (S: 16 x rank) and E_0 = A^dagger A (A: rank x 16); gauge-invariant."""
    density = state_vectors @ state_vectors.conj().T
    return float(1 - np.real(np.trace(povm_kraus[0].conj().T @ povm_kraus[0] @ density)))


def analyse_pair(directories, cold_stem, truth_stem, num_shots, truth, signs, masks, num_identifiable):
    """Both fits of one pair: script 48's numbers, deviances, SPAM, the distance between the estimates and the reading.
    None if the truth-start fit is not there."""
    fits_directory = directories["rehearsal"] / "fits"
    if not (fits_directory / f"{truth_stem}.npz").exists():
        return None
    arrays = {stem: np.load(fits_directory / f"{stem}.npz") for stem in (cold_stem, truth_stem)}
    summaries = {stem: json.loads((fits_directory / f"{stem}.json").read_text()) for stem in (cold_stem, truth_stem)}
    if not np.array_equal(arrays[cold_stem]["frequencies"], arrays[truth_stem]["frequencies"]):
        raise SystemExit(f"{cold_stem} and {truth_stem} were fitted to different data")
    truth_spam = empty_circuit_error(truth["state"], truth["povm"])
    design_point = np.load(directories["design"] / "points" / f"N{NUM_CIRCUITS}_L40_x2.npz")
    run_shots = json.loads((directories["design"] / "points" / f"N{NUM_CIRCUITS}_L40_x2.json").read_text())["num_shots_run"]
    van_trees_width = design_point["element_van_trees_at_run"][0] / np.sqrt(num_shots / run_shots)
    fits = {}
    for role, stem in (("cold", cold_stem), ("truth start", truth_stem)):
        result = budget.analyse_fit(directories, "rehearsal", stem, NUM_CIRCUITS, num_shots, truth["kraus"], signs, *masks)
        summary = summaries[stem]
        result.update(deviance=summary["final_deviance"], deviance_at_truth=summary["deviance_at_truth"],
                      initial_deviance=summary["initial_deviance"],
                      lambda_over_n_id=(summary["deviance_at_truth"] - summary["final_deviance"]) / num_identifiable,
                      spam_ratio=empty_circuit_error(arrays[stem]["estimate_state"], arrays[stem]["estimate_povm"]) / truth_spam)
        fits[role] = result
    cold, started = fits["cold"], fits["truth start"]
    deviance_change = started["deviance"] - cold["deviance"]
    threshold = DEVIANCE_THRESHOLD_PER_N_ID * num_identifiable
    cold_excess = cold["one_qubit_ratio"] - 1
    if deviance_change < -threshold and started["one_qubit_ratio"] - 1 < cold_excess / 2:
        reading = "optimizer"
    elif abs(deviance_change) <= threshold and abs(started["one_qubit_ratio"] - cold["one_qubit_ratio"]) <= cold_excess / 4:
        reading = "estimator"
    elif deviance_change > threshold:
        reading = "cold start better"
    else:
        reading = "mixed"
    distance = float(np.sqrt(np.mean(((arrays[truth_stem]["errors"] - arrays[cold_stem]["errors"]) / van_trees_width) ** 2)))
    return dict(fits=fits, deviance_change=deviance_change, threshold=threshold, reading=reading, distance_vt=distance,
                start_check=started["initial_deviance"] - started["deviance_at_truth"])


def print_table(rows):
    print(f"{'pair':12s} {'start':12s} {'D':>9s} {'Λ/n_id':>7s} {'1Q ratio':>8s} {'CZ ratio':>8s} {'SPAM':>6s} {'cov 1Q surv':>11s} {'fit':>12s}")
    for label, row in rows:
        for role, result in row["fits"].items():
            print(f"{label:12s} {role:12s} {result['deviance']:9.0f} {result['lambda_over_n_id']:7.3f} {result['one_qubit_ratio']:8.3f} "
                  f"{result['cz_ratio']:8.3f} {result['spam_ratio']:6.3f} {100 * result['coverage_one_qubit_survival']:10.1f}% "
                  f"{result['fit_hours']:5.2f} h/{result['outer_iterations']:2d}{'' if result['stopped_on_tolerance'] else '*'}")
        print(f"{'':12s} ΔD = D(truth start) - D(cold) = {row['deviance_change']:+.0f} (threshold ±{row['threshold']:.0f}); "
              f"rms distance of the estimates {row['distance_vt']:.2f} σ_vT; reading: {row['reading']}")
        print(f"{'':12s} check: initial deviance of the truth start - D(truth) = {row['start_check']:+.2e} (0 if it started at the truth)")
    print("D: deviance at the end point; *: stopped at the iteration cap; SPAM: empty-circuit error over the truth's")


def plot(rows, directories, truth_kraus, num_identifiable):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.edgecolor": AXIS, "axes.grid": True, "axes.spines.top": False, "axes.spines.right": False,
                         "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK,
                         "legend.frameon": False, "legend.fontsize": 6.8, "lines.linewidth": 1.6})
    figure, (deviance_axis, one_qubit_axis, cz_axis) = plt.subplots(1, 3, figsize=(12.5, 3.6), gridspec_kw=dict(wspace=0.32))
    truth_weight = rehearsal.incoherent_weight_per_gate(truth_kraus)
    fits_directory = directories["rehearsal"] / "fits"
    for label, row in rows:
        cold_stem, truth_stem, color = row["cold_stem"], row["truth_stem"], row["color"]
        for stem, style in ((cold_stem, "--"), (truth_stem, "-")):
            arrays = np.load(fits_directory / f"{stem}.npz")
            gap = arrays["block_deviance"] - row["fits"]["cold"]["deviance_at_truth"]
            deviance_axis.plot(arrays["block_outer_iteration"], gap, linestyle=style, color=color, marker="o", markersize=2)
            if "trajectory_kraus" in arrays.files:
                ratios = np.array([rehearsal.incoherent_weight_per_gate(kraus) / truth_weight for kraus in arrays["trajectory_kraus"]])
                iterations = arrays["trajectory_kraus_outer_iteration"]
                one_qubit_axis.plot(iterations, ratios[:, ONE_QUBIT].mean(axis=1), linestyle=style, color=color, marker="o", markersize=2.5)
                cz_axis.plot(iterations, ratios[:, CZ_GATE], linestyle=style, color=color, marker="o", markersize=2.5)
            else:
                end = row["fits"]["cold"]["outer_iterations"] - 1
                one_qubit_axis.plot(end, row["fits"]["cold"]["one_qubit_ratio"], marker="D", color=color, markersize=5, markeredgecolor="white")
                cz_axis.plot(end, row["fits"]["cold"]["cz_ratio"], marker="D", color=color, markersize=5, markeredgecolor="white")
        deviance_axis.plot([], [], color=color, label=label)
    deviance_axis.axhline(0, color=INK, lw=0.8)
    deviance_axis.axhline(-num_identifiable, color=SECONDARY_INK, lw=0.8, linestyle=":", label="−n_id (maximum under LAN)")
    deviance_axis.plot([], [], color=INK, linestyle="--", label="cold start")
    deviance_axis.plot([], [], color=INK, linestyle="-", label="truth start")
    deviance_axis.set_yscale("symlog", linthresh=1e3)
    ticks = [-1e4, -1e3, 0, 1e3, 1e4, 1e5, 1e6]
    deviance_axis.set_yticks(ticks, ["−10⁴", "−10³", "0", "10³", "10⁴", "10⁵", "10⁶"])
    deviance_axis.yaxis.set_minor_locator(plt.NullLocator())
    deviance_axis.set_xlabel("outer iteration"); deviance_axis.set_ylabel("D − D(truth)")
    deviance_axis.set_title("(a) Deviance relative to the truth")
    deviance_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    for axis, title in ((one_qubit_axis, "(b) One-qubit gates, mean ratio"), (cz_axis, "(c) CZ–CZ ratio")):
        axis.axvspan(-0.4, 0.4, color=GRID, alpha=0.7, lw=0, zorder=0)
        axis.axhline(1.0, color=INK, lw=0.8)
        axis.set_xlabel("outer iteration"); axis.set_ylabel("incoherent weight / truth")
        axis.set_title(title)
    one_qubit_axis.plot([], [], linestyle="none", marker="D", color=SECONDARY_INK, label="cold start, end (no trajectory stored)")
    one_qubit_axis.plot([], [], color=SECONDARY_INK, linestyle="--", label="cold start, trajectory")
    one_qubit_axis.plot([], [], color=SECONDARY_INK, linestyle="-", label="truth start")
    one_qubit_axis.fill_between([], [], color=GRID, alpha=0.7, lw=0, label="outer iteration 0: gates only (freeze 1; truth start: state, POVM at the truth)")
    one_qubit_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17))
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=200, bbox_inches="tight")
    print(f"\nfigure: {FIGURE_PATH}")


def main():
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rehearsal-dir", type=Path, default=budget.DEFAULT_REHEARSAL_DIRECTORY)
    parser.add_argument("--design-run-dir", type=Path, default=budget.DEFAULT_DESIGN_RUN_DIRECTORY)
    arguments = parser.parse_args()
    directories = dict(rehearsal=arguments.rehearsal_dir, design=arguments.design_run_dir)
    settings = json.loads((arguments.rehearsal_dir / "run.json").read_text())
    target_kraus = device_prior.target_gate_set(settings["gate_set"])["kraus"]
    truth = np.load(arguments.rehearsal_dir / "priors" / "x2.npz")
    signs, one_qubit_survival, cz_survival, other = budget.survival_masks(target_kraus)
    num_identifiable = json.loads((arguments.rehearsal_dir / "points" / f"N{NUM_CIRCUITS}_L40_x2.json").read_text())["num_identifiable"]
    rows, missing = [], []
    for (cold_stem, truth_stem, num_shots, label), color in zip(PAIRS, PAIR_COLORS):
        row = analyse_pair(directories, cold_stem, truth_stem, num_shots, truth, signs, (one_qubit_survival, cz_survival, other), num_identifiable)
        if row is None:
            missing.append(truth_stem)
        else:
            rows.append((label, dict(row, cold_stem=cold_stem, truth_stem=truth_stem, color=color)))
    if missing:
        print(f"not fetched yet: {', '.join(missing)}\n")
    if not rows:
        return
    print_table(rows)
    plot(rows, directories, truth["kraus"], num_identifiable)


if __name__ == "__main__":
    main()
