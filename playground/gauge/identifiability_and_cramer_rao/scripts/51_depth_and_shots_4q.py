"""Depth and shots together at four qubits (FOUR_QUBIT_DEVICE.md 7.23): does the depth gain of 7.22 survive at about
1e7 shots, does CZ-CZ get worse with depth, and does the information on CZ-CZ saturate at a smaller depth than on
the one-qubit gates? Runs on the laptop in seconds, on fits and design points fetched from Baldur; no fit is run here.

Background. At 1e6 shots the one-qubit ratio w(estimate)/w(truth) is 1.815, 1.42 and 1.241 at L_max = 24, 40 and 64
(7.22), and at depth 40 it falls with the total shots M as (M/1e6)^-0.40 (7.18), to 1.164 at 9.9e6. CZ-CZ stays about
10 % low at depth 40 from 1e6 to 1e7 (0.87-0.97, then 0.886-0.905), while its error bar shrinks, and 0.861 at depth 64.
A fit to exact probabilities at depth 40 recovers it (0.999). The user and their coauthor raised the device budget to
about 1e7 shots (2026-12-12).

Fits and evaluations (launcher steps `depth64` of stage3_rehearsal.sh and `deep` of stage2_design.sh):
    A    d1 at (2300, 64), 430 shots per circuit (1e6): a second dataset at depth 64;
    10x  d0 at (2300, 64), shot factor 10, 4300 shots per circuit (9.9e6, as the depth-40 fit d0_T3_m10x_fz1);
    B    Fisher design evaluations at (2300, 96) and (2300, 128), priors x1 and x2 (no fit).

Pre-registered predictions and readings (2026-12-12, before the runs). Ratio = one-qubit mean of w(estimate)/w(truth);
E = one standard error, scaled by script 48 from the d0/d1 spread at (2300, 40), m = 430.

A, replication. d1 at depth 64 against the depth-40 mean 1.4195, with the rule of script 50:
    "depth effect confirmed"   "lower" (more than 2 E of the difference below);
    "not confirmed"            "same";      "contradicted"   "higher".

10x, one-qubit. Product form of the two laws: excess (M, L) = excess(1e6, L) (M / 1e6)^-0.40, with the measured
excess 0.241 at (64, 1e6): ratio 1.096. Error of the prediction about 0.011 (from E = 0.028 at 1e6), of the fit about
0.009 [Inferred: E scaled by sqrt(1/10)]; together 0.014.
    "better than combined"           ratio < 1.068;
    "shots and depth combine"        1.068 <= ratio <= 1.124;
    "depth gain shrinks with shots"  1.124 < ratio < 1.146;
    "depth gain lost at 1e7"         ratio >= 1.146 (within 2 E of the depth-40 value 1.164).

10x, CZ-CZ (the hypothesis that CZ-CZ, the noisiest gate, gets worse at depth). Against the depth-40 mean at about
1e7, 0.904 (0.903 at (2300, 40), 0.905 at (3500, 40)). One fit's CZ-CZ error about 0.021 [Inferred: the d0/d1 spread
at 1e6, 0.066 per fit, scaled by sqrt(1/10); the two 1e7 fits differ by only 0.002], 0.026 for the difference:
    "CZ worse at depth"        CZ ratio < 0.852;
    "CZ unchanged by depth"    0.852 <= CZ ratio <= 0.956;
    "CZ better at depth"       CZ ratio > 0.956.

B, information against depth. Mean resolution u = mu / sigma of the small Choi eigenvalues (LAN width sigma of each
design point at its own prior, 430 shots per circuit) for the one-qubit gates and for CZ-CZ, at L_max = 24, 40, 64,
96, 128. Peak depth of a gate class: the smallest depth whose u is within 2 % of its largest. The depth rule of 3.4
(a heuristic) gives L* about 68 at x2 and 136 at x1 for a random sequence, and 28 for CZ-CZ alone at x2.
    "CZ saturates first"           at x2 the CZ-CZ peak depth is smaller than the one-qubit peak depth;
    "no earlier CZ saturation"     otherwise.
Already known: from 24 to 64, u rises for both at the same pace (x2: one-qubit 1.18 -> 1.54 -> 1.84,
CZ-CZ 3.29 -> 4.39 -> 5.17; x1: 0.78 -> 1.04 -> 1.27 and 2.17 -> 2.95 -> 3.57).

Post hoc (added 2026-12-13, after the runs; results in 7.24): the SPAM error ratio and Lambda / n_id of every fit,
and the drift of the capped 10x fits at their stop. The fits zigzag from one outer iteration to the next, so the drift
is measured on means over pairs of consecutive iterations; a geometric continuation of the last pair steps gives the
movement left [Inferred], NaN where the steps do not shrink. Panel (d) also shows the depth-40 10x fit.

Terms. w = mu_2 + mu_3 + mu_4, the incoherent weight (small Choi eigenvalues of the rank-4 model). LAN: local
asymptotic normality (data-only widths). SPAM: state preparation and measurement. T3: the optimizer settings of all
rehearsal fits.

Outputs: tables on stdout and figures/4q_depth_and_shots.png:
(a) one-qubit ratio against total shots at depth 40 and 64, with the (M/1e6)^-0.40 law through each 1e6 point;
(b) CZ-CZ ratio against total shots at depth 40 and 64;
(c) mean resolution u against depth, one-qubit and CZ-CZ, priors x2 and x1;
(d) one-qubit and CZ-CZ ratio after every outer iteration of the two new fits and of the depth-40 10x fit.

Usage:
    python 51_depth_and_shots_4q.py [--rehearsal-dir ...] [--depth64-dir ...] [--design-run-dir ...]
"""
import argparse
import importlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import device_prior

depth_stopping = importlib.import_module("50_depth_and_stopping_4q")
budget, rehearsal, truth_start = depth_stopping.budget, depth_stopping.rehearsal, depth_stopping.truth_start
ONE_QUBIT, CZ_GATE = depth_stopping.ONE_QUBIT, depth_stopping.CZ_GATE

STUDY_DIRECTORY = Path(__file__).resolve().parent.parent
FIGURE_PATH = STUDY_DIRECTORY / "figures" / "4q_depth_and_shots.png"
NUM_CIRCUITS, NUM_SHOTS, SHOT_EXPONENT = 2300, 430, 0.40
EVALUATED_DEPTHS = (24, 40, 64, 96, 128)
REFERENCE_MEAN_40 = 1.4195                     # mean of d0 and d1 at (2300, 40), 1e6 (script 50)
PRODUCT_PREDICTION = 1.096                     # 1 + 0.241 * 10^-0.40
ONE_QUBIT_BANDS = (1.068, 1.124, 1.146)
CZ_REFERENCE_1E7, CZ_BANDS = 0.904, (0.852, 0.956)
PEAK_TOLERANCE = 0.02
NUM_IDENTIFIABLE = 17376                       # n_id of the 4QXYCZ rank-4 model (7.11)
NUM_DRIFT_PAIRS = 4                            # pair-mean steps reported at the stop of a capped fit
# (label, folder key, stem, circuits, shots per circuit, depth); folder keys: rehearsal (2300, 40), budget (3500, 40),
# depth64 (2300, 64)
FITS = [("d0", "rehearsal", "d0_T3_fz1", 2300, 430, 40), ("d1", "rehearsal", "d1_T3_fz1", 2300, 430, 40),
        ("d0 4x", "rehearsal", "d0_T3_m4x_fz1", 2300, 1720, 40), ("d0 5x", "rehearsal", "d0_T3_m5x_fz1", 2300, 2150, 40),
        ("d0 10x", "rehearsal", "d0_T3_m10x_fz1", 2300, 4300, 40), ("d0 10x N3500", "budget", "d0_T3_m10x_fz1", 3500, 2800, 40),
        ("d0", "depth64", "d0_T3_fz1", 2300, 430, 64), ("d1 (A)", "depth64", "d1_T3_fz1", 2300, 430, 64),
        ("d0 10x (new)", "depth64", "d0_T3_m10x_fz1", 2300, 4300, 64)]
DEPTH_COLOR = depth_stopping.DEPTH_RAMP
ONE_QUBIT_COLOR, CZ_COLOR = "#257de0", "#f47230"
INK, SECONDARY_INK, GRID, AXIS = budget.INK, budget.SECONDARY_INK, budget.GRID, budget.AXIS


def fit_results(directories, truth, masks):
    """Script 48's numbers for every available fit of FITS, with depth, label, stored trajectory, SPAM error ratio,
    Lambda / n_id and one standard error of the one-qubit ratio; returns (results, missing fits)."""
    truth_kraus = truth["kraus"]
    truth_spam = truth_start.empty_circuit_error(truth["state"], truth["povm"])
    results, missing = [], []
    for label, folder, stem, num_circuits, num_shots, max_length in FITS:
        result = budget.analyse_fit(directories, folder, stem, num_circuits, num_shots, truth_kraus, *masks, max_length=max_length)
        if result is None:
            missing.append(f"{directories[folder].name}/fits/{stem}")
            continue
        fit_path = directories[folder] / "fits" / f"{stem}.npz"
        arrays, summary = np.load(fit_path), json.loads(fit_path.with_suffix(".json").read_text())
        result.update(label=label, max_length=max_length, folder=folder,
                      trajectory=depth_stopping.trajectory_ratios(fit_path, truth_kraus),
                      spam_ratio=float(truth_start.empty_circuit_error(arrays["estimate_state"], arrays["estimate_povm"]) / truth_spam),
                      lambda_over_n_id=(summary["deviance_at_truth"] - summary["final_deviance"]) / NUM_IDENTIFIABLE)
        if folder != "rehearsal":
            result["stem"] = f"{folder} {stem}"       # keeps the depth-40 pair unique for add_statistical_errors
        results.append(result)
    budget.add_statistical_errors(results)
    return results, missing


def find(results, folder, stem_end):
    """The result of folder whose stem ends with stem_end, or None."""
    return next((result for result in results if result["folder"] == folder and result["stem"].endswith(stem_end)), None)


def replication_reading(results):
    """Reading A: the class of d1 at depth 64 against the depth-40 mean, by script 50's rule."""
    replicate = find(results, "depth64", "d1_T3_fz1")
    reference = [find(results, "rehearsal", "d0_T3_fz1"), find(results, "rehearsal", "d1_T3_fz1")]
    if replicate is None or None in reference:
        return "not fetched yet", None
    reference_error = np.mean([result["one_qubit_ratio_error"] for result in reference])
    difference = replicate["one_qubit_ratio"] - REFERENCE_MEAN_40
    difference_error = np.sqrt(replicate["one_qubit_ratio_error"] ** 2 + reference_error ** 2 / 2)
    if difference < -2 * difference_error:
        reading = "depth effect confirmed"
    elif difference > 2 * difference_error:
        reading = "contradicted"
    else:
        reading = "not confirmed"
    return reading, (difference, difference_error)


def ten_x_readings(results):
    """Readings of the 10x fit at depth 64: one-qubit (product form) and CZ-CZ (against depth 40 at about 1e7)."""
    fit = find(results, "depth64", "d0_T3_m10x_fz1")
    if fit is None:
        return "not fetched yet", "not fetched yet"
    lower, upper, lost = ONE_QUBIT_BANDS
    ratio = fit["one_qubit_ratio"]
    if ratio < lower:
        one_qubit = "better than combined"
    elif ratio <= upper:
        one_qubit = "shots and depth combine"
    elif ratio < lost:
        one_qubit = "depth gain shrinks with shots"
    else:
        one_qubit = "depth gain lost at 1e7"
    cz_lower, cz_upper = CZ_BANDS
    cz = "CZ worse at depth" if fit["cz_ratio"] < cz_lower else ("CZ better at depth" if fit["cz_ratio"] > cz_upper else "CZ unchanged by depth")
    return one_qubit, cz


def pair_mean_drift(series, num_pairs=NUM_DRIFT_PAIRS):
    """Drift of a zigzagging trajectory at its end: the last num_pairs steps between means of consecutive pairs of
    iterations (pairs counted back from the last iteration), and the movement left if those steps continue
    geometrically with the ratio of the last two [Inferred]; NaN if they do not shrink."""
    series = np.asarray(series)[len(series) % 2:]
    pair_means = series.reshape(-1, 2).mean(axis=1)
    steps = np.diff(pair_means)[-num_pairs:]
    factor = steps[-1] / steps[-2] if steps[-2] != 0 else np.nan
    remaining = steps[-1] * factor / (1 - factor) if 0 < factor < 1 else np.nan
    return steps, remaining


def resolution_against_depth(design_run_directory, num_shots=NUM_SHOTS):
    """Mean resolution u of the one-qubit and the CZ-CZ small eigenvalues for every evaluated design point
    (2300, L) at priors x1 and x2, each with its own prior's eigenvalues and LAN widths; {scale: {L: (one-qubit, CZ)}}."""
    resolution = {}
    for scale in ("x2", "x1"):
        for max_length in EVALUATED_DEPTHS:
            path = design_run_directory / "points" / f"N{NUM_CIRCUITS}_L{max_length}_{scale}.npz"
            if not path.exists():
                continue
            point = np.load(path)
            is_gate = point["small_eigenvalue_kinds"] == "gate"
            values = point["small_eigenvalue_values"][is_gate].reshape(-1, 3)
            widths = point["small_eigenvalue_lan_sigma_one_shot"][is_gate].reshape(-1, 3) / np.sqrt(num_shots)
            u = values / widths
            resolution.setdefault(scale, {})[max_length] = (float(u[ONE_QUBIT].mean()), float(u[CZ_GATE].mean()))
    return resolution


def peak_depth(by_depth, index):
    """Smallest depth whose resolution (index 0: one-qubit, 1: CZ-CZ) is within PEAK_TOLERANCE of the largest."""
    largest = max(values[index] for values in by_depth.values())
    return min(length for length, values in by_depth.items() if values[index] >= (1 - PEAK_TOLERANCE) * largest)


def information_reading(resolution):
    """Reading B at x2, with the peak depths of both gate classes."""
    by_depth = resolution.get("x2", {})
    if not all(length in by_depth for length in (96, 128)):
        return "not fetched yet", None
    peaks = (peak_depth(by_depth, 0), peak_depth(by_depth, 1))
    return ("CZ saturates first" if peaks[1] < peaks[0] else "no earlier CZ saturation"), peaks


def print_tables(results, missing, resolution, readings):
    """All tables and readings on stdout."""
    if missing:
        print(f"not fetched yet: {', '.join(missing)}\n")
    print("Fits at depth 40 and 64 (one standard error scaled from the depth-40 pair)")
    print(f"{'L':>3s} {'fit':14s} {'M':>8s} {'1Q ratio':>13s} {'1Q exc σ':>8s} {'CZ ratio':>8s} {'CZ exc σ':>8s} {'cov 1Q':>7s} "
          f"{'cov CZ':>7s} {'fit':>12s}")
    for result in sorted(results, key=lambda item: (item["max_length"], item["total_shots"])):
        print(f"{result['max_length']:3d} {result['label']:14s} {result['total_shots']:8.2e} "
              f"{result['one_qubit_ratio']:6.3f}±{result['one_qubit_ratio_error']:.3f} {result['one_qubit_excess_sigma']:8.2f} "
              f"{result['cz_ratio']:8.3f} {result['cz_excess_sigma']:8.2f} {100 * result['coverage_one_qubit_survival']:6.1f}% "
              f"{100 * result['coverage_cz_survival']:6.1f}% {result['fit_hours']:5.2f} h/{result['outer_iterations']:2d}"
              f"{'' if result['stopped_on_tolerance'] else '*'}")
    print("(*: stopped at the cap)\n")
    replication, difference = readings["A"]
    if difference is not None:
        print(f"A: d1 at depth 64 minus the depth-40 mean: {difference[0]:+.3f} ± {difference[1]:.3f}")
    print(f"reading A: {replication}")
    print(f"reading 10x, one-qubit: {readings['10x'][0]}   (product form 1.096; depth 40 at the same shots 1.164)")
    print(f"reading 10x, CZ-CZ: {readings['10x'][1]}   (depth 40 at about 1e7: {CZ_REFERENCE_1E7})\n")
    print(f"Mean resolution u at {NUM_SHOTS} shots per circuit (one-qubit, CZ-CZ), each point at its own prior")
    for scale, by_depth in resolution.items():
        print(f"  {scale}: " + "   ".join(f"L {length}: {values[0]:.2f}, {values[1]:.2f}" for length, values in sorted(by_depth.items())))
    information, peaks = readings["B"]
    if peaks is not None:
        print(f"peak depths at x2: one-qubit {peaks[0]}, CZ-CZ {peaks[1]}")
    print(f"reading B: {information}")


def print_post_hoc(results):
    """Post-hoc table: SPAM error ratio and Lambda / n_id of every fit, and the drift of the capped fits at their stop."""
    print("\nPost hoc: SPAM error ratio (estimate / truth) and Lambda / n_id")
    for result in sorted(results, key=lambda item: (item["max_length"], item["total_shots"])):
        print(f"  {result['max_length']:3d} {result['label']:14s} SPAM {result['spam_ratio']:.3f}   Lambda/n_id {result['lambda_over_n_id']:.3f}")
    print("Post hoc: drift at the stop of the capped fits (steps between means of consecutive pairs of iterations)")
    for result in results:
        if result["stopped_on_tolerance"] or result["trajectory"] is None:
            continue
        _, one_qubit, cz = result["trajectory"]
        for name, series in (("one-qubit", one_qubit), ("CZ-CZ", cz)):
            steps, remaining = pair_mean_drift(series)
            print(f"  {result['max_length']:3d} {result['label']:14s} {name:9s} last value {series[-1]:.4f}, pair steps "
                  f"{np.array2string(steps, precision=4, sign='+')}, geometric remainder {remaining:+.4f}")


def plot(results, resolution):
    """The four panels of the module docstring, saved to FIGURE_PATH."""
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.edgecolor": AXIS, "axes.grid": True, "axes.spines.top": False, "axes.spines.right": False,
                         "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK,
                         "legend.frameon": False, "legend.fontsize": 6.8, "lines.linewidth": 1.6})
    figure, axes = plt.subplots(2, 2, figsize=(9.5, 7.2), gridspec_kw=dict(wspace=0.28, hspace=0.45))
    (ratio_axis, cz_axis), (resolution_axis, trajectory_axis) = axes
    shots = np.geomspace(7e5, 1.4e7, 50)
    for max_length in (40, 64):
        color = DEPTH_COLOR[max_length]
        at_depth = [result for result in results if result["max_length"] == max_length]
        for result in at_depth:
            marker = "s" if result["design"] == 3500 else "o"
            ratio_axis.errorbar(result["total_shots"], result["one_qubit_ratio"], yerr=result["one_qubit_ratio_error"], color=color,
                                marker=marker, markersize=5, capsize=2.5, linestyle="none", markeredgecolor="white", zorder=4)
            cz_axis.plot(result["total_shots"], result["cz_ratio"], color=color, marker=marker, markersize=5.5, linestyle="none",
                         markeredgecolor="white", zorder=4)
        at_one_million = [result["one_qubit_ratio"] - 1 for result in at_depth if result["m"] == NUM_SHOTS]
        if at_one_million:
            excess = np.mean(at_one_million)
            total = NUM_CIRCUITS * NUM_SHOTS
            ratio_axis.plot(shots, 1 + excess * (shots / total) ** -SHOT_EXPONENT, color=color, lw=1.0, linestyle="--",
                            label=f"L_max {max_length}: (M/10⁶)^−0.40 through 10⁶")
        ratio_axis.plot([], [], color=color, marker="o", linestyle="none", label=f"L_max {max_length} fits")
    ratio_axis.plot(NUM_CIRCUITS * 4300, PRODUCT_PREDICTION, marker="*", markersize=13, markerfacecolor="none",
                    markeredgecolor=INK, markeredgewidth=0.9, linestyle="none", zorder=6,
                    label="pre-registered: L_max 64 at 10×")
    ratio_axis.plot([], [], color=SECONDARY_INK, marker="s", linestyle="none", label="square: 3500 circuits")
    cz_axis.axhspan(*CZ_BANDS, color=GRID, lw=0, zorder=0, label="'CZ unchanged by depth' at 10×")
    cz_axis.axhline(1.0, color=INK, lw=0.8)
    for max_length in (40, 64):
        cz_axis.plot([], [], color=DEPTH_COLOR[max_length], marker="o", linestyle="none", label=f"L_max {max_length}")
    for axis, title, label in ((ratio_axis, "(a) One-qubit mean ratio against total shots", "incoherent weight / truth"),
                               (cz_axis, "(b) CZ–CZ ratio against total shots", "incoherent weight / truth")):
        axis.set_xscale("log"); axis.set_xlabel("total shots M"); axis.set_ylabel(label); axis.set_title(title)
    ratio_axis.legend(loc="upper right"); cz_axis.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9))

    for scale, style in (("x2", "-"), ("x1", "--")):
        by_depth = resolution.get(scale, {})
        if not by_depth:
            continue
        lengths = sorted(by_depth)
        resolution_axis.plot(lengths, [by_depth[length][0] for length in lengths], color=ONE_QUBIT_COLOR, linestyle=style, marker="o",
                             markersize=3.5, label=f"one-qubit, prior {scale}")
        resolution_axis.plot(lengths, [by_depth[length][1] for length in lengths], color=CZ_COLOR, linestyle=style, marker="o",
                             markersize=3.5, label=f"CZ–CZ, prior {scale}")
    for depth in (28, 68):
        resolution_axis.axvline(depth, color=SECONDARY_INK, lw=0.7, linestyle=":")
    resolution_axis.plot([], [], color=SECONDARY_INK, lw=0.7, linestyle=":",
                         label="depth rule of 3.4 at x2: L* 28 (CZ–CZ alone), 68 (random sequence)")
    resolution_axis.set_xticks(EVALUATED_DEPTHS); resolution_axis.set_xlabel("maximum sequence length L_max (2300 circuits)")
    resolution_axis.set_ylabel("mean resolution u = μ/σ at 10⁶ shots")
    resolution_axis.set_title("(c) Information against depth (Fisher, no fit)")
    resolution_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

    shown_fits = [result for result in results if result["trajectory"] is not None and (
        (result["folder"] == "depth64" and result["stem"].endswith(("d1_T3_fz1", "d0_T3_m10x_fz1")))
        or (result["folder"] == "rehearsal" and result["stem"] == "d0_T3_m10x_fz1"))]
    for result in shown_fits:
        iterations, one_qubit, cz = result["trajectory"]
        style = ":" if result["max_length"] == 40 else ("-" if "m10x" in result["stem"] else "--")
        trajectory_axis.plot(iterations, one_qubit, color=ONE_QUBIT_COLOR, linestyle=style, marker="o", markersize=2.5)
        trajectory_axis.plot(iterations, cz, color=CZ_COLOR, linestyle=style, marker="o", markersize=2.5)
    trajectory_axis.plot([], [], color=ONE_QUBIT_COLOR, label="one-qubit mean")
    trajectory_axis.plot([], [], color=CZ_COLOR, label="CZ–CZ")
    trajectory_axis.plot([], [], color=SECONDARY_INK, linestyle="--", label="d1, 10⁶ (A)")
    trajectory_axis.plot([], [], color=SECONDARY_INK, linestyle="-", label="d0, 10× shots")
    trajectory_axis.plot([], [], color=SECONDARY_INK, linestyle=":", label="L_max 40, d0, 10×")
    trajectory_axis.axhline(1.0, color=INK, lw=0.8)
    trajectory_axis.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    trajectory_axis.set_xlabel("outer iteration"); trajectory_axis.set_ylabel("incoherent weight / truth")
    trajectory_axis.set_title("(d) Fits per iteration (L_max 64 unless marked)")
    trajectory_axis.legend(loc="upper right", ncol=2)

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=200, bbox_inches="tight")
    print(f"\nfigure: {FIGURE_PATH}")


def main():
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rehearsal-dir", type=Path, default=budget.DEFAULT_REHEARSAL_DIRECTORY)
    parser.add_argument("--budget-dir", type=Path, default=budget.DEFAULT_BUDGET_DIRECTORY)
    parser.add_argument("--depth64-dir", type=Path, default=depth_stopping.DEFAULT_DEPTH_DIRECTORIES[64])
    parser.add_argument("--design-run-dir", type=Path, default=budget.DEFAULT_DESIGN_RUN_DIRECTORY)
    arguments = parser.parse_args()
    directories = dict(rehearsal=arguments.rehearsal_dir, budget=arguments.budget_dir, depth64=arguments.depth64_dir,
                       design=arguments.design_run_dir)
    settings = json.loads((arguments.rehearsal_dir / "run.json").read_text())
    target_kraus = device_prior.target_gate_set(settings["gate_set"])["kraus"]
    truth = np.load(arguments.rehearsal_dir / "priors" / "x2.npz")
    masks = budget.survival_masks(target_kraus)

    results, missing = fit_results(directories, truth, masks)
    resolution = resolution_against_depth(arguments.design_run_dir)
    readings = {"A": replication_reading(results), "10x": ten_x_readings(results), "B": information_reading(resolution)}
    print_tables(results, missing, resolution, readings)
    print_post_hoc(results)
    plot(results, resolution)


if __name__ == "__main__":
    main()
