"""Analysis of the two diagnostic fits for the systematic error of the one-qubit gates (FOUR_QUBIT_DEVICE.md 7.8).
Runs on the laptop in seconds, on fits fetched from Baldur; no fit is run here.

The question (7.8). The four-qubit rehearsal fits put about 1.42 times the truth's incoherent weight on the eight one-qubit
gates. Two causes fit that:
1. estimator bias: incoherent weight is a sum of squared norms, so zero-mean noise in the estimate adds to it;
2. optimizer or start: the fit stops at a point that is not the maximum of the likelihood.

The fits compared (all at the rehearsal design (2300, 40), x2 truth with noise seed 42, perturbed-target start, T3 rule,
freeze of 1 outer iteration):
- reference: d0_T3_fz1, d1_T3_fz1, sampled data at m = 430 shots per circuit;
- test 1, exact_T3_fz1: the truth's exact probabilities, m = 430 in the cost. Estimator bias predicts ratio 1.0;
- test 2, d0_T3_m4x_fz1: sampled data at m = 1720. Estimator bias predicts the extra decay to fall as 1/m, to a quarter
  (about 0.55e-3); a fall as 1/sqrt(m), i.e. the same number of standard deviations, points to the optimizer; no fall at
  all to a fixed systematic error (start or model).

The matched stopping point of test 1. The T3 rule stops a fit when one outer iteration removes less than 1e-3 of the
reducible cost R = f - f_0 (the part of the negative log-likelihood above its floor, in nats), or when the estimated
remaining decrease is below 1 nat. With exact data R goes to 0 at the truth, so the relative rule asks for ever smaller
steps and the exact fit converges further than a sampled fit would. That alone could remove an optimizer shift, and then
"no shift" would not tell the two causes apart. So the analysis also reads the incoherent weight at the outer iteration
where a sampled fit would have stopped: the first k (after the freeze) with

    R_{k-1} - R_k  <  1e-3 * (R_{k-1} + R_sampled),

where R_sampled is the reducible cost the reference fits ended with (D / 2, its sampling-noise floor). [Derived here:
for sampled data R is approximately R_sampled plus the exact-data R at the same point, since the sampled cost is the
exact one plus the noise term; so this is the relative rule a sampled fit applies at the same point.] The absolute rule
(1 nat) is the same with and without sampling noise, so the matched stop is the earlier of this iteration and the fit's
own stop.

Outputs: a table on stdout and figures/4q_diagnostic_fits.png (FOUR_QUBIT_DEVICE.md figure folder):
(a) incoherent weight estimate / truth per gate, all fits;
(b) mean one-qubit ratio after every outer iteration of the two diagnostic fits, with the matched stop of test 1;
(c) mean extra decay of the one-qubit survival entries against shots per circuit, with the 1/m, 1/sqrt(m) and constant
    continuations from m = 430.

Terms. Survival entries: PTM entries where the target maps a Pauli to +- a Pauli; their extra decay is the mean of
-s_i (estimate - truth) over them, s_i = +-1 the target entry (positive: the estimate decays more). PTM: Pauli transfer
matrix. T3: the optimizer settings of the refit test (device_fit.OPTIMIZER_SETTINGS).

Usage:
    python 45_diagnostic_fits_4q.py [--rehearsal-dir ../data/rehearsal_4q/2026-12-03_provisional]
"""
import argparse
import importlib
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

import device_fit
import device_prior

rehearsal = importlib.import_module("35_rehearsal_4q")

STUDY_DIRECTORY = Path(__file__).resolve().parent.parent
DEFAULT_REHEARSAL_DIRECTORY = STUDY_DIRECTORY / "data" / "rehearsal_4q" / "2026-12-03_provisional"
FIGURE_PATH = STUDY_DIRECTORY / "figures" / "4q_diagnostic_fits.png"
NUM_ONE_QUBIT_GATES = 8
GATE_LABELS = ["Rx QB1", "Rx QB2", "Rx QB4", "Rx QB5", "Ry QB1", "Ry QB2", "Ry QB4", "Ry QB5", "CZ–CZ"]

# Reference palette of the report figures (dataviz reference palette, light mode); markers carry identity as well
INK, SECONDARY_INK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
FITS = {   # file stem: (label, colour, marker, role)
    "d0_T3_fz1": ("sampled, m = 430, dataset 0", BLUE, "o", "reference"),
    "d1_T3_fz1": ("sampled, m = 430, dataset 1", BLUE, "s", "reference"),
    "exact_T3_fz1": ("test 1: exact probabilities", ORANGE, "D", "exact"),
    "d0_T3_m4x_fz1": ("test 2: sampled, m = 1720", AQUA, "^", "shots"),
}


def load_fit(rehearsal_directory: Path, stem: str, truth_kraus, target_kraus):
    """Arrays and summary of one fit, with the "systematic" block recomputed when the JSON predates it.
    Returns None when the fit has not been fetched yet."""
    npz_path = rehearsal_directory / "fits" / f"{stem}.npz"
    json_path = npz_path.with_suffix(".json")
    if not (npz_path.exists() and json_path.exists()):
        return None
    arrays = dict(np.load(npz_path))
    summary = json.loads(json_path.read_text())
    if "systematic" not in summary:
        summary["systematic"] = rehearsal.systematic_error_summary(arrays["estimate_kraus"], truth_kraus, arrays["errors"], target_kraus)
    return dict(arrays=arrays, summary=summary)


def reducible_cost_per_outer_iteration(arrays):
    """Reducible cost R = D / 2 at the end of every outer iteration (the last block of each), in nats.
    Returns (outer iteration indices, R)."""
    outer = arrays["block_outer_iteration"]
    deviance = arrays["block_deviance"]
    indices = np.unique(outer)
    return indices, np.array([deviance[outer == index][-1] / 2 for index in indices])


def matched_stopping_iteration(exact_arrays, sampled_reducible_cost, freeze_outer, relative_precision=1e-3):
    """Outer iteration at which the exact-data fit would have stopped under the relative rule of a sampled fit (module
    docstring), or None if it never would have before its own stop.

    Args:
        exact_arrays: npz arrays of the exact fit.
        sampled_reducible_cost: R_sampled, the reducible cost at the end of the reference sampled fits (nats).
        freeze_outer: outer iterations with the stopping rules suspended.
        relative_precision: the T3 relative precision.
    """
    indices, reducible = reducible_cost_per_outer_iteration(exact_arrays)
    for position in range(1, len(indices)):
        if indices[position] < freeze_outer:
            continue
        decrease = reducible[position - 1] - reducible[position]
        if decrease < relative_precision * (reducible[position - 1] + sampled_reducible_cost):
            return int(indices[position])
    return None


def one_qubit_ratio_per_outer_iteration(arrays, truth_kraus):
    """Mean incoherent weight ratio (estimate / truth) over the one-qubit gates after every Kraus block.
    Returns (outer iteration indices, ratios), or None if the fit did not store its Kraus trajectory."""
    if "trajectory_kraus" not in arrays:
        return None
    truth_weight = rehearsal.incoherent_weight_per_gate(truth_kraus)[:NUM_ONE_QUBIT_GATES]
    ratios = np.array([np.mean(rehearsal.incoherent_weight_per_gate(kraus)[:NUM_ONE_QUBIT_GATES] / truth_weight)
                       for kraus in arrays["trajectory_kraus"]])
    return arrays["trajectory_kraus_outer_iteration"], ratios


def print_table(fits):
    """One row per fit: shots, data, stopping, likelihood ratio and the two measures of the systematic error."""
    print(f"{'fit':<16}{'m':>6}{'outer':>7}{'hours':>7}{'stopped on':>12}{'Lambda/n_id':>13}{'1Q ratio':>10}"
          f"{'1Q extra decay':>16}{'CZ ratio':>10}")
    for stem, fit in fits.items():
        summary = fit["summary"]
        systematic = summary["systematic"]
        reason = summary.get("convergence_reason", "").lower()
        stopped_on = "cap" if "no convergence" in reason else ("relative" if "relative" in reason else "absolute")
        ratio_over_n_id = summary.get("likelihood_ratio_over_n_id")
        print(f"{stem:<16}{summary['num_shots']:>6}{summary['num_outer_iterations']:>7}{summary['fit_seconds'] / 3600:>7.2f}"
              f"{stopped_on:>12}{ratio_over_n_id if ratio_over_n_id is not None else float('nan'):>13.3f}"
              f"{systematic['one_qubit_mean_incoherent_weight_ratio']:>10.3f}{systematic['one_qubit_mean_extra_survival_decay']:>16.2e}"
              f"{systematic['two_qubit_incoherent_weight_ratio'][0]:>10.3f}")


def main():
    plt.switch_backend("Agg")            # file output only; importing this module (notebooks) keeps the backend
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rehearsal-dir", type=Path, default=DEFAULT_REHEARSAL_DIRECTORY)
    arguments = parser.parse_args()
    settings = json.loads((arguments.rehearsal_dir / "run.json").read_text())
    target_kraus = device_prior.target_gate_set(settings["gate_set"])["kraus"]
    truth_kraus = np.load(arguments.rehearsal_dir / "priors" / "x2.npz")["kraus"]

    fits = {stem: fit for stem in FITS if (fit := load_fit(arguments.rehearsal_dir, stem, truth_kraus, target_kraus)) is not None}
    missing = [stem for stem in FITS if stem not in fits]
    references = [fits[stem] for stem in fits if FITS[stem][3] == "reference"]
    if not references:
        raise SystemExit("the reference fits d0_T3_fz1 and d1_T3_fz1 are needed")
    print_table(fits)
    if missing:
        print(f"\nnot fetched yet: {', '.join(missing)}")

    reference_decay = np.mean([fit["summary"]["systematic"]["one_qubit_mean_extra_survival_decay"] for fit in references])
    reference_ratio = np.mean([fit["summary"]["systematic"]["one_qubit_mean_incoherent_weight_ratio"] for fit in references])
    reference_shots = references[0]["summary"]["num_shots"]
    sampled_reducible_cost = np.mean([fit["summary"]["final_deviance"] / 2 for fit in references])
    print(f"\nreference (mean of the sampled fits at m = {reference_shots}): one-qubit ratio {reference_ratio:.3f}, extra decay "
          f"{reference_decay:.2e}, final reducible cost R_sampled = {sampled_reducible_cost:.0f} nats")

    matched = None
    if "exact_T3_fz1" in fits:
        exact = fits["exact_T3_fz1"]
        matched = matched_stopping_iteration(exact["arrays"], sampled_reducible_cost, exact["summary"]["freeze_outer"])
        trajectory = one_qubit_ratio_per_outer_iteration(exact["arrays"], truth_kraus)
        print("\ntest 1, exact probabilities (estimator bias predicts ratio 1.0 and extra decay 0):")
        print(f"  at its own stop (outer iteration {exact['summary']['num_outer_iterations'] - 1}): ratio "
              f"{exact['summary']['systematic']['one_qubit_mean_incoherent_weight_ratio']:.3f}, extra decay "
              f"{exact['summary']['systematic']['one_qubit_mean_extra_survival_decay']:.2e}")
        if matched is not None and trajectory is not None:
            ratio_at_matched = trajectory[1][trajectory[0] == matched][-1]
            print(f"  at the matched stop of a sampled fit (outer iteration {matched}): ratio {ratio_at_matched:.3f}")
        elif trajectory is not None:
            print("  a sampled fit's relative rule would not have stopped it earlier than its own stop")
    if "d0_T3_m4x_fz1" in fits:
        shots = fits["d0_T3_m4x_fz1"]
        factor = shots["summary"]["num_shots"] / reference_shots
        decay = shots["summary"]["systematic"]["one_qubit_mean_extra_survival_decay"]
        print(f"\ntest 2, {factor:g} times the shots: extra decay {decay:.2e}; ratio to the reference {decay / reference_decay:.2f} "
              f"(1/m, estimator bias: {1 / factor:.2f}; 1/sqrt(m), optimizer: {1 / np.sqrt(factor):.2f}; constant: 1.00); "
              f"one-qubit incoherent weight ratio {shots['summary']['systematic']['one_qubit_mean_incoherent_weight_ratio']:.3f}")

    plot(fits, truth_kraus, reference_shots, reference_decay, reference_ratio, matched)


def plot(fits, truth_kraus, reference_shots, reference_decay, reference_ratio, matched):
    """The three panels of the module docstring; panels without data say so."""
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.edgecolor": AXIS, "axes.grid": True, "axes.spines.top": False, "axes.spines.right": False,
                         "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK,
                         "legend.frameon": False, "legend.fontsize": 7, "lines.linewidth": 1.6})
    figure, (gate_axis, iteration_axis, shots_axis) = plt.subplots(1, 3, figsize=(11, 3.2), gridspec_kw=dict(wspace=0.32))

    positions = np.arange(len(GATE_LABELS))
    offsets = np.linspace(-0.27, 0.27, len(FITS))
    for offset, (stem, (label, color, marker, _)) in zip(offsets, FITS.items()):
        if stem in fits:
            gate_axis.plot(positions + offset, fits[stem]["summary"]["systematic"]["incoherent_weight_ratio"], linestyle="none",
                           marker=marker, color=color, markeredgecolor="white", markeredgewidth=0.6, markersize=6, label=label)
    gate_axis.axhline(1, color=INK, lw=0.9)
    gate_axis.set_xticks(positions, GATE_LABELS, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.5)
    gate_axis.grid(axis="x", visible=False)
    gate_axis.set_ylabel("incoherent weight, estimate / truth")
    gate_axis.set_title("(a) Incoherent error per gate")

    has_trajectory = False
    for stem in ("exact_T3_fz1", "d0_T3_m4x_fz1"):
        trajectory = one_qubit_ratio_per_outer_iteration(fits[stem]["arrays"], truth_kraus) if stem in fits else None
        if trajectory is None:
            continue
        has_trajectory = True
        label, color, marker, _ = FITS[stem]
        iteration_axis.plot(trajectory[0], trajectory[1], color=color, marker=marker, markersize=5, markeredgecolor="white",
                            markeredgewidth=0.6, label=label)
    iteration_axis.axhline(1, color=INK, lw=0.9)
    iteration_axis.axhline(reference_ratio, color=BLUE, lw=1.0, linestyle="--", label=f"sampled fits at their stop ({reference_ratio:.2f})")
    if matched is not None:
        iteration_axis.axvline(matched, color=SECONDARY_INK, lw=0.9, linestyle=":", label="test 1: matched stop of a sampled fit")
    if not has_trajectory:
        iteration_axis.text(0.5, 0.5, "diagnostic fits not fetched yet", transform=iteration_axis.transAxes, ha="center", color=SECONDARY_INK)
    iteration_axis.set_xlabel("outer iteration (after its Kraus block)")
    iteration_axis.set_ylabel("one-qubit incoherent weight, estimate / truth")
    iteration_axis.set_title("(b) Along the optimization")
    iteration_axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    iteration_axis.legend(loc="center right", fontsize=6.3)

    shot_grid = np.array([reference_shots, 4 * reference_shots])
    for exponent, style, name in [(1.0, "-", "∝ 1/m (estimator bias)"), (0.5, "--", "∝ 1/√m (optimizer)"), (0.0, ":", "constant (start or model)")]:
        shots_axis.plot(shot_grid, reference_decay * (shot_grid / reference_shots) ** -exponent, color=SECONDARY_INK, linestyle=style, lw=1.0, label=name)
    for stem in ("d0_T3_fz1", "d1_T3_fz1", "d0_T3_m4x_fz1"):
        if stem in fits:
            label, color, marker, _ = FITS[stem]
            shots_axis.plot(fits[stem]["summary"]["num_shots"], fits[stem]["summary"]["systematic"]["one_qubit_mean_extra_survival_decay"],
                            linestyle="none", marker=marker, color=color, markeredgecolor="white", markeredgewidth=0.6, markersize=7)
    if "exact_T3_fz1" in fits:
        exact_decay = fits["exact_T3_fz1"]["summary"]["systematic"]["one_qubit_mean_extra_survival_decay"]
        shots_axis.plot([], [], linestyle="none", label=f"test 1 (m → ∞): {exact_decay:.2e}")   # legend entry only
    shots_axis.set_xscale("log")
    plotted_decays = [fits[stem]["summary"]["systematic"]["one_qubit_mean_extra_survival_decay"] for stem in ("d0_T3_fz1", "d1_T3_fz1", "d0_T3_m4x_fz1") if stem in fits]
    if min(plotted_decays) > 0:
        shots_axis.set_yscale("log")     # slopes of the three continuations read directly; a negative decay needs linear
    else:
        shots_axis.axhline(0, color=INK, lw=0.9)
    shots_axis.set_xticks(shot_grid, [str(value) for value in shot_grid])
    shots_axis.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    shots_axis.set_xlim(shot_grid[0] / 1.25, shot_grid[1] * 1.25)
    shots_axis.set_xlabel("shots per circuit m")
    shots_axis.set_ylabel("one-qubit extra survival decay")
    shots_axis.set_title("(c) Scaling with the shots")
    shots_axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=6.3, title="from m = 430", title_fontsize=6.3)

    handles, labels = gate_axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, fontsize=6.8, bbox_to_anchor=(0.45, 1.08))
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=200, bbox_inches="tight")
    print(f"\nfigure: {FIGURE_PATH}")


if __name__ == "__main__":
    main()
