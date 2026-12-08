"""Analysis of the bootstrap check of the one-qubit bias correction (FOUR_QUBIT_DEVICE.md 7.12).
Runs on the laptop in seconds, on replicates fetched from Baldur; no fit is run here.

The question. The rehearsal fits put about 1.42 times the truth's incoherent weight on the eight one-qubit gates
(7.5, 7.11). On the device there is no truth, so the plan (R6) is to measure this bias with the parametric bootstrap:
simulate replicate datasets from the estimate, fit them the same way, and take

    bootstrap bias  b* = mean over replicates of (replicate estimate) - (estimate),
    corrected estimate  theta_tilde = estimate - b* = 2 * estimate - mean(replicates)   (Efron and Tibshirani 1993, Sec. 10.6).

This only works if the bias at the estimate equals the bias at the truth. The check: replicates from the rehearsal fits
d0_T3_fz1 and d1_T3_fz1 (script 35, mode bootstrap), where the truth is known. Per gate it compares

    actual excess     w(estimate) - w(truth)           (what we want to remove)
    bootstrap excess  mean_r w(replicate r) - w(estimate)   (what the device bootstrap would measure)

with w = 1 - mu_1 the incoherent weight (gauge-invariant), and the corrected ratio w_tilde / w(truth),
w_tilde = 2 w(estimate) - mean_r w(replicate r). On the PTM elements it applies the same correction element by element
and compares the coverage of the pre-registered van Trees intervals before and after.

Pre-registered expectation (7.12): bootstrap excess on the one-qubit gates 2.0e-3 per gate (the actual excess); corrected
one-qubit ratio within 1.00 +- 0.10 for both sources ("works"); 0.5 to 0.9 of the excess captured ("partial"); below 0.5
("fails").

Widths of the corrected elements. The correction adds the noise of the replicate mean: with R replicates whose spread
around the source is about sigma, Var(corrected - truth) is about sigma^2 (1 + 1/R) [Derived here: the replicate noise
is independent of the noise of the estimate, given the estimate]. The corrected coverage therefore uses
sigma * sqrt(1 + 1/R).

Outputs: a table on stdout and figures/4q_bootstrap_check.png:
(a) bootstrap excess against actual excess, per gate and source;
(b) incoherent weight over the truth's per gate, before and after the correction;
(c) decay-signed errors of the one-qubit survival entries in units of the van Trees width, before and after.

Terms. Survival entries: PTM (Pauli transfer matrix) entries where the target maps a Pauli to +- a Pauli; decay-signed
error: -s_i e_i with s_i = +-1 the target entry (positive: the estimate decays more than the truth). Van Trees width:
the pre-registered width of every element (`element_van_trees_at_run` of the selected design's point in the design run,
at the x2 design prior), as in 7.11 and the notebook diagnostic_fits_4q.

Usage:
    python 46_bootstrap_check_4q.py [--rehearsal-dir ../data/rehearsal_4q/2026-12-03_provisional]
                                    [--design-run-dir ../data/design_4q/2026-12-03_provisional] [--sources d0_T3_fz1 d1_T3_fz1]
"""
import argparse
import importlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import device_prior

rehearsal = importlib.import_module("35_rehearsal_4q")

STUDY_DIRECTORY = Path(__file__).resolve().parent.parent
DEFAULT_REHEARSAL_DIRECTORY = STUDY_DIRECTORY / "data" / "rehearsal_4q" / "2026-12-03_provisional"
DEFAULT_DESIGN_RUN_DIRECTORY = STUDY_DIRECTORY / "data" / "design_4q" / "2026-12-03_provisional"
FIGURE_PATH = STUDY_DIRECTORY / "figures" / "4q_bootstrap_check.png"
DEFAULT_SOURCES = ("d0_T3_fz1", "d1_T3_fz1")
NUM_ONE_QUBIT_GATES = 8
GATE_LABELS = ["Rx QB1", "Rx QB2", "Rx QB4", "Rx QB5", "Ry QB1", "Ry QB2", "Ry QB4", "Ry QB5", "CZ–CZ"]
NORMAL_95 = 1.96

# Reference palette of the report figures (dataviz reference palette, light mode); markers carry identity as well
INK, SECONDARY_INK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
SOURCE_MARKERS = {"d0_T3_fz1": "o", "d1_T3_fz1": "s"}


def load_source_and_replicates(rehearsal_directory: Path, source: str):
    """The source fit (arrays and summary) and its fetched replicates (list of arrays and summaries, sorted by index).
    Returns None when the source has no replicates yet."""
    fits_directory = rehearsal_directory / "fits"
    source_arrays = dict(np.load(fits_directory / f"{source}.npz"))
    source_summary = json.loads((fits_directory / f"{source}.json").read_text())
    replicate_paths = sorted((fits_directory / "bootstrap").glob(f"{source}_r*.json"),
                             key=lambda path: int(path.stem.rsplit("_r", 1)[1]))
    replicates = [dict(arrays=dict(np.load(path.with_suffix(".npz"))), summary=json.loads(path.read_text()))
                  for path in replicate_paths if path.with_suffix(".npz").exists()]
    if not replicates:
        return None
    return dict(arrays=source_arrays, summary=source_summary, replicates=replicates)


def gate_level_check(source, truth_kraus):
    """Per gate: incoherent weights of truth, estimate and replicates; actual and bootstrap excess; corrected ratio.

    Returns a dict of arrays over the 9 gates, plus the one-qubit means and the standard error of the one-qubit mean
    bootstrap excess (spread of the replicates' one-qubit mean over sqrt(R); nan for R = 1)."""
    truth_weight = rehearsal.incoherent_weight_per_gate(truth_kraus)
    estimate_weight = rehearsal.incoherent_weight_per_gate(source["arrays"]["estimate_kraus"])
    replicate_weights = np.array([rehearsal.incoherent_weight_per_gate(replicate["arrays"]["estimate_kraus"]) for replicate in source["replicates"]])
    num_replicates = len(replicate_weights)
    actual_excess = estimate_weight - truth_weight
    bootstrap_excess = replicate_weights.mean(axis=0) - estimate_weight
    corrected_weight = estimate_weight - bootstrap_excess
    one_qubit_replicate_means = replicate_weights[:, :NUM_ONE_QUBIT_GATES].mean(axis=1)
    standard_error = one_qubit_replicate_means.std(ddof=1) / np.sqrt(num_replicates) if num_replicates > 1 else np.nan
    one_qubit = slice(0, NUM_ONE_QUBIT_GATES)
    return dict(truth_weight=truth_weight, estimate_weight=estimate_weight, replicate_weights=replicate_weights,
                actual_excess=actual_excess, bootstrap_excess=bootstrap_excess, corrected_weight=corrected_weight,
                uncorrected_ratio=estimate_weight / truth_weight, corrected_ratio=corrected_weight / truth_weight,
                one_qubit_actual_excess=actual_excess[one_qubit].mean(), one_qubit_bootstrap_excess=bootstrap_excess[one_qubit].mean(),
                one_qubit_bootstrap_excess_standard_error=standard_error,
                one_qubit_captured_share=bootstrap_excess[one_qubit].mean() / actual_excess[one_qubit].mean(),
                one_qubit_uncorrected_ratio=(estimate_weight / truth_weight)[one_qubit].mean(),
                one_qubit_corrected_ratio=(corrected_weight / truth_weight)[one_qubit].mean(), num_replicates=num_replicates)


def element_classes(target_kraus):
    """Masks over the gauge-fixed PTM elements: one-qubit survival entries, CZ–CZ survival entries, all others; and the
    survival sign s_i (`35_rehearsal_4q.survival_signs`)."""
    signs = rehearsal.survival_signs(target_kraus)
    num_gates = target_kraus.shape[0]
    gate_of_element = np.repeat(np.arange(num_gates), signs.size // num_gates)
    is_survival = signs != 0
    one_qubit_survival = is_survival & (gate_of_element < NUM_ONE_QUBIT_GATES)
    two_qubit_survival = is_survival & (gate_of_element >= NUM_ONE_QUBIT_GATES)
    return signs, {"one-qubit survival": one_qubit_survival, "CZ–CZ survival": two_qubit_survival, "all other": ~is_survival}


def element_level_check(source, van_trees_width, signs, classes):
    """Coverage of +-1.96 sigma and mean decay-signed z per class of elements, before and after the bias correction.

    Uncorrected error: estimate - truth (the source fit's "errors"). Bootstrap bias per element: mean over replicates of
    (replicate - estimate). Corrected error: uncorrected - bootstrap bias, judged against sigma sqrt(1 + 1/R) (module
    docstring). Also the median |replicate - estimate| / sigma over 0.6745, the calibration of the van Trees width in the
    replicates (as in the rehearsal table)."""
    uncorrected = source["arrays"]["errors"]
    replicate_errors = np.array([replicate["arrays"]["errors_from_source"] for replicate in source["replicates"]])
    num_replicates = len(replicate_errors)
    bootstrap_bias = replicate_errors.mean(axis=0)
    corrected = uncorrected - bootstrap_bias
    corrected_width = van_trees_width * np.sqrt(1 + 1 / num_replicates)
    rows = {}
    for name, mask in classes.items():
        row = dict(num_elements=int(mask.sum()),
                   coverage_uncorrected=float(np.mean(np.abs(uncorrected[mask]) <= NORMAL_95 * van_trees_width[mask])),
                   coverage_corrected=float(np.mean(np.abs(corrected[mask]) <= NORMAL_95 * corrected_width[mask])),
                   replicate_median_over_gaussian=float(np.median(np.abs(replicate_errors[:, mask]) / van_trees_width[mask]) / rehearsal.HALF_NORMAL_MEDIAN))
        if name != "all other":
            row.update(mean_decay_z_uncorrected=float(np.mean(-signs[mask] * uncorrected[mask] / van_trees_width[mask])),
                       mean_decay_z_corrected=float(np.mean(-signs[mask] * corrected[mask] / corrected_width[mask])),
                       mean_decay_z_bootstrap_bias=float(np.mean(-signs[mask] * bootstrap_bias[mask] / van_trees_width[mask])))
        rows[name] = row
    return dict(rows=rows, uncorrected=uncorrected, corrected=corrected, corrected_width=corrected_width)


def print_tables(checks):
    """Gate level, element level, deviance and timing, one block per source."""
    for source_name, check in checks.items():
        gates, elements, source = check["gates"], check["elements"], check["source"]
        print(f"\n=== {source_name}: {gates['num_replicates']} replicates ===")
        print(f"{'gate':8s} {'w truth':>9s} {'w est':>9s} {'actual exc':>11s} {'boot exc':>10s} {'ratio':>6s} {'corrected':>9s}")
        for index, label in enumerate(GATE_LABELS):
            print(f"{label:8s} {gates['truth_weight'][index]:9.2e} {gates['estimate_weight'][index]:9.2e} {gates['actual_excess'][index]:11.2e} "
                  f"{gates['bootstrap_excess'][index]:10.2e} {gates['uncorrected_ratio'][index]:6.3f} {gates['corrected_ratio'][index]:9.3f}")
        print(f"one-qubit mean: actual excess {gates['one_qubit_actual_excess']:.2e}, bootstrap excess {gates['one_qubit_bootstrap_excess']:.2e} "
              f"+- {gates['one_qubit_bootstrap_excess_standard_error']:.1e} (share captured {gates['one_qubit_captured_share']:.2f}); "
              f"ratio {gates['one_qubit_uncorrected_ratio']:.3f} -> {gates['one_qubit_corrected_ratio']:.3f} corrected")
        print(f"\n{'elements':20s} {'n':>7s} {'cov before':>10s} {'cov after':>9s} {'z before':>8s} {'z after':>8s} {'z of b*':>8s} {'repl. med/0.674':>15s}")
        for name, row in elements["rows"].items():
            print(f"{name:20s} {row['num_elements']:7d} {100 * row['coverage_uncorrected']:9.1f}% {100 * row['coverage_corrected']:8.1f}% "
                  f"{row.get('mean_decay_z_uncorrected', np.nan):8.2f} {row.get('mean_decay_z_corrected', np.nan):8.2f} "
                  f"{row.get('mean_decay_z_bootstrap_bias', np.nan):8.2f} {row['replicate_median_over_gaussian']:15.2f}")
        replicate_summaries = [replicate["summary"] for replicate in source["replicates"]]
        replicate_deviances = ", ".join("%.0f" % summary["final_deviance"] for summary in replicate_summaries)
        replicate_ratios = ", ".join("%.3f" % summary["likelihood_ratio_over_n_id"] for summary in replicate_summaries)
        replicate_times = ", ".join("%.2f h / %d it" % (summary["fit_seconds"] / 3600, summary["num_outer_iterations"]) for summary in replicate_summaries)
        print(f"\ndeviance at the estimate: data {source['summary']['final_deviance']:.0f}; replicates {replicate_deviances}")
        print(f"likelihood ratio / n_id: data {source['summary']['likelihood_ratio_over_n_id']:.3f} (truth - estimate); "
              f"replicates {replicate_ratios} (source - replicate estimate)")
        print(f"replicate fits: {replicate_times} (source fit {source['summary']['fit_seconds'] / 3600:.2f} h / "
              f"{source['summary']['num_outer_iterations']} it)")


def plot(checks):
    """The three panels of the module docstring."""
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.edgecolor": AXIS, "axes.grid": True, "axes.spines.top": False, "axes.spines.right": False,
                         "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK,
                         "legend.frameon": False, "legend.fontsize": 7, "lines.linewidth": 1.6})
    figure, (excess_axis, ratio_axis, z_axis) = plt.subplots(1, 3, figsize=(11, 3.3), gridspec_kw=dict(wspace=0.32))

    largest = 0.0
    for source_name, check in checks.items():
        gates = check["gates"]
        marker = SOURCE_MARKERS.get(source_name, "o")
        for gate_slice, color, name in [(slice(0, NUM_ONE_QUBIT_GATES), BLUE, "one-qubit gates"), (slice(NUM_ONE_QUBIT_GATES, None), ORANGE, "CZ–CZ")]:
            excess_axis.plot(gates["actual_excess"][gate_slice] * 1e3, gates["bootstrap_excess"][gate_slice] * 1e3, linestyle="none", marker=marker,
                             color=color, markeredgecolor="white", markeredgewidth=0.6, markersize=6, label=f"{name}, {source_name}")
        largest = max(largest, np.abs(gates["actual_excess"]).max(), np.abs(gates["bootstrap_excess"]).max())
    limit = 1.15 * largest * 1e3
    excess_axis.plot([-limit, limit], [-limit, limit], color=INK, lw=0.9, label="bootstrap = actual")
    excess_axis.axhline(0, color=AXIS, lw=0.8)
    excess_axis.axvline(0, color=AXIS, lw=0.8)
    excess_axis.set_xlim(-limit, limit)
    excess_axis.set_ylim(-limit, limit)
    excess_axis.set_xlabel("actual excess per gate (10⁻³)")
    excess_axis.set_ylabel("bootstrap excess per gate (10⁻³)")
    excess_axis.text(0.97, 0.04, "actual: w(estimate) − w(truth)\nbootstrap: mean w(replicates) − w(estimate)",
                     transform=excess_axis.transAxes, ha="right", va="bottom", fontsize=6.0, color=SECONDARY_INK)
    excess_axis.set_title("(a) Does the bootstrap see the bias?")
    excess_axis.legend(loc="upper left", fontsize=6.0)

    positions = np.arange(len(GATE_LABELS))
    offsets = np.linspace(-0.2, 0.2, 2 * len(checks))
    index = 0
    for source_name, check in checks.items():
        marker = SOURCE_MARKERS.get(source_name, "o")
        for key, color, name in [("uncorrected_ratio", SECONDARY_INK, "uncorrected"), ("corrected_ratio", BLUE, "bias-corrected")]:
            ratio_axis.plot(positions + offsets[index], check["gates"][key], linestyle="none", marker=marker, color=color,
                            markeredgecolor="white", markeredgewidth=0.6, markersize=6, label=f"{name}, {source_name}")
            index += 1
    ratio_axis.axhline(1, color=INK, lw=0.9)
    ratio_axis.set_xticks(positions, GATE_LABELS, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.5)
    ratio_axis.grid(axis="x", visible=False)
    ratio_axis.set_ylabel("incoherent weight / truth")
    ratio_axis.set_title("(b) Per gate, before and after correction")
    ratio_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=6.0)

    bins = np.linspace(-4, 9, 53)
    for source_name, check in checks.items():
        mask = check["classes"]["one-qubit survival"]
        signs = check["signs"][mask]
        elements = check["elements"]
        before = -signs * elements["uncorrected"][mask] / check["van_trees_width"][mask]
        after = -signs * elements["corrected"][mask] / elements["corrected_width"][mask]
        line_style = "-" if source_name == list(checks)[0] else "--"
        z_axis.hist(before, bins=bins, histtype="step", color=SECONDARY_INK, linestyle=line_style, lw=1.2, label=f"uncorrected, {source_name}")
        z_axis.hist(after, bins=bins, histtype="step", color=BLUE, linestyle=line_style, lw=1.4, label=f"bias-corrected, {source_name}")
    for edge in (-NORMAL_95, NORMAL_95):
        z_axis.axvline(edge, color=INK, lw=0.8, linestyle=":")
    z_axis.set_xlabel("decay-signed error / van Trees width")
    z_axis.set_ylabel("one-qubit survival entries")
    z_axis.set_title("(c) Error bars of the survival entries")
    z_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.0)

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=200, bbox_inches="tight")
    print(f"\nfigure: {FIGURE_PATH}")


def main():
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rehearsal-dir", type=Path, default=DEFAULT_REHEARSAL_DIRECTORY)
    parser.add_argument("--design-run-dir", type=Path, default=DEFAULT_DESIGN_RUN_DIRECTORY,
                        help="design run holding the pre-registered van Trees widths of the selected design")
    parser.add_argument("--sources", nargs="+", default=list(DEFAULT_SOURCES))
    arguments = parser.parse_args()
    settings = json.loads((arguments.rehearsal_dir / "run.json").read_text())
    target_kraus = device_prior.target_gate_set(settings["gate_set"])["kraus"]
    truth_kraus = np.load(arguments.rehearsal_dir / "priors" / "x2.npz")["kraus"]
    selection = settings["selection"]
    van_trees_width = np.load(arguments.design_run_dir / "points" / f"N{selection['N']}_L{selection['L_max']}_x2.npz")["element_van_trees_at_run"][0]
    signs, classes = element_classes(target_kraus)

    checks = {}
    for source_name in arguments.sources:
        source = load_source_and_replicates(arguments.rehearsal_dir, source_name)
        if source is None:
            print(f"{source_name}: no replicates fetched yet")
            continue
        checks[source_name] = dict(source=source, gates=gate_level_check(source, truth_kraus),
                                   elements=element_level_check(source, van_trees_width, signs, classes),
                                   classes=classes, signs=signs, van_trees_width=van_trees_width)
    if not checks:
        raise SystemExit("no replicates found in <rehearsal>/fits/bootstrap")
    print_tables(checks)
    plot(checks)


if __name__ == "__main__":
    main()
