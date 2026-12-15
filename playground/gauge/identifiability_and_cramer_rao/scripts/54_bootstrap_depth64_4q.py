"""Analysis of the bootstrap at the new operating point: depth 64 at about 1e7 shots (FOUR_QUBIT_DEVICE.md 7.27).
Runs on the laptop in about two minutes, on replicates fetched from Baldur; no fit is run here.

The question. At (2300, 64) with 4300 shots per circuit (9.9e6 shots) the rehearsal fit d0_T3_m10x_fz1 puts the
survival entries of the PTMs (Pauli transfer matrices) off by one uniform shift per gate class (7.26):
    one-qubit gates  +0.495e-3 per survival entry (+1.22 sigma, more decay), incoherent weight 1.10 x the truth;
    CZ-CZ            -1.303e-3 per survival entry (-2.57 sigma, less decay), incoherent weight 0.906 x the truth.
Subtracting the true shift once per class restores the coverage of the survival entries (95.7 % and 94.1 %). On the
device there is no truth: does the parametric bootstrap at this operating point measure the two shifts from the data
alone? The replicates (script 35, mode bootstrap, launcher step boot64) are simulated from the estimate of
d0_T3_m10x_fz1 at 4300 shots per circuit and fitted exactly like it (perturbed-target start, T3, freeze 1, cap 20).

Quantities (survival entries: PTM entries where the target maps a Pauli to +- a Pauli; decay-signed error -s_i e_i with
s_i = +-1 the target entry, positive when the estimate decays more than its reference):
- actual shift of a class      mean decay-signed error of the estimate against the truth over the class's survival entries;
- bootstrap shift of a class   mean over replicates of the mean decay-signed error of the replicate against the estimate;
- share captured S             bootstrap shift / actual shift, per class. Also on the incoherent weight w = 1 - mu_1 as in
                               7.14 (script 46's gate_level_check), where the one-qubit actual excess is 0.483e-3;
- slope s                      line through (w of the estimate, bootstrap excess) of the eight one-qubit gates, as in 7.14.
                               The slope-aware correction divides the bootstrap shift by 1 + s (7.14) [Derived there];
- class correction             the bootstrap shift subtracted from every survival entry of its class (one number per
                               class; the other entries are not corrected, as 7.14 recommends). Its own noise, the
                               standard error of the class shift over replicates, is added in quadrature to the widths;
- bootstrap width              per element, the standard deviation of the replicates about their mean; reported per kind
                               of entry as sqrt(mean of SD^2 / sigma^2) (unbiased in the variance for any R >= 2);
- widths sigma                 the central van Trees widths at 4300 shots per circuit of script 52 (`widths_at`).

Pre-registered readings (written 2026-12-15, before any replicate exists):
R1 one-qubit share S1 (decay-signed shift of the survival entries):
     works   S1 >= 0.9;   partial   0.5 <= S1 < 0.9;   fails   S1 < 0.5.
   Expectation: partial, S1 about 0.6, the 1 + s = 0.59 +- 0.12 of 7.14 at (2300, 40) and 1e6 if the mechanism (the bias
   falls with the source's weight) carries over. Precision with R = 4: about +-0.06 from the replicates and about +-0.1
   from the single source's own noise [Inferred: the per-gate noise of 7.14, scaled by 1/sqrt(10) for the shots and by
   0.85 for the depth].
R2 CZ-CZ share S2:
     seen    S2 >= 0.5;   partly seen   0.25 <= S2 < 0.5;   not seen   S2 < 0.25 (including the wrong sign).
   Expectation: not seen (the bootstrap at 1e6 found -0.19 and +0.14e-3, 7.14), with low confidence: at 1e6 the CZ-CZ
   shift itself was not stable between datasets (0.97 and 0.87), at 1e7 it is (about 0.90). Precision about +-0.13.
R3 coverage of the survival entries after the class correction (plain; for the one-qubit gates also slope-aware),
   per class: usable >= 90 %. What the shares imply, from the source's own errors (one-qubit / CZ-CZ coverage):
     S = 0: 77.5 / 27.5 %;  0.25: 84.9 / 50.6 %;  0.5: 90.7 / 73.3 %;  0.6: 92.5 / 81.2 %;  0.75: 93.7 / 88.6 %;  1: 95.4 / 94.1 %.
   Expectation, from R1 and R2: one-qubit usable after the plain correction (about 92 %), CZ-CZ not (about 27 %).
R4 bootstrap widths against the actual scatter of the source's errors (rms z: 0.80 on the other entries; 0.97 and 1.06
   about the class shift on the one-qubit and CZ-CZ survival entries): the bootstrap widths in units of sigma within
   +-20 % of these. Expectation: within (7.14: median |replicate - estimate| / sigma / 0.674 = 0.93 on the unbiased elements).
Post hoc, not pre-registered: the slope s and the slope-aware share, the error generators after the correction, the
deviance and likelihood ratio of the replicates against the data's, the drift at the cap, the fit times.

Outputs: tables on stdout and figures/4q_bootstrap_depth64.png:
(a) bootstrap excess against actual excess of the incoherent weight, per gate;
(b) total Pauli decay -tr L per gate over the truth's: uncorrected, plain class correction, slope-aware (one-qubit);
(c) decay-signed errors of the survival entries in units of sigma, before and after the plain class correction;
(d) the replicates' mean one-qubit and CZ-CZ incoherent weight over the source's after every outer iteration, with the
    source's own trajectory over the truth's.

Usage:
    python 54_bootstrap_depth64_4q.py [--depth-dir ../data/rehearsal_4q/2026-12-10_N2300_L64] [--source d0_T3_m10x_fz1]
                                      [--design-run-dir ../data/design_4q/2026-12-03_provisional]
"""
import argparse
import importlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

bootstrap_check = importlib.import_module("46_bootstrap_check_4q")
accuracy = importlib.import_module("52_element_accuracy_4q")
rehearsal = bootstrap_check.rehearsal

STUDY_DIRECTORY = Path(__file__).resolve().parent.parent
DEFAULT_DEPTH_DIRECTORY = STUDY_DIRECTORY / "data" / "rehearsal_4q" / "2026-12-10_N2300_L64"
DEFAULT_DESIGN_RUN_DIRECTORY = STUDY_DIRECTORY / "data" / "design_4q" / "2026-12-03_provisional"
DEFAULT_SOURCE = "d0_T3_m10x_fz1"
FIGURE_PATH = STUDY_DIRECTORY / "figures" / "4q_bootstrap_depth64.png"
NUM_ONE_QUBIT_GATES = bootstrap_check.NUM_ONE_QUBIT_GATES
GATE_LABELS = bootstrap_check.GATE_LABELS
NUM_IDENTIFIABLE = 17376                         # n_id of (2300, 64) at the x2 prior (script 51)
DRIFT_WINDOW = 6                                 # last outer iterations over which the drift at the stop is measured
SMALLEST_USABLE_ONE_PLUS_SLOPE = 0.2             # below this the slope-aware correction is not applied
CLASS_NAMES = ("one-qubit survival", "CZ–CZ survival")

# Reference palette of the report figures (dataviz reference palette, light mode), as in scripts 46 and 52
INK, SECONDARY_INK, GRID, AXIS = bootstrap_check.INK, bootstrap_check.SECONDARY_INK, bootstrap_check.GRID, bootstrap_check.AXIS
BLUE, ORANGE, GREEN = bootstrap_check.BLUE, bootstrap_check.ORANGE, "#2a9d5c"


def class_shifts(source, signs, classes):
    """Per survival class: actual shift (estimate - truth), bootstrap shift (mean over replicates of replicate - estimate),
    its standard error over replicates (nan for R = 1), and the share captured. All as mean decay-signed errors."""
    replicate_errors = np.array([replicate["arrays"]["errors_from_source"] for replicate in source["replicates"]])
    num_replicates = len(replicate_errors)
    shifts = {}
    for name in CLASS_NAMES:
        mask = classes[name]
        per_replicate = np.mean(-signs[mask] * replicate_errors[:, mask], axis=1)
        actual = float(np.mean(-signs[mask] * source["arrays"]["errors"][mask]))
        bootstrap = float(per_replicate.mean())
        standard_error = float(per_replicate.std(ddof=1) / np.sqrt(num_replicates)) if num_replicates > 1 else float("nan")
        shifts[name] = dict(actual=actual, bootstrap=bootstrap, standard_error=standard_error, share=bootstrap / actual,
                            share_standard_error=standard_error / abs(actual), per_replicate=per_replicate)
    return shifts


def one_qubit_slope(gates):
    """Slope s and its standard error of the line bootstrap excess = a + s w(estimate) over the eight one-qubit gates
    (7.14, Figure 2a); 1 + s is the share the plain correction captures under that model."""
    weights = gates["estimate_weight"][:NUM_ONE_QUBIT_GATES]
    excess = gates["bootstrap_excess"][:NUM_ONE_QUBIT_GATES]
    coefficients, covariance = np.polyfit(weights, excess, 1, cov=True)
    return dict(slope=float(coefficients[0]), slope_standard_error=float(np.sqrt(covariance[0, 0])))


def corrected_errors(errors, signs, classes, shift_by_class):
    """Errors after subtracting one decay-signed shift per survival class (dict class name -> shift); others unchanged."""
    corrected = errors.copy()
    for name, shift in shift_by_class.items():
        mask = classes[name]
        corrected[mask] = errors[mask] + signs[mask] * shift
    return corrected


def coverage_by_class(errors, sigma, classes):
    """Share of the elements of each class with |error| <= 1.96 sigma."""
    return {name: float(np.mean(np.abs(errors[mask]) <= accuracy.Z_95 * sigma[mask])) for name, mask in classes.items()}


def bootstrap_widths(source, sigma, signs, classes):
    """Per kind of entry: the replicates' spread about their mean, sqrt(mean SD^2 / sigma^2), next to the actual scatter
    of the source's errors in units of sigma (rms z on the other entries; standard deviation about the class shift on
    the survival entries). nan for R = 1."""
    replicate_errors = np.array([replicate["arrays"]["errors_from_source"] for replicate in source["replicates"]])
    rows = {}
    for name, mask in classes.items():
        source_z = source["arrays"]["errors"][mask] / sigma[mask]
        actual_scatter = float(np.sqrt(np.mean(source_z ** 2))) if name == "all other" else float(np.std(-signs[mask] * source_z))
        if len(replicate_errors) > 1:
            variance_over_sigma_squared = replicate_errors[:, mask].var(axis=0, ddof=1) / sigma[mask] ** 2
            bootstrap_width = float(np.sqrt(variance_over_sigma_squared.mean()))
        else:
            bootstrap_width = float("nan")
        rows[name] = dict(bootstrap_width_over_sigma=bootstrap_width, actual_scatter_over_sigma=actual_scatter)
    return rows


def generator_ratios(truth_elements, errors_by_version, target_matrices):
    """Total Pauli decay -tr L and entanglement infidelity per gate over the truth's, for every version of the errors."""
    truth_matrices = accuracy.full_transfer_matrices(truth_elements)
    truth_generator = accuracy.error_generators(truth_matrices, target_matrices)
    ratios = {}
    for version, errors in errors_by_version.items():
        estimate_matrices = accuracy.full_transfer_matrices(truth_elements + errors)
        estimate_generator = accuracy.error_generators(estimate_matrices, target_matrices)
        summary = accuracy.generator_summary(truth_generator, estimate_generator, target_matrices, truth_matrices, estimate_matrices)
        ratios[version] = dict(decay_total=summary["decay_total_ratio"], infidelity=summary["infidelity_ratio"])
    return ratios


def weight_trajectories(source, truth_weight):
    """Mean one-qubit and CZ-CZ incoherent weight after every stored Kraus block: replicates over the source estimate's
    weight, the source over the truth's. Also the drift per outer iteration over the last DRIFT_WINDOW iterations."""
    estimate_weight = rehearsal.incoherent_weight_per_gate(source["arrays"]["estimate_kraus"])

    def trajectory(arrays, reference_weight):
        if "trajectory_kraus" not in arrays:
            return None
        ratios = np.array([rehearsal.incoherent_weight_per_gate(kraus) / reference_weight for kraus in arrays["trajectory_kraus"]])
        iterations = np.asarray(arrays["trajectory_kraus_outer_iteration"])
        one_qubit, two_qubit = ratios[:, :NUM_ONE_QUBIT_GATES].mean(axis=1), ratios[:, NUM_ONE_QUBIT_GATES]
        window = slice(-min(DRIFT_WINDOW, len(iterations)), None)
        drift = lambda series: float(np.polyfit(iterations[window], series[window], 1)[0]) if len(iterations) > 1 else float("nan")
        return dict(iterations=iterations, one_qubit=one_qubit, two_qubit=two_qubit, one_qubit_drift=drift(one_qubit), two_qubit_drift=drift(two_qubit))

    return dict(source=trajectory(source["arrays"], truth_weight),
                replicates=[trajectory(replicate["arrays"], estimate_weight) for replicate in source["replicates"]])


def readings(shifts, coverages):
    """The pre-registered readings R1-R3 of the module docstring (R4 is printed with its numbers)."""
    one_qubit_share, two_qubit_share = shifts["one-qubit survival"]["share"], shifts["CZ–CZ survival"]["share"]
    first = "works" if one_qubit_share >= 0.9 else "partial" if one_qubit_share >= 0.5 else "fails"
    second = "seen" if two_qubit_share >= 0.5 else "partly seen" if two_qubit_share >= 0.25 else "not seen"
    third = {name: "usable" if coverages["plain"][name] >= 0.9 else "not usable" for name in CLASS_NAMES}
    return dict(R1=first, R2=second, R3=third)


def analyse(depth_directory, source_name, design_run_directory):
    """Every quantity of the module docstring; returns a dict for print_tables and plot."""
    settings = json.loads((depth_directory / "run.json").read_text())
    target_kraus = accuracy.device_prior.target_gate_set(settings["gate_set"])["kraus"]
    truth = np.load(depth_directory / "priors" / "x2.npz")
    source = bootstrap_check.load_source_and_replicates(depth_directory, source_name)
    if source is None:
        raise SystemExit(f"no replicates of {source_name} in {depth_directory / 'fits' / 'bootstrap'}")
    selection = settings["selection"]
    design_point = np.load(design_run_directory / "points" / f"N{selection['N']}_L{selection['L_max']}_x2.npz")
    sigma = accuracy.widths_at(design_point, source["summary"]["num_shots"])[0]["central"]
    signs, classes = bootstrap_check.element_classes(target_kraus)
    gates = bootstrap_check.gate_level_check(source, truth["kraus"])
    shifts = class_shifts(source, signs, classes)
    slope = one_qubit_slope(gates) if gates["num_replicates"] >= 1 else None
    one_plus_slope = 1 + slope["slope"]

    plain_shifts = {name: shifts[name]["bootstrap"] for name in CLASS_NAMES}
    slope_shifts = dict(plain_shifts)
    if one_plus_slope >= SMALLEST_USABLE_ONE_PLUS_SLOPE:
        slope_shifts["one-qubit survival"] = shifts["one-qubit survival"]["bootstrap"] / one_plus_slope
    errors = source["arrays"]["errors"]
    errors_by_version = dict(uncorrected=errors, plain=corrected_errors(errors, signs, classes, plain_shifts),
                             slope_aware=corrected_errors(errors, signs, classes, slope_shifts))
    # the correction's own noise (standard error of the class shift) added in quadrature to the widths of its class
    corrected_sigma = sigma.copy()
    for name in CLASS_NAMES:
        if np.isfinite(shifts[name]["standard_error"]):
            corrected_sigma[classes[name]] = np.sqrt(sigma[classes[name]] ** 2 + shifts[name]["standard_error"] ** 2)
    coverages = {version: coverage_by_class(version_errors, sigma if version == "uncorrected" else corrected_sigma, classes)
                 for version, version_errors in errors_by_version.items()}
    target_matrices = np.asarray(accuracy.fisher_matrix_free.pauli_transfer_matrices(accuracy.jnp.asarray(target_kraus)))
    _, truth_elements, _ = accuracy.device_fit.gauge_fixed_elements((truth["kraus"], truth["povm"], truth["state"]), target_kraus)
    return dict(source=source, gates=gates, shifts=shifts, slope=slope, one_plus_slope=one_plus_slope,
                slope_applied=one_plus_slope >= SMALLEST_USABLE_ONE_PLUS_SLOPE, coverages=coverages,
                widths=bootstrap_widths(source, sigma, signs, classes),
                generators=generator_ratios(np.asarray(truth_elements), errors_by_version, target_matrices),
                trajectories=weight_trajectories(source, gates["truth_weight"]),
                readings=readings(shifts, coverages), errors_by_version=errors_by_version, sigma=sigma, corrected_sigma=corrected_sigma,
                signs=signs, classes=classes)


def print_tables(result):
    """All tables on stdout."""
    gates, shifts, source = result["gates"], result["shifts"], result["source"]
    print(f"=== {source['summary']['label']}: {gates['num_replicates']} replicates "
          f"({', '.join(str(replicate['summary']['replicate']) for replicate in source['replicates'])}) ===")
    print(f"{'gate':8s} {'w truth':>9s} {'w est':>9s} {'actual exc':>11s} {'boot exc':>10s} {'ratio':>6s} {'corrected':>9s}")
    for index, label in enumerate(GATE_LABELS):
        print(f"{label:8s} {gates['truth_weight'][index]:9.2e} {gates['estimate_weight'][index]:9.2e} {gates['actual_excess'][index]:11.2e} "
              f"{gates['bootstrap_excess'][index]:10.2e} {gates['uncorrected_ratio'][index]:6.3f} {gates['corrected_ratio'][index]:9.3f}")
    print(f"incoherent weight, one-qubit mean: actual excess {gates['one_qubit_actual_excess']:.3e}, bootstrap excess "
          f"{gates['one_qubit_bootstrap_excess']:.3e} +- {gates['one_qubit_bootstrap_excess_standard_error']:.1e}, share {gates['one_qubit_captured_share']:.2f}")

    print("\nclass shifts of the survival entries (mean decay-signed error, 1e-3):")
    for name in CLASS_NAMES:
        row = shifts[name]
        print(f"  {name:20s} actual {1e3 * row['actual']:+.3f}  bootstrap {1e3 * row['bootstrap']:+.3f} +- {1e3 * row['standard_error']:.3f}  "
              f"share {row['share']:.2f} +- {row['share_standard_error']:.2f}  per replicate {np.round(1e3 * row['per_replicate'], 3)}")
    slope = result["slope"]
    print(f"one-qubit slope s = {slope['slope']:+.2f} +- {slope['slope_standard_error']:.2f} (7.14: -0.41 +- 0.12); 1 + s = {result['one_plus_slope']:.2f}; "
          f"slope-aware one-qubit share {shifts['one-qubit survival']['share'] / result['one_plus_slope']:.2f}"
          + ("" if result["slope_applied"] else f" (not applied: 1 + s < {SMALLEST_USABLE_ONE_PLUS_SLOPE})"))

    print(f"\ncoverage within 1.96 sigma (central widths; corrected versions with the class shift's standard error in quadrature):")
    for version, coverage in result["coverages"].items():
        print(f"  {version:12s} " + "  ".join(f"{name} {100 * value:5.1f}%" for name, value in coverage.items()))

    print("\nbootstrap widths over sigma (sqrt of mean SD^2/sigma^2) against the actual scatter of the source's errors:")
    for name, row in result["widths"].items():
        print(f"  {name:20s} bootstrap {row['bootstrap_width_over_sigma']:.2f}   actual {row['actual_scatter_over_sigma']:.2f}   "
              f"ratio {row['bootstrap_width_over_sigma'] / row['actual_scatter_over_sigma']:.2f}")

    print("\nerror generators per gate, estimate / truth (" + ", ".join(GATE_LABELS) + "):")
    for version, ratios in result["generators"].items():
        print(f"  {version:12s} decay total {np.round(ratios['decay_total'], 3)}  one-qubit mean {ratios['decay_total'][:NUM_ONE_QUBIT_GATES].mean():.3f}")
        print(f"  {'':12s} infidelity  {np.round(ratios['infidelity'], 3)}")

    summaries = [replicate["summary"] for replicate in source["replicates"]]
    data_ratio = (source["summary"]["deviance_at_truth"] - source["summary"]["final_deviance"]) / NUM_IDENTIFIABLE
    replicate_ratios = [(summary["deviance_at_source"] - summary["final_deviance"]) / NUM_IDENTIFIABLE for summary in summaries]
    print(f"\ndeviance at the estimate: data {source['summary']['final_deviance']:.0f}; replicates "
          + ", ".join("%.0f" % summary["final_deviance"] for summary in summaries))
    print(f"likelihood ratio / n_id: data {data_ratio:.3f} (truth - estimate); replicates "
          + ", ".join("%.3f" % value for value in replicate_ratios) + " (source - replicate estimate)")
    print("replicate fits: " + ", ".join("%.2f h / %d it / %.1f GB%s" % (summary["fit_seconds"] / 3600, summary["num_outer_iterations"],
                                                                      summary["peak_memory_gigabytes"], "" if summary["stopped_on_tolerance"] else " (cap)")
                                         for summary in summaries)
          + f"; source {source['summary']['fit_seconds'] / 3600:.2f} h / {source['summary']['num_outer_iterations']} it")
    trajectories = result["trajectories"]
    if trajectories["source"] is not None:
        print(f"drift per outer iteration over the last {DRIFT_WINDOW}: source one-qubit {trajectories['source']['one_qubit_drift']:+.4f}, "
              f"CZ-CZ {trajectories['source']['two_qubit_drift']:+.4f} (over the truth)")
    for replicate, trajectory in zip(summaries, trajectories["replicates"]):
        if trajectory is not None:
            print(f"  replicate {replicate['replicate']}: one-qubit {trajectory['one_qubit_drift']:+.4f}, CZ-CZ {trajectory['two_qubit_drift']:+.4f} (over the source)")

    reading = result["readings"]
    print(f"\nREADINGS (pre-registered, module docstring): R1 one-qubit share {shifts['one-qubit survival']['share']:.2f} -> {reading['R1']}; "
          f"R2 CZ-CZ share {shifts['CZ–CZ survival']['share']:.2f} -> {reading['R2']}; "
          f"R3 plain-corrected coverage: " + ", ".join(f"{name} {100 * result['coverages']['plain'][name]:.1f}% {verdict}" for name, verdict in reading["R3"].items()))
    within = {name: abs(row["bootstrap_width_over_sigma"] / row["actual_scatter_over_sigma"] - 1) <= 0.2 for name, row in result["widths"].items()}
    print("R4 bootstrap widths within 20 % of the actual scatter: " + ", ".join(f"{name} {'yes' if ok else 'no'}" for name, ok in within.items()))


def plot(result):
    """The four panels of the module docstring, saved to FIGURE_PATH."""
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.edgecolor": AXIS, "axes.grid": True, "axes.spines.top": False, "axes.spines.right": False,
                         "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK,
                         "legend.frameon": False, "legend.fontsize": 6.5, "lines.linewidth": 1.6})
    figure, axes = plt.subplots(2, 2, figsize=(10, 7.4), gridspec_kw=dict(wspace=0.28, hspace=0.62))
    excess_axis, decay_axis, z_axis, trajectory_axis = axes.ravel()
    gates = result["gates"]

    for gate_slice, color, name in [(slice(0, NUM_ONE_QUBIT_GATES), BLUE, "one-qubit gates"), (slice(NUM_ONE_QUBIT_GATES, None), ORANGE, "CZ–CZ")]:
        excess_axis.plot(gates["actual_excess"][gate_slice] * 1e3, gates["bootstrap_excess"][gate_slice] * 1e3, linestyle="none", marker="o",
                         color=color, markeredgecolor="white", markeredgewidth=0.6, markersize=7, label=name)
    limit = 1.15 * max(np.abs(gates["actual_excess"]).max(), np.abs(gates["bootstrap_excess"]).max()) * 1e3
    excess_axis.plot([-limit, limit], [-limit, limit], color=INK, lw=0.9, label="bootstrap = actual")
    excess_axis.axhline(0, color=AXIS, lw=0.8)
    excess_axis.axvline(0, color=AXIS, lw=0.8)
    excess_axis.set_xlim(-limit, limit)
    excess_axis.set_ylim(-limit, limit)
    excess_axis.set_xlabel("actual excess of w per gate (10⁻³)")
    excess_axis.set_ylabel("bootstrap excess of w per gate (10⁻³)")
    excess_axis.set_title(f"(a) Does the bootstrap see the bias? (R = {gates['num_replicates']})")
    excess_axis.legend(loc="upper left")

    positions = np.arange(len(GATE_LABELS))
    versions = [("uncorrected", SECONDARY_INK, "o", "uncorrected"), ("plain", BLUE, "s", "plain class correction"),
                ("slope_aware", GREEN, "D", "slope-aware (one-qubit)")]
    for offset, (version, color, marker, label) in zip((-0.22, 0.0, 0.22), versions):
        decay_axis.plot(positions + offset, result["generators"][version]["decay_total"], linestyle="none", marker=marker, color=color,
                        markeredgecolor="white", markeredgewidth=0.6, markersize=6, label=label)
    decay_axis.axhline(1, color=INK, lw=0.9)
    decay_axis.set_xticks(positions, GATE_LABELS, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.5)
    decay_axis.grid(axis="x", visible=False)
    decay_axis.set_ylabel("total Pauli decay −tr L / truth")
    decay_axis.set_title("(b) Error generators per gate")
    decay_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3)

    bins = np.linspace(-7, 6, 66)
    for name, color in zip(CLASS_NAMES, (BLUE, ORANGE)):
        mask = result["classes"][name]
        signs = result["signs"][mask]
        before = -signs * result["errors_by_version"]["uncorrected"][mask] / result["sigma"][mask]
        after = -signs * result["errors_by_version"]["plain"][mask] / result["corrected_sigma"][mask]
        z_axis.hist(before, bins=bins, histtype="step", color=color, linestyle="--", lw=1.1, density=True, label=f"{name}, uncorrected")
        z_axis.hist(after, bins=bins, histtype="step", color=color, linestyle="-", lw=1.5, density=True, label=f"{name}, plain correction")
    for edge in (-accuracy.Z_95, accuracy.Z_95):
        z_axis.axvline(edge, color=INK, lw=0.8, linestyle=":")
    z_axis.set_xlabel("decay-signed error / σ (central van Trees width)")
    z_axis.set_ylabel("density")
    z_axis.set_title("(c) Survival entries before and after correction")
    z_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)

    trajectories = result["trajectories"]
    if trajectories["source"] is not None:
        source = trajectories["source"]
        trajectory_axis.plot(source["iterations"], source["one_qubit"], color=BLUE, lw=2.2, label="source / truth, one-qubit")
        trajectory_axis.plot(source["iterations"], source["two_qubit"], color=ORANGE, lw=2.2, label="source / truth, CZ–CZ")
    for index, trajectory in enumerate(trajectories["replicates"]):
        if trajectory is None:
            continue
        trajectory_axis.plot(trajectory["iterations"], trajectory["one_qubit"], color=BLUE, lw=0.9, linestyle="--",
                             label="replicates / source, one-qubit" if index == 0 else None)
        trajectory_axis.plot(trajectory["iterations"], trajectory["two_qubit"], color=ORANGE, lw=0.9, linestyle="--",
                             label="replicates / source, CZ–CZ" if index == 0 else None)
    trajectory_axis.axhline(1, color=INK, lw=0.9)
    trajectory_axis.set_xlabel("outer iteration")
    trajectory_axis.set_ylabel("incoherent weight / reference")
    trajectory_axis.set_title("(d) Incoherent weight along the fits")
    trajectory_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=200, bbox_inches="tight")
    print(f"\nfigure: {FIGURE_PATH}")


def main():
    """Parse the arguments, analyse, print and plot."""
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--depth-dir", type=Path, default=DEFAULT_DEPTH_DIRECTORY, help="rehearsal folder of (2300, 64)")
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="stem of the source fit in <depth-dir>/fits")
    parser.add_argument("--design-run-dir", type=Path, default=DEFAULT_DESIGN_RUN_DIRECTORY, help="design run with the x2 point of (2300, 64)")
    arguments = parser.parse_args()
    result = analyse(arguments.depth_dir, arguments.source, arguments.design_run_dir)
    print_tables(result)
    plot(result)


if __name__ == "__main__":
    main()
