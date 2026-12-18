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

Post hoc, added 2026-12-16 after R4 failed (FOUR_QUBIT_DEVICE 7.28): noise and systematic parts of the errors.
- Scatter of the source's survival entries about finer means: per gate, and per gate and qubit support of the Pauli.
- Split of every class's error variance (survival entries about their per-gate mean, decay-signed; others raw; units of
  sigma) into a systematic part, cov(z_source, z_independent) with independent fits of the same truth on other circuits
  at about 1e7 shots (INDEPENDENT_FITS; the part both fits share), and a noise part, var(z_source) - cov. For pure noise
  the covariance is zero. Assumes the systematic part is the same in both fits [Inferred: it fell with depth, 7.24].
- Bootstrap widths split the same way: within gate (about each replicate's per-gate mean) and the per-gate shift part.
- Per-gate shift of the survival entries, actual against bootstrap, and the replicate-to-replicate spread of a gate's shift.
- Coverage if the bootstrap widths were the error bars (class-pooled bootstrap width, after the plain class correction).
- Root mean square error before and after subtracting the per-element bootstrap bias (the "basic" interval's centre).
Second figure figures/4q_bootstrap_depth64_noise.png: (a) the variance split per class next to the bootstrap width;
(b) coverage by kind of error bar.

Post hoc, added 2026-12-16 (FOUR_QUBIT_DEVICE 7.28): the reported quantities and four error-bar recipes.
- Per gate: entanglement infidelity 1 - tr(R_t^T R)/d^2 (for Clifford targets a function of the survival entries only)
  and total Pauli decay -tr L, for the truth, the estimate and the plain class correction.
- Recipes, each a centre and a width, scored by z = (centre - truth) / width:
    SD               estimate, bootstrap standard deviation (about the replicates' mean);
    RMSE             estimate, bootstrap root-mean-square deviation about the estimate, sqrt(mean (q* - q_hat)^2): the
                     bootstrap estimate of the mean squared error, variance plus bias squared;
    corrected RMSE   plain class correction, the same RMSE;
    pooled RMSE      estimate, RMSE relative to q_hat pooled over the eight one-qubit gates (CZ-CZ: its own RMSE).
- Pauli decay rates gamma_P: median relative error per gate, and per gate the share of rates within 1.96 widths with
  the relative SD or RMSE pooled over that gate's 255 rates and the replicates.
- Error generator by part (coherent = antisymmetric, incoherent off-diagonal = symmetric without the diagonal): rms
  error against the replicates' rms deviation about the estimate.
- Element coverage with class-pooled SD and RMSE widths, before and after the plain class correction.
Third figure figures/4q_bootstrap_depth64_fidelity.png: (a) infidelity per gate over the truth's with 1.96-width error
bars; (b) z per gate for the four recipes.

Post hoc, added 2026-12-17 (FOUR_QUBIT_DEVICE 7.28): is the per-gate pattern the gates' or the design draw's?
- Per-gate infidelity ratio at about 1e7 in the source and in INDEPENDENT_FITS, against each gate's number of occurrences
  in that fit's circuits (N, L_max, design seed of its run.json); the replicates' per-gate shift against the counts.
- The small Choi eigenvalues of truth and estimate per gate (where in the spectrum the decay excess sits).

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
NOISE_FIGURE_PATH = STUDY_DIRECTORY / "figures" / "4q_bootstrap_depth64_noise.png"
FIDELITY_FIGURE_PATH = STUDY_DIRECTORY / "figures" / "4q_bootstrap_depth64_fidelity.png"
PTM_DIMENSION = 256                              # Pauli transfer matrices are 256 x 256 at four qubits
RECIPES = ("SD", "RMSE", "corrected RMSE", "pooled RMSE")
# Independent fits of the same truth at about 1e7 shots on other circuits (post hoc split into noise and systematic parts)
INDEPENDENT_FITS = {
    "(2300, 40), 4300 shots": STUDY_DIRECTORY / "data" / "rehearsal_4q" / "2026-12-03_provisional" / "fits" / "d0_T3_m10x_fz1.npz",
    "(3500, 40), 2800 shots": STUDY_DIRECTORY / "data" / "rehearsal_4q" / "2026-12-09_N3500_L40" / "fits" / "d0_T3_m10x_fz1.npz",
}
NUM_QUBITS = 4
NUM_GATES = 9
SPLIT_CLASS_NAMES = ("one-qubit survival", "CZ–CZ survival", "all other")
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
                signs=signs, classes=classes, truth_elements=np.asarray(truth_elements), target_matrices=target_matrices)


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


def survival_layout(signs):
    """For every survival element, in the order of np.flatnonzero(signs): its index, gate, and the support of its row Pauli
    (0/1 per qubit, from the base-4 digits of the Pauli index with I = 0) as an array and as an integer code 1..15."""
    survival_indices = np.flatnonzero(signs != 0)
    elements_per_gate = signs.size // NUM_GATES
    gate_of_element = survival_indices // elements_per_gate
    row_pauli = (survival_indices % elements_per_gate) // 4 ** NUM_QUBITS + 1
    support = np.array([[(row // 4 ** (NUM_QUBITS - 1 - qubit)) % 4 != 0 for qubit in range(NUM_QUBITS)] for row in row_pauli], dtype=float)
    return survival_indices, gate_of_element, support, (support @ 2 ** np.arange(NUM_QUBITS)).astype(int)


def remove_per_gate_mean(values, gate_of_element):
    """values (..., survival elements) minus, per gate, their mean over that gate's survival elements."""
    centred = values.copy()
    for gate in range(NUM_GATES):
        in_gate = gate_of_element == gate
        centred[..., in_gate] -= values[..., in_gate].mean(axis=-1, keepdims=True)
    return centred


def residual_scatter(values, groups):
    """sqrt(residual sum of squares / (n - parameters)) of a least-squares fit within every (mask, design matrix) group."""
    residual_sum_of_squares, num_parameters, num_values = 0.0, 0, 0
    for mask, design_matrix in groups:
        coefficients, *_ = np.linalg.lstsq(design_matrix, values[mask], rcond=None)
        residual_sum_of_squares += float(np.sum((values[mask] - design_matrix @ coefficients) ** 2))
        num_parameters += design_matrix.shape[1]
        num_values += int(mask.sum())
    return float(np.sqrt(residual_sum_of_squares / (num_values - num_parameters)))


def noise_and_systematic(result):
    """The post hoc quantities of the module docstring (added 2026-12-16); returns a dict for printing and plotting."""
    signs, sigma, classes = result["signs"], result["sigma"], result["classes"]
    source_errors = result["source"]["arrays"]["errors"]
    replicate_errors = np.array([replicate["arrays"]["errors_from_source"] for replicate in result["source"]["replicates"]])
    survival_indices, gate_of_element, support, support_code = survival_layout(signs)
    survival_sigma = sigma[survival_indices]
    one_qubit_gates = gate_of_element < NUM_ONE_QUBIT_GATES

    def class_vectors(errors):
        """Errors / sigma per class: survival entries decay-signed and about their per-gate mean, the others raw."""
        decay_signed = -signs[survival_indices] * errors[..., survival_indices] / survival_sigma
        centred = remove_per_gate_mean(decay_signed, gate_of_element)
        other = classes["all other"]
        return {"one-qubit survival": centred[..., one_qubit_gates], "CZ–CZ survival": centred[..., ~one_qubit_gates],
                "all other": errors[..., other] / sigma[other]}

    # scatter of the source's decay-signed survival z about finer and finer means
    source_decay_signed = -signs[survival_indices] * source_errors[survival_indices] / survival_sigma
    finer_means = {}
    for name, gates_in_class in (("one-qubit survival", range(NUM_ONE_QUBIT_GATES)), ("CZ–CZ survival", [NUM_GATES - 1])):
        in_class = np.isin(gate_of_element, list(gates_in_class))
        per_gate = [(gate_of_element == gate, np.ones(((gate_of_element == gate).sum(), 1))) for gate in gates_in_class]
        per_support = [(gate_of_element == gate, np.eye(15)[support_code[gate_of_element == gate] - 1]) for gate in gates_in_class]
        per_qubit = [(gate_of_element == gate, support[gate_of_element == gate]) for gate in gates_in_class]
        finer_means[name] = {"class": residual_scatter(source_decay_signed, [(in_class, np.ones((in_class.sum(), 1)))]),
                             "gate": residual_scatter(source_decay_signed, per_gate),
                             "gate and qubit (4 per gate)": residual_scatter(source_decay_signed, per_qubit),
                             "gate and support (15 per gate)": residual_scatter(source_decay_signed, per_support)}

    # variance split against independent fits, and the bootstrap widths split the same way
    source_vectors, replicate_vectors = class_vectors(source_errors), class_vectors(replicate_errors)
    replicate_total = {name: np.sqrt((replicate_errors[:, classes[name]].var(axis=0, ddof=1) / sigma[classes[name]] ** 2).mean())
                       for name in SPLIT_CLASS_NAMES}
    split = {name: dict(total=float(np.sqrt(source_vectors[name].var())), systematic=[], noise=[],
                        bootstrap_within=float(np.sqrt(replicate_vectors[name].var(axis=0, ddof=1).mean())),
                        bootstrap_total=float(replicate_total[name])) for name in SPLIT_CLASS_NAMES}
    independent_used = []
    for label, path in INDEPENDENT_FITS.items():
        if not path.exists():
            continue
        independent_used.append(label)
        independent_vectors = class_vectors(np.load(path)["errors"])
        for name in SPLIT_CLASS_NAMES:
            covariance = float(np.cov(source_vectors[name], independent_vectors[name], bias=True)[0, 1])
            split[name]["systematic"].append(float(np.sqrt(max(covariance, 0.0))))
            split[name]["noise"].append(float(np.sqrt(split[name]["total"] ** 2 - covariance)))
            split[name].setdefault("correlation", []).append(float(np.corrcoef(source_vectors[name], independent_vectors[name])[0, 1]))

    # per-gate shift of the survival entries (mean decay-signed error), actual and bootstrap
    replicate_decay_signed = -signs[survival_indices] * replicate_errors[:, survival_indices]
    actual_gate_shift = np.array([np.mean(source_decay_signed[gate_of_element == gate] * survival_sigma[gate_of_element == gate])
                                  for gate in range(NUM_GATES)])
    replicate_gate_shift = np.array([[row[gate_of_element == gate].mean() for gate in range(NUM_GATES)] for row in replicate_decay_signed])
    one_qubit = slice(0, NUM_ONE_QUBIT_GATES)
    gate_shifts = dict(actual=actual_gate_shift, bootstrap=replicate_gate_shift.mean(axis=0),
                       bootstrap_standard_error=replicate_gate_shift.std(axis=0, ddof=1) / np.sqrt(len(replicate_gate_shift)),
                       replicate_spread=float(np.sqrt(replicate_gate_shift[:, one_qubit].var(axis=0, ddof=1).mean())),
                       actual_between_gates=float(actual_gate_shift[one_qubit].std(ddof=1)),
                       correlation=float(np.corrcoef(actual_gate_shift[one_qubit], replicate_gate_shift[:, one_qubit].mean(axis=0))[0, 1]))

    # coverage with bootstrap widths as error bars, and the per-element bias correction
    plain_errors = result["errors_by_version"]["plain"]
    bootstrap_bias = replicate_errors.mean(axis=0)
    coverage, per_element_correction = {}, {}
    for name in SPLIT_CLASS_NAMES:
        mask = classes[name]
        coverage[name] = dict(van_trees=float(np.mean(np.abs(plain_errors[mask]) <= accuracy.Z_95 * result["corrected_sigma"][mask])),
                              bootstrap=float(np.mean(np.abs(plain_errors[mask]) <= accuracy.Z_95 * replicate_total[name] * sigma[mask])))
        source_vector, bias_vector = source_vectors[name], class_vectors(bootstrap_bias)[name]
        per_element_correction[name] = dict(before=float(np.sqrt(np.mean(source_vector ** 2))),
                                            after=float(np.sqrt(np.mean((source_vector - bias_vector) ** 2))))
    return dict(finer_means=finer_means, split=split, independent_used=independent_used, gate_shifts=gate_shifts,
                coverage=coverage, per_element_correction=per_element_correction)


def print_noise_and_systematic(post_hoc):
    """Tables of the post hoc noise and systematic analysis (units of sigma unless stated)."""
    print("\nPOST HOC (2026-12-16): noise and systematic parts of the errors")
    print("scatter of the source's decay-signed survival z about finer means (units of sigma):")
    for name, rows in post_hoc["finer_means"].items():
        print(f"  {name:20s} " + "   ".join(f"about {label} {value:.2f}" for label, value in rows.items()))
    print(f"variance split against independent fits of the same truth ({'; '.join(post_hoc['independent_used'])}); "
          "survival entries about their per-gate mean:")
    for name, row in post_hoc["split"].items():
        print(f"  {name:20s} total {row['total']:.2f}  systematic {' / '.join(f'{v:.2f}' for v in row['systematic'])}  "
              f"noise {' / '.join(f'{v:.2f}' for v in row['noise'])}  correlation {' / '.join(f'{v:+.2f}' for v in row['correlation'])}  "
              f"| bootstrap within gate {row['bootstrap_within']:.2f}, total {row['bootstrap_total']:.2f}")
    shifts = post_hoc["gate_shifts"]
    print("per-gate shift of the survival entries (mean decay-signed error, 1e-3), actual / bootstrap +- standard error:")
    print("  " + "  ".join(f"{label} {1e3 * a:+.2f}/{1e3 * b:+.2f}±{1e3 * e:.2f}" for label, a, b, e in
                           zip(GATE_LABELS, shifts["actual"], shifts["bootstrap"], shifts["bootstrap_standard_error"])))
    print(f"  one-qubit: actual between-gate SD {1e3 * shifts['actual_between_gates']:.3f}, one replicate's noise per gate "
          f"{1e3 * shifts['replicate_spread']:.3f}, correlation actual vs bootstrap {shifts['correlation']:+.2f}")
    print("coverage after the plain class correction with van Trees widths / with the class-pooled bootstrap width:")
    print("  " + "   ".join(f"{name} {100 * row['van_trees']:.1f}% / {100 * row['bootstrap']:.1f}%" for name, row in post_hoc["coverage"].items()))
    print("rms error / sigma before and after subtracting the per-element bootstrap bias:")
    print("  " + "   ".join(f"{name} {row['before']:.2f} -> {row['after']:.2f}" for name, row in post_hoc["per_element_correction"].items()))


def plot_noise_and_systematic(post_hoc):
    """Second figure: (a) variance split per class next to the bootstrap width, (b) coverage by kind of error bar."""
    figure, (split_axis, coverage_axis) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw=dict(wspace=0.35))
    labels = ["one-qubit survival\n(within gate)", "CZ–CZ survival\n(within gate)", "all other\nentries"]
    positions = np.arange(len(SPLIT_CLASS_NAMES))
    rows = [post_hoc["split"][name] for name in SPLIT_CLASS_NAMES]
    markers = [("total", lambda row: [row["total"]], INK, "o", "source scatter"),
               ("noise", lambda row: row["noise"], BLUE, "s", "noise part (vs independent fits)"),
               ("systematic", lambda row: row["systematic"], ORANGE, "D", "systematic part (shared with independent fits)"),
               ("bootstrap", lambda row: [row["bootstrap_within"]], GREEN, "^", "bootstrap width (within gate)")]
    for offset, (_, values_of, color, marker, label) in zip((-0.24, -0.08, 0.08, 0.24), markers):
        for index, row in enumerate(rows):
            values = values_of(row)
            split_axis.plot([positions[index] + offset] * len(values), values, linestyle="none", marker=marker, color=color,
                            markeredgecolor="white", markeredgewidth=0.6, markersize=7, label=label if index == 0 else None)
    split_axis.set_xticks(positions, labels)
    split_axis.grid(axis="x", visible=False)
    split_axis.set_ylim(0, None)
    split_axis.set_ylabel("rms error / σ (central van Trees width)")
    split_axis.set_title("(a) The bootstrap measures the noise, not the systematic part")
    split_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

    width = 0.36
    van_trees = [100 * post_hoc["coverage"][name]["van_trees"] for name in SPLIT_CLASS_NAMES]
    bootstrap = [100 * post_hoc["coverage"][name]["bootstrap"] for name in SPLIT_CLASS_NAMES]
    coverage_axis.bar(positions - width / 2 - 0.01, van_trees, width, color=BLUE, label="van Trees widths")
    coverage_axis.bar(positions + width / 2 + 0.01, bootstrap, width, color=GREEN, label="bootstrap widths (class-pooled)")
    for position, value in zip(np.concatenate([positions - width / 2 - 0.01, positions + width / 2 + 0.01]), van_trees + bootstrap):
        coverage_axis.text(position, value - 2, f"{value:.0f}", ha="center", va="top", fontsize=7, color="white", fontweight="bold")
    coverage_axis.axhline(95, color=INK, lw=0.9, linestyle=":")
    coverage_axis.set_xticks(positions, ["one-qubit\nsurvival", "CZ–CZ\nsurvival", "all other\nentries"])
    coverage_axis.grid(axis="x", visible=False)
    coverage_axis.set_ylim(0, 110)
    coverage_axis.set_ylabel("coverage of ±1.96 width (%)")
    coverage_axis.set_title("(b) Coverage after the plain class correction")
    coverage_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    figure.savefig(NOISE_FIGURE_PATH, dpi=200, bbox_inches="tight")
    print(f"figure: {NOISE_FIGURE_PATH}")


def gate_quantities(elements, target_matrices):
    """Per gate: entanglement infidelity 1 - tr(R_t^T R)/d^2, total Pauli decay -tr L, and the error generator L."""
    matrices = accuracy.full_transfer_matrices(elements)
    generator = accuracy.error_generators(matrices, target_matrices)
    infidelity = 1 - np.einsum("gki,gki->g", target_matrices, matrices) / PTM_DIMENSION
    return dict(infidelity=infidelity, decay_total=-np.trace(generator, axis1=1, axis2=2), generator=generator)


def recipe_scores(truth_value, estimate_value, corrected_value, replicate_values):
    """Centres, widths and z = (centre - truth) / width per gate for the RECIPES (module docstring); arrays over gates."""
    deviations = replicate_values - estimate_value
    standard_deviation = replicate_values.std(axis=0, ddof=1)
    root_mean_square = np.sqrt(np.mean(deviations ** 2, axis=0))
    one_qubit = slice(0, NUM_ONE_QUBIT_GATES)
    pooled = root_mean_square.copy()
    pooled[one_qubit] = np.sqrt(np.mean((deviations[:, one_qubit] / estimate_value[one_qubit]) ** 2)) * estimate_value[one_qubit]
    centres_and_widths = {"SD": (estimate_value, standard_deviation), "RMSE": (estimate_value, root_mean_square),
                          "corrected RMSE": (corrected_value, root_mean_square), "pooled RMSE": (estimate_value, pooled)}
    return {recipe: dict(centre=centre, width=width, z=(centre - truth_value) / width) for recipe, (centre, width) in centres_and_widths.items()}


def reported_quantities(result):
    """The post hoc reported quantities and error-bar recipes of the module docstring (added 2026-12-16)."""
    target_matrices, truth_elements = result["target_matrices"], result["truth_elements"]
    source_errors = result["source"]["arrays"]["errors"]
    replicate_errors = np.array([replicate["arrays"]["errors_from_source"] for replicate in result["source"]["replicates"]])
    estimate_elements = truth_elements + source_errors
    truth = gate_quantities(truth_elements, target_matrices)
    estimate = gate_quantities(estimate_elements, target_matrices)
    corrected = gate_quantities(truth_elements + result["errors_by_version"]["plain"], target_matrices)
    replicates = [gate_quantities(estimate_elements + errors, target_matrices) for errors in replicate_errors]
    per_gate = {}
    for quantity in ("infidelity", "decay_total"):
        replicate_values = np.array([replicate[quantity] for replicate in replicates])
        per_gate[quantity] = dict(truth=truth[quantity], estimate=estimate[quantity], corrected=corrected[quantity],
                                  recipes=recipe_scores(truth[quantity], estimate[quantity], corrected[quantity], replicate_values))

    # Pauli decay rates gamma_P = -L_PP, P != identity
    diagonal = np.arange(1, PTM_DIMENSION)
    rates = lambda generator: -generator[:, diagonal, diagonal]
    truth_rates, estimate_rates = rates(truth["generator"]), rates(estimate["generator"])
    replicate_relative = np.array([rates(replicate["generator"]) / estimate_rates - 1 for replicate in replicates])
    relative_sd = np.sqrt(replicate_relative.var(axis=0, ddof=1).mean(axis=1))
    relative_rmse = np.sqrt(np.mean(replicate_relative ** 2, axis=(0, 2)))
    rate_error = estimate_rates / truth_rates - 1
    within = lambda relative_width: np.mean(np.abs(estimate_rates - truth_rates) <= accuracy.Z_95 * relative_width[:, None] * estimate_rates, axis=1)
    pauli_rates = dict(median_relative_error=np.median(rate_error, axis=1), relative_sd=relative_sd, relative_rmse=relative_rmse,
                       coverage_sd=within(relative_sd), coverage_rmse=within(relative_rmse))

    # error generator by part
    off_diagonal = np.ones((PTM_DIMENSION, PTM_DIMENSION), dtype=bool)
    np.fill_diagonal(off_diagonal, False)
    off_diagonal[0, :] = off_diagonal[:, 0] = False
    split_parts = lambda matrix: {"coherent (antisymmetric)": 0.5 * (matrix - np.transpose(matrix, (0, 2, 1))),
                                  "incoherent off-diagonal (symmetric)": 0.5 * (matrix + np.transpose(matrix, (0, 2, 1))) * off_diagonal}
    actual_parts = split_parts(estimate["generator"] - truth["generator"])
    replicate_parts = [split_parts(replicate["generator"] - estimate["generator"]) for replicate in replicates]
    generator_parts = {name: dict(actual=float(np.sqrt(np.mean(actual ** 2))),
                                  bootstrap=float(np.sqrt(np.mean([np.mean(parts[name] ** 2) for parts in replicate_parts]))))
                       for name, actual in actual_parts.items()}

    # element coverage with class-pooled SD and RMSE widths
    sigma, classes = result["sigma"], result["classes"]
    element_coverage = {}
    for version in ("uncorrected", "plain"):
        for name, mask in classes.items():
            widths = dict(SD=np.sqrt((replicate_errors[:, mask].var(axis=0, ddof=1) / sigma[mask] ** 2).mean()),
                          RMSE=np.sqrt((replicate_errors[:, mask] ** 2 / sigma[mask] ** 2).mean()))
            for width_name, width in widths.items():
                element_coverage[(version, name, width_name)] = float(np.mean(
                    np.abs(result["errors_by_version"][version][mask]) <= accuracy.Z_95 * width * sigma[mask]))
    return dict(per_gate=per_gate, pauli_rates=pauli_rates, generator_parts=generator_parts, element_coverage=element_coverage,
                num_replicates=len(replicates))


def print_reported_quantities(reported):
    """Tables of the reported quantities and the error-bar recipes."""
    print(f"\nPOST HOC (2026-12-16): reported quantities and error-bar recipes (R = {reported['num_replicates']})")
    for quantity, scale, unit in (("infidelity", 1e3, "entanglement infidelity, 1e-3"), ("decay_total", 1.0, "total Pauli decay -tr L")):
        rows = reported["per_gate"][quantity]
        print(f"{unit}: truth, estimate (ratio), corrected (ratio); widths SD / RMSE; z for " + ", ".join(RECIPES))
        for gate, label in enumerate(GATE_LABELS):
            truth, estimate, corrected = rows["truth"][gate], rows["estimate"][gate], rows["corrected"][gate]
            print(f"  {label:7s} {scale * truth:7.3f} {scale * estimate:7.3f} ({estimate / truth:.3f}) {scale * corrected:7.3f} ({corrected / truth:.3f})"
                  f"  SD {scale * rows['recipes']['SD']['width'][gate]:.3f} RMSE {scale * rows['recipes']['RMSE']['width'][gate]:.3f}  z "
                  + " ".join(f"{rows['recipes'][recipe]['z'][gate]:+5.1f}" for recipe in RECIPES))
        one_qubit = slice(0, NUM_ONE_QUBIT_GATES)
        rms_relative = lambda values: np.sqrt(np.mean((values[one_qubit] / rows["truth"][one_qubit] - 1) ** 2))
        print(f"  one-qubit rms relative error: estimate {rms_relative(rows['estimate']):.3f}, corrected {rms_relative(rows['corrected']):.3f}; "
              f"gates with |z| <= 1.96 out of 9: " + ", ".join(f"{recipe} {int(np.sum(np.abs(rows['recipes'][recipe]['z']) <= accuracy.Z_95))}"
                                                                for recipe in RECIPES))
    rates = reported["pauli_rates"]
    print("Pauli decay rates per gate: median relative error; relative SD / RMSE; share within 1.96 SD / 1.96 RMSE")
    for gate, label in enumerate(GATE_LABELS):
        print(f"  {label:7s} {rates['median_relative_error'][gate]:+.3f}   {rates['relative_sd'][gate]:.3f} / {rates['relative_rmse'][gate]:.3f}   "
              f"{100 * rates['coverage_sd'][gate]:.0f} / {100 * rates['coverage_rmse'][gate]:.0f} %")
    print("error generator by part, rms over entries and gates (1e-3): actual / bootstrap rms about the estimate")
    print("  " + "   ".join(f"{name} {1e3 * row['actual']:.4f} / {1e3 * row['bootstrap']:.4f} ({row['actual'] / row['bootstrap']:.2f})"
                            for name, row in reported["generator_parts"].items()))
    print("element coverage with class-pooled widths, SD / RMSE:")
    for version in ("uncorrected", "plain"):
        print(f"  {version:12s} " + "   ".join(f"{name} {100 * reported['element_coverage'][(version, name, 'SD')]:.1f} / "
                                              f"{100 * reported['element_coverage'][(version, name, 'RMSE')]:.1f}%" for name in SPLIT_CLASS_NAMES))


def plot_reported_quantities(reported):
    """Third figure: (a) infidelity per gate over the truth's with 1.96-width bars; (b) z per gate for every recipe."""
    figure, (ratio_axis, z_axis) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(wspace=0.28))
    rows = reported["per_gate"]["infidelity"]
    positions = np.arange(len(GATE_LABELS))
    styles = [("SD", rows["estimate"], SECONDARY_INK, "o", "estimate ± 1.96 bootstrap SD"),
              ("RMSE", rows["estimate"], BLUE, "s", "estimate ± 1.96 bootstrap RMSE"),
              ("corrected RMSE", rows["corrected"], GREEN, "D", "class-corrected ± 1.96 bootstrap RMSE")]
    for offset, (recipe, centre, color, marker, label) in zip((-0.22, 0.0, 0.22), styles):
        width = rows["recipes"][recipe]["width"]
        ratio_axis.errorbar(positions + offset, centre / rows["truth"], yerr=accuracy.Z_95 * width / rows["truth"], linestyle="none",
                            marker=marker, color=color, markeredgecolor="white", markeredgewidth=0.6, markersize=6, elinewidth=1.4,
                            capsize=0, label=label)
    ratio_axis.axhline(1, color=INK, lw=0.9)
    ratio_axis.set_xticks(positions, GATE_LABELS, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.5)
    ratio_axis.grid(axis="x", visible=False)
    ratio_axis.set_ylabel("entanglement infidelity / truth")
    ratio_axis.set_title(f"(a) Infidelity per gate (R = {reported['num_replicates']})")
    ratio_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)

    recipe_styles = {"SD": (SECONDARY_INK, "o"), "RMSE": (BLUE, "s"), "corrected RMSE": (GREEN, "D"), "pooled RMSE": (ORANGE, "^")}
    for offset, recipe in zip((-0.27, -0.09, 0.09, 0.27), RECIPES):
        color, marker = recipe_styles[recipe]
        z_axis.plot(positions + offset, rows["recipes"][recipe]["z"], linestyle="none", marker=marker, color=color,
                    markeredgecolor="white", markeredgewidth=0.6, markersize=6, label=recipe)
    z_axis.axhspan(-accuracy.Z_95, accuracy.Z_95, color=GRID, alpha=0.6, lw=0)
    z_axis.axhline(0, color=INK, lw=0.9)
    z_axis.set_yscale("symlog", linthresh=4)
    tick_values = [-20, -10, -4, -2, 0, 2, 4, 10]
    z_axis.set_yticks(tick_values, [str(value) for value in tick_values])
    z_axis.set_ylim(-35, 15)
    z_axis.set_xticks(positions, GATE_LABELS, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.5)
    z_axis.grid(axis="x", visible=False)
    z_axis.set_ylabel("(centre − truth) / width, linear within ±4")
    z_axis.set_title("(b) Error in units of the error bar; shaded ±1.96")
    z_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=4)
    figure.savefig(FIDELITY_FIGURE_PATH, dpi=200, bbox_inches="tight")
    print(f"figure: {FIDELITY_FIGURE_PATH}")


def small_choi_eigenvalues(kraus):
    """Per gate, the non-zero Choi eigenvalues below the largest, in decreasing order: for Kraus rank r these are the
    eigenvalues of the r x r Gram matrix tr(K_i^dagger K_j)/d (raw operators, as for the incoherent weight)."""
    gram = np.einsum("giab,gjab->gij", kraus.conj(), kraus) / kraus.shape[-1]
    return np.sort(np.linalg.eigvalsh(gram), axis=1)[:, ::-1][:, 1:]


def gate_occurrences(rehearsal_directory):
    """Number of times each gate occurs in the circuits of a rehearsal folder's design (N, L_max and design seed of run.json)."""
    settings = json.loads((rehearsal_directory / "run.json").read_text())
    selection = settings["selection"]
    sequences = rehearsal.design_sequences_dict(NUM_GATES, selection["N"], selection["L_max"], settings["design_seed"])["gate_indices"]
    return np.bincount(np.concatenate([np.asarray(sequence, dtype=int) for sequence in sequences]), minlength=NUM_GATES)


def design_and_spectrum_checks(result, depth_directory):
    """Post hoc checks of 2026-12-17: the per-gate infidelity ratio at about 1e7 shots in the source and the independent fits
    against each gate's number of occurrences in its design; the replicates' per-gate infidelity shift against the counts;
    the small Choi eigenvalues of truth and estimate per gate."""
    target_matrices, truth_elements = result["target_matrices"], result["truth_elements"]
    truth_infidelity = gate_quantities(truth_elements, target_matrices)["infidelity"]
    fits = {f"source ({depth_directory.name})": (depth_directory, result["source"]["arrays"]["errors"])}
    for label, path in INDEPENDENT_FITS.items():
        if path.exists():
            fits[label] = (path.parent.parent, np.load(path)["errors"])
    one_qubit = slice(0, NUM_ONE_QUBIT_GATES)
    rows = {}
    for label, (directory, errors) in fits.items():
        ratio = gate_quantities(truth_elements + errors, target_matrices)["infidelity"] / truth_infidelity
        counts = gate_occurrences(directory).astype(float)
        rows[label] = dict(ratio=ratio, counts=counts, between_gate_sd=float(ratio[one_qubit].std(ddof=1)),
                           count_spread=float(counts[one_qubit].std(ddof=1) / counts[one_qubit].mean()),
                           correlation=float(np.corrcoef(ratio[one_qubit], counts[one_qubit])[0, 1]))
    source_label = next(iter(rows))
    estimate_elements = truth_elements + result["source"]["arrays"]["errors"]
    estimate_infidelity = gate_quantities(estimate_elements, target_matrices)["infidelity"]
    replicate_shift = np.mean([gate_quantities(estimate_elements + replicate["arrays"]["errors_from_source"], target_matrices)["infidelity"]
                               for replicate in result["source"]["replicates"]], axis=0) - estimate_infidelity
    pattern_correlations = {label: float(np.corrcoef(rows[source_label]["ratio"][one_qubit], row["ratio"][one_qubit])[0, 1])
                            for label, row in rows.items() if label != source_label}
    truth_kraus = np.load(depth_directory / "priors" / "x2.npz")["kraus"]
    return dict(rows=rows, pattern_correlations=pattern_correlations,
                replicate_shift_count_correlation=float(np.corrcoef(replicate_shift[one_qubit], rows[source_label]["counts"][one_qubit])[0, 1]),
                truth_eigenvalues=small_choi_eigenvalues(truth_kraus),
                estimate_eigenvalues=small_choi_eigenvalues(result["source"]["arrays"]["estimate_kraus"]))


def print_design_and_spectrum_checks(checks):
    """Tables of the design and spectrum checks."""
    print("\nPOST HOC (2026-12-17): per-gate infidelity ratio against the gates' occurrences in each design")
    for label, row in checks["rows"].items():
        print(f"  {label:34s} one-qubit ratios {np.round(row['ratio'][:NUM_ONE_QUBIT_GATES], 3)}  between-gate SD {row['between_gate_sd']:.3f}  "
              f"CZ–CZ {row['ratio'][-1]:.3f}")
        print(f"  {'':34s} occurrences {row['counts'].astype(int).tolist()}  one-qubit spread {100 * row['count_spread']:.1f} %  "
              f"correlation ratio vs occurrences {row['correlation']:+.2f}")
    print("  correlation of the one-qubit pattern with the source's: "
          + ", ".join(f"{label} {value:+.2f}" for label, value in checks["pattern_correlations"].items()))
    print(f"  replicates' per-gate infidelity shift vs the source design's occurrences: {checks['replicate_shift_count_correlation']:+.2f}")
    print("small Choi eigenvalues (1e-3), truth -> estimate:")
    for gate, label in enumerate(GATE_LABELS):
        print(f"  {label:7s} {np.round(1e3 * checks['truth_eigenvalues'][gate], 3)} -> {np.round(1e3 * checks['estimate_eigenvalues'][gate], 3)}")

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
    if result["gates"]["num_replicates"] > 1:
        post_hoc = noise_and_systematic(result)
        print_noise_and_systematic(post_hoc)
        plot_noise_and_systematic(post_hoc)
        reported = reported_quantities(result)
        print_reported_quantities(reported)
        plot_reported_quantities(reported)
        print_design_and_spectrum_checks(design_and_spectrum_checks(result, arguments.depth_dir))


if __name__ == "__main__":
    main()
