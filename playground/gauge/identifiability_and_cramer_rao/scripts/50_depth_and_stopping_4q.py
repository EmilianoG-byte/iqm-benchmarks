"""Two checks of the four-qubit one-qubit incoherent bias (FOUR_QUBIT_DEVICE.md 7.21): the depth test and the
stopping-rule check. Runs on the laptop in seconds, on fits fetched from Baldur (fetch.sh without --light); no fit is
run here.

Background. The cold-start and truth-start fits end at the same biased point (7.20): the one-qubit incoherent weight is
1.42 times the truth's at 1e6 shots and 1.16 at 1e7, a function of the total shots M alone across two designs with 2300
and 3500 circuits at depth 40 (7.18). Two questions remain before the bias is treated as the estimator's at this
budget:

1. Depth test. Does the maximum sequence length L_max change the bias at a fixed budget (2300 circuits, 430 shots per
   circuit, 1e6 shots)? Depth is the one design axis not yet tested, and the only open item that could still change
   how the device data are taken. Fits: dataset 0 at (2300, 24) and (2300, 64), each in its own rehearsal folder with
   the rehearsal truth copied (35 setup --design 2300 24|64 --copy-truth-from), compared with the two fits d0 and d1
   at (2300, 40).
2. Stopping-rule check. At four qubits the T3 rule stops when an outer iteration gains less than 1e-3 of the reducible
   cost, about 27 deviance units, while under LAN the whole bias is worth only 14-28 deviance units (7.20). Does a
   10x stricter rule (settings "strict": relative 1e-4, cap 40) move the end points? Fits: dataset 0 at (2300, 40),
   m = 430, from the perturbed target (d0_strict_fz1) and from the truth (d0_strict_ts_fz1), on the data of d0_T3_fz1.

Pre-registered predictions and readings (2026-12-10, before the runs). Ratio = one-qubit mean of w(estimate)/w(truth).

Depth. Predictions at 430 shots per circuit, from the widths at the design prior:
    L_max                       24      40      64
    7.11 rule (bias ~ 1/u)      1.572   1.436   1.365
    total shots alone (7.18)    1.42    1.42    1.42
    one-qubit mean u            1.18    1.55    1.85
One standard error e of each fit's ratio: the d0/d1 spread at (2300, 40) scaled with the one-qubit widths (script 48),
about 0.043 at L 24 and 0.028 at L 64 [Inferred]. Per fit, against the mean of d0 and d1 at L 40 (1.4195), with the
error of the difference E = sqrt(e^2 + e_40^2 / 2):
    "same"    |ratio - 1.4195| <= 2 E;   "higher"  above;   "lower"  below.
Overall reading:
    "depth does not matter"   both "same": the bias is set by the total shots (7.18) along depth too;
    "deeper helps"            L 64 "lower": a deeper design would reduce the bias; weigh against its cost;
    "deeper hurts"            L 64 "higher";
    "resolution sets it"      L 24 "higher" and L 64 "same": the shallow design is worse, as the 7.11 rule says,
                              but L 64 does not separate the rule (1.365) from 1.42 (about 1.5 E apart);
    "mixed"                   anything else.

Stopping rule. With T3 the two starts end at 1.419 (cold) and 1.403 (truth start), and both still drift upward.
    "not the stopping rule"   both strict end points at 1.38 or above, within 0.03 of each other: a stricter rule
                              does not reduce the bias (it may raise it slightly);
    "the stopping rule"       both strict end points below 1.30: the T3 end points were short of the maximum in the
                              weight direction; 7.11-7.20 must be revisited;
    "mixed"                   anything else.
Also reported: the deviance gained over the T3 end point, Lambda / n_id, CZ-CZ, the SPAM error ratio, iterations.

Terms. w = mu_2 + mu_3 + mu_4, the incoherent weight (small Choi eigenvalues of the rank-4 model). u = mu / sigma, the
resolution, with sigma the LAN (local asymptotic normality) width. Deviance D = 2 (f - f_0); Lambda = D(truth) -
D(estimate), about n_id at the maximum under LAN; n_id = 17 376 identifiable parameters. SPAM: state preparation and
measurement; its error ratio is the empty circuit's error probability 1 - tr(E_0000 rho), estimate over truth.

Outputs: tables on stdout and figures/4q_depth_stopping.png:
(a) one-qubit ratio against L_max with one standard error, and the two predictions;
(b) one-qubit excess (ratio - 1) against L_max on log axes, with the weighted power law and the 7.11 rule;
(c) CZ-CZ ratio against L_max;
(d) one-qubit ratio after every outer iteration of the depth fits (depth 40: the strict cold fit on the data of d0,
    with the iteration at which T3 stopped marked);
(e) one-qubit ratio after every outer iteration, T3 and strict, cold and truth start;
(f) per-gate one-qubit ratios at every depth.
Added after the runs (2026-12-11, post hoc, not part of the pre-registered readings): panels (b), (d), (f), the power law
in L_max, and the table of SPAM error, Lambda / n_id, excess in sigma and total incoherent weight per depth.

Usage:
    python 50_depth_and_stopping_4q.py [--rehearsal-dir ...] [--depth-dirs ../data/rehearsal_4q/2026-12-10_N2300_L24 ...]
"""
import argparse
import importlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import device_prior

budget = importlib.import_module("48_budget_bias_4q")
truth_start = importlib.import_module("49_truth_start_4q")
rehearsal = budget.rehearsal

STUDY_DIRECTORY = Path(__file__).resolve().parent.parent
FIGURE_PATH = STUDY_DIRECTORY / "figures" / "4q_depth_stopping.png"
DEFAULT_DEPTH_DIRECTORIES = {24: STUDY_DIRECTORY / "data" / "rehearsal_4q" / "2026-12-10_N2300_L24",
                             64: STUDY_DIRECTORY / "data" / "rehearsal_4q" / "2026-12-10_N2300_L64"}
NUM_CIRCUITS, NUM_SHOTS, REFERENCE_LENGTH = 2300, 430, 40
ONE_QUBIT, CZ_GATE = slice(0, budget.NUM_ONE_QUBIT_GATES), budget.CZ_GATE
SHOTS_ALONE_PREDICTION = 1.42                       # 7.18: the bias is a function of the total shots M alone
STRICT_FLOOR, STRICT_AGREEMENT, STRICT_FAILURE = 1.38, 0.03, 1.30
# (settings, start, fit stem in the rehearsal folder); all on dataset 0 at (2300, 40), m = 430
STOPPING_FITS = [("T3", "cold", "d0_T3_fz1"), ("T3", "truth start", "d0_T3_ts_fz1"),
                 ("strict", "cold", "d0_strict_fz1"), ("strict", "truth start", "d0_strict_ts_fz1")]
DEPTH_COLOR, RULE_COLOR, CZ_COLOR = "#257de0", "#666666", "#f47230"
START_STYLE = {"cold": "--", "truth start": "-"}
SETTINGS_COLOR = {"T3": "#9e9e9e", "strict": "#257de0"}
DEPTH_RAMP = {24: "#84b9f3", 40: "#257de0", 64: "#0f4a96"}     # ordinal blue ramp, steps 250 / 450 / 650 (validated)
INK, SECONDARY_INK, GRID, AXIS = budget.INK, budget.SECONDARY_INK, budget.GRID, budget.AXIS


def depth_results(directories, depth_directories, truth, masks, num_identifiable):
    """Script 48's numbers for the fits at every depth, with one standard error of the one-qubit ratio scaled from the
    d0/d1 pair at depth 40; each result also carries max_length, the rule's prediction, the final drift, the stored
    trajectory, the SPAM error ratio, Lambda / n_id and the ratio of the incoherent weight summed over all gates."""
    truth_kraus = truth["kraus"]
    truth_weight = rehearsal.incoherent_weight_per_gate(truth_kraus)
    truth_spam = truth_start.empty_circuit_error(truth["state"], truth["povm"])
    folders = dict(directories, **{f"depth{length}": folder for length, folder in depth_directories.items()})
    candidates = [(REFERENCE_LENGTH, "rehearsal", "d0_T3_fz1"), (REFERENCE_LENGTH, "rehearsal", "d1_T3_fz1")] + \
                 [(length, f"depth{length}", "d0_T3_fz1") for length in sorted(depth_directories)]
    results, missing = [], []
    for max_length, folder, stem in candidates:
        result = budget.analyse_fit(folders, folder, stem, NUM_CIRCUITS, NUM_SHOTS, truth_kraus, *masks, max_length=max_length)
        if result is None:
            missing.append(f"{folders[folder].name}/fits/{stem}")
            continue
        eigenvalues = budget.small_eigenvalues(truth_kraus)
        _, one_shot_width, _ = budget.eigenvalue_widths(folders[folder], directories["design"], NUM_CIRCUITS, max_length)
        fit_path = folders[folder] / "fits" / f"{stem}.npz"
        arrays, summary = np.load(fit_path), json.loads(fit_path.with_suffix(".json").read_text())
        result.update(max_length=max_length, rule=budget.rule_ratio(eigenvalues, one_shot_width, NUM_SHOTS),
                      final_drift=final_drift(fit_path, truth_kraus), trajectory=trajectory_ratios(fit_path, truth_kraus),
                      spam_ratio=truth_start.empty_circuit_error(arrays["estimate_state"], arrays["estimate_povm"]) / truth_spam,
                      lambda_over_n_id=(summary["deviance_at_truth"] - summary["final_deviance"]) / num_identifiable,
                      total_weight_ratio=float(rehearsal.incoherent_weight_per_gate(arrays["estimate_kraus"]).sum() / truth_weight.sum()))
        if max_length != REFERENCE_LENGTH:
            result["stem"] = f"L{max_length} {stem}"        # keeps the depth-40 pair unique for add_statistical_errors
        results.append(result)
    budget.add_statistical_errors(results)
    return results, missing


def trajectory_ratios(fit_path, truth_kraus):
    """(outer iterations, one-qubit mean ratio, CZ-CZ ratio) after every stored Kraus block of a fit, or None if the fit
    stored no trajectory (the T3 fits at depth 40 and m = 430)."""
    arrays = np.load(fit_path)
    if "trajectory_kraus" not in arrays.files:
        return None
    truth_weight = rehearsal.incoherent_weight_per_gate(truth_kraus)
    ratios = np.array([rehearsal.incoherent_weight_per_gate(kraus) / truth_weight for kraus in arrays["trajectory_kraus"]])
    return arrays["trajectory_kraus_outer_iteration"], ratios[:, ONE_QUBIT].mean(axis=1), ratios[:, CZ_GATE]


def final_drift(fit_path, truth_kraus, num_iterations=4):
    """Mean change per outer iteration of the one-qubit ratio over the last num_iterations stored Kraus blocks; NaN
    without a stored trajectory (the depth-40 fits) or with fewer blocks."""
    trajectory = trajectory_ratios(fit_path, truth_kraus)
    if trajectory is None or len(trajectory[1]) < num_iterations:
        return np.nan
    return float(np.mean(np.diff(trajectory[1][-num_iterations:])))


def depth_power_law(depth):
    """Exponents of the one-qubit excess (ratio - 1), of its value in sigma units and of the mean resolution u in L_max,
    by least squares in log-log over the depths (depth 40: mean of d0 and d1; excess weighted by excess / error, the
    inverse of its relative error). Post hoc (module docstring)."""
    lengths = sorted({result["max_length"] for result in depth})
    def mean_at(length, key):
        return np.mean([result[key] for result in depth if result["max_length"] == length])
    excess = np.array([mean_at(length, "one_qubit_ratio") - 1 for length in lengths])
    error = np.array([mean_at(length, "one_qubit_ratio_error") / np.sqrt(sum(r["max_length"] == length for r in depth)) for length in lengths])
    log_lengths = np.log(lengths)
    excess_exponent, excess_log_amplitude = np.polyfit(log_lengths, np.log(excess), 1, w=excess / error)
    sigma_exponent = np.polyfit(log_lengths, np.log([mean_at(length, "one_qubit_excess_sigma") for length in lengths]), 1)[0]
    resolution_exponent = np.polyfit(log_lengths, np.log([mean_at(length, "one_qubit_mean_u") for length in lengths]), 1)[0]
    return dict(lengths=np.array(lengths), excess=excess, excess_error=error, excess_exponent=float(excess_exponent),
                excess_amplitude=float(np.exp(excess_log_amplitude)), excess_sigma_exponent=float(sigma_exponent),
                resolution_exponent=float(resolution_exponent))


def depth_reading(results):
    """Per-fit class (same / higher / lower than depth 40) and the overall reading of the module docstring."""
    reference = [result for result in results if result["max_length"] == REFERENCE_LENGTH]
    if len(reference) < 2:
        return {}, "the depth-40 pair is missing"
    reference_mean = np.mean([result["one_qubit_ratio"] for result in reference])
    reference_error = np.mean([result["one_qubit_ratio_error"] for result in reference])
    classes = {}
    for result in results:
        if result["max_length"] == REFERENCE_LENGTH:
            continue
        difference_error = np.sqrt(result["one_qubit_ratio_error"] ** 2 + reference_error ** 2 / 2)
        difference = result["one_qubit_ratio"] - reference_mean
        result.update(difference=difference, difference_error=difference_error)
        classes[result["max_length"]] = "same" if abs(difference) <= 2 * difference_error else ("higher" if difference > 0 else "lower")
    if set(classes) != {24, 64}:
        return classes, "incomplete"
    if classes[24] == "same" and classes[64] == "same":
        overall = "depth does not matter"
    elif classes[64] == "lower":
        overall = "deeper helps"
    elif classes[64] == "higher":
        overall = "deeper hurts"
    elif classes[24] == "higher" and classes[64] == "same":
        overall = "resolution sets it"
    else:
        overall = "mixed"
    return classes, overall


def stopping_results(directories, truth, masks, num_identifiable):
    """One row per available fit of STOPPING_FITS: ratios, deviances, SPAM, iterations and the one-qubit trajectory."""
    fits_directory = directories["rehearsal"] / "fits"
    truth_spam = truth_start.empty_circuit_error(truth["state"], truth["povm"])
    rows, missing, reference_frequencies = [], [], None
    for settings, start, stem in STOPPING_FITS:
        if not (fits_directory / f"{stem}.npz").exists():
            missing.append(stem)
            continue
        arrays = np.load(fits_directory / f"{stem}.npz")
        summary = json.loads((fits_directory / f"{stem}.json").read_text())
        if reference_frequencies is None:
            reference_frequencies = arrays["frequencies"]
        elif not np.array_equal(reference_frequencies, arrays["frequencies"]):
            raise SystemExit(f"{stem} was fitted to other data than {STOPPING_FITS[0][2]}")
        result = budget.analyse_fit(directories, "rehearsal", stem, NUM_CIRCUITS, NUM_SHOTS, truth["kraus"], *masks)
        trajectory = trajectory_ratios(fits_directory / f"{stem}.npz", truth["kraus"])
        rows.append(dict(result, settings=settings, start=start, deviance=summary["final_deviance"],
                         lambda_over_n_id=(summary["deviance_at_truth"] - summary["final_deviance"]) / num_identifiable,
                         spam_ratio=truth_start.empty_circuit_error(arrays["estimate_state"], arrays["estimate_povm"]) / truth_spam,
                         trajectory=trajectory, convergence_reason=summary["convergence_reason"]))
    return rows, missing


def stopping_reading(rows):
    """The reading of the module docstring from the two strict end points."""
    strict = [row["one_qubit_ratio"] for row in rows if row["settings"] == "strict"]
    if len(strict) < 2:
        return "incomplete"
    if min(strict) >= STRICT_FLOOR and abs(strict[0] - strict[1]) <= STRICT_AGREEMENT:
        return "not the stopping rule"
    if max(strict) < STRICT_FAILURE:
        return "the stopping rule"
    return "mixed"


def print_tables(depth, depth_classes, depth_overall, stopping, stopping_overall):
    print("Depth test: (2300, L_max), dataset as given, 430 shots per circuit (1e6 shots)")
    print(f"{'L_max':>5s} {'fit':18s} {'1Q ratio':>12s} {'rule':>6s} {'Δ vs L40':>14s} {'class':>7s} {'CZ ratio':>8s} {'1Q u':>5s} "
          f"{'cov 1Q surv':>11s} {'cov other':>9s} {'widths':>12s} {'fit':>11s} {'drift/it':>8s}")
    for result in sorted(depth, key=lambda item: item["max_length"]):
        difference = f"{result['difference']:+.3f}±{result['difference_error']:.3f}" if "difference" in result else ""
        print(f"{result['max_length']:5d} {result['stem']:18s} {result['one_qubit_ratio']:6.3f}±{result['one_qubit_ratio_error']:.3f} "
              f"{result['rule']:6.3f} {difference:>14s} {depth_classes.get(result['max_length'], ''):>7s} {result['cz_ratio']:8.3f} "
              f"{result['one_qubit_mean_u']:5.2f} {100 * result['coverage_one_qubit_survival']:10.1f}% {100 * result['coverage_other']:8.1f}% "
              f"{result['widths']:>12s} {result['fit_hours']:5.2f} h/{result['outer_iterations']:2d}{'' if result['stopped_on_tolerance'] else '*'} "
              f"{result['final_drift']:+8.4f}")
    print(f"reading: {depth_overall}   (total shots alone predicts {SHOTS_ALONE_PREDICTION} at every depth; *: stopped at the cap; "
          f"drift/it: one-qubit ratio change per outer iteration over the last four, NaN without a stored trajectory)")
    print("post hoc (2026-12-11): excess in units of the LAN width, SPAM error ratio, Lambda / n_id, all-gate incoherent weight ratio")
    print(f"{'L_max':>5s} {'fit':18s} {'1Q exc σ':>8s} {'CZ exc σ':>8s} {'SPAM':>6s} {'Λ/n_id':>7s} {'all gates':>9s}")
    for result in sorted(depth, key=lambda item: item["max_length"]):
        print(f"{result['max_length']:5d} {result['stem']:18s} {result['one_qubit_excess_sigma']:8.2f} {result['cz_excess_sigma']:8.2f} "
              f"{result['spam_ratio']:6.3f} {result['lambda_over_n_id']:7.3f} {result['total_weight_ratio']:9.3f}")
    if len({result["max_length"] for result in depth}) == 3:
        law = depth_power_law(depth)
        print(f"power laws in L_max: excess ∝ L^{law['excess_exponent']:.2f}, excess in σ ∝ L^{law['excess_sigma_exponent']:.2f}, "
              f"mean u ∝ L^{law['resolution_exponent']:.2f} (σ ∝ L^{-law['resolution_exponent']:.2f})")
    print()
    print("Stopping-rule check: dataset 0 at (2300, 40), m 430, identical data")
    print(f"{'settings':8s} {'start':12s} {'1Q ratio':>8s} {'CZ ratio':>8s} {'SPAM':>6s} {'D':>9s} {'Λ/n_id':>7s} {'fit':>11s}  stop")
    for row in stopping:
        print(f"{row['settings']:8s} {row['start']:12s} {row['one_qubit_ratio']:8.3f} {row['cz_ratio']:8.3f} {row['spam_ratio']:6.3f} "
              f"{row['deviance']:9.1f} {row['lambda_over_n_id']:7.3f} {row['fit_hours']:5.2f} h/{row['outer_iterations']:2d}  {row['convergence_reason'][:60]}")
    by_key = {(row["settings"], row["start"]): row for row in stopping}
    for start in ("cold", "truth start"):
        if ("T3", start) in by_key and ("strict", start) in by_key:
            gained = by_key[("T3", start)]["deviance"] - by_key[("strict", start)]["deviance"]
            moved = by_key[("strict", start)]["one_qubit_ratio"] - by_key[("T3", start)]["one_qubit_ratio"]
            print(f"  {start}: strict gains {gained:.1f} deviance units over T3; one-qubit ratio moves {moved:+.3f}")
    print(f"reading: {stopping_overall}")


def plot(depth, stopping):
    """The six panels of the module docstring, saved to FIGURE_PATH."""
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.edgecolor": AXIS, "axes.grid": True, "axes.spines.top": False, "axes.spines.right": False,
                         "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK,
                         "legend.frameon": False, "legend.fontsize": 6.8, "lines.linewidth": 1.6})
    figure, axes = plt.subplots(2, 3, figsize=(12.5, 7.6), gridspec_kw=dict(wspace=0.30, hspace=0.42))
    (depth_axis, power_axis, cz_axis), (trajectory_axis, stopping_axis, gate_axis) = axes
    lengths = sorted({result["max_length"] for result in depth})
    rule_by_length = {result["max_length"]: result["rule"] for result in depth}

    # (a) one-qubit ratio against depth, with the two pre-registered predictions
    depth_axis.plot(lengths, [rule_by_length[length] for length in lengths], color=RULE_COLOR, linestyle="--", marker="x",
                    label="7.11 rule (bias ∝ 1/u)")
    depth_axis.axhline(SHOTS_ALONE_PREDICTION, color=INK, lw=0.8, linestyle=":", label="total shots alone (7.18)")
    for result in depth:
        offset = {"d1_T3_fz1": 1.2}.get(result["stem"], 0.0)       # the second dataset at depth 40 drawn beside the first
        depth_axis.errorbar(result["max_length"] + offset, result["one_qubit_ratio"], yerr=result["one_qubit_ratio_error"],
                            color=DEPTH_COLOR, marker="o", markersize=5, capsize=2.5, linestyle="none", zorder=4)
        cz_axis.plot(result["max_length"] + offset, result["cz_ratio"], color=CZ_COLOR, marker="o", markersize=5, linestyle="none")
    depth_axis.errorbar([], [], yerr=[], color=DEPTH_COLOR, marker="o", linestyle="none", capsize=2.5, label="fit (± one standard error)")
    depth_axis.legend(loc="upper right")

    # (b) the excess on log axes: power law against the rule
    if len(lengths) == 3:
        law = depth_power_law(depth)
        power_axis.errorbar(law["lengths"], law["excess"], yerr=law["excess_error"], color=DEPTH_COLOR, marker="o", markersize=5,
                            capsize=2.5, linestyle="none", zorder=4, label="fits (depth 40: mean of d0, d1)")
        dense = np.geomspace(20, 76, 50)
        power_axis.plot(dense, law["excess_amplitude"] * dense ** law["excess_exponent"], color=DEPTH_COLOR, lw=1.0,
                        label=f"weighted fit: excess ∝ L^{law['excess_exponent']:.2f}")
        power_axis.plot(lengths, [rule_by_length[length] - 1 for length in lengths], color=RULE_COLOR, linestyle="--", marker="x",
                        label=f"7.11 rule (σ ∝ L^{-law['resolution_exponent']:.2f})")
        power_axis.set_xscale("log"); power_axis.set_yscale("log")
        power_axis.set_yticks([0.2, 0.3, 0.5, 0.8]); power_axis.set_yticklabels(["0.2", "0.3", "0.5", "0.8"])
        power_axis.yaxis.set_minor_formatter(plt.NullFormatter())
        power_axis.legend(loc="lower left")
    power_axis.set_xticks([24, 40, 64]); power_axis.set_xticklabels(["24", "40", "64"]); power_axis.set_xlim(20, 76)
    power_axis.xaxis.set_minor_formatter(plt.NullFormatter())
    power_axis.set_xlabel("maximum sequence length L_max (log)"); power_axis.set_ylabel("one-qubit excess, ratio − 1 (log)")
    power_axis.set_title("(b) One-qubit excess, log axes (post hoc)")

    for axis, title in ((depth_axis, "(a) One-qubit mean ratio, 10⁶ shots"), (cz_axis, "(c) CZ–CZ ratio, 10⁶ shots")):
        axis.set_xticks([24, 40, 64]); axis.set_xlim(18, 70)
        axis.set_xlabel("maximum sequence length L_max"); axis.set_ylabel("incoherent weight / truth")
        axis.set_title(title)
    cz_axis.axhline(1.0, color=INK, lw=0.8)

    # (d) convergence of the depth fits; depth 40 from the strict cold fit, identical to T3 up to T3's stop
    strict_cold = next((row for row in stopping if (row["settings"], row["start"]) == ("strict", "cold")), None)
    t3_cold = next((row for row in stopping if (row["settings"], row["start"]) == ("T3", "cold")), None)
    curves = [(result["max_length"], result["trajectory"]) for result in depth
              if result["max_length"] != REFERENCE_LENGTH and result["trajectory"] is not None]
    if strict_cold is not None and strict_cold["trajectory"] is not None:
        curves.append((REFERENCE_LENGTH, strict_cold["trajectory"]))
    for length, (iterations, one_qubit, _) in sorted(curves):
        color = DEPTH_RAMP[length]
        trajectory_axis.plot(iterations, one_qubit, color=color, marker="o", markersize=2.5, label=f"L_max {length}")
        trajectory_axis.annotate(f"L {length}", (iterations[-1], one_qubit[-1]), xytext=(4, 0), textcoords="offset points",
                                 va="center", fontsize=7, color=INK)
    if t3_cold is not None:
        trajectory_axis.plot(t3_cold["outer_iterations"] - 1, t3_cold["one_qubit_ratio"], marker="D", markersize=5,
                             color=DEPTH_RAMP[REFERENCE_LENGTH], markeredgecolor="white", linestyle="none",
                             label="depth 40: where T3 stopped")
    trajectory_axis.axhline(1.0, color=INK, lw=0.8)
    trajectory_axis.set_xlabel("outer iteration"); trajectory_axis.set_ylabel("incoherent weight / truth")
    trajectory_axis.set_title("(d) Depth fits, per iteration (post hoc)")
    trajectory_axis.legend(loc="upper right")

    # (e) the stopping-rule check
    for row in stopping:
        color, style = SETTINGS_COLOR[row["settings"]], START_STYLE[row["start"]]
        if row["trajectory"] is not None:
            iterations, one_qubit, _ = row["trajectory"]
            stopping_axis.plot(iterations, one_qubit, color=color, linestyle=style, marker="o", markersize=2.5)
        else:
            stopping_axis.plot(row["outer_iterations"] - 1, row["one_qubit_ratio"], color=color, marker="D", markersize=5,
                               markeredgecolor="white", linestyle="none")
    stopping_axis.axhline(1.0, color=INK, lw=0.8)
    for settings, color in SETTINGS_COLOR.items():
        stopping_axis.plot([], [], color=color, label=f"{settings} rule")
    stopping_axis.plot([], [], color=SECONDARY_INK, linestyle="--", label="cold start")
    stopping_axis.plot([], [], color=SECONDARY_INK, linestyle="-", label="truth start")
    stopping_axis.plot([], [], color=SECONDARY_INK, marker="D", linestyle="none", label="end only (no trajectory stored)")
    stopping_axis.set_xlabel("outer iteration"); stopping_axis.set_ylabel("incoherent weight / truth")
    stopping_axis.set_title("(e) Stopping rule, d0 at L_max 40")
    stopping_axis.legend(loc="lower right", bbox_to_anchor=(1.0, 0.07), ncol=2)
    for axis in (trajectory_axis, stopping_axis):
        axis.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    # (f) per-gate ratios: one grey line per gate across depth, depth 40 the mean of d0 and d1
    if len(lengths) == 3:
        per_gate = np.array([np.mean([result["per_gate_ratio"][ONE_QUBIT] for result in depth if result["max_length"] == length], axis=0)
                             for length in lengths])
        for gate in range(per_gate.shape[1]):
            gate_axis.plot(lengths, per_gate[:, gate], color=GRID, lw=1.0, zorder=1)
        for index, length in enumerate(lengths):
            gate_axis.plot([length] * per_gate.shape[1], per_gate[index], color=DEPTH_RAMP[length], marker="o", markersize=5,
                           markeredgecolor="white", linestyle="none", zorder=3, label=f"L_max {length}")
        gate_axis.plot([], [], color=GRID, lw=1.0, label="one line per one-qubit gate")
        gate_axis.legend(loc="upper right")
    gate_axis.axhline(1.0, color=INK, lw=0.8)
    gate_axis.set_xticks([24, 40, 64]); gate_axis.set_xlim(18, 70)
    gate_axis.set_xlabel("maximum sequence length L_max"); gate_axis.set_ylabel("incoherent weight / truth")
    gate_axis.set_title("(f) Every one-qubit gate (post hoc)")

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=200, bbox_inches="tight")
    print(f"\nfigure: {FIGURE_PATH}")


def main():
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rehearsal-dir", type=Path, default=budget.DEFAULT_REHEARSAL_DIRECTORY)
    parser.add_argument("--design-run-dir", type=Path, default=budget.DEFAULT_DESIGN_RUN_DIRECTORY)
    parser.add_argument("--depth-dirs", type=Path, nargs=2, default=[DEFAULT_DEPTH_DIRECTORIES[24], DEFAULT_DEPTH_DIRECTORIES[64]],
                        metavar=("L24_DIR", "L64_DIR"), help="rehearsal folders of (2300, 24) and (2300, 64)")
    arguments = parser.parse_args()
    directories = dict(rehearsal=arguments.rehearsal_dir, design=arguments.design_run_dir)
    depth_directories = dict(zip((24, 64), arguments.depth_dirs))
    settings = json.loads((arguments.rehearsal_dir / "run.json").read_text())
    target_kraus = device_prior.target_gate_set(settings["gate_set"])["kraus"]
    truth = np.load(arguments.rehearsal_dir / "priors" / "x2.npz")
    signs, one_qubit_survival, cz_survival, other = budget.survival_masks(target_kraus)
    masks = (signs, one_qubit_survival, cz_survival, other)
    num_identifiable = json.loads((arguments.rehearsal_dir / "points" / f"N{NUM_CIRCUITS}_L{REFERENCE_LENGTH}_x2.json").read_text())["num_identifiable"]

    depth, depth_missing = depth_results(directories, depth_directories, truth, masks, num_identifiable)
    depth_classes, depth_overall = depth_reading(depth)
    stopping, stopping_missing = stopping_results(directories, truth, masks, num_identifiable)
    stopping_overall = stopping_reading(stopping)
    if depth_missing or stopping_missing:
        print(f"not fetched yet: {', '.join(depth_missing + stopping_missing)}\n")
    print_tables(depth, depth_classes, depth_overall, stopping, stopping_overall)
    plot(depth, stopping)


if __name__ == "__main__":
    main()
