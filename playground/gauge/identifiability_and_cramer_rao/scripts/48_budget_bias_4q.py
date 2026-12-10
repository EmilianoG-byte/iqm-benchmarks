"""The one-qubit bias at larger shot budgets (FOUR_QUBIT_DEVICE.md 7.16): analysis of the budget-scan fits.
Runs on the laptop in seconds, on fits fetched from Baldur (fetch.sh without --light); no fit is run here.

The question. Under the budget of 1e6 shots the one-qubit gates come out with about 1.42 times the truth's incoherent
weight (7.11), and no design within the budget changes that much (7.15). Would a larger budget, up to 1e7, remove the
bias, and at which design? The diagnostic fits measured the bias only up to m = 1720 at (2300, 40): the excess fell as
m^(-0.42 +- 0.07) and stayed at about 2 sigma per gate, so error bars did not improve. Three fits extend that scan:

    (2300, 40) at m = 2150 (5 x 430, 4.9e6 shots)    REHEARSAL_DIR/fits/d0_T3_m5x_fz1
    (2300, 40) at m = 4300 (10 x 430, 9.9e6 shots)   REHEARSAL_DIR/fits/d0_T3_m10x_fz1
    (3500, 40) at m = 2800 (10 x 280, 9.8e6 shots)   BUDGET_DIR/fits/d0_T3_m10x_fz1

all on the rehearsal truth (prior x2, seed 42), dataset 0, freeze 1, T3, like the diagnostic fit at m = 1720.

Pre-registered expectation (2026-12-09, before the run; numbers from `budget_predictions` below):
- One-qubit ratio w(estimate) / w(truth), mean over the 8 one-qubit gates:
      design, m       empirical rule of 7.11      measured scaling m^-alpha from 1.42 at m = 430, alpha 0.35-0.49
      (2300, 40) 2150      1.19                     1.19-1.24
      (2300, 40) 4300      1.14                     1.14-1.19
      (3500, 40) 2800      1.11 (design-prior widths; the truth's follow from the budget_truth_point job)
  The statistical error of one fit's one-qubit mean ratio is about +-0.01 at these shots [Inferred: the per-gate
  spread 0.46e-3 at m = 430 (7.14), scaled with 1/sqrt(m) at (2300, 40) and with the LAN width at (3500, 40), over
  sqrt(8) gates assumed independent].
- Excess in units of the LAN width, summed over mu_2..mu_4 per gate: about 2 if the rule holds (7.11: 1.94-2.18 at
  mean u 1.6-3.1). The fits reach mean u of 3.5, 5.0 and about 6, the range where CZ-CZ was never inflated (7.11); a sum
  well below 1 would mean that the bias does not stay at 2 sigma once the rates are resolved.
- Reading, for the two fits at about 1e7 shots:
      "shots work"   ratio <= 1.10 and excess below 1 sigma: a ten-fold budget removes the bias, error bars included;
      "rule holds"   ratio within 0.03 of the rule and excess about 2 sigma: the relative bias falls to 11-14 %, but
                     the one-qubit error bars stay off by about 2 sigma at any budget;
      "worse"        ratio above the measured-scaling band: a larger budget helps less than predicted.

Terms. Choi eigenvalues mu_1 >= mu_2 >= ... of a gate (normalized Choi matrix); incoherent weight w = 1 - mu_1 =
mu_2 + mu_3 + mu_4 in the rank-4 model. sigma_k: LAN (local asymptotic normality, Fisher information only) width of mu_k
at the truth and the fit's m (the stored one-shot width over sqrt(m), exact for LAN). Resolution u = mu / sigma.
Coverage: share of the one-qubit survival entries (PTM entries where the target maps a Pauli to +- a Pauli) within
+-1.96 van Trees widths at the design prior, divided by sqrt(m / m_run), as in 7.11 (a lower bound on the width).

Statistical errors (added 2026-12-09, after the m5x fit) [Inferred]: from the two datasets at m = 430, the spread of
one dataset per gate is sqrt(mean over gates of (e_d0 - e_d1)^2 / 2) for the one-qubit gates and |e_d0 - e_d1| / sqrt(2)
for CZ-CZ (one pair only). In units of sigma it is taken as independent of m and N; for the ratio it is scaled with the
mean one-shot LAN width of the gate and 1/sqrt(m). One-qubit means divide by sqrt(8) (gates assumed independent).

Outputs: a table on stdout and figures/4q_budget_bias.png:
(a) one-qubit ratio against the total number of shots, with the rule and the measured-scaling band;
(b) excess in units of the LAN width against the mean resolution, one-qubit gates and CZ-CZ, one standard error;
(c) coverage of the one-qubit and of the CZ-CZ survival entries against the total number of shots.
In (a) and (c) the (3500, 40) points are drawn 15 % to the right of their total, which is within 1 % of (2300, 40)'s.

Usage:
    python 48_budget_bias_4q.py [--rehearsal-dir ../data/rehearsal_4q/2026-12-03_provisional]
                                [--budget-dir ../data/rehearsal_4q/2026-12-09_N3500_L40]
"""
import argparse
import importlib
import json
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import device_prior
import ptm_design

rehearsal = importlib.import_module("35_rehearsal_4q")

STUDY_DIRECTORY = Path(__file__).resolve().parent.parent
DEFAULT_REHEARSAL_DIRECTORY = STUDY_DIRECTORY / "data" / "rehearsal_4q" / "2026-12-03_provisional"
DEFAULT_BUDGET_DIRECTORY = STUDY_DIRECTORY / "data" / "rehearsal_4q" / "2026-12-09_N3500_L40"
DEFAULT_DESIGN_RUN_DIRECTORY = STUDY_DIRECTORY / "data" / "design_4q" / "2026-12-03_provisional"
FIGURE_PATH = STUDY_DIRECTORY / "figures" / "4q_budget_bias.png"
NUM_ONE_QUBIT_GATES, CZ_GATE, MAX_LENGTH = 8, 8, 40
NORMAL_95 = 1.96
RULE_BIAS_PER_EIGENVALUE = np.array([1.05, 0.67, 0.30])     # 7.11: mean excess of mu_2, mu_3, mu_4 in units of sigma
RULE_RANGE = (1.5, 3.2)                                     # mean one-qubit u where the rule was measured (7.11)
REFERENCE_RATIO, REFERENCE_SHOTS = 1.42, 430                # 7.11: the two fits at (2300, 40), m_run
SCALING_EXPONENTS = (0.35, 0.42, 0.49)                      # 7.11: excess proportional to m^-alpha, alpha 0.42 +- 0.07
TARGET_RATIO = 1.10
REFERENCE_PAIR = ("d0_T3_fz1", "d1_T3_fz1")                 # the two datasets at m = 430 that set the statistical errors
SHOT_RANGE = (5e5, 3e7)

# (folder key, fit stem, number of circuits N, shots per circuit m); folders: "rehearsal" (2300, 40), "budget" (3500, 40)
FITS = [("rehearsal", "d0_T3_fz1", 2300, 430), ("rehearsal", "d1_T3_fz1", 2300, 430), ("rehearsal", "d0_T3_m4x_fz1", 2300, 1720),
        ("rehearsal", "d0_T3_m5x_fz1", 2300, 2150), ("rehearsal", "d0_T3_m10x_fz1", 2300, 4300), ("budget", "d0_T3_m10x_fz1", 3500, 2800)]

# Reference palette of the report figures (dataviz reference palette, light mode); markers carry the design as well
INK, SECONDARY_INK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DESIGN_STYLE = {2300: dict(color="#257de0", marker="o"), 3500: dict(color="#00b894", marker="s")}
CZ_COLOR = "#f47230"
DISPLAY_SHIFT = {2300: 1.0, 3500: 1.15}      # (3500, 40) drawn 15 % to the right in (a) and (c): its total is within 1 % of (2300, 40)'s


def small_eigenvalues(kraus):
    """mu_2, mu_3, mu_4 of every gate, (num_gates, 3)."""
    return np.asarray(ptm_design.choi_eigenvalues(jnp.asarray(kraus)))[:, 1:4]


def eigenvalue_widths(rehearsal_directory: Path, design_run_directory: Path, num_circuits: int, max_length: int = MAX_LENGTH):
    """Small Choi eigenvalues and their one-shot LAN widths at the truth for (num_circuits, max_length), (9, 3) each, and
    the source: the rehearsal folder's point at the truth if present, else the design run's point at the design prior."""
    label = f"N{num_circuits}_L{max_length}_x2.npz"
    for path, source in [(rehearsal_directory / "points" / label, "truth"), (design_run_directory / "points" / label, "design prior")]:
        if path.exists():
            point = np.load(path)
            is_gate = point["small_eigenvalue_kinds"] == "gate"
            return (point["small_eigenvalue_values"][is_gate].reshape(9, 3),
                    point["small_eigenvalue_lan_sigma_one_shot"][is_gate].reshape(9, 3), source)
    raise FileNotFoundError(f"no point {label} in {rehearsal_directory} or {design_run_directory}")


def rule_ratio(eigenvalues, one_shot_width, num_shots):
    """One-qubit ratio predicted by the empirical rule of 7.11 at num_shots shots per circuit."""
    width = one_shot_width[:NUM_ONE_QUBIT_GATES] / np.sqrt(num_shots)
    return float((1 + (width * RULE_BIAS_PER_EIGENVALUE).sum(axis=1) / eigenvalues[:NUM_ONE_QUBIT_GATES].sum(axis=1)).mean())


def budget_predictions(directories):
    """The pre-registered numbers of the module docstring, recomputed from the stored widths."""
    rows = []
    for folder, num_circuits, num_shots in dict.fromkeys((folder, num_circuits, num_shots) for folder, _, num_circuits, num_shots in FITS):
        eigenvalues, one_shot_width, source = eigenvalue_widths(directories[folder], directories["design"], num_circuits)
        scaling = [1 + (REFERENCE_RATIO - 1) * (num_shots / REFERENCE_SHOTS) ** -exponent for exponent in SCALING_EXPONENTS] \
            if num_circuits == 2300 else [np.nan] * 3
        rows.append(dict(N=num_circuits, m=num_shots, rule=rule_ratio(eigenvalues, one_shot_width, num_shots), widths=source,
                         scaling_low=min(scaling), scaling_high=max(scaling)))
    return rows


def survival_masks(target_kraus):
    """Survival signs s_i and the masks of the one-qubit survival entries, of the CZ-CZ survival entries and of all
    other entries."""
    signs = rehearsal.survival_signs(target_kraus)
    gate_of_element = np.repeat(np.arange(target_kraus.shape[0]), signs.size // target_kraus.shape[0])
    one_qubit_survival = (signs != 0) & (gate_of_element < NUM_ONE_QUBIT_GATES)
    cz_survival = (signs != 0) & (gate_of_element == CZ_GATE)
    return signs, one_qubit_survival, cz_survival, signs == 0


def analyse_fit(directories, folder, stem, num_circuits, num_shots, truth_kraus, signs, one_qubit_survival, cz_survival, other,
                max_length=MAX_LENGTH):
    """Ratio, excess in sigma units, resolution and coverage of one fit at the design (num_circuits, max_length); None if
    the fit is not there. The per-gate arrays (ratio, summed excess, mean one-shot width) feed `add_statistical_errors`."""
    fit_path = directories[folder] / "fits" / f"{stem}.npz"
    if not fit_path.exists():
        return None
    arrays, summary = np.load(fit_path), json.loads(fit_path.with_suffix(".json").read_text())
    _, one_shot_width, width_source = eigenvalue_widths(directories[folder], directories["design"], num_circuits, max_length)
    eigenvalues = small_eigenvalues(truth_kraus)             # always the truth's own; the point may be the design prior's
    width = one_shot_width / np.sqrt(num_shots)
    excess_in_sigma = ((small_eigenvalues(arrays["estimate_kraus"]) - eigenvalues) / width).sum(axis=1)
    ratio = rehearsal.incoherent_weight_per_gate(arrays["estimate_kraus"]) / rehearsal.incoherent_weight_per_gate(truth_kraus)
    design_point = np.load(directories["design"] / "points" / f"N{num_circuits}_L{max_length}_x2.npz")
    run_shots = json.loads((directories["design"] / "points" / f"N{num_circuits}_L{max_length}_x2.json").read_text())["num_shots_run"]
    van_trees_width = design_point["element_van_trees_at_run"][0] / np.sqrt(num_shots / run_shots)
    z = arrays["errors"] / van_trees_width
    return dict(design=num_circuits, stem=stem, m=num_shots, total_shots=num_circuits * num_shots, widths=width_source,
                one_qubit_ratio=float(ratio[:NUM_ONE_QUBIT_GATES].mean()), cz_ratio=float(ratio[CZ_GATE]),
                one_qubit_excess_sigma=float(excess_in_sigma[:NUM_ONE_QUBIT_GATES].mean()), cz_excess_sigma=float(excess_in_sigma[CZ_GATE]),
                one_qubit_mean_u=float((eigenvalues / width)[:NUM_ONE_QUBIT_GATES].mean()), cz_mean_u=float((eigenvalues / width)[CZ_GATE].mean()),
                coverage_one_qubit_survival=float(np.mean(np.abs(z[one_qubit_survival]) <= NORMAL_95)),
                coverage_cz_survival=float(np.mean(np.abs(z[cz_survival]) <= NORMAL_95)),
                coverage_other=float(np.mean(np.abs(z[other]) <= NORMAL_95)),
                per_gate_ratio=ratio, per_gate_excess_sigma=excess_in_sigma, per_gate_one_shot_width=one_shot_width.mean(axis=1),
                mean_decay_z=float(np.mean(-signs[one_qubit_survival] * z[one_qubit_survival])),
                fit_hours=summary["fit_seconds"] / 3600, outer_iterations=summary["num_outer_iterations"],
                stopped_on_tolerance=summary["stopped_on_tolerance"])


def add_statistical_errors(results):
    """One standard error of the one-qubit mean ratio, of the one-qubit mean summed excess and of the CZ-CZ summed
    excess for every fit, from the spread of the two datasets at m = 430 (module docstring). NaN without the pair."""
    pair = {result["stem"]: result for result in results if result["design"] == 2300 and result["stem"] in REFERENCE_PAIR}
    if len(pair) < 2:
        for result in results:
            result.update(one_qubit_ratio_error=np.nan, one_qubit_excess_error=np.nan, cz_excess_error=np.nan)
        return
    first, second = (pair[stem] for stem in REFERENCE_PAIR)
    one_qubit = slice(0, NUM_ONE_QUBIT_GATES)
    excess_spread = np.sqrt(np.mean((first["per_gate_excess_sigma"] - second["per_gate_excess_sigma"])[one_qubit] ** 2) / 2)
    cz_spread = abs(first["per_gate_excess_sigma"][CZ_GATE] - second["per_gate_excess_sigma"][CZ_GATE]) / np.sqrt(2)
    ratio_spread_per_gate = np.abs(first["per_gate_ratio"] - second["per_gate_ratio"])[one_qubit] / np.sqrt(2)
    for result in results:
        scale = result["per_gate_one_shot_width"][one_qubit] / first["per_gate_one_shot_width"][one_qubit] * np.sqrt(first["m"] / result["m"])
        result.update(one_qubit_ratio_error=float(np.sqrt(np.mean((ratio_spread_per_gate * scale) ** 2)) / np.sqrt(NUM_ONE_QUBIT_GATES)),
                      one_qubit_excess_error=float(excess_spread / np.sqrt(NUM_ONE_QUBIT_GATES)), cz_excess_error=float(cz_spread))


def reading(result, prediction):
    """Outcome class of the docstring for a fit at about 1e7 shots."""
    if result["one_qubit_ratio"] <= TARGET_RATIO and result["one_qubit_excess_sigma"] < 1:
        return "shots work"
    upper = prediction["scaling_high"] if np.isfinite(prediction["scaling_high"]) else prediction["rule"] + 0.03
    if result["one_qubit_ratio"] > upper + 0.02:
        return "worse"
    if abs(result["one_qubit_ratio"] - prediction["rule"]) <= 0.03 and result["one_qubit_excess_sigma"] > 1.5:
        return "rule holds"
    return "between the classes"


def print_tables(results, predictions):
    print("pre-registered predictions (widths at the truth where available, else at the design prior):")
    for prediction in predictions:
        print(f"  ({prediction['N']}, 40) m {prediction['m']:5d}: rule {prediction['rule']:.3f} ({prediction['widths']}); "
              f"measured scaling {prediction['scaling_low']:.3f}-{prediction['scaling_high']:.3f}")
    print(f"\n{'fit':26s} {'M':>8s} {'1Q ratio':>13s} {'1Q exc/σ':>11s} {'1Q u':>5s} {'CZ ratio':>8s} {'CZ exc/σ':>11s} {'CZ u':>5s} "
          f"{'cov 1Q surv':>11s} {'cov CZ surv':>11s} {'cov other':>9s} {'z decay':>7s} {'fit':>12s}  reading")
    for result in results:
        prediction = next(row for row in predictions if (row["N"], row["m"]) == (result["design"], result["m"]))
        label = reading(result, prediction) if result["total_shots"] > 5e6 else ""
        print(f"({result['design']}, 40) {result['stem']:15s} {result['total_shots']:8.1e} {result['one_qubit_ratio']:6.3f}±{result['one_qubit_ratio_error']:.3f} "
              f"{result['one_qubit_excess_sigma']:5.2f}±{result['one_qubit_excess_error']:.2f} {result['one_qubit_mean_u']:5.2f} {result['cz_ratio']:8.3f} "
              f"{result['cz_excess_sigma']:5.2f}±{result['cz_excess_error']:.2f} {result['cz_mean_u']:5.2f} {100 * result['coverage_one_qubit_survival']:10.1f}% "
              f"{100 * result['coverage_cz_survival']:10.1f}% {100 * result['coverage_other']:8.1f}% "
              f"{result['mean_decay_z']:7.2f} {result['fit_hours']:5.2f} h/{result['outer_iterations']:2d}{'' if result['stopped_on_tolerance'] else '*'}  {label}")
    print("exc/σ: excess summed over mu_2..mu_4 in units of the LAN width at the fit's m; ±: one standard error from the "
          "d0/d1 spread at m = 430; cov: within +-1.96 sigma_vT (design prior, scaled to m); z decay: mean decay-signed "
          "error of the one-qubit survival entries in vT units; *: stopped at the iteration cap")


def plot(results, directories):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.edgecolor": AXIS, "axes.grid": True, "axes.spines.top": False, "axes.spines.right": False,
                         "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK,
                         "legend.frameon": False, "legend.fontsize": 6.5, "lines.linewidth": 1.4})
    figure, (ratio_axis, sigma_axis, coverage_axis) = plt.subplots(1, 3, figsize=(12.5, 3.6), gridspec_kw=dict(wspace=0.38))
    total_shots = np.geomspace(*SHOT_RANGE, 100)
    for num_circuits, folder in [(2300, "rehearsal"), (3500, "budget")]:
        eigenvalues, one_shot_width, source = eigenvalue_widths(directories[folder], directories["design"], num_circuits)
        style = DESIGN_STYLE[num_circuits]
        ratio_axis.plot(total_shots, [rule_ratio(eigenvalues, one_shot_width, total / num_circuits) for total in total_shots],
                        color=style["color"], lw=1.0, linestyle="--", label=f"rule, ({num_circuits}, 40) ({source} widths)")
    band = [[1 + (REFERENCE_RATIO - 1) * (total / 2300 / REFERENCE_SHOTS) ** -exponent for total in total_shots] for exponent in (SCALING_EXPONENTS[0], SCALING_EXPONENTS[-1])]
    ratio_axis.fill_between(total_shots, band[0], band[1], color=GRID, lw=0, label="measured scaling, (2300, 40), α 0.35–0.49")
    for result in results:
        style = DESIGN_STYLE[result["design"]]
        shown_shots = result["total_shots"] * DISPLAY_SHIFT[result["design"]]
        ratio_axis.errorbar(shown_shots, result["one_qubit_ratio"], yerr=result["one_qubit_ratio_error"], linestyle="none",
                            markersize=7, markeredgecolor="white", elinewidth=1.0, capsize=2.5, **style)
        coverage_axis.plot(shown_shots, 100 * result["coverage_one_qubit_survival"], linestyle="none", markersize=7, markeredgecolor="white", zorder=4, **style)
        coverage_axis.plot(shown_shots, 100 * result["coverage_cz_survival"], linestyle="none", marker=style["marker"], color=CZ_COLOR,
                           markersize=6, markeredgecolor="white")
        sigma_axis.errorbar(result["one_qubit_mean_u"], result["one_qubit_excess_sigma"], yerr=result["one_qubit_excess_error"], linestyle="none",
                            markersize=7, markeredgecolor="white", elinewidth=1.0, capsize=2.5, **style)
        sigma_axis.errorbar(result["cz_mean_u"], result["cz_excess_sigma"], yerr=result["cz_excess_error"], linestyle="none", marker=style["marker"],
                            color=CZ_COLOR, markersize=6, markeredgecolor="white", elinewidth=1.0, capsize=2.5)
    for num_circuits, style in DESIGN_STYLE.items():
        ratio_axis.plot([], [], linestyle="none", markersize=7, label=f"fits at ({num_circuits}, 40)", **style)
    ratio_axis.axhline(TARGET_RATIO, color=SECONDARY_INK, lw=0.8, linestyle=":", label="target 1.10")
    ratio_axis.axvline(1e6, color=INK, lw=0.8, label="budget 10⁶")
    ratio_axis.set_xscale("log")
    ratio_axis.set_xlabel("total shots")
    ratio_axis.set_ylabel("one-qubit incoherent weight / truth")
    ratio_axis.set_title("(a) One-qubit bias against the budget")
    ratio_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)

    sigma_axis.axvspan(*RULE_RANGE, color=GRID, zorder=0, label="range where the 2σ rule was measured")
    sigma_axis.axhline(2.0, color=SECONDARY_INK, lw=0.8, linestyle="--", label="2σ rule (one-qubit gates)")
    sigma_axis.axhline(0, color=AXIS, lw=0.8)
    sigma_axis.plot([], [], linestyle="none", marker="o", color=DESIGN_STYLE[2300]["color"], label="one-qubit gates, mean")
    sigma_axis.plot([], [], linestyle="none", marker="o", color=CZ_COLOR, label="CZ–CZ")
    sigma_axis.set_xlabel("mean resolution u at the truth")
    sigma_axis.set_ylabel("excess, summed over μ₂..μ₄ (σ)")
    sigma_axis.set_title("(b) Does the bias stay at 2σ?")
    sigma_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)

    coverage_axis.axhline(95, color=SECONDARY_INK, lw=0.8, linestyle="--", label="nominal 95 %")
    coverage_axis.axvline(1e6, color=INK, lw=0.8)
    coverage_axis.plot([], [], linestyle="none", marker="o", color=DESIGN_STYLE[2300]["color"], label="one-qubit survival entries (2040)")
    coverage_axis.plot([], [], linestyle="none", marker="o", color=CZ_COLOR, label="CZ–CZ survival entries (255)")
    coverage_axis.set_xscale("log")
    coverage_axis.set_xlim(*SHOT_RANGE)
    ratio_axis.set_xlim(*SHOT_RANGE)
    coverage_axis.set_ylim(0, 100)
    coverage_axis.set_xlabel("total shots")
    coverage_axis.set_ylabel("survival entries within ±1.96σ_vT (%)")
    coverage_axis.set_title("(c) Error bars of the survival entries")
    coverage_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17))
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=200, bbox_inches="tight")
    print(f"\nfigure: {FIGURE_PATH}")


def main():
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rehearsal-dir", type=Path, default=DEFAULT_REHEARSAL_DIRECTORY)
    parser.add_argument("--budget-dir", type=Path, default=DEFAULT_BUDGET_DIRECTORY)
    parser.add_argument("--design-run-dir", type=Path, default=DEFAULT_DESIGN_RUN_DIRECTORY)
    arguments = parser.parse_args()
    directories = dict(rehearsal=arguments.rehearsal_dir, budget=arguments.budget_dir, design=arguments.design_run_dir)
    settings = json.loads((arguments.rehearsal_dir / "run.json").read_text())
    target_kraus = device_prior.target_gate_set(settings["gate_set"])["kraus"]
    truth_kraus = np.load(arguments.rehearsal_dir / "priors" / "x2.npz")["kraus"]
    signs, one_qubit_survival, cz_survival, other = survival_masks(target_kraus)
    predictions = budget_predictions(directories)
    results = [result for folder, stem, num_circuits, num_shots in FITS
               if (result := analyse_fit(directories, folder, stem, num_circuits, num_shots, truth_kraus, signs, one_qubit_survival, cz_survival, other))]
    add_statistical_errors(results)
    missing = [f"{folder}/{stem}" for folder, stem, _, _ in FITS if not (directories[folder] / "fits" / f"{stem}.npz").exists()]
    if missing:
        print(f"not fetched yet: {', '.join(missing)}\n")
    print_tables(results, predictions)
    plot(results, directories)


if __name__ == "__main__":
    main()
