"""What the Fisher information says about deeper designs at four qubits (FOUR_QUBIT_DEVICE.md 7.25): the design criteria
of Section 3.6 and checkpoint 1 at (2300, L_max) for L_max = 24, 40, 64, 96 and 128, priors x1 and x2, at the shots per
circuit of the old budget (430, 1e6 in total) and of the new one (4300, about 1e7). No fit; runs in seconds on the
design points fetched from Baldur (launcher steps round 1 of stage2_design.sh and `deep`).

Quantities per design point (each at its own prior, with the prior width tau = 2 tau0 of Section 3.3):
    worst / median vT    the largest and the median van Trees width of the 587 520 PTM elements, as 1.96 sigma (95 %
                         half-width), against delta = 1e-2. At m = 430 per element (`element_van_trees_at_run`); at
                         m = 4300 from the stored shot grid (`element_van_trees_sigma_max` / `_median`, 101 points from
                         10^1.5 to 10^6.5, interpolated linearly in log m). The grid values are exact van Trees widths;
                         the per-element widths at 4300 are not stored.
    worst LAN            the same for the data-only (LAN) width, which scales exactly as 1/sqrt(m).
    m_LAN / m            prior reliance (6.4): above 1, some elements reach delta only through the prior term.
    survival widths      median vT and median LAN width at m = 430 of the one-qubit and the CZ-CZ survival entries
                         (target +-1), the entries that carry the decay, and of all other entries.
    u                    mean resolution mu / sigma_LAN of the small Choi eigenvalues of the one-qubit gates and of
                         CZ-CZ (script 51), at m = 430; it scales as sqrt(m).
    rate resolution      smallest u over the small eigenvalues of the gates, the state and the measurement.
    conditioning         smallest relative Fisher eigenvalue lambda_min / lambda_max (Section 3.6: must be >> 1e-12).
    rare outcomes        share of outcomes with expected count m p < 5 at m = 430 (at 4300 it is lower).
    cost                 wall time and peak memory of the evaluation (Baldur; 1 core at 96 and 128, 2 cores below).

Gains per step are reported as the relative change of each width from one depth to the next.

Terms. vT: van Trees. LAN: local asymptotic normality. PTM: Pauli transfer matrix. delta: target 95 % half-width per
PTM element, 1e-2. m: shots per circuit. u: mu / sigma, with mu a small Choi eigenvalue.

Outputs: tables on stdout and figures/4q_deep_design.png:
(a) worst and median 1.96 sigma_vT against L_max at m = 430 and 4300, priors x2 and x1, with delta;
(b) median vT (solid) and LAN (dashed) width of the survival entries and of the other entries at m = 430, x2;
(c) prior reliance m_LAN / m at both shot levels;
(d) relative gain per step in L_max of the worst element width (vT, m = 4300), of the survival widths (LAN, the
    same at any m) and of u.

Usage:
    python 53_deep_design_4q.py [--design-run-dir ...]
"""
import argparse
import importlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import device_prior

depth_shots = importlib.import_module("51_depth_and_shots_4q")
budget = depth_shots.budget

STUDY_DIRECTORY = Path(__file__).resolve().parent.parent
FIGURE_PATH = STUDY_DIRECTORY / "figures" / "4q_deep_design.png"
NUM_CIRCUITS = 2300
DEPTHS = (24, 40, 64, 96, 128)
SHOT_LEVELS = (430, 4300)
DELTA, Z_95 = 1e-2, 1.96
SCALES = ("x2", "x1")
SCALE_STYLE = {"x2": "-", "x1": "--"}
SHOT_COLOR = {430: "#84b9f3", 4300: "#0f4a96"}
CLASS_COLOR = {"one-qubit survival": "#257de0", "CZ–CZ survival": "#f47230", "other entries": "#7a7a7a"}
INK, SECONDARY_INK, GRID, AXIS = budget.INK, budget.SECONDARY_INK, budget.GRID, budget.AXIS


def grid_value(point, key, num_shots):
    """A width stored on the shot grid of a design point (prior index 0, tau = 2 tau0) at num_shots, interpolated
    linearly in log m."""
    return float(np.interp(np.log10(num_shots), np.log10(point["shot_grid"]), point[key][0]))


def design_row(point_path, survival_masks):
    """Every quantity of the module docstring for one design point; None if the point is not there."""
    if not point_path.exists():
        return None
    point = np.load(point_path)
    summary = json.loads(point_path.with_suffix(".json").read_text())
    _, one_qubit_survival, cz_survival, other = survival_masks
    num_shots_run = summary["num_shots_run"]
    van_trees_at_run = point["element_van_trees_at_run"][0]
    lan_one_shot = point["element_lan_sigma_one_shot"]
    row = dict(max_length=summary["L_max"], scale=f"x{summary['scale']:.0f}", num_shots_run=num_shots_run,
               conditioning=summary["smallest_relative_eigenvalue"], rare_outcomes=summary["share_expected_counts_below_5"],
               rate_resolution={kind: values[0] for kind, values in summary["rate_resolution_at_run"].items()},
               hours=summary["wall_seconds"] / 3600, memory=summary["peak_memory_gigabytes"],
               survival_median={"one-qubit survival": float(np.median(van_trees_at_run[one_qubit_survival])),
                                "CZ–CZ survival": float(np.median(van_trees_at_run[cz_survival])),
                                "other entries": float(np.median(van_trees_at_run[other]))},
               survival_median_lan={name: float(np.median(lan_one_shot[mask]) / np.sqrt(num_shots_run)) for name, mask in
                                    [("one-qubit survival", one_qubit_survival), ("CZ–CZ survival", cz_survival), ("other entries", other)]})
    for num_shots in SHOT_LEVELS:
        worst_lan = float(lan_one_shot.max() / np.sqrt(num_shots))
        if num_shots == num_shots_run:
            worst_vt, median_vt = float(van_trees_at_run.max()), float(np.median(van_trees_at_run))
        else:
            worst_vt = grid_value(point, "element_van_trees_sigma_max", num_shots)
            median_vt = grid_value(point, "element_van_trees_sigma_median", num_shots)
        # m_LAN: 1.96 max_f sigma_LAN(1) / sqrt(m_LAN) = delta (6.4)
        m_lan = (Z_95 * lan_one_shot.max() / DELTA) ** 2
        row[num_shots] = dict(worst_vt=Z_95 * worst_vt, median_vt=Z_95 * median_vt, worst_lan=Z_95 * worst_lan,
                              prior_reliance=m_lan / num_shots)
    return row


def all_rows(design_run_directory, survival_masks):
    """{scale: {L_max: row}} for every evaluated (2300, L_max) point, with the mean resolutions of script 51."""
    resolution = depth_shots.resolution_against_depth(design_run_directory)
    rows = {}
    for scale in SCALES:
        for max_length in DEPTHS:
            row = design_row(design_run_directory / "points" / f"N{NUM_CIRCUITS}_L{max_length}_{scale}.npz", survival_masks)
            if row is None:
                continue
            row["mean_u"] = resolution[scale][max_length]
            rows.setdefault(scale, {})[max_length] = row
    return rows


def relative_gains(by_depth, quantity):
    """[(from, to, relative change)] of quantity(row) between consecutive evaluated depths."""
    depths = sorted(by_depth)
    return [(first, second, quantity(by_depth[second]) / quantity(by_depth[first]) - 1) for first, second in zip(depths, depths[1:])]


def print_tables(rows):
    """All tables on stdout."""
    for scale, by_depth in rows.items():
        print(f"\nPrior {scale}, (2300, L_max); widths as 1.96 sigma in 1e-3 (delta = 10)")
        print(f"{'L':>4s} {'worst vT 430':>12s} {'med vT 430':>10s} {'worst vT 4300':>13s} {'med vT 4300':>11s} {'worst LAN 430':>13s} "
              f"{'worst LAN 4300':>14s} {'mLAN/m 430':>10s} {'mLAN/m 4300':>11s} {'u 1Q':>5s} {'u CZ':>5s} {'min u gate/state/effect':>24s} "
              f"{'λmin/λmax':>9s} {'mp<5':>5s} {'eval':>9s}")
        for max_length, row in sorted(by_depth.items()):
            low, high = row[430], row[4300]
            rates = row["rate_resolution"]
            print(f"{max_length:4d} {1e3 * low['worst_vt']:12.2f} {1e3 * low['median_vt']:10.2f} {1e3 * high['worst_vt']:13.2f} "
                  f"{1e3 * high['median_vt']:11.2f} {1e3 * low['worst_lan']:13.2f} {1e3 * high['worst_lan']:14.2f} "
                  f"{low['prior_reliance']:10.2f} {high['prior_reliance']:11.3f} {row['mean_u'][0]:5.2f} {row['mean_u'][1]:5.2f} "
                  f"{rates['gate']:8.2f}/{rates['state']:.2f}/{rates['effect']:.2f} {row['conditioning']:9.1e} {100 * row['rare_outcomes']:4.1f}% "
                  f"{row['hours']:4.2f} h {row['memory']:.1f} GB")
        print("  median vT at m = 430 by kind of entry (1.96 sigma, 1e-3): " + "; ".join(
            f"L {length}: " + ", ".join(f"{name.split()[0]} {1e3 * Z_95 * value:.2f}" for name, value in row["survival_median"].items())
            for length, row in sorted(by_depth.items())))
        print("  median LAN at m = 430 by kind of entry (1.96 sigma, 1e-3): " + "; ".join(
            f"L {length}: " + ", ".join(f"{name.split()[0]} {1e3 * Z_95 * value:.2f}" for name, value in row["survival_median_lan"].items())
            for length, row in sorted(by_depth.items())))
        print("  relative change per step:")
        for label, quantity in [("worst vT, 430", lambda row: row[430]["worst_vt"]), ("worst vT, 4300", lambda row: row[4300]["worst_vt"]),
                                ("median vT, 4300", lambda row: row[4300]["median_vt"]),
                                ("1Q survival median", lambda row: row["survival_median"]["one-qubit survival"]),
                                ("CZ survival median", lambda row: row["survival_median"]["CZ–CZ survival"]),
                                ("other median", lambda row: row["survival_median"]["other entries"]),
                                ("1Q survival LAN", lambda row: row["survival_median_lan"]["one-qubit survival"]),
                                ("CZ survival LAN", lambda row: row["survival_median_lan"]["CZ–CZ survival"]),
                                ("u one-qubit", lambda row: row["mean_u"][0]), ("u CZ-CZ", lambda row: row["mean_u"][1])]:
            print(f"    {label:20s} " + "  ".join(f"{first}->{second}: {100 * change:+5.1f}%" for first, second, change in relative_gains(by_depth, quantity)))


def plot(rows):
    """The four panels of the module docstring, saved to FIGURE_PATH."""
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.edgecolor": AXIS, "axes.grid": True, "axes.spines.top": False, "axes.spines.right": False,
                         "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK,
                         "legend.frameon": False, "legend.fontsize": 6.8, "lines.linewidth": 1.6})
    figure, axes = plt.subplots(2, 2, figsize=(9.5, 7.2), gridspec_kw=dict(wspace=0.3, hspace=0.42))
    (width_axis, kind_axis), (reliance_axis, gain_axis) = axes
    for scale, by_depth in rows.items():
        depths = sorted(by_depth)
        for num_shots in SHOT_LEVELS:
            width_axis.plot(depths, [1e3 * by_depth[length][num_shots]["worst_vt"] for length in depths], color=SHOT_COLOR[num_shots],
                            linestyle=SCALE_STYLE[scale], marker="o", markersize=3.5)
            width_axis.plot(depths, [1e3 * by_depth[length][num_shots]["median_vt"] for length in depths], color=SHOT_COLOR[num_shots],
                            linestyle=SCALE_STYLE[scale], marker="o", markersize=2.5, lw=0.9, alpha=0.8)
            reliance_axis.plot(depths, [by_depth[length][num_shots]["prior_reliance"] for length in depths], color=SHOT_COLOR[num_shots],
                               linestyle=SCALE_STYLE[scale], marker="o", markersize=3.5)
    width_axis.set_yscale("log")
    width_axis.set_yticks([0.7, 1, 1.5, 2, 3, 4, 6], ["0.7", "1", "1.5", "2", "3", "4", "6"])
    width_axis.minorticks_off()
    width_axis.set_ylabel("1.96 σ_vT of a PTM element (10⁻³)")
    width_axis.set_title("(a) Worst (thick) and median (thin) element width")
    for num_shots in SHOT_LEVELS:
        width_axis.plot([], [], color=SHOT_COLOR[num_shots], label=f"m = {num_shots} ({NUM_CIRCUITS * num_shots:.1e} shots)")
    for scale in SCALES:
        width_axis.plot([], [], color=SECONDARY_INK, linestyle=SCALE_STYLE[scale], label=f"prior {scale}")
    width_axis.legend(loc="upper right", ncol=2)
    width_axis.annotate("δ = 10 (×10⁻³) is far above", xy=(0.02, 0.03), xycoords="axes fraction", color=SECONDARY_INK, fontsize=6.8)

    by_depth = rows["x2"]
    depths = sorted(by_depth)
    for name, color in CLASS_COLOR.items():
        kind_axis.plot(depths, [1e3 * Z_95 * by_depth[length]["survival_median"][name] for length in depths], color=color, marker="o",
                       markersize=3.5, label=name)
        kind_axis.plot(depths, [1e3 * Z_95 * by_depth[length]["survival_median_lan"][name] for length in depths], color=color, marker="o",
                       markersize=2.5, linestyle="--", lw=1.0)
    kind_axis.plot([], [], color=SECONDARY_INK, label="van Trees (with prior)")
    kind_axis.plot([], [], color=SECONDARY_INK, linestyle="--", lw=1.0, label="LAN (data only)")
    kind_axis.set_yscale("log")
    kind_axis.set_yticks([1, 1.5, 2, 3, 5, 8], ["1", "1.5", "2", "3", "5", "8"])
    kind_axis.minorticks_off()
    kind_axis.set_ylabel("median 1.96 σ at m = 430 (10⁻³)")
    kind_axis.set_title("(b) Median width by kind of entry (prior x2)")
    kind_axis.legend(loc="center", bbox_to_anchor=(0.6, 0.55), ncol=2)

    reliance_axis.axhline(1.0, color=INK, lw=0.8)
    reliance_axis.set_yscale("log")
    reliance_axis.set_ylabel("m_LAN / m (above 1: needs the prior)")
    reliance_axis.set_title("(c) Reliance on the prior")
    for num_shots in SHOT_LEVELS:
        reliance_axis.plot([], [], color=SHOT_COLOR[num_shots], label=f"m = {num_shots}")
    reliance_axis.legend(loc="upper right")

    steps = [f"{first}→{second}" for first, second in zip(depths, depths[1:])]
    positions = np.arange(len(steps))
    series = [("worst element, m 4300", lambda row: row[4300]["worst_vt"], SHOT_COLOR[4300], True),
              ("1Q survival, LAN median", lambda row: row["survival_median_lan"]["one-qubit survival"], CLASS_COLOR["one-qubit survival"], True),
              ("CZ–CZ survival, LAN median", lambda row: row["survival_median_lan"]["CZ–CZ survival"], CLASS_COLOR["CZ–CZ survival"], True),
              ("u one-qubit (rise)", lambda row: row["mean_u"][0], "#1a7a4c", False)]
    bar_width = 0.2
    for index, (label, quantity, color, is_width) in enumerate(series):
        changes = np.array([change for _, _, change in relative_gains(by_depth, quantity)])
        gain_axis.bar(positions + (index - 1.5) * bar_width, 100 * (-changes if is_width else changes), width=bar_width - 0.03,
                      color=color, label=label)
    gain_axis.set_xticks(positions, steps)
    gain_axis.set_xlabel("step in L_max (prior x2)")
    gain_axis.set_ylabel("gain per step (%): width shrink or u rise")
    gain_axis.set_title("(d) Diminishing returns")
    gain_axis.legend(loc="upper right")

    for axis in (width_axis, kind_axis, reliance_axis):
        axis.set_xticks(DEPTHS)
        axis.set_xlabel("maximum sequence length L_max (2300 circuits)")
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=200, bbox_inches="tight")
    print(f"\nfigure: {FIGURE_PATH}")


def main():
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--design-run-dir", type=Path, default=budget.DEFAULT_DESIGN_RUN_DIRECTORY)
    arguments = parser.parse_args()
    target_kraus = device_prior.target_gate_set("4QXYCZ")["kraus"]
    rows = all_rows(arguments.design_run_dir, budget.survival_masks(target_kraus))
    print_tables(rows)
    plot(rows)


if __name__ == "__main__":
    main()
