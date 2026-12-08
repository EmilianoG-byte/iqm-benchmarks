"""How well every evaluated four-qubit design resolves the small Choi eigenvalues of the gates (FOUR_QUBIT_DEVICE.md 7.13).
Reads the design evaluations of script 34 (points/*.npz and .json); runs on the laptop in seconds; no fit.

Why. The one-qubit gates of the rehearsal fits carry too much incoherent weight, about 2 sigma per gate (7.11), with sigma
the LAN (data-only) width of the gate's three small Choi eigenvalues mu_2..mu_4. If that rule held for every design, the
relative bias would fall with the resolution u = mu / sigma(m_run). At a fixed total of shots M = N m,

    u^2 = mu^2 * m * I(N, L) = mu^2 * M * I(N, L) / N,

with I(N, L) = 1 / sigma_1^2 the information on the eigenvalue from one shot of every circuit (sigma_1: the stored
one-shot width `small_eigenvalue_lan_sigma_one_shot`, which scales exactly as 1 / sqrt(m)). So at a fixed budget the
split between circuits and shots matters only through I / N, the information per circuit: if it rises with N, more
circuits (and fewer shots each) resolve the rates better. [Derived here.]

Caveat (7.13): the 2-sigma rule was measured at one design, varying m only, and it does not hold at two qubits at the
same u. A larger u at another design is therefore not proof of a smaller bias; only a fit at that design is.

Columns per design and prior: m_run; N L_max relative to the chosen (2300, 40) (fit time scales about with it, 6.8, an
inference); information per circuit on the one-qubit eigenvalues, mean over them; mean and smallest u of the one-qubit
eigenvalues and mean u of CZ-CZ at m_run; the one-qubit ratio the rule predicts (1 + sum_k b_k sigma_k / sum_k mu_k,
b = (1.05, 0.67, 0.30), established for mean u in [1.5, 3.2]; "*" outside); 1.96 x the worst van Trees and LAN width at
m_run; the smallest relative Fisher eigenvalue (conditioning); the share of outcomes with expected count below 5.

Outputs: the table on stdout and figures/4q_design_rate_resolution.png:
(a) information per circuit on the one-qubit eigenvalues against N, one line per (L_max, prior);
(b) mean one-qubit u at the full budget against N L_max, with the range where the rule was established.

Usage:
    python 47_design_rate_resolution_4q.py [--design-run-dir ../data/design_4q/2026-12-03_provisional]
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

STUDY_DIRECTORY = Path(__file__).resolve().parent.parent
DEFAULT_DESIGN_RUN_DIRECTORY = STUDY_DIRECTORY / "data" / "design_4q" / "2026-12-03_provisional"
FIGURE_PATH = STUDY_DIRECTORY / "figures" / "4q_design_rate_resolution.png"
NUM_ONE_QUBIT_GATES = 8
NUM_GATES = 9
CHOSEN_DESIGN = (2300, 40)
RULE_BIAS_PER_EIGENVALUE = np.array([1.05, 0.67, 0.30])     # 7.11: mean excess of mu_2, mu_3, mu_4 in units of sigma
RULE_RANGE = (1.5, 3.2)                                     # mean one-qubit u where the rule was measured (7.11)

# Reference palette of the report figures (dataviz reference palette, light mode): blue ramp for the prior scale
INK, SECONDARY_INK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PRIOR_COLORS = {1.0: "#9ec5f4", 2.0: "#257de0", 4.0: "#0b3d7a"}
DEPTH_MARKERS = {24: "v", 40: "o", 64: "^"}


def design_rows(design_run_directory: Path):
    """One dict per evaluated (design, prior), from points/N<N>_L<L>_x<scale>.npz and .json."""
    rows = []
    for npz_path in sorted((design_run_directory / "points").glob("N*_L*_x*.npz")):
        point, summary = np.load(npz_path), json.loads(npz_path.with_suffix(".json").read_text())
        is_gate = point["small_eigenvalue_kinds"] == "gate"
        eigenvalues = point["small_eigenvalue_values"][is_gate].reshape(NUM_GATES, 3)
        one_shot_width = point["small_eigenvalue_lan_sigma_one_shot"][is_gate].reshape(NUM_GATES, 3)
        num_circuits, depth, shots = summary["N"], summary["L_max"], summary["num_shots_run"]
        width_at_run = one_shot_width / np.sqrt(shots)
        resolution = eigenvalues / width_at_run
        one_qubit = slice(0, NUM_ONE_QUBIT_GATES)
        predicted = 1 + (width_at_run[one_qubit] * RULE_BIAS_PER_EIGENVALUE).sum(axis=1) / eigenvalues[one_qubit].sum(axis=1)
        mean_u = resolution[one_qubit].mean()
        rows.append(dict(N=num_circuits, L_max=depth, scale=float(summary["scale"]), m_run=shots,
                         relative_fit_cost=num_circuits * depth / (CHOSEN_DESIGN[0] * CHOSEN_DESIGN[1]),
                         information_per_circuit=float((1 / one_shot_width[one_qubit] ** 2).mean() / num_circuits),
                         one_qubit_mean_u=float(mean_u), one_qubit_min_u=float(resolution[one_qubit].min()),
                         cz_mean_u=float(resolution[NUM_ONE_QUBIT_GATES:].mean()),
                         rule_ratio=float(predicted.mean()), rule_extrapolated=not RULE_RANGE[0] <= mean_u <= RULE_RANGE[1],
                         worst_vt=1.96 * summary["worst_vt_at_run"], worst_lan=1.96 * summary["worst_lan_at_run"],
                         smallest_relative_eigenvalue=summary["smallest_relative_eigenvalue"],
                         share_counts_below_5=summary["share_expected_counts_below_5"]))
    return rows


def print_table(rows):
    header = (f"{'design':>12s} {'prior':>5s} {'m':>5s} {'NL rel':>6s} {'info/circ':>9s} {'1Q u mean':>9s} {'1Q u min':>8s} "
              f"{'CZ u':>6s} {'rule 1Q':>8s} {'vT worst':>8s} {'LAN worst':>9s} {'lam min':>8s} {'mp<5':>6s}")
    print(header)
    for row in sorted(rows, key=lambda row: (row["N"], row["L_max"], row["scale"])):
        flag = "*" if row["rule_extrapolated"] else " "
        print(f"{'(' + str(row['N']) + ', ' + str(row['L_max']) + ')':>12s} {'x' + format(row['scale'], 'g'):>5s} {row['m_run']:5d} "
              f"{row['relative_fit_cost']:6.2f} {row['information_per_circuit']:9.3f} {row['one_qubit_mean_u']:9.2f} {row['one_qubit_min_u']:8.2f} "
              f"{row['cz_mean_u']:6.2f} {row['rule_ratio']:7.2f}{flag} {row['worst_vt']:8.1e} {row['worst_lan']:9.1e} "
              f"{row['smallest_relative_eigenvalue']:8.1e} {100 * row['share_counts_below_5']:5.0f}%")
    print("info/circ: one-shot information on a one-qubit small eigenvalue per circuit; rule 1Q: predicted one-qubit ratio "
          "(* outside the measured range of mean u); vT / LAN worst: 1.96 sigma at m_run; lam min: smallest relative Fisher "
          "eigenvalue; mp<5: share of outcomes with expected count below 5.")


def plot(rows):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.edgecolor": AXIS, "axes.grid": True, "axes.spines.top": False, "axes.spines.right": False,
                         "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK,
                         "legend.frameon": False, "legend.fontsize": 6.5, "lines.linewidth": 1.4})
    figure, (information_axis, resolution_axis) = plt.subplots(1, 2, figsize=(9, 3.3), gridspec_kw=dict(wspace=0.3))
    for (depth, scale) in sorted({(row["L_max"], row["scale"]) for row in rows}):
        selected = sorted((row for row in rows if row["L_max"] == depth and row["scale"] == scale), key=lambda row: row["N"])
        style = dict(color=PRIOR_COLORS.get(scale, SECONDARY_INK), marker=DEPTH_MARKERS.get(depth, "s"), markersize=6,
                     markeredgecolor="white", markeredgewidth=0.6, label=f"L_max {depth}, ×{scale:g}")
        information_axis.plot([row["N"] for row in selected], [row["information_per_circuit"] for row in selected], **style)
        resolution_axis.plot([row["N"] * row["L_max"] / 1e3 for row in selected], [row["one_qubit_mean_u"] for row in selected], **style)
    information_axis.set_xlabel("circuits N")
    information_axis.set_ylabel("one-shot information per circuit\n(one-qubit small eigenvalues)")
    information_axis.set_title("(a) Information per circuit")
    resolution_axis.axhspan(*RULE_RANGE, color=GRID, zorder=0, label="range where the rule was measured")
    resolution_axis.axvline(CHOSEN_DESIGN[0] * CHOSEN_DESIGN[1] / 1e3, color=SECONDARY_INK, lw=0.8, linestyle=":", label="chosen (2300, 40)")
    resolution_axis.set_xlabel("N L_max (10³), about proportional to the fit time")
    resolution_axis.set_ylabel("mean one-qubit u at the full budget")
    resolution_axis.set_title("(b) Resolution at 10⁶ shots")
    resolution_axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=200, bbox_inches="tight")
    print(f"\nfigure: {FIGURE_PATH}")


def main():
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--design-run-dir", type=Path, default=DEFAULT_DESIGN_RUN_DIRECTORY)
    arguments = parser.parse_args()
    rows = design_rows(arguments.design_run_dir)
    print_table(rows)
    plot(rows)


if __name__ == "__main__":
    main()
