"""Widths of the reported quantities: avenues D1 and D2 of UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md (Section 5).

Terms. PTM: Pauli transfer matrix. Survival entry: a PTM entry where the target is +-1. Infidelity: entanglement
infidelity 1 - F_e = 1 - tr(R_t^T R)/d^2 (d = 16). Error generator L = log(R_t^T R); total Pauli decay -tr L; Pauli decay
rate gamma_P = -L_PP. LAN: local asymptotic normality, width sqrt(d_f^T F^+ d_f). vT: van Trees width with prior width
tau = 2 tau_0 (the design recipe). SD: standard deviation. m: shots per circuit. x1, x2: design priors at 1 and 2 times
the calibration infidelities (noise seed 7); "truth": the rehearsal truth (x2, noise seed 42).

Modes:
1. d1 --gate-set {x1, x2, truth}   one evaluation, Baldur (about 20-30 min and 7 GB on 2 cores; launcher step biasd1):
       at (N, L_max) = (2300, 64), design seed 0: the gate set gauge-fixed to the target, the Fisher information F_1 and its
       eigendecomposition (`device_design_dense.fisher_spectrum`), the PTM gradient context, then per gate the values and
       tangent gradients of the infidelity and of -tr L (`device_design_dense.reported_quantity_gradients`, the dense
       route: a fixed linear combination of the gauge-fixed elements), and the infidelity gradients by the second route
       (`fisher_matrix_free.entanglement_infidelity` through `quantity_gradient`). LAN and vT widths at m = 430 and 4300,
       prior widths (2 tau_0, tau_0); tau_0 of the design run for x1 and x2, of the depth-64 rehearsal folder for the truth.
       -> <design run>/reported_widths/N2300_L64_<gate set>.json and .npz
2. d1-report   laptop, seconds: the pre-registered readings of D1 (Section 5 of the plan):
       1 the two gradient routes agree to 1e-6 relative in the widths;
       2 at the truth and 4300 shots, the LAN width against the bootstrap SD of the depth-64 replicates (R = 4, +-35 %):
         agreement if within +-35 % for at least 7 of 9 gates;
       3 the spread of the one-qubit infidelity widths across gates and their correlation with the per-gate bias pattern
         of the source fit; if the widths differ by less than 5 % while the biases differ by 15 % or more, information
         balance does not explain the offsets;
       4 relative widths 1.96 sigma / (1 - F_e) per gate and gate set.
3. d2          laptop or Baldur, about a minute (launcher step biasd2): relative widths of single Pauli decay rates to first
       order, sigma(gamma_P) = sigma of the survival entry R[pi(P), P], from the stored design points (x1 and x2) at
       10 times their m_run (4300 at N = 2300: the 1e7 budget). gamma_P from each prior's error generator after gauge
       fixing to the target. Per gate and design: median and 90th percentile of 1.96 sigma(gamma_P) / gamma_P, LAN and
       vT (vT scaled to m as `52_element_accuracy_4q.widths_at`, central version). The design a relative target would
       choose: the smallest N L_max (fit-time proxy, as `device_design_dense.select_design`) among the designs whose
       worst gate has its 90th percentile at most epsilon = 10 % or 20 % [the per-gate worst case is this script's
       reading of "the 90th percentile of single rates"]. Prior reliance: median vT / LAN per design.
       -> <design run>/reported_widths/decay_rate_widths.json, figure figures/4q_decay_rate_widths.png

Usage:
    python 57_reported_quantity_widths_4q.py d1 --gate-set truth
    python 57_reported_quantity_widths_4q.py d1-report
    python 57_reported_quantity_widths_4q.py d2
"""
import argparse
import importlib
import json
import time
import warnings
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore", message="Casting complex values to real")

import device_design_dense as ddd
import device_prior
import fisher_dense
import fisher_matrix_free

accuracy = importlib.import_module("52_element_accuracy_4q")
rehearsal = importlib.import_module("35_rehearsal_4q")

STUDY_DIRECTORY = Path(__file__).resolve().parent.parent
DESIGN_RUN_DIRECTORY = STUDY_DIRECTORY / "data" / "design_4q" / "2026-12-03_provisional"
DEPTH64_DIRECTORY = STUDY_DIRECTORY / "data" / "rehearsal_4q" / "2026-12-10_N2300_L64"
OUTPUT_DIRECTORY = DESIGN_RUN_DIRECTORY / "reported_widths"
FIGURE_PATH = STUDY_DIRECTORY / "figures" / "4q_decay_rate_widths.png"
SOURCE_STEM = "d0_T3_m10x_fz1"
NUM_CIRCUITS, MAX_LENGTH = 2300, 64
SHOTS = (430, 4300)
SHOT_FACTOR = 10                                     # the 1e7 budget: 10 times m_run of the 1e6 design run
NUM_GATES, NUM_ONE_QUBIT_GATES, PTM_DIMENSION = 9, 8, 256
GATE_LABELS = accuracy.GATE_LABELS
QUANTITIES = ("infidelity", "decay_total")
Z_95 = 1.96
CROSS_CHECK_TOLERANCE = 1e-6
BOOTSTRAP_AGREEMENT = 0.35                           # +-35 %: the uncertainty of a per-gate SD from R = 4 replicates
EPSILONS = (0.10, 0.20)
GATE_SETS = {
    "x1": (DESIGN_RUN_DIRECTORY / "priors" / "x1.npz", DESIGN_RUN_DIRECTORY / "tau0_x1.json"),
    "x2": (DESIGN_RUN_DIRECTORY / "priors" / "x2.npz", DESIGN_RUN_DIRECTORY / "tau0_x2.json"),
    "truth": (DEPTH64_DIRECTORY / "priors" / "x2.npz", DEPTH64_DIRECTORY / "tau0_x2.json"),
}

INK, SECONDARY_INK, GRID, AXIS = accuracy.INK, accuracy.SECONDARY_INK, accuracy.GRID, accuracy.AXIS
BLUE, ORANGE = "#257de0", "#f47230"


def log(message: str, start_time: float) -> None:
    """Print a message with the elapsed time and the peak memory so far."""
    print(f"[{time.perf_counter() - start_time:7.0f} s, peak {ddd.peak_memory_gigabytes():5.1f} GB] {message}", flush=True)


def d1_output_path(gate_set: str) -> Path:
    return OUTPUT_DIRECTORY / f"N{NUM_CIRCUITS}_L{MAX_LENGTH}_{gate_set}.json"


# ---------------------------------------------------------------- D1: one evaluation

def mode_d1(arguments):
    """Fisher information at one gate set and the widths of the per-gate infidelity and total decay, both routes."""
    output = d1_output_path(arguments.gate_set)
    if output.exists():
        print(f"{output} exists; nothing to do")
        return
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()
    settings = json.loads((DESIGN_RUN_DIRECTORY / "run.json").read_text())
    operators_path, tau0_path = GATE_SETS[arguments.gate_set]
    tau0 = json.loads(tau0_path.read_text())["tau0"]
    prior_widths = (2 * tau0, tau0)
    target_kraus = device_prior.target_gate_set(settings["gate_set"])["kraus"]
    seconds = {}

    timer = time.perf_counter()
    operators, gauge_info = ddd.gauge_fixed_point(rehearsal.load_operators(operators_path), target_kraus)
    sequences = ddd.design_sequences(NUM_GATES, NUM_CIRCUITS, MAX_LENGTH, settings["design_seed"])
    seconds["gauge fixing"] = time.perf_counter() - timer
    log(f"{arguments.gate_set}: gauge cost {gauge_info['cost']:.3e}; {len(sequences)} circuits, L_max {MAX_LENGTH}, design seed "
        f"{settings['design_seed']}; tau_0 {tau0:.4e} from {tau0_path}", start_time)

    spectrum = ddd.fisher_spectrum(operators, sequences, circuits_per_batch=arguments.circuits_per_batch)
    seconds.update(spectrum["seconds"])
    eigendecomposition = spectrum["eigendecomposition"]
    log(f"{arguments.gate_set}: rank {eigendecomposition.rank} (n_id {spectrum['num_identifiable']})", start_time)

    timer = time.perf_counter()
    context = fisher_dense.ptm_gradient_context(*operators, target_kraus, spectrum["tangent_basis"])
    seconds["gauge correction"] = time.perf_counter() - timer
    timer = time.perf_counter()
    values, gradients = ddd.reported_quantity_gradients(context, target_kraus)          # (9, 2), (9, 2, T)
    seconds["dense gradients"] = time.perf_counter() - timer
    timer = time.perf_counter()
    automatic = ddd.infidelity_gradients_matrix_free(operators, sequences, target_kraus, spectrum["tangent_basis"])  # (9, T)
    seconds["matrix-free gradients"] = time.perf_counter() - timer
    log(f"{arguments.gate_set}: gradients done (dense {seconds['dense gradients']:.0f} s, matrix-free {seconds['matrix-free gradients']:.0f} s)", start_time)

    tangent_dimension = gradients.shape[-1]
    widths = fisher_dense.quantity_widths(gradients.reshape(-1, tangent_dimension), eigendecomposition, SHOTS, prior_widths)
    automatic_widths = fisher_dense.quantity_widths(automatic, eigendecomposition, SHOTS, prior_widths)
    lan = widths["lan_sigma_one_shot"].reshape(NUM_GATES, 2)                           # at m = 1
    van_trees = widths["van_trees_sigma"].reshape(len(prior_widths), NUM_GATES, 2, len(SHOTS))
    automatic_lan = automatic_widths["lan_sigma_one_shot"]
    automatic_van_trees = automatic_widths["van_trees_sigma"]                         # (2, 9, len(SHOTS))
    gradient_difference = np.linalg.norm(gradients[:, 0] - automatic, axis=1) / np.linalg.norm(automatic, axis=1)
    summary = dict(gate_set=arguments.gate_set, N=NUM_CIRCUITS, L_max=MAX_LENGTH, design_seed=settings["design_seed"],
                   operators=str(operators_path), tau0=tau0, prior_widths=list(prior_widths), shots=list(SHOTS),
                   rank=eigendecomposition.rank, num_identifiable=spectrum["num_identifiable"],
                   gauge_fixing_cost=gauge_info["cost"], gauge_hessian_smallest_eigenvalue=context.gauge_hessian_smallest_eigenvalue,
                   infidelity=values[:, 0].tolist(), decay_total=values[:, 1].tolist(),
                   estimable=widths["estimable"].reshape(NUM_GATES, 2).tolist(),
                   kernel_share=widths["kernel_share"].reshape(NUM_GATES, 2).tolist(),
                   lan_sigma_one_shot={quantity: lan[:, index].tolist() for index, quantity in enumerate(QUANTITIES)},
                   van_trees_sigma={quantity: van_trees[:, :, index, :].tolist() for index, quantity in enumerate(QUANTITIES)},
                   cross_check=dict(gradient_relative_difference=gradient_difference.tolist(),
                                    lan_relative_difference=float(np.max(np.abs(automatic_lan / lan[:, 0] - 1))),
                                    van_trees_relative_difference=float(np.max(np.abs(automatic_van_trees / van_trees[:, :, 0, :] - 1)))),
                   seconds=seconds, total_seconds=float(sum(seconds.values())), peak_memory_gigabytes=ddd.peak_memory_gigabytes(),
                   wall_seconds=time.perf_counter() - start_time)
    np.savez(output.with_suffix(".npz"), gradients=gradients, matrix_free_infidelity_gradients=automatic, values=values,
             eigenvalues=eigendecomposition.eigenvalues)
    output.write_text(json.dumps(summary, indent=1, default=float))
    log(f"{arguments.gate_set}: cross-check LAN {summary['cross_check']['lan_relative_difference']:.1e}, vT "
        f"{summary['cross_check']['van_trees_relative_difference']:.1e}; LAN 1.96 sigma(1 - F_e) at m = 4300 (1e-3): "
        + " ".join(f"{1e3 * Z_95 * value / np.sqrt(4300):.3f}" for value in lan[:, 0]) + f"; saved {output}", start_time)


# ---------------------------------------------------------------- D1: report

def bootstrap_infidelity_sd():
    """Per-gate SD of the infidelity over the depth-64 bootstrap replicates of the source fit (ddof = 1), the
    estimate's infidelity ratio per gate (the bias pattern), and the number of replicates."""
    depth64 = importlib.import_module("54_bootstrap_depth64_4q")
    source = depth64.bootstrap_check.load_source_and_replicates(DEPTH64_DIRECTORY, SOURCE_STEM)
    if source is None:
        raise SystemExit(f"no bootstrap replicates of {SOURCE_STEM} in {DEPTH64_DIRECTORY / 'fits' / 'bootstrap'}")
    truth = np.load(DEPTH64_DIRECTORY / "priors" / "x2.npz")
    target_kraus = device_prior.target_gate_set("4QXYCZ")["kraus"]
    target_matrices = np.asarray(fisher_matrix_free.pauli_transfer_matrices(jnp.asarray(target_kraus)))
    _, truth_elements, _ = accuracy.device_fit.gauge_fixed_elements((truth["kraus"], truth["povm"], truth["state"]), target_kraus)
    truth_elements = np.asarray(truth_elements)
    estimate_elements = truth_elements + source["arrays"]["errors"]
    infidelity = lambda elements: depth64.gate_quantities(elements, target_matrices)["infidelity"]
    replicate_values = np.array([infidelity(estimate_elements + replicate["arrays"]["errors_from_source"]) for replicate in source["replicates"]])
    return dict(sd=replicate_values.std(axis=0, ddof=1), ratio=infidelity(estimate_elements) / infidelity(truth_elements),
                num_replicates=len(replicate_values))


def mode_d1_report(arguments):
    """The pre-registered readings of D1 (module docstring)."""
    results = {name: json.loads(d1_output_path(name).read_text()) for name in GATE_SETS if d1_output_path(name).exists()}
    if not results:
        raise SystemExit(f"no D1 evaluation in {OUTPUT_DIRECTORY}")
    print("D1 READINGS (UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md, Section 5)")
    print("1 cross-check of the two gradient routes (largest relative difference of the infidelity widths):")
    for name, result in results.items():
        check = result["cross_check"]
        ok = max(check["lan_relative_difference"], check["van_trees_relative_difference"]) <= CROSS_CHECK_TOLERANCE
        print(f"  {name:6s} LAN {check['lan_relative_difference']:.1e}, vT {check['van_trees_relative_difference']:.1e}, gradients "
              f"{max(check['gradient_relative_difference']):.1e}  -> {'agree' if ok else 'DO NOT AGREE'} (tolerance {CROSS_CHECK_TOLERANCE:.0e}); "
              f"all estimable: {bool(np.all(result['estimable']))}; {result['total_seconds'] / 60:.0f} min, {result['peak_memory_gigabytes']:.1f} GB")

    lan_at = lambda result, quantity, shots: np.asarray(result["lan_sigma_one_shot"][quantity]) / np.sqrt(shots)
    van_trees_at = lambda result, quantity, shots: np.asarray(result["van_trees_sigma"][quantity])[0, :, SHOTS.index(shots)]  # tau = 2 tau_0
    bootstrap = bootstrap_infidelity_sd()
    if "truth" in results:
        truth = results["truth"]
        lan, van_trees = lan_at(truth, "infidelity", 4300), van_trees_at(truth, "infidelity", 4300)
        within = np.abs(lan / bootstrap["sd"] - 1) <= BOOTSTRAP_AGREEMENT
        print(f"2 truth, 4300 shots: infidelity SD (1e-3), LAN / vT / bootstrap (R = {bootstrap['num_replicates']}); "
              f"independent-entries estimate about 0.05e-3:")
        for gate, label in enumerate(GATE_LABELS):
            print(f"  {label:8s} {1e3 * lan[gate]:.4f} / {1e3 * van_trees[gate]:.4f} / {1e3 * bootstrap['sd'][gate]:.4f}   "
                  f"LAN / bootstrap {lan[gate] / bootstrap['sd'][gate]:.2f}{'' if within[gate] else '  outside +-35 %'}")
        print(f"  -> {int(within.sum())} of 9 within +-35 %: {'agreement' if within.sum() >= 7 else 'no agreement'} (at least 7 needed)")
    else:
        print("2 the truth evaluation has not arrived")

    one_qubit = slice(0, NUM_ONE_QUBIT_GATES)
    bias_ratio = bootstrap["ratio"][one_qubit]
    bias_range = float(bias_ratio.max() - bias_ratio.min())
    print(f"3 per-gate balance of the one-qubit infidelity widths (LAN, 4300 shots); bias pattern = source infidelity ratios "
          f"{np.round(bias_ratio, 3).tolist()} (range {bias_range:.3f}):")
    for name, result in results.items():
        lan = lan_at(result, "infidelity", 4300)[one_qubit]
        width_range = float(lan.max() / lan.min() - 1)
        correlation = float(np.corrcoef(lan, bias_ratio)[0, 1])
        verdict = ("information balance does not explain the offsets" if width_range < 0.05 and bias_range >= 0.15
                   else "the rule (widths < 5 % apart, biases >= 15 % apart) does not apply")
        print(f"  {name:6s} max / min - 1 = {width_range:.3f}, SD / mean = {lan.std(ddof=1) / lan.mean():.3f}, "
              f"correlation with the bias pattern {correlation:+.2f}  -> {verdict}")

    print("4 relative widths 1.96 sigma / value per gate (LAN / vT at tau = 2 tau_0):")
    for quantity in QUANTITIES:
        for name, result in results.items():
            value = np.asarray(result[quantity])
            for shots in SHOTS:
                lan, van_trees = Z_95 * lan_at(result, quantity, shots) / value, Z_95 * van_trees_at(result, quantity, shots) / value
                print(f"  {quantity:11s} {name:6s} m {shots:5d}: " + " ".join(f"{a:.3f}/{b:.3f}" for a, b in zip(lan, van_trees)))
    for name, result in results.items():
        ratio = lan_at(result, "decay_total", 4300) / (PTM_DIMENSION * lan_at(result, "infidelity", 4300))
        print(f"  check {name}: LAN width of -tr L over 256 x that of 1 - F_e (1 to first order): {np.round(ratio, 3).tolist()}")


# ---------------------------------------------------------------- D2

def survival_layout(target_kraus):
    """Signs of the target on the flattened gauge-fixed elements (`35 survival_signs`), and per survival element its
    gate and its column P (the Pauli whose decay rate it carries: R[pi(P), P] = s_P (1 - gamma_P) to first order)."""
    signs = rehearsal.survival_signs(target_kraus)
    survival = np.flatnonzero(signs != 0)
    elements_per_gate = (PTM_DIMENSION - 1) * PTM_DIMENSION
    return signs, survival, survival // elements_per_gate, survival % PTM_DIMENSION


def decay_rates_of_prior(scale_label, target_kraus):
    """gamma_P = -L_PP of every gate of a design prior, gauge-fixed to the target as the design points. Shape (9, 256)."""
    operators, _ = ddd.gauge_fixed_point(rehearsal.load_operators(DESIGN_RUN_DIRECTORY / "priors" / f"{scale_label}.npz"), target_kraus)
    target_matrices = np.asarray(fisher_matrix_free.pauli_transfer_matrices(jnp.asarray(target_kraus)))
    generators = rehearsal.error_generators(np.asarray(operators[0]), target_matrices)
    return -np.diagonal(generators, axis1=1, axis2=2)


def mode_d2(arguments):
    """Relative widths of single Pauli decay rates over the stored design points (module docstring)."""
    plt.switch_backend("Agg")
    target_kraus = device_prior.target_gate_set("4QXYCZ")["kraus"]
    signs, survival, gate_of_survival, column_of_survival = survival_layout(target_kraus)
    rates = {label: decay_rates_of_prior(label, target_kraus) for label in ("x1", "x2")}
    rows = []
    for path in sorted((DESIGN_RUN_DIRECTORY / "points").glob("N*_L*_x[12].npz")):
        summary = json.loads(path.with_suffix(".json").read_text())
        label = f"x{summary['scale']:g}"
        point = np.load(path)
        shots = SHOT_FACTOR * summary["num_shots_run"]
        lan = point["element_lan_sigma_one_shot"][survival] / np.sqrt(shots)
        van_trees = accuracy.widths_at(point, shots, summary["num_shots_run"])[0]["central"][survival]
        gamma = rates[label][gate_of_survival, column_of_survival]
        relative = {"LAN": Z_95 * lan / gamma, "vT": Z_95 * van_trees / gamma}
        per_gate = {kind: dict(median=[float(np.median(values[gate_of_survival == gate])) for gate in range(NUM_GATES)],
                               p90=[float(np.percentile(values[gate_of_survival == gate], 90)) for gate in range(NUM_GATES)])
                    for kind, values in relative.items()}
        rows.append(dict(N=summary["N"], L_max=summary["L_max"], prior=label, shots=shots, per_gate=per_gate,
                         worst_gate_p90={kind: max(values["p90"]) for kind, values in per_gate.items()},
                         one_qubit_p90={kind: float(np.percentile(values[gate_of_survival < NUM_ONE_QUBIT_GATES], 90)) for kind, values in relative.items()},
                         two_qubit_p90={kind: float(np.percentile(values[gate_of_survival == NUM_GATES - 1], 90)) for kind, values in relative.items()},
                         van_trees_over_lan_median=float(np.median(van_trees / lan)),
                         mean_gamma_one_qubit=float(gamma[gate_of_survival < NUM_ONE_QUBIT_GATES].mean()),
                         mean_gamma_two_qubit=float(gamma[gate_of_survival == NUM_GATES - 1].mean()),
                         gamma_below_1e3_share=float(np.mean(gamma < 1e-3))))

    print("D2: 1.96 sigma(gamma_P) / gamma_P at 10 x m_run; per design and prior: one-qubit and CZ-CZ 90th percentiles, worst gate's "
          "90th percentile (LAN / vT); median vT / LAN; mean gamma (1e-3)")
    for row in sorted(rows, key=lambda row: (row["prior"], row["L_max"], row["N"])):
        print(f"  ({row['N']:4d}, {row['L_max']:3d}) {row['prior']} m {row['shots']:5d}: one-qubit {row['one_qubit_p90']['LAN']:.3f} / {row['one_qubit_p90']['vT']:.3f}, "
              f"CZ-CZ {row['two_qubit_p90']['LAN']:.3f} / {row['two_qubit_p90']['vT']:.3f}, worst gate {row['worst_gate_p90']['LAN']:.3f} / "
              f"{row['worst_gate_p90']['vT']:.3f}; vT / LAN {row['van_trees_over_lan_median']:.2f}; mean gamma {1e3 * row['mean_gamma_one_qubit']:.2f} / "
              f"{1e3 * row['mean_gamma_two_qubit']:.2f}; share gamma < 1e-3 {row['gamma_below_1e3_share']:.3f}")
    for row in rows:
        if (row["N"], row["L_max"]) == (NUM_CIRCUITS, MAX_LENGTH):
            print(f"  per gate at (2300, 64) {row['prior']}, median / 90th percentile, LAN: "
                  + "  ".join(f"{label} {a:.3f}/{b:.3f}" for label, a, b in zip(GATE_LABELS, row["per_gate"]["LAN"]["median"], row["per_gate"]["LAN"]["p90"])))

    choices = {}
    for prior in ("x1", "x2"):
        for kind in ("LAN", "vT"):
            for epsilon in EPSILONS:
                passing = [row for row in rows if row["prior"] == prior and row["worst_gate_p90"][kind] <= epsilon]
                chosen = min(passing, key=lambda row: (row["N"] * row["L_max"], row["worst_gate_p90"][kind])) if passing else None
                choices[f"{prior} {kind} {epsilon:.0%}"] = None if chosen is None else dict(N=chosen["N"], L_max=chosen["L_max"])
                print(f"  design for epsilon {epsilon:.0%} ({prior}, {kind}): "
                      + ("none on the grid" if chosen is None else f"({chosen['N']}, {chosen['L_max']}), worst-gate 90th percentile {chosen['worst_gate_p90'][kind]:.3f}"))
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIRECTORY / "decay_rate_widths.json").write_text(json.dumps(dict(rows=rows, choices=choices, epsilons=EPSILONS,
                                                                              shot_factor=SHOT_FACTOR), indent=1, default=float))
    plot_d2(rows)


def plot_d2(rows):
    """Figure: one-qubit and CZ-CZ 90th percentiles of the relative widths at the x1 prior, (a) against L_max at
    N = 2300, (b) against N at L_max = 40; LAN solid, vT dashed; the two epsilon levels dotted."""
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.edgecolor": AXIS, "axes.grid": True, "axes.spines.top": False, "axes.spines.right": False,
                         "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK,
                         "legend.frameon": False, "legend.fontsize": 6.5, "lines.linewidth": 1.6})
    figure, (depth_axis, circuits_axis) = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw=dict(wspace=0.36))
    selections = ((depth_axis, lambda row: row["N"] == NUM_CIRCUITS, "L_max", "maximal sequence length L_max (N = 2300)", "(a) Depth"),
                  (circuits_axis, lambda row: row["L_max"] == 40, "N", "number of circuits N (L_max = 40)", "(b) Circuits, at 10⁷ shots"))
    for axis, keep, key, xlabel, title in selections:
        chosen = sorted((row for row in rows if row["prior"] == "x1" and keep(row)), key=lambda row: row[key])
        positions = [row[key] for row in chosen]
        for class_key, color, name in (("one_qubit_p90", BLUE, "one-qubit"), ("two_qubit_p90", ORANGE, "CZ–CZ")):
            for kind, linestyle in (("LAN", "-"), ("vT", "--")):
                axis.plot(positions, [100 * row[class_key][kind] for row in chosen], color=color, linestyle=linestyle, marker="o",
                          markersize=5, markeredgecolor="white", markeredgewidth=0.6, label=f"{name}, {kind}")
        for epsilon in EPSILONS:
            axis.axhline(100 * epsilon, color=INK, lw=0.8, linestyle=":")
            axis.annotate(f"ε = {epsilon:.0%}", xy=(1, 100 * epsilon), xycoords=("axes fraction", "data"), xytext=(2, 0),
                          textcoords="offset points", ha="left", va="center", fontsize=6.5, color=SECONDARY_INK)
        axis.set_xscale("log")
        axis.set_xticks(positions, [str(value) for value in positions])
        axis.minorticks_off()
        axis.set_xlabel(xlabel)
        axis.set_ylabel("90th percentile of 1.96 σ(γ_P) / γ_P (%)")
        axis.set_ylim(0, None)
        axis.set_title(title + "; ×1 prior")
    depth_axis.legend(loc="upper center", bbox_to_anchor=(1.1, -0.2), ncol=4, handlelength=3.5)
    figure.savefig(FIGURE_PATH, dpi=200, bbox_inches="tight")
    print(f"figure: {FIGURE_PATH}")


def main():
    """Parse the mode and run it."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    d1 = sub.add_parser("d1", help="one D1 evaluation (Baldur)")
    d1.add_argument("--gate-set", required=True, choices=list(GATE_SETS))
    d1.add_argument("--circuits-per-batch", type=int, default=128)
    sub.add_parser("d1-report", help="readings of D1")
    sub.add_parser("d2", help="relative widths of single Pauli decay rates")
    arguments = parser.parse_args()
    {"d1": mode_d1, "d1-report": mode_d1_report, "d2": mode_d2}[arguments.mode](arguments)


if __name__ == "__main__":
    main()
