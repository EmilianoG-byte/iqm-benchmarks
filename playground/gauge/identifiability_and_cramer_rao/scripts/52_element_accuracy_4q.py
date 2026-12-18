"""Is (2300, 64) at 4300 shots per circuit enough for all nine gates? PTM elements and error generators of the depth-40
and depth-64 rehearsal fits against the truth, at 1e6 and about 1e7 shots (FOUR_QUBIT_DEVICE.md 7.26). Runs on the
laptop in about a minute on fits fetched from Baldur; no fit is run here.

Three levels of "within the error we expect":
1. the design target delta = 1e-2 on the 95 % half-width of every PTM element (Section 0);
2. calibrated error bars: each element's error within its predicted van Trees (vT) width, 95 % of them within
   1.96 sigma, for the survival entries (target +-1, which carry the decay) and the other entries separately;
3. the error generators: L_g = log(R_target,g^T R_g), split into the Pauli decay rates gamma_P = -L_PP (diagonal) and
   the off-diagonal part (coherent and correlated errors).

Widths at 10x the shots. The fits store errors, and the design points store per-element vT widths only at m_run = 430.
Scaling those by 1/sqrt(10), as scripts 35 and 48 do, makes them too narrow: the prior part of the van Trees precision
does not grow with m. The stored shot grid holds the exact median and maximum vT width at any m; at 4300 they are 1.66
to 1.70 times the scaled ones. Three versions are therefore used (post hoc, 2026-12-13):
    scaled    sigma_vT(430) / sqrt(10)                                            (too narrow: lower bracket);
    upper     per element, precision split as m / sigma_LAN,1^2 + p with p = 1/sigma_vT(430)^2 - 430/sigma_LAN,1^2 held
              fixed, a diagonal approximation of (m F + prior)^-1 [Inferred]; about 25 % wider than the grid at 4300;
    central   upper, rescaled so that its median equals the grid median at m (validated by the non-survival entries,
              which are unbiased: their rms z comes out as at m = 430).
LAN = local asymptotic normality, the data-only width, which scales exactly as 1/sqrt(m).

Error generators [Derived here]. The targets are Clifford (Rx(pi/2), Ry(pi/2), CZ-CZ), so every target PTM is a signed
permutation (checked numerically: orthogonal, entries in {0, +-1}). With R = R_t (I + E), L = log(I + E) = E + O(E^2),
so to first order the error of L is R_t^T dR: every generator element's error is one PTM element's error, with a sign.
The diagonal (R_t^T R)_PP = s_P R_(pi(P), P) is exactly a survival entry, so the Pauli decay rates inherit the survival
entries' errors and widths, and the off-diagonal generator elements inherit the other entries'. The size of the O(E^2)
term is printed. -tr(L) = sum_P gamma_P, and to first order the entanglement infidelity is 1 - tr(R_t^T R)/d^2 =
-tr(L)/d^2 + O(L^2).

Oracle corrections (post hoc, an upper limit of what a bias correction can do): subtract the mean decay-signed shift of
the survival entries (i) once per gate class (all one-qubit gates together; CZ-CZ), (ii) once per gate, using the truth.
A real correction estimates these shifts from the data (bootstrap, 7.14) and adds its own noise.

Outputs: tables on stdout and figures/4q_element_accuracy.png:
(a) coverage by kind of entry for every fit (central widths at 10x; whiskers: scaled and upper);
(b) errors of the depth-64 10x fit in units of the central widths, by kind of entry, against the standard normal;
(c) Pauli decay total -tr(L) per gate, estimate / truth, depth 40 and 64 at 1e6 and 1e7;
(d) coverage of the survival entries of the depth-64 10x fit after the two oracle corrections.

Usage:
    python 52_element_accuracy_4q.py
"""
import argparse
import importlib
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg
from scipy import stats

import device_fit
import device_prior
import fisher_matrix_free

depth_stopping = importlib.import_module("50_depth_and_stopping_4q")
budget = depth_stopping.budget

STUDY_DIRECTORY = Path(__file__).resolve().parent.parent
FIGURE_PATH = STUDY_DIRECTORY / "figures" / "4q_element_accuracy.png"
DELTA, Z_95 = 1e-2, 1.96
NUM_CIRCUITS, NUM_SHOTS_RUN = 2300, 430
NUM_GATES, DIMENSION = 9, 256                  # DIMENSION = d^2, the PTM size for d = 16 (four qubits)
GATE_LABELS = ["Rx QB1", "Rx QB2", "Rx QB4", "Rx QB5", "Ry QB1", "Ry QB2", "Ry QB4", "Ry QB5", "CZ–CZ"]
KINDS = ("one-qubit survival", "CZ–CZ survival", "other entries")
KIND_COLOR = {"one-qubit survival": "#257de0", "CZ–CZ survival": "#f47230", "other entries": "#7a7a7a"}
# (label, folder key, stem, depth, shot factor)
FITS = [("L40 10⁶ d0", "rehearsal", "d0_T3_fz1", 40, 1), ("L40 10⁶ d1", "rehearsal", "d1_T3_fz1", 40, 1),
        ("L64 10⁶ d0", "depth64", "d0_T3_fz1", 64, 1), ("L64 10⁶ d1", "depth64", "d1_T3_fz1", 64, 1),
        ("L40 10⁷", "rehearsal", "d0_T3_m10x_fz1", 40, 10), ("L64 10⁷", "depth64", "d0_T3_m10x_fz1", 64, 10)]
FIT_COLOR = {"L40 10⁶": "#84b9f3", "L64 10⁶": "#3f8fe6", "L40 10⁷": "#9aa7b8", "L64 10⁷": "#0f4a96"}
INK, SECONDARY_INK, GRID, AXIS = budget.INK, budget.SECONDARY_INK, budget.GRID, budget.AXIS


def widths_at(design_point, num_shots, num_shots_run=NUM_SHOTS_RUN):
    """{'scaled', 'upper', 'central': per-element vT widths at num_shots} and the validation of the per-element
    estimate against the stored grid: {m: (median estimate / grid median, max estimate / grid max)}.
    num_shots_run: the m_run at which the design point stored its per-element widths (430 at N = 2300; the json's
    num_shots_run for other N)."""
    van_trees_run = design_point["element_van_trees_at_run"][0]
    lan_one_shot = design_point["element_lan_sigma_one_shot"]
    prior_precision = np.maximum(1 / van_trees_run ** 2 - num_shots_run / lan_one_shot ** 2, 0)

    def upper_at(shots):
        return 1 / np.sqrt(shots / lan_one_shot ** 2 + prior_precision)

    def grid_at(key, shots):
        return float(np.interp(np.log10(shots), np.log10(design_point["shot_grid"]), design_point[key][0]))

    upper = upper_at(num_shots)
    central = upper * grid_at("element_van_trees_sigma_median", num_shots) / np.median(upper)
    validation = {shots: (np.median(upper_at(shots)) / grid_at("element_van_trees_sigma_median", shots),
                          upper_at(shots).max() / grid_at("element_van_trees_sigma_max", shots)) for shots in (1000, 4300, 10000)}
    widths = dict(scaled=van_trees_run * np.sqrt(num_shots_run / num_shots), upper=upper, central=central)
    if num_shots == num_shots_run:
        widths = dict(scaled=van_trees_run, upper=van_trees_run, central=van_trees_run)
    return widths, validation


def calibration(errors, width, signs, masks):
    """Per kind of entry: coverage within 1.96 sigma, rms of z = error / sigma, and mean decay-signed z (positive:
    more decay than the truth; for the other entries the plain mean)."""
    result = {}
    for kind, mask in zip(KINDS, masks):
        z = errors[mask] / width[mask]
        shift = np.mean(-signs[mask] * z) if kind != "other entries" else np.mean(z)
        result[kind] = dict(coverage=float(np.mean(np.abs(z) <= Z_95)), rms_z=float(np.sqrt(np.mean(z ** 2))), shift=float(shift))
    return result


def oracle_coverage(errors, width, signs, survival_mask, gate_of_element, per_gate):
    """Coverage of the survival entries in survival_mask after subtracting the mean decay-signed shift, once for all
    of them or once per gate (post hoc, uses the truth)."""
    z = -signs * errors / width
    corrected = z.copy()
    groups = [survival_mask & (gate_of_element == gate) for gate in range(NUM_GATES)] if per_gate else [survival_mask]
    for group in groups:
        if group.any():
            corrected[group] = z[group] - z[group].mean()
    return float(np.mean(np.abs(corrected[survival_mask]) <= Z_95))


def full_transfer_matrices(elements):
    """The nine 256 x 256 PTMs from the 9 x 255 x 256 stored elements (rows 1..255) and the trace-preserving row 0."""
    rows = elements.reshape(NUM_GATES, DIMENSION - 1, DIMENSION)
    first_row = np.zeros((NUM_GATES, 1, DIMENSION))
    first_row[:, 0, 0] = 1
    return np.concatenate([first_row, rows], axis=1)


def error_generators(transfer_matrices, target_transfer_matrices):
    """L_g = log(R_t,g^T R_g) for every gate (R_t orthogonal, so R_t^T = R_t^-1); real part (the imaginary part of
    the principal logarithm of a real matrix near the identity vanishes to rounding)."""
    return np.array([np.real(scipy.linalg.logm(target.T @ matrix)) for target, matrix in zip(target_transfer_matrices, transfer_matrices)])


def generator_summary(truth_generator, estimate_generator, target_transfer_matrices, truth_matrices, estimate_matrices):
    """Per gate: Pauli decay total -tr(L) estimate / truth, entanglement infidelity estimate / truth, mean and median
    relative error of the per-Pauli decay rates; and the size of the second-order term of the generator errors."""
    diagonal = np.arange(1, DIMENSION)
    decay_truth = -truth_generator[:, diagonal, diagonal]
    decay_estimate = -estimate_generator[:, diagonal, diagonal]
    relative = (decay_estimate - decay_truth) / decay_truth
    infidelity = lambda matrices: 1 - np.einsum("gki,gki->g", target_transfer_matrices, matrices) / DIMENSION
    first_order = np.einsum("gki,gkj->gij", target_transfer_matrices, estimate_matrices - truth_matrices)
    exact = estimate_generator - truth_generator
    return dict(decay_total_ratio=decay_estimate.sum(axis=1) / decay_truth.sum(axis=1),
                infidelity_ratio=infidelity(estimate_matrices) / infidelity(truth_matrices),
                mean_relative_rate_error=relative.mean(axis=1), median_abs_relative_rate_error=np.median(np.abs(relative), axis=1),
                second_order_share=float(np.sqrt(np.mean((exact - first_order) ** 2)) / np.sqrt(np.mean(exact ** 2))))


def analyse(directories, design_points_directory):
    """Every quantity of the module docstring for every fit of FITS; returns (results, truth summary)."""
    truth = np.load(directories["rehearsal"] / "priors" / "x2.npz")
    target_kraus = device_prior.target_gate_set("4QXYCZ")["kraus"]
    signs, one_qubit_survival, cz_survival, other = budget.survival_masks(target_kraus)
    masks = (one_qubit_survival, cz_survival, other)
    gate_of_element = np.repeat(np.arange(NUM_GATES), signs.size // NUM_GATES)
    target_transfer_matrices = np.asarray(fisher_matrix_free.pauli_transfer_matrices(jnp.asarray(target_kraus)))
    is_signed_permutation = (np.allclose(np.einsum("gki,gkj->gij", target_transfer_matrices, target_transfer_matrices), np.eye(DIMENSION))
                             and np.allclose(np.abs(target_transfer_matrices) % 1, 0))
    _, truth_elements, _ = device_fit.gauge_fixed_elements((truth["kraus"], truth["povm"], truth["state"]), target_kraus)
    truth_matrices = full_transfer_matrices(np.asarray(truth_elements))
    truth_generator = error_generators(truth_matrices, target_transfer_matrices)
    diagonal = np.arange(1, DIMENSION)
    truth_summary = dict(is_signed_permutation=is_signed_permutation,
                         decay_total=-np.trace(truth_generator, axis1=1, axis2=2),
                         median_rate=np.median(-truth_generator[:, diagonal, diagonal], axis=1),
                         infidelity=1 - np.einsum("gki,gki->g", target_transfer_matrices, truth_matrices) / DIMENSION)
    results = []
    for label, folder, stem, depth, shot_factor in FITS:
        path = directories[folder] / "fits" / f"{stem}.npz"
        if not path.exists():
            continue
        errors = np.load(path)["errors"]
        widths, validation = widths_at(np.load(design_points_directory / f"N{NUM_CIRCUITS}_L{depth}_x2.npz"), NUM_SHOTS_RUN * shot_factor)
        estimate_matrices = full_transfer_matrices(np.asarray(truth_elements) + errors)
        estimate_generator = error_generators(estimate_matrices, target_transfer_matrices)
        result = dict(label=label, depth=depth, shot_factor=shot_factor, validation=validation,
                      within_delta=float(np.mean(np.abs(errors) <= DELTA)), worst_error=float(np.abs(errors).max()),
                      worst_error_kind=next(kind for kind, mask in zip(KINDS, masks) if mask[np.argmax(np.abs(errors))]),
                      median_error=float(np.median(np.abs(errors))), worst_predicted=Z_95 * float(widths["central"].max()),
                      calibration={name: calibration(errors, width, signs, masks) for name, width in widths.items()},
                      generators=generator_summary(truth_generator, estimate_generator, target_transfer_matrices, truth_matrices, estimate_matrices),
                      z_central={kind: (-signs[mask] if kind != "other entries" else 1) * errors[mask] / widths["central"][mask]
                                 for kind, mask in zip(KINDS, masks)})
        result["oracle"] = {kind: dict(none=result["calibration"]["central"][kind]["coverage"],
                                       per_class=oracle_coverage(errors, widths["central"], signs, mask, gate_of_element, per_gate=False),
                                       per_gate=oracle_coverage(errors, widths["central"], signs, mask, gate_of_element, per_gate=True))
                            for kind, mask in zip(KINDS[:2], masks[:2])}
        results.append(result)
    return results, truth_summary


def print_tables(results, truth_summary):
    """All tables on stdout."""
    print(f"target PTMs are signed permutations: {truth_summary['is_signed_permutation']}")
    print("truth per gate: Pauli decay total -tr L", np.round(truth_summary["decay_total"], 3),
          "\n  median Pauli decay rate (1e-3)", np.round(1e3 * truth_summary["median_rate"], 2),
          "\n  entanglement infidelity (1e-3)", np.round(1e3 * truth_summary["infidelity"], 2),
          "\n  -tr L / d^2 (1e-3)", np.round(1e3 * truth_summary["decay_total"] / DIMENSION, 2))
    print("\nvalidation of the per-element vT estimate against the grid (median ratio, max ratio):")
    for result in results:
        if result["shot_factor"] == 10:
            print(f"  {result['label']}: " + "; ".join(f"m {shots}: {median:.3f}, {largest:.3f}" for shots, (median, largest) in result["validation"].items()))
    print("\nPTM elements (587 520): share within delta, worst |error| (kind), median |error|, worst predicted 1.96 sigma_vT (central)")
    for result in results:
        print(f"  {result['label']:11s} {100 * result['within_delta']:7.3f}%  {1e3 * result['worst_error']:.2f}e-3 ({result['worst_error_kind']})  "
              f"{1e3 * result['median_error']:.3f}e-3  {1e3 * result['worst_predicted']:.2f}e-3")
    print("\nCalibration by kind of entry: coverage within 1.96 sigma / rms z / mean decay-signed z")
    for result in results:
        names = ("central",) if result["shot_factor"] == 1 else ("scaled", "central", "upper")
        for name in names:
            row = result["calibration"][name]
            print(f"  {result['label']:11s} {name:8s} " + " | ".join(
                f"{kind.split()[0]:9s} {100 * row[kind]['coverage']:5.1f}% {row[kind]['rms_z']:.2f} {row[kind]['shift']:+.2f}" for kind in KINDS))
    print("\nOracle corrections of the survival entries (central widths): coverage none / one shift per class / one per gate")
    for result in results:
        print(f"  {result['label']:11s} " + " | ".join(
            f"{kind}: {100 * values['none']:.1f} / {100 * values['per_class']:.1f} / {100 * values['per_gate']:.1f} %" for kind, values in result["oracle"].items()))
    print("\nError generators per gate (" + ", ".join(GATE_LABELS) + ")")
    for result in results:
        generators = result["generators"]
        print(f"  {result['label']:11s} second-order share of the generator errors {generators['second_order_share']:.3f}")
        print(f"    Pauli decay total, estimate / truth   {np.round(generators['decay_total_ratio'], 3)}")
        print(f"    entanglement infidelity, est / truth  {np.round(generators['infidelity_ratio'], 3)}")
        print(f"    mean relative error of the rates      {np.round(generators['mean_relative_rate_error'], 3)}")
        print(f"    median |relative error| of the rates  {np.round(generators['median_abs_relative_rate_error'], 3)}")
        print(f"    one-qubit mean decay total ratio {generators['decay_total_ratio'][:8].mean():.3f}, CZ-CZ {generators['decay_total_ratio'][8]:.3f}")


def plot(results):
    """The four panels of the module docstring, saved to FIGURE_PATH."""
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.edgecolor": AXIS, "axes.grid": True, "axes.spines.top": False, "axes.spines.right": False,
                         "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK,
                         "legend.frameon": False, "legend.fontsize": 6.8, "lines.linewidth": 1.6})
    figure, axes = plt.subplots(2, 2, figsize=(9.5, 7.4), gridspec_kw=dict(wspace=0.28, hspace=0.5))
    (coverage_axis, histogram_axis), (generator_axis, oracle_axis) = axes

    positions = np.arange(len(KINDS))
    bar_width = 0.8 / len(results)
    for index, result in enumerate(results):
        offset = (index - (len(results) - 1) / 2) * bar_width
        group = result["label"].rsplit(" ", 1)[0] if result["shot_factor"] == 1 else result["label"]
        central = np.array([result["calibration"]["central"][kind]["coverage"] for kind in KINDS])
        coverage_axis.bar(positions + offset, 100 * central, width=bar_width * 0.9, color=FIT_COLOR[group],
                          label=(group + (" (d0, d1)" if result["shot_factor"] == 1 else "")) if not result["label"].endswith("d1") else None)
        if result["shot_factor"] == 10:
            low = np.array([result["calibration"]["scaled"][kind]["coverage"] for kind in KINDS])
            high = np.array([result["calibration"]["upper"][kind]["coverage"] for kind in KINDS])
            coverage_axis.errorbar(positions + offset, 100 * central, yerr=[100 * (central - low), 100 * (high - central)],
                                   color=INK, linestyle="none", capsize=2, lw=0.8)
    coverage_axis.axhline(95, color=INK, lw=0.8, linestyle="--")
    coverage_axis.set_xticks(positions, KINDS)
    coverage_axis.set_ylabel("share within 1.96 σ_vT (%)")
    coverage_axis.set_title("(a) Coverage by kind of entry (target 95 %, dashed)")
    coverage_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)

    fit = next(result for result in results if result["label"] == "L64 10⁷")
    bins = np.linspace(-8, 6, 71)
    for kind in KINDS:
        histogram_axis.hist(fit["z_central"][kind], bins=bins, density=True, histtype="step", color=KIND_COLOR[kind], lw=1.4, label=kind)
    grid = np.linspace(-8, 6, 400)
    histogram_axis.plot(grid, stats.norm.pdf(grid), color=INK, lw=0.9, linestyle="--", label="standard normal")
    histogram_axis.set_xlabel("error / σ_vT (survival entries: + = extra decay)")
    histogram_axis.set_ylabel("density")
    histogram_axis.set_title("(b) Depth 64, 10⁷ shots: errors in units of σ_vT")
    histogram_axis.legend(loc="upper left")

    gate_positions = np.arange(len(GATE_LABELS))
    shown = [result for result in results if not result["label"].endswith("d1")]
    bar_width = 0.8 / len(shown)
    for index, result in enumerate(shown):
        group = result["label"].rsplit(" ", 1)[0] if result["shot_factor"] == 1 else result["label"]
        generator_axis.bar(gate_positions + (index - (len(shown) - 1) / 2) * bar_width, result["generators"]["decay_total_ratio"],
                           width=bar_width * 0.9, color=FIT_COLOR[group], label=group)
    generator_axis.axhline(1.0, color=INK, lw=0.8)
    generator_axis.set_ylim(0.8, None)
    generator_axis.set_xticks(gate_positions, GATE_LABELS, rotation=45, ha="right", rotation_mode="anchor")
    generator_axis.set_ylabel("Pauli decay total −tr L, estimate / truth")
    generator_axis.set_title("(c) Stochastic part of the error generators (d0)")
    generator_axis.legend(loc="upper right", ncol=2)

    labels = ("no correction", "one shift per class", "one shift per gate")
    keys = ("none", "per_class", "per_gate")
    for index, kind in enumerate(KINDS[:2]):
        values = [100 * fit["oracle"][kind][key] for key in keys]
        oracle_axis.bar(np.arange(3) + (index - 0.5) * 0.38, values, width=0.34, color=KIND_COLOR[kind], label=kind)
    oracle_axis.axhline(95, color=INK, lw=0.8, linestyle="--")
    oracle_axis.set_xticks(np.arange(3), labels)
    oracle_axis.set_ylabel("coverage of the survival entries (%)")
    oracle_axis.set_title("(d) Depth 64, 10⁷: oracle shift correction")
    oracle_axis.legend(loc="lower right")

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=200, bbox_inches="tight")
    print(f"\nfigure: {FIGURE_PATH}")


def main():
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rehearsal-dir", type=Path, default=budget.DEFAULT_REHEARSAL_DIRECTORY)
    parser.add_argument("--depth64-dir", type=Path, default=depth_stopping.DEFAULT_DEPTH_DIRECTORIES[64])
    parser.add_argument("--design-run-dir", type=Path, default=budget.DEFAULT_DESIGN_RUN_DIRECTORY)
    arguments = parser.parse_args()
    directories = dict(rehearsal=arguments.rehearsal_dir, depth64=arguments.depth64_dir)
    results, truth_summary = analyse(directories, arguments.design_run_dir / "points")
    print_tables(results, truth_summary)
    plot(results)


if __name__ == "__main__":
    main()
