"""Figures of the four-qubit experiment-design report (report_4q/report_4q_design.tex).

Every figure is drawn from outputs that already exist; nothing here fits or designs anything:

* the design scan of checkpoint 1 (``data/design_4q/2026-12-03_provisional``, FOUR_QUBIT_DEVICE.md Section 6);
* the rehearsal fits of checkpoint 2, re-run with freeze (``data/rehearsal_4q/2026-12-03_provisional``, Section 7.10);
* the two-qubit device bootstrap of 2026-11-30 (``data/device/2026-11-30_garnet_QB1_QB2``, TRANSFERABILITY.md 3.6).

The only computation that is not a read is the gauge-fixed PTM of the rehearsal truth (one unitary gauge fixing,
about 15 s); it is cached in ``report_4q/cache/truth_deviation.npz``.

Run from anywhere with the project environment:

    ~/.pyenv/versions/qcvv-env/bin/python playground/gauge/identifiability_and_cramer_rao/report_4q/make_figures.py

Colours follow the reference palette of the dataviz skill (categorical slots blue, orange, aqua; ordinal blue ramp
for the noise factors x1, x2, x4), validated with its ``validate_palette.js``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines
import matplotlib.patches
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from scipy.stats import norm

REPORT_DIRECTORY = Path(__file__).resolve().parent
STUDY_DIRECTORY = REPORT_DIRECTORY.parent
FIGURE_DIRECTORY = REPORT_DIRECTORY / "figures"
CACHE_DIRECTORY = REPORT_DIRECTORY / "cache"
DESIGN_DIRECTORY = STUDY_DIRECTORY / "data" / "design_4q" / "2026-12-03_provisional"
REHEARSAL_DIRECTORY = STUDY_DIRECTORY / "data" / "rehearsal_4q" / "2026-12-03_provisional"
DEVICE_2Q_DIRECTORY = STUDY_DIRECTORY / "data" / "device" / "2026-11-30_garnet_QB1_QB2"
SCRIPTS_DIRECTORY = STUDY_DIRECTORY / "scripts"

TARGET_HALF_WIDTH = 1e-2          # delta: target 95 % half-width of one gauge-fixed PTM element
GAUSSIAN_95_QUANTILE = 1.96       # Phi^{-1}(0.975)
DESIGN_MARGIN = 1.5               # shots per circuit must be at least 1.5 m_vT
CHOSEN_NUM_CIRCUITS, CHOSEN_MAX_LENGTH, CHOSEN_SHOTS = 2300, 40, 430
GATE_LABELS = ["Rx QB1", "Rx QB2", "Rx QB4", "Rx QB5", "Ry QB1", "Ry QB2", "Ry QB4", "Ry QB5", "CZ–CZ"]

# Reference palette (dataviz skill, references/palette.md), light mode.
INK = "#191919"
SECONDARY_INK = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
NOISE_FACTOR_COLORS = {1: "#84b9f3", 2: "#2370cd", 4: "#0e3d7e"}   # ordinal blue ramp, steps 250, 500, 700

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 8,
    "axes.labelcolor": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "xtick.color": SECONDARY_INK,
    "ytick.color": SECONDARY_INK,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.frameon": False,
    "legend.fontsize": 7,
    "lines.linewidth": 1.6,
    "lines.markersize": 5,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
})

TEXT_WIDTH_INCHES = 6.3


# ---------------------------------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------------------------------

def design_point_arrays(num_circuits: int, max_length: int, noise_factor: int, directory: Path = DESIGN_DIRECTORY):
    """Per-element arrays of one design evaluation (Fisher information at a rough prior).

    Args:
        num_circuits: N of the design.
        max_length: L_max of the design.
        noise_factor: 1, 2 or 4, the factor applied to the calibration infidelities when building the prior.
        directory: run folder holding ``points/N<N>_L<L>_x<factor>.npz``.

    Returns:
        The loaded ``numpy.lib.npyio.NpzFile`` (keys described in FOUR_QUBIT_DEVICE.md, Stage 2).
    """
    return np.load(directory / "points" / f"N{num_circuits}_L{max_length}_x{noise_factor}.npz")


def design_point_summary(num_circuits: int, max_length: int, noise_factor: int, directory: Path = DESIGN_DIRECTORY):
    """JSON summary of one design evaluation (worst widths, m_vT, rank, timing), same naming as the arrays."""
    return json.loads((directory / "points" / f"N{num_circuits}_L{max_length}_x{noise_factor}.json").read_text())


def shots_per_circuit_at_full_budget(num_circuits: int) -> int:
    """m_run = floor(10^6 / N), rounded down to a multiple of 10 (FOUR_QUBIT_DEVICE.md Section 0)."""
    return int(math.floor(1e6 / num_circuits / 10) * 10)


def worst_van_trees_width(arrays, shots_per_circuit):
    """Worst-element van Trees standard deviation at any number of shots, interpolated log-log on the saved grid.

    Uses prior width tau = 2 tau_0 (index 0 of ``prior_widths``), the width the design criterion uses.
    """
    log_grid = np.log(arrays["shot_grid"])
    log_worst = np.log(arrays["element_van_trees_sigma_max"][0])
    return np.exp(np.interp(np.log(shots_per_circuit), log_grid, log_worst))


def share_outside_tolerance(predicted_sigmas, tolerances):
    """Predicted share of elements with |error| > t, assuming Gaussian errors with the given widths.

    Args:
        predicted_sigmas: (num_elements,) standard deviations.
        tolerances: (num_tolerances,) values of t.

    Returns:
        (num_tolerances,) array: mean over elements of 2 * (1 - Phi(t / sigma)).
    """
    return np.array([np.mean(2 * norm.sf(tolerance / predicted_sigmas)) for tolerance in tolerances])


def observed_share_outside(absolute_errors, tolerances):
    """Observed share of |error| > t; NaN where it is zero, so that a log axis ends the curve cleanly."""
    shares = np.array([np.mean(absolute_errors > tolerance) for tolerance in tolerances])
    return np.where(shares > 0, shares, np.nan)


def choi_eigenvalues_per_gate(kraus_operators):
    """Normalized Choi eigenvalues of every gate, largest first.

    Args:
        kraus_operators: (num_gates, kraus_rank, d, d) complex Kraus operators.

    Returns:
        (num_gates, kraus_rank) eigenvalues of sum_r vec(K_r) vec(K_r)^dagger / d; they sum to 1 per gate.
    """
    num_gates, kraus_rank, dimension, _ = kraus_operators.shape
    vectors = kraus_operators.reshape(num_gates, kraus_rank, -1)
    gram_matrices = np.einsum("grk,gsk->grs", vectors.conj(), vectors)        # same nonzero spectrum as the Choi matrix
    eigenvalues = np.linalg.eigvalsh(gram_matrices)[:, ::-1].real / dimension
    return eigenvalues


def state_eigenvalues(state_root):
    """Eigenvalues of rho = A A^dagger for a state root A of shape (d, rank), largest first."""
    return np.sort(np.linalg.eigvalsh(state_root @ state_root.conj().T))[::-1]


def style_axis(axis, title=None):
    """Common axis chrome: left-aligned bold title, recessive grid below the data."""
    if title:
        axis.set_title(title)
    axis.set_axisbelow(True)


def save_figure(figure, name):
    """Save a figure as vector PDF (for LaTeX) and PNG (for a quick look) in report_4q/figures."""
    FIGURE_DIRECTORY.mkdir(exist_ok=True)
    figure.savefig(FIGURE_DIRECTORY / f"{name}.pdf")
    figure.savefig(FIGURE_DIRECTORY / f"{name}.png", dpi=200)
    plt.close(figure)
    print(f"saved {name}")


# ---------------------------------------------------------------------------------------------------------------------
# Figure: noise strength
# ---------------------------------------------------------------------------------------------------------------------

def figure_noise_strength():
    """How the strength of the noise of the prior changes what a design delivers.

    (a) Worst-element 95 % half-width at the full budget against the noise factor of the prior, for the two candidate
        designs; van Trees (solid) and data-only LAN (dashed).
    (b) Design curves of the chosen design (2300, 40) at x1, x2, x4: worst-element half-width against shots per
        circuit, with the shot count where the 1.5 margin is met marked.
    (c) Depth: worst-element van Trees half-width at the full budget against L_max (N = 2300), at x1 and x2.
    """
    figure, (noise_axis, curve_axis, depth_axis) = plt.subplots(1, 3, figsize=(TEXT_WIDTH_INCHES, 2.35),
                                                                gridspec_kw=dict(wspace=0.42))
    noise_factors = [1, 2, 4]
    candidates = [((2300, 40), BLUE, "o"), ((1750, 40), ORANGE, "s")]
    for (num_circuits, max_length), color, marker in candidates:
        shots = shots_per_circuit_at_full_budget(num_circuits)
        van_trees, data_only = [], []
        for factor in noise_factors:
            summary = design_point_summary(num_circuits, max_length, factor)
            van_trees.append(GAUSSIAN_95_QUANTILE * summary["worst_vt_at_run"])
            data_only.append(GAUSSIAN_95_QUANTILE * summary["worst_lan_at_run"])
        noise_axis.plot(noise_factors, van_trees, "-", color=color, marker=marker,
                        label=f"({num_circuits}, {max_length}), m = {shots}")
        noise_axis.plot(noise_factors, data_only, "--", color=color, marker=marker, markerfacecolor="white")
    noise_axis.axhline(TARGET_HALF_WIDTH, color=INK, lw=0.9)
    noise_axis.text(1.02, TARGET_HALF_WIDTH * 1.06, "target δ", color=INK, fontsize=7)
    design_legend = noise_axis.legend(loc="upper left", fontsize=6.3, handlelength=1.6, title="design (N, L$_{max}$)",
                                      title_fontsize=6.3)
    noise_axis.add_artist(design_legend)
    method_handles = [matplotlib.lines.Line2D([], [], color=SECONDARY_INK, ls="-", label="with prior (van Trees)"),
                      matplotlib.lines.Line2D([], [], color=SECONDARY_INK, ls="--", label="data only (LAN)")]
    noise_axis.legend(handles=method_handles, loc="lower right", fontsize=6.3, handlelength=1.8)
    noise_axis.set_xscale("log", base=2)
    noise_axis.set_xticks(noise_factors, ["×1", "×2", "×4"])
    noise_axis.set_yscale("log")
    noise_axis.set_ylim(3e-3, 2.2e-2)
    noise_axis.set_xlabel("noise of the prior (× calibration infidelity)")
    noise_axis.set_ylabel("worst element, 1.96 σ at full budget")
    style_axis(noise_axis, "(a) Noise factor")

    num_circuits, max_length = CHOSEN_NUM_CIRCUITS, CHOSEN_MAX_LENGTH
    shot_grid = np.logspace(np.log10(32), 4, 200)
    for factor in noise_factors:
        arrays = design_point_arrays(num_circuits, max_length, factor)
        worst = GAUSSIAN_95_QUANTILE * worst_van_trees_width(arrays, shot_grid)
        curve_axis.plot(shot_grid, worst, color=NOISE_FACTOR_COLORS[factor], label=f"×{factor}")
        summary = design_point_summary(num_circuits, max_length, factor)
        required = DESIGN_MARGIN * summary["m_vT"]
        if factor > 1:      # at x1 m_vT is only an upper limit (the lowest grid point), so no marker
            curve_axis.plot(required, GAUSSIAN_95_QUANTILE * worst_van_trees_width(arrays, required), "o",
                            color=NOISE_FACTOR_COLORS[factor], markeredgecolor="white", markeredgewidth=1.2, ms=6.5,
                            zorder=5)
            curve_axis.annotate(f"{required:.0f}", (required, GAUSSIAN_95_QUANTILE *
                                worst_van_trees_width(arrays, required)), xytext=(0, -11), textcoords="offset points",
                                fontsize=6.5, color=INK, ha="center")
    curve_axis.axhline(TARGET_HALF_WIDTH, color=INK, lw=0.9)
    curve_axis.axvline(CHOSEN_SHOTS, color=SECONDARY_INK, lw=0.9)
    curve_axis.text(CHOSEN_SHOTS * 1.1, 1.65e-3, f"run:\nm = {CHOSEN_SHOTS}", fontsize=6.5, color=SECONDARY_INK)
    curve_axis.text(5e3, TARGET_HALF_WIDTH * 1.07, "δ", fontsize=7.5, color=INK)
    curve_axis.set_xscale("log")
    curve_axis.set_yscale("log")
    curve_axis.set_ylim(1.5e-3, 2e-2)
    curve_axis.set_xlabel("shots per circuit m")
    curve_axis.set_ylabel("worst element, 1.96 σ$_{vT}$")
    curve_axis.legend(title="prior", title_fontsize=6.5, loc="lower left", fontsize=6.5)
    style_axis(curve_axis, "(b) Design (2300, 40)")

    depths = [24, 40, 64]
    for factor in [1, 2]:
        worst = [GAUSSIAN_95_QUANTILE * design_point_summary(2300, depth, factor)["worst_vt_at_run"] for depth in depths]
        depth_axis.plot(depths, worst, "-o", color=NOISE_FACTOR_COLORS[factor], label=f"×{factor}")
    depth_axis.set_xticks(depths)
    depth_axis.set_ylim(0, 7e-3)
    depth_axis.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value * 1e3:.0f}"))
    depth_axis.set_xlabel("maximal sequence length L$_{max}$")
    depth_axis.set_ylabel("worst element, 1.96 σ$_{vT}$ (×10$^{-3}$)")
    depth_axis.legend(title="prior", title_fontsize=6.5, loc="lower left")
    style_axis(depth_axis, "(c) Depth, N = 2300, m = 430")
    save_figure(figure, "noise_strength")


# ---------------------------------------------------------------------------------------------------------------------
# Figure: van Trees versus LAN
# ---------------------------------------------------------------------------------------------------------------------

def figure_van_trees():
    """What the van Trees width does, and how well it predicted the errors.

    (a) Per-direction standard deviation of the Fisher information of the chosen design at x2 and m = 430, sorted:
        data alone (LAN, 1/sqrt(m lambda_k)) and with the prior (1/sqrt(m lambda_k + tau^-2)), which is capped at
        tau = 2 tau_0.
    (b) Two-qubit device, 2026-11-30: share of (element, bootstrap replicate) pairs with |error| > t against the
        pre-registered van Trees prediction and the LAN prediction (both at the high prior).
    (c) Four-qubit rehearsal (simulated, freeze fits d0 and d1 of the rank-4 truth): share of elements with
        |error| > t against the predictions made at the design prior before any data.
    """
    figure, (spectrum_axis, device_axis, rehearsal_axis) = plt.subplots(
        1, 3, figsize=(TEXT_WIDTH_INCHES, 2.35), gridspec_kw=dict(wspace=0.38))

    arrays = design_point_arrays(CHOSEN_NUM_CIRCUITS, CHOSEN_MAX_LENGTH, 2)
    prior_width = arrays["prior_widths"][0]
    information = np.sort(arrays["eigenvalues"])[::-1] * CHOSEN_SHOTS
    direction_index = np.arange(1, information.size + 1)
    data_only = 1 / np.sqrt(information)
    with_prior = 1 / np.sqrt(information + prior_width ** -2)
    num_data_dominated = int(np.sum(information > prior_width ** -2))
    spectrum_axis.axvspan(num_data_dominated, information.size, color="#f3f3f3", lw=0, zorder=0)
    spectrum_axis.plot(direction_index, data_only, "--", color=ORANGE, label="data only (LAN)")
    spectrum_axis.plot(direction_index, with_prior, "-", color=BLUE, label="with prior (van Trees)")
    spectrum_axis.axhline(prior_width, color=INK, lw=0.8)
    spectrum_axis.text(4200, prior_width * 0.5, f"τ = 2τ$_0$ = {prior_width:.3f}", fontsize=6.5, color=INK)
    spectrum_axis.text((num_data_dominated + information.size) / 2, 6e-3,
                       f"{information.size - num_data_dominated:,} directions:\nerror capped by the prior",
                       fontsize=6.3, color=SECONDARY_INK, ha="center", va="top")
    spectrum_axis.text(num_data_dominated / 2, 0.25, f"{num_data_dominated:,}:\nset by\nthe data", fontsize=6.3,
                       color=SECONDARY_INK, ha="center", va="top")
    spectrum_axis.set_yscale("log")
    spectrum_axis.set_ylim(5e-4, 0.4)
    spectrum_axis.set_xlim(0, information.size)
    spectrum_axis.set_xlabel("Fisher direction k (best determined first)")
    spectrum_axis.set_ylabel("standard deviation along direction k")
    spectrum_axis.legend(loc="lower right", fontsize=6.3)
    style_axis(spectrum_axis, "(a) Fisher directions")

    tolerances = np.logspace(-4, -1.3, 80)
    device = np.load(DEVICE_2Q_DIRECTORY / "device" / "analysis.npz")
    device_axis.plot(tolerances, observed_share_outside(np.abs(device["errors"]).ravel(), tolerances), "-", color=INK,
                     lw=2, label="bootstrap")
    device_axis.plot(tolerances, share_outside_tolerance(device["sigma vT high prior"], tolerances), "--", color=BLUE,
                     label="van Trees")
    device_axis.plot(tolerances, share_outside_tolerance(device["sigma LAN high prior"], tolerances), ":",
                     color=ORANGE, lw=1.9, label="LAN")
    rehearsal_widths = design_point_arrays(CHOSEN_NUM_CIRCUITS, CHOSEN_MAX_LENGTH, 2)
    van_trees_sigma = rehearsal_widths["element_van_trees_at_run"][0]
    lan_sigma = rehearsal_widths["element_lan_sigma_one_shot"] / np.sqrt(CHOSEN_SHOTS)
    for label_index, fit_name in enumerate(["d0_T3_fz1", "d1_T3_fz1"]):
        errors = np.load(REHEARSAL_DIRECTORY / "fits" / f"{fit_name}.npz")["errors"]
        rehearsal_axis.plot(tolerances, observed_share_outside(np.abs(errors), tolerances), "-", color=INK, lw=2,
                            label="fits" if label_index == 0 else None)
    rehearsal_axis.plot(tolerances, share_outside_tolerance(van_trees_sigma, tolerances), "--", color=BLUE,
                        label="van Trees")
    rehearsal_axis.plot(tolerances, share_outside_tolerance(lan_sigma, tolerances), ":", color=ORANGE, lw=1.9,
                        label="LAN")
    for axis, title in [(device_axis, "(b) two-qubit device"), (rehearsal_axis, "(c) four-qubit simulation")]:
        axis.axvline(TARGET_HALF_WIDTH, color=INK, lw=0.9)
        axis.text(TARGET_HALF_WIDTH * 1.08, 0.3, "δ", fontsize=7.5, color=INK)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(2e-5, 8e-2)
        axis.set_xlabel("tolerance t on |e|")
        axis.set_ylim(1e-6, 1.6)
        axis.legend(loc="lower left", fontsize=6.3, handlelength=2.2)
        style_axis(axis, title)
    device_axis.set_ylabel("share of errors larger than t")
    save_figure(figure, "van_trees")
    return num_data_dominated, information.size


# ---------------------------------------------------------------------------------------------------------------------
# Figure: what delta means
# ---------------------------------------------------------------------------------------------------------------------

def truth_deviation_from_target():
    """Gauge-fixed PTM elements of the rehearsal truth minus the target, and the survival-entry mask.

    The truth is the 4Q rough prior x2 with noise seed 42 (FOUR_QUBIT_DEVICE.md 7). Gauge fixing as in the fits
    (``device_fit.gauge_fixed_elements``, unitary gauge closest to the target). Cached after the first call.

    Returns:
        deviation: (587520,) truth - target, rows 1..255 of the nine gates.
        is_survival_entry: (587520,) True where the target entry is +-1 (a Pauli mapped to +- a Pauli).
    """
    cache_file = CACHE_DIRECTORY / "truth_deviation.npz"
    if cache_file.exists():
        cached = np.load(cache_file)
        return cached["deviation"], cached["is_survival_entry"]
    sys.path.insert(0, str(SCRIPTS_DIRECTORY))
    import jax

    jax.config.update("jax_enable_x64", True)
    import device_fit
    import device_prior
    import fisher_matrix_free

    target_kraus = device_prior.target_gate_set("4QXYCZ")["kraus"]
    truth = np.load(REHEARSAL_DIRECTORY / "priors" / "x2.npz")
    _, truth_elements, _ = device_fit.gauge_fixed_elements((truth["kraus"], truth["povm"], truth["state"]),
                                                           target_kraus)
    target_elements = np.asarray(fisher_matrix_free.pauli_transfer_matrices(np.asarray(target_kraus)))[:, 1:, :]
    target_elements = target_elements.reshape(-1)
    deviation = np.asarray(truth_elements) - target_elements
    is_survival_entry = np.isclose(np.abs(target_elements), 1.0)
    CACHE_DIRECTORY.mkdir(exist_ok=True)
    np.savez(cache_file, deviation=deviation, is_survival_entry=is_survival_entry)
    return deviation, is_survival_entry


def figure_delta_scale():
    """Where delta sits against the predicted widths and against the size of the errors it should resolve.

    (a) Predicted 95 % half-widths of all 587 520 elements at the chosen design, prior x2, m = 430: one-qubit slots
        and CZ-CZ.
    (b) Size of the truth's own deviation from the target (rehearsal truth, prior x2) for the survival entries
        (target +-1, where incoherent decay shows) and all other entries (target 0, where coherent errors show).
    """
    arrays = design_point_arrays(CHOSEN_NUM_CIRCUITS, CHOSEN_MAX_LENGTH, 2)
    half_widths = GAUSSIAN_95_QUANTILE * arrays["element_van_trees_at_run"][0]
    gate_of_element = arrays["element_gate"]
    deviation, is_survival_entry = truth_deviation_from_target()

    figure, (width_axis, signal_axis) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_INCHES, 2.3),
                                                     gridspec_kw=dict(wspace=0.28))
    bins = np.logspace(-4, -1.6, 70)
    one_qubit = gate_of_element < 8
    width_axis.hist(half_widths[one_qubit], bins=bins, color=BLUE, alpha=0.85, label="8 one-qubit slots",
                    edgecolor="white", linewidth=0.3)
    width_axis.hist(half_widths[~one_qubit], bins=bins, color=ORANGE, alpha=0.9, label="CZ-CZ",
                    edgecolor="white", linewidth=0.3)
    median, worst = np.median(half_widths), half_widths.max()
    width_axis.set_ylim(0, 2.6e5)
    width_axis.axvline(TARGET_HALF_WIDTH, color=INK, lw=0.9)
    width_axis.text(TARGET_HALF_WIDTH * 1.08, 2.45e5, "δ", fontsize=7.5, va="top")
    for value, name, height, alignment, shift in [(median, "median", 1.75e5, "right", 0.93),
                                                  (worst, "worst", 1.15e5, "left", 1.07)]:
        width_axis.axvline(value, color=SECONDARY_INK, lw=0.8, ymax=height / 2.6e5 + 0.1)
        width_axis.text(value * shift, height, f"{name}\n{value * 1e3:.1f}×10$^{{-3}}$", fontsize=6.2, color=INK,
                        ha=alignment, va="bottom")
    width_axis.set_xscale("log")
    width_axis.set_xlabel("predicted 95 % half-width, 1.96 σ$_{vT}$")
    width_axis.set_ylabel("number of PTM elements")
    width_axis.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value / 1e3:.0f}k"))
    width_axis.legend(loc="upper left", fontsize=6.5)
    style_axis(width_axis, "(a) Predicted precision, (2300, 40), ×2")

    signal_bins = np.logspace(-6, -1.2, 70)
    signal_axis.hist(np.abs(deviation[~is_survival_entry]), bins=signal_bins, color=AQUA, alpha=0.85,
                     label="entries with target 0", edgecolor="white", linewidth=0.3)
    signal_axis.hist(np.abs(deviation[is_survival_entry]), bins=signal_bins, color=INK, alpha=0.75,
                     label="survival entries (target ±1)", edgecolor="white", linewidth=0.3)
    signal_axis.set_xscale("log")
    signal_axis.set_yscale("log")
    signal_axis.set_ylim(50, 1.2e6)
    signal_axis.axvline(TARGET_HALF_WIDTH, color=INK, lw=0.9)
    signal_axis.axvspan(median, worst, color="#cce3fd", lw=0, zorder=0)
    signal_axis.text(np.sqrt(median * worst), 1.0e6, "predicted\nhalf-widths", ha="center", va="top", fontsize=6.3,
                     color=SECONDARY_INK)
    signal_axis.text(TARGET_HALF_WIDTH * 1.12, 1.0e6, "δ", fontsize=7.5, va="top")
    signal_axis.set_xlabel("|truth − target| per PTM element")
    signal_axis.set_ylabel("number of PTM elements")
    signal_axis.legend(loc="upper left", fontsize=6.3)
    style_axis(signal_axis, "(b) What the errors look like, truth ×2")
    save_figure(figure, "delta_scale")

    survival_deviation = np.abs(deviation[is_survival_entry])
    other_deviation = np.abs(deviation[~is_survival_entry])
    return dict(median_half_width=median, worst_half_width=worst,
                survival_median=np.median(survival_deviation), survival_max=survival_deviation.max(),
                other_99th_percentile=np.percentile(other_deviation, 99), other_max=other_deviation.max(),
                share_other_above_median_width=np.mean(other_deviation > median),
                share_survival_above_median_width=np.mean(survival_deviation > median),
                num_survival=int(is_survival_entry.sum()))


# ---------------------------------------------------------------------------------------------------------------------
# Figure: rehearsal results
# ---------------------------------------------------------------------------------------------------------------------

REHEARSAL_FITS = {   # fit file stem: (label, colour, marker); colour = which truth, marker = which dataset
    "d0_T3_fz1": ("rank-4 truth, dataset 0", BLUE, "o"),
    "d1_T3_fz1": ("rank-4 truth, dataset 1", BLUE, "s"),
    "d0_T3_gates_k16_fz1": ("A: gates of rank 16", ORANGE, "^"),
    "d0_T3_gates_spam_k16_fz1": ("B: gates, state, POVM full rank", AQUA, "D"),
}


def figure_rehearsal():
    """Results of the four simulated four-qubit fits (with freeze), per gate and for the state.

    (a) Root-mean-square error over the root-mean-square predicted van Trees width (design prior), per gate.
    (b) Incoherent weight 1 - mu_1 of the estimate over the truth's, per gate.
    (c) The three small eigenvalues of the prepared state: truth (with LAN widths at m = 430), fits without freeze
        (all zero) and with freeze.
    """
    widths = design_point_arrays(CHOSEN_NUM_CIRCUITS, CHOSEN_MAX_LENGTH, 2)
    van_trees_sigma = widths["element_van_trees_at_run"][0]
    gate_of_element = widths["element_gate"]

    figure, (calibration_axis, weight_axis, state_axis) = plt.subplots(
        1, 3, figsize=(TEXT_WIDTH_INCHES, 2.45), gridspec_kw=dict(wspace=0.36, width_ratios=[1.25, 1.25, 0.9]))
    gate_positions = np.arange(9)
    offsets = np.linspace(-0.27, 0.27, len(REHEARSAL_FITS))
    incoherent_ratios = {}
    for offset, (fit_name, (label, color, marker)) in zip(offsets, REHEARSAL_FITS.items()):
        arrays = np.load(REHEARSAL_DIRECTORY / "fits" / f"{fit_name}.npz")
        summary = json.loads((REHEARSAL_DIRECTORY / "fits" / f"{fit_name}.json").read_text())
        errors = arrays["errors"]
        ratio_per_gate = [np.sqrt(np.mean(errors[gate_of_element == gate] ** 2) /
                                  np.mean(van_trees_sigma[gate_of_element == gate] ** 2)) for gate in range(9)]
        calibration_axis.plot(gate_positions + offset, ratio_per_gate, linestyle="none", marker=marker, color=color,
                              markeredgecolor="white", markeredgewidth=0.6, label=label)
        estimate_weight = 1 - choi_eigenvalues_per_gate(arrays["estimate_kraus"])[:, 0]
        truth_weight = np.asarray(summary["truth_rank_report"]["incoherent_weight_per_gate"])
        incoherent_ratios[fit_name] = estimate_weight / truth_weight
        weight_axis.plot(gate_positions + offset, estimate_weight / truth_weight, linestyle="none", marker=marker,
                         color=color, markeredgecolor="white", markeredgewidth=0.6, label=label)
    calibration_axis.axhline(1, color=INK, lw=0.9)
    calibration_axis.text(8.45, 1.015, "as predicted", ha="right", fontsize=6.3, color=INK)
    calibration_axis.set_ylim(0.75, 1.2)
    calibration_axis.set_ylabel("rms error / rms predicted width")
    style_axis(calibration_axis, "(a) Errors against the prediction")
    weight_axis.axhline(1, color=INK, lw=0.9)
    weight_axis.text(8.45, 1.03, "unbiased", ha="right", fontsize=6.3, color=INK)
    weight_axis.set_ylim(0.7, 1.9)
    weight_axis.set_ylabel("incoherent weight, estimate / truth")
    style_axis(weight_axis, "(b) Incoherent error per gate")
    for axis in (calibration_axis, weight_axis):
        axis.set_xticks(gate_positions, GATE_LABELS, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.5)
        axis.grid(axis="x", visible=False)
    handles, labels = calibration_axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, fontsize=6.5, bbox_to_anchor=(0.5, 1.07),
                  handletextpad=0.2, columnspacing=1.2)

    point = design_point_arrays(CHOSEN_NUM_CIRCUITS, CHOSEN_MAX_LENGTH, 2, directory=REHEARSAL_DIRECTORY)
    is_state_rate = point["small_eigenvalue_kinds"] == "state"
    state_rate_sigma = point["small_eigenvalue_lan_sigma_one_shot"][is_state_rate] / np.sqrt(CHOSEN_SHOTS)
    truth_state = state_eigenvalues(np.load(REHEARSAL_DIRECTORY / "priors" / "x2.npz")["state"])[1:4]
    eigenvalue_positions = np.arange(1, 4)
    state_axis.errorbar(eigenvalue_positions - 0.24, truth_state, yerr=state_rate_sigma, fmt="o", color=INK,
                        capsize=2.5, ms=5, label="truth ± LAN width")
    state_axis.plot(eigenvalue_positions - 0.08, np.zeros(3), "x", color=SECONDARY_INK, ms=6, mew=1.4,
                    label="fits without freeze (all 4)")
    for offset, fit_name in zip([0.08, 0.2, 0.32], ["d0_T3_fz1", "d1_T3_fz1", "d0_T3_gates_k16_fz1"]):
        label, color, marker = REHEARSAL_FITS[fit_name]
        estimate = state_eigenvalues(np.load(REHEARSAL_DIRECTORY / "fits" / f"{fit_name}.npz")["estimate_state"])[1:4]
        state_axis.plot(eigenvalue_positions + offset, estimate, linestyle="none", marker=marker, color=color,
                        markeredgecolor="white", markeredgewidth=0.6,
                        label="fits with freeze" if fit_name == "d0_T3_fz1" else None)
    state_axis.set_xticks(eigenvalue_positions, ["λ$_2$", "λ$_3$", "λ$_4$"])
    state_axis.grid(axis="x", visible=False)
    state_axis.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5e-3))
    state_axis.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value * 1e3:.0f}"))
    state_axis.set_ylabel("state eigenvalue (×10$^{-3}$)")
    state_axis.set_ylim(-1.5e-3, 2.5e-2)
    state_axis.legend(loc="upper right", fontsize=6, handletextpad=0.2, borderaxespad=0.1)
    style_axis(state_axis, "(c) Prepared state")
    save_figure(figure, "rehearsal")
    return incoherent_ratios


# ---------------------------------------------------------------------------------------------------------------------
# Figure: bootstrap
# ---------------------------------------------------------------------------------------------------------------------

def bootstrap_subsampling(subset_sizes, num_draws=2000, seed=1):
    """Re-analyse the 2Q device bootstrap (50 replicates) with fewer replicates, by drawing subsets.

    Args:
        subset_sizes: numbers of replicates B to emulate.
        num_draws: random subsets per B.
        seed: random seed.

    Returns:
        dict B -> dict of arrays over draws: worst-element 1.96 s_f, median s_f / sigma_vT (high prior), share of
        (element, replicate) pairs within delta.
    """
    analysis = np.load(DEVICE_2Q_DIRECTORY / "device" / "analysis.npz")
    errors = analysis["errors"]                       # (50 replicates, 1440 elements), replicate - estimate
    predicted_sigma = analysis["sigma vT high prior"]
    generator = np.random.default_rng(seed)
    results = {}
    for subset_size in subset_sizes:
        worst, median_ratio, within = [], [], []
        for _ in range(num_draws):
            chosen = generator.choice(errors.shape[0], subset_size, replace=False)
            standard_deviations = errors[chosen].std(axis=0, ddof=1)
            worst.append(GAUSSIAN_95_QUANTILE * standard_deviations.max())
            median_ratio.append(np.median(standard_deviations / predicted_sigma))
            within.append(np.mean(np.abs(errors[chosen]) <= TARGET_HALF_WIDTH))
        results[subset_size] = dict(worst=np.array(worst), median_ratio=np.array(median_ratio),
                                    within=np.array(within))
    return results


def figure_bootstrap():
    """How many bootstrap replicates, and what they cost.

    (a) The 2Q device bootstrap re-analysed with B < 50 replicates (random subsets of the 50), each statistic
        indexed to its value at B = 50: worst-element 1.96 s_f and median s_f / sigma_vT. Bands: 5-95 % over subsets.
    (b) Wall-clock time of the 4Q device fit plus B replicates on 4 workers of 2 cores, for the measured fit times
        and the 20-iteration cap; the 48 h rule of decision D1.
    """
    subset_sizes = [5, 10, 15, 20, 30, 40]
    results = bootstrap_subsampling(subset_sizes)
    analysis = np.load(DEVICE_2Q_DIRECTORY / "device" / "analysis.npz")
    full_worst = GAUSSIAN_95_QUANTILE * analysis["bootstrap_sd"].max()
    full_median_ratio = np.median(analysis["bootstrap_sd"] / analysis["sigma vT high prior"])

    figure, (precision_axis, cost_axis) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_INCHES, 2.35),
                                                       gridspec_kw=dict(wspace=0.3))
    sizes = np.array(subset_sizes + [50])
    for key, full_value, color, label in [("worst", full_worst, ORANGE, "worst element, 1.96 s$_f$"),
                                          ("median_ratio", full_median_ratio, BLUE, "median s$_f$ / σ$_{vT}$")]:
        medians = np.array([np.median(results[size][key]) for size in subset_sizes] + [full_value]) / full_value
        lower = np.array([np.percentile(results[size][key], 5) for size in subset_sizes] + [full_value]) / full_value
        upper = np.array([np.percentile(results[size][key], 95) for size in subset_sizes] + [full_value]) / full_value
        precision_axis.fill_between(sizes, lower, upper, color=color, alpha=0.18, lw=0)
        precision_axis.plot(sizes, medians, "-o", color=color, label=label, ms=4)
    precision_axis.axhline(1, color=INK, lw=0.9)
    precision_axis.set_xlabel("bootstrap replicates B")
    precision_axis.set_ylabel("value / value at B = 50")
    precision_axis.set_xticks([5, 10, 20, 30, 40, 50])
    precision_axis.set_ylim(0.75, 1.6)
    precision_axis.legend(loc="upper right")
    style_axis(precision_axis, "(a) two-qubit device bootstrap, fewer replicates")

    replicate_counts = np.arange(10, 81)
    num_workers = 4
    for fit_hours, color, label in [(2.1, "#84b9f3", "2.1 h per fit (fastest measured)"),
                                    (3.0, "#2370cd", "3.0 h per fit (slowest measured)"),
                                    (4.7, "#0e3d7e", "4.7 h per fit (cap of 20 iterations)")]:
        wall_hours = fit_hours + np.ceil(replicate_counts / num_workers) * fit_hours
        cost_axis.plot(replicate_counts, wall_hours, color=color, label=label)
    cost_axis.axhline(48, color=INK, lw=0.9)
    cost_axis.text(11, 49.5, "48 h rule", fontsize=6.5)
    cost_axis.axvline(50, color=SECONDARY_INK, lw=0.8)
    cost_axis.text(51, 6, "B = 50\n(planned)", fontsize=6.5, color=SECONDARY_INK)
    cost_axis.set_xlabel("bootstrap replicates B")
    cost_axis.set_ylabel("wall-clock hours on Baldur")
    cost_axis.set_ylim(0, 105)
    cost_axis.legend(loc="upper left", fontsize=6.3)
    style_axis(cost_axis, "(b) four-qubit device fit + B replicates, 4 × 2 cores")
    save_figure(figure, "bootstrap")
    return results, full_worst, full_median_ratio


# ---------------------------------------------------------------------------------------------------------------------
# Figure: resources
# ---------------------------------------------------------------------------------------------------------------------

def figure_resources():
    """Wall-clock time of every stage, from calibration snapshot to error bars (measured where marked)."""
    stages = [   # label, lower hours, upper hours, measured?
        ("Design scan: 12 Fisher evaluations, 8 cores", 5.0, 5.0, True),
        ("Rehearsal: 4 simulated fits in parallel", 2.1, 3.0, True),
        ("Run day: re-evaluate design, new calibration", 0.5, 1.0, False),
        ("QPU: 23 jobs, 989 000 shots (excl. queue)", 0.08, 0.1, False),
        ("Device fit (freeze, T3 rule)", 2.1, 4.7, False),
        ("Bootstrap, B = 50, 4 workers × 2 cores", 28.0, 39.0, False),
        ("Analysis: 5 Fisher evaluations at the estimate", 0.5, 1.5, False),
    ]
    figure, axis = plt.subplots(figsize=(TEXT_WIDTH_INCHES, 2.1))
    positions = np.arange(len(stages))[::-1]
    colors = {True: (BLUE, "#9dc8f7"), False: ("#8a8a8a", "#d2d2d2")}     # (lower end, extension to upper end)
    for position, (label, lower, upper, measured) in zip(positions, stages):
        solid, light = colors[measured]
        axis.barh(position, upper, height=0.55, color=light, edgecolor="white", linewidth=1.5)
        axis.barh(position, lower, height=0.55, color=solid, edgecolor="white", linewidth=1.5)
        text = f"{lower:g}–{upper:g} h" if upper > lower else f"{upper:g} h"
        if upper < 0.2:
            text = "≈ 5 min"
        axis.text(upper + 0.6, position, text, va="center", fontsize=6.8, color=INK)
    axis.set_yticks(positions, [stage[0] for stage in stages], fontsize=7)
    axis.grid(axis="y", visible=False)
    axis.set_xlim(0, 46)
    axis.set_xlabel("wall-clock hours (dark part: lower end; light part: up to the upper end)")
    legend_handles = [matplotlib.patches.Patch(color=BLUE, label="measured in the rehearsal or scan"),
                      matplotlib.patches.Patch(color="#8a8a8a", label="estimated from measured times")]
    axis.legend(handles=legend_handles, loc="center right", fontsize=6.8)
    style_axis(axis)
    save_figure(figure, "resources")


# ---------------------------------------------------------------------------------------------------------------------
# Figure: parameters against data
# ---------------------------------------------------------------------------------------------------------------------

def identifiable_parameters(kraus_rank, state_rank, povm_rank, dimension=16, num_gates=9, num_outcomes=16):
    """Number of identifiable parameters of the low-rank model (VALIDITY.md Section 8; unitary gauge only).

    n_id = n_g (2 d^2 r_K - d^2 - r_K^2) + (2 d r_rho - r_rho^2 - 1) + (2 n_out d r_E - d^2 - n_out r_E^2) - (d^2 - 1).
    """
    gates = num_gates * (2 * dimension ** 2 * kraus_rank - dimension ** 2 - kraus_rank ** 2)
    state = 2 * dimension * state_rank - state_rank ** 2 - 1
    povm = 2 * num_outcomes * dimension * povm_rank - dimension ** 2 - num_outcomes * povm_rank ** 2
    return gates + state + povm - (dimension ** 2 - 1)


def general_trace_preserving_parameters(dimension=16, num_gates=9, num_outcomes=16):
    """Gauge-invariant parameters of a general trace-preserving gate set (no rank limit, interior point).

    Gates: d^4 - d^2 each; state: d^2 - 1; POVM: (n_out - 1) d^2; minus the trace-preserving gauge group, d^4 - d^2.
    """
    gate_parameters = dimension ** 4 - dimension ** 2
    return num_gates * gate_parameters + (dimension ** 2 - 1) + (num_outcomes - 1) * dimension ** 2 - gate_parameters


def figure_identifiability():
    """Parameters each model needs from the data, against the independent data of the design."""
    independent_data = 15 * CHOSEN_NUM_CIRCUITS
    models = [
        ("Our model: Kraus rank 4,\nstate and POVM rank 4", identifiable_parameters(4, 4, 4)),
        ("Kraus rank 4,\nfull-rank state and POVM", identifiable_parameters(4, 16, 16)),
        ("Kraus rank 16,\nstate and POVM rank 4", identifiable_parameters(16, 4, 4)),
        ("General trace-preserving\ngate set (no rank limit)", general_trace_preserving_parameters()),
    ]
    figure, axis = plt.subplots(figsize=(TEXT_WIDTH_INCHES, 2.0))
    positions = np.arange(len(models))[::-1]
    for position, (label, count) in zip(positions, models):
        color = BLUE if count <= independent_data else "#9dc8f7"
        axis.barh(position, count, height=0.55, color=color, edgecolor="white", linewidth=1.5)
        axis.text(max(count, independent_data) * 1.12, position, f"{count:,}   (needs N ≥ {math.ceil(count / 15):,})",
                  va="center", fontsize=6.8, color=INK)
    axis.axvline(independent_data, color=INK, lw=1.0)
    axis.text(independent_data * 0.95, positions[0] + 0.55, f"independent data of the design:\n15 N = {independent_data:,}",
              fontsize=6.5, color=INK, ha="right", va="bottom")
    axis.set_ylim(-0.5, len(models) + 0.15)
    axis.set_xscale("log")
    axis.set_xlim(5e3, 3e6)
    axis.set_yticks(positions, [model[0] for model in models], fontsize=7)
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("identifiable (gauge-invariant) parameters")
    style_axis(axis)
    save_figure(figure, "identifiability")
    return {label.replace("\n", " "): count for label, count in models}, independent_data


if __name__ == "__main__":
    figure_noise_strength()
    num_data_dominated, num_directions = figure_van_trees()
    print(f"directions set by the data: {num_data_dominated} of {num_directions}")
    print("delta scale:", {key: (f"{value:.3e}" if isinstance(value, float) else value)
                           for key, value in figure_delta_scale().items()})
    ratios = figure_rehearsal()
    for name, ratio in ratios.items():
        print(f"incoherent weight ratio {name}: one-qubit mean {ratio[:8].mean():.2f}, CZ-CZ {ratio[8]:.2f}")
    subsampling, full_worst, full_median_ratio = figure_bootstrap()
    for size, values in subsampling.items():
        print(f"B = {size}: within delta {values['within'].mean():.5f} ± {values['within'].std():.5f}; worst "
              f"{np.median(values['worst']) / full_worst:.2f}×; median ratio "
              f"{np.median(values['median_ratio']):.3f} (B = 50: {full_median_ratio:.3f})")
    figure_resources()
    counts, independent_data = figure_identifiability()
    print("parameter counts:", counts, "independent data:", independent_data)
