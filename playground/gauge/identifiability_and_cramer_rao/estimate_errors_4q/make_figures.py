"""Figures and tables of the four-qubit estimate-error report (estimate_errors_4q/estimate_errors_4q.tex).

Question. How large are the errors of a four-qubit gate-set estimate against the true gate set, element by element,
and where in the Pauli transfer matrices (PTMs) do they sit?

Reference fit. d0_T3_m10x_fz1 of data/rehearsal_4q/2026-12-10_N2300_L64: design (N, L_max) = (2300, 64), design seed 0,
4300 shots per circuit (about 9.9e6 shots in total), truth = the x2 truth with noise seed 42, T3 settings, freeze 1
(FOUR_QUBIT_DEVICE.md 7.26-7.28; UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md Section 1.1).

Nothing is fitted or gauge-fixed here. The fit's npz already stores `errors`: the gauge-fixed PTM elements of the
estimate minus those of the truth, both gauge-fixed to the target (`device_fit.gauge_fixed_elements`), rows 1..255 of
every gate (row 0 is fixed by trace preservation), flattened as (gate, row, column). Run time: a few seconds.

Quantities.
- Error matrix of a gate: Delta R = R_hat - R (256 x 256, row 0 zero).
- Error frame: E = R_t^T Delta R, with R_t the target PTM. For a Clifford target R_t is a signed permutation,
  R_t[pi(P), P] = s_P, so E[P, Q] = s_P Delta R[pi(P), Q]: E holds the same numbers as Delta R, re-ordered and with
  some signs flipped. Its diagonal E[P, P] = s_P Delta R[pi(P), P] are the survival entries: negative where the
  estimate decays more than the truth.
- Widths sigma: per-element central van Trees widths at 4300 shots per circuit from the design point
  N2300_L64_x2 (script 52, `widths_at`), the unit used since FOUR_QUBIT_DEVICE 7.26. z = Delta R / sigma, carried
  into the error frame with the same signed permutation.
- Structure checks (on z, the identity row and column left out):
  * offset diagonals: the mean of z along each diagonal E[i, i + k] of the ordered matrix, times sqrt(n) (n entries
    on that diagonal): about N(0, 1) per offset if the entries were independent with exact widths. The entries of one
    gate are correlated, so this is a screen for stripes, not a test;
  * symmetric and antisymmetric parts of the off-diagonal entries, (Z + Z^T)/2 and (Z - Z^T)/2: for independent
    entries their RMS are equal. E = R_t^T R_hat - R_t^T R = exp(L_hat) - exp(L) = L_hat - L + O(|L| |L_hat - L|), with
    L the error generator, so the antisymmetric part of E is to first order the error of the coherent (antisymmetric)
    part of L (the split used in script 54).
- Truth's deviation D = R_t^T R - I (the truth's error map, to first order its error generator L). Ratios against D
  measure the error relative to the noise being estimated; dividing by |R| itself would compare with 1 on the survival
  entries and with near-zero values elsewhere. Exact identities used: (1 - F_e) = -sum_P D_PP / 256 and the error of
  the infidelity is -sum_P E_PP / 256, so its relative error is sum E_PP / sum D_PP; and E_PP / D_PP is the relative
  error of the survival deficit 1 - s_P R[pi(P), P] of Pauli P.
- Pauli order: by weight, then by support (qubits in the support, in the order QB1, QB2, QB4, QB5), then by Pauli
  index (base-4 digits, I X Y Z = 0 1 2 3, QB1 the most significant digit).

Outputs (in estimate_errors_4q/):
- figures/ptm_error_maps.png     E for the nine gates, diverging colour scale clipped at +-1e-3;
- figures/ptm_z_maps.png         E in units of sigma, clipped at +-3;
- figures/ptm_error_zoom.png     E of Rx QB1 and CZ-CZ at larger size, with the support blocks labelled;
- figures/ptm_block_rms.png      per gate, RMS (root mean square) of the off-diagonal entries of E in each
                                 (row weight, column weight) block;
- generated/element_summary.tex  per-gate table included by the report;
- generated/structure_summary.tex per-gate table of the structure checks below;
- generated/macros.tex           numbers quoted in the report's prose;
Section "errors against the truth's own noise" (needs the truth's gauge-fixed PTM: one gauge fixing of the x2 truth,
about 10 s, cached in cache/truth_elements.npz and reused while the truth file is unchanged):
- figures/truth_deviation_maps.png   D = R_t^T R - I of the truth, the same layout as ptm_error_maps, clipped at +-5e-3;
- figures/error_against_truth.png    |E| against |D| per entry (2D histogram of the off-diagonal entries; diagonal
                                     entries as dots), one-qubit gates pooled and CZ-CZ;
- figures/relative_error_maps.png    |E| / |D| on a log scale where |D| > 3 sigma (resolvable entries), blank elsewhere;
- figures/relative_block_ratio.png   ||E|| / ||D|| (Frobenius) of the off-diagonal entries per weight block;
- figures/diagonal_relative_errors.png  E_PP / D_PP per survival entry (relative error of the survival deficit),
                                     with the relative infidelity error sum E_PP / sum D_PP per gate;
- generated/relative_summary.tex, generated/relative_summary.json;
- generated/element_summary.json the same numbers.

Usage (from anywhere, with the project environment):
    ~/.pyenv/versions/qcvv-env/bin/python playground/gauge/identifiability_and_cramer_rao/estimate_errors_4q/make_figures.py
"""

from __future__ import annotations

import importlib
import itertools
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np

REPORT_DIRECTORY = Path(__file__).resolve().parent
STUDY_DIRECTORY = REPORT_DIRECTORY.parent
sys.path.insert(0, str(STUDY_DIRECTORY / "scripts"))
accuracy = importlib.import_module("52_element_accuracy_4q")

FIGURE_DIRECTORY = REPORT_DIRECTORY / "figures"
GENERATED_DIRECTORY = REPORT_DIRECTORY / "generated"
REHEARSAL_DIRECTORY = STUDY_DIRECTORY / "data" / "rehearsal_4q" / "2026-12-10_N2300_L64"
FIT_STEM = "d0_T3_m10x_fz1"
DESIGN_POINT_PATH = STUDY_DIRECTORY / "data" / "design_4q" / "2026-12-03_provisional" / "points" / "N2300_L64_x2.npz"
GATE_SET_NAME = "4QXYCZ"
QUBIT_NAMES = ("QB1", "QB2", "QB4", "QB5")
GATE_LABELS = ("Rx QB1", "Rx QB2", "Rx QB4", "Rx QB5", "Ry QB1", "Ry QB2", "Ry QB4", "Ry QB5", "CZ–CZ")
NUM_QUBITS = 4
NUM_GATES = 9
DIMENSION = 4 ** NUM_QUBITS                     # PTM side, 256
ZOOM_GATES = (0, 8)                             # Rx QB1 and CZ-CZ
ERROR_COLOUR_LIMIT = 1e-3                       # clip of the signed-error maps
Z_COLOUR_LIMIT = 3.0                            # clip of the maps in units of sigma

# Diverging blue <-> red with a neutral gray midpoint (dataviz reference palette: blue ramp steps 700 / 450,
# midpoint #efefef, red #ec4647 and a darker red of the same hue for the far end).
DIVERGING_COLOURS = ("#0e3d7e", "#257de0", "#efefef", "#ec4647", "#8f1d1e")
SEQUENTIAL_COLOURS = ("#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#1757ac", "#0e3d7e")
INK, SECONDARY_INK, GRID_INK = "#191919", "#666666", "#c2c2c2"


# ---------------------------------------------------------------- Pauli order

def pauli_digits(index: int) -> tuple[int, ...]:
    """Base-4 digits of a Pauli index, QB1 first (0 = I, 1 = X, 2 = Y, 3 = Z), as in `ptm_design.pauli_basis`."""
    return tuple((index // 4 ** (NUM_QUBITS - 1 - qubit)) % 4 for qubit in range(NUM_QUBITS))


def pauli_label(index: int) -> str:
    """The Pauli string of an index, e.g. 'IXIZ' (QB1 first)."""
    return "".join("IXYZ"[digit] for digit in pauli_digits(index))


def support_of(index: int) -> tuple[int, ...]:
    """Qubit positions (0..3) on which the Pauli acts non-trivially."""
    return tuple(qubit for qubit, digit in enumerate(pauli_digits(index)) if digit != 0)


def weight_support_order() -> np.ndarray:
    """Pauli indices sorted by weight, then by support (lexicographic in the qubit positions), then by index."""
    return np.array(sorted(range(DIMENSION), key=lambda index: (len(support_of(index)), support_of(index), index)))


def block_boundaries(order: np.ndarray):
    """Positions in `order` where the weight changes and where the support changes, plus the supports' spans.

    Returns:
        weight_edges: positions (between rows) at which a new weight starts;
        support_edges: positions at which a new support starts (weight edges included);
        support_spans: list of (support, first position, last position + 1).
    """
    supports = [support_of(index) for index in order]
    weight_edges = [position for position in range(1, DIMENSION) if len(supports[position]) != len(supports[position - 1])]
    support_edges = [position for position in range(1, DIMENSION) if supports[position] != supports[position - 1]]
    support_spans = []
    for support, group in itertools.groupby(enumerate(supports), key=lambda pair: pair[1]):
        positions = [position for position, _ in group]
        support_spans.append((support, positions[0], positions[-1] + 1))
    return weight_edges, support_edges, support_spans


# ---------------------------------------------------------------- data

def load_errors():
    """Error matrices, widths and target PTMs of the reference fit.

    Returns:
        dict with error_matrices (9 x 256 x 256, Delta R = R_hat - R), width_matrices (9 x 256 x 256, sigma; row 0 = inf
        so its z is 0), target_matrices (9 x 256 x 256), and the fit's JSON summary.
    """
    fit_arrays = np.load(REHEARSAL_DIRECTORY / "fits" / f"{FIT_STEM}.npz")
    fit_summary = json.loads((REHEARSAL_DIRECTORY / "fits" / f"{FIT_STEM}.json").read_text())
    stored_errors = fit_arrays["errors"].reshape(NUM_GATES, DIMENSION - 1, DIMENSION)
    error_matrices = np.concatenate([np.zeros((NUM_GATES, 1, DIMENSION)), stored_errors], axis=1)

    design_point = np.load(DESIGN_POINT_PATH)
    widths, _ = accuracy.widths_at(design_point, fit_summary["num_shots"])
    stored_widths = np.asarray(widths["central"]).reshape(NUM_GATES, DIMENSION - 1, DIMENSION)
    width_matrices = np.concatenate([np.full((NUM_GATES, 1, DIMENSION), np.inf), stored_widths], axis=1)

    target_kraus = accuracy.device_prior.target_gate_set(GATE_SET_NAME)["kraus"]
    target_matrices = np.asarray(accuracy.fisher_matrix_free.pauli_transfer_matrices(accuracy.jnp.asarray(target_kraus)))
    check_signed_permutation(target_matrices)
    return dict(error_matrices=error_matrices, width_matrices=width_matrices, target_matrices=target_matrices,
                fit_summary=fit_summary)


def check_signed_permutation(target_matrices: np.ndarray, tolerance: float = 1e-9):
    """Raise if a target PTM is not a signed permutation (the error-frame reading assumes Clifford targets)."""
    for gate, matrix in enumerate(target_matrices):
        rounded = np.round(matrix)
        if np.abs(matrix - rounded).max() > tolerance or not np.all(np.abs(rounded).sum(axis=0) == 1):
            raise ValueError(f"target PTM of gate {GATE_LABELS[gate]} is not a signed permutation")


def to_error_frame(matrices: np.ndarray, target_matrices: np.ndarray, order: np.ndarray) -> np.ndarray:
    """R_t^T M per gate, with rows and columns permuted into the weight-support order."""
    framed = np.einsum("gki,gkj->gij", target_matrices, matrices)
    return framed[:, order][:, :, order]


# ---------------------------------------------------------------- summary numbers

def gate_summary(framed_errors: np.ndarray, framed_z: np.ndarray, order: np.ndarray):
    """Per gate, over the 255 x 256 non-constant entries (row of the identity excluded):

    rms_all, max_abs_all            RMS and largest |E| over all entries;
    mean_diagonal, rms_diagonal     mean and RMS of the 255 survival entries E[P, P], P != I;
    rms_off_diagonal                RMS of the other entries;
    rms_z_off_diagonal              RMS of z over the other entries (1 if the widths are exact and there is no bias);
    mean_z_diagonal                 mean z of the survival entries;
    share_beyond_2_sigma            share of all entries with |z| > 2 (about 4.6 % for exact Gaussian widths).
    """
    identity_position = int(np.flatnonzero(order == 0)[0])
    non_constant_rows = np.ones(DIMENSION, dtype=bool)
    non_constant_rows[identity_position] = False
    diagonal_mask = np.eye(DIMENSION, dtype=bool) & non_constant_rows[:, None]
    off_diagonal_mask = ~np.eye(DIMENSION, dtype=bool) & non_constant_rows[:, None]
    all_mask = non_constant_rows[:, None] & np.ones(DIMENSION, dtype=bool)[None, :]
    rows = []
    for gate in range(NUM_GATES):
        errors, z = framed_errors[gate], framed_z[gate]
        rows.append(dict(
            gate=GATE_LABELS[gate],
            rms_all=float(np.sqrt(np.mean(errors[all_mask] ** 2))),
            max_abs_all=float(np.abs(errors[all_mask]).max()),
            mean_diagonal=float(errors[diagonal_mask].mean()),
            rms_diagonal=float(np.sqrt(np.mean(errors[diagonal_mask] ** 2))),
            rms_off_diagonal=float(np.sqrt(np.mean(errors[off_diagonal_mask] ** 2))),
            rms_z_off_diagonal=float(np.sqrt(np.mean(z[off_diagonal_mask] ** 2))),
            mean_z_diagonal=float(z[diagonal_mask].mean()),
            share_beyond_2_sigma=float(np.mean(np.abs(z[all_mask]) > 2)),
        ))
    return rows


def block_rms(framed_errors: np.ndarray, order: np.ndarray) -> np.ndarray:
    """RMS of the off-diagonal entries of E in each (row weight 1..4, column weight 0..4) block, per gate.

    Returns:
        array (9, 4, 5); row weight 0 is the constant identity row and is left out.
    """
    weights = np.array([len(support_of(index)) for index in order])
    off_diagonal = ~np.eye(DIMENSION, dtype=bool)
    result = np.zeros((NUM_GATES, NUM_QUBITS, NUM_QUBITS + 1))
    for row_weight in range(1, NUM_QUBITS + 1):
        for column_weight in range(NUM_QUBITS + 1):
            mask = (weights[:, None] == row_weight) & (weights[None, :] == column_weight) & off_diagonal
            result[:, row_weight - 1, column_weight] = np.sqrt(np.mean(framed_errors[:, mask] ** 2, axis=1))
    return result


def structure_checks(framed_z: np.ndarray, order: np.ndarray, num_strongest: int = 4, min_entries: int = 64):
    """Offset-diagonal screen and symmetric/antisymmetric split of z (module docstring), per gate.

    Returns:
        list of dicts: diagonal_standardized_mean (offset 0), strongest_offsets [(k, standardized mean, n)] among k != 0
        with at least min_entries entries, rms_standardized_mean_off (RMS over all k != 0; about 1 without stripes),
        rms_symmetric, rms_antisymmetric (off-diagonal), antisymmetric_share = rms_anti^2 / (rms_sym^2 + rms_anti^2).
    """
    identity_position = int(np.flatnonzero(order == 0)[0])
    off_diagonal = ~np.eye(DIMENSION - 1, dtype=bool)
    rows = []
    for gate in range(NUM_GATES):
        z = np.delete(np.delete(framed_z[gate], identity_position, axis=0), identity_position, axis=1)
        standardized = []
        for offset in range(-(DIMENSION - 2), DIMENSION - 1):
            values = np.diagonal(z, offset=offset)
            if len(values) >= min_entries:
                standardized.append((offset, float(values.mean() * np.sqrt(len(values))), len(values)))
        off_offsets = [entry for entry in standardized if entry[0] != 0]
        strongest = sorted(off_offsets, key=lambda entry: -abs(entry[1]))[:num_strongest]
        symmetric, antisymmetric = (z + z.T) / 2, (z - z.T) / 2
        rms_symmetric = float(np.sqrt(np.mean(symmetric[off_diagonal] ** 2)))
        rms_antisymmetric = float(np.sqrt(np.mean(antisymmetric[off_diagonal] ** 2)))
        rows.append(dict(gate=GATE_LABELS[gate],
                         diagonal_standardized_mean=next(entry[1] for entry in standardized if entry[0] == 0),
                         strongest_offsets=strongest,
                         rms_standardized_mean_off=float(np.sqrt(np.mean([entry[1] ** 2 for entry in off_offsets]))),
                         num_offsets_screened=len(off_offsets),
                         rms_symmetric=rms_symmetric, rms_antisymmetric=rms_antisymmetric,
                         antisymmetric_share=rms_antisymmetric ** 2 / (rms_symmetric ** 2 + rms_antisymmetric ** 2)))
    return rows


# ---------------------------------------------------------------- figures

def diverging_map():
    """Blue (negative) -> gray (zero) -> red (positive)."""
    return matplotlib.colors.LinearSegmentedColormap.from_list("diverging", DIVERGING_COLOURS)


def set_style():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.edgecolor": GRID_INK, "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK,
                         "text.color": INK, "axes.labelcolor": INK})


def draw_block_lines(axis, weight_edges, support_edges, show_support_lines: bool):
    """Thin gray lines between supports (optional) and darker lines between weights."""
    if show_support_lines:
        for edge in support_edges:
            if edge not in weight_edges:
                axis.axhline(edge - 0.5, color=GRID_INK, lw=0.3)
                axis.axvline(edge - 0.5, color=GRID_INK, lw=0.3)
    for edge in weight_edges:
        axis.axhline(edge - 0.5, color=SECONDARY_INK, lw=0.6)
        axis.axvline(edge - 0.5, color=SECONDARY_INK, lw=0.6)


def weight_ticks(axis, weight_edges):
    """Ticks at the centre of each weight block, labelled w = 0..4."""
    edges = [0] + list(weight_edges) + [DIMENSION]
    centres = [(edges[k] + edges[k + 1]) / 2 - 0.5 for k in range(len(edges) - 1)]
    labels = [f"w{k}" for k in range(len(centres))]
    axis.set_xticks(centres[1:], labels[1:], fontsize=6)       # w0 is the single identity row/column: not labelled
    axis.set_yticks(centres[1:], labels[1:], fontsize=6)
    axis.tick_params(length=0)


def grid_of_maps(values: np.ndarray, colour_limit: float, colour_label: str, subtitles, path: Path, weight_edges, support_edges):
    """3 x 3 small multiples of 256 x 256 maps with one shared diverging colour bar (values already in display units)."""
    figure, axes = plt.subplots(3, 3, figsize=(10, 10.6), gridspec_kw=dict(wspace=0.12, hspace=0.28))
    image = None
    for gate, axis in enumerate(axes.flat):
        image = axis.imshow(values[gate], cmap=diverging_map(), vmin=-colour_limit, vmax=colour_limit, interpolation="nearest")
        draw_block_lines(axis, weight_edges, support_edges, show_support_lines=False)
        weight_ticks(axis, weight_edges)
        axis.set_title(GATE_LABELS[gate], pad=12)
        axis.text(0, 1.012, subtitles[gate], transform=axis.transAxes, fontsize=6.5, color=SECONDARY_INK, va="bottom")
    colour_bar = figure.colorbar(image, ax=axes, orientation="horizontal", fraction=0.025, pad=0.04, extend="both")
    colour_bar.set_label(colour_label)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def zoom_figure(framed_errors: np.ndarray, path: Path, weight_edges, support_edges, support_spans):
    """Two gates at full size with support lines and the support of every block on the axes."""
    figure, axes = plt.subplots(1, 2, figsize=(13, 7.2), gridspec_kw=dict(wspace=0.22))
    wide_spans = [(support, first, last) for support, first, last in support_spans if last - first >= 9]
    weight_one = [(first, last) for support, first, last in support_spans if len(support) == 1]
    span_centres = [(weight_one[0][0] + weight_one[-1][1]) / 2 - 0.5] + [(first + last) / 2 - 0.5 for _, first, last in wide_spans]
    span_labels = ["w1"] + ["".join(QUBIT_NAMES[q][2:] for q in support) for support, _, _ in wide_spans]
    image = None
    for axis, gate in zip(axes, ZOOM_GATES):
        image = axis.imshow(1e3 * framed_errors[gate], cmap=diverging_map(), vmin=-1e3 * ERROR_COLOUR_LIMIT,
                            vmax=1e3 * ERROR_COLOUR_LIMIT, interpolation="nearest")
        draw_block_lines(axis, weight_edges, support_edges, show_support_lines=True)
        axis.set_xticks(span_centres, span_labels, fontsize=6, rotation=90)
        axis.set_yticks(span_centres, span_labels, fontsize=6)
        axis.tick_params(length=0)
        axis.set_title(GATE_LABELS[gate])
        axis.set_xlabel("column Pauli Q: support (qubit numbers)")
        axis.set_ylabel("row Pauli P: support (qubit numbers)")
    colour_bar = figure.colorbar(image, ax=axes, orientation="horizontal", fraction=0.04, pad=0.1, extend="both")
    colour_bar.set_label(r"$E = R_t^{\top}(\hat R - R)$ in units of $10^{-3}$, clipped at $\pm1$")
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def block_rms_figure(rms_blocks: np.ndarray, path: Path):
    """Per gate, a 4 x 5 grid of block RMS values (units 1e-3), one shared sequential scale, values printed."""
    figure, axes = plt.subplots(3, 3, figsize=(9, 7.4), gridspec_kw=dict(wspace=0.25, hspace=0.45))
    sequential = matplotlib.colors.LinearSegmentedColormap.from_list("sequential", SEQUENTIAL_COLOURS)
    scaled = rms_blocks * 1e3
    upper = float(scaled.max())
    image = None
    for gate, axis in enumerate(axes.flat):
        image = axis.imshow(scaled[gate], cmap=sequential, vmin=0, vmax=upper)
        for row in range(scaled.shape[1]):
            for column in range(scaled.shape[2]):
                value = scaled[gate, row, column]
                axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=6,
                          color="white" if value > 0.6 * upper else INK)
        axis.set_xticks(range(NUM_QUBITS + 1), [f"{k}" for k in range(NUM_QUBITS + 1)], fontsize=6.5)
        axis.set_yticks(range(NUM_QUBITS), [f"{k}" for k in range(1, NUM_QUBITS + 1)], fontsize=6.5)
        axis.tick_params(length=0)
        axis.set_title(GATE_LABELS[gate])
        if gate % 3 == 0:
            axis.set_ylabel("row weight")
        if gate >= 6:
            axis.set_xlabel("column weight")
    colour_bar = figure.colorbar(image, ax=axes, orientation="horizontal", fraction=0.03, pad=0.09)
    colour_bar.set_label(r"RMS of the off-diagonal entries of $E$ in the block ($10^{-3}$)")
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


# ---------------------------------------------------------------- table

def write_table(rows, fit_summary, path: Path):
    """LaTeX table body of the per-gate summary (numbers in 1e-3 where marked)."""
    lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r"gate & \makecell{RMS\\all} & \makecell{max\\$|E|$} & \makecell{mean\\diag.} & \makecell{RMS\\diag.} & "
             r"\makecell{RMS\\off-diag.} & \makecell{mean $z$\\diag.} & \makecell{RMS $z$\\off-diag.} & \makecell{$|z|>2$\\(\%)} \\",
             r" & \multicolumn{5}{c}{($10^{-3}$)} & & & \\", r"\midrule"]
    for row in rows:
        lines.append(f"{row['gate'].replace('–', '--')} & {1e3 * row['rms_all']:.3f} & {1e3 * row['max_abs_all']:.2f} & "
                     f"{1e3 * row['mean_diagonal']:+.3f} & {1e3 * row['rms_diagonal']:.3f} & {1e3 * row['rms_off_diagonal']:.3f} & "
                     f"{row['mean_z_diagonal']:+.2f} & {row['rms_z_off_diagonal']:.2f} & {100 * row['share_beyond_2_sigma']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def write_structure_table(structure_rows, path: Path):
    """LaTeX table of the structure checks."""
    lines = [r"\begin{tabular}{lrrlrrr}", r"\toprule",
             r"gate & \makecell{diagonal\\$\sqrt{n}\,\bar z$} & \makecell{RMS $\sqrt{n}\,\bar z$\\$k\neq0$} & "
             r"strongest offsets $k$: $\sqrt{n}\,\bar z$ & \makecell{RMS\\sym.} & \makecell{RMS\\antisym.} & \makecell{antisym.\\share} \\",
             r"\midrule"]
    for row in structure_rows:
        offsets = ", ".join(f"${int(k):+d}$: ${value:+.1f}$" for k, value, _ in row["strongest_offsets"][:3])
        lines.append(f"{row['gate'].replace('–', '--')} & ${row['diagonal_standardized_mean']:+.1f}$ & {row['rms_standardized_mean_off']:.2f} & "
                     f"{offsets} & {row['rms_symmetric']:.2f} & {row['rms_antisymmetric']:.2f} & {row['antisymmetric_share']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def write_macros(fit_summary, rows, structure_rows, path: Path, extra_macros=None):
    """A few numbers the text quotes, as macros, so the prose never carries hand-copied values."""
    one_qubit_mean_diagonal = np.mean([row["mean_diagonal"] for row in rows[:8]])
    one_qubit_shares = [row["antisymmetric_share"] for row in structure_rows[:8]]
    one_qubit_rms_z = [row["rms_z_off_diagonal"] for row in rows[:8]]
    one_qubit_rms = [row["rms_off_diagonal"] for row in rows[:8]]
    macros = {
        "FitWorstError": f"{1e3 * fit_summary['worst_abs_error']:.2f}",
        "FitMedianError": f"{1e3 * fit_summary['median_abs_error']:.2f}",
        "FitShots": f"{fit_summary['num_shots']}",
        "OneQubitMeanDiagonal": f"{1e3 * one_qubit_mean_diagonal:+.2f}",
        "TwoQubitMeanDiagonal": f"{1e3 * rows[8]['mean_diagonal']:+.2f}",
        "OneQubitAntisymShareMin": f"{min(one_qubit_shares):.2f}",
        "OneQubitAntisymShareMax": f"{max(one_qubit_shares):.2f}",
        "TwoQubitAntisymShare": f"{structure_rows[8]['antisymmetric_share']:.2f}",
        "OneQubitRmsZMin": f"{min(one_qubit_rms_z):.2f}",
        "OneQubitRmsZMax": f"{max(one_qubit_rms_z):.2f}",
        "TwoQubitRmsZ": f"{rows[8]['rms_z_off_diagonal']:.2f}",
        "OneQubitRmsMin": f"{1e3 * min(one_qubit_rms):.2f}",
        "OneQubitRmsMax": f"{1e3 * max(one_qubit_rms):.2f}",
        "TwoQubitRms": f"{1e3 * rows[8]['rms_off_diagonal']:.2f}",
        "NumOffsetsScreened": f"{structure_rows[0]['num_offsets_screened']}",
    }
    macros.update(extra_macros or {})
    path.write_text("".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in macros.items()))


# ---------------------------------------------------------------- errors against the truth's own noise

TRUTH_CACHE_PATH = REPORT_DIRECTORY / "cache" / "truth_elements.npz"
TRUTH_COLOUR_LIMIT = 5e-3                       # clip of the truth-deviation maps
RESOLVED_THRESHOLD = 3.0                        # an off-diagonal entry counts as resolvable where |D| > 3 sigma
RELATIVE_RANGE = (1e-2, 1.0)                    # colour range of |E| / |D|


def truth_fingerprint(truth) -> str:
    """SHA-256 of the truth's arrays, so a cached gauge fixing is only reused for the same truth."""
    import hashlib
    digest = hashlib.sha256()
    for key in ("kraus", "povm", "state"):
        digest.update(np.ascontiguousarray(truth[key]).tobytes())
    return digest.hexdigest()


def load_truth_matrices() -> np.ndarray:
    """Gauge-fixed PTMs of the x2 truth (9 x 256 x 256), from the cache or by one gauge fixing (about 10 s)."""
    truth = np.load(REHEARSAL_DIRECTORY / "priors" / "x2.npz")
    fingerprint = truth_fingerprint(truth)
    if TRUTH_CACHE_PATH.exists():
        cached = np.load(TRUTH_CACHE_PATH)
        if "fingerprint" in cached.files and str(cached["fingerprint"]) == fingerprint:
            elements = cached["elements"]
        else:
            elements = None
    else:
        elements = None
    if elements is None:
        print("gauge-fixing the truth (about 10 s) ...", flush=True)
        target_kraus = accuracy.device_prior.target_gate_set(GATE_SET_NAME)["kraus"]
        _, elements, _ = accuracy.device_fit.gauge_fixed_elements((truth["kraus"], truth["povm"], truth["state"]), target_kraus)
        elements = np.asarray(elements)
        TRUTH_CACHE_PATH.parent.mkdir(exist_ok=True)
        np.savez(TRUTH_CACHE_PATH, elements=elements, fingerprint=fingerprint)
    matrices = np.concatenate([np.zeros((NUM_GATES, 1, DIMENSION)), elements.reshape(NUM_GATES, DIMENSION - 1, DIMENSION)], axis=1)
    matrices[:, 0, 0] = 1.0
    return matrices


def widths_to_error_frame(width_matrices: np.ndarray, target_matrices: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Per-element widths moved like the entries of R_t^T M: entry (P, Q) takes the width of (pi(P), Q). Done by indexing,
    not by a matrix product, because the identity row holds inf (inf * 0 would give nan)."""
    framed = np.empty_like(width_matrices)
    for gate in range(NUM_GATES):
        permutation = np.argmax(np.abs(target_matrices[gate]), axis=0)          # permutation[P] = pi(P)
        framed[gate] = width_matrices[gate][permutation]
    return framed[:, order][:, :, order]


def entry_masks(order: np.ndarray):
    """Boolean masks over a framed 256 x 256 matrix: diagonal and off-diagonal entries outside the identity row."""
    identity_position = int(np.flatnonzero(order == 0)[0])
    non_constant_rows = np.ones(DIMENSION, dtype=bool)
    non_constant_rows[identity_position] = False
    diagonal = np.eye(DIMENSION, dtype=bool) & non_constant_rows[:, None]
    off_diagonal = ~np.eye(DIMENSION, dtype=bool) & non_constant_rows[:, None]
    return diagonal, off_diagonal, identity_position


def relative_summary(framed_truth: np.ndarray, framed_errors: np.ndarray, framed_widths: np.ndarray, order: np.ndarray):
    """Per gate, the error measured against the truth's deviation D (module docstring):

    rms_truth_off, max_abs_truth_off   RMS and largest |D| off the diagonal; median_abs_truth_off its median;
    mean_truth_diagonal                mean D_PP (= -(256/255)(1 - F_e) of the truth);
    ratio_all, ratio_off, ratio_diag   ||E|| / ||D|| (Frobenius) over all non-constant, off-diagonal, diagonal entries;
    relative_infidelity_error          sum E_PP / sum D_PP: (estimated - true infidelity) / true infidelity;
    median_abs_relative_diagonal       median over P of |E_PP / D_PP|;
    sd_relative_diagonal               standard deviation over P of E_PP / D_PP (scatter about the gate's shift);
    share_resolved                     share of off-diagonal entries with |D| > 3 sigma;
    median_relative_resolved           median |E| / |D| over those entries;
    share_truth_exceeds_error          share of off-diagonal entries with |D| > |E|;
    truth_antisymmetric_share          antisymmetric share of the variance of D off the diagonal (identity row and
                                       column removed), as for z in structure_checks.
    """
    diagonal, off_diagonal, identity_position = entry_masks(order)
    rows = []
    for gate in range(NUM_GATES):
        truth, errors, widths = framed_truth[gate], framed_errors[gate], framed_widths[gate]
        resolved = off_diagonal & (np.abs(truth) > RESOLVED_THRESHOLD * widths)
        reduced = np.delete(np.delete(truth, identity_position, axis=0), identity_position, axis=1)
        reduced_off = ~np.eye(DIMENSION - 1, dtype=bool)
        symmetric_variance = np.mean(((reduced + reduced.T) / 2)[reduced_off] ** 2)
        antisymmetric_variance = np.mean(((reduced - reduced.T) / 2)[reduced_off] ** 2)
        non_constant = diagonal | off_diagonal
        identity_column = np.zeros((DIMENSION, DIMENSION), dtype=bool)
        identity_column[:, identity_position] = True
        identity_column &= off_diagonal
        rows.append(dict(
            gate=GATE_LABELS[gate],
            rms_truth_off=float(np.sqrt(np.mean(truth[off_diagonal] ** 2))),
            max_abs_truth_off=float(np.abs(truth[off_diagonal]).max()),
            median_abs_truth_off=float(np.median(np.abs(truth[off_diagonal]))),
            mean_truth_diagonal=float(truth[diagonal].mean()),
            ratio_all=float(np.linalg.norm(errors[non_constant]) / np.linalg.norm(truth[non_constant])),
            ratio_off=float(np.linalg.norm(errors[off_diagonal]) / np.linalg.norm(truth[off_diagonal])),
            ratio_diag=float(np.linalg.norm(errors[diagonal]) / np.linalg.norm(truth[diagonal])),
            relative_infidelity_error=float(errors[diagonal].sum() / truth[diagonal].sum()),
            median_abs_relative_diagonal=float(np.median(np.abs(errors[diagonal] / truth[diagonal]))),
            sd_relative_diagonal=float(np.std(errors[diagonal] / truth[diagonal], ddof=1)),
            share_resolved=float(resolved.sum() / off_diagonal.sum()),
            median_relative_resolved=float(np.median(np.abs(errors[resolved]) / np.abs(truth[resolved]))) if resolved.any() else float("nan"),
            share_truth_exceeds_error=float(np.mean(np.abs(truth[off_diagonal]) > np.abs(errors[off_diagonal]))),
            truth_antisymmetric_share=float(antisymmetric_variance / (symmetric_variance + antisymmetric_variance)),
            rms_truth_nonunital=float(np.sqrt(np.mean(truth[identity_column] ** 2))),
            rms_error_nonunital=float(np.sqrt(np.mean(errors[identity_column] ** 2))),
            ratio_nonunital=float(np.linalg.norm(errors[identity_column]) / np.linalg.norm(truth[identity_column])),
        ))
    return rows


def block_ratio(framed_truth: np.ndarray, framed_errors: np.ndarray, order: np.ndarray) -> np.ndarray:
    """||E|| / ||D|| over the off-diagonal entries of each (row weight 1..4, column weight 0..4) block, per gate."""
    weights = np.array([len(support_of(index)) for index in order])
    off_diagonal = ~np.eye(DIMENSION, dtype=bool)
    result = np.zeros((NUM_GATES, NUM_QUBITS, NUM_QUBITS + 1))
    for row_weight in range(1, NUM_QUBITS + 1):
        for column_weight in range(NUM_QUBITS + 1):
            mask = (weights[:, None] == row_weight) & (weights[None, :] == column_weight) & off_diagonal
            result[:, row_weight - 1, column_weight] = (np.linalg.norm(framed_errors[:, mask], axis=1)
                                                        / np.linalg.norm(framed_truth[:, mask], axis=1))
    return result


def block_grid_figure(values: np.ndarray, colour_label: str, path: Path, number_format: str = "{:.2f}", upper: float | None = None):
    """Per gate, a 4 x 5 grid (row weight 1..4, column weight 0..4) of one quantity, values printed, one shared scale
    from 0 to `upper` (default: the largest value; larger values take the darkest colour)."""
    figure, axes = plt.subplots(3, 3, figsize=(9, 7.4), gridspec_kw=dict(wspace=0.25, hspace=0.45))
    sequential = matplotlib.colors.LinearSegmentedColormap.from_list("sequential", SEQUENTIAL_COLOURS)
    upper = float(values.max()) if upper is None else upper
    image = None
    for gate, axis in enumerate(axes.flat):
        image = axis.imshow(values[gate], cmap=sequential, vmin=0, vmax=upper)
        for row in range(values.shape[1]):
            for column in range(values.shape[2]):
                value = values[gate, row, column]
                axis.text(column, row, number_format.format(value), ha="center", va="center", fontsize=6,
                          color="white" if value > 0.6 * upper else INK)
        axis.set_xticks(range(NUM_QUBITS + 1), [f"{k}" for k in range(NUM_QUBITS + 1)], fontsize=6.5)
        axis.set_yticks(range(NUM_QUBITS), [f"{k}" for k in range(1, NUM_QUBITS + 1)], fontsize=6.5)
        axis.tick_params(length=0)
        axis.set_title(GATE_LABELS[gate])
        if gate % 3 == 0:
            axis.set_ylabel("row weight")
        if gate >= 6:
            axis.set_xlabel("column weight")
    colour_bar = figure.colorbar(image, ax=axes, orientation="horizontal", fraction=0.03, pad=0.09,
                                 extend="max" if values.max() > upper else "neither")
    colour_bar.set_label(colour_label)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def error_against_truth_figure(framed_truth: np.ndarray, framed_errors: np.ndarray, framed_widths: np.ndarray, order: np.ndarray, path: Path):
    """|E| against |D| per entry: 2D histogram of the off-diagonal entries, diagonal entries as dots, reference lines
    |E| = |D|, 0.1 |D|, 0.01 |D|, the running median of |E| in bins of |D|, and the median 3 sigma as a vertical line."""
    diagonal, off_diagonal, _ = entry_masks(order)
    groups = (("one-qubit gates (8 pooled)", slice(0, 8)), ("CZ–CZ", slice(8, 9)))
    sequential = matplotlib.colors.LinearSegmentedColormap.from_list("sequential", SEQUENTIAL_COLOURS[1:])
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw=dict(wspace=0.22))
    x_edges, y_edges = np.geomspace(1e-7, 5e-2, 70), np.geomspace(1e-7, 1e-2, 60)
    image = None
    for axis, (title, gates) in zip(axes, groups):
        truth_off = np.abs(framed_truth[gates][:, off_diagonal]).ravel()
        error_off = np.abs(framed_errors[gates][:, off_diagonal]).ravel()
        counts, _, _ = np.histogram2d(np.clip(truth_off, 1.01e-7, None), np.clip(error_off, 1.01e-7, None), bins=(x_edges, y_edges))
        image = axis.pcolormesh(x_edges, y_edges, np.ma.masked_equal(counts.T, 0), cmap=sequential,
                                norm=matplotlib.colors.LogNorm(vmin=1, vmax=max(counts.max(), 10)))
        axis.plot(np.abs(framed_truth[gates][:, diagonal]).ravel(), np.abs(framed_errors[gates][:, diagonal]).ravel(),
                  linestyle="none", marker="o", markersize=2.2, color="#f47230", alpha=0.7, label="diagonal (survival) entries")
        bin_edges = np.geomspace(1e-6, 3e-2, 25)
        bin_index = np.digitize(truth_off, bin_edges)
        centres, medians = [], []
        for k in range(1, len(bin_edges)):
            in_bin = bin_index == k
            if in_bin.sum() >= 50:
                centres.append(np.sqrt(bin_edges[k - 1] * bin_edges[k]))
                medians.append(np.median(error_off[in_bin]))
        axis.plot(centres, medians, color=INK, lw=1.6, label="median |E| in bins of |D| (off-diagonal)")
        line_x = np.array([1e-7, 5e-2])
        for factor, style, text in ((1.0, "--", "|E| = |D|"), (0.1, "-.", "|E| = 0.1 |D|"), (0.01, (0, (1, 1.5)), "|E| = 0.01 |D|")):
            axis.plot(line_x, factor * line_x, color=SECONDARY_INK, lw=0.9, linestyle=style, label=text)
        three_sigma = RESOLVED_THRESHOLD * np.median(framed_widths[gates][:, off_diagonal])
        axis.axvline(three_sigma, color="#2a9d5c", lw=1.0, linestyle="--", label="median 3σ (vT width) of the off-diagonal entries")
        axis.set_xscale("log"); axis.set_yscale("log")
        axis.set_xlim(1e-7, 5e-2); axis.set_ylim(1e-7, 1e-2)
        axis.set_xlabel("|D|: truth's deviation from the target")
        axis.set_ylabel("|E|: error of the estimate")
        axis.set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.45, 0.0), ncol=3, fontsize=7, frameon=False)
    colour_bar = figure.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    colour_bar.set_label("off-diagonal entries per cell")
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def relative_error_maps(framed_truth: np.ndarray, framed_errors: np.ndarray, framed_widths: np.ndarray, order: np.ndarray,
                        subtitles, path: Path, weight_edges):
    """|E| / |D| on a log colour scale where |D| > 3 sigma (diagonal included); other entries left blank (white)."""
    diagonal, off_diagonal, _ = entry_masks(order)
    sequential = matplotlib.colors.LinearSegmentedColormap.from_list("sequential", SEQUENTIAL_COLOURS[1:])
    sequential.set_bad("#ffffff")
    figure, axes = plt.subplots(3, 3, figsize=(10, 10.6), gridspec_kw=dict(wspace=0.12, hspace=0.28))
    image = None
    for gate, axis in enumerate(axes.flat):
        truth, errors, widths = framed_truth[gate], framed_errors[gate], framed_widths[gate]
        shown = (diagonal | off_diagonal) & (np.abs(truth) > RESOLVED_THRESHOLD * widths)
        ratio = np.where(shown, np.abs(errors) / np.where(shown, np.abs(truth), 1.0), np.nan)
        image = axis.imshow(np.ma.masked_invalid(np.clip(ratio, *RELATIVE_RANGE)), cmap=sequential,
                            norm=matplotlib.colors.LogNorm(*RELATIVE_RANGE), interpolation="nearest")
        draw_block_lines(axis, weight_edges, [], show_support_lines=False)
        weight_ticks(axis, weight_edges)
        axis.set_title(GATE_LABELS[gate], pad=12)
        axis.text(0, 1.012, subtitles[gate], transform=axis.transAxes, fontsize=6.5, color=SECONDARY_INK, va="bottom")
    colour_bar = figure.colorbar(image, ax=axes, orientation="horizontal", fraction=0.025, pad=0.04, extend="both")
    colour_bar.set_label(r"$|E|/|D|$ where $|D| > 3\sigma$ (blank elsewhere), clipped to [0.01, 1]")
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def diagonal_relative_figure(framed_truth: np.ndarray, framed_errors: np.ndarray, order: np.ndarray, relative_rows, path: Path):
    """E_PP / D_PP of the 255 survival entries per gate (jittered dots) with the relative infidelity error per gate."""
    diagonal, _, _ = entry_masks(order)
    figure, axis = plt.subplots(figsize=(8, 3.6))
    generator = np.random.default_rng(0)                  # jitter only, for legibility
    for gate in range(NUM_GATES):
        relative = framed_errors[gate][diagonal] / framed_truth[gate][diagonal]
        axis.plot(gate + generator.uniform(-0.25, 0.25, relative.size), 100 * relative, linestyle="none", marker="o",
                  markersize=2.2, color="#257de0", alpha=0.45, label="survival entry, $E_{PP}/D_{PP}$" if gate == 0 else None)
        axis.plot(gate, 100 * relative_rows[gate]["relative_infidelity_error"], linestyle="none", marker="D", markersize=6,
                  color=INK, markeredgecolor="white", markeredgewidth=0.8,
                  label=r"infidelity, $\sum E_{PP}/\sum D_{PP}$" if gate == 0 else None)
    axis.axhline(0, color=INK, lw=0.8)
    axis.set_xticks(range(NUM_GATES), GATE_LABELS, fontsize=7)
    axis.set_ylabel("relative error (%)\n(positive: estimate decays more)")
    axis.grid(axis="y", color="#e7e7e7", lw=0.6)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=7)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def write_relative_table(relative_rows, path: Path):
    """LaTeX table of relative_summary."""
    lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r"gate & \makecell{RMS $D$\\off-diag.\\($10^{-3}$)} & \makecell{$\lVert E\rVert/\lVert D\rVert$\\off-diag.} & "
             r"\makecell{$\lVert E\rVert/\lVert D\rVert$\\diag.} & \makecell{infidelity\\rel.\ error\\(\%)} & "
             r"\makecell{median\\$|E_{PP}/D_{PP}|$\\(\%)} & \makecell{$|D|>3\sigma$\\off-diag.\\(\%)} & "
             r"\makecell{median $|E|/|D|$\\where $|D|>3\sigma$\\(\%)} & \makecell{antisym.\\share\\of $D$} \\",
             r"\midrule"]
    for row in relative_rows:
        lines.append(f"{row['gate'].replace('–', '--')} & {1e3 * row['rms_truth_off']:.2f} & {row['ratio_off']:.3f} & {row['ratio_diag']:.3f} & "
                     f"${100 * row['relative_infidelity_error']:+.1f}$ & {100 * row['median_abs_relative_diagonal']:.1f} & "
                     f"{100 * row['share_resolved']:.1f} & {100 * row['median_relative_resolved']:.1f} & {row['truth_antisymmetric_share']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def relative_macros(relative_rows) -> dict:
    """Numbers of the relative section quoted in the prose."""
    one_qubit, two_qubit = relative_rows[:8], relative_rows[8]
    span = lambda key, scale=1.0, digits=2: (f"{scale * min(row[key] for row in one_qubit):.{digits}f}",
                                            f"{scale * max(row[key] for row in one_qubit):.{digits}f}")
    macros = {}
    for name, key, scale, digits in (("RatioOff", "ratio_off", 1, 2), ("RatioDiag", "ratio_diag", 1, 2),
                                     ("TruthRmsOff", "rms_truth_off", 1e3, 1), ("TruthMaxOff", "max_abs_truth_off", 1e3, 0),
                                     ("TruthMedianOff", "median_abs_truth_off", 1e3, 2), ("ShareResolved", "share_resolved", 100, 0),
                                     ("MedianRelResolved", "median_relative_resolved", 100, 0),
                                     ("MedianRelDiagonal", "median_abs_relative_diagonal", 100, 0),
                                     ("ShareTruthExceeds", "share_truth_exceeds_error", 100, 0),
                                     ("TruthAntisymShare", "truth_antisymmetric_share", 1, 3),
                                     ("RatioNonunital", "ratio_nonunital", 1, 2),
                                     ("TruthRmsNonunital", "rms_truth_nonunital", 1e3, 2),
                                     ("ErrorRmsNonunital", "rms_error_nonunital", 1e3, 2),
                                     ("RelInfidelity", "relative_infidelity_error", 100, 1),
                                     ("SdRelDiagonal", "sd_relative_diagonal", 100, 1)):
        low, high = span(key, scale, digits)
        macros[f"OneQubit{name}Min"], macros[f"OneQubit{name}Max"] = low, high
        macros[f"TwoQubit{name}"] = f"{scale * two_qubit[key]:.{digits}f}"
    return macros


# ---------------------------------------------------------------- main

def main():
    FIGURE_DIRECTORY.mkdir(exist_ok=True)
    GENERATED_DIRECTORY.mkdir(exist_ok=True)
    set_style()
    data = load_errors()
    order = weight_support_order()
    weight_edges, support_edges, support_spans = block_boundaries(order)
    framed_errors = to_error_frame(data["error_matrices"], data["target_matrices"], order)
    framed_z = to_error_frame(data["error_matrices"] / data["width_matrices"], data["target_matrices"], order)
    rows = gate_summary(framed_errors, framed_z, order)
    rms_blocks = block_rms(framed_errors, order)
    structure_rows = structure_checks(framed_z, order)

    error_subtitles = [f"max |E| {1e3 * row['max_abs_all']:.2f}, RMS {1e3 * row['rms_all']:.2f}, mean diag. {1e3 * row['mean_diagonal']:+.2f} (×1e-3)"
                       for row in rows]
    z_subtitles = [f"RMS z off-diag. {row['rms_z_off_diagonal']:.2f}, mean z diag. {row['mean_z_diagonal']:+.2f}" for row in rows]
    grid_of_maps(1e3 * framed_errors, 1e3 * ERROR_COLOUR_LIMIT, r"$E = R_t^{\top}(\hat R - R)$ in units of $10^{-3}$, clipped at $\pm1$", error_subtitles,
                 FIGURE_DIRECTORY / "ptm_error_maps.png", weight_edges, support_edges)
    grid_of_maps(framed_z, Z_COLOUR_LIMIT, r"$E/\sigma$ (van Trees width at 4300 shots per circuit), clipped at $\pm3$", z_subtitles,
                 FIGURE_DIRECTORY / "ptm_z_maps.png", weight_edges, support_edges)
    zoom_figure(framed_errors, FIGURE_DIRECTORY / "ptm_error_zoom.png", weight_edges, support_edges, support_spans)
    block_rms_figure(rms_blocks, FIGURE_DIRECTORY / "ptm_block_rms.png")

    truth_matrices = load_truth_matrices()
    framed_truth = to_error_frame(truth_matrices, data["target_matrices"], order) - np.eye(DIMENSION)
    framed_widths = widths_to_error_frame(data["width_matrices"], data["target_matrices"], order)
    relative_rows = relative_summary(framed_truth, framed_errors, framed_widths, order)
    ratio_blocks = block_ratio(framed_truth, framed_errors, order)
    truth_subtitles = [f"off-diag. RMS {1e3 * row['rms_truth_off']:.2f}, max {1e3 * row['max_abs_truth_off']:.1f}; "
                       f"mean diag. {1e3 * row['mean_truth_diagonal']:+.2f} (×1e-3)" for row in relative_rows]
    grid_of_maps(1e3 * framed_truth, 1e3 * TRUTH_COLOUR_LIMIT, r"$D = R_t^{\top}R - I$ (truth) in units of $10^{-3}$, clipped at $\pm5$",
                 truth_subtitles, FIGURE_DIRECTORY / "truth_deviation_maps.png", weight_edges, support_edges)
    error_against_truth_figure(framed_truth, framed_errors, framed_widths, order, FIGURE_DIRECTORY / "error_against_truth.png")
    relative_subtitles = [f"{100 * row['share_resolved']:.0f} % of off-diag. shown; median |E|/|D| there {100 * row['median_relative_resolved']:.0f} %"
                          for row in relative_rows]
    relative_error_maps(framed_truth, framed_errors, framed_widths, order, relative_subtitles, FIGURE_DIRECTORY / "relative_error_maps.png", weight_edges)
    block_grid_figure(ratio_blocks, r"$\Vert E\Vert/\Vert D\Vert$ of the off-diagonal entries in the block (scale capped at 0.3)", FIGURE_DIRECTORY / "relative_block_ratio.png", upper=0.3)
    diagonal_relative_figure(framed_truth, framed_errors, order, relative_rows, FIGURE_DIRECTORY / "diagonal_relative_errors.png")
    write_relative_table(relative_rows, GENERATED_DIRECTORY / "relative_summary.tex")
    (GENERATED_DIRECTORY / "relative_summary.json").write_text(json.dumps(dict(
        per_gate=relative_rows, resolved_threshold_sigma=RESOLVED_THRESHOLD,
        block_ratio_off_diagonal=dict(rows="row weight 1..4", columns="column weight 0..4", values=ratio_blocks.tolist())), indent=1))
    for row in relative_rows:
        print(" ".join(f"{key} {value:.4g}" if isinstance(value, float) else str(value) for key, value in row.items()))

    write_table(rows, data["fit_summary"], GENERATED_DIRECTORY / "element_summary.tex")
    write_structure_table(structure_rows, GENERATED_DIRECTORY / "structure_summary.tex")
    write_macros(data["fit_summary"], rows, structure_rows, GENERATED_DIRECTORY / "macros.tex", relative_macros(relative_rows))
    (GENERATED_DIRECTORY / "element_summary.json").write_text(json.dumps(dict(
        fit=str(REHEARSAL_DIRECTORY.relative_to(STUDY_DIRECTORY) / "fits" / FIT_STEM), num_shots_per_circuit=data["fit_summary"]["num_shots"],
        pauli_order=[pauli_label(index) for index in order], per_gate=rows, structure=structure_rows,
        block_rms_off_diagonal=dict(rows="row weight 1..4", columns="column weight 0..4", values=rms_blocks.tolist())), indent=1))

    print(f"{'gate':8s} {'RMS':>7s} {'max':>7s} {'diag mean':>10s} {'diag RMS':>9s} {'off RMS':>8s} {'z diag':>7s} {'z off RMS':>9s} {'|z|>2':>6s}")
    for row in rows:
        print(f"{row['gate']:8s} {1e3 * row['rms_all']:7.3f} {1e3 * row['max_abs_all']:7.3f} {1e3 * row['mean_diagonal']:+10.3f} "
              f"{1e3 * row['rms_diagonal']:9.3f} {1e3 * row['rms_off_diagonal']:8.3f} {row['mean_z_diagonal']:+7.2f} "
              f"{row['rms_z_off_diagonal']:9.2f} {100 * row['share_beyond_2_sigma']:5.1f}%")
    for row in structure_rows:
        print(f"{row['gate']:8s} diagonal {row['diagonal_standardized_mean']:+6.1f}, RMS off-offsets {row['rms_standardized_mean_off']:.2f}, "
              f"strongest {[(k, round(v, 1)) for k, v, _ in row['strongest_offsets']]}, sym {row['rms_symmetric']:.3f}, "
              f"antisym {row['rms_antisymmetric']:.3f}, share {row['antisymmetric_share']:.2f}")
    print("block RMS (1e-3), row weight 1..4 x column weight 0..4:")
    for gate in (0, 8):
        print(GATE_LABELS[gate]); print(np.array2string(1e3 * rms_blocks[gate], precision=3))
    print(f"figures in {FIGURE_DIRECTORY}, tables in {GENERATED_DIRECTORY}")


if __name__ == "__main__":
    main()
