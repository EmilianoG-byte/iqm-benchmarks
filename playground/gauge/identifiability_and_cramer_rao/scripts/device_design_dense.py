"""Design helpers of the device recipe on the dense Fisher route (`fisher_dense`), for four qubits (FOUR_QUBIT_DEVICE.md).

The two-qubit helpers (`device_design.py`) call `ptm_design.fisher_decomposition`, the singular-value route, whose
arrays reach 23-97 GB at four qubits. This module computes the same numbers with `fisher_dense`, which was validated
against that route at two qubits (VALIDITY 8.3: `design_requirements` agrees to 1e-8) and against the matrix-free route
at four qubits.

Recipe (TRANSFERABILITY.md Section 4, FOUR_QUBIT_DEVICE.md Section 3):
- van Trees width with prior width tau = 2 tau_0, tau_0 from `fisher_dense.prior_width` at a fixed reference design
  (4Q: N = 2300, L_max = 24), separately for each prior (x1, x2, x4 the calibration infidelities);
- m_vT = smallest m with 1.96 max_f sigma_vT(m) <= delta over all gauge-fixed PTM elements (`ptm_design.required_shots`);
- the full shot budget: m_run = floor(max_total_shots / N), at most max_shots_per_circuit, rounded down to a multiple of
  10; a design is feasible if 1.5 max(m_vT(x2), m_vT(x1)) <= m_run, its rank is n_id, every element is estimable and
  lambda_min / lambda_max is far above the precision limit of the Gram route (VALIDITY 8.2);
- selection (changed 2026-12-04, after round 1 wave a): among feasible designs, the smallest predicted worst-element
  half-width at the full budget, max over x1 and x2 of 1.96 max_f sigma_vT(m_run); designs within 20% of the best count
  as tied, and among them the smallest N L_max wins (fit time grows with it). Every design spends the full budget, so
  this compares directly what each design delivers. The earlier rule, the largest margin m_run / (1.5 max m_vT), could
  not rank designs whose m_vT lies at or below the lowest point of the shot grid: there m_vT is only an upper limit and
  the margin only a lower limit (wave a: three of four evaluations at the old floor m = 10^1.5). The margin is still
  reported; it is marked as a lower limit when m_vT sits at the grid floor.

Terms. PTM: Pauli transfer matrix. LAN: local asymptotic normality; the LAN width is sqrt(d_f^T F^+ d_f). vT: van Trees.
N: number of circuits. m: shots per circuit. L_max: maximal sequence length. n_id: number of identifiable parameters.
"""
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import scipy.linalg
from scipy.stats import norm

jax.config.update("jax_enable_x64", True)

import fisher_dense
import fisher_matrix_free
import ptm_design
from mGST.simulate import generate_sequence_indices

# Shots per circuit at which widths are computed, as scripts 24, 27 and 31. Not extended below 10^1.5 ~ 32: below about
# 100 shots most outcomes of a four-qubit circuit have expected counts under 5, where the Fisher and van Trees widths are
# not trustworthy, and no design runs there. An m_vT at the floor is reported as an upper limit (m_vT_at_grid_floor);
# feasibility (1.5 m_vT <= m_run, with m_run >= 280) and the ranking (error at m_run) do not need its exact value.
SHOT_GRID = np.logspace(1.5, 6.5, 101)
Z_95 = 1.96
SMALLEST_SAFE_RELATIVE_EIGENVALUE = 1e-11              # VALIDITY 8.2-8.3: values above about 1e-12 were safe at 2Q
TIE_TOLERANCE = 0.2                                     # margins within 20% of the best count as tied


# ---------------------------------------------------------------- small utilities

def peak_memory_gigabytes() -> float:
    """Peak resident memory of this process so far, in GB (getrusage reports bytes on macOS, kilobytes on Linux)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e9 if sys.platform == "darwin" else peak / 1e6


def design_sequences(num_gates, num_circuits, L_max, design_seed):
    """Gate sequences of a design (without padding): `generate_sequence_indices` with `ptm_design.seq_len_list(L_max)`,
    as in scripts 27 and 31."""
    return generate_sequence_indices(num_gates=num_gates, num_circuits=num_circuits, seq_len_list=ptm_design.seq_len_list(L_max),
                                     seed=design_seed)["gate_indices"]


def padded_sequences(sequences, L_max):
    """Sequences as an integer array (num_circuits, L_max) padded with -1, in the mGST order of `generate_sequence_indices`
    (not reversed to application order as in `ptm_design.pad_sequences`), for saving."""
    array = np.full((len(sequences), L_max), -1, dtype=np.int16)
    for row, sequence in enumerate(sequences):
        array[row, :len(sequence)] = sequence
    return array


def full_budget_shots(num_circuits, max_total_shots=1e6, max_shots_per_circuit=1e4, multiple=10) -> int:
    """m_run = min(max_shots_per_circuit, max_total_shots / N), rounded down to a multiple of `multiple`."""
    shots = min(max_shots_per_circuit, max_total_shots / num_circuits)
    return int(np.floor(shots / multiple) * multiple)


def interpolate_in_log(widths_on_grid, shot_grid, num_shots):
    """Widths at num_shots by linear interpolation of log(width) in log(m) between the two neighbouring grid points.

    Args:
        widths_on_grid: shape (..., len(shot_grid)).
        shot_grid: increasing shots per circuit.
        num_shots: a value inside the grid.
    """
    shot_grid = np.asarray(shot_grid, dtype=float)
    upper = int(np.clip(np.searchsorted(shot_grid, num_shots), 1, shot_grid.size - 1))
    weight = (np.log(num_shots) - np.log(shot_grid[upper - 1])) / (np.log(shot_grid[upper]) - np.log(shot_grid[upper - 1]))
    log_widths = (1 - weight) * np.log(widths_on_grid[..., upper - 1]) + weight * np.log(widths_on_grid[..., upper])
    return np.exp(log_widths)


def fraction_within(sigma, delta):
    """Predicted fraction of elements within delta for Gaussian errors with standard deviations sigma:
    mean_f [2 Phi(delta / sigma_f) - 1] (as `device_design.element_predictions`)."""
    return float(np.mean(2 * norm.cdf(delta / np.asarray(sigma)) - 1))


# ---------------------------------------------------------------- one evaluation

def gauge_fixed_point(prior_operators, target_kraus):
    """The prior (kraus, povm, state) gauge-fixed to the target with `fisher_matrix_free.gauge_fix_to_target`
    (the gauge of all four-qubit Fisher computations, VALIDITY 8.1). Returns (operators, info)."""
    operators = tuple(jnp.asarray(operator) for operator in prior_operators)
    return fisher_matrix_free.gauge_fix_to_target(*operators, jnp.asarray(target_kraus))


def fisher_spectrum(operators, sequences, circuits_per_batch=128, merged_outcome_mask=None, verbose=True):
    """Tangent basis, one-shot Fisher information and its eigendecomposition at a gauge-fixed point.

    Returns:
        dict with "tangent_basis", "probabilities" (num_circuits, num_outcomes), "eigendecomposition", "expected_rank"
        (n_id if (num_outcomes - 1) N >= n_id, else None) and "seconds" per step.
    """
    seconds = {}
    timer = time.perf_counter()
    tangent_basis = fisher_dense.block_tangent_basis(*operators)
    seconds["tangent basis"] = time.perf_counter() - timer
    shapes = ptm_design._shapes(*operators)
    num_outcomes = shapes[1][0]
    num_identifiable = fisher_matrix_free.num_identifiable_parameters(shapes)
    expected_rank = num_identifiable if (num_outcomes - 1) * len(sequences) >= num_identifiable else None
    fisher = fisher_dense.dense_fisher_information(*operators, sequences, tangent_basis, circuits_per_batch,
                                                   merged_outcome_mask=merged_outcome_mask, verbose=verbose)
    seconds["Fisher information: Jacobian"] = fisher.seconds["jacobian"]
    seconds["Fisher information: accumulation"] = fisher.seconds["accumulation"]
    probabilities = fisher.probabilities
    eigendecomposition = fisher_dense.fisher_eigendecomposition(fisher, expected_rank=expected_rank, overwrite=True)
    seconds["eigendecomposition"] = eigendecomposition.seconds
    return dict(tangent_basis=tangent_basis, probabilities=probabilities, eigendecomposition=eigendecomposition,
                expected_rank=expected_rank, num_identifiable=num_identifiable, seconds=seconds)


def prior_width_and_resolved_count(kraus, eigendecomposition, delta, num_shots_reference=1000):
    """tau_0 (`fisher_dense.prior_width`, resolution epsilon = delta as in scripts 24 and 31) and n_eff, the number of
    eigenvalues with m_ref lambda_k > epsilon^-2, at the reference design."""
    tau0 = fisher_dense.prior_width(kraus, eigendecomposition, num_shots_reference=num_shots_reference, resolution_threshold=delta)
    num_resolved = int(np.sum(num_shots_reference * eigendecomposition.eigenvalues > delta ** -2))
    return tau0, num_resolved


def element_and_rate_widths(operators, target_kraus, spectrum, tau0, num_shots_run, delta, verbose=True):
    """All PTM element widths and the small-eigenvalue widths at one design, given tau_0 of the prior.

    Element widths on SHOT_GRID with prior widths (2 tau_0, tau_0), as script 31; the van Trees widths are kept per
    element (950 MB at four qubits) and interpolated to m_run and to m_vT, so that the predicted fraction of elements
    within delta and the per-element comparison of priors need no second pass.

    Returns:
        dict with the arrays to save (see `summary_of_evaluation` for the scalar results) and "seconds" per step.
    """
    seconds = {}
    eigendecomposition, tangent_basis = spectrum["eigendecomposition"], spectrum["tangent_basis"]
    prior_widths = (2 * tau0, tau0)
    timer = time.perf_counter()
    context = fisher_dense.ptm_gradient_context(*operators, target_kraus, tangent_basis)
    seconds["gauge correction"] = time.perf_counter() - timer
    elements = fisher_dense.ptm_element_widths(context, eigendecomposition, SHOT_GRID, prior_widths,
                                               keep_van_trees_per_element=True, verbose=verbose)
    seconds["element widths"] = elements["seconds"]

    timer = time.perf_counter()
    eigenvalues = fisher_dense.small_eigenvalues(*operators, tangent_basis, include_spam=True)
    eigenvalue_widths = fisher_dense.quantity_widths(eigenvalues.tangent_gradients, eigendecomposition)
    seconds["small eigenvalues"] = time.perf_counter() - timer

    max_vt = elements["van_trees_sigma_max"]                                   # (2, len(SHOT_GRID))
    m_vt = ptm_design.required_shots(Z_95 * max_vt[0], SHOT_GRID, delta)
    per_element_vt = elements.pop("van_trees_sigma")                          # (2, num_elements, len(SHOT_GRID))
    vt_at_run = interpolate_in_log(per_element_vt, SHOT_GRID, num_shots_run)  # (2, num_elements)
    vt_at_m_vt = interpolate_in_log(per_element_vt[0], SHOT_GRID, m_vt) if np.isfinite(m_vt) else np.full(per_element_vt.shape[1], np.nan)
    del per_element_vt
    return dict(context=context, elements=elements, eigenvalues=eigenvalues, eigenvalue_widths=eigenvalue_widths,
                prior_widths=np.array(prior_widths), m_vt=m_vt, vt_at_run=vt_at_run, vt_at_m_vt=vt_at_m_vt, seconds=seconds)


def requirements_of_point(widths, spectrum, num_circuits, L_max, design_seed, num_sequences, delta, num_gates):
    """`ptm_design.design_requirements` for one design and one prior (m_LAN, m_vT, m_rate, regime, binding constraint),
    with the rates restricted to the gate eigenvalues as in the two-qubit pipeline. Returns (row, meta, requirements)."""
    gate_eigenvalues = widths["eigenvalues"].kinds == "gate"
    row = dict(L=L_max, N=num_circuits, seed=design_seed, n_circ=num_sequences, rank=spectrum["eigendecomposition"].rank,
               estimable=float(widths["elements"]["estimable"].mean()), sigma_lan1=widths["elements"]["lan_sigma_one_shot"],
               max_vt=widths["elements"]["van_trees_sigma_max"],
               rate_sigma1=widths["eigenvalue_widths"]["lan_sigma_one_shot"][gate_eigenvalues],
               lam1=spectrum["eigendecomposition"].eigenvalues_decreasing)
    meta = dict(m_grid=SHOT_GRID, taus=widths["prior_widths"], mu_small=widths["eigenvalues"].values[gate_eigenvalues])
    requirements = ptm_design.design_requirements([row], meta, delta, num_gates=num_gates, tau_index=0).iloc[0].to_dict()
    return row, meta, requirements


def summary_of_evaluation(configuration, spectrum, widths, requirements, tau0, num_shots_run, delta, seconds, gauge_info):
    """The scalar results of one evaluation, for the JSON summary next to the npz file."""
    eigendecomposition = spectrum["eigendecomposition"]
    elements = widths["elements"]
    lan_at_run = elements["lan_sigma_one_shot"] / np.sqrt(num_shots_run)
    vt_at_run = widths["vt_at_run"][0]
    expected_counts = num_shots_run * spectrum["probabilities"]
    eigenvalues, eigenvalue_widths = widths["eigenvalues"], widths["eigenvalue_widths"]
    resolution = eigenvalues.values / (eigenvalue_widths["lan_sigma_one_shot"] / np.sqrt(num_shots_run))
    m_vt = float(widths["m_vt"])
    return {
        **configuration,
        "num_shots_run": num_shots_run, "tau0": tau0, "prior_widths": widths["prior_widths"].tolist(),
        "rank": eigendecomposition.rank, "expected_rank": spectrum["expected_rank"], "num_identifiable": spectrum["num_identifiable"],
        "tangent_dimension": spectrum["tangent_basis"].tangent_dimension,
        "smallest_relative_eigenvalue": eigendecomposition.smallest_relative_eigenvalue, "spectral_gap": eigendecomposition.spectral_gap,
        "kernel_share_resolution": eigendecomposition.kernel_share_resolution,
        "gauge_fixing_cost": gauge_info["cost"], "gauge_fixing_gradient": gauge_info["grad"],
        "gauge_hessian_smallest_eigenvalue": widths["context"].gauge_hessian_smallest_eigenvalue,
        "estimable_fraction": float(elements["estimable"].mean()),
        "m_vT": m_vt, "m_LAN": float(requirements["m LAN"]), "m_rate": float(requirements["m rate"]),
        "regime": requirements["regime"], "margin": num_shots_run / (1.5 * m_vt) if np.isfinite(m_vt) else 0.0,
        "shot_grid_floor": float(SHOT_GRID[0]), "m_vT_at_grid_floor": bool(m_vt <= SHOT_GRID[0] * (1 + 1e-9)),
        "worst_vt_at_run": float(vt_at_run.max()), "worst_lan_at_run": float(lan_at_run.max()),
        "worst_vt_element": [int(elements["element_gate"][vt_at_run.argmax()]), int(elements["element_row"][vt_at_run.argmax()]),
                             int(elements["element_column"][vt_at_run.argmax()])],
        "median_vt_at_run": float(np.median(vt_at_run)),
        "within_delta_vt_at_run": fraction_within(vt_at_run, delta), "within_delta_lan_at_run": fraction_within(lan_at_run, delta),
        "share_expected_counts_below_5": float((expected_counts < 5).mean()),
        "share_expected_counts_below_1": float((expected_counts < 1).mean()),
        "rate_resolution_at_run": {kind: [float(resolution[eigenvalues.kinds == kind].min()), float(resolution[eigenvalues.kinds == kind].max())]
                                   for kind in ("gate", "state", "effect")},
        "incoherent_weight_per_gate": (1.0 - np.asarray(ptm_design.choi_eigenvalues(widths["context"].operators[0]))[:, 0]).tolist(),
        "seconds": seconds, "total_seconds": float(sum(seconds.values())), "peak_memory_gigabytes": peak_memory_gigabytes(),
    }


def save_evaluation(path, configuration, spectrum, widths, sequences, L_max, summary):
    """Save one evaluation: an npz with the arrays (about 40 MB at four qubits) and a JSON summary next to it."""
    eigendecomposition, elements = spectrum["eigendecomposition"], widths["elements"]
    eigenvalues, eigenvalue_widths = widths["eigenvalues"], widths["eigenvalue_widths"]
    sequence_array = padded_sequences(sequences, L_max)
    np.savez(path,
             configuration=json.dumps(configuration), sequences=sequence_array, sequence_lengths=(sequence_array >= 0).sum(axis=1),
             probabilities=spectrum["probabilities"],
             eigenvalues=eigendecomposition.eigenvalues, kernel_eigenvalues=eigendecomposition.kernel_eigenvalues,
             shot_grid=SHOT_GRID, prior_widths=widths["prior_widths"],
             element_gate=elements["element_gate"].astype(np.int16), element_row=elements["element_row"].astype(np.int16),
             element_column=elements["element_column"].astype(np.int16), element_estimable=elements["estimable"],
             element_kernel_share=elements["kernel_share"], element_lan_sigma_one_shot=elements["lan_sigma_one_shot"],
             element_van_trees_sigma_max=elements["van_trees_sigma_max"], element_van_trees_sigma_argmax=elements["van_trees_sigma_argmax"],
             element_van_trees_sigma_median=elements["van_trees_sigma_median"],
             element_van_trees_at_run=widths["vt_at_run"], element_van_trees_at_m_vt=widths["vt_at_m_vt"],
             small_eigenvalue_names=np.array(eigenvalues.names), small_eigenvalue_kinds=eigenvalues.kinds,
             small_eigenvalue_values=eigenvalues.values, small_eigenvalue_relative_gaps=eigenvalues.relative_gaps,
             small_eigenvalue_lan_sigma_one_shot=eigenvalue_widths["lan_sigma_one_shot"],
             small_eigenvalue_kernel_share=eigenvalue_widths["kernel_share"])
    Path(path).with_suffix(".json").write_text(json.dumps(summary, indent=1, default=float))


# ---------------------------------------------------------------- feasibility and selection

def is_feasible(summaries_by_scale, num_shots_run, margin_factor=1.5, design_scales=("x1", "x2")):
    """Feasibility of one design from its evaluation summaries at the design priors (module docstring). Returns
    (feasible, reasons) with the reasons it fails."""
    reasons = []
    m_required = max(summaries_by_scale[scale]["m_vT"] for scale in design_scales)
    if not margin_factor * m_required <= num_shots_run:
        reasons.append(f"1.5 m_vT = {margin_factor * m_required:.0f} > m_run = {num_shots_run}")
    for scale in design_scales:
        summary = summaries_by_scale[scale]
        if summary["expected_rank"] is None or summary["rank"] != summary["expected_rank"]:
            reasons.append(f"{scale}: rank {summary['rank']} != n_id {summary['num_identifiable']}")
        if summary["estimable_fraction"] < 1:
            reasons.append(f"{scale}: estimable {summary['estimable_fraction']:.4f}")
        if summary["smallest_relative_eigenvalue"] < SMALLEST_SAFE_RELATIVE_EIGENVALUE:
            reasons.append(f"{scale}: lambda_min / lambda_max {summary['smallest_relative_eigenvalue']:.1e}")
    return not reasons, reasons


def m_vt_is_upper_limit(summary):
    """True if the evaluation's m_vT sits at the lowest point of its shot grid, so that the true m_vT may be smaller.

    Evaluations made before 2026-12-04 do not record their grid floor; they used 10^1.5."""
    if "m_vT_at_grid_floor" in summary:
        return bool(summary["m_vT_at_grid_floor"])
    return bool(summary["m_vT"] <= 10 ** 1.5 * (1 + 1e-9))


def select_design(table):
    """The proposed design from a table (list of dicts) with keys N, L_max, feasible, margin and
    worst_error_at_run (= max over x1 and x2 of 1.96 max_f sigma_vT at m_run).

    Among feasible designs, the smallest worst_error_at_run; designs within TIE_TOLERANCE of it (worst error at most
    1.2 times the best) count as tied, and the smallest N L_max among them wins. If nothing is feasible, the design with
    the largest margin is returned with the note that it is not feasible (module docstring). Returns (row, description)."""
    feasible = [row for row in table if row["feasible"]]
    if not feasible:
        chosen = max(table, key=lambda row: row["margin"])
        return chosen, "NO FEASIBLE DESIGN: largest margin shown; discuss the constraints before going on"
    best_error = min(row["worst_error_at_run"] for row in feasible)
    tied = [row for row in feasible if row["worst_error_at_run"] <= (1 + TIE_TOLERANCE) * best_error]
    chosen = min(tied, key=lambda row: (row["N"] * row["L_max"], row["worst_error_at_run"]))
    description = (f"smallest worst-element 1.96 sigma_vT at m_run among feasible designs, {best_error:.3g}; "
                   f"{len(tied)} design(s) within {TIE_TOLERANCE:.0%} of it, smallest N L_max among them")
    return chosen, description


# ---------------------------------------------------------------- reported quantities (UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md, D1)

def ptm_combination_gradients(context, gate, coefficient_matrices, pauli_rows_per_chunk=8):
    """Tangent gradients of quantities that are linear combinations of the gauge-fixed PTM elements of one gate,
    f_q = sum_{i >= 1, j} C_q[i, j] R_gate[i, j] (row 0 of a trace-preserving PTM is constant and does not enter).

    The gradient of each element is local part - (df/dh) gauge_correction (`fisher_dense.PtmGradientContext`), so by
    linearity d_q = sum_ij C_q[i, j] local_ij - (sum_ij C_q[i, j] df_ij/dh) gauge_correction. The rows are taken in
    chunks with `PtmGradientContext.gradient_parts`, as `fisher_dense.ptm_element_widths` does, so the 65 280 element
    gradients of the gate are never stored.

    Args:
        context: `fisher_dense.ptm_gradient_context` at the gauge-fixed point.
        gate: gate index.
        coefficient_matrices: C, shape (num_quantities, d^2, d^2); row 0 is ignored.
        pauli_rows_per_chunk: PTM rows per chunk.

    Returns:
        Array of shape (num_quantities, tangent_dimension).
    """
    coefficient_matrices = np.asarray(coefficient_matrices)
    block = context.tangent_basis.block_named(f"gate {gate}")
    gauge_derivatives = context.gauge_derivatives_of_gate(gate)
    num_quantities, num_paulis = coefficient_matrices.shape[0], context.num_paulis
    local_sum = np.zeros((num_quantities, block.dimension))
    gauge_sum = np.zeros((num_quantities, num_paulis - 1))
    for first_row in range(1, num_paulis, pauli_rows_per_chunk):
        pauli_rows = np.arange(first_row, min(first_row + pauli_rows_per_chunk, num_paulis))
        local_tangent, gauge_derivative = context.gradient_parts(gate, pauli_rows, gauge_derivatives)
        weights = coefficient_matrices[:, pauli_rows, :].reshape(num_quantities, -1)  # rows first, then columns, as gradient_parts
        local_sum += weights @ local_tangent
        gauge_sum += weights @ gauge_derivative
    gradients = -gauge_sum @ context.gauge_correction
    gradients[:, block.tangent_slice] += local_sum
    return gradients


def reported_quantity_coefficients(transfer_matrix, target_transfer_matrix):
    """Coefficients C[i, j] (`ptm_combination_gradients`) of the gradients of two per-gate quantities at a PTM R.

    - Entanglement infidelity 1 - F_e = 1 - tr(R_t^T R) / d^2 (d^2 = PTM size, 256 at four qubits): exactly linear in R,
      C = -R_t / d^2.
    - Total Pauli decay -tr L with L = log(M), M = R_t^T R: d tr log M = tr(M^-1 dM) = tr(M^-1 R_t^T dR), so
      d(-tr L)/dR[i, j] = -(M^-1 R_t^T)[j, i], i.e. C = -(M^-1 R_t^T)^T. This is the exact gradient at R (the plan's
      first-order form, C = -R_t, is its value at M = I; both cost the same here). Near the target -tr L ~ d^2 (1 - F_e).

    Returns:
        Array of shape (2, d^2, d^2): infidelity, total decay.
    """
    dimension_squared = transfer_matrix.shape[0]
    generator_argument = target_transfer_matrix.T @ transfer_matrix
    decay_coefficients = -np.linalg.solve(generator_argument, target_transfer_matrix.T).T
    return np.stack([-target_transfer_matrix / dimension_squared, decay_coefficients])


def reported_quantity_values(transfer_matrix, target_transfer_matrix):
    """(1 - F_e, -tr L) of one gate (`reported_quantity_coefficients`), L the principal real logarithm."""
    dimension_squared = transfer_matrix.shape[0]
    generator = np.real(scipy.linalg.logm(target_transfer_matrix.T @ transfer_matrix))
    return 1 - np.sum(target_transfer_matrix * transfer_matrix) / dimension_squared, -np.trace(generator)


def reported_quantity_gradients(context, target_kraus):
    """Values and tangent gradients of the entanglement infidelity and the total Pauli decay of every gate.

    Returns:
        (values, gradients): values shape (num_gates, 2), gradients shape (num_gates, 2, tangent_dimension); the
        second axis is (infidelity, total decay).
    """
    target_transfer_matrices = np.asarray(fisher_matrix_free.pauli_transfer_matrices(jnp.asarray(target_kraus)))
    values, gradients = [], []
    for gate in range(context.num_gates):
        coefficients = reported_quantity_coefficients(context.transfer_matrices[gate], target_transfer_matrices[gate])
        values.append(reported_quantity_values(context.transfer_matrices[gate], target_transfer_matrices[gate]))
        gradients.append(ptm_combination_gradients(context, gate, coefficients))
    return np.array(values), np.array(gradients)


def infidelity_gradients_matrix_free(operators, sequences, target_kraus, tangent_basis):
    """Cross-check route: tangent gradients of the entanglement infidelities by automatic differentiation
    (`fisher_matrix_free.entanglement_infidelity` through `quantity_gradient` with the gauge context), mapped to the
    tangent coordinates of `tangent_basis`. The Fisher problem is built on the first two circuits only: the gradient
    does not depend on the design. Returns shape (num_gates, tangent_dimension)."""
    problem = fisher_matrix_free.fisher_problem(*operators, sequences[:2])
    gauge = fisher_matrix_free.gauge_context(problem, target_kraus)
    num_gates = operators[0].shape[0]
    ambient = [np.asarray(fisher_matrix_free.quantity_gradient(problem, fisher_matrix_free.entanglement_infidelity(gate, target_kraus), gauge))
               for gate in range(num_gates)]
    return tangent_basis.ambient_to_tangent(np.array(ambient))
