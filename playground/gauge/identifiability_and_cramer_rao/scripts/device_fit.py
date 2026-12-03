"""The fit of the device recipe at any number of qubits, with its optimization trajectory (FOUR_QUBIT_DEVICE.md, Stage 2).

One function is used for the fit probe, the rehearsal, the device data and every bootstrap replicate, so that all of
them run exactly the same estimator:
- maximum likelihood with the Riemannian trust region of `mGST.simulate.run_optimization_workflow`, as in script 33;
- the T3 settings of the two-qubit refit test (script 17 "default"): 20 outer iterations, stop when the estimated
  remaining decrease is below 1 nat or the relative change below 1e-3; inner trust region 5 iterations, 10 conjugate-
  gradient iterations;
- start at the perturbed target: Kraus operators from `get_compressed_perturbed_kraus_from_superop` (random Kraus set
  of strength 0.1 composed with the target, polar-projected), state and POVM after a random channel of strength 0.1 and
  Kraus rank equal to the model rank, so their rank-r factorization is exact; seed 42;
- unlike script 33, no least-squares value after every block (a Python loop over circuits, slow at four qubits) and
  no optimizer certificate (TRANSFERABILITY 3.6, point 6: not meaningful with the LAN widths; infeasible at 4Q).

The trajectory. `run_optimization_workflow` returns the cost after every trust-region step but no times. The
recorder wraps `mGST.trust_region._optimize_single_operator` (looked up at call time by the outer loop) and stores, per
block (POVM, Kraus or state optimization of one outer iteration): wall-clock time since the fit started, cost at the
end of the block, number of cost values, gradient norm and final trust-region radius. Nothing in `src/` changes.

Deviance. The cost is the negative log-likelihood f = -m sum_c sum_i y_ci log p_ci, and its floor (the saturated
model, `trust_region.compute_cost_floor`) is f_0 = -m sum y log y. So D = 2 (f - f_0) = 2 m sum y log(y / p).

Terms. POVM: positive operator-valued measure. PTM: Pauli transfer matrix. T3: the refit test of PTM_PRECISION 5.
"""
import contextlib
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import fisher_matrix_free
import ptm_design
from mGST import gauge_analysis
from mGST import trust_region
from mGST.simulate import get_perturbed_compressed_povm_tensor, get_perturbed_compressed_state_tensor, run_optimization_workflow
from mGST.typing import OperatorSchedule, TrustRegionOptions
from mGST.utility_functions_comparisons import get_compressed_perturbed_kraus_from_superop, kraus_tensor_to_mgst

INITIAL_POINT_SEED, SPAM_PERTURBATION = 42, 0.1
OPTIMIZER_SETTINGS = {"T3": dict(num_outer=20, absolute_tolerance=1.0, relative_precision=1e-3),       # script 17 default
                      "tight": dict(num_outer=60, absolute_tolerance=0.02, relative_precision=1e-6)}  # only after a checkpoint decision


def optimizer_options(settings="T3", num_outer=None):
    """Options of `run_optimization_workflow` for a named setting; `num_outer` overrides the number of outer iterations
    (the probe runs 2)."""
    chosen = dict(OPTIMIZER_SETTINGS[settings])
    if num_outer is not None:
        chosen["num_outer"] = num_outer
    inner = TrustRegionOptions(num_iterations=5, verbose=False, verbose_cg=False, num_iterations_cg=10, tol_grad=1e-8,
                               radius_heuristic="typical_distance")
    schedule = OperatorSchedule.default(chosen["num_outer"], inner)
    return {"schedule": {operator: schedule for operator in ["povm", "kraus", "state"]}, "num_iterations_outer": chosen["num_outer"],
            "relative_precision": chosen["relative_precision"], "global_gradient_norm_tol": 1e-10, "noise_threshold": None,
            "compute_least_squares": False, "optimization_verbose": False, "absolute_tolerance": chosen["absolute_tolerance"]}


def target_superoperators(target):
    """Target in the format of `run_optimization_workflow`: Kraus tensor as superoperators, state and POVM vectorized."""
    return {"kraus": kraus_tensor_to_mgst(jnp.asarray(target["kraus"])), "povm": jnp.asarray(target["povm"]), "state": jnp.asarray(target["state"])}


def perturbed_target(target, kraus_rank, state_rank, povm_rank, seed=INITIAL_POINT_SEED):
    """The initial point of every fit (module docstring). Returns {"kraus", "povm", "state"} in the compressed format."""
    dim = int(np.asarray(target["kraus"]).shape[-1])
    kraus = get_compressed_perturbed_kraus_from_superop(superop=target_superoperators(target)["kraus"], rank=kraus_rank, seed=seed,
                                                        project_to_isometry=True)["kraus_tensor"]
    state = get_perturbed_compressed_state_tensor(jnp.asarray(target["state"]).reshape(dim, dim), rank=state_rank,
                                                  epsilon=SPAM_PERTURBATION, seed=seed)
    povm = get_perturbed_compressed_povm_tensor(jnp.asarray(target["povm"]).reshape(dim, dim, dim), rank=povm_rank,
                                                epsilon=SPAM_PERTURBATION, seed=seed)
    return {"kraus": jnp.asarray(kraus), "povm": jnp.asarray(povm), "state": jnp.asarray(state)}


def outcome_probabilities(operators, sequences):
    """Outcome probabilities (num_circuits, num_outcomes) of a gate set for gate sequences (vectorized scan of
    `gauge_analysis._circuit_probabilities`, sequences padded with the identity)."""
    gate_rows = jnp.asarray(ptm_design.pad_sequences(sequences))
    return np.asarray(gauge_analysis._circuit_probabilities(*[jnp.asarray(operator) for operator in operators], gate_rows))


def simulate_frequencies(operators, sequences, num_shots, seed):
    """Multinomial frequencies of num_shots per circuit, in the mGST format (num_outcomes, num_circuits), and the
    exact probabilities in the same format."""
    probabilities = np.clip(outcome_probabilities(operators, sequences), 0, None)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    generator = np.random.default_rng(seed)
    counts = np.stack([generator.multinomial(num_shots, row) for row in probabilities])
    return (counts / num_shots).T, probabilities.T


def deviance(operators, frequencies, sequences, num_shots):
    """D = 2 m sum_c sum_i f_ci log(f_ci / p_ci); terms with f = 0 vanish. frequencies: (num_outcomes, num_circuits)."""
    frequencies_by_circuit = np.asarray(frequencies).T
    probabilities = outcome_probabilities(operators, sequences)
    positive = frequencies_by_circuit > 0
    return float(2 * num_shots * np.sum(frequencies_by_circuit[positive] * np.log(frequencies_by_circuit[positive] / probabilities[positive])))


def cost_floor(frequencies, num_shots):
    """f_0 = -m sum y log y, the cost of the saturated model (module docstring)."""
    return trust_region.compute_cost_floor(jnp.asarray(frequencies), use_log_likelihood=True, num_shots=num_shots)


@contextlib.contextmanager
def trajectory_recorder():
    """Record one entry per optimized block while the context is open (module docstring). Yields the list."""
    original = trust_region._optimize_single_operator
    entries = []
    started = time.perf_counter()

    def recorded(*args, **kwargs):
        block_start = time.perf_counter()
        result = original(*args, **kwargs)
        _, cost_values, gradient_norm, final_radius = result
        cost_values = [float(value) for value in np.ravel(np.asarray(cost_values))] if cost_values is not None else []
        operator = kwargs.get("operator_type")
        entries.append(dict(block=len(entries), operator=operator, outer_iteration=sum(entry["operator"] == "povm" for entry in entries) - (operator != "povm"),
                            seconds_since_start=time.perf_counter() - started, block_seconds=time.perf_counter() - block_start,
                            cost_values=cost_values, cost=cost_values[-1] if cost_values else float("nan"),
                            gradient_norm=float(gradient_norm), final_radius=float(final_radius) if final_radius is not None else float("nan")))
        return result

    trust_region._optimize_single_operator = recorded
    try:
        yield entries
    finally:
        trust_region._optimize_single_operator = original


def fit(frequencies, sequences_dict, num_shots, initial_point, target, placeholder_truth, settings="T3", num_outer=None):
    """Maximum-likelihood fit with the recipe's estimator (module docstring).

    Args:
        frequencies: (num_outcomes, num_circuits) observed frequencies.
        sequences_dict: `generate_sequence_indices` output of the design.
        num_shots: shots per circuit m.
        initial_point: from `perturbed_target`.
        target: target operators {"kraus", "povm", "state"} (`device_prior.target_gate_set`).
        placeholder_truth: any gate set in the compressed format; `run_optimization_workflow` requires one but does not
            use it when the data are given.
        settings: "T3" (default) or "tight".
        num_outer: override of the number of outer iterations (the probe uses 2).

    Returns:
        (operators, record): operators = (kraus, povm, state); record = dict with "trajectory" (per block), "cost_history",
        "cost_floor", "deviance_history" (2 (f - f_0) per cost value), "convergence_reason", "fit_seconds",
        "initial_deviance" and "final_deviance".
    """
    placeholder = dict(zip(("kraus", "povm", "state"), (jnp.asarray(operator) for operator in placeholder_truth)))
    frequencies = jnp.asarray(frequencies)
    timer = time.perf_counter()
    with trajectory_recorder() as trajectory:
        result = run_optimization_workflow(num_shots=num_shots, init_operators=initial_point, operators_psd_true=placeholder,
                                           target_superops=target_superoperators(target), optimization_options=optimizer_options(settings, num_outer),
                                           use_log_likelihood=True, indices_dict=sequences_dict,
                                           probability_matrices={"exact": frequencies, "sampled": frequencies}, gauge_optimize=False)
    fit_seconds = time.perf_counter() - timer
    operators = tuple(jnp.asarray(result["optimized_operators"][key]) for key in ("kraus", "povm", "state"))
    floor = cost_floor(frequencies, num_shots)
    cost_history = np.array([float(value) for value in result["cost_fn_history"]["main"]])
    for entry in trajectory:
        entry["deviance"] = 2 * (entry["cost"] - floor)
    record = dict(trajectory=trajectory, cost_history=cost_history, cost_floor=floor, deviance_history=2 * (cost_history - floor),
                  convergence_reason=str(result["convergence_reason"]), fit_seconds=fit_seconds,
                  initial_deviance=float(2 * (cost_history[0] - floor)), final_deviance=float(2 * (cost_history[-1] - floor)),
                  settings=settings, num_outer=optimizer_options(settings, num_outer)["num_iterations_outer"])
    return operators, record


def gauge_fixed_elements(operators, target_kraus):
    """Gauge-fixed operators (`fisher_matrix_free.gauge_fix_to_target`) and their non-constant PTM elements, rows 1..d^2-1
    of every gate, flattened in the order of `fisher_dense.ptm_element_widths` (gate, row, column)."""
    gauge_fixed, info = fisher_matrix_free.gauge_fix_to_target(*[jnp.asarray(operator) for operator in operators], jnp.asarray(target_kraus))
    transfer_matrices = np.asarray(fisher_matrix_free.pauli_transfer_matrices(gauge_fixed[0]))
    return gauge_fixed, transfer_matrices[:, 1:, :].reshape(-1), info
