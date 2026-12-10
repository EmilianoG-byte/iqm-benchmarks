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
  no optimizer certificate (TRANSFERABILITY 3.6, point 6: not meaningful with the LAN widths; infeasible at 4Q);
- freeze (added 2026-12-07, STATE_COLLAPSE 6.5): during the first `freeze_outer` outer iterations (default 1) the
  POVM and state blocks return their input unchanged, so only the gates are fitted; the stopping rules are suspended
  meanwhile. Without it, the POVM block of the first outer iteration takes up the whole preparation-and-measurement
  error while the gates are still far off, and the state collapses to a pure state that the trust region cannot leave
  (STATE_COLLAPSE 3). `freeze_outer=0` reproduces the fits before 2026-12-07 (checkpoint 2, tests A and B);
- optional, off by default: after the fit stops, `spam_polish_outer` further outer iterations with the gates held fixed
  and the stopping rules suspended, i.e. alternating POVM and state blocks only. Tested at 2Q (script 42,
  STATE_COLLAPSE 6.7): it does not bring the state-measurement split to the maximum (31 % of the way after 30
  iterations, then it stalls), so it is not used; kept for reproducibility.

Holding operators fixed. `operators_held_fixed` wraps the same function as the recorder: a held block returns its
input operator, the cost at the current point (one evaluation), gradient norm 0 and no radius, as a block of zero steps
would. The stopping rules `convergence_criteria_from_relative_precision` and `..._from_absolute_tolerance` (looked up
in `trust_region` at call time) are wrapped so that they never stop while the suspension applies.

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
FREEZE_OUTER_ITERATIONS = 1             # STATE_COLLAPSE 6.5: one gate-only outer iteration was enough at 2Q
STOPPING_RULES = ("convergence_criteria_from_relative_precision", "convergence_criteria_from_absolute_tolerance")
OPERATOR_ARGUMENT = {"kraus": "kraus_tensor", "povm": "povm_psd", "state": "state_psd"}
OPTIMIZER_SETTINGS = {"T3": dict(num_outer=20, absolute_tolerance=1.0, relative_precision=1e-3),       # script 17 default
                      "tight": dict(num_outer=60, absolute_tolerance=0.02, relative_precision=1e-6),  # only after a checkpoint decision
                      # stopping-rule check (FOUR_QUBIT_DEVICE.md 7.21): T3 with a 10x stricter relative rule and twice the
                      # cap; at 4Q it stops below about 1.35 nats = 2.7 deviance units per outer iteration instead of ~13.5
                      "strict": dict(num_outer=40, absolute_tolerance=1.0, relative_precision=1e-4)}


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
def operators_held_fixed(is_held_fixed, stopping_suspended):
    """Hold blocks fixed and suspend the stopping rules while the context is open (module docstring).

    Enter it before `trajectory_recorder`, so that the recorder sits on top and records the held blocks too.

    Args:
        is_held_fixed: function (operator, outer_iteration) -> bool; True: the block returns its input unchanged.
            operator is "povm", "kraus" or "state"; outer_iteration counts from 0 (the POVM block opens each one).
        stopping_suspended: function (outer_iteration) -> bool; True: the two stopping rules report "not converged".

    Yields:
        dict with "outer", the index of the current outer iteration.
    """
    original_block = trust_region._optimize_single_operator
    original_rules = {name: getattr(trust_region, name) for name in STOPPING_RULES}
    counter = {"outer": -1}

    def block(*args, **kwargs):
        operator = kwargs.get("operator_type")
        if operator == "povm":
            counter["outer"] += 1
        if not is_held_fixed(operator, counter["outer"]):
            return original_block(*args, **kwargs)
        current = {name: kwargs[name] for name in OPERATOR_ARGUMENT.values()}
        objective = kwargs.get("jitted_objective")
        if objective is not None:
            cost = objective.cost(current["kraus_tensor"], current["povm_psd"], current["state_psd"])
        else:
            cost = kwargs["cost_function"](**current, **kwargs["cost_fn_kwargs"])
        return current[OPERATOR_ARGUMENT[operator]], [float(cost)], 0.0, None

    def suspended(rule):
        def wrapped(*args, **kwargs):
            converged, message, value = rule(*args, **kwargs)
            if stopping_suspended(counter["outer"]):
                return False, "", value
            return converged, message, value
        return wrapped

    trust_region._optimize_single_operator = block
    for name, rule in original_rules.items():
        setattr(trust_region, name, suspended(rule))
    try:
        yield counter
    finally:
        trust_region._optimize_single_operator = original_block
        for name, rule in original_rules.items():
            setattr(trust_region, name, rule)


@contextlib.contextmanager
def trajectory_recorder(keep_operators=False):
    """Record one entry per optimized block while the context is open (module docstring). Yields the list.

    keep_operators: also store the three operators after every block ("operators": kraus, povm, state as numpy arrays);
    meant for small tests, since at 4Q a Kraus tensor is about 0.15 MB per block."""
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
        if keep_operators:
            after = {name: kwargs[argument] for name, argument in OPERATOR_ARGUMENT.items()}
            after[operator] = result[0]
            entries[-1]["operators"] = tuple(np.asarray(after[name]) for name in ("kraus", "povm", "state"))
        return result

    trust_region._optimize_single_operator = recorded
    try:
        yield entries
    finally:
        trust_region._optimize_single_operator = original


def _run_with_held_operators(frequencies, sequences_dict, num_shots, initial_point, target, placeholder, options, is_held_fixed,
                             stopping_suspended, keep_operators):
    """One `run_optimization_workflow` call inside `operators_held_fixed` and `trajectory_recorder`.
    Returns (result of the workflow, trajectory entries, seconds)."""
    timer = time.perf_counter()
    with operators_held_fixed(is_held_fixed, stopping_suspended), trajectory_recorder(keep_operators) as trajectory:
        result = run_optimization_workflow(num_shots=num_shots, init_operators=initial_point, operators_psd_true=placeholder,
                                           target_superops=target_superoperators(target), optimization_options=options,
                                           use_log_likelihood=True, indices_dict=sequences_dict,
                                           probability_matrices={"exact": frequencies, "sampled": frequencies}, gauge_optimize=False)
    return result, trajectory, time.perf_counter() - timer


def fit(frequencies, sequences_dict, num_shots, initial_point, target, placeholder_truth, settings="T3", num_outer=None,
        freeze_outer=FREEZE_OUTER_ITERATIONS, spam_polish_outer=0, keep_operators=False):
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
        freeze_outer: outer iterations at the start with the POVM and state held fixed (default 1; 0: no freeze, the
            fits before 2026-12-07). They count towards the cap of outer iterations.
        spam_polish_outer: after the fit stops, this many outer iterations with the gates held fixed and the stopping
            rules suspended (default 0: none). Does not fix the SPAM split (STATE_COLLAPSE 6.7).
        keep_operators: store the operators after every block in the trajectory entries (small tests only).

    Returns:
        (operators, record): operators = (kraus, povm, state), after the SPAM-only iterations if any; record = dict with
        "trajectory" (per block), "cost_history", "cost_floor", "deviance_history" (2 (f - f_0) per cost value),
        "convergence_reason", "fit_seconds", "initial_deviance" and "final_deviance" of the main fit, "freeze_outer",
        "spam_polish_outer"; with SPAM-only iterations also "main_operators" (the end of the main fit),
        "polish_trajectory", "polish_deviance_history", "polish_seconds", and "final_deviance" then refers to the
        returned operators.
    """
    placeholder = dict(zip(("kraus", "povm", "state"), (jnp.asarray(operator) for operator in placeholder_truth)))
    frequencies = jnp.asarray(frequencies)
    floor = cost_floor(frequencies, num_shots)
    options = optimizer_options(settings, num_outer)
    result, trajectory, fit_seconds = _run_with_held_operators(
        frequencies, sequences_dict, num_shots, initial_point, target, placeholder, options,
        is_held_fixed=lambda operator, outer: operator in ("povm", "state") and outer < freeze_outer,
        stopping_suspended=lambda outer: outer < freeze_outer, keep_operators=keep_operators)
    operators = tuple(jnp.asarray(result["optimized_operators"][key]) for key in ("kraus", "povm", "state"))
    cost_history = np.array([float(value) for value in result["cost_fn_history"]["main"]])
    for entry in trajectory:
        entry["deviance"] = 2 * (entry["cost"] - floor)
    record = dict(trajectory=trajectory, cost_history=cost_history, cost_floor=floor, deviance_history=2 * (cost_history - floor),
                  convergence_reason=str(result["convergence_reason"]), fit_seconds=fit_seconds,
                  initial_deviance=float(2 * (cost_history[0] - floor)), final_deviance=float(2 * (cost_history[-1] - floor)),
                  settings=settings, num_outer=options["num_iterations_outer"], freeze_outer=freeze_outer, spam_polish_outer=spam_polish_outer)
    if spam_polish_outer > 0:
        polish_result, polish_trajectory, polish_seconds = _run_with_held_operators(
            frequencies, sequences_dict, num_shots, dict(zip(("kraus", "povm", "state"), operators)), target, placeholder,
            optimizer_options(settings, spam_polish_outer), is_held_fixed=lambda operator, outer: operator == "kraus",
            stopping_suspended=lambda outer: True, keep_operators=keep_operators)
        polish_history = np.array([float(value) for value in polish_result["cost_fn_history"]["main"]])
        for entry in polish_trajectory:
            entry["deviance"] = 2 * (entry["cost"] - floor)
        record.update(main_operators=operators, polish_trajectory=polish_trajectory, polish_deviance_history=2 * (polish_history - floor),
                      polish_seconds=polish_seconds, final_deviance=float(2 * (polish_history[-1] - floor)))
        operators = tuple(jnp.asarray(polish_result["optimized_operators"][key]) for key in ("kraus", "povm", "state"))
    return operators, record


def gauge_fixed_elements(operators, target_kraus):
    """Gauge-fixed operators (`fisher_matrix_free.gauge_fix_to_target`) and their non-constant PTM elements, rows 1..d^2-1
    of every gate, flattened in the order of `fisher_dense.ptm_element_widths` (gate, row, column)."""
    gauge_fixed, info = fisher_matrix_free.gauge_fix_to_target(*[jnp.asarray(operator) for operator in operators], jnp.asarray(target_kraus))
    transfer_matrices = np.asarray(fisher_matrix_free.pauli_transfer_matrices(gauge_fixed[0]))
    return gauge_fixed, transfer_matrices[:, 1:, :].reshape(-1), info
