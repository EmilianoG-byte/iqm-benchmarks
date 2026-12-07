"""Gates first instead of freezing: two-qubit (2Q) fits with the Kraus block moved before the SPAM blocks.

Run from playground/gauge/identifiability_and_cramer_rao. Truth, design, data, cold start and T3 settings as in scripts
39 and 40 (script 17 "default": noise 0.3, N = 600, m = 2200, L_max = 28, realization --realization; at most
--num-outer outer iterations, stop below 1 nat or relative change 1e-3).

Question (STATE_COLLAPSE 6.5, item 6). Freeze with k = 1 runs the blocks as
    K | P K S | P K S | ...        (K Kraus, P POVM, S state; "|" separates outer iterations)
The order Kraus -> POVM -> state runs them as
    K P S | K P S | ...
Both fit the gates once before any SPAM block, so the first SPAM block should no longer take up the whole
preparation-and-measurement error (STATE_COLLAPSE 3.3). They differ afterwards: freeze keeps a Kraus block between the
POVM and the state, K -> P -> S runs the state directly after the POVM. Reordering needs no suspension of the stopping
rules. A joint SPAM block would also remove the asymmetry between the two SPAM operators.

Block order (argument --order). `run_riemannian_optimization` always calls three blocks per outer iteration, in the
slots POVM, Kraus, state. As in script 40, `trust_region._optimize_single_operator` is wrapped: the wrapper keeps its
own copy of the operators and runs the k-th entry of the order in the k-th slot. Every slot returns the current value
of the operator the loop expects there, together with the true current cost, so the loop's cost values and stopping
rules see the true cost after every block.
- povm_kraus_state: the order of every fit so far (reference).
- kraus_povm_state, kraus_state_povm: the gates first, then the two SPAM operators one after the other.
- kraus_spam: the gates, then one alternating SPAM block (below); the third slot does nothing.
- spam_kraus: the alternating SPAM block first, then the gates; the third slot does nothing. Tests whether removing
  the asymmetry between POVM and state alone avoids the collapse, without fitting the gates first.

Alternating SPAM block. `trust_region` optimizes one operator on one manifold per call; a trust region on the product
of the POVM and state manifolds is not available. As an approximation of a joint SPAM block, the POVM and the state take
one inner trust-region step each, alternately, for as many rounds as a usual block has inner steps (5). Each operator's
radius is carried from one of its steps to the next within the block. The same 10 conjugate-gradient iterations per step.

Recorded after every block: the deviance, the state eigenvalues lambda_2..4, and the POVM readout error (the sum of the
12 small eigenvalues of the four effects, eigenvalues 2..4 of each E_i = A_i^dagger A_i).

Reference: the oracle fit of OPTIMIZATION.md, data/ptm_refits/oracle_s0.3_N600_m2200_L28_d12345_r<r>.npz (as in
script 39); its deviance on the same data is the best maximum found.

Output: one summary line, and data/state_collapse/gates_first_2q_<order>_o<cap>_r<r>.npz with the final operators and
the per-block records.
"""
import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, "scripts")
import ptm_design as pdz
from mGST import gauge_analysis, trust_region
from mGST.simulate import (apply_noisy_kraus_tensors_to_target_gate_set, generate_sequence_indices,
                           get_random_noisy_kraus_tensors_for_gate_set, run_optimization_workflow)
from mGST.typing import OperatorSchedule, TrustRegionOptions
from mGST.utility_functions_comparisons import (get_compressed_rep_from_mgst_output, get_initial_gate_set_for_optimization,
                                                get_target_operators_gate_set_name, kraus_tensor_to_mgst)

OUTPUT = Path("data/state_collapse")
NUM_GATES, KRAUS_RANK, DIM, NUM_SHOTS = 6, 4, 4, 2200
INNER_STEPS = 5
LOOP_SLOTS = ("povm", "kraus", "state")          # the order in which run_riemannian_optimization calls the blocks
ORDERS = {
    "povm_kraus_state": ("povm", "kraus", "state"),
    "kraus_povm_state": ("kraus", "povm", "state"),
    "kraus_state_povm": ("kraus", "state", "povm"),
    "kraus_spam": ("kraus", "spam", "nothing"),
    "spam_kraus": ("spam", "kraus", "nothing"),
}

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--order", choices=list(ORDERS), required=True)
parser.add_argument("--realization", type=int, default=0)
parser.add_argument("--num-outer", type=int, default=20)
args = parser.parse_args()
block_plan = ORDERS[args.order]

target_operators, _ = get_target_operators_gate_set_name(gate_set_name="2QXYICZ")
noise = get_random_noisy_kraus_tensors_for_gate_set(num_gates=NUM_GATES, dim=DIM, rank_kraus=KRAUS_RANK, noise_strength=0.3, seed=42)
noisy = apply_noisy_kraus_tensors_to_target_gate_set(kraus_tensors_noisy=noise, target_gate_set=target_operators, is_target_vectorized=True)
true_kraus, true_povm, true_state = get_compressed_rep_from_mgst_output(*noisy.values(), kraus_rank=KRAUS_RANK, state_rank=DIM, povm_rank=DIM)
indices_dict = generate_sequence_indices(num_gates=NUM_GATES, num_circuits=600, seq_len_list=pdz.seq_len_list(28), seed=12345)
stem = f"s0.3_N600_m2200_L28_d12345_r{args.realization}"
frequencies = np.load(f"data/ptm_refits/default_{stem}.npz")["sampled"]           # (num_outcomes, num_circuits)
target_superops = {"kraus": kraus_tensor_to_mgst(target_operators["kraus"]), "povm": target_operators["povm"], "state": target_operators["state"]}
cold_start = get_initial_gate_set_for_optimization(target_superops=target_superops, kraus_rank=KRAUS_RANK, state_rank=DIM, povm_rank=DIM,
                                                   spam_depolarization=1e-2, project_kraus_to_isometry=True)
gate_rows = jnp.asarray(pdz.pad_sequences(indices_dict["gate_indices"]))


def deviance(kraus, povm, state_root):
    """Deviance D = 2 m sum_{c,i} f_ci log(f_ci / p_ci) of the operators on the data, terms with f = 0 dropped.

    Args:
        kraus: Kraus tensor (num_gates, rank, d, d).
        povm: POVM roots (num_outcomes, rank, d).
        state_root: state root B (d, rank), rho = B B^dagger.

    Returns:
        The deviance as a float.
    """
    probabilities = np.asarray(gauge_analysis._circuit_probabilities(jnp.asarray(kraus), jnp.asarray(povm), jnp.asarray(state_root), gate_rows))
    observed = np.asarray(frequencies).T
    positive = observed > 0
    return 2 * NUM_SHOTS * float(np.sum(observed[positive] * np.log(observed[positive] / probabilities[positive])))


def spam_summary(povm, state_root):
    """Small eigenvalues of the SPAM operators.

    Args:
        povm: POVM roots (num_outcomes, rank, d).
        state_root: state root B (d, rank).

    Returns:
        (state eigenvalues lambda_2..4 as an array of 3, readout error = sum of eigenvalues 2..4 of all effects).
    """
    root = np.asarray(state_root)
    state_eigenvalues = np.sort(np.linalg.eigvalsh(root @ root.conj().T))[::-1][1:]
    roots = np.asarray(povm)
    effects = np.einsum("irj,irk->ijk", roots.conj(), roots)
    effect_eigenvalues = np.sort(np.linalg.eigvalsh(effects), axis=1)[:, ::-1][:, 1:]
    return state_eigenvalues, float(effect_eigenvalues.sum())


current_operators = {"kraus": jnp.asarray(cold_start["kraus"]), "povm": jnp.asarray(cold_start["povm"]), "state": jnp.asarray(cold_start["state"])}
block_records = []
call_counter = {"calls": 0}
original_single_operator = trust_region._optimize_single_operator


def current_cost(keywords):
    """The loop's cost function at the wrapper's current operators.

    Args:
        keywords: the keyword arguments the loop passed to `_optimize_single_operator`.

    Returns:
        The cost as a float.
    """
    return float(keywords["cost_function"](kraus_tensor=current_operators["kraus"], povm_psd=current_operators["povm"],
                                           state_psd=current_operators["state"], **keywords["cost_fn_kwargs"]))


def run_one_operator(keywords, operator_name, options=None, radius=None):
    """Run the original trust-region block for one operator on the wrapper's copy and store the result there.

    Args:
        keywords: the loop's keyword arguments for this slot.
        operator_name: 'kraus', 'povm' or 'state'.
        options: TrustRegionOptions to use instead of the loop's (None keeps the loop's).
        radius: initial trust-region radius (None keeps the loop's choice).

    Returns:
        (cost values, gradient norm, final radius) as returned by the original block.
    """
    overrides = dict(operator_type=operator_name, kraus_tensor=current_operators["kraus"], povm_psd=current_operators["povm"],
                     state_psd=current_operators["state"])
    if options is not None:
        overrides["optimization_options"] = options
    if radius is not None:
        overrides["radius_init_override"] = radius
    optimized, cost_values, gradient_norm, final_radius = original_single_operator(**dict(keywords, **overrides))
    current_operators[operator_name] = optimized
    return cost_values, gradient_norm, final_radius


def run_alternating_spam_block(keywords):
    """One alternating SPAM block: INNER_STEPS rounds of one POVM step and one state step (module docstring).

    Args:
        keywords: the loop's keyword arguments for this slot.

    Returns:
        (cost values, gradient norm of the last step, None).
    """
    one_step_options = dataclasses.replace(keywords["optimization_options"], num_iterations=1)
    radius_by_operator = {"povm": None, "state": None}
    for _ in range(INNER_STEPS):
        for operator_name in ("povm", "state"):
            cost_values, gradient_norm, radius_by_operator[operator_name] = run_one_operator(
                keywords, operator_name, options=one_step_options, radius=radius_by_operator[operator_name])
    return cost_values, gradient_norm, None


def reordered_single_operator(*positional, **keywords):
    """Run the block of --order that belongs to this slot, on the wrapper's own copy (module docstring)."""
    assert not positional, "the loop calls _optimize_single_operator with keywords only"
    slot = LOOP_SLOTS.index(keywords["operator_type"])
    block = block_plan[slot]
    outer_iteration = call_counter["calls"] // 3
    call_counter["calls"] += 1
    if block == "nothing":
        cost_values, gradient_norm, final_radius = [current_cost(keywords)], 0.0, None
    elif block == "spam":
        cost_values, gradient_norm, final_radius = run_alternating_spam_block(keywords)
    else:
        cost_values, gradient_norm, final_radius = run_one_operator(keywords, block)
    if block != "nothing":
        state_eigenvalues, readout_error = spam_summary(current_operators["povm"], current_operators["state"])
        block_records.append(dict(outer=outer_iteration, block=block, deviance=deviance(current_operators["kraus"], current_operators["povm"], current_operators["state"]),
                                  state=state_eigenvalues, readout=readout_error))
    # the loop stores the return value under the slot's name: give it the current value of that operator
    return current_operators[LOOP_SLOTS[slot]], cost_values, gradient_norm, final_radius


trust_region._optimize_single_operator = reordered_single_operator
tr_options = TrustRegionOptions(num_iterations=INNER_STEPS, verbose=False, verbose_cg=False, num_iterations_cg=10, tol_grad=1e-8, radius_heuristic="typical_distance")
options = {"schedule": {op: OperatorSchedule.default(args.num_outer, tr_options) for op in ["povm", "kraus", "state"]}, "num_iterations_outer": args.num_outer,
           "relative_precision": 1e-3, "global_gradient_norm_tol": 1e-10, "noise_threshold": None, "compute_least_squares": 0,
           "optimization_verbose": False, "absolute_tolerance": 1.0}
started = time.time()
result = run_optimization_workflow(num_shots=NUM_SHOTS, init_operators=dict(cold_start),
                                   operators_psd_true={"kraus": true_kraus, "povm": true_povm, "state": true_state},
                                   target_superops=target_superops, optimization_options=options, use_log_likelihood=True,
                                   indices_dict=indices_dict, probability_matrices={"exact": frequencies, "sampled": frequencies}, gauge_optimize=False)
seconds = time.time() - started

oracle = np.load(f"data/ptm_refits/oracle_{stem}.npz")
oracle_deviance = deviance(oracle["kraus"], oracle["povm"], oracle["state"])
oracle_state_eigenvalues, oracle_readout = spam_summary(oracle["povm"], oracle["state"])
true_state_eigenvalues, true_readout = spam_summary(true_povm, true_state)
final_deviance = deviance(current_operators["kraus"], current_operators["povm"], current_operators["state"])
final_state_eigenvalues, final_readout = spam_summary(current_operators["povm"], current_operators["state"])
num_outer_done = block_records[-1]["outer"] + 1


def format_eigenvalues(values):
    """Three eigenvalues in scientific notation."""
    return " ".join(f"{v:8.1e}" for v in values)


print(f"order {args.order:17s} r{args.realization}: D {final_deviance:8.1f}  D - D(oracle) {final_deviance - oracle_deviance:+7.1f}  outer {num_outer_done:2d}  "
      f"lambda_2..4 {format_eigenvalues(final_state_eigenvalues)}  readout {final_readout:.4f}  {seconds:.0f} s  {result['convergence_reason']}")
print(f"   oracle: lambda_2..4 {format_eigenvalues(oracle_state_eigenvalues)}  readout {oracle_readout:.4f};  truth: {format_eigenvalues(true_state_eigenvalues)}  readout {true_readout:.4f}")
for record in block_records[:8]:
    print(f"   {record['outer']:2d} {record['block']:6s} D {record['deviance']:10.1f}  lambda_2..4 {format_eigenvalues(record['state'])}  readout {record['readout']:.4f}")
OUTPUT.mkdir(parents=True, exist_ok=True)
np.savez(OUTPUT / f"gates_first_2q_{args.order}_o{args.num_outer}_r{args.realization}.npz",
         kraus=np.asarray(current_operators["kraus"]), povm=np.asarray(current_operators["povm"]), state=np.asarray(current_operators["state"]),
         final_deviance=final_deviance, oracle_deviance=oracle_deviance, num_outer=num_outer_done, seconds=seconds,
         convergence_reason=str(result["convergence_reason"]),
         block_outer=np.array([r["outer"] for r in block_records]), block_name=np.array([r["block"] for r in block_records]),
         block_deviance=np.array([r["deviance"] for r in block_records]), block_state=np.array([r["state"] for r in block_records]),
         block_readout=np.array([r["readout"] for r in block_records]))
