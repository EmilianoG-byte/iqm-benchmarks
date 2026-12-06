"""Does the order of the blocks decide which operator collapses? Two-qubit (2Q) fits with the block order changed.

Run from playground/gauge/identifiability_and_cramer_rao. Truth, design, data, cold start and settings as in script 39
(script 17 "default": noise 0.3, N = 600, m = 2200, L_max = 28, realization --realization; T3 rule with --num-outer
outer iterations).

Block order (argument --order): `run_riemannian_optimization` always calls the blocks as POVM, Kraus, state. To change
the order without touching src/, `trust_region._optimize_single_operator` is wrapped: the wrapper keeps its own copy of
the three operators, and the k-th call of an outer iteration optimizes the k-th operator of --order on that copy. The
operator the loop expects in that slot is returned from the copy as well, so the loop's cost values and stopping rules
see the true current cost. The final operators are taken from the copy.
- povm_kraus_state: the order of every fit so far (the wrapper then changes nothing).
- state_kraus_povm: the state first, the POVM last.
--restore applies the injection step of script 39 after state blocks (default off).

Recorded after every block, for all three operators (the "small eigenvalues" are the ones the model allows beyond
rank 1):
- state: eigenvalues lambda_2..4 of rho = B B^dagger;
- POVM: for each effect E_i = A_i^dagger A_i its eigenvalues 2..4 (the readout errors that leak into outcome i from
  the three states other than the one it mostly detects);
- Kraus: for each gate the eigenvalues 2..4 of its Choi matrix divided by d (the incoherent weights; the first is the
  weight of the dominant, nearly unitary part).
and the deviance. Count "collapsed" = eigenvalue <= 1e-10.

Output: data/state_collapse/block_order_2q_<order>[_restore]_o<cap>_r<r>.npz and a printed table per block.
"""
import argparse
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
COLLAPSED = 1e-10
LOOP_SLOTS = ("povm", "kraus", "state")          # the order in which run_riemannian_optimization calls the blocks

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--order", choices=["povm_kraus_state", "state_kraus_povm"], required=True)
parser.add_argument("--realization", type=int, default=0)
parser.add_argument("--num-outer", type=int, default=20)
parser.add_argument("--restore", action="store_true", help="injection step of script 39 after state blocks")
args = parser.parse_args()
order = tuple(args.order.split("_"))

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


def small_eigenvalues(operators):
    """(state lambda_2..4 (3,), POVM effects' eigenvalues 2..4 (num_effects, 3), gates' Choi eigenvalues 2..4 / d (num_gates, 3))."""
    kraus, povm, state = (np.asarray(x) for x in operators)
    state_values = np.sort(np.linalg.eigvalsh(state @ state.conj().T))[::-1][1:]
    effects = np.einsum("irj,irk->ijk", povm.conj(), povm)                   # E_i = A_i^dagger A_i, roots (num_effects, rank, d)
    effect_values = np.sort(np.linalg.eigvalsh(effects), axis=1)[:, ::-1][:, 1:]
    vectors = kraus.reshape(kraus.shape[0], kraus.shape[1], -1)            # (gates, rank, d^2)
    choi = np.einsum("grx,gry->gxy", vectors, vectors.conj()) / DIM
    choi_values = np.sort(np.linalg.eigvalsh(choi), axis=1)[:, ::-1][:, 1:KRAUS_RANK]
    return state_values, effect_values, choi_values


def deviance(operators):
    """D = 2 m sum f log(f / p), terms with f = 0 dropped."""
    probabilities = np.asarray(gauge_analysis._circuit_probabilities(*(jnp.asarray(x) for x in operators), gate_rows))
    observed = np.asarray(frequencies).T
    positive = observed > 0
    return 2 * NUM_SHOTS * float(np.sum(observed[positive] * np.log(observed[positive] / probabilities[positive])))


# Injection step, only with --restore. Script 39 runs a fit when imported, so the step is repeated here.
def injection_step(kraus, povm, state_root, state_rank=DIM, floor=1e-8, grid=np.geomspace(1e-5, 0.1, 41)):
    """The injection step of script 39 (same definition); returns the new root or None."""
    def deviance_of_rho(rho_real, rho_imag):
        rho = rho_real + 1j * rho_imag
        _, kraus_rank, dim, _ = kraus.shape
        identity_gate = jnp.zeros((1, kraus_rank, dim, dim), kraus.dtype).at[0, 0].set(jnp.eye(dim))
        extended = jnp.concatenate([kraus, identity_gate], axis=0)

        def step(states, gates_now):
            chosen = extended[gates_now]
            return jnp.einsum("bijk,bkl,biml->bjm", chosen, states, chosen.conj()), None

        final, _ = jax.lax.scan(step, jnp.broadcast_to(rho, (gate_rows.shape[0],) + rho.shape), gate_rows.T)
        probabilities = jnp.real(jnp.einsum("ijk,bkl,ijl->bi", povm, final, povm.conj()))
        observed = jnp.asarray(np.asarray(frequencies).T)
        positive = observed > 0
        return 2 * NUM_SHOTS * jnp.sum(jnp.where(positive, observed * jnp.log(jnp.where(positive, observed, 1.0) / probabilities), 0.0))

    kraus, povm = jnp.asarray(kraus), jnp.asarray(povm)
    root = np.asarray(state_root)
    rho = root @ root.conj().T
    eigenvalues, eigenvectors = np.linalg.eigh(rho)
    support = eigenvalues > floor
    num_missing = state_rank - int(support.sum())
    if num_missing <= 0:
        return None
    value, (gx, gy) = jax.value_and_grad(deviance_of_rho, argnums=(0, 1))(jnp.real(jnp.asarray(rho)), jnp.imag(jnp.asarray(rho)))
    g = np.asarray(gx) + 1j * np.asarray(gy)
    hermitian_gradient = (g.conj().T + g) / 2
    complement = eigenvectors[:, ~support]
    restricted_values, restricted_vectors = np.linalg.eigh(complement.conj().T @ hermitian_gradient @ complement)
    slopes = restricted_values - np.real(np.trace(hermitian_gradient @ rho))
    chosen = np.argsort(slopes)[:num_missing]
    chosen = chosen[slopes[chosen] < 0]
    if chosen.size == 0:
        return None
    directions = complement @ restricted_vectors[:, chosen]
    added = directions @ directions.conj().T / chosen.size
    candidates = [float(deviance_of_rho(jnp.real(jnp.asarray((1 - t) * rho + t * added)), jnp.imag(jnp.asarray((1 - t) * rho + t * added)))) for t in grid]
    best = int(np.argmin(candidates))
    if candidates[best] >= float(value):
        return None
    new_rho = (1 - grid[best]) * rho + grid[best] * added
    new_values, new_vectors = np.linalg.eigh(new_rho)
    keep = np.argsort(new_values)[::-1][:state_rank]
    return jnp.asarray(new_vectors[:, keep] * np.sqrt(np.clip(new_values[keep], 0, None)))


current = {"kraus": jnp.asarray(cold_start["kraus"]), "povm": jnp.asarray(cold_start["povm"]), "state": jnp.asarray(cold_start["state"])}
records = []
call_counter = {"n": 0}
original_single_operator = trust_region._optimize_single_operator


def reordered_single_operator(*positional, **keywords):
    """Optimize the operator of --order that belongs to this slot, on the wrapper's own copy (module docstring)."""
    slot = LOOP_SLOTS.index(keywords["operator_type"])
    operator = order[slot]
    outer = call_counter["n"] // 3
    call_counter["n"] += 1
    keywords = dict(keywords, operator_type=operator, kraus_tensor=current["kraus"], povm_psd=current["povm"], state_psd=current["state"])
    optimized, cost_values, gradient_norm, radius = original_single_operator(*positional, **keywords)
    current[operator] = optimized
    if args.restore and operator == "state":
        new_root = injection_step(current["kraus"], current["povm"], current["state"])
        if new_root is not None:
            current["state"] = new_root
            cost_values = [float(keywords["cost_function"](kraus_tensor=current["kraus"], povm_psd=current["povm"], state_psd=new_root, **keywords["cost_fn_kwargs"]))]
    operators = (current["kraus"], current["povm"], current["state"])
    state_values, effect_values, choi_values = small_eigenvalues(operators)
    records.append(dict(outer=outer, operator=operator, deviance=deviance(operators), state=state_values, effects=effect_values, choi=choi_values))
    # the loop stores the return value under the slot's name: give it the current value of that operator
    returned = current[LOOP_SLOTS[slot]]
    return returned, cost_values, gradient_norm, radius


trust_region._optimize_single_operator = reordered_single_operator
tr_options = TrustRegionOptions(num_iterations=5, verbose=False, verbose_cg=False, num_iterations_cg=10, tol_grad=1e-8, radius_heuristic="typical_distance")
options = {"schedule": {op: OperatorSchedule.default(args.num_outer, tr_options) for op in ["povm", "kraus", "state"]}, "num_iterations_outer": args.num_outer,
           "relative_precision": 1e-3, "global_gradient_norm_tol": 1e-10, "noise_threshold": None, "compute_least_squares": 0,
           "optimization_verbose": False, "absolute_tolerance": 1.0}
started = time.time()
result = run_optimization_workflow(num_shots=NUM_SHOTS, init_operators=dict(cold_start),
                                   operators_psd_true={"kraus": true_kraus, "povm": true_povm, "state": true_state},
                                   target_superops=target_superops, optimization_options=options, use_log_likelihood=True,
                                   indices_dict=indices_dict, probability_matrices={"exact": frequencies, "sampled": frequencies}, gauge_optimize=False)
seconds = time.time() - started

truth_values = small_eigenvalues((true_kraus, true_povm, true_state))
start_values = small_eigenvalues((cold_start["kraus"], cold_start["povm"], cold_start["state"]))


def summary(values):
    """One line: state lambda_2..4; POVM smallest small eigenvalue, number collapsed of 12, sum; Kraus smallest, collapsed of 18, mean weight."""
    state_values, effect_values, choi_values = values
    return (f"state {' '.join(f'{v:9.2e}' for v in state_values)} | POVM min {effect_values.min():9.2e} coll {int((effect_values <= COLLAPSED).sum()):2d}/12 "
            f"sum {effect_values.sum():.4f} | Kraus min {choi_values.min():9.2e} coll {int((choi_values <= COLLAPSED).sum()):2d}/18 "
            f"incoh. mean {choi_values.sum(axis=1).mean():.5f}")


print(f"order {args.order}{' + restore' if args.restore else ''}, realization {args.realization}, cap {args.num_outer}")
print(f"truth            {summary(truth_values)}")
print(f"start            {summary(start_values)}")
for entry in records:
    print(f"{entry['outer']:3d} {entry['operator']:6s} D {entry['deviance']:9.1f} {summary((entry['state'], entry['effects'], entry['choi']))}")
print(f"final D {records[-1]['deviance']:.1f}; {result['convergence_reason']}; {seconds:.0f} s")
OUTPUT.mkdir(parents=True, exist_ok=True)
np.savez(OUTPUT / f"block_order_2q_{args.order}{'_restore' if args.restore else ''}_o{args.num_outer}_r{args.realization}.npz",
         outer=np.array([e["outer"] for e in records]), operator=np.array([e["operator"] for e in records]),
         deviance=np.array([e["deviance"] for e in records]), state=np.array([e["state"] for e in records]),
         effects=np.array([e["effects"] for e in records]), choi=np.array([e["choi"] for e in records]),
         truth_state=truth_values[0], truth_effects=truth_values[1], truth_choi=truth_values[2],
         start_state=start_values[0], start_effects=start_values[1], start_choi=start_values[2], seconds=seconds)
