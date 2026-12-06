"""How do the eigenvalues of the estimated state evolve during a two-qubit (2Q) fit, for different initial points?

Run from playground/gauge/identifiability_and_cramer_rao. Truth, design, data and optimizer settings are those of
script 17 with the "default" tag at noise 0.3 (N = 600, m = 2200, L_max = 28, design seed 12345, noise seed 42), shot
realization 0 (the `sampled` frequencies saved in data/ptm_refits/default_s0.3_N600_m2200_L28_d12345_r0.npz).

Initial points (argument --start):
- cold:            the script-17 cold start (perturbed target; state = target mixed with 1% identity, eigenvalues
                   0.9925, 0.0025 x 3). Every saved fit from this start ends with a pure state.
- cold_mixed:      the same Kraus operators and POVM, but the state mixed with identity weight q = --mixed-weight
                   (eigenvalues 1 - 3q/4, q/4 x 3). Tests whether a start farther from a pure state avoids the collapse.
- cold_true_spam:  the cold-start Kraus operators, the true state and POVM. Tests whether wrong gates push the state.
- oracle:          the truth itself (no collapse of the resolved eigenvalues in the saved oracle fits).
- cold_then_remix: the cold fit (20 outer iterations), then its estimated state mixed by hand,
                   rho -> (1 - q) rho + q I / DIM with q = --remix-weight, and 20 more outer iterations from there with
                   the fitted gates and POVM. Tests whether the collapse is the only obstacle: if so, the eigenvalues
                   return towards the truth and the deviance falls to the oracle fit's level.

What is recorded. `trust_region.run_trust_region_optimization` is wrapped. For every state block (one per outer
iteration) the Kraus operators and POVM in force are stored, and every accepted state of the inner trust-region
iterations. For each recorded state rho = B B^dagger with eigenvectors v_1 (largest) ... v_4:
- its eigenvalues;
- the slopes s_k = dD/dt of rho_t = (1 - t) rho + t |v_k><v_k| at t = 0, k = 2, 3, 4, which equal
  <v_k|G|v_k> - tr(G rho), with G the Hermitian gradient of the deviance D with respect to rho (derivation in
  state_boundary.py). s_k < 0: the data, with the current gates and POVM, want more weight on v_k; s_k > 0: less.
The deviance D = 2 m sum f log(f / p) is linear in rho through p, so the gradient G is exact.

- the most negative slope over all directions orthogonal to v_1, lambda_min(G on that complement) - tr(G rho);
  for a collapsed state v_2..v_4 are arbitrary, so only this one is meaningful there.

Output: data/state_collapse/state_trajectory_2q_<start>.npz and a printed table.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, "scripts")
import ptm_design as pdz
from mGST import trust_region
from mGST.simulate import (apply_noisy_kraus_tensors_to_target_gate_set, generate_sequence_indices,
                           get_random_noisy_kraus_tensors_for_gate_set, run_optimization_workflow)
from mGST.typing import OperatorSchedule, TrustRegionOptions
from mGST.utility_functions_comparisons import (get_compressed_rep_from_mgst_output, get_initial_gate_set_for_optimization,
                                                get_target_operators_gate_set_name, kraus_tensor_to_mgst)

OUTPUT = Path("data/state_collapse")
NUM_GATES, KRAUS_RANK, DIM, NUM_SHOTS = 6, 4, 4, 2200

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--start", choices=["cold", "cold_mixed", "cold_true_spam", "oracle", "cold_then_remix"], required=True)
parser.add_argument("--mixed-weight", type=float, default=0.12, help="identity weight q of the cold_mixed state")
parser.add_argument("--remix-weight", type=float, default=0.04, help="identity weight q mixed into the state after the cold fit")
args = parser.parse_args()

# Truth, design and data of script 17 (default tag, noise 0.3, realization 0).
target_operators, _ = get_target_operators_gate_set_name(gate_set_name="2QXYICZ")
noise = get_random_noisy_kraus_tensors_for_gate_set(num_gates=NUM_GATES, dim=DIM, rank_kraus=KRAUS_RANK, noise_strength=0.3, seed=42)
noisy = apply_noisy_kraus_tensors_to_target_gate_set(kraus_tensors_noisy=noise, target_gate_set=target_operators, is_target_vectorized=True)
true_kraus, true_povm, true_state = get_compressed_rep_from_mgst_output(*noisy.values(), kraus_rank=KRAUS_RANK, state_rank=DIM, povm_rank=DIM)
indices_dict = generate_sequence_indices(num_gates=NUM_GATES, num_circuits=600, seq_len_list=pdz.seq_len_list(28), seed=12345)
frequencies = np.load("data/ptm_refits/default_s0.3_N600_m2200_L28_d12345_r0.npz")["sampled"]     # (num_outcomes, num_circuits)
target_superops = {"kraus": kraus_tensor_to_mgst(target_operators["kraus"]), "povm": target_operators["povm"], "state": target_operators["state"]}
cold_start = get_initial_gate_set_for_optimization(target_superops=target_superops, kraus_rank=KRAUS_RANK, state_rank=DIM, povm_rank=DIM,
                                                   spam_depolarization=1e-2, project_kraus_to_isometry=True)


def mixed_state_root(identity_weight):
    """Root B (DIM, DIM) of rho = (1 - q) |00><00| + q I / DIM, the target state mixed with the identity."""
    target_rho = np.asarray(target_operators["state"]).reshape(DIM, DIM)
    rho = (1 - identity_weight) * target_rho + identity_weight * np.eye(DIM) / DIM
    eigenvalues, eigenvectors = np.linalg.eigh(rho)
    return jnp.asarray(eigenvectors * np.sqrt(np.clip(eigenvalues, 0, None)))


if args.start in ("cold", "cold_then_remix"):
    initial_point = dict(cold_start)
elif args.start == "cold_mixed":
    initial_point = dict(cold_start, state=mixed_state_root(args.mixed_weight))
elif args.start == "cold_true_spam":
    initial_point = dict(cold_start, povm=jnp.asarray(true_povm), state=jnp.asarray(true_state))
else:
    initial_point = {"kraus": jnp.asarray(true_kraus), "povm": jnp.asarray(true_povm), "state": jnp.asarray(true_state)}

# Record every state block: the gates and POVM in force, and every accepted state of its inner iterations.
state_blocks, block_costs = [], []
original_single_operator = trust_region._optimize_single_operator
original_trust_region = trust_region.run_trust_region_optimization


def recording_single_operator(*positional, **keywords):
    """Remember the Kraus operators and POVM in force while a state block runs."""
    if keywords.get("operator_type") == "state":
        state_blocks.append({"kraus": np.asarray(keywords["kraus_tensor"]), "povm": np.asarray(keywords["povm_psd"]), "states": []})
    result = original_single_operator(*positional, **keywords)
    block_costs.append((keywords.get("operator_type"), float(np.ravel(np.asarray(result[1]))[-1])))
    return result


def recording_trust_region(*positional, **keywords):
    """Store all accepted points of a state block's inner trust-region iterations."""
    result = original_trust_region(*positional, **keywords)
    if keywords.get("operator_type") == "state":
        state_blocks[-1]["states"] = [np.asarray(x) for x in result[1]]
    return result


trust_region._optimize_single_operator = recording_single_operator
trust_region.run_trust_region_optimization = recording_trust_region

tr_options = TrustRegionOptions(num_iterations=5, verbose=False, verbose_cg=False, num_iterations_cg=10, tol_grad=1e-8, radius_heuristic="typical_distance")
schedule = OperatorSchedule.default(20, tr_options)
options = {"schedule": {op: schedule for op in ["povm", "kraus", "state"]}, "num_iterations_outer": 20, "relative_precision": 1e-3,
           "global_gradient_norm_tol": 1e-10, "noise_threshold": None, "compute_least_squares": 0, "optimization_verbose": False, "absolute_tolerance": 1.0}
result = run_optimization_workflow(num_shots=NUM_SHOTS, init_operators=initial_point,
                                   operators_psd_true={"kraus": true_kraus, "povm": true_povm, "state": true_state},
                                   target_superops=target_superops, optimization_options=options, use_log_likelihood=True,
                                   indices_dict=indices_dict, probability_matrices={"exact": frequencies, "sampled": frequencies}, gauge_optimize=False)

if args.start == "cold_then_remix":
    first_operators = result["optimized_operators"]
    num_first_blocks = len(state_blocks)
    collapsed_root = np.asarray(first_operators["state"])
    remixed_rho = (1 - args.remix_weight) * collapsed_root @ collapsed_root.conj().T + args.remix_weight * np.eye(DIM) / DIM
    remixed_eigenvalues, remixed_eigenvectors = np.linalg.eigh(remixed_rho)
    remixed_root = jnp.asarray(remixed_eigenvectors * np.sqrt(np.clip(remixed_eigenvalues, 0, None)))
    print(f"cold fit done after {num_first_blocks} outer iterations; remixing the state with q = {args.remix_weight}")
    result = run_optimization_workflow(num_shots=NUM_SHOTS, init_operators={"kraus": first_operators["kraus"], "povm": first_operators["povm"], "state": remixed_root},
                                       operators_psd_true={"kraus": true_kraus, "povm": true_povm, "state": true_state},
                                       target_superops=target_superops, optimization_options=options, use_log_likelihood=True,
                                       indices_dict=indices_dict, probability_matrices={"exact": frequencies, "sampled": frequencies}, gauge_optimize=False)

gate_rows = jnp.asarray(pdz.pad_sequences(indices_dict["gate_indices"]))
frequencies_by_circuit = jnp.asarray(np.asarray(frequencies).T)


def probabilities_from_rho(kraus, povm, rho):
    """Outcome probabilities (num_circuits, num_outcomes) with the density matrix itself as input (linear in rho);
    as `gauge_analysis._circuit_probabilities`, sequences padded with the identity (gate index -1 -> last slot)."""
    _, kraus_rank, dim, _ = kraus.shape
    identity_gate = jnp.zeros((1, kraus_rank, dim, dim), kraus.dtype).at[0, 0].set(jnp.eye(dim))
    extended = jnp.concatenate([kraus, identity_gate], axis=0)

    def step(states, gates_now):
        chosen = extended[gates_now]
        return jnp.einsum("bijk,bkl,biml->bjm", chosen, states, chosen.conj()), None

    final, _ = jax.lax.scan(step, jnp.broadcast_to(rho, (gate_rows.shape[0],) + rho.shape), gate_rows.T)
    return jnp.real(jnp.einsum("ijk,bkl,ijl->bi", povm, final, povm.conj()))


def deviance_of_rho(kraus, povm, rho):
    """D = 2 m sum f log(f / p), terms with f = 0 dropped."""
    probabilities = probabilities_from_rho(kraus, povm, rho)
    positive = frequencies_by_circuit > 0
    safe_frequencies = jnp.where(positive, frequencies_by_circuit, 1.0)
    return 2 * NUM_SHOTS * jnp.sum(jnp.where(positive, frequencies_by_circuit * jnp.log(safe_frequencies / probabilities), 0.0))


gradient_xy = jax.jit(jax.grad(lambda kraus, povm, x, y: deviance_of_rho(kraus, povm, x + 1j * y), argnums=(2, 3)))
deviance_jit = jax.jit(deviance_of_rho)


def eigenvalues_and_slopes(kraus, povm, state_root):
    """Eigenvalues of rho (largest first), slopes s_k = <v_k|G|v_k> - tr(G rho) for all eigenvectors, and D."""
    rho = state_root @ state_root.conj().T
    gx, gy = gradient_xy(jnp.asarray(kraus), jnp.asarray(povm), jnp.real(jnp.asarray(rho)), jnp.imag(jnp.asarray(rho)))
    g = np.asarray(gx) + 1j * np.asarray(gy)
    hermitian_gradient = (g.conj().T + g) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(rho)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    trace_g_rho = np.real(np.trace(hermitian_gradient @ rho))
    slopes = np.real(np.einsum("ak,ab,bk->k", eigenvectors.conj(), hermitian_gradient, eigenvectors)) - trace_g_rho
    # Most negative slope over all directions orthogonal to the dominant eigenvector v_1: the smallest eigenvalue of
    # G restricted to that complement, minus tr(G rho). For a collapsed state v_2..v_4 are arbitrary, this is not.
    complement = eigenvectors[:, 1:]
    best_slope = np.linalg.eigvalsh(complement.conj().T @ hermitian_gradient @ complement).min() - trace_g_rho
    slopes = np.append(slopes, best_slope)
    return eigenvalues, slopes, float(deviance_jit(jnp.asarray(kraus), jnp.asarray(povm), jnp.asarray(rho)))


rows = []
print(f"start {args.start}; true state eigenvalues {np.array2string(np.sort(np.linalg.eigvalsh(np.asarray(true_state) @ np.asarray(true_state).conj().T))[::-1], precision=4)}")
print(f"{'outer':>5} {'step':>4} {'D':>10}   eigenvalues 2..4                      slopes s_2..s_4, most negative slope (dD/dt)")
for outer, block in enumerate(state_blocks):
    for step, root in enumerate(block["states"]):
        eigenvalues, slopes, deviance_value = eigenvalues_and_slopes(block["kraus"], block["povm"], root)
        rows.append(np.concatenate([[outer, step, deviance_value], eigenvalues, slopes]))
        print(f"{outer:5d} {step:4d} {deviance_value:10.1f}   {np.array2string(eigenvalues[1:], precision=3, floatmode='fixed', formatter={'float': lambda v: f'{v:10.3e}'})}"
              f"   {np.array2string(slopes[1:], formatter={'float': lambda v: f'{v:9.1f}'})}")
rows = np.array(rows)
final_state = np.asarray(result["optimized_operators"]["state"])
print(f"final eigenvalues {np.array2string(np.sort(np.linalg.eigvalsh(final_state @ final_state.conj().T))[::-1], precision=4)}; "
      f"{result['convergence_reason']}")
np.savez(OUTPUT / f"state_trajectory_2q_{args.start}.npz", rows=rows, columns=np.array(["outer", "step", "deviance"] + [f"eig{k}" for k in range(DIM)] + [f"slope{k}" for k in range(DIM)] + ["best_slope"]),
         block_operator=np.array([b[0] for b in block_costs]), block_cost=np.array([b[1] for b in block_costs]),
         final_state=final_state, initial_state=np.asarray(initial_point["state"]))
