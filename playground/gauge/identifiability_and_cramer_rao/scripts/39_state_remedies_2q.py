"""Two-qubit (2Q) test of remedies for the collapse of the estimated state to a pure state during the fit.

Run from playground/gauge/identifiability_and_cramer_rao. Truth, design, optimizer settings and the cold start are those
of script 17 ("default" tag, noise 0.3, N = 600, m = 2200, L_max = 28, design seed 12345, noise seed 42, 20 outer
iterations, stop below 1 nat or relative change 1e-3); data: the `sampled` frequencies of realization --realization.

Remedies (argument --remedy):
- none:     the plain cold fit (the state collapses in the first state block).
- polish:   the plain cold fit, then one injection step (below) and a second plain fit of 20 outer iterations from there.
- restore:  the cold fit with an injection step after every state block whose state is rank-deficient.
- delay:    the cold fit with the state held fixed during the first --delay outer iterations (the state block returns
            its input unchanged).
- delay_restore: delay and restore together.
- freeze:   the cold fit with both SPAM operators (state and POVM) held fixed at the cold start during the first
            --freeze outer iterations: only the gates are fitted then, so neither SPAM operator can take up the
            preparation-and-measurement error while the gates are still far off (STATE_COLLAPSE 3.3).
            The stopping rules are suspended during the frozen iterations (otherwise the gate-only fit flattens out
            and the relative-change rule ends the fit before the SPAM operators are fitted at all).
- freeze_restore: freeze and restore together.

Injection step (the rank-increasing step the trust region cannot take). At a state rho = B B^dagger with s eigenvalues
above --floor and model rank r > s, the deviance D is linear in rho, so mixing in a unit vector u orthogonal to the
support changes D at first order by t (<u|G|u> - tr(G rho)), G the Hermitian gradient of D with respect to rho
(script 37). The r - s directions u_j with the most negative such slopes (eigenvectors of G restricted
to the orthogonal complement of the support) are mixed in with equal weights,
    rho_t = (1 - t) rho + t / (r - s) sum_j |u_j><u_j|,
if at least one slope is negative. t is chosen on a geometric grid 1e-5 ... 0.1 by the smallest D (gates and POVM
fixed); the step is kept only if D decreases. The new root is the rank-r factor of rho_t. A positive slope in every
direction means a pure state is locally optimal for the current gates and POVM, and nothing is injected.

Reference: the oracle fit of OPTIMIZATION.md (start at the truth, 60 outer iterations, 0.02 nat), saved in
data/ptm_refits/oracle_s0.3_N600_m2200_L28_d12345_r<r>.npz; its deviance on the same data is the best maximum found.

Output: one line per remedy with the final deviance, its excess over the oracle fit, the state eigenvalues, the number
of outer iterations and injection steps, the stopping reason and the wall time;
data/state_collapse/remedies_2q_<remedy>_o<outer cap>_dl<delay>[_fz<freeze>][_tight]_r<r>.npz. The file also holds, after every
block of every outer iteration, the state eigenvalues and the sum of the 12 small eigenvalues of the POVM effects
(`block_*` arrays), to see which SPAM operator takes up the error.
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
from mGST import trust_region
from mGST.simulate import (apply_noisy_kraus_tensors_to_target_gate_set, generate_sequence_indices,
                           get_random_noisy_kraus_tensors_for_gate_set, run_optimization_workflow)
from mGST.typing import OperatorSchedule, TrustRegionOptions
from mGST.utility_functions_comparisons import (get_compressed_rep_from_mgst_output, get_initial_gate_set_for_optimization,
                                                get_target_operators_gate_set_name, kraus_tensor_to_mgst)

OUTPUT = Path("data/state_collapse")
NUM_GATES, KRAUS_RANK, DIM, STATE_RANK, NUM_SHOTS = 6, 4, 4, 4, 2200
INJECTION_GRID = np.geomspace(1e-5, 0.1, 41)

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--remedy", choices=["none", "polish", "restore", "delay", "delay_restore", "freeze", "freeze_restore"], required=True)
parser.add_argument("--realization", type=int, default=0)
parser.add_argument("--delay", type=int, default=5, help="outer iterations with the state held fixed (delay)")
parser.add_argument("--freeze", type=int, default=5, help="outer iterations with state and POVM held fixed (freeze)")
parser.add_argument("--num-outer", type=int, default=20, help="outer iterations of each fit (polish runs two fits)")
parser.add_argument("--tight", action="store_true", help="tight settings of OPTIMIZATION.md: 0.02 nat, relative change 1e-6 (set --num-outer 60)")
parser.add_argument("--floor", type=float, default=1e-8, help="eigenvalues at or below this count as collapsed")
args = parser.parse_args()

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
frequencies_by_circuit = jnp.asarray(np.asarray(frequencies).T)


def probabilities_from_rho(kraus, povm, rho):
    """Outcome probabilities (num_circuits, num_outcomes), linear in the density matrix rho
    (as `gauge_analysis._circuit_probabilities`; padding index -1 selects the appended identity)."""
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


deviance_jit = jax.jit(deviance_of_rho)
deviance_and_gradient = jax.jit(jax.value_and_grad(lambda kraus, povm, x, y: deviance_of_rho(kraus, povm, x + 1j * y), argnums=(2, 3)))


def state_eigenvalues(state_root):
    """Eigenvalues of B B^dagger, largest first."""
    state_root = np.asarray(state_root)
    return np.sort(np.linalg.eigvalsh(state_root @ state_root.conj().T))[::-1]


def povm_small_eigenvalue_sum(povm_root):
    """Sum over the effects E_i = A_i^dagger A_i of all eigenvalues except the largest of each: the total readout error
    of the POVM in the sense of STATE_COLLAPSE 3.3 (0 for a projective measurement)."""
    povm_root = np.asarray(povm_root)
    effects = np.einsum("irj,irk->ijk", povm_root.conj(), povm_root)
    return float(sum(np.sort(np.linalg.eigvalsh(effect))[:-1].sum() for effect in effects))


def injection_step(kraus, povm, state_root):
    """The injection step of the module docstring. Returns (new root or None, record dict)."""
    kraus, povm = jnp.asarray(kraus), jnp.asarray(povm)
    root = np.asarray(state_root)
    rho = root @ root.conj().T
    eigenvalues, eigenvectors = np.linalg.eigh(rho)
    support = eigenvalues > args.floor
    num_missing = STATE_RANK - int(support.sum())
    if num_missing <= 0:
        return None, {"missing": 0}
    deviance_value, (gx, gy) = deviance_and_gradient(kraus, povm, jnp.real(jnp.asarray(rho)), jnp.imag(jnp.asarray(rho)))
    g = np.asarray(gx) + 1j * np.asarray(gy)
    hermitian_gradient = (g.conj().T + g) / 2
    complement = eigenvectors[:, ~support]
    restricted_values, restricted_vectors = np.linalg.eigh(complement.conj().T @ hermitian_gradient @ complement)
    slopes = restricted_values - np.real(np.trace(hermitian_gradient @ rho))
    chosen = np.argsort(slopes)[:num_missing]
    chosen = chosen[slopes[chosen] < 0]
    record = {"missing": num_missing, "best_slope": float(slopes.min()), "deviance_before": float(deviance_value)}
    if chosen.size == 0:
        return None, record
    directions = complement @ restricted_vectors[:, chosen]
    added = directions @ directions.conj().T / chosen.size
    candidates = [float(deviance_jit(kraus, povm, jnp.asarray((1 - t) * rho + t * added))) for t in INJECTION_GRID]
    best = int(np.argmin(candidates))
    record.update(t=float(INJECTION_GRID[best]), deviance_after=candidates[best])
    if candidates[best] >= float(deviance_value):
        return None, record
    new_rho = (1 - INJECTION_GRID[best]) * rho + INJECTION_GRID[best] * added
    new_values, new_vectors = np.linalg.eigh(new_rho)
    keep = np.argsort(new_values)[::-1][:STATE_RANK]
    return jnp.asarray(new_vectors[:, keep] * np.sqrt(np.clip(new_values[keep], 0, None))), record


# Wrap the block optimizer: hold the state fixed while delayed, inject after state blocks when restoring.
use_restore = args.remedy in ("restore", "delay_restore")
use_delay = args.remedy in ("delay", "delay_restore")
use_freeze = args.remedy in ("freeze", "freeze_restore")
use_restore = use_restore or args.remedy == "freeze_restore"
counters = {"outer": -1, "injections": []}
block_records = []          # after every block: outer iteration, operator, deviance, state eigenvalues, POVM error sum
original_single_operator = trust_region._optimize_single_operator


def remedied_single_operator(*positional, **keywords):
    """`_optimize_single_operator` with the delay, freeze and restore remedies (module docstring); records every block."""
    operator = keywords.get("operator_type")
    if operator == "povm":
        counters["outer"] += 1
    cost_of_state = lambda root: float(keywords["cost_function"](kraus_tensor=keywords["kraus_tensor"], povm_psd=keywords["povm_psd"],
                                                                  state_psd=root, **keywords["cost_fn_kwargs"]))
    held_fixed = ((operator == "state" and use_delay and counters["outer"] < args.delay)
                  or (operator in ("state", "povm") and use_freeze and counters["outer"] < args.freeze))
    if held_fixed:
        # Return the input unchanged, with its cost, as a block of zero steps would.
        root = keywords[f"{operator}_psd"]
        result = (root, [cost_of_state(keywords["state_psd"])], 0.0, None)
    else:
        result = original_single_operator(*positional, **keywords)
    if operator == "state" and use_restore and not held_fixed:
        new_root, record = injection_step(keywords["kraus_tensor"], keywords["povm_psd"], result[0])
        if record["missing"]:
            counters["injections"].append(dict(record, outer=counters["outer"], accepted=new_root is not None))
        if new_root is not None:
            result = (new_root, [cost_of_state(new_root)], result[2], result[3])
    povm_now = result[0] if operator == "povm" else keywords["povm_psd"]
    state_now = result[0] if operator == "state" else keywords["state_psd"]
    block_records.append(dict(outer=counters["outer"], operator=operator, deviance=float(result[1][-1]) if len(result[1]) else np.nan,
                              state_eigenvalues=state_eigenvalues(state_now), povm_error=povm_small_eigenvalue_sum(povm_now)))
    return result


trust_region._optimize_single_operator = remedied_single_operator


def suspended_while_frozen(original_rule):
    """A stopping rule of `run_trust_region_optimization` that never stops during the frozen outer iterations: with the
    SPAM operators fixed, the gate-only fit flattens out and the relative-change rule stopped a 10-iteration freeze at
    outer iteration 8, before the SPAM operators were ever fitted."""
    def rule(*positional, **keywords):
        converged, message, value = original_rule(*positional, **keywords)
        if use_freeze and counters["outer"] < args.freeze:
            return False, "", value
        return converged, message, value
    return rule


trust_region.convergence_criteria_from_relative_precision = suspended_while_frozen(trust_region.convergence_criteria_from_relative_precision)
trust_region.convergence_criteria_from_absolute_tolerance = suspended_while_frozen(trust_region.convergence_criteria_from_absolute_tolerance)

tr_options = TrustRegionOptions(num_iterations=5, verbose=False, verbose_cg=False, num_iterations_cg=10, tol_grad=1e-8, radius_heuristic="typical_distance")
options = {"schedule": {op: OperatorSchedule.default(args.num_outer, tr_options) for op in ["povm", "kraus", "state"]}, "num_iterations_outer": args.num_outer,
           "relative_precision": 1e-6 if args.tight else 1e-3, "global_gradient_norm_tol": 1e-10, "noise_threshold": None, "compute_least_squares": 0,
           "optimization_verbose": False, "absolute_tolerance": 0.02 if args.tight else 1.0}


def plain_fit(initial_point):
    """One run of `run_optimization_workflow` with the settings above."""
    return run_optimization_workflow(num_shots=NUM_SHOTS, init_operators=initial_point,
                                     operators_psd_true={"kraus": true_kraus, "povm": true_povm, "state": true_state},
                                     target_superops=target_superops, optimization_options=options, use_log_likelihood=True,
                                     indices_dict=indices_dict, probability_matrices={"exact": frequencies, "sampled": frequencies}, gauge_optimize=False)


started = time.time()
result = plain_fit(dict(cold_start))
reasons = [str(result["convergence_reason"])]
if args.remedy == "polish":
    fitted = result["optimized_operators"]
    new_root, record = injection_step(fitted["kraus"], fitted["povm"], fitted["state"])
    counters["injections"].append(dict(record, outer=counters["outer"], accepted=new_root is not None))
    if new_root is not None:
        result = plain_fit({"kraus": fitted["kraus"], "povm": fitted["povm"], "state": new_root})
        reasons.append(str(result["convergence_reason"]))
seconds = time.time() - started

operators = result["optimized_operators"]
final_deviance = float(deviance_jit(jnp.asarray(operators["kraus"]), jnp.asarray(operators["povm"]),
                                    jnp.asarray(np.asarray(operators["state"]) @ np.asarray(operators["state"]).conj().T)))
oracle = np.load(f"data/ptm_refits/oracle_{stem}.npz")
oracle_deviance = float(deviance_jit(jnp.asarray(oracle["kraus"]), jnp.asarray(oracle["povm"]),
                                     jnp.asarray(np.asarray(oracle["state"]) @ np.asarray(oracle["state"]).conj().T)))
true_deviance = float(deviance_jit(jnp.asarray(true_kraus), jnp.asarray(true_povm), jnp.asarray(np.asarray(true_state) @ np.asarray(true_state).conj().T)))
eigenvalues = state_eigenvalues(operators["state"])
accepted = [entry for entry in counters["injections"] if entry["accepted"]]
print(f"remedy {args.remedy:13s} {'tight' if args.tight else 'T3'} outer cap {args.num_outer} delay {args.delay if use_delay else '-'} freeze {args.freeze if use_freeze else '-'} r{args.realization}: D {final_deviance:8.1f}  D - D(oracle fit) {final_deviance - oracle_deviance:+7.1f}  "
      f"eigenvalues 2..4 {np.array2string(eigenvalues[1:], formatter={'float': lambda v: f'{v:.2e}'})}  "
      f"POVM error {povm_small_eigenvalue_sum(operators['povm']):.3f} (truth {povm_small_eigenvalue_sum(true_povm):.3f})  outer iterations {counters['outer'] + 1}  injections {len(accepted)} of {len(counters['injections'])} tried  {seconds:.0f} s  {' | '.join(reasons)}")
print(f"   oracle fit: D {oracle_deviance:.1f}, eigenvalues 2..4 {np.array2string(state_eigenvalues(oracle['state'])[1:], formatter={'float': lambda v: f'{v:.2e}'})}; "
      f"truth: D {true_deviance:.1f}, eigenvalues 2..4 {np.array2string(state_eigenvalues(true_state)[1:], formatter={'float': lambda v: f'{v:.2e}'})}")
for entry in counters["injections"]:
    print("   injection:", {key: (round(value, 6) if isinstance(value, float) else value) for key, value in entry.items()})
np.savez(OUTPUT / f"remedies_2q_{args.remedy}_o{args.num_outer}_dl{args.delay if use_delay else 0}{f'_fz{args.freeze}' if use_freeze else ''}{'_tight' if args.tight else ''}_r{args.realization}.npz", kraus=np.asarray(operators["kraus"]), povm=np.asarray(operators["povm"]),
         state=np.asarray(operators["state"]), final_deviance=final_deviance, oracle_deviance=oracle_deviance, true_deviance=true_deviance,
         eigenvalues=eigenvalues, outer_iterations=counters["outer"] + 1, seconds=seconds,
         cost_history=np.asarray(result["cost_fn_history"]["main"]), injections=np.array([str(entry) for entry in counters["injections"]]),
         block_outer=np.array([entry["outer"] for entry in block_records]), block_operator=np.array([entry["operator"] for entry in block_records]),
         block_deviance=np.array([entry["deviance"] for entry in block_records]),
         block_state_eigenvalues=np.array([entry["state_eigenvalues"] for entry in block_records]),
         block_povm_error=np.array([entry["povm_error"] for entry in block_records]))
