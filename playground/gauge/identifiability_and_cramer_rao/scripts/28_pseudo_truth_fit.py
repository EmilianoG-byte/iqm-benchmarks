"""Pseudo-truth of the model-violation test: the Kraus-rank-4 gate set that the maximum-likelihood estimate converges
to as m -> infinity when the truth has another Kraus rank (VALIDITY 4.7).

Fits the model (Kraus rank 4, the settings of script 17 but much tighter) to the exact outcome probabilities q of the
truth on the design's circuits, i.e. it minimizes sum_c KL(q_c || p_c(theta)). The minimizer does not depend on the
number of shots: `--scale` only multiplies the cost, so that the absolute tolerance (in nats) is meaningful.
Truth and design as in script 17 with --truth-rank (controlled_rank_gate_set, truth seed 0).

Initial points (--init):
- "truncated": the truth truncated to Kraus rank 4 (ptm_design.truncate_kraus_rank), a warm start close to the answer;
- "target": the perturbed target of script 17, a cold start. With a truth of rank <= 4 the pseudo-truth is the truth
  itself, so "target" at rank 4 checks that this fit reaches it; at rank 16 it checks that the warm start does not
  select another minimum.

Usage: python 28_pseudo_truth_fit.py --truth-rank 16 --N 400 --L-max 32 [--noise-strength 0.05] [--init truncated]
Output: data/model_violation/pseudo_truth_s<s>_k<k>_N<N>_L<L>_d<design seed>_<init>.npz with kraus, povm, state,
kl (sum over circuits of KL(q_c || p_c) at the fit), kl_init (the same at the initial point), final_cost, reason,
history_length (entries of the cost history: the initial cost plus one per operator update, 3 per outer iteration),
seconds.
Runtime: about 15-20 min at N = 400, L_max = 32; with the defaults the fit stops at the 300-iteration cap, at a
KL of a few 1e-5 (PTM elements reproducible to a few 1e-4 between initial points).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from mGST import gauge_analysis as ga
from mGST.utility_functions_comparisons import get_target_operators_gate_set_name, get_compressed_rep_from_mgst_output, kraus_tensor_to_mgst, get_initial_gate_set_for_optimization
from mGST.simulate import apply_noisy_kraus_tensors_to_target_gate_set, get_random_noisy_kraus_tensors_for_gate_set, generate_sequence_indices, compute_probability_matrices, run_optimization_workflow
from mGST.typing import TrustRegionOptions, OperatorSchedule

import ptm_design as pdz

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--noise-strength", type=float, default=0.05)
parser.add_argument("--noise-seed", type=int, default=42)
parser.add_argument("--truth-rank", type=int, required=True)
parser.add_argument("--N", type=int, required=True)
parser.add_argument("--L-max", type=int, required=True)
parser.add_argument("--design-seed", type=int, default=12345)
parser.add_argument("--init", choices=["truncated", "target"], default="truncated")
parser.add_argument("--scale", type=int, default=10 ** 6, help="pseudo number of shots that multiplies the cost")
parser.add_argument("--absolute-tolerance", type=float, default=1e-3)
parser.add_argument("--num-outer", type=int, default=300)
parser.add_argument("--relative-precision", type=float, default=1e-10)
args = parser.parse_args()

OUT = Path(__file__).resolve().parent.parent / "data" / "model_violation"
OUT.mkdir(parents=True, exist_ok=True)
path = OUT / f"pseudo_truth_s{args.noise_strength}_k{args.truth_rank}_N{args.N}_L{args.L_max}_d{args.design_seed}_{args.init}.npz"
num_gates, kraus_rank, dim = 6, 4, 4

target_operators, _ = get_target_operators_gate_set_name(gate_set_name="2QXYICZ")
noise = get_random_noisy_kraus_tensors_for_gate_set(num_gates=num_gates, dim=dim, rank_kraus=kraus_rank, noise_strength=args.noise_strength, seed=args.noise_seed)
noisy_superop = apply_noisy_kraus_tensors_to_target_gate_set(kraus_tensors_noisy=noise, target_gate_set=target_operators, is_target_vectorized=True)
base = get_compressed_rep_from_mgst_output(*noisy_superop.values(), kraus_rank=kraus_rank, state_rank=dim, povm_rank=dim)
K, A, B = pdz.controlled_rank_gate_set(base, args.truth_rank)
truth = {"kraus": K, "povm": A, "state": B}

indices_dict = generate_sequence_indices(num_gates=num_gates, num_circuits=args.N, seq_len_list=pdz.seq_len_list(args.L_max), seed=args.design_seed)
q = compute_probability_matrices(K, A, B, gate_indices=indices_dict["gate_indices"], num_shots=10)["exact"]    # (num_povm, N)
probability_matrices = {"exact": q, "sampled": q}
gates = pdz.pad_sequences(indices_dict["gate_indices"])
q_np = np.asarray(q).T


def kl(ops):
    p = np.asarray(ga._circuit_probabilities(*(jnp.asarray(x) for x in ops), gates))
    return float(np.sum(np.where(q_np > 0, q_np * np.log(np.where(q_np > 0, q_np / p, 1.0)), 0.0)))


target_superops = {"kraus": kraus_tensor_to_mgst(target_operators["kraus"]), "povm": target_operators["povm"], "state": target_operators["state"]}
if args.init == "target":
    init = get_initial_gate_set_for_optimization(target_superops=target_superops, kraus_rank=kraus_rank, state_rank=dim, povm_rank=dim,
                                                 spam_depolarization=1e-2, project_kraus_to_isometry=True)
else:
    init = {"kraus": pdz.truncate_kraus_rank(K, kraus_rank), "povm": jnp.asarray(A), "state": jnp.asarray(B)}

tr_options = TrustRegionOptions(num_iterations=5, verbose=False, verbose_cg=False, num_iterations_cg=10, tol_grad=1e-12, radius_heuristic="typical_distance")
schedule = OperatorSchedule.default(args.num_outer, tr_options)
options = {"schedule": {op: schedule for op in ["povm", "kraus", "state"]}, "num_iterations_outer": args.num_outer, "relative_precision": args.relative_precision,
           "global_gradient_norm_tol": 1e-14, "noise_threshold": None, "compute_least_squares": 0, "optimization_verbose": False, "absolute_tolerance": args.absolute_tolerance}

t0 = time.time()
kl_init = kl(tuple(init.values()))
result = run_optimization_workflow(num_shots=args.scale, init_operators=init, operators_psd_true=truth, target_superops=target_superops,
                                   optimization_options=options, use_log_likelihood=True, indices_dict=indices_dict,
                                   probability_matrices=probability_matrices, gauge_optimize=False)
op = result["optimized_operators"]
kl_fit = kl((op["kraus"], op["povm"], op["state"]))
history = result["cost_fn_history"]["main"]
np.savez(path, kraus=np.asarray(op["kraus"]), povm=np.asarray(op["povm"]), state=np.asarray(op["state"]), kl=kl_fit, kl_init=kl_init,
         final_cost=float(history[-1]), reason=str(result["convergence_reason"]), history_length=len(history), seconds=time.time() - t0)
print(f"{path.name}: KL {kl_init:.4e} (init) -> {kl_fit:.4e} (fit), {(len(history) - 1) // 3} outer iterations, {time.time() - t0:.0f}s, {result['convergence_reason']}", flush=True)
