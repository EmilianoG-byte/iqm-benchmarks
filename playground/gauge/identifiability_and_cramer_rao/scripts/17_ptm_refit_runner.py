"""Test T3 of PTM_PRECISION.md, part 1: refit independent shot-noise datasets at one candidate design and save the
estimates. Script 07 with the truth and the design as arguments.

Usage (one design; realizations first..last-1 can be split over several processes):
    python 17_ptm_refit_runner.py --N 1000 --m 1100 --L-max 23 --first 0 --last 40 --dry-run
    python 17_ptm_refit_runner.py --N 1000 --m 1100 --L-max 23 --first 0 --last 40

Truth: target gates followed by random noise channels (`--noise-strength`, `--noise-seed`; 0.3 and 42 are the
notebook's truth). With `--truth-rank k` the truth is instead `ptm_design.controlled_rank_gate_set` of that gate set:
Kraus rank k, the same coherent error and incoherent weight per gate (model-violation test; the fit keeps Kraus
rank 4). Design: generate_sequence_indices(..., seq_len_list=[1, L_max // 2 + 1, L_max], seed=--design-seed).
Shot noise of realization r: seed 1000 + r, as in script 07. Optimizer: the settings of script 07 ("default" tag:
absolute tolerance 1, 20 outer iterations, relative precision 1e-3).
Initial point (--init, OPTIMIZATION.md):
- "target" (default): the perturbed target of script 07, the cold start a real experiment would use;
- "truth" or "file": a warm start near where the estimate is expected, `ptm_design.perturbed_initial_gate_set` around
  the truth (only if it is inside the model, Kraus rank <= 4; padded with zero operators) or around the gate set in
  --init-file (e.g. a pseudo-truth of script 28),
  displaced by --init-scale statistical widths (0: start exactly there), with seed --init-seed-offset + r. The cap of
  the displacement along unresolved directions is calibrated so that the starts stay in the quadratic region of the
  likelihood (`ptm_design.calibrate_warm_start_cap`).
Use a separate --tag for every initial point and optimizer setting.
Output: data/ptm_refits/<tag>_s<noise>[_k<truth rank>]_N<N>_m<m>_L<L_max>_d<design seed>_r<r>.npz with the keys of
script 07 (kraus, povm, state, sampled, final_cost, reason) plus init_kraus, init_povm, init_state (the initial point),
init_cap (the calibrated cap; nan for the cold start), seconds, history_length and cost_history (the cost after every
operator update: 3 entries per outer iteration plus the initial cost). Existing files are skipped, so the run can be
resumed.
--dry-run prints the design, the output files and a rough time estimate, and fits nothing.
Runtime: about 22 s per realization at N = 400, L_max = 14 (script 07); more for larger N and L_max.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)

from mGST import gauge_analysis as ga
from mGST.utility_functions_comparisons import get_target_operators_gate_set_name, get_compressed_rep_from_mgst_output, kraus_tensor_to_mgst, get_initial_gate_set_for_optimization
from mGST.simulate import apply_noisy_kraus_tensors_to_target_gate_set, get_random_noisy_kraus_tensors_for_gate_set, generate_sequence_indices, compute_probability_matrices, run_optimization_workflow
from mGST.typing import TrustRegionOptions, OperatorSchedule

import ptm_design as pdz

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--noise-strength", type=float, default=0.3)
parser.add_argument("--noise-seed", type=int, default=42)
parser.add_argument("--truth-rank", type=int, default=None, help="Kraus rank of the truth (controlled_rank_gate_set); default: the model's")
parser.add_argument("--truth-seed", type=int, default=0, help="seed of the isometry in controlled_rank_gate_set")
parser.add_argument("--N", type=int, required=True, help="number of circuits")
parser.add_argument("--m", type=int, required=True, help="shots per circuit")
parser.add_argument("--L-max", type=int, required=True, help="maximum sequence length")
parser.add_argument("--design-seed", type=int, default=12345)
parser.add_argument("--first", type=int, default=0)
parser.add_argument("--last", type=int, default=40)
parser.add_argument("--tag", default="default")
parser.add_argument("--absolute-tolerance", type=float, default=1.0)
parser.add_argument("--num-outer", type=int, default=20)
parser.add_argument("--relative-precision", type=float, default=1e-3)
parser.add_argument("--init", choices=["target", "truth", "file"], default="target", help="initial point of the fits (see above)")
parser.add_argument("--init-file", type=Path, default=None, help="npz with kraus, povm, state: the warm-start center for --init file")
parser.add_argument("--init-scale", type=float, default=1.0, help="displacement of the warm start in statistical widths (c of OPTIMIZATION.md)")
parser.add_argument("--init-seed-offset", type=int, default=2000, help="the warm start of realization r uses seed offset + r")
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()

OUT = Path(__file__).resolve().parent.parent / "data" / "ptm_refits"
num_gates, kraus_rank, dim = 6, 4, 4
truth_tag = "" if args.truth_rank is None else f"_k{args.truth_rank}" + (f"t{args.truth_seed}" if args.truth_seed else "")
stem = f"{args.tag}_s{args.noise_strength}{truth_tag}_N{args.N}_m{args.m}_L{args.L_max}_d{args.design_seed}"

indices_dict = generate_sequence_indices(num_gates=num_gates, num_circuits=args.N, seq_len_list=pdz.seq_len_list(args.L_max), seed=args.design_seed)
lengths = np.array([len(s) for s in indices_dict["gate_indices"]])
todo = [r for r in range(args.first, args.last) if not (OUT / f"{stem}_r{r}.npz").exists()]
print(f"design: {len(lengths)} circuits, seq_len_list {pdz.seq_len_list(args.L_max)}, mean length {lengths.mean():.1f}, "
      f"length histogram {dict(zip(*np.unique(lengths, return_counts=True)))}")
print(f"output: {OUT}/{stem}_r<r>.npz; {len(todo)} of {args.last - args.first} realizations to run")
reference_cost = 400 * np.mean([len(s) for s in generate_sequence_indices(num_gates=num_gates, num_circuits=400, seq_len_list=[1, 8, 14], seed=12345)["gate_indices"]])
print(f"rough time: {22 * lengths.sum() / reference_cost:.0f} s per realization (22 s at N = 400, L_max = 14, scaled by the total "
      f"number of gates), {22 * lengths.sum() / reference_cost * len(todo) / 60:.0f} min in total")
if args.dry_run:
    raise SystemExit

OUT.mkdir(parents=True, exist_ok=True)
target_operators, _ = get_target_operators_gate_set_name(gate_set_name="2QXYICZ")
noise = get_random_noisy_kraus_tensors_for_gate_set(num_gates=num_gates, dim=dim, rank_kraus=kraus_rank, noise_strength=args.noise_strength, seed=args.noise_seed)
noisy_superop = apply_noisy_kraus_tensors_to_target_gate_set(kraus_tensors_noisy=noise, target_gate_set=target_operators, is_target_vectorized=True)
K, A, B = get_compressed_rep_from_mgst_output(*noisy_superop.values(), kraus_rank=kraus_rank, state_rank=dim, povm_rank=dim)
if args.truth_rank is not None:
    K, A, B = pdz.controlled_rank_gate_set((K, A, B), args.truth_rank, seed=args.truth_seed)
true_psd = {"kraus": K, "povm": A, "state": B}
target_superops = {"kraus": kraus_tensor_to_mgst(target_operators["kraus"]), "povm": target_operators["povm"], "state": target_operators["state"]}
cold_start = get_initial_gate_set_for_optimization(target_superops=target_superops, kraus_rank=kraus_rank, state_rank=dim, povm_rank=dim,
                                                   spam_depolarization=1e-2, project_kraus_to_isometry=True)

if args.init == "truth" and args.truth_rank is not None and args.truth_rank > kraus_rank:
    raise SystemExit(f"--init truth needs a truth inside the model (Kraus rank <= {kraus_rank}); use --init file with its pseudo-truth")
if args.init == "file" and args.init_file is None:
    raise SystemExit("--init file needs --init-file")
if args.init == "target":
    warm_start_center = None
else:
    if args.init == "truth":
        center_data = (pdz.truncate_kraus_rank(K, kraus_rank), A, B)     # pads a truth of smaller Kraus rank with zero operators
    else:
        center_data = tuple(np.load(args.init_file)[key] for key in ("kraus", "povm", "state"))
    warm_start_center = tuple(jax.numpy.asarray(x) for x in center_data)
    center_tangent_basis = np.asarray(ga.tangent_space_basis(*warm_start_center))
    center_fisher = pdz.fisher_decomposition(*warm_start_center, indices_dict["gate_indices"], num_shots=1, basis=center_tangent_basis)
    if args.init_scale == 0:
        warm_start_prior_width = np.inf                     # no displacement, so no cap
        print(f"oracle start: exactly at the {args.init}")
    else:
        reference_design = generate_sequence_indices(num_gates=num_gates, num_circuits=400, seq_len_list=pdz.seq_len_list(14), seed=0)["gate_indices"]
        reference_fisher = pdz.fisher_decomposition(*warm_start_center, reference_design, num_shots=1, basis=center_tangent_basis)
        warm_start_prior_width, cap_table = pdz.calibrate_warm_start_cap(
            warm_start_center, center_tangent_basis, center_fisher, args.m, pdz.pad_sequences(indices_dict["gate_indices"]),
            perturbation_scale=args.init_scale, initial_cap=2 * pdz.prior_width(warm_start_center[0], reference_fisher))
        print(f"warm start around the {args.init}: scale {args.init_scale}; cap tau calibrated to {warm_start_prior_width:.3e}, from")
        print(cap_table.round(3).to_string(index=False))


def initial_point(realization):
    """The initial operators of the fit of one realization."""
    if warm_start_center is None:
        return cold_start
    kraus0, povm0, state0 = pdz.perturbed_initial_gate_set(warm_start_center, center_tangent_basis, center_fisher, args.m, args.init_scale,
                                                           warm_start_prior_width, seed=args.init_seed_offset + realization)
    return {"kraus": kraus0, "povm": povm0, "state": state0}


tr_options = TrustRegionOptions(num_iterations=5, verbose=False, verbose_cg=False, num_iterations_cg=10, tol_grad=1e-8, radius_heuristic="typical_distance")
schedule = OperatorSchedule.default(args.num_outer, tr_options)
options = {"schedule": {op: schedule for op in ["povm", "kraus", "state"]}, "num_iterations_outer": args.num_outer, "relative_precision": args.relative_precision,
           "global_gradient_norm_tol": 1e-10, "noise_threshold": None, "compute_least_squares": 1, "optimization_verbose": False, "absolute_tolerance": args.absolute_tolerance}

for r in todo:
    t0 = time.time()
    probability_matrices = compute_probability_matrices(K, A, B, gate_indices=indices_dict["gate_indices"], num_shots=args.m, seed=1000 + r)
    init = initial_point(r)
    result = run_optimization_workflow(num_shots=args.m, init_operators=init, operators_psd_true=true_psd, target_superops=target_superops,
                                       optimization_options=options, use_log_likelihood=True, indices_dict=indices_dict,
                                       probability_matrices=probability_matrices, gauge_optimize=False)
    op = result["optimized_operators"]
    np.savez(OUT / f"{stem}_r{r}.npz", kraus=np.asarray(op["kraus"]), povm=np.asarray(op["povm"]), state=np.asarray(op["state"]),
             sampled=np.asarray(probability_matrices["sampled"]), final_cost=float(result["cost_fn_history"]["main"][-1]),
             reason=str(result["convergence_reason"]), init_kraus=np.asarray(init["kraus"]), init_povm=np.asarray(init["povm"]),
             init_state=np.asarray(init["state"]), init_cap=warm_start_prior_width if warm_start_center is not None else np.nan,
             seconds=time.time() - t0, history_length=len(result["cost_fn_history"]["main"]), cost_history=np.asarray(result["cost_fn_history"]["main"]))
    print(f"realization {r}: {time.time() - t0:.0f}s, final cost {float(result['cost_fn_history']['main'][-1]):.6e}, {result['convergence_reason']}", flush=True)
