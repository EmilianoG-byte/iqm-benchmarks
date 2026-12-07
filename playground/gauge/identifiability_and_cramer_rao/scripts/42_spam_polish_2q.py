"""Two-qubit (2Q) test: after the T3 fit with freeze stops, do outer iterations with the gates held fixed (POVM and
state blocks only) bring the split of the SPAM error between state and measurement to the maximum of the likelihood?

Run from playground/gauge/identifiability_and_cramer_rao. Background (STATE_COLLAPSE 6.6): with freeze, the T3 rule
stops 5-8 deviance units short of the best maximum; the gate elements are then as good as at the maximum, but the split
is still moving (POVM readout error 0.057 against 0.077-0.082). The question (STATE_COLLAPSE 6.7) is whether the
remaining movement of the split needs the gates, or only more SPAM iterations.

Setup: truth, design, data and cold start of script 17 ("default" tag; noise 0.3, N = 600, m = 2200, L_max = 28,
design seed 12345, noise seed 42; data: the `sampled` frequencies of realization --realization; start: the perturbed
target, state and POVM 1 % depolarized). The fit is `device_fit.fit` with the T3 settings, freeze of --freeze outer
iterations (default 1) and --polish SPAM-only outer iterations (default 30, stopping rules suspended), so that the test
runs the code of the 4Q fits.

References on the same data: the oracle fit of OPTIMIZATION.md (start at the truth, 60 outer iterations, 0.02 nat), the
best maximum found; and the freeze fit with the tight rule of script 39 (k = 2, up to 60 outer iterations).

Check of the code: realization 0 with --freeze 1 must reproduce the freeze run of script 39 with k = 1 (D = 1150.6
after 14 outer iterations), which used the same optimizer settings through a different wrapper.

Output: one line per realization; data/state_collapse/spam_polish_2q_fz<k>_p<polish>_r<r>.npz with, at the end of the
main fit and after every SPAM-only outer iteration: D, the POVM readout error (sum of the 12 small eigenvalues of the
four effects) and the state eigenvalues; the same quantities for the oracle fit, the tight freeze fit and the truth.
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
import device_fit
import ptm_design as pdz
from mGST.simulate import apply_noisy_kraus_tensors_to_target_gate_set, generate_sequence_indices, get_random_noisy_kraus_tensors_for_gate_set
from mGST.utility_functions_comparisons import (get_compressed_rep_from_mgst_output, get_initial_gate_set_for_optimization,
                                                get_target_operators_gate_set_name, kraus_tensor_to_mgst)

OUTPUT = Path("data/state_collapse")
NUM_GATES, KRAUS_RANK, DIM, NUM_SHOTS = 6, 4, 4, 2200

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--realization", type=int, default=0)
parser.add_argument("--freeze", type=int, default=1, help="outer iterations with state and POVM held fixed at the start")
parser.add_argument("--polish", type=int, default=30, help="SPAM-only outer iterations after the T3 fit stops")
args = parser.parse_args()


def povm_readout_error(povm_root):
    """Sum over the effects E_i = A_i^dagger A_i of all eigenvalues except the largest of each (STATE_COLLAPSE 3.3)."""
    povm_root = np.asarray(povm_root)
    effects = np.einsum("irj,irk->ijk", povm_root.conj(), povm_root)
    return float(sum(np.sort(np.linalg.eigvalsh(effect))[:-1].sum() for effect in effects))


def state_eigenvalues(state_root):
    """Eigenvalues of rho = B B^dagger, largest first."""
    state_root = np.asarray(state_root)
    return np.sort(np.linalg.eigvalsh(state_root @ state_root.conj().T))[::-1]


def spam_summary(operators, frequencies, sequences):
    """D, POVM readout error and state eigenvalues of a gate set (kraus, povm, state root)."""
    return dict(deviance=device_fit.deviance(operators, frequencies, sequences, NUM_SHOTS), readout_error=povm_readout_error(operators[1]),
                state_eigenvalues=state_eigenvalues(operators[2]))


target_operators, _ = get_target_operators_gate_set_name(gate_set_name="2QXYICZ")
noise = get_random_noisy_kraus_tensors_for_gate_set(num_gates=NUM_GATES, dim=DIM, rank_kraus=KRAUS_RANK, noise_strength=0.3, seed=42)
noisy = apply_noisy_kraus_tensors_to_target_gate_set(kraus_tensors_noisy=noise, target_gate_set=target_operators, is_target_vectorized=True)
truth = tuple(jnp.asarray(x) for x in get_compressed_rep_from_mgst_output(*noisy.values(), kraus_rank=KRAUS_RANK, state_rank=DIM, povm_rank=DIM))
indices_dict = generate_sequence_indices(num_gates=NUM_GATES, num_circuits=600, seq_len_list=pdz.seq_len_list(28), seed=12345)
sequences = indices_dict["gate_indices"]
stem = f"s0.3_N600_m2200_L28_d12345_r{args.realization}"
frequencies = np.load(f"data/ptm_refits/default_{stem}.npz")["sampled"]           # (num_outcomes, num_circuits)
target_superops = {"kraus": kraus_tensor_to_mgst(target_operators["kraus"]), "povm": target_operators["povm"], "state": target_operators["state"]}
cold_start = get_initial_gate_set_for_optimization(target_superops=target_superops, kraus_rank=KRAUS_RANK, state_rank=DIM, povm_rank=DIM,
                                                   spam_depolarization=1e-2, project_kraus_to_isometry=True)

started = time.time()
estimate, record = device_fit.fit(frequencies, indices_dict, NUM_SHOTS, dict(cold_start), target_operators, truth, settings="T3",
                                  freeze_outer=args.freeze, spam_polish_outer=args.polish, keep_operators=True)
seconds = time.time() - started

# The SPAM split at the end of the main fit and after every SPAM-only outer iteration (the state block closes each one).
main_operators = record["main_operators"]
path = [spam_summary(main_operators, frequencies, sequences)]
for entry in record["polish_trajectory"]:
    if entry["operator"] == "state":
        path.append(spam_summary(entry["operators"], frequencies, sequences))
oracle_file = np.load(f"data/ptm_refits/oracle_{stem}.npz")
oracle = spam_summary(tuple(jnp.asarray(oracle_file[key]) for key in ("kraus", "povm", "state")), frequencies, sequences)
tight_file = np.load(OUTPUT / f"remedies_2q_freeze_o60_dl0_fz2_tight_r{args.realization}.npz")
tight = spam_summary(tuple(jnp.asarray(tight_file[key]) for key in ("kraus", "povm", "state")), frequencies, sequences)
true_summary = spam_summary(truth, frequencies, sequences)
main_outer = 1 + max(entry["outer_iteration"] for entry in record["trajectory"])

deviances = np.array([point["deviance"] for point in path])
readout = np.array([point["readout_error"] for point in path])
eigenvalues = np.array([point["state_eigenvalues"] for point in path])
checkpoints = [index for index in (0, 1, 3, 10, args.polish) if index < len(path)]
print(f"r{args.realization} freeze {args.freeze}: main fit {main_outer} outer iterations ({record['convergence_reason'][:60]}), "
      f"{record['fit_seconds']:.0f} s; SPAM-only {args.polish} outer iterations, {record['polish_seconds']:.0f} s")
print("   after SPAM-only iteration " + " | ".join(f"{index}: D-D(oracle) {deviances[index] - oracle['deviance']:+.2f}, readout {readout[index]:.4f}, "
                                                    f"lambda2,3 {eigenvalues[index][1]:.2e},{eigenvalues[index][2]:.2e}" for index in checkpoints))
print(f"   oracle fit: readout {oracle['readout_error']:.4f}, lambda2,3 {oracle['state_eigenvalues'][1]:.2e},{oracle['state_eigenvalues'][2]:.2e}; "
      f"tight freeze: D-D(oracle) {tight['deviance'] - oracle['deviance']:+.2f}, readout {tight['readout_error']:.4f}, "
      f"lambda2,3 {tight['state_eigenvalues'][1]:.2e},{tight['state_eigenvalues'][2]:.2e}; truth: readout {true_summary['readout_error']:.4f}")

np.savez(OUTPUT / f"spam_polish_2q_fz{args.freeze}_p{args.polish}_r{args.realization}.npz",
         deviance=deviances, readout_error=readout, state_eigenvalues=eigenvalues,
         oracle_deviance=oracle["deviance"], oracle_readout_error=oracle["readout_error"], oracle_state_eigenvalues=oracle["state_eigenvalues"],
         tight_deviance=tight["deviance"], tight_readout_error=tight["readout_error"], tight_state_eigenvalues=tight["state_eigenvalues"],
         true_deviance=true_summary["deviance"], true_readout_error=true_summary["readout_error"], true_state_eigenvalues=true_summary["state_eigenvalues"],
         main_outer_iterations=main_outer, main_convergence_reason=record["convergence_reason"], main_seconds=record["fit_seconds"],
         polish_seconds=record["polish_seconds"], main_deviance_history=record["deviance_history"],
         polish_deviance_history=record["polish_deviance_history"],
         main_kraus=np.asarray(main_operators[0]), main_povm=np.asarray(main_operators[1]), main_state=np.asarray(main_operators[2]),
         kraus=np.asarray(estimate[0]), povm=np.asarray(estimate[1]), state=np.asarray(estimate[2]), seconds=seconds)
