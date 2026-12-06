"""Gate PTM elements and the SPAM split of the 2Q remedy fits (script 39), against the oracle fit and the truth.

Run from playground/gauge/identifiability_and_cramer_rao (about 30 s). Questions (STATE_COLLAPSE 6.6):
1. Does the trap (no remedy) change the gate elements, compared with fits that avoid it (freeze, restore)?
2. Does stopping on the T3 rule (freeze, 14-17 outer iterations) leave a gate-element error that matters,
   compared with the tight rule (up to 60) and with the oracle fit (the best maximum found)?
3. How far are the SPAM operators (POVM readout error, state eigenvalues) at each stop?
4. Freeze with k = 1, 2, 5, 10 on realization 0: how much each gate-only Kraus block gains, and the POVM readout
   error after the first block that is not frozen.

Widths: the LAN and van Trees (vT) widths of warm_start_2q.ipynb (gauge-fixed truth, m = 2200, tau = 2 tau0 with
tau0 from the reference design N = 400, L_max = 14). Elements: the 1440 kept PTM elements of the six gates.
Cached PTMs of the script-17 fits (tags default, conv, oracle) come from data/warm_start/analysis_*.npz, written by
warm_start_2q.ipynb; the remedy fits are gauge-fixed here. Incoherent weight per gate: 1 - mu_1, one minus the largest
eigenvalue of the normalized Choi matrix (gauge-invariant). The optimizer cost recorded per block by script 39 is
D/2 plus a constant (checked on the end points), so cost differences are multiplied by 2 to give deviance units.
"""
import sys
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, "scripts")
import ptm_design as pdz
from mGST.simulate import apply_noisy_kraus_tensors_to_target_gate_set, generate_sequence_indices, get_random_noisy_kraus_tensors_for_gate_set
from mGST.utility_functions_comparisons import get_compressed_rep_from_mgst_output, get_target_operators_gate_set_name

DATA = Path("data")
DELTA, Z, NUM_GATES, NUM_SHOTS, NUM_DATASETS = 1e-2, 1.96, 6, 2200, 10
STEM = "s0.3_N600_m2200_L28_d12345_r{}"

target, _ = get_target_operators_gate_set_name(gate_set_name="2QXYICZ")
target_ptms = pdz.pauli_transfer_matrices(jnp.asarray(target["kraus"]))
noise = get_random_noisy_kraus_tensors_for_gate_set(num_gates=NUM_GATES, dim=4, rank_kraus=4, noise_strength=0.3, seed=42)
superop = apply_noisy_kraus_tensors_to_target_gate_set(kraus_tensors_noisy=noise, target_gate_set=target, is_target_vectorized=True)
truth = tuple(jnp.asarray(x) for x in get_compressed_rep_from_mgst_output(*superop.values(), kraus_rank=4, state_rank=4, povm_rank=4))

indices = generate_sequence_indices(num_gates=NUM_GATES, num_circuits=600, seq_len_list=pdz.seq_len_list(28), seed=12345)["gate_indices"]
point = pdz.prepare_point(truth, target_ptms)
fisher_per_shot = pdz.fisher_decomposition(*point["operators"], indices, num_shots=1, basis=point["T"])
reference_indices = generate_sequence_indices(num_gates=NUM_GATES, num_circuits=400, seq_len_list=pdz.seq_len_list(14), seed=0)["gate_indices"]
tau0 = pdz.prior_width(point["operators"][0], pdz.fisher_decomposition(*point["operators"], reference_indices, basis=point["T"]))
widths = pdz.element_widths(point["D"], fisher_per_shot, np.array([float(NUM_SHOTS)]), [2 * tau0])
sigma_lan = widths["sigma_lan1"] / np.sqrt(NUM_SHOTS)
sigma_vt = widths["sigma_vt"][0, :, 0]
keep = point["keep"]
true_elements = np.asarray(pdz.pauli_transfer_matrices(point["operators"][0])).reshape(-1)[keep]


def gate_elements(kraus, povm, state_root):
    """Kept PTM elements of the six gates after gauge fixing to the target."""
    (gauge_fixed_kraus, _, _), _ = pdz.gauge_fix_to_target(jnp.asarray(kraus), jnp.asarray(povm), jnp.asarray(state_root), target_ptms)
    return np.asarray(pdz.pauli_transfer_matrices(gauge_fixed_kraus)).reshape(-1)[keep]


def incoherent_weight(kraus):
    """1 - mu_1 per gate: one minus the largest eigenvalue of the normalized Choi matrix (gauge-invariant)."""
    kraus = np.asarray(kraus)                                   # (gates, rank, d, d)
    weights = []
    for gate in kraus:
        vectors = gate.reshape(gate.shape[0], -1)               # rows: vec(K_k)
        choi = vectors.T @ vectors.conj() / gate.shape[-1]
        weights.append(1.0 - np.linalg.eigvalsh(choi)[-1])
    return np.array(weights)


def load_arm(arm, realization):
    """Gate elements, incoherent weights and deviance excess of one fit."""
    stem = STEM.format(realization)
    if arm in ("none T3", "none 60", "oracle"):
        tag = {"none T3": "default", "none 60": "conv", "oracle": "oracle"}[arm]
        cached = np.load(DATA / f"warm_start/analysis_{tag}_{stem}.npz")
        fit = np.load(DATA / f"ptm_refits/{tag}_{stem}.npz")
        return dict(R=cached["R"], weight=incoherent_weight(fit["kraus"]))
    name = {"freeze T3": f"freeze_o20_dl0_fz2_r{realization}", "freeze tight": f"freeze_o60_dl0_fz2_tight_r{realization}",
            "restore T3": f"restore_o20_dl0_r{realization}", "restore tight": f"restore_o60_dl0_tight_r{realization}"}[arm]
    fit = np.load(DATA / f"state_collapse/remedies_2q_{name}.npz")
    return dict(R=gate_elements(fit["kraus"], fit["povm"], fit["state"]), weight=incoherent_weight(fit["kraus"]),
                excess=float(fit["final_deviance"] - fit["oracle_deviance"]))


ARMS = ["none T3", "none 60", "restore T3", "restore tight", "freeze T3", "freeze tight", "oracle"]
fits = {(arm, r): load_arm(arm, r) for arm in ARMS for r in range(NUM_DATASETS)}
true_weight = incoherent_weight(truth[0])

print(f"tau0 {tau0:.3e}; sigma_vT median {np.median(sigma_vt):.2e}, sigma_LAN median {np.median(sigma_lan):.2e}")
print("\nDistance of the gate elements from the oracle fit (the best maximum), all 1440 elements x 10 datasets")
print(f"{'arm':14s} {'median/LAN':>11s} {'99%/LAN':>9s} {'max/LAN':>8s} {'median/vT':>10s} {'max/vT':>7s} {'max abs':>9s}")
for arm in ARMS[:-1]:
    distance = np.array([fits[(arm, r)]["R"] - fits[("oracle", r)]["R"] for r in range(NUM_DATASETS)])
    print(f"{arm:14s} {np.median(np.abs(distance) / sigma_lan):11.3f} {np.quantile(np.abs(distance) / sigma_lan, 0.99):9.3f} "
          f"{np.max(np.abs(distance) / sigma_lan):8.2f} {np.median(np.abs(distance) / sigma_vt):10.3f} {np.max(np.abs(distance) / sigma_vt):7.2f} "
          f"{np.max(np.abs(distance)):9.2e}")

print("\nErrors against the truth (statistics over 10 datasets, as in OPTIMIZATION.md 7, item 4)")
print(f"{'arm':14s} {'rmse/LAN':>9s} {'rmse/vT':>8s} {'cov vT':>7s} {'within d':>9s} {'worst 1.96rmse':>15s} {'max |e|':>9s} {'1Q-ish weight ratio per gate':>30s}")
for arm in ARMS:
    errors = np.array([fits[(arm, r)]["R"] - true_elements for r in range(NUM_DATASETS)])
    rmse = np.sqrt((errors ** 2).mean(axis=0))
    weight_ratio = np.mean([fits[(arm, r)]["weight"] for r in range(NUM_DATASETS)], axis=0) / true_weight
    print(f"{arm:14s} {np.median(rmse / sigma_lan):9.3f} {np.median(rmse / sigma_vt):8.3f} {np.mean(np.abs(errors) <= Z * sigma_vt):7.3%} "
          f"{np.mean(np.abs(errors) <= DELTA):9.3%} {Z * rmse.max():15.3e} {np.abs(errors).max():9.2e}   "
          + " ".join(f"{value:.2f}" for value in weight_ratio))
print("truth incoherent weight per gate:", " ".join(f"{value:.4f}" for value in true_weight))
print("\nDeviance excess over the oracle fit, freeze T3:", " ".join(f"{fits[('freeze T3', r)]['excess']:.1f}" for r in range(NUM_DATASETS)))


def povm_readout_error(povm_root):
    """Sum of the small eigenvalues of the POVM effects (all but the largest of each effect)."""
    povm_root = np.asarray(povm_root)
    effects = np.einsum("irj,irk->ijk", povm_root.conj(), povm_root)
    return float(sum(np.sort(np.linalg.eigvalsh(effect))[:-1].sum() for effect in effects))


def state_eigenvalues(state_root):
    """Eigenvalues of rho = B B^dagger, largest first."""
    state_root = np.asarray(state_root)
    return np.sort(np.linalg.eigvalsh(state_root @ state_root.conj().T))[::-1]


print("\nSPAM split over 10 datasets: POVM readout error (truth "
      f"{povm_readout_error(truth[1]):.3f}), state lambda_2, lambda_3 (truth {state_eigenvalues(truth[2])[1]:.2e}, {state_eigenvalues(truth[2])[2]:.2e})")
SPAM_FILES = {"none T3": "ptm_refits/default_" + STEM, "freeze T3": "state_collapse/remedies_2q_freeze_o20_dl0_fz2_r{}",
              "freeze tight": "state_collapse/remedies_2q_freeze_o60_dl0_fz2_tight_r{}",
              "restore tight": "state_collapse/remedies_2q_restore_o60_dl0_tight_r{}", "oracle": "ptm_refits/oracle_" + STEM}
for arm, pattern in SPAM_FILES.items():
    values = []
    for r in range(NUM_DATASETS):
        fit = np.load(DATA / f"{pattern.format(r)}.npz")
        values.append((povm_readout_error(fit["povm"]), *state_eigenvalues(fit["state"])[1:3]))
    values = np.array(values)
    print(f"{arm:14s} POVM error median {np.median(values[:, 0]):.3f} ({values[:, 0].min():.3f}-{values[:, 0].max():.3f}); "
          f"lambda_2 median {np.median(values[:, 1]):.2e}; lambda_3 median {np.median(values[:, 2]):.2e}")

print("\nFreeze on realization 0, T3: gain of each gate-only Kraus block (deviance units) and the first unfrozen POVM block")
for freeze in (1, 2, 5, 10):
    run = np.load(DATA / f"state_collapse/remedies_2q_freeze_o20_dl0_fz{freeze}_r0.npz")
    block_outer, block_operator, block_cost = run["block_outer"], run["block_operator"], run["block_deviance"]
    start_cost, final_cost = run["cost_history"][0], run["cost_history"][-1]
    kraus_costs = [block_cost[(block_outer == outer) & (block_operator == "kraus")][0] for outer in range(freeze)]
    gains = 2 * -np.diff(np.concatenate([[start_cost], kraus_costs]))
    first_povm = np.where((block_outer == freeze) & (block_operator == "povm"))[0][0]
    print(f"k = {freeze:2d}: gains {np.array2string(gains, precision=0, separator=', ')} of a total climb of {2 * (start_cost - final_cost):.0f} "
          f"(first block {gains[0] / (2 * (start_cost - final_cost)):.1%}); POVM error after the first unfrozen POVM block "
          f"{run['block_povm_error'][first_povm]:.3f}; outer iterations {int(run['outer_iterations'])}")
