"""Two-qubit (2Q) check: is the drift of the SPAM split between the T3 stop and the maximum a depolarizing gauge move?

Run from playground/gauge/identifiability_and_cramer_rao after script 42 (about 10 s; saved fits only).

Hypothesis (STATE_COLLAPSE 6.7) [Derived here]. With the depolarizing map D_p(X) = (1 - p) X + p tr(X) I/d and its
inverse D_p^{-1}(X) = (X - p tr(X) I/d)/(1 - p), every trace-preserving gate Phi with Phi(I) = I + Delta (Delta
traceless; Delta = 0 for a unital gate) satisfies
    D_p o Phi o D_p^{-1} (X) = Phi(X) - p tr(X) Delta / d.
So the gauge transformation G = D_p, which maps rho -> D_p(rho), E_i -> D_p^{-1 dagger}(E_i) and every gate to
D_p o Phi o D_p^{-1}, leaves every outcome probability unchanged and acts as follows:
- it moves depolarizing noise into the state (p > 0) or out of it (p < 0), and the opposite amount out of or into the
  measurement;
- it leaves unital gates unchanged and scales every gate's non-unital vector (PTM column 0, rows 1..d^2-1) by 1 - p.
If the drift from the T3 stop (end of the main fit of script 42) to the maximum (the tight freeze fit of script 39)
is mostly such a move, one p explains the readout error and the state eigenvalues together, and the non-unital vector
of every gate grows by the same factor 1 - p, while the rest of the PTMs hardly change.

For each dataset: p is fitted to the readout error alone (D_p applied to the T3 SPAM operators; the state's negative
eigenvalues, if any, clipped to 0 as the positivity of the model requires). Printed: p; the predicted and the observed
state eigenvalues 2-4; the predicted factor 1 - p and the observed ratio of the non-unital vector norms per gate (unitary
gauge leaves these norms unchanged).
"""
import sys

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import brentq

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, "scripts")
import ptm_design as pdz

DIM, NUM_DATASETS = 4, 10


def effects_of(povm_root):
    """POVM effects E_i = A_i^dagger A_i from the roots (num_outcomes, rank, d)."""
    povm_root = np.asarray(povm_root)
    return np.einsum("irj,irk->ijk", povm_root.conj(), povm_root)


def readout_error(effects):
    """Sum over the effects of all eigenvalues except the largest of each (STATE_COLLAPSE 3.3)."""
    return float(sum(np.sort(np.linalg.eigvalsh(effect))[:-1].sum() for effect in effects))


def gauge_moved_spam(rho, effects, p):
    """D_p(rho) and D_p^{-1 dagger}(E_i); D_p is self-adjoint, so its inverse's adjoint is D_p^{-1}."""
    identity = np.eye(DIM)
    moved_rho = (1 - p) * rho + p * np.trace(rho) * identity / DIM
    moved_effects = np.array([(effect - p * np.trace(effect) * identity / DIM) / (1 - p) for effect in effects])
    return moved_rho, moved_effects


def clipped_eigenvalues(rho):
    """Eigenvalues of rho, largest first, negative ones set to 0."""
    return np.clip(np.sort(np.linalg.eigvalsh(rho))[::-1].real, 0, None)


def non_unital_norms(kraus):
    """Norm of the non-unital vector (PTM column 0, rows 1..) of every gate."""
    transfer_matrices = np.asarray(pdz.pauli_transfer_matrices(jnp.asarray(kraus)))
    return np.linalg.norm(transfer_matrices[:, 1:, 0], axis=1)


print("realization: p | state eigenvalues 2-4 (1e-3): T3 -> predicted by p -> tight fit | non-unital norm tight/T3 per gate (prediction 1 - p)")
fitted_p, ratios_all = [], []
for realization in range(NUM_DATASETS):
    stop = np.load(f"data/state_collapse/spam_polish_2q_fz1_p30_r{realization}.npz")
    tight = np.load(f"data/state_collapse/remedies_2q_freeze_o60_dl0_fz2_tight_r{realization}.npz")
    rho_stop = np.asarray(stop["main_state"]) @ np.asarray(stop["main_state"]).conj().T
    effects_stop = effects_of(stop["main_povm"])
    target_readout = readout_error(effects_of(tight["povm"]))
    p = brentq(lambda value: readout_error(gauge_moved_spam(rho_stop, effects_stop, value)[1]) - target_readout, -0.2, 0.2)
    predicted = clipped_eigenvalues(gauge_moved_spam(rho_stop, effects_stop, p)[0])
    observed = clipped_eigenvalues(np.asarray(tight["state"]) @ np.asarray(tight["state"]).conj().T)
    ratios = non_unital_norms(tight["kraus"]) / non_unital_norms(stop["main_kraus"])
    fitted_p.append(p)
    ratios_all.append(ratios)
    print(f"r{realization}: p {p:+.4f} | " + ", ".join(f"{a * 1e3:.2f}->{b * 1e3:.2f}->{c * 1e3:.2f}"
                                                     for a, b, c in zip(clipped_eigenvalues(rho_stop)[1:], predicted[1:], observed[1:]))
          + " | " + " ".join(f"{ratio:.3f}" for ratio in ratios) + f"  (1 - p = {1 - p:.3f})")
ratios_all = np.array(ratios_all)
print(f"p: median {np.median(fitted_p):+.4f}, range {min(fitted_p):+.4f} to {max(fitted_p):+.4f}; "
      f"non-unital ratio: median {np.median(ratios_all):.3f}, median of (ratio - (1 - p)) {np.median(ratios_all - (1 - np.array(fitted_p))[:, None]):+.3f}")
print("non-unital norm per gate at the T3 stop, realization 0:", " ".join(f"{value:.4f}" for value in
                                                                         non_unital_norms(np.load('data/state_collapse/spam_polish_2q_fz1_p30_r0.npz')['main_kraus'])))
