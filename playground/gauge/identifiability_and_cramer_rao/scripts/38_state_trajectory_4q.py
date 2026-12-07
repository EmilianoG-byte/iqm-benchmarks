"""How do the eigenvalues of the estimated state evolve during the four-qubit (4Q) rehearsal fit, for two initial points?

Run from playground/gauge/identifiability_and_cramer_rao. Data: rehearsal dataset 0 (the frequencies saved in
fits/d0_T3.npz; truth = the x2 prior, model ranks 4/4/4), design N = 2300, L_max = 40, m = 430. Fit: `device_fit.fit`
with the T3 settings, but only --num-outer outer iterations (default 2), since the 2Q runs (script 37) show
the collapse happens in the first state block. This is a 4Q fit (about 10 min per outer iteration on 2 cores, about
3 GB): run it on Baldur, or ask before running it on a laptop.

Initial points (argument --start):
- perturbed_target: the start of every rehearsal and device fit (`device_fit.perturbed_target`, seed 42); state
  eigenvalues 0.998, 1.1e-3, 6.4e-4, 3.9e-4.
- truth: the truth itself (the oracle start of the 2Q runs).

Recorded, as in script 37: for every state block the Kraus operators and POVM in force and every
accepted state of the inner trust-region iterations; for each, the state eigenvalues, the slopes
s_k = <v_k|G|v_k> - tr(G rho) of mixing in eigenvector v_k (k = 2..4), and the most negative slope over all directions
orthogonal to the dominant eigenvector (G: Hermitian gradient of the deviance with respect to rho).

Output: data/state_collapse/state_trajectory_4q_<start>.npz and a printed table.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import sys
sys.path.insert(0, "scripts")

jax.config.update("jax_enable_x64", True)
import device_fit
import device_prior
import ptm_design
from mGST import trust_region

OUTPUT = Path("data/state_collapse")
REHEARSAL = Path("data/rehearsal_4q/2026-12-03_provisional")

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--start", choices=["perturbed_target", "truth"], required=True)
parser.add_argument("--num-outer", type=int, default=2)
args = parser.parse_args()

specification = importlib.util.spec_from_file_location("rehearsal", "scripts/35_rehearsal_4q.py")
rehearsal = importlib.util.module_from_spec(specification)
specification.loader.exec_module(rehearsal)

settings = json.loads((REHEARSAL / "run.json").read_text())
selection = settings["selection"]
num_shots = selection["m_run"]
target = device_prior.target_gate_set(settings["gate_set"])
truth = rehearsal.load_operators(REHEARSAL / "priors" / "x2.npz")
sequences = rehearsal.design_sequences_dict(target["kraus"].shape[0], selection["N"], selection["L_max"], settings["design_seed"])
frequencies = np.asarray(np.load(REHEARSAL / "fits" / "d0_T3.npz")["frequencies"])      # (num_outcomes, num_circuits)

if args.start == "perturbed_target":
    initial_point = device_fit.perturbed_target(target, settings["kraus_rank"], settings["state_rank"], settings["povm_rank"])
else:
    initial_point = {"kraus": jnp.asarray(truth[0]), "povm": jnp.asarray(truth[1]), "state": jnp.asarray(truth[2])}

state_blocks = []
original_single_operator = trust_region._optimize_single_operator
original_trust_region = trust_region.run_trust_region_optimization


def recording_single_operator(*positional, **keywords):
    """Remember the Kraus operators and POVM in force while a state block runs."""
    if keywords.get("operator_type") == "state":
        state_blocks.append({"kraus": np.asarray(keywords["kraus_tensor"]), "povm": np.asarray(keywords["povm_psd"]), "states": []})
    return original_single_operator(*positional, **keywords)


def recording_trust_region(*positional, **keywords):
    """Store all accepted points of a state block's inner trust-region iterations."""
    result = original_trust_region(*positional, **keywords)
    if keywords.get("operator_type") == "state":
        state_blocks[-1]["states"] = [np.asarray(x) for x in result[1]]
    return result


# device_fit.fit wraps trust_region._optimize_single_operator itself (its trajectory recorder); ours sits underneath,
# because the recorder looks the function up when the fit starts.
trust_region._optimize_single_operator = recording_single_operator
trust_region.run_trust_region_optimization = recording_trust_region
# freeze_outer=0: the fit as in the rehearsal of checkpoint 2, whose collapse this script traces (STATE_COLLAPSE 4)
estimate, record = device_fit.fit(frequencies, sequences, num_shots, initial_point, target, truth, settings="T3", num_outer=args.num_outer,
                                  freeze_outer=0)

gate_rows = jnp.asarray(ptm_design.pad_sequences(sequences["gate_indices"]))
frequencies_by_circuit = jnp.asarray(frequencies.T)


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
    return 2 * num_shots * jnp.sum(jnp.where(positive, frequencies_by_circuit * jnp.log(safe_frequencies / probabilities), 0.0))


deviance_and_gradient = jax.jit(jax.value_and_grad(lambda kraus, povm, x, y: deviance_of_rho(kraus, povm, x + 1j * y), argnums=(2, 3)))


def eigenvalues_and_slopes(kraus, povm, state_root):
    """Eigenvalues of rho (largest first), slopes s_k for every eigenvector plus the most negative slope over the
    complement of the dominant eigenvector, and D."""
    rho = state_root @ state_root.conj().T
    deviance_value, (gx, gy) = deviance_and_gradient(jnp.asarray(kraus), jnp.asarray(povm), jnp.real(jnp.asarray(rho)), jnp.imag(jnp.asarray(rho)))
    g = np.asarray(gx) + 1j * np.asarray(gy)
    hermitian_gradient = (g.conj().T + g) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(rho)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    trace_g_rho = np.real(np.trace(hermitian_gradient @ rho))
    slopes = np.real(np.einsum("ak,ab,bk->k", eigenvectors.conj(), hermitian_gradient, eigenvectors)) - trace_g_rho
    complement = eigenvectors[:, 1:]
    best_slope = np.linalg.eigvalsh(complement.conj().T @ hermitian_gradient @ complement).min() - trace_g_rho
    return eigenvalues, np.append(slopes, best_slope), float(deviance_value)


true_root = np.asarray(truth[2])
true_eigenvalues = np.sort(np.linalg.eigvalsh(true_root @ true_root.conj().T))[::-1]
print(f"start {args.start}; true state eigenvalues 2..4 {np.array2string(true_eigenvalues[1:4], precision=4)}")
print(f"slopes at the truth (true gates, POVM and state): {np.array2string(eigenvalues_and_slopes(truth[0], truth[1], true_root)[1][1:], precision=1)}")
print(f"{'outer':>5} {'step':>4} {'D':>10}   eigenvalues 2..4                      slopes s_2..s_4, most negative slope (dD/dt)")
rows = []
for outer, block in enumerate(state_blocks):
    for step, root in enumerate(block["states"]):
        eigenvalues, slopes, deviance_value = eigenvalues_and_slopes(block["kraus"], block["povm"], root)
        rows.append(np.concatenate([[outer, step, deviance_value], eigenvalues[:4], slopes[1:4], slopes[-1:]]))
        print(f"{outer:5d} {step:4d} {deviance_value:10.1f}   {np.array2string(eigenvalues[1:4], formatter={'float': lambda v: f'{v:10.3e}'})}"
              f"   {np.array2string(np.append(slopes[1:4], slopes[-1]), formatter={'float': lambda v: f'{v:9.1f}'})}", flush=True)
print("blocks:", [(entry["operator"], entry["outer_iteration"], round(entry["deviance"], 1), round(entry["seconds_since_start"])) for entry in record["trajectory"]])
np.savez(OUTPUT / f"state_trajectory_4q_{args.start}.npz", rows=np.array(rows),
         columns=np.array(["outer", "step", "deviance", "eig0", "eig1", "eig2", "eig3", "slope1", "slope2", "slope3", "best_slope"]),
         block_operator=np.array([entry["operator"] for entry in record["trajectory"]]),
         block_deviance=np.array([entry["deviance"] for entry in record["trajectory"]]),
         final_state=np.asarray(estimate[2]), initial_state=np.asarray(initial_point["state"]), true_eigenvalues=true_eigenvalues)
