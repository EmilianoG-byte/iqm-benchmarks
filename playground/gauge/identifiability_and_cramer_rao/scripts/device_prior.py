"""Rough prior gate set from device calibration numbers, for the real-device test of TRANSFERABILITY.md.

The prior matches only the *scale* of the noise of every operator (gates, state, POVM), not its structure: the noise is
the random-channel generator of all earlier simulations (`get_random_noisy_kraus_tensors_for_gate_set`), and one noise
strength per operator is tuned by bisection so that the operator's infidelity equals a target derived from the
calibration data. TRANSFERABILITY.md Section 2 argues that the design depends on the noise scale per gate and not on
the noise itself; this module builds the prior that tests exactly that claim.

Terms. RB: randomized benchmarking. PTM: Pauli transfer matrix, R[i, j] = tr(P_i G(P_j)) / d. POVM: positive
operator-valued measure (the measurement model). SPAM: state preparation and measurement. 1Q / 2Q: one / two qubits.

Calibration inputs (the minimal set; per physical qubit q, per qubit pair for CZ):
- prx_gate_error r_prx,q: 1 - average gate fidelity of the prx gate from RB;
- cz_gate_error r_cz: 1 - average gate fidelity of the CZ gate (2Q only);
- assignment_error e_q: average probability of reading the wrong bit, of the measure implementation the circuits use;
- initialization_error eps_q: probability that the qubit is not in |0> after initialization.

Target infidelities [Derived here]:
- Average and process infidelity. With F_e the entanglement (process) fidelity and F_avg the average gate fidelity,
  F_avg = (d F_e + 1) / (d + 1) [Horodecki, Horodecki, Horodecki, PRA 60, 1888 (1999); Nielsen, Phys. Lett. A 303,
  249 (2002); from memory, to be checked], so r_avg = 1 - F_avg = d / (d + 1) * (1 - F_e) = d / (d + 1) * r_proc.
- Embedding. For a trace-preserving channel with PTM R, F_e = tr(R) / D^2. Since tr(R_A (x) R_B) = tr(R_A) tr(R_B),
  F_e is multiplicative under tensor products, and a channel tensored with the identity keeps its F_e. A channel on a
  local system of dimension d_loc embedded in dimension D therefore has
      r_avg,D = D / (D + 1) * r_proc = D / (D + 1) * (d_loc + 1) / d_loc * r_avg,loc     (`embedded_average_infidelity`).
  1Q channel in 2Q: (4 / 5)(3 / 2) = 6 / 5. 1Q channel in 4Q: (16 / 17)(3 / 2) = 24 / 17. CZ in 4Q: (16 / 17)(5 / 4) = 20 / 17.
- For small errors on several factors, 1 - F_e(A (x) B) = 1 - F_e(A) F_e(B) ~ r_proc,A + r_proc,B (first order).
- 1Q gate set 1QXYI (Idle, Rx, Ry): every gate gets r_prx. The Idle is a zero-amplitude prx slot of the same duration
  (RGate(1e-9, 0)), so its error is at most r_prx; using r_prx keeps the prior at the noisy end.
- 2Q gate set 2QXYICZ (Idle, Rx q0, Rx q1, Ry q0, Ry q1, CZ): the one-qubit gates and the Idle get
  (6 / 5) (r_prx,q0 + r_prx,q1), counting the spectator qubit, which idles during a prx slot (error at most its r_prx);
  CZ gets r_cz.
- 4Q gate set 4QXYCZ (`create_4q_gst_config`: Rx(pi/2) on q0..q3, Ry(pi/2) on q0..q3, CZ-CZ on (q0, q1) and (q2, q3)):
  each of the 8 one-qubit slots gets (24 / 17) sum_q r_prx,q (the three spectators idle for one prx duration, error at
  most their r_prx); CZ-CZ gets (20 / 17) (r_cz,(q0,q1) + r_cz,(q2,q3)).
- State: 1 - <0..0|rho|0..0> = 1 - prod_q (1 - eps_q) (independent initialization errors).
- POVM: mean over basis states i of 1 - tr(E_i |i><i|) = 1 - prod_q (1 - e_q) (independent symmetric readout errors).

Infidelity of a noisy gate G with target unitary U, used by the bisection: F_e = tr(R_U^T R_G) / d^2 with the PTMs of
`ptm_design.pauli_transfer_matrices` (normalized so that R_U is orthogonal; then F_e = 1 for G = U), and r_avg from
the formula above.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import brentq

jax.config.update("jax_enable_x64", True)

import ptm_design as pdz
from mGST.simulate import apply_noisy_kraus_tensors_to_target_gate_set, get_random_noisy_kraus_tensors_for_gate_set
from mGST.utility_functions_comparisons import get_compressed_rep_from_mgst_output, get_target_operators_gate_set_name

RESONANCE_CALIBRATION_URL = "https://api.resonance.meetiqm.com/quantum-computers/v1/{backend_name}/calibrations"
GATE_SET_NUM_QUBITS = {"1QXYI": 1, "2QXYICZ": 2, "4QXYCZ": 4}
# Kind of every gate, in gate-set order: "slot" = a one-qubit gate (or the Idle) with the other qubits idling for one prx
# duration; "cz_layer" = CZ gates on all pairs of GATE_SET_CZ_PAIRS at once.
GATE_SET_GATE_KINDS = {"1QXYI": ["slot"] * 3, "2QXYICZ": ["slot"] * 5 + ["cz_layer"], "4QXYCZ": ["slot"] * 8 + ["cz_layer"]}
# Logical qubit pairs of the CZ layer (logical qubit 0 = left tensor factor).
GATE_SET_CZ_PAIRS = {"1QXYI": [], "2QXYICZ": [(0, 1)], "4QXYCZ": [(0, 1), (2, 3)]}


# ---------------------------------------------------------------- calibration snapshot

def fetch_resonance_calibration(backend_name, output_path):
    """Download the latest calibration metrics of an IQM Resonance backend and save the raw JSON.

    Uses the REST endpoint of `iqm.benchmarks.utils.extract_fidelities` with the token in the environment variable
    IQM_TOKEN. The raw response is saved unchanged (plus the download time), so that the mapping of metric names to the
    snapshot fields can be checked by hand. Returns the parsed JSON.
    """
    import requests

    token = os.environ.get("IQM_TOKEN")
    if not token:
        raise RuntimeError("Set the environment variable IQM_TOKEN to fetch calibration data.")
    url = RESONANCE_CALIBRATION_URL.format(backend_name=backend_name)
    response = requests.get(url, headers={"Accept": "application/json", "Authorization": f"Bearer {token}"}, timeout=60)
    response.raise_for_status()
    raw_calibration = response.json()
    raw_calibration["_downloaded_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    Path(output_path).write_text(json.dumps(raw_calibration, indent=1))
    return raw_calibration


def list_resonance_metrics(raw_calibration):
    """Per metric key of a raw Resonance calibration response: the number of entries and one example entry.

    Use it to find the keys of the four snapshot fields (the dashboard names differ from the API keys)."""
    summary = {}
    for calibration in raw_calibration["calibrations"]:
        for metric in calibration["metrics"]:
            entries = metric["metrics"]
            summary[metric["key"]] = {"entries": len(entries), "example": entries[0] if entries else None}
    return summary


def snapshot_from_resonance(raw_calibration, metric_keys, qubits, backend_name="garnet", pairs=None):
    """Calibration snapshot (the format of `load_calibration_snapshot`) from a raw Resonance response.

    Args:
        raw_calibration: the JSON of `fetch_resonance_calibration`.
        metric_keys: dict from snapshot field to (API metric key, "error" or "fidelity"), e.g.
            {"prx_gate_error": ("fidelity_1qb_gates_averaged", "fidelity"), ...}; "fidelity" values are converted to
            errors as 1 - value. Fields: prx_gate_error, assignment_error, initialization_error, cz_gate_error.
        qubits: physical qubit names, e.g. ["QB5"] or ["QB5", "QB6"] (left tensor factor first).
        backend_name: stored in the snapshot.
        pairs: physical qubit pairs whose CZ error is stored, e.g. [("QB1", "QB2"), ("QB4", "QB5")]. Default: the one
            pair of a two-qubit snapshot, none otherwise. Each pair is looked up in both orders and stored as "QBa-QBb"
            in the order given.
    """
    values_by_key = {}
    for calibration in raw_calibration["calibrations"]:
        for metric in calibration["metrics"]:
            for entry in metric["metrics"]:
                locus = entry.get("component") or "-".join(entry.get("locus", []))
                values_by_key.setdefault(metric["key"], {})[locus] = float(entry["value"])

    def lookup(field, locus):
        api_key, kind = metric_keys[field]
        values = values_by_key.get(api_key, {})
        if locus not in values:
            raise KeyError(f"metric {api_key} has no entry for {locus}; available: {sorted(values)[:10]}...")
        return 1.0 - values[locus] if kind == "fidelity" else values[locus]

    snapshot = {"backend": backend_name, "source": "resonance REST", "downloaded_at": raw_calibration.get("_downloaded_at"),
                "metric_keys": metric_keys, "qubits": {}, "pairs": {}}
    for qubit in qubits:
        snapshot["qubits"][qubit] = {field: lookup(field, qubit) for field in ("prx_gate_error", "assignment_error", "initialization_error")}
    if pairs is None:
        pairs = [(qubits[0], qubits[1])] if len(qubits) == 2 else []
    for first_qubit, second_qubit in pairs:
        pair_forward, pair_backward = f"{first_qubit}-{second_qubit}", f"{second_qubit}-{first_qubit}"
        try:
            cz_error = lookup("cz_gate_error", pair_forward)
        except KeyError:
            cz_error = lookup("cz_gate_error", pair_backward)
        snapshot["pairs"][pair_forward] = {"cz_gate_error": cz_error}
    return snapshot


def load_calibration_snapshot(path):
    """Load a calibration snapshot JSON:
    {"backend": "garnet", "source": "...", "qubits": {"QB5": {"prx_gate_error": ..., "assignment_error": ...,
     "initialization_error": ...}, ...}, "pairs": {"QB5-QB6": {"cz_gate_error": ...}}}.
    A hand-written file with these fields is the fallback when the API keys are unclear."""
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------- target infidelities

def embedded_average_infidelity(local_average_infidelity, local_dimension, total_dimension):
    """Average gate infidelity of a channel on a local system of dimension d_loc, tensored with the identity on the
    rest of a system of dimension D (derivation in the module docstring):

        r_avg,D = D / (D + 1) * (d_loc + 1) / d_loc * r_avg,loc.

    Args:
        local_average_infidelity: r_avg,loc of the channel on its own system.
        local_dimension: d_loc (2 for a one-qubit gate, 4 for CZ).
        total_dimension: D (2 ** number of qubits of the gate set).
    """
    return total_dimension / (total_dimension + 1) * (local_dimension + 1) / local_dimension * local_average_infidelity


def target_infidelities(snapshot, qubits, gate_set_name):
    """Target infidelity of every operator, from the calibration numbers (derivation in the module docstring).

    One-qubit slots get the sum over all qubits of their embedded prx error (the spectators idle for one prx duration,
    error at most their prx error); the CZ layer gets the sum over its pairs of the embedded CZ error. At 1Q and 2Q this
    reproduces r_prx, (6 / 5)(r_prx,0 + r_prx,1) and r_cz.

    Args:
        snapshot: calibration snapshot.
        qubits: physical qubit names in the order of the gate set's logical qubits (qubit 0 = left tensor factor).
        gate_set_name: "1QXYI", "2QXYICZ" or "4QXYCZ".

    Returns:
        dict with "gates" (average gate infidelity per gate, in gate-set order), "state" (1 - <0..0|rho|0..0>) and
        "povm" (mean wrong-outcome probability over the basis states).
    """
    if GATE_SET_NUM_QUBITS[gate_set_name] != len(qubits):
        raise ValueError(f"{gate_set_name} needs {GATE_SET_NUM_QUBITS[gate_set_name]} qubits, got {qubits}")
    per_qubit = [snapshot["qubits"][q] for q in qubits]
    prx_errors = [entry["prx_gate_error"] for entry in per_qubit]
    state_infidelity = 1.0 - np.prod([1.0 - entry["initialization_error"] for entry in per_qubit])
    povm_infidelity = 1.0 - np.prod([1.0 - entry["assignment_error"] for entry in per_qubit])
    total_dimension = 2 ** len(qubits)
    one_qubit_slot = sum(embedded_average_infidelity(error, 2, total_dimension) for error in prx_errors)
    cz_layer = 0.0
    for first, second in GATE_SET_CZ_PAIRS[gate_set_name]:
        pairs = snapshot["pairs"]
        pair_entry = pairs.get(f"{qubits[first]}-{qubits[second]}") or pairs.get(f"{qubits[second]}-{qubits[first]}")
        if pair_entry is None:
            raise KeyError(f"no CZ error for the pair {qubits[first]}-{qubits[second]} in the snapshot")
        cz_layer += embedded_average_infidelity(pair_entry["cz_gate_error"], 4, total_dimension)
    gate_infidelities = [one_qubit_slot if kind == "slot" else cz_layer for kind in GATE_SET_GATE_KINDS[gate_set_name]]
    return {"gates": np.array(gate_infidelities, dtype=float), "state": float(state_infidelity), "povm": float(povm_infidelity)}


# ---------------------------------------------------------------- infidelities of a gate set

def average_gate_infidelities(kraus, target_kraus):
    """1 - F_avg of every gate of `kraus` (num_gates, rank, d, d) with respect to the unitary targets `target_kraus`
    (num_gates, 1, d, d), via F_e = tr(R_U^T R_G) / d^2 and F_avg = (d F_e + 1) / (d + 1)."""
    dim = kraus.shape[-1]
    noisy_ptms = np.asarray(pdz.pauli_transfer_matrices(jnp.asarray(kraus)))
    target_ptms = np.asarray(pdz.pauli_transfer_matrices(jnp.asarray(target_kraus)))
    process_fidelities = np.einsum("gij,gij->g", target_ptms, noisy_ptms) / dim ** 2
    return dim / (dim + 1) * (1.0 - process_fidelities)


def state_infidelity(state_psd):
    """1 - <0..0|rho|0..0> for rho = B B^dagger, B of shape (d, state_rank)."""
    rho = np.asarray(state_psd) @ np.asarray(state_psd).conj().T
    return float(1.0 - np.real(rho[0, 0]))


def povm_infidelity(povm_psd):
    """Mean over basis states i of 1 - <i|E_i|i>, with E_i = sum_r A_ir^dagger A_ir and A of shape (num_povm, rank, d)."""
    povm_psd = np.asarray(povm_psd)
    effects = np.einsum("irb,irc->ibc", povm_psd.conj(), povm_psd)
    return float(1.0 - np.mean(np.real(np.einsum("iii->i", effects))))


# ---------------------------------------------------------------- the rough prior

def target_gate_set(gate_set_name):
    """Target operators {"kraus": (num_gates, 1, d, d), "povm": (d, d^2), "state": (d^2,)} of a gate set.

    1QXYI and 2QXYICZ come from `get_target_operators_gate_set_name` (the benchmark's GSTConfiguration). 4QXYCZ is not a
    GSTConfiguration gate set; it is built as in script 27: the circuits of `create_4q_gst_config` (Rx(pi/2) q0..q3,
    Ry(pi/2) q0..q3, CZ-CZ on (q0, q1) and (q2, q3)) and the computational-basis state and POVM.
    """
    if gate_set_name != "4QXYCZ":
        target, _ = get_target_operators_gate_set_name(gate_set_name=gate_set_name)
        return {key: np.asarray(value) for key, value in target.items()}
    import warnings
    from mGST.utility_functions_comparisons import (create_4q_gst_config, generate_target_povm, generate_target_state,
                                                    target_kraus_tensor_from_configuration)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        configuration = create_4q_gst_config(kraus_rank=1, num_gate_sequences=100, shots=100)
        target_kraus, _ = target_kraus_tensor_from_configuration(configuration, backend="iqmfakeapollo")
    return {"kraus": np.asarray(target_kraus), "povm": np.asarray(generate_target_povm(16)), "state": np.asarray(generate_target_state(16))}


def _assemble_gate_set(target, gate_noise_strengths, state_noise_strength, povm_noise_strength, kraus_rank, noise_seed,
                       state_rank=None, povm_rank=None):
    """Target followed by random noise of Kraus rank `kraus_rank`, one strength per gate and for state and POVM.

    Gate g uses the g-th noise tensor of `get_random_noisy_kraus_tensors_for_gate_set` at strength s_g, the state and
    the POVM the "state" / "povm" noise at their strengths, all with the same seed, so the noise structure is fixed by
    the seed and only its size changes. Returns (kraus, povm, state) in the compressed mGST format with the given state
    and POVM ranks (default d). A rank of at least `kraus_rank` loses nothing: a pure state or a projector passed through
    a channel of Kraus rank r has rank at most r."""
    num_gates, dim = target["kraus"].shape[0], target["kraus"].shape[-1]
    noise_for = lambda strength: get_random_noisy_kraus_tensors_for_gate_set(num_gates=num_gates, dim=dim, rank_kraus=kraus_rank,
                                                                             noise_strength=float(strength), seed=noise_seed)
    gate_noise = np.stack([np.asarray(noise_for(strength)["kraus"])[gate] for gate, strength in enumerate(gate_noise_strengths)])
    noise = {"kraus": gate_noise, "state": np.asarray(noise_for(state_noise_strength)["state"]),
             "povm": np.asarray(noise_for(povm_noise_strength)["povm"])}
    superops = apply_noisy_kraus_tensors_to_target_gate_set(kraus_tensors_noisy=noise, target_gate_set=target, is_target_vectorized=True)
    kraus, povm, state = get_compressed_rep_from_mgst_output(*superops.values(), kraus_rank=kraus_rank,
                                                             state_rank=state_rank or dim, povm_rank=povm_rank or dim)
    return jnp.asarray(kraus), jnp.asarray(povm), jnp.asarray(state)


def product_spam_from_calibration(snapshot, qubits, scale=1.0):
    """State and POVM of independent per-qubit preparation and readout errors: full rank, outside a rank-4 model.

    Used as a model-violating truth (FOUR_QUBIT_DEVICE.md 7.9), not as a design prior. Only calibration numbers enter
    (no T1/T2 model): with eps_q = scale x initialization_error and e_q = scale x assignment_error of qubit q,
        rho = (x)_q diag(1 - eps_q, eps_q),
        E_o = (x)_q M_q(o_q),  M_q(0) = diag(1 - e_q, e_q),  M_q(1) = diag(e_q, 1 - e_q)   (symmetric readout error),
    with qubit 0 the left tensor factor (most significant bit of the basis index), as in the target gate set. The
    effects sum to the identity because each M_q(0) + M_q(1) = 1. The infidelities are 1 - prod_q (1 - eps_q) and
    1 - prod_q (1 - e_q), the target formulas of the module docstring applied per qubit.

    Rank [Derived here]. rho and every E_o are diagonal with all 2^n entries positive, so they have full rank 2^n. To
    first order in the errors the eigenvalues of E_0..0 are prod_q (1 - e_q) and the n values e_q prod_{p != q}(1 - e_p);
    a rank-r model with r <= n keeps r of these n + 1 and drops at least the smallest first-order one.

    Args:
        snapshot: calibration snapshot (`load_calibration_snapshot`).
        qubits: physical qubit names in the order of the gate set's logical qubits.
        scale: factor on every per-qubit error (2 = the high prior).

    Returns:
        (povm, state) in the compressed format: povm of shape (2^n, 2^n, 2^n) with E_o = A_o^dagger A_o and A_o =
        diag(sqrt(diagonal of E_o)); state of shape (2^n, 2^n) with rho = B B^dagger and B = diag(sqrt(diagonal of rho)).
    """
    num_qubits = len(qubits)
    dim = 2 ** num_qubits
    preparation_errors = [scale * snapshot["qubits"][q]["initialization_error"] for q in qubits]
    readout_errors = [scale * snapshot["qubits"][q]["assignment_error"] for q in qubits]
    bits = (np.arange(dim)[:, None] >> (num_qubits - 1 - np.arange(num_qubits))[None, :]) & 1    # bits[i, q], qubit 0 = MSB

    state_diagonal = np.prod(np.where(bits == 1, preparation_errors, 1.0 - np.array(preparation_errors)), axis=1)
    state_root = np.diag(np.sqrt(state_diagonal)).astype(complex)

    povm_roots = np.zeros((dim, dim, dim), dtype=complex)
    for outcome in range(dim):
        agrees = bits == bits[outcome][None, :]                                      # (basis state, qubit): read bit = true bit
        effect_diagonal = np.prod(np.where(agrees, 1.0 - np.array(readout_errors), readout_errors), axis=1)
        povm_roots[outcome] = np.diag(np.sqrt(effect_diagonal))
    return jnp.asarray(povm_roots), jnp.asarray(state_root)


def _solve_strength(infidelity_of_strength, target_infidelity, upper_strength=2.0):
    """Noise strength s with infidelity(s) = target, by Brent's method on [0, upper_strength]. Checks on a grid that
    the infidelity increases with s below the solution (the bisection assumes it)."""
    if target_infidelity <= 0:
        return 0.0
    grid = np.linspace(0, upper_strength, 41)[1:]
    values = np.array([infidelity_of_strength(s) for s in grid])
    above = np.nonzero(values >= target_infidelity)[0]
    if len(above) == 0:
        raise ValueError(f"target infidelity {target_infidelity:.2e} not reached for strength <= {upper_strength}")
    bracket_upper = grid[above[0]]
    below = values[grid <= bracket_upper]
    if np.any(np.diff(below) <= 0):
        raise ValueError("infidelity is not increasing in the noise strength below the target; bisection is ill-posed")
    return float(brentq(lambda s: infidelity_of_strength(s) - target_infidelity, 0.0, bracket_upper, xtol=1e-10, rtol=1e-10))


def rough_prior_from_calibration(targets, gate_set_name, kraus_rank, noise_seed=7, scale=1.0, state_rank=None, povm_rank=None,
                                 max_noise_strength=2.0):
    """The rough prior: target gate set plus random noise whose size per operator matches scale x the target
    infidelities (see the module docstring).

    Args:
        targets: output of `target_infidelities`.
        gate_set_name: "1QXYI", "2QXYICZ" or "4QXYCZ".
        kraus_rank: Kraus rank of the noise and of the model (2 at 1Q, 4 at 2Q and 4Q).
        noise_seed: seed of the noise structure (7 = the "prior" seed of the simulations).
        scale: factor on every target infidelity (1 = nominal, 2 = the high prior of the design).
        state_rank, povm_rank: ranks of the state and the POVM effects (default d; 4 at 4Q).
        max_noise_strength: upper end of the search interval of every noise strength.

    Returns:
        (gate_set, report): gate_set = (kraus, povm, state); report = dict with the noise strengths, the requested and
        achieved infidelities and the Choi eigenvalue table (1 - mu_1 per gate).
    """
    target = target_gate_set(gate_set_name)
    num_gates, dim = target["kraus"].shape[0], target["kraus"].shape[-1]
    state_rank, povm_rank = state_rank or dim, povm_rank or dim
    assemble = lambda gates, state_strength, povm_strength: _assemble_gate_set(target, gates, state_strength, povm_strength, kraus_rank,
                                                                                noise_seed, state_rank, povm_rank)
    requested = {"gates": scale * targets["gates"], "state": scale * targets["state"], "povm": scale * targets["povm"]}

    def gate_infidelity(gate, strength):
        strengths = np.zeros(num_gates)
        strengths[gate] = strength
        kraus, _, _ = assemble(strengths, 0.0, 0.0)
        return average_gate_infidelities(kraus, target["kraus"])[gate]

    def spam_infidelity(which, strength):
        state_strength, povm_strength = (strength, 0.0) if which == "state" else (0.0, strength)
        _, povm, state = assemble(np.zeros(num_gates), state_strength, povm_strength)
        return state_infidelity(state) if which == "state" else povm_infidelity(povm)

    gate_strengths = np.array([_solve_strength(lambda s, g=gate: gate_infidelity(g, s), requested["gates"][gate], max_noise_strength)
                               for gate in range(num_gates)])
    state_strength = _solve_strength(lambda s: spam_infidelity("state", s), requested["state"], max_noise_strength)
    povm_strength = _solve_strength(lambda s: spam_infidelity("povm", s), requested["povm"], max_noise_strength)
    kraus, povm, state = assemble(gate_strengths, state_strength, povm_strength)
    choi = np.asarray(pdz.choi_eigenvalues(kraus))
    report = {"gate_set_name": gate_set_name, "kraus_rank": kraus_rank, "state_rank": state_rank, "povm_rank": povm_rank,
              "noise_seed": noise_seed, "scale": scale,
              "gate_noise_strengths": gate_strengths.tolist(), "state_noise_strength": state_strength, "povm_noise_strength": povm_strength,
              "requested_gate_infidelities": requested["gates"].tolist(), "achieved_gate_infidelities": average_gate_infidelities(kraus, target["kraus"]).tolist(),
              "requested_state_infidelity": requested["state"], "achieved_state_infidelity": state_infidelity(state),
              "requested_povm_infidelity": requested["povm"], "achieved_povm_infidelity": povm_infidelity(povm),
              "incoherent_weight_per_gate": (1.0 - choi[:, 0]).tolist()}
    return (kraus, povm, state), report


def self_check(four_qubits=False):
    """Self-checks with typical numbers (no device access).

    Always: the embedding rule of `embedded_average_infidelity` against depolarizing channels embedded by tensor product
    (1Q in 2Q: 6/5; 1Q in 4Q: 24/17; 2Q in 4Q: 20/17), and the bisection of the 1Q and 2Q priors hitting their targets.
    With `four_qubits`: the 4QXYCZ prior at scales 1, 2 and 4 with state and POVM rank 4 (about 10 minutes per scale on
    a laptop), which also checks that the strength search reaches POVM targets of 15-30%.
    """
    from mGST.simulate import depolarizing_kraus_operators

    depolarizing_strength = 0.01
    for local_qubits, total_qubits, expected in [(1, 2, 6 / 5), (1, 4, 24 / 17), (2, 4, 20 / 17)]:
        local_dimension, total_dimension = 2 ** local_qubits, 2 ** total_qubits
        local_channel = np.asarray(depolarizing_kraus_operators(depolarizing_strength, local_qubits))
        embedded = np.stack([np.kron(kraus_operator, np.eye(total_dimension // local_dimension)) for kraus_operator in local_channel])[None]
        local_infidelity = average_gate_infidelities(local_channel[None], np.eye(local_dimension)[None, None])[0]
        embedded_infidelity = average_gate_infidelities(embedded, np.eye(total_dimension)[None, None])[0]
        rule = embedded_average_infidelity(local_infidelity, local_dimension, total_dimension)
        print(f"{local_qubits}Q channel in {total_qubits}Q: r_avg ratio {embedded_infidelity / local_infidelity:.6f} "
              f"(expected {expected:.6f}); rule vs direct {rule / embedded_infidelity - 1:+.1e}")
        assert abs(embedded_infidelity / local_infidelity - expected) < 1e-6 and abs(rule / embedded_infidelity - 1) < 1e-6

    example = {"backend": "example", "qubits": {"QB1": {"prx_gate_error": 1e-3, "assignment_error": 2e-2, "initialization_error": 1e-2},
                                                "QB2": {"prx_gate_error": 1.5e-3, "assignment_error": 3e-2, "initialization_error": 1.5e-2},
                                                "QB4": {"prx_gate_error": 8e-4, "assignment_error": 1e-2, "initialization_error": 5e-3},
                                                "QB5": {"prx_gate_error": 5e-4, "assignment_error": 4e-2, "initialization_error": 7e-3}},
               "pairs": {"QB1-QB2": {"cz_gate_error": 6e-3}, "QB4-QB5": {"cz_gate_error": 5e-3}}}
    cases = [("1QXYI", ["QB1"], 2, None, [1.0]), ("2QXYICZ", ["QB1", "QB2"], 4, None, [1.0])]
    if four_qubits:
        cases.append(("4QXYCZ", ["QB1", "QB2", "QB4", "QB5"], 4, 4, [1.0, 2.0, 4.0]))
    for name, qubits, rank, spam_rank, scales in cases:
        targets = target_infidelities(example, qubits, name)
        for scale in scales:
            t0 = time.time()
            _, report = rough_prior_from_calibration(targets, name, kraus_rank=rank, scale=scale, state_rank=spam_rank, povm_rank=spam_rank)
            achieved = np.array(report["achieved_gate_infidelities"] + [report["achieved_state_infidelity"], report["achieved_povm_infidelity"]])
            requested = np.array(report["requested_gate_infidelities"] + [report["requested_state_infidelity"], report["requested_povm_infidelity"]])
            print(f"{name} x{scale:g}: strengths {np.round(report['gate_noise_strengths'], 4)}, state {report['state_noise_strength']:.4f}, "
                  f"povm {report['povm_noise_strength']:.4f}; max relative miss {np.abs(achieved / requested - 1).max():.1e}; "
                  f"1 - mu_1 {np.round(report['incoherent_weight_per_gate'], 5)}; {time.time() - t0:.0f}s", flush=True)
            assert np.abs(achieved / requested - 1).max() < 1e-2
    print("passed")


def main():
    """Command line: `selfcheck` (default), `fetch` (raw Resonance metrics + key summary) and `snapshot` (raw -> snapshot)."""
    import argparse

    parser = argparse.ArgumentParser(description="Calibration snapshot and rough-prior tools for the real-device test.")
    sub = parser.add_subparsers(dest="command")
    selfcheck = sub.add_parser("selfcheck")
    selfcheck.add_argument("--four-qubits", action="store_true", help="also build the 4QXYCZ prior at scales 1, 2, 4 (slow)")
    fetch = sub.add_parser("fetch", help="download the raw calibration metrics (needs IQM_TOKEN) and list the metric keys")
    fetch.add_argument("--backend", default="garnet")
    fetch.add_argument("--out", type=Path, required=True, help="raw JSON output path")
    snap = sub.add_parser("snapshot", help="build a calibration snapshot from a raw response")
    snap.add_argument("--raw", type=Path, required=True)
    snap.add_argument("--qubits", nargs="+", required=True)
    snap.add_argument("--pairs", nargs="*", default=None, help="CZ pairs as QBa-QBb (default: the pair of a two-qubit snapshot)")
    snap.add_argument("--keys", type=Path, required=True,
                      help='JSON {"prx_gate_error": ["<api key>", "error"|"fidelity"], "assignment_error": [...], '
                           '"initialization_error": [...], "cz_gate_error": [...]}')
    snap.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command in (None, "selfcheck"):
        self_check(four_qubits=getattr(args, "four_qubits", False))
    elif args.command == "fetch":
        raw = fetch_resonance_calibration(args.backend, args.out)
        for key, info in sorted(list_resonance_metrics(raw).items()):
            print(f"{key:45s} {info['entries']:4d} entries, e.g. {info['example']}")
    else:
        metric_keys = {field: tuple(value) for field, value in json.loads(args.keys.read_text()).items()}
        pairs = None if args.pairs is None else [tuple(pair.split("-")) for pair in args.pairs]
        snapshot = snapshot_from_resonance(json.loads(args.raw.read_text()), metric_keys, args.qubits, pairs=pairs)
        args.out.write_text(json.dumps(snapshot, indent=1))
        print(json.dumps(snapshot, indent=1))


if __name__ == "__main__":
    main()
