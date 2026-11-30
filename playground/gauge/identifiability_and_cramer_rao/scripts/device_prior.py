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
- A 1Q channel embedded in 2Q (identity on the other qubit) has the same F_e, so its 2Q average infidelity is
  (4 / 5) * r_proc = (4 / 5) * (3 / 2) * r_avg,1Q = (6 / 5) * r_avg,1Q.
- For small errors on both qubits, 1 - F_e(A (x) B) = 1 - F_e(A) F_e(B) ~ r_proc,A + r_proc,B (first order).
- 1Q gate set 1QXYI (Idle, Rx, Ry): every gate gets r_prx. The Idle is a zero-amplitude prx slot of the same duration
  (RGate(1e-9, 0)), so its error is at most r_prx; using r_prx keeps the prior at the noisy end.
- 2Q gate set 2QXYICZ (Idle, Rx q0, Rx q1, Ry q0, Ry q1, CZ): the one-qubit gates and the Idle get
  (6 / 5) (r_prx,q0 + r_prx,q1), counting the spectator qubit, which idles during a prx slot (error at most its r_prx);
  CZ gets r_cz.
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
GATE_SET_NUM_QUBITS = {"1QXYI": 1, "2QXYICZ": 2}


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


def snapshot_from_resonance(raw_calibration, metric_keys, qubits, backend_name="garnet"):
    """Calibration snapshot (the format of `load_calibration_snapshot`) from a raw Resonance response.

    Args:
        raw_calibration: the JSON of `fetch_resonance_calibration`.
        metric_keys: dict from snapshot field to (API metric key, "error" or "fidelity"), e.g.
            {"prx_gate_error": ("fidelity_1qb_gates_averaged", "fidelity"), ...}; "fidelity" values are converted to
            errors as 1 - value. Fields: prx_gate_error, assignment_error, initialization_error, cz_gate_error.
        qubits: physical qubit names, e.g. ["QB5"] or ["QB5", "QB6"] (left tensor factor first).
        backend_name: stored in the snapshot.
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
    if len(qubits) == 2:
        pair_forward, pair_backward = f"{qubits[0]}-{qubits[1]}", f"{qubits[1]}-{qubits[0]}"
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

def target_infidelities(snapshot, qubits, gate_set_name):
    """Target infidelity of every operator, from the calibration numbers (derivation in the module docstring).

    Args:
        snapshot: calibration snapshot.
        qubits: physical qubit names in the order of the gate set's logical qubits (qubit 0 = left tensor factor).
        gate_set_name: "1QXYI" or "2QXYICZ".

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
    if gate_set_name == "1QXYI":
        gate_infidelities = [prx_errors[0]] * 3                                   # Idle, Rx, Ry
    else:
        pairs = snapshot["pairs"]
        pair_entry = pairs.get(f"{qubits[0]}-{qubits[1]}") or pairs.get(f"{qubits[1]}-{qubits[0]}")
        one_qubit_slot = 6 / 5 * (prx_errors[0] + prx_errors[1])
        gate_infidelities = [one_qubit_slot] * 5 + [pair_entry["cz_gate_error"]]  # Idle, Rx q0, Rx q1, Ry q0, Ry q1, CZ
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

def _assemble_gate_set(target, gate_noise_strengths, state_noise_strength, povm_noise_strength, kraus_rank, noise_seed):
    """Target followed by random noise of Kraus rank `kraus_rank`, one strength per gate and for state and POVM.

    Gate g uses the g-th noise tensor of `get_random_noisy_kraus_tensors_for_gate_set` at strength s_g, the state and
    the POVM the "state" / "povm" noise at their strengths, all with the same seed, so the noise structure is fixed by
    the seed and only its size changes. Returns (kraus, povm, state) in the compressed mGST format with state and POVM
    rank d."""
    num_gates, dim = target["kraus"].shape[0], target["kraus"].shape[-1]
    noise_for = lambda strength: get_random_noisy_kraus_tensors_for_gate_set(num_gates=num_gates, dim=dim, rank_kraus=kraus_rank,
                                                                             noise_strength=float(strength), seed=noise_seed)
    gate_noise = np.stack([np.asarray(noise_for(strength)["kraus"])[gate] for gate, strength in enumerate(gate_noise_strengths)])
    noise = {"kraus": gate_noise, "state": np.asarray(noise_for(state_noise_strength)["state"]),
             "povm": np.asarray(noise_for(povm_noise_strength)["povm"])}
    superops = apply_noisy_kraus_tensors_to_target_gate_set(kraus_tensors_noisy=noise, target_gate_set=target, is_target_vectorized=True)
    kraus, povm, state = get_compressed_rep_from_mgst_output(*superops.values(), kraus_rank=kraus_rank, state_rank=dim, povm_rank=dim)
    return jnp.asarray(kraus), jnp.asarray(povm), jnp.asarray(state)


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


def rough_prior_from_calibration(targets, gate_set_name, kraus_rank, noise_seed=7, scale=1.0):
    """The rough prior: target gate set plus random noise whose size per operator matches scale x the target
    infidelities (see the module docstring).

    Args:
        targets: output of `target_infidelities`.
        gate_set_name: "1QXYI" or "2QXYICZ".
        kraus_rank: Kraus rank of the noise and of the model (2 at 1Q, 4 at 2Q: rank = d).
        noise_seed: seed of the noise structure (7 = the "prior" seed of the simulations).
        scale: factor on every target infidelity (1 = nominal, 2 = the high prior of the design).

    Returns:
        (gate_set, report): gate_set = (kraus, povm, state); report = dict with the noise strengths, the requested and
        achieved infidelities and the Choi eigenvalue table (1 - mu_1 per gate).
    """
    target, _ = get_target_operators_gate_set_name(gate_set_name=gate_set_name)
    target = {key: np.asarray(value) for key, value in target.items()}
    num_gates = target["kraus"].shape[0]
    requested = {"gates": scale * targets["gates"], "state": scale * targets["state"], "povm": scale * targets["povm"]}

    def gate_infidelity(gate, strength):
        strengths = np.zeros(num_gates)
        strengths[gate] = strength
        kraus, _, _ = _assemble_gate_set(target, strengths, 0.0, 0.0, kraus_rank, noise_seed)
        return average_gate_infidelities(kraus, target["kraus"])[gate]

    def spam_infidelity(which, strength):
        state_strength, povm_strength = (strength, 0.0) if which == "state" else (0.0, strength)
        _, povm, state = _assemble_gate_set(target, np.zeros(num_gates), state_strength, povm_strength, kraus_rank, noise_seed)
        return state_infidelity(state) if which == "state" else povm_infidelity(povm)

    gate_strengths = np.array([_solve_strength(lambda s, g=gate: gate_infidelity(g, s), requested["gates"][gate]) for gate in range(num_gates)])
    state_strength = _solve_strength(lambda s: spam_infidelity("state", s), requested["state"])
    povm_strength = _solve_strength(lambda s: spam_infidelity("povm", s), requested["povm"])
    kraus, povm, state = _assemble_gate_set(target, gate_strengths, state_strength, povm_strength, kraus_rank, noise_seed)
    choi = np.asarray(pdz.choi_eigenvalues(kraus))
    report = {"gate_set_name": gate_set_name, "kraus_rank": kraus_rank, "noise_seed": noise_seed, "scale": scale,
              "gate_noise_strengths": gate_strengths.tolist(), "state_noise_strength": state_strength, "povm_noise_strength": povm_strength,
              "requested_gate_infidelities": requested["gates"].tolist(), "achieved_gate_infidelities": average_gate_infidelities(kraus, target["kraus"]).tolist(),
              "requested_state_infidelity": requested["state"], "achieved_state_infidelity": state_infidelity(state),
              "requested_povm_infidelity": requested["povm"], "achieved_povm_infidelity": povm_infidelity(povm),
              "incoherent_weight_per_gate": (1.0 - choi[:, 0]).tolist()}
    return (kraus, povm, state), report


def self_check():
    """Self-checks with typical numbers (no device access): the 6/5 rule, and the bisection hitting its targets."""
    from mGST.simulate import depolarizing_kraus_operators

    depolarizing_strength = 0.01
    one_qubit = np.asarray(depolarizing_kraus_operators(depolarizing_strength, 1))
    embedded = np.stack([np.kron(k, np.eye(2)) for k in one_qubit])[None]
    r_1q = average_gate_infidelities(one_qubit[None], np.eye(2)[None, None])[0]
    r_2q = average_gate_infidelities(embedded, np.eye(4)[None, None])[0]
    print(f"embedded 1Q channel: r_avg,2Q / r_avg,1Q = {r_2q / r_1q:.6f} (expected 6/5 = 1.2)")
    assert abs(r_2q / r_1q - 1.2) < 1e-9

    example = {"backend": "example", "qubits": {"QB1": {"prx_gate_error": 1e-3, "assignment_error": 2e-2, "initialization_error": 1e-2},
                                                "QB2": {"prx_gate_error": 1.5e-3, "assignment_error": 3e-2, "initialization_error": 1.5e-2}},
               "pairs": {"QB1-QB2": {"cz_gate_error": 6e-3}}}
    for name, qubits, rank in [("1QXYI", ["QB1"], 2), ("2QXYICZ", ["QB1", "QB2"], 4)]:
        targets = target_infidelities(example, qubits, name)
        t0 = time.time()
        _, report = rough_prior_from_calibration(targets, name, kraus_rank=rank)
        achieved = np.array(report["achieved_gate_infidelities"] + [report["achieved_state_infidelity"], report["achieved_povm_infidelity"]])
        requested = np.array(report["requested_gate_infidelities"] + [report["requested_state_infidelity"], report["requested_povm_infidelity"]])
        print(f"{name}: strengths {np.round(report['gate_noise_strengths'], 4)}, state {report['state_noise_strength']:.4f}, "
              f"povm {report['povm_noise_strength']:.4f}; max relative miss {np.abs(achieved / requested - 1).max():.1e}; "
              f"1 - mu_1 {np.round(report['incoherent_weight_per_gate'], 5)}; {time.time() - t0:.0f}s")
        assert np.abs(achieved / requested - 1).max() < 1e-2
    print("passed")


def main():
    """Command line: `selfcheck` (default), `fetch` (raw Resonance metrics + key summary) and `snapshot` (raw -> snapshot)."""
    import argparse

    parser = argparse.ArgumentParser(description="Calibration snapshot and rough-prior tools for the real-device test.")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("selfcheck")
    fetch = sub.add_parser("fetch", help="download the raw calibration metrics (needs IQM_TOKEN) and list the metric keys")
    fetch.add_argument("--backend", default="garnet")
    fetch.add_argument("--out", type=Path, required=True, help="raw JSON output path")
    snap = sub.add_parser("snapshot", help="build a calibration snapshot from a raw response")
    snap.add_argument("--raw", type=Path, required=True)
    snap.add_argument("--qubits", nargs="+", required=True)
    snap.add_argument("--keys", type=Path, required=True,
                      help='JSON {"prx_gate_error": ["<api key>", "error"|"fidelity"], "assignment_error": [...], '
                           '"initialization_error": [...], "cz_gate_error": [...]}')
    snap.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command in (None, "selfcheck"):
        self_check()
    elif args.command == "fetch":
        raw = fetch_resonance_calibration(args.backend, args.out)
        for key, info in sorted(list_resonance_metrics(raw).items()):
            print(f"{key:45s} {info['entries']:4d} entries, e.g. {info['example']}")
    else:
        metric_keys = {field: tuple(value) for field, value in json.loads(args.keys.read_text()).items()}
        snapshot = snapshot_from_resonance(json.loads(args.raw.read_text()), metric_keys, args.qubits)
        args.out.write_text(json.dumps(snapshot, indent=1))
        print(json.dumps(snapshot, indent=1))


if __name__ == "__main__":
    main()
