"""Circuits, submission and counts for the real-device test of TRANSFERABILITY.md (script 32).

Conventions (as in the GST benchmark and script 22):
- mGST sequences (`generate_sequence_indices`) list the gates right to left; the circuit applies them in the reversed
  order (compressive_gst.py: `self.J = J[:, ::-1]`).
- outcome index = int(reversed bit string, 2): classical bit i measures logical qubit i, and logical qubit 0 is the
  most significant bit, i.e. the left tensor factor of the mGST operators (gst_analysis.dataset_counts_to_mgst_format).
- Idle gate: RGate(1e-9, 0) on every active qubit, a zero-amplitude prx slot (qiskit-iqm 15.6 cannot serialize a delay
  and drops `id`); its target is the identity up to a rotation of 1e-9 rad.
- A barrier after every gate, transpilation at optimization level 0 with a fixed initial layout, so that no gates are
  merged or rerouted.
"""
import json
import time
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import CZGate, RGate

from mGST.qiskit_interface import get_qiskit_circuits

GARNET_URL = "https://cocos.resonance.meetiqm.com/garnet"
IDLE_ANGLE = 1e-9


def device_gate_set(gate_set_name):
    """The gates of `gate_set_name` as qiskit circuits on the logical qubits, in the order of the mGST targets
    (`device_prior.target_gate_set`): 1QXYI = [Idle, Rx(pi/2), Ry(pi/2)];
    2QXYICZ = [Idle, Rx(pi/2) q0, Rx(pi/2) q1, Ry(pi/2) q0, Ry(pi/2) q1, CZ];
    4QXYCZ = [Rx(pi/2) q0..q3, Ry(pi/2) q0..q3, CZ(q0, q1) CZ(q2, q3)], the order of `create_4q_gst_config` (no Idle)."""
    rx, ry = RGate(np.pi / 2, 0), RGate(np.pi / 2, np.pi / 2)
    if gate_set_name == "1QXYI":
        placements = [[(RGate(IDLE_ANGLE, 0), [0])], [(rx, [0])], [(ry, [0])]]
        num_qubits = 1
    elif gate_set_name == "2QXYICZ":
        placements = [[(RGate(IDLE_ANGLE, 0), [0]), (RGate(IDLE_ANGLE, 0), [1])], [(rx, [0])], [(rx, [1])], [(ry, [0])], [(ry, [1])],
                      [(CZGate(), [0, 1])]]
        num_qubits = 2
    elif gate_set_name == "4QXYCZ":
        placements = ([[(rx, [qubit])] for qubit in range(4)] + [[(ry, [qubit])] for qubit in range(4)]
                      + [[(CZGate(), [0, 1]), (CZGate(), [2, 3])]])
        num_qubits = 4
    else:
        raise ValueError(f"unknown gate set {gate_set_name}")
    gates = []
    for placement in placements:
        gate_circuit = QuantumCircuit(num_qubits)
        for operation, qubits in placement:
            gate_circuit.append(operation, qubits)
        gates.append(gate_circuit)
    return gates, num_qubits


def design_circuits(gate_set_name, mgst_sequences):
    """Measurement circuits of a design: for every mGST sequence, the gates in application order (reversed), a barrier
    after each, and a measurement of every logical qubit into the classical bit of the same index."""
    gates, num_qubits = device_gate_set(gate_set_name)
    application_order = [list(sequence)[::-1] for sequence in mgst_sequences]
    return get_qiskit_circuits(application_order, gates, num_qubits, list(range(num_qubits)))


def transpile_for_device(circuits, backend, physical_qubit_names):
    """Transpile to the backend's native gates on fixed physical qubits, optimization level 0, and check that every
    circuit keeps exactly its gates: one `r` per one-qubit slot and one `cz` per CZ, no swaps or extra gates."""
    layout = [backend.qubit_name_to_index(name) for name in physical_qubit_names]
    transpiled = transpile(circuits, backend, initial_layout=layout, optimization_level=0)
    for original, compiled in zip(circuits, transpiled):
        before, after = original.count_ops(), compiled.count_ops()
        if before.get("r", 0) != after.get("r", 0) or before.get("cz", 0) != after.get("cz", 0) or set(after) - {"r", "cz", "barrier", "measure"}:
            raise RuntimeError(f"transpilation changed the gates: {dict(before)} -> {dict(after)}")
    return transpiled


def serialized_idle_check(transpiled_circuit, backend):
    """The prx instructions the server would receive for one transpiled circuit (qiskit-iqm's own serializer), so that
    one can check locally that the Idle survives as prx(angle_t = 1e-9 / 2 pi). Returns a list of (name, qubits, args)."""
    from iqm.qiskit_iqm.iqm_provider import _serialize_instructions

    index_to_name = {index: backend.index_to_qubit_name(index) for index in range(backend.num_qubits)}
    return [(inst.name, inst.qubits, inst.args) for inst in _serialize_instructions(transpiled_circuit, index_to_name)]


def counts_to_frequencies(counts_per_circuit, num_qubits):
    """Counts (list of dicts, bit string -> count) to the mGST frequency matrix of shape (2^num_qubits, num_circuits),
    outcome index = int(reversed bit string, 2), plus the number of shots of every circuit."""
    num_outcomes = 2 ** num_qubits
    counts = np.zeros((num_outcomes, len(counts_per_circuit)))
    for column, circuit_counts in enumerate(counts_per_circuit):
        for bitstring, count in circuit_counts.items():
            counts[int(bitstring.replace(" ", "")[::-1], 2), column] += count
    shots = counts.sum(axis=0)
    return counts / shots, counts, shots


def submit_in_jobs(backend, transpiled_circuits, num_shots, max_circuits_per_job, record_path, timeout_seconds=3600):
    """Submit the circuits in consecutive jobs of at most max_circuits_per_job circuits and write the job ids to
    record_path (JSON) after every submission, so that the results can be retrieved later even if this process stops."""
    record = {"submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "num_shots": num_shots, "jobs": []}
    for start in range(0, len(transpiled_circuits), max_circuits_per_job):
        chunk = transpiled_circuits[start:start + max_circuits_per_job]
        job = backend.run(chunk, shots=num_shots, timeout_seconds=timeout_seconds)
        record["jobs"].append({"job_id": job.job_id(), "first_circuit": start, "num_circuits": len(chunk)})
        Path(record_path).write_text(json.dumps(record, indent=1))
        print(f"submitted circuits {start}-{start + len(chunk) - 1} as job {job.job_id()}", flush=True)
    return record


def retrieve_counts(backend, record):
    """Counts of all jobs of a submission record, in submission order, plus per job its calibration set id and
    timestamps. Waits for each job in turn (the first job is a quick check of the format)."""
    counts_per_circuit, job_metadata = [], []
    for entry in record["jobs"]:
        job = backend.retrieve_job(entry["job_id"])
        result = job.result()
        job_counts = result.get_counts()
        job_counts = [job_counts] if isinstance(job_counts, dict) else list(job_counts)
        if len(job_counts) != entry["num_circuits"]:
            raise RuntimeError(f"job {entry['job_id']} returned {len(job_counts)} results for {entry['num_circuits']} circuits")
        counts_per_circuit += [dict(c) for c in job_counts]
        job_metadata.append({"job_id": entry["job_id"], "calibration_set_id": str(getattr(job, "_calibration_set_id", None)),
                             "timestamps": {key: str(value) for key, value in (job.metadata.get("timestamps") or {}).items()}})
        print(f"retrieved job {entry['job_id']} ({len(job_counts)} circuits), calibration set {job_metadata[-1]['calibration_set_id']}", flush=True)
    return counts_per_circuit, job_metadata
