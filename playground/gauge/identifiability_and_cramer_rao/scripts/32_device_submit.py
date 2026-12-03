"""Real-device test, step 2: run the pre-registered design (design.json of script 31) on an IQM backend.

Modes:
- check     no device time. Builds and transpiles the circuits (on the real backend if IQM_TOKEN is set, otherwise on
            IQMFakeApollo, which has the same 20-qubit layout as Garnet), checks that no gate was merged or rerouted and
            prints the serialized instructions of one circuit, so that the Idle prx(1e-9) can be seen to survive.
- submit    connects to the backend (calibration set pinned with --calibration-set-id, default: the server default at
            connection time, which is recorded), shuffles the circuit order with a recorded permutation (so that drift
            does not correlate with depth), submits jobs of at most --max-circuits-per-job circuits and writes
            jobs.json after every job.
- retrieve  waits for the jobs of jobs.json and writes counts.npz: frequencies (2^n, N) and counts in *design* order,
            shots, and job_metadata.json with the calibration set id and timestamps of every job. Warns if any job ran
            on a calibration set other than the pinned one.

Usage:
    python 32_device_submit.py check    --design-dir <dir>
    IQM_TOKEN=... python 32_device_submit.py submit   --design-dir <dir> [--calibration-set-id <uuid>]
    IQM_TOKEN=... python 32_device_submit.py retrieve --design-dir <dir>
The token is read from the environment only.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import ptm_design as pdz
import device_run
from mGST.simulate import generate_sequence_indices

NUM_GATES = {"1QXYI": 3, "2QXYICZ": 6, "4QXYCZ": 9}


def connect(calibration_set_id=None, url=device_run.GARNET_URL):
    """IQMBackend of the server at url, on a pinned calibration set (or the server default, recorded by the caller)."""
    from iqm.qiskit_iqm import IQMProvider

    if not os.environ.get("IQM_TOKEN"):
        raise SystemExit("Set IQM_TOKEN in the environment.")
    return IQMProvider(url).get_backend(calibration_set_id=calibration_set_id)


def design_sequences(design):
    """The mGST sequences of the pre-registered design (same seed and length list as the Fisher computation)."""
    spec = design["design"]
    return generate_sequence_indices(num_gates=NUM_GATES[design["gate_set"]], num_circuits=spec["N"],
                                     seq_len_list=spec["seq_len_list"], seed=spec["design_seed"])["gate_indices"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["check", "submit", "retrieve"])
    parser.add_argument("--design-dir", type=Path, required=True)
    parser.add_argument("--calibration-set-id", default=None)
    parser.add_argument("--max-circuits-per-job", type=int, default=100, help="the Feb 2026 4Q run failed above 100")
    parser.add_argument("--shuffle-seed", type=int, default=2026)
    args = parser.parse_args()

    design = json.loads((args.design_dir / "design.json").read_text())
    sequences = design_sequences(design)
    circuits = device_run.design_circuits(design["gate_set"], sequences)
    num_qubits = circuits[0].num_clbits
    print(f"design: {design['gate_set']} on {design['qubits']}, N = {len(circuits)}, L_max = {design['design']['L_max']}, "
          f"m = {design['design']['num_shots']}, total {len(circuits) * design['design']['num_shots'] / 1e6:.2f}e6 shots", flush=True)

    if args.mode == "check":
        if os.environ.get("IQM_TOKEN"):
            backend = connect(args.calibration_set_id)
            print(f"backend: real, calibration set {backend._calibration_set_id}")
        else:
            from iqm.qiskit_iqm.fake_backends import IQMFakeApollo
            backend = IQMFakeApollo()
            print("backend: IQMFakeApollo (no IQM_TOKEN); layout and serialization only")
        transpiled = device_run.transpile_for_device(circuits, backend, design["qubits"])
        print(f"transpiled {len(transpiled)} circuits; no gate merged or rerouted")
        shortest_with_idle = min((i for i, s in enumerate(sequences) if 0 in s), key=lambda i: len(sequences[i]), default=0)
        print(f"serialized instructions of circuit {shortest_with_idle} (mGST sequence {sequences[shortest_with_idle]}):")
        for name, qubits, instruction_args in device_run.serialized_idle_check(transpiled[shortest_with_idle], backend):
            print(f"  {name:8s} {qubits} {instruction_args}")
        return

    backend = connect(args.calibration_set_id)
    if args.mode == "submit":
        if (args.design_dir / "jobs.json").exists():
            raise SystemExit("jobs.json exists: this design was already submitted (delete it to resubmit)")
        transpiled = device_run.transpile_for_device(circuits, backend, design["qubits"])
        permutation = np.random.default_rng(args.shuffle_seed).permutation(len(transpiled))
        record = device_run.submit_in_jobs(backend, [transpiled[i] for i in permutation], design["design"]["num_shots"],
                                           args.max_circuits_per_job, args.design_dir / "jobs.json")
        record.update(permutation=permutation.tolist(), calibration_set_id=str(backend._calibration_set_id),
                      pinned=args.calibration_set_id is not None, qubits=design["qubits"])
        (args.design_dir / "jobs.json").write_text(json.dumps(record, indent=1))
        print(f"submitted {len(record['jobs'])} jobs on calibration set {record['calibration_set_id']}")
    else:
        record = json.loads((args.design_dir / "jobs.json").read_text())
        counts_submitted, job_metadata = device_run.retrieve_counts(backend, record)
        permutation = np.asarray(record["permutation"])
        counts_design_order = [None] * len(permutation)
        for submitted_position, design_position in enumerate(permutation):
            counts_design_order[design_position] = counts_submitted[submitted_position]
        frequencies, counts, shots = device_run.counts_to_frequencies(counts_design_order, num_qubits)
        np.savez(args.design_dir / "counts.npz", frequencies=frequencies, counts=counts, shots=shots)
        (args.design_dir / "job_metadata.json").write_text(json.dumps(job_metadata, indent=1))
        other_sets = {m["calibration_set_id"] for m in job_metadata} - {record["calibration_set_id"]}
        if other_sets:
            print(f"WARNING: jobs ran on other calibration sets {other_sets} than {record['calibration_set_id']}")
        print(f"wrote counts.npz: {counts.shape[1]} circuits, shots per circuit {np.unique(shots)}")


if __name__ == "__main__":
    main()
