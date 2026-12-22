"""Diamond distances of the depth-64 reference fit, per gate: estimate against truth, truth against target, estimate
against target (27 semidefinite programs). For estimate_errors_4q/estimate_errors_4q.tex; runs on Baldur (launcher step
`diamond` of playground/baldur/stage3_rehearsal.sh), analysis on the laptop after fetch.sh.

Terms. SDP: semidefinite program. SCS: the splitting conic solver. Diamond distance of two channels:
(1/2) || Phi_0 - Phi_1 ||_diamond, in [0, 1]. Reference fit: d0_T3_m10x_fz1 of data/rehearsal_4q/2026-12-10_N2300_L64
((N, L_max) = (2300, 64), 4300 shots per circuit); truth: that folder's priors/x2.npz; target: the 4QXYCZ unitaries.

Method (estimate_errors_4q/diamond_test.py, validated there on 1-3 qubits against exact values for unitary pairs, against
cvxpy, and against an independent certificate; one four-qubit gate on the laptop took 212 s and 0.38 GB):
- truth and estimate gauge-fixed to the target once (`device_fit.gauge_fixed_elements`, as in the report), checked
  against the element errors stored in the fit file;
- per gate and pair, Watrous's SDP for the difference of two channels in SCS standard form
  (`diamond_test.diamond_distance_scs`, eps 1e-8), and the certificate: the output trace distance at the SDP's optimal
  input (a lower bound computed from the Kraus operators) and at the maximally mixed input (Jamiolkowski distance).
- the 27 SDPs run in a pool of single-threaded worker processes, one per core the process may use (taskset); an SDP
  whose output exists is skipped, so the step can be relaunched.

Outputs: <fit folder>/diamond/gauge_fixed_operators.npz, and <fit folder>/diamond/<pair>_g<gate>.json per SDP with the
value, SCS's dual value, the certificate, the Jamiolkowski distance, status, iterations, seconds and the optimal input
density matrix.

Expected cost on 8 cores: 4 rounds of about 3.5-5 min, so 15-25 min, about 0.4 GB per worker [Inferred from the laptop
test; a single-threaded worker may be slower than the laptop's run].

Usage (from the scripts folder):
    python 58_diamond_distances_4q.py run [--workers N] [--fit-dir ../data/rehearsal_4q/2026-12-10_N2300_L64]
    python 58_diamond_distances_4q.py status
"""

from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

STUDY_DIRECTORY = Path(__file__).resolve().parent.parent
DEFAULT_FIT_DIRECTORY = STUDY_DIRECTORY / "data" / "rehearsal_4q" / "2026-12-10_N2300_L64"
FIT_STEM = "d0_T3_m10x_fz1"
GATE_SET_NAME = "4QXYCZ"
GATE_LABELS = ("Rx QB1", "Rx QB2", "Rx QB4", "Rx QB5", "Ry QB1", "Ry QB2", "Ry QB4", "Ry QB5", "CZ–CZ")
PAIRS = ("estimate_truth", "truth_target", "estimate_target")
DIMENSION = 16
ELEMENT_CHECK_TOLERANCE = 1e-6
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def output_path(fit_directory: Path, pair: str, gate: int) -> Path:
    return fit_directory / "diamond" / f"{pair}_g{gate}.json"


def available_cores() -> int:
    """Cores this process may run on (taskset affinity on Linux; all cores elsewhere)."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def prepare_operators(fit_directory: Path) -> Path:
    """Gauge-fix truth and estimate to the target once, check against the stored errors, save; returns the npz path."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import device_fit
    import device_prior
    path = fit_directory / "diamond" / "gauge_fixed_operators.npz"
    path.parent.mkdir(exist_ok=True)
    target_kraus = np.asarray(device_prior.target_gate_set(GATE_SET_NAME)["kraus"])
    truth = np.load(fit_directory / "priors" / "x2.npz")
    fit = np.load(fit_directory / "fits" / f"{FIT_STEM}.npz")
    start = time.perf_counter()
    (truth_kraus, _, _), truth_elements, truth_info = device_fit.gauge_fixed_elements((truth["kraus"], truth["povm"], truth["state"]), target_kraus)
    (estimate_kraus, _, _), estimate_elements, estimate_info = device_fit.gauge_fixed_elements(
        (fit["estimate_kraus"], fit["estimate_povm"], fit["estimate_state"]), target_kraus)
    difference = float(np.abs(np.asarray(estimate_elements) - np.asarray(truth_elements) - fit["errors"]).max())
    print(f"gauge fixing {time.perf_counter() - start:.0f} s (costs {truth_info['cost']:.4e}, {estimate_info['cost']:.4e}); "
          f"largest difference from the stored element errors {difference:.1e}", flush=True)
    if difference > ELEMENT_CHECK_TOLERANCE:
        raise SystemExit(f"gauge fixing does not reproduce the stored errors (tolerance {ELEMENT_CHECK_TOLERANCE:.0e})")
    np.savez(path, truth_kraus=np.asarray(truth_kraus), estimate_kraus=np.asarray(estimate_kraus), target_kraus=target_kraus,
             element_check=difference)
    return path


def solve_one(task):
    """Worker: one SDP. task = (operators path, fit directory, pair, gate). Writes the JSON and returns a summary line."""
    operators_path, fit_directory, pair, gate = task
    sys.path.insert(0, str(STUDY_DIRECTORY / "estimate_errors_4q"))
    diamond = importlib.import_module("diamond_test")
    operators = np.load(operators_path)
    first, second = {"estimate_truth": ("estimate_kraus", "truth_kraus"), "truth_target": ("truth_kraus", "target_kraus"),
                     "estimate_target": ("estimate_kraus", "target_kraus")}[pair]
    kraus_0, kraus_1 = operators[first][gate], operators[second][gate]
    start = time.perf_counter()
    value, rho, info = diamond.diamond_distance_scs(diamond.choi_matrix(kraus_0) - diamond.choi_matrix(kraus_1), DIMENSION)
    at_optimum, jamiolkowski = diamond.certificate(kraus_0, kraus_1, rho)
    result = dict(pair=pair, gate=gate, gate_label=GATE_LABELS[gate], value=value, dual_value=info["dual_value"],
                  certificate=at_optimum, jamiolkowski=jamiolkowski, status=info["status"], iterations=int(info["iterations"]),
                  solve_seconds=info["seconds"], total_seconds=time.perf_counter() - start,
                  peak_memory_gigabytes=diamond.peak_memory_gigabytes() * (1e3 if sys.platform.startswith("linux") else 1),
                  optimal_input_real=np.real(rho).tolist(), optimal_input_imaginary=np.imag(rho).tolist())
    path = output_path(Path(fit_directory), pair, gate)
    path.write_text(json.dumps(result, indent=1))
    return (f"{pair:16s} {GATE_LABELS[gate]:7s} value {value:.6e} (dual {info['dual_value']:.6e}, certificate {at_optimum:.6e}, "
            f"Jamiolkowski {jamiolkowski:.6e}) {info['status']}, {info['iterations']} iterations, {result['total_seconds']:.0f} s")


def mode_run(arguments):
    fit_directory = Path(arguments.fit_dir).resolve()
    tasks = [(pair, gate) for pair in PAIRS for gate in range(len(GATE_LABELS)) if not output_path(fit_directory, pair, gate).exists()]
    if not tasks:
        print("all 27 outputs exist; nothing to do")
        return
    operators_path = prepare_operators(fit_directory)
    workers = min(arguments.workers or available_cores(), len(tasks))
    for variable in THREAD_VARIABLES:                       # single-threaded workers: the cores are split between SDPs
        os.environ[variable] = "1"
    print(f"{len(tasks)} SDPs on {workers} single-threaded workers", flush=True)
    start = time.perf_counter()
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers) as pool:
        for line in pool.imap_unordered(solve_one, [(str(operators_path), str(fit_directory), pair, gate) for pair, gate in tasks]):
            print(f"[{time.perf_counter() - start:6.0f} s] {line}", flush=True)
    print(f"done in {time.perf_counter() - start:.0f} s")


def mode_status(arguments):
    fit_directory = Path(arguments.fit_dir).resolve()
    for pair in PAIRS:
        done = [gate for gate in range(len(GATE_LABELS)) if output_path(fit_directory, pair, gate).exists()]
        print(f"{pair:16s} {len(done)}/9 done")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=("run", "status"))
    parser.add_argument("--workers", type=int, default=None, help="worker processes (default: the cores this process may use)")
    parser.add_argument("--fit-dir", default=str(DEFAULT_FIT_DIRECTORY))
    arguments = parser.parse_args()
    {"run": mode_run, "status": mode_status}[arguments.mode](arguments)


if __name__ == "__main__":
    main()
