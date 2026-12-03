"""Four-qubit fit probe and rehearsal (FOUR_QUBIT_DEVICE.md, Stages 2 and 3): simulated data, the device fit, timings
and the optimization trajectory. Nothing is sent to the device.

Modes:
1. probe     (Stage 2) one dataset from the design prior at --scale (default 2) at a design (--N, --L), fitted with the
             device fit (`device_fit.fit`) for --num-outer outer iterations (default 2): compile time, time per block
             and per outer iteration, peak memory, and the extrapolated time of a full T3 fit (first iteration plus 19
             times the second) -> <design run>/probe/N<N>_L<L>_x<scale>.json and .npz (trajectory).
2. setup     (Stage 3) the rehearsal folder: run.json of the design run with noise seed 42 (the truth; the design prior
             has seed 7) and the selected design. Then build the truth and its widths with script 34:
                 python 34_device_design_4q.py prior --run-dir <rehearsal> --scale 2
                 python 34_device_design_4q.py point --run-dir <rehearsal> --N <reference N> --L <reference L> --scale 2
                 python 34_device_design_4q.py point --run-dir <rehearsal> --N <N> --L <L> --scale 2
3. fit       one dataset (--dataset k, sampling seed 1000 + k) from the truth at the selected design, fitted with the
             device fit; saves the estimate, the trajectory, the deviances at the estimate and at the truth, and the
             errors of all gauge-fixed PTM elements against the truth -> <rehearsal>/fits/d<k>_<settings>.npz and .json.
             The JSON holds the convergence numbers of the checkpoint-2 criteria (FOUR_QUBIT_DEVICE.md Section 4).

Usage:
    python 35_rehearsal_4q.py probe --design-run-dir <dir> --N 2300 --L 24
    python 35_rehearsal_4q.py setup --design-run-dir <dir> --rehearsal-dir <dir2>
    python 35_rehearsal_4q.py fit --rehearsal-dir <dir2> --dataset 0
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", message="Casting complex values to real")

import device_design_dense as ddd
import device_fit
import device_prior
from mGST.simulate import generate_sequence_indices
import ptm_design

PROBE_SEED = 4242
DATASET_SEED_OFFSET = 1000
HALF_NORMAL_MEDIAN = 0.6745                      # median of |Z| for a standard Gaussian Z


def scale_label(scale: float) -> str:
    return f"x{scale:g}"


def load_operators(path: Path):
    data = np.load(path)
    return data["kraus"], data["povm"], data["state"]


def design_sequences_dict(num_gates, num_circuits, L_max, design_seed):
    """`generate_sequence_indices` output of a design (both keys, as `run_optimization_workflow` expects)."""
    return generate_sequence_indices(num_gates=num_gates, num_circuits=num_circuits, seq_len_list=ptm_design.seq_len_list(L_max), seed=design_seed)


def trajectory_summary(record):
    """Seconds per outer iteration (from the block times) and the compile-plus-setup time before the first block."""
    trajectory = record["trajectory"]
    per_iteration = {}
    for entry in trajectory:
        per_iteration[entry["outer_iteration"]] = per_iteration.get(entry["outer_iteration"], 0.0) + entry["block_seconds"]
    first_block_start = trajectory[0]["seconds_since_start"] - trajectory[0]["block_seconds"] if trajectory else float("nan")
    return dict(seconds_per_outer_iteration=[per_iteration[key] for key in sorted(per_iteration)], seconds_before_first_block=first_block_start)


def save_record(path: Path, record, extra_arrays=None):
    """Trajectory and cost history as npz (block arrays), the scalars as JSON next to it."""
    trajectory = record["trajectory"]
    arrays = dict(block_operator=np.array([entry["operator"] for entry in trajectory]),
                  block_outer_iteration=np.array([entry["outer_iteration"] for entry in trajectory]),
                  block_seconds_since_start=np.array([entry["seconds_since_start"] for entry in trajectory]),
                  block_seconds=np.array([entry["block_seconds"] for entry in trajectory]),
                  block_deviance=np.array([entry["deviance"] for entry in trajectory]),
                  block_gradient_norm=np.array([entry["gradient_norm"] for entry in trajectory]),
                  block_num_cost_values=np.array([len(entry["cost_values"]) for entry in trajectory]),
                  cost_history=record["cost_history"], deviance_history=record["deviance_history"])
    arrays.update(extra_arrays or {})
    np.savez(path, **arrays)


# ---------------------------------------------------------------- modes

def mode_probe(arguments):
    """Timing of the device fit at one design, on data from the design prior."""
    run_dir = arguments.design_run_dir
    settings = json.loads((run_dir / "run.json").read_text())
    label = f"N{arguments.N}_L{arguments.L}_{scale_label(arguments.scale)}"
    output = run_dir / "probe" / f"{label}.npz"
    if output.exists():
        print(f"{output} exists; nothing to do")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    target = device_prior.target_gate_set(settings["gate_set"])
    num_gates = target["kraus"].shape[0]
    prior = load_operators(run_dir / "priors" / f"{scale_label(arguments.scale)}.npz")
    num_shots = ddd.full_budget_shots(arguments.N, settings["max_total_shots"], settings["max_shots_per_circuit"])
    sequences = design_sequences_dict(num_gates, arguments.N, arguments.L, settings["design_seed"])
    timer = time.perf_counter()
    frequencies, _ = device_fit.simulate_frequencies(prior, sequences["gate_indices"], num_shots, PROBE_SEED)
    simulation_seconds = time.perf_counter() - timer
    initial_point = device_fit.perturbed_target(target, settings["kraus_rank"], settings["state_rank"], settings["povm_rank"])
    print(f"[probe {label}] simulated {arguments.N} circuits x {num_shots} shots in {simulation_seconds:.1f} s; fitting "
          f"{arguments.num_outer} outer iterations", flush=True)
    _, record = device_fit.fit(frequencies, sequences, num_shots, initial_point, target, prior, num_outer=arguments.num_outer)
    timing = trajectory_summary(record)
    per_iteration = timing["seconds_per_outer_iteration"]
    steady = per_iteration[-1] if len(per_iteration) > 1 else per_iteration[0]
    summary = dict(label=label, N=arguments.N, L_max=arguments.L, scale=arguments.scale, num_shots=num_shots,
                   simulation_seconds=simulation_seconds, fit_seconds=record["fit_seconds"], num_outer=record["num_outer"],
                   seconds_before_first_block=timing["seconds_before_first_block"], seconds_per_outer_iteration=per_iteration,
                   block_seconds={entry["operator"] + f" {entry['outer_iteration']}": entry["block_seconds"] for entry in record["trajectory"]},
                   extrapolated_T3_fit_seconds=timing["seconds_before_first_block"] + per_iteration[0] + 19 * steady,
                   initial_deviance=record["initial_deviance"], deviance_after_probe=record["final_deviance"],
                   convergence_reason=record["convergence_reason"], peak_memory_gigabytes=ddd.peak_memory_gigabytes(),
                   wall_seconds=time.perf_counter() - started)
    save_record(output, record)
    output.with_suffix(".json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


def mode_setup(arguments):
    """Rehearsal folder: the design run's settings with the truth's noise seed, and the selected design."""
    design_settings = json.loads((arguments.design_run_dir / "run.json").read_text())
    selection = json.loads((arguments.design_run_dir / "selection.json").read_text())
    arguments.rehearsal_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(design_settings, noise_seed=arguments.truth_seed, design_run_dir=str(arguments.design_run_dir.resolve()),
                    selection=selection, written_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    (arguments.rehearsal_dir / "run.json").write_text(json.dumps(settings, indent=1))
    for name in ("snapshot.json",):
        source = arguments.design_run_dir / name
        if source.exists():
            (arguments.rehearsal_dir / name).write_text(source.read_text())
    reference = settings["reference"]
    print(f"rehearsal folder written; truth = prior x2 with noise seed {arguments.truth_seed}; selected design N {selection['N']}, "
          f"L_max {selection['L_max']}, m_run {selection['m_run']}. Next:\n"
          f"  python 34_device_design_4q.py prior --run-dir {arguments.rehearsal_dir} --scale 2\n"
          f"  python 34_device_design_4q.py point --run-dir {arguments.rehearsal_dir} --N {reference['N']} --L {reference['L']} --scale 2\n"
          f"  python 34_device_design_4q.py point --run-dir {arguments.rehearsal_dir} --N {selection['N']} --L {selection['L_max']} --scale 2\n"
          f"  python 35_rehearsal_4q.py fit --rehearsal-dir {arguments.rehearsal_dir} --dataset 0   (and --dataset 1)")


def mode_fit(arguments):
    """One rehearsal dataset: simulate from the truth, fit, compare with the truth."""
    rehearsal_dir = arguments.rehearsal_dir
    settings = json.loads((rehearsal_dir / "run.json").read_text())
    selection = settings["selection"]
    label = f"d{arguments.dataset}_{arguments.settings}"
    output = rehearsal_dir / "fits" / f"{label}.npz"
    if output.exists():
        print(f"{output} exists; nothing to do")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    num_circuits, L_max, num_shots, delta = selection["N"], selection["L_max"], selection["m_run"], settings["delta"]
    design_label = f"N{num_circuits}_L{L_max}_x2"
    target = device_prior.target_gate_set(settings["gate_set"])
    num_gates = target["kraus"].shape[0]
    truth = load_operators(rehearsal_dir / "priors" / "x2.npz")
    sequences = design_sequences_dict(num_gates, num_circuits, L_max, settings["design_seed"])
    frequencies, _ = device_fit.simulate_frequencies(truth, sequences["gate_indices"], num_shots, DATASET_SEED_OFFSET + arguments.dataset)
    initial_point = device_fit.perturbed_target(target, settings["kraus_rank"], settings["state_rank"], settings["povm_rank"])
    print(f"[fit {label}] {num_circuits} circuits, L_max {L_max}, m {num_shots}; settings {arguments.settings}", flush=True)
    estimate, record = device_fit.fit(frequencies, sequences, num_shots, initial_point, target, truth, settings=arguments.settings)

    deviance_truth = device_fit.deviance(truth, frequencies, sequences["gate_indices"], num_shots)
    deviance_estimate = device_fit.deviance(estimate, frequencies, sequences["gate_indices"], num_shots)
    _, estimate_elements, estimate_gauge = device_fit.gauge_fixed_elements(estimate, target["kraus"])
    _, truth_elements, _ = device_fit.gauge_fixed_elements(truth, target["kraus"])
    errors = estimate_elements - truth_elements
    num_identifiable = json.loads((rehearsal_dir / "points" / f"{design_label}.json").read_text())["num_identifiable"] \
        if (rehearsal_dir / "points" / f"{design_label}.json").exists() else None

    predictions = {}
    for name, folder in [("design prior", Path(settings["design_run_dir"])), ("truth", rehearsal_dir)]:
        path = folder / "points" / f"{design_label}.npz"
        if path.exists():
            sigma = np.load(path)["element_van_trees_at_run"][0]
            predictions[name] = dict(predicted_within_delta=ddd.fraction_within(sigma, delta),
                                     median_abs_error_over_sigma=float(np.median(np.abs(errors) / sigma)),
                                     ratio_to_gaussian_median=float(np.median(np.abs(errors) / sigma) / HALF_NORMAL_MEDIAN),
                                     root_mean_square_error_over_sigma=float(np.sqrt(np.mean((errors / sigma) ** 2))))
    timing = trajectory_summary(record)
    trajectory = record["trajectory"]
    num_outer_done = 1 + max(entry["outer_iteration"] for entry in trajectory) if trajectory else 0
    summary = dict(label=label, dataset=arguments.dataset, settings=arguments.settings, N=num_circuits, L_max=L_max, num_shots=num_shots,
                   fit_seconds=record["fit_seconds"], seconds_before_first_block=timing["seconds_before_first_block"],
                   seconds_per_outer_iteration=timing["seconds_per_outer_iteration"], num_outer_iterations=num_outer_done,
                   convergence_reason=record["convergence_reason"],
                   # the optimizer reports "No convergence criteria met yet" when it stops at the cap of outer iterations
                   stopped_on_tolerance="no convergence" not in record["convergence_reason"].lower(),
                   initial_deviance=record["initial_deviance"], final_deviance=deviance_estimate, deviance_at_truth=deviance_truth,
                   likelihood_ratio_truth_minus_estimate=deviance_truth - deviance_estimate,
                   likelihood_ratio_over_n_id=(deviance_truth - deviance_estimate) / num_identifiable if num_identifiable else None,
                   fraction_within_delta=float(np.mean(np.abs(errors) <= delta)), worst_abs_error=float(np.abs(errors).max()),
                   median_abs_error=float(np.median(np.abs(errors))), predictions=predictions,
                   estimate_gauge_fixing_cost=estimate_gauge["cost"], peak_memory_gigabytes=ddd.peak_memory_gigabytes(),
                   wall_seconds=time.perf_counter() - started)
    save_record(output, record, extra_arrays=dict(errors=errors, estimate_kraus=np.asarray(estimate[0]), estimate_povm=np.asarray(estimate[1]),
                                                  estimate_state=np.asarray(estimate[2]), frequencies=np.asarray(frequencies)))
    output.with_suffix(".json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    probe = sub.add_parser("probe", help="timing of the device fit at one design")
    probe.add_argument("--design-run-dir", type=Path, required=True)
    probe.add_argument("--N", type=int, required=True)
    probe.add_argument("--L", type=int, required=True)
    probe.add_argument("--scale", type=float, default=2.0)
    probe.add_argument("--num-outer", type=int, default=2)
    setup = sub.add_parser("setup", help="rehearsal folder")
    setup.add_argument("--design-run-dir", type=Path, required=True)
    setup.add_argument("--rehearsal-dir", type=Path, required=True)
    setup.add_argument("--truth-seed", type=int, default=42)
    fit = sub.add_parser("fit", help="one rehearsal fit")
    fit.add_argument("--rehearsal-dir", type=Path, required=True)
    fit.add_argument("--dataset", type=int, required=True)
    fit.add_argument("--settings", default="T3", choices=list(device_fit.OPTIMIZER_SETTINGS))
    arguments = parser.parse_args()
    {"probe": mode_probe, "setup": mode_setup, "fit": mode_fit}[arguments.mode](arguments)


if __name__ == "__main__":
    main()
