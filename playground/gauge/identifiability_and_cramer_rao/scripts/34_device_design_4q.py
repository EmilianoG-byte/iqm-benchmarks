"""Four-qubit device design (FOUR_QUBIT_DEVICE.md, Stage 2): design points from rough priors, on the dense Fisher route.

One process per evaluation (one prior at one design), so that evaluations run in parallel on Baldur and an interrupted
scan resumes: every mode skips outputs that already exist. Nothing is fitted and nothing is sent to the device.

Modes, in order (all write into --run-dir):
1. setup   calibration snapshot (from a raw Resonance response and the metric keys of the 2Q run), target infidelities
           and the run settings -> run.json, snapshot.json.
2. prior   one rough prior at --scale (1 = calibration infidelities, 2 = the design prior, 4 = robustness check)
           -> priors/x<scale>.npz and .json (noise strengths, achieved infidelities, 1 - mu_1 per gate).
3. point   one evaluation at (--N, --L) and --scale -> points/N<N>_L<L>_x<scale>.npz and .json. At the reference design
           (run.json) it also writes tau0_x<scale>.json; elsewhere it computes the Fisher information and its
           eigendecomposition first and then waits for that file, so all evaluations of a round can start together.
           --tau0-only stops after tau_0 (for the x4 prior when the selected design is not the reference).
4. merged  rare-outcome check (VALIDITY 4.5 c) at one evaluated design: outcomes with m_run p < 5 merged per circuit,
           widths of the --num-elements widest elements with and without merging -> merged/N<N>_L<L>_x<scale>.npz/.json.
5. select  requirements table over all evaluated designs at x1 and x2, feasibility, margins and the proposed design
           (smallest predicted worst-element error at the full budget; device_design_dense.select_design)
           -> requirements.csv, selection.json.

Usage (provisional snapshot of 2026-11-30, QB1 QB2 QB4 QB5):
    python 34_device_design_4q.py setup --run-dir ../data/design_4q/2026-12-03_provisional \
        --calibration-raw ../data/device/2026-11-30_garnet_QB1_QB2/calibration_raw.json \
        --metric-keys ../data/device/2026-11-30_garnet_QB1_QB2/metric_keys.json \
        --qubits QB1 QB2 QB4 QB5 --pairs QB1-QB2 QB4-QB5
    python 34_device_design_4q.py prior --run-dir <dir> --scale 2
    python 34_device_design_4q.py point --run-dir <dir> --N 2300 --L 24 --scale 2
    python 34_device_design_4q.py select --run-dir <dir>
Runtime at four qubits (M2 Pro laptop, VALIDITY 8.3): about 10 min per prior; about 21 min and 5-6 GB per point plus
about 1 GB for the per-element van Trees widths.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", message="Casting complex values to real")

import device_prior
import device_design_dense as ddd
import fisher_dense
import ptm_design

SCRIPTS_FOLDER = Path(__file__).resolve().parent
DEFAULT_GRID = dict(N_list=[1750, 2300, 3500], L_list=[24, 40, 64])
DEFAULT_REFERENCE = dict(N=2300, L=24)
TAU0_WAIT_SECONDS = 30
TAU0_WAIT_LIMIT_SECONDS = 12 * 3600


def scale_label(scale: float) -> str:
    """'x1', 'x2', 'x4', ... for a prior scale."""
    return f"x{scale:g}"


def log(message: str, start_time: float) -> None:
    """Print a message with the elapsed time and the peak memory so far."""
    print(f"[{time.perf_counter() - start_time:7.0f} s, peak {ddd.peak_memory_gigabytes():5.1f} GB] {message}", flush=True)


def load_run(run_dir: Path) -> dict:
    """The settings written by `setup`."""
    return json.loads((run_dir / "run.json").read_text())


def load_prior(run_dir: Path, scale: float):
    """(kraus, povm, state) of the prior at a scale, as written by `prior`."""
    data = np.load(run_dir / "priors" / f"{scale_label(scale)}.npz")
    return data["kraus"], data["povm"], data["state"]


# ---------------------------------------------------------------- modes

def mode_setup(arguments):
    """Snapshot, target infidelities and run settings."""
    run_dir = arguments.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    if arguments.snapshot is not None:
        snapshot = device_prior.load_calibration_snapshot(arguments.snapshot)
    else:
        metric_keys = {field: tuple(value) for field, value in json.loads(arguments.metric_keys.read_text()).items()}
        raw = json.loads(arguments.calibration_raw.read_text())
        pairs = [tuple(pair.split("-")) for pair in arguments.pairs]
        snapshot = device_prior.snapshot_from_resonance(raw, metric_keys, arguments.qubits, pairs=pairs)
        snapshot["calibration_set_ids"] = [calibration.get("id") for calibration in raw.get("calibrations", [])]
        snapshot["calibration_timestamps"] = [calibration.get("timestamp") for calibration in raw.get("calibrations", [])]
    targets = device_prior.target_infidelities(snapshot, arguments.qubits, arguments.gate_set)
    settings = dict(written_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), gate_set=arguments.gate_set, qubits=arguments.qubits,
                    pairs=arguments.pairs, kraus_rank=arguments.kraus_rank, state_rank=arguments.state_rank, povm_rank=arguments.povm_rank,
                    noise_seed=arguments.noise_seed, design_seed=arguments.design_seed, delta=arguments.delta, margin=1.5,
                    max_total_shots=arguments.max_total_shots, max_shots_per_circuit=arguments.max_shots_per_circuit,
                    reference=dict(N=arguments.reference_N, L=arguments.reference_L), grid=DEFAULT_GRID,
                    calibration_source=str(arguments.snapshot or arguments.calibration_raw),
                    target_infidelities={key: np.asarray(value).tolist() for key, value in targets.items()})
    (run_dir / "snapshot.json").write_text(json.dumps(snapshot, indent=1))
    (run_dir / "run.json").write_text(json.dumps(settings, indent=1))
    print(json.dumps(settings, indent=1))


def mode_prior(arguments):
    """One rough prior at --scale."""
    run_dir, settings = arguments.run_dir, load_run(arguments.run_dir)
    output = run_dir / "priors" / f"{scale_label(arguments.scale)}.npz"
    if output.exists():
        print(f"{output} exists; nothing to do")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    targets = {key: np.asarray(value) if key == "gates" else float(value) for key, value in settings["target_infidelities"].items()}
    operators, report = device_prior.rough_prior_from_calibration(
        targets, settings["gate_set"], settings["kraus_rank"], noise_seed=settings["noise_seed"], scale=arguments.scale,
        state_rank=settings["state_rank"], povm_rank=settings["povm_rank"], max_noise_strength=arguments.max_noise_strength)
    report["seconds"] = time.perf_counter() - started
    report["peak_memory_gigabytes"] = ddd.peak_memory_gigabytes()
    np.savez(output, kraus=np.asarray(operators[0]), povm=np.asarray(operators[1]), state=np.asarray(operators[2]))
    output.with_suffix(".json").write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(report, indent=1, default=float))


def tau0_path(run_dir: Path, scale: float) -> Path:
    return run_dir / f"tau0_{scale_label(scale)}.json"


def mode_point(arguments):
    """One evaluation: one prior at one design."""
    run_dir, settings = arguments.run_dir, load_run(arguments.run_dir)
    label = f"N{arguments.N}_L{arguments.L}_{scale_label(arguments.scale)}"
    output = run_dir / "points" / f"{label}.npz"
    is_reference = (arguments.N, arguments.L) == (settings["reference"]["N"], settings["reference"]["L"])
    if output.exists() or (arguments.tau0_only and tau0_path(run_dir, arguments.scale).exists()):
        print(f"{label}: output exists; nothing to do")
        return
    if arguments.tau0_only and not is_reference:
        raise ValueError("--tau0-only applies to the reference design only")
    output.parent.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()
    delta, num_gates = settings["delta"], len(settings["target_infidelities"]["gates"])
    num_shots_run = ddd.full_budget_shots(arguments.N, settings["max_total_shots"], settings["max_shots_per_circuit"])
    configuration = dict(gate_set=settings["gate_set"], N=arguments.N, L_max=arguments.L, scale=arguments.scale,
                         design_seed=settings["design_seed"], is_reference=is_reference, delta=delta)

    timer = time.perf_counter()
    target_kraus = device_prior.target_gate_set(settings["gate_set"])["kraus"]
    operators, gauge_info = ddd.gauge_fixed_point(load_prior(run_dir, arguments.scale), target_kraus)
    sequences = ddd.design_sequences(num_gates, arguments.N, arguments.L, settings["design_seed"])
    seconds = {"gauge fixing": time.perf_counter() - timer}
    log(f"{label}: gauge cost {gauge_info['cost']:.3e}; {len(sequences)} circuits, seq_len_list {ptm_design.seq_len_list(arguments.L)}; "
        f"m_run {num_shots_run}", start_time)

    spectrum = ddd.fisher_spectrum(operators, sequences, circuits_per_batch=arguments.circuits_per_batch)
    seconds.update(spectrum["seconds"])
    eigendecomposition = spectrum["eigendecomposition"]
    log(f"{label}: rank {eigendecomposition.rank} (n_id {spectrum['num_identifiable']}), lambda_min / lambda_max "
        f"{eigendecomposition.smallest_relative_eigenvalue:.2e}, spectral gap {eigendecomposition.spectral_gap:.1e}; "
        f"eigendecomposition {eigendecomposition.seconds:.0f} s", start_time)

    if is_reference:
        tau0, num_resolved = ddd.prior_width_and_resolved_count(operators[0], eigendecomposition, delta)
        tau0_path(run_dir, arguments.scale).write_text(json.dumps(dict(
            tau0=tau0, num_resolved=num_resolved, rank=eigendecomposition.rank, reference=settings["reference"], scale=arguments.scale,
            smallest_relative_eigenvalue=eigendecomposition.smallest_relative_eigenvalue, written_at=time.strftime("%Y-%m-%dT%H:%M:%S%z")), indent=1))
        log(f"{label}: tau_0 = {tau0:.4e} (n_eff {num_resolved} of {eigendecomposition.rank})", start_time)
        if arguments.tau0_only:
            return
    else:
        timer = time.perf_counter()
        while not tau0_path(run_dir, arguments.scale).exists():
            if time.perf_counter() - timer > TAU0_WAIT_LIMIT_SECONDS:
                raise TimeoutError(f"no {tau0_path(run_dir, arguments.scale)}; run the reference design at this scale")
            time.sleep(TAU0_WAIT_SECONDS)
        seconds["waiting for tau_0"] = time.perf_counter() - timer
        tau0 = json.loads(tau0_path(run_dir, arguments.scale).read_text())["tau0"]
        log(f"{label}: tau_0 = {tau0:.4e} from the reference design (waited {seconds['waiting for tau_0']:.0f} s)", start_time)

    widths = ddd.element_and_rate_widths(operators, target_kraus, spectrum, tau0, num_shots_run, delta)
    seconds.update(widths["seconds"])
    _, _, requirements = ddd.requirements_of_point(widths, spectrum, arguments.N, arguments.L, settings["design_seed"], len(sequences),
                                                   delta, num_gates)
    seconds_of_work = {key: value for key, value in seconds.items() if key != "waiting for tau_0"}
    summary = ddd.summary_of_evaluation(configuration, spectrum, widths, requirements, tau0, num_shots_run, delta, seconds_of_work, gauge_info)
    summary["seconds_waiting_for_tau0"] = seconds.get("waiting for tau_0", 0.0)
    summary["wall_seconds"] = time.perf_counter() - start_time
    ddd.save_evaluation(output, configuration, spectrum, widths, sequences, arguments.L, summary)
    log(f"{label}: m_vT {'<= ' if summary['m_vT_at_grid_floor'] else ''}{summary['m_vT']:.0f}, m_LAN {summary['m_LAN']:.0f}, m_rate {summary['m_rate']:.3g}, regime {summary['regime']}; "
        f"margin {summary['margin']:.2f}; at m_run: worst 1.96 sigma_vT {ddd.Z_95 * summary['worst_vt_at_run']:.2e}, "
        f"fraction within delta {summary['within_delta_vt_at_run']:.4f}; outcomes with m p < 5: {summary['share_expected_counts_below_5']:.1%}; "
        f"saved {output}", start_time)


def mode_merged(arguments):
    """Rare-outcome check at one evaluated design (VALIDITY 4.5 c)."""
    run_dir, settings = arguments.run_dir, load_run(arguments.run_dir)
    label = f"N{arguments.N}_L{arguments.L}_{scale_label(arguments.scale)}"
    output = run_dir / "merged" / f"{label}.npz"
    if output.exists():
        print(f"{output} exists; nothing to do")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()
    point = np.load(run_dir / "points" / f"{label}.npz")
    summary = json.loads((run_dir / "points" / f"{label}.json").read_text())
    num_shots_run, tau0, delta = summary["num_shots_run"], summary["tau0"], settings["delta"]
    num_gates = len(settings["target_infidelities"]["gates"])

    target_kraus = device_prior.target_gate_set(settings["gate_set"])["kraus"]
    operators, _ = ddd.gauge_fixed_point(load_prior(run_dir, arguments.scale), target_kraus)
    sequences = ddd.design_sequences(num_gates, arguments.N, arguments.L, settings["design_seed"])
    merged_mask = num_shots_run * point["probabilities"] < 5
    log(f"{label}: merging {merged_mask.mean():.1%} of the outcomes (m_run p < 5, m_run = {num_shots_run})", start_time)
    spectrum = ddd.fisher_spectrum(operators, sequences, circuits_per_batch=arguments.circuits_per_batch, merged_outcome_mask=merged_mask)
    context = fisher_dense.ptm_gradient_context(*operators, target_kraus, spectrum["tangent_basis"])

    unmerged_vt = point["element_van_trees_at_run"][0]
    chosen = np.argsort(unmerged_vt)[::-1][:arguments.num_elements]
    gates, rows, columns = point["element_gate"][chosen], point["element_row"][chosen], point["element_column"][chosen]
    gradients = np.stack([context.tangent_gradients(int(gate), [int(row)])[int(column)] for gate, row, column in zip(gates, rows, columns)])
    merged = fisher_dense.quantity_widths(gradients, spectrum["eigendecomposition"], [num_shots_run], [2 * tau0])
    merged_vt = merged["van_trees_sigma"][0, :, 0]
    merged_lan = merged["lan_sigma_one_shot"] / np.sqrt(num_shots_run)
    unmerged_lan = point["element_lan_sigma_one_shot"][chosen] / np.sqrt(num_shots_run)
    result = dict(label=label, num_shots_run=num_shots_run, share_merged=float(merged_mask.mean()), num_elements=int(chosen.size),
                  worst_vt_unmerged=float(unmerged_vt[chosen].max()), worst_vt_merged=float(merged_vt.max()),
                  ratio_vt_median=float(np.median(merged_vt / unmerged_vt[chosen])), ratio_vt_max=float(np.max(merged_vt / unmerged_vt[chosen])),
                  ratio_lan_median=float(np.median(merged_lan / unmerged_lan)), rank_merged=spectrum["eigendecomposition"].rank,
                  seconds=time.perf_counter() - start_time, peak_memory_gigabytes=ddd.peak_memory_gigabytes())
    np.savez(output, elements=chosen, unmerged_vt=unmerged_vt[chosen], merged_vt=merged_vt, unmerged_lan=unmerged_lan, merged_lan=merged_lan)
    output.with_suffix(".json").write_text(json.dumps(result, indent=1))
    log(json.dumps(result), start_time)


def mode_select(arguments):
    """Requirements table, feasibility and the proposed design."""
    import pandas as pd

    run_dir, settings = arguments.run_dir, load_run(arguments.run_dir)
    summaries = {}
    for path in sorted((run_dir / "points").glob("N*_L*_x*.json")):
        summary = json.loads(path.read_text())
        summaries.setdefault((summary["N"], summary["L_max"]), {})[scale_label(summary["scale"])] = summary
    table = []
    for (num_circuits, L_max), by_scale in sorted(summaries.items()):
        row = dict(N=num_circuits, L_max=L_max, m_run=ddd.full_budget_shots(num_circuits, settings["max_total_shots"], settings["max_shots_per_circuit"]))
        for scale, summary in sorted(by_scale.items()):
            row.update({f"m_vT {scale}": summary["m_vT"], f"m_LAN {scale}": summary["m_LAN"], f"m_rate {scale}": summary["m_rate"],
                        f"worst 1.96 vT at m_run {scale}": ddd.Z_95 * summary["worst_vt_at_run"],
                        f"within delta {scale}": summary["within_delta_vt_at_run"], f"regime {scale}": summary["regime"],
                        f"lambda_min/max {scale}": summary["smallest_relative_eigenvalue"], f"rank {scale}": summary["rank"],
                        f"rare outcomes {scale}": summary["share_expected_counts_below_5"], f"minutes {scale}": summary["total_seconds"] / 60})
            row[f"m_vT upper limit {scale}"] = ddd.m_vt_is_upper_limit(summary)
        if {"x1", "x2"} <= set(by_scale):
            feasible, reasons = ddd.is_feasible(by_scale, row["m_run"])
            binding = max(("x1", "x2"), key=lambda scale: by_scale[scale]["m_vT"])
            row.update(feasible=feasible, reasons="; ".join(reasons),
                       margin=row["m_run"] / (1.5 * by_scale[binding]["m_vT"]),
                       margin_is_lower_limit=ddd.m_vt_is_upper_limit(by_scale[binding]),
                       worst_error_at_run=ddd.Z_95 * max(by_scale[scale]["worst_vt_at_run"] for scale in ("x1", "x2")),
                       **{"m_vT ratio x2/x1": by_scale["x2"]["m_vT"] / by_scale["x1"]["m_vT"]})
        else:
            row.update(feasible=False, reasons="missing x1 or x2", margin=np.nan, margin_is_lower_limit=False,
                       worst_error_at_run=np.nan)
        table.append(row)
    frame = pd.DataFrame(table)
    frame.to_csv(run_dir / "requirements.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        columns = [column for column in ["N", "L_max", "m_run", "m_vT x2", "m_vT x1", "m_vT ratio x2/x1", "margin",
                                         "margin_is_lower_limit", "feasible", "worst_error_at_run",
                                         "worst 1.96 vT at m_run x2", "worst 1.96 vT at m_run x1", "within delta x2", "regime x2", "lambda_min/max x2",
                                         "rare outcomes x2", "minutes x2", "reasons"] if column in frame]
        print(frame[columns].to_string(index=False, float_format=lambda value: f"{value:.4g}"))
    complete = [row for row in table if not np.isnan(row["margin"])]
    if not complete:
        print("no design has both x1 and x2 evaluations yet")
        return
    chosen, description = ddd.select_design(complete)
    selection = dict(written_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), rule=description, N=int(chosen["N"]), L_max=int(chosen["L_max"]),
                     m_run=int(chosen["m_run"]), margin=float(chosen["margin"]), margin_is_lower_limit=bool(chosen["margin_is_lower_limit"]),
                     worst_error_at_run=float(chosen["worst_error_at_run"]), feasible=bool(chosen["feasible"]),
                     reasons=chosen["reasons"], design_seed=settings["design_seed"], seq_len_list=ptm_design.seq_len_list(int(chosen["L_max"])))
    (run_dir / "selection.json").write_text(json.dumps(selection, indent=1))
    print(f"proposed design ({description}): N {selection['N']}, L_max {selection['L_max']}, m_run {selection['m_run']}, "
          f"worst 1.96 sigma_vT at m_run {selection['worst_error_at_run']:.3g}, "
          f"margin {'>= ' if selection['margin_is_lower_limit'] else ''}{selection['margin']:.2f}, feasible {selection['feasible']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)

    setup = sub.add_parser("setup", help="snapshot, targets and run settings")
    setup.add_argument("--run-dir", type=Path, required=True)
    source = setup.add_mutually_exclusive_group(required=True)
    source.add_argument("--calibration-raw", type=Path, help="raw Resonance response (device_prior.fetch_resonance_calibration)")
    source.add_argument("--snapshot", type=Path, help="an existing calibration snapshot JSON")
    setup.add_argument("--metric-keys", type=Path, help="metric keys JSON (needed with --calibration-raw)")
    setup.add_argument("--gate-set", default="4QXYCZ", choices=list(device_prior.GATE_SET_NUM_QUBITS))
    setup.add_argument("--qubits", nargs="+", default=["QB1", "QB2", "QB4", "QB5"])
    setup.add_argument("--pairs", nargs="*", default=["QB1-QB2", "QB4-QB5"])
    setup.add_argument("--kraus-rank", type=int, default=4)
    setup.add_argument("--state-rank", type=int, default=4)
    setup.add_argument("--povm-rank", type=int, default=4)
    setup.add_argument("--noise-seed", type=int, default=7)
    setup.add_argument("--design-seed", type=int, default=0)
    setup.add_argument("--delta", type=float, default=1e-2)
    setup.add_argument("--max-total-shots", type=float, default=1e6)
    setup.add_argument("--max-shots-per-circuit", type=float, default=1e4)
    setup.add_argument("--reference-N", type=int, default=DEFAULT_REFERENCE["N"])
    setup.add_argument("--reference-L", type=int, default=DEFAULT_REFERENCE["L"])

    prior = sub.add_parser("prior", help="one rough prior")
    prior.add_argument("--run-dir", type=Path, required=True)
    prior.add_argument("--scale", type=float, required=True)
    prior.add_argument("--max-noise-strength", type=float, default=2.0)

    for name, help_text in [("point", "one evaluation"), ("merged", "rare-outcome check at an evaluated design")]:
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--N", type=int, required=True)
        command.add_argument("--L", type=int, required=True)
        command.add_argument("--scale", type=float, required=True)
        command.add_argument("--circuits-per-batch", type=int, default=128)
        if name == "point":
            command.add_argument("--tau0-only", action="store_true")
        else:
            command.add_argument("--num-elements", type=int, default=200)

    select = sub.add_parser("select", help="requirements table and proposed design")
    select.add_argument("--run-dir", type=Path, required=True)

    arguments = parser.parse_args()
    if arguments.mode == "setup" and arguments.calibration_raw is not None and arguments.metric_keys is None:
        parser.error("--metric-keys is required with --calibration-raw")
    {"setup": mode_setup, "prior": mode_prior, "point": mode_point, "merged": mode_merged, "select": mode_select}[arguments.mode](arguments)


if __name__ == "__main__":
    main()
