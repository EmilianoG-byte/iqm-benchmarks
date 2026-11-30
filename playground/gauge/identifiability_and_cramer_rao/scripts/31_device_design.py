"""Real-device test, step 1: design (N circuits, m shots per circuit, L_max) from a rough prior built from calibration
numbers, under a shot budget. Fisher information only; nothing is fitted and nothing is sent to the device.

Recipe (TRANSFERABILITY.md Section 4, with the user's choices for the device test):
1. Priors (`device_prior.rough_prior_from_calibration`): "nominal" matches the calibration infidelities, "high" has
   every infidelity x --high-scale (default 2; TRANSFERABILITY 3.2: the noisier design held up to about 1.4x in noise
   strength, about 2x in infidelity).
2. Design scan at the high prior over L_max x N with design seed --design-seed, van Trees widths with tau = 2 tau_0,
   tau_0 from `ptm_design.prior_width` at a reference design (N = 400 at 2Q as in the simulations; 2 x the
   identifiability threshold at 1Q).
3. Criterion and budget rule: `device_design` (m_design = --margin x m_vT; smallest feasible N). m_LAN, m_rate and the
   regime are reported as context only (TRANSFERABILITY 3.2: the rate rule gave false alarms).
4. Check at the nominal prior for the chosen design (m_design is raised if the nominal prior needs more).
5. Pre-registration: design.json with the snapshot, priors, design, and the predicted per-element widths and fraction
   of elements within delta, written before any device data exist.

Usage:
    python 31_device_design.py --calibration <snapshot.json> --gate-set 1QXYI --qubits QB5 --kraus-rank 2 --out-dir <dir>
    python 31_device_design.py --calibration <snapshot.json> --gate-set 2QXYICZ --qubits QB5 QB6 --kraus-rank 4 --out-dir <dir>
Runtime: about 30 s at 1Q; about 20-60 s per design at 2Q (24 designs by default).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import jax.numpy as jnp

import ptm_design as pdz
import device_prior
import device_design
from mGST.utility_functions_comparisons import get_target_operators_gate_set_name

DEFAULT_GRIDS = {"1QXYI": dict(L_list=[16, 24, 32, 48, 64], N_multiples=[2, 4, 8]),
                 "2QXYICZ": dict(L_list=[14, 18, 23, 28, 36, 48], N_list=[300, 400, 600, 1000])}
TWO_QUBIT_REFERENCE_N = 400


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--calibration", type=Path, required=True, help="calibration snapshot JSON (device_prior.load_calibration_snapshot)")
    parser.add_argument("--gate-set", choices=list(DEFAULT_GRIDS), required=True)
    parser.add_argument("--qubits", nargs="+", required=True, help="physical qubit names, logical qubit 0 first")
    parser.add_argument("--kraus-rank", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--L-list", type=int, nargs="+", default=None)
    parser.add_argument("--N-list", type=int, nargs="+", default=None)
    parser.add_argument("--design-seed", type=int, default=0)
    parser.add_argument("--noise-seed", type=int, default=7)
    parser.add_argument("--high-scale", type=float, default=2.0)
    parser.add_argument("--margin", type=float, default=1.5)
    parser.add_argument("--delta", type=float, default=1e-2)
    parser.add_argument("--max-total-shots", type=float, default=1e6)
    parser.add_argument("--max-shots-per-circuit", type=float, default=1e4)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    snapshot = device_prior.load_calibration_snapshot(args.calibration)
    targets = device_prior.target_infidelities(snapshot, args.qubits, args.gate_set)
    print(f"target infidelities: gates {np.round(targets['gates'], 5)}, state {targets['state']:.4f}, povm {targets['povm']:.4f}", flush=True)
    priors, reports = {}, {}
    for name, scale in [("nominal", 1.0), ("high", args.high_scale)]:
        priors[name], reports[name] = device_prior.rough_prior_from_calibration(targets, args.gate_set, args.kraus_rank, args.noise_seed, scale)
        print(f"prior {name}: gate strengths {np.round(reports[name]['gate_noise_strengths'], 4)}, "
              f"1 - mu_1 {np.round(reports[name]['incoherent_weight_per_gate'], 5)}", flush=True)
    np.savez(args.out_dir / "priors.npz", **{f"{name}_{key}": np.asarray(op) for name, ops in priors.items()
                                             for key, op in zip(("kraus", "povm", "state"), ops)})

    target, _ = get_target_operators_gate_set_name(gate_set_name=args.gate_set)
    target_ptms = pdz.pauli_transfer_matrices(jnp.asarray(target["kraus"]))
    num_gates = int(target["kraus"].shape[0])
    points = {name: pdz.prepare_point(ops, target_ptms) for name, ops in priors.items()}

    grid = DEFAULT_GRIDS[args.gate_set]
    L_list = args.L_list or grid["L_list"]
    threshold = None
    if args.gate_set != "2QXYICZ":
        threshold, full_rank = device_design.identifiability_threshold(points["high"], L_max=14, candidate_numbers_of_circuits=range(10, 201, 5), seed=args.design_seed)
        print(f"identifiability threshold: N = {threshold} (Fisher rank {full_rank})", flush=True)
    N_list = args.N_list or grid.get("N_list") or [multiple * threshold for multiple in grid["N_multiples"]]
    reference_N = TWO_QUBIT_REFERENCE_N if args.gate_set == "2QXYICZ" else 2 * threshold
    tau0 = {name: device_design.reference_prior_width(point, reference_N, args.delta) for name, point in points.items()}
    print(f"tau_0: nominal {tau0['nominal']:.3e}, high {tau0['high']:.3e} (reference N = {reference_N}, L_max = 14); N list {N_list}", flush=True)

    budget = dict(max_total_shots=args.max_total_shots, max_shots_per_circuit=args.max_shots_per_circuit)
    requirements, rows, meta = device_design.scan_requirements(points["high"], tau0["high"], N_list, L_list, args.design_seed, args.delta,
                                                              args.margin, scan_path=args.out_dir / "scan_high.npz",
                                                              label=f"{args.gate_set} high prior", **budget)
    regime_label, bias_cap = pdz.regime(meta["mu_small"], num_gates, args.delta)
    print(requirements[["L_max", "N", "m LAN", "m vT", "m rate", "m design (recipe)", "N m (recipe, 1e6)", "within budget", "estimable %"]]
          .round(2).to_string(index=False), flush=True)
    print(f"regime at the high prior: {regime_label} (bias cap {bias_cap:.2e}); not used for the decision", flush=True)
    chosen, selection = device_design.select_design(requirements, rows, meta, **budget)
    L_max, N = int(chosen["L_max"]), int(chosen["N"])
    indices = device_design.design_indices(num_gates, N, L_max, args.design_seed)

    # check at the nominal prior, with its own tau = 2 tau_0
    nominal = points["nominal"]
    fisher_nominal = pdz.fisher_decomposition(*nominal["operators"], indices, basis=nominal["T"])
    vt_nominal = pdz.element_widths(nominal["D"], fisher_nominal, device_design.SHOT_GRID, [2 * tau0["nominal"]], eps=args.delta)["sigma_vt"][0].max(axis=0)
    m_vt_nominal = pdz.required_shots(device_design.Z_95 * vt_nominal, device_design.SHOT_GRID, args.delta)
    m_design = max(float(chosen["m design (recipe)"]), args.margin * m_vt_nominal)
    m_run = int(min(args.max_shots_per_circuit, args.max_total_shots / N, np.ceil(m_design / 50) * 50))
    print(f"chosen ({selection}): L_max {L_max}, N {N}; m_vT high {chosen['m vT']:.0f}, nominal {m_vt_nominal:.0f}; "
          f"m_design {m_design:.0f}; run m = {m_run}, total {N * m_run / 1e6:.3f}e6 shots", flush=True)

    predictions = {name: device_design.element_predictions(points[name], indices, m_run, 2 * tau0[name], args.delta) for name in points}
    for name, prediction in predictions.items():
        print(f"predicted at m = {m_run}, {name} prior: fraction of elements within delta vT {prediction['within_delta_vt']:.3f}, "
              f"LAN {prediction['within_delta_lan']:.3f}; worst 1.96 sigma vT {device_design.Z_95 * prediction['worst_vt']:.2e}, "
              f"LAN {device_design.Z_95 * prediction['worst_lan']:.2e}; estimable {100 * prediction['estimable_fraction']:.1f}%", flush=True)
    np.savez(args.out_dir / "design_widths.npz", keep=points["high"]["keep"],
             **{f"{name}_{key}": prediction[key] for name, prediction in predictions.items() for key in ("sigma_vt", "sigma_lan")})
    requirements.to_csv(args.out_dir / "requirements_high.csv", index=False)

    design = {
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "calibration": str(args.calibration), "snapshot": snapshot,
        "gate_set": args.gate_set, "qubits": args.qubits, "kraus_rank": args.kraus_rank, "noise_seed": args.noise_seed,
        "high_scale": args.high_scale, "margin": args.margin, "delta": args.delta, "budget": budget,
        "grid": {"L_list": L_list, "N_list": N_list},
        "target_infidelities": {key: np.asarray(value).tolist() for key, value in targets.items()}, "prior_reports": reports,
        "tau0": tau0, "identifiability_threshold": threshold, "reference_N": reference_N,
        "regime_high": regime_label, "bias_cap_high": bias_cap, "selection": selection,
        "design": {"L_max": L_max, "N": N, "design_seed": args.design_seed, "seq_len_list": pdz.seq_len_list(L_max), "num_shots": m_run},
        "m": {"vT_high": float(chosen["m vT"]), "vT_nominal": float(m_vt_nominal), "LAN_high": float(chosen["m LAN"]),
              "rate_high": float(chosen["m rate"]), "design": m_design},
        "predictions": {name: {key: value for key, value in prediction.items() if not isinstance(value, np.ndarray)}
                        for name, prediction in predictions.items()},
    }
    (args.out_dir / "design.json").write_text(json.dumps(design, indent=1, default=float))
    print(f"wrote {args.out_dir / 'design.json'} ({time.time() - started:.0f}s)")


if __name__ == "__main__":
    main()
