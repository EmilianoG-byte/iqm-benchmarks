"""Real-device test, step 3: fit the device data of a pre-registered design, parametric bootstrap, and the results
R1-R5 of the plan. Outputs go to <design-dir>/<data>/ with <data> = "device" (counts.npz of script 32) or "simulated"
(a code test: data simulated from the nominal prior by the `simulate` mode; not part of the device test).

Modes:
- simulate   (code test only) frequencies of the design simulated from the nominal prior -> simulated/counts.npz.
- fit        maximum-likelihood fit from the perturbed target (Kraus operators, POVM and state all perturbed; single
             start): estimate.npz with the operators, final cost, deviance and the optimizer certificate. Stopping
             rule --optimizer: "default" (script 17's T3 setting: 1 nat, 20 outer iterations, relative precision
             1e-3) or "tight" (0.02 nat, 60, 1e-6), whose outputs go to <data>_tight/. On simulated 1Q data the two
             gave the same errors against the truth (max 5.6e-3 vs 5.4e-3), so the faster "default" is used.
- bootstrap  B replicates drawn from the estimate with the same circuits and shots (seed 5000 + b), each refitted
             exactly as the data (same initial point and optimizer settings); replicates/b<b>.npz, resumable.
- analyse    gauge fixing (Hilbert-space unitary closest to the target, gates only, as in all simulations) and
             R1  bootstrap pairs (element, replicate) within delta of the estimate, and the fraction of elements with
                 1.96 s_f <= delta (s_f: bootstrap standard deviation; the pre-registered test is R1 >= 95%);
             R2  s_f against the Fisher widths: van Trees at the two priors (pre-registered, design_widths.npz) and at
                 the estimate, LAN at the estimate; predicted versus bootstrap fraction within delta;
             R4  average gate infidelity and incoherent weight 1 - mu_1 per gate, state and POVM infidelity of the
                 gauge-fixed estimate, against the calibration targets and the priors;
             R5  deviance of the data fit against the bootstrap deviances (goodness of fit);
             diagnosis: if R1 fails, the near-GL-gauge test at the estimate (`ptm_design.gl_gauge_residuals`).
             -> analysis.json, analysis.npz.
- transfer   R3: the design scan and budget rule of script 31 at the estimate (its own tau_0); compares the design
             one would choose knowing the estimate with the pre-registered one -> transfer.json.

Deviance: D = 2 m sum_c sum_i f_ci log(f_ci / p_ci), the likelihood-ratio statistic of the fit against the saturated
model (each circuit its own distribution).

Usage:
    python 33_device_fit_bootstrap.py fit       --design-dir <dir> [--data device]
    python 33_device_fit_bootstrap.py bootstrap --design-dir <dir> --num-replicates 100
    python 33_device_fit_bootstrap.py analyse   --design-dir <dir>
    python 33_device_fit_bootstrap.py transfer  --design-dir <dir>
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from scipy.stats import norm

jax.config.update("jax_enable_x64", True)

import ptm_design as pdz
import device_prior
import device_design
from mGST import gauge_analysis as ga
from mGST.simulate import (compute_probability_matrices, generate_sequence_indices, get_perturbed_compressed_povm_tensor,
                           get_perturbed_compressed_state_tensor, run_optimization_workflow)
from mGST.typing import OperatorSchedule, TrustRegionOptions
from mGST.utility_functions_comparisons import (get_compressed_perturbed_kraus_from_superop, get_target_operators_gate_set_name,
                                                kraus_tensor_to_mgst)

NUM_GATES = {"1QXYI": 3, "2QXYICZ": 6}
INITIAL_POINT_SEED, SPAM_PERTURBATION = 42, 0.1
BOOTSTRAP_SEED_OFFSET = 5000
OPTIMIZER_SETTINGS = {"default": dict(num_outer=20, absolute_tolerance=1.0, relative_precision=1e-3),     # script 17 (T3 refits)
                      "tight": dict(num_outer=60, absolute_tolerance=0.02, relative_precision=1e-6)}     # script 17 --tag tight
SIMULATION_SEED = 4242


class Problem:
    """Everything fixed by the pre-registered design: circuits, shots, targets, initial point, optimizer options."""

    def __init__(self, design_dir, data, optimizer="default"):
        self.design_dir, self.data, self.optimizer = Path(design_dir), data, optimizer
        self.out_dir = self.design_dir / (data if optimizer == "default" else f"{data}_{optimizer}")
        self.design = json.loads((self.design_dir / "design.json").read_text())
        spec = self.design["design"]
        self.gate_set, self.kraus_rank, self.delta = self.design["gate_set"], self.design["kraus_rank"], self.design["delta"]
        self.num_gates, self.num_shots = NUM_GATES[self.gate_set], int(spec["num_shots"])
        self.indices_dict = generate_sequence_indices(num_gates=self.num_gates, num_circuits=spec["N"], seq_len_list=spec["seq_len_list"],
                                                      seed=spec["design_seed"])
        self.indices = self.indices_dict["gate_indices"]
        self.gates = pdz.pad_sequences(self.indices)
        target, _ = get_target_operators_gate_set_name(gate_set_name=self.gate_set)
        self.target = {key: jnp.asarray(value) for key, value in target.items()}
        self.dim = int(self.target["kraus"].shape[-1])
        self.target_ptms = pdz.pauli_transfer_matrices(self.target["kraus"])
        self.target_superops = {"kraus": kraus_tensor_to_mgst(self.target["kraus"]), "povm": self.target["povm"], "state": self.target["state"]}
        priors = np.load(self.design_dir / "priors.npz")
        self.priors = {name: tuple(jnp.asarray(priors[f"{name}_{key}"]) for key in ("kraus", "povm", "state")) for name in ("nominal", "high")}
        self.initial_point = self._perturbed_target()
        tr_options = TrustRegionOptions(num_iterations=5, verbose=False, verbose_cg=False, num_iterations_cg=10, tol_grad=1e-8,
                                        radius_heuristic="typical_distance")
        settings = OPTIMIZER_SETTINGS[optimizer]
        schedule = OperatorSchedule.default(settings["num_outer"], tr_options)
        self.optimizer_options = {"schedule": {op: schedule for op in ["povm", "kraus", "state"]}, "num_iterations_outer": settings["num_outer"],
                                  "relative_precision": settings["relative_precision"], "global_gradient_norm_tol": 1e-10, "noise_threshold": None,
                                  "compute_least_squares": 1, "optimization_verbose": False, "absolute_tolerance": settings["absolute_tolerance"]}

    def _perturbed_target(self):
        """Perturbed target: Kraus operators = random Kraus set (a = 0.1) composed with the target, polar-projected
        (rank kraus_rank); state and POVM = target after a random channel of strength 0.1, full rank d. No operator is
        (close to) zero."""
        kraus = get_compressed_perturbed_kraus_from_superop(superop=self.target_superops["kraus"], rank=self.kraus_rank,
                                                            seed=INITIAL_POINT_SEED, project_to_isometry=True)["kraus_tensor"]
        state = get_perturbed_compressed_state_tensor(self.target["state"].reshape(self.dim, self.dim), rank=self.dim,
                                                      epsilon=SPAM_PERTURBATION, seed=INITIAL_POINT_SEED)
        povm = get_perturbed_compressed_povm_tensor(self.target["povm"].reshape(self.dim, self.dim, self.dim), rank=self.dim,
                                                    epsilon=SPAM_PERTURBATION, seed=INITIAL_POINT_SEED)
        return {"kraus": jnp.asarray(kraus), "povm": jnp.asarray(povm), "state": jnp.asarray(state)}

    def load_frequencies(self):
        """Frequencies (num_povm, N) of the data of this run, checking the shots per circuit."""
        data = np.load(self.design_dir / "simulated" / "counts.npz" if self.data == "simulated" else self.design_dir / "counts.npz")
        if not np.all(data["shots"] == self.num_shots):
            raise ValueError(f"shots per circuit {np.unique(data['shots'])} differ from the design's {self.num_shots}")
        return np.asarray(data["frequencies"])

    def fit(self, frequencies):
        """Maximum-likelihood fit (Riemannian trust region, log-likelihood) from the perturbed target. The nominal
        prior is passed as `operators_psd_true` only because the function requires it; it is not used with given data."""
        placeholder = dict(zip(("kraus", "povm", "state"), self.priors["nominal"]))
        result = run_optimization_workflow(num_shots=self.num_shots, init_operators=self.initial_point, operators_psd_true=placeholder,
                                           target_superops=self.target_superops, optimization_options=self.optimizer_options,
                                           use_log_likelihood=True, indices_dict=self.indices_dict,
                                           probability_matrices={"exact": jnp.asarray(frequencies), "sampled": jnp.asarray(frequencies)},
                                           gauge_optimize=False)
        operators = tuple(jnp.asarray(result["optimized_operators"][key]) for key in ("kraus", "povm", "state"))
        return operators, result

    def deviance(self, operators, frequencies):
        """D = 2 m sum_c sum_i f_ci log(f_ci / p_ci) (zero-frequency terms vanish)."""
        frequencies_by_circuit = np.asarray(frequencies).T
        probabilities = np.asarray(ga._circuit_probabilities(*operators, self.gates))
        positive = frequencies_by_circuit > 0
        return float(2 * self.num_shots * np.sum(frequencies_by_circuit[positive] * np.log(frequencies_by_circuit[positive] / probabilities[positive])))

    def gauge_fixed_elements(self, operators):
        """Gauge-fixed operators and the flattened PTM elements of all gates (constant rows included)."""
        gauge_fixed, _ = pdz.gauge_fix_to_target(*operators, self.target_ptms)
        return gauge_fixed, np.asarray(pdz.pauli_transfer_matrices(gauge_fixed[0])).reshape(-1)


def prepare_point_tolerant(operators, target_ptms):
    """`ptm_design.prepare_point`, but if the small Choi eigenvalues are degenerate (an estimate at the positivity
    boundary) the rate gradients are replaced by a zero row and flagged; only the PTM widths are needed here."""
    try:
        return dict(pdz.prepare_point(operators, target_ptms), rates_available=True)
    except ValueError as error:
        (kraus, povm, state), info = pdz.gauge_fix_to_target(*operators, target_ptms)
        T = np.asarray(ga.tangent_space_basis(kraus, povm, state))
        D_all = pdz.gauge_fixed_ptm_gradient(kraus, povm, state, target_ptms) @ T
        keep = np.linalg.norm(D_all, axis=1) > 1e-10
        print(f"rates unavailable at this point ({error}); PTM widths only", flush=True)
        return dict(operators=(kraus, povm, state), gauge_info=info, T=T, D=D_all[keep], keep=keep,
                    mu_small=np.ones(1), D_rate=np.zeros((1, T.shape[1])), rates_available=False)


def save_fit(path, operators, result, deviance, extra=None):
    np.savez(path, kraus=np.asarray(operators[0]), povm=np.asarray(operators[1]), state=np.asarray(operators[2]),
             final_cost=float(result["cost_fn_history"]["main"][-1]), reason=str(result["convergence_reason"]),
             cost_history=np.asarray(result["cost_fn_history"]["main"]), deviance=deviance, **(extra or {}))


def load_operators(path):
    data = np.load(path)
    return tuple(jnp.asarray(data[key]) for key in ("kraus", "povm", "state"))


def mode_simulate(problem):
    problem.out_dir.mkdir(parents=True, exist_ok=True)
    probabilities = compute_probability_matrices(*problem.priors["nominal"], gate_indices=problem.indices, num_shots=problem.num_shots,
                                                 seed=SIMULATION_SEED)
    frequencies = np.asarray(probabilities["sampled"])
    np.savez(problem.out_dir / "counts.npz", frequencies=frequencies, counts=frequencies * problem.num_shots,
             shots=np.full(frequencies.shape[1], problem.num_shots))
    print(f"simulated {frequencies.shape[1]} circuits x {problem.num_shots} shots from the nominal prior -> {problem.out_dir / 'counts.npz'}")


def mode_fit(problem):
    problem.out_dir.mkdir(parents=True, exist_ok=True)
    frequencies = problem.load_frequencies()
    started = time.time()
    operators, result = problem.fit(frequencies)
    deviance = problem.deviance(operators, frequencies)
    certificate = pdz.optimizer_shift_certificate(operators, frequencies.T, problem.num_shots, problem.indices, problem.target_ptms)
    initial_deviance = problem.deviance(tuple(problem.initial_point.values()), frequencies)
    save_fit(problem.out_dir / "estimate.npz", operators, result, deviance,
             extra=dict(remaining_gain=certificate["remaining_gain"], shift_in_sigma=certificate["shift_in_sigma"],
                        initial_deviance=initial_deviance, seconds=time.time() - started))
    print(f"fit: {time.time() - started:.0f}s, {result['convergence_reason']}; deviance {initial_deviance:.1f} (initial point) -> {deviance:.1f} "
          f"({frequencies.shape[1]} circuits x {frequencies.shape[0] - 1} independent outcomes = {frequencies.shape[1] * (frequencies.shape[0] - 1)} "
          f"data degrees of freedom); certificate: remaining gain {certificate['remaining_gain']:.3f} nats, "
          f"max shift {certificate['shift_in_sigma'].max():.2f} sigma", flush=True)


def mode_bootstrap(problem, num_replicates, first):
    estimate = load_operators(problem.out_dir / "estimate.npz")
    replicate_dir = problem.out_dir / "replicates"
    replicate_dir.mkdir(parents=True, exist_ok=True)
    for replicate in range(first, first + num_replicates):
        path = replicate_dir / f"b{replicate}.npz"
        if path.exists():
            continue
        started = time.time()
        frequencies = np.asarray(compute_probability_matrices(*estimate, gate_indices=problem.indices, num_shots=problem.num_shots,
                                                              seed=BOOTSTRAP_SEED_OFFSET + replicate)["sampled"])
        operators, result = problem.fit(frequencies)
        deviance = problem.deviance(operators, frequencies)
        save_fit(path, operators, result, deviance, extra=dict(sampled=frequencies, seconds=time.time() - started))
        print(f"replicate {replicate}: {time.time() - started:.0f}s, deviance {deviance:.1f}, {result['convergence_reason']}", flush=True)


def mode_analyse(problem):
    delta, m = problem.delta, problem.num_shots
    estimate = load_operators(problem.out_dir / "estimate.npz")
    estimate_file = np.load(problem.out_dir / "estimate.npz")
    replicate_paths = sorted((problem.out_dir / "replicates").glob("b*.npz"), key=lambda p: int(p.stem[1:]))
    if not replicate_paths:
        raise SystemExit("no bootstrap replicates; run the bootstrap mode first")

    point = prepare_point_tolerant(estimate, problem.target_ptms)
    keep = point["keep"]
    design_widths = np.load(problem.design_dir / "design_widths.npz")
    if not np.array_equal(design_widths["keep"], keep):
        raise ValueError("the non-constant elements at the estimate differ from those of the design")
    gauge_fixed_estimate, elements_estimate = problem.gauge_fixed_elements(estimate)
    elements_estimate = elements_estimate[keep]
    replicate_elements, replicate_deviances = [], []
    for path in replicate_paths:
        replicate_elements.append(problem.gauge_fixed_elements(load_operators(path))[1][keep])
        replicate_deviances.append(float(np.load(path)["deviance"]))
    errors = np.array(replicate_elements) - elements_estimate                  # (replicates, elements)
    bootstrap_sd = errors.std(axis=0, ddof=1)
    bootstrap_bias = errors.mean(axis=0)

    # R1
    pairs_within = float(np.mean(np.abs(errors) <= delta))
    elements_within = float(np.mean(device_design.Z_95 * bootstrap_sd <= delta))
    # R2
    tau0_estimate = device_design.reference_prior_width(point, problem.design["reference_N"], delta)
    at_estimate = device_design.element_predictions(point, problem.indices, m, 2 * tau0_estimate, delta)
    widths = {"vT high prior": design_widths["high_sigma_vt"], "vT nominal prior": design_widths["nominal_sigma_vt"],
              "vT estimate": at_estimate["sigma_vt"], "LAN estimate": at_estimate["sigma_lan"], "LAN high prior": design_widths["high_sigma_lan"]}
    within = lambda sigma: float(np.mean(2 * norm.cdf(delta / sigma) - 1))
    r2 = {name: {"median s/sigma": float(np.median(bootstrap_sd / sigma)), "predicted fraction within delta": within(sigma),
                 "worst 1.96 sigma": float(device_design.Z_95 * sigma.max())} for name, sigma in widths.items()}
    # R4
    kraus_fixed = np.asarray(gauge_fixed_estimate[0])
    r4 = {"gate infidelity estimate": device_prior.average_gate_infidelities(kraus_fixed, np.asarray(problem.target["kraus"])).tolist(),
          "gate infidelity target (calibration)": problem.design["target_infidelities"]["gates"],
          "incoherent weight estimate": (1 - np.asarray(pdz.choi_eigenvalues(gauge_fixed_estimate[0]))[:, 0]).tolist(),
          "incoherent weight nominal prior": problem.design["prior_reports"]["nominal"]["incoherent_weight_per_gate"],
          "state infidelity estimate": device_prior.state_infidelity(gauge_fixed_estimate[2]),
          "state infidelity target": problem.design["target_infidelities"]["state"],
          "povm infidelity estimate": device_prior.povm_infidelity(gauge_fixed_estimate[1]),
          "povm infidelity target": problem.design["target_infidelities"]["povm"],
          # state and POVM errors trade against each other under the (non-unitary) gauge; their sum is the robust number
          "spam infidelity sum estimate": device_prior.state_infidelity(gauge_fixed_estimate[2]) + device_prior.povm_infidelity(gauge_fixed_estimate[1]),
          "spam infidelity sum target": problem.design["target_infidelities"]["state"] + problem.design["target_infidelities"]["povm"]}
    # R5
    data_deviance = float(estimate_file["deviance"])
    bootstrap_deviances = np.array(replicate_deviances)
    r5 = {"data deviance": data_deviance, "bootstrap deviance mean": float(bootstrap_deviances.mean()),
          "bootstrap deviance sd": float(bootstrap_deviances.std(ddof=1)),
          "z": float((data_deviance - bootstrap_deviances.mean()) / bootstrap_deviances.std(ddof=1)),
          "fraction of bootstrap deviances above the data": float(np.mean(bootstrap_deviances >= data_deviance))}
    analysis = {"data": problem.data, "num_replicates": len(replicate_paths), "delta": delta, "num_elements": int(keep.sum()),
                "rates_available_at_estimate": point["rates_available"], "tau0_estimate": tau0_estimate,
                "R1": {"pairs within delta": pairs_within, "elements with 1.96 s <= delta": elements_within,
                       "worst 1.96 s": float(device_design.Z_95 * bootstrap_sd.max()), "passed (pairs >= 0.95)": pairs_within >= 0.95,
                       "pre-registered prediction (vT high prior)": problem.design["predictions"]["high"]["within_delta_vt"]},
                "R2": r2, "R4": r4, "R5": r5,
                "certificate": {"remaining gain (nats)": float(estimate_file["remaining_gain"]),
                                "max shift (sigma)": float(np.max(estimate_file["shift_in_sigma"]))}}
    if pairs_within < 0.95:
        fisher = pdz.fisher_decomposition(*point["operators"], problem.indices, basis=point["T"])
        weakest = np.arange(max(0, fisher["rank"] - 40), fisher["rank"])
        residuals = pdz.gl_gauge_residuals(point, fisher, weakest)
        analysis["diagnosis"] = {"near-GL-gauge directions among the 40 weakest (residual < 1e-2)": int(np.sum(residuals < 1e-2)),
                                 "smallest residuals": np.sort(residuals)[:10].tolist()}
    (problem.out_dir / "analysis.json").write_text(json.dumps(analysis, indent=1, default=float))
    np.savez(problem.out_dir / "analysis.npz", elements_estimate=elements_estimate, errors=errors, bootstrap_sd=bootstrap_sd,
             bootstrap_bias=bootstrap_bias, bootstrap_deviances=bootstrap_deviances, **{f"sigma {k}": v for k, v in widths.items()})
    print(json.dumps(analysis, indent=1, default=float))


def mode_transfer(problem):
    """R3: the design one would choose at the estimate, by the same scan and budget rule."""
    design = problem.design
    estimate = load_operators(problem.out_dir / "estimate.npz")
    point = prepare_point_tolerant(estimate, problem.target_ptms)
    tau0 = device_design.reference_prior_width(point, design["reference_N"], problem.delta)
    budget = design["budget"]
    requirements, rows, meta = device_design.scan_requirements(point, tau0, design["grid"]["N_list"], design["grid"]["L_list"],
                                                              design["design"]["design_seed"], problem.delta, design["margin"],
                                                              scan_path=problem.out_dir / "scan_estimate.npz", label="estimate", **budget)
    chosen, selection = device_design.select_design(requirements, rows, meta, **budget)
    prior_requirements = __import__("pandas").read_csv(problem.design_dir / "requirements_high.csv")
    merged = requirements[["L_max", "N", "m vT"]].merge(prior_requirements[["L_max", "N", "m vT"]], on=["L_max", "N"], suffixes=(" estimate", " high prior"))
    merged["ratio prior / estimate"] = merged["m vT high prior"] / merged["m vT estimate"]
    print(merged.round(2).to_string(index=False))
    transfer = {"tau0_estimate": tau0, "selection": selection, "chosen at estimate": {"L_max": int(chosen["L_max"]), "N": int(chosen["N"]),
                "m design": float(chosen["m design (recipe)"])}, "pre-registered": design["design"],
                "median ratio m_vT(high prior) / m_vT(estimate)": float(merged["ratio prior / estimate"].median()),
                "range of the ratio": [float(merged["ratio prior / estimate"].min()), float(merged["ratio prior / estimate"].max())]}
    (problem.out_dir / "transfer.json").write_text(json.dumps(transfer, indent=1, default=float))
    print(json.dumps(transfer, indent=1, default=float))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["simulate", "fit", "bootstrap", "analyse", "transfer"])
    parser.add_argument("--design-dir", type=Path, required=True)
    parser.add_argument("--data", choices=["device", "simulated"], default="device")
    parser.add_argument("--num-replicates", type=int, default=100)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--optimizer", choices=list(OPTIMIZER_SETTINGS), default="default",
                        help="stopping rule of the trust-region fits (outputs of 'tight' go to <data>_tight/)")
    args = parser.parse_args()
    if args.mode == "simulate":
        args.data, args.optimizer = "simulated", "default"
    problem = Problem(args.design_dir, args.data, args.optimizer)
    {"simulate": lambda: mode_simulate(problem), "fit": lambda: mode_fit(problem),
     "bootstrap": lambda: mode_bootstrap(problem, args.num_replicates, args.first),
     "analyse": lambda: mode_analyse(problem), "transfer": lambda: mode_transfer(problem)}[args.mode]()


if __name__ == "__main__":
    main()
