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
             --design N L rehearses a design other than the selected one (the budget scan, FOUR_QUBIT_DEVICE.md 7.16):
             N, L_max and m_run are read from the design run's evaluation <design run>/points/N<N>_L<L>_x2.json.
             --copy-truth-from <rehearsal> copies the truth (priors/x2.npz, .json) and tau_0 (tau0_x2.json) of another
             rehearsal folder instead of rebuilding them; it refuses unless the two folders have the same design-run
             settings and truth seed, the only inputs of both. The point at the new design is still needed.
             Two options of UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md (2026-12-18):
             --incoherent-scale k  (A1; needs --copy-truth-from) the copied truth with the incoherent part of every gate
                             scaled by k (`ptm_design.scale_incoherent_part`; SPAM unchanged). Setup checks the result
                             and writes nothing if a check fails (`incoherent_scale_checks`); the fit mode refuses a
                             folder whose checks did not pass. tau_0 stays that of the unscaled truth (it enters only the
                             widths used in the analysis).
             --design-seed s  (A2) the circuits drawn with design seed s instead of the design run's. With
                             --copy-truth-from the design seed may differ from the source folder's (the truth does not
                             depend on it); tau_0 is then that of the source's design seed. The fit mode compares with
                             widths of a points file only if that file was evaluated at the folder's design seed.
             One option of the validation C (UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md, 2026-12-29):
             --truth-scale s  the truth is the prior at s x the calibration infidelities (same noise seed, so the same
                             noise directions, other size) instead of x2; run.json records "truth_scale" and the fit and
                             bootstrap modes then read priors/x<s>.npz. Build it with
                                 python 34_device_design_4q.py prior --run-dir <rehearsal> --scale <s>
                             Not combined with --copy-truth-from (which copies an x2 truth). The "design prior" widths
                             in the fit JSON's predictions stay those of the x2 design prior.
3. fit       one dataset (--dataset k, sampling seed 1000 + k) from the truth at the selected design, fitted with the
             device fit; saves the estimate, the trajectory, the deviances at the estimate and at the truth, and the
             errors of all gauge-fixed PTM elements against the truth -> <rehearsal>/fits/d<k>_<settings>.npz and .json.
             The JSON holds the convergence numbers of the checkpoint-2 criteria (FOUR_QUBIT_DEVICE.md Section 4).
             --truth selects a truth outside the rank-4 model (FOUR_QUBIT_DEVICE.md 7.9); the fit is unchanged:
               model       the rank-4 rehearsal truth (default; the checkpoint-2 fits)
               gates       every gate raised to Kraus rank --truth-gate-rank (default 16) with the same coherent error
                           and incoherent weight (`ptm_design.controlled_rank_gate_set`); state and POVM of the
                           rehearsal truth (rank 4)                                              -> test A
               gates_spam  as gates, plus a full-rank state and POVM of independent per-qubit preparation and readout
                           errors at 2x the calibration (`device_prior.product_spam_from_calibration`) -> test B
             Outputs of a non-default truth are labelled d<k>_<settings>_<truth>_k<rank>; they also hold the truth's
             operators, its rank report and the deviance of the truth truncated to the model ranks.
             --freeze-outer k (default 1, `device_fit.FREEZE_OUTER_ITERATIONS`): state and POVM held fixed during the
             first k outer iterations (STATE_COLLAPSE 6.5); labels get the suffix _fz<k>. The checkpoint-2 fits and
             tests A and B (files without the suffix) are --freeze-outer 0.
             The two diagnostic fits for the systematic error of the one-qubit gates (FOUR_QUBIT_DEVICE.md 7.8):
             --exact          test 1: the truth's exact outcome probabilities in place of sampled frequencies (no
                              sampling noise); m_run stays in the cost. --dataset is then unused; label exact_<settings>.
             --shot-factor F  test 2: F * m_run shots per circuit, in the sampling and in the cost (simulation only,
                              outside the device budget at F > 1); label suffix _m<F>x. The predictions in the JSON then
                              use the widths at m_run divided by sqrt(F): exact for LAN, approximate for van Trees,
                              whose prior term does not scale with m.
             Both store the Kraus operators after every Kraus block (trajectory_kraus in the npz), so that the incoherent
             weight can be followed along the optimization: test 1 converges further than a sampled fit, because its
             reducible cost goes to 0 (see `matched_stopping_iteration` in script 45).
             Every fit JSON holds "systematic": incoherent weight per gate (estimate, truth, ratio) and the extra decay
             of the survival entries per gate (`systematic_error_summary`).
             --start truth    the truth-start test (FOUR_QUBIT_DEVICE.md 7.19): the fit starts from the rank-4 truth
                              instead of the perturbed target (`device_fit.perturbed_target`); data, settings, freeze and
                              stopping rule unchanged, so its deviance compares directly with the cold-start fit of the
                              same label without _ts. Does the fit stay at the truth, or move to the cold-start fit's
                              biased point, and at which deviance? Only with --truth model and sampled data (from the
                              truth with exact data it would start at the optimum). Label suffix _ts (before _fz<k>);
                              stores the Kraus operators after every Kraus block, like the diagnostic fits.
             --settings strict  the stopping-rule check (FOUR_QUBIT_DEVICE.md 7.21): relative rule 1e-4 instead of 1e-3,
                              cap of 40 outer iterations (`device_fit.OPTIMIZER_SETTINGS`); label d<k>_strict...; every
                              setting other than T3 stores the Kraus operators after every Kraus block.
             --keep-trajectory  store the Kraus operators after every Kraus block in any fit (the depth test, 7.21).
4. bootstrap one parametric bootstrap replicate of a rehearsal fit (FOUR_QUBIT_DEVICE.md 7.12): data simulated from the
             estimate of --source (a fit in <rehearsal>/fits, e.g. d0_T3_fz1) with sampling seed 5000 + 100 k + r
             (k: the source's dataset, r: --replicate), fitted exactly as the source fit (same start, settings and
             freeze). Saves the errors of all gauge-fixed PTM elements against the source estimate (what the device
             bootstrap sees) and against the truth, and the incoherent weights of both comparisons
             -> <rehearsal>/fits/bootstrap/<source>_r<r>.npz and .json. Analysis: script 46.
             A source fitted at F times the shots (--shot-factor F, e.g. d0_T3_m10x_fz1) is resampled at its own
             F * m_run shots (FOUR_QUBIT_DEVICE.md 7.27, analysis script 54); its replicates use the seeds
             5000 + 10000 (F - 1) + 100 k + r, apart from those of the F = 1 source of the same dataset.
             --keep-trajectory stores the Kraus operators after every Kraus block, as in the fit mode.
             n_id for the likelihood ratio comes from <rehearsal>/points, else from the design run's points (the
             folders of the depth test have no points of their own).

Usage:
    python 35_rehearsal_4q.py probe --design-run-dir <dir> --N 2300 --L 24
    python 35_rehearsal_4q.py setup --design-run-dir <dir> --rehearsal-dir <dir2>
    python 35_rehearsal_4q.py setup --design-run-dir <dir> --rehearsal-dir <dir3> --design 3500 40 --copy-truth-from <dir2>
    python 35_rehearsal_4q.py setup --design-run-dir <dir> --rehearsal-dir <dir4> --design 2300 64 --copy-truth-from <depth-64 dir> --incoherent-scale 0.5
    python 35_rehearsal_4q.py setup --design-run-dir <dir> --rehearsal-dir <dir5> --design 2300 64 --copy-truth-from <depth-64 dir> --design-seed 1
    python 35_rehearsal_4q.py fit --rehearsal-dir <dir2> --dataset 0
    python 35_rehearsal_4q.py fit --rehearsal-dir <dir2> --dataset 0 --truth gates_spam
    python 35_rehearsal_4q.py fit --rehearsal-dir <dir2> --dataset 0 --exact            (diagnostic test 1)
    python 35_rehearsal_4q.py fit --rehearsal-dir <dir2> --dataset 0 --shot-factor 4    (diagnostic test 2)
    python 35_rehearsal_4q.py fit --rehearsal-dir <dir2> --dataset 0 --start truth      (truth-start test)
    python 35_rehearsal_4q.py bootstrap --rehearsal-dir <dir2> --source d0_T3_fz1 --replicate 0
    python 35_rehearsal_4q.py bootstrap --rehearsal-dir <depth-64 dir> --source d0_T3_m10x_fz1 --replicate 0 --keep-trajectory
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import jax.numpy as jnp
import scipy.linalg

warnings.filterwarnings("ignore", message="Casting complex values to real")

import device_design_dense as ddd
import device_fit
import device_prior
import fisher_matrix_free
from mGST.simulate import generate_sequence_indices
import ptm_design

PROBE_SEED = 4242
DATASET_SEED_OFFSET = 1000
BOOTSTRAP_SEED_OFFSET = 5000                     # replicate seeds: 5000 + 100 * source dataset + replicate
BOOTSTRAP_REPLICATES_PER_SOURCE = 100
BOOTSTRAP_SHOT_FACTOR_SEED_OFFSET = 10000        # added (F - 1) times for a source fitted at F times the shots
HALF_NORMAL_MEDIAN = 0.6745                      # median of |Z| for a standard Gaussian Z


def scale_label(scale: float) -> str:
    return f"x{scale:g}"


def truth_path(rehearsal_dir: Path, settings: dict) -> Path:
    """The rank-4 truth of a rehearsal folder: priors/x<s>.npz with s the run.json entry "truth_scale" (written by setup
    --truth-scale), or TRUTH_SCALE (x2) for a folder without that entry, as all folders before 2026-12-29."""
    return rehearsal_dir / "priors" / f"{scale_label(settings.get('truth_scale', TRUTH_SCALE))}.npz"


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


# ---------------------------------------------------------------- truths outside the model (FOUR_QUBIT_DEVICE.md 7.9)

TRUTH_CHOICES = ("model", "gates", "gates_spam")
TRUTH_SCALE = 2.0                                # the rehearsal truth is the prior at 2x the calibration infidelities,
                                                 # unless setup --truth-scale chose another scale (`truth_path`)


def build_truth(rank4_truth, truth_choice, gate_rank, snapshot, qubits, seed, truth_scale=TRUTH_SCALE):
    """The truth of a rehearsal fit.

    Args:
        rank4_truth: (kraus, povm, state) of the rank-4 rehearsal truth (prior x2 unless setup --truth-scale, noise seed 42).
        truth_choice: "model" (rank4_truth itself), "gates" (test A) or "gates_spam" (test B); module docstring.
        gate_rank: Kraus rank of every gate for "gates" and "gates_spam".
        snapshot, qubits: calibration snapshot and qubit order, for the product state and POVM of "gates_spam".
        seed: seed of the random isometry of `controlled_rank_gate_set` (the truth's noise seed).
        truth_scale: scale of the calibration infidelities of the product state and POVM of "gates_spam" (the folder's
            truth scale).

    Returns:
        (kraus, povm, state). For "gates" and "gates_spam" each gate keeps the unitary part and the incoherent weight
        1 - mu_1 of rank4_truth, spread over gate_rank - 1 small Kraus operators.
    """
    if truth_choice == "model":
        return rank4_truth
    kraus, povm, state = ptm_design.controlled_rank_gate_set(rank4_truth, gate_rank, seed=seed)
    if truth_choice == "gates_spam":
        povm, state = device_prior.product_spam_from_calibration(snapshot, qubits, scale=truth_scale)
    return np.asarray(kraus), np.asarray(povm), np.asarray(state)


def _effects(povm_roots):
    """POVM effects E_i = A_i^dagger A_i from the compressed roots, shape (num_povm, rank, d) -> (num_povm, d, d)."""
    povm_roots = np.asarray(povm_roots)
    return np.einsum("irb,irc->ibc", povm_roots.conj(), povm_roots)


def truncate_to_model_ranks(operators, kraus_rank, state_rank, povm_rank):
    """The truth cut to the model ranks without refitting: a point of the model near the truth, used only to show how
    far outside the model the truth lies (deviance of this point minus deviance of the truth; TRANSFERABILITY 3.3 used the
    same comparison as a KL divergence).

    Gates: the kraus_rank largest canonical Kraus operators, made trace preserving with the polar factor
    (`ptm_design.truncate_kraus_rank`). State: the state_rank largest eigenvectors of rho, trace renormalized to 1.
    POVM: the povm_rank largest eigenvectors of every effect, A_i = diag(sqrt(lambda)) V^dagger, then A_i -> A_i S^{-1/2}
    with S = sum_i A_i^dagger A_i, so that the effects again sum to the identity.
    """
    kraus, povm, state = operators
    truncated_kraus = np.asarray(ptm_design.truncate_kraus_rank(jnp.asarray(kraus), kraus_rank))
    rho = np.asarray(state) @ np.asarray(state).conj().T
    eigenvalues, eigenvectors = np.linalg.eigh(rho)
    keep = np.argsort(eigenvalues)[::-1][:state_rank]
    truncated_state = eigenvectors[:, keep] * np.sqrt(np.clip(eigenvalues[keep], 0, None) / np.clip(eigenvalues[keep], 0, None).sum())
    roots = []
    for effect in _effects(povm):
        eigenvalues, eigenvectors = np.linalg.eigh(effect)
        keep = np.argsort(eigenvalues)[::-1][:povm_rank]
        roots.append(np.sqrt(np.clip(eigenvalues[keep], 0, None))[:, None] * eigenvectors[:, keep].conj().T)
    roots = np.stack(roots)
    s_matrix = np.einsum("irb,irc->bc", roots.conj(), roots)
    eigenvalues, eigenvectors = np.linalg.eigh(s_matrix)
    inverse_root = eigenvectors @ np.diag(eigenvalues ** -0.5) @ eigenvectors.conj().T
    return truncated_kraus, roots @ inverse_root, truncated_state


def truth_rank_report(operators, target, kraus_rank, state_rank, povm_rank):
    """How far outside the model the truth lies, operator by operator (all gauge-invariant).

    - Gates: incoherent weight 1 - mu_1 and the Choi weight beyond the model rank, w_g = sum_{k > kraus_rank} mu_k
      (normalized Choi eigenvalues, `ptm_design.choi_eigenvalues`), and the average gate infidelity.
    - State: eigenvalues of rho and the weight beyond state_rank; infidelity 1 - <0..0|rho|0..0>.
    - POVM: per effect, the sum of its eigenvalues beyond povm_rank (absolute weight; mean and max over the effects);
      mean wrong-outcome probability.
    """
    kraus, povm, state = (np.asarray(operator) for operator in operators)
    choi = np.asarray(ptm_design.choi_eigenvalues(jnp.asarray(kraus)))
    rho = state @ state.conj().T
    state_eigenvalues = np.sort(np.linalg.eigvalsh(rho))[::-1]
    effect_eigenvalues = np.sort(np.linalg.eigvalsh(_effects(povm)), axis=1)[:, ::-1]
    effect_beyond = effect_eigenvalues[:, povm_rank:].sum(axis=1)
    return dict(kraus_rank=int(kraus.shape[1]), state_rank=int(state.shape[1]), povm_rank=int(povm.shape[1]),
                incoherent_weight_per_gate=(1 - choi[:, 0]).tolist(), choi_weight_beyond_model_rank_per_gate=choi[:, kraus_rank:].sum(axis=1).tolist(),
                average_gate_infidelity_per_gate=device_prior.average_gate_infidelities(kraus, np.asarray(target["kraus"])).tolist(),
                state_eigenvalues_largest_8=state_eigenvalues[:8].tolist(), state_weight_beyond_model_rank=float(state_eigenvalues[state_rank:].sum()),
                state_infidelity=device_prior.state_infidelity(state),
                effect_weight_beyond_model_rank_mean=float(effect_beyond.mean()), effect_weight_beyond_model_rank_max=float(effect_beyond.max()),
                effect_0_eigenvalues_largest_6=effect_eigenvalues[0, :6].tolist(), povm_infidelity=device_prior.povm_infidelity(povm))


# ---------------------------------------------------------------- the systematic error (FOUR_QUBIT_DEVICE.md 7.5, 7.8)

def incoherent_weight_per_gate(kraus):
    """Incoherent weight 1 - mu_1 of every gate: one minus the largest normalized Choi eigenvalue (gauge-invariant).
    kraus: (num_gates, rank, d, d). Returns (num_gates,)."""
    return 1 - np.asarray(ptm_design.choi_eigenvalues(jnp.asarray(kraus)))[:, 0]


def survival_signs(target_kraus):
    """Sign of the target PTM entry, flattened like `device_fit.gauge_fixed_elements` (rows 1..d^2-1 of every gate):
    +-1 on the survival entries (the target maps a Pauli to +- a Pauli), 0 elsewhere. Returns (num_elements,)."""
    target_ptms = np.asarray(fisher_matrix_free.pauli_transfer_matrices(jnp.asarray(target_kraus)))
    signs = np.where(np.isclose(np.abs(target_ptms), 1.0), np.sign(target_ptms), 0.0)
    return signs[:, 1:, :].reshape(-1)


def systematic_error_summary(estimate_kraus, truth_kraus, errors, target_kraus, num_one_qubit_gates=8):
    """The two measures of the systematic error of FOUR_QUBIT_DEVICE.md 7.5 (notebook rehearsal_4q, Figure 5 a, b).

    Args:
        estimate_kraus, truth_kraus: (num_gates, rank, d, d) Kraus tensors; the ranks may differ.
        errors: gauge-fixed PTM elements of the estimate minus the truth's, (num_elements,) in the order of
            `device_fit.gauge_fixed_elements`.
        target_kraus: Kraus tensor of the target gate set.
        num_one_qubit_gates: the first gates are the one-qubit slots (8 for 4QXYCZ), the last is CZ-CZ.

    Returns:
        dict with, per gate, the incoherent weight of estimate and truth and their ratio; the extra decay of the survival
        entries, mean over them of -s_i * e_i with s_i = +-1 the target entry (positive: the estimate decays more than
        the truth; FOUR_QUBIT_DEVICE.md 7.5 quotes about 2.2e-3 on the one-qubit gates at m = 430); and the means over
        the one-qubit gates.
    """
    estimate_weight = incoherent_weight_per_gate(estimate_kraus)
    truth_weight = incoherent_weight_per_gate(truth_kraus)
    signs = survival_signs(target_kraus)
    num_gates = estimate_weight.size
    gate_of_element = np.repeat(np.arange(num_gates), signs.size // num_gates)
    extra_decay = np.array([np.mean(-signs[(gate_of_element == gate) & (signs != 0)] * errors[(gate_of_element == gate) & (signs != 0)])
                            for gate in range(num_gates)])
    ratio = estimate_weight / truth_weight
    return dict(incoherent_weight_estimate=estimate_weight.tolist(), incoherent_weight_truth=truth_weight.tolist(),
                incoherent_weight_ratio=ratio.tolist(), extra_survival_decay=extra_decay.tolist(),
                one_qubit_mean_incoherent_weight_ratio=float(ratio[:num_one_qubit_gates].mean()),
                one_qubit_mean_extra_survival_decay=float(extra_decay[:num_one_qubit_gates].mean()),
                two_qubit_incoherent_weight_ratio=ratio[num_one_qubit_gates:].tolist(),
                two_qubit_extra_survival_decay=extra_decay[num_one_qubit_gates:].tolist())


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
    # freeze_outer=0: the probe times full outer iterations (all three blocks), as at checkpoint 1
    _, record = device_fit.fit(frequencies, sequences, num_shots, initial_point, target, prior, num_outer=arguments.num_outer, freeze_outer=0)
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


# Keys of a rehearsal run.json that do not affect the truth or tau_0 (compared by --copy-truth-from)
SETTINGS_NOT_AFFECTING_TRUTH = ("selection", "written_at", "design_run_dir")
TRUTH_FILES = ("priors/x2.npz", "priors/x2.json", "tau0_x2.json")


def hand_picked_selection(design_run_dir: Path, num_circuits: int, max_length: int) -> dict:
    """Selection record for a design given by hand (setup --design): N, L_max and m_run from the design run's evaluation
    of that design at the x2 prior."""
    summary_path = design_run_dir / "points" / f"N{num_circuits}_L{max_length}_x2.json"
    if not summary_path.exists():
        raise SystemExit(f"{summary_path} not found: evaluate the design first (script 34 point)")
    summary = json.loads(summary_path.read_text())
    return dict(written_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), rule="given by hand (setup --design), not selected",
                N=num_circuits, L_max=max_length, m_run=summary["num_shots_run"], design_seed=summary["design_seed"],
                seq_len_list=ptm_design.seq_len_list(max_length))


def check_truth_source(source_dir: Path, settings: dict, also_ignored=()) -> None:
    """Refuse (SystemExit) unless the rehearsal folder source_dir was built from the same inputs as `settings`, apart
    from SETTINGS_NOT_AFFECTING_TRUTH and the keys in also_ignored."""
    source_settings = json.loads((source_dir / "run.json").read_text())
    ignored = set(SETTINGS_NOT_AFFECTING_TRUTH) | set(also_ignored)
    differing = sorted(key for key in set(settings) | set(source_settings)
                       if key not in ignored and settings.get(key) != source_settings.get(key))
    if differing:
        raise SystemExit(f"--copy-truth-from {source_dir}: settings differ in {differing}; build the truth with script 34 instead")
    for name in TRUTH_FILES:
        if not (source_dir / name).exists():
            raise SystemExit(f"--copy-truth-from: {source_dir / name} missing")


def copy_truth(source_dir: Path, rehearsal_dir: Path, settings: dict, also_ignored=()) -> None:
    """Copy the truth and tau_0 of another rehearsal folder after checking that both were built from the same inputs
    (`check_truth_source`)."""
    check_truth_source(source_dir, settings, also_ignored)
    for name in TRUTH_FILES:
        source, destination = source_dir / name, rehearsal_dir / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
    print(f"truth and tau_0 copied from {source_dir} ({', '.join(TRUTH_FILES)})")


# ---------------------------------------------------------------- the truth with a scaled incoherent part (A1)

# Checks of the scaled truth (UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md, A1, as revised on 2026-12-18 before any run):
INCOHERENT_SCALE_TOLERANCES = dict(
    weight_relative=1e-6,           # incoherent weight 1 - mu_1 = k x the original, per gate
    trace_preservation=1e-12,       # max |sum_r K_r^dagger K_r - I|
    eigenvalue_ratio_relative=1e-3, # every small Choi eigenvalue = k x the original
    unitary_factor=1e-10,           # max |U_0(new) - U_0(old)|, U_0 the polar factor of the dominant canonical operator
    # The plan asked for the antisymmetric part A of L = log(R_t^T R) to change by less than 1 % of its norm. That cannot
    # hold: the small Kraus operators have an antisymmetric part of their own, (k - 1) antisym(R_t^T R_small) = 3-6 % of
    # |A| on the x2 truth (prototype of 2026-12-18), and it scales with them. The check is therefore that the change of A
    # is this predicted part, up to the second-order rest (4-9 % of the change on the x2 truth):
    antisymmetric_change_unexplained=0.15,
)


def error_generators(kraus, target_transfer_matrices):
    """L_g = log(R_t,g^T R_g) for every gate (real part of the principal logarithm), shape (num_gates, d^2, d^2)."""
    transfer_matrices = np.asarray(fisher_matrix_free.pauli_transfer_matrices(jnp.asarray(kraus)))
    return np.array([np.real(scipy.linalg.logm(target.T @ matrix)) for target, matrix in zip(target_transfer_matrices, transfer_matrices)])


def antisymmetric_part(matrices):
    """(M - M^T) / 2 over the last two axes."""
    return 0.5 * (matrices - np.swapaxes(matrices, -1, -2))


def polar_unitary(matrix):
    """Unitary factor U of the polar decomposition M = U |M|."""
    left, _, right = np.linalg.svd(matrix)
    return left @ right


def incoherent_scale_checks(original_kraus, scaled_kraus, factor, target_kraus):
    """The checks of the A1 truth (INCOHERENT_SCALE_TOLERANCES), per gate.

    Args:
        original_kraus, scaled_kraus: (num_gates, rank, d, d), before and after `ptm_design.scale_incoherent_part`.
        factor: the scale k.
        target_kraus: Kraus operators of the target gate set.

    Returns:
        dict with per-gate values, the largest value of every check, "passed" (all within tolerance) and "failures".
        The relative change of the antisymmetric part of L is reported as "antisymmetric_change_relative" (the plan's
        1 % number) next to the check that is applied ("antisymmetric_change_unexplained").
    """
    original_eigenvalues = np.asarray(ptm_design.choi_eigenvalues(jnp.asarray(original_kraus)))
    scaled_eigenvalues = np.asarray(ptm_design.choi_eigenvalues(jnp.asarray(scaled_kraus)))
    original_weight, scaled_weight = 1 - original_eigenvalues[:, 0], 1 - scaled_eigenvalues[:, 0]
    dimension = original_kraus.shape[-1]
    trace_preservation = np.abs(np.einsum("grba,grbc->gac", scaled_kraus.conj(), scaled_kraus) - np.eye(dimension)).max(axis=(1, 2))
    canonical_original = np.asarray(ptm_design.canonical_kraus(original_kraus)[0])
    unitary_change = np.array([np.abs(polar_unitary(new[0]) - polar_unitary(old[0])).max()
                               for new, old in zip(scaled_kraus, canonical_original)])
    target_transfer_matrices = np.asarray(fisher_matrix_free.pauli_transfer_matrices(jnp.asarray(target_kraus)))
    original_antisymmetric = antisymmetric_part(error_generators(original_kraus, target_transfer_matrices))
    scaled_antisymmetric = antisymmetric_part(error_generators(scaled_kraus, target_transfer_matrices))
    change = scaled_antisymmetric - original_antisymmetric
    small_transfer_matrices = np.asarray(fisher_matrix_free.pauli_transfer_matrices(jnp.asarray(canonical_original[:, 1:])))
    predicted_change = (factor - 1) * antisymmetric_part(np.einsum("gki,gkj->gij", target_transfer_matrices, small_transfer_matrices))
    norm = lambda matrices: np.linalg.norm(matrices, axis=(1, 2))
    values = dict(weight_relative=np.abs(scaled_weight / (factor * original_weight) - 1),
                  trace_preservation=trace_preservation,
                  eigenvalue_ratio_relative=np.abs(scaled_eigenvalues[:, 1:] / (factor * original_eigenvalues[:, 1:]) - 1).max(axis=1),
                  unitary_factor=unitary_change,
                  antisymmetric_change_unexplained=norm(change - predicted_change) / norm(change))
    failures = [name for name, tolerance in INCOHERENT_SCALE_TOLERANCES.items() if not values[name].max() <= tolerance]
    return dict(factor=factor, tolerances=INCOHERENT_SCALE_TOLERANCES, passed=not failures, failures=failures,
                maxima={name: float(value.max()) for name, value in values.items()},
                per_gate={name: value.tolist() for name, value in values.items()},
                antisymmetric_change_relative=(norm(change) / norm(original_antisymmetric)).tolist(),
                incoherent_weight_original=original_weight.tolist(), incoherent_weight_scaled=scaled_weight.tolist(),
                small_choi_eigenvalues_original=original_eigenvalues[:, 1:].tolist(),
                small_choi_eigenvalues_scaled=scaled_eigenvalues[:, 1:].tolist())


def print_incoherent_scale_checks(checks):
    """The checks of `incoherent_scale_checks` as a table (largest value over the gates against the tolerance)."""
    print(f"incoherent part scaled by k = {checks['factor']:g}; checks (largest over the 9 gates):")
    for name, tolerance in checks["tolerances"].items():
        value = checks["maxima"][name]
        print(f"  {name:34s} {value:.2e}  (tolerance {tolerance:.2g})  {'ok' if value <= tolerance else 'FAILED'}")
    print("  reported, not a check: relative change of the antisymmetric part of L per gate "
          + " ".join(f"{value:.3f}" for value in checks["antisymmetric_change_relative"]))
    print("  incoherent weight per gate (1e-3): " + " ".join(f"{1e3 * old:.3f}->{1e3 * new:.3f}" for old, new in
                                                         zip(checks["incoherent_weight_original"], checks["incoherent_weight_scaled"])))


def scaled_truth(source_dir: Path, factor: float, target_kraus):
    """The truth of source_dir (priors/x2.npz) with the incoherent part scaled by `factor`, and its checks.
    Returns ((kraus, povm, state), checks); nothing is written."""
    kraus, povm, state = load_operators(source_dir / "priors" / "x2.npz")
    scaled_kraus = ptm_design.scale_incoherent_part(kraus, factor)
    return (scaled_kraus, povm, state), incoherent_scale_checks(np.asarray(kraus), scaled_kraus, factor, target_kraus)


def mode_setup(arguments):
    """Rehearsal folder: the design run's settings with the truth's noise seed, and the selected design (or the design
    given with --design). With --copy-truth-from, also the truth and tau_0 of an equivalent rehearsal folder; with
    --incoherent-scale, that truth with a scaled incoherent part; with --design-seed, another draw of the circuits."""
    design_settings = json.loads((arguments.design_run_dir / "run.json").read_text())
    if arguments.design is None:
        selection = json.loads((arguments.design_run_dir / "selection.json").read_text())
    else:
        selection = hand_picked_selection(arguments.design_run_dir, *arguments.design)
    if (arguments.rehearsal_dir / "run.json").exists():
        raise SystemExit(f"{arguments.rehearsal_dir / 'run.json'} exists; use a new folder")
    settings = dict(design_settings, noise_seed=arguments.truth_seed, design_run_dir=str(arguments.design_run_dir.resolve()),
                    selection=selection, written_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    truth_scale = TRUTH_SCALE if arguments.truth_scale is None else arguments.truth_scale
    if truth_scale != TRUTH_SCALE:
        settings["truth_scale"] = truth_scale       # only when it differs, so that x2 folders compare as before
    ignored_in_copy = ()
    if arguments.design_seed is not None:
        settings.update(design_seed=arguments.design_seed, design_seed_of_design_run=design_settings["design_seed"])
        selection["design_seed"] = arguments.design_seed
        ignored_in_copy = ("design_seed", "design_seed_of_design_run")
    scaled = None
    if arguments.incoherent_scale is not None:
        # everything is checked before anything is written, so that a refused setup leaves no folder behind
        check_truth_source(arguments.copy_truth_from, settings, ignored_in_copy)
        scaled, checks = scaled_truth(arguments.copy_truth_from, arguments.incoherent_scale,
                                      device_prior.target_gate_set(settings["gate_set"])["kraus"])
        print_incoherent_scale_checks(checks)
        if not checks["passed"]:
            raise SystemExit(f"--incoherent-scale {arguments.incoherent_scale:g}: checks failed ({', '.join(checks['failures'])}); nothing written")
    arguments.rehearsal_dir.mkdir(parents=True, exist_ok=True)
    if arguments.copy_truth_from is not None:          # before run.json, so that a refused copy leaves no rehearsal behind
        copy_truth(arguments.copy_truth_from, arguments.rehearsal_dir, settings, ignored_in_copy)
        settings["truth_copied_from"] = str(arguments.copy_truth_from.resolve())
    if arguments.design_seed is not None:
        settings["tau0_note"] = f"tau_0 of the design seed {design_settings['design_seed']} (copied or not yet built), not of seed {arguments.design_seed}"
    if scaled is not None:
        prior_report_path = arguments.rehearsal_dir / "priors" / "x2.json"
        unscaled_report = json.loads(prior_report_path.read_text())
        np.savez(arguments.rehearsal_dir / "priors" / "x2.npz", kraus=scaled[0], povm=np.asarray(scaled[1]), state=np.asarray(scaled[2]))
        prior_report_path.write_text(json.dumps(dict(incoherent_scale=arguments.incoherent_scale, checks=checks,
                                                     unscaled_prior_report=unscaled_report), indent=1, default=float))
        settings.update(incoherent_scale=arguments.incoherent_scale,
                        incoherent_scale_checks=dict(passed=checks["passed"], maxima=checks["maxima"], tolerances=checks["tolerances"]),
                        tau0_note=settings.get("tau0_note", "") + ("; " if "tau0_note" in settings else "") + "tau_0 of the unscaled truth (copied)")
    (arguments.rehearsal_dir / "run.json").write_text(json.dumps(settings, indent=1))
    for name in ("snapshot.json",):
        source = arguments.design_run_dir / name
        if source.exists():
            (arguments.rehearsal_dir / name).write_text(source.read_text())
    reference = settings["reference"]
    print(f"rehearsal folder written; truth = prior {scale_label(truth_scale)} with noise seed {arguments.truth_seed}; selected design N {selection['N']}, "
          f"L_max {selection['L_max']}, m_run {selection['m_run']}. Next:\n"
          + ("" if arguments.copy_truth_from is not None else
             f"  python 34_device_design_4q.py prior --run-dir {arguments.rehearsal_dir} --scale {truth_scale:g}\n"
             f"  python 34_device_design_4q.py point --run-dir {arguments.rehearsal_dir} --N {reference['N']} --L {reference['L']} --scale {truth_scale:g}\n")
          + f"  python 34_device_design_4q.py point --run-dir {arguments.rehearsal_dir} --N {selection['N']} --L {selection['L_max']} --scale {truth_scale:g}\n"
          f"  python 35_rehearsal_4q.py fit --rehearsal-dir {arguments.rehearsal_dir} --dataset 0   (and --dataset 1)")


def mode_fit(arguments):
    """One rehearsal dataset: simulate from the truth, fit, compare with the truth."""
    rehearsal_dir = arguments.rehearsal_dir
    settings = json.loads((rehearsal_dir / "run.json").read_text())
    if "incoherent_scale" in settings and not settings["incoherent_scale_checks"]["passed"]:
        raise SystemExit(f"{rehearsal_dir}: the checks of the scaled truth did not pass ({settings['incoherent_scale_checks']}); no fit")
    selection = settings["selection"]
    label = ("exact" if arguments.exact else f"d{arguments.dataset}") + f"_{arguments.settings}"
    if arguments.truth != "model":
        label += f"_{arguments.truth}_k{arguments.truth_gate_rank}"
    if arguments.shot_factor != 1:
        label += f"_m{arguments.shot_factor}x"
    if arguments.start == "truth":
        label += "_ts"
    if arguments.freeze_outer > 0:
        label += f"_fz{arguments.freeze_outer}"
    output = rehearsal_dir / "fits" / f"{label}.npz"
    if output.exists():
        print(f"{output} exists; nothing to do")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    num_circuits, L_max, delta = selection["N"], selection["L_max"], settings["delta"]
    num_shots = selection["m_run"] * arguments.shot_factor
    is_diagnostic = (arguments.exact or arguments.shot_factor != 1 or arguments.start == "truth" or arguments.settings != "T3"
                     or arguments.keep_trajectory)
    design_label = f"N{num_circuits}_L{L_max}_x2"
    target = device_prior.target_gate_set(settings["gate_set"])
    num_gates = target["kraus"].shape[0]
    rank4_truth = load_operators(truth_path(rehearsal_dir, settings))
    snapshot = device_prior.load_calibration_snapshot(rehearsal_dir / "snapshot.json") if arguments.truth == "gates_spam" else None
    truth = build_truth(rank4_truth, arguments.truth, arguments.truth_gate_rank, snapshot, settings["qubits"], settings["noise_seed"],
                        truth_scale=settings.get("truth_scale", TRUTH_SCALE))
    model_ranks = (settings["kraus_rank"], settings["state_rank"], settings["povm_rank"])
    rank_report = truth_rank_report(truth, target, *model_ranks)
    print(f"[fit {label}] truth ranks (Kraus, state, POVM) = ({rank_report['kraus_rank']}, {rank_report['state_rank']}, {rank_report['povm_rank']}); "
          f"Choi weight beyond rank {model_ranks[0]}: max {max(rank_report['choi_weight_beyond_model_rank_per_gate']):.2e}; "
          f"state beyond rank {model_ranks[1]}: {rank_report['state_weight_beyond_model_rank']:.2e}; "
          f"effects beyond rank {model_ranks[2]}: max {rank_report['effect_weight_beyond_model_rank_max']:.2e}", flush=True)
    sequences = design_sequences_dict(num_gates, num_circuits, L_max, settings["design_seed"])
    frequencies, probabilities = device_fit.simulate_frequencies(truth, sequences["gate_indices"], num_shots, DATASET_SEED_OFFSET + arguments.dataset)
    if arguments.exact:
        frequencies = probabilities                  # test 1: no sampling noise; the deviance of the truth is 0
    if arguments.start == "truth":
        # the rank-4 truth has the model's ranks and the compressed format of the perturbed target (both are (kraus,
        # povm, state) tensors of the same shapes); checked here so that a mismatch fails before the fit
        cold_start = device_fit.perturbed_target(target, settings["kraus_rank"], settings["state_rank"], settings["povm_rank"])
        initial_point = {key: jnp.asarray(operator) for key, operator in zip(("kraus", "povm", "state"), rank4_truth)}
        for key in initial_point:
            if initial_point[key].shape != cold_start[key].shape:
                raise SystemExit(f"truth start: {key} has shape {initial_point[key].shape}, the model's start {cold_start[key].shape}")
    else:
        initial_point = device_fit.perturbed_target(target, settings["kraus_rank"], settings["state_rank"], settings["povm_rank"])
    print(f"[fit {label}] {num_circuits} circuits, L_max {L_max}, m {num_shots}; "
          f"data {'exact probabilities' if arguments.exact else 'sampled'}; settings {arguments.settings}; start {arguments.start}", flush=True)
    # the placeholder must have the model's shapes; the rank-4 truth is not used by the optimizer when data are given
    estimate, record = device_fit.fit(frequencies, sequences, num_shots, initial_point, target, rank4_truth, settings=arguments.settings,
                                      freeze_outer=arguments.freeze_outer, keep_operators=is_diagnostic)
    # the diagnostic fits keep the Kraus operators after every Kraus block, to follow the incoherent weight
    kraus_blocks = [entry for entry in record["trajectory"] if entry["operator"] == "kraus"] if is_diagnostic else []
    trajectory_arrays = dict(trajectory_kraus=np.stack([entry["operators"][0] for entry in kraus_blocks]),
                             trajectory_kraus_outer_iteration=np.array([entry["outer_iteration"] for entry in kraus_blocks])) if kraus_blocks else {}

    deviance_truth = device_fit.deviance(truth, frequencies, sequences["gate_indices"], num_shots)
    deviance_estimate = device_fit.deviance(estimate, frequencies, sequences["gate_indices"], num_shots)
    deviance_truncated_truth = device_fit.deviance(truncate_to_model_ranks(truth, *model_ranks), frequencies, sequences["gate_indices"], num_shots) \
        if arguments.truth != "model" else deviance_truth
    _, estimate_elements, estimate_gauge = device_fit.gauge_fixed_elements(estimate, target["kraus"])
    _, truth_elements, truth_gauge = device_fit.gauge_fixed_elements(truth, target["kraus"])
    errors = estimate_elements - truth_elements
    num_identifiable = json.loads((rehearsal_dir / "points" / f"{design_label}.json").read_text())["num_identifiable"] \
        if (rehearsal_dir / "points" / f"{design_label}.json").exists() else None

    systematic = systematic_error_summary(np.asarray(estimate[0]), np.asarray(truth[0]), errors, target["kraus"])
    predictions = {}
    # "truth": the widths at the rank-4 rehearsal truth; for tests A and B that is the in-model truth with the same
    # coherent errors and incoherent weights, not the truth of the data (its widths are not defined in the model)
    for name, folder in [("design prior", Path(settings["design_run_dir"])), ("truth" if arguments.truth == "model" else "rank-4 truth", rehearsal_dir)]:
        path = folder / "points" / f"{design_label}.npz"
        # only widths of the same circuits: a folder set up with --design-seed has another draw than the design run's
        same_circuits = path.exists() and json.loads(path.with_suffix(".json").read_text()).get("design_seed") == settings["design_seed"]
        if same_circuits:
            # widths at m_run; at F times the shots divided by sqrt(F) (module docstring: approximate for van Trees)
            sigma = np.load(path)["element_van_trees_at_run"][0] / np.sqrt(arguments.shot_factor)
            predictions[name] = dict(predicted_within_delta=ddd.fraction_within(sigma, delta),
                                     median_abs_error_over_sigma=float(np.median(np.abs(errors) / sigma)),
                                     ratio_to_gaussian_median=float(np.median(np.abs(errors) / sigma) / HALF_NORMAL_MEDIAN),
                                     root_mean_square_error_over_sigma=float(np.sqrt(np.mean((errors / sigma) ** 2))))
    timing = trajectory_summary(record)
    trajectory = record["trajectory"]
    num_outer_done = 1 + max(entry["outer_iteration"] for entry in trajectory) if trajectory else 0
    summary = dict(label=label, dataset=None if arguments.exact else arguments.dataset, settings=arguments.settings, freeze_outer=arguments.freeze_outer,
                   N=num_circuits, L_max=L_max, num_shots=num_shots, exact_probabilities=arguments.exact, shot_factor=arguments.shot_factor,
                   start=arguments.start, systematic=systematic, truth=arguments.truth, truth_gate_rank=arguments.truth_gate_rank if arguments.truth != "model" else settings["kraus_rank"],
                   truth_rank_report=rank_report, deviance_at_truncated_truth=deviance_truncated_truth,
                   truncation_deviance_excess=deviance_truncated_truth - deviance_truth,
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
                   estimate_gauge_fixing_cost=estimate_gauge["cost"], truth_gauge_fixing_cost=truth_gauge["cost"],
                   peak_memory_gigabytes=ddd.peak_memory_gigabytes(),
                   wall_seconds=time.perf_counter() - started)
    save_record(output, record, extra_arrays=dict(errors=errors, estimate_kraus=np.asarray(estimate[0]), estimate_povm=np.asarray(estimate[1]),
                                                  estimate_state=np.asarray(estimate[2]), frequencies=np.asarray(frequencies),
                                                  **trajectory_arrays,
                                                  **({} if arguments.truth == "model" else dict(truth_kraus=np.asarray(truth[0]), truth_povm=np.asarray(truth[1]),
                                                                                                truth_state=np.asarray(truth[2])))))
    output.with_suffix(".json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


def bootstrap_seed(source_dataset: int, replicate: int, shot_factor: int = 1) -> int:
    """Sampling seed of bootstrap replicate `replicate` of the fit of dataset `source_dataset` at `shot_factor` times
    m_run: 5000 + 10000 (shot_factor - 1) + 100 source_dataset + replicate. Distinct from the dataset seeds 1000 + k,
    from the replicates of every other source dataset (up to 100 replicates per source) and from the replicates of the
    same dataset at another shot factor (up to 100 datasets). Unchanged for shot_factor 1 (the check of 7.12)."""
    if not 0 <= replicate < BOOTSTRAP_REPLICATES_PER_SOURCE:
        raise ValueError(f"replicate must lie in [0, {BOOTSTRAP_REPLICATES_PER_SOURCE}), got {replicate}")
    if shot_factor < 1:
        raise ValueError(f"shot_factor must be at least 1, got {shot_factor}")
    return (BOOTSTRAP_SEED_OFFSET + BOOTSTRAP_SHOT_FACTOR_SEED_OFFSET * (shot_factor - 1)
            + BOOTSTRAP_REPLICATES_PER_SOURCE * source_dataset + replicate)


def num_identifiable_of_design(rehearsal_dir: Path, settings: dict, design_label: str):
    """n_id of the design from <rehearsal>/points/<design>.json, else from the design run's points (the rehearsal
    folders of the depth test have none); None if neither exists. Both are evaluations at the x2 prior of the same design.
    run.json stores design_run_dir as an absolute path (mode setup)."""
    for folder in (rehearsal_dir, Path(settings["design_run_dir"])):
        path = folder / "points" / f"{design_label}.json"
        if path.exists():
            return json.loads(path.read_text())["num_identifiable"]
    return None


def mode_bootstrap(arguments):
    """One parametric bootstrap replicate of a rehearsal fit (FOUR_QUBIT_DEVICE.md 7.12): data simulated from the fit's
    estimate, fitted exactly like the source fit, compared with the estimate (the replicate's "truth") and with the truth."""
    rehearsal_dir = arguments.rehearsal_dir
    settings = json.loads((rehearsal_dir / "run.json").read_text())
    source_json = rehearsal_dir / "fits" / f"{arguments.source}.json"
    source_summary = json.loads(source_json.read_text())
    if source_summary["truth"] != "model" or source_summary.get("exact_probabilities") or source_summary.get("start", "target") != "target":
        raise SystemExit(f"{arguments.source}: the bootstrap needs a sampled cold-start fit of the rank-4 truth "
                         f"(truth 'model', no --exact, no --start truth)")
    shot_factor = source_summary.get("shot_factor", 1)
    label = f"{arguments.source}_r{arguments.replicate}"
    output = rehearsal_dir / "fits" / "bootstrap" / f"{label}.npz"
    if output.exists():
        print(f"{output} exists; nothing to do")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    source_arrays = np.load(source_json.with_suffix(".npz"))
    source_estimate = (source_arrays["estimate_kraus"], source_arrays["estimate_povm"], source_arrays["estimate_state"])
    selection = settings["selection"]
    num_circuits, L_max, delta = selection["N"], selection["L_max"], settings["delta"]
    num_shots = source_summary["num_shots"]
    fit_settings, freeze_outer = source_summary["settings"], source_summary["freeze_outer"]
    if num_shots != selection["m_run"] * shot_factor:
        raise SystemExit(f"{arguments.source}: {num_shots} shots per circuit, expected m_run {selection['m_run']} x shot factor {shot_factor}")
    seed = bootstrap_seed(source_summary["dataset"], arguments.replicate, shot_factor)
    target = device_prior.target_gate_set(settings["gate_set"])
    num_gates = target["kraus"].shape[0]
    truth = load_operators(truth_path(rehearsal_dir, settings))
    sequences = design_sequences_dict(num_gates, num_circuits, L_max, settings["design_seed"])
    frequencies, _ = device_fit.simulate_frequencies(source_estimate, sequences["gate_indices"], num_shots, seed)
    initial_point = device_fit.perturbed_target(target, settings["kraus_rank"], settings["state_rank"], settings["povm_rank"])
    print(f"[bootstrap {label}] data from the estimate of {arguments.source} (seed {seed}); {num_circuits} circuits, L_max {L_max}, "
          f"m {num_shots}; settings {fit_settings}, freeze {freeze_outer} (as the source fit)", flush=True)
    replicate_estimate, record = device_fit.fit(frequencies, sequences, num_shots, initial_point, target, truth,
                                                settings=fit_settings, freeze_outer=freeze_outer, keep_operators=arguments.keep_trajectory)
    kraus_blocks = [entry for entry in record["trajectory"] if entry["operator"] == "kraus"] if arguments.keep_trajectory else []
    trajectory_arrays = dict(trajectory_kraus=np.stack([entry["operators"][0] for entry in kraus_blocks]),
                             trajectory_kraus_outer_iteration=np.array([entry["outer_iteration"] for entry in kraus_blocks])) if kraus_blocks else {}

    deviance_estimate = device_fit.deviance(replicate_estimate, frequencies, sequences["gate_indices"], num_shots)
    deviance_source = device_fit.deviance(source_estimate, frequencies, sequences["gate_indices"], num_shots)
    _, replicate_elements, replicate_gauge = device_fit.gauge_fixed_elements(replicate_estimate, target["kraus"])
    _, source_elements, _ = device_fit.gauge_fixed_elements(source_estimate, target["kraus"])
    _, truth_elements, _ = device_fit.gauge_fixed_elements(truth, target["kraus"])
    errors_from_source = replicate_elements - source_elements
    errors_from_truth = replicate_elements - truth_elements
    design_label = f"N{num_circuits}_L{L_max}_x2"
    num_identifiable = num_identifiable_of_design(rehearsal_dir, settings, design_label)
    replicate_kraus = np.asarray(replicate_estimate[0])
    timing = trajectory_summary(record)
    trajectory = record["trajectory"]
    summary = dict(label=label, source=arguments.source, source_dataset=source_summary["dataset"], replicate=arguments.replicate,
                   sampling_seed=seed, settings=fit_settings, freeze_outer=freeze_outer, N=num_circuits, L_max=L_max, num_shots=num_shots,
                   shot_factor=shot_factor, num_identifiable=num_identifiable,
                   # the replicate against its own truth (the source estimate): what the device bootstrap measures
                   systematic_from_source=systematic_error_summary(replicate_kraus, source_arrays["estimate_kraus"], errors_from_source, target["kraus"]),
                   # the replicate against the rehearsal truth: for reference only
                   systematic_from_truth=systematic_error_summary(replicate_kraus, np.asarray(truth[0]), errors_from_truth, target["kraus"]),
                   fit_seconds=record["fit_seconds"], seconds_before_first_block=timing["seconds_before_first_block"],
                   seconds_per_outer_iteration=timing["seconds_per_outer_iteration"],
                   num_outer_iterations=1 + max(entry["outer_iteration"] for entry in trajectory) if trajectory else 0,
                   convergence_reason=record["convergence_reason"],
                   stopped_on_tolerance="no convergence" not in record["convergence_reason"].lower(),
                   initial_deviance=record["initial_deviance"], final_deviance=deviance_estimate, deviance_at_source=deviance_source,
                   likelihood_ratio_source_minus_estimate=deviance_source - deviance_estimate,
                   likelihood_ratio_over_n_id=(deviance_source - deviance_estimate) / num_identifiable if num_identifiable else None,
                   fraction_within_delta_of_source=float(np.mean(np.abs(errors_from_source) <= delta)),
                   worst_abs_error_from_source=float(np.abs(errors_from_source).max()),
                   estimate_gauge_fixing_cost=replicate_gauge["cost"], peak_memory_gigabytes=ddd.peak_memory_gigabytes(),
                   wall_seconds=time.perf_counter() - started)
    save_record(output, record, extra_arrays=dict(errors_from_source=errors_from_source, errors_from_truth=errors_from_truth,
                                                  estimate_kraus=replicate_kraus, estimate_povm=np.asarray(replicate_estimate[1]),
                                                  estimate_state=np.asarray(replicate_estimate[2]), frequencies=np.asarray(frequencies),
                                                  **trajectory_arrays))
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
    setup.add_argument("--design", type=int, nargs=2, metavar=("N", "L"),
                       help="rehearse this design instead of the selected one (needs its x2 evaluation in the design run)")
    setup.add_argument("--copy-truth-from", type=Path, help="rehearsal folder with the same settings whose truth and tau_0 to copy")
    setup.add_argument("--incoherent-scale", type=float,
                       help="A1: scale the incoherent part of every gate of the copied truth by this factor (needs --copy-truth-from)")
    setup.add_argument("--design-seed", type=int, help="A2: draw the circuits with this design seed instead of the design run's")
    setup.add_argument("--truth-scale", type=float,
                       help="C: the truth is the prior at this multiple of the calibration infidelities instead of 2 (same noise seed)")
    fit = sub.add_parser("fit", help="one rehearsal fit")
    fit.add_argument("--rehearsal-dir", type=Path, required=True)
    fit.add_argument("--dataset", type=int, required=True)
    fit.add_argument("--settings", default="T3", choices=list(device_fit.OPTIMIZER_SETTINGS))
    fit.add_argument("--truth", default="model", choices=TRUTH_CHOICES, help="truth outside the model: gates (test A), gates_spam (test B)")
    fit.add_argument("--truth-gate-rank", type=int, default=16, help="Kraus rank of every gate of the truth for --truth gates / gates_spam")
    fit.add_argument("--freeze-outer", type=int, default=device_fit.FREEZE_OUTER_ITERATIONS,
                     help="outer iterations with state and POVM held fixed (STATE_COLLAPSE 6.5); 0: the checkpoint-2 fits")
    fit.add_argument("--exact", action="store_true",
                     help="diagnostic test 1 (FOUR_QUBIT_DEVICE.md 7.8): fit the truth's exact probabilities; m_run stays in the cost")
    fit.add_argument("--start", default="target", choices=("target", "truth"),
                     help="initial point: the perturbed target (default, every fit so far) or the rank-4 truth (truth-start test)")
    fit.add_argument("--keep-trajectory", action="store_true",
                     help="store the Kraus operators after every Kraus block (as the diagnostic fits do), e.g. for the depth test")
    fit.add_argument("--shot-factor", type=int, default=1,
                     help="diagnostic test 2 (FOUR_QUBIT_DEVICE.md 7.8): this many times m_run shots, in sampling and cost")
    bootstrap = sub.add_parser("bootstrap", help="one bootstrap replicate of a rehearsal fit (FOUR_QUBIT_DEVICE.md 7.12)")
    bootstrap.add_argument("--rehearsal-dir", type=Path, required=True)
    bootstrap.add_argument("--source", required=True, help="stem of the source fit in <rehearsal>/fits, e.g. d0_T3_fz1")
    bootstrap.add_argument("--replicate", type=int, required=True,
                           help="replicate index r (sampling seed 5000 + 10000 (F - 1) + 100 k + r; F the source's shot factor)")
    bootstrap.add_argument("--keep-trajectory", action="store_true", help="store the Kraus operators after every Kraus block")
    arguments = parser.parse_args()
    if arguments.mode == "setup" and arguments.incoherent_scale is not None and (arguments.copy_truth_from is None or arguments.incoherent_scale <= 0):
        parser.error("--incoherent-scale needs --copy-truth-from (the truth to scale) and a positive factor")
    if arguments.mode == "setup" and arguments.truth_scale is not None and (arguments.copy_truth_from is not None or arguments.truth_scale <= 0):
        parser.error("--truth-scale needs a positive scale and is not combined with --copy-truth-from (which copies an x2 truth)")
    if arguments.mode == "fit" and (arguments.shot_factor < 1 or (arguments.exact and arguments.shot_factor != 1)):
        parser.error("--shot-factor must be a whole number >= 1, and is not combined with --exact (with exact data it "
                     "would only rescale the cost, and with it the stopping rule in nats)")
    if arguments.mode == "fit" and arguments.start == "truth" and (arguments.exact or arguments.truth != "model"):
        parser.error("--start truth needs sampled data from the rank-4 truth (--truth model, no --exact): with exact data "
                     "the truth is the optimum, and a truth outside the model is not a point of the model")
    {"probe": mode_probe, "setup": mode_setup, "fit": mode_fit, "bootstrap": mode_bootstrap}[arguments.mode](arguments)


if __name__ == "__main__":
    main()
