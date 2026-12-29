"""Gate and SPAM fidelities of the reference fit against the truth (estimate_errors_4q.tex, section "Gate and SPAM
fidelities").

Terms. SPAM: state preparation and measurement. POVM: positive operator-valued measure (the measurement model).
SD: standard deviation. RMSE: root-mean-square error. LAN: local asymptotic normality. vT: van Trees.
Reference fit as in make_figures.py: d0_T3_m10x_fz1 of data/rehearsal_4q/2026-12-10_N2300_L64, (N, L_max) = (2300, 64),
4300 shots per circuit; truth = the x2 truth (noise seed 42); bootstrap replicates r0..r3 of the same fit (script 35,
mode bootstrap).

Quantities, every one against the target, for truth, estimate and each replicate, all gauge-fixed to the target with
the same procedure (`device_fit.gauge_fixed_elements`, one unitary gauge transformation fixed by the gates and applied
to gates and SPAM alike):
- gate average infidelity r = 1 - F_avg = d / (d + 1) (1 - F_e), F_e = tr(R_t^T R) / d^2, d = 16
  (`device_prior.average_gate_infidelities`); the relative error (r_hat - r) / r equals that of the entanglement
  infidelity, the factor d / (d + 1) cancels;
- state infidelity 1 - <0000|rho|0000> (`device_prior.state_infidelity`);
- POVM assignment infidelity, the mean over outcomes i of 1 - <i|E_i|i> (`device_prior.povm_infidelity`);
- estimate against truth for the state: Uhlmann infidelity 1 - (tr sqrt(sqrt(rho) rho_hat sqrt(rho)))^2;
- coherent and incoherent parts of each gate's entanglement infidelity. With J the normalized Choi state,
  J = sum_k mu_k |v_k><v_k| (mu_1 the largest eigenvalue) and psi_T the target's Choi state:
  incoherent weight w = 1 - mu_1 (the weight outside the dominant Kraus operator), coherent part c = (1 - F_e) - w,
  and eps = 1 - |<psi_T|v_1>|^2, the infidelity of the dominant Kraus direction. Since
  <psi_T|J|psi_T> = sum_k mu_k |<psi_T|v_k>|^2, c = mu_1 eps - sum_{k>=2} mu_k |<psi_T|v_k>|^2, and the last sum lies in
  [0, w eps]; so (1 - 2w) eps <= c <= (1 - w) eps: c is the dominant direction's infidelity to within a relative 2w.
  The script checks this bound for every gate set.

Widths of the gate infidelities (all at the truth and 4300 shots per circuit, converted to the average infidelity
by the factor d / (d + 1)):
- LAN width sqrt(d_f^T F^+ d_f / m) and vT width at prior width 2 tau_0, from script 57 mode d1
  (data/design_4q/2026-12-03_provisional/reported_widths/N2300_L64_truth.json);
- bootstrap SD (about the replicates' mean, ddof = 1) and bootstrap RMSE (about the estimate). With R replicates the SD
  has R - 1 degrees of freedom; its 95 % interval for the true SD is s sqrt((R - 1) / chi2_{0.975, R-1}) to
  s sqrt((R - 1) / chi2_{0.025, R-1}), so a z-score from it lies within z / upper factor .. z / lower factor;
- bootstrap bias: mean of the replicates minus the estimate (what the bootstrap sees of the estimator's bias; the
  RMSE^2 is SD^2 (R - 1) / R plus its square);
- pooled one-qubit bootstrap SD: sqrt of the mean of the eight one-qubit variances, 8 (R - 1) degrees of freedom,
  meaningful if the one-qubit gates share a width (the LAN widths agree within a few percent).
z = (r_hat - r) / width. SPAM quantities have no LAN or vT width here; only the bootstrap SD and RMSE.

Gauge fixing: about 8 s per gate set on the laptop; truth, estimate and the four replicates are cached in
cache/gauge_fixed_operators.npz with a fingerprint of their source arrays. The script checks that its gauge-fixed
estimate and replicates reproduce the stored element errors of the fit files.

Outputs (in estimate_errors_4q/): figures/fidelity_gates.png, figures/infidelity_split.png, generated/fidelity_gates.tex,
generated/fidelity_spam.tex, generated/infidelity_split.tex, generated/fidelity_macros.tex, generated/fidelity_summary.json.

Usage:
    ~/.pyenv/versions/qcvv-env/bin/python playground/gauge/identifiability_and_cramer_rao/estimate_errors_4q/fidelities.py
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg
import scipy.stats

REPORT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(REPORT_DIRECTORY))
figures = importlib.import_module("make_figures")
accuracy = figures.accuracy

FIT_DIRECTORY = figures.REHEARSAL_DIRECTORY / "fits"
REPLICATE_DIRECTORY = FIT_DIRECTORY / "bootstrap"
WIDTHS_PATH = figures.STUDY_DIRECTORY / "data" / "design_4q" / "2026-12-03_provisional" / "reported_widths" / "N2300_L64_truth.json"
CACHE_PATH = REPORT_DIRECTORY / "cache" / "gauge_fixed_operators.npz"
DIMENSION = 16
AVERAGE_FACTOR = DIMENSION / (DIMENSION + 1)       # 1 - F_avg = d / (d + 1) (1 - F_e)
SHOTS_PER_CIRCUIT = 4300
PRIOR_WIDTH_INDEX = 0                              # prior widths stored as (2 tau_0, tau_0): the design recipe 2 tau_0
NUM_ONE_QUBIT_GATES = 8
ELEMENT_CHECK_TOLERANCE = 1e-6                     # gauge fixing reproduces the stored element errors to this level
WIDTH_KINDS = ("LAN", "vT", "bootstrap SD", "bootstrap RMSE")
WIDTH_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600")   # categorical slots 1-4 of the dataviz reference palette
WIDTH_MARKERS = ("o", "s", "D", "^")
INK, SECONDARY_INK, GRID_INK = "#191919", "#666666", "#e7e7e7"
SPLIT_PARTS = ("coherent_part", "incoherent_weight", "entanglement_infidelity")
SPLIT_NAMES = {"coherent_part": "coherent part $c$", "incoherent_weight": "incoherent weight $w$", "entanglement_infidelity": "total $1-F_e$"}
SPLIT_COLOURS = {"coherent_part": "#257de0", "incoherent_weight": "#f47230", "entanglement_infidelity": INK}
SPLIT_MARKERS = {"coherent_part": "o", "incoherent_weight": "s", "entanglement_infidelity": "D"}


# ---------------------------------------------------------------- gauge-fixed operators

def source_arrays():
    """Raw (kraus, povm, state) of truth, estimate and replicates, in a fixed order of names."""
    truth = np.load(figures.REHEARSAL_DIRECTORY / "priors" / "x2.npz")
    estimate = np.load(FIT_DIRECTORY / f"{figures.FIT_STEM}.npz")
    sources = {"truth": (truth["kraus"], truth["povm"], truth["state"]),
               "estimate": (estimate["estimate_kraus"], estimate["estimate_povm"], estimate["estimate_state"])}
    replicate_paths = sorted(REPLICATE_DIRECTORY.glob(f"{figures.FIT_STEM}_r*.npz"), key=lambda path: int(path.stem.rsplit("_r", 1)[1]))
    for path in replicate_paths:
        replicate = np.load(path)
        sources[path.stem.rsplit("_", 1)[1]] = (replicate["estimate_kraus"], replicate["estimate_povm"], replicate["estimate_state"])
    return sources


def fingerprint(operators) -> str:
    """SHA-256 of the raw arrays of one gate set."""
    digest = hashlib.sha256()
    for array in operators:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def gauge_fixed_operators():
    """{name: (kraus, povm, state, elements)} gauge-fixed to the target; cached per name and fingerprint."""
    target_kraus = accuracy.device_prior.target_gate_set(figures.GATE_SET_NAME)["kraus"]
    cached = dict(np.load(CACHE_PATH, allow_pickle=False)) if CACHE_PATH.exists() else {}
    result, changed = {}, False
    for name, operators in source_arrays().items():
        key = fingerprint(operators)
        if cached.get(f"{name}_fingerprint") is not None and str(cached[f"{name}_fingerprint"]) == key:
            result[name] = tuple(cached[f"{name}_{part}"] for part in ("kraus", "povm", "state", "elements"))
            continue
        start = time.perf_counter()
        (kraus, povm, state), elements, info = accuracy.device_fit.gauge_fixed_elements(operators, target_kraus)
        print(f"gauge-fixed {name} in {time.perf_counter() - start:.1f} s (cost {info['cost']:.4e})", flush=True)
        result[name] = tuple(np.asarray(array) for array in (kraus, povm, state, elements))
        for part, array in zip(("kraus", "povm", "state", "elements"), result[name]):
            cached[f"{name}_{part}"] = array
        cached[f"{name}_fingerprint"] = np.array(key)
        changed = True
    if changed:
        CACHE_PATH.parent.mkdir(exist_ok=True)
        np.savez(CACHE_PATH, **cached)
    return result


def check_against_stored_errors(operators) -> dict:
    """Largest difference between this script's gauge-fixed element errors and those stored in the fit files."""
    stored = np.load(FIT_DIRECTORY / f"{figures.FIT_STEM}.npz")["errors"]
    checks = {"estimate - truth": float(np.abs(operators["estimate"][3] - operators["truth"][3] - stored).max())}
    for name in replicate_names(operators):
        stored_replicate = np.load(REPLICATE_DIRECTORY / f"{figures.FIT_STEM}_{name}.npz")["errors_from_source"]
        checks[f"{name} - estimate"] = float(np.abs(operators[name][3] - operators["estimate"][3] - stored_replicate).max())
    return checks


def replicate_names(operators):
    return [name for name in operators if name.startswith("r")]


# ---------------------------------------------------------------- quantities

def uhlmann_infidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    """1 - (tr sqrt(sqrt(rho) sigma sqrt(rho)))^2 for density matrices rho, sigma."""
    root = scipy.linalg.sqrtm(rho)
    inner = scipy.linalg.sqrtm(root @ sigma @ root)
    return float(1 - np.real(np.trace(inner)) ** 2)


def quantities_of(operators, target_kraus) -> dict:
    """Average gate infidelities (9,), state infidelity, POVM assignment infidelity of one gauge-fixed gate set."""
    kraus, povm, state, _ = operators
    return dict(gates=np.asarray(accuracy.device_prior.average_gate_infidelities(kraus, target_kraus)),
                state=accuracy.device_prior.state_infidelity(state), povm=accuracy.device_prior.povm_infidelity(povm))


def infidelity_split(kraus, target_kraus) -> dict:
    """Per gate (arrays of 9): entanglement infidelity 1 - F_e, incoherent weight w = 1 - mu_1, coherent part
    c = (1 - F_e) - w, and the infidelity eps = 1 - |<psi_T|v_1>|^2 of the dominant Kraus direction (module docstring)."""
    result = {key: [] for key in ("entanglement_infidelity", "incoherent_weight", "coherent_part", "dominant_direction_infidelity")}
    for gate_kraus, gate_target in zip(np.asarray(kraus), np.asarray(target_kraus)):
        vectors = gate_kraus.reshape(gate_kraus.shape[0], -1)                  # row k: vec(K_k), row-major
        choi_state = vectors.T @ vectors.conj() / DIMENSION                    # trace 1
        target_vector = gate_target[0].reshape(-1) / np.sqrt(DIMENSION)        # Choi state of the target unitary
        eigenvalues, eigenvectors = np.linalg.eigh(choi_state)
        entanglement_fidelity = float(np.real(target_vector.conj() @ choi_state @ target_vector))
        incoherent_weight = 1 - float(eigenvalues[-1])
        result["entanglement_infidelity"].append(1 - entanglement_fidelity)
        result["incoherent_weight"].append(incoherent_weight)
        result["coherent_part"].append(1 - entanglement_fidelity - incoherent_weight)
        result["dominant_direction_infidelity"].append(1 - float(np.abs(target_vector.conj() @ eigenvectors[:, -1]) ** 2))
    return {key: np.array(values) for key, values in result.items()}


def split_summary(operators, target_kraus, average_infidelity_truth) -> dict:
    """Truth, estimate, relative errors, bootstrap spread and checks of the coherent / incoherent split."""
    names = replicate_names(operators)
    parts = {name: infidelity_split(operators[name][0], target_kraus) for name in ["truth", "estimate", *names]}
    truth, estimate = parts["truth"], parts["estimate"]
    error = {key: estimate[key] - truth[key] for key in SPLIT_PARTS}
    replicate_values = {key: np.array([parts[name][key] for name in names]) for key in SPLIT_PARTS}
    one = slice(0, NUM_ONE_QUBIT_GATES)
    bound_ok = all(np.all((1 - 2 * p["incoherent_weight"]) * p["dominant_direction_infidelity"] - 1e-12 <= p["coherent_part"])
                   and np.all(p["coherent_part"] <= (1 - p["incoherent_weight"]) * p["dominant_direction_infidelity"] + 1e-12)
                   for p in parts.values())
    return dict(
        truth=truth, estimate=estimate, error=error,
        relative_error={key: error[key] / truth[key] for key in SPLIT_PARTS},
        bootstrap_sd_relative={key: replicate_values[key].std(axis=0, ddof=1) / truth[key] for key in SPLIT_PARTS},
        bootstrap_bias_relative={key: (replicate_values[key].mean(axis=0) - estimate[key]) / truth[key] for key in SPLIT_PARTS},
        incoherent_share_truth=truth["incoherent_weight"] / truth["entanglement_infidelity"],
        incoherent_share_of_error_one_qubit=float(error["incoherent_weight"][one].sum() / error["entanglement_infidelity"][one].sum()),
        incoherent_share_of_error_two_qubit=float(error["incoherent_weight"][NUM_ONE_QUBIT_GATES] / error["entanglement_infidelity"][NUM_ONE_QUBIT_GATES]),
        bound_holds=bool(bound_ok),
        max_relative_difference_coherent_and_dominant=float(max(np.abs(p["coherent_part"] / p["dominant_direction_infidelity"] - 1).max() for p in parts.values())),
        check_against_average_infidelity=float(np.abs(AVERAGE_FACTOR * truth["entanglement_infidelity"] - average_infidelity_truth).max()),
    )


def stored_widths() -> dict:
    """LAN and vT widths of the average gate infidelity at the truth and 4300 shots (script 57, mode d1)."""
    result = json.loads(WIDTHS_PATH.read_text())
    shot_index = result["shots"].index(SHOTS_PER_CIRCUIT)
    lan = np.asarray(result["lan_sigma_one_shot"]["infidelity"]) / np.sqrt(SHOTS_PER_CIRCUIT)
    van_trees = np.asarray(result["van_trees_sigma"]["infidelity"])[PRIOR_WIDTH_INDEX, :, shot_index]
    return dict(LAN=AVERAGE_FACTOR * lan, vT=AVERAGE_FACTOR * van_trees,
                truth_entanglement_infidelity=np.asarray(result["infidelity"]), prior_width=result["prior_widths"][PRIOR_WIDTH_INDEX])


def sd_interval_factors(degrees_of_freedom: int, level: float = 0.95):
    """(lower, upper) factors f with the true SD in [f_lower s, f_upper s] at the given level (chi-square, normal data)."""
    tail = (1 - level) / 2
    return (float(np.sqrt(degrees_of_freedom / scipy.stats.chi2.ppf(1 - tail, degrees_of_freedom))),
            float(np.sqrt(degrees_of_freedom / scipy.stats.chi2.ppf(tail, degrees_of_freedom))))


def analyse():
    """Every number of the module docstring; returns a dict for the table, figure and JSON."""
    target_kraus = accuracy.device_prior.target_gate_set(figures.GATE_SET_NAME)["kraus"]
    operators = gauge_fixed_operators()
    checks = check_against_stored_errors(operators)
    values = {name: quantities_of(operators[name], target_kraus) for name in operators}
    names = replicate_names(operators)
    num_replicates = len(names)

    truth, estimate = values["truth"], values["estimate"]
    replicate_gates = np.array([values[name]["gates"] for name in names])
    widths = stored_widths()
    bootstrap_sd = replicate_gates.std(axis=0, ddof=1)
    bootstrap_rmse = np.sqrt(np.mean((replicate_gates - estimate["gates"]) ** 2, axis=0))
    pooled_one_qubit_sd = float(np.sqrt(np.mean(bootstrap_sd[:NUM_ONE_QUBIT_GATES] ** 2)))
    lower_factor, upper_factor = sd_interval_factors(num_replicates - 1)
    pooled_lower, pooled_upper = sd_interval_factors(NUM_ONE_QUBIT_GATES * (num_replicates - 1))
    error = estimate["gates"] - truth["gates"]
    gate_widths = {"LAN": widths["LAN"], "vT": widths["vT"], "bootstrap SD": bootstrap_sd, "bootstrap RMSE": bootstrap_rmse}
    gates = dict(truth=truth["gates"], estimate=estimate["gates"], error=error, relative_error=error / truth["gates"],
                 bootstrap_bias=replicate_gates.mean(axis=0) - estimate["gates"],
                 widths=gate_widths, z={kind: error / width for kind, width in gate_widths.items()},
                 z_pooled_one_qubit_sd=error[:NUM_ONE_QUBIT_GATES] / pooled_one_qubit_sd,
                 pooled_one_qubit_sd=pooled_one_qubit_sd,
                 sd_interval_factors=(lower_factor, upper_factor), pooled_sd_interval_factors=(pooled_lower, pooled_upper),
                 truth_check=float(np.abs(AVERAGE_FACTOR * widths["truth_entanglement_infidelity"] - truth["gates"]).max()))

    spam = {}
    for part in ("state", "povm"):
        replicate_values = np.array([values[name][part] for name in names])
        sd = float(replicate_values.std(ddof=1))
        rmse = float(np.sqrt(np.mean((replicate_values - estimate[part]) ** 2)))
        spam[part] = dict(truth=truth[part], estimate=estimate[part], error=estimate[part] - truth[part],
                          relative_error=(estimate[part] - truth[part]) / truth[part], bootstrap_sd=sd, bootstrap_rmse=rmse,
                          bootstrap_bias=float(replicate_values.mean() - estimate[part]),
                          z_sd=(estimate[part] - truth[part]) / sd, z_rmse=(estimate[part] - truth[part]) / rmse)
    rho = lambda name: operators[name][2] @ operators[name][2].conj().T
    spam["state"]["estimate_against_truth"] = uhlmann_infidelity(rho("truth"), rho("estimate"))
    spam["state"]["replicates_against_estimate"] = [uhlmann_infidelity(rho("estimate"), rho(name)) for name in names]
    split = split_summary(operators, target_kraus, truth["gates"])
    return dict(gates=gates, spam=spam, split=split, checks=checks, num_replicates=num_replicates, prior_width=widths["prior_width"])


# ---------------------------------------------------------------- outputs

def plot_gates(result, path: Path):
    """(a) relative error of the average gate infidelity with 1.96-width bars per kind of width; (b) z per kind."""
    gates = result["gates"]
    labels = figures.GATE_LABELS
    positions = np.arange(len(labels))
    offsets = np.linspace(-0.27, 0.27, len(WIDTH_KINDS))
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.edgecolor": "#c2c2c2", "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK})
    figure, (relative_axis, z_axis) = plt.subplots(2, 1, figsize=(9, 6.4), gridspec_kw=dict(hspace=0.35))
    for kind, offset, colour, marker in zip(WIDTH_KINDS, offsets, WIDTH_COLOURS, WIDTH_MARKERS):
        relative = 100 * gates["relative_error"]
        half_width = 100 * 1.96 * gates["widths"][kind] / gates["truth"]
        relative_axis.errorbar(positions + offset, relative, yerr=half_width, linestyle="none", marker=marker, markersize=4.5,
                               color=colour, elinewidth=1.4, capsize=0, label=f"±1.96 × {kind}")
        z_axis.plot(positions + offset, gates["z"][kind], linestyle="none", marker=marker, markersize=5.5, color=colour,
                    markeredgecolor="white", markeredgewidth=0.6, label=kind)
    z_axis.plot(positions[:NUM_ONE_QUBIT_GATES], gates["z_pooled_one_qubit_sd"], linestyle="none", marker="_", markersize=12,
                color=INK, markeredgewidth=1.6, label="pooled one-qubit bootstrap SD")
    relative_axis.axhline(0, color=INK, lw=0.9)
    relative_axis.set_ylabel("(r̂ − r) / r  (%)")
    relative_axis.set_title("(a) relative error of the average gate infidelity, with 95 % bars of each width")
    relative_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False, fontsize=7)
    z_axis.axhspan(-1.96, 1.96, color=GRID_INK, zorder=0)
    z_axis.axhline(0, color=INK, lw=0.9)
    z_axis.set_ylabel("z = (r̂ − r) / width")
    z_axis.set_title("(b) error in units of each width (grey band: |z| < 1.96)")
    z_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5, frameon=False, fontsize=7)
    for axis in (relative_axis, z_axis):
        axis.set_xticks(positions, labels, fontsize=7)
        axis.grid(axis="y", color=GRID_INK, lw=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_split(result, path: Path):
    """Relative error of the coherent part, the incoherent weight and the total, per gate, with 1.96 bootstrap-SD bars."""
    split = result["split"]
    labels = figures.GATE_LABELS
    positions = np.arange(len(labels))
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.edgecolor": "#c2c2c2", "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK})
    figure, axis = plt.subplots(figsize=(9, 3.4))
    for part, offset in zip(SPLIT_PARTS, (-0.2, 0.0, 0.2)):
        axis.errorbar(positions + offset, 100 * split["relative_error"][part], yerr=100 * 1.96 * split["bootstrap_sd_relative"][part],
                      linestyle="none", marker=SPLIT_MARKERS[part], markersize=5, color=SPLIT_COLOURS[part], elinewidth=1.3,
                      capsize=0, markeredgecolor="white", markeredgewidth=0.6, label=SPLIT_NAMES[part])
    axis.axhline(0, color=INK, lw=0.9)
    axis.set_ylabel("(estimate − truth) / truth  (%)")
    axis.set_title("relative error of the coherent and incoherent parts of the infidelity (bars: ±1.96 bootstrap SD, R = 4)")
    axis.set_xticks(positions, labels, fontsize=7)
    axis.grid(axis="y", color=GRID_INK, lw=0.6)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=7)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def write_split_table(result, path: Path):
    split = result["split"]
    lines = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r"gate & \makecell{$1-F_e$\\truth} & \makecell{$w$\\truth} & \makecell{$c$\\truth} & \makecell{$w$ share\\of $1-F_e$} & "
             r"\makecell{rel.\ err.\\$1-F_e$} & \makecell{rel.\ err.\\$w$} & \makecell{rel.\ err.\\$c$} & "
             r"\makecell{boot.\ SD\\$w$} & \makecell{boot.\ SD\\$c$} \\",
             r" & \multicolumn{3}{c}{($10^{-3}$)} & & \multicolumn{3}{c}{(\%)} & \multicolumn{2}{c}{(\% of truth)} \\", r"\midrule"]
    for gate, label in enumerate(figures.GATE_LABELS):
        lines.append(f"{label.replace('–', '--')} & {1e3 * split['truth']['entanglement_infidelity'][gate]:.3f} & "
                     f"{1e3 * split['truth']['incoherent_weight'][gate]:.3f} & {1e3 * split['truth']['coherent_part'][gate]:.3f} & "
                     f"{split['incoherent_share_truth'][gate]:.2f} & "
                     + " & ".join(f"${100 * split['relative_error'][part][gate]:+.1f}$" for part in ("entanglement_infidelity", "incoherent_weight", "coherent_part"))
                     + f" & {100 * split['bootstrap_sd_relative']['incoherent_weight'][gate]:.1f} & {100 * split['bootstrap_sd_relative']['coherent_part'][gate]:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def write_gate_table(result, path: Path):
    gates = result["gates"]
    lower, upper = gates["sd_interval_factors"]
    lines = [r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
             r"gate & \makecell{$r$\\truth} & \makecell{$\hat r$\\estimate} & \makecell{rel.\\error (\%)} & "
             r"\makecell{$\sigma$\\LAN} & \makecell{$\sigma$\\vT} & \makecell{$\sigma$\\boot.\ SD} & "
             r"\makecell{$z$\\LAN} & \makecell{$z$\\vT} & \makecell{$z$ boot.\ SD\\(95\,\% range)} & \makecell{$z$\\pooled SD} \\",
             r" & \multicolumn{2}{c}{($10^{-3}$)} & & \multicolumn{3}{c}{($10^{-3}$)} & & & & \\", r"\midrule"]
    for gate, label in enumerate(figures.GATE_LABELS):
        z_sd = gates["z"]["bootstrap SD"][gate]
        z_range = sorted((z_sd / upper, z_sd / lower), key=abs)
        pooled = f"${gates['z_pooled_one_qubit_sd'][gate]:+.1f}$" if gate < NUM_ONE_QUBIT_GATES else "--"
        lines.append(f"{label.replace('–', '--')} & {1e3 * gates['truth'][gate]:.3f} & {1e3 * gates['estimate'][gate]:.3f} & "
                     f"${100 * gates['relative_error'][gate]:+.1f}$ & {1e3 * gates['widths']['LAN'][gate]:.3f} & "
                     f"{1e3 * gates['widths']['vT'][gate]:.3f} & {1e3 * gates['widths']['bootstrap SD'][gate]:.3f} & "
                     f"${gates['z']['LAN'][gate]:+.1f}$ & ${gates['z']['vT'][gate]:+.1f}$ & "
                     f"${z_sd:+.1f}$ (${z_range[0]:+.1f}$ to ${z_range[1]:+.1f}$) & {pooled} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def write_spam_table(result, path: Path):
    spam = result["spam"]
    lower, upper = result["gates"]["sd_interval_factors"]
    names = {"state": "state, $1-\\langle 0000|\\rho|0000\\rangle$", "povm": "POVM, assignment infidelity"}
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"quantity & \makecell{truth\\($10^{-3}$)} & \makecell{estimate\\($10^{-3}$)} & \makecell{rel.\\error (\%)} & "
             r"\makecell{boot.\ SD\\($10^{-3}$)} & \makecell{boot.\ bias\\($10^{-3}$)} & \makecell{$z$ boot.\ SD\\(95\,\% range)} & \makecell{$z$ boot.\\RMSE} \\", r"\midrule"]
    for part in ("state", "povm"):
        row = spam[part]
        z_range = sorted((row["z_sd"] / upper, row["z_sd"] / lower), key=abs)
        lines.append(f"{names[part]} & {1e3 * row['truth']:.3f} & {1e3 * row['estimate']:.3f} & ${100 * row['relative_error']:+.1f}$ & "
                     f"{1e3 * row['bootstrap_sd']:.3f} & ${1e3 * row['bootstrap_bias']:+.2f}$ & ${row['z_sd']:+.1f}$ (${z_range[0]:+.1f}$ to ${z_range[1]:+.1f}$) & ${row['z_rmse']:+.1f}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def write_macros(result, path: Path):
    gates, spam, split = result["gates"], result["spam"], result["split"]
    one = slice(0, NUM_ONE_QUBIT_GATES)
    lower, upper = gates["sd_interval_factors"]
    pooled_lower, pooled_upper = gates["pooled_sd_interval_factors"]
    covered = lambda kind: int(np.sum(np.abs(gates["z"][kind]) <= 1.96))
    macros = {
        "FidTruthOneMin": f"{1e3 * gates['truth'][one].min():.2f}", "FidTruthOneMax": f"{1e3 * gates['truth'][one].max():.2f}",
        "FidTruthTwo": f"{1e3 * gates['truth'][8]:.2f}",
        "FidLanOneMin": f"{1e3 * gates['widths']['LAN'][one].min():.3f}", "FidLanOneMax": f"{1e3 * gates['widths']['LAN'][one].max():.3f}",
        "FidLanTwo": f"{1e3 * gates['widths']['LAN'][8]:.3f}",
        "FidVtOneMin": f"{1e3 * gates['widths']['vT'][one].min():.3f}", "FidVtOneMax": f"{1e3 * gates['widths']['vT'][one].max():.3f}",
        "FidVtTwo": f"{1e3 * gates['widths']['vT'][8]:.3f}",
        "FidSdOneMin": f"{1e3 * gates['widths']['bootstrap SD'][one].min():.3f}", "FidSdOneMax": f"{1e3 * gates['widths']['bootstrap SD'][one].max():.3f}",
        "FidSdTwo": f"{1e3 * gates['widths']['bootstrap SD'][8]:.3f}", "FidSdPooled": f"{1e3 * gates['pooled_one_qubit_sd']:.3f}",
        "FidZLanOneMin": f"{gates['z']['LAN'][one].min():+.1f}", "FidZLanOneMax": f"{gates['z']['LAN'][one].max():+.1f}",
        "FidZLanTwo": f"{gates['z']['LAN'][8]:+.1f}",
        "FidCoveredLan": f"{covered('LAN')}", "FidCoveredVt": f"{covered('vT')}", "FidCoveredSd": f"{covered('bootstrap SD')}",
        "FidCoveredRmse": f"{covered('bootstrap RMSE')}",
        "FidSdFactorLow": f"{lower:.2f}", "FidSdFactorHigh": f"{upper:.2f}",
        "FidPooledFactorLow": f"{pooled_lower:.2f}", "FidPooledFactorHigh": f"{pooled_upper:.2f}",
        "FidNumReplicates": f"{result['num_replicates']}",
        "FidStateUhlmann": f"{1e3 * spam['state']['estimate_against_truth']:.3f}",
        "FidStateRelError": f"{100 * spam['state']['relative_error']:+.1f}", "FidPovmRelError": f"{100 * spam['povm']['relative_error']:+.1f}",
        "FidPriorWidth": f"{1e3 * result['prior_width']:.2f}",
        "FidStateBias": f"{1e3 * spam['state']['bootstrap_bias']:+.2f}", "FidStateError": f"{1e3 * spam['state']['error']:+.2f}",
        "FidPovmBias": f"{1e3 * spam['povm']['bootstrap_bias']:+.2f}", "FidPovmError": f"{1e3 * spam['povm']['error']:+.2f}",
        "FidStateBiasShare": f"{100 * spam['state']['bootstrap_bias'] / spam['state']['error']:.0f}",
        "FidPovmBiasShare": f"{100 * spam['povm']['bootstrap_bias'] / spam['povm']['error']:.0f}",
        "FidOneBiasShare": f"{100 * gates['bootstrap_bias'][one].mean() / gates['error'][one].mean():.0f}",
        "FidTwoBiasShare": f"{100 * gates['bootstrap_bias'][8] / gates['error'][8]:.0f}",
        "FidStateUhlmannRepMin": f"{1e3 * min(spam['state']['replicates_against_estimate']):.2f}",
        "FidStateUhlmannRepMax": f"{1e3 * max(spam['state']['replicates_against_estimate']):.2f}",
        "FidZRmseOneMin": f"{gates['z']['bootstrap RMSE'][one].min():+.1f}", "FidZRmseOneMax": f"{gates['z']['bootstrap RMSE'][one].max():+.1f}",
        "FidZRmseTwo": f"{gates['z']['bootstrap RMSE'][8]:+.1f}", "FidZSdTwo": f"{gates['z']['bootstrap SD'][8]:+.1f}",
        "FidZVtOneMin": f"{gates['z']['vT'][one].min():+.1f}", "FidZVtOneMax": f"{gates['z']['vT'][one].max():+.1f}",
        "FidZVtTwo": f"{gates['z']['vT'][8]:+.1f}",
        "FidRelOneMin": f"{100 * gates['relative_error'][one].min():+.1f}", "FidRelOneMax": f"{100 * gates['relative_error'][one].max():+.1f}",
        "FidRelTwo": f"{100 * gates['relative_error'][8]:+.1f}",
        "FidSplitIncShareMin": f"{100 * split['incoherent_share_truth'].min():.0f}",
        "FidSplitIncShareMax": f"{100 * split['incoherent_share_truth'].max():.0f}",
        "FidSplitCohRelOneMin": f"{100 * split['relative_error']['coherent_part'][one].min():+.1f}",
        "FidSplitCohRelOneMax": f"{100 * split['relative_error']['coherent_part'][one].max():+.1f}",
        "FidSplitCohRelTwo": f"{100 * split['relative_error']['coherent_part'][8]:+.1f}",
        "FidSplitIncRelOneMin": f"{100 * split['relative_error']['incoherent_weight'][one].min():+.1f}",
        "FidSplitIncRelOneMax": f"{100 * split['relative_error']['incoherent_weight'][one].max():+.1f}",
        "FidSplitIncRelOneMean": f"{100 * split['relative_error']['incoherent_weight'][one].mean():+.1f}",
        "FidSplitIncRelTwo": f"{100 * split['relative_error']['incoherent_weight'][8]:+.1f}",
        "FidSplitIncErrorShareOne": f"{100 * split['incoherent_share_of_error_one_qubit']:.0f}",
        "FidSplitIncErrorShareTwo": f"{100 * split['incoherent_share_of_error_two_qubit']:.0f}",
        "FidSplitCohSdOneMin": f"{100 * split['bootstrap_sd_relative']['coherent_part'][one].min():.1f}",
        "FidSplitCohSdOneMax": f"{100 * split['bootstrap_sd_relative']['coherent_part'][one].max():.1f}",
        "FidSplitIncSdOneMin": f"{100 * split['bootstrap_sd_relative']['incoherent_weight'][one].min():.1f}",
        "FidSplitIncSdOneMax": f"{100 * split['bootstrap_sd_relative']['incoherent_weight'][one].max():.1f}",
        "FidSplitCohDominantGap": f"{100 * split['max_relative_difference_coherent_and_dominant']:.1f}",
        "FidSplitCohTruthOneMin": f"{1e3 * split['truth']['coherent_part'][one].min():.2f}",
        "FidSplitCohTruthOneMax": f"{1e3 * split['truth']['coherent_part'][one].max():.2f}",
        "FidSplitIncTruthOneMin": f"{1e3 * split['truth']['incoherent_weight'][one].min():.2f}",
        "FidSplitIncTruthOneMax": f"{1e3 * split['truth']['incoherent_weight'][one].max():.2f}",
    }
    path.write_text("".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in macros.items()))


def to_json(value):
    if isinstance(value, dict):
        return {key: to_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def main():
    result = analyse()
    print("checks against the stored element errors (largest |difference|):", {key: f"{value:.1e}" for key, value in result["checks"].items()})
    if max(result["checks"].values()) > ELEMENT_CHECK_TOLERANCE:
        raise SystemExit(f"gauge fixing does not reproduce the stored errors (tolerance {ELEMENT_CHECK_TOLERANCE:.0e})")
    print(f"truth infidelities from the width file agree with this script to {result['gates']['truth_check']:.1e}")
    figures.FIGURE_DIRECTORY.mkdir(exist_ok=True)
    figures.GENERATED_DIRECTORY.mkdir(exist_ok=True)
    plot_gates(result, figures.FIGURE_DIRECTORY / "fidelity_gates.png")
    write_gate_table(result, figures.GENERATED_DIRECTORY / "fidelity_gates.tex")
    split = result["split"]
    if not split["bound_holds"]:
        raise SystemExit("the bound (1 - 2w) eps <= c <= (1 - w) eps fails for some gate: check the split")
    print(f"split: bound holds; |c / eps - 1| <= {split['max_relative_difference_coherent_and_dominant']:.1e}; "
          f"(16/17)(1 - F_e) matches the average infidelity to {split['check_against_average_infidelity']:.1e}")
    plot_split(result, figures.FIGURE_DIRECTORY / "infidelity_split.png")
    write_split_table(result, figures.GENERATED_DIRECTORY / "infidelity_split.tex")
    write_spam_table(result, figures.GENERATED_DIRECTORY / "fidelity_spam.tex")
    write_macros(result, figures.GENERATED_DIRECTORY / "fidelity_macros.tex")
    (figures.GENERATED_DIRECTORY / "fidelity_summary.json").write_text(json.dumps(to_json(result), indent=1))
    gates = result["gates"]
    print(f"{'gate':8s} {'r truth':>8s} {'r est':>8s} {'rel %':>7s} " + " ".join(f"{'z ' + kind:>18s}" for kind in WIDTH_KINDS))
    for gate, label in enumerate(figures.GATE_LABELS):
        print(f"{label:8s} {1e3 * gates['truth'][gate]:8.3f} {1e3 * gates['estimate'][gate]:8.3f} {100 * gates['relative_error'][gate]:+7.1f} "
              + " ".join(f"{gates['z'][kind][gate]:+18.2f}" for kind in WIDTH_KINDS))
    for part, row in result["spam"].items():
        print(part, {key: (round(value, 6) if isinstance(value, float) else value) for key, value in row.items()})


if __name__ == "__main__":
    main()
