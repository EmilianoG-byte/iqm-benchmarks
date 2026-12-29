"""Diamond distances of the reference fit (estimate_errors_4q.tex, section "Diamond distances").

Terms. SDP: semidefinite program. Diamond distance of two channels: (1/2) || Phi_0 - Phi_1 ||_diamond, in [0, 1].
Jamiolkowski distance: the trace distance (1/2) || J_0 - J_1 ||_1 of the two normalized Choi states, i.e. the output
trace distance at the maximally entangled input; it is a lower bound on the diamond distance and costs one
eigendecomposition of a 256 x 256 matrix. Reference fit, truth and replicates as in fidelities.py; target: the 4QXYCZ
unitaries; everything gauge-fixed to the target with one gauge transformation per gate set.

Inputs:
- the 27 SDPs of script 58 (run on Baldur, fetched with playground/baldur/fetch.sh --light):
  data/rehearsal_4q/2026-12-10_N2300_L64/diamond/<pair>_g<gate>.json for pair in estimate_truth, truth_target,
  estimate_target (value, dual value, certificate, Jamiolkowski distance, iterations, seconds);
- the gauge-fixed truth, estimate and bootstrap replicates r0..r3 of fidelities.py (cache/gauge_fixed_operators.npz,
  rebuilt in about 25 s if missing).

Computed here (laptop, seconds): the Jamiolkowski distances that need no SDP,
- replicate against estimate, d_J(r_i, estimate): the bootstrap analogue of d_J(estimate, truth);
- each of truth, estimate and replicates against the target, for the shift of the distance to the target and its
  bootstrap analogue d_J(r_i, target) - d_J(estimate, target).
No diamond SDP is run here.

Outputs (in estimate_errors_4q/): figures/diamond_distances.png, generated/diamond_table.tex,
generated/diamond_macros.tex, generated/diamond_summary.json.

Usage:
    ~/.pyenv/versions/qcvv-env/bin/python playground/gauge/identifiability_and_cramer_rao/estimate_errors_4q/diamonds.py
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPORT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(REPORT_DIRECTORY))
figures = importlib.import_module("make_figures")
fidelities = importlib.import_module("fidelities")
diamond_test = importlib.import_module("diamond_test")

DIAMOND_DIRECTORY = figures.REHEARSAL_DIRECTORY / "diamond"
PAIRS = ("estimate_truth", "truth_target", "estimate_target")
NUM_GATES = 9
NUM_ONE_QUBIT_GATES = 8
DIMENSION = 16
COLOURS = {"jamiolkowski": "#257de0", "bootstrap": "#f47230", "diamond": "#00b894"}   # dataviz categorical slots 1-3
INK, SECONDARY_INK, GRID_INK = "#191919", "#666666", "#e7e7e7"


# ---------------------------------------------------------------- data

def load_sdp_results() -> dict:
    """{pair: list over gates of the JSON record of script 58}; refuses if any of the 27 is missing or unsolved."""
    results = {}
    for pair in PAIRS:
        records = []
        for gate in range(NUM_GATES):
            path = DIAMOND_DIRECTORY / f"{pair}_g{gate}.json"
            if not path.exists():
                raise SystemExit(f"missing {path}: run script 58 on Baldur and fetch.sh --light first")
            record = json.loads(path.read_text())
            if record["status"] != "solved":
                raise SystemExit(f"{path.name}: SCS status {record['status']}")
            records.append(record)
        results[pair] = records
    return results


def jamiolkowski_distance(kraus_0: np.ndarray, kraus_1: np.ndarray) -> float:
    """Trace distance of the normalized Choi states: the output trace distance at the maximally entangled input."""
    return diamond_test.output_trace_distance(kraus_0, kraus_1, np.eye(DIMENSION) / DIMENSION)


def jamiolkowski_comparisons(operators: dict, target_kraus: np.ndarray) -> dict:
    """Jamiolkowski distances of replicates against the estimate, and of every gate set against the target."""
    replicates = fidelities.replicate_names(operators)
    kraus = {name: operators[name][0] for name in ["truth", "estimate", *replicates]}
    return dict(
        replicate_names=replicates,
        estimate_truth=np.array([jamiolkowski_distance(kraus["estimate"][g], kraus["truth"][g]) for g in range(NUM_GATES)]),
        replicate_estimate=np.array([[jamiolkowski_distance(kraus[name][g], kraus["estimate"][g]) for g in range(NUM_GATES)]
                                     for name in replicates]),
        to_target={name: np.array([jamiolkowski_distance(kraus[name][g], target_kraus[g]) for g in range(NUM_GATES)])
                   for name in kraus},
    )


# ---------------------------------------------------------------- analysis

def analyse() -> dict:
    sdp = load_sdp_results()
    values = {pair: np.array([record["value"] for record in sdp[pair]]) for pair in PAIRS}
    sdp_jamiolkowski = {pair: np.array([record["jamiolkowski"] for record in sdp[pair]]) for pair in PAIRS}
    every = [record for pair in PAIRS for record in sdp[pair]]

    operators = fidelities.gauge_fixed_operators()
    target_kraus = np.asarray(fidelities.accuracy.device_prior.target_gate_set(figures.GATE_SET_NAME)["kraus"])
    jamiolkowski = jamiolkowski_comparisons(operators, target_kraus)
    laptop_check = float(np.abs(jamiolkowski["estimate_truth"] - sdp_jamiolkowski["estimate_truth"]).max())

    fidelity_summary = json.loads((figures.GENERATED_DIRECTORY / "fidelity_summary.json").read_text())
    fidelity_gates = fidelity_summary["gates"]
    split = {name: {key: np.asarray(value) for key, value in fidelity_summary["split"][name].items()} for name in ("truth", "estimate")}
    truth_infidelity = np.asarray(fidelity_gates["truth"])
    relative_infidelity_error = np.asarray(fidelity_gates["relative_error"])
    infidelity_error = np.asarray(fidelity_gates["error"])
    entanglement_infidelity = truth_infidelity * (DIMENSION + 1) / DIMENSION     # 1 - F_e = (d + 1) / d * r

    shift = values["estimate_target"] - values["truth_target"]
    to_target = jamiolkowski["to_target"]
    jamiolkowski_shift = to_target["estimate"] - to_target["truth"]
    bootstrap_shifts = np.array([to_target[name] - to_target["estimate"] for name in jamiolkowski["replicate_names"]])
    replicate_rms = np.sqrt(np.mean(jamiolkowski["replicate_estimate"] ** 2, axis=0))
    return dict(
        gate_labels=list(figures.GATE_LABELS),
        diamond=values,
        sdp_jamiolkowski=sdp_jamiolkowski,
        checks=dict(
            max_primal_dual_gap=max(abs(r["value"] - r["dual_value"]) for r in every),
            max_certificate_gap=max(abs(r["value"] - r["certificate"]) for r in every),
            laptop_against_baldur_jamiolkowski=laptop_check,
            iterations=[min(r["iterations"] for r in every), max(r["iterations"] for r in every)],
            seconds=[min(r["total_seconds"] for r in every), max(r["total_seconds"] for r in every)],
            peak_memory_gigabytes=max(r["peak_memory_gigabytes"] for r in every),
        ),
        diamond_over_jamiolkowski={pair: values[pair] / sdp_jamiolkowski[pair] for pair in PAIRS},
        ratio_to_truth_deviation=values["estimate_truth"] / values["truth_target"],
        shift=shift,
        relative_shift=shift / values["truth_target"],
        shift_over_triangle_bound=np.abs(shift) / values["estimate_truth"],
        relative_infidelity_error=relative_infidelity_error,
        infidelity_error=infidelity_error,
        truth_infidelity=truth_infidelity,
        jamiolkowski_estimate_truth=jamiolkowski["estimate_truth"],
        jamiolkowski_replicate_estimate=jamiolkowski["replicate_estimate"],
        jamiolkowski_replicate_rms=replicate_rms,
        jamiolkowski_ratio_to_bootstrap=jamiolkowski["estimate_truth"] / replicate_rms,
        jamiolkowski_truth_target=to_target["truth"],
        jamiolkowski_shift=jamiolkowski_shift,
        bootstrap_jamiolkowski_shifts=bootstrap_shifts,
        bootstrap_jamiolkowski_shift_mean=bootstrap_shifts.mean(axis=0),
        truth_entanglement_infidelity=entanglement_infidelity,
        truth_coherent_part=split["truth"]["coherent_part"],
        truth_incoherent_weight=split["truth"]["incoherent_weight"],
        truth_jamiolkowski_over_sqrt_coherent=to_target["truth"] / np.sqrt(split["truth"]["coherent_part"]),
        truth_sqrt_coherent_over_incoherent=np.sqrt(split["truth"]["coherent_part"]) / split["truth"]["incoherent_weight"],
        # fact 3 of the report: |d_J(Phi, T) - sqrt(eps)| <= w, for truth and estimate
        jamiolkowski_bound_holds=bool(all(np.all(np.abs(to_target[name] - np.sqrt(split[name]["dominant_direction_infidelity"]))
                                                 <= split[name]["incoherent_weight"] + 1e-12) for name in ("truth", "estimate"))),
        num_replicates=len(jamiolkowski["replicate_names"]),
    )


# ---------------------------------------------------------------- outputs

def plot(result, path: Path):
    """(a) distance of the estimate from the truth against the bootstrap scale; (b) shift of the distance to the target."""
    positions = np.arange(NUM_GATES)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.edgecolor": "#c2c2c2", "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK})
    figure, (scale_axis, shift_axis) = plt.subplots(2, 1, figsize=(9, 6.6), gridspec_kw=dict(hspace=0.42))

    replicate_offsets = np.linspace(-0.12, 0.12, result["num_replicates"])
    for index, offset in enumerate(replicate_offsets):
        scale_axis.plot(positions + 0.12 + offset, 1e3 * result["jamiolkowski_replicate_estimate"][index], linestyle="none",
                        marker="o", markersize=3.5, color=COLOURS["bootstrap"], label="Jamiołkowski, each replicate vs estimate" if index == 0 else None)
    scale_axis.plot(positions - 0.27, 1e3 * result["jamiolkowski_estimate_truth"], linestyle="none", marker="s", markersize=6,
                    color=COLOURS["jamiolkowski"], markeredgecolor="white", markeredgewidth=0.6, label="Jamiołkowski, estimate vs truth")
    scale_axis.plot(positions - 0.11, 1e3 * result["diamond"]["estimate_truth"], linestyle="none", marker="D", markersize=6,
                    color=COLOURS["diamond"], markeredgecolor="white", markeredgewidth=0.6, label="diamond, estimate vs truth")
    scale_axis.set_ylim(0, 1.12e3 * result["diamond"]["estimate_truth"].max())
    scale_axis.set_ylabel("distance (10⁻³)")
    scale_axis.set_title("(a) how far the estimate is from the truth, and how far the bootstrap replicates are from the estimate")

    for index, offset in enumerate(replicate_offsets):
        shift_axis.plot(positions + 0.12 + offset, 1e3 * result["bootstrap_jamiolkowski_shifts"][index], linestyle="none",
                        marker="o", markersize=3.5, color=COLOURS["bootstrap"],
                        label="Jamiołkowski, each replicate: d(r, target) − d(estimate, target)" if index == 0 else None)
    shift_axis.plot(positions + 0.12, 1e3 * result["bootstrap_jamiolkowski_shift_mean"], linestyle="none", marker="_",
                    markersize=13, markeredgewidth=1.8, color=COLOURS["bootstrap"], label="their mean (bootstrap bias)")
    shift_axis.plot(positions - 0.27, 1e3 * result["jamiolkowski_shift"], linestyle="none", marker="s", markersize=6,
                    color=COLOURS["jamiolkowski"], markeredgecolor="white", markeredgewidth=0.6,
                    label="Jamiołkowski: d(estimate, target) − d(truth, target)")
    shift_axis.plot(positions - 0.11, 1e3 * result["shift"], linestyle="none", marker="D", markersize=6, color=COLOURS["diamond"],
                    markeredgecolor="white", markeredgewidth=0.6, label="diamond: d(estimate, target) − d(truth, target)")
    shift_axis.axhline(0, color=INK, lw=0.9)
    shift_axis.set_ylabel("shift (10⁻³)")
    shift_axis.set_title("(b) error of the reported distance to the target, and its bootstrap analogue")

    for axis in (scale_axis, shift_axis):
        axis.set_xticks(positions, result["gate_labels"], fontsize=7)
        axis.grid(axis="y", color=GRID_INK, lw=0.6)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=7)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def write_table(result, path: Path):
    lines = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r"gate & \makecell{$d_\diamond$\\truth--target} & \makecell{$d_\diamond$\\est.--target} & \makecell{shift\\rel.\ (\%)} & "
             r"\makecell{rel.\ err.\\$r$ (\%)} & \makecell{$d_\diamond$\\est.--truth} & \makecell{ratio to\\truth--target} & "
             r"\makecell{$d_J$\\est.--truth} & \makecell{$d_J$ RMS\\repl.--est.} & \makecell{ratio} \\",
             r" & \multicolumn{2}{c}{($10^{-3}$)} & & & ($10^{-3}$) & & \multicolumn{2}{c}{($10^{-3}$)} & \\", r"\midrule"]
    for gate, label in enumerate(result["gate_labels"]):
        lines.append(f"{label.replace('–', '--')} & {1e3 * result['diamond']['truth_target'][gate]:.2f} & "
                     f"{1e3 * result['diamond']['estimate_target'][gate]:.2f} & ${100 * result['relative_shift'][gate]:+.2f}$ & "
                     f"${100 * result['relative_infidelity_error'][gate]:+.1f}$ & "
                     f"{1e3 * result['diamond']['estimate_truth'][gate]:.2f} & {result['ratio_to_truth_deviation'][gate]:.3f} & "
                     f"{1e3 * result['jamiolkowski_estimate_truth'][gate]:.2f} & {1e3 * result['jamiolkowski_replicate_rms'][gate]:.2f} & "
                     f"{result['jamiolkowski_ratio_to_bootstrap'][gate]:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def latex_power(value: float) -> str:
    """One significant digit in LaTeX notation, e.g. 8e-09 -> 8\\times10^{-9}."""
    mantissa, exponent = f"{value:.0e}".split("e")
    return f"{mantissa}\\times10^{{{int(exponent)}}}"


def write_macros(result, path: Path):
    one, two = slice(0, NUM_ONE_QUBIT_GATES), NUM_ONE_QUBIT_GATES
    checks = result["checks"]
    ratio_all = np.concatenate([result["diamond_over_jamiolkowski"][pair] for pair in PAIRS])
    same_sign = int(np.sum(np.sign(result["bootstrap_jamiolkowski_shift_mean"]) == np.sign(result["jamiolkowski_shift"])))
    macros = {
        "DiaEstTruthOneMin": f"{1e3 * result['diamond']['estimate_truth'][one].min():.1f}",
        "DiaEstTruthOneMax": f"{1e3 * result['diamond']['estimate_truth'][one].max():.1f}",
        "DiaEstTruthTwo": f"{1e3 * result['diamond']['estimate_truth'][two]:.1f}",
        "DiaTruthTargetOneMin": f"{1e3 * result['diamond']['truth_target'][one].min():.1f}",
        "DiaTruthTargetOneMax": f"{1e3 * result['diamond']['truth_target'][one].max():.1f}",
        "DiaTruthTargetTwo": f"{1e3 * result['diamond']['truth_target'][two]:.1f}",
        "DiaRatioMin": f"{result['ratio_to_truth_deviation'].min():.2f}", "DiaRatioMax": f"{result['ratio_to_truth_deviation'].max():.2f}",
        "DiaRelShiftOneMin": f"{100 * result['relative_shift'][one].min():+.1f}",
        "DiaRelShiftOneMax": f"{100 * result['relative_shift'][one].max():+.1f}",
        "DiaRelShiftTwo": f"{100 * result['relative_shift'][two]:+.1f}",
        "DiaShiftAbsMax": f"{1e3 * np.abs(result['shift']).max():.1f}",
        "DiaNumPositiveShifts": f"{int(np.sum(result['shift'] > 0))}",
        "DiaTriangleShareMin": f"{100 * result['shift_over_triangle_bound'].min():.0f}",
        "DiaTriangleShareMax": f"{100 * result['shift_over_triangle_bound'].max():.0f}",
        "DiaOverJamiolkowskiMin": f"{ratio_all.min():.2f}", "DiaOverJamiolkowskiMax": f"{ratio_all.max():.2f}",
        "DiaBootRatioMin": f"{result['jamiolkowski_ratio_to_bootstrap'].min():.2f}",
        "DiaBootRatioMax": f"{result['jamiolkowski_ratio_to_bootstrap'].max():.2f}",
        "DiaBootSameSign": f"{same_sign}",
        "DiaJShiftTwo": f"{1e3 * result['jamiolkowski_shift'][two]:+.2f}",
        "DiaBootJShiftTwo": f"{1e3 * result['bootstrap_jamiolkowski_shift_mean'][two]:+.2f}",
        "DiaShiftTwo": f"{1e3 * result['shift'][two]:+.2f}",
        "DiaJOverSqrtCohMin": f"{result['truth_jamiolkowski_over_sqrt_coherent'].min():.2f}",
        "DiaJOverSqrtCohMax": f"{result['truth_jamiolkowski_over_sqrt_coherent'].max():.2f}",
        "DiaSqrtCohOverIncOneMin": f"{result['truth_sqrt_coherent_over_incoherent'][one].min():.1f}",
        "DiaSqrtCohOverIncOneMax": f"{result['truth_sqrt_coherent_over_incoherent'][one].max():.1f}",
        "DiaSqrtCohOverIncTwo": f"{result['truth_sqrt_coherent_over_incoherent'][two]:.1f}",
        "DiaExampleCoherent": f"{1e3 * result['truth_coherent_part'][0]:.2f}",
        "DiaExampleSqrtCoherent": f"{1e3 * np.sqrt(result['truth_coherent_part'][0]):.0f}",
        "DiaExampleIncoherent": f"{1e3 * result['truth_incoherent_weight'][0]:.2f}",
        "DiaExampleJamiolkowski": f"{1e3 * result['jamiolkowski_truth_target'][0]:.0f}",
        "DiaDeviceIncoherent": f"{1e3 * 0.5 * result['truth_incoherent_weight'][one].mean():.1f}",
        "DiaDeviceCrossover": f"{1e6 * (0.5 * result['truth_incoherent_weight'][one].mean()) ** 2:.0f}",
        "DiaPrimalDualGap": latex_power(checks["max_primal_dual_gap"]),
        "DiaCertificateGap": latex_power(checks["max_certificate_gap"]),
        "DiaIterationsMin": f"{checks['iterations'][0]}", "DiaIterationsMax": f"{checks['iterations'][1]}",
        "DiaSecondsMin": f"{checks['seconds'][0] / 60:.0f}", "DiaSecondsMax": f"{checks['seconds'][1] / 60:.0f}",
        "DiaPeakMemory": f"{checks['peak_memory_gigabytes']:.2f}",
        "DiaNumReplicates": f"{result['num_replicates']}",
        "DiaInfErrAbsOneMin": f"{1e3 * np.abs(result['infidelity_error'][one]).min():.2f}",
        "DiaInfErrAbsOneMax": f"{1e3 * np.abs(result['infidelity_error'][one]).max():.2f}",
        "DiaInfErrTwo": f"{1e3 * result['infidelity_error'][two]:+.2f}",
        "DiaShiftAbsMin": f"{1e3 * np.abs(result['shift']).min():.2f}",
        "DiaOverInfidelityOneMin": f"{(result['diamond']['truth_target'][one] / result['truth_infidelity'][one]).min():.0f}",
        "DiaOverInfidelityOneMax": f"{(result['diamond']['truth_target'][one] / result['truth_infidelity'][one]).max():.0f}",
        "DiaOverInfidelityTwo": f"{result['diamond']['truth_target'][two] / result['truth_infidelity'][two]:.1f}",
    }
    path.write_text("".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in macros.items()))


def main():
    result = analyse()
    checks = result["checks"]
    print({key: value for key, value in checks.items()})
    if not result["jamiolkowski_bound_holds"]:
        raise SystemExit("the bound |d_J - sqrt(eps)| <= w fails for some gate")
    if checks["laptop_against_baldur_jamiolkowski"] > 1e-9:
        raise SystemExit("the laptop's gauge-fixed operators do not reproduce Baldur's Jamiolkowski distances")
    figures.FIGURE_DIRECTORY.mkdir(exist_ok=True)
    figures.GENERATED_DIRECTORY.mkdir(exist_ok=True)
    plot(result, figures.FIGURE_DIRECTORY / "diamond_distances.png")
    write_table(result, figures.GENERATED_DIRECTORY / "diamond_table.tex")
    write_macros(result, figures.GENERATED_DIRECTORY / "diamond_macros.tex")
    (figures.GENERATED_DIRECTORY / "diamond_summary.json").write_text(json.dumps(fidelities.to_json(result), indent=1))
    for gate, label in enumerate(result["gate_labels"]):
        print(f"{label:7s} d(e,t) {1e3 * result['diamond']['estimate_truth'][gate]:6.2f}  d(t,T) {1e3 * result['diamond']['truth_target'][gate]:6.2f}  "
              f"shift {1e3 * result['shift'][gate]:+.2f} ({100 * result['relative_shift'][gate]:+.2f} %)  "
              f"J(e,t)/RMS J(r,e) {result['jamiolkowski_ratio_to_bootstrap'][gate]:.2f}  "
              f"J shift {1e3 * result['jamiolkowski_shift'][gate]:+.2f} boot {1e3 * result['bootstrap_jamiolkowski_shift_mean'][gate]:+.2f}  "
              f"J(t,T)/sqrt(c) {result['truth_jamiolkowski_over_sqrt_coherent'][gate]:.2f}, sqrt(c)/w {result['truth_sqrt_coherent_over_incoherent'][gate]:.1f}")


if __name__ == "__main__":
    main()
