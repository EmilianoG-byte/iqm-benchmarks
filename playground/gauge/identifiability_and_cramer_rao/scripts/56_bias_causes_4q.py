"""The cause of the four-qubit bias: avenues A1-A3 of UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md (Section 4).
Runs on the laptop; no fit is run here. The fits run on Baldur (launcher steps biassetup and bias of
playground/baldur/stage3_rehearsal.sh).

Terms. PTM: Pauli transfer matrix. SPAM: state preparation and measurement. Incoherent weight w = 1 - mu_1 (largest
normalized Choi eigenvalue); weight ratio = estimate / truth. Infidelity: entanglement infidelity 1 - tr(R_t^T R)/d^2.
SD: standard deviation. Source fit: d0_T3_m10x_fz1 of the depth-64 folder, (N, L_max) = (2300, 64), 4300 shots per
circuit, dataset 0, freeze 1 (one-qubit mean weight ratio 1.101, CZ-CZ 0.906).

Modes:
1. seeds    the pre-check of A2, seconds: the gate counts of the (2300, 64) circuits for design seeds 1, 2, ... against
            seed 0's over the eight one-qubit gates; the first seed with |correlation| < 0.3 is chosen. The seed is
            chosen from the design only, never from fitted data. -> data/rehearsal_4q/2026-12-18_design_seed_check.json
2. analyse  the pre-registered readings of A1-A3 (Section 4 of the plan), from the fits that have arrived:
            A1  ..._inc0.5 and ..._inc2 folders, fit d0_T3_m10x_fz1: one-qubit mean weight ratio against the decision
                rule at x0.5 (<= 1.13 proportional; 1.17-1.25 floor; > 1.25 steeper; 1.13-1.17 between: x2 decides);
                secondary: CZ-CZ weight ratio, per-gate infidelity ratios, Pauli decay rates.
                "x2 decides" is read here as the nearer of the pictures' x2 values, 1.10 (proportional) and 1.05
                (floor), with below 1.05 "steeper"; the plan does not give a rule for x2 [implementation choice].
            A2  ..._seed<s> folder, fit d0_T3_m10x_fz1: over the eight one-qubit gates, r_gates (correlation of the
                per-gate infidelity ratios with seed 0's), r_counts (with the seed-s gate counts), s (between-gate SD):
                gates if r_gates >= 0.5 and r_counts > -0.3; draw if r_gates <= 0.2 and (r_counts <= -0.5 or
                s <= 0.035); mixed otherwise.
            A3  depth-64 folder, fit d0_T3_m10x_ts_fz20 (truth start, SPAM held at the truth for all 20 outer
                iterations): CZ-CZ weight ratio >= 0.97 SPAM trade, <= 0.93 not a SPAM trade, between partial;
                secondary: one-qubit mean (below 1.05: SPAM matters for the one-qubit gates too), deviance cost of
                holding SPAM (recorded, not a criterion), and a check that state and POVM stayed at the truth.
            Figure figures/4q_bias_causes.png: (a) A1 weight ratio against the scale k with the pictures' predictions;
            (b) A2 per-gate infidelity ratio, seed s against seed 0; (c) A3 weight ratio per gate, SPAM free against
            SPAM held at the truth.

Usage:
    python 56_bias_causes_4q.py seeds
    python 56_bias_causes_4q.py analyse [--design-seed s]   (default: the seed chosen by the seeds mode)
"""
import argparse
import importlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

depth64 = importlib.import_module("54_bootstrap_depth64_4q")
rehearsal = depth64.rehearsal
accuracy = depth64.accuracy

STUDY_DIRECTORY = Path(__file__).resolve().parent.parent
REHEARSAL_ROOT = STUDY_DIRECTORY / "data" / "rehearsal_4q"
DEPTH64_DIRECTORY = REHEARSAL_ROOT / "2026-12-10_N2300_L64"
SEED_CHECK_PATH = REHEARSAL_ROOT / "2026-12-18_design_seed_check.json"
FIGURE_PATH = STUDY_DIRECTORY / "figures" / "4q_bias_causes.png"
SOURCE_STEM = "d0_T3_m10x_fz1"                       # every A1 and A2 fit has the same label in its own folder
SPAM_HELD_STEM = "d0_T3_m10x_ts_fz20"                # A3, in the depth-64 folder
NUM_CIRCUITS, MAX_LENGTH, NUM_GATES = 2300, 64, 9
NUM_ONE_QUBIT_GATES = depth64.NUM_ONE_QUBIT_GATES
GATE_LABELS = depth64.GATE_LABELS
INCOHERENT_SCALES = (0.5, 2.0)
SEED_CORRELATION_LIMIT = 0.3
MAX_SEED_TRIED = 50

# the source's numbers the readings compare with (FOUR_QUBIT_DEVICE.md 7.28)
SOURCE_ONE_QUBIT_RATIO, SOURCE_TWO_QUBIT_RATIO = 1.101, 0.906

INK, SECONDARY_INK, GRID, AXIS = depth64.INK, depth64.SECONDARY_INK, depth64.GRID, depth64.AXIS
BLUE, ORANGE = depth64.BLUE, depth64.ORANGE


def incoherent_folder(scale: float) -> Path:
    """Rehearsal folder of A1 at incoherent scale k (launcher step biassetup)."""
    return REHEARSAL_ROOT / f"2026-12-18_N2300_L64_inc{scale:g}"


def seed_folder(design_seed: int) -> Path:
    """Rehearsal folder of A2 at a design seed (launcher step biassetup)."""
    return REHEARSAL_ROOT / f"2026-12-18_N2300_L64_seed{design_seed}"


# ---------------------------------------------------------------- A2 pre-check

def gate_counts(design_seed: int) -> np.ndarray:
    """Number of occurrences of each gate in the (2300, 64) circuits drawn with design_seed."""
    sequences = rehearsal.design_sequences_dict(NUM_GATES, NUM_CIRCUITS, MAX_LENGTH, design_seed)["gate_indices"]
    return np.bincount(np.concatenate([np.asarray(sequence, dtype=int) for sequence in sequences]), minlength=NUM_GATES)


def mode_seeds(arguments):
    """Try design seeds 1, 2, ... until the one-qubit gate counts are not ordered like seed 0's (|corr| < 0.3)."""
    one_qubit = slice(0, NUM_ONE_QUBIT_GATES)
    reference_counts = gate_counts(0)
    print(f"seed 0 counts: {reference_counts.tolist()} (one-qubit spread {reference_counts[one_qubit].std(ddof=1) / reference_counts[one_qubit].mean():.1%})")
    tried = []
    chosen = None
    for design_seed in range(1, MAX_SEED_TRIED + 1):
        counts = gate_counts(design_seed)
        correlation = float(np.corrcoef(counts[one_qubit], reference_counts[one_qubit])[0, 1])
        tried.append(dict(design_seed=design_seed, counts=counts.tolist(), correlation_with_seed_0=correlation))
        print(f"seed {design_seed}: counts {counts.tolist()}, correlation with seed 0 over the one-qubit gates {correlation:+.2f}")
        if abs(correlation) < SEED_CORRELATION_LIMIT:
            chosen = design_seed
            break
    if chosen is None:
        raise SystemExit(f"no seed up to {MAX_SEED_TRIED} with |correlation| < {SEED_CORRELATION_LIMIT}")
    SEED_CHECK_PATH.write_text(json.dumps(dict(rule=f"first seed with |corr(counts, seed-0 counts)| < {SEED_CORRELATION_LIMIT} over the one-qubit gates",
                                               design=dict(N=NUM_CIRCUITS, L_max=MAX_LENGTH), seed_0_counts=reference_counts.tolist(),
                                               tried=tried, chosen_design_seed=chosen), indent=1))
    print(f"chosen design seed {chosen} -> {SEED_CHECK_PATH}")


def chosen_design_seed() -> int:
    """The design seed chosen by the seeds mode."""
    if not SEED_CHECK_PATH.exists():
        raise SystemExit(f"{SEED_CHECK_PATH} missing: run the seeds mode first, or give --design-seed")
    return json.loads(SEED_CHECK_PATH.read_text())["chosen_design_seed"]


# ---------------------------------------------------------------- loading and per-gate quantities

class TruthElements:
    """Gauge-fixed PTM elements of the truths, computed once per distinct truth (gauge fixing takes 10-30 s)."""

    def __init__(self):
        self.cache = {}

    def of_folder(self, folder: Path):
        """(elements, truth arrays) of folder/priors/x2.npz."""
        truth = np.load(folder / "priors" / "x2.npz")
        key = hash(truth["kraus"].tobytes())
        if key not in self.cache:
            target_kraus = accuracy.device_prior.target_gate_set("4QXYCZ")["kraus"]
            _, elements, _ = accuracy.device_fit.gauge_fixed_elements((truth["kraus"], truth["povm"], truth["state"]), target_kraus)
            self.cache[key] = np.asarray(elements)
        return self.cache[key], truth


def load_fit(folder: Path, stem: str, truths: TruthElements, target_matrices):
    """One fit with its per-gate quantities, or None if it has not arrived.

    Returns:
        dict with the JSON summary, the arrays, and per gate: infidelity and total Pauli decay -tr L of truth and
        estimate and their ratios, and the median relative error of the Pauli decay rates gamma_P = -L_PP.
    """
    path = folder / "fits" / f"{stem}.json"
    if not path.exists() or not path.with_suffix(".npz").exists():
        return None
    summary = json.loads(path.read_text())
    arrays = np.load(path.with_suffix(".npz"))
    truth_elements, truth = truths.of_folder(folder)
    truth_quantities = depth64.gate_quantities(truth_elements, target_matrices)
    estimate_quantities = depth64.gate_quantities(truth_elements + arrays["errors"], target_matrices)
    diagonal = np.arange(1, depth64.PTM_DIMENSION)
    truth_rates = -truth_quantities["generator"][:, diagonal, diagonal]
    estimate_rates = -estimate_quantities["generator"][:, diagonal, diagonal]
    return dict(summary=summary, arrays=arrays, truth=truth, folder=folder,
                infidelity_truth=truth_quantities["infidelity"], infidelity_estimate=estimate_quantities["infidelity"],
                infidelity_ratio=estimate_quantities["infidelity"] / truth_quantities["infidelity"],
                decay_total_ratio=estimate_quantities["decay_total"] / truth_quantities["decay_total"],
                rate_median_relative_error=np.median(estimate_rates / truth_rates - 1, axis=1),
                weight_ratio=np.asarray(summary["systematic"]["incoherent_weight_ratio"]),
                one_qubit_weight_ratio=summary["systematic"]["one_qubit_mean_incoherent_weight_ratio"],
                two_qubit_weight_ratio=summary["systematic"]["two_qubit_incoherent_weight_ratio"][0],
                one_qubit_shift=summary["systematic"]["one_qubit_mean_extra_survival_decay"],
                two_qubit_shift=summary["systematic"]["two_qubit_extra_survival_decay"][0])


def print_fit_rows(name, fit):
    """Per-gate table of one fit."""
    print(f"  {name}: {fit['summary']['label']} in {fit['folder'].name}; {fit['summary']['num_outer_iterations']} outer iterations, "
          f"{fit['summary']['fit_seconds'] / 3600:.2f} h, {'tolerance' if fit['summary']['stopped_on_tolerance'] else 'cap'}; "
          f"final deviance {fit['summary']['final_deviance']:.0f}, at truth {fit['summary']['deviance_at_truth']:.0f}")
    print(f"    {'gate':8s} {'w ratio':>8s} {'1-Fe truth':>11s} {'1-Fe ratio':>11s} {'-trL ratio':>11s} {'median rate err':>16s}")
    for gate, label in enumerate(GATE_LABELS):
        print(f"    {label:8s} {fit['weight_ratio'][gate]:8.3f} {1e3 * fit['infidelity_truth'][gate]:9.3f}e-3 {fit['infidelity_ratio'][gate]:11.3f} "
              f"{fit['decay_total_ratio'][gate]:11.3f} {fit['rate_median_relative_error'][gate]:+16.3f}")
    print(f"    one-qubit mean weight ratio {fit['one_qubit_weight_ratio']:.3f}, CZ-CZ {fit['two_qubit_weight_ratio']:.3f}; "
          f"decay-signed shift per survival entry (1e-3): one-qubit {1e3 * fit['one_qubit_shift']:+.3f}, CZ-CZ {1e3 * fit['two_qubit_shift']:+.3f}")


# ---------------------------------------------------------------- readings

def reading_a1(source, scaled):
    """A1 decision (module docstring). scaled: {k: fit or None}. Returns dict or None if x0.5 is missing."""
    half, double = scaled.get(0.5), scaled.get(2.0)
    if half is None:
        return None
    ratio_half = half["one_qubit_weight_ratio"]
    excess = source["one_qubit_weight_ratio"] - 1
    pictures = {"proportional": {0.5: 1 + excess, 2.0: 1 + excess}, "floor": {0.5: 1 + excess / 0.5, 2.0: 1 + excess / 2.0}}
    if ratio_half <= 1.13:
        verdict = "proportional"
    elif 1.17 <= ratio_half <= 1.25:
        verdict = "floor"
    elif ratio_half > 1.25:
        verdict = "steeper"
    elif double is None:
        verdict = "between (x2 decides; x2 not yet in)"
    else:
        ratio_double = double["one_qubit_weight_ratio"]
        if ratio_double < pictures["floor"][2.0]:
            verdict = "between at x0.5; x2 below the floor picture: steeper"
        else:
            nearer = min(("proportional", "floor"), key=lambda picture: abs(ratio_double - pictures[picture][2.0]))
            verdict = f"between at x0.5; x2 nearer the {nearer} picture"
    two_qubit_deficit = 1 - source["two_qubit_weight_ratio"]
    return dict(verdict=verdict, ratio_half=ratio_half, ratio_double=None if double is None else double["one_qubit_weight_ratio"],
                pictures=pictures,
                two_qubit={k: (None if fit is None else fit["two_qubit_weight_ratio"]) for k, fit in scaled.items()},
                two_qubit_pictures={"proportional": {0.5: 1 - two_qubit_deficit, 2.0: 1 - two_qubit_deficit},
                                    "floor": {0.5: 1 - two_qubit_deficit / 0.5, 2.0: 1 - two_qubit_deficit / 2.0}})


def reading_a2(source, seeded, design_seed):
    """A2 decision (module docstring)."""
    one_qubit = slice(0, NUM_ONE_QUBIT_GATES)
    counts = gate_counts(design_seed)
    ratios, source_ratios = seeded["infidelity_ratio"][one_qubit], source["infidelity_ratio"][one_qubit]
    r_gates = float(np.corrcoef(ratios, source_ratios)[0, 1])
    r_counts = float(np.corrcoef(ratios, counts[one_qubit])[0, 1])
    spread = float(ratios.std(ddof=1))
    if r_gates >= 0.5 and r_counts > -0.3:
        verdict = "gates"
    elif r_gates <= 0.2 and (r_counts <= -0.5 or spread <= 0.035):
        verdict = "draw"
    else:
        verdict = "mixed"
    return dict(verdict=verdict, r_gates=r_gates, r_counts=r_counts, spread=spread, source_spread=float(source_ratios.std(ddof=1)),
                counts=counts, expectation_if_gates=0.75)


def reading_a3(source, held):
    """A3 decision (module docstring), with the check that state and POVM stayed at the truth."""
    two_qubit = held["two_qubit_weight_ratio"]
    verdict = "SPAM trade" if two_qubit >= 0.97 else "not a SPAM trade" if two_qubit <= 0.93 else "partial"
    spam_change = max(float(np.abs(held["arrays"]["estimate_povm"] - held["truth"]["povm"]).max()),
                      float(np.abs(held["arrays"]["estimate_state"] - held["truth"]["state"]).max()))
    return dict(verdict=verdict, two_qubit=two_qubit, one_qubit=held["one_qubit_weight_ratio"],
                one_qubit_note="SPAM matters for the one-qubit gates too" if held["one_qubit_weight_ratio"] < 1.05 else "one-qubit excess stays",
                deviance_cost=held["summary"]["final_deviance"] - source["summary"]["final_deviance"],
                same_data=abs(held["summary"]["deviance_at_truth"] - source["summary"]["deviance_at_truth"]) < 1e-6,
                largest_spam_change=spam_change)


def print_readings(a1, a2, a3, design_seed):
    """The readings with every number of the pre-registered tables."""
    print("\nREADINGS (pre-registered in UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md, Section 4)")
    if a1 is None:
        print("A1: the x0.5 fit has not arrived")
    else:
        print(f"A1 one-qubit mean weight ratio: x0.5 {a1['ratio_half']:.3f}, x1 {SOURCE_ONE_QUBIT_RATIO:.3f} (source), x2 "
              + ("-" if a1["ratio_double"] is None else f"{a1['ratio_double']:.3f}") + f"  -> {a1['verdict']}")
        for picture, values in a1["pictures"].items():
            print(f"   picture {picture:12s} predicts x0.5 {values[0.5]:.3f}, x2 {values[2.0]:.3f}")
        print("   CZ-CZ weight ratio: " + ", ".join(f"x{k:g} {'-' if value is None else f'{value:.3f}'}" for k, value in a1["two_qubit"].items())
              + f" (x1 {SOURCE_TWO_QUBIT_RATIO:.3f}); pictures " + "; ".join(f"{picture} x0.5 {values[0.5]:.3f}, x2 {values[2.0]:.3f}"
                                                                         for picture, values in a1["two_qubit_pictures"].items()))
    if a2 is None:
        print(f"A2: the seed-{design_seed} fit has not arrived")
    else:
        print(f"A2 (seed {design_seed}): r_gates {a2['r_gates']:+.2f} (0.75 expected if the pattern belongs to the gates), r_counts "
              f"{a2['r_counts']:+.2f}, between-gate SD s {a2['spread']:.3f} (seed 0: {a2['source_spread']:.3f})  -> {a2['verdict']}")
        print(f"   seed-{design_seed} gate counts {a2['counts'].tolist()}")
    if a3 is None:
        print("A3: the SPAM-held fit has not arrived")
    else:
        print(f"A3 CZ-CZ weight ratio {a3['two_qubit']:.3f} (source {SOURCE_TWO_QUBIT_RATIO})  -> {a3['verdict']}; one-qubit mean "
              f"{a3['one_qubit']:.3f} ({a3['one_qubit_note']}); deviance cost of holding SPAM {a3['deviance_cost']:+.1f} "
              f"(recorded, not a criterion); same data as the source: {a3['same_data']}; largest change of state and POVM from "
              f"the truth {a3['largest_spam_change']:.1e} (0 if they stayed at the truth)")


# ---------------------------------------------------------------- figure

def plot(source, scaled, seeded, held, design_seed):
    """The three panels of the module docstring (only those whose fits have arrived are filled)."""
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.edgecolor": AXIS, "axes.grid": True, "axes.spines.top": False, "axes.spines.right": False,
                         "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK,
                         "legend.frameon": False, "legend.fontsize": 6.5, "lines.linewidth": 1.6})
    figure, (scale_axis, seed_axis, spam_axis) = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw=dict(wspace=0.32))
    marker_style = dict(linestyle="none", markeredgecolor="white", markeredgewidth=0.6, markersize=7)

    scales = np.array([0.5, 1.0, 2.0])
    grid = np.geomspace(0.45, 2.2, 50)
    for name, color, value_key, source_value in (("one-qubit mean", BLUE, "one_qubit_weight_ratio", source["one_qubit_weight_ratio"]),
                                                 ("CZ–CZ", ORANGE, "two_qubit_weight_ratio", source["two_qubit_weight_ratio"])):
        excess = source_value - 1
        scale_axis.plot(grid, np.full_like(grid, source_value), color=color, lw=0.9, linestyle="--")
        scale_axis.plot(grid, 1 + excess / grid, color=color, lw=0.9, linestyle=":")
        values = [scaled[0.5][value_key] if scaled.get(0.5) else np.nan, source_value, scaled[2.0][value_key] if scaled.get(2.0) else np.nan]
        scale_axis.plot(scales, values, marker="o", color=color, label=name, **marker_style)
    scale_axis.plot([], [], color=SECONDARY_INK, lw=0.9, linestyle="--", label="proportional picture")
    scale_axis.plot([], [], color=SECONDARY_INK, lw=0.9, linestyle=":", label="floor picture")
    scale_axis.axhline(1, color=INK, lw=0.9)
    scale_axis.set_xscale("log")
    scale_axis.set_xticks(scales, ["×0.5", "×1", "×2"])
    scale_axis.minorticks_off()
    scale_axis.set_xlabel("incoherent part of the truth, scale k")
    scale_axis.set_ylabel("incoherent weight / truth")
    scale_axis.set_title("(a) A1: does the bias scale with the noise?")
    scale_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)

    one_qubit = slice(0, NUM_ONE_QUBIT_GATES)
    if seeded is not None:
        seed_axis.plot(source["infidelity_ratio"][one_qubit], seeded["infidelity_ratio"][one_qubit], marker="o", color=BLUE,
                       label="one-qubit gates", **marker_style)
        seed_axis.plot(source["infidelity_ratio"][NUM_ONE_QUBIT_GATES:], seeded["infidelity_ratio"][NUM_ONE_QUBIT_GATES:], marker="o",
                       color=ORANGE, label="CZ–CZ", **marker_style)
        values = np.concatenate([source["infidelity_ratio"], seeded["infidelity_ratio"]])
        low, high = values.min() - 0.03, values.max() + 0.03
        seed_axis.plot([low, high], [low, high], color=INK, lw=0.9, label="same ratio")
        seed_axis.set_xlim(low, high)
        seed_axis.set_ylim(low, high)
        seed_axis.legend(loc="upper left")
    seed_axis.set_xlabel("infidelity / truth, design seed 0")
    seed_axis.set_ylabel(f"infidelity / truth, design seed {design_seed}")
    seed_axis.set_title("(b) A2: gates or draw?")

    positions = np.arange(NUM_GATES)
    spam_axis.plot(positions - 0.12, source["weight_ratio"], marker="o", color=SECONDARY_INK, label="SPAM fitted (source)", **marker_style)
    if held is not None:
        spam_axis.plot(positions + 0.12, held["weight_ratio"], marker="s", color=BLUE, label="SPAM held at the truth (A3)", **marker_style)
    spam_axis.axhline(1, color=INK, lw=0.9)
    spam_axis.set_xticks(positions, GATE_LABELS, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.5)
    spam_axis.grid(axis="x", visible=False)
    spam_axis.set_ylabel("incoherent weight / truth")
    spam_axis.set_title("(c) A3: is the CZ–CZ deficit a SPAM trade?")
    spam_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
    figure.savefig(FIGURE_PATH, dpi=200, bbox_inches="tight")
    print(f"\nfigure: {FIGURE_PATH}")


def mode_analyse(arguments):
    """Load what has arrived, print the per-gate tables and the readings, draw the figure."""
    plt.switch_backend("Agg")
    design_seed = arguments.design_seed if arguments.design_seed is not None else chosen_design_seed()
    target_kraus = accuracy.device_prior.target_gate_set("4QXYCZ")["kraus"]
    target_matrices = np.asarray(accuracy.fisher_matrix_free.pauli_transfer_matrices(accuracy.jnp.asarray(target_kraus)))
    truths = TruthElements()
    source = load_fit(DEPTH64_DIRECTORY, SOURCE_STEM, truths, target_matrices)
    if source is None:
        raise SystemExit(f"the source fit {DEPTH64_DIRECTORY / 'fits' / SOURCE_STEM} is missing")
    scaled = {scale: load_fit(incoherent_folder(scale), SOURCE_STEM, truths, target_matrices) for scale in INCOHERENT_SCALES}
    seeded = load_fit(seed_folder(design_seed), SOURCE_STEM, truths, target_matrices)
    held = load_fit(DEPTH64_DIRECTORY, SPAM_HELD_STEM, truths, target_matrices)
    print("PER-GATE TABLES")
    print_fit_rows("source", source)
    for scale, fit in scaled.items():
        if fit is not None:
            print_fit_rows(f"A1 x{scale:g}", fit)
    if seeded is not None:
        print_fit_rows(f"A2 seed {design_seed}", seeded)
    if held is not None:
        print_fit_rows("A3 SPAM held", held)
    a1 = reading_a1(source, scaled)
    a2 = None if seeded is None else reading_a2(source, seeded, design_seed)
    a3 = None if held is None else reading_a3(source, held)
    print_readings(a1, a2, a3, design_seed)
    plot(source, scaled, seeded, held, design_seed)


def main():
    """Parse the mode and run it."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("seeds", help="A2 pre-check: choose the design seed from the gate counts")
    analyse = sub.add_parser("analyse", help="readings of A1-A3")
    analyse.add_argument("--design-seed", type=int, help="design seed of the A2 folder (default: the one chosen by the seeds mode)")
    arguments = parser.parse_args()
    {"seeds": mode_seeds, "analyse": mode_analyse}[arguments.mode](arguments)


if __name__ == "__main__":
    main()
