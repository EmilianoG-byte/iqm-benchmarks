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

3. checkpoint  post-hoc cross-checks for the checkpoint after the Baldur runs (2026-12-21; not pre-registered):
            (a) A1 in absolute terms: the decay-signed shift per survival entry against k, with its power-law exponent
                (0: floor, a fixed absolute excess; 1: proportional);
            (b) per-gate noise of the infidelity at the truth and 4300 shots: LAN and vT (D1, script 57) against the
                bootstrap SD per gate (R = 4, 95 % chi-square interval with R - 1 degrees of freedom), the pooled
                one-qubit bootstrap SD, and the per-run SD across the two design seeds, SD(ratio seed s - ratio
                seed 0) / sqrt 2 times the infidelity; also the power of D1's pre-registered rule if LAN were exact;
            (c) Lambda / n_id = (D(truth) - D(fit)) / n_id for every stored rehearsal fit with a truth inside the model
                and SPAM fitted (about 1 for a regular model at its maximum: Wilks), against the shots per circuit and
                the incoherent scale k;
            (d) correlations of the one-qubit infidelity-ratio patterns between the five fits.
            -> data/rehearsal_4q/2026-12-21_bias_checkpoint.json, figure figures/4q_bias_checkpoint.png
4. resolution  Lambda / n_id against the mean one-qubit resolution u-bar (test proposed at the checkpoint, Section 9.1 of
            the plan; post hoc), seconds. u-bar is the mean over the 8 one-qubit gates and their 3 small Choi eigenvalues of
            mu / sigma, with sigma the LAN width at the fit's shots (one-shot width / sqrt(m)), as in script 48 (7.25).
            The eigenvalues and one-shot widths come from stored design points, in this order:
              k = 1    the rehearsal folder's point at the truth if present, else the design run's x2 prior point
                       (the x2 prior gives u-bar within 2-4 % of the truth's at (2300, 40) and (3500, 40));
              k = 0.5  the design run's x1 prior point (half the x2 prior's infidelity; stand-in for half the truth's
                       incoherent part);
              k = 2    the x4 prior point at the fit's design if present, else at (N, 40) times the x2 prior's depth
                       factor u-bar(N, L) / u-bar(N, 40) (that factor predicts the x1 prior's u-bar at depth 64 to 3 %).
            Points exist only for design seed 0; the seed-3 fit uses seed 0's. Same fits as checkpoint (c).
            A single curve in u-bar, also for the other designs and noise scales, would support the non-regularity
            hypothesis of 9.1; the panel against the total shots M shows what u-bar adds.
            -> data/rehearsal_4q/2026-12-21_lambda_against_resolution.json, figure figures/4q_lambda_against_resolution.png

Usage:
    python 56_bias_causes_4q.py seeds
    python 56_bias_causes_4q.py analyse [--design-seed s]   (default: the seed chosen by the seeds mode)
    python 56_bias_causes_4q.py checkpoint [--design-seed s]
    python 56_bias_causes_4q.py resolution
"""
import argparse
import importlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats

depth64 = importlib.import_module("54_bootstrap_depth64_4q")
rehearsal = depth64.rehearsal
accuracy = depth64.accuracy

STUDY_DIRECTORY = Path(__file__).resolve().parent.parent
REHEARSAL_ROOT = STUDY_DIRECTORY / "data" / "rehearsal_4q"
DEPTH64_DIRECTORY = REHEARSAL_ROOT / "2026-12-10_N2300_L64"
SEED_CHECK_PATH = REHEARSAL_ROOT / "2026-12-18_design_seed_check.json"
FIGURE_PATH = STUDY_DIRECTORY / "figures" / "4q_bias_causes.png"
CHECKPOINT_PATH = REHEARSAL_ROOT / "2026-12-21_bias_checkpoint.json"
CHECKPOINT_FIGURE_PATH = STUDY_DIRECTORY / "figures" / "4q_bias_checkpoint.png"
CHECKPOINT_SHOTS = 4300                              # shots per circuit of every A1-A3 fit and of the bootstrap
D1_AGREEMENT = 0.35                                  # D1's pre-registered rule: |LAN / bootstrap - 1| <= 0.35 ...
D1_AGREEMENT_MIN_GATES = 7                           # ... for at least 7 of the 9 gates
DESIGN_POINTS_DIRECTORY = STUDY_DIRECTORY / "data" / "design_4q" / "2026-12-03_provisional" / "points"
RESOLUTION_PATH = REHEARSAL_ROOT / "2026-12-21_lambda_against_resolution.json"
RESOLUTION_FIGURE_PATH = STUDY_DIRECTORY / "figures" / "4q_lambda_against_resolution.png"
PRIOR_SCALE_OF_INCOHERENT_SCALE = {1.0: 2, 0.5: 1, 2.0: 4}   # design prior standing in for each truth scale k
REFERENCE_DEPTH = 40                                  # depth of the x4 prior points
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


def load_all_fits(design_seed: int):
    """The source fit and the A1-A3 fits that have arrived.

    Returns:
        (source, scaled, seeded, held): source and held are fits of the depth-64 folder, scaled maps k to the A1 fit
        (or None), seeded is the A2 fit (or None); each fit as returned by load_fit.
    """
    target_kraus = accuracy.device_prior.target_gate_set("4QXYCZ")["kraus"]
    target_matrices = np.asarray(accuracy.fisher_matrix_free.pauli_transfer_matrices(accuracy.jnp.asarray(target_kraus)))
    truths = TruthElements()
    source = load_fit(DEPTH64_DIRECTORY, SOURCE_STEM, truths, target_matrices)
    if source is None:
        raise SystemExit(f"the source fit {DEPTH64_DIRECTORY / 'fits' / SOURCE_STEM} is missing")
    scaled = {scale: load_fit(incoherent_folder(scale), SOURCE_STEM, truths, target_matrices) for scale in INCOHERENT_SCALES}
    seeded = load_fit(seed_folder(design_seed), SOURCE_STEM, truths, target_matrices)
    held = load_fit(DEPTH64_DIRECTORY, SPAM_HELD_STEM, truths, target_matrices)
    return source, scaled, seeded, held


def mode_analyse(arguments):
    """Load what has arrived, print the per-gate tables and the readings, draw the figure."""
    plt.switch_backend("Agg")
    design_seed = arguments.design_seed if arguments.design_seed is not None else chosen_design_seed()
    source, scaled, seeded, held = load_all_fits(design_seed)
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


# ---------------------------------------------------------------- checkpoint (post hoc, 2026-12-21)

def power_law_exponent(scales, values) -> float:
    """Least-squares slope of log|value| against log(scale): the exponent a of |value| proportional to scale^a."""
    return float(np.polyfit(np.log(scales), np.log(np.abs(values)), 1)[0])


def absolute_excess_against_scale(source, scaled):
    """Check (a): the decay-signed shift per survival entry (1e-3) of each class against k, and its exponent.

    The shift is the fit's mean extra decay per survival entry, estimate minus truth (FOUR_QUBIT_DEVICE 7.28): an
    absolute size. A fixed absolute excess (floor picture) has exponent 0; a fixed fraction of the noise
    (proportional picture) has exponent 1.
    """
    scales = np.array([0.5, 1.0, 2.0])
    fits = [scaled[0.5], source, scaled[2.0]]
    classes = {}
    for name, shift_key, ratio_key in (("one-qubit", "one_qubit_shift", "one_qubit_weight_ratio"),
                                       ("CZ–CZ", "two_qubit_shift", "two_qubit_weight_ratio")):
        shifts = np.array([fit[shift_key] for fit in fits])
        relative_excess = np.array([fit[ratio_key] - 1 for fit in fits])
        classes[name] = dict(shift=shifts, shift_exponent=power_law_exponent(scales, shifts),
                             weight_ratio_excess=relative_excess, weight_ratio_excess_exponent=power_law_exponent(scales, relative_excess))
    return dict(scales=scales, classes=classes)


def chi_square_interval(standard_deviation, degrees_of_freedom, confidence=0.95):
    """Two-sided interval for a true SD given a sample SD with the given degrees of freedom (Gaussian samples)."""
    tail = (1 - confidence) / 2
    return (standard_deviation * np.sqrt(degrees_of_freedom / scipy.stats.chi2.ppf(1 - tail, degrees_of_freedom)),
            standard_deviation * np.sqrt(degrees_of_freedom / scipy.stats.chi2.ppf(tail, degrees_of_freedom)))


def d1_rule_power(num_replicates: int, num_gates: int = NUM_GATES) -> dict:
    """Probability that D1's pre-registered rule says "agreement" if the LAN width were the exact SD.

    The rule asks |LAN / s - 1| <= 0.35 for at least 7 of 9 gates, with s the sample SD of R replicates. If LAN = sigma,
    (R - 1) s^2 / sigma^2 is chi-square with R - 1 degrees of freedom, and the rule's band LAN / s in [0.65, 1.35] is
    (R - 1) s^2 / sigma^2 in [(R - 1) / 1.35^2, (R - 1) / 0.65^2]. Gates are taken as independent.
    """
    degrees_of_freedom = num_replicates - 1
    per_gate = (scipy.stats.chi2.cdf(degrees_of_freedom / (1 - D1_AGREEMENT) ** 2, degrees_of_freedom)
                - scipy.stats.chi2.cdf(degrees_of_freedom / (1 + D1_AGREEMENT) ** 2, degrees_of_freedom))
    return dict(per_gate=float(per_gate),
                rule=float(scipy.stats.binom.sf(D1_AGREEMENT_MIN_GATES - 1, num_gates, per_gate)))


def per_gate_noise(source, seeded):
    """Check (b): per-gate SD of the infidelity at the truth and 4300 shots, by four routes (module docstring)."""
    reported = importlib.import_module("57_reported_quantity_widths_4q")
    truth_widths = json.loads(reported.d1_output_path("truth").read_text())
    lan = np.asarray(truth_widths["lan_sigma_one_shot"]["infidelity"]) / np.sqrt(CHECKPOINT_SHOTS)
    van_trees = np.asarray(truth_widths["van_trees_sigma"]["infidelity"])[0, :, reported.SHOTS.index(CHECKPOINT_SHOTS)]  # tau = 2 tau_0
    bootstrap = reported.bootstrap_infidelity_sd()
    degrees_of_freedom = bootstrap["num_replicates"] - 1
    bootstrap_low, bootstrap_high = chi_square_interval(bootstrap["sd"], degrees_of_freedom)

    one_qubit = slice(0, NUM_ONE_QUBIT_GATES)
    pooled = float(np.sqrt(np.mean(bootstrap["sd"][one_qubit] ** 2)))
    pooled_degrees_of_freedom = NUM_ONE_QUBIT_GATES * degrees_of_freedom
    infidelity_truth = source["infidelity_truth"]
    result = dict(lan=lan, van_trees=van_trees, bootstrap=bootstrap["sd"], bootstrap_low=bootstrap_low, bootstrap_high=bootstrap_high,
                  num_replicates=bootstrap["num_replicates"], infidelity_truth=infidelity_truth,
                  pooled_one_qubit_bootstrap=pooled,
                  pooled_one_qubit_bootstrap_interval=chi_square_interval(pooled, pooled_degrees_of_freedom),
                  lan_over_pooled_bootstrap=float(lan[one_qubit].mean() / pooled),
                  rule_power=d1_rule_power(bootstrap["num_replicates"]))
    if seeded is not None:
        # two independent experiments (other circuits, other shot noise), same truth: per-run SD of the ratio
        differences = seeded["infidelity_ratio"][one_qubit] - source["infidelity_ratio"][one_qubit]
        relative = float(differences.std(ddof=1) / np.sqrt(2))
        mean_infidelity = float(infidelity_truth[one_qubit].mean())
        result.update(across_seeds_relative=relative, across_seeds=relative * mean_infidelity,
                      across_seeds_interval=tuple(value * mean_infidelity for value in chi_square_interval(relative, NUM_ONE_QUBIT_GATES - 1)),
                      lan_relative_one_qubit=float((lan[one_qubit] / infidelity_truth[one_qubit]).mean()))
    return result


def is_standard_fit(path: Path, summary: dict) -> bool:
    """A fit whose expected Lambda is n_id: truth inside the rank-4 model, SPAM fitted, sampled data.

    Excluded: truths outside the model (truth_gate_rank != 4: tests A and B of 7.9), SPAM held for the whole fit
    (stem with fz20: fewer free parameters), and the fit to exact probabilities (deviance at the truth about 0; sampled
    data give about 15 N).
    """
    return (summary.get("truth_gate_rank", 4) == 4 and "fz20" not in path.stem and summary.get("deviance_at_truth", 0) > 1.0)


def likelihood_ratio_survey(num_identifiable: int):
    """Check (c): Lambda / n_id for every standard rehearsal fit (not the bootstrap replicates).

    Lambda = D(truth) - D(fit). Under local asymptotic normality at the maximum, Lambda is chi-square with n_id degrees of
    freedom (Wilks), so Lambda / n_id = 1 +- sqrt(2 / n_id) = 1 +- 0.011.
    """
    rows = []
    for path in sorted(REHEARSAL_ROOT.glob("*/fits/*.json")):
        summary = json.loads(path.read_text())
        if "final_deviance" not in summary or not is_standard_fit(path, summary):
            continue
        run = json.loads((path.parent.parent / "run.json").read_text())
        rows.append(dict(folder=path.parent.parent.name, label=summary["label"], N=summary["N"], L_max=summary["L_max"],
                         shots=summary["num_shots"], incoherent_scale=run.get("incoherent_scale", 1.0),
                         design_seed=run.get("design_seed", 0), stopped_on_tolerance=summary["stopped_on_tolerance"],
                         num_outer_iterations=summary["num_outer_iterations"],
                         likelihood_ratio=summary["deviance_at_truth"] - summary["final_deviance"],
                         likelihood_ratio_over_n_id=(summary["deviance_at_truth"] - summary["final_deviance"]) / num_identifiable))
    return rows


def pattern_correlations(named_fits: dict):
    """Check (d): correlations between the one-qubit infidelity-ratio patterns, and each fit's between-gate SD."""
    one_qubit = slice(0, NUM_ONE_QUBIT_GATES)
    names = [name for name, fit in named_fits.items() if fit is not None]
    patterns = np.array([named_fits[name]["infidelity_ratio"][one_qubit] for name in names])
    return dict(names=names, correlation=np.corrcoef(patterns), between_gate_sd=patterns.std(axis=1, ddof=1))


def print_checkpoint(excess, noise, survey, correlations, num_identifiable):
    """The four checks of the checkpoint mode, as numbers."""
    print("\nCHECKPOINT (post hoc, 2026-12-21)")
    print("(a) A1 in absolute terms: decay-signed shift per survival entry (1e-3) at k = 0.5, 1, 2; exponent (0 floor, 1 proportional)")
    for name, values in excess["classes"].items():
        print(f"  {name:9s} shift {' '.join(f'{1e3 * value:+.3f}' for value in values['shift'])}, exponent {values['shift_exponent']:+.2f}; "
              f"weight-ratio excess {' '.join(f'{value:+.3f}' for value in values['weight_ratio_excess'])}, exponent "
              f"{values['weight_ratio_excess_exponent']:+.2f}")
    print(f"(b) per-gate SD of the infidelity at the truth and {CHECKPOINT_SHOTS} shots (1e-3): LAN / vT / bootstrap (R = "
          f"{noise['num_replicates']}, 95 % interval)")
    for gate, label in enumerate(GATE_LABELS):
        print(f"  {label:8s} {1e3 * noise['lan'][gate]:.3f} / {1e3 * noise['van_trees'][gate]:.3f} / {1e3 * noise['bootstrap'][gate]:.3f} "
              f"[{1e3 * noise['bootstrap_low'][gate]:.3f}, {1e3 * noise['bootstrap_high'][gate]:.3f}]")
    low, high = noise["pooled_one_qubit_bootstrap_interval"]
    print(f"  one-qubit pooled bootstrap SD {1e3 * noise['pooled_one_qubit_bootstrap']:.3f} [{1e3 * low:.3f}, {1e3 * high:.3f}]; "
          f"mean LAN / pooled bootstrap {noise['lan_over_pooled_bootstrap']:.2f}")
    if "across_seeds" in noise:
        low, high = noise["across_seeds_interval"]
        print(f"  across the two design seeds, per run: {1e3 * noise['across_seeds']:.3f} [{1e3 * low:.3f}, {1e3 * high:.3f}] "
              f"({noise['across_seeds_relative']:.3f} relative; LAN relative {noise['lan_relative_one_qubit']:.3f})")
    print(f"  power of D1's rule if LAN were exact: {noise['rule_power']['per_gate']:.2f} per gate, "
          f"{noise['rule_power']['rule']:.2f} for at least {D1_AGREEMENT_MIN_GATES} of {NUM_GATES}")
    print(f"(c) Lambda / n_id (n_id = {num_identifiable}; Wilks: 1 +- {np.sqrt(2 / num_identifiable):.3f})")
    for row in survey:
        print(f"  {row['folder']:30s} {row['label']:22s} ({row['N']}, {row['L_max']}) m {row['shots']:5d} k {row['incoherent_scale']:g} "
              f"{'tol' if row['stopped_on_tolerance'] else 'cap'} {row['num_outer_iterations']:2d}: Lambda {row['likelihood_ratio']:7.0f}, "
              f"Lambda / n_id {row['likelihood_ratio_over_n_id']:.2f}")
    print("(d) correlations of the one-qubit infidelity-ratio patterns; between-gate SD")
    for index, name in enumerate(correlations["names"]):
        print(f"  {name:14s} " + " ".join(f"{value:+.2f}" for value in correlations["correlation"][index])
              + f"   SD {correlations['between_gate_sd'][index]:.3f}")


def plot_checkpoint(excess, noise, survey):
    """Figure figures/4q_bias_checkpoint.png: checks (a)-(c) of the module docstring."""
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.edgecolor": AXIS, "axes.grid": True, "axes.spines.top": False, "axes.spines.right": False,
                         "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK,
                         "legend.frameon": False, "legend.fontsize": 6.5, "lines.linewidth": 1.6})
    figure, (excess_axis, noise_axis, ratio_axis) = plt.subplots(1, 3, figsize=(12.5, 3.7), gridspec_kw=dict(wspace=0.34, width_ratios=(1, 1.25, 1)))
    marker_style = dict(linestyle="none", markeredgecolor="white", markeredgewidth=0.6, markersize=7)

    # (a) absolute shift against k, log-log, with the two pictures through k = 1
    scales = excess["scales"]
    grid = np.geomspace(0.42, 2.4, 50)
    for (name, values), color in zip(excess["classes"].items(), (BLUE, ORANGE)):
        magnitude = 1e3 * np.abs(values["shift"])
        excess_axis.plot(grid, np.full_like(grid, magnitude[1]), color=color, lw=0.9, linestyle=":")
        excess_axis.plot(grid, magnitude[1] * grid, color=color, lw=0.9, linestyle="--")
        excess_axis.plot(scales, magnitude, marker="o", color=color, **marker_style)
        excess_axis.annotate(f"{name}, exponent {values['shift_exponent']:.2f}", (scales[-1], magnitude[-1]), xytext=(-4, 9),
                             textcoords="offset points", ha="right", fontsize=6.5, color=INK)
    excess_axis.plot([], [], color=SECONDARY_INK, lw=0.9, linestyle=":", label="floor (exponent 0)")
    excess_axis.plot([], [], color=SECONDARY_INK, lw=0.9, linestyle="--", label="proportional (exponent 1)")
    excess_axis.set_xscale("log")
    excess_axis.set_yscale("log")
    excess_axis.set_xticks(scales, ["×0.5", "×1", "×2"])
    excess_axis.set_yticks([0.3, 0.5, 1, 2, 3], ["0.3", "0.5", "1", "2", "3"])
    excess_axis.minorticks_off()
    excess_axis.set_xlabel("scale k of the rehearsal truth's incoherent part\n(the device's calibration level ≈ ×0.5)")
    excess_axis.set_ylabel("|shift per survival entry| (10⁻³)")
    excess_axis.set_title("(a) A1: the absolute excess barely grows with k")
    excess_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)

    # (b) per-gate noise of the infidelity: LAN, vT, bootstrap with its 95 % interval
    positions = np.arange(NUM_GATES)
    noise_axis.plot(positions - 0.18, 1e3 * noise["lan"], marker="o", color=BLUE, label="LAN (D1)", **marker_style)
    noise_axis.plot(positions, 1e3 * noise["van_trees"], marker="s", color=SECONDARY_INK, label="vT, τ = 2τ₀ (D1)", **marker_style)
    noise_axis.errorbar(positions + 0.18, 1e3 * noise["bootstrap"],
                        yerr=1e3 * np.vstack([noise["bootstrap"] - noise["bootstrap_low"], noise["bootstrap_high"] - noise["bootstrap"]]),
                        fmt="D", color=ORANGE, ecolor=ORANGE, elinewidth=0.9, capsize=0, markersize=5.5, markeredgecolor="white",
                        markeredgewidth=0.6, label=f"bootstrap SD, R = {noise['num_replicates']}, 95 % interval")
    if "across_seeds" in noise:
        one_qubit_span = (-0.4, NUM_ONE_QUBIT_GATES - 0.6)
        noise_axis.plot(one_qubit_span, [1e3 * noise["across_seeds"]] * 2, color=INK, lw=0.9, linestyle="--",
                        label="one-qubit SD per run, across design seeds 0 and 3")
    noise_axis.set_ylim(0, None)
    noise_axis.set_xticks(positions, GATE_LABELS, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.5)
    noise_axis.grid(axis="x", visible=False)
    noise_axis.set_ylabel(f"SD of 1 − F_e at {CHECKPOINT_SHOTS} shots (10⁻³)")
    noise_axis.set_title("(b) D1: LAN is wider than the bootstrap")
    noise_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)

    # (c) Lambda / n_id against shots per circuit, by incoherent scale
    for scale, color, marker in ((1.0, BLUE, "o"), (0.5, ORANGE, "D"), (2.0, INK, "s")):
        rows = [row for row in survey if row["incoherent_scale"] == scale]
        if rows:
            ratio_axis.plot([row["shots"] for row in rows], [row["likelihood_ratio_over_n_id"] for row in rows], marker=marker,
                            color=color, label=f"truth ×{scale:g}" + (" (rehearsal truth)" if scale == 1.0 else " (A1)"), **marker_style)
    ratio_axis.axhline(1, color=INK, lw=0.9)
    ratio_axis.annotate("Wilks: regular model at its maximum", (430, 1), xytext=(0, -9), textcoords="offset points", fontsize=6.5, color=INK)
    ratio_axis.set_xscale("log")
    ratio_axis.set_xticks([430, 1000, 2000, 4300], ["430", "1000", "2000", "4300"])
    ratio_axis.minorticks_off()
    ratio_axis.set_ylim(0, 1.1)
    ratio_axis.set_xlabel("shots per circuit")
    ratio_axis.set_ylabel("Λ / n_id = (D(truth) − D(fit)) / n_id")
    ratio_axis.set_title("(c) Λ stays well below n_id")
    ratio_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    figure.savefig(CHECKPOINT_FIGURE_PATH, dpi=200, bbox_inches="tight")
    print(f"\nfigure: {CHECKPOINT_FIGURE_PATH}")


def mode_checkpoint(arguments):
    """Post-hoc cross-checks (a)-(d) of the module docstring; JSON and figure."""
    plt.switch_backend("Agg")
    design_seed = arguments.design_seed if arguments.design_seed is not None else chosen_design_seed()
    source, scaled, seeded, held = load_all_fits(design_seed)
    if scaled[0.5] is None or scaled[2.0] is None:
        raise SystemExit("the checkpoint needs both A1 fits")
    reported = importlib.import_module("57_reported_quantity_widths_4q")
    num_identifiable = json.loads(reported.d1_output_path("truth").read_text())["num_identifiable"]
    excess = absolute_excess_against_scale(source, scaled)
    noise = per_gate_noise(source, seeded)
    survey = likelihood_ratio_survey(num_identifiable)
    correlations = pattern_correlations({"source": source, "A1 x0.5": scaled[0.5], "A1 x2": scaled[2.0],
                                         f"A2 seed {design_seed}": seeded, "A3 SPAM held": held})
    print_checkpoint(excess, noise, survey, correlations, num_identifiable)
    as_lists = lambda value: value.tolist() if isinstance(value, np.ndarray) else value
    CHECKPOINT_PATH.write_text(json.dumps(dict(
        note="post-hoc cross-checks after the A1-A3 and D1-D2 runs (56_bias_causes_4q.py checkpoint); not pre-registered",
        num_identifiable=num_identifiable,
        absolute_excess={name: {key: as_lists(value) for key, value in values.items()} for name, values in excess["classes"].items()},
        scales=excess["scales"].tolist(),
        per_gate_noise={key: (as_lists(value) if not isinstance(value, tuple) else [as_lists(item) for item in value]) for key, value in noise.items()},
        likelihood_ratio_survey=survey,
        pattern_correlations=dict(names=correlations["names"], correlation=correlations["correlation"].tolist(),
                                  between_gate_sd=correlations["between_gate_sd"].tolist())), indent=1, default=float))
    print(f"saved {CHECKPOINT_PATH}")
    plot_checkpoint(excess, noise, survey)


# ---------------------------------------------------------------- Lambda / n_id against u-bar (post hoc, 2026-12-21)

def one_shot_resolution(point_path: Path) -> dict:
    """Mean one-shot resolution of a design point: the mean of mu / sigma_one_shot over the one-qubit gates' three small
    Choi eigenvalues, and the same for CZ-CZ. Multiply by sqrt(m) for the resolution at m shots per circuit."""
    point = np.load(point_path)
    is_gate = point["small_eigenvalue_kinds"] == "gate"
    eigenvalues = point["small_eigenvalue_values"][is_gate].reshape(NUM_GATES, 3)
    one_shot_widths = point["small_eigenvalue_lan_sigma_one_shot"][is_gate].reshape(NUM_GATES, 3)
    resolution = eigenvalues / one_shot_widths
    return dict(one_qubit=float(resolution[:NUM_ONE_QUBIT_GATES].mean()), two_qubit=float(resolution[NUM_ONE_QUBIT_GATES:].mean()))


def design_point_path(num_circuits: int, max_length: int, prior_scale: int) -> Path:
    """Path of a stored design point of the design run."""
    return DESIGN_POINTS_DIRECTORY / f"N{num_circuits}_L{max_length}_x{prior_scale}.npz"


def resolution_of_fit(row: dict) -> dict:
    """One-shot resolution for a fit of the survey (likelihood_ratio_survey), with the source of the widths
    (module docstring, mode resolution). Raises FileNotFoundError if no point applies."""
    num_circuits, max_length, scale = row["N"], row["L_max"], row["incoherent_scale"]
    truth_point = REHEARSAL_ROOT / row["folder"] / "points" / f"N{num_circuits}_L{max_length}_x2.npz"
    if scale == 1.0 and truth_point.exists():
        return dict(one_shot_resolution(truth_point), source="truth")
    prior_scale = PRIOR_SCALE_OF_INCOHERENT_SCALE[scale]
    direct = design_point_path(num_circuits, max_length, prior_scale)
    if direct.exists():
        return dict(one_shot_resolution(direct), source=f"x{prior_scale} prior")
    # carry the x-prior point at the reference depth to max_length with the x2 prior's depth factor
    reference = one_shot_resolution(design_point_path(num_circuits, REFERENCE_DEPTH, prior_scale))
    factor_numerator = one_shot_resolution(design_point_path(num_circuits, max_length, 2))
    factor_denominator = one_shot_resolution(design_point_path(num_circuits, REFERENCE_DEPTH, 2))
    return dict(one_qubit=reference["one_qubit"] * factor_numerator["one_qubit"] / factor_denominator["one_qubit"],
                two_qubit=reference["two_qubit"] * factor_numerator["two_qubit"] / factor_denominator["two_qubit"],
                source=f"x{prior_scale} prior at depth {REFERENCE_DEPTH}, x2 depth factor")


def plot_resolution(rows: list):
    """Figure figures/4q_lambda_against_resolution.png: (a) Lambda / n_id against u-bar, (b) against the total shots M."""
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.edgecolor": AXIS, "axes.grid": True, "axes.spines.top": False, "axes.spines.right": False,
                         "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK,
                         "legend.frameon": False, "legend.fontsize": 6.5, "lines.linewidth": 1.6})
    figure, (resolution_axis, shots_axis) = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw=dict(wspace=0.28))
    series = ((1.0, BLUE, "o", "rehearsal truth (k = 1)"), (0.5, ORANGE, "D", "A1, k = 0.5"), (2.0, INK, "s", "A1, k = 2"))
    for axis, x_key in ((resolution_axis, "one_qubit_mean_u"), (shots_axis, "total_shots")):
        for scale, color, marker, label in series:
            for at_truth in (True, False):
                selected = [row for row in rows if row["incoherent_scale"] == scale and (row["width_source"] == "truth") == at_truth]
                if not selected:
                    continue
                axis.plot([row[x_key] for row in selected], [row["likelihood_ratio_over_n_id"] for row in selected], marker=marker,
                          linestyle="none", markersize=7, markeredgewidth=1.2, markeredgecolor=color if not at_truth else "white",
                          color=color if at_truth else "white", label=label if at_truth or scale != 1.0 else None)
        axis.axhline(1, color=INK, lw=0.9)
        axis.set_ylim(0, 1.1)
        axis.set_ylabel("Λ / n_id")
    resolution_axis.plot([], [], marker="o", linestyle="none", markersize=7, markeredgewidth=1.2, markeredgecolor=SECONDARY_INK,
                         color="white", label="hollow: widths from a design-prior stand-in")
    resolution_axis.annotate("Wilks: regular model at its maximum", (0.2, 1), xytext=(0, -9), textcoords="offset points",
                             fontsize=6.5, color=INK)
    # name each design once, at its first k = 1 fit with the fewest shots; offsets keep the 430-shot cluster legible
    label_offsets = {(2300, 24): (-6, -13), (2300, 40): (0, 9), (2300, 64): (8, -13), (3500, 40): (0, 9)}
    labelled = set()
    for row in sorted(rows, key=lambda row: row["shots"]):
        design = (row["N"], row["L_max"])
        if row["incoherent_scale"] == 1.0 and design not in labelled:
            labelled.add(design)
            resolution_axis.annotate(f"({row['N']}, {row['L_max']})", (row["one_qubit_mean_u"], row["likelihood_ratio_over_n_id"]),
                                     xytext=label_offsets.get(design, (0, 9)), textcoords="offset points", ha="center",
                                     fontsize=6, color=SECONDARY_INK)
    resolution_axis.set_xlim(0, None)
    resolution_axis.set_xlabel("ū: one-qubit small Choi eigenvalues / LAN widths, at the fit's shots")
    resolution_axis.set_title("(a) Against the resolution ū")
    resolution_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    shots_axis.set_xscale("log")
    shots_axis.set_xlabel("total shots M = N m")
    shots_axis.set_title("(b) Against the total shots M")
    figure.savefig(RESOLUTION_FIGURE_PATH, dpi=200, bbox_inches="tight")
    print(f"\nfigure: {RESOLUTION_FIGURE_PATH}")


def mode_resolution(arguments):
    """Lambda / n_id against u-bar for the fits of checkpoint (c); table, JSON and figure."""
    plt.switch_backend("Agg")
    reported = importlib.import_module("57_reported_quantity_widths_4q")
    num_identifiable = json.loads(reported.d1_output_path("truth").read_text())["num_identifiable"]
    rows = likelihood_ratio_survey(num_identifiable)
    for row in rows:
        resolution = resolution_of_fit(row)
        row.update(one_qubit_mean_u=resolution["one_qubit"] * np.sqrt(row["shots"]), cz_mean_u=resolution["two_qubit"] * np.sqrt(row["shots"]),
                   width_source=resolution["source"] + ("" if row["design_seed"] == 0 else ", design seed 0's point"),
                   total_shots=row["N"] * row["shots"])
    print(f"Lambda / n_id against u-bar (n_id = {num_identifiable}); u-bar at the fit's shots")
    for row in sorted(rows, key=lambda row: row["one_qubit_mean_u"]):
        print(f"  {row['folder']:30s} {row['label']:20s} ({row['N']}, {row['L_max']}) m {row['shots']:5d} k {row['incoherent_scale']:g}: "
              f"u-bar one-qubit {row['one_qubit_mean_u']:5.2f}, CZ-CZ {row['cz_mean_u']:5.2f}; M {row['total_shots']:.2e}; "
              f"Lambda / n_id {row['likelihood_ratio_over_n_id']:.3f}   [{row['width_source']}]")
    one_qubit_u = np.array([row["one_qubit_mean_u"] for row in rows])
    total_shots = np.array([row["total_shots"] for row in rows], dtype=float)
    ratios = np.array([row["likelihood_ratio_over_n_id"] for row in rows])
    rank_correlation = {"u-bar": float(scipy.stats.spearmanr(one_qubit_u, ratios)[0]),
                        "M": float(scipy.stats.spearmanr(total_shots, ratios)[0])}
    print(f"  Spearman rank correlation with Lambda / n_id: u-bar {rank_correlation['u-bar']:+.3f}, M {rank_correlation['M']:+.3f}")
    RESOLUTION_PATH.write_text(json.dumps(dict(note="post hoc: Lambda / n_id against u-bar (56_bias_causes_4q.py resolution)",
                                               num_identifiable=num_identifiable, rank_correlation=rank_correlation, rows=rows),
                                          indent=1, default=float))
    print(f"saved {RESOLUTION_PATH}")
    plot_resolution(rows)


def main():
    """Parse the mode and run it."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("seeds", help="A2 pre-check: choose the design seed from the gate counts")
    analyse = sub.add_parser("analyse", help="readings of A1-A3")
    analyse.add_argument("--design-seed", type=int, help="design seed of the A2 folder (default: the one chosen by the seeds mode)")
    checkpoint = sub.add_parser("checkpoint", help="post-hoc cross-checks after the runs")
    checkpoint.add_argument("--design-seed", type=int, help="design seed of the A2 folder (default: the one chosen by the seeds mode)")
    sub.add_parser("resolution", help="Lambda / n_id against the one-qubit resolution u-bar")
    arguments = parser.parse_args()
    {"seeds": mode_seeds, "analyse": mode_analyse, "checkpoint": mode_checkpoint, "resolution": mode_resolution}[arguments.mode](arguments)


if __name__ == "__main__":
    main()
