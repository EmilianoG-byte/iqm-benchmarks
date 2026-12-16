"""Presentation figures of the 2Q device test (Garnet QB1-QB2, 2026-11-30) for a non-specialist audience.

Reads only saved outputs of 31_device_design.py and 33_device_fit_bootstrap.py; computes no Fisher information.
"Our design tool" = van Trees width at the high prior (pre-registered); "standard error-bar formula" = LAN width
(inverse Fisher information, as behind pyGSTi's error bars) at the same prior. Both without the 1.5x margin.

Writes to figures/outreach/:
    0_design_schematic       the four design steps (no data), as the top row of report_4q Figure 1
    1_prediction_vs_device   worst element error versus shots per circuit, with the device result
    2_shots_needed           total shots to reach delta: standard formula, our tool, what was run
    3_parity                 predicted versus observed 95% half-width of every PTM element
    3_parity_with_standard   the same, with the standard formula's predictions added
    4_noise_vs_calibration   device gate error / calibration gate error, against the x2 design assumption
    5_planning_map           total shots to reach delta over (L_max, N); and side by side with the standard formula

Usage: python 55_outreach_figures.py
"""
import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter, NullFormatter

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "data" / "device" / "2026-11-30_garnet_QB1_QB2"
OUT = HERE.parent / "figures" / "outreach"
Z = 1.96
GATE_LABELS = ["Idle", "Rx(π/2) QB1", "Rx(π/2) QB2", "Ry(π/2) QB1", "Ry(π/2) QB2", "CZ"]

OURS, STANDARD, DEVICE, MUTED, TARGET = "#2a78d6", "#eb6834", "#0b0b0b", "#6b6a66", "#1baf7a"
LABEL_OURS = "Our design tool (predicted before the run)"
LABEL_STANDARD = "Standard error-bar formula"
LABEL_DEVICE = "Measured on IQM Garnet"

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "axes.labelsize": 13, "legend.fontsize": 11.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": "0.92",
    "grid.linewidth": 0.8, "figure.dpi": 100, "savefig.dpi": 220, "savefig.bbox": "tight"})

percent = FuncFormatter(lambda value, _: f"{100 * value:g}%")
thousands = lambda shots: f"{shots / 1e6:.3g} M" if shots >= 1e6 else f"{shots / 1e3:.0f} k"


def subtitle(axis, text):
    axis.text(0, 1.0, text, transform=axis.transAxes, ha="left", va="bottom", fontsize=11.5, color=MUTED)


def save(figure, name):
    for suffix in ("png", "pdf"):
        figure.savefig(OUT / f"{name}.{suffix}")
    plt.close(figure)
    print(f"wrote {OUT / name}.png/.pdf")


def load():
    design = json.loads((RUN / "design.json").read_text())
    analysis = json.loads((RUN / "device" / "analysis.json").read_text())
    arrays = np.load(RUN / "device" / "analysis.npz")
    scan = np.load(RUN / "scan_high.npz", allow_pickle=True)
    chosen = design["design"]
    row = next(r for r in scan["rows"] if r["L"] == chosen["L_max"] and r["N"] == chosen["N"])
    return dict(design=design, analysis=analysis, arrays=arrays, row=row, shot_grid=np.asarray(scan["m_grid"], dtype=float),
                requirements=pd.read_csv(RUN / "requirements_high.csv"), delta=design["delta"],
                N=chosen["N"], L_max=chosen["L_max"], m_run=chosen["num_shots"],
                m_ours=design["m"]["vT_high"], m_standard=design["m"]["LAN_high"])


def figure_prediction(d):
    m, delta = d["shot_grid"], d["delta"]
    ours = Z * d["row"]["max_vt"][0]
    standard = Z * d["row"]["sigma_lan1"].max() / np.sqrt(m)
    worst_observed = d["analysis"]["R1"]["worst 1.96 s"]

    figure, axis = plt.subplots(figsize=(9.5, 5.6))
    axis.axhspan(1e-4, delta, color=TARGET, alpha=0.08, lw=0)
    axis.axhline(delta, color=TARGET, lw=1.4)
    axis.text(48, 2.1e-3, "target zone: every gate entry within ±1%", color=TARGET, fontsize=11.5, va="bottom", fontweight="bold")
    axis.plot(m, standard, color=STANDARD, lw=3, ls=(0, (1.2, 1.6)), solid_capstyle="round", label=LABEL_STANDARD)
    axis.plot(m, ours, color=OURS, lw=3.2, label=LABEL_OURS)
    for shots, colour in ((d["m_ours"], OURS), (d["m_standard"], STANDARD)):
        axis.plot([shots], [delta], "o", ms=9, color=colour, mec="white", mew=1.8, zorder=5)
        axis.text(shots, delta * 1.22, f"{shots:,.0f}", color=colour, ha="center", va="bottom", fontsize=12, fontweight="bold")
    axis.annotate("", xy=(d["m_ours"] * 1.12, delta * 1.75), xytext=(d["m_standard"] / 1.12, delta * 1.75),
                  arrowprops=dict(arrowstyle="->", color=DEVICE, lw=1.6, shrinkA=0, shrinkB=0))
    axis.text(np.sqrt(d["m_ours"] * d["m_standard"]), delta * 1.95, f"{d['m_standard'] / d['m_ours']:.0f}× fewer shots",
              ha="center", va="bottom", fontsize=13, fontweight="bold")
    axis.plot([d["m_run"]], [worst_observed], "D", ms=12, color=DEVICE, mec="white", mew=1.8, zorder=6, label=LABEL_DEVICE)
    axis.annotate(f"device: {100 * worst_observed:.2f}%\npredicted: {100 * d['analysis']['R2']['vT high prior']['worst 1.96 sigma']:.2f}%",
                  xy=(d["m_run"], worst_observed), xytext=(d["m_run"] * 1.6, worst_observed * 0.42), fontsize=11.5,
                  arrowprops=dict(arrowstyle="-", color=DEVICE, lw=1), va="center")
    axis.set(xscale="log", yscale="log", xlim=(40, 2.5e4), ylim=(1.5e-3, 1.2e-1),
             xlabel="shots per circuit", ylabel="largest error on any gate entry (95%)")
    axis.yaxis.set_major_formatter(percent)
    axis.yaxis.set_minor_formatter(NullFormatter())
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axis.set_title("We predicted the device result before running it", pad=30)
    subtitle(axis, f"Two-qubit gate set tomography, {d['N']} circuits; prediction from calibration data only")
    axis.legend(frameon=False, loc="upper right")
    save(figure, "1_prediction_vs_device")


def figure_shots(d):
    N = d["N"]
    bars = [("Standard error-bar\nformula says", N * d["m_standard"], STANDARD, f"{d['m_standard']:,.0f} shots/circuit"),
            ("Our design tool\nsays", N * d["m_ours"], OURS, f"{d['m_ours']:,.0f} shots/circuit"),
            ("What we ran\n(+50% safety margin)", N * d["m_run"], DEVICE, f"{d['m_run']:,} shots/circuit · target reached ✓")]
    figure, axis = plt.subplots(figsize=(9.5, 4.2))
    positions = np.arange(len(bars))[::-1]
    for position, (label, total, colour, detail) in zip(positions, bars):
        axis.barh(position, total, color=colour, height=0.62, alpha=0.9 if colour != DEVICE else 0.8)
        axis.text(total + 1.5e4, position + 0.08, thousands(total) + " shots", va="bottom", fontsize=13, fontweight="bold", color=colour)
        axis.text(total + 1.5e4, position - 0.06, detail, va="top", fontsize=11, color=MUTED)
    axis.set_yticks(positions, [label for label, *_ in bars])
    axis.tick_params(axis="y", length=0, labelsize=12.5, labelcolor=DEVICE)
    axis.set_xlim(0, 1.55e6)
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: thousands(value) if value else "0"))
    axis.set_xlabel(f"total QPU shots ({N} circuits)")
    axis.grid(axis="y", visible=False)
    axis.spines["left"].set_visible(False)
    axis.set_title(f"{d['m_standard'] / d['m_ours']:.0f}× fewer shots to learn every gate to ±1%", pad=30)
    subtitle(axis, "Two-qubit gate set tomography on IQM Garnet; the device confirmed the smaller number is enough")
    save(figure, "2_shots_needed")


def parity_axes(axis, delta, low, high):
    axis.fill_between([low, delta], low, delta, color=TARGET, alpha=0.08, lw=0)
    axis.plot([low, high], [low, high], color=MUTED, lw=1.3)
    axis.text(1.3e-3, 1.3e-3 * 1.15, "prediction = measurement", rotation=45, rotation_mode="anchor",
              ha="right", va="bottom", fontsize=11, color=MUTED, transform_rotates_text=True)
    for line in (axis.axhline, axis.axvline):
        line(delta, color=TARGET, lw=1.2, ls="--")
    axis.text(low * 1.08, delta * 1.08, "±1% target", color=TARGET, fontsize=11, fontweight="bold", va="bottom")
    axis.set(xscale="log", yscale="log", xlim=(low, high), ylim=(low, high), aspect="equal")
    for which in (axis.xaxis, axis.yaxis):
        which.set_major_formatter(percent)
        which.set_minor_formatter(NullFormatter())
    axis.set_ylabel("measured error bar (device bootstrap)")


def figure_parity(d, with_standard):
    arrays, delta = d["arrays"], d["delta"]
    predicted, observed = Z * arrays["sigma vT high prior"], Z * arrays["bootstrap_sd"]
    inside = int(np.sum(observed <= delta))
    ratio = np.median(observed / predicted)
    low, high = 4e-4, (6e-2 if with_standard else 1.6e-2)

    figure, axis = plt.subplots(figsize=(7.6 if with_standard else 6.8, 6.8))
    parity_axes(axis, delta, low, high)
    if with_standard:
        axis.scatter(Z * arrays["sigma LAN high prior"], observed, s=10, color=STANDARD, alpha=0.35, lw=0, label=LABEL_STANDARD)
    axis.scatter(predicted, observed, s=12, color=OURS, alpha=0.5, lw=0, label=LABEL_OURS)
    axis.set_xlabel("predicted error bar (before the run)")
    if with_standard:
        standard_ratio = np.median(observed / (Z * arrays["sigma LAN high prior"]))
        axis.set_title("Our tool sits on the diagonal", pad=30)
        subtitle(axis, f"{len(observed)} gate entries; the standard formula overestimates by ~{1 / standard_ratio:.0f}×")
        legend = axis.legend(frameon=False, loc="upper left", markerscale=2.2, bbox_to_anchor=(0, 0.93))
        for handle in legend.legend_handles:
            handle.set_alpha(0.9)
    else:
        axis.set_title("The predicted error bars were right", pad=30)
        subtitle(axis, f"{len(observed)} gate entries (dots) · {inside} within ±1% · measured ≈ {ratio:.1f}× predicted")
        axis.text(high / 1.15, low * 1.25, "below the diagonal:\nprediction is on the safe side", ha="right", va="bottom",
                  fontsize=10.5, color=MUTED)
    save(figure, "3_parity_with_standard" if with_standard else "3_parity")


def figure_noise(d):
    r4, scale = d["analysis"]["R4"], d["design"]["high_scale"]
    ratio = np.asarray(r4["gate infidelity estimate"]) / np.asarray(r4["gate infidelity target (calibration)"])
    order = np.argsort(ratio)
    positions = np.arange(len(order))

    figure, axis = plt.subplots(figsize=(9.5, 4.8))
    axis.axvspan(0, scale, color=OURS, alpha=0.08, lw=0)
    axis.axvline(1, color=MUTED, lw=1.3)
    axis.axvline(scale, color=OURS, lw=1.3, ls="--")
    axis.text(1.03, len(order) - 0.6, "calibration numbers", color=MUTED, fontsize=11, va="bottom")
    axis.text(scale + 0.03, len(order) - 0.6, f"what the design assumed (×{scale:g})", color=OURS, fontsize=11, va="bottom")
    for position, index in zip(positions, order):
        axis.plot([1, ratio[index]], [position, position], color="0.82", lw=3, solid_capstyle="round", zorder=1)
    colours = [DEVICE if value <= scale else STANDARD for value in ratio[order]]
    axis.scatter(ratio[order], positions, s=110, color=colours, edgecolor="white", linewidth=1.5, zorder=3)
    for position, value in zip(positions, ratio[order]):
        axis.text(value + (0.07 if value >= 1 else -0.07), position, f"{value:.1f}×", va="center",
                  ha="left" if value >= 1 else "right", fontsize=11.5, fontweight="bold")
    axis.set_yticks(positions, [GATE_LABELS[index] for index in order])
    axis.tick_params(axis="y", length=0, labelcolor=DEVICE)
    axis.set(xlim=(0, max(3.0, ratio.max() + 0.4)), ylim=(-0.6, len(order) - 0.1),
             xlabel="gate error on the device ÷ gate error from calibration")
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
    axis.grid(axis="y", visible=False)
    axis.spines["left"].set_visible(False)
    worse = int(np.sum(ratio > 1))
    axis.set_title("The device was noisier than calibration said, and the design still worked", pad=30)
    subtitle(axis, f"{worse} of {len(ratio)} gates had more error than calibrated; "
                   f"{int(np.sum(ratio > scale))} exceeded even the ×{scale:g} assumption, yet every entry stayed within ±1%")
    save(figure, "4_noise_vs_calibration")


def planning_grid(requirements, column):
    table = requirements.assign(total=requirements["N"] * requirements[column]).pivot(index="L_max", columns="N", values="total")
    return table.sort_index(ascending=False)


def draw_map(axis, table, norm, chosen, cmap):
    image = axis.imshow(table.values, cmap=cmap, norm=norm, aspect="auto")
    for (i, j), value in np.ndenumerate(table.values):
        shade = norm(value)
        is_chosen = chosen is not None and (table.index[i], table.columns[j]) == chosen
        label = thousands(value) + ("\nrun on device" if is_chosen else "")
        axis.text(j, i, label, ha="center", va="center", fontsize=10 if is_chosen else 11.5, fontweight="bold", linespacing=1.4,
                  color="white" if shade > 0.55 else DEVICE)
    axis.set_xticks(range(table.shape[1]), table.columns)
    axis.set_yticks(range(table.shape[0]), table.index)
    axis.set(xlabel="number of circuits", ylabel="longest circuit (gates)")
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.tick_params(length=0)
    if chosen is not None:
        i, j = list(table.index).index(chosen[0]), list(table.columns).index(chosen[1])
        axis.add_patch(plt.Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, ec=TARGET, lw=3.5))
    return image


def figure_planning(d):
    requirements, chosen, cmap = d["requirements"], (d["L_max"], d["N"]), "YlGnBu"
    ours = planning_grid(requirements, "m vT")
    figure, axis = plt.subplots(figsize=(8.4, 6.2))
    norm = LogNorm(ours.values.min() / 1.2, ours.values.max() * 1.2)
    image = draw_map(axis, ours, norm, chosen, cmap)
    bar = figure.colorbar(image, ax=axis, fraction=0.045, pad=0.03)
    bar.set_label("total shots to reach ±1% on every gate")
    bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: thousands(value)))
    bar.ax.yaxis.set_minor_formatter(NullFormatter())
    bar.set_ticks([5e4, 1e5, 2e5, 4e5])
    axis.set_title("Planning map: what each experiment would cost", pad=30)
    subtitle(axis, "Each cell: one candidate two-qubit experiment, evaluated on a laptop with no QPU time")
    save(figure, "5_planning_map")

    standard = planning_grid(requirements, "m LAN")
    figure, axes = plt.subplots(1, 2, figsize=(14.5, 6.0), sharey=True)
    norm = LogNorm(ours.values.min() / 1.2, standard.values.max() * 1.2)
    draw_map(axes[0], ours, norm, chosen, cmap)
    image = draw_map(axes[1], standard, norm, None, cmap)
    axes[1].set_ylabel("")
    axes[0].set_title("Our design tool", pad=10, color=OURS)
    axes[1].set_title("Standard error-bar formula", pad=10, color=STANDARD)
    bar = figure.colorbar(image, ax=axes, fraction=0.03, pad=0.02)
    bar.set_label("total shots to reach ±1% on every gate (same scale)")
    bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: thousands(value)))
    bar.ax.yaxis.set_minor_formatter(NullFormatter())
    ratio = (standard / ours).values
    figure.suptitle(f"The standard formula asks for {np.min(ratio):.0f}-{np.max(ratio):.0f}× more shots for every candidate experiment",
                    x=0.08, ha="left", fontsize=15, fontweight="bold", y=1.0)
    save(figure, "5_planning_map_vs_standard")


DESIGN_STEPS = [
    ("Rough guess", "Turn calibration numbers into a noisy model of every gate, deliberately noisier than calibrated"),
    ("Predict", "Fisher information predicts the error bar of every gate entry, for each candidate design"),
    ("Select", "Pick the cheapest experiment that reaches the target accuracy, with a safety margin"),
    ("Rehearse", "Simulate the chosen experiment, fit it like device data, and check the prediction"),
]


def figure_schematic():
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
    figure, axis = plt.subplots(figsize=(15, 3.3))
    axis.set(xlim=(0, 100), ylim=(6.5, 30))
    axis.axis("off")
    width, gap, top, height = 19.2, 3.0, 24.0, 15.0
    tint = "#eaf2fc"
    axis.add_patch(FancyBboxPatch((0.4, 7.3), 4 * width + 3 * gap + 1.2, 22.2, boxstyle="round,pad=0,rounding_size=1.4",
                                  fc="none", ec=OURS, lw=1.2, ls=(0, (4, 3)), alpha=0.7))
    axis.text(1.6, 27.6, "Experiment design: on a computer, no QPU time", color=OURS, fontsize=13, fontweight="bold", va="center")
    for index, (title, body) in enumerate(DESIGN_STEPS):
        left = 1.0 + index * (width + gap)
        axis.add_patch(FancyBboxPatch((left, top - height), width, height, boxstyle="round,pad=0,rounding_size=1.2",
                                      fc=tint, ec=OURS, lw=1.6))
        axis.add_patch(Circle((left + 2.4, top - 2.6), 1.55, fc=OURS, ec="none"))
        axis.text(left + 2.4, top - 2.65, str(index + 1), color="white", fontsize=13, fontweight="bold", ha="center", va="center")
        axis.text(left + 4.7, top - 2.6, title, color=DEVICE, fontsize=15, fontweight="bold", va="center")
        axis.text(left + 1.4, top - 5.4, textwrap.fill(body, 24), color=DEVICE, fontsize=11.5, va="top", linespacing=1.4)
        if index < len(DESIGN_STEPS) - 1:
            axis.add_patch(FancyArrowPatch((left + width + 0.2, top - height / 2), (left + width + gap - 0.2, top - height / 2),
                                           arrowstyle="-|>", mutation_scale=20, color=OURS, lw=2))
    run_left = 1.0 + 4 * (width + gap) + 0.6
    axis.add_patch(FancyArrowPatch((run_left - gap + 0.6, top - height / 2), (run_left + 0.1, top - height / 2),
                                   arrowstyle="-|>", mutation_scale=20, color=MUTED, lw=2))
    axis.add_patch(FancyBboxPatch((run_left + 0.3, top - height / 2 - 4.5), 99.4 - run_left - 0.3, 9.0,
                                  boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=MUTED, lw=1.4, ls=(0, (3, 2))))
    axis.text((run_left + 0.3 + 99.4) / 2, top - height / 2, "Run on\nthe QPU", color=MUTED, fontsize=12.5,
              fontweight="bold", ha="center", va="center", linespacing=1.3)
    save(figure, "0_design_schematic")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    figure_schematic()
    d = load()
    figure_prediction(d)
    figure_shots(d)
    figure_parity(d, with_standard=False)
    figure_parity(d, with_standard=True)
    figure_noise(d)
    figure_planning(d)


if __name__ == "__main__":
    main()
