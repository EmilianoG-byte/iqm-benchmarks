"""Design helpers shared by scripts 31 (design at the prior) and 33 (the same scan at the device estimate, result R3).

Criterion (TRANSFERABILITY.md Section 4 with the device-test choices): m_vT = smallest m with
1.96 max_f sigma_vT(tau = 2 tau_0) <= delta over the gauge-fixed PTM elements, m_design = margin x m_vT. Budget:
m_design <= max_shots_per_circuit and N m_design <= max_total_shots; among feasible designs the smallest N (more shots
per circuit, fewer circuits), then the smallest m_design. If none is feasible: the design whose worst van Trees width at
its largest affordable m is smallest. PTM: Pauli transfer matrix. LAN: local asymptotic normality.
"""
import numpy as np
from scipy.stats import norm

import ptm_design as pdz
from mGST.simulate import generate_sequence_indices

SHOT_GRID = np.logspace(1.5, 6.5, 101)                  # as in script 24
Z_95 = 1.96


def design_indices(num_gates, num_circuits, L_max, seed):
    """mGST sequences of a design: `generate_sequence_indices` with `ptm_design.seq_len_list(L_max)`."""
    return generate_sequence_indices(num_gates=num_gates, num_circuits=num_circuits, seq_len_list=pdz.seq_len_list(L_max), seed=seed)["gate_indices"]


def identifiability_threshold(point, L_max, candidate_numbers_of_circuits, seed=0):
    """Smallest number of circuits whose Fisher information has the full rank, i.e. the rank reached at the largest
    candidate. Returns (threshold, full rank)."""
    kraus, povm, state = point["operators"]
    rank_of = lambda N: pdz.fisher_decomposition(kraus, povm, state, design_indices(kraus.shape[0], N, L_max, seed), basis=point["T"])["rank"]
    candidates = sorted(candidate_numbers_of_circuits)
    full_rank = rank_of(candidates[-1])
    for N in candidates:
        if rank_of(N) == full_rank:
            return N, full_rank
    return candidates[-1], full_rank


def reference_prior_width(point, reference_N, delta, L_max=14, seed=0):
    """tau_0 of `ptm_design.prior_width` at the reference design (reference_N circuits, L_max 14, seed 0, m = 1000),
    the convention of the simulations (N = 400 at 2Q)."""
    kraus, povm, state = point["operators"]
    fisher = pdz.fisher_decomposition(kraus, povm, state, design_indices(kraus.shape[0], reference_N, L_max, seed), basis=point["T"])
    return pdz.prior_width(kraus, fisher, eps=delta)


def scan_requirements(point, tau0, N_list, L_list, design_seed, delta, margin, max_total_shots, max_shots_per_circuit, scan_path, label):
    """Design scan (`ptm_design.extend_scan`, cached in scan_path) and the per-design requirements with the recipe
    columns "m design (recipe)" = margin x m_vT, its total shots and "within budget". Returns (requirements, rows, meta)."""
    num_gates = point["operators"][0].shape[0]
    pdz.extend_scan(scan_path, point, N_list, L_list, [design_seed], SHOT_GRID, [2 * tau0, tau0], delta, tau0, label)
    rows, meta = pdz.load_scan(scan_path)
    requirements = pdz.design_requirements(rows, meta, delta, num_gates=num_gates, tau_index=0)
    requirements["m design (recipe)"] = margin * requirements["m vT"]
    requirements["N m (recipe, 1e6)"] = requirements["N"] * requirements["m design (recipe)"] / 1e6
    requirements["within budget"] = ((requirements["m design (recipe)"] <= max_shots_per_circuit)
                                     & (requirements["N"] * requirements["m design (recipe)"] <= max_total_shots))
    return requirements, rows, meta


def select_design(requirements, rows, meta, max_total_shots, max_shots_per_circuit):
    """The design chosen by the budget rule (module docstring). Returns (row of `requirements`, description)."""
    feasible = requirements[requirements["within budget"]]
    if len(feasible):
        return feasible.sort_values(["N", "m design (recipe)"]).iloc[0], "smallest feasible N, then smallest m_design"
    worst_widths = []
    for _, row in requirements.iterrows():
        affordable = min(max_shots_per_circuit, max_total_shots / row["N"])
        design_row = next(r for r in rows if r["L"] == row["L_max"] and r["N"] == row["N"])
        worst_widths.append(np.interp(np.log(affordable), np.log(meta["m_grid"]), design_row["max_vt"][0]))
    requirements = requirements.assign(**{"worst vT at affordable m": worst_widths})
    return (requirements.sort_values("worst vT at affordable m").iloc[0],
            "no design within budget: smallest worst van Trees width at the largest affordable m")


def element_predictions(point, indices, num_shots, tau, delta):
    """Per-element widths at a design and m shots: van Trees (prior width tau) and LAN, and the predicted fraction of
    elements within delta, mean_f [2 Phi(delta / sigma_f) - 1] (Gaussian errors with standard deviation sigma_f)."""
    kraus, povm, state = point["operators"]
    fisher = pdz.fisher_decomposition(kraus, povm, state, indices, num_shots=1, basis=point["T"])
    widths = pdz.element_widths(point["D"], fisher, [num_shots], [tau], eps=delta)
    sigma_vt = widths["sigma_vt"][0, :, 0]
    sigma_lan = widths["sigma_lan1"] / np.sqrt(num_shots)
    within = lambda sigma: float(np.mean(2 * norm.cdf(delta / sigma) - 1))
    return dict(sigma_vt=sigma_vt, sigma_lan=sigma_lan, estimable_fraction=float(widths["estimable"].mean()),
                within_delta_vt=within(sigma_vt), within_delta_lan=within(sigma_lan),
                worst_vt=float(sigma_vt.max()), worst_lan=float(sigma_lan.max()))
