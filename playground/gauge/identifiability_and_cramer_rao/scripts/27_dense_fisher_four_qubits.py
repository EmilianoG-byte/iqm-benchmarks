"""Validation of the dense Fisher route (`fisher_dense.py`) at one four-qubit point, against the matrix-free route.

There is no dense reference at four qubits, so the dense results are checked against the matrix-free code of
`fisher_matrix_free.py` (VALIDITY.md Section 8.1) at the point and design of script 20:

    four-qubit gate set of `create_4q_gst_config` (4 Rx(pi/2), 4 Ry(pi/2), CZ-CZ), truth = target followed by random noise
    channels of Kraus rank 4 (noise seed 42), state and POVM rank 4, gauge-fixed to the target;
    N = 2000 circuits, seq_len_list = [1, 10, 19], design seed 12345; m = 500 shots per circuit.

Checks (the notebook `dense_fisher_validation.ipynb` shows the saved results):
1. tangent projector: block basis versus `fisher_matrix_free.project_tangent`;
2. Fisher product: dense F_1 v versus the matrix-free product, for random vectors;
3. rank: numerical rank versus the number of identifiable parameters, 17 376 (open item of VALIDITY Section 8);
4. widths of four quantities: dense van Trees width inside the Lanczos interval (Gauss lower and Gauss-Radau upper
   bound), dense LAN width above the Lanczos lower bound;
5. gauge-fixed gradients of three Pauli transfer matrix elements: dense (structured) versus matrix-free;
6. widths of all 587 520 elements, of the small eigenvalues of gates, state and effects, and the prior width tau_0;
7. wall-clock time and peak memory of every step.
No design requirements are computed here (VALIDITY 8.2, plan step iii).

Usage:
    python 27_dense_fisher_four_qubits.py [--noise-strength 0.3] [--num-circuits 2000] [--max-length 19]
                                          [--num-shots 500] [--lanczos-steps 50] | tee ../data/27_..._output.txt
Runtime: 32 minutes on a laptop with 16 GB of memory (Apple M2 Pro), peak memory 5.2 GB (run of 2026-11-25). Of these,
5 minutes are the matrix-free reference and 6 minutes the second pass over all elements (one m, kept per element).
Output: data/27_dense_fisher_four_qubits_noise<s>_N<N>.npz.
"""
import argparse
import gc
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
# Reverse-mode derivatives of real functions through complex intermediates drop an imaginary part by design.
warnings.filterwarnings("ignore", message="Casting complex values to real")

import fisher_dense
import fisher_matrix_free
import ptm_design
from mGST.simulate import generate_sequence_indices, apply_noisy_kraus_tensors_to_target_gate_set, get_random_noisy_kraus_tensors_for_gate_set
from mGST.utility_functions_comparisons import (create_4q_gst_config, target_kraus_tensor_from_configuration, generate_target_povm,
                                                generate_target_state, get_compressed_rep_from_mgst_output)

DATA_FOLDER = Path(__file__).resolve().parent.parent / "data"
CZ_CZ_GATE = 8
NUM_SHOTS_GRID = np.logspace(1.5, 6.5, 101)          # as script 24
PTM_ELEMENTS_TO_CHECK = [(8, 1, 1), (0, 5, 9), (8, 200, 37)]


def peak_memory_gigabytes() -> float:
    """Peak resident memory of this process so far, in GB (getrusage reports bytes on macOS, kilobytes on Linux)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e9 if sys.platform == "darwin" else peak / 1e6


def four_qubit_gate_set(noise_strength: float, noise_seed: int = 42, ranks=(4, 4, 4)):
    """Target and noisy gate set of script 20: the 9 gates of `create_4q_gst_config` followed by random noise channels.

    Args:
        noise_strength: `noise_strength` of `get_random_noisy_kraus_tensors_for_gate_set`.
        noise_seed: seed of the noise channels (42 is the truth of scripts 07-20).
        ranks: Kraus, state and POVM rank of the model.

    Returns:
        (target_kraus of shape (9, 1, 16, 16), (kraus, povm, state) of the noisy gate set).
    """
    kraus_rank, state_rank, povm_rank = ranks
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        configuration = create_4q_gst_config(kraus_rank=1, num_gate_sequences=100, shots=100)
        target_kraus, _ = target_kraus_tensor_from_configuration(configuration, backend="iqmfakeapollo")
    target = {"kraus": target_kraus, "povm": generate_target_povm(16), "state": generate_target_state(16)}
    noise = get_random_noisy_kraus_tensors_for_gate_set(num_gates=9, dim=16, rank_kraus=kraus_rank, noise_strength=noise_strength, seed=noise_seed)
    superoperators = apply_noisy_kraus_tensors_to_target_gate_set(kraus_tensors_noisy=noise, target_gate_set=target, is_target_vectorized=True)
    gate_set = get_compressed_rep_from_mgst_output(*superoperators.values(), kraus_rank=kraus_rank, state_rank=state_rank, povm_rank=povm_rank)
    return jnp.asarray(target_kraus), tuple(jnp.asarray(operator) for operator in gate_set)


def log(message: str, start_time: float) -> None:
    """Print a message with the elapsed time and the peak memory so far."""
    print(f"[{time.perf_counter() - start_time:6.0f} s, peak {peak_memory_gigabytes():4.1f} GB] {message}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--noise-strength", type=float, default=0.3)
    parser.add_argument("--num-circuits", type=int, default=2000)
    parser.add_argument("--max-length", type=int, default=19)
    parser.add_argument("--design-seed", type=int, default=12345)
    parser.add_argument("--num-shots", type=float, default=500.0)
    parser.add_argument("--lanczos-steps", type=int, default=50)
    parser.add_argument("--circuits-per-batch", type=int, default=128)
    arguments = parser.parse_args()
    start_time = time.perf_counter()
    num_shots = arguments.num_shots
    prior_widths_for_comparison = (0.01, 0.03)            # as script 20
    seconds = {}
    results = {}

    # ------------------------------------------------------------ evaluation point and design
    timer = time.perf_counter()
    target_kraus, truth = four_qubit_gate_set(arguments.noise_strength)
    gauge_fixed_point, gauge_fixing_info = fisher_matrix_free.gauge_fix_to_target(*truth, target_kraus)
    kraus, povm, state = gauge_fixed_point
    shapes = ptm_design._shapes(*gauge_fixed_point)
    num_identifiable = fisher_matrix_free.num_identifiable_parameters(shapes)
    sequences = generate_sequence_indices(num_gates=9, num_circuits=arguments.num_circuits,
                                          seq_len_list=ptm_design.seq_len_list(arguments.max_length), seed=arguments.design_seed)["gate_indices"]
    seconds["gate set and gauge fixing"] = time.perf_counter() - timer
    log(f"point: noise strength {arguments.noise_strength}, gauge cost {gauge_fixing_info['cost']:.4e}; design: {len(sequences)} circuits, "
        f"seq_len_list {ptm_design.seq_len_list(arguments.max_length)}; {num_identifiable} identifiable parameters, "
        f"{fisher_matrix_free.num_tangent_directions(shapes)} tangent directions", start_time)

    # ------------------------------------------------------------ matrix-free reference (VALIDITY 8.1)
    timer = time.perf_counter()
    problem = fisher_matrix_free.fisher_problem(*gauge_fixed_point, sequences, contraction="grouped")
    gauge = fisher_matrix_free.gauge_context(problem, target_kraus)
    random_generator = np.random.default_rng(0)
    random_vectors = [np.asarray(problem.project(jnp.asarray(random_generator.normal(size=problem.theta.shape[0])))) for _ in range(2)]
    matrix_free_products = [np.asarray(problem.matvec(jnp.asarray(vector))) for vector in random_vectors]
    matrix_free_projections = [np.asarray(fisher_matrix_free.project_tangent(gauge_fixed_point, jnp.asarray(2.0 * vector + 0.5))) for vector in random_vectors]
    log("matrix-free: Fisher products of 2 random vectors done", start_time)

    combination_coefficients, num_combined = fisher_matrix_free.random_ptm_coefficients(shapes, seed=1, gate=CZ_CZ_GATE)
    choi_spectra = np.asarray(ptm_design.choi_eigenvalues(kraus))
    quantities = [
        ("smallest Choi eigenvalue, CZ-CZ", fisher_matrix_free.choi_eigenvalue(CZ_CZ_GATE, 3), None, choi_spectra[CZ_CZ_GATE, 3]),
        ("smallest Choi eigenvalue, Rx on qubit 0", fisher_matrix_free.choi_eigenvalue(0, 3), None, choi_spectra[0, 3]),
        ("entanglement infidelity, CZ-CZ", fisher_matrix_free.entanglement_infidelity(CZ_CZ_GATE, target_kraus), gauge,
         float(fisher_matrix_free.entanglement_infidelity(CZ_CZ_GATE, target_kraus)(*gauge_fixed_point))),
        (f"random combination of the {num_combined} elements of CZ-CZ", fisher_matrix_free.ptm_combination(combination_coefficients), gauge, np.nan)]
    quantity_gradients, lanczos_rows = [], []
    for name, quantity, gauge_argument, value in quantities:
        quantity_timer = time.perf_counter()
        gradient = fisher_matrix_free.quantity_gradient(problem, quantity, gauge_argument)
        quadrature = fisher_matrix_free.lanczos_quadrature(problem, gradient, arguments.lanczos_steps)
        van_trees_intervals = [fisher_matrix_free.van_trees_sigma(quadrature, num_shots, prior_width) for prior_width in prior_widths_for_comparison]
        lan_lower_bound, _ = fisher_matrix_free.lan_sigma(quadrature, num_shots)
        quantity_gradients.append(np.asarray(gradient))
        lanczos_rows.append([float(value)] + [float(bound) for interval in van_trees_intervals for bound in interval] + [float(lan_lower_bound)])
        log(f"matrix-free: {name}: {arguments.lanczos_steps} Lanczos steps in {time.perf_counter() - quantity_timer:.0f} s", start_time)
    element_gradients_matrix_free = [np.asarray(fisher_matrix_free.quantity_gradient(problem, fisher_matrix_free.ptm_element(*element), gauge))
                                     for element in PTM_ELEMENTS_TO_CHECK]
    seconds["matrix-free reference"] = time.perf_counter() - timer
    del problem, gauge
    gc.collect()
    jax.clear_caches()
    log("matrix-free reference done; its compiled functions were released", start_time)

    # ------------------------------------------------------------ dense route: basis and Fisher information
    timer = time.perf_counter()
    tangent_basis = fisher_dense.block_tangent_basis(*gauge_fixed_point)
    seconds["tangent basis"] = time.perf_counter() - timer
    projection_errors = [np.linalg.norm(tangent_basis.tangent_to_ambient(tangent_basis.ambient_to_tangent(2.0 * vector + 0.5)) - reference)
                         / np.linalg.norm(reference) for vector, reference in zip(random_vectors, matrix_free_projections)]
    log(f"tangent basis: dimension {tangent_basis.tangent_dimension}; projector versus matrix-free: relative differences "
        f"{', '.join(f'{error:.1e}' for error in projection_errors)}", start_time)

    fisher = fisher_dense.dense_fisher_information(*gauge_fixed_point, sequences, tangent_basis,
                                                   circuits_per_batch=arguments.circuits_per_batch, verbose=True)
    seconds["Fisher information: Jacobian"] = fisher.seconds["jacobian"]
    seconds["Fisher information: accumulation"] = fisher.seconds["accumulation"]
    product_errors = []
    for vector, reference in zip(random_vectors, matrix_free_products):
        dense_product = tangent_basis.tangent_to_ambient(fisher.matrix_vector_product(tangent_basis.ambient_to_tangent(vector)))
        product_errors.append(np.linalg.norm(dense_product - reference) / np.linalg.norm(reference))
    expected_counts = num_shots * fisher.probabilities
    results["share_of_outcomes_below_5_counts"] = float((expected_counts < 5).mean())
    log(f"Fisher information: Jacobian {fisher.seconds['jacobian']:.0f} s, accumulation {fisher.seconds['accumulation']:.0f} s; "
        f"F_1 v versus matrix-free: relative differences {', '.join(f'{error:.1e}' for error in product_errors)}", start_time)

    # ------------------------------------------------------------ eigendecomposition
    eigendecomposition = fisher_dense.fisher_eigendecomposition(fisher, expected_rank=num_identifiable, overwrite=True)
    seconds["eigendecomposition"] = eigendecomposition.seconds
    log(f"eigendecomposition: rank {eigendecomposition.rank} (expected {num_identifiable}), spectral gap {eigendecomposition.spectral_gap:.1e}, "
        f"lambda_min / lambda_max {eigendecomposition.smallest_relative_eigenvalue:.1e}, kernel share resolution "
        f"{eigendecomposition.kernel_share_resolution:.1e}, {eigendecomposition.seconds:.0f} s", start_time)

    # ------------------------------------------------------------ the four quantities: dense versus Lanczos
    quantity_tangent_gradients = tangent_basis.ambient_to_tangent(np.array(quantity_gradients))
    quantity_results = fisher_dense.quantity_widths(quantity_tangent_gradients, eigendecomposition, [num_shots], prior_widths_for_comparison)
    for (name, *_), lanczos_row, index in zip(quantities, lanczos_rows, range(len(quantities))):
        dense_van_trees = quantity_results["van_trees_sigma"][:, index, 0]
        dense_lan = quantity_results["lan_sigma_one_shot"][index] / np.sqrt(num_shots)
        print(f"  {name}: van Trees(0.01) dense {dense_van_trees[0]:.4e} in [{lanczos_row[1]:.4e}, {lanczos_row[2]:.4e}]; "
              f"van Trees(0.03) dense {dense_van_trees[1]:.4e} in [{lanczos_row[3]:.4e}, {lanczos_row[4]:.4e}]; "
              f"LAN dense {dense_lan:.4e} >= Lanczos bound {lanczos_row[5]:.4e} (ratio {dense_lan / lanczos_row[5]:.2f})", flush=True)

    # ------------------------------------------------------------ gauge-fixed element gradients: dense versus matrix-free
    timer = time.perf_counter()
    context = fisher_dense.ptm_gradient_context(*gauge_fixed_point, target_kraus, tangent_basis)
    seconds["gauge correction"] = time.perf_counter() - timer
    element_gradient_errors = []
    for (gate, row, column), matrix_free_gradient in zip(PTM_ELEMENTS_TO_CHECK, element_gradients_matrix_free):
        dense_gradient = context.tangent_gradients(gate, [row])[column]
        reference = tangent_basis.ambient_to_tangent(matrix_free_gradient)
        element_gradient_errors.append(np.linalg.norm(dense_gradient - reference) / np.linalg.norm(reference))
    log(f"gauge correction: smallest eigenvalue of H_hh {context.gauge_hessian_smallest_eigenvalue:.1f}; element gradients versus "
        f"matrix-free: relative differences {', '.join(f'{error:.1e}' for error in element_gradient_errors)}", start_time)

    # ------------------------------------------------------------ prior width, all elements, small eigenvalues
    tau_zero = fisher_dense.prior_width(kraus, eigendecomposition, num_shots_reference=1000)
    design_prior_widths = (2 * tau_zero, tau_zero)          # as script 24
    log(f"prior width tau_0 = {tau_zero:.4e} (from this design at m_ref = 1000)", start_time)
    design_element_widths = fisher_dense.ptm_element_widths(context, eigendecomposition, NUM_SHOTS_GRID, design_prior_widths, verbose=True)
    seconds["element widths, m grid of 101 values"] = design_element_widths["seconds"]
    comparison_element_widths = fisher_dense.ptm_element_widths(context, eigendecomposition, [num_shots], prior_widths_for_comparison,
                                                                keep_van_trees_per_element=True)
    seconds["element widths, one m, kept per element"] = comparison_element_widths["seconds"]
    cz_elements = comparison_element_widths["element_gate"] == CZ_CZ_GATE
    root_mean_square = np.sqrt((comparison_element_widths["van_trees_sigma"][0, cz_elements, 0] ** 2).mean())
    log(f"all {design_element_widths['lan_sigma_one_shot'].size} elements: estimable {design_element_widths['estimable'].mean():.1%}, "
        f"largest LAN width at m = {num_shots:g}: {design_element_widths['lan_sigma_one_shot'].max() / np.sqrt(num_shots):.3e}; "
        f"root-mean-square van Trees(0.01) width of the CZ-CZ elements {root_mean_square:.3e} (random-combination estimate "
        f"{lanczos_rows[3][1] / np.sqrt(num_combined):.3e})", start_time)

    timer = time.perf_counter()
    eigenvalues = fisher_dense.small_eigenvalues(*gauge_fixed_point, tangent_basis)
    eigenvalue_widths = fisher_dense.quantity_widths(eigenvalues.tangent_gradients, eigendecomposition)
    seconds["small eigenvalues"] = time.perf_counter() - timer
    resolution = eigenvalues.values / (eigenvalue_widths["lan_sigma_one_shot"] / np.sqrt(num_shots))
    for kind in ("gate", "state", "effect"):
        chosen = eigenvalues.kinds == kind
        print(f"  {kind} eigenvalues: {chosen.sum()}, rate resolution u at m = {num_shots:g}: {resolution[chosen].min():.2f} to "
              f"{resolution[chosen].max():.2f}; smallest relative gap {eigenvalues.relative_gaps[chosen].min():.1e}; "
              f"estimable {eigenvalue_widths['estimable'][chosen].mean():.0%}", flush=True)
    log("done", start_time)

    output_path = DATA_FOLDER / f"27_dense_fisher_four_qubits_noise{arguments.noise_strength}_N{arguments.num_circuits}.npz"
    np.savez(output_path,
             configuration=np.array([arguments.noise_strength, arguments.num_circuits, arguments.max_length, arguments.design_seed,
                                     num_shots, arguments.lanczos_steps]),
             configuration_names=np.array(["noise strength", "circuits", "maximum length", "design seed", "shots per circuit", "Lanczos steps"]),
             step_names=np.array(list(seconds)), step_seconds=np.array(list(seconds.values())),
             peak_memory_gigabytes=peak_memory_gigabytes(), total_seconds=time.perf_counter() - start_time,
             num_identifiable=num_identifiable, tangent_dimension=tangent_basis.tangent_dimension,
             projection_errors=np.array(projection_errors), product_errors=np.array(product_errors),
             element_gradient_errors=np.array(element_gradient_errors), elements_checked=np.array(PTM_ELEMENTS_TO_CHECK),
             eigenvalues=eigendecomposition.eigenvalues, kernel_eigenvalues=eigendecomposition.kernel_eigenvalues,
             spectral_gap=eigendecomposition.spectral_gap, kernel_share_resolution=eigendecomposition.kernel_share_resolution,
             gauge_hessian_smallest_eigenvalue=context.gauge_hessian_smallest_eigenvalue,
             quantity_names=np.array([name for name, *_ in quantities]), num_combined_elements=num_combined,
             lanczos_columns=np.array(["value", "vT(0.01) lower", "vT(0.01) upper", "vT(0.03) lower", "vT(0.03) upper", "LAN lower bound"]),
             lanczos_rows=np.array(lanczos_rows), dense_quantity_van_trees=quantity_results["van_trees_sigma"][:, :, 0],
             dense_quantity_lan=quantity_results["lan_sigma_one_shot"] / np.sqrt(num_shots),
             tau_zero=tau_zero, num_shots_grid=NUM_SHOTS_GRID, design_prior_widths=np.array(design_prior_widths),
             element_gate=design_element_widths["element_gate"], element_row=design_element_widths["element_row"],
             element_column=design_element_widths["element_column"], element_estimable=design_element_widths["estimable"],
             element_kernel_share=design_element_widths["kernel_share"],
             element_lan_sigma_one_shot=design_element_widths["lan_sigma_one_shot"],
             element_van_trees_sigma_max=design_element_widths["van_trees_sigma_max"],
             element_van_trees_sigma_argmax=design_element_widths["van_trees_sigma_argmax"],
             element_van_trees_at_comparison=comparison_element_widths["van_trees_sigma"][:, :, 0],
             small_eigenvalue_names=np.array(eigenvalues.names), small_eigenvalue_kinds=eigenvalues.kinds,
             small_eigenvalue_values=eigenvalues.values, small_eigenvalue_relative_gaps=eigenvalues.relative_gaps,
             small_eigenvalue_lan_sigma_one_shot=eigenvalue_widths["lan_sigma_one_shot"],
             small_eigenvalue_kernel_share=eigenvalue_widths["kernel_share"],
             share_of_outcomes_below_5_counts=results["share_of_outcomes_below_5_counts"])
    print(f"saved {output_path}")


if __name__ == "__main__":
    main()
