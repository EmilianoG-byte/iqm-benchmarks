"""Dense Fisher information for experiment design at four qubits (VALIDITY.md Sections 8.2 and 8.3).

Purpose
-------
For an evaluation point (a gate set, e.g. a prior guess of the device) and a design (the gate sequences), compute the
numbers that `ptm_design.design_requirements` needs to find the shots per circuit m:

- the LAN width of every gauge-fixed Pauli transfer matrix element at one shot per circuit;
- the van Trees width of every element on a grid of shots per circuit m and prior widths tau;
- the LAN width of the small eigenvalues of the gates (normalized Choi matrices), of the state and of the POVM effects;
- the rank of the Fisher information and the prior width tau_0.

Abbreviations used in this file: LAN = local asymptotic normality; PTM = Pauli transfer matrix; POVM = positive
operator-valued measure (the measurement); SPAM = state preparation and measurement; BLAS / LAPACK = the standard dense
linear algebra libraries called by NumPy and SciPy.

Method
------
The Fisher information of one shot of every circuit, in orthonormal tangent coordinates of the model,

    F_1 = J_T^T diag(1 / p) J_T = sum_c W_c^T W_c,      W_c = diag(p_c)^(-1/2) J_T,c   (one row per outcome),

is a D x D matrix whatever the number N of circuits (D = 18 047 at four qubits with all ranks equal to 4: 2.6 GB).
The module

1. builds an orthonormal tangent basis T factor by factor (block diagonal; `block_tangent_basis`);
2. computes the Jacobian J of the outcome probabilities one circuit at a time in reverse mode and adds W_c^T W_c batch
   by batch (`dense_fisher_information`), so that the whitened Jacobian W (16 N x D at four qubits) is never stored;
3. diagonalizes F_1 (`fisher_eigendecomposition`);
4. computes widths from the projections d_f . v_k of tangent gradients on the eigenvectors: for a few quantities with
   explicit gradients (`quantity_widths`) and for all PTM elements gate by gate (`ptm_element_widths`).

With eigenvalues lambda_k and orthonormal eigenvectors v_k of F_1 (PTM_PRECISION.md eq. 4 and Section 3.7):

    sigma_LAN(m)^2     = sum_k (d_f . v_k)^2 / (m lambda_k),
    sigma_vT(m, tau)^2 = sum_k (d_f . v_k)^2 / (m lambda_k + 1 / tau^2) + tau^2 |kernel part of d_f|^2.

These are the numbers of `ptm_design.fisher_decomposition` followed by `ptm_design.element_widths`, which use the
singular value decomposition of W instead. The equality is checked in the notebook `dense_fisher_validation.ipynb`.

Accuracy: the eigenvalues come from the Gram matrix W^T W, so an eigenvalue lambda_k has a relative error of order
(machine epsilon) * lambda_max / lambda_k (VALIDITY 8.2). `FisherEigendecomposition.smallest_relative_eigenvalue`
reports lambda_min / lambda_max so that this can be checked for every design.

Conventions
-----------
- Ambient coordinates: the real vector of `gauge_analysis._operators_to_real_vector`: the real parts of all entries of
  the Kraus tensor, then their imaginary parts, then the same for the POVM roots and for the state root.
- Gauge fixing: the Hilbert-space unitary that brings the gate PTMs closest to the target ones, as in
  `fisher_matrix_free.gauge_fix_to_target` (use it before calling the functions here).
- PTM elements: R_g[i, j] = tr(P_i G_g(P_j)) / d with unnormalized Pauli matrices P_i (`ptm_design.pauli_basis`). The
  non-constant elements are the rows i >= 1; they are ordered by gate, then row, then column.
"""
from dataclasses import dataclass, field
import time
import warnings

import numpy as np
import scipy.linalg
from scipy.linalg.blas import dsymv, dsyrk
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from mGST import gauge_analysis

import ptm_design
import fisher_matrix_free

MACHINE_EPSILON = float(np.finfo(float).eps)


# ====================================================================================================== tangent basis

@dataclass
class TangentBlock:
    """One Stiefel factor of the model and an orthonormal basis of its tangent space.

    Attributes:
        name: "gate 0", "gate 1", ..., "povm" or "state".
        ambient_indices: positions of the factor's real coordinates in the ambient vector, real parts first, then
            imaginary parts. Shape (number of real coordinates of the factor,).
        basis: orthonormal columns spanning the tangent space of the factor, expressed in the coordinates
            `ambient_indices`. Shape (len(ambient_indices), dimension).
        tangent_slice: the entries of the full tangent coordinate vector that belong to this factor.
    """
    name: str
    ambient_indices: np.ndarray
    basis: np.ndarray
    tangent_slice: slice

    @property
    def dimension(self) -> int:
        """Dimension of the tangent space of this factor."""
        return self.basis.shape[1]


@dataclass
class BlockTangentBasis:
    """Block-diagonal orthonormal basis T of the tangent space of the model, one block per Stiefel factor.

    T has shape (ambient_dimension, tangent_dimension). It is never stored as one dense matrix, which would take 3 GB at
    four qubits. The tangent coordinates of an ambient vector x are T^T x, and the ambient vector of tangent coordinates
    z is T z. T T^T is the orthogonal projector onto the tangent space: the same projector as
    `fisher_matrix_free.project_tangent`, and as T' T'^T for the basis T' of `gauge_analysis.tangent_space_basis`
    (another orthonormal basis of the same space).

    Attributes:
        blocks: one `TangentBlock` per gate, then the POVM, then the state.
        ambient_dimension: length of the ambient vector.
    """
    blocks: list
    ambient_dimension: int

    @property
    def tangent_dimension(self) -> int:
        """Dimension of the tangent space of the model (815 at two qubits, 18 047 at four qubits)."""
        return sum(block.dimension for block in self.blocks)

    def block_named(self, name: str) -> TangentBlock:
        """The block with the given name, e.g. "gate 8"."""
        for block in self.blocks:
            if block.name == name:
                return block
        raise KeyError(f"No tangent block named {name!r}; the names are {[block.name for block in self.blocks]}.")

    def ambient_to_tangent(self, ambient_vectors) -> np.ndarray:
        """Tangent coordinates T^T x of ambient vectors x stored along the last axis.

        If x is not tangent, the result are the tangent coordinates of its orthogonal projection onto the tangent space.

        Args:
            ambient_vectors: array of shape (..., ambient_dimension).

        Returns:
            Array of shape (..., tangent_dimension).
        """
        ambient_vectors = np.asarray(ambient_vectors)
        leading_shape = ambient_vectors.shape[:-1]
        flat_ambient = ambient_vectors.reshape(-1, self.ambient_dimension)
        flat_tangent = np.empty((flat_ambient.shape[0], self.tangent_dimension))
        for block in self.blocks:
            flat_tangent[:, block.tangent_slice] = flat_ambient[:, block.ambient_indices] @ block.basis
        return flat_tangent.reshape(leading_shape + (self.tangent_dimension,))

    def tangent_to_ambient(self, tangent_vectors) -> np.ndarray:
        """Ambient vectors T z of tangent coordinates z stored along the last axis.

        Args:
            tangent_vectors: array of shape (..., tangent_dimension).

        Returns:
            Array of shape (..., ambient_dimension); every row is a tangent vector.
        """
        tangent_vectors = np.asarray(tangent_vectors)
        leading_shape = tangent_vectors.shape[:-1]
        flat_tangent = tangent_vectors.reshape(-1, self.tangent_dimension)
        flat_ambient = np.zeros((flat_tangent.shape[0], self.ambient_dimension))
        for block in self.blocks:
            flat_ambient[:, block.ambient_indices] = flat_tangent[:, block.tangent_slice] @ block.basis.T
        return flat_ambient.reshape(leading_shape + (self.ambient_dimension,))

    def dense_matrix(self) -> np.ndarray:
        """T as one dense array of shape (ambient_dimension, tangent_dimension). For small models and tests only."""
        return self.tangent_to_ambient(np.eye(self.tangent_dimension)).T


def factor_ambient_indices(shapes) -> list:
    """Names and ambient coordinates of the Stiefel factors of the model.

    The ambient vector is [Re(kraus), Im(kraus), Re(povm), Im(povm), Re(state), Im(state)], each part flattened in C
    order (`gauge_analysis._operators_to_real_vector`). Gate g owns the entries kraus[g, :, :, :], which form one
    contiguous range in each of the first two parts.

    Args:
        shapes: shapes of (kraus, povm, state).

    Returns:
        List of (name, ambient_indices), one entry per gate, then "povm", then "state".
    """
    (num_gates, kraus_rank, dim, _), povm_shape, state_shape = shapes
    entries_per_gate = kraus_rank * dim * dim
    kraus_entries = num_gates * entries_per_gate
    povm_entries = int(np.prod(povm_shape))
    state_entries = int(np.prod(state_shape))
    factors = []
    for gate in range(num_gates):
        real_part_indices = np.arange(gate * entries_per_gate, (gate + 1) * entries_per_gate)
        factors.append((f"gate {gate}", np.concatenate([real_part_indices, kraus_entries + real_part_indices])))
    povm_offset = 2 * kraus_entries
    factors.append(("povm", povm_offset + np.arange(2 * povm_entries)))
    state_offset = povm_offset + 2 * povm_entries
    factors.append(("state", state_offset + np.arange(2 * state_entries)))
    return factors


def factor_constraint_function(factor_name: str, shapes):
    """Defining function of one Stiefel factor, as a function of the factor's real coordinates.

    The constraints are those of `gauge_analysis._isometry_constraints`, restricted to one factor:
    - gate: real and imaginary parts of sum_r K_r^dagger K_r - I (trace preservation), rank dim^2;
    - POVM: real and imaginary parts of sum_(i, r) A_ir^dagger A_ir - I (completeness), rank dim^2;
    - state: tr(B^dagger B) - 1 (unit trace), rank 1.

    Args:
        factor_name: "gate <g>", "povm" or "state".
        shapes: shapes of (kraus, povm, state).

    Returns:
        (constraint, expected_rank): a JAX function of the factor's real coordinates (real parts, then imaginary
        parts) and the rank of its Jacobian on the manifold.
    """
    (_, kraus_rank, dim, _), povm_shape, state_shape = shapes

    def to_complex(real_coordinates, shape):
        half = real_coordinates.shape[0] // 2
        return (real_coordinates[:half] + 1j * real_coordinates[half:]).reshape(shape)

    if factor_name.startswith("gate"):
        def constraint(real_coordinates):
            kraus_of_gate = to_complex(real_coordinates, (kraus_rank, dim, dim))
            deviation = jnp.einsum("rij,rik->jk", kraus_of_gate.conj(), kraus_of_gate) - jnp.eye(dim)
            return jnp.concatenate([deviation.real.reshape(-1), deviation.imag.reshape(-1)])
        return constraint, dim ** 2
    if factor_name == "povm":
        def constraint(real_coordinates):
            povm_roots = to_complex(real_coordinates, povm_shape)
            deviation = jnp.einsum("prj,prk->jk", povm_roots.conj(), povm_roots) - jnp.eye(dim)
            return jnp.concatenate([deviation.real.reshape(-1), deviation.imag.reshape(-1)])
        return constraint, dim ** 2
    if factor_name == "state":
        def constraint(real_coordinates):
            state_root = to_complex(real_coordinates, state_shape)
            return jnp.real(jnp.trace(state_root.conj().T @ state_root))[None] - 1.0
        return constraint, 1
    raise ValueError(f"Unknown factor {factor_name!r}.")


def block_tangent_basis(kraus, povm, state, constraint_tolerance=1e-8) -> BlockTangentBasis:
    """Orthonormal tangent basis of the model at (kraus, povm, state), built factor by factor.

    The model is a product of Stiefel manifolds: one per gate (the stacked Kraus operators of a gate form an isometry),
    one for the POVM, and a sphere for the state (README 4.1). The tangent space of a product is the product of the
    tangent spaces, so the basis is block diagonal. For each factor the tangent space is the null space of the Jacobian
    of its defining function (`factor_constraint_function`), taken from a singular value decomposition: at four qubits
    one 512 x 2048 matrix per gate, instead of the 5121 x 20 608 matrix of the whole model that
    `gauge_analysis.tangent_space_basis` decomposes.

    Args:
        kraus: Kraus operators, shape (num_gates, kraus_rank, dim, dim).
        povm: square roots of the POVM effects, shape (num_outcomes, povm_rank, dim).
        state: square root of the state, shape (dim, state_rank).
        constraint_tolerance: largest allowed violation of a defining equation at the point.

    Returns:
        The basis. Its tangent dimension equals `fisher_matrix_free.num_tangent_directions`.

    Raises:
        ValueError: if the point is not on the model manifold, or if the singular values of a constraint Jacobian do
            not show the expected rank.
    """
    operators = tuple(jnp.asarray(operator) for operator in (kraus, povm, state))
    shapes = ptm_design._shapes(*operators)
    ambient_vector = np.asarray(ptm_design.to_vec(*operators))
    blocks, tangent_start = [], 0
    for factor_name, ambient_indices in factor_ambient_indices(shapes):
        constraint, expected_rank = factor_constraint_function(factor_name, shapes)
        factor_coordinates = jnp.asarray(ambient_vector[ambient_indices])
        violation = float(jnp.abs(constraint(factor_coordinates)).max())
        if violation > constraint_tolerance:
            raise ValueError(f"{factor_name}: the point is not on the manifold (constraint violation {violation:.1e}).")
        constraint_jacobian = np.asarray(jax.jacfwd(constraint)(factor_coordinates))
        _, singular_values, right_singular_vectors = np.linalg.svd(constraint_jacobian, full_matrices=True)
        largest = singular_values[0]
        if singular_values[expected_rank - 1] < 1e-8 * largest or (
                singular_values.size > expected_rank and singular_values[expected_rank] > 1e-10 * largest):
            raise ValueError(f"{factor_name}: the constraint Jacobian does not have the expected rank {expected_rank}.")
        basis = right_singular_vectors[expected_rank:].T
        blocks.append(TangentBlock(factor_name, ambient_indices, basis, slice(tangent_start, tangent_start + basis.shape[1])))
        tangent_start += basis.shape[1]
    return BlockTangentBasis(blocks=blocks, ambient_dimension=ambient_vector.shape[0])


# ====================================================================================================== Fisher information

def circuit_jacobian_function(shapes):
    """Jitted function that returns the Jacobian of the outcome probabilities of each circuit of a batch.

    Each circuit is differentiated on its own in reverse mode (`jax.jacrev`: one backward pass per outcome), and the
    circuits are vectorized with `jax.vmap`. The cost is proportional to the number of outcomes, 16 per circuit at four
    qubits. Forward mode, as in `gauge_analysis._tangent_space_jacobian`, costs one pass per tangent direction, 18 047.

    Args:
        shapes: shapes of (kraus, povm, state).

    Returns:
        A function of (ambient_vector, gate_rows) that returns an array of shape
        (num_circuits, num_outcomes, ambient_dimension). gate_rows is an integer array (num_circuits, sequence_length)
        in application order with -1 as padding (`ptm_design.pad_sequences`).
    """
    def outcome_probabilities_of_one_circuit(ambient_vector, gate_row):
        kraus, povm, state = gauge_analysis._real_vector_to_operators(ambient_vector, shapes)
        return gauge_analysis._circuit_probabilities(kraus, povm, state, gate_row[None, :])[0]

    jacobian_of_one_circuit = jax.jacrev(outcome_probabilities_of_one_circuit)
    return jax.jit(jax.vmap(jacobian_of_one_circuit, in_axes=(None, 0)))


@dataclass
class DenseFisherInformation:
    """One-shot Fisher information F_1 of a design, in the tangent coordinates of a `BlockTangentBasis`.

    Attributes:
        upper_triangle: F_1 as a Fortran-ordered array of shape (tangent_dimension, tangent_dimension) in which only the
            upper triangle (row <= column) is filled. Use `matrix_vector_product` or `full_matrix` to work with it.
            None after `fisher_eigendecomposition(..., overwrite=True)`.
        probabilities: outcome probabilities at the evaluation point, shape (num_circuits, num_outcomes).
        tangent_basis: the basis that defines the coordinates.
        merged_outcome_mask: None, or the boolean mask (num_circuits, num_outcomes) of the outcomes that were merged
            into one bin per circuit (VALIDITY 4.5 c).
        seconds: wall-clock time of the Jacobians ("jacobian") and of the accumulation of F_1 ("accumulation").
    """
    upper_triangle: np.ndarray
    probabilities: np.ndarray
    tangent_basis: BlockTangentBasis
    merged_outcome_mask: np.ndarray = None
    seconds: dict = field(default_factory=dict)

    @property
    def tangent_dimension(self) -> int:
        return self.tangent_basis.tangent_dimension

    def matrix_vector_product(self, tangent_vector) -> np.ndarray:
        """F_1 z for tangent coordinates z, from the upper triangle (BLAS dsymv)."""
        return dsymv(1.0, self.upper_triangle, np.asarray(tangent_vector, dtype=float), lower=0)

    def full_matrix(self) -> np.ndarray:
        """F_1 as a full symmetric array (a copy). Needs another tangent_dimension^2 numbers of memory."""
        upper = np.triu(self.upper_triangle)
        return upper + np.triu(upper, 1).T


def _accumulate_gram_matrix(upper_triangle, rows) -> np.ndarray:
    """upper_triangle += rows^T rows, upper triangle only, in place (BLAS dsyrk).

    `rows.T` is passed as a Fortran-ordered (dimension x number of rows) matrix A, for which dsyrk computes A A^T. The
    accumulated matrix must be Fortran-ordered for the update to happen in place.
    """
    return dsyrk(1.0, np.ascontiguousarray(rows).T, beta=1.0, c=upper_triangle, trans=0, lower=0, overwrite_c=1)


def _whitened_rows(tangent_jacobian, probabilities, merged_outcome_mask):
    """Rows of W for a batch of circuits: diag(p)^(-1/2) J_T, with optional merging of outcomes.

    Without merging, each outcome i of circuit c gives the row J_T[c, i] / sqrt(p[c, i]). With merging, the flagged
    outcomes of a circuit give zero rows, and one extra row per circuit, (sum of their J_T) / sqrt(sum of their p),
    is appended: the Fisher information of the data in which those outcomes are recorded as one outcome.

    Args:
        tangent_jacobian: shape (num_circuits, num_outcomes, tangent_dimension).
        probabilities: shape (num_circuits, num_outcomes).
        merged_outcome_mask: None or boolean array of shape (num_circuits, num_outcomes).

    Returns:
        Array of shape (number of rows, tangent_dimension).
    """
    num_circuits, num_outcomes, tangent_dimension = tangent_jacobian.shape
    whitened = tangent_jacobian / np.sqrt(probabilities)[:, :, None]
    if merged_outcome_mask is None:
        return whitened.reshape(num_circuits * num_outcomes, tangent_dimension)
    whitened = np.where(merged_outcome_mask[:, :, None], 0.0, whitened)
    merged_probability = np.where(merged_outcome_mask, probabilities, 0.0).sum(axis=1)
    merged_jacobian = np.where(merged_outcome_mask[:, :, None], tangent_jacobian, 0.0).sum(axis=1)
    has_merged_bin = merged_probability > 0
    merged_rows = np.zeros((num_circuits, tangent_dimension))
    merged_rows[has_merged_bin] = merged_jacobian[has_merged_bin] / np.sqrt(merged_probability[has_merged_bin])[:, None]
    return np.concatenate([whitened.reshape(num_circuits * num_outcomes, tangent_dimension), merged_rows])


def dense_fisher_information(kraus, povm, state, sequences, tangent_basis=None, circuits_per_batch=128,
                             merged_outcome_mask=None, verbose=False) -> DenseFisherInformation:
    """Build the one-shot Fisher information F_1 = sum_c W_c^T W_c in the tangent coordinates of the model.

    For each batch of circuits: the Jacobian of the outcome probabilities (`circuit_jacobian_function`), its tangent
    coordinates (`BlockTangentBasis.ambient_to_tangent`), whitening by diag(p)^(-1/2) (`_whitened_rows`), and a
    symmetric rank update of the upper triangle of F_1 (`_accumulate_gram_matrix`, half the operations of a general
    product). Memory: F_1 plus one batch of Jacobians.

    Args:
        kraus, povm, state: evaluation point; it must lie on the model manifold.
        sequences: gate sequences without padding, e.g. generate_sequence_indices(...)["gate_indices"].
        tangent_basis: from `block_tangent_basis`; built here if None.
        circuits_per_batch: circuits per Jacobian evaluation. One batch of Jacobians takes
            circuits_per_batch * num_outcomes * ambient_dimension * 8 bytes: 340 MB at four qubits for 128 circuits.
        merged_outcome_mask: optional boolean array (num_circuits, num_outcomes) of outcomes to merge into one bin per
            circuit, e.g. `num_shots * probabilities < 5` for the merged-outcome width of VALIDITY 4.5 (c).
        verbose: print the progress after every 10% of the circuits.

    Returns:
        The Fisher information with the probabilities and timings.

    Raises:
        ValueError: if an outcome probability is (numerically) zero, where the Fisher information is not defined.
    """
    operators = tuple(jnp.asarray(operator) for operator in (kraus, povm, state))
    shapes = ptm_design._shapes(*operators)
    ambient_vector = ptm_design.to_vec(*operators)
    if tangent_basis is None:
        tangent_basis = block_tangent_basis(*operators)
    gate_rows = np.asarray(ptm_design.pad_sequences(sequences))
    num_circuits = gate_rows.shape[0]
    circuits_per_batch = min(circuits_per_batch, num_circuits)
    jacobian_function = circuit_jacobian_function(shapes)
    probabilities = np.asarray(gauge_analysis._circuit_probabilities(*operators, jnp.asarray(gate_rows)))
    if probabilities.min() < 1e-12:
        raise ValueError("The Fisher information is not defined for outcome probabilities equal to zero.")
    if merged_outcome_mask is not None:
        merged_outcome_mask = np.asarray(merged_outcome_mask, dtype=bool)

    dimension = tangent_basis.tangent_dimension
    upper_triangle = np.zeros((dimension, dimension), order="F")
    seconds = {"jacobian": 0.0, "accumulation": 0.0}
    next_report = 0.1
    for batch_start in range(0, num_circuits, circuits_per_batch):
        batch_rows = np.arange(batch_start, min(batch_start + circuits_per_batch, num_circuits))
        # Pad the last batch with copies of its last circuit, so that every batch has the same shape and the jitted
        # Jacobian is compiled once; the copies are dropped below.
        padded_rows = np.concatenate([batch_rows, np.full(circuits_per_batch - batch_rows.size, batch_rows[-1])])
        timer = time.perf_counter()
        ambient_jacobian = np.asarray(jacobian_function(ambient_vector, jnp.asarray(gate_rows[padded_rows])))[:batch_rows.size]
        seconds["jacobian"] += time.perf_counter() - timer
        timer = time.perf_counter()
        tangent_jacobian = tangent_basis.ambient_to_tangent(ambient_jacobian)
        mask = None if merged_outcome_mask is None else merged_outcome_mask[batch_rows]
        upper_triangle = _accumulate_gram_matrix(upper_triangle, _whitened_rows(tangent_jacobian, probabilities[batch_rows], mask))
        seconds["accumulation"] += time.perf_counter() - timer
        if verbose and (batch_rows[-1] + 1) / num_circuits >= next_report:
            print(f"  Fisher information: {batch_rows[-1] + 1} of {num_circuits} circuits, "
                  f"Jacobian {seconds['jacobian']:.0f} s, accumulation {seconds['accumulation']:.0f} s", flush=True)
            next_report += 0.1
    return DenseFisherInformation(upper_triangle=upper_triangle, probabilities=probabilities, tangent_basis=tangent_basis,
                                  merged_outcome_mask=merged_outcome_mask, seconds=seconds)


# ====================================================================================================== eigendecomposition

@dataclass
class FisherEigendecomposition:
    """Eigendecomposition F_1 = sum_k lambda_k v_k v_k^T of the one-shot Fisher information, in tangent coordinates.

    The eigenvalues are stored in increasing order, as LAPACK returns them, so that `eigenvectors` and `kernel_vectors`
    are views of one array without copies (2.6 GB at four qubits). `eigenvalues_decreasing` gives the order of
    `ptm_design.fisher_decomposition`.

    Attributes:
        eigenvalues: identifiable eigenvalues lambda_k of F_1, increasing, shape (rank,). The Fisher information of m
            shots per circuit has eigenvalues m lambda_k.
        eigenvectors: the matching orthonormal eigenvectors as columns, shape (tangent_dimension, rank).
        kernel_vectors: orthonormal basis of the numerical kernel of F_1, shape (tangent_dimension,
            tangent_dimension - rank): the gauge directions and, below the identifiability threshold, the directions
            the design does not constrain.
        kernel_eigenvalues: the eigenvalues counted as zero, shape (tangent_dimension - rank,), for diagnostics.
        relative_tolerance: eigenvalues at or below relative_tolerance * lambda_max were counted as zero.
        expected_rank: the number of identifiable parameters, if it was given.
        seconds: wall-clock time of the eigendecomposition.
    """
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    kernel_vectors: np.ndarray
    kernel_eigenvalues: np.ndarray
    relative_tolerance: float
    expected_rank: int = None
    seconds: float = None

    @property
    def rank(self) -> int:
        """Number of eigenvalues above the tolerance."""
        return self.eigenvalues.size

    @property
    def eigenvalues_decreasing(self) -> np.ndarray:
        """The identifiable eigenvalues in decreasing order, as `lam` of `ptm_design.fisher_decomposition` at m = 1."""
        return self.eigenvalues[::-1].copy()

    @property
    def smallest_relative_eigenvalue(self) -> float:
        """lambda_min / lambda_max over the identifiable eigenvalues. The relative error of lambda_min from the Gram
        matrix is about machine epsilon divided by this number (VALIDITY 8.2)."""
        return float(self.eigenvalues[0] / self.eigenvalues[-1])

    @property
    def spectral_gap(self) -> float:
        """Smallest identifiable eigenvalue divided by the largest absolute kernel eigenvalue. A large value means that
        the rank is unambiguous."""
        if self.kernel_eigenvalues.size == 0:
            return np.inf
        return float(self.eigenvalues[0] / np.abs(self.kernel_eigenvalues).max())

    @property
    def kernel_share_resolution(self) -> float:
        """Smallest kernel share |kernel part of d|^2 / |d|^2 that the estimability test can resolve.

        Derivation. The computed F_1 and its eigendecomposition are exact for F_1 + E, with E a rounding error. By the
        Davis-Kahan sin-theta theorem (Davis & Kahan, SIAM J. Numer. Anal. 7, 1 (1970); cited from memory), the
        computed kernel is tilted towards the weakest identifiable eigenvectors by an angle of at most |E| / lambda_min.
        A gradient d orthogonal to the true kernel (any gauge-invariant quantity at a design above the identifiability
        threshold) can therefore show a kernel share of up to (|E| / lambda_min)^2. The kernel eigenvalues are pure
        rounding, so |E| is estimated by 10 times the largest of them, which gives (10 / spectral_gap)^2.

        Returns:
            max(1e-12, (10 / spectral_gap)^2); 1e-12 is the tolerance of `ptm_design.element_widths`, which uses the
            more accurate singular value decomposition of W.
        """
        return max(1e-12, (10.0 / self.spectral_gap) ** 2)


def fisher_eigendecomposition(fisher: DenseFisherInformation, expected_rank=None, relative_tolerance=None,
                              driver="evr", overwrite=False) -> FisherEigendecomposition:
    """Diagonalize the one-shot Fisher information and split its spectrum into identifiable and kernel directions.

    Args:
        fisher: from `dense_fisher_information`.
        expected_rank: number of identifiable parameters (`fisher_matrix_free.num_identifiable_parameters`) for a design
            above the identifiability threshold. A warning is issued if the numerical rank differs.
        relative_tolerance: eigenvalues at or below relative_tolerance * lambda_max count as zero. Default:
            1000 * machine epsilon (2.2e-13). The computed kernel eigenvalues are of order machine epsilon * lambda_max
            (VALIDITY 8.2; about 1e-16 * lambda_max at the two-qubit reference design), while the smallest identifiable
            eigenvalue can be as small as 7e-12 * lambda_max (same design). The convention of
            `numpy.linalg.matrix_rank`, tangent_dimension * machine epsilon, would be 4e-12 at four qubits, too close
            to that.
        driver: LAPACK driver of `scipy.linalg.eigh`. "evr" needs little workspace; "evd" is sometimes faster but needs
            about 2 tangent_dimension^2 more numbers (5.2 GB at four qubits).
        overwrite: let LAPACK overwrite `fisher.upper_triangle`, which saves one copy of F_1 (2.6 GB at four qubits).
            `fisher.upper_triangle` is set to None afterwards.

    Returns:
        The eigendecomposition.
    """
    timer = time.perf_counter()
    all_eigenvalues, all_eigenvectors = scipy.linalg.eigh(fisher.upper_triangle, lower=False, driver=driver,
                                                          overwrite_a=overwrite, check_finite=False)
    seconds = time.perf_counter() - timer
    if overwrite:
        fisher.upper_triangle = None
    if relative_tolerance is None:
        relative_tolerance = 1000 * MACHINE_EPSILON
    num_kernel_directions = int(np.sum(all_eigenvalues <= relative_tolerance * all_eigenvalues[-1]))
    decomposition = FisherEigendecomposition(
        eigenvalues=all_eigenvalues[num_kernel_directions:], eigenvectors=all_eigenvectors[:, num_kernel_directions:],
        kernel_vectors=all_eigenvectors[:, :num_kernel_directions], kernel_eigenvalues=all_eigenvalues[:num_kernel_directions],
        relative_tolerance=relative_tolerance, expected_rank=expected_rank, seconds=seconds)
    if expected_rank is not None and decomposition.rank != expected_rank:
        warnings.warn(f"Numerical rank {decomposition.rank} differs from the expected rank {expected_rank} "
                      f"(spectral gap {decomposition.spectral_gap:.1e}).")
    if decomposition.spectral_gap < 100:
        warnings.warn(f"Small spectral gap {decomposition.spectral_gap:.1e}: the split into identifiable and kernel "
                      "directions is ambiguous.")
    return decomposition


# ====================================================================================================== widths

def widths_from_projections(eigenvector_projections, kernel_norm_squared, gradient_norm_squared, eigenvalues,
                            num_shots_grid, prior_widths, kernel_share_tolerance) -> dict:
    """LAN and van Trees widths of quantities from the projections of their tangent gradients d on the eigenvectors.

    Formulas (PTM_PRECISION eq. 4 and Section 3.7; `ptm_design.element_widths`):

        sigma_LAN(m = 1)^2  = sum_k (d . v_k)^2 / lambda_k                  (infinite if d is not estimable),
        sigma_vT(m, tau)^2  = sum_k (d . v_k)^2 / (m lambda_k + tau^-2) + tau^2 |kernel part of d|^2.

    A quantity is estimable if its gradient has no component in the kernel beyond rounding (PTM_PRECISION 2.4):
    |kernel part of d|^2 / |d|^2 < kernel_share_tolerance.

    Args:
        eigenvector_projections: d . v_k, shape (num_quantities, rank).
        kernel_norm_squared: |kernel part of d|^2, shape (num_quantities,).
        gradient_norm_squared: |d|^2, shape (num_quantities,).
        eigenvalues: lambda_k of F_1 in the order of the columns of eigenvector_projections, shape (rank,).
        num_shots_grid: shots per circuit m for the van Trees width, shape (num_shots,).
        prior_widths: prior widths tau per tangent direction, shape (num_prior_widths,).
        kernel_share_tolerance: threshold of the estimability test, normally
            `FisherEigendecomposition.kernel_share_resolution`.

    Returns:
        dict with "estimable" (bool), "kernel_share", "lan_sigma_one_shot" (shape (num_quantities,); at m shots divide
        by sqrt(m)) and "van_trees_sigma" (shape (num_prior_widths, num_quantities, num_shots)).
    """
    squared_projections = np.asarray(eigenvector_projections) ** 2
    kernel_share = np.asarray(kernel_norm_squared) / np.asarray(gradient_norm_squared)
    estimable = kernel_share < kernel_share_tolerance
    lan_sigma_one_shot = np.where(estimable, np.sqrt(squared_projections @ (1.0 / eigenvalues)), np.inf)
    shots_times_eigenvalues = np.outer(eigenvalues, np.asarray(num_shots_grid, dtype=float))
    van_trees_sigma = np.stack([
        np.sqrt(squared_projections @ (1.0 / (shots_times_eigenvalues + prior_width ** -2))
                + prior_width ** 2 * np.asarray(kernel_norm_squared)[:, None])
        for prior_width in prior_widths]) if len(prior_widths) else np.empty((0,) + squared_projections.shape[:1] + (len(num_shots_grid),))
    return dict(estimable=estimable, kernel_share=kernel_share, lan_sigma_one_shot=lan_sigma_one_shot,
                van_trees_sigma=van_trees_sigma)


def quantity_widths(tangent_gradients, eigendecomposition: FisherEigendecomposition, num_shots_grid=(1.0,),
                    prior_widths=(), kernel_share_tolerance=None) -> dict:
    """Widths of quantities given by explicit tangent gradients (one row per quantity).

    Args:
        tangent_gradients: shape (num_quantities, tangent_dimension), e.g. `BlockTangentBasis.ambient_to_tangent` of
            `fisher_matrix_free.quantity_gradient`. The quantities must be gauge invariant (gauge-dependent ones after
            gauge fixing), otherwise they are reported as not estimable.
        eigendecomposition: from `fisher_eigendecomposition`.
        num_shots_grid, prior_widths: as in `widths_from_projections`.
        kernel_share_tolerance: threshold of the estimability test; default
            `eigendecomposition.kernel_share_resolution`.

    Returns:
        The dict of `widths_from_projections`.
    """
    tangent_gradients = np.atleast_2d(tangent_gradients)
    if kernel_share_tolerance is None:
        kernel_share_tolerance = eigendecomposition.kernel_share_resolution
    return widths_from_projections(
        eigenvector_projections=tangent_gradients @ eigendecomposition.eigenvectors,
        kernel_norm_squared=((tangent_gradients @ eigendecomposition.kernel_vectors) ** 2).sum(axis=1),
        gradient_norm_squared=(tangent_gradients ** 2).sum(axis=1),
        eigenvalues=eigendecomposition.eigenvalues, num_shots_grid=num_shots_grid, prior_widths=prior_widths,
        kernel_share_tolerance=kernel_share_tolerance)


def quantity_direction(tangent_gradient, eigendecomposition: FisherEigendecomposition, num_shots, prior_width=None) -> np.ndarray:
    """Mean displacement of the gate set per unit change of a quantity f: the direction v_f of VALIDITY 4.5 (b).

    Without a prior width this is v_f = F^+ d_f with F = m F_1. With a prior width tau it is the van Trees version
    (m F_1 + I / tau^2)^-1 d_f, the vector that `fisher_matrix_free.solve_direction` computes by conjugate gradients.

    Args:
        tangent_gradient: d_f in tangent coordinates, shape (tangent_dimension,).
        eigendecomposition: from `fisher_eigendecomposition`.
        num_shots: shots per circuit m.
        prior_width: tau, or None for the LAN direction.

    Returns:
        v_f in tangent coordinates. Use `BlockTangentBasis.tangent_to_ambient` to pass it to
        `fisher_matrix_free.nonlinearity_ratio`.
    """
    projections = eigendecomposition.eigenvectors.T @ tangent_gradient
    if prior_width is None:
        return eigendecomposition.eigenvectors @ (projections / (num_shots * eigendecomposition.eigenvalues))
    kernel_part = eigendecomposition.kernel_vectors @ (eigendecomposition.kernel_vectors.T @ tangent_gradient)
    return (eigendecomposition.eigenvectors @ (projections / (num_shots * eigendecomposition.eigenvalues + prior_width ** -2))
            + prior_width ** 2 * kernel_part)


# ====================================================================================================== Pauli transfer matrix elements

def gauge_generator_transfer_matrices(num_qubits: int) -> np.ndarray:
    """PTMs of the infinitesimal gauge transformations of `ptm_design._act`.

    The gauge is U(h) = exp(i sum_a h_a P_a / 2) over the d^2 - 1 non-identity Pauli matrices, acting on the gates as
    G -> U G(U^dagger . U) U^dagger. In PTM form R_g -> R_U R_g R_U^T, and at h = 0

        d R_U / d h_a = L_a,      L_a[k, l] = (i / (2 d)) tr(P_k [P_a, P_l]),

    a real antisymmetric matrix. Hence d R_g / d h_a = L_a R_g - R_g L_a.

    Args:
        num_qubits: number of qubits n (d = 2^n).

    Returns:
        Array L of shape (d^2 - 1, d^2, d^2). 134 MB at four qubits.
    """
    paulis = ptm_design.pauli_basis(num_qubits)
    dim = paulis.shape[-1]
    generators = paulis[1:]
    commutators = (np.einsum("aij,ljk->alik", generators, paulis, optimize=True)
                   - np.einsum("lij,ajk->alik", paulis, generators, optimize=True))
    # tr(P_k C) = sum_ij (P_k)_ij C_ji
    transfer_matrices = (1j / (2 * dim)) * np.einsum("kij,alji->akl", paulis, commutators, optimize=True)
    if np.abs(transfer_matrices.imag).max() > 1e-12:
        raise RuntimeError("The generator transfer matrices should be real.")
    return np.ascontiguousarray(transfer_matrices.real)


def local_ptm_element_gradients(kraus_of_gate, paulis, pauli_rows) -> np.ndarray:
    """Gradients of PTM elements R[i, j] of one gate with respect to the real coordinates of its Kraus operators.

    Derivation. R[i, j] = (1/d) sum_r tr(P_i K_r P_j K_r^dagger) is real. Write K_r = X_r + i Y_r. Since
    tr(P_i K P_j K^dagger) = sum_ab (P_i K P_j)_ab conj(K_ab), the Wirtinger derivative is
    dR/d conj(K_r) = (1/d) P_i K_r P_j, and for a real function dR/dX + i dR/dY = 2 dR/d conj(K). So

        dR[i, j] / dX_r = (2/d) Re(P_i K_r P_j),      dR[i, j] / dY_r = (2/d) Im(P_i K_r P_j).

    Args:
        kraus_of_gate: Kraus operators of one gate, shape (kraus_rank, dim, dim).
        paulis: all d^2 Pauli matrices, shape (d^2, dim, dim).
        pauli_rows: the rows i to compute, integer array.

    Returns:
        Array of shape (len(pauli_rows), d^2, 2 * kraus_rank * dim^2): for every element (i, j), its gradient in the
        coordinates of the gate's tangent block before projection (`TangentBlock.ambient_indices`: real parts of
        kraus[gate] in C order, then imaginary parts).
    """
    kraus_of_gate = jnp.asarray(kraus_of_gate)
    dim = kraus_of_gate.shape[-1]
    left_products = jnp.einsum("iac,rcd->irad", jnp.asarray(paulis[pauli_rows]), kraus_of_gate)
    wirtinger_gradients = (2.0 / dim) * jnp.einsum("irad,jdb->ijrab", left_products, jnp.asarray(paulis))
    num_rows, num_columns = wirtinger_gradients.shape[:2]
    return np.concatenate([np.asarray(wirtinger_gradients.real).reshape(num_rows, num_columns, -1),
                           np.asarray(wirtinger_gradients.imag).reshape(num_rows, num_columns, -1)], axis=-1)


@dataclass
class PtmGradientContext:
    """Everything needed for the tangent gradients of the gauge-fixed PTM elements, gate by gate.

    The gradient of a gauge-fixed element f o Pi, f = R_g[i, j], is (PTM_PRECISION eq. 2, implicit function theorem)

        d_f = T^T grad f - (df/dh)^T H_hh^-1 H_h,theta T = local part - (df/dh)^T gauge_correction,

    with h the d^2 - 1 parameters of the Hilbert-space gauge of `ptm_design._act` and H the Hessian of the gauge cost.
    - The local part T^T grad f is supported on the tangent block of gate g (`local_ptm_element_gradients`).
    - df/dh_a = (L_a R_g - R_g L_a)[i, j] (`gauge_generator_transfer_matrices`).
    - gauge_correction = H_hh^-1 H_h,theta T is the same for all elements.

    Build it with `ptm_gradient_context`.

    Attributes:
        operators: the gauge-fixed evaluation point (kraus, povm, state).
        tangent_basis: the tangent basis.
        paulis: the d^2 Pauli matrices, shape (d^2, dim, dim).
        transfer_matrices: PTMs R_g of all gates, shape (num_gates, d^2, d^2).
        generator_transfer_matrices: L_a, shape (d^2 - 1, d^2, d^2).
        gauge_correction: H_hh^-1 H_h,theta T, shape (d^2 - 1, tangent_dimension).
        gauge_hessian_smallest_eigenvalue: smallest eigenvalue of H_hh; the gauge fixing is differentiable only if it is
            positive (assumption G1 of VALIDITY Section 3).
    """
    operators: tuple
    tangent_basis: BlockTangentBasis
    paulis: np.ndarray
    transfer_matrices: np.ndarray
    generator_transfer_matrices: np.ndarray
    gauge_correction: np.ndarray
    gauge_hessian_smallest_eigenvalue: float

    @property
    def num_gates(self) -> int:
        return self.transfer_matrices.shape[0]

    @property
    def num_paulis(self) -> int:
        return self.paulis.shape[0]

    def gauge_derivatives_of_gate(self, gate: int) -> np.ndarray:
        """dR_g[i, j] / dh_a = (L_a R_g - R_g L_a)[i, j] for all a, i, j. Shape (d^2 - 1, d^2, d^2)."""
        transfer_matrix = self.transfer_matrices[gate]
        return self.generator_transfer_matrices @ transfer_matrix - transfer_matrix @ self.generator_transfer_matrices

    def gradient_parts(self, gate: int, pauli_rows, gauge_derivatives=None):
        """The two parts of the tangent gradients of the elements R_gate[i, j], i in pauli_rows, all j.

        Args:
            gate: gate index.
            pauli_rows: the rows i.
            gauge_derivatives: `gauge_derivatives_of_gate(gate)`, if already computed.

        Returns:
            (local_tangent, gauge_derivative): the local part in the coordinates of the gate's tangent block, shape
            (len(pauli_rows) * d^2, block dimension), and df/dh, shape (len(pauli_rows) * d^2, d^2 - 1). The tangent
            gradient is local_tangent (placed in the block's columns) - gauge_derivative @ gauge_correction.
        """
        pauli_rows = np.asarray(pauli_rows)
        block = self.tangent_basis.block_named(f"gate {gate}")
        local_ambient = local_ptm_element_gradients(self.operators[0][gate], self.paulis, pauli_rows)
        local_tangent = local_ambient.reshape(-1, local_ambient.shape[-1]) @ block.basis
        if gauge_derivatives is None:
            gauge_derivatives = self.gauge_derivatives_of_gate(gate)
        gauge_derivative = np.moveaxis(gauge_derivatives[:, pauli_rows, :], 0, -1).reshape(-1, gauge_derivatives.shape[0])
        return local_tangent, gauge_derivative

    def tangent_gradients(self, gate: int, pauli_rows) -> np.ndarray:
        """Full tangent gradients d_f of the elements R_gate[i, j], i in pauli_rows, all j, as explicit rows.

        Returns:
            Array of shape (len(pauli_rows) * d^2, tangent_dimension). For tests and for a few elements; the widths of
            all elements are computed without these rows by `ptm_element_widths`.
        """
        local_tangent, gauge_derivative = self.gradient_parts(gate, pauli_rows)
        gradients = -gauge_derivative @ self.gauge_correction
        gradients[:, self.tangent_basis.block_named(f"gate {gate}").tangent_slice] += local_tangent
        return gradients


def ptm_gradient_context(kraus, povm, state, target_kraus, tangent_basis: BlockTangentBasis,
                         stationarity_tolerance=1e-6) -> PtmGradientContext:
    """Prepare the gradients of the gauge-fixed PTM elements at a gauge-fixed point.

    The gauge cost is `fisher_matrix_free._gauge_cost`, sum_g |R_g - R_g^target|_F^2 written with traces of Kraus
    operators (equal to the PTM form of `ptm_design._gauge_cost`). Its Hessians at h = 0:
    H_hh by `jax.hessian`, and H_h,theta by forward-mode differentiation in h of its gradient in theta
    (d^2 - 1 forward passes).

    Args:
        kraus, povm, state: evaluation point, gauge-fixed with `fisher_matrix_free.gauge_fix_to_target`.
        target_kraus: target gates as Kraus operators, shape (num_gates, target_rank, dim, dim).
        tangent_basis: from `block_tangent_basis` at the same point.
        stationarity_tolerance: largest allowed gradient of the gauge cost at h = 0.

    Returns:
        The context.

    Raises:
        ValueError: if the point is not gauge-fixed.
    """
    operators = tuple(jnp.asarray(operator) for operator in (kraus, povm, state))
    shapes = ptm_design._shapes(*operators)
    ambient_vector = ptm_design.to_vec(*operators)
    target_kraus = jnp.asarray(target_kraus)
    dim = operators[2].shape[0]
    zero_gauge = jnp.zeros(dim ** 2 - 1)
    gauge_gradient = jax.grad(fisher_matrix_free._gauge_cost)(zero_gauge, ambient_vector, shapes, target_kraus)
    stationarity = float(jnp.abs(gauge_gradient).max())
    if stationarity > stationarity_tolerance:
        raise ValueError(f"The point is not gauge-fixed (gauge gradient {stationarity:.1e}); "
                         "call fisher_matrix_free.gauge_fix_to_target first.")
    gauge_hessian = np.asarray(jax.hessian(fisher_matrix_free._gauge_cost, argnums=0)(zero_gauge, ambient_vector, shapes, target_kraus))
    gradient_in_theta = jax.grad(fisher_matrix_free._gauge_cost, argnums=1)
    mixed_hessian = np.asarray(jax.jacfwd(gradient_in_theta, argnums=0)(zero_gauge, ambient_vector, shapes, target_kraus)).T
    gauge_correction = np.linalg.solve(gauge_hessian, tangent_basis.ambient_to_tangent(mixed_hessian))
    num_qubits = ptm_design._num_qubits(dim)
    return PtmGradientContext(
        operators=operators, tangent_basis=tangent_basis, paulis=ptm_design.pauli_basis(num_qubits),
        transfer_matrices=np.asarray(fisher_matrix_free.pauli_transfer_matrices(operators[0])),
        generator_transfer_matrices=gauge_generator_transfer_matrices(num_qubits), gauge_correction=gauge_correction,
        gauge_hessian_smallest_eigenvalue=float(np.linalg.eigvalsh(gauge_hessian).min()))


def ptm_element_widths(context: PtmGradientContext, eigendecomposition: FisherEigendecomposition, num_shots_grid,
                       prior_widths, pauli_rows_per_chunk=8, keep_van_trees_per_element=False, verbose=False) -> dict:
    """LAN and van Trees widths of all non-constant gauge-fixed PTM elements, without storing their gradients.

    For a chunk of elements of gate g, with V_g and K_g the rows of the eigenvectors and kernel vectors that belong to
    the tangent block of gate g, and C the gauge correction:

        d_f . v_k               = local_f . V_g[:, k] - (df/dh) . (C V)[:, k],
        |kernel part of d_f|^2  = |local_f K_g - (df/dh) (C K)|^2,
        |d_f|^2                 = |local_f|^2 - 2 (df/dh) . (C_g local_f) + (df/dh)^T (C C^T) (df/dh),

    where C_g are the columns of C in the block of gate g. The products with V cost about
    num_elements * (block dimension + d^2 - 1) * rank * 2 operations (4e13 at four qubits), against
    num_elements * tangent_dimension * rank * 2 (3.7e14) with explicit gradients.

    Args:
        context: from `ptm_gradient_context`.
        eigendecomposition: from `fisher_eigendecomposition`, at the same point and in the same tangent basis.
        num_shots_grid: shots per circuit m for the van Trees widths.
        prior_widths: prior widths tau.
        pauli_rows_per_chunk: PTM rows per chunk; a chunk has pauli_rows_per_chunk * d^2 elements.
        keep_van_trees_per_element: also return the van Trees width of every element (num_prior_widths *
            num_elements * num_shots numbers: 950 MB at four qubits with 2 prior widths and 101 values of m).
        verbose: print the progress after every gate.

    Returns:
        dict with
        - "element_gate", "element_row", "element_column": the element (g, i, j) of each entry;
        - "estimable", "kernel_share", "lan_sigma_one_shot": per element, as in `widths_from_projections`;
        - "van_trees_sigma_max", "van_trees_sigma_argmax": the largest van Trees width over the elements and the index
          of that element, shape (num_prior_widths, num_shots);
        - "van_trees_sigma_median": the median over the elements, only if keep_van_trees_per_element;
        - "van_trees_sigma": per element, shape (num_prior_widths, num_elements, num_shots), only if
          keep_van_trees_per_element;
        - "seconds": wall-clock time.
    """
    timer = time.perf_counter()
    num_shots_grid = np.asarray(num_shots_grid, dtype=float)
    num_prior_widths = len(prior_widths)
    eigenvectors, kernel_vectors = eigendecomposition.eigenvectors, eigendecomposition.kernel_vectors
    correction = context.gauge_correction
    correction_on_eigenvectors = correction @ eigenvectors
    correction_on_kernel = correction @ kernel_vectors
    correction_gram = correction @ correction.T

    num_paulis = context.num_paulis
    rows_per_gate = num_paulis - 1
    num_elements = context.num_gates * rows_per_gate * num_paulis
    element_index = np.arange(num_elements)
    element_gate = element_index // (rows_per_gate * num_paulis)
    element_row = 1 + (element_index // num_paulis) % rows_per_gate
    element_column = element_index % num_paulis

    estimable = np.empty(num_elements, dtype=bool)
    kernel_share = np.empty(num_elements)
    lan_sigma_one_shot = np.empty(num_elements)
    van_trees_sigma_max = np.full((num_prior_widths, num_shots_grid.size), -np.inf)
    van_trees_sigma_argmax = np.zeros((num_prior_widths, num_shots_grid.size), dtype=int)
    van_trees_sigma = np.empty((num_prior_widths, num_elements, num_shots_grid.size)) if keep_van_trees_per_element else None

    for gate in range(context.num_gates):
        block = context.tangent_basis.block_named(f"gate {gate}")
        block_eigenvectors = np.ascontiguousarray(eigenvectors[block.tangent_slice])
        block_kernel_vectors = np.ascontiguousarray(kernel_vectors[block.tangent_slice])
        block_correction = correction[:, block.tangent_slice]
        gauge_derivatives = context.gauge_derivatives_of_gate(gate)
        for first_row in range(1, num_paulis, pauli_rows_per_chunk):
            pauli_rows = np.arange(first_row, min(first_row + pauli_rows_per_chunk, num_paulis))
            local_tangent, gauge_derivative = context.gradient_parts(gate, pauli_rows, gauge_derivatives)
            eigenvector_projections = local_tangent @ block_eigenvectors - gauge_derivative @ correction_on_eigenvectors
            kernel_projections = local_tangent @ block_kernel_vectors - gauge_derivative @ correction_on_kernel
            gradient_norm_squared = ((local_tangent ** 2).sum(axis=1)
                                     - 2 * ((local_tangent @ block_correction.T) * gauge_derivative).sum(axis=1)
                                     + ((gauge_derivative @ correction_gram) * gauge_derivative).sum(axis=1))
            widths = widths_from_projections(eigenvector_projections, (kernel_projections ** 2).sum(axis=1),
                                             gradient_norm_squared, eigendecomposition.eigenvalues, num_shots_grid,
                                             prior_widths, eigendecomposition.kernel_share_resolution)
            chunk = slice((gate * rows_per_gate + first_row - 1) * num_paulis,
                          (gate * rows_per_gate + pauli_rows[-1]) * num_paulis)
            estimable[chunk] = widths["estimable"]
            kernel_share[chunk] = widths["kernel_share"]
            lan_sigma_one_shot[chunk] = widths["lan_sigma_one_shot"]
            if num_prior_widths:
                chunk_maximum = widths["van_trees_sigma"].max(axis=1)
                improved = chunk_maximum > van_trees_sigma_max
                van_trees_sigma_argmax[improved] = (chunk.start + widths["van_trees_sigma"].argmax(axis=1))[improved]
                van_trees_sigma_max = np.maximum(van_trees_sigma_max, chunk_maximum)
                if keep_van_trees_per_element:
                    van_trees_sigma[:, chunk, :] = widths["van_trees_sigma"]
        if verbose:
            print(f"  element widths: gate {gate + 1} of {context.num_gates} done, {time.perf_counter() - timer:.0f} s", flush=True)

    results = dict(element_gate=element_gate, element_row=element_row, element_column=element_column,
                   estimable=estimable, kernel_share=kernel_share, lan_sigma_one_shot=lan_sigma_one_shot,
                   van_trees_sigma_max=van_trees_sigma_max, van_trees_sigma_argmax=van_trees_sigma_argmax,
                   seconds=time.perf_counter() - timer)
    if keep_van_trees_per_element:
        results["van_trees_sigma"] = van_trees_sigma
        results["van_trees_sigma_median"] = np.median(van_trees_sigma, axis=1)
    return results


# ====================================================================================================== small eigenvalues (rates)

@dataclass
class SmallEigenvalues:
    """Small eigenvalues of the gates (normalized Choi matrices), of the state and of the POVM effects, with gradients.

    For the gates these are the incoherent rates mu_2, ..., mu_r of PTM_PRECISION 3.4; for the state and the effects
    they are the analogous small eigenvalues of rho = B B^dagger and E_i = A_i^dagger A_i (VALIDITY 4.5 a). All are
    invariant under the gauge of the model (unitary conjugation, Kraus mixing, purification), so their gradients need
    no gauge correction.

    Attributes:
        names: e.g. "gate 3, eigenvalue 2" (eigenvalues of an operator numbered from 1 = the largest).
        kinds: "gate", "state" or "effect", per eigenvalue.
        values: shape (num_eigenvalues,).
        tangent_gradients: shape (num_eigenvalues, tangent_dimension).
        relative_gaps: distance to the nearest other eigenvalue of the same operator, divided by the eigenvalue. An
            eigenvalue is differentiable only if it is not degenerate; `ptm_design.small_choi_gradient` refuses
            relative gaps below 1e-6 (measured there relative to the largest eigenvalue).
    """
    names: list
    kinds: np.ndarray
    values: np.ndarray
    tangent_gradients: np.ndarray
    relative_gaps: np.ndarray

    def select(self, kind: str) -> "SmallEigenvalues":
        """The eigenvalues of one kind ("gate", "state" or "effect")."""
        chosen = self.kinds == kind
        return SmallEigenvalues(names=[name for name, keep in zip(self.names, chosen) if keep], kinds=self.kinds[chosen],
                                values=self.values[chosen], tangent_gradients=self.tangent_gradients[chosen],
                                relative_gaps=self.relative_gaps[chosen])


def operator_spectra(kraus, povm, state):
    """Decreasing eigenvalues of the normalized Choi matrices of the gates, of the state and of the effects.

    The nonzero eigenvalues of each operator are those of a small Gram matrix: tr(K_r^dagger K_s) / d for a gate
    (`ptm_design.choi_eigenvalues`), B^dagger B for the state, A_i A_i^dagger for effect i.

    Returns:
        (gate_spectra (num_gates, kraus_rank), state_spectrum (state_rank,), effect_spectra (num_outcomes, povm_rank)).
    """
    dim = kraus.shape[-1]
    gate_gram = jnp.einsum("grab,gsab->grs", kraus.conj(), kraus) / dim
    gate_spectra = jnp.linalg.eigvalsh(gate_gram)[:, ::-1]
    state_spectrum = jnp.linalg.eigvalsh(state.conj().T @ state)[::-1]
    effect_spectra = jnp.linalg.eigvalsh(povm @ jnp.swapaxes(povm.conj(), -1, -2))[:, ::-1]
    return gate_spectra, state_spectrum, effect_spectra


def _relative_gaps(spectrum) -> np.ndarray:
    """For each eigenvalue but the largest of one operator: distance to its nearest neighbour divided by itself."""
    spectrum = np.asarray(spectrum)
    distances = np.abs(spectrum[:, None] - spectrum[None, :]) + np.diag(np.full(spectrum.size, np.inf))
    return distances.min(axis=1)[1:] / spectrum[1:]


def small_eigenvalues(kraus, povm, state, tangent_basis: BlockTangentBasis, include_spam=True) -> SmallEigenvalues:
    """Small eigenvalues of the gates, and optionally of the state and effects, with tangent gradients.

    The gradients are computed in reverse mode (`jax.jacrev`, one pass per eigenvalue). The gate eigenvalues come first,
    in the order of `ptm_design.small_choi_gradient` (gate by gate, eigenvalues 2, ..., kraus_rank), then the state,
    then the effects outcome by outcome.

    Args:
        kraus, povm, state: evaluation point.
        tangent_basis: from `block_tangent_basis` at the same point.
        include_spam: also include the state and the effects.

    Returns:
        The eigenvalues, their gradients and their relative gaps.
    """
    operators = tuple(jnp.asarray(operator) for operator in (kraus, povm, state))
    shapes = ptm_design._shapes(*operators)

    def small_eigenvalue_vector(ambient_vector):
        gate_spectra, state_spectrum, effect_spectra = operator_spectra(*ptm_design.to_ops(ambient_vector, shapes))
        parts = [gate_spectra[:, 1:].reshape(-1)]
        if include_spam:
            parts += [state_spectrum[1:], effect_spectra[:, 1:].reshape(-1)]
        return jnp.concatenate(parts)

    gate_spectra, state_spectrum, effect_spectra = (np.asarray(spectrum) for spectrum in operator_spectra(*operators))
    names, kinds, gaps = [], [], []
    for gate, spectrum in enumerate(gate_spectra):
        names += [f"gate {gate}, eigenvalue {k + 1}" for k in range(1, spectrum.size)]
        kinds += ["gate"] * (spectrum.size - 1)
        gaps.append(_relative_gaps(spectrum))
    if include_spam:
        names += [f"state, eigenvalue {k + 1}" for k in range(1, state_spectrum.size)]
        kinds += ["state"] * (state_spectrum.size - 1)
        gaps.append(_relative_gaps(state_spectrum))
        for outcome, spectrum in enumerate(effect_spectra):
            names += [f"effect {outcome}, eigenvalue {k + 1}" for k in range(1, spectrum.size)]
            kinds += ["effect"] * (spectrum.size - 1)
            gaps.append(_relative_gaps(spectrum))
    ambient_vector = ptm_design.to_vec(*operators)
    ambient_gradients = np.asarray(jax.jacrev(small_eigenvalue_vector)(ambient_vector))
    return SmallEigenvalues(names=names, kinds=np.array(kinds), values=np.asarray(small_eigenvalue_vector(ambient_vector)),
                            tangent_gradients=tangent_basis.ambient_to_tangent(ambient_gradients),
                            relative_gaps=np.concatenate(gaps))


# ====================================================================================================== prior width, design rows

def prior_width(kraus, eigendecomposition_at_reference: FisherEigendecomposition, num_shots_reference=1000,
                resolution_threshold=0.01) -> float:
    """A priori van Trees width tau_0 (PTM_PRECISION 3.6; the same formula as `ptm_design.prior_width`):

        tau_0 = sqrt( sum_g d (1 - mu_1,g) / (rank - n_eff) ),    n_eff = #{k : m_ref lambda_k > 1 / epsilon^2},

    the squared norm of the incoherent part of all gates, spread evenly over the directions that a reference design
    with m_ref shots per circuit does not resolve to epsilon = resolution_threshold. For a trace-preserving gate,
    1 - mu_1 is the sum of its small Choi eigenvalues.

    Args:
        kraus: Kraus operators of the evaluation point.
        eigendecomposition_at_reference: eigendecomposition of F_1 at the reference design.
        num_shots_reference: m_ref.
        resolution_threshold: epsilon, in the units of the tangent coordinates.

    Returns:
        tau_0.
    """
    gate_spectra = np.asarray(ptm_design.choi_eigenvalues(jnp.asarray(kraus)))
    incoherent_norm_squared = kraus.shape[-1] * gate_spectra[:, 1:].sum()
    num_resolved = int(np.sum(num_shots_reference * eigendecomposition_at_reference.eigenvalues > resolution_threshold ** -2))
    return float(np.sqrt(incoherent_norm_squared / (eigendecomposition_at_reference.rank - num_resolved)))


def design_scan_row(L_max, num_circuits, design_seed, num_sequences, element_widths: dict,
                    eigendecomposition: FisherEigendecomposition, gate_rate_widths: dict) -> dict:
    """One design in the row format of `ptm_design.design_scan`, for `ptm_design.design_requirements`.

    Args:
        L_max, num_circuits, design_seed: the design, as passed to the sequence generator.
        num_sequences: number of sequences actually generated.
        element_widths: from `ptm_element_widths`.
        eigendecomposition: from `fisher_eigendecomposition`.
        gate_rate_widths: `quantity_widths` of the gate eigenvalues of `small_eigenvalues(...).select("gate")`.

    Returns:
        dict with the keys L, N, seed, n_circ, rank, estimable, sigma_lan1, max_vt, rate_sigma1, lam1 (and med_vt if
        the per-element van Trees widths were kept). The keys weak_med and weak_q75 of `ptm_design.design_scan` are not
        produced: the weak share is not used by `design_requirements` (PTM_PRECISION 5.2 found it uninformative).
    """
    row = dict(L=L_max, N=num_circuits, seed=design_seed, n_circ=num_sequences, rank=eigendecomposition.rank,
               estimable=float(element_widths["estimable"].mean()), sigma_lan1=element_widths["lan_sigma_one_shot"],
               max_vt=element_widths["van_trees_sigma_max"], rate_sigma1=gate_rate_widths["lan_sigma_one_shot"],
               lam1=eigendecomposition.eigenvalues_decreasing)
    if "van_trees_sigma_median" in element_widths:
        row["med_vt"] = element_widths["van_trees_sigma_median"]
    return row


def evaluate_design(kraus, povm, state, target_kraus, sequences, num_shots_grid, prior_widths, circuits_per_batch=128,
                    include_spam=True, keep_van_trees_per_element=False, overwrite=True, verbose=False) -> dict:
    """All Fisher-information numbers of one design at a gauge-fixed evaluation point, with timings.

    Steps: tangent basis, Fisher information, eigendecomposition, PTM element widths, small-eigenvalue widths. The
    expected rank is the number of identifiable parameters when the design has more independent outcomes than that.

    Args:
        kraus, povm, state: evaluation point, gauge-fixed with `fisher_matrix_free.gauge_fix_to_target`.
        target_kraus: target gates as Kraus operators.
        sequences: gate sequences without padding.
        num_shots_grid, prior_widths: as in `ptm_element_widths`.
        circuits_per_batch: as in `dense_fisher_information`.
        include_spam: also compute the widths of the small eigenvalues of the state and the effects.
        keep_van_trees_per_element: as in `ptm_element_widths`.
        overwrite: let the eigensolver overwrite the Fisher information (saves one copy of it).
        verbose: print progress.

    Returns:
        dict with "tangent_basis", "fisher" (without the matrix if overwrite), "eigendecomposition", "element_widths",
        "small_eigenvalues", "small_eigenvalue_widths" and "seconds" (per step).
    """
    seconds = {}
    timer = time.perf_counter()
    tangent_basis = block_tangent_basis(kraus, povm, state)
    seconds["tangent basis"] = time.perf_counter() - timer
    shapes = ptm_design._shapes(kraus, povm, state)
    num_outcomes = shapes[1][0]
    num_identifiable = fisher_matrix_free.num_identifiable_parameters(shapes)
    expected_rank = num_identifiable if (num_outcomes - 1) * len(sequences) >= num_identifiable else None

    fisher = dense_fisher_information(kraus, povm, state, sequences, tangent_basis, circuits_per_batch, verbose=verbose)
    seconds.update({f"Fisher information: {name}": value for name, value in fisher.seconds.items()})
    eigendecomposition = fisher_eigendecomposition(fisher, expected_rank=expected_rank, overwrite=overwrite)
    seconds["eigendecomposition"] = eigendecomposition.seconds
    if verbose:
        print(f"  eigendecomposition: rank {eigendecomposition.rank}, {eigendecomposition.seconds:.0f} s", flush=True)

    timer = time.perf_counter()
    context = ptm_gradient_context(kraus, povm, state, target_kraus, tangent_basis)
    seconds["gauge correction"] = time.perf_counter() - timer
    element_widths = ptm_element_widths(context, eigendecomposition, num_shots_grid, prior_widths,
                                        keep_van_trees_per_element=keep_van_trees_per_element, verbose=verbose)
    seconds["element widths"] = element_widths["seconds"]

    timer = time.perf_counter()
    eigenvalues = small_eigenvalues(kraus, povm, state, tangent_basis, include_spam=include_spam)
    eigenvalue_widths = quantity_widths(eigenvalues.tangent_gradients, eigendecomposition, num_shots_grid, prior_widths)
    seconds["small eigenvalues"] = time.perf_counter() - timer
    return dict(tangent_basis=tangent_basis, fisher=fisher, eigendecomposition=eigendecomposition,
                element_widths=element_widths, small_eigenvalues=eigenvalues, small_eigenvalue_widths=eigenvalue_widths,
                gauge_context=context, seconds=seconds)
