"""Timing and accuracy test of the diamond distance between two channels, before computing it for all nine gates.

Terms. SDP: semidefinite program. SCS: the splitting conic solver (first-order; the interior-point solvers installed,
Clarabel and ECOS, would need dense scaling matrices of size about (n^2)^2 for the n = 256 cones of four qubits, which
does not fit in memory [Inferred from the problem size, not tried]). Choi matrix, input first:
J(Phi) = sum_{a,b} |a><b| (x) Phi(|a><b|), on input (x) output.

Diamond distance of two channels Phi_0, Phi_1: (1/2) || Phi_0 - Phi_1 ||_diamond, in [0, 1]. Computed with Watrous's
SDP for the difference of two channels,
    (1/2) || Phi_0 - Phi_1 ||_diamond = max <J(Phi_0 - Phi_1), W>  s.t.  0 <= W <= rho (x) 1_out,  rho a density matrix,
(Watrous, "Simpler semidefinite programs for completely bounded norms", Chicago J. Theor. Comput. Sci. 2013; the
exact statement and its Choi convention are to be checked against the paper; here the certificate below guards
the convention numerically).

Certificate (independent of the SDP's conventions): for any input density matrix rho with purification
|psi> = sum_i sqrt(lambda_i) |v_i> (x) |i>, the value (1/2) || ((Phi_0 - Phi_1) (x) id)(|psi><psi|) ||_1, computed
from the Kraus operators, is a lower bound on the diamond distance. Evaluated at the SDP's optimal rho (and its
transpose, in case of a transposed convention) it must reach the SDP value; at rho = 1/d it is the Jamiolkowski
trace distance, the standard lower bound, and d times it is an upper bound [the factor d to be checked].

Two implementations of the same SDP:
- `diamond_distance_sdp`: through cvxpy. At four qubits cvxpy's canonicalization overflows a 32-bit sparse index
  (rows x columns of its constraint matrix exceed 2^31), so it is used for 1-3 qubits only;
- `diamond_distance_scs`: the SDP written directly in SCS's standard form (min c^T x, A x + s = b, s in K), with the
  Hermitian W and rho embedded as real symmetric matrices [[Re, -Im], [Im, Re]] (a Hermitian H is PSD iff its embedding
  is). SCS vectorizes a PSD cone by its lower triangle, column by column, off-diagonal entries scaled by sqrt 2.
  Variables: Re W on and below the diagonal, Im W below it, the same for rho. Objective tr(J W) =
  <Re J, Re W> + <Im J, Im W> (both Frobenius; J and W Hermitian). Checked against the cvxpy route in stages 1-2.

Stages (laptop):
1. unitary pairs, 1 and 2 qubits: exact value sin(Delta / 2) for eigenphase spread Delta < pi of U^dagger V
   (the numerical range of a normal matrix is the convex hull of its eigenvalues; min |<psi|U^dagger V|psi>| is
   cos(Delta / 2), and the diamond distance of two unitaries is sqrt(1 - min^2)).
2. random channel pairs near the identity, 1, 2, 3 qubits: SDP value, certificate, time, peak memory.
3. four qubits, one gate (Rx QB1, truth against estimate, gauge-fixed operators of fidelities.py's cache): only with
   --four-qubit; run after looking at the scaling of stage 2.

Usage:
    ~/.pyenv/versions/qcvv-env/bin/python .../estimate_errors_4q/diamond_test.py               (stages 1 and 2)
    ~/.pyenv/versions/qcvv-env/bin/python .../estimate_errors_4q/diamond_test.py --four-qubit  (stage 3)
"""

from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path

import cvxpy as cp
import numpy as np
import scipy.linalg
import scipy.stats

REPORT_DIRECTORY = Path(__file__).resolve().parent
SOLVER_SETTINGS = dict(solver="SCS", eps=1e-8, max_iters=200_000)


def peak_memory_gigabytes() -> float:
    """Peak resident memory of this process (macOS reports bytes)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def choi_matrix(kraus: np.ndarray) -> np.ndarray:
    """J = sum_k vec(K_k) vec(K_k)^dagger with vec(K) = sum_a |a> (x) K|a> (input first, unnormalized: tr J = d)."""
    dimension = kraus.shape[-1]
    vectors = np.einsum("kba->kab", kraus).reshape(kraus.shape[0], dimension * dimension)    # row a holds K|a>
    return np.einsum("ki,kj->ij", vectors, vectors.conj())


def diamond_distance_sdp(choi_difference: np.ndarray, dimension: int, settings=SOLVER_SETTINGS):
    """(1/2)||Phi_0 - Phi_1||_diamond by the SDP of the module docstring. Returns (value, optimal rho, solver info)."""
    W = cp.Variable(choi_difference.shape, hermitian=True)
    rho = cp.Variable((dimension, dimension), hermitian=True)
    objective = cp.Maximize(cp.real(cp.sum(cp.multiply(choi_difference.T, W))))           # tr(J W)
    constraints = [W >> 0, cp.kron(rho, np.eye(dimension)) - W >> 0, rho >> 0, cp.real(cp.trace(rho)) == 1]
    problem = cp.Problem(objective, constraints)
    start = time.perf_counter()
    problem.solve(**settings)
    seconds = time.perf_counter() - start
    return float(problem.value), np.asarray(rho.value), dict(status=problem.status, seconds=seconds,
                                                             iterations=problem.solver_stats.num_iters)


def hermitian_parameters(size: int, offset: int):
    """Index matrices of the real parameters of a Hermitian size x size matrix H, starting at `offset`.

    Returns (re_index, im_index, im_sign, next_offset): Re H[i, j] = x[re_index[i, j]] (symmetric),
    Im H[i, j] = im_sign[i, j] * x[im_index[i, j]] (antisymmetric; im_index = -1 on the diagonal).
    """
    re_index = -np.ones((size, size), dtype=np.int64)
    im_index = -np.ones((size, size), dtype=np.int64)
    im_sign = np.zeros((size, size))
    lower_rows, lower_columns = np.tril_indices(size)
    re_index[lower_rows, lower_columns] = offset + np.arange(lower_rows.size)
    re_index[lower_columns, lower_rows] = re_index[lower_rows, lower_columns]
    offset += lower_rows.size
    strict_rows, strict_columns = np.tril_indices(size, -1)
    im_index[strict_rows, strict_columns] = offset + np.arange(strict_rows.size)
    im_index[strict_columns, strict_rows] = im_index[strict_rows, strict_columns]
    im_sign[strict_rows, strict_columns], im_sign[strict_columns, strict_rows] = 1.0, -1.0
    return re_index, im_index, im_sign, offset + strict_rows.size


def embedding_svec_map(terms, size: int, row_offset: int):
    """Sparse triplets of the linear map x -> svec([[Re H, -Im H], [Im H, Re H]]) with H = sum of `terms`.

    Each term is (re_index, re_coefficient, im_index, im_coefficient), size x size arrays: Re H[i, j] gets
    re_coefficient[i, j] x[re_index[i, j]], Im H[i, j] gets im_coefficient[i, j] x[im_index[i, j]] (index -1: none).
    svec: lower triangle of the 2 size x 2 size embedding, column by column, off-diagonal entries times sqrt 2.
    """
    full = 2 * size
    lower_rows, lower_columns = np.tril_indices(full)
    order = np.lexsort((lower_rows, lower_columns))                    # column-major
    lower_rows, lower_columns = lower_rows[order], lower_columns[order]
    position = np.arange(lower_rows.size)
    scale = np.where(lower_rows == lower_columns, 1.0, np.sqrt(2.0))
    block_row, block_column = lower_rows >= size, lower_columns >= size
    i, j = lower_rows % size, lower_columns % size
    # embedding entries: (0,0) and (1,1) blocks Re H[i,j]; (1,0) block Im H[i,j]; (0,1) block -Im H[i,j]
    re_mask = block_row == block_column
    im_mask = ~re_mask
    im_factor = np.where(block_row & ~block_column, 1.0, -1.0)
    rows, columns, values = [], [], []
    for re_index, re_coefficient, im_index, im_coefficient in terms:
        if re_index is not None:
            parameter = re_index[i[re_mask], j[re_mask]]
            coefficient = re_coefficient[i[re_mask], j[re_mask]] * scale[re_mask]
            keep = (parameter >= 0) & (coefficient != 0)
            rows.append(row_offset + position[re_mask][keep]); columns.append(parameter[keep]); values.append(coefficient[keep])
        if im_index is not None:
            parameter = im_index[i[im_mask], j[im_mask]]
            coefficient = im_coefficient[i[im_mask], j[im_mask]] * im_factor[im_mask] * scale[im_mask]
            keep = (parameter >= 0) & (coefficient != 0)
            rows.append(row_offset + position[im_mask][keep]); columns.append(parameter[keep]); values.append(coefficient[keep])
    return np.concatenate(rows), np.concatenate(columns), np.concatenate(values), lower_rows.size


def diamond_distance_scs(choi_difference: np.ndarray, dimension: int, eps: float = 1e-8, max_iters: int = 200_000):
    """The SDP of the module docstring in SCS standard form (see the docstring's second implementation)."""
    import scipy.sparse
    import scs
    size = choi_difference.shape[0]                                     # d^2
    w_re, w_im, w_sign, offset = hermitian_parameters(size, 0)
    r_re_small, r_im_small, r_sign_small, num_variables = hermitian_parameters(dimension, offset)
    # rho (x) 1_out: entry ((a, k), (b, l)) = rho[a, b] delta_kl, input index first
    identity = np.eye(dimension)
    kron_re = np.where(np.kron(np.ones((dimension, dimension)), identity) > 0, np.kron(r_re_small, np.ones((dimension, dimension))), -1)
    kron_im = np.where(np.kron(np.ones((dimension, dimension)), identity) > 0, np.kron(r_im_small, np.ones((dimension, dimension))), -1)
    kron_sign = np.kron(r_sign_small, identity)
    ones = np.ones((size, size))
    # cone 1: svec(emb(W)) = s1 >= 0  ->  A1 x + s1 = 0 with A1 = -map(W)
    rows_1, cols_1, vals_1, length_1 = embedding_svec_map([(w_re, ones, w_im, w_sign)], size, 1)
    # cone 2: svec(emb(rho (x) 1 - W)) = s2  ->  A2 = -map(rho (x) 1) + map(W)
    rows_2, cols_2, vals_2, length_2 = embedding_svec_map([(kron_re, ones, kron_im, kron_sign), (w_re, -ones, w_im, -w_sign)], size,
                                                          1 + length_1)
    # zero cone: tr rho = 1  ->  row 0: sum of diag(Re rho) x + s0 = 1, s0 = 0
    diagonal = r_re_small[np.arange(dimension), np.arange(dimension)]
    rows = np.concatenate([np.zeros(dimension, dtype=np.int64), rows_1, rows_2])
    columns = np.concatenate([diagonal, cols_1, cols_2])
    values = np.concatenate([np.ones(dimension), -vals_1, -vals_2])
    num_rows = 1 + length_1 + length_2
    A = scipy.sparse.csc_matrix((values, (rows, columns)), shape=(num_rows, num_variables))
    b = np.zeros(num_rows); b[0] = 1.0
    # objective: maximize <Re J, Re W> + <Im J, Im W>  ->  c = -(gradient)
    c = np.zeros(num_variables)
    np.add.at(c, w_re.ravel(), -np.real(choi_difference).ravel())
    im_mask = w_im.ravel() >= 0
    np.add.at(c, w_im.ravel()[im_mask], -(np.imag(choi_difference) * w_sign).ravel()[im_mask])
    solver = scs.SCS(dict(A=A, b=b, c=c), dict(z=1, s=[2 * size, 2 * size]), eps_abs=eps, eps_rel=eps, max_iters=max_iters, verbose=False)
    start = time.perf_counter()
    solution = solver.solve()
    seconds = time.perf_counter() - start
    x = solution["x"]
    rho = np.zeros((dimension, dimension), dtype=complex)
    rho += x[r_re_small]
    imaginary = np.where(r_im_small >= 0, x[np.maximum(r_im_small, 0)] * r_sign_small, 0.0)
    rho += 1j * imaginary
    info = solution["info"]
    return float(-info["pobj"]), rho, dict(status=info["status"], seconds=seconds, iterations=info["iter"],
                                          dual_value=float(-info["dobj"]), num_variables=num_variables, num_rows=num_rows)


def output_trace_distance(kraus_0: np.ndarray, kraus_1: np.ndarray, rho: np.ndarray) -> float:
    """(1/2) || ((Phi_0 - Phi_1) (x) id)(|psi><psi|) ||_1 for the purification |psi> of rho, from the Kraus operators."""
    eigenvalues, eigenvectors = np.linalg.eigh((rho + rho.conj().T) / 2)
    eigenvalues = np.clip(eigenvalues, 0, None)
    psi = eigenvectors * np.sqrt(eigenvalues)            # column i: sqrt(lambda_i) |v_i>; reference index = column
    def output(kraus):
        branches = np.einsum("kab,bi->kai", kraus, psi)    # (K_k (x) 1)|psi> as matrices (system, reference)
        flat = branches.reshape(kraus.shape[0], -1)
        return np.einsum("ki,kj->ij", flat, flat.conj())
    difference = output(kraus_0) - output(kraus_1)
    return float(0.5 * np.abs(np.linalg.eigvalsh((difference + difference.conj().T) / 2)).sum())


def certificate(kraus_0, kraus_1, rho):
    """Lower bounds: at the SDP's rho and its transpose (the larger), and at rho = 1/d (Jamiolkowski)."""
    dimension = kraus_0.shape[-1]
    at_optimum = max(output_trace_distance(kraus_0, kraus_1, rho), output_trace_distance(kraus_0, kraus_1, rho.T))
    jamiolkowski = output_trace_distance(kraus_0, kraus_1, np.eye(dimension) / dimension)
    return at_optimum, jamiolkowski


def random_unitary(dimension: int, generator) -> np.ndarray:
    return scipy.stats.unitary_group.rvs(dimension, random_state=generator)


def stage_unitaries(generator):
    """Stage 1: unitary pairs with a known diamond distance sin(Delta / 2)."""
    print("STAGE 1: unitary pairs, exact value sin(Delta / 2)")
    for num_qubits in (1, 2):
        dimension = 2 ** num_qubits
        for trial in range(2):
            U = random_unitary(dimension, generator)
            phases = generator.uniform(-0.6, 0.6, dimension)               # spread < pi
            eigenbasis = random_unitary(dimension, generator)
            V = U @ eigenbasis @ np.diag(np.exp(1j * phases)) @ eigenbasis.conj().T
            exact = np.sin((phases.max() - phases.min()) / 2)
            value, rho, info = diamond_distance_sdp(choi_matrix(U[None]) - choi_matrix(V[None]), dimension)
            direct, direct_rho, direct_info = diamond_distance_scs(choi_matrix(U[None]) - choi_matrix(V[None]), dimension)
            at_optimum, jamiolkowski = certificate(U[None], V[None], rho)
            print(f"  {num_qubits}q trial {trial}: exact {exact:.8f}  cvxpy {value:.8f}  direct SCS {direct:.8f}  certificate {at_optimum:.8f}  "
                  f"Jamiolkowski {jamiolkowski:.8f}  ({info['status']} / {direct_info['status']})")


def random_channel_pair(num_qubits: int, generator, strength: float = 0.05, rank: int = 4):
    """Two rank-4 channels near the identity: K_0 = sqrt(1 - s) U, K_j = sqrt(s / (rank - 1)) A_j normalized jointly."""
    dimension = 2 ** num_qubits
    def channel():
        generators = generator.normal(size=(rank, dimension, dimension)) + 1j * generator.normal(size=(rank, dimension, dimension))
        generators[0] = np.eye(dimension) + strength * generators[0]
        generators[1:] *= np.sqrt(strength) / np.sqrt(2 * dimension)
        frame = np.einsum("kba,kbc->ac", generators.conj(), generators)
        return np.einsum("kab,bc->kac", generators, np.linalg.inv(scipy.linalg.sqrtm(frame)))   # sum K^dagger K = 1
    return channel(), channel()


def stage_scaling(generator):
    """Stage 2: random channel pairs at 1, 2, 3 qubits."""
    print("STAGE 2: random channel pairs near the identity")
    for num_qubits in (1, 2, 3):
        kraus_0, kraus_1 = random_channel_pair(num_qubits, generator)
        assert np.allclose(np.einsum("kba,kbc->ac", kraus_0.conj(), kraus_0), np.eye(2 ** num_qubits))
        value, rho, info = diamond_distance_sdp(choi_matrix(kraus_0) - choi_matrix(kraus_1), 2 ** num_qubits)
        direct, direct_rho, direct_info = diamond_distance_scs(choi_matrix(kraus_0) - choi_matrix(kraus_1), 2 ** num_qubits)
        print(f"  {num_qubits}q direct SCS {direct:.8f} (dual {direct_info['dual_value']:.8f}), certificate at its rho "
              f"{certificate(kraus_0, kraus_1, direct_rho)[0]:.8f}, {direct_info['iterations']} iterations, {direct_info['seconds']:.1f} s")
        at_optimum, jamiolkowski = certificate(kraus_0, kraus_1, rho)
        print(f"  {num_qubits}q: SDP {value:.8f}  certificate {at_optimum:.8f} (gap {value - at_optimum:+.1e})  Jamiolkowski "
              f"{jamiolkowski:.8f}  ({info['status']}, {info['iterations']} iterations, {info['seconds']:.1f} s, peak {peak_memory_gigabytes():.2f} GB)",
              flush=True)


def stage_four_qubits():
    """Stage 3: one four-qubit gate, truth against estimate."""
    cache = np.load(REPORT_DIRECTORY / "cache" / "gauge_fixed_operators.npz")
    gate = 0                                                              # Rx QB1
    kraus_truth, kraus_estimate = cache["truth_kraus"][gate], cache["estimate_kraus"][gate]
    print(f"STAGE 3: Rx QB1, truth against estimate (Kraus ranks {kraus_truth.shape[0]}, {kraus_estimate.shape[0]})", flush=True)
    start = time.perf_counter()
    value, rho, info = diamond_distance_scs(choi_matrix(kraus_truth) - choi_matrix(kraus_estimate), 16)
    at_optimum, jamiolkowski = certificate(kraus_truth, kraus_estimate, rho)
    print(f"  SDP {value:.6e} (dual {info['dual_value']:.6e})  certificate {at_optimum:.6e} (gap {value - at_optimum:+.1e})  "
          f"Jamiolkowski {jamiolkowski:.6e}  ({info['status']}, {info['iterations']} iterations, {info['num_variables']} variables, "
          f"{info['num_rows']} rows; solve {info['seconds']:.0f} s, total {time.perf_counter() - start:.0f} s, peak {peak_memory_gigabytes():.2f} GB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--four-qubit", action="store_true")
    arguments = parser.parse_args()
    generator = np.random.default_rng(2026)
    if arguments.four_qubit:
        stage_four_qubits()
    else:
        stage_unitaries(generator)
        stage_scaling(generator)


if __name__ == "__main__":
    main()
