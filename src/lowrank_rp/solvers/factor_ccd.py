"""Factor-cached coordinate descent and CCD/PCG hybrid solvers."""

from __future__ import annotations

import math
import time
from typing import Optional, cast

import numpy as np
from scipy import sparse

from ..metrics import evaluate_solution, initial_guess
from ..problem import RiskParityProblem
from .base import (
    SolverResult,
    barrier_residual_norm,
    build_result,
    solver_converged,
)
from .woodbury_newton import WoodburyMethod
from .woodbury_pcg import solve_woodbury_pcg

try:
    from numba import njit

    HAS_NUMBA = True
except ImportError:  # pragma: no cover - exercised when Numba is optional
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def decorator(function):
            return function

        return decorator


@njit(cache=True)
def _positive_coordinate_root(a: float, c: float, budget: float) -> float:
    discriminant = math.sqrt(c * c + 4.0 * a * budget)
    if c >= 0.0:
        return (2.0 * budget) / (c + discriminant)
    return (-c + discriminant) / (2.0 * a)


@njit(cache=True)
def _ccd_sweep_lowrank(
    x: np.ndarray,
    z: np.ndarray,
    U: np.ndarray,
    u_norm_sq: np.ndarray,
    diagonal: np.ndarray,
    budget: np.ndarray,
) -> None:
    """One O(n*k) Gauss-Seidel sweep for ``diag(d) + U U.T``."""
    n, rank = U.shape
    for i in range(n):
        factor_product = 0.0
        for j in range(rank):
            factor_product += U[i, j] * z[j]
        coefficient = factor_product - u_norm_sq[i] * x[i]
        new_value = _positive_coordinate_root(
            diagonal[i], coefficient, budget[i]
        )
        change = new_value - x[i]
        x[i] = new_value
        for j in range(rank):
            z[j] += change * U[i, j]


@njit(cache=True)
def _ccd_sweep_csr(
    x: np.ndarray,
    z: np.ndarray,
    U: np.ndarray,
    u_e_diagonal: np.ndarray,
    e_data: np.ndarray,
    e_indices: np.ndarray,
    e_indptr: np.ndarray,
    diagonal: np.ndarray,
    budget: np.ndarray,
) -> None:
    """Perform one sweep for a row-wise contiguous CSR residual.

    CSR row i is stored at ``e_data[e_indptr[i]:e_indptr[i+1]]``, so summing
    over n rows traverses exactly nnz(E) entries. Each update uses fresh
    Gauss-Seidel coordinates; no mutable Ex column scatter is needed.
    """
    n, rank = U.shape
    for i in range(n):
        factor_product = 0.0
        for j in range(rank):
            factor_product += U[i, j] * z[j]
        residual_product = 0.0
        for p in range(e_indptr[i], e_indptr[i + 1]):
            residual_product += e_data[p] * x[e_indices[p]]

        coefficient = factor_product + residual_product - u_e_diagonal[i] * x[i]
        new_value = _positive_coordinate_root(
            diagonal[i], coefficient, budget[i]
        )
        change = new_value - x[i]
        x[i] = new_value
        for j in range(rank):
            z[j] += change * U[i, j]


@njit(cache=True)
def _ccd_sweep_dense_e(
    x: np.ndarray,
    z: np.ndarray,
    U: np.ndarray,
    u_e_diagonal: np.ndarray,
    residual: np.ndarray,
    diagonal: np.ndarray,
    budget: np.ndarray,
) -> None:
    """One O(n^2 + n*k) sweep for a dense residual matrix."""
    n, rank = U.shape
    for i in range(n):
        factor_product = 0.0
        for j in range(rank):
            factor_product += U[i, j] * z[j]
        residual_product = 0.0
        for j in range(n):
            residual_product += residual[i, j] * x[j]

        coefficient = factor_product + residual_product - u_e_diagonal[i] * x[i]
        new_value = _positive_coordinate_root(
            diagonal[i], coefficient, budget[i]
        )
        change = new_value - x[i]
        x[i] = new_value
        for j in range(rank):
            z[j] += change * U[i, j]


_JIT_WARMED = False


def warmup_numba() -> None:
    """Compile all CCD kernels before a caller starts measuring elapsed time."""
    global _JIT_WARMED
    if _JIT_WARMED or not HAS_NUMBA:
        return
    x = np.ones(2, dtype=np.float64)
    z = np.ones(1, dtype=np.float64)
    factors = np.ones((2, 1), dtype=np.float64)
    factor_diagonal = np.ones(2, dtype=np.float64)
    u_e_diagonal = np.ones(2, dtype=np.float64)
    diagonal = np.full(2, 2.0, dtype=np.float64)
    budget = np.full(2, 0.5, dtype=np.float64)

    _ccd_sweep_lowrank(
        x.copy(), z.copy(), factors, factor_diagonal, diagonal, budget
    )
    empty_csr = sparse.csr_matrix((2, 2), dtype=np.float64)
    _ccd_sweep_csr(
        x.copy(),
        z.copy(),
        factors,
        u_e_diagonal,
        empty_csr.data.astype(np.float64),
        empty_csr.indices.astype(np.int32),
        empty_csr.indptr.astype(np.int32),
        diagonal,
        budget,
    )
    _ccd_sweep_dense_e(
        x.copy(),
        z.copy(),
        factors,
        u_e_diagonal,
        np.zeros((2, 2)),
        diagonal,
        budget,
    )
    _JIT_WARMED = True


def solve_factor_ccd(
    prob: RiskParityProblem,
    tol: float = 1e-10,
    max_sweeps: int = 5000,
    check_every: int = 5,
    x0: Optional[np.ndarray] = None,
) -> SolverResult:
    """Solve by cyclic coordinate descent with factor and residual caching."""
    if tol <= 0.0 or max_sweeps < 0 or check_every <= 0:
        raise ValueError("tol/check_every must be positive and max_sweeps non-negative.")
    warmup_numba()
    started = time.perf_counter()
    d = np.ascontiguousarray(prob.cov.d, dtype=np.float64)
    factors = np.ascontiguousarray(prob.cov.U, dtype=np.float64)
    residual = prob.cov.E
    diagonal = np.ascontiguousarray(prob.cov.diag(), dtype=np.float64)
    factor_diagonal = np.einsum("ij,ij->i", factors, factors)
    residual_sparse: Optional[sparse.csr_matrix] = None
    residual_dense: Optional[np.ndarray] = None
    if residual is None:
        u_e_diagonal = factor_diagonal
    elif sparse.issparse(residual):
        residual_sparse = sparse.csr_matrix(
            cast(sparse.spmatrix, residual), dtype=np.float64
        )
        u_e_diagonal = factor_diagonal + residual_sparse.diagonal()
    else:
        residual_dense = np.ascontiguousarray(
            cast(np.ndarray, residual), dtype=np.float64
        )
        u_e_diagonal = factor_diagonal + np.diag(residual_dense)
    u_e_diagonal = np.ascontiguousarray(u_e_diagonal, dtype=np.float64)
    budget = np.ascontiguousarray(prob.b, dtype=np.float64)
    x = (
        initial_guess(prob)
        if x0 is None
        else np.ascontiguousarray(x0, dtype=np.float64).copy()
    )
    if x.shape != (prob.n,) or np.any(~np.isfinite(x)) or np.any(x <= 0.0):
        raise ValueError("x0 must be finite, positive, and have shape (n,).")
    z = factors.T @ x

    if residual_sparse is not None:
        e_data = np.ascontiguousarray(residual_sparse.data, dtype=np.float64)
        e_indices = np.ascontiguousarray(residual_sparse.indices, dtype=np.int32)
        e_indptr = np.ascontiguousarray(residual_sparse.indptr, dtype=np.int32)

    def refresh_sigma_x() -> np.ndarray:
        if prob.k:
            np.matmul(factors.T, x, out=z)
        sigma = d * x
        if prob.k:
            sigma += factors @ z
        if residual_sparse is not None:
            sigma += residual_sparse @ x
        elif residual_dense is not None:
            sigma += residual_dense @ x
        return sigma

    sigma_x = refresh_sigma_x()
    history = [barrier_residual_norm(prob, x, sigma_x)]
    if solver_converged(prob, x, sigma_x, tol):
        return build_result(
            "factor_ccd",
            prob,
            x,
            True,
            0,
            time.perf_counter() - started,
            evaluate_solution(prob, x),
            history,
        )

    sweeps_done = 0
    converged = False
    while sweeps_done < max_sweeps:
        sweeps = min(check_every, max_sweeps - sweeps_done)
        for _ in range(sweeps):
            if residual is None:
                _ccd_sweep_lowrank(
                    x, z, factors, factor_diagonal, diagonal, budget
                )
            elif residual_sparse is not None:
                _ccd_sweep_csr(
                    x,
                    z,
                    factors,
                    u_e_diagonal,
                    e_data,
                    e_indices,
                    e_indptr,
                    diagonal,
                    budget,
                )
            else:
                assert residual_dense is not None
                _ccd_sweep_dense_e(
                    x,
                    z,
                    factors,
                    u_e_diagonal,
                    residual_dense,
                    diagonal,
                    budget,
                )
        sweeps_done += sweeps
        sigma_x = refresh_sigma_x()
        history.append(barrier_residual_norm(prob, x, sigma_x))
        if solver_converged(prob, x, sigma_x, tol):
            converged = True
            break

    elapsed = time.perf_counter() - started
    return build_result(
        solver_name="factor_ccd",
        prob=prob,
        x=x,
        converged=converged,
        iterations=sweeps_done,
        wall_time_sec=elapsed,
        metrics=evaluate_solution(prob, x),
        barrier_history=history,
    )


def solve_hybrid_pcg(
    prob: RiskParityProblem,
    ccd_sweeps: int = 4,
    precond_method: WoodburyMethod = "cholesky",
    tol: float = 1e-10,
    max_iter: int = 100,
) -> SolverResult:
    """Warm-start Newton-PCG with a short factor-cached CCD run."""
    if ccd_sweeps < 0:
        raise ValueError("ccd_sweeps must be non-negative.")
    warmup_numba()
    started = time.perf_counter()
    warm = solve_factor_ccd(
        prob,
        tol=tol,
        max_sweeps=ccd_sweeps,
        check_every=max(1, ccd_sweeps),
    )
    if warm.converged:
        return build_result(
            solver_name=f"hybrid_ccd{ccd_sweeps}_pcg",
            prob=prob,
            x=warm.x,
            converged=True,
            iterations=warm.iterations,
            wall_time_sec=time.perf_counter() - started,
            metrics=warm.metrics,
            barrier_history=warm.barrier_norm_history,
        )

    result = solve_woodbury_pcg(
        prob,
        precond_method=precond_method,
        tol=tol,
        max_iter=max_iter,
        x0=warm.x,
    )
    return SolverResult(
        solver_name=f"hybrid_ccd{ccd_sweeps}_pcg",
        x=result.x,
        w=result.w,
        converged=result.converged,
        iterations=warm.iterations + result.iterations,
        wall_time_sec=time.perf_counter() - started,
        metrics=result.metrics,
        barrier_norm_history=warm.barrier_norm_history[:-1]
        + result.barrier_norm_history,
        pcg_iters_total=result.pcg_iters_total,
        pcg_iters_history=result.pcg_iters_history,
    )
