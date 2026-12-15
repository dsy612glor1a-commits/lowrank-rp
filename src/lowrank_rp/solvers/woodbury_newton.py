"""Exact low-rank Newton solver with stable Woodbury factorizations."""

from __future__ import annotations

import time
from typing import Callable, Literal, Optional

import numpy as np
from scipy import linalg

from ..metrics import evaluate_solution, initial_guess
from ..problem import LowRankCovariance, RiskParityProblem
from .base import (
    SolverResult,
    barrier_residual_norm,
    build_result,
    positivity_armijo_linesearch,
    solver_converged,
)

WoodburyMethod = Literal["cholesky", "qr_svd"]


def _safe_inv_one_plus_sq(singular_values: np.ndarray) -> np.ndarray:
    """Compute ``1 / (1 + s**2)`` without overflowing for large s."""
    result = np.empty_like(singular_values)
    large = singular_values > 1.0
    if np.any(large):
        inverse = 1.0 / singular_values[large]
        inverse_squared = inverse * inverse
        result[large] = inverse_squared / (1.0 + inverse_squared)
    small = ~large
    if np.any(small):
        values = singular_values[small]
        result[small] = 1.0 / (1.0 + values * values)
    return result


def make_woodbury_solver(
    lam: np.ndarray,
    U: np.ndarray,
    method: WoodburyMethod = "cholesky",
    fallback_to_qr: bool = False,
) -> Callable[[np.ndarray], np.ndarray]:
    """Factor ``diag(lam) + U U.T`` once and return its solve operation.

    The QR-SVD method avoids explicitly forming ``I + U_tilde.T U_tilde`` and
    therefore avoids squaring ``kappa(U_tilde)`` before decomposition while
    retaining small normwise backward error. It does not guarantee small
    relative forward error for every right-hand side. It uses two-pass DGKS
    re-orthogonalization for the projected residual; the remaining projection
    subtraction retains standard floating-point orthogonalization error.
    """
    diagonal = np.asarray(lam, dtype=np.float64)
    factors = np.asarray(U, dtype=np.float64)
    if method not in {"cholesky", "qr_svd"}:
        raise ValueError(
            f"Unknown Woodbury method '{method}' "
            "(expected 'cholesky' or 'qr_svd')."
        )
    if diagonal.ndim != 1 or np.any(~np.isfinite(diagonal)) or np.any(diagonal <= 0):
        raise ValueError("lam must be a finite, strictly positive 1D array.")
    if factors.ndim != 2 or factors.shape[0] != diagonal.size:
        raise ValueError("U must be a finite 2D array with len(lam) rows.")
    if np.any(~np.isfinite(factors)):
        raise ValueError("U contains non-finite values.")

    rank = factors.shape[1]
    inverse_diagonal = 1.0 / diagonal
    if rank == 0:
        return lambda rhs: inverse_diagonal * rhs

    if method == "cholesky":
        inverse_diagonal_factors = inverse_diagonal[:, None] * factors
        capacitance = np.eye(rank) + factors.T @ inverse_diagonal_factors
        capacitance = 0.5 * (capacitance + capacitance.T)
        try:
            factor = linalg.cho_factor(
                capacitance, lower=True, check_finite=False
            )
        except linalg.LinAlgError:
            if fallback_to_qr:
                return make_woodbury_solver(
                    diagonal, factors, method="qr_svd", fallback_to_qr=False
                )
            raise

        def solve_cholesky(rhs: np.ndarray) -> np.ndarray:
            scaled_rhs = inverse_diagonal * rhs
            correction = linalg.cho_solve(
                factor, factors.T @ scaled_rhs, check_finite=False
            )
            return scaled_rhs - inverse_diagonal_factors @ correction

        return solve_cholesky

    inverse_sqrt_diagonal = 1.0 / np.sqrt(diagonal)
    scaled_factors = inverse_sqrt_diagonal[:, None] * factors
    q, r = linalg.qr(scaled_factors, mode="economic", check_finite=False)
    left, singular_values, _ = linalg.svd(
        r, full_matrices=False, check_finite=False
    )
    orthogonal_factors = q @ left
    shrink = _safe_inv_one_plus_sq(singular_values)

    def solve_qr_svd(rhs: np.ndarray) -> np.ndarray:
        scaled_rhs = inverse_sqrt_diagonal * rhs
        coeff_first = orthogonal_factors.T @ scaled_rhs
        perpendicular = scaled_rhs - orthogonal_factors @ coeff_first
        coeff_second = orthogonal_factors.T @ perpendicular
        perpendicular -= orthogonal_factors @ coeff_second
        coefficients = coeff_first + coeff_second
        scaled_solution = perpendicular + orthogonal_factors @ (
            shrink * coefficients
        )
        return inverse_sqrt_diagonal * scaled_solution

    return solve_qr_svd


def solve_woodbury_newton(
    prob: RiskParityProblem,
    method: WoodburyMethod = "cholesky",
    ignore_residual: bool = False,
    tol: float = 1e-10,
    max_iter: int = 100,
    x0: Optional[np.ndarray] = None,
) -> SolverResult:
    """Solve an exact low-rank model with O(n*k^2) Newton steps.

    Perturbations are rejected unless ``ignore_residual=True`` explicitly asks
    to solve the truncated model while still reporting metrics on ``prob``.
    """
    if prob.cov.has_residual and not ignore_residual:
        raise ValueError(
            "Exact Woodbury Newton requires E is None. "
            "Use solve_woodbury_pcg or set ignore_residual=True for a truncated approximation."
        )
    if tol <= 0.0 or max_iter < 0:
        raise ValueError("tol must be positive and max_iter must be non-negative.")

    started = time.perf_counter()
    work_prob = (
        RiskParityProblem(
            cov=LowRankCovariance(d=prob.cov.d, U=prob.cov.U),
            b=prob.b,
            name=f"{prob.name}_truncated",
        )
        if prob.cov.has_residual
        else prob
    )
    diagonal = work_prob.cov.d
    factors = work_prob.cov.U
    x = initial_guess(work_prob) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
    if x.shape != (prob.n,) or np.any(~np.isfinite(x)) or np.any(x <= 0.0):
        raise ValueError("x0 must be finite, positive, and have shape (n,).")

    sigma_x = work_prob.cov.matvec(x)
    value = 0.5 * float(np.dot(x, sigma_x)) - float(
        np.dot(work_prob.b, np.log(x))
    )
    history: list[float] = []
    converged = False
    iterations = 0
    for iterations in range(max_iter + 1):
        residual_norm = barrier_residual_norm(work_prob, x, sigma_x)
        history.append(residual_norm)
        if residual_norm <= tol:
            sigma_x = work_prob.cov.matvec(x)
            residual_norm = barrier_residual_norm(work_prob, x, sigma_x)
            history[-1] = residual_norm
            value = 0.5 * float(np.dot(x, sigma_x)) - float(
                np.dot(work_prob.b, np.log(x))
            )
        if solver_converged(work_prob, x, sigma_x, tol):
            converged = True
            break
        if iterations == max_iter:
            break

        gradient = sigma_x - work_prob.b / x
        lam = diagonal + work_prob.b / (x * x)
        solve_preconditioner = make_woodbury_solver(lam, factors, method=method)
        direction = solve_preconditioner(-gradient)
        sigma_direction = work_prob.cov.matvec(direction)
        x, sigma_x, value, _ = positivity_armijo_linesearch(
            work_prob,
            x,
            value,
            gradient,
            sigma_x,
            direction,
            sigma_direction,
        )

    elapsed = time.perf_counter() - started
    metrics = evaluate_solution(prob, x)
    solver_name = f"woodbury_newton_{method}"
    if ignore_residual and prob.cov.has_residual:
        solver_name += "_trunc"
    return build_result(
        solver_name=solver_name,
        prob=prob,
        x=x,
        converged=converged,
        iterations=iterations,
        wall_time_sec=elapsed,
        metrics=metrics,
        barrier_history=history,
    )
