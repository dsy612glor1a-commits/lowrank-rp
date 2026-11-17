"""Dense Cholesky Newton baseline for risk parity."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
from scipy import linalg

from ..metrics import evaluate_solution, initial_guess, objective
from ..problem import RiskParityProblem
from .base import (
    SolverResult,
    barrier_residual_norm,
    build_result,
    positivity_armijo_linesearch,
    solver_converged,
)


def solve_dense_newton(
    prob: RiskParityProblem,
    tol: float = 1e-10,
    max_iter: int = 100,
    x0: Optional[np.ndarray] = None,
) -> SolverResult:
    """Solve with O(n^3) dense Hessian Cholesky factorizations."""
    if tol <= 0.0 or max_iter < 0:
        raise ValueError("tol must be positive and max_iter must be non-negative.")
    started = time.perf_counter()
    covariance = prob.cov.to_dense()
    x = initial_guess(prob) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
    if x.shape != (prob.n,) or np.any(~np.isfinite(x)) or np.any(x <= 0.0):
        raise ValueError("x0 must be finite, positive, and have shape (n,).")

    sigma_x = covariance @ x
    f_x = objective(prob, x, sigma_x=sigma_x)
    history: list[float] = []
    converged = False
    diagonal_indices = np.diag_indices(prob.n)

    iterations = 0
    for iterations in range(max_iter + 1):
        residual_norm = barrier_residual_norm(prob, x, sigma_x)
        history.append(residual_norm)
        if residual_norm <= tol:
            sigma_x = covariance @ x
            residual_norm = barrier_residual_norm(prob, x, sigma_x)
            history[-1] = residual_norm
            f_x = objective(prob, x, sigma_x=sigma_x)
        if solver_converged(prob, x, sigma_x, tol):
            converged = True
            break
        if iterations == max_iter:
            break

        gradient = sigma_x - prob.b / x
        hessian = covariance.copy()
        hessian[diagonal_indices] += prob.b / (x * x)
        try:
            factor = linalg.cho_factor(
                hessian, lower=True, check_finite=False
            )
            direction = linalg.cho_solve(factor, -gradient, check_finite=False)
        except linalg.LinAlgError:
            direction = linalg.solve(
                hessian, -gradient, assume_a="pos", check_finite=False
            )

        sigma_direction = covariance @ direction
        x, sigma_x, f_x, _ = positivity_armijo_linesearch(
            prob,
            x,
            f_x,
            gradient,
            sigma_x,
            direction,
            sigma_direction,
        )

    elapsed = time.perf_counter() - started
    metrics = evaluate_solution(prob, x)
    return build_result(
        solver_name="dense_newton",
        prob=prob,
        x=x,
        converged=converged,
        iterations=iterations,
        wall_time_sec=elapsed,
        metrics=metrics,
        barrier_history=history,
    )
