"""Shared solver results and positivity-preserving line search."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..metrics import SolutionMetrics, weights_from_x
from ..problem import RiskParityProblem


@dataclass(frozen=True)
class SolverResult:
    """Standardized output across risk-parity solvers."""

    solver_name: str
    x: np.ndarray
    w: np.ndarray
    converged: bool
    iterations: int
    wall_time_sec: float
    metrics: SolutionMetrics
    barrier_norm_history: list[float] = field(default_factory=list)
    pcg_iters_total: int = 0
    pcg_iters_history: list[int] = field(default_factory=list)


def _log1p_minus_delta(delta: np.ndarray) -> np.ndarray:
    """Evaluate ``log1p(delta) - delta`` accurately near zero."""
    result = np.empty_like(delta)
    small = np.abs(delta) < 1e-4
    if np.any(small):
        z = delta[small]
        z2 = z * z
        result[small] = z2 * (
            -0.5 + z * (1.0 / 3.0 + z * (-0.25 + z * (0.2 - z / 6.0)))
        )
    large = ~small
    if np.any(large):
        z = delta[large]
        result[large] = np.log1p(z) - z
    return result


def barrier_residual_norm(
    prob: RiskParityProblem,
    x: np.ndarray,
    sigma_x: np.ndarray,
) -> float:
    """Return the coupled-diagonal-congruence-invariant complementarity norm.

    This norm is invariant under ``(x, Sigma, b) -> (C*x,
    C^-1*Sigma*C^-1, b)`` for positive diagonal C, but not under scaling x
    alone with Sigma fixed.
    """
    residual = x * sigma_x - prob.b
    return float(np.linalg.norm(residual / np.sqrt(prob.b), ord=2))


def solver_converged(
    prob: RiskParityProblem,
    x: np.ndarray,
    sigma_x: np.ndarray,
    tol: float,
) -> bool:
    """Require both scaled stationarity and relative risk-budget accuracy."""
    if barrier_residual_norm(prob, x, sigma_x) > tol:
        return False
    total_variance = float(np.dot(x, sigma_x))
    if not np.isfinite(total_variance) or total_variance <= 0.0:
        return False
    rc = (x * sigma_x) / total_variance
    relative_error = float(np.max(np.abs(rc - prob.b) / prob.b))
    return relative_error <= max(10.0 * tol, 100.0 * np.finfo(float).eps)


def positivity_armijo_linesearch(
    prob: RiskParityProblem,
    x: np.ndarray,
    f_x: float,
    g_x: np.ndarray,
    sigma_x: np.ndarray,
    dx: np.ndarray,
    sigma_dx: np.ndarray,
    boundary_tau: float = 0.99,
    c1: float = 1e-4,
    beta: float = 0.5,
    max_ls: int = 50,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Backtrack using precomputed ``Sigma @ dx`` with cancellation-reduced terms.

    Near a strictly positive solution, ``dx/x`` is asymptotically zero, so
    the initial alpha is one and is accepted immediately. The Armijo constant
    c1 is below one half, matching unit-step acceptance conditions. Logarithmic
    remainder terms are cancellation-reduced, not claimed exact in float64.
    """
    slope = float(np.dot(g_x, dx))
    if not np.isfinite(slope) or slope >= 0.0:
        dx = -(x * x / prob.b) * g_x
        sigma_dx = prob.cov.matvec(dx)
        slope = float(np.dot(g_x, dx))
    if not np.isfinite(slope) or slope >= 0.0:
        raise np.linalg.LinAlgError("Unable to construct a finite descent direction.")

    negative = dx < 0.0
    if np.any(negative):
        boundary = float(np.min(-x[negative] / dx[negative]))
        alpha = min(1.0, boundary_tau * boundary)
    else:
        alpha = 1.0

    quadratic_dxdx = max(0.0, float(np.dot(dx, sigma_dx)))
    for _ in range(max_ls):
        candidate = x + alpha * dx
        if np.all(candidate > 0.0):
            relative_step = alpha * dx / x
            log_remainder = _log1p_minus_delta(relative_step)
            value_change = (
                alpha * slope
                + 0.5 * alpha * alpha * quadratic_dxdx
                - float(np.dot(prob.b, log_remainder))
            )
            if np.isfinite(value_change) and value_change <= c1 * alpha * slope:
                candidate_value = f_x + value_change
                return candidate, sigma_x + alpha * sigma_dx, candidate_value, alpha
        alpha *= beta

    raise RuntimeError(f"Armijo line search failed after {max_ls} backtracking steps.")


def build_result(
    solver_name: str,
    prob: RiskParityProblem,
    x: np.ndarray,
    converged: bool,
    iterations: int,
    wall_time_sec: float,
    metrics: SolutionMetrics,
    barrier_history: list[float],
    pcg_history: list[int] | None = None,
) -> SolverResult:
    pcg_history = [] if pcg_history is None else pcg_history
    return SolverResult(
        solver_name=solver_name,
        x=x,
        w=weights_from_x(x),
        converged=converged,
        iterations=iterations,
        wall_time_sec=wall_time_sec,
        metrics=metrics,
        barrier_norm_history=barrier_history,
        pcg_iters_total=int(sum(pcg_history)),
        pcg_iters_history=pcg_history,
    )
