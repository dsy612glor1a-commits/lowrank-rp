"""Woodbury-preconditioned inexact Newton-PCG solver."""

from __future__ import annotations

import time
from typing import Literal, Optional

import numpy as np

from ..metrics import evaluate_solution, initial_guess, objective
from ..problem import RiskParityProblem
from .base import (
    SolverResult,
    barrier_residual_norm,
    build_result,
    positivity_armijo_linesearch,
    solver_converged,
)
from .woodbury_newton import WoodburyMethod, make_woodbury_solver

ForcingSchedule = Literal["eisenstat_walker", "fixed"]


def _pcg_newton_step(
    lam: np.ndarray,
    U: np.ndarray,
    E,
    rhs: np.ndarray,
    solve_preconditioner,
    rel_tol: float,
    max_pcg_iter: int,
) -> tuple[np.ndarray, int]:
    """Solve ``(diag(lam) + U U.T + E) dx = rhs`` with PCG."""
    if not 0.0 < rel_tol < 1.0:
        raise ValueError("rel_tol must be between zero and one.")
    if max_pcg_iter <= 0:
        raise ValueError("max_pcg_iter must be positive.")
    rhs_norm = float(np.linalg.norm(rhs))
    if rhs_norm == 0.0:
        return np.zeros_like(rhs), 0
    if E is None:
        return solve_preconditioner(rhs), 1

    def hessian_matvec(vector: np.ndarray) -> np.ndarray:
        result = lam * vector
        if U.shape[1]:
            result += U @ (U.T @ vector)
        result += E @ vector
        return result

    solution = np.zeros_like(rhs)
    residual = rhs.copy()
    preconditioned = solve_preconditioner(residual)
    direction = preconditioned.copy()
    residual_preconditioned = float(np.dot(residual, preconditioned))
    if residual_preconditioned <= 0.0:
        raise np.linalg.LinAlgError("PCG preconditioner is not positive definite.")
    target = rel_tol * rhs_norm

    for iteration in range(1, max_pcg_iter + 1):
        hessian_direction = hessian_matvec(direction)
        curvature = float(np.dot(direction, hessian_direction))
        if not np.isfinite(curvature) or curvature <= 0.0:
            raise np.linalg.LinAlgError("PCG encountered non-positive curvature.")
        alpha = residual_preconditioned / curvature
        solution += alpha * direction
        residual -= alpha * hessian_direction
        if float(np.linalg.norm(residual)) <= target:
            return solution, iteration

        next_preconditioned = solve_preconditioner(residual)
        next_rz = float(np.dot(residual, next_preconditioned))
        if not np.isfinite(next_rz) or next_rz <= 0.0:
            raise np.linalg.LinAlgError("PCG lost positive definiteness.")
        beta = next_rz / residual_preconditioned
        direction = next_preconditioned + beta * direction
        preconditioned = next_preconditioned
        residual_preconditioned = next_rz

    return solution, max_pcg_iter


def solve_woodbury_pcg(
    prob: RiskParityProblem,
    precond_method: WoodburyMethod = "cholesky",
    forcing: ForcingSchedule = "eisenstat_walker",
    fixed_pcg_tol: float = 1e-11,
    eta_max: float = 0.1,
    max_pcg_iter: int = 200,
    tol: float = 1e-10,
    max_iter: int = 100,
    x0: Optional[np.ndarray] = None,
) -> SolverResult:
    """Solve risk parity using inexact Newton directions from preconditioned CG."""
    if forcing not in {"eisenstat_walker", "fixed"}:
        raise ValueError(f"Unknown forcing schedule '{forcing}'.")
    if tol <= 0.0 or max_iter < 0:
        raise ValueError("tol must be positive and max_iter must be non-negative.")
    if not 0.0 < eta_max < 1.0:
        raise ValueError("eta_max must be between zero and one.")
    if not 0.0 < fixed_pcg_tol < 1.0:
        raise ValueError("fixed_pcg_tol must be between zero and one.")

    started = time.perf_counter()
    diagonal = prob.cov.d
    factors = prob.cov.U
    residual_matrix = prob.cov.E
    x = initial_guess(prob) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
    if x.shape != (prob.n,) or np.any(~np.isfinite(x)) or np.any(x <= 0.0):
        raise ValueError("x0 must be finite, positive, and have shape (n,).")

    sigma_x = prob.cov.matvec(x)
    value = objective(prob, x, sigma_x=sigma_x)
    barrier_history: list[float] = []
    pcg_history: list[int] = []
    converged = False
    iterations = 0

    for iterations in range(max_iter + 1):
        residual_norm = barrier_residual_norm(prob, x, sigma_x)
        barrier_history.append(residual_norm)
        if residual_norm <= tol:
            sigma_x = prob.cov.matvec(x)
            residual_norm = barrier_residual_norm(prob, x, sigma_x)
            barrier_history[-1] = residual_norm
            value = objective(prob, x, sigma_x=sigma_x)
        if solver_converged(prob, x, sigma_x, tol):
            converged = True
            break
        if iterations == max_iter:
            break

        gradient = sigma_x - prob.b / x
        lam = diagonal + prob.b / (x * x)
        solve_preconditioner = make_woodbury_solver(
            lam, factors, method=precond_method
        )
        if forcing == "eisenstat_walker":
            eta = min(eta_max, max(1e-12, 0.5 * residual_norm))
        else:
            eta = fixed_pcg_tol

        direction, pcg_steps = _pcg_newton_step(
            lam=lam,
            U=factors,
            E=residual_matrix,
            rhs=-gradient,
            solve_preconditioner=solve_preconditioner,
            rel_tol=eta,
            max_pcg_iter=max_pcg_iter,
        )
        pcg_history.append(pcg_steps)
        sigma_direction = prob.cov.matvec(direction)
        x, sigma_x, value, _ = positivity_armijo_linesearch(
            prob,
            x,
            value,
            gradient,
            sigma_x,
            direction,
            sigma_direction,
        )

    elapsed = time.perf_counter() - started
    metrics = evaluate_solution(prob, x)
    return build_result(
        solver_name=f"woodbury_pcg_{precond_method}_{forcing}",
        prob=prob,
        x=x,
        converged=converged,
        iterations=iterations,
        wall_time_sec=elapsed,
        metrics=metrics,
        barrier_history=barrier_history,
        pcg_history=pcg_history,
    )
