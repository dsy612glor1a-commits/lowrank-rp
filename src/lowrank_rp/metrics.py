"""Objective, derivatives, and accuracy metrics for risk-parity problems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import sparse

from .problem import RiskParityProblem


@dataclass(frozen=True)
class SolutionMetrics:
    """Optimality and risk-contribution accuracy metrics for a candidate."""

    objective: float
    grad_norm_2: float
    grad_norm_inf: float
    rel_grad_norm: float
    rc_max_err: float
    rc_l1_err: float
    min_x: float


def _positive_x(x: np.ndarray, n: int) -> np.ndarray:
    values = np.asarray(x, dtype=np.float64)
    if values.shape != (n,):
        raise ValueError(f"x must have shape ({n},), got {values.shape}.")
    if np.any(~np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("x must contain finite, strictly positive values.")
    return values


def objective(
    prob: RiskParityProblem,
    x: np.ndarray,
    sigma_x: Optional[np.ndarray] = None,
) -> float:
    """Evaluate ``0.5*x.T*Sigma*x - sum_i b_i*log(x_i)``."""
    values = np.asarray(x, dtype=np.float64)
    if values.shape != (prob.n,):
        raise ValueError(f"x must have shape ({prob.n},), got {values.shape}.")
    if np.any(values <= 0.0):
        return float("inf")
    if np.any(~np.isfinite(values)):
        return float("inf")
    product = prob.cov.matvec(values) if sigma_x is None else np.asarray(sigma_x)
    if product.shape != (prob.n,):
        raise ValueError(f"sigma_x must have shape ({prob.n},), got {product.shape}.")
    return float(0.5 * np.dot(values, product) - np.dot(prob.b, np.log(values)))


def gradient(
    prob: RiskParityProblem,
    x: np.ndarray,
    sigma_x: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Evaluate the analytical gradient ``Sigma*x - b/x``."""
    values = _positive_x(x, prob.n)
    product = prob.cov.matvec(values) if sigma_x is None else np.asarray(sigma_x)
    if product.shape != (prob.n,):
        raise ValueError(f"sigma_x must have shape ({prob.n},), got {product.shape}.")
    return product - prob.b / values


def weights_from_x(x: np.ndarray) -> np.ndarray:
    """Normalize positive optimization variables onto the unit simplex."""
    values = np.asarray(x, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("x must be a non-empty one-dimensional array.")
    if np.any(~np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("x must contain finite, strictly positive values.")
    return values / np.sum(values)


def risk_contributions(prob: RiskParityProblem, w: np.ndarray) -> np.ndarray:
    """Compute relative risk contributions ``w_i*(Sigma*w)_i/(w.T*Sigma*w)``."""
    weights = _positive_x(w, prob.n)
    sigma_w = prob.cov.matvec(weights)
    total_variance = float(np.dot(weights, sigma_w))
    if not np.isfinite(total_variance) or total_variance <= 0.0:
        raise ValueError("portfolio variance must be finite and positive.")
    return (weights * sigma_w) / total_variance


def evaluate_solution(prob: RiskParityProblem, x: np.ndarray) -> SolutionMetrics:
    """Compute objective, gradient norms, and risk-contribution errors."""
    values = _positive_x(x, prob.n)
    sigma_x = prob.cov.matvec(values)
    value = objective(prob, values, sigma_x=sigma_x)
    grad = gradient(prob, values, sigma_x=sigma_x)
    grad_norm_2 = float(np.linalg.norm(grad, ord=2))
    grad_norm_inf = float(np.linalg.norm(grad, ord=np.inf))
    denominator = max(1.0, float(np.linalg.norm(prob.b / values, ord=2)))
    contributions = risk_contributions(prob, weights_from_x(values))
    difference = np.abs(contributions - prob.b)
    return SolutionMetrics(
        objective=value,
        grad_norm_2=grad_norm_2,
        grad_norm_inf=grad_norm_inf,
        rel_grad_norm=grad_norm_2 / denominator,
        rc_max_err=float(np.max(difference)),
        rc_l1_err=float(np.sum(difference)),
        min_x=float(np.min(values)),
    )


def initial_guess(prob: RiskParityProblem) -> np.ndarray:
    """Construct positive ``x0`` scaled so ``x0.T*Sigma*x0 == 1``."""
    diagonal = prob.cov.diag()
    if np.any(diagonal <= 0.0):
        raise ValueError("covariance diagonal must be positive.")
    x0 = np.sqrt(prob.b / np.maximum(diagonal, 1e-15))
    quadratic = float(np.dot(x0, prob.cov.matvec(x0)))
    if not np.isfinite(quadratic) or quadratic <= 0.0:
        raise ValueError("initial guess has a non-positive covariance quadratic form.")
    return x0 / np.sqrt(quadratic)


def spectral_bound_rho(
    prob: RiskParityProblem,
    x: np.ndarray,
) -> tuple[float, float, float]:
    """Return residual spectral radius, exact preconditioned condition, and bound.

    The residual radius is ``||Lambda^-1/2 E Lambda^-1/2||_2``, where
    ``Lambda = diag(d + b/x**2)``. The exact condition number and bound are
    intended for small and medium problem sizes because they use dense spectra.
    """
    values = _positive_x(x, prob.n)
    if prob.cov.E is None:
        return (0.0, 1.0, 1.0)

    diagonal = prob.cov.d + prob.b / (values * values)
    inv_sqrt = 1.0 / np.sqrt(diagonal)
    residual = (
        prob.cov.E.toarray()
        if sparse.issparse(prob.cov.E)
        else np.asarray(prob.cov.E)
    )
    scaled = (inv_sqrt[:, None] * residual) * inv_sqrt[None, :]
    scaled = 0.5 * (scaled + scaled.T)
    residual_eigenvalues = np.linalg.eigvalsh(scaled)
    rho = float(np.max(np.abs(residual_eigenvalues)))

    preconditioner = np.diag(diagonal)
    if prob.cov.k:
        preconditioner += prob.cov.U @ prob.cov.U.T
    cholesky = np.linalg.cholesky(preconditioner)
    hessian = preconditioner + residual
    left_solved = np.linalg.solve(cholesky, hessian)
    preconditioned = np.linalg.solve(cholesky, left_solved.T)
    preconditioned = 0.5 * (preconditioned + preconditioned.T)
    eigenvalues = np.linalg.eigvalsh(preconditioned)
    if eigenvalues[0] <= 0.0:
        condition = float("inf")
    else:
        condition = float(eigenvalues[-1] / eigenvalues[0])

    if residual_eigenvalues[0] >= -1e-12:
        bound = 1.0 + rho
    elif rho < 1.0:
        bound = (1.0 + rho) / (1.0 - rho)
    else:
        bound = float("inf")
    return rho, condition, bound
