"""Objective, derivatives, and spectral accuracy metrics for risk parity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as sparse_linalg

from .problem import RiskParityProblem


@dataclass(frozen=True)
class SolutionMetrics:
    """Diagonal-congruence-invariant barrier optimality metrics.

    ``barrier_grad_norm`` is invariant under the coupled asset-unit
    transformation ``(x, Sigma, b) -> (C*x, C^-1*Sigma*C^-1, b)`` for any
    positive diagonal C. It is not invariant under scaling x alone.
    """

    objective: float
    grad_norm_2: float
    grad_norm_inf: float
    rel_grad_norm: float
    barrier_grad_norm: float
    rc_max_err: float
    rc_rel_max_err: float
    rc_l1_err: float
    min_x: float


@dataclass(frozen=True)
class SpectralBoundResult:
    """Exact and bounded spectra of the preconditioned Hessian."""

    mu_min: float
    mu_max: float
    rho_lambda: float
    kappa_exact: float
    kappa_tight_bound: float
    kappa_norm_bound: float


@dataclass(frozen=True)
class LinearSystemErrors:
    """Distinguishes normwise backward stability from forward relative error."""

    rel_residual: float
    norm_backward_err: float
    rel_forward_err: float


def linear_system_errors(
    A_dense: np.ndarray,
    dx: np.ndarray,
    rhs: np.ndarray,
    dx_ref: Optional[np.ndarray] = None,
) -> LinearSystemErrors:
    """Compute relative residual, normwise backward error, and forward error."""
    matrix = np.asarray(A_dense, dtype=np.float64)
    solution = np.asarray(dx, dtype=np.float64)
    right_hand_side = np.asarray(rhs, dtype=np.float64)
    residual_norm = float(
        np.linalg.norm(matrix @ solution - right_hand_side, ord=2)
    )
    rhs_norm = max(float(np.linalg.norm(right_hand_side, ord=2)), 1e-300)
    solution_norm = float(np.linalg.norm(solution, ord=2))
    matrix_norm = float(np.linalg.norm(matrix, ord=2))
    backward_denominator = max(
        matrix_norm * solution_norm + rhs_norm,
        1e-300,
    )

    forward_error = float("nan")
    if dx_ref is not None:
        reference = np.asarray(dx_ref, dtype=np.float64)
        reference_norm = max(float(np.linalg.norm(reference, ord=2)), 1e-300)
        forward_error = (
            float(np.linalg.norm(solution - reference, ord=2)) / reference_norm
        )

    return LinearSystemErrors(
        rel_residual=residual_norm / rhs_norm,
        norm_backward_err=residual_norm / backward_denominator,
        rel_forward_err=forward_error,
    )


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
    if np.any(values <= 0.0) or np.any(~np.isfinite(values)):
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
    total = float(np.sum(values))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("sum(x) must be finite and positive.")
    return values / total


def x_from_weights(prob: RiskParityProblem, w: np.ndarray) -> np.ndarray:
    """Map positive simplex weights to Spinu coordinates with unit variance."""
    weights = _positive_x(w, prob.n)
    weights = weights / np.sum(weights)
    quadratic = float(np.dot(weights, prob.cov.matvec(weights)))
    if not np.isfinite(quadratic) or quadratic <= 0.0:
        raise ValueError("portfolio variance must be finite and positive.")
    return weights / np.sqrt(quadratic)


def risk_contributions(prob: RiskParityProblem, w: np.ndarray) -> np.ndarray:
    """Compute relative contributions ``w_i*(Sigma*w)_i/(w.T*Sigma*w)``."""
    weights = _positive_x(w, prob.n)
    sigma_w = prob.cov.matvec(weights)
    total_variance = float(np.dot(weights, sigma_w))
    if not np.isfinite(total_variance) or total_variance <= 0.0:
        raise ValueError("portfolio variance must be finite and positive.")
    return (weights * sigma_w) / total_variance


def evaluate_solution(prob: RiskParityProblem, x: np.ndarray) -> SolutionMetrics:
    """Compute gradient, barrier-scaled, and risk-contribution residual metrics."""
    values = _positive_x(x, prob.n)
    sigma_x = prob.cov.matvec(values)
    value = objective(prob, values, sigma_x=sigma_x)
    grad = sigma_x - prob.b / values
    grad_norm_2 = float(np.linalg.norm(grad, ord=2))
    grad_norm_inf = float(np.linalg.norm(grad, ord=np.inf))
    gradient_scale = max(1.0, float(np.linalg.norm(prob.b / values, ord=2)))
    complementarity_residual = values * sigma_x - prob.b
    barrier_norm = float(
        np.linalg.norm(complementarity_residual / np.sqrt(prob.b), ord=2)
    )

    contributions = risk_contributions(prob, values)
    difference = np.abs(contributions - prob.b)
    return SolutionMetrics(
        objective=value,
        grad_norm_2=grad_norm_2,
        grad_norm_inf=grad_norm_inf,
        rel_grad_norm=grad_norm_2 / gradient_scale,
        barrier_grad_norm=barrier_norm,
        rc_max_err=float(np.max(difference)),
        rc_rel_max_err=float(np.max(difference / prob.b)),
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


def _condition_number(eigenvalues: np.ndarray) -> float:
    if eigenvalues[0] <= 0.0:
        return float("inf")
    return float(eigenvalues[-1] / eigenvalues[0])


def spectral_bound_analysis(
    prob: RiskParityProblem,
    x: np.ndarray,
    method: str = "auto",
) -> SpectralBoundResult:
    """Analyze preconditioned Hessian spectra and one-sided Rayleigh bounds.

    For ``M = Lambda + U U.T`` and ``H = M + E``, let ``mu_min`` and
    ``mu_max`` be the extreme eigenvalues of
    ``Lambda^-1/2 E Lambda^-1/2``. Since ``M >= Lambda``, the eigenvalues of
    ``M^-1/2 H M^-1/2`` lie between
    ``1 + min(0, mu_min)`` and ``1 + max(0, mu_max)``. ``method="lanczos"``
    uses matrix-free extremal eigenvalue calculations; ``"auto"`` selects it
    above 400 assets. The tight bound is attained exactly when both extremal
    residual modes lie in ``ker(U.T Lambda^-1/2)`` for positive and negative
    endpoints, with dimension n >= k + 2.
    """
    values = _positive_x(x, prob.n)
    if method not in {"auto", "dense", "lanczos"}:
        raise ValueError("method must be 'auto', 'dense', or 'lanczos'.")
    if prob.cov.E is None:
        return SpectralBoundResult(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)

    n = prob.n
    use_dense = method == "dense" or (method == "auto" and n <= 400)
    if method == "lanczos" and n <= 2:
        use_dense = True

    diagonal = prob.cov.d + prob.b / (values * values)
    inv_sqrt_diagonal = 1.0 / np.sqrt(diagonal)
    residual_operator = prob.cov.E

    if use_dense:
        residual = (
            residual_operator.toarray()
            if sparse.issparse(residual_operator)
            else np.asarray(residual_operator)
        )
        scaled_residual = (
            inv_sqrt_diagonal[:, None]
            * residual
            * inv_sqrt_diagonal[None, :]
        )
        scaled_residual = 0.5 * (scaled_residual + scaled_residual.T)
        residual_eigenvalues = linalg.eigvalsh(scaled_residual)
        mu_min = float(residual_eigenvalues[0])
        mu_max = float(residual_eigenvalues[-1])

        preconditioner = np.diag(diagonal)
        if prob.k:
            preconditioner += prob.cov.U @ prob.cov.U.T
        cholesky = linalg.cholesky(preconditioner, lower=True)
        hessian = preconditioner + residual
        left_solved = linalg.solve_triangular(cholesky, hessian, lower=True)
        preconditioned = linalg.solve_triangular(
            cholesky, left_solved.T, lower=True
        )
        preconditioned = 0.5 * (preconditioned + preconditioned.T)
        hessian_eigenvalues = linalg.eigvalsh(preconditioned)
        kappa_exact = _condition_number(hessian_eigenvalues)
    else:
        def scaled_residual_matvec(vector: np.ndarray) -> np.ndarray:
            return inv_sqrt_diagonal * (
                residual_operator @ (inv_sqrt_diagonal * vector)
            )

        scaled_operator = sparse_linalg.LinearOperator(
            (n, n), matvec=scaled_residual_matvec, dtype=np.float64
        )
        mu_max = float(
            sparse_linalg.eigsh(
                scaled_operator,
                k=1,
                which="LA",
                return_eigenvectors=False,
                v0=np.full(n, 1.0 / np.sqrt(n)),
            )[0]
        )
        mu_min = float(
            sparse_linalg.eigsh(
                scaled_operator,
                k=1,
                which="SA",
                return_eigenvectors=False,
                v0=np.arange(1, n + 1, dtype=np.float64) / np.linalg.norm(
                    np.arange(1, n + 1, dtype=np.float64)
                ),
            )[0]
        )

        factors = prob.cov.U
        inverse_diagonal = 1.0 / diagonal
        if prob.k:
            small_matrix = np.eye(prob.k) + factors.T @ (
                inverse_diagonal[:, None] * factors
            )
            small_cholesky = linalg.cho_factor(small_matrix, lower=True)

            def solve_preconditioner(vector: np.ndarray) -> np.ndarray:
                scaled = inverse_diagonal * vector
                correction = linalg.cho_solve(
                    small_cholesky, factors.T @ scaled
                )
                return scaled - inverse_diagonal * (factors @ correction)
        else:

            def solve_preconditioner(vector: np.ndarray) -> np.ndarray:
                return inverse_diagonal * vector

        def hessian_matvec(vector: np.ndarray) -> np.ndarray:
            result = diagonal * vector
            if prob.k:
                result += factors @ (factors.T @ vector)
            result += residual_operator @ vector
            return result

        def preconditioner_matvec(vector: np.ndarray) -> np.ndarray:
            result = diagonal * vector
            if prob.k:
                result += factors @ (factors.T @ vector)
            return result

        hessian_operator = sparse_linalg.LinearOperator(
            (n, n), matvec=hessian_matvec, dtype=np.float64
        )
        preconditioner_operator = sparse_linalg.LinearOperator(
            (n, n), matvec=preconditioner_matvec, dtype=np.float64
        )
        inverse_preconditioner_operator = sparse_linalg.LinearOperator(
            (n, n), matvec=solve_preconditioner, dtype=np.float64
        )
        largest = sparse_linalg.eigsh(
            hessian_operator,
            k=1,
            M=preconditioner_operator,
            Minv=inverse_preconditioner_operator,
            which="LA",
            return_eigenvectors=False,
        )
        smallest = sparse_linalg.eigsh(
            hessian_operator,
            k=1,
            M=preconditioner_operator,
            Minv=inverse_preconditioner_operator,
            which="SA",
            return_eigenvectors=False,
        )
        generalized_eigenvalues = np.array([smallest[0], largest[0]])
        kappa_exact = _condition_number(generalized_eigenvalues)

    rho = max(abs(mu_min), abs(mu_max))
    if mu_min <= -1.0:
        tight_bound = float("inf")
    else:
        tight_bound = (1.0 + max(0.0, mu_max)) / (
            1.0 + min(0.0, mu_min)
        )

    if mu_min >= 0.0:
        norm_bound = 1.0 + rho
    elif rho < 1.0:
        norm_bound = (1.0 + rho) / (1.0 - rho)
    else:
        norm_bound = float("inf")

    return SpectralBoundResult(
        mu_min=mu_min,
        mu_max=mu_max,
        rho_lambda=rho,
        kappa_exact=kappa_exact,
        kappa_tight_bound=tight_bound,
        kappa_norm_bound=norm_bound,
    )


def spectral_bound_rho(
    prob: RiskParityProblem,
    x: np.ndarray,
) -> tuple[float, float, float]:
    """Backward-compatible tuple wrapper for the original spectral metric."""
    result = spectral_bound_analysis(prob, x)
    return result.rho_lambda, result.kappa_exact, result.kappa_norm_bound
