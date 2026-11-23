"""Cross-validation with Palomar's optional package and a primal SLSQP oracle."""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

from lowrank_rp import (
    LowRankCovariance,
    RiskParityProblem,
    evaluate_solution,
    make_exact_low_rank,
    make_pca_truncated,
    make_sparse_block_perturbed,
    solve_dense_newton,
    solve_factor_ccd,
    solve_hybrid_pcg,
    solve_woodbury_newton,
    solve_woodbury_pcg,
    x_from_weights,
)


def _solve_primal_slsqp_oracle(
    covariance: np.ndarray, budget: np.ndarray
) -> np.ndarray:
    """Minimize risk-contribution error directly on the unit simplex."""
    n = covariance.shape[0]
    initial_weights = np.full(n, 1.0 / n, dtype=np.float64)

    def loss_and_gradient(weights: np.ndarray) -> tuple[float, np.ndarray]:
        sigma_w = covariance @ weights
        variance = float(weights @ sigma_w)
        contributions = (weights * sigma_w) / variance
        difference = contributions - budget
        jacobian = (
            np.diag(sigma_w) + weights[:, None] * covariance
        ) / variance - (
            2.0 * contributions[:, None] * sigma_w[None, :] / variance
        )
        loss = float(difference @ difference)
        gradient = 2.0 * jacobian.T @ difference
        return loss, gradient

    result = minimize(
        loss_and_gradient,
        initial_weights,
        method="SLSQP",
        jac=True,
        bounds=[(1e-12, 1.0)] * n,
        constraints=[
            {"type": "eq", "fun": lambda weights: float(np.sum(weights) - 1.0)}
        ],
        options={"ftol": 1e-15, "maxiter": 1000},
    )
    assert result.success, f"SLSQP oracle failed: {result.message}"
    weights = np.asarray(result.x, dtype=np.float64)
    return weights / np.sum(weights)


def _call_palomar_vanilla(module, covariance: np.ndarray, budget: np.ndarray) -> np.ndarray:
    """Call the optional package while tolerating C-extension signatures."""
    design = module.vanilla.design
    try:
        parameters = inspect.signature(design).parameters
    except (TypeError, ValueError):
        parameters = {}
    kwargs = {}
    if "tol" in parameters:
        kwargs["tol"] = 1e-12
    if "maxiter" in parameters:
        kwargs["maxiter"] = 5000
    weights = np.asarray(design(covariance, budget, **kwargs), dtype=np.float64)
    return weights / np.sum(weights)


def test_palomar_official_three_asset_fixture():
    covariance = np.array(
        [
            [1.0000, 0.0015, -0.0119],
            [0.0015, 1.0000, -0.0308],
            [-0.0119, -0.0308, 1.0000],
        ],
        dtype=np.float64,
    )
    budget = np.array([0.1594, 0.0126, 0.8280], dtype=np.float64)
    published_weights = np.array(
        [0.27986280, 0.08774909, 0.63238811], dtype=np.float64
    )
    diagonal = np.full(3, 0.5, dtype=np.float64)
    problem = RiskParityProblem(
        cov=LowRankCovariance(
            d=diagonal,
            U=np.zeros((3, 0), dtype=np.float64),
            E=covariance - np.diag(diagonal),
        ),
        b=budget,
        name="palomar_doc_3asset",
    )

    results = (
        solve_dense_newton(problem, tol=1e-13),
        solve_woodbury_pcg(problem, tol=1e-13),
        solve_factor_ccd(problem, tol=1e-13, max_sweeps=2000),
        solve_hybrid_pcg(problem, tol=1e-13),
    )
    for result in results:
        assert result.converged
        assert np.allclose(result.w, published_weights, atol=1e-7, rtol=1e-7)
        assert result.metrics.rc_max_err < 1e-13


@pytest.mark.parametrize(
    "problem",
    [
        make_exact_low_rank(n=25, k=4, seed=101, budget_mode="dirichlet"),
        make_sparse_block_perturbed(
            n=25, k=4, n_blocks=5, block_strength=0.6, seed=102
        ),
    ],
)
def test_crossval_against_independent_primal_slsqp(problem: RiskParityProblem):
    covariance = problem.cov.to_dense()
    slsqp_weights = _solve_primal_slsqp_oracle(covariance, problem.b)
    result = solve_woodbury_pcg(problem, tol=1e-12)

    assert result.converged
    assert np.allclose(result.w, slsqp_weights, atol=1e-6, rtol=1e-5)
    slsqp_metrics = evaluate_solution(
        problem, x_from_weights(problem, slsqp_weights)
    )
    assert result.metrics.rc_max_err <= slsqp_metrics.rc_max_err


@pytest.mark.parametrize(
    "problem",
    [
        make_exact_low_rank(n=80, k=6, seed=201, budget_mode="equal"),
        make_exact_low_rank(n=80, k=6, seed=202, budget_mode="dirichlet"),
        make_sparse_block_perturbed(
            n=80,
            k=5,
            n_blocks=8,
            block_strength=0.75,
            mode="heterogeneous",
            seed=203,
        ),
        make_pca_truncated(
            n=80, k_approx=5, k_true=25, tail_ratio=0.45, seed=204
        ),
    ],
)
def test_live_palomar_vanilla_design_parity(problem: RiskParityProblem):
    module = pytest.importorskip(
        "riskparityportfolio",
        reason="Install optional dependency with pip install -e '.[palomar]'",
    )
    covariance = problem.cov.to_dense()
    reference_weights = _call_palomar_vanilla(module, covariance, problem.b)
    reference_metrics = evaluate_solution(
        problem, x_from_weights(problem, reference_weights)
    )

    pcg = solve_woodbury_pcg(problem, tol=1e-12)
    ccd = solve_factor_ccd(problem, tol=1e-12, max_sweeps=6000)
    assert pcg.converged and ccd.converged
    assert np.allclose(pcg.w, reference_weights, atol=1e-7, rtol=1e-6)
    assert np.allclose(ccd.w, reference_weights, atol=1e-7, rtol=1e-6)
    assert np.isclose(
        pcg.metrics.objective,
        reference_metrics.objective,
        rtol=1e-12,
        atol=1e-12,
    )

    if not problem.cov.has_residual:
        woodbury = solve_woodbury_newton(
            problem, method="qr_svd", tol=1e-12
        )
        assert np.allclose(woodbury.w, reference_weights, atol=1e-7, rtol=1e-6)


def test_live_palomar_sca_portfolio_parity():
    module = pytest.importorskip(
        "riskparityportfolio",
        reason="Install optional dependency with pip install -e '.[palomar]'",
    )
    if not hasattr(module, "RiskParityPortfolio"):
        pytest.skip(
            "Installed riskparityportfolio version does not expose RiskParityPortfolio"
        )

    problem = make_sparse_block_perturbed(
        n=30, k=4, n_blocks=5, block_strength=0.5, seed=301
    )
    covariance = problem.cov.to_dense()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        portfolio = module.RiskParityPortfolio(
            covariance=covariance, budget=problem.b
        )
        portfolio.design()
        reference_weights = np.asarray(portfolio.weights, dtype=np.float64)
        reference_weights /= np.sum(reference_weights)

    result = solve_woodbury_pcg(problem, tol=1e-12)
    assert result.converged
    assert np.allclose(
        result.w, reference_weights, atol=5e-4, rtol=5e-4
    )
