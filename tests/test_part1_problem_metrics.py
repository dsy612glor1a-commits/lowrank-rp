import numpy as np
import pytest
from scipy import sparse

from lowrank_rp import (
    evaluate_solution,
    gradient,
    initial_guess,
    make_exact_low_rank,
    make_ill_conditioned,
    make_pca_truncated,
    make_sparse_block_perturbed,
    objective,
    spectral_bound_rho,
)


@pytest.mark.parametrize(
    "problem",
    [
        make_exact_low_rank(n=80, k=5, seed=1),
        make_sparse_block_perturbed(
            n=80, k=5, n_blocks=8, block_strength=0.3, seed=2
        ),
        make_pca_truncated(n=80, k_approx=5, k_true=25, seed=3),
        make_ill_conditioned(
            n=60, k=4, cond_u=1e5, budget_ratio=1e4, seed=4
        ),
    ],
)
def test_covariance_structure_and_positive_definiteness(problem):
    rng = np.random.default_rng(123)
    vector = rng.standard_normal(problem.n)
    covariance = problem.cov.to_dense()

    assert np.allclose(covariance, covariance.T, atol=1e-14)
    assert np.min(np.linalg.eigvalsh(covariance)) > 0.0
    assert np.allclose(problem.cov.matvec(vector), covariance @ vector,
                       rtol=1e-12, atol=1e-12)
    assert np.allclose(problem.cov.diag(), np.diag(covariance),
                       rtol=1e-12, atol=1e-12)

    x0 = initial_guess(problem)
    assert np.all(x0 > 0.0)
    assert np.isclose(x0 @ problem.cov.matvec(x0), 1.0, rtol=1e-12)


def test_sparse_block_residual_is_sparse():
    problem = make_sparse_block_perturbed(
        n=100, k=5, n_blocks=10, block_strength=0.35
    )
    assert sparse.issparse(problem.cov.E)
    assert problem.cov.E.nnz == 10 * (10 * 9)


def test_gradient_matches_finite_differences():
    problem = make_sparse_block_perturbed(
        n=40, k=4, n_blocks=5, block_strength=0.3, seed=7
    )
    x = initial_guess(problem) * 1.15
    analytic = gradient(problem, x)

    epsilon = 1e-7
    finite_difference = np.zeros_like(x)
    for i in range(problem.n):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[i] += epsilon
        x_minus[i] -= epsilon
        finite_difference[i] = (
            objective(problem, x_plus) - objective(problem, x_minus)
        ) / (2.0 * epsilon)
    assert np.allclose(analytic, finite_difference, rtol=1e-7, atol=1e-7)


def test_theorem_a_spectral_condition_bound_and_metrics():
    block_problem = make_sparse_block_perturbed(
        n=60, k=5, n_blocks=6, block_strength=0.4, seed=11
    )
    rho, condition, bound = spectral_bound_rho(
        block_problem, initial_guess(block_problem)
    )
    assert 0.0 < rho < 1.0
    assert condition <= bound + 1e-10

    pca_problem = make_pca_truncated(n=60, k_approx=6, k_true=25, seed=12)
    x0 = initial_guess(pca_problem)
    rho, condition, bound = spectral_bound_rho(pca_problem, x0)
    assert rho > 0.0
    assert np.isclose(bound, 1.0 + rho, rtol=1e-12)
    assert condition <= bound + 1e-10

    metrics = evaluate_solution(pca_problem, x0)
    assert np.isfinite(metrics.objective)
    assert metrics.grad_norm_2 > 0.0
    assert metrics.min_x > 0.0


def test_covariance_and_problem_reject_invalid_inputs():
    from lowrank_rp.problem import LowRankCovariance, RiskParityProblem

    with pytest.raises(ValueError, match="strictly positive"):
        LowRankCovariance(d=np.array([1.0, 0.0]), U=np.zeros((2, 0)))
    with pytest.raises(ValueError, match="symmetric"):
        LowRankCovariance(
            d=np.ones(2),
            U=np.zeros((2, 0)),
            E=np.array([[0.0, 1.0], [0.0, 0.0]]),
        )
    with pytest.raises(ValueError, match="strictly positive"):
        RiskParityProblem(
            cov=LowRankCovariance(d=np.ones(2), U=np.zeros((2, 0))),
            b=np.array([1.0, 0.0]),
        )
