import numpy as np
import pytest
from scipy import sparse

from lowrank_rp import (
    LowRankCovariance,
    RiskParityProblem,
    evaluate_solution,
    gradient,
    initial_guess,
    make_exact_low_rank,
    make_ill_conditioned,
    make_pca_truncated,
    make_sparse_block_perturbed,
    objective,
    spectral_bound_analysis,
    weights_from_x,
    x_from_weights,
)


@pytest.mark.parametrize(
    "problem",
    [
        make_exact_low_rank(n=80, k=5, seed=1),
        make_sparse_block_perturbed(
            n=80,
            k=5,
            n_blocks=8,
            block_strength=0.4,
            mode="equicorr",
            seed=2,
        ),
        make_sparse_block_perturbed(
            n=80,
            k=5,
            n_blocks=8,
            block_strength=1.2,
            mode="heterogeneous",
            seed=5,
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


def test_sparse_block_residual_is_sparse_and_vectorized():
    problem = make_sparse_block_perturbed(
        n=100, k=5, n_blocks=10, block_strength=0.35, mode="equicorr"
    )
    assert sparse.issparse(problem.cov.E)
    assert problem.cov.E.nnz == 10 * (10 * 9)


def test_asymmetric_residual_is_rejected():
    d = np.ones(5)
    factors = np.zeros((5, 1))
    residual = np.zeros((5, 5))
    residual[0, 1] = 0.2
    with pytest.raises(ValueError, match="symmetric"):
        LowRankCovariance(d=d, U=factors, E=residual)
    with pytest.raises(ValueError, match="symmetric"):
        LowRankCovariance(d=d, U=factors, E=sparse.csr_matrix(residual))


def test_gradient_and_simplex_round_trip():
    problem = make_sparse_block_perturbed(
        n=40,
        k=4,
        n_blocks=5,
        block_strength=0.35,
        mode="heterogeneous",
        seed=7,
    )
    x = initial_guess(problem)
    weights = weights_from_x(x)
    assert np.allclose(x, x_from_weights(problem, weights), rtol=1e-13)

    x = x * 1.15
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


def test_refined_theorem_a_bound_and_lanczos_parity():
    n = 20
    block = np.full((10, 10), 4.0 / 9.0)
    np.fill_diagonal(block, 0.0)
    residual = sparse.block_diag(
        [sparse.csr_matrix(block), sparse.csr_matrix(block)], format="csr"
    ) * 0.01
    problem = RiskParityProblem(
        cov=LowRankCovariance(
            d=np.full(n, 0.01),
            U=np.zeros((n, 0)),
            E=residual,
        ),
        b=np.full(n, 1.0 / n),
    )
    x0 = 10.0 * initial_guess(problem)
    dense = spectral_bound_analysis(problem, x0, method="dense")
    lanczos = spectral_bound_analysis(problem, x0, method="lanczos")

    assert np.isclose(dense.kappa_exact, lanczos.kappa_exact, rtol=1e-6)
    assert np.isfinite(dense.kappa_tight_bound)
    assert dense.kappa_exact <= dense.kappa_tight_bound + 1e-10
    assert dense.kappa_tight_bound <= dense.kappa_norm_bound + 1e-10
    assert dense.mu_max > 1.0


def test_pca_tail_spectral_radius_is_dimension_stable():
    radii = []
    for n in (80, 240):
        problem = make_pca_truncated(
            n=n,
            k_approx=5,
            k_true=25,
            k_pervasive=5,
            tail_ratio=0.4,
            seed=21,
        )
        x0 = initial_guess(problem)
        result = spectral_bound_analysis(problem, x0, method="dense")
        assert result.kappa_exact <= result.kappa_tight_bound + 1e-10
        radii.append(result.rho_lambda)
    assert radii[1] < 1.5 * radii[0]

    metrics = evaluate_solution(problem, x0)
    assert np.isfinite(metrics.barrier_grad_norm)
    assert metrics.rc_rel_max_err >= 0.0


def test_no_residual_spectral_result_and_input_validation():
    problem = make_exact_low_rank(n=12, k=3)
    result = spectral_bound_analysis(problem, initial_guess(problem))
    assert result.kappa_exact == 1.0
    assert result.kappa_tight_bound == 1.0
    with pytest.raises(ValueError, match="method"):
        spectral_bound_analysis(problem, initial_guess(problem), method="unknown")

    with pytest.raises(ValueError, match="strictly positive"):
        LowRankCovariance(d=np.array([1.0, 0.0]), U=np.zeros((2, 0)))
    with pytest.raises(ValueError, match="non-negative"):
        make_sparse_block_perturbed(12, 2, n_blocks=3, block_strength=-0.1)
