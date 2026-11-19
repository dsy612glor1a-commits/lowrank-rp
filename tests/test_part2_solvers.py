import warnings

import numpy as np
import pytest

from lowrank_rp import (
    RiskParityProblem,
    make_exact_low_rank,
    make_ill_conditioned,
    make_pca_truncated,
    make_sparse_block_perturbed,
    solve_dense_newton,
    solve_factor_ccd,
    solve_hybrid_pcg,
    solve_woodbury_newton,
    solve_woodbury_pcg,
)
from lowrank_rp.solvers import make_woodbury_solver


@pytest.mark.parametrize("budget_mode", ["equal", "dirichlet"])
@pytest.mark.parametrize("rank", [0, 6])
def test_exact_low_rank_solver_parity(budget_mode, rank):
    problem = make_exact_low_rank(n=90, k=rank, seed=17, budget_mode=budget_mode)
    tol = 1e-13
    reference = solve_dense_newton(problem, tol=tol)
    results = [
        solve_woodbury_newton(problem, method="cholesky", tol=tol),
        solve_woodbury_newton(problem, method="qr_svd", tol=tol),
        solve_woodbury_pcg(problem, tol=tol),
        solve_factor_ccd(problem, tol=tol, max_sweeps=4000),
        solve_hybrid_pcg(problem, ccd_sweeps=4, tol=tol),
    ]

    for result in [reference, *results]:
        assert result.converged, f"{result.solver_name} did not converge"
        assert result.metrics.barrier_grad_norm <= tol * 1.05
        assert result.metrics.rc_max_err < 1e-13
        assert np.allclose(result.w, reference.w, rtol=1e-12, atol=1e-13)
    assert all(count == 1 for count in results[2].pcg_iters_history)


@pytest.mark.parametrize(
    "problem",
    [
        make_sparse_block_perturbed(
            n=100,
            k=5,
            n_blocks=10,
            block_strength=0.8,
            mode="heterogeneous",
            seed=21,
        ),
        make_pca_truncated(
            n=100, k_approx=5, k_true=25, tail_ratio=0.45, seed=22
        ),
    ],
)
def test_perturbed_covariance_solver_parity(problem):
    with pytest.raises(ValueError, match="Exact Woodbury Newton"):
        solve_woodbury_newton(problem)

    tol = 1e-12
    reference = solve_dense_newton(problem, tol=tol)
    ew = solve_woodbury_pcg(problem, forcing="eisenstat_walker", tol=tol)
    fixed = solve_woodbury_pcg(
        problem, forcing="fixed", fixed_pcg_tol=1e-12, tol=tol
    )
    ccd = solve_factor_ccd(problem, tol=tol, max_sweeps=6000)
    hybrid = solve_hybrid_pcg(problem, ccd_sweeps=5, tol=tol)

    for result in (reference, ew, fixed, ccd, hybrid):
        assert result.converged, f"{result.solver_name} did not converge"
        assert result.metrics.barrier_grad_norm <= tol * 1.05
        assert np.allclose(result.w, reference.w, rtol=1e-11, atol=1e-12)
    assert ew.pcg_iters_total < fixed.pcg_iters_total


def test_pcg_iteration_count_is_dimension_stable():
    average_iterations = []
    for n in (80, 320):
        problem = make_sparse_block_perturbed(
            n=n,
            k=5,
            n_blocks=n // 10,
            block_strength=0.5,
            mode="equicorr",
            seed=31,
        )
        result = solve_woodbury_pcg(
            problem, forcing="fixed", fixed_pcg_tol=1e-10, tol=1e-10
        )
        assert result.converged
        average_iterations.append(
            result.pcg_iters_total / max(1, result.iterations)
        )
    assert average_iterations[1] <= 1.25 * average_iterations[0] + 1.0


def test_pcg_dual_norm_under_extreme_risk_budget_dispersion():
    base = make_sparse_block_perturbed(
        n=80, k=5, n_blocks=8, block_strength=0.6, seed=33
    )
    budget = np.geomspace(1.0, 1e-6, num=80)
    problem = RiskParityProblem(
        cov=base.cov, b=budget, name="perturbed_extreme_budget"
    )
    result = solve_woodbury_pcg(
        problem, precond_method="qr_svd", tol=1e-11
    )
    assert result.converged
    assert result.metrics.rc_rel_max_err < 1e-9


def test_qr_svd_is_stable_and_safe_from_overflow():
    problem = make_ill_conditioned(
        n=80, k=6, cond_u=1e8, budget_ratio=1e6, seed=44
    )
    result = solve_woodbury_newton(
        problem, method="qr_svd", tol=1e-11, max_iter=120
    )
    assert result.converged
    assert result.metrics.rc_rel_max_err < 1e-9

    rng = np.random.default_rng(99)
    n, rank = 60, 4
    diagonal = np.ones(n)
    basis, _ = np.linalg.qr(
        rng.standard_normal((n, rank)), mode="reduced"
    )
    singular_values = np.array([1e200, 1e9, 1e3, 1.0])
    factors = basis * singular_values[None, :]
    rhs = basis[:, 3].copy()
    expected = 0.5 * basis[:, 3]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        solution = make_woodbury_solver(
            diagonal, factors, method="qr_svd"
        )(rhs)
    relative_error = np.linalg.norm(solution - expected) / np.linalg.norm(expected)
    assert relative_error < 1e-14


def test_theorem_b_first_order_truncation_sensitivity():
    problem = make_pca_truncated(
        n=70, k_approx=5, k_true=20, tail_ratio=0.05, seed=55
    )
    truncated = solve_woodbury_newton(
        problem, ignore_residual=True, tol=1e-13
    )
    perturbed = solve_woodbury_pcg(problem, tol=1e-13)

    lam = problem.cov.d + problem.b / (truncated.x * truncated.x)
    solve_hessian = make_woodbury_solver(
        lam, problem.cov.U, method="qr_svd"
    )
    residual_product = problem.cov.E @ truncated.x
    predicted_shift = -solve_hessian(residual_product)
    observed_shift = perturbed.x - truncated.x
    relative_error = np.linalg.norm(observed_shift - predicted_shift) / np.linalg.norm(
        observed_shift
    )
    assert relative_error < 0.05
