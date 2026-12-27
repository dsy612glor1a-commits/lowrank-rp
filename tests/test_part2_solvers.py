import warnings
from decimal import Decimal, getcontext

import numpy as np
import pytest

from lowrank_rp import (
    RiskParityProblem,
    linear_system_errors,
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
    prob = make_ill_conditioned(n=80, k=6, cond_u=1e8, budget_ratio=1e6, seed=44)
    res_qr = solve_woodbury_newton(prob, method="qr_svd", tol=1e-10, max_iter=120)
    assert res_qr.converged
    assert res_qr.metrics.barrier_grad_norm <= 1e-10
    assert res_qr.metrics.rc_rel_max_err < 1e-8
    assert res_qr.barrier_norm_history[-1] == pytest.approx(
        res_qr.metrics.barrier_grad_norm, rel=1e-12, abs=1e-15
    )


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


def test_qr_svd_backward_vs_forward_error_against_decimal_reference():
    getcontext().prec = 100

    lam = np.ones(2)
    U = np.array([[3.0e10], [7.0e9]])
    rhs = U[:, 0].copy()
    matrix = np.eye(2) + U @ U.T

    lam_d = [Decimal("1"), Decimal("1")]
    rhs_d = [Decimal(rhs[0].item()), Decimal(rhs[1].item())]
    U_d = [[Decimal(U[0, 0].item())], [Decimal(U[1, 0].item())]]
    c = Decimal(1) + sum(U_d[i][0] * U_d[i][0] for i in range(2))
    g = sum(U_d[i][0] * rhs_d[i] / lam_d[i] for i in range(2))
    gamma = g / c
    dx_d = [
        (rhs_d[i] - U_d[i][0] * gamma) / lam_d[i]
        for i in range(2)
    ]
    dx_ref = np.array([float(value) for value in dx_d])

    dx_qr = make_woodbury_solver(lam, U, method="qr_svd")(rhs)
    error = linear_system_errors(
        matrix,
        dx_qr,
        rhs,
        dx_ref=dx_ref,
    )

    assert error.norm_backward_err < 1e-14
    assert error.rel_forward_err < 1e-12
