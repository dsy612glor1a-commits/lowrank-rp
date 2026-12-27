import numpy as np
from scipy import sparse

from lowrank_rp import (
    RiskParityProblem,
    solve_woodbury_pcg,
    spectral_bound_analysis,
)
from lowrank_rp.market_data import (
    decompose_factor_covariance,
    estimate_shrunk_covariance,
    generate_offline_market_prices,
    rolling_backtest,
)


def test_shrunk_covariance_handles_singular_t_less_than_n():
    rng = np.random.default_rng(7)
    returns = rng.standard_normal((10, 25)) * 0.01
    covariance = estimate_shrunk_covariance(returns, shrinkage=0.1)

    assert covariance.shape == (25, 25)
    assert np.allclose(covariance, covariance.T, atol=1e-14)
    assert float(np.min(np.linalg.eigvalsh(covariance))) > 0.0


def test_empirical_factor_decomposition_exact_and_psd_tail():
    _, prices = generate_offline_market_prices(
        ["A", "B", "C", "D", "E", "F", "G", "H"],
        n_days=300,
        seed=11,
    )
    returns = prices[1:] / prices[:-1] - 1.0
    covariance = estimate_shrunk_covariance(returns, shrinkage=0.05)

    for rank in (0, 3, 8):
        decomposition = decompose_factor_covariance(covariance, k=rank)
        assert np.allclose(
            decomposition.cov.to_dense(),
            covariance,
            rtol=1e-12,
            atol=1e-12,
        )
        if decomposition.cov.E is not None:
            residual_dense = sparse.csr_matrix(decomposition.cov.E).toarray()
            assert float(np.min(np.linalg.eigvalsh(residual_dense))) >= -1e-12

        problem = RiskParityProblem(
            cov=decomposition.cov,
            b=np.full(8, 1.0 / 8.0),
        )
        result = solve_woodbury_pcg(problem, tol=1e-11)
        assert result.converged
        assert result.metrics.rc_max_err < 1e-11

        spectral = spectral_bound_analysis(problem, result.x, method="dense")
        assert spectral.mu_min >= -1e-10
        assert spectral.kappa_exact <= spectral.kappa_tight_bound + 1e-10


def test_rolling_backtest_runs_end_to_end():
    _, prices = generate_offline_market_prices(
        ["SPY", "TLT", "GLD", "VNQ", "EFA"],
        n_days=220,
        seed=19,
    )
    backtest = rolling_backtest(
        prices,
        k=2,
        window=63,
        rebalance_freq=21,
        shrinkage=0.05,
    )

    assert set(backtest) == {
        "Risk Parity (Woodbury-PCG)",
        "Equal Weight (1/N)",
        "Inverse Volatility",
    }
    for metrics in backtest.values():
        assert len(metrics.wealth_curve) == (220 - 1 - 63) + 1
        assert np.isfinite(metrics.sharpe)
        assert metrics.max_drawdown <= 0.0
