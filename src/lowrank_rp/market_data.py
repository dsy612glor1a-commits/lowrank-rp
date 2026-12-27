"""Market-data helpers, covariance factorization, and rolling backtests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional
import warnings

import numpy as np
from scipy import linalg

from .problem import LowRankCovariance, RiskParityProblem
from .solvers import solve_hybrid_pcg, solve_woodbury_pcg

PRESET_UNIVERSES: dict[str, list[str]] = {
    "All-Weather Multi-Asset ETFs (8)": [
        "SPY",
        "TLT",
        "IEF",
        "GLD",
        "DBC",
        "VWO",
        "EFA",
        "VNQ",
    ],
    "US Sector SPDR ETFs (11)": [
        "XLK",
        "XLF",
        "XLV",
        "XLY",
        "XLP",
        "XLE",
        "XLI",
        "XLB",
        "XLU",
        "XLRE",
        "XLC",
    ],
    "US Mega-Cap Equities (15)": [
        "AAPL",
        "MSFT",
        "NVDA",
        "AMZN",
        "GOOGL",
        "META",
        "TSLA",
        "BRK-B",
        "JPM",
        "UNH",
        "XOM",
        "JNJ",
        "V",
        "PG",
        "HD",
    ],
}


@dataclass(frozen=True)
class DecompositionResult:
    """Empirical covariance decomposition ``Sigma = D + U U.T + E``, ``E >= 0``."""

    cov: LowRankCovariance
    eigenvalues: np.ndarray
    explained_variance_ratio: float


@dataclass(frozen=True)
class BacktestMetrics:
    """Out-of-sample portfolio performance summary."""

    name: str
    ann_return: float
    ann_vol: float
    sharpe: float
    max_drawdown: float
    wealth_curve: np.ndarray


def estimate_shrunk_covariance(
    returns: np.ndarray,
    shrinkage: float = 0.05,
    annualize: float = 252.0,
) -> np.ndarray:
    """Estimate annualized sample covariance with diagonal shrinkage and PD jitter."""
    values = np.asarray(returns, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 2:
        raise ValueError("returns must have shape (T >= 2, n >= 2).")
    if np.any(~np.isfinite(values)):
        raise ValueError("returns must contain only finite values.")
    if not np.isfinite(shrinkage) or not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must be finite and in [0.0, 1.0].")
    if not np.isfinite(annualize) or annualize <= 0.0:
        raise ValueError("annualize must be finite and positive.")

    sample = np.cov(values, rowvar=False, ddof=1) * annualize
    sample = 0.5 * (sample + sample.T)
    covariance = (1.0 - shrinkage) * sample + shrinkage * np.diag(
        np.diag(sample)
    )
    if np.any(~np.isfinite(covariance)):
        raise ValueError("returns produce a non-finite covariance estimate.")

    minimum_eigenvalue = float(linalg.eigvalsh(covariance, subset_by_index=[0, 0])[0])
    if minimum_eigenvalue <= 1e-10:
        covariance += (1e-8 - minimum_eigenvalue) * np.eye(covariance.shape[0])
    return 0.5 * (covariance + covariance.T)


def decompose_factor_covariance(
    Sigma: np.ndarray,
    k: int,
    diag_floor_ratio: float = 0.8,
) -> DecompositionResult:
    """Factor a positive-definite covariance with a positive-semidefinite tail."""
    covariance = np.asarray(Sigma, dtype=np.float64)
    if (
        covariance.ndim != 2
        or covariance.shape[0] == 0
        or covariance.shape[0] != covariance.shape[1]
    ):
        raise ValueError("Sigma must be a non-empty square matrix.")
    if np.any(~np.isfinite(covariance)):
        raise ValueError("Sigma must contain only finite values.")
    if not isinstance(k, (int, np.integer)) or not 0 <= k <= covariance.shape[0]:
        raise ValueError(f"k must be an integer satisfying 0 <= k <= n={covariance.shape[0]}.")
    if not np.isfinite(diag_floor_ratio) or not 0.0 < diag_floor_ratio <= 1.0:
        raise ValueError("diag_floor_ratio must be finite and in (0.0, 1.0].")

    scale = max(1.0, float(np.linalg.norm(covariance, ord=np.inf)))
    asymmetry = float(np.max(np.abs(covariance - covariance.T)))
    if asymmetry > 1e-10 * scale:
        raise ValueError("Sigma must be symmetric.")
    covariance = 0.5 * (covariance + covariance.T)

    eigenvalues_asc, eigenvectors_asc = linalg.eigh(covariance)
    if eigenvalues_asc[0] <= 0.0:
        raise ValueError("Sigma must be strictly positive definite.")
    eigenvalues = eigenvalues_asc[::-1]
    eigenvectors = eigenvectors_asc[:, ::-1]

    diagonal_value = diag_floor_ratio * float(eigenvalues[-1])
    diagonal = np.full(covariance.shape[0], diagonal_value, dtype=np.float64)
    excess = np.maximum(eigenvalues - diagonal_value, 0.0)
    if k:
        factors = eigenvectors[:, :k] * np.sqrt(excess[:k])[None, :]
    else:
        factors = np.zeros((covariance.shape[0], 0), dtype=np.float64)

    residual: Optional[np.ndarray]
    if k < covariance.shape[0]:
        tail_factors = eigenvectors[:, k:] * np.sqrt(excess[k:])[None, :]
        residual = tail_factors @ tail_factors.T
    else:
        residual = None

    explained = (
        float(np.sum(eigenvalues[:k]) / np.sum(eigenvalues)) if k else 0.0
    )
    return DecompositionResult(
        cov=LowRankCovariance(d=diagonal, U=factors, E=residual),
        eigenvalues=eigenvalues,
        explained_variance_ratio=explained,
    )


def generate_offline_market_prices(
    tickers: list[str],
    n_days: int = 756,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic multi-factor GBM-like prices for offline demos."""
    if not tickers:
        raise ValueError("tickers must contain at least one asset.")
    if not isinstance(n_days, (int, np.integer)) or n_days < 2:
        raise ValueError("n_days must be an integer greater than or equal to 2.")

    rng = np.random.default_rng(seed)
    n_assets = len(tickers)
    n_factors = min(4, max(1, n_assets // 3))
    loadings = rng.standard_normal((n_assets, n_factors)) * 0.08
    loadings[:, 0] = rng.uniform(0.10, 0.22, size=n_assets)
    idiosyncratic_volatility = rng.uniform(0.08, 0.28, size=n_assets)
    drifts = rng.uniform(0.03, 0.12, size=n_assets)

    dt = 1.0 / 252.0
    factor_shocks = rng.standard_normal((n_days, n_factors))
    idiosyncratic_shocks = rng.standard_normal((n_days, n_assets))
    daily_returns = drifts[None, :] * dt + (
        factor_shocks @ loadings.T
        + idiosyncratic_shocks * idiosyncratic_volatility[None, :]
    ) * np.sqrt(dt)
    prices = 100.0 * np.exp(np.cumsum(daily_returns, axis=0))
    if np.any(~np.isfinite(prices)) or np.any(prices <= 0.0):
        raise FloatingPointError("Offline market simulation produced invalid prices.")
    return np.arange(n_days), prices


def _offline_price_history(
    tickers: list[str], reason: str
) -> tuple[list[str], np.ndarray, np.ndarray, bool]:
    warnings.warn(
        f"Yahoo Finance data unavailable ({reason}); using deterministic offline prices.",
        RuntimeWarning,
        stacklevel=2,
    )
    day_index, prices = generate_offline_market_prices(tickers, n_days=756)
    dates = np.array([f"Day {day + 1}" for day in day_index])
    return tickers, dates, prices, False


def fetch_price_history(
    tickers: list[str],
    period: str = "3y",
) -> tuple[list[str], np.ndarray, np.ndarray, bool]:
    """Fetch adjusted daily close prices, falling back explicitly to offline data."""
    clean_tickers = list(dict.fromkeys(ticker.strip().upper() for ticker in tickers if ticker.strip()))
    if len(clean_tickers) < 2:
        raise ValueError("Please provide at least 2 ticker symbols.")
    if not isinstance(period, str) or not period.strip():
        raise ValueError("period must be a non-empty string.")

    try:
        import pandas as pd
        import yfinance as yf
    except ImportError as error:
        return _offline_price_history(clean_tickers, str(error))

    try:
        raw = yf.download(
            clean_tickers,
            period=period,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if raw is None or raw.empty:
            raise RuntimeError("Yahoo Finance returned no price data.")

        if isinstance(raw.columns, pd.MultiIndex):
            close_level = next(
                (
                    level
                    for level in range(raw.columns.nlevels)
                    if "Close" in raw.columns.get_level_values(level)
                ),
                None,
            )
            if close_level is None:
                raise RuntimeError("Yahoo Finance response has no Close field.")
            prices_frame = raw.xs("Close", axis=1, level=close_level)
        elif "Close" in raw.columns:
            prices_frame = raw.loc[:, ["Close"]]
            prices_frame.columns = [clean_tickers[0]]
        else:
            raise RuntimeError("Yahoo Finance response has no Close field.")

        prices_frame = (
            prices_frame.replace([np.inf, -np.inf], np.nan)
            .dropna(axis=1, how="all")
            .dropna(axis=0, how="any")
        )
        if prices_frame.shape[1] < 2 or prices_frame.shape[0] < 30:
            raise RuntimeError("Yahoo Finance returned insufficient overlapping history.")
        if np.any(prices_frame.to_numpy(dtype=np.float64) <= 0.0):
            raise RuntimeError("Yahoo Finance returned non-positive prices.")

        valid_tickers = [str(column) for column in prices_frame.columns]
        dates = prices_frame.index.strftime("%Y-%m-%d").to_numpy()
        prices = prices_frame.to_numpy(dtype=np.float64)
        return valid_tickers, dates, prices, True
    except Exception as error:
        return _offline_price_history(clean_tickers, str(error))


def _summarize_wealth(name: str, daily_returns: np.ndarray) -> BacktestMetrics:
    values = np.asarray(daily_returns, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or np.any(~np.isfinite(values)):
        raise ValueError("daily_returns must be a non-empty finite 1D array.")
    if np.any(values < -1.0):
        raise ValueError("daily returns cannot be less than -100%.")

    wealth = np.concatenate(([1.0], np.cumprod(1.0 + values)))
    ann_return = float(wealth[-1] ** (252.0 / values.size) - 1.0)
    ann_volatility = float(np.std(values, ddof=1 if values.size > 1 else 0) * np.sqrt(252.0))
    sharpe = ann_return / max(ann_volatility, 1e-12)
    running_maximum = np.maximum.accumulate(wealth)
    drawdown = (wealth - running_maximum) / np.maximum(running_maximum, 1e-12)
    return BacktestMetrics(
        name=name,
        ann_return=ann_return,
        ann_vol=ann_volatility,
        sharpe=sharpe,
        max_drawdown=float(np.min(drawdown)),
        wealth_curve=wealth,
    )


def rolling_backtest(
    prices: np.ndarray,
    k: int = 3,
    window: int = 126,
    rebalance_freq: int = 21,
    shrinkage: float = 0.05,
    budget: Optional[np.ndarray] = None,
    solver: Literal["woodbury_pcg", "hybrid"] = "woodbury_pcg",
) -> dict[str, BacktestMetrics]:
    """Compare rolling out-of-sample Risk Parity, Equal Weight, and Inverse Vol."""
    price_values = np.asarray(prices, dtype=np.float64)
    if not isinstance(window, (int, np.integer)) or window < 2:
        raise ValueError("window must be an integer of at least 2.")
    if (
        price_values.ndim != 2
        or price_values.shape[1] < 2
        or price_values.shape[0] <= window + 5
    ):
        raise ValueError(
            f"Need a 2D price matrix with at least two assets and > {window + 5} rows."
        )
    if np.any(~np.isfinite(price_values)) or np.any(price_values <= 0.0):
        raise ValueError("prices must contain only finite, positive values.")
    if not isinstance(rebalance_freq, (int, np.integer)) or rebalance_freq < 1:
        raise ValueError("rebalance_freq must be a positive integer.")
    if not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError("k must be a non-negative integer.")
    if solver not in {"woodbury_pcg", "hybrid"}:
        raise ValueError("solver must be 'woodbury_pcg' or 'hybrid'.")

    daily_returns = price_values[1:] / price_values[:-1] - 1.0
    n_returns, n_assets = daily_returns.shape
    if budget is None:
        normalized_budget = np.full(n_assets, 1.0 / n_assets)
    else:
        normalized_budget = np.asarray(budget, dtype=np.float64)
        if (
            normalized_budget.shape != (n_assets,)
            or np.any(~np.isfinite(normalized_budget))
            or np.any(normalized_budget <= 0.0)
        ):
            raise ValueError("budget must contain one finite positive value per asset.")
        budget_sum = float(np.sum(normalized_budget))
        if not np.isfinite(budget_sum) or budget_sum <= 0.0:
            raise ValueError("budget must have a finite positive sum.")
        normalized_budget = normalized_budget / budget_sum

    equal_weights = np.full(n_assets, 1.0 / n_assets)
    risk_parity_weights = equal_weights.copy()
    inverse_volatility_weights = equal_weights.copy()
    rp_returns: list[float] = []
    equal_returns: list[float] = []
    inverse_vol_returns: list[float] = []

    for index in range(window, n_returns):
        if (index - window) % rebalance_freq == 0:
            window_returns = daily_returns[index - window : index]
            covariance = estimate_shrunk_covariance(
                window_returns, shrinkage=shrinkage
            )
            decomposition = decompose_factor_covariance(
                covariance, k=min(k, n_assets)
            )
            problem = RiskParityProblem(
                cov=decomposition.cov,
                b=normalized_budget,
                name="rolling_risk_parity",
            )
            if solver == "hybrid":
                result = solve_hybrid_pcg(problem, ccd_sweeps=4, tol=1e-9)
            else:
                result = solve_woodbury_pcg(problem, tol=1e-9)
            if not result.converged:
                raise RuntimeError(
                    f"{result.solver_name} did not converge during rolling backtest."
                )
            risk_parity_weights = result.w

            inverse_volatility = 1.0 / np.sqrt(
                np.maximum(np.diag(covariance), 1e-12)
            )
            inverse_volatility_weights = inverse_volatility / np.sum(
                inverse_volatility
            )

        realized_return = daily_returns[index]
        rp_returns.append(float(np.dot(risk_parity_weights, realized_return)))
        equal_returns.append(float(np.dot(equal_weights, realized_return)))
        inverse_vol_returns.append(
            float(np.dot(inverse_volatility_weights, realized_return))
        )

    return {
        "Risk Parity (Woodbury-PCG)": _summarize_wealth(
            "Risk Parity (Woodbury-PCG)", np.asarray(rp_returns)
        ),
        "Equal Weight (1/N)": _summarize_wealth(
            "Equal Weight (1/N)", np.asarray(equal_returns)
        ),
        "Inverse Volatility": _summarize_wealth(
            "Inverse Volatility", np.asarray(inverse_vol_returns)
        ),
    }
