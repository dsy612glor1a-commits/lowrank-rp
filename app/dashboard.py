"""Streamlit dashboard for live-market risk-parity experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from lowrank_rp import (
    RiskParityProblem,
    risk_contributions,
    solve_dense_newton,
    solve_factor_ccd,
    solve_hybrid_pcg,
    solve_woodbury_newton,
    solve_woodbury_pcg,
    spectral_bound_analysis,
    warmup_numba,
)
from lowrank_rp.market_data import (
    PRESET_UNIVERSES,
    decompose_factor_covariance,
    estimate_shrunk_covariance,
    fetch_price_history,
    rolling_backtest,
)
from lowrank_rp.solvers import make_woodbury_solver

st.set_page_config(
    page_title="lowrank-rp | Live Market Risk Parity Lab",
    page_icon="⚖️",
    layout="wide",
)


@st.cache_data(ttl=3600, show_spinner="Fetching market history...")
def cached_fetch(
    tickers: tuple[str, ...], period: str
) -> tuple[list[str], np.ndarray, np.ndarray, bool]:
    return fetch_price_history(list(tickers), period=period)


@st.cache_resource
def cached_warmup() -> bool:
    warmup_numba()
    return True


cached_warmup()
st.title("⚖️ lowrank-rp: Live Market Risk Parity & Factor Preconditioning Lab")
st.caption(
    "Structured Newton-PCG & QR-SVD Risk Parity optimization on real equity/ETF "
    r"covariance matrices ($\Sigma = D + UU^\top + E$)."
)

with st.sidebar:
    st.header("1. Market Universe")
    preset_name = st.selectbox(
        "Preset Universe", list(PRESET_UNIVERSES) + ["Custom"]
    )
    if preset_name == "Custom":
        raw_tickers = st.text_input(
            "Tickers (comma-separated)",
            "SPY, QQQ, TLT, GLD, NVDA, AAPL, JPM, XOM",
        )
        tickers = [
            ticker.strip().upper()
            for ticker in raw_tickers.split(",")
            if ticker.strip()
        ]
    else:
        tickers = PRESET_UNIVERSES[preset_name]
        st.code(", ".join(tickers), language="text")

    period = st.selectbox("History Period", ["1y", "2y", "3y", "5y"], index=2)
    shrinkage = st.slider("Diagonal Shrinkage δ", 0.0, 0.30, 0.05, 0.01)

    st.header("2. Factor Preconditioner")
    k_rank = st.slider(
        "Factor Rank k (for U)",
        0,
        max(1, len(tickers)),
        min(3, len(tickers)),
    )
    tolerance_exponent = st.select_slider(
        "Target Barrier Tolerance",
        options=[-6, -8, -10, -12],
        value=-10,
    )
    tolerance = 10.0**tolerance_exponent

    st.header("3. Backtest Settings")
    lookback = st.slider(
        "Rolling Window (trading days)", 63, 252, 126, 21
    )
    rebalance_frequency = st.selectbox(
        "Rebalance Frequency",
        [5, 21, 63],
        index=1,
        format_func=lambda days: f"Every {days} days",
    )

if len(tickers) < 2:
    st.error("Enter at least two ticker symbols.")
    st.stop()

valid_tickers, dates, prices, is_live = cached_fetch(tuple(tickers), period)
n_assets = len(valid_tickers)
k_rank = min(k_rank, n_assets)
if is_live:
    st.success(
        f"Loaded live Yahoo Finance data: **{n_assets} assets** × "
        f"**{len(dates)} trading days** ({dates[0]} → {dates[-1]})."
    )
else:
    st.warning(
        "Live Yahoo Finance unavailable — using deterministic offline market data."
    )

returns = prices[1:] / prices[:-1] - 1.0
covariance = estimate_shrunk_covariance(returns, shrinkage=shrinkage)
decomposition = decompose_factor_covariance(covariance, k=k_rank)
equal_budget = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
problem = RiskParityProblem(
    cov=decomposition.cov, b=equal_budget, name="live_market_rp"
)

market_tab, theory_tab, solver_tab, backtest_tab = st.tabs(
    [
        "📈 Market Trends",
        "🔬 Factor Decomposition & Theory",
        "⚖️ Risk Parity Solver & Race",
        "📊 Rolling OOS Backtest",
    ]
)

with market_tab:
    normalized_prices = 100.0 * prices / prices[0:1, :]
    price_frame = pd.DataFrame(
        normalized_prices, index=dates, columns=valid_tickers
    )
    price_figure = px.line(
        price_frame,
        title="Normalized Price Trajectories (Base = 100)",
        labels={"index": "Date", "value": "Normalized Price", "variable": "Ticker"},
    )
    price_figure.update_layout(height=420, legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(price_figure, use_container_width=True)

    trend_col, stats_col = st.columns([1.2, 1.0])
    with trend_col:
        volatility = np.sqrt(np.diag(covariance))
        correlation = covariance / np.outer(volatility, volatility)
        correlation_figure = px.imshow(
            correlation,
            x=valid_tickers,
            y=valid_tickers,
            color_continuous_scale="RdBu_r",
            zmin=-1.0,
            zmax=1.0,
            title="Annualized Correlation Matrix",
        )
        correlation_figure.update_layout(height=400)
        st.plotly_chart(correlation_figure, use_container_width=True)

    with stats_col:
        annualized_return = (prices[-1] / prices[0]) ** (
            252.0 / len(returns)
        ) - 1.0
        summary = pd.DataFrame(
            {
                "Ticker": valid_tickers,
                "Ann. Return": [f"{value:.1%}" for value in annualized_return],
                "Ann. Vol": [f"{value:.1%}" for value in volatility],
                "Sharpe (rf=0)": [
                    f"{ret / max(vol, 1e-9):.2f}"
                    for ret, vol in zip(annualized_return, volatility)
                ],
            }
        )
        st.subheader("Asset Summary")
        st.dataframe(
            summary, use_container_width=True, hide_index=True, height=360
        )

with theory_tab:
    exact_result = solve_woodbury_pcg(problem, tol=1e-12)
    spectral = spectral_bound_analysis(problem, exact_result.x, method="dense")
    truncated_result = solve_woodbury_newton(
        problem, method="qr_svd", ignore_residual=True, tol=1e-12
    )
    exact_shift = float(
        np.linalg.norm(exact_result.x - truncated_result.x, ord=2)
    )
    if decomposition.cov.E is not None:
        diagonal = decomposition.cov.d + problem.b / (
            truncated_result.x * truncated_result.x
        )
        solve_hessian = make_woodbury_solver(
            diagonal, decomposition.cov.U, method="qr_svd"
        )
        predicted_shift = float(
            np.linalg.norm(
                -solve_hessian(decomposition.cov.E @ truncated_result.x),
                ord=2,
            )
        )
    else:
        predicted_shift = 0.0

    metric_cols = st.columns(4)
    metric_cols[0].metric(
        "Explained Variance (Top-k)",
        f"{decomposition.explained_variance_ratio:.1%}",
    )
    metric_cols[1].metric("Exact κ(H̃(x*))", f"{spectral.kappa_exact:.3f}")
    metric_cols[2].metric(
        "Thm. 3.1 Bound κ_tight", f"{spectral.kappa_tight_bound:.3f}"
    )
    metric_cols[3].metric(
        "Truncated RC Max Error",
        f"{truncated_result.metrics.rc_max_err:.2e}",
    )

    scree_col, explanation_col = st.columns(2)
    with scree_col:
        eigenvalues = decomposition.eigenvalues
        colors = [
            "#1f77b4" if index < k_rank else "#ff7f0e"
            for index in range(n_assets)
        ]
        scree = go.Figure(
            go.Bar(
                x=[f"λ{index + 1}" for index in range(n_assets)],
                y=eigenvalues,
                marker_color=colors,
            )
        )
        scree.update_layout(
            title=f"Empirical Covariance Scree Plot (Blue: Retained k={k_rank}, Orange: Tail E)",
            yaxis_type="log",
            yaxis_title="Eigenvalue (log scale)",
            height=380,
        )
        st.plotly_chart(scree, use_container_width=True)

    with explanation_col:
        st.subheader("Live Theorem Verification")
        st.markdown(
            f"""
            * **Theorem 3.1 (One-Sided Spectral Bound):**  
              `κ_exact = {spectral.kappa_exact:.4f}` ≤
              `κ_tight = {spectral.kappa_tight_bound:.4f}`
              (`μ_min = {spectral.mu_min:.4f}`, `μ_max = {spectral.mu_max:.4f}`).  
              By construction, $E \\succeq 0$ up to floating-point roundoff.
            * **Theorem 5.1 (First-Order Truncation Sensitivity):**  
              Exact shift: `{exact_shift:.3e}`; first-order IFT prediction:
              `{predicted_shift:.3e}`.
            * **Average Inner PCG Steps:**  
              `{exact_result.pcg_iters_total / max(1, exact_result.iterations):.2f}`
              steps per outer Newton iteration.
            """
        )

with solver_tab:
    dense_result = solve_dense_newton(problem, tol=tolerance)
    pcg_result = solve_woodbury_pcg(
        problem, forcing="eisenstat_walker", tol=tolerance
    )
    ccd_result = solve_factor_ccd(
        problem, tol=tolerance, max_sweeps=5000
    )
    hybrid_result = solve_hybrid_pcg(
        problem, ccd_sweeps=4, tol=tolerance
    )

    race = pd.DataFrame(
        [
            {
                "Solver": result.solver_name,
                "Converged": result.converged,
                "Time (ms)": round(result.wall_time_sec * 1e3, 3),
                "Outer Iters / Sweeps": result.iterations,
                "Total PCG Steps": result.pcg_iters_total,
                "Barrier Norm": f"{result.metrics.barrier_grad_norm:.2e}",
                "Max |RC_i - b_i|": f"{result.metrics.rc_max_err:.2e}",
            }
            for result in (dense_result, pcg_result, ccd_result, hybrid_result)
        ]
    )
    st.subheader("Live Solver Comparison")
    st.dataframe(race, use_container_width=True, hide_index=True)

    equal_weights = np.full(n_assets, 1.0 / n_assets)
    equal_rc = risk_contributions(problem, equal_weights)
    risk_parity_rc = risk_contributions(problem, pcg_result.w)
    weight_col, contribution_col = st.columns(2)
    with weight_col:
        weights_figure = go.Figure()
        weights_figure.add_bar(
            name="Equal Weight (1/N)",
            x=valid_tickers,
            y=equal_weights * 100.0,
        )
        weights_figure.add_bar(
            name="Risk Parity (Woodbury-PCG)",
            x=valid_tickers,
            y=pcg_result.w * 100.0,
        )
        weights_figure.update_layout(
            barmode="group",
            title="Portfolio Capital Weights (%)",
            yaxis_title="Weight (%)",
            height=380,
        )
        st.plotly_chart(weights_figure, use_container_width=True)

    with contribution_col:
        contributions_figure = go.Figure()
        contributions_figure.add_bar(
            name="Equal Weight (1/N)",
            x=valid_tickers,
            y=equal_rc * 100.0,
        )
        contributions_figure.add_bar(
            name="Risk Parity (Woodbury-PCG)",
            x=valid_tickers,
            y=risk_parity_rc * 100.0,
        )
        contributions_figure.add_hline(
            y=100.0 / n_assets,
            line_dash="dash",
            line_color="gray",
            annotation_text="Target b_i",
        )
        contributions_figure.update_layout(
            barmode="group",
            title="Relative Risk Contributions (%)",
            yaxis_title="Risk Contribution (%)",
            height=380,
        )
        st.plotly_chart(contributions_figure, use_container_width=True)

with backtest_tab:
    if len(prices) <= lookback + 5:
        st.error(
            f"Selected history ({len(prices)} days) is too short for "
            f"rolling window {lookback}."
        )
    else:
        backtest = rolling_backtest(
            prices=prices,
            k=k_rank,
            window=lookback,
            rebalance_freq=rebalance_frequency,
            shrinkage=shrinkage,
        )
        backtest_dates = dates[lookback:]
        wealth_figure = go.Figure()
        for name, metrics in backtest.items():
            wealth_figure.add_trace(
                go.Scatter(
                    x=backtest_dates,
                    y=metrics.wealth_curve,
                    mode="lines",
                    name=name,
                )
            )
        wealth_figure.update_layout(
            title=(
                f"Out-of-Sample Cumulative Wealth "
                f"(Window={lookback}d, Rebalance={rebalance_frequency}d)"
            ),
            xaxis_title="Date",
            yaxis_title="Cumulative Wealth (Start = 1.0)",
            height=420,
        )
        st.plotly_chart(wealth_figure, use_container_width=True)

        backtest_summary = pd.DataFrame(
            [
                {
                    "Strategy": metrics.name,
                    "Ann. Return": f"{metrics.ann_return:.2%}",
                    "Ann. Volatility": f"{metrics.ann_vol:.2%}",
                    "Sharpe Ratio": f"{metrics.sharpe:.2f}",
                    "Max Drawdown": f"{metrics.max_drawdown:.2%}",
                }
                for metrics in backtest.values()
            ]
        )
        st.dataframe(
            backtest_summary, use_container_width=True, hide_index=True
        )
