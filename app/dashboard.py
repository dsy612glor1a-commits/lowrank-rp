"""Streamlit dashboard for live-market risk-parity experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from app.i18n import LANGUAGES, t
except ImportError:
    from i18n import LANGUAGES, t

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

PRESET_KEYS: list[tuple[str, str | None]] = [
    ("preset_all_weather", "All-Weather Multi-Asset ETFs (8)"),
    ("preset_sectors", "US Sector SPDR ETFs (11)"),
    ("preset_megacap", "US Mega-Cap Equities (15)"),
    ("preset_custom", None),
]

with st.sidebar:
    lang = st.selectbox(
        t("en", "lang_label"),
        options=list(LANGUAGES.keys()),
        format_func=lambda code: LANGUAGES[code],
        index=0,
    )
    st.divider()

    st.header(t(lang, "sec_universe"))
    preset_id = st.selectbox(
        t(lang, "preset_label"),
        options=[key for key, _ in PRESET_KEYS],
        format_func=lambda key: t(lang, key),
    )
    preset_map = dict(PRESET_KEYS)
    if preset_map[preset_id] is None:
        raw_tickers = st.text_input(
            t(lang, "custom_tickers_label"),
            "SPY, QQQ, TLT, GLD, NVDA, AAPL, JPM, XOM",
        )
        tickers = [
            ticker.strip().upper()
            for ticker in raw_tickers.split(",")
            if ticker.strip()
        ]
    else:
        tickers = PRESET_UNIVERSES[preset_map[preset_id]]
        st.code(", ".join(tickers), language="text")

    period = st.selectbox(t(lang, "period_label"), ["1y", "2y", "3y", "5y"], index=2)
    shrinkage = st.slider(t(lang, "shrinkage_label"), 0.0, 0.30, 0.05, 0.01)

    st.header(t(lang, "sec_precond"))
    k_rank = st.slider(
        t(lang, "k_rank_label"),
        0,
        max(1, len(tickers)),
        min(3, len(tickers)),
    )
    tolerance_exponent = st.select_slider(
        t(lang, "tol_label"),
        options=[-6, -8, -10, -12],
        value=-10,
    )
    tolerance = 10.0**tolerance_exponent

    st.header(t(lang, "sec_backtest"))
    lookback = st.slider(t(lang, "lookback_label"), 63, 252, 126, 21)
    rebalance_frequency = st.selectbox(
        t(lang, "rebal_label"),
        [5, 21, 63],
        index=1,
        format_func=lambda days: t(lang, "rebal_fmt", d=days),
    )

st.title(t(lang, "title"))
st.caption(t(lang, "caption"))

if len(tickers) < 2:
    st.error("Enter at least two ticker symbols.")
    st.stop()

valid_tickers, dates, prices, is_live = cached_fetch(tuple(tickers), period)
n_assets = len(valid_tickers)
k_rank = min(k_rank, n_assets)

if is_live:
    st.success(
        t(
            lang,
            "live_status",
            n=n_assets,
            days=len(dates),
            start=dates[0],
            end=dates[-1],
        )
    )
else:
    st.warning(t(lang, "fallback_status"))

returns = prices[1:] / prices[:-1] - 1.0
covariance = estimate_shrunk_covariance(returns, shrinkage=shrinkage)
decomposition = decompose_factor_covariance(covariance, k=k_rank)
equal_budget = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
problem = RiskParityProblem(
    cov=decomposition.cov,
    b=equal_budget,
    name="live_market_rp",
)

market_tab, theory_tab, solver_tab, backtest_tab = st.tabs(
    [
        t(lang, "tab_trends"),
        t(lang, "tab_theory"),
        t(lang, "tab_solver"),
        t(lang, "tab_backtest"),
    ]
)

with market_tab:
    normalized_prices = 100.0 * prices / prices[0:1, :]
    price_frame = pd.DataFrame(
        normalized_prices,
        index=dates,
        columns=valid_tickers,
    )
    price_figure = px.line(
        price_frame,
        title=t(lang, "px_title"),
        labels={
            "index": t(lang, "axis_date"),
            "value": t(lang, "axis_norm_px"),
            "variable": t(lang, "axis_ticker"),
        },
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
            title=t(lang, "corr_title"),
        )
        correlation_figure.update_layout(height=400)
        st.plotly_chart(correlation_figure, use_container_width=True)

    with stats_col:
        annualized_return = (prices[-1] / prices[0]) ** (
            252.0 / len(returns)
        ) - 1.0
        summary = pd.DataFrame(
            {
                t(lang, "col_ticker"): valid_tickers,
                t(lang, "col_ann_ret"): [
                    f"{value:.1%}" for value in annualized_return
                ],
                t(lang, "col_ann_vol"): [
                    f"{value:.1%}" for value in volatility
                ],
                t(lang, "col_sharpe"): [
                    f"{ret / max(vol, 1e-9):.2f}"
                    for ret, vol in zip(annualized_return, volatility)
                ],
            }
        )
        st.subheader(t(lang, "asset_summary"))
        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True,
            height=360,
        )

with theory_tab:
    exact_result = solve_woodbury_pcg(problem, tol=1e-12)
    spectral = spectral_bound_analysis(problem, exact_result.x, method="dense")
    truncated_result = solve_woodbury_newton(
        problem,
        ignore_residual=True,
        tol=1e-12,
    )
    exact_shift = float(
        np.linalg.norm(exact_result.x - truncated_result.x, ord=2)
    )
    if decomposition.cov.E is not None:
        diagonal = decomposition.cov.d + problem.b / (
            truncated_result.x * truncated_result.x
        )
        solve_hessian = make_woodbury_solver(
            diagonal,
            decomposition.cov.U,
            method="qr_svd",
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
        t(lang, "m_explained"),
        f"{decomposition.explained_variance_ratio:.1%}",
    )
    metric_cols[1].metric(
        t(lang, "m_kappa_exact"),
        f"{spectral.kappa_exact:.3f}",
    )
    metric_cols[2].metric(
        t(lang, "m_kappa_bound"),
        f"{spectral.kappa_tight_bound:.3f}",
    )
    metric_cols[3].metric(
        t(lang, "m_trunc_rc"),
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
            title=t(lang, "scree_title", k=k_rank),
            yaxis_type="log",
            yaxis_title=t(lang, "scree_yaxis"),
            height=380,
        )
        st.plotly_chart(scree, use_container_width=True)

    with explanation_col:
        st.subheader(t(lang, "thm_header"))
        st.markdown(
            t(
                lang,
                "thm_body",
                kappa_exact=f"{spectral.kappa_exact:.4f}",
                kappa_bound=f"{spectral.kappa_tight_bound:.4f}",
                mu_min=f"{spectral.mu_min:.4f}",
                mu_max=f"{spectral.mu_max:.4f}",
                exact_shift=f"{exact_shift:.3e}",
                ift_shift=f"{predicted_shift:.3e}",
                avg_pcg=(
                    f"{exact_result.pcg_iters_total / max(1, exact_result.iterations):.2f}"
                ),
            )
        )

with solver_tab:
    dense_result = solve_dense_newton(problem, tol=tolerance)
    pcg_result = solve_woodbury_pcg(
        problem,
        forcing="eisenstat_walker",
        tol=tolerance,
    )
    ccd_result = solve_factor_ccd(
        problem,
        tol=tolerance,
        max_sweeps=5000,
    )
    hybrid_result = solve_hybrid_pcg(
        problem,
        ccd_sweeps=4,
        tol=tolerance,
    )

    race = pd.DataFrame(
        [
            {
                t(lang, "col_solver"): result.solver_name,
                t(lang, "col_time_ms"): round(
                    result.wall_time_sec * 1e3,
                    3,
                ),
                t(lang, "col_outer"): result.iterations,
                t(lang, "col_pcg"): result.pcg_iters_total,
                t(lang, "col_barrier"): (
                    f"{result.metrics.barrier_grad_norm:.2e}"
                ),
                t(lang, "col_max_rc"): (
                    f"{result.metrics.rc_max_err:.2e}"
                ),
            }
            for result in (
                dense_result,
                pcg_result,
                ccd_result,
                hybrid_result,
            )
        ]
    )
    st.subheader(t(lang, "race_header"))
    st.dataframe(race, use_container_width=True, hide_index=True)

    equal_weights = np.full(n_assets, 1.0 / n_assets)
    equal_rc = risk_contributions(problem, equal_weights)
    risk_parity_rc = risk_contributions(problem, pcg_result.w)

    weight_col, contribution_col = st.columns(2)
    with weight_col:
        weights_figure = go.Figure()
        weights_figure.add_bar(
            name=t(lang, "strat_eq"),
            x=valid_tickers,
            y=equal_weights * 100.0,
        )
        weights_figure.add_bar(
            name=t(lang, "strat_rp"),
            x=valid_tickers,
            y=pcg_result.w * 100.0,
        )
        weights_figure.update_layout(
            barmode="group",
            title=t(lang, "chart_weights_title"),
            yaxis_title=t(lang, "chart_weights_y"),
            height=380,
        )
        st.plotly_chart(weights_figure, use_container_width=True)

    with contribution_col:
        contributions_figure = go.Figure()
        contributions_figure.add_bar(
            name=t(lang, "strat_eq"),
            x=valid_tickers,
            y=equal_rc * 100.0,
        )
        contributions_figure.add_bar(
            name=t(lang, "strat_rp"),
            x=valid_tickers,
            y=risk_parity_rc * 100.0,
        )
        contributions_figure.add_hline(
            y=100.0 / n_assets,
            line_dash="dash",
            line_color="gray",
            annotation_text=t(lang, "target_bi"),
        )
        contributions_figure.update_layout(
            barmode="group",
            title=t(lang, "chart_rc_title"),
            yaxis_title=t(lang, "chart_rc_y"),
            height=380,
        )
        st.plotly_chart(contributions_figure, use_container_width=True)

with backtest_tab:
    if len(prices) <= lookback + 10:
        st.error(
            t(
                lang,
                "bt_short_err",
                days=len(prices),
                lookback=lookback,
            )
        )
    else:
        backtest = rolling_backtest(
            prices=prices,
            k=k_rank,
            window=lookback,
            rebalance_freq=rebalance_frequency,
            shrinkage=shrinkage,
        )
        strategy_labels = {
            "Risk Parity (Woodbury-PCG)": t(lang, "strat_rp"),
            "Equal Weight (1/N)": t(lang, "strat_eq"),
            "Inverse Volatility": t(lang, "strat_iv"),
        }
        backtest_dates = dates[lookback:]
        wealth_figure = go.Figure()
        for name, metrics in backtest.items():
            wealth_figure.add_trace(
                go.Scatter(
                    x=backtest_dates,
                    y=metrics.wealth_curve,
                    mode="lines",
                    name=strategy_labels.get(name, name),
                )
            )
        wealth_figure.update_layout(
            title=t(
                lang,
                "bt_title",
                lookback=lookback,
                rebal=rebalance_frequency,
            ),
            xaxis_title=t(lang, "axis_date"),
            yaxis_title=t(lang, "bt_yaxis"),
            height=420,
        )
        st.plotly_chart(wealth_figure, use_container_width=True)

        backtest_summary = pd.DataFrame(
            [
                {
                    t(lang, "col_strategy"): strategy_labels.get(
                        metrics.name,
                        metrics.name,
                    ),
                    t(lang, "col_ann_ret"): f"{metrics.ann_return:.2%}",
                    t(lang, "col_ann_vol"): f"{metrics.ann_vol:.2%}",
                    t(lang, "col_sharpe"): f"{metrics.sharpe:.2f}",
                    t(lang, "col_max_dd"): f"{metrics.max_drawdown:.2%}",
                }
                for metrics in backtest.values()
            ]
        )
        st.dataframe(
            backtest_summary,
            use_container_width=True,
            hide_index=True,
        )
