from __future__ import annotations

LANGUAGES: dict[str, str] = {
    "en": "English",
    "zh-CN": "简体中文",
    "zh-TW": "繁體中文",
}

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "title": "⚖️ lowrank-rp: Live Market Risk Parity & Factor Preconditioning Lab",
        "caption": (
            "Structured Newton-PCG & QR-SVD Risk Parity optimization on real equity/ETF "
            r"covariance matrices ($\Sigma = D + UU^\top + E$)."
        ),
        "lang_label": "Language / 语言 / 語言",
        "sec_universe": "1. Market Universe",
        "preset_label": "Preset Universe",
        "preset_all_weather": "All-Weather Multi-Asset ETFs (8)",
        "preset_sectors": "US Sector SPDR ETFs (11)",
        "preset_megacap": "US Mega-Cap Equities (15)",
        "preset_custom": "Custom",
        "custom_tickers_label": "Tickers (comma-separated)",
        "period_label": "History Period",
        "shrinkage_label": "Diagonal Shrinkage δ",
        "sec_precond": "2. Factor Preconditioner",
        "k_rank_label": "Factor Rank k (for U)",
        "tol_label": "Target Barrier Tolerance",
        "sec_backtest": "3. Backtest Settings",
        "lookback_label": "Rolling Window (trading days)",
        "rebal_label": "Rebalance Frequency",
        "rebal_fmt": "Every {d} days",
        "live_status": "Loaded live Yahoo Finance data: **{n} assets** × **{days} trading days** ({start} → {end}).",
        "fallback_status": "Live Yahoo Finance unavailable — running on deterministic multi-factor offline market fallback.",
        "tab_trends": "📈 Market Trends",
        "tab_theory": "🔬 Factor Decomposition & Theory",
        "tab_solver": "⚖️ Risk Parity Solver & Race",
        "tab_backtest": "📊 Rolling OOS Backtest",
        "px_title": "Normalized Price Trajectories (Base = 100)",
        "axis_date": "Date",
        "axis_norm_px": "Normalized Price",
        "axis_ticker": "Ticker",
        "corr_title": "Annualized Correlation Matrix",
        "asset_summary": "Asset Summary",
        "col_ticker": "Ticker",
        "col_ann_ret": "Ann. Return",
        "col_ann_vol": "Ann. Vol",
        "col_sharpe": "Sharpe (rf=0)",
        "m_explained": "Explained Variance (Top-k)",
        "m_kappa_exact": "Exact κ(H̃(x*))",
        "m_kappa_bound": "Thm. 3.1 Bound κ_tight",
        "m_trunc_rc": "Truncated RC Max Error",
        "scree_title": "Empirical Covariance Scree Plot (Blue: Retained k={k}, Orange: Tail E)",
        "scree_yaxis": "Eigenvalue (log scale)",
        "thm_header": "Live Theorem Verification",
        "thm_body": (
            "* **Theorem 3.1 (One-Sided Spectral Bound):**  \n"
            "  `κ_exact = {kappa_exact}` ≤ `κ_tight = {kappa_bound}` "
            "(`μ_min = {mu_min}`, `μ_max = {mu_max}`).  \n"
            "  Because `E >= 0` by construction, $\\mu_{{\\min}} \\ge 0$ unconditionally.\n"
            "* **Theorem 5.1 (First-Order Truncation Sensitivity):**  \n"
            "  Discarding residual tail $E$ shifts the exact Spinu solution by "
            "`||x*(E) - x0*||₂ = {exact_shift}`, while the closed-form IFT prediction "
            "`||M(x0*)⁻¹ E x0*||₂` yields **`{ift_shift}`**.\n"
            "* **Average Inner PCG Steps:**  \n"
            "  `{avg_pcg}` steps per outer Newton iteration."
        ),
        "race_header": "Live Solver Comparison",
        "col_solver": "Solver",
        "col_time_ms": "Time (ms)",
        "col_outer": "Outer Iters / Sweeps",
        "col_pcg": "Total PCG Steps",
        "col_barrier": "Barrier Norm",
        "col_max_rc": "Max |RC_i - b_i|",
        "strat_eq": "Equal Weight (1/N)",
        "strat_rp": "Risk Parity (Woodbury-PCG)",
        "strat_iv": "Inverse Volatility",
        "chart_weights_title": "Portfolio Capital Weights (%)",
        "chart_weights_y": "Weight (%)",
        "chart_rc_title": "Relative Risk Contributions (%)",
        "chart_rc_y": "Risk Contribution (%)",
        "target_bi": "Target b_i",
        "bt_short_err": "Selected history ({days} days) is too short for rolling window {lookback}.",
        "bt_title": "Out-of-Sample Cumulative Wealth (Window={lookback}d, Rebalance={rebal}d)",
        "bt_yaxis": "Cumulative Wealth (Start = 1.0)",
        "col_strategy": "Strategy",
        "col_max_dd": "Max Drawdown",
    },
    "zh-CN": {
        "title": "⚖️ lowrank-rp：实时市场风险平价与因子预条件实验平台",
        "caption": "基于真实股票/ETF 协方差矩阵的结构化 Newton-PCG 与 QR-SVD 风险平价优化 ($\\Sigma = D + UU^\\top + E$)。",
        "lang_label": "Language / 语言 / 語言",
        "sec_universe": "1. 市场资产池",
        "preset_label": "预设资产池",
        "preset_all_weather": "全天候多资产 ETF（8 只）",
        "preset_sectors": "美股 11 大行业 SPDR ETF",
        "preset_megacap": "美股头部权重股（15 只）",
        "preset_custom": "自定义代码",
        "custom_tickers_label": "股票/ETF 代码（英文逗号分隔）",
        "period_label": "历史区间",
        "shrinkage_label": "对角收缩系数 δ",
        "sec_precond": "2. 因子预条件参数",
        "k_rank_label": "因子秩 k（用于构造 U）",
        "tol_label": "目标障碍残差精度",
        "sec_backtest": "3. 回测参数",
        "lookback_label": "滚动估计窗口（交易日）",
        "rebal_label": "调仓频率",
        "rebal_fmt": "每 {d} 个交易日",
        "live_status": "已加载 Yahoo Finance 实时行情：**{n} 只资产** × **{days} 个交易日**（{start} → {end}）。",
        "fallback_status": "Yahoo Finance 实时接口暂不可用，已自动切换至内置多因子离线行情。",
        "tab_trends": "📈 市场走势与相关性",
        "tab_theory": "🔬 因子拆解与定理验算",
        "tab_solver": "⚖️ 风险平价求解与竞速",
        "tab_backtest": "📊 样本外滚窗回测",
        "px_title": "归一化价格走势（基期 = 100）",
        "axis_date": "日期",
        "axis_norm_px": "归一化净值",
        "axis_ticker": "标的",
        "corr_title": "年化相关性矩阵",
        "asset_summary": "资产统计概览",
        "col_ticker": "标的",
        "col_ann_ret": "年化收益",
        "col_ann_vol": "年化波动率",
        "col_sharpe": "夏普比率 (rf=0)",
        "m_explained": "前 k 因子方差解释率",
        "m_kappa_exact": "精确条件数 κ(H̃(x*))",
        "m_kappa_bound": "定理 3.1 上界 κ_tight",
        "m_trunc_rc": "截断尾部最大 RC 误差",
        "scree_title": "经验协方差特征值碎石图（蓝：保留秩 k={k}，橙：残差尾部 E）",
        "scree_yaxis": "特征值（对数坐标）",
        "thm_header": "实时定理验证",
        "thm_body": (
            "* **定理 3.1（单侧谱界）：**  \n"
            "  `κ_exact = {kappa_exact}` ≤ `κ_tight = {kappa_bound}` "
            "（`μ_min = {mu_min}`，`μ_max = {mu_max}`）。  \n"
            "  由于分解构造保证 `E >= 0`，$\\mu_{{\\min}} \\ge 0$ 无条件成立。\n"
            "* **定理 5.1（一阶截断敏感度）：**  \n"
            "  丢弃残差尾部 $E$ 导致的精确 Spinu 解偏移为 `||x*(E) - x0*||₂ = {exact_shift}`，"
            "闭式隐函数预测 `||M(x0*)⁻¹ E x0*||₂` 为 **`{ift_shift}`**。\n"
            "* **平均内层 PCG 步数：**  \n"
            "  每个外层 Newton 步平均仅需 `{avg_pcg}` 步内层 PCG。"
        ),
        "race_header": "求解器实时性能对比",
        "col_solver": "求解器",
        "col_time_ms": "耗时 (ms)",
        "col_outer": "外层迭代 / 扫描次数",
        "col_pcg": "累计 PCG 步数",
        "col_barrier": "障碍残差范数",
        "col_max_rc": "最大 |RC_i - b_i|",
        "strat_eq": "等权组合 (1/N)",
        "strat_rp": "风险平价 (Woodbury-PCG)",
        "strat_iv": "反波动率加权",
        "chart_weights_title": "组合资金权重分布 (%)",
        "chart_weights_y": "资金权重 (%)",
        "chart_rc_title": "相对风险贡献分布 (%)",
        "chart_rc_y": "风险贡献占比 (%)",
        "target_bi": "目标预算 b_i",
        "bt_short_err": "所选历史长度（{days} 天）短于滚动窗口（{lookback} 天），请调大区间或缩小窗口。",
        "bt_title": "样本外累计净值曲线（窗口={lookback}天，调仓={rebal}天）",
        "bt_yaxis": "累计净值（起点 = 1.0）",
        "col_strategy": "策略",
        "col_max_dd": "最大回撤",
    },
    "zh-TW": {
        "title": "⚖️ lowrank-rp：即時市場風險平價與因子預條件實驗平台",
        "caption": "基於真實股票/ETF 共變異數矩陣的結構化 Newton-PCG 與 QR-SVD 風險平價最佳化 ($\\Sigma = D + UU^\\top + E$)。",
        "lang_label": "Language / 语言 / 語言",
        "sec_universe": "1. 市場資產池",
        "preset_label": "預設資產池",
        "preset_all_weather": "全天候多資產 ETF（8 檔）",
        "preset_sectors": "美股 11 大產業 SPDR ETF",
        "preset_megacap": "美股權值龍頭股（15 檔）",
        "preset_custom": "自訂代碼",
        "custom_tickers_label": "股票/ETF 代碼（半形逗號分隔）",
        "period_label": "歷史區間",
        "shrinkage_label": "對角收縮係數 δ",
        "sec_precond": "2. 因子預條件參數",
        "k_rank_label": "因子秩 k（用於建構 U）",
        "tol_label": "目標障礙殘差精度",
        "sec_backtest": "3. 回測參數",
        "lookback_label": "滾動估計視窗（交易日）",
        "rebal_label": "再平衡頻率",
        "rebal_fmt": "每 {d} 個交易日",
        "live_status": "已載入 Yahoo Finance 即時行情：**{n} 檔資產** × **{days} 個交易日**（{start} → {end}）。",
        "fallback_status": "Yahoo Finance 即時介面暫時無法連線，已自動切換至內建多因子離線行情。",
        "tab_trends": "📈 市場走勢與相關性",
        "tab_theory": "🔬 因子拆解與定理驗算",
        "tab_solver": "⚖️ 風險平價求解與競速",
        "tab_backtest": "📊 樣本外滾動回測",
        "px_title": "歸一化價格走勢（基期 = 100）",
        "axis_date": "日期",
        "axis_norm_px": "歸一化淨值",
        "axis_ticker": "標的",
        "corr_title": "年化相關性矩陣",
        "asset_summary": "資產統計概覽",
        "col_ticker": "標的",
        "col_ann_ret": "年化報酬",
        "col_ann_vol": "年化波動率",
        "col_sharpe": "夏普比率 (rf=0)",
        "m_explained": "前 k 因子變異解釋率",
        "m_kappa_exact": "精確條件數 κ(H̃(x*))",
        "m_kappa_bound": "定理 3.1 上界 κ_tight",
        "m_trunc_rc": "截斷尾部最大 RC 誤差",
        "scree_title": "經驗共變異數特徵值碎石圖（藍：保留秩 k={k}，橘：殘差尾部 E）",
        "scree_yaxis": "特徵值（對數座標）",
        "thm_header": "即時定理驗證",
        "thm_body": (
            "* **定理 3.1（單側譜界）：**  \n"
            "  `κ_exact = {kappa_exact}` ≤ `κ_tight = {kappa_bound}` "
            "（`μ_min = {mu_min}`，`μ_max = {mu_max}`）。  \n"
            "  由於分解建構保證 `E >= 0`，$\\mu_{{\\min}} \\ge 0$ 無條件成立。\n"
            "* **定理 5.1（一階截斷敏感度）：**  \n"
            "  捨棄殘差尾部 $E$ 造成的精確 Spinu 解偏移為 `||x*(E) - x0*||₂ = {exact_shift}`，"
            "閉式隱函數預測 `||M(x0*)⁻¹ E x0*||₂` 為 **`{ift_shift}`**。\n"
            "* **平均內層 PCG 步數：**  \n"
            "  每個外層 Newton 步平均僅需 `{avg_pcg}` 步內層 PCG。"
        ),
        "race_header": "求解器即時效能比較",
        "col_solver": "求解器",
        "col_time_ms": "耗時 (ms)",
        "col_outer": "外層迭代 / 掃描次數",
        "col_pcg": "累計 PCG 步數",
        "col_barrier": "障礙殘差範數",
        "col_max_rc": "最大 |RC_i - b_i|",
        "strat_eq": "等權投資組合 (1/N)",
        "strat_rp": "風險平價 (Woodbury-PCG)",
        "strat_iv": "反波動率加權",
        "chart_weights_title": "投資組合資金權重分佈 (%)",
        "chart_weights_y": "資金權重 (%)",
        "chart_rc_title": "相對風險貢獻分佈 (%)",
        "chart_rc_y": "風險貢獻佔比 (%)",
        "target_bi": "目標預算 b_i",
        "bt_short_err": "所選歷史長度（{days} 天）短於滾動視窗（{lookback} 天），請加大區間或縮小視窗。",
        "bt_title": "樣本外累計淨值曲線（視窗={lookback}天，再平衡={rebal}天）",
        "bt_yaxis": "累計淨值（起點 = 1.0）",
        "col_strategy": "策略",
        "col_max_dd": "最大回撤",
    },
}


def t(lang: str, key: str, **kwargs: object) -> str:
    """Fetch a localized string, falling back to English when needed."""
    table = TRANSLATIONS.get(lang, TRANSLATIONS["en"])
    template = table.get(key, TRANSLATIONS["en"].get(key, key))
    return template.format(**kwargs) if kwargs else template
