# lowrank-rp
[![Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://lowrank-rp.streamlit.app)

[![CI](https://github.com/dsy612glor1a-commits/lowrank-rp/actions/workflows/ci.yml/badge.svg)](https://github.com/dsy612glor1a-commits/lowrank-rp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Fast, numerically stable Risk Parity (Risk Budgeting) portfolio optimization under exact and perturbed low-rank covariance structures $\Sigma = D + UU^\top + E \in \mathbb{S}_{++}^n$ ($k \ll n$).

Built around Spinu's strictly convex logarithmic barrier formulation and inspired by Prof. Daniel Palomar's portfolio optimization research, this project combines a **Woodbury-preconditioned Galerkin Inexact Newton-PCG** solver, an economic **QR-SVD structured solver**, a **Numba-compiled $\mathcal{O}(nk + \mathrm{nnz}(E))$ CSR factor-cached coordinate descent** baseline, and an interactive **Streamlit live-market dashboard**.

---

## Key Verified Results

* **Sub-Quadratic Scaling (Exp 1):** At $n=1{,}600$ ($k=10$, CSR sector-block residual, $\mathrm{tol}=10^{-10}$), Woodbury-PCG (**1.33 ms**) and Hybrid (**1.05 ms**) achieve **307×–387× speedup** over Dense Cholesky Newton (**407.87 ms**), already surpassing Numba CSR Factor-CCD (**1.57 ms**). At $n=5{,}000$, Hybrid (**2.54 ms**) and Woodbury-PCG (**3.19 ms**) beat Factor-CCD (**4.73 ms**) by **1.86×** and **1.48×**, while average inner PCG steps stay strictly $\mathcal{O}(1)$ (`1.60 → 1.17`).
* **Ill-Conditioned Stability vs. 100-Digit Oracle (Exp 3A):** On factor systems up to $\sigma_1(\tilde{U}) = 10^{10}$, Dense Cholesky and standard capacitance Woodbury suffer $\kappa^2$ breakdown by $\sigma_1 = 10^8$ (`3.10e-1` / `1.02e-2`) and fail at $\sigma_1 = 10^9$ (`LinAlgError`), whereas QR-SVD sustains **`1.15e-7` forward error** and **`5.38e-17` normwise backward error**.
* **First-Order Truncation Sensitivity (Exp 2):** Once pervasive modes are captured ($k \ge 5$), Theorem 5.1's closed-form Implicit Function Theorem formula predicts exact nonlinear solution shifts within **< 2%** at $k = 20$ (`1.61e-2` predicted vs. `1.58e-2` exact).
* **External Cross-Validation & CI:** Verified against Palomar's official `riskparityportfolio` documentation fixture (`< 1e-7`), independent non-Spinu primal SciPy `SLSQP`, and optional live `riskparityportfolio.vanilla.design` / `RiskParityPortfolio` SCA parity tests. GitHub Actions runs the test suite on Python 3.10–3.12.

---

## Interactive Live Market Dashboard

`app/dashboard.py` connects the core solvers to live equity and ETF prices via `yfinance`, with deterministic offline fallback if Yahoo Finance data cannot be retrieved:

* **Market Trends & Correlation:** Live normalized trajectories and annualized correlation heatmaps for All-Weather ETFs, US Sector SPDRs, Mega-Cap Equities, or custom ticker lists.
* **Live Theorem Verification:** Adjust factor rank $k$ and shrinkage $\delta$ to inspect empirical eigenvalue scree plots, verify Theorem 3.1 ($\kappa_{\mathrm{exact}} \le \kappa_{\mathrm{tight}}$), and measure Theorem 5.1 truncation shifts.
* **Solver Race & Risk Allocation:** Compare Dense Newton, Woodbury-PCG, Factor-CCD, and Hybrid runtimes alongside Equal Weight ($1/N$) vs. Risk Parity weights and risk contributions.
* **Rolling Out-of-Sample Backtest:** Compare Risk Parity, Equal Weight, and Inverse Volatility on annualized return, volatility, Sharpe ratio, and maximum drawdown.

---

## Selected Experimental Figures

| Scaling & Dimension-Free PCG (Exp 1) | Stability & Solver Phase Diagram (Exp 3) |
|---|---|
| ![Exp 1 Scaling](experiments/figures/exp1_scaling.png) | ![Exp 3 Stability & Phase](experiments/figures/exp3_stability_phase.png) |

### Summary Table (Exp 1, Single-Threaded 5-Trial Median)

| $n$ | Dense (ms) | Factor-CCD (ms) | W-PCG (ms) | Hybrid (ms) | Avg. PCG | $\kappa_2(\widetilde{H}(x^*))$ |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.58 | 0.19 | 0.65 | 0.83 | 1.60 | 1.013 |
| 800 | 48.93 | 0.81 | 0.97 | 0.87 | 1.40 | 1.002 |
| 1,600 | 407.87 | 1.57 | **1.33** | **1.05** | 1.40 | 1.001 |
| 3,200 | — | 3.00 | 2.32 | 2.11 | 1.17 | 1.001 |
| 5,000 | — | 4.73 | 3.19 | **2.54** | 1.17 | 1.000 |

> **Honest Crossover Finding (Exp 3B):** At moderate scale ($n = 800$) with well-conditioned blocks, LLVM-compiled Numba CSR Factor-CCD wins 19 of 20 `(budget_ratio, tol)` grid cells due to minimal per-sweep dispatch overhead, with Hybrid edging ahead at `(1, 1e-10)` (`1.04×`) and consistently improving over cold-start W-PCG before overtaking CCD globally for $n \ge 1{,}600$ (`1.48×–1.86×` at $n = 5{,}000$).

---

## Repository Structure

```text
src/lowrank_rp/
  problem.py              # Structured Sigma = D + U U^T + E & 4 financial generators
  metrics.py              # Congruence-invariant barrier norm, Rayleigh spectral bounds, bwd/fwd errors
  market_data.py          # Shrunk PD estimation, PSD-tail decomposition, yfinance & rolling backtest
  solvers/
    base.py               # Cancellation-reduced positivity-preserving Armijo line search
    dense_newton.py       # O(n^3) Dense Cholesky Newton baseline
    woodbury_newton.py    # O(nk^2) Cholesky & QR-SVD structured Newton solvers
    woodbury_pcg.py       # Woodbury-preconditioned Galerkin Newton-PCG (two-stage M^{-1} stopping)
    factor_ccd.py         # Numba O(nk + nnz(E)) CSR Factor-CCD + Hybrid warm-start
app/
  dashboard.py            # 4-tab Streamlit live market & rolling backtest dashboard
  i18n.py                 # Dashboard localization strings
math_fomulae.tex          # Complete proofs (Thm. 3.1, Thm. 4.1, Cor. 4.2, Thm. 5.1) & experiments
experiments/              # Single-threaded reproducible scripts, CSV results & 300 DPI figures
tests/                    # Solver, cross-solver, market-data, 100-digit oracle & Palomar tests
.github/workflows/ci.yml  # Python 3.10–3.12 test matrix & experiment smoke check
requirements.txt          # Dashboard and editable local-package installation
```

---

## Quick Start

### 1. Core Library, Tests & Benchmarks

```bash
pip install -e ".[dev]"
pytest -v

# Fast smoke run (~15s) or full publication benchmarks
python -m experiments.run_all --quick
python -m experiments.run_all
```

### 2. Launch the Interactive Live-Market Dashboard

```bash
pip install -r requirements.txt
# or: pip install -e ".[dev,app]"

python -m streamlit run app/dashboard.py
```

### 3. Optional Live Cross-Validation with Palomar's `riskparityportfolio`

```bash
pip install -e ".[palomar]"
pytest tests/test_palomar_crossval.py -v
```
## Ending
All the last, well done. Interestingly the essay originated from an idea by me in October when delve into the latent space of world model, which was not intended for finance first. 

Then I came up with that why not deploy the idea of lowrank-rp in finance? Thus I discussed with several Gen-AI, and extended the plain formulae into a small essay, refining many assertions and developing rigor. 

It is not perfect, but it teaches me much of the world of finance and math, and the art of human-AI orchestration which I'm convinced that is most significant in this era.
