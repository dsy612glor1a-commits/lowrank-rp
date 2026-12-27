# lowrank-rp

[![CI](https://github.com/dsy612glor1a-commits/lowrank-rp/actions/workflows/ci.yml/badge.svg)](https://github.com/dsy612glor1a-commits/lowrank-rp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Fast, numerically stable Risk Parity (Risk Budgeting) portfolio optimization under exact and perturbed low-rank covariance structures

$$
\Sigma=D+UU^\top+E\in\mathbb S_{++}^{n},
\qquad U\in\mathbb R^{n\times k},\quad k\ll n.
$$

Built around Spinu's strictly convex logarithmic-barrier formulation, this project extends exact Woodbury Newton methods to perturbed factor models with:

- Woodbury-preconditioned inexact Newton-PCG with Eisenstat-Walker forcing;
- an orthogonal QR-SVD structured solver that avoids Gram-matrix condition squaring;
- Numba-compiled, factor-cached CSR coordinate descent;
- a CCD4+PCG hybrid warm-start strategy.

## Key Verified Results

- **Sub-quadratic scaling (Exp. 1):** at $n=1{,}600$, $k=10$, with a CSR sector-block residual and $\mathrm{tol}=10^{-10}$, Woodbury-PCG (**3.36 ms**) and Hybrid (**3.47 ms**) outperform Dense Cholesky Newton (**403.57 ms**) by **116--120$\times$**. At $n=5{,}000$, Hybrid (**4.51 ms**) overtakes Numba CSR Factor-CCD (**6.57 ms**), while average inner PCG steps remain $1.17$--$1.60$ across the $50\times$ dimension increase.
- **Ill-conditioned stability (Exp. 3A):** against a 100-digit `Decimal` oracle, QR-SVD sustains a **$1.15\times10^{-7}$ forward error** and **$5.38\times10^{-17}$ normwise backward error** through $\sigma_1(\tilde U)=10^{10}$; Dense and standard Woodbury Cholesky fail or lose forward accuracy substantially earlier.
- **Truncation sensitivity (Exp. 2):** once pervasive modes are captured ($k\ge5$), the Theorem 5.1 first-order IFT formula tracks the exact nonlinear solution shift within **2%** at $k=20$.
- **Solver crossover:** at $n=800$, Numba CSR Factor-CCD often wins on the moderate-scale grid because of low per-sweep dispatch overhead. Hybrid wins in several loose-tolerance and extreme-budget cases. At $n=5{,}000$, Hybrid overtakes Factor-CCD in the full scaling run.

## Selected Experimental Figures

| Scaling and dimension-free PCG | Stability and solver phase diagram |
|---|---|
| ![Exp. 1](experiments/figures/exp1_scaling.png) | ![Exp. 3](experiments/figures/exp3_stability_phase.png) |

## Summary Table (Exp. 1)

| $n$ | Dense (ms) | Factor-CCD (ms) | W-PCG (ms) | Hybrid (ms) | Avg. PCG | $\kappa_2(\widetilde H(x^*))$ |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.70 | 0.23 | 0.94 | 0.75 | 1.60 | 1.013 |
| 800 | 73.67 | 1.10 | 1.41 | 1.07 | 1.40 | 1.002 |
| 1,600 | 403.57 | 2.33 | 3.36 | 3.47 | 1.40 | 1.001 |
| 3,200 | -- | 5.06 | 3.59 | 3.69 | 1.17 | 1.001 |
| 5,000 | -- | 6.57 | 6.53 | **4.51** | 1.17 | 1.000 |

The result above is an observed median, not a universal hardware guarantee. Dense Newton is intentionally capped in the full benchmark and omitted beyond $n=1{,}600$.

## Repository Structure

```text
src/lowrank_rp/
  problem.py              Structured covariance models and generators
  metrics.py              Residual, risk-budget, spectral, and error metrics
  solvers/
    base.py               Positivity-preserving Armijo line search
    dense_newton.py       Dense Newton baseline
    woodbury_newton.py    Cholesky and QR-SVD structured Newton
    woodbury_pcg.py       Inexact Newton-PCG
    factor_ccd.py         CSR Factor-CCD and Hybrid solver
experiments/
  common.py               Thread pinning, median timing, CSV and plotting
  exp1_scaling.py         Runtime and PCG scaling
  exp2_truncation_pareto.py
                          Rank trade-off and IFT sensitivity
  exp3_stability_and_phase.py
                          Stability oracle and phase diagram
  results/                CSV benchmark data
  figures/                300 DPI PDF and PNG figures
math_fomulae.tex          Theory and numerical experiments
tests/                    Solver, oracle, and cross-validation tests
```

## Quick Start

```bash
pip install -e ".[dev]"
pytest -v

# Fast verification
python -m experiments.run_all --quick

# Full publication benchmark
python -m experiments.run_all
```

Optional Palomar cross-validation:

```bash
pip install -e ".[palomar]"
pytest tests/test_palomar_crossval.py -v
```

## Live Market Dashboard

Install the optional app dependencies and launch the Streamlit dashboard:

```bash
pip install -e ".[dev,app]"
streamlit run app/dashboard.py
```

Yahoo Finance is used when available; the dashboard warns and switches to deterministic synthetic market data when live data cannot be retrieved.

I guess this is a good exercise for MATH2131 lol. Thanks AI to bring me through formulae, and transfer my thoughts and handscript into latex and more rigorous formulation.
