"""Floating-point stability and solver runtime phase-diagram experiments."""

from __future__ import annotations

import argparse
from decimal import Decimal, getcontext
import math
import time

import experiments.common as common

import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg

from lowrank_rp import (
    RiskParityProblem,
    linear_system_errors,
    make_sparse_block_perturbed,
    solve_factor_ccd,
    solve_hybrid_pcg,
    solve_woodbury_pcg,
    warmup_numba,
)
from lowrank_rp.solvers import make_woodbury_solver


def _exact_decimal_ref(
    diagonal: np.ndarray,
    factors: np.ndarray,
    rhs: np.ndarray,
    precision: int = 100,
) -> np.ndarray:
    getcontext().prec = precision
    n, rank = factors.shape
    diagonal_decimal = [Decimal(value.item()) for value in diagonal]
    rhs_decimal = [Decimal(value.item()) for value in rhs]
    factors_decimal = [
        [Decimal(factors[i, j].item()) for j in range(rank)]
        for i in range(n)
    ]
    inverse_diagonal_rhs = [
        rhs_decimal[i] / diagonal_decimal[i] for i in range(n)
    ]
    capacitance = [
        [
            (Decimal(1) if row == col else Decimal(0))
            + sum(
                factors_decimal[i][row]
                * factors_decimal[i][col]
                / diagonal_decimal[i]
                for i in range(n)
            )
            for col in range(rank)
        ]
        for row in range(rank)
    ]
    projected_rhs = [
        sum(
            factors_decimal[i][row] * inverse_diagonal_rhs[i]
            for i in range(n)
        )
        for row in range(rank)
    ]
    augmented = [
        capacitance[row] + [projected_rhs[row]] for row in range(rank)
    ]
    for column in range(rank):
        pivot = max(
            range(column, rank),
            key=lambda row: abs(augmented[row][column]),
        )
        augmented[column], augmented[pivot] = (
            augmented[pivot],
            augmented[column],
        )
        for row in range(column + 1, rank):
            factor = augmented[row][column] / augmented[column][column]
            for col in range(column, rank + 1):
                augmented[row][col] -= factor * augmented[column][col]

    coefficients = [Decimal(0)] * rank
    for row in range(rank - 1, -1, -1):
        remainder = augmented[row][rank] - sum(
            augmented[row][col] * coefficients[col]
            for col in range(row + 1, rank)
        )
        coefficients[row] = remainder / augmented[row][row]
    solution = [
        (
            rhs_decimal[i]
            - sum(
                factors_decimal[i][col] * coefficients[col]
                for col in range(rank)
            )
        )
        / diagonal_decimal[i]
        for i in range(n)
    ]
    return np.asarray([float(value) for value in solution], dtype=np.float64)


def _timed_errors(solve, matrix, rhs, reference):
    started = time.perf_counter()
    solution = solve()
    errors = linear_system_errors(matrix, solution, rhs, reference)
    return errors, time.perf_counter() - started


def _record_stability_solver(
    solve,
    matrix: np.ndarray,
    rhs: np.ndarray,
    reference: np.ndarray,
    trials: int,
) -> tuple[dict[str, float], float, float, float]:
    def run_once():
        started = time.perf_counter()
        try:
            errors, _ = _timed_errors(solve, matrix, rhs, reference)
            return errors, time.perf_counter() - started
        except linalg.LinAlgError:
            return None, time.perf_counter() - started

    median_result, median_time, min_time, max_time = common.run_median_trials(
        run_once, lambda result: result[1], trials
    )
    errors = median_result[0]
    if errors is None:
        values = {
            "rel_residual": math.nan,
            "norm_backward_err": math.nan,
            "rel_forward_err": math.nan,
        }
    else:
        values = {
            "rel_residual": errors.rel_residual,
            "norm_backward_err": errors.norm_backward_err,
            "rel_forward_err": errors.rel_forward_err,
        }
    return values, median_time, min_time, max_time


def run(quick: bool = False) -> None:
    results_dir, _ = common.ensure_output_dirs()
    common.configure_plot_style()
    warmup_numba()
    trials = 2 if quick else 5

    print("=== Exp 3A: Numerical stability vs. 100-digit Decimal oracle ===")
    rng = np.random.default_rng(2026)
    n_small, rank_small = 32, 4
    diagonal = rng.uniform(0.5, 2.0, size=n_small)
    basis, _ = np.linalg.qr(
        rng.standard_normal((n_small, rank_small)), mode="reduced"
    )
    rotation, _ = np.linalg.qr(
        rng.standard_normal((rank_small, rank_small)), mode="reduced"
    )
    singular_sweeps = (
        [1e1, 1e3, 1e5, 1e7, 1e8, 1e9, 1e10]
        if quick
        else [10.0**power for power in range(1, 11)]
    )
    stability_rows: list[dict[str, object]] = []

    for largest_singular in singular_sweeps:
        singular_values = np.geomspace(largest_singular, 1.0, num=rank_small)
        factors = np.sqrt(diagonal)[:, None] * (
            (basis * singular_values[None, :]) @ rotation
        )
        matrix = np.diag(diagonal) + factors @ factors.T
        rhs_trailing = np.sqrt(diagonal) * basis[:, -1]
        reference_trailing = _exact_decimal_ref(
            diagonal, factors, rhs_trailing
        )
        rhs_dominant = np.sqrt(diagonal) * basis[:, 0]
        reference_dominant = _exact_decimal_ref(
            diagonal, factors, rhs_dominant
        )

        dense_errors, dense_time, dense_min, dense_max = _record_stability_solver(
            lambda: linalg.cho_solve(
                linalg.cho_factor(matrix, lower=True), rhs_trailing
            ),
            matrix,
            rhs_trailing,
            reference_trailing,
            trials,
        )
        cholesky_errors, cholesky_time, cholesky_min, cholesky_max = (
            _record_stability_solver(
                lambda: make_woodbury_solver(
                    diagonal,
                    factors,
                    method="cholesky",
                    fallback_to_qr=False,
                )(rhs_trailing),
                matrix,
                rhs_trailing,
                reference_trailing,
                trials,
            )
        )
        qr_errors, qr_time, qr_min, qr_max = _record_stability_solver(
            lambda: make_woodbury_solver(
                diagonal, factors, method="qr_svd"
            )(rhs_trailing),
            matrix,
            rhs_trailing,
            reference_trailing,
            trials,
        )
        dominant_qr_errors, dominant_qr_time, dominant_qr_min, dominant_qr_max = (
            _record_stability_solver(
                lambda: make_woodbury_solver(
                    diagonal, factors, method="qr_svd"
                )(rhs_dominant),
                matrix,
                rhs_dominant,
                reference_dominant,
                trials,
            )
        )
        row: dict[str, object] = {"sigma_max": largest_singular}
        for prefix, errors, median, minimum, maximum in (
            ("dense", dense_errors, dense_time, dense_min, dense_max),
            (
                "chol",
                cholesky_errors,
                cholesky_time,
                cholesky_min,
                cholesky_max,
            ),
            ("qr", qr_errors, qr_time, qr_min, qr_max),
            (
                "qr_dom",
                dominant_qr_errors,
                dominant_qr_time,
                dominant_qr_min,
                dominant_qr_max,
            ),
        ):
            row.update(
                {
                    f"{prefix}_{name}": value
                    for name, value in errors.items()
                }
            )
            row[f"{prefix}_time_sec"] = median
            row[f"{prefix}_time_min_sec"] = minimum
            row[f"{prefix}_time_max_sec"] = maximum
        stability_rows.append(row)
        print(
            f"  sigma_1={largest_singular:.0e} | "
            f"Dense fwd={dense_errors['rel_forward_err']:.2e} | "
            f"Woodbury-Chol fwd={cholesky_errors['rel_forward_err']:.2e} | "
            f"QR-SVD fwd={qr_errors['rel_forward_err']:.2e}, "
            f"bwd={qr_errors['norm_backward_err']:.2e}"
        )

    common.save_csv(
        results_dir / "exp3a_stability.csv", list(stability_rows[0]), stability_rows
    )

    print("\n=== Exp 3B: CCD vs. Newton-PCG/Hybrid runtime phase diagram ===")
    n_phase = 400 if quick else 800
    rank_phase = 8
    base_problem = make_sparse_block_perturbed(
        n=n_phase,
        k=rank_phase,
        n_blocks=n_phase // 20,
        block_strength=0.65,
        mode="heterogeneous",
        seed=303,
    )
    tolerances = (
        [1e-4, 1e-7, 1e-10, 1e-12]
        if quick
        else [1e-4, 1e-6, 1e-8, 1e-10, 1e-12]
    )
    budget_ratios = [1.0, 1e2, 1e4, 1e6]
    phase_trials = 2 if quick else 3
    phase_rows: list[dict[str, object]] = []
    speedup_grid = np.zeros((len(budget_ratios), len(tolerances)))

    for row_index, budget_ratio in enumerate(budget_ratios):
        budgets = np.geomspace(1.0, 1.0 / budget_ratio, num=n_phase)
        problem = RiskParityProblem(
            cov=base_problem.cov,
            b=budgets,
            name=f"phase_br{budget_ratio:.0e}",
        )
        preconditioner = "qr_svd" if budget_ratio >= 1e4 else "cholesky"

        for column_index, tolerance in enumerate(tolerances):
            ccd_result, ccd_time, ccd_min, ccd_max = common.run_median_trials(
                lambda: solve_factor_ccd(
                    problem,
                    tol=tolerance,
                    max_sweeps=6000,
                    check_every=10,
                ),
                lambda result: result.wall_time_sec,
                phase_trials,
            )
            pcg_result, pcg_time, pcg_min, pcg_max = common.run_median_trials(
                lambda: solve_woodbury_pcg(
                    problem,
                    precond_method=preconditioner,
                    tol=tolerance,
                ),
                lambda result: result.wall_time_sec,
                phase_trials,
            )
            hybrid_result, hybrid_time, hybrid_min, hybrid_max = (
                common.run_median_trials(
                    lambda: solve_hybrid_pcg(
                        problem,
                        ccd_sweeps=4,
                        precond_method=preconditioner,
                        tol=tolerance,
                    ),
                    lambda result: result.wall_time_sec,
                    phase_trials,
                )
            )
            best_newton_time = min(pcg_time, hybrid_time)
            speedup = ccd_time / max(best_newton_time, 1e-12)
            speedup_grid[row_index, column_index] = speedup
            winner = (
                "CCD"
                if speedup < 1.0
                else ("Hybrid" if hybrid_time < pcg_time else "W-PCG")
            )
            phase_rows.append(
                {
                    "budget_ratio": budget_ratio,
                    "tol": tolerance,
                    "ccd_ms": ccd_time * 1e3,
                    "ccd_min_ms": ccd_min * 1e3,
                    "ccd_max_ms": ccd_max * 1e3,
                    "ccd_converged": ccd_result.converged,
                    "ccd_sweeps": ccd_result.iterations,
                    "pcg_ms": pcg_time * 1e3,
                    "pcg_min_ms": pcg_min * 1e3,
                    "pcg_max_ms": pcg_max * 1e3,
                    "pcg_converged": pcg_result.converged,
                    "hybrid_ms": hybrid_time * 1e3,
                    "hybrid_min_ms": hybrid_min * 1e3,
                    "hybrid_max_ms": hybrid_max * 1e3,
                    "hybrid_converged": hybrid_result.converged,
                    "speedup_ccd_over_best_newton": speedup,
                    "winner": winner,
                }
            )
            print(
                f"  br={budget_ratio:6.0e} tol={tolerance:.0e} | "
                f"CCD={ccd_time * 1e3:7.2f} ms "
                f"(converged={ccd_result.converged}) | "
                f"W-PCG={pcg_time * 1e3:7.2f} ms | "
                f"Hybrid={hybrid_time * 1e3:7.2f} ms | "
                f"CCD/Newton={speedup:.2f}x ({winner})"
            )

    common.save_csv(
        results_dir / "exp3b_phase.csv", list(phase_rows[0]), phase_rows
    )

    fig, (ax_stability, ax_phase) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    sigma_values = np.asarray(
        [row["sigma_max"] for row in stability_rows], dtype=float
    )
    error_series = (
        ("dense_rel_forward_err", "o--", "#d62728", "Dense Cholesky (forward)"),
        ("chol_rel_forward_err", "s--", "#ff7f0e", "Woodbury Cholesky (forward)"),
        ("qr_rel_forward_err", "^-", "#1f77b4", "QR-SVD trailing RHS (forward)"),
        ("qr_dom_rel_forward_err", "d:", "#7f3c8d", "QR-SVD dominant RHS (forward)"),
        ("qr_dom_norm_backward_err", "v-", "#2ca02c", "QR-SVD dominant RHS (backward)"),
    )
    for field, style, color, label in error_series:
        values = np.asarray([row[field] for row in stability_rows], dtype=float)
        ax_stability.loglog(
            sigma_values,
            np.maximum(values, np.finfo(float).tiny),
            style,
            color=color,
            label=label,
        )
    ax_stability.axhline(1e-16, color="gray", linestyle=":", alpha=0.6)
    ax_stability.set_xlabel(r"Largest factor singular value $\sigma_1(\tilde U)$")
    ax_stability.set_ylabel("Error relative to 100-digit Decimal oracle")
    ax_stability.set_title("(a) Backward vs. forward stability ($n=32$, $k=4$)")
    ax_stability.legend(loc="best", fontsize=7.8, frameon=True)

    log_speedup = np.log2(np.maximum(speedup_grid, 1e-12))
    color_limit = max(1.5, float(np.max(np.abs(log_speedup))))
    image = ax_phase.imshow(
        log_speedup,
        cmap="RdBu",
        vmin=-color_limit,
        vmax=color_limit,
        aspect="auto",
        origin="lower",
    )
    ax_phase.set_xticks(range(len(tolerances)))
    ax_phase.set_xticklabels([f"{value:.0e}" for value in tolerances])
    ax_phase.set_yticks(range(len(budget_ratios)))
    ax_phase.set_yticklabels([f"{value:.0e}" for value in budget_ratios])
    ax_phase.set_xlabel(r"Target barrier tolerance $\epsilon$")
    ax_phase.set_ylabel(r"Risk-budget ratio $\max b / \min b$")
    ax_phase.set_title(f"(b) CCD/Newton speedup ($n={n_phase}$)")
    for row_index in range(len(budget_ratios)):
        for column_index in range(len(tolerances)):
            speedup = speedup_grid[row_index, column_index]
            color = (
                "white"
                if abs(log_speedup[row_index, column_index]) > 0.55 * color_limit
                else "black"
            )
            ax_phase.text(
                column_index,
                row_index,
                f"{speedup:.2f}x",
                ha="center",
                va="center",
                color=color,
                fontsize=8.5,
                fontweight="bold",
            )
    colorbar = fig.colorbar(image, ax=ax_phase, fraction=0.046, pad=0.04)
    colorbar.set_label(
        r"$\log_2(T_{\mathrm{CCD}} / T_{\mathrm{best\ Newton}})$"
        "\n(red: CCD faster; blue: Newton faster)"
    )

    fig.tight_layout()
    common.save_figure(fig, "exp3_stability_phase")
    print("  Saved exp3a_stability.csv, exp3b_phase.csv, and PDF/PNG figures")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    run(quick=parser.parse_args().quick)


if __name__ == "__main__":
    main()
