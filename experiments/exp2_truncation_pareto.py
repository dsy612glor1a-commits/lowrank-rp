"""Preconditioner-rank Pareto and truncation-sensitivity study."""

from __future__ import annotations

import argparse

import experiments.common as common

import matplotlib.pyplot as plt
import numpy as np

from lowrank_rp import (
    make_pca_truncated,
    solve_woodbury_newton,
    solve_woodbury_pcg,
    spectral_bound_analysis,
)
from lowrank_rp.solvers import make_woodbury_solver


def run(quick: bool = False) -> None:
    results_dir, _ = common.ensure_output_dirs()
    common.configure_plot_style()

    n = 300 if quick else 600
    true_rank = 30 if quick else 40
    ranks = (
        [0, 2, 4, 6, 8, 12, 16, 24, 30]
        if quick
        else [0, 2, 4, 5, 6, 8, 10, 15, 20, 30, 40]
    )
    n_trials = 3 if quick else 5
    tolerance = 1e-11
    rows: list[dict[str, object]] = []

    print(
        f"=== Exp 2: Preconditioner rank and truncation IFT "
        f"(n={n}, true rank={true_rank}) ==="
    )
    for rank in ranks:
        problem = make_pca_truncated(
            n=n,
            k_approx=rank,
            k_true=true_rank,
            k_pervasive=5,
            tail_ratio=1.2,
            tail_decay=1.1,
            seed=2026,
        )
        pcg_result, pcg_time, pcg_min, pcg_max = common.run_median_trials(
            lambda: solve_woodbury_pcg(
                problem, forcing="eisenstat_walker", tol=tolerance
            ),
            lambda result: result.wall_time_sec,
            n_trials,
        )
        trunc_result, trunc_time, trunc_min, trunc_max = (
            common.run_median_trials(
                lambda: solve_woodbury_newton(
                    problem, method="qr_svd", ignore_residual=True, tol=1e-13
                ),
                lambda result: result.wall_time_sec,
                n_trials,
            )
        )

        x0 = trunc_result.x
        if problem.cov.E is not None:
            diagonal = problem.cov.d + problem.b / (x0 * x0)
            solve_m0 = make_woodbury_solver(
                diagonal, problem.cov.U, method="qr_svd"
            )
            predicted_shift = float(
                np.linalg.norm(-solve_m0(problem.cov.E @ x0), ord=2)
            )
            residual_norm = float(np.linalg.norm(problem.cov.E, ord=2))
        else:
            predicted_shift = 0.0
            residual_norm = 0.0

        exact_shift = float(np.linalg.norm(pcg_result.x - x0, ord=2))
        spectral = spectral_bound_analysis(
            problem, pcg_result.x, method="dense" if n <= 800 else "lanczos"
        )
        average_pcg = pcg_result.pcg_iters_total / max(
            1, pcg_result.iterations
        )
        row: dict[str, object] = {
            "k": rank,
            "pcg_ms": pcg_time * 1e3,
            "pcg_min_ms": pcg_min * 1e3,
            "pcg_max_ms": pcg_max * 1e3,
            "pcg_converged": pcg_result.converged,
            "trunc_newton_ms": trunc_time * 1e3,
            "trunc_newton_min_ms": trunc_min * 1e3,
            "trunc_newton_max_ms": trunc_max * 1e3,
            "trunc_converged": trunc_result.converged,
            "pcg_outer_iters": pcg_result.iterations,
            "pcg_total_inner": pcg_result.pcg_iters_total,
            "pcg_avg_inner": average_pcg,
            "kappa_exact": spectral.kappa_exact,
            "kappa_tight_bound": spectral.kappa_tight_bound,
            "tail_norm_2": residual_norm,
            "trunc_rc_max_err": trunc_result.metrics.rc_max_err,
            "exact_x_shift": exact_shift,
            "ift_pred_shift": predicted_shift,
        }
        rows.append(row)
        print(
            f"  k={rank:2d} | PCG={pcg_time * 1e3:7.2f} ms "
            f"| total PCG={pcg_result.pcg_iters_total:4d} "
            f"| kappa={spectral.kappa_exact:6.2f} "
            f"| trunc RC err={trunc_result.metrics.rc_max_err:.2e} "
            f"| shift={exact_shift:.2e}, IFT={predicted_shift:.2e}"
        )

    common.save_csv(results_dir / "exp2_truncation_pareto.csv", list(rows[0]), rows)

    rank_values = np.asarray([row["k"] for row in rows], dtype=float)
    pcg_ms = np.asarray([row["pcg_ms"] for row in rows], dtype=float)
    average_pcg = np.asarray([row["pcg_avg_inner"] for row in rows], dtype=float)
    rc_error = np.asarray([row["trunc_rc_max_err"] for row in rows], dtype=float)
    exact_shift = np.asarray([row["exact_x_shift"] for row in rows], dtype=float)
    predicted_shift = np.asarray(
        [row["ift_pred_shift"] for row in rows], dtype=float
    )

    fig, (ax_time, ax_error) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    pcg_min = np.asarray([row["pcg_min_ms"] for row in rows], dtype=float)
    pcg_max = np.asarray([row["pcg_max_ms"] for row in rows], dtype=float)
    ax_time.errorbar(
        rank_values,
        pcg_ms,
        yerr=np.vstack(
            (np.maximum(0.0, pcg_ms - pcg_min), np.maximum(0.0, pcg_max - pcg_ms))
        ),
        fmt="o-",
        color="#1f77b4",
        capsize=2,
        label="Woodbury-PCG runtime",
    )
    best_index = int(np.argmin(pcg_ms))
    ax_time.scatter(
        [rank_values[best_index]],
        [pcg_ms[best_index]],
        color="#d62728",
        s=75,
        zorder=5,
        label=f"Minimum observed time: $k={int(rank_values[best_index])}$",
    )
    ax_time.set_xlabel("Preconditioner rank $k$")
    ax_time.set_ylabel("Median wall-clock time (ms)")
    ax_time.set_title(f"(a) Runtime / rank trade-off ($n={n}$)")
    right_axis = ax_time.twinx()
    right_axis.grid(False)
    inner_lines = right_axis.plot(
        rank_values,
        average_pcg,
        "s--",
        color="#ff7f0e",
        label="Average inner PCG steps / Newton iteration",
    )
    right_axis.set_ylabel("Average inner PCG steps", color="#ff7f0e")
    right_axis.tick_params(axis="y", labelcolor="#ff7f0e")
    left_handles, left_labels = ax_time.get_legend_handles_labels()
    right_handles, right_labels = right_axis.get_legend_handles_labels()
    ax_time.legend(
        left_handles + right_handles,
        left_labels + right_labels,
        loc="best",
        frameon=True,
    )

    mask = rank_values < true_rank
    ax_error.semilogy(
        rank_values[mask],
        exact_shift[mask],
        "o-",
        color="#2ca02c",
        label=r"True solution shift $\|x^*(E_k)-x_0^*\|_2$",
    )
    ax_error.semilogy(
        rank_values[mask],
        predicted_shift[mask],
        "x--",
        color="#1f77b4",
        markersize=7,
        label=r"First-order IFT $\|M(x_0^*)^{-1}E_kx_0^*\|_2$",
    )
    ax_error.semilogy(
        rank_values[mask],
        rc_error[mask],
        "s:",
        color="#d62728",
        label=r"True-covariance $\max_i|\mathrm{RRC}_i(w_0^*)-b_i|$",
    )
    ax_error.set_xlabel("Retained factor rank $k$")
    ax_error.set_ylabel("Error / shift magnitude (log scale)")
    ax_error.set_title("(b) Truncation distortion and IFT accuracy")
    ax_error.legend(loc="best", frameon=True)

    fig.tight_layout()
    common.save_figure(fig, "exp2_truncation_pareto")
    print("  Saved exp2_truncation_pareto.csv and matching PDF/PNG figures")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    run(quick=parser.parse_args().quick)


if __name__ == "__main__":
    main()
