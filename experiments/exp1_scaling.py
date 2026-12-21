"""Scaling study for dense and structured risk-parity solvers."""

from __future__ import annotations

import argparse
import math

import experiments.common as common

import matplotlib.pyplot as plt
import numpy as np

from lowrank_rp import (
    make_sparse_block_perturbed,
    solve_dense_newton,
    solve_factor_ccd,
    solve_hybrid_pcg,
    solve_woodbury_pcg,
    spectral_bound_analysis,
    warmup_numba,
)


def run(quick: bool = False) -> None:
    results_dir, _ = common.ensure_output_dirs()
    common.configure_plot_style()
    warmup_numba()

    dimensions = [100, 200, 400, 800, 1600] if quick else [
        100,
        200,
        400,
        800,
        1600,
        3200,
        5000,
    ]
    dense_cap = 800 if quick else 1600
    n_trials = 3 if quick else 5
    rank = 10
    block_size = 20
    tolerance = 1e-10

    rows: list[dict[str, object]] = []
    print(
        "=== Exp 1: Sparse sector-block scaling "
        f"(k={rank}, tol={tolerance:.0e}) ==="
    )

    for n in dimensions:
        problem = make_sparse_block_perturbed(
            n=n,
            k=rank,
            n_blocks=max(1, n // block_size),
            block_strength=0.65,
            mode="heterogeneous",
            seed=100 + n,
        )

        dense_ms = dense_min_ms = dense_max_ms = math.nan
        dense_converged: bool | None = None
        if n <= dense_cap:
            dense_result, dense_time, dense_min, dense_max = (
                common.run_median_trials(
                    lambda: solve_dense_newton(problem, tol=tolerance),
                    lambda result: result.wall_time_sec,
                    n_trials,
                )
            )
            dense_ms, dense_min_ms, dense_max_ms = (
                dense_time * 1e3,
                dense_min * 1e3,
                dense_max * 1e3,
            )
            dense_converged = dense_result.converged

        ccd_result, ccd_time, ccd_min, ccd_max = common.run_median_trials(
            lambda: solve_factor_ccd(
                problem, tol=tolerance, max_sweeps=4000, check_every=10
            ),
            lambda result: result.wall_time_sec,
            n_trials,
        )
        pcg_result, pcg_time, pcg_min, pcg_max = common.run_median_trials(
            lambda: solve_woodbury_pcg(
                problem, forcing="eisenstat_walker", tol=tolerance
            ),
            lambda result: result.wall_time_sec,
            n_trials,
        )
        hybrid_result, hybrid_time, hybrid_min, hybrid_max = (
            common.run_median_trials(
                lambda: solve_hybrid_pcg(problem, ccd_sweeps=4, tol=tolerance),
                lambda result: result.wall_time_sec,
                n_trials,
            )
        )

        spectral = spectral_bound_analysis(
            problem, pcg_result.x, method="dense" if n <= 400 else "lanczos"
        )
        average_pcg = pcg_result.pcg_iters_total / max(1, pcg_result.iterations)
        row: dict[str, object] = {
            "n": n,
            "k": rank,
            "nnz_E": int(problem.cov.E.nnz),
            "dense_ms": dense_ms,
            "dense_min_ms": dense_min_ms,
            "dense_max_ms": dense_max_ms,
            "dense_converged": dense_converged,
            "ccd_ms": ccd_time * 1e3,
            "ccd_min_ms": ccd_min * 1e3,
            "ccd_max_ms": ccd_max * 1e3,
            "ccd_converged": ccd_result.converged,
            "pcg_ms": pcg_time * 1e3,
            "pcg_min_ms": pcg_min * 1e3,
            "pcg_max_ms": pcg_max * 1e3,
            "pcg_converged": pcg_result.converged,
            "hybrid_ms": hybrid_time * 1e3,
            "hybrid_min_ms": hybrid_min * 1e3,
            "hybrid_max_ms": hybrid_max * 1e3,
            "hybrid_converged": hybrid_result.converged,
            "pcg_outer_iters": pcg_result.iterations,
            "pcg_avg_inner": average_pcg,
            "ccd_sweeps": ccd_result.iterations,
            "kappa_exact": spectral.kappa_exact,
            "kappa_tight_bound": spectral.kappa_tight_bound,
            "pcg_rc_max_err": pcg_result.metrics.rc_max_err,
            "pcg_barrier_norm": pcg_result.metrics.barrier_grad_norm,
        }
        rows.append(row)
        print(
            f"  n={n:4d} | Dense={dense_ms:8.2f} ms | "
            f"CCD={ccd_time * 1e3:7.2f} ms ({ccd_result.iterations:4d} sweeps) "
            f"| W-PCG={pcg_time * 1e3:7.2f} ms "
            f"({average_pcg:.2f} PCG/outer) | Hybrid={hybrid_time * 1e3:7.2f} ms "
            f"| kappa={spectral.kappa_exact:.2f} <= {spectral.kappa_tight_bound:.2f}"
        )

    common.save_csv(results_dir / "exp1_scaling.csv", list(rows[0]), rows)

    ns = np.asarray([row["n"] for row in rows], dtype=float)
    dense_ms = np.asarray([row["dense_ms"] for row in rows], dtype=float)
    ccd_ms = np.asarray([row["ccd_ms"] for row in rows], dtype=float)
    pcg_ms = np.asarray([row["pcg_ms"] for row in rows], dtype=float)
    hybrid_ms = np.asarray([row["hybrid_ms"] for row in rows], dtype=float)
    avg_pcg = np.asarray([row["pcg_avg_inner"] for row in rows], dtype=float)
    kappa_exact = np.asarray([row["kappa_exact"] for row in rows], dtype=float)
    kappa_bound = np.asarray(
        [row["kappa_tight_bound"] for row in rows], dtype=float
    )

    fig, (ax_time, ax_steps) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    valid_dense = np.isfinite(dense_ms)
    ax_time.loglog(
        ns[valid_dense],
        dense_ms[valid_dense],
        "o-",
        color="#d62728",
        label="Dense Newton $O(n^3)$",
    )
    for values, low_key, high_key, marker, color, label in (
        (ccd_ms, "ccd_min_ms", "ccd_max_ms", "s--", "#ff7f0e", "Factor-CCD"),
        (pcg_ms, "pcg_min_ms", "pcg_max_ms", "^-", "#1f77b4", "Woodbury-PCG (EW)"),
        (
            hybrid_ms,
            "hybrid_min_ms",
            "hybrid_max_ms",
            "D-",
            "#2ca02c",
            "Hybrid (CCD4 + PCG)",
        ),
    ):
        lower = values - np.asarray([row[low_key] for row in rows], dtype=float)
        upper = np.asarray([row[high_key] for row in rows], dtype=float) - values
        ax_time.errorbar(
            ns,
            values,
            yerr=np.vstack((np.maximum(0.0, lower), np.maximum(0.0, upper))),
            fmt=marker,
            color=color,
            capsize=2,
            label=label,
        )
    reference = pcg_ms[0] * (ns / ns[0])
    ax_time.loglog(ns, reference, ":", color="gray", alpha=0.7, label="$O(n)$")
    ax_time.set_xlabel("Number of Assets $n$")
    ax_time.set_ylabel("Median Wall-Clock Time (ms)")
    ax_time.set_title("(a) Runtime Scaling ($k=10$, CSR sector residual)")
    ax_time.legend(loc="upper left", frameon=True)

    left_lines = ax_steps.plot(
        ns, avg_pcg, "o-", color="#1f77b4", label="Average inner PCG steps"
    )
    ax_steps.set_xscale("log")
    ax_steps.set_xlabel("Number of Assets $n$")
    ax_steps.set_ylabel("Average inner PCG steps", color="#1f77b4")
    ax_steps.tick_params(axis="y", labelcolor="#1f77b4")
    ax_steps.set_ylim(bottom=0)
    right_axis = ax_steps.twinx()
    right_axis.grid(False)
    right_lines = right_axis.plot(
        ns,
        kappa_exact,
        "s--",
        color="#7f3c8d",
        label=r"Exact $\kappa_2(\widetilde{H}(x^*))$",
    )
    bound_lines = right_axis.plot(
        ns,
        kappa_bound,
        "^:",
        color="#a55194",
        label=r"Thm. 3.1 bound $\kappa_{\mathrm{tight}}(x^*)$",
    )
    right_axis.set_ylabel("Preconditioned condition number", color="#7f3c8d")
    right_axis.tick_params(axis="y", labelcolor="#7f3c8d")
    right_axis.set_ylim(bottom=0)
    ax_steps.set_title("(b) PCG steps and Theorem 3.1 spectral bound")
    lines = left_lines + right_lines + bound_lines
    ax_steps.legend(lines, [line.get_label() for line in lines], loc="best")

    fig.tight_layout()
    common.save_figure(fig, "exp1_scaling")
    print("  Saved exp1_scaling.csv and exp1_scaling.{pdf,png}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    run(quick=parser.parse_args().quick)


if __name__ == "__main__":
    main()
