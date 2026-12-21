"""Shared output, plotting, and timing helpers for numerical experiments."""

from __future__ import annotations

import csv
import os
import statistics
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import TypeVar

for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_variable] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"

T = TypeVar("T")


def ensure_output_dirs() -> tuple[Path, Path]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR, FIGURES_DIR


def configure_plot_style() -> None:
    """Apply consistent publication-oriented Matplotlib styling."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.0,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "lines.linewidth": 1.8,
            "lines.markersize": 5.5,
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
        }
    )


def save_csv(
    path: Path,
    fieldnames: list[str],
    rows: Iterable[Mapping[str, object]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_median_trials(
    fn: Callable[[], T],
    time_getter: Callable[[T], float],
    n_trials: int = 5,
) -> tuple[T, float, float, float]:
    """Return the result nearest the median time and the median/min/max times."""
    if n_trials <= 0:
        raise ValueError("n_trials must be positive.")
    results = [fn() for _ in range(n_trials)]
    times = [float(time_getter(result)) for result in results]
    median_time = statistics.median(times)
    median_index = min(range(n_trials), key=lambda index: abs(times[index] - median_time))
    return results[median_index], median_time, min(times), max(times)


def save_figure(fig: plt.Figure, stem: str) -> None:
    ensure_output_dirs()
    fig.savefig(FIGURES_DIR / f"{stem}.pdf")
    fig.savefig(FIGURES_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
