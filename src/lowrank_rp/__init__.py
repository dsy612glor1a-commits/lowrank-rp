"""Structured covariance models and risk-parity metrics."""

from .problem import (
    LowRankCovariance,
    RiskParityProblem,
    make_exact_low_rank,
    make_ill_conditioned,
    make_pca_truncated,
    make_sparse_block_perturbed,
)
from .metrics import (
    SolutionMetrics,
    SpectralBoundResult,
    evaluate_solution,
    gradient,
    initial_guess,
    objective,
    risk_contributions,
    spectral_bound_analysis,
    spectral_bound_rho,
    weights_from_x,
    x_from_weights,
)

__all__ = [
    "LowRankCovariance",
    "RiskParityProblem",
    "SolutionMetrics",
    "SpectralBoundResult",
    "make_exact_low_rank",
    "make_sparse_block_perturbed",
    "make_pca_truncated",
    "make_ill_conditioned",
    "objective",
    "gradient",
    "weights_from_x",
    "x_from_weights",
    "risk_contributions",
    "evaluate_solution",
    "spectral_bound_analysis",
    "spectral_bound_rho",
    "initial_guess",
]
