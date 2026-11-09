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
    evaluate_solution,
    gradient,
    initial_guess,
    objective,
    risk_contributions,
    spectral_bound_rho,
    weights_from_x,
)

__all__ = [
    "LowRankCovariance",
    "RiskParityProblem",
    "SolutionMetrics",
    "make_exact_low_rank",
    "make_sparse_block_perturbed",
    "make_pca_truncated",
    "make_ill_conditioned",
    "objective",
    "gradient",
    "weights_from_x",
    "risk_contributions",
    "evaluate_solution",
    "spectral_bound_rho",
    "initial_guess",
]
