"""Structured covariance models and deterministic problem generators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
from scipy import sparse

ResidualMatrix = Union[np.ndarray, sparse.spmatrix]


@dataclass(frozen=True)
class LowRankCovariance:
    """Covariance ``diag(d) + U @ U.T + E`` without requiring dense storage."""

    d: np.ndarray
    U: np.ndarray
    E: Optional[ResidualMatrix] = None

    def __post_init__(self) -> None:
        d = np.asarray(self.d, dtype=np.float64)
        U = np.asarray(self.U, dtype=np.float64)
        if d.ndim != 1 or d.size == 0:
            raise ValueError("d must be a non-empty 1D array.")
        if np.any(~np.isfinite(d)) or np.any(d <= 0.0):
            raise ValueError("All entries of d must be finite and strictly positive.")
        if U.ndim != 2 or U.shape[0] != d.shape[0]:
            raise ValueError(f"U must have shape ({d.shape[0]}, k), got {U.shape}.")
        if np.any(~np.isfinite(U)):
            raise ValueError("U contains non-finite values.")

        object.__setattr__(self, "d", d.copy())
        object.__setattr__(self, "U", U.copy())

        if self.E is None:
            return
        n = d.shape[0]
        if self.E.shape != (n, n):
            raise ValueError(f"E must have shape ({n}, {n}), got {self.E.shape}.")
        if sparse.issparse(self.E):
            residual = self.E.tocsr().astype(np.float64)
            if np.any(~np.isfinite(residual.data)):
                raise ValueError("E contains non-finite values.")
            difference = residual - residual.T
            max_asymmetry = (
                float(np.max(np.abs(difference.data))) if difference.nnz else 0.0
            )
            scale = float(np.max(np.abs(residual.data))) if residual.nnz else 1.0
            if max_asymmetry > 1e-10 * max(1.0, scale):
                raise ValueError(
                    "Sparse E must be symmetric "
                    f"(max |E - E.T| = {max_asymmetry:.2e})."
                )
            object.__setattr__(self, "E", (0.5 * (residual + residual.T)).tocsr())
        else:
            residual = np.asarray(self.E, dtype=np.float64)
            if np.any(~np.isfinite(residual)):
                raise ValueError("E contains non-finite values.")
            max_asymmetry = float(np.max(np.abs(residual - residual.T)))
            scale = float(np.max(np.abs(residual))) if residual.size else 1.0
            if max_asymmetry > 1e-10 * max(1.0, scale):
                raise ValueError(
                    "Dense E must be symmetric "
                    f"(max |E - E.T| = {max_asymmetry:.2e})."
                )
            object.__setattr__(self, "E", 0.5 * (residual + residual.T))

    @property
    def n(self) -> int:
        return int(self.d.shape[0])

    @property
    def k(self) -> int:
        return int(self.U.shape[1])

    @property
    def has_residual(self) -> bool:
        return self.E is not None

    def matvec(self, v: np.ndarray) -> np.ndarray:
        """Compute ``Sigma @ v`` in O(n*k + nnz(E)) work."""
        vector = np.asarray(v, dtype=np.float64)
        if vector.shape != (self.n,):
            raise ValueError(f"v must have shape ({self.n},), got {vector.shape}.")
        out = self.d * vector
        if self.k:
            out += self.U @ (self.U.T @ vector)
        if self.E is not None:
            out += self.E @ vector
        return np.asarray(out).reshape(self.n)

    def diag(self) -> np.ndarray:
        """Compute the covariance diagonal in O(n*k + nnz(E))."""
        out = self.d.copy()
        if self.k:
            out += np.einsum("ij,ij->i", self.U, self.U)
        if self.E is not None:
            if sparse.issparse(self.E):
                out += self.E.diagonal()
            else:
                out += np.diag(self.E)
        return out

    def to_dense(self) -> np.ndarray:
        """Materialize the covariance matrix, primarily for tests and baselines."""
        covariance = np.diag(self.d)
        if self.k:
            covariance += self.U @ self.U.T
        if self.E is not None:
            covariance += self.E.toarray() if sparse.issparse(self.E) else self.E
        return 0.5 * (covariance + covariance.T)


@dataclass(frozen=True)
class RiskParityProblem:
    """Spinu risk-parity problem ``min 0.5*x.T*Sigma*x - sum(b*log(x))``."""

    cov: LowRankCovariance
    b: np.ndarray
    name: str = "risk_parity"

    def __post_init__(self) -> None:
        budget = np.asarray(self.b, dtype=np.float64)
        if budget.ndim != 1 or budget.shape[0] != self.cov.n:
            raise ValueError(f"b must have shape ({self.cov.n},), got {budget.shape}.")
        if np.any(~np.isfinite(budget)) or np.any(budget <= 0.0):
            raise ValueError("Risk budget b must be finite and strictly positive.")
        object.__setattr__(self, "b", budget / np.sum(budget))

    @property
    def n(self) -> int:
        return self.cov.n

    @property
    def k(self) -> int:
        return self.cov.k


def _validate_dimensions(n: int, k: int) -> None:
    if n <= 0:
        raise ValueError("n must be positive.")
    if k < 0 or k > n:
        raise ValueError("k must satisfy 0 <= k <= n.")


def _make_realistic_factors(
    rng: np.random.Generator,
    n: int,
    k: int,
    market_share: float = 0.5,
    decay: float = 1.2,
    idio_scale: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate positive idiosyncratic variances and power-law factor loadings."""
    d = rng.uniform(0.5 * idio_scale, 1.5 * idio_scale, size=n)
    if k == 0:
        return d, np.zeros((n, 0), dtype=np.float64)

    raw = np.empty((n, k), dtype=np.float64)
    raw[:, 0] = rng.uniform(0.6, 1.4, size=n)
    if k > 1:
        raw[:, 1:] = rng.standard_normal(size=(n, k - 1))
    column_norms = np.linalg.norm(raw, axis=0) / np.sqrt(n)
    raw /= np.maximum(column_norms, 1e-12)

    if k == 1:
        weights = np.ones(1, dtype=np.float64)
    else:
        tail = np.arange(1, k, dtype=np.float64) ** (-decay)
        tail *= (1.0 - market_share) / np.sum(tail)
        weights = np.concatenate(([market_share], tail))
    U = raw * np.sqrt(0.06 * weights)[None, :]
    return d, U


def make_exact_low_rank(
    n: int,
    k: int,
    seed: int = 42,
    budget_mode: str = "equal",
) -> RiskParityProblem:
    """Generate an exact low-rank factor model with ``E = None``."""
    _validate_dimensions(n, k)
    rng = np.random.default_rng(seed)
    d, U = _make_realistic_factors(rng, n, k)
    if budget_mode == "equal":
        budget = np.full(n, 1.0 / n, dtype=np.float64)
    elif budget_mode == "dirichlet":
        budget = rng.dirichlet(np.ones(n))
    else:
        raise ValueError(f"Unknown budget_mode: {budget_mode}")
    return RiskParityProblem(
        cov=LowRankCovariance(d=d, U=U),
        b=budget,
        name=f"exact_low_rank_n{n}_k{k}",
    )


def make_sparse_block_perturbed(
    n: int,
    k: int,
    n_blocks: int = 10,
    block_strength: float = 0.35,
    mode: str = "heterogeneous",
    seed: int = 42,
) -> RiskParityProblem:
    """Generate low-rank covariance with sparse symmetric industry blocks.

    ``equicorr`` creates zero-diagonal blocks with positive eigenvalues up to
    ``block_strength``. ``heterogeneous`` creates randomized rank-two block
    structure. Both modes cap the negative spectrum above -0.85 relative to D,
    preserving positive definiteness even when positive eigenvalues exceed one.
    """
    _validate_dimensions(n, k)
    if n_blocks <= 0:
        raise ValueError("n_blocks must be positive.")
    if not np.isfinite(block_strength) or block_strength < 0.0:
        raise ValueError("block_strength must be finite and non-negative.")
    if mode not in {"equicorr", "heterogeneous"}:
        raise ValueError("mode must be 'equicorr' or 'heterogeneous'.")
    rng = np.random.default_rng(seed)
    d, U = _make_realistic_factors(rng, n, k)

    blocks: list[sparse.spmatrix] = []
    for indices in np.array_split(np.arange(n), min(n_blocks, n)):
        size = len(indices)
        if size <= 1 or block_strength == 0.0:
            blocks.append(sparse.csr_matrix((size, size), dtype=np.float64))
            continue

        if mode == "equicorr":
            strength = min(block_strength, 0.85 * (size - 1))
            correlation = np.full(
                (size, size), strength / (size - 1), dtype=np.float64
            )
            np.fill_diagonal(correlation, 0.0)
        else:
            g = rng.uniform(0.4, 1.0, size=(size, 1))
            h = rng.standard_normal(size=(size, 1)) * 0.35
            correlation = g @ g.T + h @ h.T
            np.fill_diagonal(correlation, 0.0)
            eigenvalues = np.linalg.eigvalsh(correlation)
            positive_max = max(float(eigenvalues[-1]), 1e-12)
            negative_min = float(eigenvalues[0])
            scale = block_strength / positive_max
            if scale * negative_min < -0.85:
                scale = -0.85 / negative_min
            correlation *= scale

        sqrt_d = np.sqrt(d[indices])
        block = (sqrt_d[:, None] * correlation) * sqrt_d[None, :]
        blocks.append(sparse.csr_matrix(0.5 * (block + block.T)))

    residual = sparse.block_diag(blocks, format="csr", dtype=np.float64)
    return RiskParityProblem(
        cov=LowRankCovariance(d=d, U=U, E=residual),
        b=np.full(n, 1.0 / n, dtype=np.float64),
        name=f"sparse_block_{mode}_n{n}_k{k}_s{block_strength:.2f}",
    )


def make_pca_truncated(
    n: int,
    k_approx: int,
    k_true: Optional[int] = None,
    k_pervasive: int = 5,
    tail_ratio: float = 0.4,
    tail_decay: float = 1.3,
    seed: int = 42,
) -> RiskParityProblem:
    """Generate pervasive leading modes and a dimension-bounded PCA tail.

    The leading ``k_pervasive`` eigenvalues scale with n. Later eigenvalues are
    bounded by ``tail_ratio * median(d)`` and decay as a power law, keeping the
    residual spectrum stable as the number of assets grows when the pervasive
    modes are retained in ``U``.
    """
    if n <= 0:
        raise ValueError("n must be positive.")
    if k_true is None:
        k_true = min(n, max(k_approx + 15, 30))
    if not 0 <= k_approx <= k_true <= n:
        raise ValueError("Require 0 <= k_approx <= k_true <= n.")
    if k_pervasive < 0:
        raise ValueError("k_pervasive must be non-negative.")
    if not np.isfinite(tail_ratio) or tail_ratio < 0.0:
        raise ValueError("tail_ratio must be finite and non-negative.")
    if not np.isfinite(tail_decay) or tail_decay <= 0.0:
        raise ValueError("tail_decay must be finite and positive.")

    rng = np.random.default_rng(seed)
    d = rng.uniform(0.02, 0.06, size=n)
    k_pervasive = min(k_pervasive, k_true)
    basis, _ = np.linalg.qr(rng.standard_normal(size=(n, k_true)), mode="reduced")
    eigenvalues = np.empty(k_true, dtype=np.float64)
    for index in range(k_true):
        rank = index + 1
        if rank <= k_pervasive:
            eigenvalues[index] = 0.04 * n * rank ** (-1.1)
        else:
            tail_rank = rank - k_pervasive
            eigenvalues[index] = (
                tail_ratio
                * float(np.median(d))
                * tail_rank ** (-tail_decay)
            )
    factors_all = basis * np.sqrt(eigenvalues)[None, :]
    U = factors_all[:, :k_approx].copy()
    tail = factors_all[:, k_approx:]
    residual = tail @ tail.T if tail.shape[1] else None
    return RiskParityProblem(
        cov=LowRankCovariance(d=d, U=U, E=residual),
        b=np.full(n, 1.0 / n, dtype=np.float64),
        name=f"pca_trunc_n{n}_k{k_approx}_of_{k_true}",
    )


def make_ill_conditioned(
    n: int,
    k: int,
    cond_u: float = 1e6,
    budget_ratio: float = 1e5,
    seed: int = 42,
) -> RiskParityProblem:
    """Generate collinear factors and widely dispersed positive risk budgets."""
    _validate_dimensions(n, k)
    if k < 2:
        raise ValueError("make_ill_conditioned requires k >= 2.")
    if cond_u < 1.0:
        raise ValueError("cond_u must be at least 1.")
    if budget_ratio < 1.0:
        raise ValueError("budget_ratio must be at least 1.")
    rng = np.random.default_rng(seed)
    d = rng.uniform(1e-4, 1e-2, size=n)
    basis, _ = np.linalg.qr(
        rng.standard_normal(size=(n, k)), mode="reduced"
    )
    singular_values = np.geomspace(1.0, 1.0 / cond_u, num=k) * np.sqrt(n)
    rotation, _ = np.linalg.qr(rng.standard_normal(size=(k, k)))
    U = (basis * singular_values[None, :]) @ rotation
    budget = np.geomspace(1.0, 1.0 / budget_ratio, num=n)
    budget /= np.sum(budget)
    return RiskParityProblem(
        cov=LowRankCovariance(d=d, U=U),
        b=budget,
        name=f"ill_cond_n{n}_k{k}_cu{cond_u:.0e}_br{budget_ratio:.0e}",
    )
