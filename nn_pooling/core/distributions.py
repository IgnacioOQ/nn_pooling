"""Samplers for PMFs and likelihood functions used in profile generation.

All samplers return a tensor of shape `shape + (m,)`.

    sample_dirichlet — symmetric (or asymmetric) Dirichlet on the simplex.
                       alpha = 1 is the uniform distribution over the simplex
                       (the "Impartial Culture" analogue of Levin & Zoe);
                       alpha < 1 concentrates near vertices (peaked profiles);
                       alpha > 1 concentrates near the uniform PMF.
    sample_regular   — Dirichlet then floor-and-renormalize to guarantee
                       strictly positive PMFs (required for DIEPOP's
                       geometric and multiplicative pools).
    uniform_pmf      — exactly uniform PMF (1/m everywhere). Useful for the
                       indifference-preservation axiom.
    sample_likelihood— positive-valued likelihood functions (DIEPOP §6).
                       Sampled as exp(N(0, sigma^2)), floored at `eps`.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = [
    "sample_dirichlet",
    "sample_regular",
    "uniform_pmf",
    "sample_likelihood",
]


def _normalize_shape(shape: int | tuple[int, ...] | list[int]) -> tuple[int, ...]:
    if isinstance(shape, int):
        return (shape,)
    return tuple(shape)


def sample_dirichlet(
    m: int,
    shape: tuple[int, ...] | int = (),
    *,
    alpha: float | Tensor = 1.0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    """Sample PMFs from a (symmetric or asymmetric) Dirichlet on the m-simplex.

    Returns a tensor of shape `shape + (m,)`.
    """
    shape = _normalize_shape(shape)
    if isinstance(alpha, (int, float)):
        concentration = torch.full((m,), float(alpha), dtype=dtype, device=device)
    else:
        concentration = torch.as_tensor(alpha, dtype=dtype, device=device)
        if concentration.shape != (m,):
            raise ValueError(
                f"alpha as a tensor must have shape ({m},), got {tuple(concentration.shape)}"
            )
    if (concentration <= 0).any():
        raise ValueError("Dirichlet concentration must be strictly positive")
    dist = torch.distributions.Dirichlet(concentration)
    return dist.sample(sample_shape=torch.Size(shape))


def sample_regular(
    m: int,
    shape: tuple[int, ...] | int = (),
    *,
    alpha: float | Tensor = 1.0,
    eps: float = 1e-3,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    """Sample regular (strictly positive) PMFs.

    Draws a Dirichlet sample, floors at `eps`, then renormalizes. After the
    operation every entry is at least eps / (1 + m * eps).
    """
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    samples = sample_dirichlet(m, shape, alpha=alpha, dtype=dtype, device=device)
    samples = samples.clamp_min(eps)
    samples = samples / samples.sum(dim=-1, keepdim=True)
    return samples


def uniform_pmf(
    m: int,
    shape: tuple[int, ...] | int = (),
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    """Return the deterministic uniform PMF, broadcast to `shape + (m,)`."""
    shape = _normalize_shape(shape)
    return torch.full(shape + (m,), 1.0 / m, dtype=dtype, device=device)


def sample_likelihood(
    m: int,
    shape: tuple[int, ...] | int = (),
    *,
    sigma: float = 1.0,
    eps: float = 1e-6,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    """Sample a strictly positive (unnormalized) likelihood function on m worlds.

    Drawn as exp(N(0, sigma^2)) and floored at `eps` to guarantee positivity.
    """
    shape = _normalize_shape(shape)
    raw = torch.randn(shape + (m,), dtype=dtype, device=device) * sigma
    return torch.exp(raw).clamp_min(eps)
