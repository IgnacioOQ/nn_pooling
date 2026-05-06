"""Type aliases and validators for PMFs, profiles, events, and likelihood functions.

DIEPOP terminology, with tensor conventions:
    PMF        — probability mass function over m worlds, shape (..., m), sums to 1.
    Profile    — n agents' PMFs over m worlds, shape (..., n, m).
    Event      — subset of the m worlds, indicator vector in {0, 1}, shape (..., m).
    Likelihood — strictly positive function over worlds, shape (..., m), unnormalized.

The aliases are documentation: at runtime they are just `torch.Tensor`. The
`is_*` predicates are runtime checks, returning a single Python bool that is
True iff *every* slice along the trailing dim(s) satisfies the property.
"""

from __future__ import annotations

from typing import TypeAlias

import torch
from torch import Tensor

PMF: TypeAlias = Tensor
Profile: TypeAlias = Tensor
Event: TypeAlias = Tensor
Likelihood: TypeAlias = Tensor

__all__ = [
    "PMF",
    "Profile",
    "Event",
    "Likelihood",
    "is_pmf",
    "is_regular_pmf",
    "is_profile",
    "is_event",
    "is_likelihood",
]


def is_pmf(x: Tensor, *, atol: float = 1e-5, dim: int = -1) -> bool:
    """True iff every slice along `dim` is non-negative and sums to 1 within `atol`."""
    if (x < -atol).any():
        return False
    sums = x.sum(dim=dim)
    ones = torch.ones_like(sums)
    return bool(torch.allclose(sums, ones, atol=atol))


def is_regular_pmf(x: Tensor, *, eps: float = 0.0, atol: float = 1e-5, dim: int = -1) -> bool:
    """True iff `x` is a PMF with all entries strictly greater than `eps`.

    DIEPOP's geometric and multiplicative pools are defined only on regular
    profiles (P(omega) > 0 for every world).
    """
    if not is_pmf(x, atol=atol, dim=dim):
        return False
    return bool((x > eps).all())


def is_profile(x: Tensor, *, atol: float = 1e-5) -> bool:
    """True iff `x` has shape (..., n, m) and every (n, m) row is a PMF.

    A profile is the input to a pooling rule: n agents, each with a PMF over m worlds.
    """
    if x.ndim < 2:
        return False
    return is_pmf(x, atol=atol, dim=-1)


def is_event(x: Tensor) -> bool:
    """True iff every entry of `x` is 0 or 1."""
    return bool(((x == 0) | (x == 1)).all())


def is_likelihood(x: Tensor, *, eps: float = 0.0) -> bool:
    """True iff every entry of `x` is strictly greater than `eps` (DIEPOP §6)."""
    return bool((x > eps).all())
