"""Event-space construction, additive extension, Bayesian update, conditioning, marginalization.

Replaces the loops in `extend_pmf_additive`, `generate_and_extend`, and
`compute_posterior_given_event` from the legacy notebook with vectorized
operations.

Conventions:
    pmf        : shape (..., m)         — PMF over m worlds
    event      : shape (..., m)         — {0,1} indicator vector
    likelihood : shape (..., m)         — strictly positive function
    event_space(m) : shape (2^m, m)     — all binary subsets of {0,...,m-1}
"""

from __future__ import annotations

import itertools

import torch
from torch import Tensor

__all__ = [
    "event_space",
    "additive_extension",
    "update",
    "conditional",
    "marginalize",
]


_EVENT_SPACE_CACHE: dict[int, Tensor] = {}


def event_space(
    m: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """All 2^m binary subsets of an m-world space.

    Returns a tensor of shape (2^m, m) where row i is the indicator vector of
    the i-th subset of {0, ..., m-1}, in lexicographic order: row 0 is the
    empty set ∅ and row 2^m - 1 is the full set Ω.
    """
    if m < 0:
        raise ValueError(f"m must be non-negative, got {m}")
    if m not in _EVENT_SPACE_CACHE:
        bits = list(itertools.product((0, 1), repeat=m))
        _EVENT_SPACE_CACHE[m] = torch.tensor(bits, dtype=torch.float32)
    return _EVENT_SPACE_CACHE[m].to(device=device, dtype=dtype)


def additive_extension(pmf: Tensor) -> Tensor:
    """Extend a PMF over m worlds to event probabilities over all 2^m events.

    For input shape (..., m), returns shape (..., 2^m). The output at event
    index `i` is the sum of `pmf` over the worlds belonging to event `i`,
    i.e. the natural extension of a PMF on Ω to a probability measure on 2^Ω.
    """
    m = pmf.shape[-1]
    E = event_space(m, device=pmf.device, dtype=pmf.dtype)  # (2^m, m)
    return pmf @ E.T  # (..., 2^m)


def update(pmf: Tensor, likelihood: Tensor) -> Tensor:
    """Bayesian update of a PMF given a likelihood function (DIEPOP eq. 2):

        P^L(omega) ∝ P(omega) · L(omega)

    Both inputs have shape (..., m); broadcasting follows torch's rules. The
    likelihood need not be normalized. If the resulting unnormalized vector is
    identically zero (disjoint supports), this returns zeros rather than NaN.
    """
    numerator = pmf * likelihood
    denom = numerator.sum(dim=-1, keepdim=True)
    safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
    return torch.where(denom > 0, numerator / safe_denom, torch.zeros_like(numerator))


def conditional(pmf: Tensor, event: Tensor) -> Tensor:
    """Condition a PMF on an event represented by a binary indicator vector.

    Special case of `update` where the likelihood is a {0,1} indicator. If
    `event` is the full set Ω (all ones), this returns `pmf` unchanged. If
    `pmf` puts zero probability on `event`, returns zeros.
    """
    return update(pmf, event.to(pmf.dtype))


def marginalize(pmf: Tensor, mapping: Tensor) -> Tensor:
    """Marginalize a PMF onto a coarsened world space.

    `mapping` is a 1-D long tensor of length m assigning each world to one of
    k coarse worlds (values in {0, ..., k-1}). The marginal PMF on the coarse
    space has

        output[..., j] = sum of pmf[..., i] over i with mapping[i] == j.

    Used by the marginalization axiom (DIEPOP §4 fn 6, McConway 1981).
    """
    if not isinstance(mapping, Tensor):
        mapping = torch.as_tensor(mapping)
    mapping = mapping.to(device=pmf.device, dtype=torch.long)
    if mapping.ndim != 1:
        raise ValueError(f"mapping must be 1-D, got shape {tuple(mapping.shape)}")
    m = pmf.shape[-1]
    if mapping.shape[0] != m:
        raise ValueError(f"mapping length {mapping.shape[0]} does not match pmf size {m}")
    if (mapping < 0).any():
        raise ValueError("mapping must contain non-negative indices")
    k = int(mapping.max().item()) + 1
    out_shape = pmf.shape[:-1] + (k,)
    index = mapping.expand(pmf.shape)  # broadcast leading dims
    out = torch.zeros(out_shape, dtype=pmf.dtype, device=pmf.device)
    out.scatter_add_(dim=-1, index=index, src=pmf)
    return out
