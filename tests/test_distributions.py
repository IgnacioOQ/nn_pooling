"""Tests for nn_pooling.core.distributions."""

import pytest
import torch

from nn_pooling.core.distributions import (
    sample_dirichlet,
    sample_likelihood,
    sample_regular,
    uniform_pmf,
)
from nn_pooling.core.types import is_likelihood, is_pmf, is_regular_pmf


# ---------------------------------------------------------------------------- #
# sample_dirichlet
# ---------------------------------------------------------------------------- #


def test_sample_dirichlet_unbatched_shape():
    s = sample_dirichlet(7)
    assert s.shape == (7,)


def test_sample_dirichlet_batched_shape():
    s = sample_dirichlet(5, shape=(3, 4))
    assert s.shape == (3, 4, 5)


def test_sample_dirichlet_int_shape_arg():
    s = sample_dirichlet(5, shape=8)
    assert s.shape == (8, 5)


def test_sample_dirichlet_returns_pmfs():
    torch.manual_seed(0)
    s = sample_dirichlet(10, shape=(32,))
    assert is_pmf(s)


def test_sample_dirichlet_asymmetric_alpha():
    torch.manual_seed(0)
    alpha = torch.tensor([10.0, 1.0, 1.0, 1.0])
    s = sample_dirichlet(4, shape=(2000,), alpha=alpha)
    assert is_pmf(s)
    means = s.mean(dim=0)
    # First component should dominate on average (heavily concentrated alpha).
    assert means[0] > 0.5


def test_sample_dirichlet_rejects_zero_alpha():
    with pytest.raises(ValueError):
        sample_dirichlet(3, alpha=0.0)


def test_sample_dirichlet_rejects_alpha_wrong_shape():
    with pytest.raises(ValueError):
        sample_dirichlet(3, alpha=torch.tensor([1.0, 1.0]))


# ---------------------------------------------------------------------------- #
# sample_regular
# ---------------------------------------------------------------------------- #


def test_sample_regular_returns_strictly_positive():
    torch.manual_seed(0)
    # alpha=0.05 (very peaked) almost surely produces zeros without clipping.
    s = sample_regular(8, shape=(64,), alpha=0.05, eps=1e-3)
    assert is_regular_pmf(s)


def test_sample_regular_eps_floor_holds_after_renormalization():
    """After clamp + renormalize the minimum entry is at least eps / (1 + m*eps)."""
    torch.manual_seed(0)
    m, eps = 10, 1e-2
    s = sample_regular(m, shape=(128,), alpha=0.1, eps=eps)
    floor = eps / (1.0 + m * eps)
    assert (s >= floor - 1e-6).all()


def test_sample_regular_rejects_non_positive_eps():
    with pytest.raises(ValueError):
        sample_regular(5, eps=0.0)


# ---------------------------------------------------------------------------- #
# uniform_pmf
# ---------------------------------------------------------------------------- #


def test_uniform_pmf_unbatched():
    u = uniform_pmf(5)
    assert u.shape == (5,)
    assert torch.allclose(u, torch.full((5,), 0.2))


def test_uniform_pmf_batched():
    u = uniform_pmf(4, shape=(3, 2))
    assert u.shape == (3, 2, 4)
    assert torch.allclose(u, torch.full((3, 2, 4), 0.25))


def test_uniform_pmf_is_regular():
    assert is_regular_pmf(uniform_pmf(10, shape=(4,)))


# ---------------------------------------------------------------------------- #
# sample_likelihood
# ---------------------------------------------------------------------------- #


def test_sample_likelihood_shape():
    L = sample_likelihood(6, shape=(2, 3))
    assert L.shape == (2, 3, 6)


def test_sample_likelihood_strictly_positive():
    torch.manual_seed(0)
    L = sample_likelihood(8, shape=(100,))
    assert is_likelihood(L)


def test_sample_likelihood_unnormalized_in_general():
    """A likelihood is not normalized — its sums vary per row."""
    torch.manual_seed(0)
    L = sample_likelihood(8, shape=(50,), sigma=1.5)
    sums = L.sum(dim=-1)
    # Sums should not all be 1 — some spread is expected.
    assert sums.std().item() > 0.0
