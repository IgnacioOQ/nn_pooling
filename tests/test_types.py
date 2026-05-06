"""Tests for nn_pooling.core.types validators."""

import pytest
import torch

from nn_pooling.core.types import (
    is_event,
    is_likelihood,
    is_pmf,
    is_profile,
    is_regular_pmf,
)


# ---------------------------------------------------------------------------- #
# is_pmf
# ---------------------------------------------------------------------------- #


def test_is_pmf_accepts_valid_pmf():
    assert is_pmf(torch.tensor([0.2, 0.3, 0.5]))


def test_is_pmf_accepts_batched_pmfs():
    pmfs = torch.tensor([[0.1, 0.9], [0.5, 0.5], [0.0, 1.0]])
    assert is_pmf(pmfs)


def test_is_pmf_rejects_unnormalized():
    assert not is_pmf(torch.tensor([0.2, 0.3, 0.6]))


def test_is_pmf_rejects_negative_entries():
    assert not is_pmf(torch.tensor([-0.1, 0.6, 0.5]))


def test_is_pmf_uniform_is_a_pmf():
    assert is_pmf(torch.full((10,), 0.1))


# ---------------------------------------------------------------------------- #
# is_regular_pmf
# ---------------------------------------------------------------------------- #


def test_is_regular_pmf_accepts_strictly_positive():
    assert is_regular_pmf(torch.tensor([0.2, 0.3, 0.5]))


def test_is_regular_pmf_rejects_zero_entries():
    assert not is_regular_pmf(torch.tensor([0.0, 0.5, 0.5]))


def test_is_regular_pmf_eps_threshold():
    pmf = torch.tensor([0.001, 0.499, 0.5])
    assert is_regular_pmf(pmf, eps=0.0)
    assert not is_regular_pmf(pmf, eps=0.01)


# ---------------------------------------------------------------------------- #
# is_profile
# ---------------------------------------------------------------------------- #


def test_is_profile_accepts_n_by_m():
    profile = torch.tensor([[0.2, 0.8], [0.5, 0.5], [0.1, 0.9]])
    assert is_profile(profile)


def test_is_profile_accepts_batched_profile():
    batch = torch.full((4, 3, 5), 0.2)
    assert is_profile(batch)


def test_is_profile_rejects_1d_pmf():
    assert not is_profile(torch.tensor([0.5, 0.5]))


def test_is_profile_rejects_unnormalized_rows():
    bad = torch.tensor([[0.5, 0.5], [0.7, 0.7]])
    assert not is_profile(bad)


# ---------------------------------------------------------------------------- #
# is_event, is_likelihood
# ---------------------------------------------------------------------------- #


def test_is_event_accepts_binary():
    assert is_event(torch.tensor([0, 1, 1, 0]))
    assert is_event(torch.tensor([[0.0, 1.0], [1.0, 0.0]]))


def test_is_event_rejects_non_binary():
    assert not is_event(torch.tensor([0.0, 0.5, 1.0]))


def test_is_likelihood_accepts_strictly_positive():
    assert is_likelihood(torch.tensor([0.1, 2.0, 5.0]))


def test_is_likelihood_rejects_zero_entries():
    assert not is_likelihood(torch.tensor([0.0, 1.0, 2.0]))


def test_is_likelihood_rejects_negative():
    assert not is_likelihood(torch.tensor([-0.1, 1.0, 2.0]))
