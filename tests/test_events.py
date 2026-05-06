"""Tests for nn_pooling.core.events."""

import pytest
import torch

from nn_pooling.core.events import (
    additive_extension,
    conditional,
    event_space,
    marginalize,
    update,
)
from nn_pooling.core.types import is_pmf


# ---------------------------------------------------------------------------- #
# event_space
# ---------------------------------------------------------------------------- #


@pytest.mark.parametrize("m", [0, 1, 2, 3, 5])
def test_event_space_shape(m):
    E = event_space(m)
    assert E.shape == (2**m, m)


def test_event_space_rows_are_distinct():
    E = event_space(4)
    rows = {tuple(r.tolist()) for r in E}
    assert len(rows) == 16


def test_event_space_first_row_is_empty_set():
    E = event_space(5)
    assert torch.equal(E[0], torch.zeros(5))


def test_event_space_last_row_is_full_set():
    E = event_space(5)
    assert torch.equal(E[-1], torch.ones(5))


def test_event_space_dtype_and_device_overrides():
    E = event_space(3, dtype=torch.float64)
    assert E.dtype == torch.float64


# ---------------------------------------------------------------------------- #
# additive_extension
# ---------------------------------------------------------------------------- #


def test_additive_extension_shape_unbatched():
    pmf = torch.tensor([0.2, 0.3, 0.5])
    out = additive_extension(pmf)
    assert out.shape == (8,)


def test_additive_extension_shape_batched():
    pmf = torch.full((4, 7, 3), 1.0 / 3)
    out = additive_extension(pmf)
    assert out.shape == (4, 7, 8)


def test_additive_extension_empty_event_zero_full_event_one():
    pmf = torch.tensor([0.2, 0.3, 0.5])
    out = additive_extension(pmf)
    assert out[0].item() == pytest.approx(0.0)
    assert out[-1].item() == pytest.approx(1.0)


def test_additive_extension_unit_basis_returns_event_column():
    """If pmf = e_k, the extension equals the k-th column of the event_space."""
    m = 4
    E = event_space(m)
    for k in range(m):
        ek = torch.zeros(m)
        ek[k] = 1.0
        out = additive_extension(ek)
        assert torch.allclose(out, E[:, k])


def test_additive_extension_matches_event_indicator_sum():
    """Output at event i equals sum of pmf entries inside event i."""
    pmf = torch.tensor([0.1, 0.2, 0.3, 0.4])
    E = event_space(4)
    expected = (E * pmf).sum(dim=-1)
    assert torch.allclose(additive_extension(pmf), expected)


# ---------------------------------------------------------------------------- #
# update / conditional
# ---------------------------------------------------------------------------- #


def test_update_with_uniform_likelihood_is_identity():
    pmf = torch.tensor([0.1, 0.2, 0.3, 0.4])
    L = torch.ones_like(pmf)
    out = update(pmf, L)
    assert torch.allclose(out, pmf)


def test_update_returns_pmf():
    pmf = torch.tensor([0.1, 0.2, 0.3, 0.4])
    L = torch.tensor([0.5, 1.0, 2.0, 4.0])
    out = update(pmf, L)
    assert is_pmf(out)


def test_update_proportional_to_pmf_times_likelihood():
    pmf = torch.tensor([0.1, 0.2, 0.3, 0.4])
    L = torch.tensor([0.5, 1.0, 2.0, 4.0])
    out = update(pmf, L)
    expected = pmf * L
    expected = expected / expected.sum()
    assert torch.allclose(out, expected)


def test_update_disjoint_supports_returns_zeros():
    pmf = torch.tensor([0.5, 0.5, 0.0, 0.0])
    L = torch.tensor([0.0, 0.0, 1.0, 1.0])
    out = update(pmf, L)
    assert torch.allclose(out, torch.zeros_like(pmf))


def test_update_batched():
    pmfs = torch.full((3, 4), 0.25)
    Ls = torch.tensor([[1.0, 1.0, 1.0, 1.0],
                       [1.0, 0.0, 0.0, 0.0],
                       [0.5, 1.0, 2.0, 4.0]])
    out = update(pmfs, Ls)
    assert is_pmf(out[0])
    assert is_pmf(out[1])
    assert is_pmf(out[2])
    assert torch.allclose(out[0], pmfs[0])
    assert torch.allclose(out[1], torch.tensor([1.0, 0.0, 0.0, 0.0]))


def test_conditional_on_full_set_is_identity():
    pmf = torch.tensor([0.1, 0.2, 0.3, 0.4])
    omega = torch.ones(4)
    assert torch.allclose(conditional(pmf, omega), pmf)


def test_conditional_on_singleton_returns_delta():
    pmf = torch.tensor([0.1, 0.2, 0.3, 0.4])
    e2 = torch.tensor([0.0, 0.0, 1.0, 0.0])
    out = conditional(pmf, e2)
    assert torch.allclose(out, e2)


def test_conditional_matches_update_with_indicator():
    pmf = torch.tensor([0.1, 0.2, 0.3, 0.4])
    event = torch.tensor([1.0, 0.0, 1.0, 0.0])
    assert torch.allclose(conditional(pmf, event), update(pmf, event))


def test_conditional_zero_probability_event_returns_zeros():
    pmf = torch.tensor([0.5, 0.5, 0.0, 0.0])
    event = torch.tensor([0, 0, 1, 1])
    out = conditional(pmf, event)
    assert torch.allclose(out, torch.zeros_like(pmf))


# ---------------------------------------------------------------------------- #
# marginalize
# ---------------------------------------------------------------------------- #


def test_marginalize_identity_partition():
    pmf = torch.tensor([0.1, 0.2, 0.3, 0.4])
    mapping = torch.arange(4)
    assert torch.allclose(marginalize(pmf, mapping), pmf)


def test_marginalize_to_single_block():
    pmf = torch.tensor([0.1, 0.2, 0.3, 0.4])
    mapping = torch.zeros(4, dtype=torch.long)
    out = marginalize(pmf, mapping)
    assert out.shape == (1,)
    assert out.item() == pytest.approx(1.0)


def test_marginalize_specific_partition():
    pmf = torch.tensor([0.1, 0.2, 0.3, 0.4])
    mapping = torch.tensor([0, 0, 1, 1])
    out = marginalize(pmf, mapping)
    assert torch.allclose(out, torch.tensor([0.3, 0.7]))


def test_marginalize_preserves_total_mass():
    pmf = torch.tensor([0.1, 0.2, 0.3, 0.4])
    mapping = torch.tensor([2, 0, 1, 0])
    out = marginalize(pmf, mapping)
    assert out.sum().item() == pytest.approx(1.0)


def test_marginalize_batched():
    pmfs = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]])
    mapping = torch.tensor([0, 0, 1, 1])
    out = marginalize(pmfs, mapping)
    assert out.shape == (2, 2)
    assert torch.allclose(out, torch.tensor([[0.3, 0.7], [0.7, 0.3]]))


def test_marginalize_accepts_python_list():
    pmf = torch.tensor([0.1, 0.2, 0.3, 0.4])
    out = marginalize(pmf, [0, 0, 1, 1])
    assert torch.allclose(out, torch.tensor([0.3, 0.7]))


def test_marginalize_rejects_wrong_length():
    pmf = torch.tensor([0.1, 0.2, 0.3, 0.4])
    with pytest.raises(ValueError):
        marginalize(pmf, torch.tensor([0, 0, 1]))


def test_marginalize_rejects_negative_index():
    pmf = torch.tensor([0.1, 0.2, 0.3, 0.4])
    with pytest.raises(ValueError):
        marginalize(pmf, torch.tensor([0, -1, 1, 1]))


# ---------------------------------------------------------------------------- #
# Sanity: composition
# ---------------------------------------------------------------------------- #


def test_marginalize_then_additive_extension_consistency():
    """For a partition with k blocks, marginalized mass equals additive_extension
    on the indicator of each block."""
    pmf = torch.tensor([0.1, 0.2, 0.3, 0.4])
    mapping = torch.tensor([0, 0, 1, 1])
    marg = marginalize(pmf, mapping)
    block0 = torch.tensor([1.0, 1.0, 0.0, 0.0])
    block1 = torch.tensor([0.0, 0.0, 1.0, 1.0])
    assert marg[0].item() == pytest.approx((pmf * block0).sum().item())
    assert marg[1].item() == pytest.approx((pmf * block1).sum().item())
