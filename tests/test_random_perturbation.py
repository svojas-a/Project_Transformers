
import pytest
import torch

from perturbations.random_perturbation import (
    generate_random_perturbation,
)


def test_output_shape_and_dtype():
    x = torch.randn(2, 8, 768)

    delta = generate_random_perturbation(x, 1e-3)

    assert delta.shape == x.shape
    assert delta.dtype == x.dtype


def test_relative_magnitude():
    x = torch.randn(2, 8, 768)

    delta = generate_random_perturbation(x, 1e-3)

    original_norm = torch.linalg.vector_norm(x, dim=-1)
    delta_norm = torch.linalg.vector_norm(delta, dim=-1)

    relative_norm = delta_norm / original_norm.clamp_min(1e-12)

    assert torch.allclose(
        relative_norm,
        torch.full_like(relative_norm, 1e-3),
        atol=1e-6,
    )


def test_padding_positions_are_zero():
    x = torch.randn(2, 5, 768)

    mask = torch.tensor([
        [1, 1, 1, 0, 0],
        [1, 1, 0, 0, 0],
    ])

    delta = generate_random_perturbation(
        x,
        1e-3,
        attention_mask=mask,
    )

    assert torch.all(delta[0, 3:] == 0)
    assert torch.all(delta[1, 2:] == 0)


def test_reproducibility():
    x = torch.randn(2, 5, 768)

    generator1 = torch.Generator().manual_seed(42)
    generator2 = torch.Generator().manual_seed(42)

    delta1 = generate_random_perturbation(
        x, 1e-3, generator=generator1
    )

    delta2 = generate_random_perturbation(
        x, 1e-3, generator=generator2
    )

    assert torch.equal(delta1, delta2)


def test_invalid_magnitude():
    x = torch.randn(2, 5, 768)

    with pytest.raises(ValueError):
        generate_random_perturbation(x, 0)


def test_invalid_input_shape():
    x = torch.randn(5, 768)

    with pytest.raises(ValueError):
        generate_random_perturbation(x, 1e-3)
