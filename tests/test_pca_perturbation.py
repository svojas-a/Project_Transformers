
import numpy as np
import pytest
import torch

from perturbations.pca_perturbation import (
    load_pca_directions,
    generate_pca_perturbation,
    generate_random_direction_perturbation,
)


@pytest.fixture
def reference():
    torch.manual_seed(42)
    return torch.randn(2, 5, 768)


@pytest.fixture
def pca_file(tmp_path):
    components = np.eye(768, dtype=np.float32)

    path = tmp_path / "test_pca.npz"

    np.savez(
        path,
        components=components,
        dominant_indices=np.arange(10),
        low_variance_indices=np.arange(758, 768),
        status=np.array("fitted"),
    )

    return path


def test_load_dominant_directions(pca_file):
    directions = load_pca_directions(
        pca_file,
        "dominant",
    )

    assert directions.shape == (10, 768)
    assert torch.isfinite(directions).all()


def test_load_low_variance_directions(pca_file):
    directions = load_pca_directions(
        pca_file,
        "low_variance",
    )

    assert directions.shape == (10, 768)


def test_pca_perturbation_shape_and_dtype(reference):
    direction = torch.randn(768)

    perturbation = generate_pca_perturbation(
        reference,
        direction,
        relative_scale=1e-3,
    )

    assert perturbation.shape == reference.shape
    assert perturbation.dtype == reference.dtype


def test_pca_perturbation_relative_norm(reference):
    direction = torch.randn(768)
    scale = 1e-3

    perturbation = generate_pca_perturbation(
        reference,
        direction,
        relative_scale=scale,
    )

    actual = torch.linalg.vector_norm(
        perturbation,
        dim=-1,
    )

    expected = scale * torch.linalg.vector_norm(
        reference,
        dim=-1,
    )

    assert torch.allclose(actual, expected, atol=1e-6)


def test_padding_positions_are_zero(reference):
    mask = torch.tensor([
        [1, 1, 1, 0, 0],
        [1, 1, 0, 0, 0],
    ])

    perturbation = generate_pca_perturbation(
        reference,
        torch.randn(768),
        1e-3,
        attention_mask=mask,
    )

    assert torch.all(perturbation[mask == 0] == 0)


def test_random_direction_is_norm_matched(reference):
    generator = torch.Generator().manual_seed(42)

    perturbation = generate_random_direction_perturbation(
        reference,
        1e-3,
        generator=generator,
    )

    actual = torch.linalg.vector_norm(perturbation, dim=-1)
    expected = 1e-3 * torch.linalg.vector_norm(reference, dim=-1)

    assert torch.allclose(actual, expected, atol=1e-6)


def test_invalid_direction_dimension(reference):
    with pytest.raises(ValueError):
        generate_pca_perturbation(
            reference,
            torch.randn(100),
            1e-3,
        )


def test_zero_direction_rejected(reference):
    with pytest.raises(ValueError):
        generate_pca_perturbation(
            reference,
            torch.zeros(768),
            1e-3,
        )


def test_invalid_direction_type(pca_file):
    with pytest.raises(ValueError):
        load_pca_directions(pca_file, "random")


def test_unfitted_pca_rejected(tmp_path):
    path = tmp_path / "unfitted.npz"

    np.savez(
        path,
        components=np.eye(768, dtype=np.float32),
        dominant_indices=np.arange(10),
        low_variance_indices=np.arange(758, 768),
        status=np.array("skipped_zero_variance"),
    )

    with pytest.raises(ValueError):
        load_pca_directions(path, "dominant")
