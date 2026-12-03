
import pytest
import torch

from dynamics.amplification import measure_perturbation_propagation


def make_hidden_states(scale=1.0):
    base = torch.tensor([
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        [[2.0, 0.0], [0.0, 2.0], [0.0, 0.0]],
    ])

    return tuple(base * scale for _ in range(7))


def test_returns_seven_stages():
    original = make_hidden_states()
    perturbed = tuple(state + 0.01 for state in original)
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]])

    result = measure_perturbation_propagation(
        original, perturbed, mask
    )

    assert len(result["stage_names"]) == 7
    assert len(result["summary"]) == 6

    for metric in result["summary"].values():
        assert metric.shape == (7,)

    assert result["per_example"]["relative_difference"].shape == (2, 7)

def test_zero_perturbation_has_unit_amplification():
    original = make_hidden_states()
    result = measure_perturbation_propagation(
        original, original, torch.ones(2, 3)
    )

    assert torch.all(result["per_example"]["amplification"] == 0)


def test_constant_perturbation_has_unit_amplification():
    original = make_hidden_states()
    perturbed = tuple(state + 0.01 for state in original)

    result = measure_perturbation_propagation(
        original, perturbed, torch.ones(2, 3)
    )

    amplification = result["per_example"]["amplification"]
    assert torch.allclose(
        amplification,
        torch.ones_like(amplification),
        atol=1e-5,
    )


def test_padding_is_excluded():
    original = make_hidden_states()
    perturbed = []

    for state in original:
        changed = state.clone()
        changed[1, 2] = 10000.0
        perturbed.append(changed)

    mask = torch.tensor([[1, 1, 1], [1, 1, 0]])

    result = measure_perturbation_propagation(
        original, tuple(perturbed), mask
    )

    assert torch.allclose(
        result["per_example"]["relative_difference"][0],
        result["per_example"]["relative_difference"][1],
        atol=1e-5,
    )


def test_invalid_number_of_stages():
    with pytest.raises(ValueError):
        measure_perturbation_propagation(
            [torch.zeros(1, 2, 3)],
            [torch.zeros(1, 2, 3)],
            torch.ones(1, 2),
        )


def test_mismatched_shapes():
    original = make_hidden_states()
    perturbed = list(make_hidden_states())
    perturbed[3] = torch.zeros(1, 2, 3)

    with pytest.raises(ValueError):
        measure_perturbation_propagation(
            original, tuple(perturbed), torch.ones(2, 3)
        )

