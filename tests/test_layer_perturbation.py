
import pytest
import torch

from models.load_pretrained import load_pretrained_model
from perturbations.layer_perturbation import (
    forward_with_layer_perturbation,
)


@pytest.fixture(scope="module")
def model_setup():
    tokenizer, model, device = load_pretrained_model()
    return tokenizer, model, device


@pytest.mark.parametrize("injection_stage", range(7))
def test_layer_perturbation_returns_seven_states(
    model_setup,
    injection_stage,
):
    tokenizer, model, device = model_setup

    inputs = tokenizer(
        ["This is a test sentence."],
        return_tensors="pt",
    ).to(device)

    perturbation = torch.randn(
        1,
        inputs["input_ids"].shape[1],
        768,
        device=device,
    ) * 1e-3

    states = forward_with_layer_perturbation(
        model,
        inputs["input_ids"],
        inputs["attention_mask"],
        perturbation,
        injection_stage,
    )

    assert len(states) == 7
    assert all(state.shape[-1] == 768 for state in states)


def test_zero_perturbation_matches_standard_forward(model_setup):
    tokenizer, model, device = model_setup

    inputs = tokenizer(
        ["This is a test sentence."],
        return_tensors="pt",
    ).to(device)

    perturbation = torch.zeros(
        1,
        inputs["input_ids"].shape[1],
        768,
        device=device,
    )

    with torch.no_grad():
        expected = model(
            **inputs,
            output_hidden_states=True,
        ).hidden_states

        actual = forward_with_layer_perturbation(
            model,
            inputs["input_ids"],
            inputs["attention_mask"],
            perturbation,
            injection_stage=3,
        )

    for expected_state, actual_state in zip(expected, actual):
        assert torch.allclose(
            expected_state,
            actual_state,
            atol=1e-5,
            rtol=1e-5,
        )


def test_states_before_injection_are_unchanged(model_setup):
    tokenizer, model, device = model_setup

    inputs = tokenizer(
        ["This is a test sentence."],
        return_tensors="pt",
    ).to(device)

    perturbation = torch.randn(
        1,
        inputs["input_ids"].shape[1],
        768,
        device=device,
    ) * 1e-3

    with torch.no_grad():
        baseline = model(
            **inputs,
            output_hidden_states=True,
        ).hidden_states

        perturbed = forward_with_layer_perturbation(
            model,
            inputs["input_ids"],
            inputs["attention_mask"],
            perturbation,
            injection_stage=3,
        )

    for stage in range(3):
        assert torch.allclose(
            baseline[stage],
            perturbed[stage],
            atol=1e-5,
            rtol=1e-5,
        )

    assert not torch.allclose(baseline[3], perturbed[3])


def test_invalid_injection_stage_rejected(model_setup):
    tokenizer, model, device = model_setup

    inputs = tokenizer(
        ["Test."],
        return_tensors="pt",
    ).to(device)

    perturbation = torch.zeros(
        1,
        inputs["input_ids"].shape[1],
        768,
        device=device,
    )

    with pytest.raises(ValueError):
        forward_with_layer_perturbation(
            model,
            inputs["input_ids"],
            inputs["attention_mask"],
            perturbation,
            injection_stage=7,
        )
