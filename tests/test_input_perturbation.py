
import pytest
import torch

from transformers import DistilBertConfig, DistilBertModel

from perturbations.input_perturbation import (
    forward_with_embedding_perturbation,
)


@pytest.fixture
def model():
    config = DistilBertConfig(
        vocab_size=100,
        max_position_embeddings=32,
        n_layers=6,
        n_heads=4,
        dim=64,
        hidden_dim=128,
        dropout=0.0,
        attention_dropout=0.0,
    )

    model = DistilBertModel(config)
    model.eval()
    return model


def test_returns_seven_hidden_states(model):
    input_ids = torch.randint(0, 100, (2, 10))
    mask = torch.ones_like(input_ids)

    embeddings = model.embeddings(input_ids)
    perturbation = torch.zeros_like(embeddings)

    with torch.no_grad():
        states = forward_with_embedding_perturbation(
            model, input_ids, mask, perturbation
        )

    assert len(states) == 7
    assert states[0].shape == (2, 10, 64)


def test_zero_perturbation_matches_baseline(model):
    input_ids = torch.randint(0, 100, (2, 10))
    mask = torch.ones_like(input_ids)

    with torch.no_grad():
        baseline = model(
            input_ids=input_ids,
            attention_mask=mask,
            output_hidden_states=True,
        ).hidden_states

        embeddings = model.embeddings(input_ids)
        perturbation = torch.zeros_like(embeddings)

        perturbed = forward_with_embedding_perturbation(
            model, input_ids, mask, perturbation
        )

    for original, modified in zip(baseline, perturbed):
        assert torch.allclose(original, modified, atol=1e-6)


def test_perturbation_changes_embedding_state(model):
    input_ids = torch.randint(0, 100, (2, 10))
    mask = torch.ones_like(input_ids)

    embeddings = model.embeddings(input_ids)
    perturbation = torch.randn_like(embeddings) * 1e-3

    with torch.no_grad():
        states = forward_with_embedding_perturbation(
            model, input_ids, mask, perturbation
        )

    assert torch.allclose(
        states[0], embeddings + perturbation, atol=1e-6
    )


def test_original_model_parameters_unchanged(model):
    input_ids = torch.randint(0, 100, (2, 10))
    mask = torch.ones_like(input_ids)

    before = {
        key: value.clone()
        for key, value in model.state_dict().items()
    }

    embeddings = model.embeddings(input_ids)
    perturbation = torch.randn_like(embeddings) * 1e-3

    with torch.no_grad():
        forward_with_embedding_perturbation(
            model, input_ids, mask, perturbation
        )

    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key])


def test_invalid_perturbation_shape(model):
    input_ids = torch.randint(0, 100, (2, 10))
    mask = torch.ones_like(input_ids)

    wrong_shape = torch.randn(2, 10, 32)

    with pytest.raises(ValueError):
        forward_with_embedding_perturbation(
            model, input_ids, mask, wrong_shape
        )
