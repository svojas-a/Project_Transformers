
import torch

from models.load_pretrained import load_pretrained_model
from perturbations.random_perturbation import generate_random_perturbation
from perturbations.input_perturbation import forward_with_embedding_perturbation


def main():
    # Reproducibility
    torch.manual_seed(42)

    # Load model, tokenizer and device in the correct return order
    tokenizer, model, device = load_pretrained_model()

    model = model.to(device)
    model.eval()

    # Sample inputs
    texts = [
        "This movie was surprisingly good.",
        "The acting was disappointing.",
    ]

    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    with torch.no_grad():

        # Baseline forward pass
        baseline = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        ).hidden_states

        embeddings = model.embeddings(input_ids)

        # --------------------------------------------------
        # 1. ZERO-PERTURBATION CONTROL
        # --------------------------------------------------

        zero_perturbation = torch.zeros_like(embeddings)

        zero_output = forward_with_embedding_perturbation(
            model,
            input_ids,
            attention_mask,
            zero_perturbation,
        )

        zero_errors = [
            (original - perturbed).abs().max().item()
            for original, perturbed in zip(baseline, zero_output)
        ]

        # --------------------------------------------------
        # 2. MAGNITUDE SCALING
        # --------------------------------------------------

        generator_small = torch.Generator(device=device).manual_seed(42)

        perturbation_small = generate_random_perturbation(
            embeddings,
            relative_scale=1e-3,
            attention_mask=attention_mask,
            generator=generator_small,
        )

        generator_large = torch.Generator(device=device).manual_seed(42)

        perturbation_large = generate_random_perturbation(
            embeddings,
            relative_scale=2e-3,
            attention_mask=attention_mask,
            generator=generator_large,
        )

        small_output = forward_with_embedding_perturbation(
            model,
            input_ids,
            attention_mask,
            perturbation_small,
        )

        large_output = forward_with_embedding_perturbation(
            model,
            input_ids,
            attention_mask,
            perturbation_large,
        )

        small_difference = torch.linalg.vector_norm(
            small_output[0] - baseline[0]
        ).item()

        large_difference = torch.linalg.vector_norm(
            large_output[0] - baseline[0]
        ).item()

        scaling_ratio = large_difference / max(
            small_difference, 1e-12
        )

        # --------------------------------------------------
        # 3. REPRODUCIBILITY
        # --------------------------------------------------

        generator_a = torch.Generator(device=device).manual_seed(123)
        generator_b = torch.Generator(device=device).manual_seed(123)

        noise_a = generate_random_perturbation(
            embeddings,
            relative_scale=1e-3,
            attention_mask=attention_mask,
            generator=generator_a,
        )

        noise_b = generate_random_perturbation(
            embeddings,
            relative_scale=1e-3,
            attention_mask=attention_mask,
            generator=generator_b,
        )

        reproducible = torch.equal(noise_a, noise_b)

    # ------------------------------------------------------
    # PRINT RESULTS
    # ------------------------------------------------------

    print("\n" + "=" * 50)
    print("M5.4 VALIDATION RESULTS")
    print("=" * 50)

    print("\n1. ZERO-PERTURBATION CONTROL")

    for index, error in enumerate(zero_errors):
        print(
            f"Stage {index}: "
            f"maximum absolute error = {error:.10f}"
        )

    print("\n2. MAGNITUDE SCALING")

    print(f"Small perturbation difference: {small_difference:.8f}")
    print(f"Large perturbation difference: {large_difference:.8f}")
    print(f"Scaling ratio: {scaling_ratio:.4f}")

    print("\n3. REPRODUCIBILITY")

    print(f"Identical perturbations: {reproducible}")

    # ------------------------------------------------------
    # VALIDATION ASSERTIONS
    # ------------------------------------------------------

    assert max(zero_errors) < 1e-5, (
        "Zero-perturbation control failed."
    )

    assert reproducible, (
        "Reproducibility check failed."
    )

    assert 1.8 < scaling_ratio < 2.2, (
        f"Magnitude scaling check failed. "
        f"Observed ratio: {scaling_ratio:.4f}"
    )

    print("\n" + "=" * 50)
    print("ALL M5.4 VALIDATION CHECKS PASSED")
    print("=" * 50)


if __name__ == "__main__":
    main()
