
import torch

from models.load_pretrained import load_pretrained_model
from dynamics.jacobian_analysis import analyze_layer_jacobian


tokenizer, model, device = load_pretrained_model()

texts = [
    "Transformers learn contextual representations.",
    "Small perturbations can affect neural network outputs.",
]

inputs = tokenizer(
    texts,
    padding=True,
    truncation=True,
    return_tensors="pt",
).to(device)

# Extract baseline hidden states.
with torch.no_grad():
    outputs = model(**inputs, output_hidden_states=True)

hidden_states = outputs.hidden_states

# CLS-only analysis for sequence-level representations.
analysis_mask = torch.zeros_like(inputs["attention_mask"])
analysis_mask[:, 0] = 1

# Random hidden-space direction.
generator = torch.Generator(device=device)
generator.manual_seed(42)

direction = torch.randn(
    model.config.hidden_size,
    device=device,
    generator=generator,
)

for layer_index in range(6):
    result = analyze_layer_jacobian(
        model=model,
        hidden_state=hidden_states[layer_index],
        attention_mask=inputs["attention_mask"],
        direction=direction,
        layer_index=layer_index,
        analysis_mask=analysis_mask,
        finite_difference_scale=1e-3,
    )

    print(
        f"{result['layer_name']}: "
        f"JVP gain={result['mean_directional_gain']:.6f}, "
        f"FD gain={result['mean_finite_difference_gain']:.6f}, "
        f"discrepancy={result['mean_relative_discrepancy']:.6f}"
    )
