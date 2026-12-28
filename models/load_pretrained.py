
import torch
from transformers import AutoModel, AutoTokenizer


MODEL_NAME = "distilbert-base-uncased"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_pretrained_model(model_name=MODEL_NAME):
    """
    Load pretrained DistilBERT and its tokenizer.

    Returns:
        tokenizer
        model
        device
    """
    device = get_device()

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModel.from_pretrained(
        model_name,
        output_hidden_states=True,
        attn_implementation="eager"
    )

    model.to(device)
    model.eval()

    print(f"Loaded model: {model_name}")
    print(f"Device: {device}")
    print(f"Hidden size: {model.config.hidden_size}")
    print(f"Transformer layers: {model.config.num_hidden_layers}")

    return tokenizer, model, device


if __name__ == "__main__":
    tokenizer, model, device = load_pretrained_model()

    sample_text = "Dimensional collapse in transformer representations."

    inputs = tokenizer(
        sample_text,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    print("\nInput shape:", inputs["input_ids"].shape)
    print("Final hidden state:", outputs.last_hidden_state.shape)
    print("Number of hidden states:", len(outputs.hidden_states))

    for i, hidden_state in enumerate(outputs.hidden_states):
        print(f"Hidden state {i}: {hidden_state.shape}")
