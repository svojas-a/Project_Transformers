
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
)


ROOT_DIR = Path(__file__).resolve().parent.parent

CHECKPOINT_DIR = (
    ROOT_DIR
    / "results"
    / "processed"
    / "m8_finetuning"
    / "checkpoints"
)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_finetuned_model(
    dataset_name,
    seed,
    device=None
):
    """
    Load a fine-tuned DistilBERT checkpoint.

    Supports:
        sst2       -> Sequence classification
        mnli       -> Sequence classification
        conll2003  -> Token classification

    Returns:
        tokenizer, model, device
    """

    supported_datasets = {
        "sst2",
        "mnli",
        "conll2003"
    }

    if dataset_name not in supported_datasets:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}"
        )

    checkpoint_path = (
        CHECKPOINT_DIR
        / dataset_name
        / f"seed_{seed}"
    )

    if not checkpoint_path.is_dir():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    if not (checkpoint_path / "config.json").exists():
        raise FileNotFoundError(
            f"Missing config.json: {checkpoint_path}"
        )

    if device is None:
        device = get_device()

    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint_path)
    )

    if dataset_name == "conll2003":
        model_class = AutoModelForTokenClassification
    else:
        model_class = AutoModelForSequenceClassification

    model = model_class.from_pretrained(
        str(checkpoint_path),
        output_hidden_states=True,
        attn_implementation="eager"
    )

    model.to(device)
    model.eval()

    if model.config.num_hidden_layers != 6:
        raise ValueError(
            "Expected 6 DistilBERT transformer layers."
        )

    print("\nLoaded fine-tuned model")
    print(f"Dataset: {dataset_name}")
    print(f"Seed: {seed}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {device}")
    print(f"Hidden size: {model.config.hidden_size}")
    print(
        f"Transformer layers: "
        f"{model.config.num_hidden_layers}"
    )

    return tokenizer, model, device


if __name__ == "__main__":

    tokenizer, model, device = load_finetuned_model(
        dataset_name="sst2",
        seed=42
    )

    sample = tokenizer(
        "This is a representation extraction test.",
        return_tensors="pt"
    )

    sample = {
        key: value.to(device)
        for key, value in sample.items()
    }

    with torch.inference_mode():
        outputs = model(**sample)

    print(
        "\nNumber of hidden states:",
        len(outputs.hidden_states)
    )

    for index, hidden in enumerate(outputs.hidden_states):
        print(f"Stage {index}: {tuple(hidden.shape)}")
