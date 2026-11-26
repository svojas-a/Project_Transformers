
import torch

from models.load_pretrained import load_pretrained_model
from data.load_datasets import load_and_tokenize


def test_dataset(dataset_name, tokenizer, model, device):
    print(f"\n{'=' * 50}")
    print(f"Testing: {dataset_name}")
    print(f"{'=' * 50}")

    result = load_and_tokenize(
        dataset_name=dataset_name,
        tokenizer=tokenizer,
        max_length=128,
        max_samples=16
    )

    if dataset_name == "conll2003":
        tokenized_dataset, label_names = result
        print("NER labels:", label_names)
    else:
        tokenized_dataset = result

    # Select an appropriate validation split.
    if dataset_name == "sst2":
        split = "validation"
    elif dataset_name == "mnli":
        split = "validation_matched"
    else:
        split = "validation"

    samples = tokenized_dataset[split]

    print("Split:", split)
    print("Number of samples:", len(samples))

    # Construct a small batch containing only model inputs.
    features = [
        {
            "input_ids": sample["input_ids"],
            "attention_mask": sample["attention_mask"]
        }
        for sample in samples.select(range(min(4, len(samples))))
    ]

    batch = tokenizer.pad(
        features,
        padding=True,
        return_tensors="pt"
    )

    batch = {
        key: value.to(device)
        for key, value in batch.items()
    }

    with torch.no_grad():
        outputs = model(**batch)

    print("Input shape:", batch["input_ids"].shape)
    print("Final hidden state:", outputs.last_hidden_state.shape)
    print("Hidden-state count:", len(outputs.hidden_states))

    assert len(outputs.hidden_states) == 7
    assert outputs.last_hidden_state.shape[-1] == 768

    print("PASS:", dataset_name)


def main():
    tokenizer, model, device = load_pretrained_model()

    for dataset_name in ["sst2", "mnli", "conll2003"]:
        test_dataset(
            dataset_name,
            tokenizer,
            model,
            device
        )

    print("\nAll M2 smoke tests passed!")


if __name__ == "__main__":
    main()
