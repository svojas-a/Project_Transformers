
import numpy as np

from models.load_pretrained import load_pretrained_model
from data.load_datasets import load_and_tokenize

from representations.extract_hidden_states import (
    extract_sequence_representations,
    extract_token_representations,
    save_extraction
)


def main():
    tokenizer, model, device = load_pretrained_model()

    datasets = ["sst2", "mnli", "conll2003"]

    for dataset_name in datasets:
        print(f"\n{'=' * 55}")
        print(f"EXTRACTING: {dataset_name.upper()}")
        print(f"{'=' * 55}")

        result = load_and_tokenize(
            dataset_name=dataset_name,
            tokenizer=tokenizer,
            max_length=128,
            max_samples=16
        )

        label_names = None

        if dataset_name == "conll2003":
            tokenized_dataset, label_names = result
        else:
            tokenized_dataset = result

        # Use training samples for this initial extraction pilot.
        split_name = "train"
        samples = tokenized_dataset[split_name]

        if dataset_name == "conll2003":
            extracted = extract_token_representations(
                samples,
                tokenizer,
                model,
                device,
                batch_size=4
            )

            assert len(extracted["offsets"]) == len(samples) + 1
            assert extracted["offsets"][-1] == len(extracted["labels"])

        else:
            extracted = extract_sequence_representations(
                samples,
                tokenizer,
                model,
                device,
                batch_size=4
            )

            assert len(extracted["labels"]) == len(samples)

        hidden_states = extracted["hidden_states"]

        # Validate dimensions.
        assert hidden_states.ndim == 3
        assert hidden_states.shape[1] == 7
        assert hidden_states.shape[2] == 768

        # Validate numerical values.
        assert np.isfinite(hidden_states).all()

        save_extraction(
            results=extracted,
            dataset_name=dataset_name,
            split_name=split_name,
            task_type=(
                "token_classification"
                if dataset_name == "conll2003"
                else "sequence_classification"
            ),
            model=model,
            label_names=label_names
        )

        print("Representation shape:", hidden_states.shape)
        print("Labels shape:", extracted["labels"].shape)
        print("All values finite: True")
        print("EXTRACTION PASSED:", dataset_name)

    print("\nAll M3 extraction smoke tests passed!")


if __name__ == "__main__":
    main()
