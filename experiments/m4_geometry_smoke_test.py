
import numpy as np

from utils.paths import RAW_RESULTS_DIR
from representations.dimensional_collapse import analyze_hidden_states


def main():
    datasets = ["sst2", "mnli", "conll2003"]

    for dataset_name in datasets:
        print(f"\n{'=' * 60}")
        print(f"GEOMETRY ANALYSIS: {dataset_name.upper()}")
        print(f"{'=' * 60}")

        file_path = (
            RAW_RESULTS_DIR
            / "representations"
            / f"{dataset_name}_train_pretrained.npz"
        )

        data = np.load(file_path)

        hidden_states = data["hidden_states"]

        print("Input shape:", hidden_states.shape)

        results = analyze_hidden_states(hidden_states)

        assert len(results) == 7

        for result in results:
            assert result["effective_rank"] >= 0
            assert result["stable_rank"] >= 0
            assert result["participation_ratio"] >= 0

        print(f"\n{dataset_name}: geometry analysis passed!")


if __name__ == "__main__":
    main()
