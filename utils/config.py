
from pathlib import Path
import yaml


ROOT = Path(__file__).resolve().parent.parent


def load_config(filename):
    path = ROOT / "configs" / filename

    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


if __name__ == "__main__":
    model_config = load_config("model_config.yaml")
    dataset_config = load_config("dataset_config.yaml")
    experiment_config = load_config("experiment_config.yaml")

    print("Model:", model_config["model"]["name"])
    print("Datasets:", list(dataset_config["datasets"].keys()))
    print("Experiment:", experiment_config["experiment"]["name"])
