
from utils.config import load_config


def test_model_config():
    config = load_config("model_config.yaml")
    assert config["model"]["name"] == "distilbert-base-uncased"
    assert config["model"]["num_hidden_layers"] == 6


def test_dataset_config():
    config = load_config("dataset_config.yaml")
    assert set(config["datasets"].keys()) == {
        "sst2", "mnli", "conll2003"
    }


def test_experiment_config():
    config = load_config("experiment_config.yaml")
    assert config["experiment"]["seed"] == 42
