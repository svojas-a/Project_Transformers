
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

CONFIG_DIR = ROOT_DIR / "configs"
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"

RAW_RESULTS_DIR = RESULTS_DIR / "raw"
PROCESSED_RESULTS_DIR = RESULTS_DIR / "processed"
FIGURES_DIR = RESULTS_DIR / "figures"


def create_result_directories():
    for path in [
        RAW_RESULTS_DIR,
        PROCESSED_RESULTS_DIR,
        FIGURES_DIR
    ]:
        path.mkdir(parents=True, exist_ok=True)
