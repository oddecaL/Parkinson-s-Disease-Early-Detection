from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from train import run_experiment

if __name__ == "__main__":
    for dataset in ["RD", "SD"]:
        result = run_experiment(dataset)
        print(f"{dataset}: {result['metrics']}")
