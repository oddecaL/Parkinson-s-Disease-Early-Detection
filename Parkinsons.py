from pathlib import Path
import importlib
import sys
import subprocess

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

REQUIRED_PACKAGES = [
    "numpy",
    "pandas",
    "librosa",
    "soundfile",
    "sklearn",
    "matplotlib",
    "seaborn",
    "tqdm",
    "spafe",
]


def ensure_dependencies() -> None:
    missing = []
    for package in REQUIRED_PACKAGES:
        try:
            importlib.import_module(package)
        except Exception:
            missing.append(package)

    if missing:
        print("Missing required packages:", ", ".join(missing))
        print("Install them with: pip install -r requirements.txt")
        raise SystemExit(1)


if __name__ == "__main__":
    ensure_dependencies()
    from train import run_experiment

    for dataset in ["RD", "SD"]:
        result = run_experiment(dataset)
        print(f"{dataset}: {result['metrics']}")
