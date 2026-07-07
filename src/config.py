from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "26-29_09_2017_KCL"
CACHE_DIR = ROOT / "cache"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
LOGS_DIR = OUTPUTS_DIR / "logs"

SEED = 7
SAMPLE_RATE = 22050
SEGMENT_SECONDS = 5.0
OVERLAP = 0.5
AMP_MAX = 0.9
N_FOLDS = 3
EPOCHS = 5
PATIENCE = 4

for path in [CACHE_DIR, OUTPUTS_DIR, FIGURES_DIR, MODELS_DIR, LOGS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("PYTHONHASHSEED", str(SEED))
