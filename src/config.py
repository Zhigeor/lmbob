"""Global paths and constants for the XCELERATE metrix case solution."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Single place where data path is configured (can be overridden via CLI --data)
DATA = REPO_ROOT / "xcelerate-metrix-case" / "xcelerate-metrix-case" / "data"
OUT = REPO_ROOT / "submission"
EDA_OUT = REPO_ROOT / "eda" / "artifacts"

HIST_START = "2025-12-01"
HIST_END = "2026-11-29"
MAX_NEW_PER_REP = 15
SEED = 42

ARTIFACTS = REPO_ROOT / "artifacts"   # промежуточные файлы, не коммитим
N_THREADS = 4                         # фиксировано: одинаковый ответ на любом ПК
N_CATEGORIES = 6                      # до 6 на товар + KA
N_SEEDS = 5                           # усреднение CatBoost по сидам SEED..SEED+4 (детерминировано)
