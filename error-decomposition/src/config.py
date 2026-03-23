from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data/raw/input.csv"
OUTPUT_TABLE_DIR = BASE_DIR / "outputs/tables"
OUTPUT_FIGURE_DIR = BASE_DIR / "outputs/figures"

OUTPUT_TABLE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FIGURE_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CLUSTER_RANDOM_STATE = 123
MAX_FEATURES = 10
TEST_SIZE = 0.25

# ============================
# TASK & MODEL
# ============================
TASK_TYPE = "classification"
MODEL_NAME = "xgb"

# Monotone constraints (XGB only)
MONOTONE_CONSTRAINTS = "(0,0,0,0,0,0,0,0,0,0)"
