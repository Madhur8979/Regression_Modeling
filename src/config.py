from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
print(f"Base Directory: {BASE_DIR}")
DATA_PROCESSED = BASE_DIR/"data"/"processed"/"loan_data_processed1.xlsx"

REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = BASE_DIR / "models"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)