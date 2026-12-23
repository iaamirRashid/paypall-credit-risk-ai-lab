from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
POLICY_PATH = ROOT / "docs" / "RISK_POLICY_HANDBOOK.md"
DATA_PATH = DATA_DIR / "synthetic_credit_applications.csv"
MODEL_PATH = ARTIFACT_DIR / "credit_risk_model.joblib"
METRICS_PATH = REPORT_DIR / "model_metrics.json"
