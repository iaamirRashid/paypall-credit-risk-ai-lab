import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
from credit_risk.config import DATA_DIR,DATA_PATH,ARTIFACT_DIR,REPORT_DIR,MODEL_PATH,METRICS_PATH
from credit_risk.data import generate_synthetic_data,validate_data
from credit_risk.modeling import train_models,save_metrics
import joblib,pandas as pd
for p in (DATA_DIR,ARTIFACT_DIR,REPORT_DIR): p.mkdir(exist_ok=True)
df=pd.read_csv(DATA_PATH) if DATA_PATH.exists() else generate_synthetic_data()
validate_data(df); bundle=train_models(df); joblib.dump(bundle,MODEL_PATH); save_metrics(bundle,METRICS_PATH)
print("Training complete. Selected:",bundle["model_name"]); print(json.dumps(bundle["metrics"],indent=2))
