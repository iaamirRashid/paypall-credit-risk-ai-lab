import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
from credit_risk.config import DATA_DIR,DATA_PATH
from credit_risk.data import generate_synthetic_data,validate_data
DATA_DIR.mkdir(exist_ok=True); df=generate_synthetic_data(); validate_data(df)
df.to_csv(DATA_PATH,index=False); print(f"Generated {len(df):,} rows: {DATA_PATH}")
