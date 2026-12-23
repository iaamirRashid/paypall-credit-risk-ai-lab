import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
import joblib,pandas as pd
from credit_risk.config import MODEL_PATH,POLICY_PATH
from credit_risk.rag import PolicyRetriever
from credit_risk.agent import CreditRiskAgent
if not MODEL_PATH.exists(): raise SystemExit("Run python scripts/run_pipeline.py first.")
b=joblib.load(MODEL_PATH); row=pd.read_csv(ROOT/"data/synthetic_credit_applications.csv").iloc[0]
app={k:float(row[k]) for k in b["features"]}
out=CreditRiskAgent(b,PolicyRetriever(POLICY_PATH)).run("Review payment history and affordability",app)
print(out["answer"]); print("Tools:",out["tools_called"]); print("Retrieved:",[d["section"] for d in out["retrieved_policy"]])
