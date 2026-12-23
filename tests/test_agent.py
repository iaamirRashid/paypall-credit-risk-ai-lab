import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from credit_risk.data import generate_synthetic_data
from credit_risk.modeling import train_models
from credit_risk.rag import PolicyRetriever
from credit_risk.agent import CreditRiskAgent
from credit_risk.config import POLICY_PATH
def test_agent():
    df=generate_synthetic_data(900,8); b=train_models(df)
    row=df.iloc[0]; app={k:float(row[k]) for k in b["features"]}
    out=CreditRiskAgent(b,PolicyRetriever(POLICY_PATH)).run("payment history review",app)
    assert out["tools_called"]==["score_application","retrieve_risk_policy"]
    assert 0<=out["probability_of_default"]<=1
    assert out["risk_band"] in {"LOW","MEDIUM","HIGH"}
