import joblib
import pandas as pd
from .config import MODEL_PATH
from .explainability import reason_codes
def load_bundle(path=MODEL_PATH): return joblib.load(path)
def score_application(application,bundle=None):
    bundle=bundle or load_bundle()
    x=pd.DataFrame([application])[bundle["features"]]
    p=float(bundle["model"].predict_proba(x)[:,1][0]); t=float(bundle["threshold"])
    band="HIGH" if p>=t else ("MEDIUM" if p>=t*.65 else "LOW")
    reasons,_=reason_codes(application,bundle["model"],bundle["features"])
    return {"probability_of_default":p,"risk_band":band,"threshold":t,"reason_codes":reasons}
