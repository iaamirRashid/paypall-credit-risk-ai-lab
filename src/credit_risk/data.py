import numpy as np
import pandas as pd

FEATURES = ["annual_income","credit_score","debt_to_income","credit_utilization",
"delinquencies_24m","account_age_months","employment_years","requested_amount",
"loan_term_months","savings_balance","recent_inquiries_6m","has_prior_default"]

def generate_synthetic_data(n=12000, seed=42):
    # Reproducible synthetic applications and noisy simulated default outcomes.
    rng=np.random.default_rng(seed)
    income=np.clip(rng.lognormal(np.log(62000),.48,n),12000,350000)
    score=np.clip(rng.normal(675,68,n),300,850)
    dti=np.clip(rng.beta(2.1,4,n)*.95,.01,.95)
    util=np.clip(rng.beta(2,2.8,n),.01,1)
    delinq=np.clip(rng.poisson(.65,n),0,8)
    age=rng.integers(2,241,n)
    employment=np.clip(rng.gamma(2,3.2,n),0,35)
    amount=np.clip(rng.lognormal(np.log(9500),.72,n),500,100000)
    term=rng.choice([6,12,18,24,36,48,60],n,p=[.05,.15,.08,.24,.28,.12,.08])
    savings=np.clip(rng.lognormal(np.log(7500),1,n),0,250000)
    inquiries=np.clip(rng.poisson(1.2,n),0,10)
    prior=rng.binomial(1,.07,n)
    z=(-2.25-.0065*(score-650)+2.15*(dti-.30)+1.25*(util-.45)+.34*delinq
       -.002*(age-60)-.025*employment+.000009*(amount-9000)+.22*(term>=48)
       -.000018*savings+.16*inquiries+1.05*prior+.000004*np.maximum(amount-income*.35,0))
    p=np.clip(1/(1+np.exp(-z)),.015,.82)
    y=rng.binomial(1,p)
    return pd.DataFrame({
      "application_id":[f"APP-{i:06d}" for i in range(1,n+1)],
      "annual_income":income.round(2),"credit_score":score.round().astype(int),
      "debt_to_income":dti.round(4),"credit_utilization":util.round(4),
      "delinquencies_24m":delinq.astype(int),"account_age_months":age.astype(int),
      "employment_years":employment.round(1),"requested_amount":amount.round(2),
      "loan_term_months":term.astype(int),"savings_balance":savings.round(2),
      "recent_inquiries_6m":inquiries.astype(int),"has_prior_default":prior.astype(int),
      "default_90d":y.astype(int)})

def validate_data(df):
    required=set(FEATURES+["default_90d","application_id"])
    missing=required-set(df.columns)
    if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.application_id.duplicated().any(): raise ValueError("application_id must be unique")
    if not set(df.default_90d.dropna().unique()).issubset({0,1}): raise ValueError("Target must be binary")
    return True
