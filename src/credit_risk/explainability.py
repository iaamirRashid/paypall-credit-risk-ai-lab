import pandas as pd
def reason_codes(application,model,features):
    base=float(model.predict_proba(pd.DataFrame([application])[features])[:,1][0])
    changes={"credit_score":("Lower credit score",-35),"debt_to_income":("Higher debt-to-income ratio",.08),
      "credit_utilization":("Higher credit utilization",.12),"delinquencies_24m":("Additional recent delinquency",1),
      "has_prior_default":("Prior default indicator",1),"recent_inquiries_6m":("More recent inquiries",2),
      "requested_amount":("Larger requested amount",3000),"savings_balance":("Lower savings buffer",-2000)}
    impacts=[]
    for col,(label,delta) in changes.items():
        changed=dict(application); changed[col]=max(0,changed[col]+delta)
        p=float(model.predict_proba(pd.DataFrame([changed])[features])[:,1][0])
        impacts.append({"reason":label,"risk_change":p-base})
    impacts.sort(key=lambda x:x["risk_change"],reverse=True)
    return impacts[:3],base
