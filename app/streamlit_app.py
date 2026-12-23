import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
import streamlit as st,pandas as pd,plotly.express as px,joblib
from credit_risk.config import DATA_PATH,MODEL_PATH,METRICS_PATH,POLICY_PATH
from credit_risk.data import generate_synthetic_data
from credit_risk.modeling import train_models, save_metrics
from credit_risk.service import score_application
from credit_risk.rag import PolicyRetriever
from credit_risk.agent import CreditRiskAgent
st.set_page_config(page_title="Credit Risk AI Lab",page_icon="📊",layout="wide")
st.title("Credit Risk AI Lab")
st.caption("Synthetic fintech ML prototype · evaluation · explainable scoring · local retrieval agent")
st.warning("Educational demo only. Synthetic data and outputs are not suitable for real credit decisions.")
# Create required directories
for folder in [DATA_PATH.parent, MODEL_PATH.parent, METRICS_PATH.parent]:
    folder.mkdir(parents=True, exist_ok=True)

# Load or generate synthetic data
if DATA_PATH.exists():
    df = pd.read_csv(DATA_PATH)
else:
    df = generate_synthetic_data()
    df.to_csv(DATA_PATH, index=False)

# Train model automatically when deployed for the first time
if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    with st.spinner("Training credit risk models. Please wait..."):
        bundle = train_models(df)
        joblib.dump(bundle, MODEL_PATH)
        save_metrics(bundle, METRICS_PATH)
else:
    bundle = joblib.load(MODEL_PATH)

metrics = json.loads(METRICS_PATH.read_text())["metrics"]
tabs=st.tabs(["Overview","Model evaluation","Risk simulator","AI risk analyst","About"])
with tabs[0]:
    a,b,c,d=st.columns(4); a.metric("Applications",f"{len(df):,}"); b.metric("Synthetic default rate",f"{df.default_90d.mean():.1%}")
    c.metric("Selected model",bundle["model_name"]); d.metric("Holdout rows",bundle["test_rows"])
    x,y=st.columns(2)
    x.plotly_chart(px.histogram(df,x="credit_score",color="default_90d",barmode="overlay",title="Credit score by target"),use_container_width=True)
    y.plotly_chart(px.histogram(df,x="debt_to_income",color="default_90d",barmode="overlay",title="DTI by target"),use_container_width=True)
    st.dataframe(df.head(15),use_container_width=True)
with tabs[1]:
    table=pd.DataFrame([{"Model":n,**{k:v[k] for k in ["roc_auc","pr_auc","precision","recall","f1","brier_score","threshold"]}} for n,v in metrics.items()])
    st.dataframe(table.set_index("Model").style.format("{:.3f}"),use_container_width=True)
    m=metrics[bundle["model_name"]]; st.plotly_chart(px.imshow([[m["tn"],m["fp"]],[m["fn"],m["tp"]]],text_auto=True,
      x=["Predicted non-default","Predicted default"],y=["Actual non-default","Actual default"],title="Holdout confusion matrix"),use_container_width=True)
    st.json(m)
with tabs[2]:
    st.subheader("Illustrative application scoring")
    c1,c2,c3=st.columns(3)
    income=c1.number_input("Annual income",12000,350000,65000,1000); score=c1.slider("Credit score",300,850,660)
    dti=c1.slider("Debt-to-income",.01,.95,.32); util=c1.slider("Credit utilization",.01,1.,.42)
    delinq=c2.slider("Delinquencies (24m)",0,8,1); age=c2.slider("Account age (months)",2,240,72)
    emp=c2.slider("Employment years",0.,35.,5.); amount=c2.number_input("Requested amount",500,100000,12000,500)
    term=c3.selectbox("Term (months)",[6,12,18,24,36,48,60],index=4); savings=c3.number_input("Savings",0,250000,8000,500)
    inquiries=c3.slider("Recent inquiries (6m)",0,10,1); prior=c3.selectbox("Prior default indicator",[0,1])
    app={"annual_income":income,"credit_score":score,"debt_to_income":dti,"credit_utilization":util,
      "delinquencies_24m":delinq,"account_age_months":age,"employment_years":emp,"requested_amount":amount,
      "loan_term_months":term,"savings_balance":savings,"recent_inquiries_6m":inquiries,"has_prior_default":prior}
    if st.button("Assess illustrative risk",type="primary"):
        r=score_application(app,bundle); st.metric("Estimated synthetic default probability",f"{r['probability_of_default']:.1%}")
        st.subheader("Demo risk band: "+r["risk_band"]); st.caption(f"Threshold: {r['threshold']:.3f}")
        st.write("Perturbation-based reason codes (not causal/SHAP explanations):"); st.dataframe(pd.DataFrame(r["reason_codes"]))
with tabs[3]:
    st.write("A local deterministic agent invokes scoring and policy retrieval. No external LLM/API is used.")
    q=st.text_input("Ask a question","What should be reviewed for this application?")
    row=df.iloc[0]; app={k:float(row[k]) for k in bundle["features"]}
    if st.button("Run risk analyst agent"):
        out=CreditRiskAgent(bundle,PolicyRetriever(POLICY_PATH)).run(q,app); st.info(out["answer"])
        st.write("Tool calls:",out["tools_called"]); st.dataframe(pd.DataFrame(out["reason_codes"]))
        for item in out["retrieved_policy"]:
            with st.expander(f"{item['section']} · relevance {item['score']:.3f}"): st.write(item["text"])
        st.caption(out["disclaimer"])
with tabs[4]:
    st.markdown("**Scope:** synthetic default-risk prototype. Includes supervised ML, thresholding, evaluation, sensitivity reason codes, TF-IDF retrieval, and deterministic tool use. Does not include PayPal data, a hosted LLM, fine-tuning, GraphRAG, or regulatory certification.")
