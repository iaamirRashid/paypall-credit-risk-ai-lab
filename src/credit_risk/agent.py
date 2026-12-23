from .explainability import reason_codes
class CreditRiskAgent:
    # Transparent deterministic tool-using agent; no external LLM/API is called.
    def __init__(self,bundle,retriever): self.bundle=bundle; self.retriever=retriever
    def run(self,question,application):
        reasons,pd_default=reason_codes(application,self.bundle["model"],self.bundle["features"])
        threshold=self.bundle["threshold"]
        band="HIGH" if pd_default>=threshold else ("MEDIUM" if pd_default>=threshold*.65 else "LOW")
        docs=self.retriever.retrieve(question+" "+band.lower()+" credit risk",2)
        return {"agent_type":"deterministic_tool_using_agent",
          "tools_called":["score_application","retrieve_risk_policy"],
          "probability_of_default":pd_default,"risk_band":band,"threshold":threshold,
          "reason_codes":reasons,"retrieved_policy":docs,
          "answer":f"Synthetic 90-day default probability: {pd_default:.1%}. Demo risk band: {band}. This is a model estimate, not a lending decision. Review retrieved policy excerpts and validate inputs.",
          "disclaimer":"Synthetic-data educational prototype; not for real credit decisions."}
