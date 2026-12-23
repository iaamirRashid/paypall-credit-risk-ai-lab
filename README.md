# PayPal Credit Risk AI Lab

End-to-end educational fintech ML prototype: synthetic credit-default data, model comparison, evaluation, risk scoring, local policy retrieval (RAG-style), and a deterministic tool-using analyst agent.

> **Important:** This is a portfolio/demo project trained on synthetic data. It is not trained on PayPal data and must not be used for real lending decisions.

## Fit to the supplied PayPal role
The job description emphasizes Python/SQL, ML evaluation, structured data, LLM/RAG/agents, tool use, reliability, safety, and clear communication. This project demonstrates tabular ML, evaluation, a local TF-IDF retrieval assistant, and deterministic tool orchestration. It does not claim to implement a hosted LLM, fine-tuning, GraphRAG, or production deep learning.

## Windows quick start
```powershell
cd PayPal_Credit_Risk_AI_Lab
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# If activation is blocked:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts\run_pipeline.py
streamlit run app\streamlit_app.py
```
Open http://localhost:8501.

## macOS/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_pipeline.py
streamlit run app/streamlit_app.py
```

## Commands
```bash
python scripts/generate_data.py
python scripts/run_pipeline.py
python scripts/evaluate_agent.py
pytest -q
```

## What is included
- Synthetic 90-day default dataset generator
- Logistic Regression, Random Forest, HistGradientBoosting candidates
- Train/validation/test split, threshold selection, ROC-AUC, PR-AUC, precision, recall, F1, Brier score, confusion matrix
- Interactive Streamlit dashboard and risk simulator
- Local policy retrieval over `docs/RISK_POLICY_HANDBOOK.md`
- Deterministic agent that calls scoring and retrieval tools
- Methodology, model card, responsible AI notes, and tests

## Honest limitations
The data and labels are simulated. The demo's winner selection uses holdout PR-AUC for exploratory display; this introduces model-selection optimism. For a rigorous final experiment, select models on validation data and evaluate the chosen model once on a sealed test set. Reason codes are perturbation-based sensitivity signals, not SHAP or causal explanations. No real lending use.
