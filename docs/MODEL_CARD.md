# Model Card

**Name:** Credit Risk AI Lab synthetic default classifier.

**Intended use:** Educational demonstration of supervised ML and evaluation.

**Out of scope:** Real underwriting, approval/decline, pricing, collections, fraud adjudication, or consequential decisions about people.

**Data/target:** Programmatically generated synthetic tabular data; `default_90d` is a simulated binary outcome. No real customer records.

**Candidates:** Logistic Regression, Random Forest, HistGradientBoosting.

**Evaluation:** Stratified holdout; ROC-AUC, PR-AUC, precision, recall, F1, Brier score, confusion matrix. Winner selection on holdout PR-AUC is exploratory and not an unbiased final estimate.

**Explainability:** Perturbation-based local sensitivity reason codes; not causal and not SHAP.

**Limitations:** No real-data validation, temporal validation, drift monitoring, fairness certification, or production controls. Human oversight would be mandatory in any legitimate real-world process.
