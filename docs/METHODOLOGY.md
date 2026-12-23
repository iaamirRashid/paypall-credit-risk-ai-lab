# Methodology

## Problem
Binary classification estimates synthetic `default_90d` probability. It is an analytical demonstration, not a lending decision.

## Data
12,000 generated applications, 12 numeric predictors, a binary target, and a non-predictive ID. Labels are sampled from an illustrative logistic risk function plus randomness.

## Models
Logistic Regression, Random Forest, and HistGradientBoosting. Each is inside a scikit-learn Pipeline. Median imputation and scaling are fit on training folds only. A stratified split creates train/test, with a validation slice for threshold selection. The threshold targets 75% recall where feasible.

## Metrics
ROC-AUC measures ranking; PR-AUC is informative for a less common positive class. Precision, recall, F1 and confusion matrix describe thresholded errors. Brier score measures probability error.

## RAG/agent
TF-IDF retrieval indexes the fictional handbook by section. The deterministic agent invokes scoring and retrieval tools and returns structured output. No LLM is used.

## Caveats
The demo selects the displayed winning model using holdout PR-AUC, which introduces model-selection optimism. For rigorous reporting, select on validation data and evaluate once on a sealed test set. Reason codes are local perturbation sensitivities, not causal explanations or SHAP. No external validation, time split, drift monitoring, fairness certification, or real lending use.
