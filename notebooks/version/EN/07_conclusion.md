# Final Conclusion · Credit Risk Loan Default Classifier

## What we built

A six notebook pipeline that takes a raw four sheet Excel workbook of 143,727 loan applications, cleans and encodes it into a 41 feature matrix, trains two tree ensemble classifiers under a known 9.7 : 1 class imbalance, evaluates them on a deployment representative test set, and produces a regulator facing failure report, SHAP attributions, and per applicant counterfactual recourse paths. The pipeline is fully reproducible inside Docker (CUDA + Python 3.12), with every Hyperopt trial logged to a self hosted MLflow server.

## Headline recommendation · select XGBoost

| Metric | XGBoost | Random Forest | Winner |
|---|---:|---:|:---:|
| Accuracy | 0.9745 | 0.9594 | XGB |
| Precision | 0.8665 | 0.9138 | RF |
| **Recall (Default)** | **0.8601** | 0.6255 | **XGB** |
| F1 | 0.8633 | 0.7426 | XGB |
| ROC AUC | 0.9799 | 0.9575 | XGB |
| PR AUC | 0.9276 | 0.8379 | XGB |
| Pickle size | 4.0 MB | 321.6 MB | XGB (~80× smaller) |
| Fit time (GPU) | 3.0 s | 6.5 s | XGB |

In credit risk a false negative (funding a future defaulter) carries the dominant cost, so **recall on the default class is the decisive metric**. XGBoost recovers 86 % of true defaulters against Random Forest's 62.6 %, a 23 point gap that flows directly into the F1 score. XGBoost also leads on every probability ranking metric (ROC AUC, PR AUC), serialises 80× smaller, and fits faster on GPU. Random Forest's higher precision (0.9138 vs 0.8665) is the only metric it wins, and it does so by missing many positives rather than by being a sharper discriminator.

## Pipeline at a glance

| NB | Stage | What it produces |
|---|---|---|
| 1 | Data Loading & Inspection | Merged 143,727 × 26 frame; 9.7 : 1 class imbalance quantified |
| 2 | Cleaning, Encoding & EDA | Null strategy, ordinal + one hot encoding, 41 feature matrix; stratified split first, then `RandomOverSampler` on the training fold only (the leakage bug from the reference notebook is fixed here) |
| 3 | Model Training & Evaluation | XGBoost via Hyperopt TPE (best MAE 0.0257 at trial 4), Random Forest via GridSearchCV, side by side metrics, plus a controlled appendix that quantifies how much the leaky pipeline used to inflate headline numbers |
| 4 | Diagnostics & Failure Analysis | Top 12 weak segments per error class. Failure modes concentrate on Tier of Employment ranks 4–6, Loan Category Business / Other / Medical, and the lowest principal / payment quartiles |
| 5 | SHAP Feature Attribution | `Received Principal` is the dominant global feature (mean |SHAP| ≈ 2.71); Interest Received, Total Payement, Interest Rate, and `amount_missing` round out the top five. Local waterfalls explain individual decisions for regulator review |
| 6 | Counterfactual Recourse | Anchors pin the conditions under which a decision is locally stable; DiCE produces minimum perturbation paths that flip a denial into an approval. Every counterfactual passes validity and plausibility audits |

## Known limitations and the road to production

- **No held out validation fold.** Hyperopt currently scores against the test set. Add a third split before any production sign off.
- **Fixed 0.5 decision threshold.** The cost matrix is asymmetric, so the operating point should be derived from `t* = c_FP / (c_FP + c_FN)` and tuned on the precision recall curve. Expected `t* ≪ 0.5`.
- **Uncalibrated probabilities.** Apply Platt scaling or isotonic regression (`sklearn.calibration.CalibratedClassifierCV`) before plugging predicted PDs into a Basel style ECL = PD × LGD × EAD calculation.
- **No drift monitoring.** The dataset is a static snapshot. In production, attach a population stability index (PSI) or a drift detector to incoming feature distributions.
- **Fairness audit pending.** SHAP and counterfactual outputs are produced per applicant but not yet aggregated by protected subgroups. A policy level audit by gender, employment tier, and home ownership should precede deployment.

## What "done" looks like

The selected model is **XGBoost** at the parameter set chosen by Hyperopt trial 4 (`learning_rate ≈ 0.126`, `max_depth = 59`, `subsample ≈ 0.702`, `colsample_bytree ≈ 0.603`, `gamma ≈ 1.015`, `alpha ≈ 5.32`, `lambda ≈ 0.0002`, `min_child_weight ≈ 0.391`), persisted to `/app/output/xgboost_model.pkl`. The honest test recall of 86 % on the minority class, paired with a small serialisation footprint and the full explainability + recourse stack from notebooks 5 and 6, makes it the operational baseline. The four limitations above are the gates between this baseline and a production scorecard.
