# Summary · Credit Risk Loan Default Classifier

## Aim

Build an end to end machine learning pipeline that decides, for every loan applicant in a 143,727 row dataset, whether the loan is likely to default. The decision must work under a heavily imbalanced regime (9.7 : 1 non default to default) and an asymmetric cost structure where a missed defaulter costs many multiples of a wrongly rejected creditworthy applicant. Deliverables: a trained model, regulator facing failure diagnostics, SHAP explainability, and per applicant counterfactual recourse paths.

## Pipeline

```mermaid
flowchart LR
    A["<b>NB1</b><br/>Data Loading<br/>& Inspection<br/><i>143,727 × 26</i>"]
    B["<b>NB2</b><br/>Cleaning, Encoding<br/>& EDA<br/><i>41 features<br/>split first,<br/>then ROS train only</i>"]
    C["<b>NB3</b><br/>Model Training<br/>& Evaluation<br/><i>XGBoost + RF<br/>via Hyperopt + Grid</i>"]
    D["<b>NB4</b><br/>Diagnostics &<br/>Failure Analysis<br/><i>FP / FN weak<br/>segments</i>"]
    E["<b>NB5</b><br/>SHAP Feature<br/>Attribution<br/><i>global + local +<br/>per slice</i>"]
    F["<b>NB6</b><br/>Counterfactual<br/>Recourse<br/><i>Anchors + DiCE</i>"]
    G["<b>NB7</b><br/>Conclusion<br/><i>Model selected:<br/>XGBoost</i>"]

    A --> B --> C --> D --> E --> F --> G

    classDef setup fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e
    classDef model fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#7c2d12
    classDef diag  fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef out   fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d

    class A,B setup
    class C model
    class D,E,F diag
    class G out
```

## Steps

1. **NB1 · Data Loading & Inspection** — read the four sheet Excel workbook, merge on the applicant key (fixing the `User_id` vs `User id` spelling drift), confirm the 9.7 : 1 class imbalance, persist a 143,727 × 26 frame.
2. **NB2 · Cleaning, Encoding & EDA** — three pass null strategy, drop identifiers / encrypted / high cardinality fields, build a 41 feature matrix via one hot + ordinal encoding. **Stratified split first**, then `RandomOverSampler` on the training fold only (the leakage bug from the reference notebook is fixed here). Outputs two pickles.
3. **NB3 · Model Training & Evaluation** — XGBoost tuned via Hyperopt TPE (15 trials, best MAE 0.0257 at trial 4) and Random Forest via GridSearchCV (54 fits). Unified evaluation grid (Confusion Matrix, ROC, PR) plus a side by side comparison table. An appendix reconstructs the leaky pipeline to quantify how much the original numbers were artefacts of train / test duplication.
4. **NB4 · Diagnostics & Failure Analysis** — slice into FP and FN subsets, rank single feature buckets by local error rate, persist a regulator facing JSON report. Failure modes concentrate on Tier of Employment ranks 4–6, Loan Category Business / Other / Medical, and the lowest principal / payment quartiles.
5. **NB5 · SHAP Feature Attribution** — global beeswarm + bar, per slice (FP vs FN) attribution, dependence plots for top features, and per applicant waterfall explanations suitable for adverse action notices.
6. **NB6 · Counterfactual Recourse** — Anchors pin the conditions under which a decision is locally stable; DiCE produces minimum perturbation paths that flip a denial into an approval. Every counterfactual passes the validity and plausibility audit.

## Results found

| Metric | XGBoost | Random Forest |
|---|---:|---:|
| Accuracy | **0.9745** | 0.9594 |
| Precision | 0.8665 | 0.9138 |
| Recall (Default) | **0.8601** | 0.6255 |
| F1 | **0.8633** | 0.7426 |
| ROC AUC | **0.9799** | 0.9575 |
| PR AUC | **0.9276** | 0.8379 |
| Pickle size | **4.0 MB** | 321.6 MB |

**Selected model: XGBoost.** Recall on the default class is the decisive metric in a credit setting, and XGBoost catches 86 % of true defaulters against the forest's 62.6 %, a 23 point gap that propagates straight into the F1 score. XGBoost also leads on every probability ranking metric, fits faster, and serialises roughly 80 times smaller. The leakage demonstration appendix confirmed that the original ~99 % accuracy figures were artefacts of test set contamination; the honest pipeline reports the numbers shown above.

**Top drivers (SHAP, log odds):** Received Principal (~2.71) dominates by ~3×, followed by Interest Received, Total Payement, Interest Rate, and the `amount_missing` flag.

**Open gates before production:** add a held out validation fold (move Hyperopt off the test set), derive the decision threshold from the asymmetric cost matrix instead of using 0.5, calibrate probabilities with Platt or isotonic before any Basel style ECL plug in, attach a drift detector, and run a subgroup fairness audit.
