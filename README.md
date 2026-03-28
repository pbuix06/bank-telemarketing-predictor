# Bank Telemarketing Subscription Predictor

> An end-to-end machine learning pipeline that predicts whether a bank customer will subscribe to a term deposit after a telemarketing call, with model interpretability via SHAP and an interactive Streamlit demo.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-gradient%20boosting-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-neural%20network-FF6F00?logo=tensorflow)
![SHAP](https://img.shields.io/badge/SHAP-interpretability-blueviolet)
![Streamlit](https://img.shields.io/badge/Streamlit-demo-FF4B4B?logo=streamlit)

---

## Problem Statement

Banks spend significant resources on outbound telemarketing campaigns to promote term deposits. With a typical subscription rate of only ~12%, most calls yield no conversion — wasting agent time and eroding customer experience through unwanted contact.

This project builds a binary classifier to identify customers most likely to subscribe, enabling the bank to:
- **Prioritise high-probability leads** and reduce wasted calls
- **Improve campaign ROI** by targeting the right customers at the right time
- **Understand the drivers** of subscription through model interpretability

---

## Dataset

**Source:** [UCI Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) — Moro et al. (2014)

| Property | Value |
|---|---|
| Records | ~41,000 customer contacts |
| Features | 20 (demographic, campaign, socioeconomic) |
| Target | Binary — subscribed to term deposit? (`yes` / `no`) |
| Class ratio | ~88% No · ~12% Yes (imbalanced) |

**Key challenge:** Severe class imbalance means accuracy is a misleading metric. AUC-ROC and F1-score are used instead.

**Note:** `duration` (call length) is excluded from modelling — it would only be known after the call has ended, making it a data leakage source in any real deployment scenario.

---

## Feature Engineering

Raw features were transformed through a multi-stage preprocessing pipeline in [`preprocessing.ipynb`](preprocessing.ipynb):

| Technique | Applied To | Rationale |
|---|---|---|
| **PCA** | 5 correlated socioeconomic indicators (Euribor, employment variation, CPI, consumer confidence, # employed) | Reduces multicollinearity; PC1 alone captures 73.5% of variance |
| **Cyclical encoding** | Month (sine/cosine) | Preserves circular temporal structure — December and January are adjacent, not opposite |
| **Category grouping** | Job types → `not_working` flag | Combines retired, student, unemployed into one semantically coherent group |
| **Binary derivation** | `prior_engagement` | Whether the customer was ever contacted in a previous campaign |
| **Feature selection** | Correlation + tree importance | Reduced to top 7 features from 50+ engineered candidates |

**Final top 7 features used in modelling:**

| Feature | Description |
|---|---|
| `macro_economic_pca_1` | Composite macroeconomic climate score (PC1) |
| `month_may` | Was the customer contacted in May? |
| `month_apr` | Was the customer contacted in April? |
| `month_oct` | Was the customer contacted in October? |
| `contact_cellular` | Was contact made via cellular (vs. telephone)? |
| `prior_engagement` | Was this customer contacted in a prior campaign? |
| `job_grouped_not_working` | Is the customer retired, a student, or unemployed? |

---

## Models

Five models are trained, tuned, and compared on an identical stratified 80/20 train-test split:

| Model | Tuning | Imbalance Handling |
|---|---|---|
| Logistic Regression | None (baseline) | — |
| Decision Tree | GridSearchCV (depth, criterion, min leaf) | `class_weight='balanced'` |
| Random Forest | RandomizedSearchCV (estimators, depth, features) | `class_weight='balanced'` |
| XGBoost | Fixed config, scale_pos_weight | `scale_pos_weight = neg/pos` |
| Neural Network | Early stopping (patience=10) | Inverse-frequency class weights |

The XGBoost model uses all available engineered features; the rest use the top 7 for comparability.

Run the full comparison:
```bash
python model/evaluation.py
```

This generates three visualisation files in `model/`:

| File | Contents |
|---|---|
| `eval_roc_curves.png` | ROC curves for all 5 models overlaid |
| `eval_confusion_matrices.png` | Confusion matrix grid |
| `eval_metric_comparison.png` | Precision / Recall / F1 / AUC bar charts |

---

## Model Interpretability (SHAP)

Beyond accuracy metrics, SHAP (SHapley Additive exPlanations) quantifies exactly how much each feature pushes a prediction up or down for any individual customer.

```bash
python model/shap_analysis.py
```

Generates in `model/`:
- `shap_summary.png` — beeswarm plot showing feature impact distribution across the test set
- `shap_importance.png` — global mean |SHAP| feature ranking
- `shap_waterfall.png` — single-prediction explanation waterfall

**Key finding:** `macro_economic_pca_1` is by far the strongest predictor — subscription rates spike during periods of economic uncertainty (low Euribor, falling employment), likely because customers seek stable savings instruments.

---

## Business Context — Cost Analysis

Not all errors are equal. In a call-centre setting:

| Error Type | Meaning | Real Cost |
|---|---|---|
| **False Negative** | Customer would subscribe but is never called | Lost deposit revenue |
| **False Positive** | Customer is called but won't subscribe | Agent time + customer annoyance |

The optimal decision threshold is therefore **not necessarily 0.5**. If the revenue from one new subscriber outweighs the cost of ~5–10 wasted calls, the threshold should be lowered to maximise recall. The models and their probability outputs support threshold tuning for any cost ratio.

---

## Interactive Demo

A Streamlit app lets you adjust customer features and see a live subscription probability alongside a SHAP explanation of the prediction.

```bash
streamlit run app.py
```

The demo requires `data/master_features.csv` (generated by running `preprocessing.ipynb` first).

---

## Project Structure

```
.
├── data/
│   ├── dataset.csv            # Raw UCI dataset (~41k rows)
│   ├── master_features.csv    # Preprocessed feature matrix (generated)
│   └── README.md              # Dataset field descriptions
├── model/
│   ├── logistic.py            # Logistic Regression baseline
│   ├── decision_tree.py       # Decision Tree + GridSearchCV
│   ├── random_forest.py       # Random Forest + RandomizedSearchCV
│   ├── XGBoost.py             # XGBoost with scale_pos_weight
│   ├── neural_network.py      # TensorFlow/Keras with early stopping
│   ├── evaluation.py          # Full 5-model comparison + visualisations
│   └── shap_analysis.py       # SHAP interpretability plots
├── preprocessing.ipynb        # EDA, feature engineering, PCA
├── app.py                     # Streamlit interactive demo
└── requirements.txt
```

---

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/bank-telemarketing-predictor.git
cd bank-telemarketing-predictor

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate preprocessed features
#    Open preprocessing.ipynb and run all cells.
#    This creates data/master_features.csv.

# 5. Run model evaluation
python model/evaluation.py

# 6. Run SHAP analysis
python model/shap_analysis.py

# 7. Launch the Streamlit demo
streamlit run app.py
```

---

## Tech Stack

| Category | Libraries |
|---|---|
| Data | pandas, numpy |
| Visualisation | matplotlib, seaborn, plotly |
| ML | scikit-learn, xgboost, tensorflow/keras |
| Interpretability | shap |
| Demo | streamlit |

---

## Reference

S. Moro, P. Cortez and P. Rita. *A Data-Driven Approach to Predict the Success of Bank Telemarketing.* Decision Support Systems, Elsevier, 62:22-31, June 2014.
