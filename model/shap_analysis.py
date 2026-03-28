"""
SHAP Analysis — Bank Telemarketing Subscription Predictor
Generates model interpretability visualisations using TreeExplainer on XGBoost.

Outputs (saved to model/):
  shap_summary.png    — beeswarm plot: feature impact distribution across test set
  shap_importance.png — mean |SHAP| global feature importance bar chart
  shap_waterfall.png  — single-prediction waterfall for a sample subscriber
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "master_features.csv")
OUT_DIR   = os.path.dirname(os.path.abspath(__file__))

# ── Load & clean data ─────────────────────────────────────────────────────────
data = pd.read_csv(DATA_PATH)
data.columns = [
    re.sub(r'[\[\]<>()]', '', c).strip().replace('  ', ' ').replace(' ', '_')
    for c in data.columns
]

TARGET = "target_y"
TOP_FEATURES = [
    'macro_economic_pca_1', 'month_may', 'month_apr',
    'month_oct', 'contact_cellular', 'prior_engagement',
    'job_grouped_not_working'
]

FEATURE_LABELS = {
    'macro_economic_pca_1':    'Economic Climate (PCA)',
    'month_may':               'Contacted in May',
    'month_apr':               'Contacted in April',
    'month_oct':               'Contacted in October',
    'contact_cellular':        'Cellular Contact',
    'prior_engagement':        'Prior Campaign Contact',
    'job_grouped_not_working': 'Not Employed (retired/student)',
}

X = data[TOP_FEATURES]
y = data[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1244, stratify=y
)

print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}")

# ── Train XGBoost ─────────────────────────────────────────────────────────────
neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
scale_pos = neg_count / pos_count

model = XGBClassifier(
    n_estimators=100, max_depth=3, learning_rate=0.1,
    objective='binary:logistic', eval_metric='logloss',
    scale_pos_weight=scale_pos, n_jobs=-1, random_state=1244, verbosity=0
)
model.fit(X_train, y_train)
print("Model trained.\n")

# ── SHAP Explainer ────────────────────────────────────────────────────────────
explainer = shap.TreeExplainer(model)

# Use a capped sample for speed if test set is large
sample = X_test.head(2000)
shap_explanation = explainer(sample)

# Rename features for readable plots
sample_labeled = sample.rename(columns=FEATURE_LABELS)
shap_explanation.feature_names = [FEATURE_LABELS[f] for f in TOP_FEATURES]
shap_explanation.data = sample_labeled.values

# ── Plot 1: Beeswarm summary ──────────────────────────────────────────────────
print("Generating shap_summary.png …")
plt.figure()
shap.plots.beeswarm(shap_explanation, show=False, max_display=7)
plt.title("SHAP Feature Impact — Subscription Prediction", fontsize=13, pad=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "shap_summary.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: shap_summary.png")

# ── Plot 2: Global mean |SHAP| bar chart ─────────────────────────────────────
print("Generating shap_importance.png …")
plt.figure()
shap.plots.bar(shap_explanation, show=False, max_display=7)
plt.title("Mean |SHAP Value| — Global Feature Importance", fontsize=13, pad=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "shap_importance.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: shap_importance.png")

# ── Plot 3: Waterfall for a sample subscriber ─────────────────────────────────
print("Generating shap_waterfall.png …")
positive_indices = np.where(y_test.iloc[:2000].values == 1)[0]
if len(positive_indices) == 0:
    sample_idx = 0
else:
    sample_idx = positive_indices[0]

plt.figure(figsize=(9, 4))
shap.plots.waterfall(shap_explanation[sample_idx], show=False, max_display=7)
plt.title("SHAP Waterfall — Sample Subscriber Prediction", fontsize=12, pad=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "shap_waterfall.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: shap_waterfall.png")

print("\nDone. All SHAP plots saved to model/")
