"""
Bank Telemarketing Subscription Predictor — Interactive Demo
Run: streamlit run app.py

Requires data/master_features.csv (generate by running preprocessing.ipynb first).
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import shap
import streamlit as st
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="Bank Telemarketing Predictor",
    page_icon="🏦",
    layout="wide",
)

TARGET = "target_y"
TOP_FEATURES = [
    'macro_economic_pca_1', 'month_may', 'month_apr',
    'month_oct', 'contact_cellular', 'prior_engagement',
    'job_grouped_not_working'
]
FEATURE_LABELS = {
    'macro_economic_pca_1':    'Economic Climate Score',
    'month_may':               'Contacted in May',
    'month_apr':               'Contacted in April',
    'month_oct':               'Contacted in October',
    'contact_cellular':        'Contact via Cellular',
    'prior_engagement':        'Previously Contacted',
    'job_grouped_not_working': 'Not Employed (retired/student/unemployed)',
}


# ── Load data + train model (cached — runs only once per session) ─────────────
@st.cache_resource(show_spinner="Training model on dataset…")
def load_model():
    try:
        data = pd.read_csv("data/master_features.csv")
    except FileNotFoundError:
        return None

    data.columns = [
        re.sub(r'[\[\]<>()]', '', c).strip().replace('  ', ' ').replace(' ', '_')
        for c in data.columns
    ]

    X = data[TOP_FEATURES]
    y = data[TARGET]

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=1244, stratify=y
    )

    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()

    model = XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.1,
        objective='binary:logistic', eval_metric='logloss',
        scale_pos_weight=neg / pos, n_jobs=-1, random_state=1244, verbosity=0
    )
    model.fit(X_train, y_train)

    explainer  = shap.TreeExplainer(model)
    econ_min   = float(X['macro_economic_pca_1'].min())
    econ_max   = float(X['macro_economic_pca_1'].max())
    econ_mean  = float(X['macro_economic_pca_1'].mean())

    return model, explainer, econ_min, econ_max, econ_mean


# ── Page header ───────────────────────────────────────────────────────────────
st.title("🏦 Bank Telemarketing Subscription Predictor")
st.markdown(
    "Predict the likelihood of a customer subscribing to a **term deposit** "
    "based on campaign context and customer profile. Powered by **XGBoost + SHAP**."
)
st.divider()

result = load_model()
if result is None:
    st.error(
        "**`data/master_features.csv` not found.**\n\n"
        "Run all cells in `preprocessing.ipynb` first to generate the preprocessed feature matrix, "
        "then relaunch the app."
    )
    st.stop()

model, explainer, econ_min, econ_max, econ_mean = result

# ── Sidebar — customer profile inputs ─────────────────────────────────────────
with st.sidebar:
    st.header("Customer Profile")

    month = st.selectbox(
        "Month of Contact",
        ["January", "February", "March", "April", "May", "June",
         "July", "August", "September", "October", "November", "December"],
        index=4,   # default: May (historically high success month)
    )

    contact_type = st.radio("Contact Method", ["Cellular", "Telephone"])

    prior = st.checkbox("Previously contacted in a prior campaign")
    not_working = st.checkbox("Customer is retired, a student, or unemployed")

    st.markdown("---")
    st.markdown("**Macroeconomic Climate**")
    econ_score = st.slider(
        "Economic Climate Score (PCA)",
        min_value=round(econ_min, 2),
        max_value=round(econ_max, 2),
        value=round(econ_mean, 2),
        step=0.05,
        help=(
            "Composite score derived from 5 macroeconomic indicators: "
            "Euribor 3M rate, employment variation rate, consumer confidence, "
            "consumer price index, and number of employees. "
            "Lower values typically indicate economic uncertainty — "
            "historically linked to higher subscription rates."
        ),
    )

    econ_pct = int(100 * (econ_score - econ_min) / (econ_max - econ_min))
    st.caption(
        f"Current: {econ_score:.2f} ({econ_pct}th percentile of training data)"
    )

# ── Build feature vector ───────────────────────────────────────────────────────
MONTH_MAP = {
    "January": "jan", "February": "feb", "March": "mar", "April": "apr",
    "May": "may", "June": "jun", "July": "jul", "August": "aug",
    "September": "sep", "October": "oct", "November": "nov", "December": "dec"
}
selected_month = MONTH_MAP[month]

features = {
    'macro_economic_pca_1':    econ_score,
    'month_may':               int(selected_month == 'may'),
    'month_apr':               int(selected_month == 'apr'),
    'month_oct':               int(selected_month == 'oct'),
    'contact_cellular':        int(contact_type == "Cellular"),
    'prior_engagement':        int(prior),
    'job_grouped_not_working': int(not_working),
}

X_input = pd.DataFrame([features])[TOP_FEATURES]
prob    = float(model.predict_proba(X_input)[0, 1])

# ── Results layout ─────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.subheader("Prediction")

    # Gauge chart
    gauge_color = (
        "#2ecc71" if prob >= 0.6
        else "#f39c12" if prob >= 0.35
        else "#e74c3c"
    )
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob * 100, 1),
        number={'suffix': "%", 'font': {'size': 48}},
        title={'text': "Subscription Probability", 'font': {'size': 16}},
        gauge={
            'axis': {'range': [0, 100], 'ticksuffix': '%'},
            'bar':  {'color': gauge_color, 'thickness': 0.3},
            'steps': [
                {'range': [0,  35], 'color': '#fde8e8'},
                {'range': [35, 60], 'color': '#fef9e7'},
                {'range': [60, 100], 'color': '#eafaf1'},
            ],
            'threshold': {
                'line': {'color': 'black', 'width': 2},
                'thickness': 0.8,
                'value': 50,
            },
        },
    ))
    fig_gauge.update_layout(height=280, margin=dict(t=60, b=10, l=30, r=30))
    st.plotly_chart(fig_gauge, use_container_width=True)

    if prob >= 0.5:
        st.success(f"**Likely to Subscribe** — model confidence: {prob:.1%}")
    else:
        st.warning(f"**Unlikely to Subscribe** — model confidence: {1 - prob:.1%}")

    # Feature summary
    with st.expander("Active feature values"):
        feat_df = pd.DataFrame({
            "Feature": [FEATURE_LABELS[f] for f in TOP_FEATURES],
            "Value":   [round(features[f], 3) for f in TOP_FEATURES],
        })
        st.dataframe(feat_df, hide_index=True, use_container_width=True)

    # Cost framing
    with st.expander("Business context — cost framing"):
        st.markdown("""
        The default threshold of **50%** is rarely optimal in practice.

        | Error | Meaning | Cost |
        |---|---|---|
        | **False Negative** | Subscriber not called | Lost deposit revenue |
        | **False Positive** | Non-subscriber called | Agent time + customer friction |

        If one new subscriber generates ~10× the value of one wasted call,
        lower the threshold to ~20–30% to maximise recall and capture more subscribers —
        at the expense of more false positives.
        """)

with col_right:
    st.subheader("Why this prediction?")
    st.caption(
        "SHAP waterfall: each bar shows a feature's push toward (red +) "
        "or against (blue −) subscription, starting from the baseline average."
    )

    shap_exp = explainer(X_input)
    shap_exp.feature_names = [FEATURE_LABELS[f] for f in TOP_FEATURES]
    shap_exp.data = np.array([[features[f] for f in TOP_FEATURES]])

    fig_shap, _ = plt.subplots(figsize=(8, 4))
    shap.plots.waterfall(shap_exp[0], show=False, max_display=7)
    plt.tight_layout()
    st.pyplot(fig_shap, use_container_width=True)
    plt.close()

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Model: XGBoost (scale_pos_weight for class imbalance) · "
    "Interpretability: SHAP TreeExplainer · "
    "Dataset: UCI Bank Marketing (Moro et al., 2014)"
)
