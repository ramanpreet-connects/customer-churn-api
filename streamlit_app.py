from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page configuration & paths
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "app" / "model.pkl"
TRANSFORMER_PATH = BASE_DIR / "app" / "transformer.pkl"
SAMPLE_CSV_PATH = BASE_DIR / "test_data" / "all_customers.csv"

NUMERIC_COLUMNS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "tenure_years",
    "spend_per_month",
]

CATEGORICAL_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

INTERNET_ADDONS = [
    ("OnlineSecurity", "Online Security"),
    ("OnlineBackup", "Online Backup"),
    ("DeviceProtection", "Device Protection"),
    ("TechSupport", "Tech Support"),
    ("StreamingTV", "Streaming TV"),
    ("StreamingMovies", "Streaming Movies"),
]

PRESETS = {
    "sample": {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85,
        "TotalCharges": 29.85,
    },
    "low": {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 64,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 68.40,
        "TotalCharges": 4377.60,
    },
    "high": {
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 99.65,
        "TotalCharges": 199.30,
    },
}

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        max-width: 1180px;
        padding-top: 1.75rem;
        padding-bottom: 3rem;
    }
    .app-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        margin-bottom: 1rem;
        flex-wrap: wrap;
    }
    .app-brand {
        display: flex;
        align-items: center;
        gap: 14px;
    }
    .app-icon {
        width: 44px;
        height: 44px;
        border-radius: 12px;
        background: linear-gradient(135deg, #2563eb, #1e40af);
        color: #ffffff;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.35rem;
        box-shadow: 0 6px 18px rgba(37, 99, 235, 0.22);
    }
    .app-title {
        margin: 0;
        font-size: 1.5rem;
        font-weight: 700;
        color: #0f172a;
        letter-spacing: -0.02em;
        line-height: 1.2;
    }
    .app-subtitle {
        margin: 2px 0 0;
        font-size: 0.88rem;
        color: #64748b;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 14px;
        border-radius: 999px;
        background: #ecfdf5;
        border: 1px solid #a7f3d0;
        color: #059669;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #059669;
    }
    .result-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.25rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 4px 16px rgba(15, 23, 42, 0.04);
    }
    .result-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.5rem;
    }
    .result-heading {
        font-size: 1rem;
        font-weight: 700;
        color: #0f172a;
    }
    .risk-badge {
        font-size: 0.72rem;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 999px;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .risk-low { background: #ecfdf5; color: #059669; border: 1px solid #a7f3d0; }
    .risk-med { background: #fffbeb; color: #d97706; border: 1px solid #fde68a; }
    .risk-high { background: #fef2f2; color: #dc2626; border: 1px solid #fecaca; }
    .gauge-wrap {
        position: relative;
        display: flex;
        justify-content: center;
        margin: 0.25rem 0 0.75rem;
    }
    .gauge-center {
        position: absolute;
        bottom: 10px;
        text-align: center;
    }
    .gauge-value {
        font-size: 2.15rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.05;
        font-variant-numeric: tabular-nums;
    }
    .gauge-caption {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 2px;
    }
    .verdict-box {
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 1rem;
        border: 1px solid #e2e8f0;
    }
    .verdict-low { background: #ecfdf5; border-color: #a7f3d0; }
    .verdict-med { background: #fffbeb; border-color: #fde68a; }
    .verdict-high { background: #fef2f2; border-color: #fecaca; }
    .verdict-title {
        font-weight: 700;
        font-size: 0.96rem;
        color: #0f172a;
        margin-bottom: 2px;
    }
    .verdict-desc {
        font-size: 0.84rem;
        color: #475569;
        margin: 0;
    }
    .signals-title {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748b;
        margin: 0 0 0.5rem;
    }
    .signal-item {
        font-size: 0.83rem;
        padding: 0.5rem 0.7rem;
        border-radius: 8px;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        color: #334155;
        margin-bottom: 0.45rem;
    }
    .signal-risk { border-left: 3px solid #dc2626; }
    .signal-safe { border-left: 3px solid #059669; }
    .dist-bar {
        display: flex;
        height: 14px;
        border-radius: 999px;
        overflow: hidden;
        background: #e2e8f0;
        margin-top: 0.4rem;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .derived-note {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 9px;
        padding: 0.55rem 0.8rem;
        font-size: 0.82rem;
        color: #475569;
        margin-top: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Model & data helpers
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    transformer = joblib.load(TRANSFORMER_PATH)
    return model, transformer


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    features = df.copy()

    for col in ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]:
        if col in features.columns:
            features[col] = pd.to_numeric(features[col], errors="coerce")
        else:
            features[col] = np.nan

    if "tenure_years" in features.columns:
        features["tenure_years"] = pd.to_numeric(features["tenure_years"], errors="coerce")
    else:
        features["tenure_years"] = np.nan
    features["tenure_years"] = features["tenure_years"].fillna(features["tenure"] / 12.0)

    if "spend_per_month" in features.columns:
        features["spend_per_month"] = pd.to_numeric(features["spend_per_month"], errors="coerce")
    else:
        features["spend_per_month"] = np.nan

    safe_tenure = features["tenure"].where(features["tenure"] > 0, np.nan)
    computed_spend = (features["TotalCharges"] / safe_tenure).fillna(features["MonthlyCharges"])
    features["spend_per_month"] = features["spend_per_month"].fillna(computed_spend)

    for col in CATEGORICAL_COLUMNS:
        if col not in features.columns:
            features[col] = np.nan

    return features[FEATURE_COLUMNS]


def score_dataframe(df: pd.DataFrame, model, transformer) -> tuple[np.ndarray, np.ndarray]:
    features = prepare_features(df)
    X_transformed = transformer.transform(features)
    predictions = model.predict(X_transformed)
    probabilities = model.predict_proba(X_transformed)[:, 1]
    return predictions, probabilities


def get_risk_meta(prob: float) -> dict:
    if prob >= 0.65:
        return {
            "label": "High Risk",
            "color": "#dc2626",
            "badge_class": "risk-high",
            "verdict_class": "verdict-high",
        }
    if prob >= 0.35:
        return {
            "label": "Medium Risk",
            "color": "#d97706",
            "badge_class": "risk-med",
            "verdict_class": "verdict-med",
        }
    return {
        "label": "Low Risk",
        "color": "#059669",
        "badge_class": "risk-low",
        "verdict_class": "verdict-low",
    }


def build_signals(c: dict) -> list[tuple[str, str]]:
    signals: list[tuple[str, str]] = []

    if c["Contract"] == "Month-to-month":
        signals.append(("risk", "Month-to-month contract increases switching flexibility."))
    else:
        signals.append(("safe", f"{c['Contract']} contract supports stronger retention."))

    if c["tenure"] <= 6:
        signals.append(("risk", f"Very short tenure ({int(c['tenure'])} mo) — early lifecycle churn risk."))
    elif c["tenure"] >= 36:
        signals.append(("safe", f"Established customer ({int(c['tenure'])} mo tenure)."))

    if c["PaymentMethod"] == "Electronic check":
        signals.append(("risk", "Electronic check payment is correlated with higher churn."))
    elif "automatic" in str(c["PaymentMethod"]):
        signals.append(("safe", f"Automatic billing ({c['PaymentMethod']}) reduces friction."))

    if c["InternetService"] == "Fiber optic" and c["TechSupport"] == "No":
        signals.append(("risk", "Fiber optic plan without Tech Support add-on."))

    if c["OnlineSecurity"] == "Yes":
        signals.append(("safe", "Online Security add-on increases service stickiness."))

    if float(c["MonthlyCharges"]) >= 85:
        signals.append(("risk", f"High monthly spend (${float(c['MonthlyCharges']):.2f}/mo)."))

    if not signals:
        signals.append(("neutral", "Balanced customer profile with no extreme risk indicators."))

    return signals[:4]


def apply_preset_to_state(preset: dict) -> None:
    for key, val in preset.items():
        if key == "SeniorCitizen":
            st.session_state["f_SeniorCitizen"] = "Yes" if int(val) == 1 else "No"
        elif key == "tenure":
            st.session_state["f_tenure"] = int(val)
        elif key in ("MonthlyCharges", "TotalCharges"):
            st.session_state[f"f_{key}"] = float(val)
        else:
            st.session_state[f"f_{key}"] = val


def init_form_state() -> None:
    if "form_initialized" not in st.session_state:
        apply_preset_to_state(PRESETS["sample"])
        st.session_state["form_initialized"] = True


def auto_calc_total_charges() -> None:
    tenure = max(0, int(st.session_state.get("f_tenure", 0)))
    monthly = max(0.0, float(st.session_state.get("f_MonthlyCharges", 0.0)))
    st.session_state["f_TotalCharges"] = round(tenure * monthly, 2)


def render_gauge_card(prob: float, prediction: str, customer: dict) -> None:
    arc_length = 270.18
    offset = arc_length * (1.0 - min(1.0, max(0.0, prob)))
    pct = f"{prob * 100:.1f}%"
    meta = get_risk_meta(prob)

    if prediction == "Yes":
        verdict_title = "Likely to Churn"
        verdict_desc = (
            f"The model predicts this customer will churn ({pct} probability). "
            "Consider targeted retention outreach."
        )
    else:
        verdict_title = "Likely to Stay"
        verdict_desc = (
            f"The model predicts this customer will remain active "
            f"({pct} churn probability)."
        )

    signals_html = "".join(
        f'<div class="signal-item signal-{kind}">{text}</div>'
        for kind, text in build_signals(customer)
    )

    st.markdown(
        f"""
        <div class="result-card">
          <div class="result-top">
            <span class="result-heading">Prediction Result</span>
            <span class="risk-badge {meta['badge_class']}">{meta['label']}</span>
          </div>
          <div class="gauge-wrap">
            <svg width="230" viewBox="0 0 220 132" aria-label="Churn probability gauge">
              <path d="M 24 114 A 86 86 0 0 1 196 114" fill="none" stroke="#e2e8f0" stroke-width="16" stroke-linecap="round"/>
              <path d="M 24 114 A 86 86 0 0 1 196 114" fill="none" stroke="{meta['color']}" stroke-width="16" stroke-linecap="round"
                    stroke-dasharray="{arc_length}" stroke-dashoffset="{offset:.2f}"/>
            </svg>
            <div class="gauge-center">
              <div class="gauge-value">{pct}</div>
              <div class="gauge-caption">Churn Probability</div>
            </div>
          </div>
          <div class="verdict-box {meta['verdict_class']}">
            <div class="verdict-title">{verdict_title}</div>
            <p class="verdict-desc">{verdict_desc}</p>
          </div>
          <div class="signals-title">Profile Signals</div>
          {signals_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# App Header
# ---------------------------------------------------------------------------
model, transformer = load_artifacts()
init_form_state()

st.markdown(
    """
    <div class="app-header">
      <div class="app-brand">
        <div class="app-icon">📈</div>
        <div>
          <h1 class="app-title">Customer Churn Predictor</h1>
          <p class="app-subtitle">Random Forest retention risk scoring &amp; batch CSV analysis</p>
        </div>
      </div>
      <div class="status-pill"><span class="status-dot"></span>Model Loaded</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_single, tab_batch = st.tabs(["Single Prediction", "Batch CSV Scoring"])

# ---------------------------------------------------------------------------
# Tab 1: Single Prediction
# ---------------------------------------------------------------------------
with tab_single:
    preset_cols = st.columns([1.2, 1.4, 1.4, 4])
    preset_cols[0].button(
        "Sample Input",
        use_container_width=True,
        on_click=apply_preset_to_state,
        args=(PRESETS["sample"],),
    )
    preset_cols[1].button(
        "Low-Risk Loyal",
        use_container_width=True,
        on_click=apply_preset_to_state,
        args=(PRESETS["low"],),
    )
    preset_cols[2].button(
        "High-Risk New",
        use_container_width=True,
        on_click=apply_preset_to_state,
        args=(PRESETS["high"],),
    )

    form_col, result_col = st.columns([1.38, 0.92], gap="large")

    with form_col:
        with st.container(border=True):
            st.markdown("##### 1. Customer Profile")
            c1, c2 = st.columns(2)
            gender = c1.selectbox("Gender", ["Female", "Male"], key="f_gender")
            senior_label = c2.selectbox("Senior Citizen", ["No", "Yes"], key="f_SeniorCitizen")
            partner = c1.selectbox("Partner", ["Yes", "No"], key="f_Partner")
            dependents = c2.selectbox("Dependents", ["No", "Yes"], key="f_Dependents")
            tenure = st.slider("Tenure (months)", min_value=0, max_value=72, key="f_tenure")

        with st.container(border=True):
            st.markdown("##### 2. Services & Add-ons")
            s1, s2 = st.columns(2)
            phone_service = s1.selectbox("Phone Service", ["No", "Yes"], key="f_PhoneService")
            if phone_service == "No":
                s2.selectbox(
                    "Multiple Lines",
                    ["No phone service"],
                    index=0,
                    disabled=True,
                    key="f_MultipleLines_disabled",
                )
                multiple_lines = "No phone service"
            else:
                if st.session_state.get("f_MultipleLines") not in ("No", "Yes"):
                    st.session_state["f_MultipleLines"] = "No"
                multiple_lines = s2.selectbox("Multiple Lines", ["No", "Yes"], key="f_MultipleLines")

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"],
                key="f_InternetService",
            )

            addon_values: dict[str, str] = {}
            a1, a2 = st.columns(2)
            for idx, (col_name, label) in enumerate(INTERNET_ADDONS):
                col_widget = a1 if idx % 2 == 0 else a2
                if internet_service == "No":
                    col_widget.selectbox(
                        label,
                        ["No internet service"],
                        index=0,
                        disabled=True,
                        key=f"f_{col_name}_disabled",
                    )
                    addon_values[col_name] = "No internet service"
                else:
                    if st.session_state.get(f"f_{col_name}") not in ("No", "Yes"):
                        st.session_state[f"f_{col_name}"] = "No"
                    addon_values[col_name] = col_widget.selectbox(
                        label,
                        ["No", "Yes"],
                        key=f"f_{col_name}",
                    )

        with st.container(border=True):
            st.markdown("##### 3. Billing & Contract")
            b1, b2 = st.columns(2)
            contract = b1.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"],
                key="f_Contract",
            )
            paperless = b2.selectbox("Paperless Billing", ["Yes", "No"], key="f_PaperlessBilling")
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                key="f_PaymentMethod",
            )
            m1, m2 = st.columns(2)
            monthly_charges = m1.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                step=0.01,
                key="f_MonthlyCharges",
            )
            total_charges = m2.number_input(
                "Total Charges ($)",
                min_value=0.0,
                step=0.01,
                key="f_TotalCharges",
            )
            m2.button(
                "Auto-calc Total = Tenure × Monthly",
                use_container_width=True,
                on_click=auto_calc_total_charges,
            )

            tenure_years = tenure / 12.0
            spend_per_month = (total_charges / tenure) if tenure > 0 else monthly_charges
            st.markdown(
                f'<div class="derived-note">Derived <code>tenure_years</code>: <strong>{tenure_years:.4f}</strong>'
                f' &nbsp;·&nbsp; Derived <code>spend_per_month</code>: <strong>${spend_per_month:.2f}</strong></div>',
                unsafe_allow_html=True,
            )

    customer_payload = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_label == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        **addon_values,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment_method,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
        "tenure_years": float(tenure_years),
        "spend_per_month": float(spend_per_month),
    }

    preds, probs = score_dataframe(pd.DataFrame([customer_payload]), model, transformer)
    pred_label = "Yes" if preds[0] == 1 else "No"
    prob_val = float(probs[0])

    with result_col:
        render_gauge_card(prob_val, pred_label, customer_payload)
        with st.expander("View JSON payload & response"):
            st.caption("Request (`POST /predict` format)")
            st.json({"customer": customer_payload})
            st.caption("Response")
            st.json({
                "churn_prediction": pred_label,
                "churn_probability": round(prob_val, 4),
            })

# ---------------------------------------------------------------------------
# Tab 2: Batch CSV Scoring
# ---------------------------------------------------------------------------
with tab_batch:
    u1, u2 = st.columns([2.2, 1])
    uploaded_file = u1.file_uploader(
        "Upload a customer CSV file (same schema as test_data/all_customers.csv)",
        type=["csv"],
    )
    use_sample = u2.button(
        "Score Sample Dataset (100 customers)",
        type="primary",
        use_container_width=True,
    )

    if use_sample and SAMPLE_CSV_PATH.exists():
        raw_df = pd.read_csv(SAMPLE_CSV_PATH)
        st.session_state["batch_raw_df"] = raw_df
        st.session_state["batch_source"] = "test_data/all_customers.csv"
    elif uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        st.session_state["batch_raw_df"] = raw_df
        st.session_state["batch_source"] = uploaded_file.name

    batch_df = st.session_state.get("batch_raw_df")
    if batch_df is not None and not batch_df.empty:
        scored_df = batch_df.drop(
            columns=[c for c in batch_df.columns if c.startswith("Unnamed:")],
            errors="ignore",
        ).copy()

        b_preds, b_probs = score_dataframe(scored_df, model, transformer)
        scored_df["churn_prediction"] = ["Yes" if p == 1 else "No" for p in b_preds]
        scored_df["churn_probability"] = np.round(b_probs, 4)

        total = len(scored_df)
        churn_count = int((b_preds == 1).sum())
        churn_rate = churn_count / total if total else 0.0
        avg_prob = float(np.mean(b_probs)) if total else 0.0

        low_cnt = int((b_probs < 0.35).sum())
        med_cnt = int(((b_probs >= 0.35) & (b_probs < 0.65)).sum())
        high_cnt = int((b_probs >= 0.65).sum())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Customers Scored", f"{total:,}")
        k2.metric("Predicted Churners", f"{churn_count:,}")
        k3.metric("Churn Rate", f"{churn_rate * 100:.1f}%")
        k4.metric("Avg. Churn Probability", f"{avg_prob * 100:.1f}%")

        st.markdown(
            f"""
            <div class="result-card" style="margin: 0.75rem 0 1rem;">
              <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:0.84rem;color:#475569;">
                <strong style="color:#0f172a;">Risk Distribution ({st.session_state.get('batch_source', 'uploaded CSV')})</strong>
                <span>
                  <span style="color:#059669;font-weight:600;">Low (&lt;35%): {low_cnt}</span> &nbsp;·&nbsp;
                  <span style="color:#d97706;font-weight:600;">Medium (35–64%): {med_cnt}</span> &nbsp;·&nbsp;
                  <span style="color:#dc2626;font-weight:600;">High (≥65%): {high_cnt}</span>
                </span>
              </div>
              <div class="dist-bar">
                <div style="width:{low_cnt / total * 100:.2f}%;background:#059669;"></div>
                <div style="width:{med_cnt / total * 100:.2f}%;background:#d97706;"></div>
                <div style="width:{high_cnt / total * 100:.2f}%;background:#dc2626;"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        f1, f2, f3 = st.columns([1.8, 1.4, 1.1])
        search = f1.text_input("Search", placeholder="Customer ID, contract, payment method…", label_visibility="collapsed")
        risk_filter = f2.selectbox(
            "Filter",
            ["All Customers", "Predicted Churn", "High Risk (≥65%)", "Low Risk (<35%)"],
            label_visibility="collapsed",
        )
        csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
        f3.download_button(
            "Download Scored CSV",
            data=csv_bytes,
            file_name="scored_customers.csv",
            mime="text/csv",
            use_container_width=True,
        )

        view_df = scored_df.copy()
        if risk_filter == "Predicted Churn":
            view_df = view_df[view_df["churn_prediction"] == "Yes"]
        elif risk_filter == "High Risk (≥65%)":
            view_df = view_df[view_df["churn_probability"] >= 0.65]
        elif risk_filter == "Low Risk (<35%)":
            view_df = view_df[view_df["churn_probability"] < 0.35]

        if search.strip():
            q = search.strip().lower()
            mask = pd.Series(False, index=view_df.index)
            for col in ["customerID", "Contract", "PaymentMethod", "InternetService", "churn_prediction"]:
                if col in view_df.columns:
                    mask |= view_df[col].astype(str).str.lower().str.contains(q, na=False)
            view_df = view_df[mask]

        view_df = view_df.sort_values("churn_probability", ascending=False).copy()
        view_df["churn_risk_pct"] = (view_df["churn_probability"] * 100.0).round(1)

        display_cols = [
            c
            for c in [
                "customerID",
                "Contract",
                "tenure",
                "InternetService",
                "MonthlyCharges",
                "churn_prediction",
                "churn_risk_pct",
            ]
            if c in view_df.columns
        ]

        st.dataframe(
            view_df[display_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "MonthlyCharges": st.column_config.NumberColumn("Monthly ($)", format="$%.2f"),
                "tenure": st.column_config.NumberColumn("Tenure (mo)"),
                "churn_prediction": st.column_config.TextColumn("Prediction"),
                "churn_risk_pct": st.column_config.ProgressColumn(
                    "Churn Probability",
                    min_value=0.0,
                    max_value=100.0,
                    format="%.1f%%",
                ),
            },
        )
        st.caption(f"Showing {len(view_df)} of {total} customers.")
    else:
        st.info("Upload a CSV file or click **Score Sample Dataset (100 customers)** to run batch scoring.")
