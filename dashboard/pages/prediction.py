"""Module 9: Prediction Studio (Single Customer Inference + Customer Decision Card)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.cards import render_customer_decision_card, render_kpi_row
from dashboard.components.charts import build_probability_gauge, build_shap_local_chart
from dashboard.utils.data_loader import load_model
from dashboard.utils.explainability_engine import explain_single_customer
from dashboard.utils.feature_engineering import (
    CONTACT_OPTIONS,
    EDUCATION_OPTIONS,
    JOB_OPTIONS,
    MARITAL_OPTIONS,
    MONTH_ORDER,
    POUTCOME_OPTIONS,
    YES_NO_OPTIONS,
    validate_prediction_dataframe,
)
from dashboard.utils.prediction_engine import predict_customers
from dashboard.utils.styling import render_page_header

PRESETS = {
    "Custom Input": None,
    "High-Propensity Warm Lead": {
        "age": 34, "job": "management", "marital": "single", "education": "tertiary",
        "default": "no", "balance": 4800, "housing": "no", "loan": "no",
        "contact": "cellular", "day": 14, "month": "oct", "pdays": 95,
        "previous": 2, "poutcome": "success",
    },
    "Mid-Career Mortgage Holder": {
        "age": 42, "job": "technician", "marital": "married", "education": "secondary",
        "default": "no", "balance": 950, "housing": "yes", "loan": "no",
        "contact": "cellular", "day": 18, "month": "may", "pdays": -1,
        "previous": 0, "poutcome": "Not Available",
    },
    "Senior Savers Profile": {
        "age": 67, "job": "retired", "marital": "married", "education": "secondary",
        "default": "no", "balance": 6200, "housing": "no", "loan": "no",
        "contact": "cellular", "day": 12, "month": "mar", "pdays": -1,
        "previous": 0, "poutcome": "Not Available",
    },
}


def render_page(config: dict) -> None:
    render_page_header(
        eyebrow="Module 09 • Real-Time Single Customer Scoring",
        title_prefix="Prediction",
        title_accent="Studio",
        subtitle=(
            "Score an individual prospective customer using the saved Gradient Boosting pipeline. "
            "Collects only pre-campaign attributes—call duration and current campaign counts are excluded."
        ),
    )

    model = load_model()
    threshold = float(config.get("threshold", 0.16))

    preset_choice = st.selectbox("Load Sample Customer Preset (Optional)", list(PRESETS.keys()))
    defaults = PRESETS[preset_choice] or {
        "age": 35, "job": "management", "marital": "married", "education": "tertiary",
        "default": "no", "balance": 1200, "housing": "no", "loan": "no",
        "contact": "cellular", "day": 15, "month": "may", "pdays": -1,
        "previous": 0, "poutcome": "Not Available",
    }

    with st.form("prediction_studio_form"):
        st.subheader("1. Customer Demographics & Financial Profile")
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age", min_value=18, max_value=100, value=int(defaults["age"]))
            job = st.selectbox("Job", JOB_OPTIONS, index=JOB_OPTIONS.index(defaults["job"]))
            marital = st.selectbox("Marital Status", MARITAL_OPTIONS, index=MARITAL_OPTIONS.index(defaults["marital"]))
            education = st.selectbox("Education", EDUCATION_OPTIONS, index=EDUCATION_OPTIONS.index(defaults["education"]))
        with c2:
            default = st.selectbox("Credit in Default?", YES_NO_OPTIONS, index=YES_NO_OPTIONS.index(defaults["default"]))
            balance = st.number_input("Average Yearly Balance (€)", min_value=-20000, max_value=500000, value=int(defaults["balance"]), step=100)
            housing = st.selectbox("Has Housing Loan?", YES_NO_OPTIONS, index=YES_NO_OPTIONS.index(defaults["housing"]))
            loan = st.selectbox("Has Personal Loan?", YES_NO_OPTIONS, index=YES_NO_OPTIONS.index(defaults["loan"]))

        st.divider()
        st.subheader("2. Planned Contact & Prior Campaign History")
        c3, c4 = st.columns(2)
        with c3:
            contact = st.selectbox("Contact Method", CONTACT_OPTIONS, index=CONTACT_OPTIONS.index(defaults["contact"]))
            day = st.number_input("Planned Contact Day of Month", min_value=1, max_value=31, value=int(defaults["day"]))
            month = st.selectbox("Planned Contact Month", MONTH_ORDER, index=MONTH_ORDER.index(defaults["month"]))
        with c4:
            pdays = st.number_input("Days Since Previous Contact (-1 = Never)", min_value=-1, max_value=999, value=int(defaults["pdays"]))
            previous = st.number_input("Number of Previous Contacts", min_value=0, max_value=100, value=int(defaults["previous"]))
            poutcome = st.selectbox("Previous Campaign Outcome", POUTCOME_OPTIONS, index=POUTCOME_OPTIONS.index(defaults["poutcome"]))

        submitted = st.form_submit_button("⚡ Run Subscription Prediction", type="primary", width="stretch")

    if submitted:
        raw_input = pd.DataFrame([{
            "age": age,
            "job": job,
            "marital": marital,
            "education": education,
            "default": default,
            "balance": balance,
            "housing": housing,
            "loan": loan,
            "contact": contact,
            "day": day,
            "month": month,
            "pdays": pdays,
            "previous": previous,
            "poutcome": poutcome,
        }])

        ok, errs = validate_prediction_dataframe(raw_input)
        if not ok:
            for e in errs:
                st.error(e)
            return

        scored = predict_customers(raw_input, model, config)
        st.session_state["last_studio_scored"] = scored
        st.session_state["last_studio_raw"] = raw_input

    if "last_studio_scored" in st.session_state:
        scored = st.session_state["last_studio_scored"]
        row = scored.iloc[[0]]
        prob = float(row["Subscription_Probability"].iloc[0])
        pred_result = str(row["Prediction_Result"].iloc[0])
        segment = str(row["Customer_Segment"].iloc[0])
        action_txt = str(row["Recommended_Action"].iloc[0])

        st.divider()
        st.subheader("Prediction Outcome & Confidence Gauge")
        g_col, k_col = st.columns([1.15, 1.35])
        with g_col:
            st.plotly_chart(build_probability_gauge(prob, threshold), width="stretch")
        with k_col:
            render_kpi_row(
                [
                    {"label": "Subscription Probability", "value": f"{prob*100:.2f}%", "sub": f"Decision cutoff: {threshold:.2f}"},
                    {"label": "Predicted Decision", "value": pred_result, "sub": "Likely ≥ 0.16 | Unlikely < 0.16", "tone": "" if "Likely" in pred_result else "amber"},
                    {"label": "Potential Segment", "value": segment, "sub": f"Priority: {row['Marketing_Priority'].iloc[0]}"},
                    {"label": "Engineered Debt Count", "value": f"{int(row['financial_commitments'].iloc[0])}", "sub": f"Age tier: {row['age_group'].iloc[0]} • Bal: {row['balance_category'].iloc[0]}", "tone": "muted"},
                ],
                columns_per_row=2,
            )
            st.caption(
                "Note: This probability is a statistical likelihood estimate from historical patterns—it does not guarantee subscription."
            )

        exp = explain_single_customer(row, model, config["features"])
        st.plotly_chart(
            build_shap_local_chart(exp["contributions"], top_n=10, title="Why This Prediction? Local SHAP Feature Impacts"),
            width="stretch",
        )

        profile = {
            "Age": int(row["age"].iloc[0]),
            "Job": row["job"].iloc[0],
            "Marital": row["marital"].iloc[0],
            "Education": row["education"].iloc[0],
            "Balance": f"€{int(row['balance'].iloc[0]):,}",
            "Housing / Loan": f"{row['housing'].iloc[0]} / {row['loan'].iloc[0]}",
            "Contact": row["contact"].iloc[0],
            "Month / Day": f"{str(row['month'].iloc[0]).upper()} {int(row['day'].iloc[0])}",
            "Prev Outcome": row["poutcome"].iloc[0],
            "Previous Contacts": int(row["previous"].iloc[0]),
        }
        render_customer_decision_card(
            customer_id="PROSPECT-LIVE-001",
            probability=prob,
            predicted_label=pred_result,
            threshold=threshold,
            segment=segment,
            priority_rank="Real-Time Single Scoring",
            action_text=action_txt,
            profile=profile,
            shap_df=exp["contributions"],
            key_prefix="studio_live",
        )
