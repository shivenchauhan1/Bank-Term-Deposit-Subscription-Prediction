"""Module 10: Batch Customer Prediction Engine."""

from __future__ import annotations

from io import BytesIO
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.cards import render_kpi_row
from dashboard.components.charts import build_segment_bar_chart
from dashboard.utils.data_loader import load_model, load_test_predictions
from dashboard.utils.feature_engineering import ORIGINAL_INPUT_COLUMNS, validate_prediction_dataframe
from dashboard.utils.prediction_engine import predict_customers
from dashboard.utils.styling import PALETTE, apply_plotly_theme, render_page_header


def render_page(config: dict) -> None:
    render_page_header(
        eyebrow="Module 10 • Bulk Prospect Scoring",
        title_prefix="Batch",
        title_accent="Prediction",
        title_suffix="Pipeline",
        subtitle=(
            "Upload a CSV file containing the 14 pre-campaign customer columns to run Notebook 02 feature "
            "engineering, Gradient Boosting scoring, segmentation, and CSV/Excel export."
        ),
    )

    model = load_model()
    threshold = float(config.get("threshold", 0.16))

    # Provide downloadable clean template built from 25 test feature rows (without target/outputs)
    sample_src = load_test_predictions()[ORIGINAL_INPUT_COLUMNS].head(25)

    c_info, c_tpl = st.columns([2.3, 1])
    with c_info:
        st.info(
            f"Required CSV Columns (14 pre-call inputs): {', '.join(ORIGINAL_INPUT_COLUMNS)}. "
            "Any `duration`, `campaign`, or `y` columns are automatically ignored/excluded for leakage prevention."
        )
    with c_tpl:
        st.download_button(
            "⬇️ Download Sample Batch CSV (25 rows)",
            data=sample_src.to_csv(index=False).encode("utf-8"),
            file_name="bankvision_batch_template.csv",
            mime="text/csv",
            width="stretch",
        )

    uploaded = st.file_uploader("Upload Customer CSV for Batch Scoring", type=["csv"])
    use_demo = st.button("🚀 Score 100 Sample Unlabeled Profiles (Demo Batch)", width="content")

    raw_batch = None
    if uploaded is not None:
        try:
            raw_batch = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Failed to read uploaded CSV: {exc}")
            return
    elif use_demo:
        raw_batch = load_test_predictions()[ORIGINAL_INPUT_COLUMNS].sample(100, random_state=42).reset_index(drop=True)
    elif "batch_predictions" in st.session_state:
        scored = st.session_state["batch_predictions"]
        raw_batch = None
    else:
        return

    if raw_batch is not None:
        dropped_leakage = [c for c in ["duration", "campaign", "y", "Actual_Subscription"] if c in raw_batch.columns]
        if dropped_leakage:
            st.warning(f"Leakage guard removed disallowed columns before scoring: {', '.join(dropped_leakage)}")
            raw_batch = raw_batch.drop(columns=dropped_leakage)

        ok, errs = validate_prediction_dataframe(raw_batch)
        if not ok:
            for e in errs:
                st.error(e)
            return

        scored = predict_customers(raw_batch, model, config)
        scored.insert(0, "Batch_Customer_ID", [f"BAT-{i:04d}" for i in range(1, len(scored) + 1)])
        scored = scored.sort_values("Subscription_Probability", ascending=False).reset_index(drop=True)
        st.session_state["batch_predictions"] = scored

    scored = st.session_state["batch_predictions"]
    likely_n = int(scored["Predicted_Subscription"].sum())
    high_n = int((scored["Customer_Segment"] == "High Potential").sum())
    avg_p = float(scored["Subscription_Probability"].mean()) * 100.0

    render_kpi_row(
        [
            {"label": "Customers Scored", "value": f"{len(scored):,}", "sub": "Pre-call pipeline"},
            {"label": "Predicted Subscribers", "value": f"{likely_n:,}", "sub": f"{likely_n/len(scored)*100:.2f}% at ≥ {threshold:.2f}"},
            {"label": "High Potential Tier", "value": f"{high_n:,}", "sub": "Probability ≥ 60%"},
            {"label": "Avg Predicted Probability", "value": f"{avg_p:.2f}%", "sub": "Portfolio mean", "tone": "muted"},
        ],
        columns_per_row=4,
    )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(build_segment_bar_chart(scored), width="stretch")
    with c2:
        fig_hist = px.histogram(
            scored,
            x="Subscription_Probability",
            nbins=30,
            color="Prediction_Result",
            color_discrete_map={"Likely to Subscribe": PALETTE["emerald_bright"], "Unlikely to Subscribe": "#475569"},
            title="Batch Predicted Probability Distribution",
        )
        fig_hist.add_vline(x=threshold, line_dash="dash", line_color="#F59E0B", annotation_text=f"Threshold {threshold:.2f}")
        st.plotly_chart(apply_plotly_theme(fig_hist, 340), width="stretch")

    st.subheader("Scored Batch Output (Sorted by Priority)")
    display_cols = [
        "Customer_Rank", "Batch_Customer_ID", "Subscription_Probability",
        "Prediction_Result", "Customer_Segment", "Marketing_Priority",
        "age", "job", "balance", "contact", "month", "poutcome", "Recommended_Action",
    ]
    st.dataframe(scored[display_cols], width="stretch", hide_index=True)

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "⬇️ Download Batch Predictions (CSV)",
        data=scored.to_csv(index=False).encode("utf-8"),
        file_name="bankvision_batch_predictions.csv",
        mime="text/csv",
        width="stretch",
    )
    xlsx_buf = BytesIO()
    with pd.ExcelWriter(xlsx_buf, engine="openpyxl") as writer:
        scored.to_excel(writer, index=False, sheet_name="Batch_Predictions")
    dl2.download_button(
        "⬇️ Download Batch Predictions (Excel .xlsx)",
        data=xlsx_buf.getvalue(),
        file_name="bankvision_batch_predictions.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )
