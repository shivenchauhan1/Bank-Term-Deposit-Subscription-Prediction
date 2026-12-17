"""Module 7: Prediction Results Explorer (outputs/test_predictions.csv)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.cards import render_customer_decision_card, render_kpi_row
from dashboard.utils.data_loader import load_model, load_test_predictions
from dashboard.utils.explainability_engine import explain_single_customer
from dashboard.utils.prediction_engine import recommended_action
from dashboard.utils.styling import PALETTE, apply_plotly_theme, render_page_header


def render_page(config: dict) -> None:
    render_page_header(
        eyebrow="Module 07 • Test-Set Audit & Error Analysis",
        title_prefix="Prediction",
        title_accent="Results",
        title_suffix="Explorer",
        subtitle=(
            "Inspect all 9,043 test predictions side by side against actual subscription outcomes, "
            "filter errors, analyze probability confidence, and export results."
        ),
    )

    df = load_test_predictions()
    threshold = float(config.get("threshold", 0.16))

    with st.expander("Search & Prediction Filters", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        search_q = f1.text_input("Search customers (ID, job, month, poutcome)", "")
        actual_sel = f2.selectbox("Actual Subscription", ["All", "Subscribed (1)", "Not Subscribed (0)"])
        pred_sel = f3.selectbox("Predicted Subscription", ["All", "Likely (1)", "Unlikely (0)"])
        outcome_sel = f4.multiselect(
            "Prediction Outcome",
            ["True Positive", "True Negative", "False Positive", "False Negative"],
            default=[],
        )

        f5, f6 = st.columns([2, 1])
        prob_range = f5.slider("Predicted Probability Range", 0.0, 1.0, (0.0, 1.0), step=0.01)
        only_incorrect = f6.checkbox("Show only incorrect predictions", value=False)

    filt = df[(df["Subscription_Probability"] >= prob_range[0]) & (df["Subscription_Probability"] <= prob_range[1])]
    if actual_sel == "Subscribed (1)":
        filt = filt[filt["Actual_Subscription"] == 1]
    elif actual_sel == "Not Subscribed (0)":
        filt = filt[filt["Actual_Subscription"] == 0]
    if pred_sel == "Likely (1)":
        filt = filt[filt["Predicted_Subscription"] == 1]
    elif pred_sel == "Unlikely (0)":
        filt = filt[filt["Predicted_Subscription"] == 0]
    if outcome_sel:
        filt = filt[filt["Prediction_Outcome"].isin(outcome_sel)]
    if only_incorrect:
        filt = filt[filt["Is_Correct"] == 0]
    if search_q.strip():
        q = search_q.strip().lower()
        q_mask = pd.Series(False, index=filt.index)
        for col in ["Test_Customer_ID", "job", "marital", "education", "contact", "month", "poutcome", "Prediction_Outcome"]:
            q_mask |= filt[col].astype(str).str.lower().str.contains(q, na=False)
        filt = filt[q_mask]

    total_n = len(filt)
    correct_n = int(filt["Is_Correct"].sum()) if total_n else 0
    incorrect_n = total_n - correct_n
    acc_pct = (correct_n / total_n * 100.0) if total_n else 0.0
    act_subs = int(filt["Actual_Subscription"].sum()) if total_n else 0
    pred_subs = int(filt["Predicted_Subscription"].sum()) if total_n else 0

    render_kpi_row(
        [
            {"label": "Total Predictions", "value": f"{total_n:,}", "sub": f"From {len(df):,} test records", "tone": "muted"},
            {"label": "Correct Predictions", "value": f"{correct_n:,}", "sub": "TP + TN"},
            {"label": "Incorrect Predictions", "value": f"{incorrect_n:,}", "sub": "FP + FN", "tone": "amber"},
            {"label": "Filtered Accuracy", "value": f"{acc_pct:.2f}%", "sub": "Threshold 0.16"},
            {"label": "Actual Subscribers", "value": f"{act_subs:,}", "sub": f"{act_subs/total_n*100:.2f}% rate" if total_n else "0%", "tone": "muted"},
            {"label": "Predicted Subscribers", "value": f"{pred_subs:,}", "sub": f"{pred_subs/total_n*100:.2f}% flagged" if total_n else "0%", "tone": "muted"},
        ],
        columns_per_row=3,
    )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    if filt.empty:
        st.warning("No predictions match the active filter settings.")
        return

    c1, c2 = st.columns(2)
    with c1:
        fig_dist = px.histogram(
            filt,
            x="Subscription_Probability",
            color="Prediction_Outcome",
            nbins=40,
            color_discrete_map={
                "True Positive": PALETTE["emerald_bright"],
                "True Negative": "#475569",
                "False Positive": "#F59E0B",
                "False Negative": "#F87171",
            },
            title="Probability Confidence Distribution by Outcome",
        )
        fig_dist.add_vline(x=threshold, line_dash="dash", line_color="#34D399", annotation_text=f"Cutoff {threshold:.2f}")
        st.plotly_chart(apply_plotly_theme(fig_dist, 340), width="stretch")

    with c2:
        oc = filt["Prediction_Outcome"].value_counts().reset_index()
        oc.columns = ["Outcome", "Count"]
        fig_oc = px.bar(
            oc,
            x="Outcome",
            y="Count",
            color="Outcome",
            text="Count",
            color_discrete_map={
                "True Positive": PALETTE["emerald_bright"],
                "True Negative": "#475569",
                "False Positive": "#F59E0B",
                "False Negative": "#F87171",
            },
            title="Outcome Breakdown (TP / TN / FP / FN)",
        )
        fig_oc.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig_oc.update_layout(showlegend=False)
        st.plotly_chart(apply_plotly_theme(fig_oc, 340), width="stretch")

    view_df = filt.copy()
    view_df["Actual_Outcome"] = view_df["Actual_Subscription"].map({1: "Yes (1)", 0: "No (0)"})
    view_df["Predicted_Outcome"] = view_df["Predicted_Subscription"].map({1: "Yes (1)", 0: "No (0)"})
    view_df["Probability_Pct"] = (view_df["Subscription_Probability"] * 100).round(2)

    cols = [
        "Customer_Rank", "Test_Customer_ID", "Actual_Outcome", "Predicted_Outcome",
        "Prediction_Outcome", "Probability_Pct", "Customer_Segment", "age", "job",
        "balance", "contact", "month", "poutcome",
    ]
    d1, d2 = st.columns([3, 1])
    d1.caption(f"Showing top 200 of {len(view_df):,} filtered predictions (sorted by rank).")
    d2.download_button(
        "⬇️ Download Filtered Predictions",
        data=view_df[cols].to_csv(index=False).encode("utf-8"),
        file_name="bankvision_filtered_predictions.csv",
        mime="text/csv",
        width="stretch",
    )
    st.dataframe(view_df.head(200)[cols], width="stretch", hide_index=True)

    with st.expander("Inspect Customer Decision Card for Any Filtered Test Record", expanded=False):
        sample_ids = view_df.head(150)["Test_Customer_ID"].tolist()
        chosen_id = st.selectbox("Select Test Customer ID", sample_ids, key="results_card_id")
        row = df[df["Test_Customer_ID"] == chosen_id].iloc[[0]]
        model = load_model()
        exp = explain_single_customer(row, model, config["features"])
        prob = float(row["Subscription_Probability"].iloc[0])
        seg = str(row["Customer_Segment"].iloc[0])
        rank_str = f"#{int(row['Customer_Rank'].iloc[0]):,} / {len(df):,}"
        profile = {
            "Age": int(row["age"].iloc[0]),
            "Job": row["job"].iloc[0],
            "Balance": f"€{int(row['balance'].iloc[0]):,}",
            "Housing": row["housing"].iloc[0],
            "Loan": row["loan"].iloc[0],
            "Contact": row["contact"].iloc[0],
            "Month / Day": f"{str(row['month'].iloc[0]).upper()} {int(row['day'].iloc[0])}",
            "Prev Outcome": row["poutcome"].iloc[0],
        }
        render_customer_decision_card(
            customer_id=chosen_id,
            probability=prob,
            predicted_label=str(row["Prediction_Result"].iloc[0]),
            threshold=threshold,
            segment=seg,
            priority_rank=rank_str,
            action_text=recommended_action(prob, threshold),
            profile=profile,
            shap_df=exp["contributions"],
            key_prefix=f"res_{chosen_id}",
        )
