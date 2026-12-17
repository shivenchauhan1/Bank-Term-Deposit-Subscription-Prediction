"""Module 13 / Innovation 3: Human-in-the-Loop Review Center."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.cards import render_kpi_row
from dashboard.utils.data_loader import load_test_predictions
from dashboard.utils.styling import PALETTE, apply_plotly_theme, render_page_header


def render_page(config: dict) -> None:
    render_page_header(
        eyebrow="Module 13 • Innovation 03 • Governance & Escalation Workflow",
        title_prefix="Human-in-the-Loop",
        title_accent="Review",
        title_suffix="Center",
        subtitle=(
            "Route model predictions into automatic high-confidence decisions, manual advisor review, or "
            "low-confidence deferral based on configurable certainty thresholds."
        ),
    )

    st.warning(
        "Probability vs. Confidence Distinction: For a binary classifier, the positive-class probability "
        "P(subscribe | x) is NOT by itself a calibrated measure of prediction correctness. Predictions near the "
        "0.16 decision boundary carry higher classification uncertainty, whereas very low probabilities (e.g., 0.04) "
        "represent high confidence for 'No Subscription' and very high probabilities (e.g., 0.75) represent high "
        "confidence for 'Likely to Subscribe'."
    )

    has_batch = "batch_predictions" in st.session_state and len(st.session_state["batch_predictions"]) > 0
    mode_options = ["Test-Set Retrospective Audit (with Actual Labels)"]
    if has_batch:
        mode_options.append("Latest Batch Predictions (Future Unlabeled Mode)")
    mode = st.radio("Evaluation Dataset Source", mode_options, horizontal=True)
    is_retrospective = mode.startswith("Test-Set")

    if is_retrospective:
        df = load_test_predictions().copy()
        id_col = "Test_Customer_ID"
    else:
        df = st.session_state["batch_predictions"].copy()
        id_col = "Batch_Customer_ID"
        st.info("Future Prediction Mode: Actual subscription outcomes are unknown, so retrospective accuracy is intentionally omitted.")

    threshold = float(config.get("threshold", 0.16))

    with st.expander("Confidence Routing Thresholds", expanded=True):
        c1, c2 = st.columns(2)
        auto_pos_cutoff = c1.slider(
            "Auto-Accept Positive Threshold (High-Confidence Likely)",
            min_value=0.35,
            max_value=0.90,
            value=0.55,
            step=0.05,
        )
        low_conf_floor = c2.slider(
            "Manual Review Lower Bound (Below this = Auto/Low-Risk Skip)",
            min_value=0.05,
            max_value=0.30,
            value=0.14,
            step=0.01,
        )

    # Distance from decision threshold as operational confidence proxy
    probs = df["Subscription_Probability"]
    # Classify into the three operational bands:
    # 1. Auto-Accepted High-Confidence: >= auto_pos_cutoff OR < low_conf_floor (clear negative or clear positive)
    # 2. Manual Review Required: borderline around decision cutoff [low_conf_floor, 0.35)
    # 3. Low-Confidence Moderate Band: [0.35, auto_pos_cutoff) needing secondary check / low-confidence positive
    review_mid_top = min(auto_pos_cutoff, 0.35)
    df["Review_Band"] = np.select(
        [
            (probs >= auto_pos_cutoff) | (probs < low_conf_floor),
            (probs >= low_conf_floor) & (probs < review_mid_top),
        ],
        [
            "Auto-Accepted High-Confidence",
            "Manual Review Required",
        ],
        default="Low-Confidence Predictions",
    )
    df["Confidence_Score"] = np.abs(probs - threshold)

    auto_df = df[df["Review_Band"] == "Auto-Accepted High-Confidence"]
    manual_df = df[df["Review_Band"] == "Manual Review Required"]
    low_df = df[df["Review_Band"] == "Low-Confidence Predictions"]

    auto_pct = len(auto_df) / len(df) * 100.0
    manual_pct = len(manual_df) / len(df) * 100.0

    kpis = [
        {"label": "Auto Decision Rate", "value": f"{auto_pct:.1f}%", "sub": f"{len(auto_df):,} high-confidence records"},
        {"label": "Manual Review Workload", "value": f"{len(manual_df):,}", "sub": f"{manual_pct:.1f}% borderline near {threshold:.2f}", "tone": "amber"},
        {"label": "Low-Confidence Queue", "value": f"{len(low_df):,}", "sub": f"{len(low_df)/len(df)*100:.1f}% mid-probability band", "tone": "muted"},
    ]
    if is_retrospective:
        auto_acc = auto_df["Is_Correct"].mean() * 100.0 if len(auto_df) else 0.0
        kpis.append({"label": "Auto-Group Accuracy (Test)", "value": f"{auto_acc:.2f}%", "sub": "Computed on retrospective labels"})
    else:
        kpis.append({"label": "Total Batch Records", "value": f"{len(df):,}", "sub": "Actual accuracy N/A (future data)", "tone": "muted"})

    render_kpi_row(kpis, columns_per_row=4)
    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        band_counts = df["Review_Band"].value_counts().reset_index()
        band_counts.columns = ["Review Tier", "Customers"]
        fig_b = px.bar(
            band_counts,
            x="Review Tier",
            y="Customers",
            color="Review Tier",
            text="Customers",
            color_discrete_map={
                "Auto-Accepted High-Confidence": PALETTE["emerald_bright"],
                "Manual Review Required": "#F59E0B",
                "Low-Confidence Predictions": "#64748B",
            },
            title="Operational Routing Distribution",
        )
        fig_b.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig_b.update_layout(showlegend=False)
        st.plotly_chart(apply_plotly_theme(fig_b, 350), width="stretch")

    with c2:
        if is_retrospective:
            df["Prob_Bin"] = pd.cut(df["Subscription_Probability"], bins=[0, 0.10, 0.16, 0.30, 0.55, 1.0]).astype(str)
            cal = (
                df.groupby("Prob_Bin", observed=False)
                .agg(Correctness_Rate=("Is_Correct", "mean"), Customers=("Is_Correct", "count"))
                .reset_index()
            )
            cal["Correctness_Pct"] = cal["Correctness_Rate"] * 100.0
            fig_cc = px.bar(
                cal,
                x="Prob_Bin",
                y="Correctness_Pct",
                text=cal["Correctness_Pct"].map(lambda v: f"{v:.1f}%"),
                color="Correctness_Pct",
                color_continuous_scale=["#F87171", "#F59E0B", "#10B981"],
                title="Confidence vs Observed Correctness Rate (Test Set)",
            )
            fig_cc.update_traces(textposition="outside")
            fig_cc.update_layout(coloraxis_showscale=False, xaxis_title="Probability Bin", yaxis_title="Correctness (%)")
            st.plotly_chart(apply_plotly_theme(fig_cc, 350), width="stretch")
        else:
            fig_conf = px.histogram(
                df,
                x="Subscription_Probability",
                color="Review_Band",
                nbins=30,
                color_discrete_map={
                    "Auto-Accepted High-Confidence": PALETTE["emerald_bright"],
                    "Manual Review Required": "#F59E0B",
                    "Low-Confidence Predictions": "#64748B",
                },
                title="Batch Probability Distribution by Review Band",
            )
            st.plotly_chart(apply_plotly_theme(fig_conf, 350), width="stretch")

    if is_retrospective:
        err_band = (
            df.groupby("Review_Band")["Is_Correct"]
            .agg(Total="count", Correct="sum")
            .reset_index()
        )
        err_band["Errors"] = err_band["Total"] - err_band["Correct"]
        err_band["Error_Rate_Pct"] = (err_band["Errors"] / err_band["Total"] * 100.0).round(2)
        st.subheader("Error Distribution by Review Tier (Retrospective Test Audit)")
        st.dataframe(err_band, width="stretch", hide_index=True)

    st.subheader("Interactive Manual Review Queue")
    queue_filter = st.selectbox(
        "Filter Queue Tier",
        ["Manual Review Required", "Low-Confidence Predictions", "Auto-Accepted High-Confidence"],
    )
    queue_df = df[df["Review_Band"] == queue_filter].head(100).copy()

    if "review_statuses" not in st.session_state:
        st.session_state["review_statuses"] = {}

    queue_df["Manual_Review_Status"] = [
        st.session_state["review_statuses"].get(cid, "Pending Review")
        for cid in queue_df[id_col]
    ]

    show_cols = [
        id_col, "Subscription_Probability", "Prediction_Result", "Review_Band",
        "Manual_Review_Status", "age", "job", "balance", "contact", "month", "poutcome",
    ]
    if is_retrospective:
        show_cols.append("Actual_Subscription")

    edited = st.data_editor(
        queue_df[show_cols],
        column_config={
            "Manual_Review_Status": st.column_config.SelectboxColumn(
                "Manual Review Status",
                options=["Pending Review", "Approved for Outreach", "Escalated to Advisor", "Deferred"],
                required=True,
            ),
            "Subscription_Probability": st.column_config.NumberColumn("Probability", format="%.4f"),
        },
        disabled=[c for c in show_cols if c != "Manual_Review_Status"],
        width="stretch",
        hide_index=True,
        key=f"review_editor_{queue_filter}_{is_retrospective}",
    )

    for _, erow in edited.iterrows():
        st.session_state["review_statuses"][erow[id_col]] = erow["Manual_Review_Status"]

    st.download_button(
        "⬇️ Download Reviewed Queue (CSV)",
        data=edited.to_csv(index=False).encode("utf-8"),
        file_name="bankvision_human_review_queue.csv",
        mime="text/csv",
    )
