"""Module 11 / Innovation 1: Smart Marketing Allocation Engine."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.cards import render_kpi_row
from dashboard.utils.data_loader import load_test_predictions
from dashboard.utils.styling import PALETTE, apply_plotly_theme, render_page_header


def render_page(config: dict) -> None:
    render_page_header(
        eyebrow="Module 11 • Innovation 01 • Budget-Constrained Prioritization",
        title_prefix="Smart Marketing",
        title_accent="Allocation",
        title_suffix="Engine",
        subtitle=(
            "Rank and select outreach targets purely from predicted subscription probabilities subject to "
            "marketing budget, call capacity, segment focus, and minimum probability cutoff."
        ),
    )

    df = load_test_predictions()

    st.info(
        "Allocation Integrity Guarantee: Customer ranking and selection rely exclusively on predicted "
        "subscription probabilities (`Subscription_Probability`). Actual subscription labels are never used "
        "to select customers or optimize outreach, and estimated subscriber counts are probability-based projections."
    )

    with st.expander("Campaign Resource & Constraint Configuration", expanded=True):
        c1, c2, c3 = st.columns(3)
        budget = c1.number_input("Available Marketing Budget (€)", min_value=100, max_value=500000, value=5000, step=250)
        cost_per_contact = c2.number_input("Estimated Cost per Contact (€)", min_value=0.5, max_value=100.0, value=5.0, step=0.5)
        max_capacity = c3.slider("Maximum Customer Contact Capacity", min_value=50, max_value=len(df), value=1200, step=50)

        c4, c5 = st.columns(2)
        seg_options = ["All Segments", "High Potential Only", "High + Medium Potential", "Medium Potential Only"]
        priority_seg = c4.selectbox("Priority Segment Filter", seg_options, index=0)
        min_prob = c5.slider("Minimum Predicted Probability Threshold", 0.00, 0.90, float(config.get("threshold", 0.16)), step=0.01)

    pool = df.copy()
    if priority_seg == "High Potential Only":
        pool = pool[pool["Customer_Segment"] == "High Potential"]
    elif priority_seg == "High + Medium Potential":
        pool = pool[pool["Customer_Segment"].isin(["High Potential", "Medium Potential"])]
    elif priority_seg == "Medium Potential Only":
        pool = pool[pool["Customer_Segment"] == "Medium Potential"]

    pool = pool[pool["Subscription_Probability"] >= min_prob].sort_values("Subscription_Probability", ascending=False).reset_index(drop=True)

    budget_cap = int(math.floor(budget / cost_per_contact)) if cost_per_contact > 0 else len(pool)
    effective_cap = min(max_capacity, budget_cap, len(pool))
    selected = pool.head(effective_cap).copy()
    selected["Allocation_Rank"] = range(1, len(selected) + 1)

    est_cost = len(selected) * cost_per_contact
    # Expected potential subscribers = sum of predicted probabilities (unbiased expectation under calibrated probabilities)
    est_expected_subs = float(selected["Subscription_Probability"].sum()) if len(selected) else 0.0
    avg_sel_prob = float(selected["Subscription_Probability"].mean()) * 100.0 if len(selected) else 0.0
    binding_limit = "Budget" if budget_cap < max_capacity else "Capacity" if max_capacity <= len(pool) else "Eligible Pool"

    render_kpi_row(
        [
            {"label": "Customers Selected", "value": f"{len(selected):,}", "sub": f"Binding constraint: {binding_limit}"},
            {"label": "Estimated Contact Cost", "value": f"€{est_cost:,.2f}", "sub": f"of €{budget:,.2f} budget ({est_cost/budget*100:.1f}%)", "tone": "muted"},
            {"label": "Est. Potential Subscribers", "value": f"{est_expected_subs:,.1f}", "sub": "Expected value Σ P(sub) — not guaranteed"},
            {"label": "Avg Predicted Probability", "value": f"{avg_sel_prob:.2f}%", "sub": f"Eligible pool: {len(pool):,} customers"},
        ],
        columns_per_row=4,
    )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    if selected.empty:
        st.warning("No customers satisfy the minimum probability and segment filters.")
        return

    # Cumulative Priority Gains Chart
    selected["Cumulative_Expected_Subs"] = selected["Subscription_Probability"].cumsum()
    selected["Cumulative_Cost"] = selected["Allocation_Rank"] * cost_per_contact

    ch1, ch2 = st.columns(2)
    with ch1:
        fig_gain = go.Figure()
        fig_gain.add_trace(
            go.Scatter(
                x=selected["Allocation_Rank"],
                y=selected["Cumulative_Expected_Subs"],
                mode="lines",
                name="Expected Potential Subscribers (Σ Prob)",
                line=dict(color=PALETTE["emerald_bright"], width=2.8),
                fill="tozeroy",
                fillcolor="rgba(16, 185, 129, 0.14)",
            )
        )
        fig_gain.update_layout(
            title="Cumulative Expected Potential Subscribers by Outreach Rank",
            xaxis_title="Prioritized Customers Contacted",
            yaxis_title="Estimated Potential Subscribers (Projected)",
        )
        st.plotly_chart(apply_plotly_theme(fig_gain, 360), width="stretch")

    with ch2:
        fig_decay = go.Figure()
        fig_decay.add_trace(
            go.Scatter(
                x=selected["Allocation_Rank"],
                y=selected["Subscription_Probability"] * 100.0,
                mode="lines",
                name="Predicted Probability (%)",
                line=dict(color="#F59E0B", width=2.5),
            )
        )
        fig_decay.add_hline(y=min_prob * 100.0, line_dash="dash", line_color="#94A3B8", annotation_text=f"Min Cutoff {min_prob*100:.0f}%")
        fig_decay.update_layout(
            title="Priority Decay Curve Across Selected Queue",
            xaxis_title="Allocation Priority Rank",
            yaxis_title="Predicted Probability (%)",
        )
        st.plotly_chart(apply_plotly_theme(fig_decay, 360), width="stretch")

    st.subheader("Recommended Customer Outreach Queue")
    out_cols = [
        "Allocation_Rank", "Test_Customer_ID", "Customer_Segment", "Marketing_Priority",
        "Subscription_Probability", "age", "job", "balance", "contact", "month", "poutcome",
    ]
    d1, d2 = st.columns([3, 1])
    d1.caption(
        f"Displaying prioritized outreach list (top {min(250, len(selected))} of {len(selected):,} selected). "
        "Actual outcomes are intentionally omitted from prioritization."
    )
    d2.download_button(
        "⬇️ Download Recommended List (CSV)",
        data=selected[out_cols].to_csv(index=False).encode("utf-8"),
        file_name="bankvision_smart_marketing_allocation.csv",
        mime="text/csv",
        width="stretch",
    )
    st.dataframe(selected.head(250)[out_cols], width="stretch", hide_index=True)
