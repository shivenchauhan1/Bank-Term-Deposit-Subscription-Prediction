"""Module 12 / Innovation 2: What-If Campaign Simulator."""

from __future__ import annotations

import math
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.cards import render_kpi_row
from dashboard.utils.data_loader import load_test_predictions
from dashboard.utils.styling import PALETTE, apply_plotly_theme, render_page_header


def _simulate_scenario(
    df: pd.DataFrame,
    name: str,
    threshold: float,
    max_capacity: int,
    cost_per_contact: float,
    budget: float,
) -> dict:
    qualified = df[df["Subscription_Probability"] >= threshold].sort_values("Subscription_Probability", ascending=False)
    budget_cap = int(math.floor(budget / cost_per_contact)) if cost_per_contact > 0 else len(qualified)
    eff_cap = min(max_capacity, budget_cap, len(qualified))
    selected = qualified.head(eff_cap)

    total_expected_pool = float(df["Subscription_Probability"].sum())
    sel_expected = float(selected["Subscription_Probability"].sum()) if len(selected) else 0.0
    coverage = (sel_expected / total_expected_pool * 100.0) if total_expected_pool > 0 else 0.0
    return {
        "Scenario": name,
        "Threshold": threshold,
        "Qualified_Pool": len(qualified),
        "Selected_Customers": len(selected),
        "Excluded_Customers": len(df) - len(selected),
        "Estimated_Potential_Subs": round(sel_expected, 1),
        "Avg_Probability_Pct": round(float(selected["Subscription_Probability"].mean() * 100), 2) if len(selected) else 0.0,
        "Estimated_Cost": round(len(selected) * cost_per_contact, 2),
        "Potential_Coverage_Pct": round(coverage, 2),
    }


def render_page(config: dict) -> None:
    render_page_header(
        eyebrow="Module 12 • Innovation 02 • Interactive Decision & Budget Simulation",
        title_prefix="What-If",
        title_accent="Campaign",
        title_suffix="Simulator",
        subtitle=(
            "Stress-test decision thresholds, budget limits, contact costs, and capacity constraints. "
            "Compare custom outreach strategies against baseline scenarios."
        ),
    )

    df = load_test_predictions()

    st.info(
        "Model Integrity Notice: Adjusting the decision threshold or campaign parameters changes only the "
        "contact selection rule and simulated estimates—it does NOT modify or retrain the underlying trained "
        "Gradient Boosting model or its predicted probabilities."
    )

    with st.expander("Interactive Scenario Controls", expanded=True):
        s1, s2, s3 = st.columns(3)
        sim_thresh = s1.slider("Decision Threshold", 0.05, 0.80, float(config.get("threshold", 0.16)), step=0.01)
        sim_capacity = s2.slider("Maximum Contact Capacity", 100, len(df), 1500, step=100)
        sim_cost = s3.number_input("Estimated Cost per Contact (€)", min_value=0.5, max_value=100.0, value=6.0, step=0.5)

        s4, s5 = st.columns(2)
        sim_budget = s4.number_input("Marketing Budget (€)", min_value=200, max_value=500000, value=7500, step=250)
        target_prob_level = s5.slider("High-Conviction Target Probability Filter", 0.05, 0.80, 0.30, step=0.01)

    effective_cutoff = max(sim_thresh, target_prob_level if st.checkbox("Enforce Target Probability Level as Floor", value=False) else sim_thresh)
    custom = _simulate_scenario(df, "Custom Scenario", effective_cutoff, sim_capacity, sim_cost, sim_budget)

    render_kpi_row(
        [
            {"label": "Customers Selected", "value": f"{custom['Selected_Customers']:,}", "sub": f"From {custom['Qualified_Pool']:,} above cutoff"},
            {"label": "Predicted Potential Subs", "value": f"{custom['Estimated_Potential_Subs']:,.1f}", "sub": "Projected Σ P(sub) in selection"},
            {"label": "Avg Predicted Probability", "value": f"{custom['Avg_Probability_Pct']:.2f}%", "sub": f"Cutoff ≥ {effective_cutoff:.2f}"},
            {"label": "Estimated Campaign Cost", "value": f"€{custom['Estimated_Cost']:,.2f}", "sub": f"Budget cap €{sim_budget:,.2f}", "tone": "muted"},
            {"label": "Customers Excluded", "value": f"{custom['Excluded_Customers']:,}", "sub": f"{custom['Excluded_Customers']/len(df)*100:.1f}% avoided", "tone": "amber"},
            {"label": "Potential Campaign Coverage", "value": f"{custom['Potential_Coverage_Pct']:.2f}%", "sub": "Share of total expected propensity"},
        ],
        columns_per_row=3,
    )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # Multi-scenario comparison
    scenarios = [
        _simulate_scenario(df, "Validation Baseline (0.16)", 0.16, sim_capacity, sim_cost, sim_budget),
        _simulate_scenario(df, "Focused Mid-Tier (0.30)", 0.30, sim_capacity, sim_cost, sim_budget),
        _simulate_scenario(df, "High-Potential Only (0.60)", 0.60, sim_capacity, sim_cost, sim_budget),
        custom,
    ]
    comp_df = pd.DataFrame(scenarios)

    c1, c2 = st.columns(2)
    with c1:
        fig_sc = px.bar(
            comp_df,
            x="Scenario",
            y="Estimated_Potential_Subs",
            color="Scenario",
            text="Estimated_Potential_Subs",
            color_discrete_sequence=["#64748B", PALETTE["teal"], "#F59E0B", PALETTE["emerald_bright"]],
            title="Estimated Potential Subscribers Across Scenarios",
        )
        fig_sc.update_traces(textposition="outside")
        fig_sc.update_layout(showlegend=False, yaxis_title="Estimated Potential Subscribers")
        st.plotly_chart(apply_plotly_theme(fig_sc, 360), width="stretch")

    with c2:
        fig_cov = go.Figure()
        fig_cov.add_trace(
            go.Bar(
                x=comp_df["Scenario"],
                y=comp_df["Selected_Customers"],
                name="Selected Customers",
                marker_color="#334155",
            )
        )
        fig_cov.add_trace(
            go.Scatter(
                x=comp_df["Scenario"],
                y=comp_df["Potential_Coverage_Pct"],
                name="Propensity Coverage (%)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color=PALETTE["emerald_bright"], width=2.8),
            )
        )
        fig_cov.update_layout(
            title="Contact Volume vs Propensity Coverage (%)",
            yaxis=dict(title="Selected Customers"),
            yaxis2=dict(title="Coverage (%)", overlaying="y", side="right", showgrid=False),
        )
        st.plotly_chart(apply_plotly_theme(fig_cov, 360), width="stretch")

    st.subheader("Scenario Comparison Matrix (Simulated Estimates)")
    st.dataframe(comp_df, width="stretch", hide_index=True)
