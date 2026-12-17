"""Module 5: Customer Segmentation Explorer (Test-Set Evaluation)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.cards import render_kpi_row
from dashboard.components.charts import build_segment_bar_chart
from dashboard.utils.data_loader import load_test_predictions
from dashboard.utils.styling import PALETTE, SEGMENT_COLORS, apply_plotly_theme, render_page_header


def render_page(config: dict) -> None:
    render_page_header(
        eyebrow="Module 05 • Propensity Tier Analytics",
        title_prefix="Customer",
        title_accent="Segmentation",
        title_suffix="Intelligence",
        subtitle=(
            "Tiered probability stratification across the held-out test dataset (n = 9,043): "
            "High Potential (≥ 60%), Medium Potential (30%–60%), and Low Potential (< 30%)."
        ),
    )

    df = load_test_predictions()

    st.info(
        "Retrospective Evaluation Notice: Segment counts and actual conversion rates below come from the "
        "held-out test evaluation split (n = 9,043). Historical test conversion rates are evaluation metrics "
        "and do not guarantee future campaign conversion rates."
    )

    order = ["High Potential", "Medium Potential", "Low Potential"]
    summary = (
        df.groupby("Customer_Segment")
        .agg(
            Customers=("Subscription_Probability", "count"),
            Avg_Probability=("Subscription_Probability", "mean"),
            Actual_Subscribers=("Actual_Subscription", "sum"),
            Actual_Conversion_Rate=("Actual_Subscription", "mean"),
        )
        .reindex(order)
        .reset_index()
    )
    summary["Customer_Share_Pct"] = summary["Customers"] / len(df) * 100.0
    summary["Avg_Probability_Pct"] = summary["Avg_Probability"] * 100.0
    summary["Actual_Conversion_Pct"] = summary["Actual_Conversion_Rate"] * 100.0

    high_r = summary[summary["Customer_Segment"] == "High Potential"].iloc[0]
    med_r = summary[summary["Customer_Segment"] == "Medium Potential"].iloc[0]
    low_r = summary[summary["Customer_Segment"] == "Low Potential"].iloc[0]

    render_kpi_row(
        [
            {"label": "High Potential (≥ 60%)", "value": f"{int(high_r['Customers']):,}", "sub": f"Avg Prob {high_r['Avg_Probability_Pct']:.2f}% • {int(high_r['Actual_Subscribers']):,} actual subs"},
            {"label": "Medium Potential (30%–60%)", "value": f"{int(med_r['Customers']):,}", "sub": f"Avg Prob {med_r['Avg_Probability_Pct']:.2f}% • {int(med_r['Actual_Subscribers']):,} actual subs", "tone": "amber"},
            {"label": "Low Potential (< 30%)", "value": f"{int(low_r['Customers']):,}", "sub": f"Avg Prob {low_r['Avg_Probability_Pct']:.2f}% • {int(low_r['Actual_Subscribers']):,} actual subs", "tone": "muted"},
            {"label": "Top-2 Tier Share of Subs", "value": f"{(high_r['Actual_Subscribers']+med_r['Actual_Subscribers'])/df['Actual_Subscription'].sum()*100:.1f}%", "sub": f"From only {(high_r['Customers']+med_r['Customers'])/len(df)*100:.2f}% of customers"},
        ],
        columns_per_row=4,
    )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(build_segment_bar_chart(df), width="stretch")
    with c2:
        comp_melt = summary.melt(
            id_vars="Customer_Segment",
            value_vars=["Avg_Probability_Pct", "Actual_Conversion_Pct"],
            var_name="Metric",
            value_name="Percentage",
        )
        comp_melt["Metric"] = comp_melt["Metric"].replace({
            "Avg_Probability_Pct": "Avg Predicted Probability (%)",
            "Actual_Conversion_Pct": "Retrospective Actual Conversion (%)",
        })
        fig_cmp = px.bar(
            comp_melt,
            x="Customer_Segment",
            y="Percentage",
            color="Metric",
            barmode="group",
            text=comp_melt["Percentage"].map(lambda v: f"{v:.1f}%"),
            color_discrete_map={
                "Avg Predicted Probability (%)": PALETTE["emerald_bright"],
                "Retrospective Actual Conversion (%)": "#F59E0B",
            },
            title="Predicted Probability vs Retrospective Actual Conversion by Segment",
        )
        fig_cmp.update_traces(textposition="outside")
        st.plotly_chart(apply_plotly_theme(fig_cmp, 340), width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        fig_share = px.pie(
            summary,
            names="Customer_Segment",
            values="Customers",
            hole=0.55,
            color="Customer_Segment",
            color_discrete_map=SEGMENT_COLORS,
            title="Customer Volume Share by Segment",
        )
        st.plotly_chart(apply_plotly_theme(fig_share, 340), width="stretch")
    with c4:
        fig_prob = px.histogram(
            df,
            x="Subscription_Probability",
            color="Customer_Segment",
            nbins=45,
            color_discrete_map=SEGMENT_COLORS,
            category_orders={"Customer_Segment": order},
            title="Probability Distribution Across Segments",
        )
        st.plotly_chart(apply_plotly_theme(fig_prob, 340), width="stretch")

    st.subheader("Segment Summary Table (Test Set)")
    disp_sum = summary[[
        "Customer_Segment", "Customers", "Customer_Share_Pct",
        "Avg_Probability_Pct", "Actual_Subscribers", "Actual_Conversion_Pct",
    ]].copy()
    disp_sum.columns = [
        "Customer Segment", "Test Customers", "Share (%)",
        "Avg Predicted Prob (%)", "Actual Subscribers", "Retrospective Conv Rate (%)",
    ]
    for col in ["Share (%)", "Avg Predicted Prob (%)", "Retrospective Conv Rate (%)"]:
        disp_sum[col] = disp_sum[col].round(2)
    st.dataframe(disp_sum, width="stretch", hide_index=True)

    st.subheader("Segment Explorer & Customer Priority Ranking")
    f1, f2, f3 = st.columns(3)
    seg_sel = f1.multiselect("Segment", order, default=["High Potential", "Medium Potential"])
    job_sel = f2.multiselect("Job", sorted(df["job"].unique().tolist()), default=[])
    top_n = f3.slider("Rows to Display", 10, 500, 100, step=10)

    exp_df = df.copy()
    if seg_sel:
        exp_df = exp_df[exp_df["Customer_Segment"].isin(seg_sel)]
    if job_sel:
        exp_df = exp_df[exp_df["job"].isin(job_sel)]
    exp_df = exp_df.sort_values("Customer_Rank", ascending=True)

    cols = [
        "Customer_Rank", "Test_Customer_ID", "Customer_Segment", "Marketing_Priority",
        "Subscription_Probability", "Prediction_Result", "age", "job", "balance",
        "contact", "month", "poutcome", "Actual_Subscription",
    ]
    col_left, col_right = st.columns([2, 1])
    col_left.caption(f"Filtered segment records: {len(exp_df):,}")
    col_right.download_button(
        "⬇️ Download Segment Customer List (CSV)",
        data=exp_df[cols].to_csv(index=False).encode("utf-8"),
        file_name="bankvision_segmented_customers.csv",
        mime="text/csv",
        width="stretch",
    )
    st.dataframe(exp_df.head(top_n)[cols], width="stretch", hide_index=True)
