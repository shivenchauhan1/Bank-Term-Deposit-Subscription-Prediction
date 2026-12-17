"""Module 4: Campaign Intelligence & Subscription Trend Analysis."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.cards import render_kpi_row
from dashboard.utils.data_loader import load_enriched_dataset
from dashboard.utils.feature_engineering import MONTH_ORDER
from dashboard.utils.styling import PALETTE, apply_plotly_theme, render_page_header


def render_page(config: dict) -> None:
    render_page_header(
        eyebrow="Module 04 • Campaign Timing & Channel Telemetry",
        title_prefix="Campaign",
        title_accent="Intelligence",
        title_suffix="Center",
        subtitle=(
            "Analyze seasonality, day-of-month patterns, communication channels, and prior-campaign "
            "engagement history across all 45,211 historical banking records."
        ),
    )

    df = load_enriched_dataset()

    st.warning(
        "Leakage Prevention Notice: The predictive model intentionally excludes post-call `duration` and "
        "current-campaign `campaign` contact count. Historical charts below never feed those variables into "
        "future customer predictions."
    )

    prev_contacted = df[df["was_previously_contacted"] == 1]
    never_contacted = df[df["was_previously_contacted"] == 0]
    pout_success = df[df["poutcome"] == "success"]

    render_kpi_row(
        [
            {"label": "Cellular Conversion", "value": f"{df[df['contact']=='cellular']['target'].mean()*100:.2f}%", "sub": f"{int((df['contact']=='cellular').sum()):,} contacts"},
            {"label": "Previously Contacted Rate", "value": f"{prev_contacted['target'].mean()*100:.2f}%", "sub": f"vs {never_contacted['target'].mean()*100:.2f}% first-time"},
            {"label": "Prior Success Retention", "value": f"{pout_success['target'].mean()*100:.2f}%", "sub": f"{len(pout_success):,} prior successes"},
            {"label": "Peak Month (Mar)", "value": f"{df[df['month']=='mar']['target'].mean()*100:.2f}%", "sub": "Highest observed conversion rate"},
        ],
        columns_per_row=4,
    )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # 1. Monthly Conversion Heatmap (Month x Contact Channel)
    hm = (
        df.groupby(["month", "contact"])["target"]
        .mean()
        .reset_index()
    )
    hm["rate_pct"] = hm["target"] * 100
    hm_pivot = hm.pivot(index="contact", columns="month", values="rate_pct").reindex(columns=MONTH_ORDER)
    fig_hm = go.Figure(
        data=go.Heatmap(
            z=hm_pivot.values,
            x=[m.upper() for m in hm_pivot.columns],
            y=hm_pivot.index.tolist(),
            text=[[f"{v:.1f}%" if pd.notna(v) else "—" for v in row] for row in hm_pivot.values],
            texttemplate="%{text}",
            colorscale=[[0.0, "#091410"], [0.4, "#0F3E2D"], [1.0, "#10B981"]],
            colorbar=dict(title="Conv %"),
        )
    )
    fig_hm.update_layout(title="1. Monthly Conversion Rate Heatmap by Contact Channel (%)")
    st.plotly_chart(apply_plotly_theme(fig_hm, 330), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        ch_df = (
            df.groupby("contact")["target"]
            .agg(Customers="count", Subscribers="sum", Rate="mean")
            .reset_index()
        )
        ch_df["Rate_Pct"] = ch_df["Rate"] * 100
        fig_ch = px.bar(
            ch_df,
            x="contact",
            y="Rate_Pct",
            color="contact",
            text=ch_df["Rate_Pct"].map(lambda v: f"{v:.2f}%"),
            color_discrete_sequence=[PALETTE["emerald_bright"], PALETTE["teal"], "#64748B"],
            title="2. Contact Method Comparison (Conversion Rate)",
        )
        fig_ch.update_traces(textposition="outside")
        fig_ch.update_layout(showlegend=False, yaxis_title="Subscription Rate (%)")
        st.plotly_chart(apply_plotly_theme(fig_ch, 350), width="stretch")

    with c2:
        m_df = df.groupby("month")["target"].agg(Customers="count", Subscribers="sum", Rate="mean").reindex(MONTH_ORDER).reset_index()
        m_df["Rate_Pct"] = m_df["Rate"] * 100
        fig_m = px.line(
            m_df,
            x=m_df["month"].str.upper(),
            y="Rate_Pct",
            markers=True,
            text=m_df["Rate_Pct"].map(lambda v: f"{v:.1f}%"),
            title="3. Subscription Rate Trend by Month (Subscription Trend Intelligence)",
        )
        fig_m.update_traces(line_color=PALETTE["emerald_bright"], line_width=2.8, textposition="top center")
        fig_m.update_layout(xaxis_title="Month", yaxis_title="Subscription Rate (%)")
        st.plotly_chart(apply_plotly_theme(fig_m, 350), width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        day_df = df.groupby("day")["target"].agg(Customers="count", Rate="mean").reset_index()
        day_df["Rate_Pct"] = day_df["Rate"] * 100
        fig_day = px.bar(
            day_df,
            x="day",
            y="Rate_Pct",
            color="Rate_Pct",
            color_continuous_scale=["#1E3A30", "#10B981", "#34D399"],
            title="4. Subscription Rate by Day of Month (1–31)",
        )
        fig_day.update_layout(coloraxis_showscale=False, xaxis_title="Day of Month", yaxis_title="Subscription Rate (%)")
        st.plotly_chart(apply_plotly_theme(fig_day, 350), width="stretch")

    with c4:
        po_df = df.groupby("poutcome")["target"].agg(Customers="count", Subscribers="sum", Rate="mean").reset_index().sort_values("Rate", ascending=False)
        po_df["Rate_Pct"] = po_df["Rate"] * 100
        fig_po = px.bar(
            po_df,
            x="poutcome",
            y="Rate_Pct",
            color="poutcome",
            text=po_df["Rate_Pct"].map(lambda v: f"{v:.2f}%"),
            color_discrete_sequence=[PALETTE["emerald_bright"], PALETTE["teal"], "#F59E0B", "#64748B"],
            title="5. Previous Campaign Outcome Analysis",
        )
        fig_po.update_traces(textposition="outside")
        fig_po.update_layout(showlegend=False, yaxis_title="Subscription Rate (%)")
        st.plotly_chart(apply_plotly_theme(fig_po, 350), width="stretch")

    c5, c6 = st.columns(2)
    with c5:
        pc_df = (
            df.groupby("previous_contact_category", observed=False)["target"]
            .agg(Customers="count", Rate="mean")
            .reset_index()
        )
        pc_df["Rate_Pct"] = pc_df["Rate"] * 100
        fig_pc = px.bar(
            pc_df,
            x="previous_contact_category",
            y="Rate_Pct",
            color="Rate_Pct",
            text=pc_df["Rate_Pct"].map(lambda v: f"{v:.2f}%"),
            color_continuous_scale=["#1E3A30", "#10B981", "#34D399"],
            title="6. Subscription Rate by Prior Contact Frequency Tier",
        )
        fig_pc.update_traces(textposition="outside")
        fig_pc.update_layout(coloraxis_showscale=False, xaxis_title="Previous Contacts Tier", yaxis_title="Subscription Rate (%)")
        st.plotly_chart(apply_plotly_theme(fig_pc, 340), width="stretch")

    with c6:
        m_dist = df.groupby(["month", "y"]).size().reset_index(name="Customers")
        m_dist["month"] = pd.Categorical(m_dist["month"], categories=MONTH_ORDER, ordered=True)
        m_dist = m_dist.sort_values("month")
        fig_md = px.bar(
            m_dist,
            x=m_dist["month"].str.upper(),
            y="Customers",
            color="y",
            barmode="stack",
            color_discrete_map={"no": "#334155", "yes": PALETTE["emerald_bright"]},
            title="7. Monthly Customer Response Volume Distribution",
        )
        st.plotly_chart(apply_plotly_theme(fig_md, 340), width="stretch")

    with st.expander("Historical Post-Contact Analytical View (Excluded from Model Inputs)", expanded=False):
        st.caption(
            "For retrospective campaign auditing only. Call duration (`duration`) and current-campaign contact count "
            "(`campaign`) are deliberately removed from the predictive pipeline to prevent target leakage."
        )
        h1, h2 = st.columns(2)
        with h1:
            fig_dur = px.box(
                df[df["duration"] <= 1500],
                x="y",
                y="duration",
                color="y",
                color_discrete_map={"no": "#475569", "yes": PALETTE["emerald_bright"]},
                title="Historical Call Duration (s) by Outcome [Post-Call Only]",
            )
            st.plotly_chart(apply_plotly_theme(fig_dur, 320), width="stretch")
        with h2:
            camp_df = df[df["campaign"] <= 15].groupby("campaign")["target"].mean().reset_index()
            camp_df["rate_pct"] = camp_df["target"] * 100
            fig_camp = px.line(
                camp_df,
                x="campaign",
                y="rate_pct",
                markers=True,
                title="Historical Conversion vs Current-Campaign Contacts [Post-Call Only]",
            )
            fig_camp.update_traces(line_color="#F59E0B")
            st.plotly_chart(apply_plotly_theme(fig_camp, 320), width="stretch")
