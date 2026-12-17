"""Module 1: Executive Overview + Dataset Health Monitor."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.cards import render_kpi_row
from dashboard.components.charts import build_segment_bar_chart
from dashboard.utils.business_insights import generate_business_intelligence
from dashboard.utils.data_loader import (
    get_dataset_health_summary,
    load_raw_dataset,
    load_test_predictions,
)
from dashboard.utils.feature_engineering import MONTH_ORDER
from dashboard.utils.model_results import FINAL_TEST_METRICS, get_permutation_importance_22_df
from dashboard.utils.styling import PALETTE, apply_plotly_theme, render_page_header


def render_page(config: dict) -> None:
    render_page_header(
        eyebrow="Module 01 • Executive Command Center",
        title_prefix="Executive",
        title_accent="Intelligence",
        title_suffix="Overview",
        subtitle=(
            "Portfolio-level telemetry combining untouched test-set model performance (n = 9,043) "
            "with historical UCI Bank Marketing campaign dynamics (n = 45,211)."
        ),
    )

    test_df = load_test_predictions()
    raw_df = load_raw_dataset()
    health = get_dataset_health_summary()
    insights = generate_business_intelligence(raw_df, test_df)

    total_test = len(test_df)
    actual_subs = int(test_df["Actual_Subscription"].sum())
    pred_subs = int(test_df["Predicted_Subscription"].sum())
    actual_rate = (actual_subs / total_test) * 100.0
    avg_prob = float(test_df["Subscription_Probability"].mean()) * 100.0
    threshold = float(config.get("threshold", 0.16))

    st.info(
        f"Evaluation Scope: Performance KPIs below reflect the held-out test split (n = {total_test:,}) "
        f"evaluated with the validation-tuned threshold of {threshold:.2f}, not a live banking customer feed."
    )

    render_kpi_row(
        [
            {"label": "Total Test Customers", "value": f"{total_test:,}", "sub": "20% stratified holdout", "tone": "muted"},
            {"label": "Actual Subscribers", "value": f"{actual_subs:,}", "sub": f"{actual_rate:.2f}% base rate"},
            {"label": "Predicted Subscribers", "value": f"{pred_subs:,}", "sub": f"At cutoff ≥ {threshold:.2f}"},
            {"label": "Actual Subscription Rate", "value": f"{actual_rate:.2f}%", "sub": f"{total_test - actual_subs:,} non-subscribers", "tone": "muted"},
            {"label": "Model Accuracy", "value": f"{FINAL_TEST_METRICS['accuracy']*100:.2f}%", "sub": "Untouched test set"},
            {"label": "Model F1 Score", "value": f"{FINAL_TEST_METRICS['f1_score']:.4f}", "sub": f"Prec 44.50% • Rec 54.73%"},
            {"label": "ROC-AUC", "value": f"{FINAL_TEST_METRICS['roc_auc']:.4f}", "sub": f"PR-AUC {FINAL_TEST_METRICS['pr_auc']:.4f}"},
            {"label": "Avg Predicted Probability", "value": f"{avg_prob:.2f}%", "sub": "Closely calibrated to base rate", "tone": "muted"},
        ],
        columns_per_row=4,
    )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # Row 1: Actual vs Predicted Distributions
    c1, c2, c3 = st.columns(3)
    with c1:
        actual_counts = pd.DataFrame({
            "Status": ["No Subscription", "Subscription"],
            "Customers": [total_test - actual_subs, actual_subs],
        })
        fig_act = px.pie(
            actual_counts,
            names="Status",
            values="Customers",
            hole=0.55,
            color="Status",
            color_discrete_map={"No Subscription": "#334155", "Subscription": PALETTE["emerald"]},
            title="1. Actual Subscription Distribution",
        )
        st.plotly_chart(apply_plotly_theme(fig_act, 340), width="stretch")

    with c2:
        pred_counts = pd.DataFrame({
            "Status": ["Unlikely (0)", "Likely (1)"],
            "Customers": [total_test - pred_subs, pred_subs],
        })
        fig_pred = px.pie(
            pred_counts,
            names="Status",
            values="Customers",
            hole=0.55,
            color="Status",
            color_discrete_map={"Unlikely (0)": "#334155", "Likely (1)": PALETTE["emerald_bright"]},
            title="2. Predicted Subscription Distribution",
        )
        st.plotly_chart(apply_plotly_theme(fig_pred, 340), width="stretch")

    with c3:
        comp_df = pd.DataFrame({
            "Class": ["No Subscription", "No Subscription", "Subscription", "Subscription"],
            "Series": ["Actual", "Predicted", "Actual", "Predicted"],
            "Customers": [total_test - actual_subs, total_test - pred_subs, actual_subs, pred_subs],
        })
        fig_comp = px.bar(
            comp_df,
            x="Class",
            y="Customers",
            color="Series",
            barmode="group",
            text="Customers",
            color_discrete_map={"Actual": "#64748B", "Predicted": PALETTE["emerald"]},
            title="3. Actual vs Predicted Comparison",
        )
        fig_comp.update_traces(texttemplate="%{text:,}", textposition="outside")
        st.plotly_chart(apply_plotly_theme(fig_comp, 340), width="stretch")

    # Row 2: Segment Distribution & Probability Distribution
    c4, c5 = st.columns(2)
    with c4:
        st.plotly_chart(build_segment_bar_chart(test_df), width="stretch")
    with c5:
        fig_hist = px.histogram(
            test_df,
            x="Subscription_Probability",
            nbins=40,
            color="Actual_Subscription",
            barmode="overlay",
            opacity=0.75,
            color_discrete_map={0: "#475569", 1: PALETTE["emerald_bright"]},
            labels={"Subscription_Probability": "Predicted Probability", "Actual_Subscription": "Actual (0/1)"},
            title="5. Subscription Probability Distribution (with 0.16 Cutoff)",
        )
        fig_hist.add_vline(
            x=threshold,
            line_dash="dash",
            line_color="#F59E0B",
            annotation_text=f"Threshold {threshold:.2f}",
        )
        st.plotly_chart(apply_plotly_theme(fig_hist, 340), width="stretch")

    # Row 3: Monthly Trends, Contact Channel, Top Predictive Features
    c6, c7 = st.columns(2)
    with c6:
        m_df = insights["month_stats"].copy()
        m_df["month"] = pd.Categorical(m_df["month"], categories=MONTH_ORDER, ordered=True)
        m_df = m_df.sort_values("month")
        fig_month = go.Figure()
        fig_month.add_trace(
            go.Bar(
                x=m_df["month"].str.upper(),
                y=m_df["customers"],
                name="Contact Volume",
                marker_color="rgba(100, 116, 139, 0.45)",
                yaxis="y2",
            )
        )
        fig_month.add_trace(
            go.Scatter(
                x=m_df["month"].str.upper(),
                y=m_df["rate"] * 100,
                name="Subscription Rate (%)",
                mode="lines+markers",
                line=dict(color=PALETTE["emerald_bright"], width=2.8),
                marker=dict(size=7),
            )
        )
        fig_month.update_layout(
            title="6. Monthly Historical Subscription Trends (Full Dataset)",
            yaxis=dict(title="Subscription Rate (%)"),
            yaxis2=dict(title="Contacts", overlaying="y", side="right", showgrid=False),
        )
        st.plotly_chart(apply_plotly_theme(fig_month, 360), width="stretch")

    with c7:
        ch_df = insights["contact_stats"].copy()
        ch_df["rate_pct"] = ch_df["rate"] * 100
        fig_ch = px.bar(
            ch_df,
            x="contact_clean",
            y="rate_pct",
            color="contact_clean",
            text=ch_df["rate_pct"].map(lambda v: f"{v:.2f}%"),
            color_discrete_sequence=[PALETTE["emerald_bright"], PALETTE["teal"], "#64748B"],
            labels={"contact_clean": "Contact Channel", "rate_pct": "Observed Subscription Rate (%)"},
            title="7. Contact Channel Effectiveness (Historical)",
        )
        fig_ch.update_traces(textposition="outside")
        fig_ch.update_layout(showlegend=False)
        st.plotly_chart(apply_plotly_theme(fig_ch, 360), width="stretch")

    fi_top = get_permutation_importance_22_df().head(10).sort_values("Importance", ascending=True)
    fig_fi = px.bar(
        fi_top,
        x="Importance",
        y="Feature",
        orientation="h",
        error_x="Std",
        color="Category",
        color_discrete_sequence=[PALETTE["emerald_bright"], PALETTE["teal"], "#F59E0B", "#38BDF8", "#94A3B8"],
        title="8. Top 10 Predictive Features (Permutation Importance — PR-AUC Drop)",
    )
    st.plotly_chart(apply_plotly_theme(fig_fi, 380), width="stretch")

    # Dynamically generated Business Highlights
    st.subheader("Automatically Generated Business Highlights")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="bv-panel"><div class="bv-panel-title">Key Data-Driven Findings</div>', unsafe_allow_html=True)
        for f_txt in insights["key_findings"]:
            st.markdown(f"- {f_txt}")
        st.markdown("</div>", unsafe_allow_html=True)
    with col_b:
        st.markdown('<div class="bv-panel"><div class="bv-panel-title">Strategic Recommendations</div>', unsafe_allow_html=True)
        for r_txt in insights["marketing_recommendations"]:
            st.markdown(f"- {r_txt}")
        st.markdown("</div>", unsafe_allow_html=True)

    # Dataset Health Monitor (Additional Feature A)
    with st.expander("Dataset Health Monitor (bank-full.csv Quality Audit)", expanded=False):
        h1, h2, h3, h4, h5 = st.columns(5)
        h1.metric("Original Records", f"{health['rows']:,}")
        h2.metric("Original Columns", f"{health['columns']}")
        h3.metric("Duplicate Rows", f"{health['duplicates']}")
        h4.metric("Null / NaN Values", f"{health['total_missing']}")
        h5.metric("Class Imbalance Ratio", f"{health['imbalance_ratio']:.2f} : 1")

        unk_df = pd.DataFrame(
            [{"Column": k, "Raw 'unknown' Count": v, "Share (%)": round(v / health["rows"] * 100, 2), "Handling": "Mapped to 'Not Available'"}
             for k, v in health["unknown_by_col"].items()]
        )
        st.dataframe(unk_df, width="stretch", hide_index=True)
