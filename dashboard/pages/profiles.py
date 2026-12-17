"""Module 2: Customer Profiles — Demographic & Financial Analytics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.cards import render_kpi_row
from dashboard.utils.data_loader import load_enriched_dataset
from dashboard.utils.styling import PALETTE, apply_plotly_theme, render_page_header


def render_page(config: dict) -> None:
    render_page_header(
        eyebrow="Module 02 • Customer Portfolio Anatomy",
        title_prefix="Customer",
        title_accent="Demographic & Financial",
        title_suffix="Profiles",
        subtitle=(
            "Explore historical subscription propensities across age, occupation, marital status, education, "
            "account balance, and loan commitments (45,211 records)."
        ),
    )

    df = load_enriched_dataset()

    with st.expander("Interactive Portfolio Filters", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        age_range = f1.slider("Age Range", int(df["age"].min()), int(df["age"].max()), (18, 95))
        jobs = f2.multiselect("Occupation", sorted(df["job"].unique().tolist()), default=[])
        maritals = f3.multiselect("Marital Status", sorted(df["marital"].unique().tolist()), default=[])
        educations = f4.multiselect("Education", sorted(df["education"].unique().tolist()), default=[])

        f5, f6, f7 = st.columns(3)
        housing_opt = f5.selectbox("Housing Loan", ["All", "yes", "no"])
        loan_opt = f6.selectbox("Personal Loan", ["All", "yes", "no"])
        bal_cats = f7.multiselect("Balance Tier", ["Negative", "Low", "Medium", "High"], default=[])

    filtered = df[(df["age"] >= age_range[0]) & (df["age"] <= age_range[1])]
    if jobs:
        filtered = filtered[filtered["job"].isin(jobs)]
    if maritals:
        filtered = filtered[filtered["marital"].isin(maritals)]
    if educations:
        filtered = filtered[filtered["education"].isin(educations)]
    if housing_opt != "All":
        filtered = filtered[filtered["housing"] == housing_opt]
    if loan_opt != "All":
        filtered = filtered[filtered["loan"] == loan_opt]
    if bal_cats:
        filtered = filtered[filtered["balance_category"].astype(str).isin(bal_cats)]

    if filtered.empty:
        st.warning("No customers match the selected filter criteria. Adjust filters above.")
        return

    sub_rate = filtered["target"].mean() * 100.0
    render_kpi_row(
        [
            {"label": "Filtered Customers", "value": f"{len(filtered):,}", "sub": f"{len(filtered)/len(df)*100:.1f}% of dataset", "tone": "muted"},
            {"label": "Observed Subscribers", "value": f"{int(filtered['target'].sum()):,}", "sub": f"{sub_rate:.2f}% subscription rate"},
            {"label": "Median Age", "value": f"{filtered['age'].median():.0f} yrs", "sub": f"Mean {filtered['age'].mean():.1f} yrs", "tone": "muted"},
            {"label": "Median Balance", "value": f"€{filtered['balance'].median():,.0f}", "sub": f"Mean €{filtered['balance'].mean():,.0f}", "tone": "muted"},
        ],
        columns_per_row=4,
    )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    tab_demo, tab_fin, tab_comp = st.tabs(["Demographic Analysis", "Financial Analysis", "Profile Comparison Summary"])

    with tab_demo:
        d1, d2 = st.columns(2)
        with d1:
            fig_age = px.histogram(
                filtered,
                x="age",
                nbins=32,
                color="y",
                barmode="overlay",
                opacity=0.75,
                color_discrete_map={"no": "#475569", "yes": PALETTE["emerald_bright"]},
                title="Age Distribution by Subscription Outcome",
            )
            st.plotly_chart(apply_plotly_theme(fig_age, 350), width="stretch")
        with d2:
            ag = (
                filtered.groupby("age_group", observed=False)["target"]
                .agg(customers="count", rate="mean")
                .reset_index()
            )
            ag["rate_pct"] = ag["rate"] * 100
            fig_ag = px.bar(
                ag,
                x="age_group",
                y="rate_pct",
                text=ag["rate_pct"].map(lambda x: f"{x:.1f}%"),
                color="rate_pct",
                color_continuous_scale=["#1E3A30", "#10B981", "#34D399"],
                labels={"age_group": "Age Group", "rate_pct": "Subscription Rate (%)"},
                title="Subscription Rate by Age Group",
            )
            fig_ag.update_traces(textposition="outside")
            fig_ag.update_layout(coloraxis_showscale=False)
            st.plotly_chart(apply_plotly_theme(fig_ag, 350), width="stretch")

        d3, d4 = st.columns(2)
        with d3:
            jb = (
                filtered.groupby("job")["target"]
                .agg(customers="count", rate="mean")
                .reset_index()
                .sort_values("rate", ascending=True)
            )
            jb["rate_pct"] = jb["rate"] * 100
            fig_job = px.bar(
                jb,
                x="rate_pct",
                y="job",
                orientation="h",
                text=jb["rate_pct"].map(lambda x: f"{x:.1f}%"),
                color="rate_pct",
                color_continuous_scale=["#1E3A30", "#10B981", "#34D399"],
                labels={"job": "Occupation", "rate_pct": "Subscription Rate (%)"},
                title="Subscription Rate by Job Category",
            )
            fig_job.update_traces(textposition="outside")
            fig_job.update_layout(coloraxis_showscale=False)
            st.plotly_chart(apply_plotly_theme(fig_job, 400), width="stretch")
        with d4:
            jb_cnt = filtered["job"].value_counts().reset_index()
            jb_cnt.columns = ["job", "customers"]
            fig_jcnt = px.bar(
                jb_cnt.sort_values("customers", ascending=True),
                x="customers",
                y="job",
                orientation="h",
                text="customers",
                color_discrete_sequence=[PALETTE["teal"]],
                title="Customer Count by Occupation",
            )
            fig_jcnt.update_traces(texttemplate="%{text:,}", textposition="outside")
            st.plotly_chart(apply_plotly_theme(fig_jcnt, 400), width="stretch")

        d5, d6 = st.columns(2)
        with d5:
            mar = (
                filtered.groupby("marital")["target"]
                .agg(customers="count", rate="mean")
                .reset_index()
            )
            mar["rate_pct"] = mar["rate"] * 100
            fig_mar = px.bar(
                mar,
                x="marital",
                y="rate_pct",
                color="marital",
                text=mar["rate_pct"].map(lambda x: f"{x:.2f}%"),
                color_discrete_sequence=[PALETTE["emerald_bright"], PALETTE["teal"], "#64748B"],
                title="Subscription Rate by Marital Status",
            )
            fig_mar.update_traces(textposition="outside")
            fig_mar.update_layout(showlegend=False)
            st.plotly_chart(apply_plotly_theme(fig_mar, 330), width="stretch")
        with d6:
            edu = (
                filtered.groupby("education")["target"]
                .agg(customers="count", rate="mean")
                .reset_index()
            )
            edu["rate_pct"] = edu["rate"] * 100
            fig_edu = px.bar(
                edu,
                x="education",
                y="rate_pct",
                color="education",
                text=edu["rate_pct"].map(lambda x: f"{x:.2f}%"),
                color_discrete_sequence=[PALETTE["emerald_bright"], PALETTE["teal"], "#F59E0B", "#64748B"],
                title="Subscription Rate by Education Level",
            )
            fig_edu.update_traces(textposition="outside")
            fig_edu.update_layout(showlegend=False)
            st.plotly_chart(apply_plotly_theme(fig_edu, 330), width="stretch")

    with tab_fin:
        fn1, fn2 = st.columns(2)
        with fn1:
            bal_view = filtered[(filtered["balance"] >= -2000) & (filtered["balance"] <= 15000)]
            fig_bal = px.histogram(
                bal_view,
                x="balance",
                nbins=45,
                color="y",
                barmode="overlay",
                opacity=0.75,
                color_discrete_map={"no": "#475569", "yes": PALETTE["emerald_bright"]},
                title="Account Balance Distribution (€-2k to €15k core window)",
            )
            st.plotly_chart(apply_plotly_theme(fig_bal, 350), width="stretch")
        with fn2:
            bc = (
                filtered.groupby("balance_category", observed=False)["target"]
                .agg(customers="count", rate="mean")
                .reset_index()
            )
            bc["rate_pct"] = bc["rate"] * 100
            fig_bc = px.bar(
                bc,
                x="balance_category",
                y="rate_pct",
                text=bc["rate_pct"].map(lambda x: f"{x:.2f}%"),
                color="rate_pct",
                color_continuous_scale=["#1E3A30", "#10B981", "#34D399"],
                title="Subscription Rate by Balance Category",
            )
            fig_bc.update_traces(textposition="outside")
            fig_bc.update_layout(coloraxis_showscale=False)
            st.plotly_chart(apply_plotly_theme(fig_bc, 350), width="stretch")

        fn3, fn4, fn5 = st.columns(3)
        for col, feat, title in [
            (fn3, "housing", "Housing Loan Impact"),
            (fn4, "loan", "Personal Loan Impact"),
            (fn5, "default", "Credit Default Impact"),
        ]:
            tmp = filtered.groupby(feat)["target"].agg(customers="count", rate="mean").reset_index()
            tmp["rate_pct"] = tmp["rate"] * 100
            fig_f = px.bar(
                tmp,
                x=feat,
                y="rate_pct",
                color=feat,
                text=tmp["rate_pct"].map(lambda x: f"{x:.2f}%"),
                color_discrete_sequence=[PALETTE["emerald"], "#F59E0B"],
                title=title,
            )
            fig_f.update_traces(textposition="outside")
            fig_f.update_layout(showlegend=False)
            col.plotly_chart(apply_plotly_theme(fig_f, 320), width="stretch")

        fc = (
            filtered.groupby("financial_commitments")["target"]
            .agg(customers="count", subscribers="sum", rate="mean")
            .reset_index()
        )
        fc["rate_pct"] = fc["rate"] * 100
        fig_fc = px.bar(
            fc,
            x="financial_commitments",
            y="rate_pct",
            text=fc["rate_pct"].map(lambda x: f"{x:.2f}%"),
            color="rate_pct",
            color_continuous_scale=["#34D399", "#F59E0B", "#64748B"],
            labels={"financial_commitments": "Active Commitments (Housing + Personal + Default)", "rate_pct": "Subscription Rate (%)"},
            title="Subscription Rate by Financial Commitments Count",
        )
        fig_fc.update_traces(textposition="outside")
        fig_fc.update_layout(coloraxis_showscale=False)
        st.plotly_chart(apply_plotly_theme(fig_fc, 340), width="stretch")

    with tab_comp:
        st.subheader("Demographic & Financial Profile Summary")
        compare_dim = st.selectbox(
            "Group Profile Summary By",
            ["job", "age_group", "marital", "education", "balance_category", "financial_commitments", "housing", "loan"],
        )
        summary = (
            filtered.groupby(compare_dim, observed=False)
            .agg(
                Customers=("target", "count"),
                Subscribers=("target", "sum"),
                Subscription_Rate_Pct=("target", lambda s: s.mean() * 100),
                Median_Balance=("balance", "median"),
                Mean_Age=("age", "mean"),
            )
            .reset_index()
            .sort_values("Subscription_Rate_Pct", ascending=False)
        )
        summary["Subscription_Rate_Pct"] = summary["Subscription_Rate_Pct"].round(2)
        summary["Mean_Age"] = summary["Mean_Age"].round(1)
        st.dataframe(summary, width="stretch", hide_index=True)

        st.markdown(
            """
            <div class="bv-panel">
                <div class="bv-panel-title">Business Interpretation</div>
                <ul>
                    <li><strong>Lifecycle Liquidity:</strong> Both youngest (18–25, including students) and older cohorts (65+, retired) exhibit higher historical term-deposit adoption than mid-career borrowers carrying mortgages.</li>
                    <li><strong>Balance Tier &amp; Debt Load:</strong> Higher average yearly balances and zero housing/personal loan obligations align with stronger deposit propensity, explaining why <code>financial_commitments</code> is an informative engineered feature.</li>
                    <li><strong>Descriptive Scope:</strong> These patterns summarize historical campaign outcomes and support segmentation; individual predictions rely on the multivariate Gradient Boosting pipeline.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
