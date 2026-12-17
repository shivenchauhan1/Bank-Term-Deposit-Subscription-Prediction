"""Module 3: Customer Data Explorer."""

from __future__ import annotations

import math
import pandas as pd
import streamlit as st

from dashboard.components.cards import render_kpi_row
from dashboard.utils.data_loader import load_enriched_dataset
from dashboard.utils.feature_engineering import MONTH_ORDER
from dashboard.utils.styling import render_page_header


def render_page(config: dict) -> None:
    render_page_header(
        eyebrow="Module 03 • Interactive Record Audit",
        title_prefix="Customer Data",
        title_accent="Explorer",
        subtitle=(
            "Search, filter, sort, paginate, and export historical UCI Bank Marketing records. "
            "Target and post-call fields are shown strictly for retrospective analysis."
        ),
    )

    df = load_enriched_dataset().copy()
    df.insert(0, "Record_ID", [f"REC-{i:05d}" for i in range(1, len(df) + 1)])

    with st.expander("Search & Filter Controls", expanded=True):
        s1, s2, s3 = st.columns([2, 1, 1])
        search_q = s1.text_input("Search records (ID, job, marital, education, month, poutcome)", "")
        actual_sub_filter = s2.selectbox("Actual Subscription (y)", ["All", "yes", "no"])
        sort_col = s3.selectbox(
            "Sort By",
            ["Record_ID", "age", "balance", "day", "pdays", "previous", "financial_commitments"],
        )

        r1, r2, r3, r4 = st.columns(4)
        age_min, age_max = int(df["age"].min()), int(df["age"].max())
        age_sel = r1.slider("Age", age_min, age_max, (age_min, age_max))
        bal_min, bal_max = int(df["balance"].min()), int(df["balance"].max())
        bal_sel = r2.slider("Balance (€)", bal_min, bal_max, (bal_min, bal_max))
        job_sel = r3.multiselect("Job", sorted(df["job"].unique().tolist()), default=[])
        marital_sel = r4.multiselect("Marital Status", sorted(df["marital"].unique().tolist()), default=[])

        r5, r6, r7, r8 = st.columns(4)
        edu_sel = r5.multiselect("Education", sorted(df["education"].unique().tolist()), default=[])
        housing_sel = r6.selectbox("Housing Loan", ["All", "yes", "no"])
        loan_sel = r7.selectbox("Personal Loan", ["All", "yes", "no"])
        contact_sel = r8.multiselect("Contact Method", sorted(df["contact"].unique().tolist()), default=[])

        r9, r10, r11, r12 = st.columns(4)
        month_sel = r9.multiselect("Month", [m for m in MONTH_ORDER if m in df["month"].unique()], default=[])
        pout_sel = r10.multiselect("Previous Outcome", sorted(df["poutcome"].unique().tolist()), default=[])
        sort_asc = r11.selectbox("Sort Order", ["Ascending", "Descending"]) == "Ascending"
        page_size = r12.selectbox("Rows per Page", [25, 50, 100, 250], index=1)

    mask = (
        (df["age"] >= age_sel[0]) & (df["age"] <= age_sel[1])
        & (df["balance"] >= bal_sel[0]) & (df["balance"] <= bal_sel[1])
    )
    if actual_sub_filter != "All":
        mask &= df["y"] == actual_sub_filter
    if job_sel:
        mask &= df["job"].isin(job_sel)
    if marital_sel:
        mask &= df["marital"].isin(marital_sel)
    if edu_sel:
        mask &= df["education"].isin(edu_sel)
    if housing_sel != "All":
        mask &= df["housing"] == housing_sel
    if loan_sel != "All":
        mask &= df["loan"] == loan_sel
    if contact_sel:
        mask &= df["contact"].isin(contact_sel)
    if month_sel:
        mask &= df["month"].isin(month_sel)
    if pout_sel:
        mask &= df["poutcome"].isin(pout_sel)
    if search_q.strip():
        q = search_q.strip().lower()
        text_cols = ["Record_ID", "job", "marital", "education", "contact", "month", "poutcome", "y"]
        q_mask = pd.Series(False, index=df.index)
        for tc in text_cols:
            q_mask |= df[tc].astype(str).str.lower().str.contains(q, na=False)
        mask &= q_mask

    filtered = df[mask].sort_values(sort_col, ascending=sort_asc).reset_index(drop=True)

    render_kpi_row(
        [
            {"label": "Matching Records", "value": f"{len(filtered):,}", "sub": f"Out of {len(df):,} total records"},
            {"label": "Subscribers in Selection", "value": f"{int(filtered['target'].sum()):,}" if len(filtered) else "0", "sub": f"{filtered['target'].mean()*100:.2f}% rate" if len(filtered) else "0.00%"},
            {"label": "Avg Account Balance", "value": f"€{filtered['balance'].mean():,.0f}" if len(filtered) else "€0", "sub": "Filtered cohort", "tone": "muted"},
            {"label": "Avg Customer Age", "value": f"{filtered['age'].mean():.1f}" if len(filtered) else "0.0", "sub": "Years", "tone": "muted"},
        ],
        columns_per_row=4,
    )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    if filtered.empty:
        st.info("No records match your current filters.")
        return

    # Exclude leakage columns from default display unless user toggles historical view
    show_historical_leakage = st.checkbox(
        "Include historical post-call columns (duration, campaign) — analytical reference only, never model inputs",
        value=False,
    )
    display_cols = [
        "Record_ID", "age", "job", "marital", "education", "default", "balance",
        "housing", "loan", "contact", "day", "month", "pdays", "previous", "poutcome",
        "financial_commitments", "y",
    ]
    if show_historical_leakage:
        display_cols.extend(["duration", "campaign"])

    total_pages = max(1, math.ceil(len(filtered) / page_size))
    p_col1, p_col2, p_col3 = st.columns([1, 2, 1])
    page_num = p_col1.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
    start_idx = (page_num - 1) * page_size
    end_idx = min(len(filtered), start_idx + page_size)
    p_col2.caption(f"Showing rows {start_idx + 1:,}–{end_idx:,} of {len(filtered):,} matching records (Page {page_num} of {total_pages})")

    csv_bytes = filtered[display_cols].to_csv(index=False).encode("utf-8")
    p_col3.download_button(
        "⬇️ Download Filtered CSV",
        data=csv_bytes,
        file_name="bankvision_filtered_customers.csv",
        mime="text/csv",
        width="stretch",
    )

    st.dataframe(filtered.iloc[start_idx:end_idx][display_cols], width="stretch", hide_index=True)
