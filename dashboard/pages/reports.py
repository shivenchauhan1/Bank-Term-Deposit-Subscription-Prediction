"""Module 15 / Innovation 6: Executive Report Generator & Data Export Center."""

from __future__ import annotations

from io import BytesIO
import pandas as pd
import streamlit as st

from dashboard.utils.business_insights import generate_business_intelligence
from dashboard.utils.data_loader import (
    VIS_DIR,
    get_dataset_health_summary,
    load_raw_dataset,
    load_test_predictions,
)
from dashboard.utils.model_results import get_nine_models_df, get_permutation_importance_22_df
from dashboard.utils.report_generator import generate_executive_pdf_report
from dashboard.utils.styling import render_page_header


def render_page(config: dict) -> None:
    render_page_header(
        eyebrow="Module 15 • Innovation 06 • Executive Deliverables",
        title_prefix="Executive",
        title_accent="Reports",
        title_suffix="& Export Center",
        subtitle=(
            "Generate a publication-ready multi-page PDF Executive Report covering all 14 analytical chapters, "
            "or export curated CSV and Excel workbooks."
        ),
    )

    raw_df = load_raw_dataset()
    test_df = load_test_predictions()
    health = get_dataset_health_summary()
    insights = generate_business_intelligence(raw_df, test_df)

    st.markdown(
        """
        <div class="bv-panel">
            <div class="bv-panel-title">Included in the 14-Section Executive PDF Report</div>
            <p style="color:#A2B5AC;font-size:0.92rem;">
                Title Page • 1. Project Overview • 2. Dataset Description • 3. Dataset Statistics •
                4. Customer Distribution • 5. Customer Segmentation • 6. Nine-Model Comparison •
                7. Final Model Metrics • 8. Confusion Matrix • 9. ROC-AUC &amp; PR-AUC Curves •
                10. Feature Importance • 11. Campaign Findings • 12. Business Insights •
                13. Marketing Recommendations • 14. Model Limitations &amp; Responsible AI.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("📄 Generate Executive PDF Report", type="primary"):
        with st.spinner("Compiling charts, tables, and executive narrative into PDF..."):
            pdf_bytes = generate_executive_pdf_report(health, test_df, insights, VIS_DIR)
            st.session_state["exec_pdf_bytes"] = pdf_bytes
            st.success("Executive PDF Report generated successfully!")

    if "exec_pdf_bytes" in st.session_state:
        st.download_button(
            "⬇️ Download BANKVISION Executive Report (.pdf)",
            data=st.session_state["exec_pdf_bytes"],
            file_name="BANKVISION_Executive_Analytics_Report.pdf",
            mime="application/pdf",
            type="primary",
        )

    st.divider()
    st.subheader("Structured CSV & Excel Exports")

    top_marketing = test_df[test_df["Subscription_Probability"] >= float(config.get("threshold", 0.16))][
        ["Customer_Rank", "Test_Customer_ID", "Customer_Segment", "Marketing_Priority", "Subscription_Probability", "age", "job", "balance", "contact", "month", "poutcome"]
    ].copy()

    e1, e2, e3 = st.columns(3)
    e1.download_button(
        "⬇️ Test Predictions (CSV)",
        data=test_df.to_csv(index=False).encode("utf-8"),
        file_name="bankvision_test_predictions.csv",
        mime="text/csv",
        width="stretch",
    )
    e2.download_button(
        "⬇️ Prioritized Marketing List (CSV)",
        data=top_marketing.to_csv(index=False).encode("utf-8"),
        file_name="bankvision_marketing_recommendations.csv",
        mime="text/csv",
        width="stretch",
    )
    e3.download_button(
        "⬇️ 9-Model Benchmark (CSV)",
        data=get_nine_models_df().to_csv(index=False).encode("utf-8"),
        file_name="bankvision_model_comparison.csv",
        mime="text/csv",
        width="stretch",
    )

    xlsx_buf = BytesIO()
    with pd.ExcelWriter(xlsx_buf, engine="openpyxl") as writer:
        insights["seg_stats"].to_excel(writer, index=False, sheet_name="Segmentation_Summary")
        get_nine_models_df().to_excel(writer, index=False, sheet_name="Nine_Model_Comparison")
        get_permutation_importance_22_df().to_excel(writer, index=False, sheet_name="Feature_Importance_22")
        top_marketing.head(500).to_excel(writer, index=False, sheet_name="Top_500_Marketing_Queue")

    st.download_button(
        "⬇️ Download Multi-Sheet Analytics Workbook (.xlsx)",
        data=xlsx_buf.getvalue(),
        file_name="BANKVISION_Analytics_Workbook.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
