"""Module 16: Project Information, Architecture & Responsible AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.utils.model_results import FINAL_TEST_METRICS, SELECTED_GB_HYPERPARAMETERS, get_nine_models_df
from dashboard.utils.styling import render_page_header


def render_page(config: dict) -> None:
    render_page_header(
        eyebrow="Module 16 • Methodology & Responsible AI Governance",
        title_prefix="Project",
        title_accent="Information",
        title_suffix="& Limitations",
        subtitle=(
            "Complete documentation of the Bank Term Deposit Subscription Prediction pipeline, "
            "data governance, model selection methodology, and Responsible AI safeguards."
        ),
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="bv-panel">
                <div class="bv-panel-title">Project Overview &amp; Objectives</div>
                <ul>
                    <li><strong>Project Title:</strong> BANKVISION — Bank Term Deposit Subscription Prediction</li>
                    <li><strong>Objective:</strong> Estimate pre-campaign probability that a retail banking client will subscribe to a term deposit so marketing teams can prioritize outreach responsibly.</li>
                    <li><strong>Dataset Source:</strong> UCI Bank Marketing Dataset (<code>dataset/bank-full.csv</code>), 45,211 records, 17 original attributes, 88.30% no / 11.70% yes.</li>
                    <li><strong>Core Stack:</strong> Python 3.13, Scikit-learn 1.8.0, Pandas, NumPy, Joblib, Streamlit, Plotly, SHAP, ReportLab, OpenPyXL.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="bv-panel">
                <div class="bv-panel-title">Model Selection &amp; Leakage-Free Methodology</div>
                <ul>
                    <li><strong>Leakage Prevention:</strong> Removed <code>duration</code> (post-call) and <code>campaign</code> (in-campaign contact count) prior to feature engineering.</li>
                    <li><strong>Feature Engineering:</strong> 14 pre-call inputs + 8 engineered features = 22 total features, preprocessed via median/mode imputation, StandardScaler, and OneHotEncoder.</li>
                    <li><strong>Three-Way Stratified Split:</strong> Train Fit (28,934) / Validation (7,234) / Untouched Final Test (9,043).</li>
                    <li><strong>Selection &amp; Tuning:</strong> Benchmarked 9 algorithms; tuned top candidates with 3-fold RandomizedSearchCV (PR-AUC); selected cutoff <strong>0.16</strong> on validation data before single final test evaluation.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Nine Algorithms Evaluated & Selected Hyperparameters")
    m1, m2 = st.columns([3, 2])
    with m1:
        st.dataframe(get_nine_models_df().drop(columns=["Selected"]).round(4), width="stretch", hide_index=True)
    with m2:
        hp_df = pd.DataFrame([{"Hyperparameter": k, "Selected Value": str(v)} for k, v in SELECTED_GB_HYPERPARAMETERS.items()])
        st.dataframe(hp_df, width="stretch", hide_index=True)

    st.subheader("Model Limitations & Responsible AI Safeguards")
    r1, r2 = st.columns(2)
    with r1:
        st.markdown(
            """
            <div class="bv-panel">
                <div class="bv-panel-title">Technical &amp; Statistical Limitations</div>
                <ul>
                    <li><strong>Class Imbalance:</strong> Only 11.70% positive outcomes; accuracy alone is misleading, which is why PR-AUC (0.4580) and threshold-tuned F1 (0.4909) are prioritized.</li>
                    <li><strong>FP vs FN Trade-off:</strong> At cutoff 0.16 on test data, 722 non-subscribers are flagged (FP) to capture 579 subscribers (TP), while 479 subscribers are missed (FN).</li>
                    <li><strong>Correlation vs Causation:</strong> High permutation importance for <code>month</code> or <code>contact</code> reflects historical campaign allocation, not causal conversion drivers.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r2:
        st.markdown(
            """
            <div class="bv-panel">
                <div class="bv-panel-title">Dataset Bias, Drift &amp; Privacy Governance</div>
                <ul>
                    <li><strong>Historical &amp; Geographic Bias:</strong> Data originates from a single Portuguese banking institution (2008–2010) and may not generalize across macro rate regimes without recalibration.</li>
                    <li><strong>Model Drift Monitoring:</strong> Production deployment requires periodic PSI/CSI tracking, calibration checks, and human-in-the-loop review on borderline cases.</li>
                    <li><strong>Privacy &amp; Responsible Marketing:</strong> Uses non-sensitive campaign/account indicators, avoids automated denial of financial services, and frames predictions strictly as outreach prioritization.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(
        f"Final Test Benchmark Summary ({FINAL_TEST_METRICS['model_name']} @ {FINAL_TEST_METRICS['threshold']:.2f}): "
        f"Accuracy {FINAL_TEST_METRICS['accuracy']:.2%}, Precision {FINAL_TEST_METRICS['precision']:.2%}, "
        f"Recall {FINAL_TEST_METRICS['recall']:.2%}, F1 {FINAL_TEST_METRICS['f1_score']:.4f}, "
        f"ROC-AUC {FINAL_TEST_METRICS['roc_auc']:.4f}, PR-AUC {FINAL_TEST_METRICS['pr_auc']:.4f}, "
        f"Log Loss {FINAL_TEST_METRICS['log_loss']:.4f}."
    )
