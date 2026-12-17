"""BANKVISION — Intelligent Banking & Campaign Analytics Platform Entrypoint."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

# Ensure project root is importable regardless of launch CWD
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="BANKVISION | Intelligent Banking & Campaign Analytics",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from dashboard.components.sidebar import render_sidebar
from dashboard.pages import (
    batch_prediction,
    campaigns,
    explainability,
    explorer,
    insights,
    marketing,
    model_lab,
    overview,
    prediction,
    profiles,
    project_info,
    reports,
    results,
    review_center,
    segmentation,
    simulator,
)
from dashboard.utils.data_loader import load_config, load_model
from dashboard.utils.styling import inject_global_styles


PAGE_ROUTER = {
    "Executive Overview": overview.render_page,
    "Customer Profiles": profiles.render_page,
    "Data Explorer": explorer.render_page,
    "Campaign Intelligence": campaigns.render_page,
    "Customer Segmentation": segmentation.render_page,
    "Model Laboratory": model_lab.render_page,
    "Prediction Results": results.render_page,
    "Model Explainability": explainability.render_page,
    "Prediction Studio": prediction.render_page,
    "Batch Prediction": batch_prediction.render_page,
    "Smart Marketing Allocation": marketing.render_page,
    "What-if Simulator": simulator.render_page,
    "Human Review Center": review_center.render_page,
    "Banking Insights": insights.render_page,
    "Executive Reports": reports.render_page,
    "Project Information": project_info.render_page,
}


def main() -> None:
    inject_global_styles()

    try:
        config = load_config()
        _ = load_model()
    except Exception as exc:
        st.error(f"Critical initialization error loading model or configuration: {exc}")
        st.stop()

    selected_page = render_sidebar(config)
    render_fn = PAGE_ROUTER.get(selected_page, overview.render_page)
    render_fn(config)

    st.markdown(
        """
        <hr style="margin-top:2.2rem;margin-bottom:0.8rem;">
        <div style="text-align:center;color:#6F8379;font-size:0.80rem;padding-bottom:0.6rem;">
            <strong style="color:#34D399;">BANKVISION</strong> • Intelligent Banking &amp; Campaign Analytics Platform •
            Gradient Boosting Classifier (Threshold 0.16) • Academic Demonstration on UCI Bank Marketing Dataset
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
