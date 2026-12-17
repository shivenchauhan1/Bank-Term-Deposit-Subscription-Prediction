"""Persistent BANKVISION sidebar navigation and project status indicator."""

from __future__ import annotations

from typing import Dict, List, Tuple
import streamlit as st

NAVIGATION_ITEMS: List[Tuple[str, str]] = [
    ("Executive Overview", "🏛️"),
    ("Customer Profiles", "👥"),
    ("Data Explorer", "🔎"),
    ("Campaign Intelligence", "📡"),
    ("Customer Segmentation", "🎯"),
    ("Model Laboratory", "🧪"),
    ("Prediction Results", "📋"),
    ("Model Explainability", "🧠"),
    ("Prediction Studio", "⚡"),
    ("Batch Prediction", "📦"),
    ("Smart Marketing Allocation", "💎"),
    ("What-if Simulator", "🎛️"),
    ("Human Review Center", "🛡️"),
    ("Banking Insights", "💡"),
    ("Executive Reports", "📑"),
    ("Project Information", "ℹ️"),
]


def render_sidebar(config: Dict) -> str:
    """Render the BANKVISION sidebar with all 16 modules and model status box."""
    with st.sidebar:
        st.markdown(
            """
            <div class="bv-brand-box">
                <div class="bv-brand-name">BANKVISION</div>
                <div class="bv-brand-tag">Intelligent Banking &amp; Campaign Analytics</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        labels = [f"{icon}  {name}" for name, icon in NAVIGATION_ITEMS]
        name_by_label = {f"{icon}  {name}": name for name, icon in NAVIGATION_ITEMS}

        if "nav_page" not in st.session_state:
            st.session_state["nav_page"] = NAVIGATION_ITEMS[0][0]

        current_index = next(
            (i for i, (n, _) in enumerate(NAVIGATION_ITEMS) if n == st.session_state["nav_page"]),
            0,
        )

        selected_label = st.radio(
            "Platform Modules",
            labels,
            index=current_index,
            label_visibility="collapsed",
            key="sidebar_nav_radio",
        )
        selected_page = name_by_label[selected_label]
        st.session_state["nav_page"] = selected_page

        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

        model_name = config.get("model_name", "Gradient Boosting Classifier")
        threshold = float(config.get("threshold", 0.16))
        n_features = len(config.get("features", []))

        st.markdown(
            f"""
            <div class="bv-status-box">
                <div style="color:#34D399;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;font-size:0.70rem;margin-bottom:0.35rem;">
                    Active Engine Status
                </div>
                <div><strong>Model:</strong> {model_name}</div>
                <div><strong>Threshold:</strong> {threshold:.2f} (val-tuned)</div>
                <div><strong>Features:</strong> {n_features} pre-call inputs</div>
                <div><strong>Dataset:</strong> UCI Bank (45,211 rows)</div>
                <div><strong>Test Set:</strong> 9,043 held-out records</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Leakage-safe pipeline • Scikit-learn 1.8.0")

    return selected_page
