"""Reusable KPI cards, insight panels, and Innovation 4 Customer Decision Card."""

from __future__ import annotations

import html
from typing import Any, Dict, List
import pandas as pd
import streamlit as st

from dashboard.utils.report_generator import generate_decision_card_pdf


def render_kpi_row(items: List[Dict[str, str]], columns_per_row: int = 4) -> None:
    """Render responsive rows of dark-emerald fintech KPI cards."""
    for start in range(0, len(items), columns_per_row):
        batch = items[start : start + columns_per_row]
        cols = st.columns(len(batch))
        for col, item in zip(cols, batch):
            tone = item.get("tone", "")
            sub_cls = f"bv-kpi-sub {tone}".strip()
            with col:
                st.markdown(
                    f"""
                    <div class="bv-kpi-card">
                        <div class="bv-kpi-label">{html.escape(item['label'])}</div>
                        <div class="bv-kpi-value">{html.escape(item['value'])}</div>
                        <div class="{sub_cls}">{html.escape(item.get('sub', ''))}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        if start + columns_per_row < len(items):
            st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)


def render_customer_decision_card(
    customer_id: str,
    probability: float,
    predicted_label: str,
    threshold: float,
    segment: str,
    priority_rank: str,
    action_text: str,
    profile: Dict[str, Any],
    shap_df: pd.DataFrame,
    key_prefix: str = "card",
) -> None:
    """Render Innovation 4: Customer Decision Card with printable styling and PDF export."""
    seg_badge_cls = {
        "High Potential": "bv-badge-high",
        "Medium Potential": "bv-badge-medium",
        "Low Potential": "bv-badge-low",
    }.get(segment, "bv-badge-low")

    pred_badge_cls = "bv-badge-high" if "Likely" in predicted_label else "bv-badge-danger"

    top_positive = shap_df[shap_df["SHAP_LogOdds_Impact"] > 0].head(3)
    top_negative = shap_df[shap_df["SHAP_LogOdds_Impact"] < 0].head(3)

    pos_html = "".join(
        f"<li><code>{html.escape(str(r['Feature']))}</code> = <strong>{html.escape(str(r['Customer_Value']))}</strong> "
        f"<span style='color:#34D399'>({r['SHAP_LogOdds_Impact']:+.3f})</span></li>"
        for _, r in top_positive.iterrows()
    ) or "<li>No positive log-odds drivers above baseline.</li>"

    neg_html = "".join(
        f"<li><code>{html.escape(str(r['Feature']))}</code> = <strong>{html.escape(str(r['Customer_Value']))}</strong> "
        f"<span style='color:#F87171'>({r['SHAP_LogOdds_Impact']:+.3f})</span></li>"
        for _, r in top_negative.iterrows()
    ) or "<li>No negative log-odds drivers below baseline.</li>"

    profile_chips = "".join(
        f"<div style='background:#091410;border:1px solid rgba(16,185,129,0.2);border-radius:8px;padding:0.45rem 0.65rem;'>"
        f"<div style='font-size:0.70rem;text-transform:uppercase;color:#8CA197;letter-spacing:0.06em;'>{html.escape(str(k))}</div>"
        f"<div style='font-size:0.90rem;font-weight:600;color:#F2F7F4;'>{html.escape(str(v))}</div>"
        f"</div>"
        for k, v in profile.items()
    )

    st.markdown(
        f"""
        <div class="bv-decision-card">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:0.75rem;margin-bottom:1rem;">
                <div>
                    <div style="font-size:0.72rem;text-transform:uppercase;letter-spacing:0.12em;color:#34D399;font-weight:600;">
                        BANKVISION • Customer Decision Card
                    </div>
                    <h3 style="margin:0.2rem 0 0 0;font-size:1.45rem;">Profile ID: {html.escape(customer_id)}</h3>
                </div>
                <div style="display:flex;gap:0.5rem;flex-wrap:wrap;align-items:center;">
                    <span class="bv-badge {seg_badge_cls}">{html.escape(segment)}</span>
                    <span class="bv-badge {pred_badge_cls}">{html.escape(predicted_label)}</span>
                </div>
            </div>
            <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:0.75rem;margin-bottom:1rem;">
                <div style="background:#08120E;border:1px solid rgba(52,211,153,0.25);border-radius:10px;padding:0.75rem;">
                    <div style="font-size:0.72rem;color:#8CA197;text-transform:uppercase;">Subscription Probability</div>
                    <div style="font-size:1.65rem;font-weight:700;color:#34D399;font-family:'Playfair Display',serif;">{probability*100:.2f}%</div>
                </div>
                <div style="background:#08120E;border:1px solid rgba(16,185,129,0.22);border-radius:10px;padding:0.75rem;">
                    <div style="font-size:0.72rem;color:#8CA197;text-transform:uppercase;">Decision Threshold</div>
                    <div style="font-size:1.65rem;font-weight:700;color:#F2F7F4;font-family:'Playfair Display',serif;">{threshold:.2f}</div>
                </div>
                <div style="background:#08120E;border:1px solid rgba(16,185,129,0.22);border-radius:10px;padding:0.75rem;">
                    <div style="font-size:0.72rem;color:#8CA197;text-transform:uppercase;">Priority Ranking</div>
                    <div style="font-size:1.65rem;font-weight:700;color:#F2F7F4;font-family:'Playfair Display',serif;">{html.escape(priority_rank)}</div>
                </div>
            </div>
            <div style="background:rgba(16,185,129,0.09);border-left:3px solid #10B981;border-radius:8px;padding:0.75rem 1rem;margin-bottom:1rem;">
                <div style="font-size:0.74rem;text-transform:uppercase;letter-spacing:0.08em;color:#34D399;font-weight:600;margin-bottom:0.2rem;">Recommended Next Action</div>
                <div style="font-size:0.93rem;color:#E8F1EC;">{html.escape(action_text)}</div>
            </div>
            <div style="font-size:0.76rem;text-transform:uppercase;letter-spacing:0.08em;color:#8CA197;font-weight:600;margin-bottom:0.45rem;">Pre-Campaign Customer Characteristics</div>
            <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:0.5rem;margin-bottom:1rem;">
                {profile_chips}
            </div>
            <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:0.9rem;">
                <div style="background:#091410;border:1px solid rgba(16,185,129,0.2);border-radius:10px;padding:0.8rem;">
                    <div style="font-size:0.76rem;text-transform:uppercase;color:#34D399;font-weight:600;margin-bottom:0.4rem;">Top Positive Predictive Drivers (SHAP)</div>
                    <ul style="margin:0;padding-left:1.1rem;font-size:0.86rem;color:#DCE7E1;line-height:1.55;">{pos_html}</ul>
                </div>
                <div style="background:#091410;border:1px solid rgba(248,113,113,0.2);border-radius:10px;padding:0.8rem;">
                    <div style="font-size:0.76rem;text-transform:uppercase;color:#FCA5A5;font-weight:600;margin-bottom:0.4rem;">Top Negative Predictive Drivers (SHAP)</div>
                    <ul style="margin:0;padding-left:1.1rem;font-size:0.86rem;color:#DCE7E1;line-height:1.55;">{neg_html}</ul>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    pdf_bytes = generate_decision_card_pdf(
        customer_id=customer_id,
        probability=probability,
        predicted_label=predicted_label,
        threshold=threshold,
        segment=segment,
        priority_rank=priority_rank,
        action_text=action_text,
        profile=profile,
        top_factors=shap_df,
    )
    st.download_button(
        label="📄 Download Customer Decision Card (PDF)",
        data=pdf_bytes,
        file_name=f"bankvision_decision_card_{customer_id.lower().replace(' ', '_')}.pdf",
        mime="application/pdf",
        key=f"{key_prefix}_pdf_dl",
    )
