"""Module 14 / Innovation 5: Banking Business Intelligence Assistant."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from dashboard.utils.business_insights import generate_business_intelligence
from dashboard.utils.data_loader import load_raw_dataset, load_test_predictions
from dashboard.utils.model_results import get_permutation_importance_22_df
from dashboard.utils.styling import PALETTE, apply_plotly_theme, render_page_header


def render_page(config: dict) -> None:
    render_page_header(
        eyebrow="Module 14 • Innovation 05 • Rule-Driven Automated Intelligence",
        title_prefix="Banking Business",
        title_accent="Intelligence",
        title_suffix="Assistant",
        subtitle=(
            "Dynamic, data-computed executive answers, strategic opportunities, campaign recommendations, "
            "and model risk disclosures generated directly from project datasets."
        ),
    )

    raw_df = load_raw_dataset()
    test_df = load_test_predictions()
    insights = generate_business_intelligence(raw_df, test_df)

    st.subheader("Interactive Executive Q&A Explorer")
    questions = [
        "Which month has the strongest observed subscription rate?",
        "Which contact channel has the strongest observed subscription rate?",
        "Which customer segment has the highest predicted subscription probability?",
        "Which features contribute most to model predictions?",
        "How does the predicted distribution compare with actual outcomes?",
        "Which segments deserve marketing priority?",
        "What are the important limitations of the model?",
    ]
    selected_q = st.selectbox("Ask BANKVISION Intelligence", questions)

    m_df = insights["month_stats"]
    c_df = insights["contact_stats"]
    s_df = insights["seg_stats"]
    fi_df = get_permutation_importance_22_df()

    if selected_q == questions[0]:
        top_m = m_df.iloc[0]
        vol_m = m_df.sort_values("customers", ascending=False).iloc[0]
        st.success(
            f"**{top_m['month'].upper()}** achieved the highest observed conversion rate at "
            f"**{top_m['rate']*100:.2f}%** ({int(top_m['subscribers']):,} subscribers / {int(top_m['customers']):,} contacts). "
            f"By contrast, **{vol_m['month'].upper()}** had the highest call volume ({int(vol_m['customers']):,}) "
            f"at only **{vol_m['rate']*100:.2f}%**."
        )
        fig = px.bar(m_df, x=m_df["month"].str.upper(), y=m_df["rate"]*100, color_discrete_sequence=[PALETTE["emerald_bright"]], title="Monthly Conversion Rate (%)")
        st.plotly_chart(apply_plotly_theme(fig, 320), width="stretch")

    elif selected_q == questions[1]:
        top_c = c_df.iloc[0]
        st.success(
            f"**{top_c['contact_clean'].title()}** achieved the highest observed subscription rate at "
            f"**{top_c['rate']*100:.2f}%** across {int(top_c['customers']):,} contacts."
        )
        fig = px.bar(c_df, x="contact_clean", y=c_df["rate"]*100, color="contact_clean", color_discrete_sequence=[PALETTE["emerald_bright"], PALETTE["teal"], "#64748B"], title="Channel Subscription Rate (%)")
        fig.update_layout(showlegend=False)
        st.plotly_chart(apply_plotly_theme(fig, 320), width="stretch")

    elif selected_q == questions[2]:
        hi = s_df[s_df["Customer_Segment"] == "High Potential"].iloc[0]
        st.success(
            f"**High Potential** (Probability ≥ 60%) averages **{hi['avg_prob']*100:.2f}%** predicted "
            f"probability across **{int(hi['customers']):,}** test customers ({int(hi['actual_subs']):,} actual subscribers, "
            f"{hi['actual_rate']*100:.2f}% retrospective conversion)."
        )
        st.dataframe(s_df, width="stretch", hide_index=True)

    elif selected_q == questions[3]:
        top5 = fi_df.head(5)
        st.success(
            f"Top 5 permutation features (PR-AUC decrease): "
            + ", ".join([f"**{r['Feature']}** ({r['Importance']:.4f})" for _, r in top5.iterrows()])
            + ". Note: predictive importance does not imply causation."
        )
        st.dataframe(fi_df.head(10), width="stretch", hide_index=True)

    elif selected_q == questions[4]:
        act_s = int(test_df["Actual_Subscription"].sum())
        pred_s = int(test_df["Predicted_Subscription"].sum())
        st.info(
            f"In the untouched test set (n = {len(test_df):,}), there are **{act_s:,} actual subscribers** "
            f"({act_s/len(test_df)*100:.2f}%) and **{pred_s:,} predicted subscribers** ({pred_s/len(test_df)*100:.2f}%) "
            f"at threshold 0.16, with an average predicted probability of **{test_df['Subscription_Probability'].mean()*100:.2f}%**."
        )

    elif selected_q == questions[5]:
        for rec in insights["marketing_recommendations"]:
            st.markdown(f"- {rec}")

    else:
        for lim in insights["risks_and_limitations"]:
            st.markdown(f"- {lim}")

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="bv-panel"><div class="bv-panel-title">Key Findings</div>', unsafe_allow_html=True)
        for item in insights["key_findings"]:
            st.markdown(f"- {item}")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="bv-panel"><div class="bv-panel-title">Marketing Recommendations</div>', unsafe_allow_html=True)
        for item in insights["marketing_recommendations"]:
            st.markdown(f"- {item}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="bv-panel"><div class="bv-panel-title">Business Opportunities</div>', unsafe_allow_html=True)
        for item in insights["business_opportunities"]:
            st.markdown(f"- {item}")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="bv-panel"><div class="bv-panel-title">Risks & Model Limitations</div>', unsafe_allow_html=True)
        for item in insights["risks_and_limitations"]:
            st.markdown(f"- {item}")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="bv-panel"><div class="bv-panel-title">Data-Driven Observations</div>', unsafe_allow_html=True)
    for obs in insights["observations"]:
        st.markdown(f"- {obs}")
    st.markdown("</div>", unsafe_allow_html=True)
