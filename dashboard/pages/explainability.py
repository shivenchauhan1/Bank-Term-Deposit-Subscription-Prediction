"""Module 8: Model Explainability, Local SHAP & Customer Similarity Explorer."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.cards import render_customer_decision_card
from dashboard.components.charts import build_shap_local_chart
from dashboard.utils.data_loader import (
    FEATURE_IMPORTANCE_PATH,
    get_visualization_path,
    load_model,
    load_saved_csv,
    load_test_predictions,
)
from dashboard.utils.explainability_engine import explain_single_customer
from dashboard.utils.model_results import get_permutation_importance_22_df
from dashboard.utils.prediction_engine import find_similar_customers, recommended_action
from dashboard.utils.styling import PALETTE, apply_plotly_theme, render_page_header


def render_page(config: dict) -> None:
    render_page_header(
        eyebrow="Module 08 • Global & Local Model Interpretability",
        title_prefix="Model",
        title_accent="Explainability",
        title_suffix="& Local SHAP",
        subtitle=(
            "Inspect global permutation importance (PR-AUC decrease) alongside exact local SHAP TreeExplainer "
            "explanations and feature-space similarity profiles for individual test customers."
        ),
    )

    test_df = load_test_predictions()
    model = load_model()
    threshold = float(config.get("threshold", 0.16))
    fi_22 = get_permutation_importance_22_df()

    st.info(
        "Causality Disclaimer: Feature importance and SHAP attributions quantify predictive contribution within the "
        "trained Gradient Boosting model—they do not establish causal relationships."
    )

    tab_global, tab_local, tab_sim = st.tabs([
        "Global Permutation Importance",
        "Single Customer SHAP Explanation",
        "Customer Similarity Explorer",
    ])

    with tab_global:
        top_n = st.slider("Number of Top Features to Display", 5, 22, 10)
        top_df = fi_22.head(top_n).sort_values("Importance", ascending=True)
        fig_fi = px.bar(
            top_df,
            x="Importance",
            y="Feature",
            orientation="h",
            error_x="Std",
            color="Category",
            color_discrete_sequence=[PALETTE["emerald_bright"], PALETTE["teal"], "#F59E0B", "#38BDF8", "#94A3B8"],
            title=f"Top {top_n} Predictive Features — Permutation Importance (22-Feature Final Model)",
        )
        fig_fi.update_layout(xaxis_title="Mean Decrease in PR-AUC (5 repeats)")
        st.plotly_chart(apply_plotly_theme(fig_fi, 430), width="stretch")

        c1, c2 = st.columns([3, 2])
        with c1:
            st.subheader("Full 22-Feature Permutation Importance Table (Notebook 02)")
            st.dataframe(fi_22.round(5), width="stretch", hide_index=True)
        with c2:
            st.markdown(
                """
                <div class="bv-panel">
                    <div class="bv-panel-title">Global Importance Interpretation</div>
                    <ul>
                        <li><strong>Campaign Timing (<code>month</code>, <code>day</code>):</strong> Seasonal outreach windows strongly shift predicted probabilities.</li>
                        <li><strong>Communication Channel (<code>contact</code>):</strong> Cellular vs telephone/unavailable contact carries strong signal.</li>
                        <li><strong>Prior Engagement (<code>poutcome</code>, <code>pdays</code>, <code>previous_success</code>):</strong> Prior campaign history is a top discriminator of warm leads.</li>
                        <li><strong>Engineered Debt Burden (<code>financial_commitments</code>):</strong> Aggregates housing, personal loan, and default flags into an informative liquidity signal.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("Saved Notebook Artifacts (visualizations/feature_importance.png & outputs/feature_importance.csv)", expanded=False):
            vp = get_visualization_path("feature_importance.png")
            if vp:
                st.image(str(vp), caption="Saved Permutation Importance Plot (Notebook 02)", width="stretch")
            saved_fi = load_saved_csv(FEATURE_IMPORTANCE_PATH)
            if saved_fi is not None:
                st.caption(f"outputs/feature_importance.csv ({len(saved_fi)} rows from Notebook 01 baseline feature set):")
                st.dataframe(saved_fi.round(5), width="stretch", hide_index=True)

    with tab_local:
        st.subheader("Select Any Test Customer for Local SHAP Attribution")
        sel_col1, sel_col2 = st.columns([1, 2])
        seg_filter = sel_col1.selectbox("Quick Segment Filter", ["All", "High Potential", "Medium Potential", "Low Potential"])
        pool = test_df if seg_filter == "All" else test_df[test_df["Customer_Segment"] == seg_filter]
        options_list = [
            f"{r['Test_Customer_ID']} | Rank #{int(r['Customer_Rank'])} | Prob {r['Subscription_Probability']*100:.1f}% | {r['job']}"
            for _, r in pool.head(200).iterrows()
        ]
        chosen_opt = sel_col2.selectbox("Select Test Customer", options_list)
        chosen_id = chosen_opt.split(" | ")[0]
        row = test_df[test_df["Test_Customer_ID"] == chosen_id].iloc[[0]]

        exp = explain_single_customer(row, model, config["features"])
        prob = float(row["Subscription_Probability"].iloc[0])
        seg = str(row["Customer_Segment"].iloc[0])
        pred_cls = str(row["Prediction_Result"].iloc[0])
        rank_str = f"#{int(row['Customer_Rank'].iloc[0]):,} / {len(test_df):,}"

        st.plotly_chart(
            build_shap_local_chart(exp["contributions"], top_n=12, title=f"Local SHAP Drivers for {chosen_id} (Base Log-Odds {exp['base_log_odds']:.3f} → {exp['total_log_odds']:.3f})"),
            width="stretch",
        )

        profile = {
            "Age": int(row["age"].iloc[0]),
            "Job": row["job"].iloc[0],
            "Marital": row["marital"].iloc[0],
            "Education": row["education"].iloc[0],
            "Balance": f"€{int(row['balance'].iloc[0]):,}",
            "Housing / Loan": f"{row['housing'].iloc[0]} / {row['loan'].iloc[0]}",
            "Contact": row["contact"].iloc[0],
            "Month / Day": f"{str(row['month'].iloc[0]).upper()} {int(row['day'].iloc[0])}",
            "Prev Outcome": row["poutcome"].iloc[0],
            "Commitments": int(row["financial_commitments"].iloc[0]),
        }
        render_customer_decision_card(
            customer_id=chosen_id,
            probability=prob,
            predicted_label=pred_cls,
            threshold=threshold,
            segment=seg,
            priority_rank=rank_str,
            action_text=recommended_action(prob, threshold),
            profile=profile,
            shap_df=exp["contributions"],
            key_prefix=f"exp_{chosen_id}",
        )

        with st.expander("Full 22-Feature Local SHAP Table", expanded=False):
            st.dataframe(exp["contributions"].round(5), width="stretch", hide_index=True)

    with tab_sim:
        st.subheader("Customer Similarity Explorer (Nearest Neighbors in Model Feature Space)")
        st.info(
            "Methodology: Computes Euclidean distance across the pipeline's standardized numeric and one-hot "
            "encoded categorical features. Profile similarity measures attribute proximity only—it is NOT a "
            "subscription probability."
        )
        sim_pool_opts = [
            f"{r['Test_Customer_ID']} | Prob {r['Subscription_Probability']*100:.1f}% | {r['job']}, age {int(r['age'])}"
            for _, r in test_df.head(150).iterrows()
        ]
        sim_choice = st.selectbox("Select Reference Customer", sim_pool_opts, key="sim_ref")
        sim_id = sim_choice.split(" | ")[0]
        top_k = st.slider("Number of Similar Profiles", 3, 20, 8)
        ref_idx = test_df.index[test_df["Test_Customer_ID"] == sim_id][0]
        q_row = test_df.loc[[ref_idx]]
        neighbors = find_similar_customers(q_row, test_df, model, config["features"], top_k=top_k, exclude_index=ref_idx)

        disp_cols = [
            "Test_Customer_ID", "Profile_Similarity_Pct", "Feature_Distance",
            "Subscription_Probability", "Customer_Segment", "age", "job", "balance",
            "contact", "month", "poutcome", "Actual_Subscription",
        ]
        neighbors_view = neighbors[disp_cols].copy()
        neighbors_view["Profile_Similarity_Pct"] = neighbors_view["Profile_Similarity_Pct"].round(2)
        neighbors_view["Feature_Distance"] = neighbors_view["Feature_Distance"].round(3)
        neighbors_view["Subscription_Probability"] = (neighbors_view["Subscription_Probability"] * 100).round(2)
        neighbors_view = neighbors_view.rename(columns={"Subscription_Probability": "Prob_Pct"})
        st.dataframe(neighbors_view, width="stretch", hide_index=True)
