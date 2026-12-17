"""Module 6: Model Laboratory — 9-Algorithm Benchmark, Tuning & Test Evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from dashboard.components.cards import render_kpi_row
from dashboard.components.charts import (
    build_confusion_matrix_fig,
    build_pr_curve_fig,
    build_roc_curve_fig,
)
from dashboard.utils.data_loader import get_visualization_path, load_test_predictions
from dashboard.utils.model_results import (
    FINAL_TEST_METRICS,
    SELECTED_GB_HYPERPARAMETERS,
    get_nine_models_df,
    get_threshold_optimized_df,
    get_tuning_summary_df,
)
from dashboard.utils.styling import PALETTE, apply_plotly_theme, render_page_header


def render_page(config: dict) -> None:
    render_page_header(
        eyebrow="Module 06 • Model Selection & Validation Laboratory",
        title_prefix="Model",
        title_accent="Laboratory",
        title_suffix="& Benchmarking",
        subtitle=(
            "Transparent comparison of all nine candidate algorithms across validation benchmarking, "
            "hyperparameter tuning, threshold optimization, and final untouched test evaluation."
        ),
    )

    nine_df = get_nine_models_df()
    opt_df = get_threshold_optimized_df()
    tune_df = get_tuning_summary_df()
    test_df = load_test_predictions()

    st.info(
        "Evaluation Stage Separation: Validation results (n = 7,234) and 3-fold Cross-Validation PR-AUC were "
        "used for model selection and threshold tuning. Final metrics (n = 9,043) come strictly from the untouched test set."
    )

    tab_bench, tab_tune, tab_final, tab_thresh = st.tabs([
        "1. Nine-Algorithm Validation Benchmark",
        "2. Tuning & Hyperparameters",
        "3. Final Untouched Test Evaluation",
        "4. Threshold Optimization Explorer",
    ])

    with tab_bench:
        metric_options = [
            "PR-AUC", "ROC-AUC", "F1 Score", "Precision",
            "Recall", "Accuracy", "Log Loss", "Training Time (s)",
        ]
        selected_metric = st.radio(
            "Select Benchmark Metric (Validation Set, Default Threshold 0.50)",
            metric_options,
            horizontal=True,
        )
        ascending = selected_metric in ("Log Loss", "Training Time (s)")
        ranked = nine_df.sort_values(selected_metric, ascending=ascending).reset_index(drop=True)
        ranked["Rank"] = range(1, len(ranked) + 1)
        ranked["Highlight"] = np.where(ranked["Selected"], "Selected Final Family (Gradient Boosting)", "Candidate Model")

        c1, c2 = st.columns([3, 2])
        with c1:
            fig_m = px.bar(
                ranked.sort_values(selected_metric, ascending=not ascending),
                x=selected_metric,
                y="Model",
                orientation="h",
                color="Highlight",
                text=ranked.sort_values(selected_metric, ascending=not ascending)[selected_metric].map(lambda v: f"{v:.4f}"),
                color_discrete_map={
                    "Selected Final Family (Gradient Boosting)": PALETTE["emerald_bright"],
                    "Candidate Model": "#475569",
                },
                title=f"Validation Comparison — {selected_metric} (n = 7,234)",
            )
            fig_m.update_traces(textposition="outside")
            fig_m.update_layout(legend_title_text="")
            st.plotly_chart(apply_plotly_theme(fig_m, 410), width="stretch")

        with c2:
            st.subheader(f"Ranking by {selected_metric}")
            rank_view = ranked[["Rank", "Model", "Family", selected_metric]].copy()
            rank_view[selected_metric] = rank_view[selected_metric].round(4)
            st.dataframe(rank_view, width="stretch", hide_index=True)

        st.subheader("Complete Nine-Algorithm Validation Table (Threshold = 0.50)")
        st.dataframe(
            nine_df.drop(columns=["Selected"]).round(4),
            width="stretch",
            hide_index=True,
        )

        st.subheader("Threshold-Optimized Validation F1 Comparison (Notebook 02)")
        fig_opt = px.bar(
            opt_df.sort_values("F1 Score", ascending=True),
            x="F1 Score",
            y="Model",
            orientation="h",
            color="Stage",
            text=opt_df.sort_values("F1 Score", ascending=True)["F1 Score"].map(lambda v: f"{v:.4f}"),
            color_discrete_map={"Tuned": PALETTE["emerald_bright"], "Baseline": "#64748B"},
            title="Validation F1 Score After Threshold Optimization",
        )
        fig_opt.update_traces(textposition="outside")
        st.plotly_chart(apply_plotly_theme(fig_opt, 420), width="stretch")
        st.dataframe(opt_df.round(4), width="stretch", hide_index=True)

    with tab_tune:
        st.subheader("RandomizedSearchCV Hyperparameter Tuning Results (3-Fold CV, Scoring = PR-AUC)")
        st.dataframe(tune_df.round(4), width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="bv-panel"><div class="bv-panel-title">Selected Gradient Boosting Hyperparameters</div>', unsafe_allow_html=True)
            hp_df = pd.DataFrame([{"Parameter": k, "Selected Value": str(v)} for k, v in SELECTED_GB_HYPERPARAMETERS.items()])
            st.dataframe(hp_df, width="stretch", hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown(
                """
                <div class="bv-panel">
                    <div class="bv-panel-title">Why Gradient Boosting Was Selected</div>
                    <ul>
                        <li><strong>Best Ranking on Imbalanced Target:</strong> Achieved the highest validation PR-AUC (0.4587 baseline, 0.4618 tuned) and ROC-AUC (0.8078 baseline, 0.8072 tuned) among all tested algorithms.</li>
                        <li><strong>Best Probability Calibration:</strong> Delivered the lowest Log Loss (0.2810 tuned validation; 0.2838 test), crucial for reliable propensity ranking and segmentation.</li>
                        <li><strong>Highest Optimized F1:</strong> Reached 0.5049 validation F1 (Recall 58.39%, Precision 44.46%) at threshold 0.16.</li>
                        <li><strong>Scope Note:</strong> Selected as the best-performing model among the nine algorithms evaluated in this study—not claimed to be universally optimal for every dataset.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_final:
        cm = FINAL_TEST_METRICS["confusion_matrix"]
        render_kpi_row(
            [
                {"label": "Test Accuracy", "value": f"{FINAL_TEST_METRICS['accuracy']*100:.2f}%", "sub": f"{cm['tn']+cm['tp']:,} / 9,043 correct"},
                {"label": "Test Precision", "value": f"{FINAL_TEST_METRICS['precision']*100:.2f}%", "sub": f"{cm['tp']} TP / {cm['tp']+cm['fp']} flagged"},
                {"label": "Test Recall", "value": f"{FINAL_TEST_METRICS['recall']*100:.2f}%", "sub": f"{cm['tp']} / {cm['tp']+cm['fn']} actual subs"},
                {"label": "Test F1 / Log Loss", "value": f"{FINAL_TEST_METRICS['f1_score']:.4f}", "sub": f"Log Loss {FINAL_TEST_METRICS['log_loss']:.4f} • Cutoff 0.16"},
            ],
            columns_per_row=4,
        )
        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

        f1, f2 = st.columns(2)
        with f1:
            st.plotly_chart(build_confusion_matrix_fig(cm["tn"], cm["fp"], cm["fn"], cm["tp"]), width="stretch")
        with f2:
            st.subheader("Untouched Test Classification Report")
            cr_df = pd.DataFrame(FINAL_TEST_METRICS["classification_report"])
            st.dataframe(cr_df, width="stretch", hide_index=True)
            st.markdown(
                f"""
                <div class="bv-panel">
                    <div class="bv-panel-title">Confusion Matrix Breakdown (n = 9,043)</div>
                    <ul>
                        <li><strong>True Negatives (TN):</strong> {cm['tn']:,} correctly skipped non-subscribers</li>
                        <li><strong>True Positives (TP):</strong> {cm['tp']:,} correctly identified subscribers</li>
                        <li><strong>False Positives (FP):</strong> {cm['fp']:,} contacted non-subscribers</li>
                        <li><strong>False Negatives (FN):</strong> {cm['fn']:,} missed subscribers</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        c_roc, c_pr = st.columns(2)
        y_true = test_df["Actual_Subscription"].values
        y_prob = test_df["Subscription_Probability"].values
        with c_roc:
            st.plotly_chart(build_roc_curve_fig(y_true, y_prob), width="stretch")
        with c_pr:
            st.plotly_chart(build_pr_curve_fig(y_true, y_prob), width="stretch")

        with st.expander("Notebook-Exported Static Visualization Archive", expanded=False):
            v1, v2 = st.columns(2)
            for col, fname, cap in [
                (v1, "roc_curve.png", "Notebook ROC Curve"),
                (v2, "precision_recall_curve.png", "Notebook PR Curve"),
                (v1, "confusion_matrix.png", "Notebook Confusion Matrix"),
                (v2, "tuned_threshold_optimization.png", "Validation Threshold Optimization"),
            ]:
                vp = get_visualization_path(fname)
                if vp:
                    col.image(str(vp), caption=cap, width="stretch")

    with tab_thresh:
        st.subheader("Decision Threshold Explorer (Retrospective Probability Sweep)")
        st.caption(
            "Explore how shifting the decision threshold trades off Precision, Recall, and F1 on test probabilities. "
            "Remember: the production cutoff of 0.16 was selected on the validation split (n = 7,234) to prevent test leakage."
        )
        y_true = test_df["Actual_Subscription"].values
        y_prob = test_df["Subscription_Probability"].values
        sweep_t = np.arange(0.05, 0.81, 0.02)
        sweep_rows = []
        for t in sweep_t:
            yp = (y_prob >= t).astype(int)
            sweep_rows.append({
                "Threshold": round(float(t), 2),
                "Precision": precision_score(y_true, yp, zero_division=0),
                "Recall": recall_score(y_true, yp, zero_division=0),
                "F1 Score": f1_score(y_true, yp, zero_division=0),
                "Accuracy": accuracy_score(y_true, yp),
            })
        sweep_df = pd.DataFrame(sweep_rows)
        fig_sw = go.Figure()
        for metric_name, clr in [("Precision", "#38BDF8"), ("Recall", "#F59E0B"), ("F1 Score", PALETTE["emerald_bright"])]:
            fig_sw.add_trace(go.Scatter(x=sweep_df["Threshold"], y=sweep_df[metric_name], mode="lines", name=metric_name, line=dict(color=clr, width=2.5)))
        fig_sw.add_vline(x=0.16, line_dash="dash", line_color="#34D399", annotation_text="Validation-Selected Cutoff (0.16)")
        fig_sw.update_layout(title="Precision / Recall / F1 Trade-Off Across Decision Thresholds", xaxis_title="Decision Threshold", yaxis_title="Score")
        st.plotly_chart(apply_plotly_theme(fig_sw, 370), width="stretch")

        vp_thresh = get_visualization_path("tuned_threshold_optimization.png")
        if vp_thresh:
            with st.expander("View Saved Validation Threshold Optimization Chart (tuned_threshold_optimization.png)"):
                st.image(str(vp_thresh), caption="Validation Split Threshold Optimization from Notebook", width="stretch")
