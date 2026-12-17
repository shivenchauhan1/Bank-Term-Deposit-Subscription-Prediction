"""Reusable Plotly chart builders for BANKVISION."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

from dashboard.utils.styling import PALETTE, SEGMENT_COLORS, apply_plotly_theme


def build_probability_gauge(probability: float, threshold: float = 0.16) -> go.Figure:
    """Create a dark-emerald subscription probability gauge."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=probability * 100.0,
            number={"suffix": "%", "valueformat": ".2f", "font": {"color": "#F2F7F4", "size": 34}},
            delta={"reference": threshold * 100.0, "suffix": "% vs cutoff", "increasing": {"color": "#34D399"}, "decreasing": {"color": "#F87171"}},
            title={"text": "Predicted Subscription Probability", "font": {"color": "#9CAEA5", "size": 14}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#9CAEA5", "tickfont": {"color": "#9CAEA5"}},
                "bar": {"color": "#10B981"},
                "bgcolor": "#091410",
                "borderwidth": 1,
                "bordercolor": "rgba(16,185,129,0.35)",
                "steps": [
                    {"range": [0, threshold * 100], "color": "rgba(100,116,139,0.22)"},
                    {"range": [threshold * 100, 30], "color": "rgba(20,184,166,0.18)"},
                    {"range": [30, 60], "color": "rgba(245,158,11,0.22)"},
                    {"range": [60, 100], "color": "rgba(16,185,129,0.30)"},
                ],
                "threshold": {
                    "line": {"color": "#F59E0B", "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100.0,
                },
            },
        )
    )
    return apply_plotly_theme(fig, height=300)


def build_confusion_matrix_fig(tn: int, fp: int, fn: int, tp: int, title: str = "Test-Set Confusion Matrix (Threshold = 0.16)") -> go.Figure:
    """Create interactive Plotly confusion matrix heatmap."""
    z = [[tn, fp], [fn, tp]]
    text = [
        [f"TN: {tn:,}", f"FP: {fp:,}"],
        [f"FN: {fn:,}", f"TP: {tp:,}"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted: No (0)", "Predicted: Yes (1)"],
            y=["Actual: No (0)", "Actual: Yes (1)"],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 14, "color": "#F2F7F4"},
            colorscale=[[0.0, "#0A1712"], [0.4, "#0F3A2B"], [1.0, "#10B981"]],
            showscale=True,
        )
    )
    fig.update_layout(title=title, yaxis=dict(autorange="reversed"))
    return apply_plotly_theme(fig, height=360)


def build_roc_curve_fig(y_true: np.ndarray, y_prob: np.ndarray) -> go.Figure:
    """Compute and plot interactive ROC curve from test predictions."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"Gradient Boosting (ROC-AUC = {roc_auc:.4f})",
            line=dict(color=PALETTE["emerald_bright"], width=2.8),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.14)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (AUC = 0.50)",
            line=dict(color="#64748B", width=1.6, dash="dash"),
        )
    )
    fig.update_layout(
        title="Receiver Operating Characteristic (Test Set, n = 9,043)",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
    )
    return apply_plotly_theme(fig, height=380)


def build_pr_curve_fig(y_true: np.ndarray, y_prob: np.ndarray) -> go.Figure:
    """Compute and plot interactive Precision-Recall curve from test predictions."""
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    baseline = float(np.mean(y_true))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=rec,
            y=prec,
            mode="lines",
            name=f"Gradient Boosting (PR-AUC = {pr_auc:.4f})",
            line=dict(color=PALETTE["emerald"], width=2.8),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.14)",
        )
    )
    fig.add_hline(
        y=baseline,
        line_dash="dash",
        line_color="#F59E0B",
        annotation_text=f"Positive Base Rate = {baseline:.4f}",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Precision-Recall Curve (Test Set, n = 9,043)",
        xaxis_title="Recall",
        yaxis_title="Precision",
    )
    return apply_plotly_theme(fig, height=380)


def build_shap_local_chart(contrib_df: pd.DataFrame, top_n: int = 12, title: str = "Local Feature Contributions (SHAP Log-Odds)") -> go.Figure:
    """Horizontal diverging bar chart of top local SHAP feature impacts."""
    sub = contrib_df.head(top_n).sort_values("SHAP_LogOdds_Impact", ascending=True)
    colors_list = [PALETTE["emerald_bright"] if v >= 0 else PALETTE["coral"] for v in sub["SHAP_LogOdds_Impact"]]
    labels = [f"{r['Feature']} = {r['Customer_Value']}" for _, r in sub.iterrows()]
    fig = go.Figure(
        go.Bar(
            x=sub["SHAP_LogOdds_Impact"],
            y=labels,
            orientation="h",
            marker_color=colors_list,
            text=[f"{v:+.3f}" for v in sub["SHAP_LogOdds_Impact"]],
            textposition="outside",
        )
    )
    fig.add_vline(x=0, line_color="#9CAEA5", line_width=1)
    fig.update_layout(
        title=title,
        xaxis_title="SHAP Contribution to Log-Odds",
        yaxis_title="",
    )
    return apply_plotly_theme(fig, height=400)


def build_segment_bar_chart(df: pd.DataFrame) -> go.Figure:
    """Plot customer counts across the three potential segments."""
    order = ["High Potential", "Medium Potential", "Low Potential"]
    counts = (
        df["Customer_Segment"]
        .value_counts()
        .reindex(order, fill_value=0)
        .reset_index()
    )
    counts.columns = ["Customer Segment", "Customers"]
    fig = px.bar(
        counts,
        x="Customer Segment",
        y="Customers",
        color="Customer Segment",
        color_discrete_map=SEGMENT_COLORS,
        text="Customers",
        title="Test-Set Customer Segment Distribution",
    )
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(showlegend=False)
    return apply_plotly_theme(fig, height=340)
