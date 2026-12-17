"""ReportLab PDF Executive Report & Customer Decision Card generators."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from dashboard.utils.model_results import (
    FINAL_TEST_METRICS,
    SELECTED_GB_HYPERPARAMETERS,
    get_nine_models_df,
    get_permutation_importance_22_df,
)

EMERALD_DARK = colors.HexColor("#0A2E20")
EMERALD = colors.HexColor("#10B981")
SLATE_DARK = colors.HexColor("#111827")
TEXT_MUTED = colors.HexColor("#4B5563")
ROW_ALT = colors.HexColor("#F0FDF4")
BORDER_LIGHT = colors.HexColor("#A7F3D0")


def _add_page_number(canvas: Any, doc: Any) -> None:
    """Draw footer with page number on non-cover pages."""
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawString(1.8 * cm, 1.1 * cm, "BANKVISION — Intelligent Banking & Campaign Analytics Platform")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.restoreState()


def _styled_table(data: List[List[Any]], col_widths: List[float] | None = None) -> Table:
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), EMERALD_DARK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                ("FONTSIZE", (0, 1), (-1, -1), 8),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_ALT]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER_LIGHT),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def generate_executive_pdf_report(
    health: Dict[str, Any],
    test_df: pd.DataFrame,
    insights: Dict[str, Any],
    vis_dir: Path,
) -> bytes:
    """Build a multi-section executive PDF report covering all 14 required sections."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="BANKVISION Executive Analytics Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "BVTitle",
        parent=styles["Title"],
        fontName="Times-Bold",
        fontSize=26,
        leading=32,
        textColor=EMERALD_DARK,
        spaceAfter=10,
    )
    subtitle_style = ParagraphStyle(
        "BVSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=16,
        textColor=TEXT_MUTED,
        spaceAfter=18,
    )
    h1_style = ParagraphStyle(
        "BVH1",
        parent=styles["Heading1"],
        fontName="Times-Bold",
        fontSize=14,
        leading=18,
        textColor=EMERALD_DARK,
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BVBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=14,
        textColor=SLATE_DARK,
        spaceAfter=6,
    )
    bullet_style = ParagraphStyle(
        "BVBullet",
        parent=body_style,
        leftIndent=12,
        firstLineIndent=-8,
    )

    story: List[Any] = []

    # Title Page
    story.append(Spacer(1, 2.2 * cm))
    story.append(Paragraph("BANKVISION", ParagraphStyle("Eyebrow", parent=body_style, textColor=EMERALD, fontName="Helvetica-Bold", fontSize=11)))
    story.append(Paragraph("Intelligent Banking & Campaign Analytics Executive Report", title_style))
    story.append(
        Paragraph(
            "Comprehensive Evaluation of the Bank Term Deposit Subscription Prediction System: "
            "Dataset Governance, Nine-Model Benchmarking, Untouched Test Performance, Customer Segmentation, "
            "Explainability, and Actionable Marketing Strategy.",
            subtitle_style,
        )
    )
    story.append(Spacer(1, 0.5 * cm))
    cover_meta = [
        ["Attribute", "Specification"],
        ["Final Selected Model", FINAL_TEST_METRICS["model_name"]],
        ["Decision Threshold (Validation-Selected)", f"{FINAL_TEST_METRICS['threshold']:.2f}"],
        ["Dataset Source", "UCI Bank Marketing Dataset (bank-full.csv)"],
        ["Total Historical Records", f"{health['rows']:,} customers ({health['columns']} original columns)"],
        ["Training / Test Split", f"{FINAL_TEST_METRICS['train_samples']:,} train pool / {FINAL_TEST_METRICS['test_samples']:,} untouched test"],
        ["Model Feature Count", "22 pre-call features (14 original + 8 engineered; leakage columns excluded)"],
        ["Generated Timestamp", datetime.now().strftime("%Y-%m-%d %H:%M")],
    ]
    story.append(_styled_table(cover_meta, col_widths=[6.5 * cm, 10.5 * cm]))
    story.append(PageBreak())

    # 1. Project Overview & 2. Dataset Description
    story.append(Paragraph("1. Project Overview", h1_style))
    story.append(
        Paragraph(
            "BANKVISION operationalizes a leakage-free machine learning pipeline to estimate the probability "
            "that a retail banking customer will subscribe to a term deposit prior to outbound campaign contact. "
            "Rather than relying on post-call call duration or current-campaign contact counts, all scoring uses "
            "strictly pre-campaign demographic, financial, and historical campaign attributes.",
            body_style,
        )
    )

    story.append(Paragraph("2. Dataset Description & 3. Dataset Statistics", h1_style))
    story.append(
        Paragraph(
            f"The UCI Bank Marketing dataset contains {health['rows']:,} customer records across {health['columns']} "
            f"original columns with {health['duplicates']} duplicate rows and {health['total_missing']} structural NaNs. "
            f"Categorical 'unknown' entries (job: {health['unknown_by_col'].get('job', 0):,}, "
            f"education: {health['unknown_by_col'].get('education', 0):,}, "
            f"contact: {health['unknown_by_col'].get('contact', 0):,}, "
            f"poutcome: {health['unknown_by_col'].get('poutcome', 0):,}) were explicitly standardized to 'Not Available'.",
            body_style,
        )
    )
    story.append(Paragraph("4. Customer Target Distribution", h1_style))
    dist_tbl = [
        ["Class", "Label", "Customer Count", "Share (%)"],
        ["No Subscription", "no (0)", f"{health['no_count']:,}", f"{health['no_pct']:.2f}%"],
        ["Term Deposit Subscription", "yes (1)", f"{health['yes_count']:,}", f"{health['yes_pct']:.2f}%"],
    ]
    story.append(_styled_table(dist_tbl, col_widths=[5.5 * cm, 3.5 * cm, 4.0 * cm, 4.0 * cm]))

    # 5. Customer Segmentation (Test Set)
    story.append(Paragraph("5. Test-Set Customer Segmentation (Retrospective Evaluation)", h1_style))
    story.append(
        Paragraph(
            "Test customers (n = 9,043) are stratified into three probability tiers. Reported conversion rates "
            "reflect retrospective test-set evaluation and do not guarantee future campaign outcomes.",
            body_style,
        )
    )
    seg_rows = [["Segment", "Threshold Rule", "Test Customers", "Avg Prob (%)", "Actual Subscribers", "Actual Rate (%)"]]
    rules = {
        "High Potential": "Prob >= 60%",
        "Medium Potential": "30% <= Prob < 60%",
        "Low Potential": "Prob < 30%",
    }
    for _, r in insights["seg_stats"].iterrows():
        seg_name = r["Customer_Segment"]
        seg_rows.append([
            seg_name,
            rules.get(seg_name, ""),
            f"{int(r['customers']):,}",
            f"{r['avg_prob']*100:.2f}%",
            f"{int(r['actual_subs']):,}",
            f"{r['actual_rate']*100:.2f}%",
        ])
    story.append(_styled_table(seg_rows, col_widths=[3.4 * cm, 3.2 * cm, 2.7 * cm, 2.5 * cm, 2.7 * cm, 2.5 * cm]))

    # 6. Model Comparison (9 Algorithms)
    story.append(Paragraph("6. Nine-Algorithm Validation Comparison (Threshold = 0.50, n = 7,234)", h1_style))
    nine_df = get_nine_models_df()
    m_rows = [["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Log Loss"]]
    for _, r in nine_df.iterrows():
        m_rows.append([
            r["Model"],
            f"{r['Accuracy']:.4f}",
            f"{r['Precision']:.4f}",
            f"{r['Recall']:.4f}",
            f"{r['F1 Score']:.4f}",
            f"{r['ROC-AUC']:.4f}",
            f"{r['PR-AUC']:.4f}",
            f"{r['Log Loss']:.4f}",
        ])
    story.append(_styled_table(m_rows, col_widths=[4.6 * cm, 1.75 * cm, 1.75 * cm, 1.6 * cm, 1.6 * cm, 1.9 * cm, 1.9 * cm, 1.9 * cm]))

    story.append(PageBreak())

    # 7. Final Model Metrics & 8. Confusion Matrix & 9. ROC/PR-AUC
    story.append(Paragraph("7. Final Untouched Test Performance (Threshold = 0.16, n = 9,043)", h1_style))
    story.append(
        Paragraph(
            "Gradient Boosting was selected as the best-performing model among the nine tested algorithms based on "
            "validation PR-AUC (0.4587 baseline, 0.4618 tuned), ROC-AUC (0.8078), lowest Log Loss (0.2810 tuned), "
            "and highest threshold-optimized F1 (0.5049 at threshold 0.16). Selected hyperparameters: "
            f"n_estimators={SELECTED_GB_HYPERPARAMETERS['n_estimators']}, "
            f"learning_rate={SELECTED_GB_HYPERPARAMETERS['learning_rate']:.4f}, "
            f"max_depth={SELECTED_GB_HYPERPARAMETERS['max_depth']}, "
            f"min_samples_split={SELECTED_GB_HYPERPARAMETERS['min_samples_split']}, "
            f"min_samples_leaf={SELECTED_GB_HYPERPARAMETERS['min_samples_leaf']}, "
            f"subsample={SELECTED_GB_HYPERPARAMETERS['subsample']}.",
            body_style,
        )
    )
    ft_rows = [
        ["Metric", "Test Value", "Metric", "Test Value"],
        ["Accuracy", f"{FINAL_TEST_METRICS['accuracy']:.2%}", "ROC-AUC", f"{FINAL_TEST_METRICS['roc_auc']:.4f}"],
        ["Precision", f"{FINAL_TEST_METRICS['precision']:.2%}", "PR-AUC", f"{FINAL_TEST_METRICS['pr_auc']:.4f}"],
        ["Recall", f"{FINAL_TEST_METRICS['recall']:.2%}", "Log Loss", f"{FINAL_TEST_METRICS['log_loss']:.4f}"],
        ["F1 Score", f"{FINAL_TEST_METRICS['f1_score']:.4f}", "Threshold", f"{FINAL_TEST_METRICS['threshold']:.2f}"],
    ]
    story.append(_styled_table(ft_rows, col_widths=[4.2 * cm, 4.3 * cm, 4.2 * cm, 4.3 * cm]))

    story.append(Paragraph("8. Confusion Matrix & Classification Report", h1_style))
    conf_mat = FINAL_TEST_METRICS["confusion_matrix"]
    cm_rows = [
        ["Actual \\ Predicted", "Predicted: No (0)", "Predicted: Yes (1)"],
        ["Actual: No Subscription (0)", f"TN = {conf_mat['tn']:,}", f"FP = {conf_mat['fp']:,}"],
        ["Actual: Subscription (1)", f"FN = {conf_mat['fn']:,}", f"TP = {conf_mat['tp']:,}"],
    ]
    story.append(_styled_table(cm_rows, col_widths=[6.0 * cm, 5.5 * cm, 5.5 * cm]))
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("9. ROC-AUC & Precision-Recall Curves", h1_style))
    roc_img = vis_dir / "roc_curve.png"
    pr_img = vis_dir / "precision_recall_curve.png"
    img_row = []
    if roc_img.exists():
        img_row.append(Image(str(roc_img), width=8.2 * cm, height=5.8 * cm))
    if pr_img.exists():
        img_row.append(Image(str(pr_img), width=8.2 * cm, height=5.8 * cm))
    if img_row:
        img_tbl = Table([img_row], colWidths=[8.5 * cm] * len(img_row))
        story.append(img_tbl)

    # 10. Feature Importance
    story.append(Paragraph("10. Permutation Feature Importance (Top 10 Predictive Features)", h1_style))
    story.append(
        Paragraph(
            "Permutation importance measures the decrease in PR-AUC when a feature is randomly shuffled on the test set. "
            "Importance reflects predictive contribution, not causal proof.",
            body_style,
        )
    )
    fi_df = get_permutation_importance_22_df().head(10)
    fi_rows = [["Rank", "Feature", "Category", "Mean PR-AUC Drop", "Std Dev"]]
    for idx, (_, r) in enumerate(fi_df.iterrows(), start=1):
        fi_rows.append([str(idx), r["Feature"], r["Category"], f"{r['Importance']:.5f}", f"{r['Std']:.5f}"])
    story.append(_styled_table(fi_rows, col_widths=[1.4 * cm, 4.8 * cm, 4.0 * cm, 3.6 * cm, 3.2 * cm]))

    story.append(PageBreak())

    # 11. Campaign Findings, 12. Business Insights, 13. Recommendations, 14. Limitations
    story.append(Paragraph("11. Campaign Findings & 12. Business Insights", h1_style))
    for item in insights["key_findings"] + insights["business_opportunities"]:
        story.append(Paragraph(f"• {item}", bullet_style))

    story.append(Paragraph("13. Marketing Recommendations", h1_style))
    for item in insights["marketing_recommendations"]:
        story.append(Paragraph(f"• {item}", bullet_style))

    story.append(Paragraph("14. Model Limitations & Responsible AI Considerations", h1_style))
    for item in insights["risks_and_limitations"]:
        story.append(Paragraph(f"• {item}", bullet_style))

    doc.build(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)
    return buffer.getvalue()


def generate_decision_card_pdf(
    customer_id: str,
    probability: float,
    predicted_label: str,
    threshold: float,
    segment: str,
    priority_rank: str,
    action_text: str,
    profile: Dict[str, Any],
    top_factors: pd.DataFrame,
) -> bytes:
    """Export a single Customer Decision Card as a crisp 1-page printable PDF."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title=f"BANKVISION Decision Card - {customer_id}",
    )
    styles = getSampleStyleSheet()
    h_style = ParagraphStyle("CardH", parent=styles["Title"], fontName="Times-Bold", fontSize=20, textColor=EMERALD_DARK)
    sub_style = ParagraphStyle("CardSub", parent=styles["Normal"], fontName="Helvetica", fontSize=10, textColor=TEXT_MUTED, spaceAfter=10)
    sec_style = ParagraphStyle("CardSec", parent=styles["Heading2"], fontName="Times-Bold", fontSize=12.5, textColor=EMERALD_DARK, spaceBefore=10, spaceAfter=5)
    body = ParagraphStyle("CardBody", parent=styles["Normal"], fontName="Helvetica", fontSize=9.5, leading=14, textColor=SLATE_DARK)

    story: List[Any] = [
        Paragraph("BANKVISION — Customer Decision Card", h_style),
        Paragraph(f"Identifier: {customer_id}  |  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", sub_style),
        _styled_table(
            [
                ["Decision Metric", "Value"],
                ["Subscription Probability", f"{probability * 100:.2f}%"],
                ["Predicted Class", predicted_label],
                ["Decision Threshold", f"{threshold:.2f}"],
                ["Customer Segment", segment],
                ["Priority Ranking", priority_rank],
            ],
            col_widths=[6.5 * cm, 10.5 * cm],
        ),
        Paragraph("Recommended Marketing Action", sec_style),
        Paragraph(action_text, body),
        Paragraph("Customer Profile Summary (Pre-Campaign Inputs Only)", sec_style),
    ]

    prof_rows = [["Attribute", "Value", "Attribute", "Value"]]
    items = list(profile.items())
    for i in range(0, len(items), 2):
        k1, v1 = items[i]
        k2, v2 = items[i + 1] if i + 1 < len(items) else ("", "")
        prof_rows.append([str(k1), str(v1), str(k2), str(v2)])
    story.append(_styled_table(prof_rows, col_widths=[4.2 * cm, 4.3 * cm, 4.2 * cm, 4.3 * cm]))

    story.append(Paragraph("Top Local SHAP Predictive Factors (Log-Odds Contribution)", sec_style))
    shap_rows = [["Feature", "Customer Value", "SHAP Impact", "Direction"]]
    for _, r in top_factors.head(8).iterrows():
        shap_rows.append([
            str(r["Feature"]),
            str(r["Customer_Value"]),
            f"{r['SHAP_LogOdds_Impact']:+.4f}",
            str(r["Direction"]),
        ])
    story.append(_styled_table(shap_rows, col_widths=[4.4 * cm, 3.8 * cm, 3.2 * cm, 5.6 * cm]))
    story.append(Spacer(1, 0.5 * cm))
    story.append(
        Paragraph(
            "Disclaimer: Probability scores represent statistical likelihood estimated from historical UCI Bank Marketing "
            "records using a Gradient Boosting Classifier. They do not guarantee subscription.",
            ParagraphStyle("Disc", parent=body, fontSize=8, textColor=TEXT_MUTED),
        )
    )

    doc.build(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)
    return buffer.getvalue()
