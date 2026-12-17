# BANKVISION — Intelligent Banking & Campaign Analytics Platform

**BANKVISION** is a full-stack machine learning analytics dashboard built around the **Bank Term Deposit Subscription Prediction** project (UCI Bank Marketing dataset, 45,211 records). It integrates the saved Scikit-learn `GradientBoostingClassifier` pipeline (`models/bank_term_deposit_model.pkl`), `models/model_config.json`, pre-computed test evaluations, and interactive business simulation tools without modifying or retraining the underlying model.

---

## Key Highlights & Model Summary

- **Dataset:** UCI Bank Marketing (`dataset/bank-full.csv`, 45,211 records, 17 original columns, 11.70% positive class).
- **Leakage Prevention:** Excludes post-call `duration` and current-campaign `campaign` contact counts.
- **Feature Engineering:** 14 pre-campaign inputs + 8 engineered features = 22 model features (`was_previously_contacted`, `previous_success`, `age_group`, `balance_category`, `has_previous_campaign`, `previous_contact_category`, `financial_commitments`, `has_any_loan`).
- **Final Selected Model:** Tuned Gradient Boosting Classifier (selected from 9 benchmarked algorithms).
- **Validation-Selected Threshold:** `0.16`
- **Untouched Test-Set Performance (`n = 9,043`):**
  - Accuracy: **86.72%** | Precision: **44.50%** | Recall: **54.73%** | F1 Score: **49.09%**
  - ROC-AUC: **80.13%** | PR-AUC: **45.80%** | Log Loss: **0.2838**
  - Confusion Matrix: `TN = 7,263`, `FP = 722`, `FN = 479`, `TP = 579`

---

## Dashboard Modules (16 Pages)

1. **Executive Overview** — Portfolio KPIs, 8 interactive Plotly visualizations, dynamic business highlights, and Dataset Health Monitor.
2. **Customer Profiles** — Demographic & financial analytics with multi-dimensional filtering.
3. **Data Explorer** — Search, filter, sort, paginate, and export historical customer records.
4. **Campaign Intelligence** — Monthly heatmaps, channel effectiveness, prior contact analysis, and historical trend analytics.
5. **Customer Segmentation** — High (≥60%), Medium (30%–60%), and Low (<30%) potential tiers with priority ranking and CSV download.
6. **Model Laboratory** — Interactive comparison of all 9 algorithms, hyperparameter tuning results, ROC/PR curves, confusion matrix, and threshold explorer.
7. **Prediction Results** — Test-set outcome auditing (`outputs/test_predictions.csv`), error filtering, and individual decision card drilldown.
8. **Model Explainability** — 22-feature permutation importance, authentic local SHAP (`TreeExplainer`) explanations, and Customer Similarity Explorer.
9. **Prediction Studio** — Real-time single-customer scoring with probability gauge, SHAP drivers, and Customer Decision Card PDF export.
10. **Batch Prediction** — CSV upload & validation, leakage-guard stripping, bulk scoring, and CSV/Excel exports.
11. **Smart Marketing Allocation** — Budget- and capacity-constrained outreach prioritization ranked purely by predicted probability.
12. **What-if Simulator** — Interactive threshold, budget, capacity, and scenario comparison simulator.
13. **Human Review Center** — Confidence-based routing (auto-accept, manual review, low-confidence), editable review queue, and calibration insights.
14. **Banking Insights** — Rule-driven automated Business Intelligence Assistant Q&A and strategic recommendations.
15. **Executive Reports** — 14-section printable PDF Executive Report generator and multi-sheet Excel/CSV export hub.
16. **Project Information** — Methodology documentation, model governance, and Responsible AI limitations.

---

## Setup & Running the Dashboard

> **Environment Note:** The saved Scikit-learn pipeline (`models/bank_term_deposit_model.pkl`) requires **Python 3.13** and **Scikit-learn 1.8.0** (configured in `.venv313`). Do not upgrade or downgrade `scikit-learn` silently.

### 1. Activate the Python 3.13 virtual environment

```powershell
.\.venv313\Scripts\Activate.ps1
```

### 2. Install dependencies (if setting up fresh)

```powershell
pip install -r requirements.txt
```

### 3. Launch BANKVISION from the project root

```powershell
streamlit run dashboard/app.py
```

Or without activating the environment:

```powershell
.\.venv313\Scripts\streamlit.exe run dashboard/app.py
```
