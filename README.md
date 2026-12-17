# BankVision – Intelligent Banking & Campaign Analytics Platform

BankVision is an interactive banking analytics and machine-learning dashboard that predicts whether a bank customer is likely to subscribe to a term deposit. It combines customer analysis, campaign insights, model evaluation, prediction tools, segmentation, and decision-support features in one Streamlit application.

## Project Highlights

- End-to-end bank marketing data analysis and preprocessing
- Comparison of multiple classification algorithms
- Tuned Gradient Boosting model for term-deposit subscription prediction
- Customer segmentation based on predicted subscription probability
- Interactive visual analytics with Plotly
- Individual and batch prediction workflows
- Campaign planning and marketing-budget allocation tools
- What-if campaign simulator
- Human review workflow for model-assisted decisions
- Model explainability using permutation feature importance
- Dataset health checks and threshold exploration
- Executive reporting and downloadable results

## Dashboard Modules

The dashboard includes the following sections:

1. Executive Overview
2. Customer Profiles
3. Data Explorer
4. Campaign Intelligence
5. Customer Segmentation
6. Model Laboratory
7. Prediction Results
8. Model Explainability
9. Prediction Studio
10. Batch Prediction
11. Smart Marketing Allocation
12. What-if Simulator
13. Human Review Center
14. Banking Insights
15. Executive Reports
16. Dataset Health Monitor
17. Threshold Optimization Explorer
18. Customer Similarity Explorer
19. Project Information

## Selected Model Performance

The selected model is a tuned **Gradient Boosting Classifier**. The classification threshold was selected using validation data.

| Metric | Test Result |
|---|---:|
| Accuracy | 0.8672 |
| Precision | 0.4450 |
| Recall | 0.5473 |
| F1 Score | 0.4909 |
| ROC-AUC | 0.8013 |
| PR-AUC | 0.4580 |
| Log Loss | 0.2838 |

**Confusion matrix**

| | Predicted: No | Predicted: Yes |
|---|---:|---:|
| Actual: No | 7,263 | 722 |
| Actual: Yes | 479 | 579 |

The dataset is imbalanced, so precision, recall, F1-score, PR-AUC, and the confusion matrix are important alongside accuracy.

## Dataset

This project uses the **Bank Marketing** dataset (`bank-full.csv`). The file is expected at:

```text
dataset/bank-full.csv
```

The dataset is semicolon-separated. The dashboard reads it using `sep=";"`.

The original dataset is associated with the UCI Machine Learning Repository:

- https://archive.ics.uci.edu/dataset/222/bank+marketing

Please review the dataset's original terms and citation requirements when redistributing it.

## Project Structure

```text
Bank_Term_Deposit_Prediction/
├── dataset/
│   └── bank-full.csv
├── notebooks/
│   ├── 01_Bank_Marketing_Analysis.ipynb
│   └── 02_Advanced_Model_Comparison.ipynb
├── outputs/
│   ├── test_predictions.csv
│   ├── customer_segmentation.csv
│   └── feature_importance.csv
├── visualizations/
├── dashboard/
│   └── app.py
├── models/
│   ├── bank_term_deposit_model.pkl
│   └── model_config.json
├── .gitignore
├── requirements.txt
└── README.md
```

Some output files may be optional depending on which notebook artifacts have been generated. The dashboard can use available artifacts and provides fallback behavior for some missing outputs.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd Bank_Term_Deposit_Prediction
```

Replace the GitHub URL with your repository URL.

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you may use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the dashboard

From the project root directory:

```bash
streamlit run dashboard/app.py
```

Streamlit will display a local URL in the terminal, usually:

```text
http://localhost:8501
```

## Important Compatibility Note

The saved model was created with **scikit-learn 1.8.0**. Use the version pinned in `requirements.txt` when loading the supplied `.pkl` model. Loading a pickle/joblib model with a different scikit-learn version can cause compatibility warnings or errors.

## Machine-Learning Workflow

The project workflow includes:

1. Data loading and exploratory data analysis
2. Data cleaning and handling of unknown values
3. Feature preprocessing and engineering
4. Stratified train/test splitting
5. Training and comparing classification models
6. Hyperparameter and decision-threshold selection using validation data
7. Final evaluation on held-out test data
8. Saving the selected model and supporting artifacts
9. Using the trained model in the Streamlit dashboard

The model uses pre-campaign customer and contact-history information. Features such as call duration are excluded from the pre-call prediction workflow because they are not available before a call takes place and can introduce information leakage.

## Responsible Use and Limitations

- Predictions are estimates, not guarantees that a customer will subscribe.
- The dashboard is a decision-support and academic project, not an automated banking decision system.
- Model performance can change across campaigns, customer populations, and time periods.
- Historical test-set results should not be treated as guaranteed future campaign outcomes.
- The test set should remain reserved for final evaluation; do not repeatedly tune model choices or thresholds against it.
- Marketing decisions should include human review, applicable privacy requirements, and fairness checks.
- Feature importance indicates predictive contribution in this model; it does not establish causation.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit
- Plotly
- Matplotlib and Seaborn
- Joblib
- Jupyter Notebook

## Author

**Project:** BankVision – Intelligent Banking & Campaign Analytics Platform

Add your name, institution, course, and contact details here if you want them displayed on the GitHub repository.

---

If you find this project useful, consider giving the repository a star.
