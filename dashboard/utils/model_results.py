"""Authentic model evaluation metrics, hyperparameter tuning records, and feature importance from Notebook 02."""

from __future__ import annotations

from typing import Any, Dict, List
import pandas as pd

# Validation set (n = 7,234) comparison across all 9 algorithms at default threshold 0.50 (Notebook 02 Cell 9)
VALIDATION_NINE_MODELS: List[Dict[str, Any]] = [
    {
        "Model": "Gradient Boosting",
        "Family": "Ensemble Boosting",
        "Accuracy": 0.8944,
        "Precision": 0.6376,
        "Recall": 0.2246,
        "F1 Score": 0.3322,
        "ROC-AUC": 0.8078,
        "PR-AUC": 0.4587,
        "Log Loss": 0.2815,
        "Training Time (s)": 46.7132,
        "Selected": True,
    },
    {
        "Model": "MLP Neural Network",
        "Family": "Neural Network",
        "Accuracy": 0.8960,
        "Precision": 0.6270,
        "Recall": 0.2742,
        "F1 Score": 0.3816,
        "ROC-AUC": 0.7846,
        "PR-AUC": 0.4421,
        "Log Loss": 0.2882,
        "Training Time (s)": 13.3945,
        "Selected": False,
    },
    {
        "Model": "Random Forest",
        "Family": "Bagged Trees",
        "Accuracy": 0.8945,
        "Precision": 0.6416,
        "Recall": 0.2222,
        "F1 Score": 0.3301,
        "ROC-AUC": 0.7740,
        "PR-AUC": 0.4175,
        "Log Loss": 0.3383,
        "Training Time (s)": 22.0924,
        "Selected": False,
    },
    {
        "Model": "Logistic Regression",
        "Family": "Linear Model",
        "Accuracy": 0.7672,
        "Precision": 0.2792,
        "Recall": 0.6265,
        "F1 Score": 0.3863,
        "ROC-AUC": 0.7764,
        "PR-AUC": 0.4112,
        "Log Loss": 0.5554,
        "Training Time (s)": 3.0238,
        "Selected": False,
    },
    {
        "Model": "Support Vector Machine (SVM)",
        "Family": "Kernel Margin",
        "Accuracy": 0.8825,
        "Precision": 0.4873,
        "Recall": 0.0910,
        "F1 Score": 0.1534,
        "ROC-AUC": 0.7776,
        "PR-AUC": 0.3747,
        "Log Loss": 0.2945,
        "Training Time (s)": 1213.4300,
        "Selected": False,
    },
    {
        "Model": "Gaussian Naive Bayes",
        "Family": "Probabilistic",
        "Accuracy": 0.8174,
        "Precision": 0.3174,
        "Recall": 0.4882,
        "F1 Score": 0.3847,
        "ROC-AUC": 0.7443,
        "PR-AUC": 0.3412,
        "Log Loss": 2.8775,
        "Training Time (s)": 1.1128,
        "Selected": False,
    },
    {
        "Model": "K-Nearest Neighbors (KNN)",
        "Family": "Instance-Based",
        "Accuracy": 0.8864,
        "Precision": 0.5330,
        "Recall": 0.2293,
        "F1 Score": 0.3207,
        "ROC-AUC": 0.7085,
        "PR-AUC": 0.3272,
        "Log Loss": 1.5379,
        "Training Time (s)": 2.0393,
        "Selected": False,
    },
    {
        "Model": "Decision Tree",
        "Family": "Single Tree",
        "Accuracy": 0.8408,
        "Precision": 0.3233,
        "Recall": 0.3310,
        "F1 Score": 0.3271,
        "ROC-AUC": 0.6196,
        "PR-AUC": 0.1853,
        "Log Loss": 5.7399,
        "Training Time (s)": 1.2657,
        "Selected": False,
    },
    {
        "Model": "Dummy Classifier",
        "Family": "Majority Baseline",
        "Accuracy": 0.8831,
        "Precision": 0.0000,
        "Recall": 0.0000,
        "F1 Score": 0.0000,
        "ROC-AUC": 0.5000,
        "PR-AUC": 0.1169,
        "Log Loss": 4.2152,
        "Training Time (s)": 3.6031,
        "Selected": False,
    },
]

# Validation threshold-optimized F1 comparison (Notebook 02 Cell 10 & Cell 26)
VALIDATION_THRESHOLD_OPTIMIZED: List[Dict[str, Any]] = [
    {"Model": "Tuned Gradient Boosting", "Stage": "Tuned", "Best Threshold": 0.16, "Precision": 0.4446, "Recall": 0.5839, "F1 Score": 0.5049},
    {"Model": "Original Gradient Boosting", "Stage": "Baseline", "Best Threshold": 0.19, "Precision": 0.4681, "Recall": 0.5473, "F1 Score": 0.5046},
    {"Model": "Original MLP Neural Network", "Stage": "Baseline", "Best Threshold": 0.26, "Precision": 0.4946, "Recall": 0.4846, "F1 Score": 0.4896},
    {"Model": "Tuned Random Forest", "Stage": "Tuned", "Best Threshold": 0.59, "Precision": 0.4695, "Recall": 0.5012, "F1 Score": 0.4848},
    {"Model": "Original SVM", "Stage": "Baseline", "Best Threshold": 0.27, "Precision": 0.4436, "Recall": 0.5248, "F1 Score": 0.4808},
    {"Model": "Tuned MLP Neural Network", "Stage": "Tuned", "Best Threshold": 0.26, "Precision": 0.4927, "Recall": 0.4409, "F1 Score": 0.4654},
    {"Model": "Original Logistic Regression", "Stage": "Baseline", "Best Threshold": 0.64, "Precision": 0.4530, "Recall": 0.4669, "F1 Score": 0.4598},
    {"Model": "Tuned Logistic Regression", "Stage": "Tuned", "Best Threshold": 0.63, "Precision": 0.4446, "Recall": 0.4740, "F1 Score": 0.4588},
    {"Model": "Original Random Forest", "Stage": "Baseline", "Best Threshold": 0.22, "Precision": 0.3938, "Recall": 0.5437, "F1 Score": 0.4568},
    {"Model": "Gaussian Naive Bayes", "Stage": "Baseline", "Best Threshold": 0.80, "Precision": 0.3358, "Recall": 0.4740, "F1 Score": 0.3931},
    {"Model": "K-Nearest Neighbors (KNN)", "Stage": "Baseline", "Best Threshold": 0.27, "Precision": 0.3481, "Recall": 0.4279, "F1 Score": 0.3839},
    {"Model": "Decision Tree", "Stage": "Baseline", "Best Threshold": 0.05, "Precision": 0.3233, "Recall": 0.3310, "F1 Score": 0.3271},
]

# Hyperparameter tuning summary (RandomizedSearchCV, 3-fold CV optimizing average_precision)
HYPERPARAMETER_TUNING_SUMMARY: List[Dict[str, Any]] = [
    {
        "Model": "Tuned Gradient Boosting",
        "Search Candidates": 20,
        "Total Fits (3-Fold CV)": 60,
        "CV PR-AUC": 0.4355,
        "Val ROC-AUC": 0.8072,
        "Val PR-AUC": 0.4618,
        "Val Log Loss": 0.2810,
        "Optimal Val Threshold": 0.16,
        "Optimized Val F1": 0.5049,
    },
    {
        "Model": "Tuned Random Forest",
        "Search Candidates": 15,
        "Total Fits (3-Fold CV)": 45,
        "CV PR-AUC": 0.4199,
        "Val ROC-AUC": 0.7940,
        "Val PR-AUC": 0.4418,
        "Val Log Loss": 0.4512,
        "Optimal Val Threshold": 0.59,
        "Optimized Val F1": 0.4848,
    },
    {
        "Model": "Tuned MLP Neural Network",
        "Search Candidates": 12,
        "Total Fits (3-Fold CV)": 36,
        "CV PR-AUC": 0.4165,
        "Val ROC-AUC": 0.7830,
        "Val PR-AUC": 0.4247,
        "Val Log Loss": 0.2955,
        "Optimal Val Threshold": 0.26,
        "Optimized Val F1": 0.4654,
    },
    {
        "Model": "Tuned Logistic Regression",
        "Search Candidates": 15,
        "Total Fits (3-Fold CV)": 45,
        "CV PR-AUC": 0.3970,
        "Val ROC-AUC": 0.7766,
        "Val PR-AUC": 0.4128,
        "Val Log Loss": 0.5554,
        "Optimal Val Threshold": 0.63,
        "Optimized Val F1": 0.4588,
    },
]

SELECTED_GB_HYPERPARAMETERS: Dict[str, Any] = {
    "n_estimators": 140,
    "learning_rate": 0.11973258472758717,
    "max_depth": 3,
    "min_samples_split": 14,
    "min_samples_leaf": 16,
    "subsample": 0.7,
    "max_features": "None (all features)",
    "random_state": 42,
    "loss": "log_loss",
}

# Final untouched test-set results (n = 9,043, threshold = 0.16)
FINAL_TEST_METRICS: Dict[str, Any] = {
    "model_name": "Tuned Gradient Boosting Classifier",
    "threshold": 0.16,
    "test_samples": 9043,
    "train_samples": 36168,
    "accuracy": 0.8672,
    "precision": 0.4450,
    "recall": 0.5473,
    "f1_score": 0.4909,
    "roc_auc": 0.8013,
    "pr_auc": 0.4580,
    "log_loss": 0.2838,
    "confusion_matrix": {
        "tn": 7263,
        "fp": 722,
        "fn": 479,
        "tp": 579,
    },
    "classification_report": [
        {"Class": "No Subscription (0)", "Precision": 0.94, "Recall": 0.91, "F1-Score": 0.92, "Support": 7985},
        {"Class": "Subscription (1)", "Precision": 0.45, "Recall": 0.55, "F1-Score": 0.49, "Support": 1058},
    ],
}

# Permutation importance (Decrease in PR-AUC, n_repeats=5 on test set) from Notebook 02 Cell 32 (22 features)
PERMUTATION_IMPORTANCE_22: List[Dict[str, Any]] = [
    {"Feature": "month", "Importance": 0.11782, "Std": 0.00246, "Category": "Campaign Timing"},
    {"Feature": "contact", "Importance": 0.06768, "Std": 0.00206, "Category": "Channel"},
    {"Feature": "day", "Importance": 0.06028, "Std": 0.00281, "Category": "Campaign Timing"},
    {"Feature": "poutcome", "Importance": 0.05321, "Std": 0.00213, "Category": "Contact History"},
    {"Feature": "pdays", "Importance": 0.02637, "Std": 0.00312, "Category": "Contact History"},
    {"Feature": "previous_success", "Importance": 0.01937, "Std": 0.00145, "Category": "Engineered"},
    {"Feature": "financial_commitments", "Importance": 0.01341, "Std": 0.00353, "Category": "Engineered"},
    {"Feature": "age", "Importance": 0.00865, "Std": 0.00295, "Category": "Demographics"},
    {"Feature": "previous", "Importance": 0.00538, "Std": 0.00067, "Category": "Contact History"},
    {"Feature": "balance", "Importance": 0.00370, "Std": 0.00130, "Category": "Financial"},
    {"Feature": "marital", "Importance": 0.00365, "Std": 0.00097, "Category": "Demographics"},
    {"Feature": "education", "Importance": 0.00350, "Std": 0.00157, "Category": "Demographics"},
    {"Feature": "housing", "Importance": 0.00335, "Std": 0.00154, "Category": "Financial"},
    {"Feature": "previous_contact_category", "Importance": 0.00155, "Std": 0.00035, "Category": "Engineered"},
    {"Feature": "was_previously_contacted", "Importance": 0.00018, "Std": 0.00004, "Category": "Engineered"},
    {"Feature": "age_group", "Importance": 0.00009, "Std": 0.00047, "Category": "Engineered"},
    {"Feature": "has_previous_campaign", "Importance": 0.00000, "Std": 0.00000, "Category": "Engineered"},
    {"Feature": "default", "Importance": 0.00000, "Std": 0.00000, "Category": "Financial"},
    {"Feature": "balance_category", "Importance": -0.00003, "Std": 0.00035, "Category": "Engineered"},
    {"Feature": "loan", "Importance": -0.00007, "Std": 0.00035, "Category": "Financial"},
    {"Feature": "has_any_loan", "Importance": -0.00036, "Std": 0.00067, "Category": "Engineered"},
    {"Feature": "job", "Importance": -0.00052, "Std": 0.00085, "Category": "Demographics"},
]


def get_nine_models_df() -> pd.DataFrame:
    return pd.DataFrame(VALIDATION_NINE_MODELS)


def get_threshold_optimized_df() -> pd.DataFrame:
    return pd.DataFrame(VALIDATION_THRESHOLD_OPTIMIZED)


def get_tuning_summary_df() -> pd.DataFrame:
    return pd.DataFrame(HYPERPARAMETER_TUNING_SUMMARY)


def get_permutation_importance_22_df() -> pd.DataFrame:
    return pd.DataFrame(PERMUTATION_IMPORTANCE_22)
