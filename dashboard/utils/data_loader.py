"""Cached data, model, and project asset loaders with relative path resolution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd
import streamlit as st

from dashboard.utils.feature_engineering import engineer_features

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "bank_term_deposit_model.pkl"
CONFIG_PATH = BASE_DIR / "models" / "model_config.json"
DATASET_PATH = BASE_DIR / "dataset" / "bank-full.csv"
SEGMENTATION_PATH = BASE_DIR / "outputs" / "customer_segmentation.csv"
TEST_PREDICTIONS_PATH = BASE_DIR / "outputs" / "test_predictions.csv"
FEATURE_IMPORTANCE_PATH = BASE_DIR / "outputs" / "feature_importance.csv"
MODEL_COMP_PATH = BASE_DIR / "outputs" / "model_comparison.csv"
CORRECTED_MODEL_COMP_PATH = BASE_DIR / "outputs" / "corrected_model_comparison.csv"
VIS_DIR = BASE_DIR / "visualizations"


@st.cache_resource
def load_model() -> Any:
    """Load the saved Scikit-learn Gradient Boosting pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Saved model not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_config() -> Dict[str, Any]:
    """Load model_config.json."""
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Model config not found at {CONFIG_PATH}")
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_raw_dataset() -> pd.DataFrame:
    """Load dataset/bank-full.csv (45,211 records, 17 columns)."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        first_line = f.readline()
    sep = ";" if ";" in first_line else ","
    return pd.read_csv(DATASET_PATH, sep=sep)


@st.cache_data
def load_enriched_dataset() -> pd.DataFrame:
    """Load full dataset with Notebook 02 cleaning and engineered features for analytics."""
    raw = load_raw_dataset()
    df = raw.drop_duplicates().copy()
    df["target"] = df["y"].map({"no": 0, "yes": 1})
    # Preserve raw unknown counts before cleaning via separate helper; here replace unknown -> Not Available
    df_clean = engineer_features(df)
    df_clean["duration"] = df["duration"].values
    df_clean["campaign"] = df["campaign"].values
    df_clean["y"] = df["y"].values
    df_clean["target"] = df["target"].values
    return df_clean


@st.cache_data
def get_dataset_health_summary() -> Dict[str, Any]:
    """Compute authentic dataset quality and health statistics from bank-full.csv."""
    raw = load_raw_dataset()
    dup_count = int(raw.duplicated().sum())
    missing_counts = raw.isnull().sum().to_dict()
    total_missing = int(sum(missing_counts.values()))
    unknown_counts = {
        col: int((raw[col] == "unknown").sum())
        for col in raw.select_dtypes(include=["object", "string"]).columns
        if (raw[col] == "unknown").sum() > 0
    }
    target_counts = raw["y"].value_counts().to_dict()
    total = len(raw)
    yes_count = int(target_counts.get("yes", 0))
    no_count = int(target_counts.get("no", 0))
    return {
        "rows": total,
        "columns": int(raw.shape[1]),
        "duplicates": dup_count,
        "total_missing": total_missing,
        "missing_by_col": missing_counts,
        "unknown_by_col": unknown_counts,
        "yes_count": yes_count,
        "no_count": no_count,
        "yes_pct": yes_count / total * 100.0 if total else 0.0,
        "no_pct": no_count / total * 100.0 if total else 0.0,
        "imbalance_ratio": (no_count / yes_count) if yes_count else 0.0,
    }


@st.cache_data
def load_test_predictions() -> pd.DataFrame:
    """Load outputs/test_predictions.csv with Segment labels attached."""
    if SEGMENTATION_PATH.exists():
        df = pd.read_csv(SEGMENTATION_PATH)
    elif TEST_PREDICTIONS_PATH.exists():
        df = pd.read_csv(TEST_PREDICTIONS_PATH)
        df["Customer_Segment"] = pd.cut(
            df["Subscription_Probability"],
            bins=[-0.001, 0.30, 0.60, 1.001],
            labels=["Low Potential", "Medium Potential", "High Potential"],
            right=False,
        ).astype(str)
        df["Marketing_Priority"] = df["Customer_Segment"].map({
            "High Potential": "High",
            "Medium Potential": "Medium",
            "Low Potential": "Low",
        })
    else:
        raise FileNotFoundError("Neither customer_segmentation.csv nor test_predictions.csv found in outputs/.")

    # Pandas read_csv parses literal 'None' string as NaN by default; restore exact label from Notebook 02
    if "previous_contact_category" in df.columns:
        df["previous_contact_category"] = df["previous_contact_category"].fillna("None")

    if "Test_Customer_ID" not in df.columns:
        df.insert(0, "Test_Customer_ID", [f"TST-{i:04d}" for i in range(1, len(df) + 1)])
    df["Prediction_Outcome"] = df.apply(
        lambda r: (
            "True Positive" if r["Actual_Subscription"] == 1 and r["Predicted_Subscription"] == 1
            else "True Negative" if r["Actual_Subscription"] == 0 and r["Predicted_Subscription"] == 0
            else "False Positive" if r["Actual_Subscription"] == 0 and r["Predicted_Subscription"] == 1
            else "False Negative"
        ),
        axis=1,
    )
    df["Is_Correct"] = (df["Actual_Subscription"] == df["Predicted_Subscription"]).astype(int)
    return df


@st.cache_data
def load_saved_csv(path: Path) -> Optional[pd.DataFrame]:
    """Safely load an optional CSV file if it exists."""
    if path.exists():
        return pd.read_csv(path)
    return None


def get_visualization_path(filename: str) -> Optional[Path]:
    """Return Path to a visualization asset if it exists."""
    path = VIS_DIR / filename
    return path if path.exists() else None
