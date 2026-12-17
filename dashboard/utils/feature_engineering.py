"""Exact feature engineering and input validation matching Notebook 02."""

from __future__ import annotations

from typing import List, Tuple
import numpy as np
import pandas as pd

ORIGINAL_INPUT_COLUMNS: List[str] = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "balance",
    "housing",
    "loan",
    "contact",
    "day",
    "month",
    "pdays",
    "previous",
    "poutcome",
]

ENGINEERED_COLUMNS: List[str] = [
    "was_previously_contacted",
    "previous_success",
    "age_group",
    "balance_category",
    "has_previous_campaign",
    "previous_contact_category",
    "financial_commitments",
    "has_any_loan",
]

JOB_OPTIONS: List[str] = [
    "admin.",
    "blue-collar",
    "entrepreneur",
    "housemaid",
    "management",
    "retired",
    "self-employed",
    "services",
    "student",
    "technician",
    "unemployed",
    "Not Available",
]

MARITAL_OPTIONS: List[str] = ["married", "single", "divorced", "Not Available"]

EDUCATION_OPTIONS: List[str] = ["primary", "secondary", "tertiary", "Not Available"]

YES_NO_OPTIONS: List[str] = ["no", "yes", "Not Available"]

CONTACT_OPTIONS: List[str] = ["cellular", "telephone", "Not Available"]

MONTH_ORDER: List[str] = [
    "jan", "feb", "mar", "apr", "may", "jun",
    "jul", "aug", "sep", "oct", "nov", "dec",
]

POUTCOME_OPTIONS: List[str] = ["Not Available", "failure", "other", "success"]

CATEGORICAL_CLEAN_COLS: List[str] = [
    "job", "marital", "education", "default", "housing",
    "loan", "contact", "month", "poutcome",
]


def normalize_raw_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw customer columns without altering model semantics."""
    cleaned = df.copy()
    for col in CATEGORICAL_CLEAN_COLS:
        if col in cleaned.columns:
            cleaned[col] = (
                cleaned[col]
                .astype(str)
                .str.strip()
                .replace({"unknown": "Not Available", "nan": "Not Available", "": "Not Available"})
            )
            if col == "month":
                cleaned[col] = cleaned[col].str.lower()
            else:
                # Preserve exact casing for 'Not Available', lowercase others
                cleaned[col] = np.where(
                    cleaned[col].str.lower().isin(["not available", "unknown"]),
                    "Not Available",
                    cleaned[col].str.lower(),
                )
    for num_col in ["age", "balance", "day", "pdays", "previous"]:
        if num_col in cleaned.columns:
            cleaned[num_col] = pd.to_numeric(cleaned[num_col], errors="coerce")
    return cleaned


def engineer_features(
    df: pd.DataFrame,
    feature_order: List[str] | None = None,
) -> pd.DataFrame:
    """Reproduce the exact 8 engineered features from Notebook 02 Cell 3."""
    fe = normalize_raw_inputs(df)

    # 1. Previous contact history
    fe["was_previously_contacted"] = (fe["pdays"] != -1).astype(int)

    # 2. Previous campaign success
    fe["previous_success"] = (fe["poutcome"] == "success").astype(int)

    # 3. Age groups
    fe["age_group"] = pd.cut(
        fe["age"],
        bins=[0, 25, 35, 45, 55, 65, 120],
        labels=["18-25", "26-35", "36-45", "46-55", "56-65", "65+"],
    )

    # 4. Balance categories
    fe["balance_category"] = pd.cut(
        fe["balance"],
        bins=[-float("inf"), 0, 1000, 5000, float("inf")],
        labels=["Negative", "Low", "Medium", "High"],
    )

    # 5. Previous campaign history
    fe["has_previous_campaign"] = (fe["previous"] > 0).astype(int)

    # 6. Previous contact frequency
    fe["previous_contact_category"] = pd.cut(
        fe["previous"],
        bins=[-1, 0, 2, 5, float("inf")],
        labels=["None", "Low", "Medium", "High"],
    )

    # 7. Financial commitments
    fe["financial_commitments"] = (
        (fe["housing"] == "yes").astype(int)
        + (fe["loan"] == "yes").astype(int)
        + (fe["default"] == "yes").astype(int)
    )

    # 8. Any existing loan
    fe["has_any_loan"] = (
        (fe["housing"] == "yes") | (fe["loan"] == "yes")
    ).astype(int)

    if feature_order is not None:
        fe = fe[feature_order]
    return fe


def validate_prediction_dataframe(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Validate an uploaded or constructed DataFrame before inference."""
    errors: List[str] = []
    missing_cols = [c for c in ORIGINAL_INPUT_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {', '.join(missing_cols)}")
        return False, errors

    if len(df) == 0:
        errors.append("Input dataset contains zero rows.")
        return False, errors

    # Numeric sanity checks
    if pd.to_numeric(df["age"], errors="coerce").dropna().lt(18).any() or pd.to_numeric(df["age"], errors="coerce").dropna().gt(120).any():
        errors.append("Age values must be between 18 and 120.")
    if pd.to_numeric(df["day"], errors="coerce").dropna().lt(1).any() or pd.to_numeric(df["day"], errors="coerce").dropna().gt(31).any():
        errors.append("Day values must be between 1 and 31.")
    if pd.to_numeric(df["pdays"], errors="coerce").dropna().lt(-1).any():
        errors.append("pdays values must be >= -1 (-1 means never previously contacted).")
    if pd.to_numeric(df["previous"], errors="coerce").dropna().lt(0).any():
        errors.append("previous contact count must be >= 0.")

    months_lower = df["month"].astype(str).str.strip().str.lower()
    invalid_months = sorted(set(months_lower.unique()) - set(MONTH_ORDER))
    if invalid_months:
        errors.append(f"Invalid month values found: {', '.join(invalid_months)}")

    return len(errors) == 0, errors
