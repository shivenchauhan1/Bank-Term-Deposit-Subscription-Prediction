"""Authentic local model explainability using SHAP TreeExplainer on the saved pipeline."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd
import shap
import streamlit as st


@st.cache_resource
def _get_tree_explainer(_classifier: Any) -> shap.TreeExplainer:
    """Build and cache a SHAP TreeExplainer for the GradientBoostingClassifier."""
    return shap.TreeExplainer(_classifier)


def _map_transformed_to_original_feature(transformed_name: str, feature_list: List[str]) -> str:
    """Map ColumnTransformer output feature names back to the 22 input feature names."""
    if transformed_name.startswith("num__"):
        return transformed_name[len("num__"):]
    if transformed_name.startswith("cat__"):
        rest = transformed_name[len("cat__"):]
        # Match longest feature prefix followed by underscore
        for feat in sorted(feature_list, key=len, reverse=True):
            if rest == feat or rest.startswith(f"{feat}_"):
                return feat
        return rest
    return transformed_name


def explain_single_customer(
    customer_df: pd.DataFrame,
    model: Any,
    feature_order: List[str],
) -> Dict[str, Any]:
    """Compute exact SHAP local feature contributions aggregated to the 22 model features."""
    row = customer_df[feature_order].iloc[[0]]
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    transformed = preprocessor.transform(row)
    transformed_names = list(preprocessor.get_feature_names_out())

    explainer = _get_tree_explainer(classifier)
    shap_vals = explainer.shap_values(transformed)
    if isinstance(shap_vals, list):
        shap_row = np.asarray(shap_vals[-1])[0]
    else:
        shap_row = np.asarray(shap_vals)[0]

    base_val = explainer.expected_value
    if isinstance(base_val, (list, np.ndarray)):
        base_log_odds = float(np.asarray(base_val).ravel()[-1])
    else:
        base_log_odds = float(base_val)

    # Aggregate one-hot encoded SHAP values by parent feature (exact Shapley additivity)
    grouped: Dict[str, float] = {feat: 0.0 for feat in feature_order}
    for t_name, s_val in zip(transformed_names, shap_row):
        parent = _map_transformed_to_original_feature(t_name, feature_order)
        grouped[parent] = grouped.get(parent, 0.0) + float(s_val)

    records = []
    for feat in feature_order:
        val = row[feat].iloc[0]
        contrib = grouped[feat]
        records.append({
            "Feature": feat,
            "Customer_Value": str(val),
            "SHAP_LogOdds_Impact": contrib,
            "Abs_Impact": abs(contrib),
            "Direction": "Increases Subscription Odds" if contrib > 0 else ("Decreases Subscription Odds" if contrib < 0 else "Neutral"),
        })

    contrib_df = pd.DataFrame(records).sort_values("Abs_Impact", ascending=False).reset_index(drop=True)
    prob = float(model.predict_proba(row)[0, 1])

    return {
        "probability": prob,
        "base_log_odds": base_log_odds,
        "total_log_odds": base_log_odds + float(sum(grouped.values())),
        "contributions": contrib_df,
    }
