"""Prediction, segmentation, action recommendation, and similarity search engine."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import euclidean_distances

from dashboard.utils.feature_engineering import engineer_features


def assign_segment(probability: float) -> str:
    """Assign customer potential tier using exact project thresholds."""
    if probability >= 0.60:
        return "High Potential"
    if probability >= 0.30:
        return "Medium Potential"
    return "Low Potential"


def assign_marketing_priority(segment: str) -> str:
    return {
        "High Potential": "High",
        "Medium Potential": "Medium",
        "Low Potential": "Low",
    }.get(segment, "Low")


def recommended_action(probability: float, threshold: float = 0.16) -> str:
    """Return concrete, responsible marketing action without claiming guarantees."""
    if probability >= 0.60:
        return (
            "Priority Outreach: Assign to senior relationship advisor for personalized "
            "term-deposit consultation via preferred channel."
        )
    if probability >= 0.30:
        return (
            "Targeted Follow-Up: Include in personalized multi-touch email/phone nurture "
            "with competitive rate comparison."
        )
    if probability >= threshold:
        return (
            "Threshold-Qualified Outreach: Above 0.16 decision cutoff; include in standard "
            "outbound campaign when capacity allows."
        )
    return (
        "Low-Cost Digital Touch: Exclude from costly 1-on-1 calling; retain in low-cost "
        "automated digital banking communications."
    )


def predict_customers(
    raw_df: pd.DataFrame,
    model: Any,
    config: Dict[str, Any],
) -> pd.DataFrame:
    """Run full Notebook 02 feature engineering and pipeline inference on 1 or more customers."""
    feature_order: List[str] = config["features"]
    threshold: float = float(config["threshold"])

    fe_df = engineer_features(raw_df, feature_order=feature_order)
    probabilities = model.predict_proba(fe_df)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    results = fe_df.copy()
    results["Subscription_Probability"] = probabilities
    results["Predicted_Subscription"] = predictions
    results["Prediction_Result"] = np.where(
        predictions == 1,
        "Likely to Subscribe",
        "Unlikely to Subscribe",
    )
    results["Customer_Segment"] = [assign_segment(p) for p in probabilities]
    results["Marketing_Priority"] = [assign_marketing_priority(s) for s in results["Customer_Segment"]]
    results["Customer_Rank"] = (
        results["Subscription_Probability"].rank(method="first", ascending=False).astype(int)
    )
    results["Recommended_Action"] = [recommended_action(p, threshold) for p in probabilities]
    return results


def find_similar_customers(
    query_row: pd.DataFrame,
    reference_df: pd.DataFrame,
    model: Any,
    feature_order: List[str],
    top_k: int = 8,
    exclude_index: int | None = None,
) -> pd.DataFrame:
    """Find nearest-neighbor customer profiles in the model's preprocessed feature space.

    Note: Similarity reflects feature-space proximity, NOT subscription probability.
    """
    preprocessor = model.named_steps["preprocessor"]
    q_transformed = preprocessor.transform(query_row[feature_order])
    ref_transformed = preprocessor.transform(reference_df[feature_order])

    dists = euclidean_distances(q_transformed, ref_transformed)[0]
    sim_df = reference_df.copy()
    sim_df["Feature_Distance"] = dists
    # Convert Euclidean distance to bounded 0-100% proximity score for readability
    sim_df["Profile_Similarity_Pct"] = (1.0 / (1.0 + dists)) * 100.0

    if exclude_index is not None and exclude_index in sim_df.index:
        sim_df = sim_df.drop(index=exclude_index)

    return sim_df.sort_values("Feature_Distance", ascending=True).head(top_k).reset_index(drop=True)
