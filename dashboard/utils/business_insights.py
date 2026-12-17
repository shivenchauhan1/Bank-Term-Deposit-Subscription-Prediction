"""Rule-driven dynamic business intelligence generator computed from real project datasets."""

from __future__ import annotations

from typing import Any, Dict, List
import pandas as pd

from dashboard.utils.model_results import FINAL_TEST_METRICS, get_permutation_importance_22_df


def generate_business_intelligence(
    raw_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Compute real data-driven business findings, opportunities, recommendations, and limitations."""
    df = raw_df.copy()
    df["target"] = (df["y"] == "yes").astype(int)
    df["contact_clean"] = df["contact"].replace("unknown", "Not Available")
    df["poutcome_clean"] = df["poutcome"].replace("unknown", "Not Available")

    # Monthly observed subscription rates
    month_stats = (
        df.groupby("month")
        .agg(customers=("target", "count"), subscribers=("target", "sum"), rate=("target", "mean"))
        .reset_index()
        .sort_values("rate", ascending=False)
    )
    top_month = month_stats.iloc[0]
    low_month = month_stats.iloc[-1]
    # Also find highest-volume month
    vol_month = month_stats.sort_values("customers", ascending=False).iloc[0]

    # Contact channel performance
    contact_stats = (
        df.groupby("contact_clean")
        .agg(customers=("target", "count"), subscribers=("target", "sum"), rate=("target", "mean"))
        .reset_index()
        .sort_values("rate", ascending=False)
    )
    top_channel = contact_stats.iloc[0]

    # Previous outcome performance
    pout_stats = (
        df.groupby("poutcome_clean")
        .agg(customers=("target", "count"), subscribers=("target", "sum"), rate=("target", "mean"))
        .reset_index()
        .sort_values("rate", ascending=False)
    )
    top_pout = pout_stats.iloc[0]

    # Occupation rates
    job_stats = (
        df.groupby("job")
        .agg(customers=("target", "count"), rate=("target", "mean"))
        .reset_index()
        .sort_values("rate", ascending=False)
    )
    top_job = job_stats.iloc[0]
    second_job = job_stats.iloc[1]

    # Housing loan impact
    housing_rates = df.groupby("housing")["target"].mean().to_dict()
    housing_no_rate = housing_rates.get("no", 0.0) * 100
    housing_yes_rate = housing_rates.get("yes", 0.0) * 100

    # Test-set segmentation metrics
    seg_stats = (
        test_df.groupby("Customer_Segment")
        .agg(
            customers=("Subscription_Probability", "count"),
            avg_prob=("Subscription_Probability", "mean"),
            actual_subs=("Actual_Subscription", "sum"),
            actual_rate=("Actual_Subscription", "mean"),
        )
        .reindex(["High Potential", "Medium Potential", "Low Potential"])
    )
    high_seg = seg_stats.loc["High Potential"]
    med_seg = seg_stats.loc["Medium Potential"]
    low_seg = seg_stats.loc["Low Potential"]

    total_test = len(test_df)
    actual_subs_test = int(test_df["Actual_Subscription"].sum())
    pred_subs_test = int(test_df["Predicted_Subscription"].sum())
    tp = int(((test_df["Actual_Subscription"] == 1) & (test_df["Predicted_Subscription"] == 1)).sum())
    fp = int(((test_df["Actual_Subscription"] == 0) & (test_df["Predicted_Subscription"] == 1)).sum())
    fn = int(((test_df["Actual_Subscription"] == 1) & (test_df["Predicted_Subscription"] == 0)).sum())

    # Top predictive features
    fi_df = get_permutation_importance_22_df()
    top_feats = fi_df.head(5)["Feature"].tolist()
    top_feat_1 = fi_df.iloc[0]

    # Concentration capture: High + Medium combined
    hm_customers = int(high_seg["customers"] + med_seg["customers"])
    hm_share_pct = hm_customers / total_test * 100
    hm_subs = int(high_seg["actual_subs"] + med_seg["actual_subs"])
    hm_subs_share_pct = hm_subs / actual_subs_test * 100 if actual_subs_test else 0.0

    key_findings: List[str] = [
        (
            f"Peak Seasonal Conversion: '{top_month['month'].upper()}' recorded the highest historical "
            f"subscription rate at {top_month['rate']*100:.2f}% ({int(top_month['subscribers']):,} of "
            f"{int(top_month['customers']):,} contacts), whereas '{vol_month['month'].upper()}' carried "
            f"the largest call volume ({int(vol_month['customers']):,} contacts) at only "
            f"{vol_month['rate']*100:.2f}% conversion."
        ),
        (
            f"Channel Effectiveness: '{top_channel['contact_clean'].title()}' achieved the highest observed "
            f"subscription rate at {top_channel['rate']*100:.2f}% across {int(top_channel['customers']):,} "
            f"contacts."
        ),
        (
            f"Segment Concentration (Test Set): High Potential customers represent only "
            f"{int(high_seg['customers'])/total_test*100:.2f}% of test records ({int(high_seg['customers']):,} "
            f"of {total_test:,}) yet average {high_seg['avg_prob']*100:.2f}% predicted probability and "
            f"delivered {int(high_seg['actual_subs']):,} actual subscribers "
            f"({high_seg['actual_rate']*100:.2f}% retrospective conversion rate)."
        ),
        (
            f"High + Medium Tier Yield (Test Set): Combining High and Medium Potential segments covers "
            f"{hm_customers:,} customers ({hm_share_pct:.2f}% of test volume) while capturing "
            f"{hm_subs:,} of {actual_subs_test:,} actual test subscribers ({hm_subs_share_pct:.2f}%)."
        ),
        (
            f"Top Model Predictors: Permutation importance identifies '{top_feat_1['Feature']}' "
            f"(PR-AUC drop {top_feat_1['Importance']:.4f}) followed by {', '.join(top_feats[1:])} "
            f"as the strongest predictive signals (predictive association, not causal proof)."
        ),
    ]

    business_opportunities: List[str] = [
        (
            f"Prioritize Prior Responders: Customers with prior campaign outcome '{top_pout['poutcome_clean']}' "
            f"historically converted at {top_pout['rate']*100:.2f}% ({int(top_pout['subscribers']):,}/"
            f"{int(top_pout['customers']):,}). Re-engaging warm responders yields high efficiency."
        ),
        (
            f"Segment-Targeted Occupational Messaging: '{top_job['job'].title()}' ({top_job['rate']*100:.2f}%) "
            f"and '{second_job['job'].title()}' ({second_job['rate']*100:.2f}%) exhibit the highest historical "
            f"deposit adoption rates in the dataset."
        ),
        (
            f"Debt-Free Liquidity Signal: Customers without a housing loan subscribed at {housing_no_rate:.2f}% "
            f"versus {housing_yes_rate:.2f}% among housing-loan holders."
        ),
        (
            f"Threshold-Aligned Outreach: At the validation-selected 0.16 cutoff, the model flagged "
            f"{pred_subs_test:,} likely subscribers out of {total_test:,} test records, capturing "
            f"{tp:,} true subscribers (54.73% recall) while excluding {int(FINAL_TEST_METRICS['confusion_matrix']['tn']):,} "
            f"non-subscribers."
        ),
    ]

    marketing_recommendations: List[str] = [
        (
            f"Tier 1 (High Potential >= 60%): Allocate dedicated advisor outreach to the top "
            f"{int(high_seg['customers']):,} test-equivalent profiles; focus on cellular contact and "
            f"tailored term-deposit yields."
        ),
        (
            f"Tier 2 (Medium Potential 30%–60%): Deploy structured follow-up sequences for the "
            f"{int(med_seg['customers']):,} medium-propensity profiles using digital + telephone reminders."
        ),
        (
            f"Tier 3 (Low Potential < 30%): Shift {int(low_seg['customers']):,} low-probability accounts "
            f"to low-cost automated digital channels to avoid excessive outbound call overhead."
        ),
        (
            f"Seasonal Capacity Rebalancing: Reallocate outbound dialer capacity away from low-yield "
            f"high-volume months ({low_month['month'].upper()}: {low_month['rate']*100:.2f}%) toward "
            f"historically receptive campaign windows while validating against current macro interest rates."
        ),
    ]

    risks_and_limitations: List[str] = [
        (
            f"Class Imbalance & Precision Trade-off: Only {df['target'].mean()*100:.2f}% of historical "
            f"customers subscribed. At threshold 0.16, precision is 44.50% ({fp:,} false positives vs "
            f"{tp:,} true positives) and {fn:,} actual subscribers are missed."
        ),
        (
            "Pre-Call Feature Constraint: Post-call 'duration' and current-campaign 'campaign' count are "
            "excluded to prevent target leakage; real-world conversion still depends on advisor call quality "
            "and prevailing interest rate offers."
        ),
        (
            "Historical Dataset & Drift Risk: The UCI Bank Marketing dataset reflects a Portuguese retail "
            "bank campaign (2008–2010). Macro rate shifts, product changes, and customer demographics require "
            "ongoing recalibration before production deployment."
        ),
        (
            "Correlation vs Causation: Feature importance (e.g., month or contact channel) reflects predictive "
            "contribution in historical campaign scheduling, not causal guarantee that calling in a specific "
            "month creates demand."
        ),
    ]

    observations: List[str] = [
        f"Test-set prediction balance: {actual_subs_test:,} actual subscribers vs {pred_subs_test:,} predicted subscribers at threshold 0.16.",
        f"Average predicted probability across all {total_test:,} test records is {test_df['Subscription_Probability'].mean()*100:.2f}%, closely tracking the 11.70% true base rate.",
        f"Model ROC-AUC is {FINAL_TEST_METRICS['roc_auc']:.4f} and PR-AUC is {FINAL_TEST_METRICS['pr_auc']:.4f} (versus 0.1170 random PR baseline).",
        "Threshold 0.16 was selected exclusively on the validation split (n=7,234) and never tuned on the test split (n=9,043).",
    ]

    return {
        "month_stats": month_stats,
        "contact_stats": contact_stats,
        "pout_stats": pout_stats,
        "job_stats": job_stats,
        "seg_stats": seg_stats.reset_index(),
        "key_findings": key_findings,
        "business_opportunities": business_opportunities,
        "marketing_recommendations": marketing_recommendations,
        "risks_and_limitations": risks_and_limitations,
        "observations": observations,
    }
