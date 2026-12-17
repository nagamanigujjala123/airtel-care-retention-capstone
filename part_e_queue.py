import json
import os
import pandas as pd


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here) if os.path.basename(here).lower() == "tests" else here
    if not os.path.isdir(os.path.join(root, "data")):
        candidate = os.path.dirname(root)
        if os.path.isdir(os.path.join(candidate, "data")):
            root = candidate
    data_dir = os.path.join(root, "data")
    out_dir = os.path.join(root, "outputs")

    os.makedirs(out_dir, exist_ok=True)
    ext_df = pd.read_csv(os.path.join(out_dir, "extraction_results.csv"))
    tickets_df = pd.read_csv(os.path.join(data_dir, "clean", "tickets.csv"))[
        ["ticket_id", "subscriber_id", "created_at"]
    ]
    scores_df = pd.read_csv(os.path.join(out_dir, "churn_scores.csv"))
    features_df = pd.read_csv(os.path.join(out_dir, "subscriber_features.csv"))[
        ["subscriber_id", "churned"]
    ]

    accepted = ext_df[ext_df["status"] == "accepted"].copy()
    df = (
        accepted.merge(tickets_df, on="ticket_id", how="inner")
        .merge(scores_df, on="subscriber_id", how="inner")
        .merge(features_df, on="subscriber_id", how="inner")
    )

    urgency_rank = {"urgent": 0, "normal": 1, "low": 2}
    band_rank = {"High": 0, "Medium": 1, "Low": 2}

    df["urg_rank"] = df["urgency"].map(urgency_rank)
    df["band_rank"] = df["risk_band"].map(band_rank)

    # Queue 1: Urgency-only
    q_urg = df.sort_values(
        by=["urg_rank", "created_at", "ticket_id"],
        ascending=[True, True, True],
    ).head(25)

    # Queue 2: Risk-aware
    q_risk = df.sort_values(
        by=["urg_rank", "band_rank", "created_at", "ticket_id"],
        ascending=[True, True, True, True],
    ).head(25)

    out_cols = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability",
    ]
    q_risk[out_cols].to_csv(os.path.join(out_dir, "priority_queue.csv"), index=False)

    base_churn_rate = round(float(features_df["churned"].mean()), 4)

    urg_subs = q_urg[["subscriber_id", "churned"]].drop_duplicates()
    urg_distinct = int(len(urg_subs))
    urg_churn_rate = round(float(urg_subs["churned"].mean()), 4)

    risk_subs = q_risk[["subscriber_id", "churned"]].drop_duplicates()
    risk_distinct = int(len(risk_subs))
    risk_churn_rate = round(float(risk_subs["churned"].mean()), 4)

    risk_aware_lift = round(risk_churn_rate / base_churn_rate, 2)
    urg_low_band = int((q_urg["risk_band"] == "Low").sum())

    eval_summary = {
        "base_churn_rate": base_churn_rate,
        "urgency_only_distinct_subscribers": urg_distinct,
        "urgency_only_churn_rate": urg_churn_rate,
        "risk_aware_distinct_subscribers": risk_distinct,
        "risk_aware_churn_rate": risk_churn_rate,
        "risk_aware_lift": risk_aware_lift,
        "urgency_only_low_band_tickets": urg_low_band,
    }
    with open(os.path.join(out_dir, "queue_evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)


if __name__ == "__main__":
    main()
