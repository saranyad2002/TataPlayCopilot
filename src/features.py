import pandas as pd

SNAP_DATE = pd.Timestamp("2026-03-31")


def build_features(subscribers, recharges):

    success = (
        recharges[recharges["status"] == "success"]
        .groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    failed = (
        recharges[recharges["status"] == "failed"]
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    last_success = (
        recharges[recharges["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    recency = (
        SNAP_DATE - pd.to_datetime(last_success)
    ).dt.days

    recency.name = "recency_days"

    df = subscribers.merge(
        success,
        on="subscriber_id",
        how="left"
    )

    df = df.merge(
        failed,
        on="subscriber_id",
        how="left"
    )

    df = df.merge(
        recency,
        on="subscriber_id",
        how="left"
    )

    df["n_success_6m"] = df["n_success_6m"].fillna(0)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0)

    return df