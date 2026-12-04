import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parents[2])
)
sys.path.append(
    str(Path(__file__).resolve().parents[1])
)

import sqlite3
import pandas as pd
import joblib
import numpy as np
from pydantic import BaseModel
from typing import Literal
from features import build_features
priority = pd.read_csv(
    "../../outputs/retention_priority.csv"
)

segments = pd.read_csv(
    "../../outputs/segments.csv"
)

print(len(priority))
print(priority.head())
conn = sqlite3.connect(
    "../../data/tataplay.db"
)

query = """
SELECT
    subscriber_id,
    tenure_months
FROM subscribers
LIMIT 5
"""

df = pd.read_sql_query(
    query,
    conn
)

print(df)
subscriber_id = priority.iloc[0]["subscriber_id"]

query = f"""
SELECT
    subscriber_id,
    tenure_months
FROM subscribers
WHERE subscriber_id = '{subscriber_id}'
"""

subscriber = pd.read_sql_query(
    query,
    conn
)

print(subscriber)
query = f"""
SELECT
    SUM(
        CASE
            WHEN status = 'success'
            THEN 1
            ELSE 0
        END
    ) AS n_success_6m,

    SUM(
        CASE
            WHEN status = 'failed'
            THEN 1
            ELSE 0
        END
    ) AS n_failed_6m

FROM recharges

WHERE subscriber_id = '{subscriber_id}'
"""
recharge_stats = pd.read_sql_query(
    query,
    conn
)

print(recharge_stats)
from pydantic import BaseModel
from typing import Literal


class RetentionBrief(BaseModel):
    subscriber_id: str

    risk_band: Literal[
        "High",
        "Medium",
        "Low"
    ]

    recommended_action: str

    policy_source: str
def risk_band(prob):

    if prob >= 0.40:
        return "High"

    if prob >= 0.20:
        return "Medium"

    return "Low"
print(
    risk_band(
        priority.iloc[0]["churn_probability"]
    )
)
class RetentionBrief(BaseModel):
    subscriber_id: str

    risk_band: Literal[
        "High",
        "Medium",
        "Low"
    ]

    recommended_action: str

    policy_source: str
def recommend_action(
    risk_band,
    tenure_months,
    failed_recharges
):

    if risk_band == "High":

        if failed_recharges >= 3:

            return (
                "Offer an auto-renew setup call "
                "and a 7 day grace extension"
            )

        if tenure_months >= 12:

            return (
                "Offer a loyalty discount "
                "of 15 percent"
            )

        return (
            "Offer a free add-on pack "
            "for 2 months"
        )

    return "No retention offer applies"
print(
    recommend_action(
        "High",
        6,
        2
    )
)

print(
    recommend_action(
        "High",
        18,
        1
    )
)

print(
    recommend_action(
        "High",
        6,
        4
    )
)

print(
    recommend_action(
        "Medium",
        10,
        0
    )
)
brief = RetentionBrief(
    subscriber_id="TP00532",
    risk_band="High",
    recommended_action=
        recommend_action(
            "High",
            6,
            2
        ),
    policy_source=
        "retention_offers_policy.txt"
)

print(brief)
import json

briefs = []

for _, row in priority.iterrows():

    band = risk_band(
        row["churn_probability"]
    )

    subscriber_id = row["subscriber_id"]

    tenure_query = f"""
    SELECT tenure_months
    FROM subscribers
    WHERE subscriber_id = '{subscriber_id}'
    """

    tenure_df = pd.read_sql_query(
        tenure_query,
        conn
    )

    tenure_months = int(
        tenure_df.iloc[0]["tenure_months"]
    )

    recharge_query = f"""
    SELECT
        SUM(
            CASE
                WHEN status='failed'
                THEN 1
                ELSE 0
            END
        ) AS n_failed_6m
    FROM recharges
    WHERE subscriber_id='{subscriber_id}'
    """

    recharge_df = pd.read_sql_query(
        recharge_query,
        conn
    )

    failed = int(
        recharge_df.iloc[0]["n_failed_6m"] or 0
    )

    brief = RetentionBrief(
        subscriber_id=subscriber_id,
        risk_band=band,
        recommended_action=
            recommend_action(
                band,
                tenure_months,
                failed
            ),
        policy_source=
            "retention_offers_policy.txt"
    )

    briefs.append(
        brief.model_dump()
    )

with open(
    "../../outputs/retention_briefs.jsonl",
    "w",
    encoding="utf-8"
) as f:

    for brief in briefs:

        f.write(
            json.dumps(brief)
            + "\n"
        )

print(
    "Retention briefs:",
    len(briefs)
)