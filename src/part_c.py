import pandas as pd

import os

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

subs = pd.read_csv(
    "../data/clean/subscribers.csv"
)

X = subs[
    [
        "tenure_months",
        "hours_watched_per_week",
        "monthly_recharge_inr"
    ]
]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    print(
        k,
        round(kmeans.inertia_, 1),
        round(
            silhouette_score(
                X_scaled,
                labels
            ),
            3
        )
    )
kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

subs["segment_id"] = kmeans.fit_predict(X_scaled)

print(
    subs["segment_id"]
    .value_counts()
    .sort_index()
)
kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

subs["segment_id"] = kmeans.fit_predict(X_scaled)
print(
    subs.groupby("segment_id")[[
        "tenure_months",
        "hours_watched_per_week",
        "monthly_recharge_inr",
        "churned"
    ]]
    .mean()
    .round(2)
)

segment_names = {
    0: "Budget Users",
    1: "Family Viewers",
    2: "Premium Customers",
    3: "At-Risk New Subscribers"
}
subs["segment_name"] = subs["segment_id"].map(segment_names)



os.makedirs("../outputs", exist_ok=True)

subs[[
    "subscriber_id",
    "segment_id",
    "segment_name"
]].to_csv(
    "../outputs/segments.csv",
    index=False
)

print(
    subs["segment_name"].value_counts()
)
import numpy as np

new_subscriber = pd.DataFrame({
    "tenure_months": [4],
    "hours_watched_per_week": [15],
    "monthly_recharge_inr": [520]
})

new_scaled = scaler.transform(new_subscriber)

distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

print("\nDistances:")
print(distances)

nearest = np.argmin(distances)

print("Nearest Segment:", nearest)

print(
    "KMeans Predict:",
    kmeans.predict(new_scaled)[0]
)