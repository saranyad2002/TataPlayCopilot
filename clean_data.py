import pandas as pd
import os

os.makedirs("data/clean", exist_ok=True)

# -------------------------------
# SUBSCRIBERS
# -------------------------------

subs = pd.read_csv("data/raw/subscribers.csv")

# Remove exact duplicates
subs = subs.drop_duplicates()

# Standardize city names
city_map = {
    "madras": "Chennai",
    "chennai": "Chennai",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata"
}

subs["city"] = (
    subs["city"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map(city_map)
)

# Standardize auto_renew
subs["auto_renew"] = (
    subs["auto_renew"]
    .astype(str)
    .str.strip()
    .str.lower()
)

subs["auto_renew"] = subs["auto_renew"].replace({
    "y": "Yes",
    "yes": "Yes",
    "n": "No",
    "no": "No"
})

subs["auto_renew"] = subs["auto_renew"].replace({
    "Yes": "Yes",
    "No": "No"
})

# Convert age
subs["age"] = pd.to_numeric(subs["age"], errors="coerce")

subs.loc[
    (subs["age"] < 10) |
    (subs["age"] > 100),
    "age"
] = pd.NA

# Save
subs.to_csv(
    "data/clean/subscribers.csv",
    index=False
)

# -------------------------------
# PLANS
# -------------------------------

plans = pd.read_csv("data/raw/plans.csv")

plans.to_csv(
    "data/clean/plans.csv",
    index=False
)

print("Subscribers cleaned:", len(subs))
print("Plans copied")

# -------------------------------
# RECHARGES
# -------------------------------

recharges = pd.read_csv("data/raw/recharges.csv")

# Remove exact duplicates
before_dup = len(recharges)
recharges = recharges.drop_duplicates()
after_dup = len(recharges)

duplicates_removed = before_dup - after_dup

# Valid subscribers
valid_subscribers = set(subs["subscriber_id"])

before_orphans = len(recharges)

recharges = recharges[
    recharges["subscriber_id"].isin(valid_subscribers)
]

after_orphans = len(recharges)

orphan_rows_removed = before_orphans - after_orphans

# Lowercase status
recharges["status"] = (
    recharges["status"]
    .astype(str)
    .str.lower()
    .str.strip()
)

# Convert amount
monthly_lookup = (
    subs.set_index("subscriber_id")
    ["monthly_recharge_inr"]
    .to_dict()
)

rebuilt_count = 0

def fix_amount(row):
    global rebuilt_count

    value = str(row["amount_inr"])

    try:
        return float(value)
    except:
        rebuilt_count += 1
        return monthly_lookup[row["subscriber_id"]]

recharges["amount_inr"] = recharges.apply(
    fix_amount,
    axis=1
)

# Parse date
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"]
)

# Save
recharges.to_csv(
    "data/clean/recharges.csv",
    index=False
)

print("\nRECHARGE CLEANING")
print("Duplicates removed:", duplicates_removed)
print("Invalid subscriber rows removed:", orphan_rows_removed)
print("Amounts rebuilt:", rebuilt_count)
print("Rows remaining:", len(recharges))

# Validation numbers
print("\nStatus Counts")
print(recharges["status"].value_counts())

success_total = (
    recharges
    .query("status=='success'")
    ["amount_inr"]
    .sum()
)

print("\nSuccessful Recharge Total:")
print(round(success_total, 0))