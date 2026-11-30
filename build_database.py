import sqlite3
import pandas as pd

subs = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

conn = sqlite3.connect("data/tataplay.db")

subs.to_sql(
    "subscribers",
    conn,
    if_exists="replace",
    index=False
)

recharges.to_sql(
    "recharges",
    conn,
    if_exists="replace",
    index=False
)

plans.to_sql(
    "plans",
    conn,
    if_exists="replace",
    index=False
)

conn.close()

print("Database created successfully")