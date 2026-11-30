import sqlite3
import pandas as pd

conn = sqlite3.connect("data/tataplay.db")

print("="*60)
print("Q1")
print("="*60)

q1 = pd.read_sql("""
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr),2) AS avg_revenue,
    COUNT(DISTINCT s.subscriber_id) AS subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id=s.subscriber_id
INNER JOIN plans p
    ON s.plan_id=p.plan_id
WHERE r.status='success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC
""", conn)

print(q1)

print("\n")

print("="*60)
print("Q2")
print("="*60)

q2 = pd.read_sql("""
SELECT COUNT(*) AS never_successful
FROM subscribers s
LEFT JOIN (
    SELECT DISTINCT subscriber_id
    FROM recharges
    WHERE status='success'
) r
ON s.subscriber_id=r.subscriber_id
WHERE r.subscriber_id IS NULL
""", conn)

print(q2)

conn.close()