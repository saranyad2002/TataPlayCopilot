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

print("="*60)
print("Q3")
print("="*60)

q3 = pd.read_sql("""
WITH totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_amount
    FROM subscribers s
    JOIN recharges r
      ON s.subscriber_id=r.subscriber_id
    WHERE r.status='success'
    GROUP BY s.subscriber_id,s.city
)

SELECT
    subscriber_id,
    city,
    total_amount,
    RANK() OVER(
        PARTITION BY city
        ORDER BY total_amount DESC
    ) AS rnk,

    DENSE_RANK() OVER(
        PARTITION BY city
        ORDER BY total_amount DESC
    ) AS dense_rnk,

    ROW_NUMBER() OVER(
        PARTITION BY city
        ORDER BY total_amount DESC,
                 subscriber_id
    ) AS row_num
FROM totals
""", conn)

print(q3)

print("="*60)
print("Q4")
print("="*60)

q4 = pd.read_sql("""
SELECT
    recharge_id,
    recharge_date,
    amount_inr,

    SUM(amount_inr) OVER(
        ORDER BY recharge_date,
                 recharge_id
    ) AS running_total

FROM recharges
WHERE subscriber_id='TP00010'
AND status='success'
ORDER BY recharge_date,recharge_id;
""", conn)

print(q4)



conn.close()