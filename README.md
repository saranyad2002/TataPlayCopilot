# Tata Play Support & Retention Copilot

## Project Overview

This project builds an end-to-end customer support and retention copilot for Tata Play using:

- SQLite database and SQL analytics
- Churn prediction using machine learning
- Customer segmentation using clustering
- Revenue at risk estimation
- Prompt engineering and few-shot learning
- Pydantic structured extraction
- Retrieval-Augmented Generation (RAG)
- Retention brief generation
# Part A – Data Engineering and SQL

## Objective

The goal of Part A was to build a clean analytics database for Tata Play and answer key business questions using SQL.

## Data Preparation

The raw datasets were cleaned and standardized before loading into SQLite.

Generated files:

data/clean/subscribers.csv

data/clean/recharges.csv

data/clean/plans.csv

## SQLite Database

Database created:

data/tataplay.db

Tables:

- subscribers
- recharges
- plans
- tickets

## SQL Analytics

The following analyses were implemented in sql/queries.sql and executed through run_queries.py:

1. Active subscribers by plan
2. Revenue by plan
3. Average monthly recharge amount
4. Recharge success and failure analysis
5. Subscriber activity summaries

## Deliverables

Generated database:

data/tataplay.db

Generated SQL script:

sql/queries.sql

Generated query runner:

run_queries.py

Generated audit report:

audit_results.txt

# Part B – Churn Prediction

## Class Balance

Total Subscribers = 2400

Churners = 514

Non-Churners = 1886

Churn Rate = 21.42%

## Dataset Split

Train = 1440

Validation = 480

Test = 480

## Logistic Regression

Accuracy = 0.833

Precision = 0.646

Recall = 0.495

F1 = 0.560

## Final Test Results

TN = 275

FP = 102

FN = 17

TP = 86

Precision = 0.457

Recall = 0.835

F1 = 0.591

Cost = 51000
# Part C – Segmentation & Revenue Risk

## Segment Profiles

| Segment | Name |
|----------|----------|
| 0 | Budget Loyalists |
| 1 | Family Viewers |
| 2 | Premium Subscribers |
| 3 | At-Risk Newcomers |

## Segment Statistics

| Segment | Tenure | Hours Watched | Monthly Recharge | Churn |
|----------|----------|----------|----------|----------|
| 0 | 23.58 | 7.08 | 301.33 | 0.22 |
| 1 | 34.16 | 22.24 | 559.73 | 0.13 |
| 2 | 34.20 | 33.64 | 942.32 | 0.11 |
| 3 | 6.32 | 14.85 | 513.51 | 0.33 |

## Spend Prediction

R² = 0.993

MAE = 20.16

RMSE = 24.70
# Part D – Support Copilot

## Task 1 – LLM Client

Missing Authorization Header → 401

Incorrect URL → 404

finish_reason="length" successfully detected

Rate Limit Recovery:

30 successful requests

33 total API calls

## Task 2 – Ticket Classification

Weak Prompt:

0 valid labels

Strong Zero-Shot:

146 valid

123 correct

Accuracy = 84.25%

Few-Shot:

146 valid

142 correct

Accuracy = 97.26%

## Task 3 – Structured Extraction

Valid first attempt = 118

Valid after retry = 28

Manual review = 4

## Task 4 – RAG Assistant

Chunks created = 13

Top-3 Hits = 12 / 12

Top-1 Hits = 12 / 12

Threshold = 0.32

## Task 5 – Retention Copilot

Retention Briefs Generated = 15
# Project Outputs

outputs/churn_model.joblib

outputs/test_scores.csv

outputs/segments.csv

outputs/retention_priority.csv

outputs/ticket_extractions.jsonl

outputs/rag_eval.csv

outputs/retention_briefs.jsonl
# Limitations and Next Steps

1. This project uses synthetic data and may not fully represent real customer behaviour.

2. The churn model is trained on a single historical snapshot.

3. The mock LLM is deterministic and does not represent production-grade model variability.

4. The RAG threshold margin is small and could change slightly with different embedding implementations.

5. The retention priority list is based on model predictions and should be refreshed regularly in production.

6. The policy knowledge base currently contains only five policy documents.