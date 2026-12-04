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

# Reproduce

Create a virtual environment:

```bash
python -m venv .venv
```

Activate:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run Parts A–D sequentially.

Outputs will be generated in:

```text
outputs/
```

# Part A – Data Foundation: Audit, Clean, Store and Query

## Overview

Part A establishes the foundation for the entire project. Raw subscriber and recharge exports contained duplicates, inconsistent spellings, invalid values and formatting issues. Data cleaning was performed in pandas before loading the cleaned tables into SQLite.

**Important:** No missing values were imputed during Part A. Missing-value treatment was intentionally deferred to the Part B machine-learning pipeline to prevent data leakage from validation or test rows.

---

## 1. Environment Setup

A virtual environment was created and all required packages were installed.

Generated files:

```text
requirements.txt
.gitignore
```

The `.gitignore` file includes:

```text
.env
.venv/
__pycache__/
```

The supplied files were committed without modification.

---

## 2. Raw Data Audit

### Subscribers Table

| Metric | Value |
|----------|------:|
| Rows | 2415 |
| Exact Duplicate Rows | 15 |
| Distinct subscriber_id | 2400 |
| Missing age | 99 |
| Invalid age (<10 or >100) | 6 |
| Missing payment_mode | 116 |
| Distinct raw city spellings | 22 |
| Distinct raw auto_renew spellings | 6 |
| Missing next_cycle_recharge_inr | 516 |

### Recharges Table

| Metric | Value |
|----------|------:|
| Rows | 13055 |
| Exact Duplicate Rows | 60 |
| Distinct recharge_id | 12995 |
| Non-numeric amount_inr values | 366 |
| Distinct raw status spellings | 6 |
| Subscriber IDs not found in subscribers table | 10 |

---

## 3. Subscriber Cleaning

### Rules Applied

1. Removed exact duplicate rows.
2. Standardized city names.
3. Standardized auto_renew values.
4. Converted invalid age values outside 10–100 to missing values.
5. Missing values were preserved and not imputed.

### City Standardization

```text
Bangalore  → Bengaluru
Bombay     → Mumbai
Madras     → Chennai
Calcutta   → Kolkata
New Delhi  → Delhi
Hyd        → Hyderabad
```

### Auto Renew Standardization

```text
Yes
No
```

### Final City Distribution

| City | Subscribers |
|---------|----------:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

### Final Data Quality

| Metric | Value |
|----------|------:|
| Rows after duplicate removal | 2400 |
| Missing age | 104 |
| Missing payment_mode | 114 |
| Churned subscribers | 514 |
| Churn rate | 21.42% |

### Final Auto Renew Distribution

| Auto Renew | Count |
|------------|------:|
| No | 1355 |
| Yes | 1045 |

---

## 4. Recharge Cleaning

### Rules Applied

1. Removed exact duplicate rows.
2. Removed rows referencing subscribers not present in the subscribers table.
3. Converted all status values to lowercase.
4. Converted amount_inr to numeric values.
5. Rebuilt invalid amount values using the subscriber's monthly recharge amount.
6. Parsed recharge_date into date format.
7. Missing values were not imputed.

### Changes Performed

| Cleaning Action | Count |
|-----------------|------:|
| Duplicate rows removed | 60 |
| Invalid subscribers removed | 10 |
| Amounts rebuilt | 364 |

### Final Recharge Status Distribution

| Status | Count |
|---------|------:|
| success | 11442 |
| failed | 1422 |
| pending | 121 |

### Revenue Check

Total successful recharge amount:

```text
₹6,457,573
```

### Final Row Count

```text
12,985 rows
```

---

## 5. Clean Data Outputs

Generated files:

```text
data/clean/subscribers.csv
data/clean/recharges.csv
data/clean/plans.csv
```

The plans table was copied unchanged.

---

## 6. SQLite Database

The cleaned tables were written to:

```text
data/tataplay.db
```

using:

```python
sqlite3
DataFrame.to_sql()
```

Tables created:

```text
subscribers
recharges
plans
```

---

## 7. SQL Query Results

### Q1 – Revenue by Plan

Successful recharge revenue was aggregated by plan.

| Plan | Total Revenue | Avg Revenue | Subscribers |
|--------|--------:|--------:|--------:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

### Validation

One plan result was independently verified using a pandas `groupby()` operation.

### Key Insight

Premium generated the highest revenue while Premium Plus generated the highest average revenue per subscriber.

---

### Q2 – Subscribers Who Never Successfully Recharged

Result:

```text
76 subscribers
```

Additional finding:

```text
68 of the 76 subscribers
had tenure_months = 0
```

### Why INNER JOIN Fails

An INNER JOIN returns only subscribers that have at least one matching successful recharge.

Therefore subscribers with no successful recharge disappear from the result and cannot be identified.

---

### Q3 – Ranking Within a City

Window functions used:

```sql
RANK()
DENSE_RANK()
ROW_NUMBER()
```

### Subscribers With Rank = 1

| City | Rank 1 Subscribers |
|--------|------:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

### Kolkata Example

| Subscriber | Total Recharge | Rank | Dense Rank | Row Number |
|------------|---------------:|------:|-----------:|-----------:|
| TP00074 | 6876 | 1 | 1 | 1 |
| TP00917 | 6876 | 1 | 1 | 2 |
| TP00143 | 6582 | 3 | 2 | 3 |
| TP01355 | 6582 | 3 | 2 | 4 |

### Which Ranking Function Should Be Used?

For identifying top spenders, `RANK()` should be used because it preserves ties. `ROW_NUMBER()` would incorrectly force a unique winner, while `DENSE_RANK()` changes the rank numbering after ties.

---

### Q4 – Running Revenue Total

Subscriber:

```text
TP00010
```

Result:

| Recharge ID | Amount | Running Total |
|-------------|-------:|-------------:|
| R000053 | 498 | 498 |
| R000055 | 498 | 996 |
| R000056 | 498 | 1494 |
| R000057 | 498 | 1992 |
| R000058 | 498 | 2490 |

Final running total:

```text
₹2,490
```

Window function used:

```sql
SUM(amount_inr)
OVER (
  ORDER BY recharge_date,
           recharge_id
)
```

---

## Part A Deliverables

Generated:

```text
data/clean/subscribers.csv
data/clean/recharges.csv
data/clean/plans.csv
data/tataplay.db
sql/queries.sql
```

### Part A Validation

```text
✓ Raw tables audited
✓ Data cleaned
✓ Missing values preserved
✓ SQLite database created
✓ Four SQL queries implemented
✓ Query results matched reference values
✓ Clean CSV files generated
```

# Part B – Churn Prediction You Can Trust

## 1. Problem Framing

The objective of this project is to predict which subscribers are likely to churn in April 2026 so that proactive retention actions can be taken before cancellation occurs.

| Question | Answer |
|-----------|----------|
| What decision does the prediction support? | Identify subscribers likely to churn in April 2026 and prioritize them for retention action. |
| Who uses the prediction? | Tata Play Retention Team. |
| What action do they take? | Contact high-risk subscribers and provide retention offers to reduce churn. |
| What is the target column? | `churned` |
| What type of prediction is it? | Binary Classification (0 = Stay, 1 = Churn). |
| What does a wrong prediction cost? | Missing a churner costs ₹1,200. Offering a retention deal unnecessarily costs ₹300. |

### Class Balance

| Metric | Value |
|----------|-------:|
| Total Subscribers | 2400 |
| Churners | 514 |
| Non-Churners | 1886 |
| Churn Rate | 21.42% |

---

## 2. Feature Engineering and Data Splits

### Recharge Features

The following recharge-based features were computed as of **2026-03-31**:

- `n_success_6m`
- `n_failed_6m`
- `recency_days`

Subscribers without recharge records were assigned:

```text
n_success_6m = 0
n_failed_6m = 0
```

The `recency_days` feature was missing for:

```text
76 subscribers
```

### Numeric Features

```text
tenure_months
age
add_on_count
monthly_recharge_inr
hours_watched_per_week
hd_hours_per_week
sports_hours_per_week
channels_watched
support_calls_90d
n_success_6m
n_failed_6m
recency_days
```

### Categorical Features

```text
city
plan_id
payment_mode
auto_renew
```

### Train / Validation / Test Split

Stratified sampling was used.

| Dataset | Rows | Churners |
|----------|------:|---------:|
| Train | 1440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

### Purpose of Each Dataset

- Training Set: used to fit models.
- Validation Set: used for model comparison, hyperparameter tuning, and threshold selection.
- Test Set: used only once for final evaluation.

The test set was never used during preprocessing, model tuning, feature selection, or threshold optimization.

---

## 3. Leakage Investigation

### Columns Not Available at Prediction Time

The data dictionary identified the following leakage columns:

```text
closure_request_logged
next_cycle_recharge_inr
```

These columns were excluded from all production models.

### Leakage Experiment

| Model Version | Accuracy | Churn F1 |
|--------------|---------:|---------:|
| With Leakage | 0.983 | 0.961 |
| Without Leakage | ~0.82 | ~0.51 |

### Why the Leaky Model Cannot Be Deployed

The leakage variables contain information that becomes available only after churn-related events occur. Although they produce extremely high validation scores, those scores cannot be reproduced in production because the same information is unavailable when predictions must be generated.

---

## 4. Preprocessing Without Leakage

A single `ColumnTransformer` was used.

### Numeric Pipeline

```python
SimpleImputer(strategy="median")
StandardScaler()
```

### Categorical Pipeline

```python
SimpleImputer(strategy="most_frequent")
OneHotEncoder(handle_unknown="ignore")
```

### Learned Statistics

| Statistic | Value |
|----------|------:|
| Output Features | 31 |
| Learned Median Age | 38.0 |
| Scaler Mean Tenure (Train Only) | 22.65 |
| Full Dataset Mean Tenure | 22.46 |

The training-only mean differs slightly from the full-dataset mean because preprocessing was fitted only on training rows.

### Missing Values

After preprocessing:

```text
No missing values remained.
```

---

## 5. Baseline, Simple Models and Overfitting

### Majority-Class Baseline

| Metric | Value |
|----------|------:|
| Accuracy | 0.785 |
| Churn F1 | 0.000 |

### Logistic Regression

| Metric | Value |
|----------|------:|
| Accuracy | 0.833 |
| Precision | 0.646 |
| Recall | 0.495 |
| F1 | 0.560 |

### Tree-Based Models

| Model | Training Accuracy | Validation F1 |
|--------|------:|------:|
| Decision Tree | 1.000 | ~0.46 |
| Random Forest | 1.000 | ~0.51 |

### Overfitting Discussion

As tree depth increased, training accuracy continued to improve while validation F1 eventually declined. This widening gap demonstrates overfitting, where the model memorizes training examples rather than learning patterns that generalize to unseen subscribers.

---

## 6. Hyperparameter Tuning

### Cross Validation

```python
StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
```

### Logistic Regression Grid

```text
C = {0.01, 0.1, 1, 10, 100}
```

### Random Forest Grid

```text
n_estimators = {50,100,150}
max_depth = {3,4,5,6,8}
max_features = {3,4,5}
```

### Grid Search Size

| Metric | Value |
|----------|------:|
| Parameter Combinations | 45 |
| Total Model Fits | 225 |

### Best Logistic Regression

```text
Best C = 100
Cross-Validated F1 = 0.507
Standard Deviation = 0.035
```

### Best Random Forest

```text
Best max_depth = 8
Best max_features = 5
Best n_estimators = 100

Cross-Validated F1 = 0.434
Standard Deviation = 0.060
```

### Consistency Analysis

Logistic Regression produced a lower standard deviation across folds, indicating more stable performance. Lower variation improves confidence that the model will behave similarly on future data.

---

## 7. Threshold Optimization

### Cost Function

```text
Cost =
1200 × False Negatives
+
300 × False Positives
```

### Reference Policies

| Policy | Cost |
|----------|------:|
| Take No Action | ₹123,600 |
| Offer Retention To Everyone | ₹113,100 |

### Validation Cost Results

| Model | Threshold | Validation Cost |
|----------|---------:|---------------:|
| Logistic Regression | 0.20 | ₹56,400 |
| Random Forest | 0.30 | ₹51,900 |

### Model Selection

The final model was selected using validation-set business cost instead of test-set performance.

Logistic Regression was chosen because it provides strong recall while remaining easier for the retention team to understand and explain. The model identifies most churners while maintaining acceptable precision and business cost.

---

## 8. Final Test Evaluation

### Logistic Regression Results

| Metric | Value |
|----------|------:|
| True Negatives | 275 |
| False Positives | 102 |
| False Negatives | 17 |
| True Positives | 86 |
| Precision | 0.457 |
| Recall | 0.835 |
| F1 Score | 0.591 |
| Total Cost | ₹51,000 |

### Business Requirement Check

| Requirement | Result |
|-----------|----------|
| Recall ≥ 0.55 | ✅ |
| F1 ≥ 0.50 | ✅ |
| Cost ≤ ₹74,160 | ✅ |

The selected model reduced expected cost substantially compared with both benchmark policies while maintaining strong recall for identifying churners.

---

## 9. Model Interpretation

### Random Forest Feature Importance

Most Important Features:

```text
support_calls_90d
recency_days
tenure_months
n_failed_6m
monthly_recharge_inr
```

### Business Interpretation

| Feature | Interpretation |
|----------|----------|
| support_calls_90d | More support interactions indicate higher dissatisfaction and churn risk. |
| recency_days | Subscribers who have not recharged recently are more likely to churn. |
| tenure_months | Long-term subscribers are less likely to churn. |

### Logistic Regression Coefficients

| Feature | Direction | Business Interpretation |
|----------|----------|----------|
| support_calls_90d | Positive | More support issues increase churn likelihood. |
| tenure_months | Negative | Longer customer relationships reduce churn risk. |
| n_failed_6m | Positive | Recharge failures increase churn risk. |

---

## 10. Model Persistence and Scoring

### Saved Model

```text
outputs/churn_model.joblib
```

The saved model was reloaded using `joblib.load()` and reproduced the original predictions exactly.

### Test Scoring File

Generated:

```text
outputs/test_scores.csv
```

Columns:

```text
subscriber_id
churn_probability
churned
```

### Leakage Prevention Summary

Workflow followed:

```text
Train Set
    ↓
Fit Preprocessing
    ↓
Cross Validation
    ↓
Validation Threshold Search
    ↓
Model Selection
    ↓
Final Test Evaluation
```

At no stage did the imputer, scaler, encoder, model tuning process or threshold optimization access the test set.


# Part C – Segments, Spend Model and Revenue at Risk

## 1. Customer Segmentation with K-Means

Customer segmentation was performed using the following features:

```text
tenure_months
hours_watched_per_week
monthly_recharge_inr
```

All features were standardized using:

```python
StandardScaler()
```

### K-Means Comparison

| K | Inertia | Silhouette Score |
|---|---------:|----------------:|
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

### Selection of K

The elbow in the inertia curve occurs near K=4. While K=2 achieves the highest silhouette score, it produces segments that are too broad for practical business action. K=4 provides a good balance between cluster separation, business interpretability and actionable customer groups.

Final choice:

```text
K = 4
```

### Why Inertia Always Falls as K Increases

Increasing the number of clusters gives each cluster fewer points to represent, reducing within-cluster distance and therefore lowering inertia.

### Why K=2 Has the Highest Silhouette Score

A small number of clusters often creates well-separated groups. However, high separation alone does not guarantee useful business segments.

### Why Neither Metric Alone Determines K

Inertia always decreases as K increases and silhouette score focuses only on geometric separation. Business usefulness and interpretability must also be considered.

---

## 2. Segment Profiling and Customer Assignment

### Segment Profiles

| Segment | Business Name | Size | Mean Tenure | Mean Hours | Mean Recharge | Churn Rate |
|----------|-----------|------:|------------:|-----------:|--------------:|-----------:|
| 0 | Budget Loyalists | 593 | 23.58 | 7.08 | 301.33 | 0.22 |
| 1 | Family Viewers | 543 | 34.16 | 22.24 | 559.73 | 0.13 |
| 2 | Premium Subscribers | 480 | 34.20 | 33.64 | 942.32 | 0.11 |
| 3 | At-Risk Newcomers | 784 | 6.32 | 14.85 | 513.51 | 0.33 |

### Recommended Business Actions

| Segment | Action |
|----------|----------|
| Budget Loyalists | Promote affordable add-on packs and recharge bundles. |
| Family Viewers | Promote family-focused content packs and loyalty programs. |
| Premium Subscribers | Focus on premium upsell and concierge support. |
| At-Risk Newcomers | Prioritize retention campaigns and onboarding assistance. |

### Segment Interpretation

- Premium Subscribers have the highest average monthly recharge.
- At-Risk Newcomers have the highest churn rate.
- Cluster IDs are arbitrary labels and do not imply any ranking.

### New Subscriber Assignment

New Subscriber:

```text
tenure_months = 4
hours_watched_per_week = 15
monthly_recharge_inr = 520
```

The subscriber was scaled using the fitted scaler and Euclidean distance was calculated to every centroid.

Result:

```text
Nearest Segment = At-Risk Newcomers
Distance ≈ 0.15
Next Nearest Distance ≈ 1.7
```

The manually calculated nearest centroid matched:

```python
kmeans.predict()
```

### Generated File

```text
outputs/segments.csv
```

Columns:

```text
subscriber_id
segment_id
segment_name
```

Rows:

```text
2,400
```

---

## 3. Collinearity and Spend Prediction

### Correlation Analysis

Variables Examined:

```text
hours_watched_per_week
hd_hours_per_week
sports_hours_per_week
channels_watched
```

### Highly Correlated Pairs

| Variable Pair | Correlation |
|--------------|------------:|
| hours_watched_per_week ↔ hd_hours_per_week | 0.979 |
| hours_watched_per_week ↔ sports_hours_per_week | 0.947 |
| hours_watched_per_week ↔ channels_watched | 0.938 |
| hd_hours_per_week ↔ sports_hours_per_week | 0.927 |
| hd_hours_per_week ↔ channels_watched | 0.921 |

The pair:

```text
sports_hours_per_week ↔ channels_watched
```

had correlation:

```text
0.891
```

which is below the 0.90 reporting threshold.

---

### Spend Prediction Setup

Target:

```text
next_cycle_recharge_inr
```

Training Subscribers:

```text
churned = 0 only
```

Train/Test Split:

```text
1508 train
378 test
```

Features:

```text
monthly_recharge_inr
tenure_months
hours_watched_per_week
hd_hours_per_week
sports_hours_per_week
channels_watched
support_calls_90d
```

Pipeline:

```python
StandardScaler()
→ Regression Model
```

---

### Linear Regression

| Metric | Value |
|----------|-------:|
| Test R² | 0.993 |
| MAE | 20.16 |
| RMSE | 24.70 |

### Ridge Regression

Best alpha:

```text
0.01
```

| Metric | Value |
|----------|-------:|
| Test R² | 0.993 |
| MAE | 20.16 |
| RMSE | 24.70 |

### Lasso Regression

Best alpha:

```text
0.10
```

| Metric | Value |
|----------|-------:|
| Test R² | 0.993 |
| MAE | 20.16 |
| RMSE | 24.70 |

---

### Lasso Feature Selection

Lasso reduced the following coefficients exactly to zero:

```text
tenure_months
hours_watched_per_week
channels_watched
```

### Interpretation

When multiple features provide similar information, Lasso prefers one representative feature and eliminates the others. This improves model simplicity and reduces redundancy.

---

### Stability Experiment

Coefficient Examined:

```text
hours_watched_per_week
```

Coefficient Standard Deviation across 5 subsamples:

| Model | Std Dev |
|----------|---------:|
| Linear Regression | 1.95 |
| Ridge (alpha=30) | 0.90 |

### Interpretation

Ridge regularization produces more stable coefficients when predictors are highly correlated. Therefore individual coefficient estimates become more trustworthy.

---

## 4. Revenue at Risk

For every subscriber in the Part B test set:

```text
predicted_next_recharge_inr
```

was generated using the best Ridge model.

Revenue at Risk was calculated as:

```text
revenue_at_risk_inr =
churn_probability × predicted_next_recharge_inr
```

The top 15 subscribers with the highest revenue at risk were written to:

```text
outputs/retention_priority.csv
```

Columns:

```text
subscriber_id
churn_probability
predicted_next_recharge_inr
revenue_at_risk_inr
segment_name
churned
```

### Results

```text
Priority List Size = 15 subscribers
```

```text
12 of the top 15 subscribers actually churned
```

This exceeds the requirement of at least:

```text
9 churners out of 15
```

### Important Note

This list was built using test-set subscribers whose outcomes are already known. It demonstrates the methodology for combining churn risk and expected revenue but should not be interpreted as a forward-looking production forecast.

---

## Part C Deliverables

Generated Files:

```text
outputs/segments.csv
outputs/retention_priority.csv
```

Acceptance Criteria Achieved:

```text
✓ K-Means segmentation completed
✓ Segment profiles created
✓ New-subscriber assignment verified manually
✓ Correlation analysis reported
✓ Linear, Ridge and Lasso models compared
✓ Lasso feature elimination reported
✓ Stability experiment completed
✓ Revenue-at-risk prioritization completed
✓ segments.csv generated
✓ retention_priority.csv generated
```
# Part D – Support Copilot: Prompts, Validation, Retrieval and Retention Briefs

## Task 1 – Reliable LLM Client

### Features Implemented

The `call_llm()` function:

- Builds Authorization and Content-Type headers.
- Builds the required payload using model `openai/gpt-4o-mini`.
- Uses `mock_llm.post()` by default.
- Supports switching to a live endpoint using:

```text
LLM_MODE=live
```
The code supports switching from mock_llm to a real endpoint through environment configuration. No API key is stored in the repository.

- Retries only on HTTP 429.
- Uses exponential backoff:

```text
0.05 × 2^n
```

- Raises errors for:

```text
400
401
404
```

- Detects:

```text
finish_reason = "length"
```

### API Demonstrations

| Test | Result |
|--------|--------|
| Missing Authorization Header | 401 |
| Wrong URL | 404 |
| max_tokens=3 | finish_reason="length" |

### Memory Demonstration

Without previous conversation:

```text
What is my name?

→ I do not know your name.
```

With conversation history included:

```text
My name is Asha.

What is my name?

→ Your name is Asha.
```

### Rate Limit Recovery

```text
30 successful requests
33 total API calls
3 rate-limited calls recovered
```

---

## Task 2 – Prompt Design and Few-Shot Classification

### Dataset

```text
150 total tickets
4 unreadable tickets ("...")
146 readable tickets
```

### Weak Prompt

System Prompt:

```text
TICKET CLASSIFIER. Classify the ticket.
```

Results:

```text
0 valid labels out of 146
```

### Strong Zero-Shot Prompt

Results:

```text
Valid labels: 146 / 146

Correct: 123

Accuracy: 84.25%
```

### Few-Shot Prompt

13 examples from:

```text
few_shot_examples.csv
```

were embedded into the prompt.

Results:

```text
Valid labels: 146 / 146

Correct: 142

Accuracy: 97.26%
```

### Remaining Errors

The remaining four errors have a common pattern:

```text
Each ticket expresses two separate intents.
```

The classifier must output a single category and therefore cannot perfectly represent both intents.

### Future Improvement

A multi-label classification system could assign more than one category to a ticket and reduce these remaining errors.

### Chain-of-Thought Discussion

Chain-of-thought prompting is useful when a task requires multi-step reasoning, planning or explanation generation.

Ticket classification is a simple label selection task and therefore additional reasoning would increase token usage without improving performance significantly.

### Generated File

```text
outputs/ticket_classification.csv
```

---

## Task 3 – Structured Extraction with Pydantic

### Pydantic Validation Examples

Pydantic automatically converted:

```python
urgency="3"
```

into:

```python
urgency=3
```

Validation failures:

```python
urgency=9
```

raised:

```text
ValidationError
Field: urgency
Type: less_than_equal
```

and:

```python
category="refund"
```

raised:

```text
ValidationError
Field: category
Type: literal_error
```

### Extraction Pipeline

The extraction chain consisted of:

```text
Prompt
→ call_llm()
→ PydanticOutputParser
```

### Retry Strategy

When parsing failed:

1. Validation error appended.
2. Model asked to correct itself.
3. Up to 2 retries allowed.
4. Persistent failures recorded as:

```text
manual_review
```

### Extraction Results

| Outcome | Count |
|----------|------:|
| Valid First Attempt | 118 |
| Valid After Retry | 28 |
| Manual Review | 4 |

### First Attempt Failure Types

```text
Not valid JSON
Schema violations
Unreadable tickets
```

### Production Handling

Tickets marked as:

```text
manual_review
```

would be routed to a human support agent.

### Generated File

```text
outputs/ticket_extractions.jsonl
```

---

## Task 4 – Retrieval-Augmented Policy Assistant

Used ONNXMiniLM_L6_V2 embeddings instead of SentenceTransformerEmbeddingFunction.

### Chunking

Chunk configuration:

```text
size = 400
overlap = 60
```

### Chunk Counts

| Policy File | Chunks |
|-------------|--------:|
| cancellation_policy.txt | 2 |
| plan_change_policy.txt | 3 |
| recharge_and_refund_policy.txt | 3 |
| retention_offers_policy.txt | 3 |
| technical_support_policy.txt | 2 |

Total:

```text
13 chunks
```

### Embeddings

Embedding Model:

```text
embedding_functions.ONNXMiniLM_L6_V2()
```

ChromaDB was configured with:

```text
cosine similarity
```

### Retrieval Evaluation

| Metric | Result |
|----------|---------|
| Top-3 Hits | 12 / 12 |
| Top-1 Hits | 12 / 12 |

### Similarity Ranges

Answerable Questions:

```text
0.334 – 0.637
```

Unanswerable Questions:

```text
0.069
-0.047
0.295
0.304
```

### Threshold Calibration

Selected Threshold:

```text
0.32
```

Margin between answerable and unanswerable ranges:

```text
≈ 0.03
```

### Grounded Responses

Results:

```text
12 / 12 answerable questions contained the expected fact.
```

```text
4 / 4 unanswerable questions returned:

"I don't have enough information to answer that."
```

### Ungrounded Responses

Without retrieval grounding:

```text
All questions received the same confident hallucinated answer.
```

### Why Semantic Retrieval Works Better

Embedding-based retrieval captures semantic meaning, allowing different wording to match the correct policy content.

Keyword search relies on exact vocabulary overlap and therefore misses semantically equivalent phrasing.

### Generated File

```text
outputs/rag_eval.csv
```

---

## Task 5 – Retention Copilot

### Inputs

The Retention Copilot combines:

```text
Part A SQLite database
Part B churn model
Part C segments
Part C retention priority list
```

### Risk Bands

Rules:

```text
High    ≥ 0.40
Medium  ≥ 0.20
Low     < 0.20
```

### Policy Rules

| Condition | Action |
|------------|----------|
| High risk and failed_recharges ≥ 3 | Auto-renew setup call + 7 day grace extension |
| High risk and tenure ≥ 12 months | Loyalty discount of 15 percent |
| High risk otherwise | Free add-on pack for 2 months |
| Medium or Low | No retention offer |

### Retention Brief Validation

All generated briefs passed:

```text
✓ JSON validation
✓ Pydantic validation
✓ subscriber_id consistency check
✓ risk_band consistency check
✓ valid policy source check
```

Every generated brief contained:

```text
policy_source = retention_offers_policy.txt
```

Example:

```json
{
  "subscriber_id": "TP00532",
  "risk_band": "High",
  "recommended_action": "Offer a free add-on pack for 2 months",
  "policy_source": "retention_offers_policy.txt"
}
```

### Retention Brief Results
High: 15

Free add-on pack: 6
Auto-renew setup call: 3
Loyalty discount: 6

Valid Briefs:

```text
15 / 15
```

### Risk Band Distribution

```text
High: 15
```

### Recommended Actions

| Action | Count |
|----------|------:|
| Free add-on pack for 2 months | 6 |
| Auto-renew setup call and 7 day grace extension | 3 |
| Loyalty discount of 15 percent | 6 |

### Policy Source

Every brief referenced:

```text
retention_offers_policy.txt
```

### Generated File

```text
outputs/retention_briefs.jsonl
```

---

## Part D Deliverables

Generated:

```text
outputs/ticket_classification.csv
outputs/ticket_extractions.jsonl
outputs/rag_eval.csv
outputs/retention_briefs.jsonl
```

---


# Project Outputs

outputs/churn_model.joblib

outputs/test_scores.csv

outputs/segments.csv

outputs/retention_priority.csv

outputs/ticket_extractions.jsonl

outputs/rag_eval.csv

outputs/retention_briefs.jsonl

outputs/ticket_classification.csv


# Limitations and Next Steps

1. This project uses synthetic data and may not fully represent real customer behaviour.

2. The churn model is trained on a single historical snapshot.

3. The mock LLM is deterministic and does not represent production-grade model variability.

4. The retrieval threshold margin is narrow (approximately 0.03) and could change with different embedding implementations.

5. The retention priority list was generated using test-set subscribers whose outcomes are already known and therefore demonstrates methodology rather than a forward-looking deployment process.

6. The policy knowledge base currently contains only five policy documents and could be expanded for broader coverage.
 
7. The current ticket classifier is single-label and struggles with multi-intent tickets.

