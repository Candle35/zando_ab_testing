# Zando Ghana — A/B Testing & Statistical Analysis

A full end-to-end A/B testing project analysing whether a redesigned product 
listing page increased purchase conversion rates for Zando Ghana, an online 
fashion and lifestyle retailer.

---

## Business Problem

Zando Ghana's UX team redesigned their product listing page with larger images, 
a Quick View panel, and a more prominent Buy Now button. Before rolling it out 
permanently, they needed data-driven evidence that the new design actually 
increased the number of customers completing a purchase — and that the result 
was not due to chance.

---

## Dataset

| Property | Details |
|---|---|
| Records | 4,000 sessions |
| Period | September 1–30, 2024 |
| Columns | 16 (session ID, user ID, date, device, group, purchase made, order value, pages visited, time on site, and more) |
| Groups | Control — 2,038 sessions (old page) / Treatment — 1,962 sessions (new page) |

---

## What I Did

### Phase 1 — Data Audit
Inspected the dataset for structure, data types, missing values, duplicates, 
and group balance before any cleaning or analysis.

### Phase 2 — Data Cleaning
Resolved all data quality issues found:
- Standardised inconsistent capitalisation in the `device` column
- Converted `date` from string to datetime format
- Filled missing values in `age_group` (120 rows) and `city` (80 rows) with 
  their respective mode values
- Converted `items_purchased` and `coupon_used` from float to integer
- Identified that nulls in `order_value_ghs`, `items_purchased`, and 
  `coupon_used` were correct by design — these fields are only populated when 
  a purchase is completed, so non-purchasing sessions are intentionally empty

### Phase 3 — Exploratory Data Analysis
Produced five visualisations with written business interpretations covering:
- Experiment group size balance
- Purchase conversion rate by group
- Distribution of time on site (revealing non-normal skew)
- Gender composition by group
- Conversion rate by device type

### Phase 4 — Statistical Testing
Ran two formal hypothesis tests at α = 0.05:

**Test 1 — Two-Proportion Z-Test (Purchase Conversion Rate)**
- Metric: `purchase_made` (binary 0/1)
- Used because: large samples with a binary outcome
- H₀: The conversion rate is the same on both pages
- H₁: The conversion rate differs between pages

**Test 2 — Mann-Whitney U Test (Time on Site)**
- Metric: `time_on_site_minutes` (continuous)
- Used because: Shapiro-Wilk confirmed non-normal distribution (p < 0.0001),
  making the T-Test inappropriate
- H₀: Time on site is the same across both groups
- H₁: Time on site differs between groups

### Phase 5 — Business Recommendation
Translated statistical results into a plain-language business recommendation 
with a financial impact estimate, segment-level insights, and identified 
limitations — delivered as a 12-slide stakeholder presentation.

---

## Key Findings

| Metric | Control | Treatment | Result |
|---|---|---|---|
| Purchase conversion rate | 4.37% | 5.86% | +34% relative lift (p = 0.032 ✓) |
| Median time on site | 7.88 min | 11.34 min | +44% (p < 0.0001 ✓) |
| Median pages visited | 6 pages | 9 pages | +50% (p < 0.0001 ✓) |
| Avg order value | GHS 332 | GHS 369 | +11% among purchasers |

**Estimated annual revenue lift: GHS 265,000** (based on experiment scale)

Mobile users (+43% conversion lift) and the 25–44 age group benefited most 
from the redesign.

---

## Recommendation

**Implement the new product listing page permanently.**

All three statistical tests returned significant results pointing in the same 
direction. The result is not a coincidence — it is statistically confirmed 
evidence that the redesign works.

---

## Visuals

### Conversion Rate by Group
![Conversion Rate](visuals/eda2_conversion_rate.png)

### Time on Site Distribution
![Time on Site](visuals/eda3_time_distribution.png)

### Conversion Rate by Device
![Device Breakdown](visuals/eda5device_conversion.png)

---

## Tools & Methods

| Category | Details |
|---|---|
| Language | Python 3 |
| Libraries | pandas, NumPy, SciPy, statsmodels, matplotlib, seaborn |
| Statistical tests | Two-Proportion Z-Test, Mann-Whitney U Test |
| Normality check | Shapiro-Wilk Test |
| Effect sizes | Cohen's h, rank-biserial correlation |
| Presentation | PowerPoint (pptxgenjs) |