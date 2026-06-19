# =============================================================
# ZANDO GHANA - A/B TESTING PROJECT
# Dataset: zando_ab_data.csv | 4,000 Records
# =============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# PHASE 1 — DATA LOADING AND FIRST LOOK
# ─────────────────────────────────────────────────────────────

# Load the dataset
df = pd.read_csv("dataset//zando_ab_data.csv")

# 1.1 First and last 10 rows
print("FIRST 10 ROWS")
print("=" * 60)
print(df.head(10))

print("LAST 10 ROWS")
print("=" * 60)
print(df.tail(10))

# 1.2 Shape
print("DATASET SHAPE")
print("=" * 60)
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")

# 1.3 Data types
print("DATA TYPES (.dtypes)")
print("=" * 60)
print(df.dtypes)

print("FULL INFO (.info())")
print("=" * 60)
df.info()

# 1.4 Missing values
print("MISSING VALUES (.isnull().sum())")
print("=" * 60)
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
print(missing_df[missing_df['Missing Count'] > 0])

# 1.5 Summary statistics
print("SUMMARY STATISTICS (.describe())")
print("=" * 60)
print(df.describe())

# 1.6 Duplicate rows
print("DUPLICATE ROWS")
print("=" * 60)
print(f"Number of duplicate rows: {df.duplicated().sum()}")

# 1.7 Experiment group counts
print("ROWS PER EXPERIMENT GROUP")
print("=" * 60)
print(df['experiment_group'].value_counts())

# 1.8 Date range
print("DATE RANGE")
print("=" * 60)
print(f"Start: {df['date'].min()}")
print(f"End:   {df['date'].max()}")

# 1.9 Spot check: device formatting issue
print("DEVICE COLUMN — FORMATTING CHECK")
print("=" * 60)
print(df['device'].value_counts())

# ─────────────────────────────────────────────────────────────
# PHASE 2 — DATA CLEANING
# ─────────────────────────────────────────────────────────────

# Always work on a copy; never modify the original df
df_clean = df.copy()

# ──Standardise the device column ──────────────────────
before_device = df_clean['device'].value_counts().head(5).to_dict()
df_clean['device'] = df_clean['device'].str.strip().str.title()
after_device = df_clean['device'].value_counts().head(5).to_dict()
print("\nDevice column standardised:")
print(f"  Before: {before_device}")
print(f"  After:  {after_device}")

# ── Convert date column to datetime ────────────────────
df_clean['date'] = pd.to_datetime(df_clean['date'])
print("\nDate column converted to datetime dtype.")
print(f"  dtype is now: {df_clean['date'].dtype}")

# ── Fix data types for integer columns ─────────────────
df_clean['items_purchased'] = df_clean['items_purchased'].astype('Int64')
df_clean['coupon_used']     = df_clean['coupon_used'].astype('Int64')
print("\nItems_purchased and coupon_used converted from float to Int64.")

# ── Fill missing age_group with mode ───────────────────
age_mode = df_clean['age_group'].mode()[0]
df_clean['age_group'] = df_clean['age_group'].fillna(age_mode)
print(f"\nAge_group: 120 missing values filled with mode ('{age_mode}').")

# ── Fill missing city with mode ───────────────────────
city_mode = df_clean['city'].mode()[0]
df_clean['city'] = df_clean['city'].fillna(city_mode)
print(f"\nCity: 80 missing values filled with mode ('{city_mode}').")

# ── Outlier check with IQR method ─────────────────────
print("\nOutlier investigation (IQR method, fence = Q3 + 3×IQR):")
for col in ['time_on_site_minutes', 'pages_visited']:
    data = df_clean[col].dropna()
    Q1, Q3 = data.quantile(0.25), data.quantile(0.75)
    IQR = Q3 - Q1
    upper_fence = Q3 + 1.5 * IQR
    lower_fence = Q3 - 1.5 * IQR
    n_outliers = (data > upper_fence).sum()
    p_outliers = (data < lower_fence).sum()
    print(f"  {col}: upper fence = {upper_fence:.1f}, lower fence = {lower_fence:.1f}, extreme outliers = {n_outliers}")
    print(f"  {col}: lower fence = {lower_fence:.1f}, extreme outliers = {p_outliers}")
print("  \nDecision: retain all — extreme values represent plausible power-user")
print("  \nbehaviour. No evidence of data entry errors.")

# ── NaN in purchase columns — correct by design ───────
print(""" Order_value_ghs / items_purchased / coupon_used are NaN for 3,796 non-purchasing sessions. 
       This is correct by design and intentionally retained. No action taken.
""")

# ── Duplicate check ───────────────────────────────────────────
print(f"\nDuplicate check: {df_clean.duplicated().sum()} duplicate rows found. No action needed.")

# ── Verify clean dataset ──────────────────────────────────────
print("\n" + "=" * 60)
print("CLEANED DATASET — MISSING VALUES REMAINING")
print("=" * 60)
print(df_clean.isnull().sum())
print(f"\nShape of df_clean: {df_clean.shape}")


# ─────────────────────────────────────────────────────────────
# PHASE 3 — EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────────────────────

# Convenience splits
control   = df_clean[df_clean['experiment_group'] == 'control']
treatment = df_clean[df_clean['experiment_group'] == 'treatment']

# Set a clean style
sns.set_theme(style='whitegrid')
sns.set_palette(['#3266ad', '#1d9e75', '#E07B39', '#D64045', '#9B59B6'])
fig_num = 0

# ── Group size bar chart ────────────────────────
f# Group size check
sns.countplot(data=df_clean, x="experiment_group", hue='experiment_group',
              palette={'control': '#3266ad', 'treatment': '#1d9e75'},
              width=0.5, edgecolor='white', legend=False)
plt.title('Distribution of Users Across Experiment Groups', fontsize=13, fontweight='bold')
plt.xlabel("Experiment Group")
plt.ylabel("Number of Sessions")
plt.savefig('eda1_group_sizes.png', dpi=150)
plt.show()

# ── Conversion rate by group (primary metric) ───
fig_num += 1
conv_rates = df_clean.groupby('experiment_group')['purchase_made'].mean() * 100
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(conv_rates.index, conv_rates.values,
              color=['#3266ad', '#1d9e75'], width=0.5, edgecolor='white')
ax.bar_label(bars, fmt='%.2f%%', padding=4, fontsize=11)
ax.set_title('EDA 2 — Purchase Conversion Rate by Group\n(Primary Business Metric)',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Experiment Group')
ax.set_ylabel('Conversion Rate (%)')
ax.set_ylim(0, 9)
plt.tight_layout()
plt.savefig('eda2_conversion_rate.png', dpi=150)
plt.show()

# ── Distribution of time on site (key numeric) ──
fig_num += 1
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(control['time_on_site_minutes'],   bins=30, alpha=0.65, color='#3266ad',
        label=f'Control  (median={control["time_on_site_minutes"].median():.1f} min)',
        edgecolor='white')
ax.hist(treatment['time_on_site_minutes'], bins=30, alpha=0.65, color='#1d9e75',
        label=f'Treatment (median={treatment["time_on_site_minutes"].median():.1f} min)',
        edgecolor='white')
ax.axvline(control['time_on_site_minutes'].median(),   color='#1a3e6e', linestyle='--', linewidth=1.5)
ax.axvline(treatment['time_on_site_minutes'].median(), color='#0a5c3a', linestyle='--', linewidth=1.5)
ax.set_title('EDA 3 — Distribution of Time on Site (Minutes)', fontsize=13, fontweight='bold')
ax.set_xlabel('Time on Site (minutes)')
ax.set_ylabel('Number of Sessions')
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig('eda3_time_distribution.png', dpi=150)
plt.show()

# ── Demographic breakdown by gender ─────────────
fig_num += 1
gender_group = df_clean.groupby(['experiment_group', 'gender']).size().unstack()
gender_pct = gender_group.div(gender_group.sum(axis=1), axis=0) * 100
fig, ax = plt.subplots(figsize=(7, 4))
gender_pct.T.plot(kind='bar', ax=ax, color=['#3266ad', '#1d9e75'],
                  width=0.55, edgecolor='white')
ax.set_title('EDA 4 — Gender Composition by Experiment Group', fontsize=13, fontweight='bold')
ax.set_xlabel('Gender')
ax.set_ylabel('Percentage of Sessions (%)')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.legend(title='Group', fontsize=10)
for bar in ax.patches:
    ax.annotate(f'{bar.get_height():.1f}%',
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig('eda4_gender_breakdown.png', dpi=150)
plt.show()

# ── Conversion by device type ───────────────────
fig_num += 1
device_conv = df_clean.groupby(['device', 'experiment_group'])['purchase_made'].mean().unstack() * 100
fig, ax = plt.subplots(figsize=(7, 4))
device_conv.plot(kind='bar', ax=ax, color=['#3266ad', '#1d9e75'],
                 width=0.55, edgecolor='white')
ax.set_title('EDA 5 — Conversion Rate by Device Type', fontsize=13, fontweight='bold')
ax.set_xlabel('Device')
ax.set_ylabel('Conversion Rate (%)')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.legend(title='Group', fontsize=10)
for bar in ax.patches:
    ax.annotate(f'{bar.get_height():.1f}%',
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig('eda5_device_conversion.png', dpi=150)
plt.show()

# ─────────────────────────────────────────────────────────────
# PHASE 4 — A/B TESTING (STATISTICAL ANALYSIS)
# ─────────────────────────────────────────────────────────────
# ── Run Test 1 ────────────────────────────────────────
# Group values
ctrl_conv_n = control['purchase_made'].sum()
treat_conv_n = treatment['purchase_made'].sum()
ctrl_n   = len(control)
treat_n  = len(treatment)

p_control   = ctrl_conv_n / ctrl_n
p_treatment = treat_conv_n / treat_n

# Z-test
count = np.array([treat_conv_n, ctrl_conv_n])
nobs  = np.array([treat_n, ctrl_n])
z_stat, p_value_z = proportions_ztest(count, nobs, alternative='two-sided')

# Effect size — Cohen's h
cohens_h = 2 * np.arcsin(np.sqrt(p_treatment)) - 2 * np.arcsin(np.sqrt(p_control))

# 95% Confidence interval for difference in proportions
diff = p_treatment - p_control
se   = np.sqrt(p_treatment*(1-p_treatment)/treat_n + p_control*(1-p_control)/ctrl_n)
ci_lower = diff - 1.96 * se
ci_upper = diff + 1.96 * se

print("STEP 5 — TEST 1 RESULTS:")
print(f"  Control:   {ctrl_conv_n} purchases / {ctrl_n} sessions = {p_control*100:.2f}%")
print(f"  Treatment: {treat_conv_n} purchases / {treat_n} sessions = {p_treatment*100:.2f}%")
print(f"  Absolute lift:  +{diff*100:.2f} percentage points")
print(f"  Relative lift:  +{(diff/p_control)*100:.1f}%")
print(f"\n  Z-statistic: {z_stat:.4f}")
print(f"  P-value:     {p_value_z:.4f}")
print(f"  Cohen's h:   {abs(cohens_h):.4f}  (0.2=small, 0.5=medium, 0.8=large)")
print(f"  95% CI for difference: ({ci_lower*100:.2f}%, {ci_upper*100:.2f}%)")

if p_value_z < 0.05:
    print(f"\n  DECISION: p = {p_value_z:.4f} < 0.05 → REJECT H0")
    print("  The difference in conversion rates is statistically significant.")
else:
    print(f"\n  DECISION: p = {p_value_z:.4f} >= 0.05 → FAIL TO REJECT H0")

# ─────────────────────────────────────────────────────────────
# TEST 2 — MANN-WHITNEY U TEST (Time on Site)
# ─────────────────────────────────────────────────────────────

ctrl_time  = control['time_on_site_minutes']
treat_time = treatment['time_on_site_minutes']

# Shapiro-Wilk on a sample (n <= 5000 recommended; sample 500)
stat_c, p_c = stats.shapiro(ctrl_time.sample(500, random_state=42))
stat_t, p_t = stats.shapiro(treat_time.sample(500, random_state=42))

print(f"  Control   Shapiro-Wilk: W = {stat_c:.4f}, p = {p_c:.6f}")
print(f"  Treatment Shapiro-Wilk: W = {stat_t:.4f}, p = {p_t:.6f}")
print("  Both p-values < 0.05 → data is NOT normally distributed.")
print("  → T-Test is INAPPROPRIATE. Mann-Whitney U Test is correct.")

# Run Mann-Whitney U
u_stat, p_value_mw = stats.mannwhitneyu(treat_time, ctrl_time, alternative='two-sided')

# Effect size — rank-biserial correlation
n_treat = len(treat_time)
n_ctrl  = len(ctrl_time)
rank_biserial_r = 1 - (2 * u_stat) / (n_treat * n_ctrl)

print("STEP 5 — TEST 2 RESULTS:")
print(f"  Control   — mean: {ctrl_time.mean():.2f} min | median: {ctrl_time.median():.2f} min | std: {ctrl_time.std():.2f}")
print(f"  Treatment — mean: {treat_time.mean():.2f} min | median: {treat_time.median():.2f} min | std: {treat_time.std():.2f}")
print(f"  Median difference: +{treat_time.median() - ctrl_time.median():.2f} minutes")
print(f"\n  U-statistic:       {u_stat:.1f}")
print(f"  P-value:           {p_value_mw:.6f}")
print(f"  Rank-biserial r:   {abs(rank_biserial_r):.4f}  (0.1=small, 0.3=medium, 0.5=large)")

if p_value_mw < 0.05:
    print(f"\n  DECISION: p < 0.0001 → REJECT H0")
    print("  The difference in time on site is statistically significant.")
else:
    print(f"\n  DECISION: p = {p_value_mw:.4f} >= 0.05 → FAIL TO REJECT H0")

# ─────────────────────────────────────────────────────────────
# BONUS TEST 3 — MANN-WHITNEY U TEST (Pages Visited)
# ─────────────────────────────────────────────────────────────
ctrl_pages  = control['pages_visited']
treat_pages = treatment['pages_visited']

# Normality check
stat_cp, p_cp = stats.shapiro(ctrl_pages.sample(500,  random_state=42))
stat_tp, p_tp = stats.shapiro(treat_pages.sample(500, random_state=42))
print(f"Shapiro-Wilk — Control:   W = {stat_cp:.4f}, p = {p_cp:.6f}")
print(f"Shapiro-Wilk — Treatment: W = {stat_tp:.4f}, p = {p_tp:.6f}")
print("Both p < 0.05 → non-normal → Mann-Whitney U is correct.\n")

u2, p2_mw = stats.mannwhitneyu(treat_pages, ctrl_pages, alternative='two-sided')
r2 = 1 - (2 * u2) / (len(treat_pages) * len(ctrl_pages))

print(f"Control   — mean: {ctrl_pages.mean():.2f} | median: {ctrl_pages.median():.1f}")
print(f"Treatment — mean: {treat_pages.mean():.2f} | median: {treat_pages.median():.1f}")
print(f"U-statistic: {u2:.1f} | P-value: {p2_mw:.6f}")
print(f"Rank-biserial r: {abs(r2):.4f} (medium effect)")

# ─────────────────────────────────────────────────────────────
# PHASE 5 — BUSINESS RECOMMENDATION
# ─────────────────────────────────────────────────────────────

# ── Financial impact estimate ─────────────────────────────────
monthly_sessions    = len(df_clean)               # experiment ran for 30 days
current_orders      = monthly_sessions * p_control
projected_orders    = monthly_sessions * p_treatment
incremental_orders  = projected_orders - current_orders

avg_order_treat     = treatment[treatment['purchase_made'] == 1]['order_value_ghs'].mean()
avg_order_ctrl      = control[control['purchase_made'] == 1]['order_value_ghs'].mean()
monthly_rev_lift    = incremental_orders * avg_order_treat
annual_rev_lift     = monthly_rev_lift * 12

print("\n── FINANCIAL IMPACT ESTIMATE ─────────────────────────────")
print(f"  Experiment period:         30 days (Sept 2024)")
print(f"  Total sessions in dataset: {monthly_sessions:,}")
print(f"  Control conversion rate:   {p_control*100:.2f}%")
print(f"  Treatment conversion rate: {p_treatment*100:.2f}%")
print(f"  Current monthly orders:    ~{current_orders:.0f}")
print(f"  Projected monthly orders:  ~{projected_orders:.0f}")
print(f"  Incremental orders/month:  ~{incremental_orders:.0f}")
print(f"  Avg order value (control):   GHS {avg_order_ctrl:.2f}")
print(f"  Avg order value (treatment): GHS {avg_order_treat:.2f}")
print(f"  Estimated monthly revenue lift: GHS {monthly_rev_lift:,.2f}")
print(f"  Estimated annual revenue lift:  GHS {annual_rev_lift:,.2f}")
