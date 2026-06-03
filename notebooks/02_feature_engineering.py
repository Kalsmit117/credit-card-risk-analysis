# ---
# jupyter:
#   jupytext:
#     text_representation:
#       format_name: percent
# ---

# %% [markdown]
# # 🔧 Notebook 02 — Feature Engineering
# **Credit Card Risk Analysis Project**
#
# This notebook documents and validates all engineered features used in modeling.
# Features are designed to capture credit behavior signals common in consumer risk scorecards.
#
# **Feature Categories:**
# 1. **Utilization Features** — balance relative to credit limit
# 2. **Payment Behavior** — how much customers pay vs. what they owe
# 3. **Delinquency Features** — patterns of missed payments
# 4. **Trend Features** — directional changes in balance/payments
# 5. **Segment Bins** — ordinal encodings for age and limit

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

import sys
sys.path.append("..")
from src.preprocessing import load_data, clean_data, engineer_features, split_and_scale, FEATURE_COLS

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})

# %%
df_raw = load_data("../data/credit_card_default.csv")
df     = clean_data(df_raw)
df     = engineer_features(df)

print(f"Dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"\nEngineered features available:")
engineered = ["avg_utilization","avg_payment_ratio","ever_delinquent",
              "max_delinquency","delinquent_months","consecutive_delinquency",
              "balance_trend","payment_trend"]
for f in engineered:
    print(f"  ✅ {f}")

# %% [markdown]
# ## 1. Feature Distributions by Default Status

# %%
features_to_plot = [
    ("avg_utilization",         "Avg Credit Utilization",       (0, 1.5)),
    ("avg_payment_ratio",       "Avg Payment / Bill Ratio",     (0, 2)),
    ("delinquent_months",       "Count of Delinquent Months",   (0, 6)),
    ("consecutive_delinquency", "Longest Delinquency Streak",   (0, 6)),
]

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
axes = axes.flatten()

for ax, (col, label, xlim) in zip(axes, features_to_plot):
    for flag, color, lbl in [(0, "#1E88E5", "No Default"), (1, "#E53935", "Default")]:
        subset = df[df["default_flag"] == flag][col].clip(*xlim)
        ax.hist(subset, bins=40, alpha=0.55, color=color, label=lbl, density=True)
    ax.set_title(label, fontsize=12)
    ax.set_xlabel(col)
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)
    ax.set_xlim(xlim)

plt.suptitle("Feature Distributions — Default vs No Default", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("img/feature_distributions.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 2. Default Rate by Feature Quintile (Univariate Lift)
#
# This analysis shows each feature's standalone discriminatory power —
# a standard technique in scorecard development.

# %%
def quintile_lift(df, feature, target="default_flag", n=5):
    df2 = df[[feature, target]].copy().dropna()
    df2["bin"] = pd.qcut(df2[feature], n, duplicates="drop")
    result = df2.groupby("bin")[target].agg(["count","mean"]).reset_index()
    result.columns = ["bin", "n", "default_rate"]
    return result

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

lift_features = [
    "avg_utilization", "avg_payment_ratio", "delinquent_months",
    "max_delinquency", "consecutive_delinquency", "credit_limit"
]

for ax, feat in zip(axes, lift_features):
    lift = quintile_lift(df, feat)
    bars = ax.bar(range(len(lift)), lift["default_rate"] * 100,
                  color=["#1565C0","#1976D2","#E57C00","#E53935","#B71C1C"][:len(lift)],
                  edgecolor="white")
    ax.set_xticks(range(len(lift)))
    ax.set_xticklabels([str(b) for b in lift["bin"]], rotation=30, ha="right", fontsize=7)
    ax.set_title(feat, fontsize=11)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_ylabel("Default Rate")

plt.suptitle("Univariate Lift — Default Rate by Feature Quintile", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("img/univariate_lift.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. Information Value (IV) — Feature Selection
#
# Information Value measures each feature's predictive power.
# IV > 0.1 is useful; IV > 0.3 is strong.

# %%
def information_value(df, feature, target="default_flag", bins=10):
    """Compute Information Value for a numeric feature."""
    df2 = df[[feature, target]].copy().dropna()
    try:
        df2["bin"] = pd.qcut(df2[feature], bins, duplicates="drop")
    except Exception:
        df2["bin"] = df2[feature]

    grouped = df2.groupby("bin")[target].agg(["sum","count"])
    grouped["bad"]  = grouped["sum"]
    grouped["good"] = grouped["count"] - grouped["sum"]

    total_bad  = grouped["bad"].sum()
    total_good = grouped["good"].sum()

    grouped["p_bad"]  = grouped["bad"]  / total_bad
    grouped["p_good"] = grouped["good"] / total_good

    # Avoid log(0)
    grouped = grouped[(grouped["p_bad"] > 0) & (grouped["p_good"] > 0)]
    grouped["woe"] = np.log(grouped["p_bad"] / grouped["p_good"])
    grouped["iv"]  = (grouped["p_bad"] - grouped["p_good"]) * grouped["woe"]

    return grouped["iv"].sum()

iv_results = {}
for col in FEATURE_COLS:
    try:
        iv_results[col] = information_value(df, col)
    except Exception:
        iv_results[col] = 0

iv_df = (
    pd.Series(iv_results, name="IV")
    .sort_values(ascending=True)
    .reset_index()
    .rename(columns={"index": "feature"})
)

fig, ax = plt.subplots(figsize=(9, 9))
colors = ["#B71C1C" if v > 0.3 else "#E53935" if v > 0.1 else "#1976D2"
          for v in iv_df["IV"]]
ax.barh(iv_df["feature"], iv_df["IV"], color=colors, edgecolor="white")
ax.axvline(0.1, color="orange", linestyle="--", lw=1.2, label="IV=0.1 (useful)")
ax.axvline(0.3, color="red",    linestyle="--", lw=1.2, label="IV=0.3 (strong)")
ax.set_title("Information Value (IV) — Feature Predictive Power", fontsize=13)
ax.set_xlabel("Information Value")
ax.legend()
plt.tight_layout()
plt.savefig("img/information_value.png", bbox_inches="tight")
plt.show()

print("\nTop 10 features by IV:")
print(iv_df.sort_values("IV", ascending=False).head(10).to_string(index=False))

# %% [markdown]
# ## 4. Final Feature Set Summary
#
# | Feature | Type | IV | Notes |
# |---------|------|----|-------|
# | `pay_0` | Raw | High | Most recent payment status — strongest predictor |
# | `max_delinquency` | Engineered | High | Max months overdue in period |
# | `consecutive_delinquency` | Engineered | High | Streak of missed payments |
# | `delinquent_months` | Engineered | High | Count of delinquent months |
# | `avg_utilization` | Engineered | Medium | Balance / credit limit |
# | `avg_payment_ratio` | Engineered | Medium | Payment / bill amount |
# | `credit_limit` | Raw | Medium | Proxy for creditworthiness |
# | `balance_trend` | Engineered | Low-Med | Rising balance = stress signal |
#
# All features will be passed to the modeling pipeline in Notebook 03.

# %%
X_train, X_test, y_train, y_test, scaler = split_and_scale(df)
print(f"\nFinal feature matrix shape: {X_train.shape[1]} features")
print(f"Train size: {len(X_train):,} | Test size: {len(X_test):,}")
print(f"Train default rate: {y_train.mean():.2%} | Test: {y_test.mean():.2%}")
