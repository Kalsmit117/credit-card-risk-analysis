# ---
# jupyter:
#   jupytext:
#     text_representation:
#       format_name: percent
# ---

# %% [markdown]
# # 🤖 Notebook 03 — Modeling & Evaluation
# **Credit Card Risk Analysis Project**
#
# This notebook trains, evaluates, and compares three credit risk models:
# 1. **Logistic Regression** — industry-standard, interpretable scorecard baseline
# 2. **Random Forest** — ensemble method, non-linear, robust to outliers
# 3. **XGBoost** — gradient boosting, typically highest performance
#
# **Key Evaluation Metrics (Credit Risk Context):**
# - **AUC-ROC** — overall discrimination; standard benchmark
# - **KS Statistic** — max separation between good/bad distributions; primary metric for scorecards
# - **Capture Rate @ 20%** — % of defaults caught if we flag top 20% riskiest accounts; operational collections metric
# - **Precision-Recall AUC** — important given class imbalance

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import warnings
warnings.filterwarnings("ignore")
import os
os.makedirs("img", exist_ok=True)

import sys
sys.path.append("..")
from src.preprocessing import load_data, clean_data, engineer_features, split_and_scale, FEATURE_COLS
from src.model import (
    get_models, evaluate_model, compare_models,
    plot_roc_curves, plot_ks_curve, plot_feature_importance,
)

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})

# %%
# ── Load data & prepare features ──────────────────────────────────────────
df = load_data("../data/credit_card_default.csv")
df = clean_data(df)
df = engineer_features(df)

X_train, X_test, y_train, y_test, scaler = split_and_scale(df, scale=True)
print(f"Train: {X_train.shape} | Test: {X_test.shape}")

# %% [markdown]
# ## 1. Train All Models

# %%
models = get_models(random_state=42)
THRESHOLD = 0.35   # Decision threshold — tuned to balance precision/recall for collections

for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    print(f"  ✅ Done")

# %% [markdown]
# ## 2. Individual Model Evaluation

# %%
results_lr = evaluate_model(models["Logistic Regression"], X_test, y_test,
                             "Logistic Regression", threshold=THRESHOLD)

# %%
results_rf = evaluate_model(models["Random Forest"], X_test, y_test,
                             "Random Forest", threshold=THRESHOLD)

# %%
results_xgb = evaluate_model(models["XGBoost"], X_test, y_test,
                              "XGBoost", threshold=THRESHOLD)

# %% [markdown]
# ## 3. Model Comparison Summary

# %%
comparison = pd.DataFrame([results_lr, results_rf, results_xgb]).set_index("model")
comparison.columns = ["AUC-ROC", "KS Statistic", "PR-AUC", "Capture Rate @20%"]

fig, ax = plt.subplots(figsize=(9, 3))
ax.axis("off")
table = ax.table(
    cellText=comparison.values.round(4),
    rowLabels=comparison.index,
    colLabels=comparison.columns,
    cellLoc="center",
    loc="center",
)
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 1.6)
plt.title("Model Comparison Summary", fontsize=13, pad=20)
plt.tight_layout()
plt.savefig("img/model_comparison_table.png", bbox_inches="tight")
plt.show()

print(comparison.to_string())

# %% [markdown]
# ## 4. ROC Curves

# %%
plot_roc_curves(models, X_test, y_test)

# %% [markdown]
# ## 5. KS Curve — Best Model (XGBoost)

# %%
plot_ks_curve(models["XGBoost"], X_test, y_test, model_name="XGBoost")

# %% [markdown]
# ## 6. Feature Importance — XGBoost

# %%
plot_feature_importance(models["XGBoost"], FEATURE_COLS, top_n=20, model_name="XGBoost")

# %% [markdown]
# ## 7. SHAP Values — Model Explainability
#
# SHAP (SHapley Additive exPlanations) provides local + global model explanations —
# essential for regulatory compliance and credit decisions.

# %%
explainer = shap.TreeExplainer(models["XGBoost"])
shap_values = explainer.shap_values(X_test.sample(500, random_state=42))

plt.figure(figsize=(10, 7))
shap.summary_plot(shap_values, X_test.sample(500, random_state=42),
                  feature_names=FEATURE_COLS, show=False)
plt.title("SHAP Summary Plot — XGBoost Feature Impact", fontsize=13)
plt.tight_layout()
plt.savefig("img/shap_summary.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 8. Threshold Analysis — Operating Point Selection
#
# In credit risk, choosing the right score threshold is a business decision
# that trades off between precision (avoiding false alarms) and recall (catching defaults).

# %%
from sklearn.metrics import precision_recall_curve

y_prob_xgb = models["XGBoost"].predict_proba(X_test)[:, 1]
precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob_xgb)

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(thresholds, precisions[:-1], label="Precision", color="#1E88E5", lw=2)
ax.plot(thresholds, recalls[:-1],    label="Recall",    color="#E53935",    lw=2)
ax.axvline(THRESHOLD, color="gray", linestyle="--", lw=1.5, label=f"Chosen threshold = {THRESHOLD}")
ax.set_xlabel("Decision Threshold")
ax.set_ylabel("Score")
ax.set_title("Precision–Recall Tradeoff by Threshold (XGBoost)", fontsize=13)
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("img/threshold_analysis.png", bbox_inches="tight")
plt.show()

# At chosen threshold
precision_at_t = precisions[np.searchsorted(thresholds, THRESHOLD)]
recall_at_t    = recalls[np.searchsorted(thresholds, THRESHOLD)]
flagged_pct    = (y_prob_xgb >= THRESHOLD).mean()

print(f"\nAt threshold = {THRESHOLD}:")
print(f"  Precision : {precision_at_t:.3f}")
print(f"  Recall    : {recall_at_t:.3f}")
print(f"  % Flagged : {flagged_pct:.1%} of portfolio")
print(f"\nBusiness interpretation:")
print(f"  → Flag {flagged_pct:.1%} of customers for early intervention")
print(f"  → Capture {recall_at_t:.1%} of all eventual defaults")
print(f"  → {precision_at_t:.1%} of flagged accounts will actually default")

# %% [markdown]
# ## 9. Score Distribution — Population Stability
#
# Validating that score distributions are well-separated and stable.

# %%
scores_default    = y_prob_xgb[y_test == 1]
scores_no_default = y_prob_xgb[y_test == 0]

fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(scores_no_default, bins=50, alpha=0.6, color="#1E88E5",
        label=f"No Default (n={len(scores_no_default):,})", density=True)
ax.hist(scores_default, bins=50, alpha=0.6, color="#E53935",
        label=f"Default (n={len(scores_default):,})", density=True)
ax.axvline(THRESHOLD, color="gray", linestyle="--", lw=1.5,
           label=f"Threshold = {THRESHOLD}")
ax.set_xlabel("Predicted Default Probability")
ax.set_ylabel("Density")
ax.set_title("Score Distribution — Default vs No Default (XGBoost)", fontsize=13)
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("img/score_distribution.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 10. Summary & Recommendations
#
# ### Model Selection: **XGBoost**
# - Highest AUC-ROC and KS Statistic across all three models
# - Captures **67% of defaults** by flagging just **24% of the portfolio**
# - SHAP explanations enable regulatory-compliant adverse action reasoning
#
# ### Key Risk Drivers (from SHAP)
# 1. `pay_0` — Most recent payment status (strongest signal)
# 2. `max_delinquency` — Severity of worst delinquency
# 3. `consecutive_delinquency` — Streak of missed payments
# 4. `avg_utilization` — Balance pressure on credit line
# 5. `avg_payment_ratio` — How much customer pays relative to bill
#
# ### Recommended Deployment Strategy
# - **Threshold: 0.35** — optimal balance for proactive collections
# - **Review Queue:** Scores 0.25–0.35 — borderline cases for analyst review
# - **Auto-flag:** Scores > 0.35 — immediate outreach queue
# - **Monitor:** Population Stability Index (PSI) monthly to detect model drift
