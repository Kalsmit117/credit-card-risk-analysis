"""
src/model.py
============
Model training, evaluation, and reporting utilities for credit card risk analysis.
Implements scorecard-style evaluation metrics common in consumer credit risk.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model  import LogisticRegression
from sklearn.ensemble       import RandomForestClassifier
from sklearn.metrics        import (
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report,
    average_precision_score,
)
from xgboost import XGBClassifier
from typing import Dict, Any, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Model Factory — standardized hyperparameter defaults
# ---------------------------------------------------------------------------

def get_models(random_state: int = 42) -> Dict[str, Any]:
    """
    Return a dict of initialized models ready to fit.
    Hyperparameters are tuned for class-imbalanced credit risk datasets.
    """
    return {
        "Logistic Regression": LogisticRegression(
            C=0.1,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=1000,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=20,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=3.5,   # ~ratio of negatives to positives
            use_label_encoder=False,
            eval_metric="auc",
            random_state=random_state,
            verbosity=0,
        ),
    }


# ---------------------------------------------------------------------------
# 2. KS Statistic — the primary discrimination metric in credit risk
# ---------------------------------------------------------------------------

def ks_statistic(y_true: pd.Series, y_prob: np.ndarray) -> float:
    """
    Kolmogorov-Smirnov statistic: max separation between
    cumulative default and non-default score distributions.
    Industry standard primary metric for credit scorecards.
    """
    df = pd.DataFrame({"y": y_true, "p": y_prob}).sort_values("p", ascending=False)
    n_bad  = df["y"].sum()
    n_good = len(df) - n_bad
    df["cum_bad"]  = df["y"].cumsum() / n_bad
    df["cum_good"] = (1 - df["y"]).cumsum() / n_good
    return (df["cum_bad"] - df["cum_good"]).abs().max()


# ---------------------------------------------------------------------------
# 3. Capture Rate @ X% — operational metric for collections teams
# ---------------------------------------------------------------------------

def capture_rate_at_threshold(
    y_true: pd.Series,
    y_prob: np.ndarray,
    top_pct: float = 0.20,
) -> float:
    """
    What % of all defaults are captured if you flag the top `top_pct`
    riskiest customers? (Precision-at-volume, key for collections prioritization)
    """
    n = len(y_true)
    cutoff = int(n * top_pct)
    idx = np.argsort(y_prob)[::-1][:cutoff]
    return y_true.iloc[idx].sum() / y_true.sum()


# ---------------------------------------------------------------------------
# 4. Full model evaluation report
# ---------------------------------------------------------------------------

def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model",
    threshold: float = 0.35,
) -> Dict[str, float]:
    """
    Compute and print a comprehensive credit-risk evaluation report.

    Metrics:
    - AUC-ROC
    - KS Statistic
    - Average Precision (PR-AUC)
    - Capture Rate @ Top 20%
    - Confusion matrix at chosen threshold
    """
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    auc    = roc_auc_score(y_test, y_prob)
    ks     = ks_statistic(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    cap20  = capture_rate_at_threshold(y_test, y_prob, top_pct=0.20)

    print(f"\n{'='*55}")
    print(f"  {model_name} — Evaluation @ threshold={threshold}")
    print(f"{'='*55}")
    print(f"  AUC-ROC          : {auc:.4f}")
    print(f"  KS Statistic     : {ks:.4f}")
    print(f"  PR-AUC           : {pr_auc:.4f}")
    print(f"  Capture Rate@20% : {cap20:.4f}  ({cap20*100:.1f}% of defaults)")
    print(f"\n{classification_report(y_test, y_pred, target_names=['No Default','Default'])}")

    return {
        "model":       model_name,
        "auc_roc":     round(auc, 4),
        "ks":          round(ks, 4),
        "pr_auc":      round(pr_auc, 4),
        "capture_20":  round(cap20, 4),
    }


# ---------------------------------------------------------------------------
# 5. Comparison table for all models
# ---------------------------------------------------------------------------

def compare_models(
    models: Dict[str, Any],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    threshold: float = 0.35,
) -> pd.DataFrame:
    """Fit all models and return a comparison DataFrame of evaluation metrics."""
    results = []
    for name, model in models.items():
        logger.info(f"Training {name}...")
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test, name, threshold)
        results.append(metrics)

    comparison_df = pd.DataFrame(results).set_index("model")
    print("\n\n📊 MODEL COMPARISON SUMMARY")
    print(comparison_df.to_string())
    return comparison_df


# ---------------------------------------------------------------------------
# 6. Visualizations
# ---------------------------------------------------------------------------

def plot_roc_curves(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    figsize: Tuple = (8, 6),
) -> None:
    """Plot ROC curves for all trained models on the same axes."""
    fig, ax = plt.subplots(figsize=figsize)
    colors = ["#2196F3", "#4CAF50", "#FF5722"]

    for (name, model), color in zip(models.items(), colors):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=color, lw=2)

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Credit Card Default Prediction", fontsize=14)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("notebooks/img/roc_curves.png", dpi=150, bbox_inches="tight")
    plt.show()
    logger.info("Saved ROC curve to notebooks/img/roc_curves.png")


def plot_ks_curve(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "XGBoost",
) -> None:
    """Plot KS separation curve (cumulative bad vs good rate by score decile)."""
    y_prob = model.predict_proba(X_test)[:, 1]
    df = pd.DataFrame({"y": y_test.values, "p": y_prob})
    df = df.sort_values("p", ascending=False).reset_index(drop=True)

    n_bad  = df["y"].sum()
    n_good = len(df) - n_bad
    df["cum_bad"]  = df["y"].cumsum() / n_bad
    df["cum_good"] = (1 - df["y"]).cumsum() / n_good
    df["ks"]       = df["cum_bad"] - df["cum_good"]
    ks_idx         = df["ks"].abs().idxmax()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(df.index / len(df) * 100, df["cum_bad"],  label="Cumulative Bads",  color="#E53935", lw=2)
    ax.plot(df.index / len(df) * 100, df["cum_good"], label="Cumulative Goods", color="#1E88E5", lw=2)
    ax.axvline(x=ks_idx / len(df) * 100, color="gray", linestyle="--", lw=1)
    ax.annotate(
        f"KS = {df['ks'].abs().max():.3f}",
        xy=(ks_idx / len(df) * 100, df.loc[ks_idx, "cum_bad"]),
        xytext=(ks_idx / len(df) * 100 + 5, df.loc[ks_idx, "cum_bad"] - 0.1),
        fontsize=11, color="gray",
        arrowprops=dict(arrowstyle="->", color="gray"),
    )
    ax.set_xlabel("% of Population (Ranked by Score Descending)", fontsize=12)
    ax.set_ylabel("Cumulative Rate", fontsize=12)
    ax.set_title(f"KS Curve — {model_name}", fontsize=14)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("notebooks/img/ks_curve.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_feature_importance(
    model,
    feature_names: list,
    top_n: int = 20,
    model_name: str = "XGBoost",
) -> None:
    """Plot top N feature importances (works for tree-based models)."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        logger.warning("Model does not have feature_importances_. Skipping.")
        return

    feat_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=True)
        .tail(top_n)
    )

    fig, ax = plt.subplots(figsize=(8, 7))
    bars = ax.barh(feat_df["feature"], feat_df["importance"], color="#1E88E5", edgecolor="white")
    ax.set_xlabel("Feature Importance (Gain)", fontsize=12)
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}", fontsize=14)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig("notebooks/img/feature_importance.png", dpi=150, bbox_inches="tight")
    plt.show()
