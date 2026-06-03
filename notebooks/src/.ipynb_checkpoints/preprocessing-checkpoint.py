"""
src/preprocessing.py
====================
Reusable preprocessing pipeline for credit card risk analysis.
Handles data loading, cleaning, feature engineering, and train/test splitting.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Column name mapping (UCI dataset uses cryptic names)
# ---------------------------------------------------------------------------

COLUMN_RENAME_MAP = {
    "ID": "customer_id",
    "LIMIT_BAL": "credit_limit",
    "SEX": "gender",
    "EDUCATION": "education",
    "MARRIAGE": "marital_status",
    "AGE": "age",
    "PAY_0": "pay_0",
    "PAY_2": "pay_2",
    "PAY_3": "pay_3",
    "PAY_4": "pay_4",
    "PAY_5": "pay_5",
    "PAY_6": "pay_6",
    "BILL_AMT1": "bill_amt1",
    "BILL_AMT2": "bill_amt2",
    "BILL_AMT3": "bill_amt3",
    "BILL_AMT4": "bill_amt4",
    "BILL_AMT5": "bill_amt5",
    "BILL_AMT6": "bill_amt6",
    "PAY_AMT1": "pay_amt1",
    "PAY_AMT2": "pay_amt2",
    "PAY_AMT3": "pay_amt3",
    "PAY_AMT4": "pay_amt4",
    "PAY_AMT5": "pay_amt5",
    "PAY_AMT6": "pay_amt6",
    "default payment next month": "default_flag",
}

PAY_STATUS_COLS = ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]
BILL_AMT_COLS   = ["bill_amt1", "bill_amt2", "bill_amt3", "bill_amt4", "bill_amt5", "bill_amt6"]
PAY_AMT_COLS    = ["pay_amt1", "pay_amt2", "pay_amt3", "pay_amt4", "pay_amt5", "pay_amt6"]


# ---------------------------------------------------------------------------
# 1. Loading & basic cleaning
# ---------------------------------------------------------------------------

def load_data(filepath: str) -> pd.DataFrame:
    """Load raw UCI credit card dataset and apply column renaming."""
    df = pd.read_csv(filepath, header=0)  # UCI file has a header row at row 0 and col names at row 1
    df.rename(columns=COLUMN_RENAME_MAP, inplace=True)

    # Drop duplicate customer IDs if any
    before = len(df)
    df.drop_duplicates(subset="customer_id", inplace=True)
    after = len(df)
    if before != after:
        logger.warning(f"Dropped {before - after} duplicate customer_id rows.")

    logger.info(f"Loaded {len(df):,} records with {df.shape[1]} columns.")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply business-level data cleaning rules:
    - Recode invalid EDUCATION and MARRIAGE values to 'Other'
    - Clip negative bill amounts (credit balances) to 0 for utilization calc
    """
    df = df.copy()

    # EDUCATION: valid values are 1, 2, 3. Recode 0, 5, 6 → 4 (Other)
    df["education"] = df["education"].where(df["education"].isin([1, 2, 3]), 4)

    # MARRIAGE: valid values are 1, 2. Recode 0 → 3 (Other)
    df["marital_status"] = df["marital_status"].where(df["marital_status"].isin([1, 2]), 3)

    logger.info("Data cleaning complete.")
    return df


# ---------------------------------------------------------------------------
# 2. Feature Engineering
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create credit risk behavior features from raw payment/billing data.

    Features created:
    - avg_utilization          : Average credit utilization over 6 months
    - avg_payment_ratio        : Avg payment amount / avg bill amount
    - ever_delinquent          : 1 if any missed payment in 6 months
    - max_delinquency          : Max payment delay (months) in period
    - delinquent_months        : Count of months with any delinquency
    - consecutive_delinquency  : Longest streak of consecutive missed payments
    - balance_trend            : Change in bill amount (bill_amt1 - bill_amt3)
    - payment_trend            : Change in payment amount (pay_amt1 - pay_amt3)
    - age_band                 : Binned age category
    - limit_band               : Binned credit limit category
    """
    df = df.copy()

    # --- Utilization ---
    avg_balance = df[BILL_AMT_COLS].clip(lower=0).mean(axis=1)
    df["avg_utilization"] = (avg_balance / df["credit_limit"].replace(0, np.nan)).clip(0, 2)

    # --- Payment ratio ---
    avg_bill = df[BILL_AMT_COLS].mean(axis=1).replace(0, np.nan)
    avg_payment = df[PAY_AMT_COLS].mean(axis=1)
    df["avg_payment_ratio"] = (avg_payment / avg_bill).clip(0, 5).fillna(0)

    # --- Delinquency features ---
    pay_status = df[PAY_STATUS_COLS].copy()
    delinquent = (pay_status > 0).astype(int)

    df["ever_delinquent"]     = delinquent.max(axis=1)
    df["max_delinquency"]     = pay_status.clip(lower=0).max(axis=1)
    df["delinquent_months"]   = delinquent.sum(axis=1)

    # Longest consecutive delinquent streak
    def _streak(row):
        max_streak, streak = 0, 0
        for v in row:
            if v > 0:
                streak += 1
                max_streak = max(max_streak, streak)
            else:
                streak = 0
        return max_streak

    df["consecutive_delinquency"] = pay_status.apply(_streak, axis=1)

    # --- Balance & payment trends ---
    df["balance_trend"] = df["bill_amt1"] - df["bill_amt3"]
    df["payment_trend"] = df["pay_amt1"]  - df["pay_amt3"]

    # --- Categorical bins ---
    df["age_band"] = pd.cut(
        df["age"],
        bins=[0, 24, 34, 44, 54, 200],
        labels=["<25", "25-34", "35-44", "45-54", "55+"]
    )
    df["limit_band"] = pd.cut(
        df["credit_limit"],
        bins=[0, 10000, 30000, 60000, 100000, float("inf")],
        labels=["<10K", "10K-30K", "30K-60K", "60K-100K", ">100K"]
    )

    logger.info(f"Feature engineering complete. Shape: {df.shape}")
    return df


# ---------------------------------------------------------------------------
# 3. Train/Test Split & Scaling
# ---------------------------------------------------------------------------

FEATURE_COLS = [
    # Raw features
    "credit_limit", "gender", "education", "marital_status", "age",
    "pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6",
    "bill_amt1", "bill_amt2", "bill_amt3",
    "pay_amt1", "pay_amt2", "pay_amt3",
    # Engineered features
    "avg_utilization", "avg_payment_ratio",
    "ever_delinquent", "max_delinquency", "delinquent_months",
    "consecutive_delinquency", "balance_trend", "payment_trend",
]

TARGET_COL = "default_flag"


def split_and_scale(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    scale: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Optional[StandardScaler]]:
    """
    Split data into train/test sets and optionally apply StandardScaler.

    Returns:
        X_train, X_test, y_train, y_test, scaler (or None if scale=False)
    """
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train = pd.DataFrame(
            scaler.fit_transform(X_train), columns=FEATURE_COLS, index=X_train.index
        )
        X_test = pd.DataFrame(
            scaler.transform(X_test), columns=FEATURE_COLS, index=X_test.index
        )

    logger.info(
        f"Train: {len(X_train):,} | Test: {len(X_test):,} | "
        f"Default rate train: {y_train.mean():.3f} | test: {y_test.mean():.3f}"
    )
    return X_train, X_test, y_train, y_test, scaler


# ---------------------------------------------------------------------------
# 4. Full pipeline (convenience wrapper)
# ---------------------------------------------------------------------------

def full_pipeline(filepath: str, **kwargs) -> Tuple:
    """
    Run the complete preprocessing pipeline end-to-end.

    Usage:
        X_train, X_test, y_train, y_test, scaler = full_pipeline("data/credit_card_default.csv")
    """
    df = load_data(filepath)
    df = clean_data(df)
    df = engineer_features(df)
    return split_and_scale(df, **kwargs)
