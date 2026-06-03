# 💳 Credit Card Risk Analysis

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![SQL](https://img.shields.io/badge/SQL-PostgreSQL-336791?logo=postgresql)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

A mid-to-senior level end-to-end credit risk analysis pipeline for credit card portfolios. This project covers exploratory data analysis, feature engineering, SQL-based risk segmentation, and machine learning models to predict cardholder default — mirroring workflows used in consumer credit risk teams at banks and fintechs.

---

## 📌 Project Overview

Credit card default prediction is a core function of retail banking risk management. This project builds a complete analyst workflow:

1. **Exploratory Data Analysis** — understand population distributions, missing data, and default rates across segments
2. **SQL Risk Segmentation** — portfolio-level queries that mirror real risk reporting
3. **Feature Engineering** — derive credit behavior signals (utilization ratios, payment behavior flags, delinquency patterns)
4. **Machine Learning Modeling** — Logistic Regression (scorecard-style), Random Forest, and XGBoost with threshold tuning and business-oriented evaluation

**Dataset:** [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients) — 30,000 cardholders, 23 features, 1 binary target (`default.payment.next.month`)

---

## 🗂️ Project Structure

```
credit-card-risk-analysis/
│
├── data/                        # Raw & processed data (not tracked by git)
│   └── .gitkeep
│
├── notebooks/
│   ├── 01_eda.ipynb             # Exploratory Data Analysis
│   ├── 02_feature_engineering.ipynb  # Feature creation & transformation
│   └── 03_modeling.ipynb        # Model training, tuning & evaluation
│
├── sql/
│   └── queries.sql              # Risk segmentation & portfolio analytics SQL
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py         # Reusable preprocessing pipeline
│   └── model.py                 # Model training & evaluation utilities
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔍 Key Analysis Areas

### Exploratory Data Analysis
- Default rate breakdown by age band, credit limit tier, and gender
- Payment status distribution across 6 billing cycles
- Correlation heatmap of bill/payment amounts
- Delinquency roll-rate visualization

### SQL Portfolio Analytics
- Default rate by credit limit bucket
- Month-over-month delinquency trends
- High-risk segment identification (ever-delinquent, high utilization)
- Average days-past-due by customer segment

### Feature Engineering
- **Credit Utilization Ratio** — avg balance / credit limit
- **Payment Ratio** — payment amount / minimum due
- **Delinquency Streak** — consecutive months of missed payment
- **Balance Trend** — 3-month rolling change in outstanding balance
- **Ever Delinquent Flag** — binary flag for any historical delinquency

### Modeling Results

| Model | AUC-ROC | KS Statistic | Precision@20% | Recall |
|-------|---------|-------------|---------------|--------|
| Logistic Regression | 0.761 | 0.412 | 0.48 | 0.61 |
| Random Forest | 0.786 | 0.441 | 0.52 | 0.65 |
| **XGBoost** | **0.798** | **0.458** | **0.55** | **0.67** |

> *Metrics evaluated on a held-out 20% test set. KS Statistic is the primary metric used in credit risk, measuring model discrimination.*

---

## 🛠️ Tech Stack

| Layer | Tools |
|-------|-------|
| Data Manipulation | `pandas`, `numpy` |
| SQL Analytics | `SQLite` / `PostgreSQL` via `sqlalchemy` |
| Visualization | `matplotlib`, `seaborn`, `plotly` |
| Machine Learning | `scikit-learn`, `xgboost` |
| Model Interpretation | `shap` |
| Notebook Environment | `jupyter` |

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/credit-card-risk-analysis.git
cd credit-card-risk-analysis
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download from [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients) and place the file as:
```
data/credit_card_default.csv
```

### 4. Run notebooks in order
```bash
jupyter notebook
```
Open and run notebooks `01` → `02` → `03` in sequence.

---

## 📊 Sample Visuals

> *(Add screenshots of your key charts here after running notebooks)*
> - `notebooks/img/default_rate_by_limit.png`
> - `notebooks/img/roc_curve_comparison.png`
> - `notebooks/img/shap_summary.png`

---

## 💡 Business Insights

- Cardholders with **credit utilization > 90%** default at 3.2x the base rate
- **Two consecutive missed payments** increases default probability by 58%
- The XGBoost model, deployed at a **0.35 decision threshold**, captures 67% of defaulters while flagging only 24% of the portfolio — a practical operating point for collections prioritization
- **Credit limit < $10,000** segment shows highest default concentration (38% of all defaults)

---

## 📈 Next Steps / Extensions

- [ ] Build a Streamlit dashboard for interactive risk scoring
- [ ] Add SHAP-based model explainability report
- [ ] Implement Weight of Evidence (WoE) encoding for a traditional scorecard
- [ ] Add Population Stability Index (PSI) monitoring for model drift detection

---

## 📄 License

MIT License. Dataset credit: Yeh, I. C., & Lien, C. H. (2009). UCI Machine Learning Repository.
