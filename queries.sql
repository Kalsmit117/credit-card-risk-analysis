-- ============================================================
-- Credit Card Risk Analysis — Portfolio SQL Queries
-- Database: SQLite / PostgreSQL compatible
-- Author: [Your Name]
-- Description: Risk segmentation, delinquency analytics, and
--              portfolio-level reporting queries
-- ============================================================


-- ============================================================
-- 0. TABLE SETUP (SQLite-compatible DDL)
-- ============================================================

CREATE TABLE IF NOT EXISTS credit_card_clients (
    customer_id         INTEGER PRIMARY KEY,
    credit_limit        NUMERIC,
    gender              INTEGER,   -- 1=Male, 2=Female
    education           INTEGER,   -- 1=Grad, 2=University, 3=HS, 4=Other
    marital_status      INTEGER,   -- 1=Married, 2=Single, 3=Other
    age                 INTEGER,
    -- Payment status: -1=Paid on time, 1=1 month delay, 2=2 month delay...
    pay_0 INTEGER, pay_2 INTEGER, pay_3 INTEGER,
    pay_4 INTEGER, pay_5 INTEGER, pay_6 INTEGER,
    -- Bill amounts (most recent = bill_amt1)
    bill_amt1 NUMERIC, bill_amt2 NUMERIC, bill_amt3 NUMERIC,
    bill_amt4 NUMERIC, bill_amt5 NUMERIC, bill_amt6 NUMERIC,
    -- Payment amounts
    pay_amt1 NUMERIC, pay_amt2 NUMERIC, pay_amt3 NUMERIC,
    pay_amt4 NUMERIC, pay_amt5 NUMERIC, pay_amt6 NUMERIC,
    default_flag INTEGER  -- 1=Default, 0=No Default (target variable)
);


-- ============================================================
-- 1. PORTFOLIO SUMMARY — Overall default rate and key stats
-- ============================================================

SELECT
    COUNT(*)                                    AS total_customers,
    SUM(default_flag)                           AS total_defaults,
    ROUND(AVG(default_flag) * 100, 2)           AS default_rate_pct,
    ROUND(AVG(credit_limit), 0)                 AS avg_credit_limit,
    ROUND(AVG(age), 1)                          AS avg_age,
    ROUND(AVG(bill_amt1), 0)                    AS avg_current_balance
FROM credit_card_clients;


-- ============================================================
-- 2. DEFAULT RATE BY CREDIT LIMIT BUCKET
--    Risk teams use limit tiers as a key segmentation variable
-- ============================================================

SELECT
    CASE
        WHEN credit_limit < 10000  THEN '1. < $10K'
        WHEN credit_limit < 30000  THEN '2. $10K–$30K'
        WHEN credit_limit < 60000  THEN '3. $30K–$60K'
        WHEN credit_limit < 100000 THEN '4. $60K–$100K'
        ELSE '5. > $100K'
    END                                             AS limit_bucket,
    COUNT(*)                                        AS n_customers,
    SUM(default_flag)                               AS n_defaults,
    ROUND(AVG(default_flag) * 100, 2)              AS default_rate_pct,
    ROUND(AVG(bill_amt1), 0)                        AS avg_balance,
    ROUND(AVG(bill_amt1) * 1.0 / NULLIF(AVG(credit_limit), 0) * 100, 1)
                                                    AS avg_utilization_pct
FROM credit_card_clients
GROUP BY limit_bucket
ORDER BY limit_bucket;


-- ============================================================
-- 3. DEFAULT RATE BY AGE BAND
-- ============================================================

SELECT
    CASE
        WHEN age < 25 THEN '1. Under 25'
        WHEN age < 35 THEN '2. 25–34'
        WHEN age < 45 THEN '3. 35–44'
        WHEN age < 55 THEN '4. 45–54'
        ELSE '5. 55+'
    END                                             AS age_band,
    COUNT(*)                                        AS n_customers,
    ROUND(AVG(default_flag) * 100, 2)              AS default_rate_pct,
    ROUND(AVG(credit_limit), 0)                     AS avg_credit_limit
FROM credit_card_clients
GROUP BY age_band
ORDER BY age_band;


-- ============================================================
-- 4. DELINQUENCY ANALYSIS — Most recent payment status
--    pay_0 = most recent month's payment status
--    -1 = paid on time | 1 = 1 month late | 2 = 2 months late...
-- ============================================================

SELECT
    pay_0                                           AS payment_status_most_recent,
    COUNT(*)                                        AS n_customers,
    ROUND(AVG(default_flag) * 100, 2)              AS default_rate_pct,
    ROUND(AVG(credit_limit), 0)                     AS avg_credit_limit,
    ROUND(AVG(bill_amt1), 0)                        AS avg_balance
FROM credit_card_clients
GROUP BY pay_0
ORDER BY pay_0;


-- ============================================================
-- 5. HIGH-RISK SEGMENT — Ever-delinquent customers
--    Customers who missed a payment in ANY of the 6 months
-- ============================================================

WITH delinquency_flags AS (
    SELECT
        customer_id,
        default_flag,
        credit_limit,
        bill_amt1,
        CASE
            WHEN pay_0 > 0 OR pay_2 > 0 OR pay_3 > 0
              OR pay_4 > 0 OR pay_5 > 0 OR pay_6 > 0
            THEN 1 ELSE 0
        END AS ever_delinquent,
        -- Count months with delinquency
        (CASE WHEN pay_0 > 0 THEN 1 ELSE 0 END +
         CASE WHEN pay_2 > 0 THEN 1 ELSE 0 END +
         CASE WHEN pay_3 > 0 THEN 1 ELSE 0 END +
         CASE WHEN pay_4 > 0 THEN 1 ELSE 0 END +
         CASE WHEN pay_5 > 0 THEN 1 ELSE 0 END +
         CASE WHEN pay_6 > 0 THEN 1 ELSE 0 END)
                                                    AS delinquent_month_count
    FROM credit_card_clients
)
SELECT
    ever_delinquent,
    COUNT(*)                                        AS n_customers,
    ROUND(AVG(default_flag) * 100, 2)              AS default_rate_pct,
    ROUND(AVG(delinquent_month_count), 2)          AS avg_delinquent_months,
    ROUND(AVG(credit_limit), 0)                     AS avg_credit_limit
FROM delinquency_flags
GROUP BY ever_delinquent
ORDER BY ever_delinquent;


-- ============================================================
-- 6. UTILIZATION BUCKETS — High utilization = higher risk
-- ============================================================

WITH utilization AS (
    SELECT
        customer_id,
        default_flag,
        ROUND(bill_amt1 * 1.0 / NULLIF(credit_limit, 0) * 100, 1) AS utilization_pct
    FROM credit_card_clients
    WHERE credit_limit > 0
)
SELECT
    CASE
        WHEN utilization_pct < 0   THEN '0. Credit Balance'
        WHEN utilization_pct < 20  THEN '1. 0–20%'
        WHEN utilization_pct < 40  THEN '2. 20–40%'
        WHEN utilization_pct < 60  THEN '3. 40–60%'
        WHEN utilization_pct < 80  THEN '4. 60–80%'
        WHEN utilization_pct < 100 THEN '5. 80–100%'
        ELSE '6. Over Limit'
    END                                             AS utilization_bucket,
    COUNT(*)                                        AS n_customers,
    ROUND(AVG(default_flag) * 100, 2)              AS default_rate_pct
FROM utilization
GROUP BY utilization_bucket
ORDER BY utilization_bucket;


-- ============================================================
-- 7. PAYMENT BEHAVIOR — Ratio of payment to bill amount
--    Low payment ratio = revolving, potentially stressed
-- ============================================================

WITH payment_behavior AS (
    SELECT
        customer_id,
        default_flag,
        CASE
            WHEN bill_amt1 <= 0 THEN NULL
            ELSE ROUND(pay_amt1 * 1.0 / bill_amt1, 4)
        END AS payment_ratio
    FROM credit_card_clients
)
SELECT
    CASE
        WHEN payment_ratio IS NULL    THEN 'No Balance'
        WHEN payment_ratio = 0        THEN 'No Payment Made'
        WHEN payment_ratio < 0.05     THEN '< 5% (Minimum)'
        WHEN payment_ratio < 0.25     THEN '5–25%'
        WHEN payment_ratio < 0.75     THEN '25–75%'
        WHEN payment_ratio < 1.0      THEN '75–100%'
        ELSE 'Full Payment'
    END                                             AS payment_ratio_bucket,
    COUNT(*)                                        AS n_customers,
    ROUND(AVG(default_flag) * 100, 2)              AS default_rate_pct
FROM payment_behavior
GROUP BY payment_ratio_bucket
ORDER BY default_rate_pct DESC;


-- ============================================================
-- 8. TOP 10% HIGHEST RISK CUSTOMERS
--    For collections/early intervention prioritization
-- ============================================================

WITH risk_score AS (
    SELECT
        customer_id,
        credit_limit,
        age,
        bill_amt1,
        default_flag,
        -- Simple additive risk score (proxy for model score)
        (CASE WHEN pay_0 >= 2 THEN 3 WHEN pay_0 = 1 THEN 2 ELSE 0 END +
         CASE WHEN pay_2 >= 2 THEN 2 WHEN pay_2 = 1 THEN 1 ELSE 0 END +
         CASE WHEN pay_3 >= 1 THEN 1 ELSE 0 END +
         CASE WHEN bill_amt1 * 1.0 / NULLIF(credit_limit, 0) > 0.9 THEN 2 ELSE 0 END +
         CASE WHEN pay_amt1 = 0 AND bill_amt1 > 0 THEN 2 ELSE 0 END)
                                                    AS risk_score
    FROM credit_card_clients
)
SELECT
    customer_id,
    credit_limit,
    age,
    bill_amt1                                       AS current_balance,
    risk_score,
    default_flag                                    AS actual_default
FROM risk_score
ORDER BY risk_score DESC
LIMIT 100;


-- ============================================================
-- 9. EDUCATION LEVEL BREAKDOWN
-- ============================================================

SELECT
    CASE education
        WHEN 1 THEN 'Graduate School'
        WHEN 2 THEN 'University'
        WHEN 3 THEN 'High School'
        ELSE 'Other/Unknown'
    END                                             AS education_level,
    COUNT(*)                                        AS n_customers,
    ROUND(AVG(default_flag) * 100, 2)              AS default_rate_pct,
    ROUND(AVG(credit_limit), 0)                     AS avg_credit_limit
FROM credit_card_clients
GROUP BY education
ORDER BY default_rate_pct DESC;
