# Retail Sales Forecasting — Leakage-Free Monthly Stacking Ensemble

Monthly, calendar-normalized sales forecasts for **1,036 active (store, product-family) series** from Corporación Favorita (Ecuador). A five-model base layer is combined by a PyTorch neural meta-learner, and the result is **15.01% MAPE on a strictly held-out Test period**. That beats the best single model (15.89%) and the simple average (15.80%).

| Headline result (Test, 2017-03 … 2017-07) | Value |
|---|---|
| Neural Meta-Learner MAPE | **15.01%** |
| Simple Average MAPE | 15.80% |
| Best single model MAPE (XGBoost) | 15.89% |
| Leakage checks passed | 11 / 11, zero NaNs |

---

## 1. Project Overview & Business Context

**Data.** The Kaggle *Store Sales – Time Series Forecasting* dataset: daily `sales` per (`store_nbr`, `family`), plus promotions, oil prices, holidays, store metadata and transactions, covering 2013-01-01 to 2017-08-15.

**Why monthly, 30-day-normalized forecasts?**
- **Planning cadence.** Buying, staffing, and promotion budgets are set monthly. Daily noise is irrelevant at that level, so monthly totals are the decision-relevant quantity.
- **Fair comparison across months.** Calendar months have 28–31 days, which injects artificial swings. Every month is rescaled to a **30-day equivalent (`sales_30d`)**, so a change from one month to the next reflects demand rather than the number of days.
- **Why 1,036 series.** Only *active* (store, family) pairs are kept, which removes series that are dead or not yet launched. These pairs are not noisy or intermittent, so errors reflect model quality, not sparse zeros. The panel has 1,036 series × 38 months (2014-06 … 2017-07) = 39,368 rows.
- **One model family for all series.** Pooled features (lags, rolling stats, target encodings) let one stack serve every store and product line instead of 1,036 fragile per-series models.

---

## 2. Architecture & Leakage-Free Pipeline

```
data/*.csv ─► 01_preprocess ─► panel_38m.parquet ─► 02_eda ─► outputs/eda/*
                                      │
                                      ▼
                              03_features (+ automated leakage tests)
                                      │
                       train / val / test feature parquets
                                      │
                                      ▼
                  04_train_stack:  5 base models (Train, tuned on Val)
                                      │  Val predictions
                                      ▼
                         Neural meta-learner  ──►  Test (touched once)
```

### Data filtering and 30-day normalization
- Keep only active (store, family) series, then aggregate daily data to months, scaled to a 30-day equivalent (`sales_30d`).
- Exogenous inputs are aligned to the same monthly grid: `onpromotion`, `holidays` (observed days only; transferred holidays and the Bridge/Work Day types handled), and `oil_mean` (forward-filled WTI).

### Chronological splits (burn-in months 0–11 dropped)

| Split | Months | Calendar | Rows |
|---|---|---|---|
| Burn-in | 0–11 | 2014-06 … 2015-05 | dropped (lag-12 warm-up) |
| **Train** | 12–27 | 2015-06 … 2016-09 | 16,576 |
| **Val** | 28–32 | 2016-10 … 2017-02 | 5,180 |
| **Test** | 33–37 | 2017-03 … 2017-07 | 5,180 |

Splits are disjoint and strictly chronological. Test is used only for the final evaluation.

### Features (26)
Lags (1, 2, 3, 6, 12), shifted rolling mean/std (3 and 6 months), month-over-month difference, year-over-year ratio, cyclical month encoding, promotion/oil/holiday features (including lag-1 versions), and **target encodings** for store, family, cluster, and (store, family).

### 4-block out-of-fold target encoding with sigmoid smoothing
- Mean and std of `sales_30d` are encoded per group. Each group's estimate is **shrunk toward the global prior with a sigmoid weight** `w = 1 / (1 + exp(-(n - k)/f))`, so rare groups lean on the prior and well-observed groups on their own history.
- **Train rows use 4-fold (block) out-of-fold encodings.** A row never sees its own target, or its own fold's.
- **Val/Test encodings are fitted on Train only.**

### Automated future-scrambling leakage tests
`03_features.py` fails loudly if any check breaks. From `outputs/features_log.txt`:

| Check | Result |
|---|---|
| Shapes: Train 1036×16, Val 1036×5, Test 1036×5 months; NaN = 0, inf = 0 | ✅ |
| Splits disjoint and strictly chronological; burn-in dropped | ✅ |
| `lag_k` equals `sales_30d` at month *t−k* for k ∈ {1, 2, 3, 6, 12} | ✅ |
| Target is not among the features; no feature equals the target | ✅ |
| **Future perturbation** at month_idx ≥ 12, 20 → earlier rows' time features unchanged | ✅ |
| **Future perturbation** at month_idx ≥ 28, 33, 37 → earlier rows' time features **and all target encodings** unchanged | ✅ |
| Train encodings are out-of-fold: changing one fold's targets leaves that fold's encodings unchanged | ✅ |

The scrambling tests overwrite `sales` from a chosen month onward, and the features of earlier rows must not change. Final verdict in the log: **"ZERO NaNs, ZERO leakage detected."**

---

## 3. Key EDA Findings

All numbers are from `outputs/eda_summary.txt`.

### Trend and seasonality
![Seasonal decomposition](outputs/eda/01_decomposition.png)

- Seasonal strength **Fs = 0.523**; peak-to-trough swing of 6,003,255 units (**30.7% of the mean**).
- The peak is in **December (month 12)** and the trough in **February (month 2)**.

### Autocorrelation
![ACF and PACF](outputs/eda/02_acf_pacf.png)

- Level ACF at lag 12 is only 0.090 (inside the ±0.318 band), because the trend dominates.
- After first differencing, **lag 12 = 0.275** and **lag 1 = −0.378**, so yearly seasonality and short-term mean reversion are present. This motivates the lag-1/-12 and rolling features.

### Calendar normalization works
![Calendar normalization](outputs/eda/03_calendar_normalization.png)

| Metric | Raw | 30-day normalized |
|---|---|---|
| corr(total sales, days observed) | 0.115 | **−0.043** |
| Mean \|MoM change\| | 10.65% | **9.20%** |
| Feb ÷ adjacent-month mean | 0.880 | **0.948** |

The largest correction is 7.1% of a raw month. The artificial "short February" dip is mostly removed.

### Drivers
![Correlation heatmap](outputs/eda/04_correlation_heatmap.png)

| View (Pearson / Spearman) | Promotions | Holidays | Oil |
|---|---|---|---|
| Aggregate monthly totals (n = 38, Pearson) | **0.702** | 0.413 | −0.461 |
| Pooled series-months, log sales (Spearman) | **0.801** | 0.010 | −0.025 |
| Within-series, demeaned (Pearson) | 0.166 | 0.120 | −0.206 |

Promotions correlate strongly across series, but much of that is scale. Series that are large also promote more. After demeaning each series, the signal shrinks to 0.166 and oil and holidays become relevant, so all three are kept as features.

### Stationarity (ADF, 5%)
- Total sales is stationary in levels (p = 0.012), and promotions are **not** (p = 0.703) until differenced.
- Across all 1,036 series, only **57.5%** are stationary in levels, versus **98.6%** after first differencing.
- Stationary share in levels ranges from 0% (LAWN AND GARDEN) to 100% (FROZEN FOODS, HOME APPLIANCES).

---

## 4. Model Comparison & Neural Meta-Learner Analysis

Five base models are fit on Train. Each one's hyperparameters and target space (`log1p` vs raw) are chosen by Val MAPE. MAPE excludes rows with `y == 0`; there are none in Test.

### Test results (n = 5,180 series-months)

| Model | MAPE | WMAPE | MAE | RMSE |
|---|---|---|---|---|
| **Neural Meta-Learner** | **15.01%** | 8.05% | 1,716 | 5,433 |
| Simple Average | 15.80% | 8.44% | 1,800 | 5,866 |
| XGBoost | 15.89% | 8.63% | 1,841 | 5,895 |
| ElasticNet | 16.20% | **6.86%** | **1,462** | **4,268** |
| Lasso | 16.32% | 6.90% | 1,472 | 4,341 |
| DecisionTree | 16.48% | 9.63% | 2,054 | 7,022 |
| KNN | 24.01% | 17.51% | 3,732 | 11,682 |

- The meta-learner reduces MAPE by **0.79 pp vs. the simple average** and **0.88 pp vs. the best base model**.
- **Note on metrics:** ElasticNet and Lasso have the best WMAPE/MAE/RMSE (they track the large series well), while the meta-learner wins on MAPE (which weights every series equally). Choose the metric that matches the business question.

![Model MAPE comparison](outputs/models/01_model_mape_comparison.png)

### Impact of the `log1p` target transformation
Sales are heavily right-skewed (mean 19.6k, max 454.5k). Selection on Val MAPE (`outputs/train_stack_log.txt`):

| Model | Val MAPE, raw target | Val MAPE, `log1p` target |
|---|---|---|
| DecisionTree | 19.74% | **19.01%** |
| KNN | 32.87% | **29.18%** |
| Lasso | 289.84% | **18.14%** |
| XGBoost | 646.69% | **17.74%** |
| ElasticNet | 353.29% | **18.19%** |

The raw-space linear and boosted models fail badly on MAPE, with errors of several hundred percent, because small series get negative or wildly wrong predictions. Modelling `log1p(sales)` makes errors multiplicative, which matches MAPE, and **all five models selected `log1p`**. Together with the stacking layer, this brings the pipeline down to **15.01% Test MAPE**.

### Neural meta-learner
- **Input/architecture:** the base models' log predictions plus context. A softmax produces ensemble weights over the five base models, and a log-space correction is added. The model is an MLP averaged over 5 seeds.
- **Training:** on the base models' **Val** predictions only, with 20% of Val series (207 series) held out for early stopping. The base models never see Val labels in fitting, so the meta-learner learns from honest out-of-sample predictions.
- **Held-out check:** 14.36% MAPE on the meta-holdout vs. 17.66–28.27% for the individual models.

### Adaptive weights: the December shift
Mean softmax weights by month (`outputs/models/meta_weights_by_month.csv`):

| Month | Split | XGBoost | ElasticNet | DecisionTree | KNN | Lasso |
|---|---|---|---|---|---|---|
| 2016-10 | val | 0.32 | 0.54 | 0.07 | 0.02 | 0.04 |
| 2016-11 | val | 0.37 | 0.44 | 0.10 | 0.03 | 0.05 |
| **2016-12** | val | **0.70** | **0.16** | 0.08 | 0.05 | 0.01 |
| 2017-01 | val | 0.35 | 0.52 | 0.08 | 0.02 | 0.02 |
| 2017-02 | val | 0.35 | 0.44 | 0.11 | 0.06 | 0.04 |
| 2017-03 | test | 0.42 | 0.38 | 0.12 | 0.04 | 0.04 |
| 2017-04 | test | 0.47 | 0.37 | 0.10 | 0.03 | 0.04 |
| 2017-05 | test | 0.50 | 0.37 | 0.08 | 0.02 | 0.03 |
| 2017-06 | test | 0.51 | 0.37 | 0.07 | 0.02 | 0.03 |
| 2017-07 | test | 0.51 | 0.38 | 0.07 | 0.02 | 0.03 |

In the December peak, the meta-learner puts **0.70 of its weight on XGBoost**. In the other validation months XGBoost gets 0.32–0.37, and the linear ElasticNet drops from a baseline of roughly **0.5** (0.44–0.54) to **0.16**. The nonlinear tree ensemble handles the holiday surge, and the smoother linear models carry normal months. So the meta-learner is learning a regime-dependent blend, not one fixed average. KNN and Lasso stay near zero throughout.

![Actual vs predicted (aggregate)](outputs/models/02_actual_vs_predicted_aggregate.png)

### Error by promotion regime (Test MAPE)

| Model | Baseline | High-promo |
|---|---|---|
| Neural Meta-Learner | **15.61%** | **13.98%** |
| Simple Average | 16.48% | 14.64% |
| XGBoost | 16.46% | 14.90% |

The meta-learner is the best model in both regimes.

![Regime error analysis](outputs/models/03_regime_error_analysis.png)

---

## 5. How to Reproduce

**Requirements:** Python 3.12. Place the Kaggle files (`train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, `transactions.csv`, `sample_submission.csv`) in `data/`.

```bash
pip install -r requirements.txt
```

Run the scripts in order from the repository root:

```bash
python src/01_preprocess.py     # -> outputs/panel_38m.parquet (1,036 series x 38 months)
python src/02_eda.py            # -> outputs/eda/*.png, outputs/eda_summary.txt
python src/03_features.py       # -> outputs/{train,val,test}_features.parquet (runs leakage tests; fails loudly)
python src/04_train_stack.py    # ~100 s -> outputs/metrics_summary.csv, test_predictions.parquet, outputs/models/*
```

Seeds are fixed (5-seed meta-learner average), but small numeric differences across hardware and library versions are possible.

### Repository layout
```
data/      Kaggle source CSVs
src/       01_preprocess.py, 02_eda.py, 03_features.py, 04_train_stack.py
outputs/   panel, EDA, features, metrics, predictions, model plots
```
