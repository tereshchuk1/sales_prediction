# Sales Prediction

Forecasting monthly sales per shop–item pair from daily historical sales data of a Russian retail chain.

## Problem

Given daily sales records from January 2013 to October 2015 (34 months), predict the total number of units sold for each (shop, item) pair in the following month.

## Data

Place the five CSV files in the `data/` folder

| File | Description |
|---|---|
| `sales_train.csv` | Daily sales: `date`, `date_block_num`, `shop_id`, `item_id`, `item_price`, `item_cnt_day` |
| `test.csv` | (shop, item) pairs to predict: `ID`, `shop_id`, `item_id` |
| `items.csv` | `item_id`, `item_name`, `item_category_id` |
| `shops.csv` | `shop_id`, `shop_name` |
| `item_categories.csv` | `item_category_id`, `item_category_name` |

Key columns:

- `date_block_num` is a consecutive month index (0 = January 2013, 33 = October 2015).
- `item_cnt_day` is the number of units sold per day; its monthly sum per (shop, item) is the **target**.
- `item_price` is the current price of an item.

Size: 2,935,849 daily records, 60 shops, 22,170 items (21,807 of them sold), 84 categories.

## Project structure

```
sales_prediction/
├── data/                        # raw CSV files, features.parquet, holdout.parquet (git-ignored)
├── notebooks/                   # EDA, DQC & ETL
├── models/                      # trained final model (git-ignored)
├── reports/                     # experiment output: metrics, plots, SHAP, error analysis
├── src/sales_prediction/
│   ├── cleaning.py              # RawData (load + DQC checks), DataCleaner
│   ├── features.py              # FeatureBuilder, FeaturePipeline
│   ├── split.py                 # ChronologicalSplitter, MonthTimeSeriesSplit, Preprocessor
│   ├── validation.py            # Validator, rmse, ValidationResult
│   ├── models.py                # baselines, Linear Regression, SVR, MLP, Random Forest, XGBoost
│   ├── tuning.py                # HyperoptTuner
│   ├── analysis.py              # BorutaSelector, FeatureSelector, ShapExplainer, ErrorAnalysis
│   ├── plots.py                 # prediction vs actual, residuals
│   └── experiment.py            # ModelSelectionExperiment
├── tests/                       # leakage tests
├── pyproject.toml               # dependencies (managed with uv)
├── uv.lock
├── .pre-commit-config.yaml      # pre-commit hooks (including ruff)
└── README.md
```

## Setup

```powershell
git clone https://github.com/tereshchuk1/sales_prediction.git
cd sales_prediction

# create .venv and install dependencies
uv sync

# enable pre-commit hooks
uv run pre-commit install
```

## Run

```powershell
# raw csv -> data/features.parquet, data/holdout.parquet
uv run sales-prediction

# model comparison + tuning + feature selection + analysis + submission (more than 1.5 hours)
uv run python -m sales_prediction.experiment --trials 8 --submission --final-model mlp

# leakage tests
uv run pytest
```

Without `--final-model` the model with the lowest holdout RMSE is taken.

## Validation

| Part | Months | Used for |
|---|---|---|
| CV, 3 folds | train: 12 previous months, validation: 30 / 31 / 32 | model comparison, feature selection |
| Tuning CV, 2 folds | validation: 31 / 32 | hyperparameter search with Hyperopt (TPE) |
| Holdout | train 21-32, validation 33 | choosing the final model, feature selection, error analysis |
| Test | 34 | Kaggle submission (no target) |

- Splits are by month (`MonthTimeSeriesSplit`)
- Sliding window of 12 months: every fold has about the same train size and one full seasonal cycle.
- Every feature of month b uses only months < b; the current month price is dropped.
- `Preprocessor` (medians, scaler, encoders) is fitted inside each fold on the train part only.
- Metric: RMSE with predictions clipped to [0, 20], only on the (shop, item) pairs of the test file.

## Models

Every model is a class with `fit(train_df)` / `predict(df)` and owns its preprocessing.

| Model | Notes |
|---|---|
| `LastMonthBaseline` | prediction = sales of the pair last month |
| `LastYearBaseline` | prediction = sales of the pair in the same month a year ago |
| `RecentMeanBaseline` | prediction = mean sales of the pair over the last 3 months |
| `LinearRegressionModel` | OLS / ridge, scaled features, one-hot categories |
| `SVRModel` | RBF kernel approximated with Nystroem + linear SVR (exact SVR is O(n²) and does not fit 3M rows), 200k sampled rows |
| `MLPModel` | small neural network, scaled features, one-hot categories, 1M sampled rows, early stopping |
| `RandomForestModel` | 1M sampled rows, each tree sees `max_samples` of them |
| `XGBoostModel` | histogram trees, native NaN handling, all rows |

## Results

RMSE, tuned parameters (`reports/model_comparison.csv`, `reports/best_params.json`):

| Model | CV default | CV tuned (weighted mean ± std) | fold 30 | fold 31 | fold 32 | holdout 33 |
|---|---|---|---|---|---|---|
| Linear Regression (ridge α=100) | 0.9713 | 0.9699 ± 0.093 | 0.8237 | 0.9225 | 1.0502 | 0.8833 |
| **MLP (final)** | 0.9298 | 0.9270 ± 0.066 | 0.8308 | 0.8817 | 0.9892 | **0.9024** |
| Random Forest | 0.9153 | 0.9153 ± 0.070 | 0.8015 | 0.8847 | 0.9736 | 0.9063 |
| XGBoost | 0.9110 | 0.9081 ± 0.068 | 0.7994 | 0.8755 | 0.9660 | 0.9216 |
| SVR | 1.1652 | 1.1106 ± 0.076 | 0.9900 | 1.0717 | 1.1767 | 0.9467 |
| Baseline (mean of 3 months) | 1.0867 | 1.0867 ± 0.099 | 0.9502 | 1.0088 | 1.1842 | 0.9491 |
| Baseline (last month) | 1.1541 | 1.1541 ± 0.090 | 1.0292 | 1.0853 | 1.2415 | 1.0843 |
| Baseline (same month last year) | 1.5510 | 1.5510 ± 0.060 | 1.4487 | 1.5858 | 1.5618 | 1.3510 |

- CV mean is weighted (1, 2, 3 for months 30, 31, 32). The holdout is all 214,200 pairs of the test file; 46,578 of them were not in the October data and have 0 sales.
- MLP is the final model: 0.9024 on the holdout. Linear Regression is lower there (0.8833), but only because of items never sold before (7% of the pairs): without them MLP has 0.8281 and Linear Regression 0.8962.
- XGBoost is the best model by CV in every fold (0.9081 against 0.9270 for MLP), but it is worse than MLP on the holdout (0.9216).
- Error grows from fold 30 to fold 32 for all models except the last-year baseline: the later months are harder.
