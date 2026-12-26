# AutoValue AI – Intelligent Car Price Prediction System

An end-to-end, production-style machine learning system and interactive **Streamlit** dashboard built for the **CodeAlpha Data Science Internship**.

---

## Key Features

- **Strict Data Validation & Leak-Free Preprocessing (`src/data_preprocessing.py`)**
  - Validates required columns and numeric types without modifying `dataset/car data.csv`.
  - Removes exact duplicates (`301 → 299` records), normalizes whitespace quirks in `Car_Name` (`98` raw names → `97` canonical keys), and filters logically impossible values.
  - Audits missing values and IQR (1.5× / 3.0×) outliers transparently while retaining genuine luxury/high-mileage vehicles for realistic modeling.
  - Engineers `Car_Age = 2026 - Year` (consistent reference year `2026`) and `Model_Family` inside a leak-free scikit-learn `Pipeline`.
  - Handles high-cardinality `Car_Name` carefully via `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=3)` paired with `Model_Family` (justified by a 5-fold CV encoding ablation study).

- **Dual-Scenario Multi-Model Training (`src/train_models.py`)**
  - Compares **6 regression models**: Linear Regression, Ridge Regression, Decision Tree, Random Forest, Gradient Boosting, and Extra Trees.
  - Evaluates **both** scenarios:
    1. **With `Present_Price`** (standard market valuation).
    2. **Without `Present_Price`** (real-world fallback when ex-showroom price is unavailable).
  - Uses reproducible `train_test_split` (`test_size=0.2`, `random_state=42`), hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV`), and **Repeated 5×3 K-Fold Cross-Validation** (`15` folds).
  - Reports **MAE, MSE, RMSE, R² Score, CV R² (± std), and Overfit Gap** and selects winners using `0.6 × RepeatedCV_5x3_R2_mean + 0.4 × Test_R2` (never training accuracy alone).

- **Model Explainability & Diagnostics (`src/explainability.py`)**
  - Generates 7 publication-ready plots saved to `images/`:
    - `eda_overview.png`
    - `model_comparison.png`
    - `scenario_comparison.png`
    - `feature_importance.png`
    - `actual_vs_predicted.png`
    - `residual_distribution.png`
    - `prediction_error_analysis.png`

- **Modern Streamlit Dashboard (`app.py` & `.streamlit/config.toml`)**
  - Responsive light-neutral SaaS design (navy headings, teal accent, collapsible sidebar, mobile/tablet breakpoints).
  - **Dashboard:** Compact intro, 4 KPI cards, dual-scenario model highlights (`Test R²` & `CV R²` distinctly labelled), Selling Price / Fuel Type / Transmission charts, numeric summary table, and expandable methodology & IQR audit report.
  - **Car Price Prediction:** Organized form (`Vehicle Information`, `Vehicle Configuration`, conditional `Price Information`), `Include Present Price` toggle, custom/unseen car model support, live `Car_Age` (`ref. 2026`), input validation, stale-input warning, Indian rupee formatting (`₹12,50,000`), indicative error range (`±Test MAE` — explicitly not a guaranteed prediction interval), value retention %, fallback comparison, and market-position gauge.
  - **Model Comparison:** Test R², Repeated 5×3 CV R², RMSE, MAE, and Overfitting Gap charts across all 6 models and both scenarios, compact tables with hyperparameters in expanders, and the `Car_Name` encoding ablation table.
  - **Explainability & EDA:** Six tabs (*Feature Importance*, *Actual vs Predicted*, *Residual Analysis*, *Error Analysis*, *Model & Scenario Charts*, *Dataset Overview*) with plain-English takeaways and an interactive test-set error explorer.

---

## Verified Model Results

### Scenario 1: With `Present_Price` (Best: **Extra Trees Regressor**)

| Model | Repeated 5×3 CV R² | Test R² | Test RMSE (₹L) | Test MAE (₹L) | Overfit Gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Extra Trees Regressor** | 0.8646 (±0.1277) | **0.8765** | **1.7845** | **0.8451** | +0.1211 |
| Ridge Regression | 0.8881 (±0.0230) | 0.7771 | 2.3968 | 1.3938 | +0.1479 |
| Decision Tree Regressor | 0.8881 (±0.1163) | 0.6602 | 2.9592 | 1.2628 | +0.3392 |
| Linear Regression | 0.8057 (±0.1548) | 0.7197 | 2.6876 | 1.4852 | +0.2298 |
| Random Forest Regressor | 0.8917 (±0.0902) | 0.5662 | 3.3437 | 1.3607 | +0.4140 |
| Gradient Boosting Regressor | 0.9079 (±0.0783) | 0.5546 | 3.3881 | 1.3533 | +0.4398 |

### Scenario 2: Without `Present_Price` (Best: **Gradient Boosting Regressor**)

| Model | Repeated 5×3 CV R² | Test R² | Test RMSE (₹L) | Test MAE (₹L) | Overfit Gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Gradient Boosting Regressor** | **0.8011 (±0.2130)** | 0.8859 | 1.7149 | 0.9428 | +0.0832 |
| Extra Trees Regressor | 0.7365 (±0.2287) | 0.8950 | 1.6450 | 0.8600 | +0.1029 |
| Random Forest Regressor | 0.7887 (±0.2097) | 0.8449 | 1.9991 | 0.9767 | +0.1227 |
| Ridge Regression | 0.7115 (±0.1882) | 0.7879 | 2.3383 | 1.3978 | +0.0691 |
| Decision Tree Regressor | 0.6754 (±0.2405) | 0.7822 | 2.3691 | 1.2072 | +0.1974 |
| Linear Regression | 0.6880 (±0.2011) | 0.7578 | 2.4984 | 1.3807 | +0.1502 |

> **Key Engineering Insight:** With `299` unique records, a single extreme `fortuner 2017` (`Selling_Price = ₹33.0L`, `Present_Price = ₹36.23L`, `6,000 km`) landed in the holdout test split (`random_state=42`) while older Fortuners (`≤ ₹23.5L`) and the single `land cruiser` (`₹35.0L`, `Present = ₹92.6L`) remained in training. Using Repeated 5×3 CV exposes the true generalization stability across splits — Gradient Boosting and Random Forest lead across CV folds, while Extra Trees interpolates most smoothly on the extreme holdout record.

---

## Project Structure

```text
CodeAlpha_CarPricePrediction/
├── .streamlit/
│   └── config.toml
├── dataset/
│   └── car data.csv
├── images/
│   ├── eda_overview.png
│   ├── model_comparison.png
│   ├── scenario_comparison.png
│   ├── feature_importance.png
│   ├── actual_vs_predicted.png
│   ├── residual_distribution.png
│   └── prediction_error_analysis.png
├── models/
│   ├── best_model.joblib
│   ├── best_model_with_present_price.joblib
│   ├── best_model_without_present_price.joblib
│   ├── preprocessor.joblib
│   ├── preprocessor_without_present_price.joblib
│   ├── model_metrics.json
│   ├── training_metadata.json
│   └── error_analysis.csv
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── train_models.py
│   └── explainability.py
├── tests/
│   └── test_pipeline.py
├── app.py
├── requirements.txt
└── README.md
```

---

## How to Run

```bash
cd C:\Users\ACER\Desktop\CodeAlpha_Internship\CodeAlpha_CarPricePrediction

# 1. Install dependencies (if needed)
pip install -r requirements.txt

# 2. Train, tune, evaluate & save all models
python -m src.train_models

# 3. Generate explainability visualizations
python -m src.explainability

# 4. Run automated test suite
pytest -v

# 5. Launch the Streamlit dashboard (optional: --server.port 8502)
streamlit run app.py
```
