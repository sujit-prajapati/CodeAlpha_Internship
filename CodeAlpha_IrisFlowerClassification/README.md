# CodeAlpha Iris Flower Classification – Portfolio Web Application

A polished, end-to-end **Streamlit Data Science Dashboard** for **CodeAlpha Data Science Internship – Task 1: Iris Flower Classification**. It uses the untouched original `dataset/Iris.csv`, enforces **CV-only model selection** (zero test-set leakage), reports **multiclass One-vs-Rest ROC-AUC**, and provides interactive exploration, real-time predictions with history, and downloadable reports.

## Key Features
- **Home Dashboard:** Compact purple-blue hero banner, 5 equal-height KPI cards, 5-step ML workflow strip, dataset & active model summary cards, species distribution chart, and quick navigation.
- **Dataset Explorer:** Interactive search, species filter, Sepal & Petal length range sliders, first/last rows, column descriptions & schema, statistical summary, strictly separated duplicate counts (`0` incl. `Id`, `3` excl. `Id`), and **Download Original `Iris.csv` / Filtered CSV**.
- **Exploratory Data Analysis (5 Tabs):** Species Distribution (count + percentage), Feature Distributions (2×2), Feature Relationships (scatter + pair plot), Feature Comparison (box + violin + summary table), and Correlation Analysis.
- **Model Training:** Compares Logistic Regression, KNN, Decision Tree, and SVM using stratified 80:20 split, `StandardScaler` inside Scikit-learn `Pipeline`, and **5-fold training CV selection ONLY** (test set is never used for selection).
- **Model Evaluation:** Clearly separates **Stage 1: Training Cross-Validation** from **Stage 2: Final Held-Out Test Performance**, with Accuracy, Precision, Recall, F1-Score, **Multiclass OvR ROC-AUC & ROC curves**, Confusion Matrix, Classification Report, Actual vs. Predicted table, and **Downloadable Evaluation Report (`.txt`) & Comparison Table (`.csv`)**.
- **Predict Iris:** 4 validated measurement inputs, 3 species presets, **Reset** button, botanical species illustration, class probabilities, out-of-range warnings, feature-average explanation, **Session Prediction History** (`Clear History`), **Download Prediction Report (CSV)**, and **Model Information** panel.
- **About Project:** Problem statement, internship metadata, modular architecture, and conclusion.

## Dataset Description
- **File:** `dataset/Iris.csv` *(original CodeAlpha CSV, untouched)*
- **Dimensions:** `150` rows × `6` columns (`Id`, `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`, `Species`)
- **Missing values:** `0` across all columns
- **Duplicates:** `0` exact duplicates (including `Id`); `3` measurement + species duplicates excluding `Id` (`Id` 10/35/38 for `Iris-setosa` and `Id` 102/143 for `Iris-virginica`)
- **Role of `Id`:** Retained as a record identifier in exploration; **excluded from ML input features** to prevent target leakage.

## Model Performance Results (Verified)
**Split:** Stratified 80% train (`120`) / 20% test (`30`)`random_state=42`.    
**Selection Rule (CV-Only, No Test Leakage):** Highest **5-fold training CV Mean Accuracy**, then **CV Mean F1**, then lowest **CV Std**.

| Model | CV Mean Acc | CV Std | CV Mean F1 | Test Acc | Precision | Recall | F1-Score | Test ROC-AUC (OvR) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Support Vector Machine** *(Selected)* | **0.9667** | **0.0167** | **0.9665** | **0.9667** | **0.9697** | **0.9667** | **0.9666** | **0.9967** |
| Logistic Regression | 0.9583 | 0.0264 | 0.9580 | 0.9333 | 0.9333 | 0.9333 | 0.9333 | 0.9967 |
| K-Nearest Neighbors | 0.9583 | 0.0264 | 0.9580 | 0.9333 | 0.9444 | 0.9333 | 0.9327 | 0.9933 |
| Decision Tree | 0.9417 | 0.0204 | 0.9410 | 0.9333 | 0.9333 | 0.9333 | 0.9333 | 0.9733 |

## Technologies Used
- **Python** 3.12.10 · **Streamlit** 1.69.0 · **Plotly** 7.3.0
- **Pandas** 3.0.6 · **NumPy** 2.5.3 · **Scikit-learn** 1.9.1
- **Matplotlib** 3.11.2 · **Seaborn** 0.13.2 · **Joblib** 1.6.0 · **Pytest** 9.2.0

## Project Structure
```text
CodeAlpha_IrisFlowerClassification/
├── .streamlit/config.toml
├── dataset/Iris.csv
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── predict.py
├── models/best_model.pkl
├── images/
│   ├── iris_setosa.png, iris_versicolor.png, iris_virginica.png
│   ├── species_distribution.png
│   ├── sepal_length_comparison.png, sepal_width_comparison.png
│   ├── petal_length_comparison.png, petal_width_comparison.png
│   ├── feature_boxplots.png, feature_distributions.png
│   ├── pairplot.png, correlation_heatmap.png
│   └── model_comparison.png, confusion_matrix.png
├── tests/test_model.py
├── app.py
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation & Run (Windows PowerShell)
```powershell
git clone https://github.com/sujit-prajapati/CodeAlpha_IrisFlowerClassification.git
cd CodeAlpha_IrisFlowerClassification
python -m pip install -r requirements.txt

# Launch the interactive Streamlit web application
streamlit run app.py
```

Open **`http://localhost:8501`** in your browser.

```powershell
# Terminal CLI menu or full pipeline
python main.py
python main.py --run-all

# Automated test suite (22 passed)
python -m pytest -v
```

## Visualizations & Species Illustrations
| Iris Setosa | Iris Versicolor | Iris Virginica |
| :---: | :---: | :---: |
| ![Iris Setosa](images/iris_setosa.png) | ![Iris Versicolor](images/iris_versicolor.png) | ![Iris Virginica](images/iris_virginica.png) |

![Model Comparison](images/model_comparison.png)
![Confusion Matrix](images/confusion_matrix.png)
![Pair Plot](images/pairplot.png)
![Correlation Heatmap](images/correlation_heatmap.png)

## Conclusion
Using strict CV-only model selection on the original CodeAlpha `dataset/Iris.csv`, **Support Vector Machine (RBF)** achieved the best training cross-validation performance (**0.9667** mean accuracy, **0.9665** mean F1, **±0.0167** std) and generalized to **96.67% test accuracy (`29/30`)** with **0.9967 macro OvR ROC-AUC** on the held-out test set. All **22** automated Pytest tests pass.

---
**Author:** Sujit Prajapati — [GitHub](https://github.com/sujit-prajapati) | [Repository](https://github.com/sujit-prajapati/CodeAlpha_IrisFlowerClassification)
