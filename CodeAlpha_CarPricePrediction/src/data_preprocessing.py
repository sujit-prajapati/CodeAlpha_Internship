"""Data loading, validation, auditing, and leak-free preprocessing for AutoValue AI."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler, TargetEncoder

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT_DIR / "dataset" / "car data.csv"
IMAGES_DIR = ROOT_DIR / "images"
MODELS_DIR = ROOT_DIR / "models"

REFERENCE_YEAR = 2026
MIN_VALID_YEAR = 1990
RANDOM_STATE = 42

TARGET_COLUMN = "Selling_Price"

NUMERIC_FEATURES = [
    "Year",
    "Present_Price",
    "Driven_kms",
    "Owner",
]

ENGINEERED_NUMERIC_FEATURES = [
    "Present_Price",
    "Driven_kms",
    "Owner",
    "Car_Age",
]

ENGINEERED_NUMERIC_FEATURES_NO_PRESENT = [
    "Driven_kms",
    "Owner",
    "Car_Age",
]

CATEGORICAL_FEATURES = [
    "Car_Name",
    "Fuel_Type",
    "Selling_type",
    "Transmission",
]

LOW_CARDINALITY_FEATURES = [
    "Fuel_Type",
    "Selling_type",
    "Transmission",
]

HIGH_CARDINALITY_FEATURES = [
    "Car_Name",
]

REQUIRED_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]

# Columns kept when using the raw-name + brand feature path.
TWO_WHEELER_BRANDS = {
    "activa",
    "bajaj",
    "hero",
    "honda",
    "hyosung",
    "ktm",
    "mahindra",
    "royal enfield",
    "suzuki",
    "tvs",
    "um",
    "yamaha",
}

MULTI_WORD_PREFIXES = (
    "royal enfield",
    "hero honda",
)


def normalize_text(value: Any) -> Any:
    """Trim and collapse repeated whitespace in string values while preserving NaN."""
    if pd.isna(value):
        return np.nan
    text = re.sub(r"\s+", " ", str(value).strip())
    return text if text else np.nan


def normalize_car_key(value: Any) -> Any:
    """Canonical lowercase key for Car_Name to unify spacing and casing quirks."""
    norm = normalize_text(value)
    if pd.isna(norm):
        return np.nan
    return norm.lower()


def extract_model_family(car_name: Any) -> str:
    """Extract a coarse manufacturer/family token from Car_Name without external data.

    Uses only the text present in Car_Name to give models a lower-cardinality signal
    alongside Car_Name itself (especially useful when Present_Price is unavailable).
    """
    key = normalize_car_key(car_name)
    if pd.isna(key):
        return "unknown"

    # Unify Activa variants (e.g. "activa 3g" and "honda activa 4g").
    if key.startswith("activa"):
        return "honda"

    for prefix in MULTI_WORD_PREFIXES:
        if key.startswith(prefix):
            return prefix

    return key.split(" ", maxsplit=1)[0]


class CarFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leak-free scikit-learn transformer for row-wise feature engineering.

    - Normalizes whitespace in categorical columns.
    - Derives `Car_Age = reference_year - Year` and drops `Year` (if present).
    - Optionally derives `Model_Family` from `Car_Name`.
    - Normalizes `Car_Name` to lowercase canonical form to reduce duplicate spellings
      such as 'Bajaj Pulsar  NS 200' vs 'Bajaj Pulsar NS 200'.
    """

    def __init__(
        self,
        reference_year: int = REFERENCE_YEAR,
        add_model_family: bool = False,
        canonicalize_car_name: bool = True,
    ) -> None:
        self.reference_year = reference_year
        self.add_model_family = add_model_family
        self.canonicalize_car_name = canonicalize_car_name

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CarFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data = X.copy()

        for col in CATEGORICAL_FEATURES:
            if col in data.columns:
                data[col] = data[col].map(normalize_text)

        if "Car_Name" in data.columns:
            if self.add_model_family:
                data["Model_Family"] = data["Car_Name"].map(extract_model_family)
            if self.canonicalize_car_name:
                data["Car_Name"] = data["Car_Name"].map(normalize_car_key)

        if "Year" in data.columns:
            year_numeric = pd.to_numeric(data["Year"], errors="coerce")
            data["Car_Age"] = self.reference_year - year_numeric
            data = data.drop(columns=["Year"])

        return data


def load_dataset(path: str | Path = DATASET_PATH) -> pd.DataFrame:
    """Load and validate the original car dataset without modifying the CSV file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    validate_dataset(df, require_target=True)
    return df


def validate_dataset(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Validate required columns and data types.

    Raises ValueError if required columns are missing or numeric columns contain
    unparseable non-numeric strings. Missing values (NaN) are allowed here so they
    can be audited and imputed cleanly inside the scikit-learn pipeline.
    """
    required = list(REQUIRED_COLUMNS) if require_target else (NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    missing_columns = set(required) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    numeric_to_check = list(NUMERIC_FEATURES) + ([TARGET_COLUMN] if require_target else [])
    for col in numeric_to_check:
        if col in df.columns:
            non_null_before = df[col].notna().sum()
            converted = pd.to_numeric(df[col], errors="coerce")
            non_null_after = converted.notna().sum()
            if non_null_after < non_null_before:
                raise ValueError(
                    f"Column '{col}' contains {non_null_before - non_null_after} "
                    "non-numeric value(s)."
                )

    return df


def detect_outliers_iqr(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    multiplier: float = 1.5,
) -> dict[str, dict[str, Any]]:
    """Compute IQR-based outlier bounds and counts for numeric columns."""
    target_cols = columns or [
        col for col in ["Selling_Price", "Present_Price", "Driven_kms", "Year", "Owner"]
        if col in df.columns
    ]

    report: dict[str, dict[str, Any]] = {}
    for col in target_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            report[col] = {
                "count": 0,
                "lower_bound": None,
                "upper_bound": None,
                "min": None,
                "max": None,
            }
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        outlier_mask = (series < lower) | (series > upper)

        report[col] = {
            "count": int(outlier_mask.sum()),
            "pct": round(float(outlier_mask.mean() * 100), 2),
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower_bound": round(lower, 4),
            "upper_bound": round(upper, 4),
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
        }

    return report


def clean_dataset(
    df: pd.DataFrame,
    reference_year: int = REFERENCE_YEAR,
    min_valid_year: int = MIN_VALID_YEAR,
) -> pd.DataFrame:
    """Clean duplicate records, whitespace quirks, and invalid target/domain values.

    Feature missing values (e.g. NaN in Driven_kms or Fuel_Type) are intentionally
    preserved so they are imputed strictly inside the scikit-learn pipeline after
    train/test splitting (preventing preprocessing leakage).
    """
    validate_dataset(df, require_target=True)
    cleaned = df.copy()

    # Coerce numeric columns cleanly.
    for col in NUMERIC_FEATURES + [TARGET_COLUMN]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Trim and normalize whitespace in string categorical columns.
    for col in CATEGORICAL_FEATURES:
        cleaned[col] = cleaned[col].map(normalize_text)

    # Remove exact duplicate rows.
    cleaned = cleaned.drop_duplicates()

    # Remove missing or non-positive targets (invalid Selling_Price).
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN])
    cleaned = cleaned[cleaned[TARGET_COLUMN] > 0]

    # Remove logically impossible values while keeping legitimate NaNs for imputation.
    year_ok = cleaned["Year"].isna() | (
        (cleaned["Year"] >= min_valid_year) & (cleaned["Year"] <= reference_year)
    )
    present_ok = cleaned["Present_Price"].isna() | (cleaned["Present_Price"] > 0)
    kms_ok = cleaned["Driven_kms"].isna() | (cleaned["Driven_kms"] >= 0)
    owner_ok = cleaned["Owner"].isna() | (cleaned["Owner"] >= 0)
    price_order_ok = cleaned["Present_Price"].isna() | (
        cleaned[TARGET_COLUMN] <= cleaned["Present_Price"]
    )

    cleaned = cleaned[year_ok & present_ok & kms_ok & owner_ok & price_order_ok].copy()

    return cleaned.reset_index(drop=True)


def audit_dataset(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame | None = None,
    reference_year: int = REFERENCE_YEAR,
) -> dict[str, Any]:
    """Produce a structured data-quality and outlier audit dictionary."""
    if cleaned_df is None:
        cleaned_df = clean_dataset(raw_df, reference_year=reference_year)

    invalid_checks = {
        "duplicate_rows_raw": int(raw_df.duplicated().sum()),
        "missing_values_raw": {col: int(raw_df[col].isna().sum()) for col in raw_df.columns},
        "total_missing_raw": int(raw_df.isna().sum().sum()),
        "non_positive_selling_price": int((pd.to_numeric(raw_df[TARGET_COLUMN], errors="coerce") <= 0).sum()),
        "non_positive_present_price": int((pd.to_numeric(raw_df["Present_Price"], errors="coerce") <= 0).sum()),
        "negative_driven_kms": int((pd.to_numeric(raw_df["Driven_kms"], errors="coerce") < 0).sum()),
        "negative_owner": int((pd.to_numeric(raw_df["Owner"], errors="coerce") < 0).sum()),
        "out_of_range_year": int(
            (
                (pd.to_numeric(raw_df["Year"], errors="coerce") < MIN_VALID_YEAR)
                | (pd.to_numeric(raw_df["Year"], errors="coerce") > reference_year)
            ).sum()
        ),
        "selling_exceeds_present": int(
            (
                pd.to_numeric(raw_df[TARGET_COLUMN], errors="coerce")
                > pd.to_numeric(raw_df["Present_Price"], errors="coerce")
            ).sum()
        ),
    }

    normalized_car_names = cleaned_df["Car_Name"].map(normalize_car_key).dropna()

    # Flag notable extreme observations for documentation (retained as real vehicles/readings).
    extreme_examples = {
        "highest_present_price": cleaned_df.nlargest(3, "Present_Price")[
            ["Car_Name", "Year", "Selling_Price", "Present_Price", "Driven_kms"]
        ].to_dict(orient="records"),
        "highest_driven_kms": cleaned_df.nlargest(3, "Driven_kms")[
            ["Car_Name", "Year", "Selling_Price", "Present_Price", "Driven_kms"]
        ].to_dict(orient="records"),
    }

    return {
        "reference_year": reference_year,
        "original_records": int(len(raw_df)),
        "original_columns": int(raw_df.shape[1]),
        "cleaned_records": int(len(cleaned_df)),
        "records_removed": int(len(raw_df) - len(cleaned_df)),
        "unique_car_names_raw": int(raw_df["Car_Name"].nunique()),
        "unique_car_names_normalized": int(normalized_car_names.nunique()),
        "singleton_car_names_raw": int((raw_df["Car_Name"].value_counts() == 1).sum()),
        "year_min": int(cleaned_df["Year"].min()),
        "year_max": int(cleaned_df["Year"].max()),
        "car_age_min": int(reference_year - cleaned_df["Year"].max()),
        "car_age_max": int(reference_year - cleaned_df["Year"].min()),
        "invalid_checks": invalid_checks,
        "outliers_iqr_1_5": detect_outliers_iqr(cleaned_df, multiplier=1.5),
        "outliers_iqr_3_0": detect_outliers_iqr(cleaned_df, multiplier=3.0),
        "extreme_examples": extreme_examples,
        "columns": list(raw_df.columns),
        "dtypes": {col: str(dtype) for col, dtype in raw_df.dtypes.items()},
    }


def create_features(
    df: pd.DataFrame,
    current_year: int = REFERENCE_YEAR,
    add_model_family: bool = False,
    canonicalize_car_name: bool = True,
) -> pd.DataFrame:
    """Create engineered features (Car_Age using reference year 2026 by default).

    Drops raw `Year` after deriving `Car_Age`. Preserves `Selling_Price` if present.
    """
    engineer = CarFeatureEngineer(
        reference_year=current_year,
        add_model_family=add_model_family,
        canonicalize_car_name=canonicalize_car_name,
    )
    return engineer.fit_transform(df)


def split_features_target(
    df: pd.DataFrame,
    include_present_price: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate input features (X) and target (y), preventing target leakage."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataframe.")

    drop_cols = [TARGET_COLUMN]
    if not include_present_price and "Present_Price" in df.columns:
        drop_cols.append("Present_Price")

    X = df.drop(columns=drop_cols).copy()
    y = df[TARGET_COLUMN].astype(float).copy()
    return X, y


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    scaler: str | None = None,
    high_cardinality_features: list[str] | None = None,
    car_name_strategy: str = "infrequent_ohe",
    min_frequency: int = 3,
    random_state: int = RANDOM_STATE,
) -> ColumnTransformer:
    """Build a leak-free scikit-learn ColumnTransformer.

    Parameters
    ----------
    numeric_features:
        Numeric column names to impute (median) and optionally scale.
    categorical_features:
        Categorical column names to impute (most_frequent) and encode.
    scaler:
        None, "standard", or "robust". Recommended ("standard" or "robust")
        for regularized linear models.
    high_cardinality_features:
        Subset of `categorical_features` requiring overfitting-aware encoding
        (defaults to `["Car_Name"]` when present).
    car_name_strategy:
        - "infrequent_ohe": OneHotEncoder grouping rare labels (< min_frequency)
          into an infrequent bucket inside each CV fold.
        - "target": Cross-fitted scikit-learn TargetEncoder (zero leakage).
        - "ohe": Standard OneHotEncoder(handle_unknown="ignore").
    min_frequency:
        Minimum category frequency for "infrequent_ohe".
    random_state:
        Seed for cross-fitted TargetEncoder.
    """
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scaler == "standard":
        num_steps.append(("scaler", StandardScaler()))
    elif scaler == "robust":
        num_steps.append(("scaler", RobustScaler()))
    elif scaler is not None:
        raise ValueError(f"Unsupported scaler '{scaler}'. Use None, 'standard', or 'robust'.")

    numeric_pipeline = Pipeline(steps=num_steps)

    if high_cardinality_features is None:
        high_card_cols = [c for c in categorical_features if c in HIGH_CARDINALITY_FEATURES]
    else:
        high_card_cols = [c for c in categorical_features if c in high_cardinality_features]

    low_card_cols = [c for c in categorical_features if c not in high_card_cols]

    transformers: list[tuple[str, Any, list[str]]] = [
        ("numeric", numeric_pipeline, numeric_features),
    ]

    if low_card_cols:
        low_card_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("categorical_low", low_card_pipeline, low_card_cols))

    if high_card_cols:
        if car_name_strategy == "infrequent_ohe":
            high_encoder: Any = OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=min_frequency,
                sparse_output=False,
            )
        elif car_name_strategy == "target":
            high_encoder = TargetEncoder(
                target_type="continuous",
                smooth="auto",
                cv=KFold(n_splits=5, shuffle=True, random_state=random_state),
            )
        elif car_name_strategy == "ohe":
            high_encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            )
        else:
            raise ValueError(
                f"Unsupported car_name_strategy '{car_name_strategy}'. "
                "Use 'infrequent_ohe', 'target', or 'ohe'."
            )

        high_card_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", high_encoder),
            ]
        )
        transformers.append(("categorical_high", high_card_pipeline, high_card_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_feature_pipeline(
    include_present_price: bool = True,
    scaler: str | None = None,
    car_name_strategy: str = "infrequent_ohe",
    min_frequency: int = 3,
    add_model_family: bool = False,
    reference_year: int = REFERENCE_YEAR,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Build an end-to-end preprocessing pipeline starting from raw input columns.

    Accepts DataFrames with raw columns (`Car_Name`, `Year`, [`Present_Price`],
    `Driven_kms`, `Fuel_Type`, `Selling_type`, `Transmission`, `Owner`).
    """
    numeric_cols = (
        list(ENGINEERED_NUMERIC_FEATURES)
        if include_present_price
        else list(ENGINEERED_NUMERIC_FEATURES_NO_PRESENT)
    )
    categorical_cols = list(CATEGORICAL_FEATURES)
    if add_model_family:
        categorical_cols.append("Model_Family")

    preprocessor = build_preprocessor(
        numeric_features=numeric_cols,
        categorical_features=categorical_cols,
        scaler=scaler,
        high_cardinality_features=["Car_Name"],
        car_name_strategy=car_name_strategy,
        min_frequency=min_frequency,
        random_state=random_state,
    )

    return Pipeline(
        steps=[
            (
                "features",
                CarFeatureEngineer(
                    reference_year=reference_year,
                    add_model_family=add_model_family,
                    canonicalize_car_name=True,
                ),
            ),
            ("preprocessor", preprocessor),
        ]
    )


def get_clean_data_summary() -> dict[str, Any]:
    """Convenience helper to load, clean, and audit the default dataset."""
    raw_df = load_dataset()
    cleaned_df = clean_dataset(raw_df)
    return audit_dataset(raw_df, cleaned_df)


if __name__ == "__main__":
    summary = get_clean_data_summary()
    print(f"Reference Year: {summary['reference_year']}")
    print(f"Original records: {summary['original_records']} | Columns: {summary['original_columns']}")
    print(f"Cleaned records: {summary['cleaned_records']} | Removed: {summary['records_removed']}")
    print(
        f"Unique Car_Name (raw -> normalized): "
        f"{summary['unique_car_names_raw']} -> {summary['unique_car_names_normalized']}"
    )
    print(f"Car_Age range: {summary['car_age_min']} to {summary['car_age_max']} years")
