"""Data loading, inspection, validation, and preprocessing for dataset/Iris.csv."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_IMAGES_DIR = PROJECT_ROOT / "images"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_DATASET_PATH = DEFAULT_DATASET_DIR / "Iris.csv"
DEFAULT_MODEL_PATH = DEFAULT_MODELS_DIR / "best_model.pkl"

ID_COLUMN = "Id"
FEATURE_COLUMNS: list[str] = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm",
]
FEATURE_LABELS: dict[str, str] = {
    "SepalLengthCm": "Sepal Length (cm)",
    "SepalWidthCm": "Sepal Width (cm)",
    "PetalLengthCm": "Petal Length (cm)",
    "PetalWidthCm": "Petal Width (cm)",
}
TARGET_COLUMN = "Species"
SPECIES_NAMES: list[str] = [
    "Iris-setosa",
    "Iris-versicolor",
    "Iris-virginica",
]


def ensure_output_directories() -> None:
    """Create images/ and models/ output directories if they do not exist."""
    for directory in (DEFAULT_IMAGES_DIR, DEFAULT_MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def load_dataset(csv_path: Path | str = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load the original CodeAlpha dataset/Iris.csv without modifying or replacing it."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Original dataset not found at '{path}'. "
            "Please place the CodeAlpha-provided Iris.csv inside the dataset/ folder. "
            "No replacement dataset will be downloaded or generated."
        )

    df = pd.read_csv(path)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset at '{path}' is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    if df.empty:
        raise ValueError(f"Dataset at '{path}' is empty.")

    return df


def get_feature_ranges(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Compute observed (min, max) ranges for each measurement column."""
    return {
        col: (float(df[col].min()), float(df[col].max()))
        for col in FEATURE_COLUMNS
    }


def get_data_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Return data quality metrics, duplicates (with/without Id), and statistics."""
    subset_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "missing_total": int(df.isnull().sum().sum()),
        "duplicate_count_all": int(df.duplicated().sum()),
        "duplicate_count_features": int(df.duplicated(subset=subset_cols).sum()),
        "duplicate_rows_features": df[df.duplicated(subset=subset_cols, keep=False)].copy(),
        "species_counts": df[TARGET_COLUMN].value_counts().to_dict(),
        "describe": df[FEATURE_COLUMNS].describe().round(4),
        "feature_ranges": get_feature_ranges(df),
    }


def print_dataset_overview(df: pd.DataFrame) -> dict[str, Any]:
    """Display comprehensive exploration details of dataset/Iris.csv."""
    summary = get_data_summary(df)
    print("\n=== First 5 Records ===")
    print(df.head(5).to_string(index=False))

    print("\n=== Last 5 Records ===")
    print(df.tail(5).to_string(index=False))

    print("\n=== Dataset Dimensions & Schema ===")
    print(f"Total Rows: {summary['shape'][0]} | Total Columns: {summary['shape'][1]}")
    print("Column Names and Data Types:")
    for col, dtype in summary["dtypes"].items():
        print(f"  - {col}: {dtype}")

    print("\n=== Missing Values ===")
    for col, count in summary["missing_values"].items():
        print(f"  - {col}: {count}")

    print("\n=== Duplicate Records ===")
    print(f"Exact duplicates (including {ID_COLUMN}): {summary['duplicate_count_all']}")
    print(
        "Measurement + Species duplicates (excluding "
        f"{ID_COLUMN}): {summary['duplicate_count_features']}"
    )
    if summary["duplicate_count_features"] > 0:
        print(summary["duplicate_rows_features"].to_string(index=False))
        print(
            "Note: Original records are kept intact so dataset/Iris.csv remains unmodified."
        )

    print("\n=== Species Distribution ===")
    for species in SPECIES_NAMES:
        print(f"  - {species}: {summary['species_counts'].get(species, 0)}")

    print("\n=== Statistical Summary (Numerical Features) ===")
    print(summary["describe"].to_string())

    # NumPy summary check for transparency
    print("\n=== Observed Feature Ranges (NumPy min / max) ===")
    for col in FEATURE_COLUMNS:
        values = df[col].to_numpy(dtype=float)
        print(
            f"  - {col}: min={np.min(values):.2f} cm, max={np.max(values):.2f} cm, "
            f"mean={np.mean(values):.2f} cm, median={np.median(values):.2f} cm"
        )

    return summary


def split_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the four numerical features (X) and Species target (y).

    The 'Id' column is intentionally excluded to prevent target leakage.
    """
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for split: {missing}")

    if df[FEATURE_COLUMNS].isnull().any().any() or df[TARGET_COLUMN].isnull().any():
        raise ValueError("Dataset contains missing values. Handle them before modeling.")

    X = df[FEATURE_COLUMNS].astype(float).copy()
    y = df[TARGET_COLUMN].astype(str).copy()
    return X, y


def split_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a reproducible stratified train-test split (default 80:20)."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be strictly between 0 and 1.")

    X, y = split_features_and_target(df)
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def _validate_single_measurement(name: str, value: Any) -> float:
    """Validate that one measurement is a finite positive number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a numeric value, got {type(value).__name__}.")

    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if numeric_value <= 0:
        raise ValueError(f"{name} must be greater than 0, got {numeric_value}.")

    return numeric_value


def check_out_of_range_warnings(
    measurements: dict[str, float],
    feature_ranges: dict[str, tuple[float, float]] | None = None,
) -> list[str]:
    """Return warning messages for any measurement outside observed dataset ranges."""
    ranges = feature_ranges
    if ranges is None:
        if not DEFAULT_DATASET_PATH.exists():
            return []
        ranges = get_feature_ranges(load_dataset(DEFAULT_DATASET_PATH))

    warnings: list[str] = []
    for col in FEATURE_COLUMNS:
        if col in measurements and col in ranges:
            low, high = ranges[col]
            val = measurements[col]
            if val < low or val > high:
                label = FEATURE_LABELS[col]
                warnings.append(
                    f"{label} ({val:.2f}) is outside the observed dataset range "
                    f"[{low:.2f}, {high:.2f}]. Prediction may be less reliable."
                )
    return warnings


def validate_flower_measurements(
    sepal_length: Any,
    sepal_width: Any,
    petal_length: Any,
    petal_width: Any,
) -> pd.DataFrame:
    """Validate four flower measurements and return a single-row DataFrame."""
    values = {
        "SepalLengthCm": _validate_single_measurement("SepalLengthCm", sepal_length),
        "SepalWidthCm": _validate_single_measurement("SepalWidthCm", sepal_width),
        "PetalLengthCm": _validate_single_measurement("PetalLengthCm", petal_length),
        "PetalWidthCm": _validate_single_measurement("PetalWidthCm", petal_width),
    }
    return pd.DataFrame([values], columns=FEATURE_COLUMNS)


def validate_feature_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a DataFrame of flower measurements for batch prediction."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input DataFrame must contain at least one row.")
    if list(df.columns) != FEATURE_COLUMNS:
        raise ValueError(
            f"Input DataFrame must have exact columns {FEATURE_COLUMNS}, "
            f"got {list(df.columns)}."
        )

    validated_rows: list[dict[str, float]] = []
    for row_idx, row in df.iterrows():
        try:
            validated_rows.append(
                {
                    col: _validate_single_measurement(col, row[col])
                    for col in FEATURE_COLUMNS
                }
            )
        except ValueError as exc:
            raise ValueError(f"Invalid value in row {row_idx}: {exc}") from exc

    return pd.DataFrame(validated_rows, columns=FEATURE_COLUMNS)


def main() -> None:
    """Load and inspect dataset/Iris.csv without modifying it."""
    df = load_dataset(DEFAULT_DATASET_PATH)
    print(f"Successfully loaded original dataset from: {DEFAULT_DATASET_PATH.resolve()}")
    print_dataset_overview(df)


if __name__ == "__main__":
    main()
