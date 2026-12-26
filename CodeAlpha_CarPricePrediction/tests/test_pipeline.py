"""Automated tests for AutoValue AI preprocessing, training artifacts, and prediction pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (
    DATASET_PATH,
    IMAGES_DIR,
    MODELS_DIR,
    REFERENCE_YEAR,
    TARGET_COLUMN,
    audit_dataset,
    build_feature_pipeline,
    clean_dataset,
    create_features,
    load_dataset,
    split_features_target,
    validate_dataset,
)


def test_raw_dataset_intact_and_valid():
    df = load_dataset(DATASET_PATH)
    assert df.shape == (301, 9)
    assert int(df.duplicated().sum()) == 2
    assert df["Car_Name"].nunique() == 98
    assert TARGET_COLUMN in df.columns


def test_validate_dataset_missing_columns_raises():
    bad_df = pd.DataFrame({"Car_Name": ["city"], "Year": [2016]})
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataset(bad_df)


def test_validate_dataset_non_numeric_raises():
    df = load_dataset(DATASET_PATH).head(5).copy()
    df["Year"] = df["Year"].astype(object)
    df.loc[df.index[0], "Year"] = "invalid_year"
    with pytest.raises(ValueError, match="non-numeric"):
        validate_dataset(df)


def test_clean_dataset_removes_duplicates_and_invalid_rows():
    raw = load_dataset(DATASET_PATH)
    dirty = raw.copy()
    # Inject invalid target, negative kms, out-of-range year, and selling > present.
    extra = raw.iloc[[0, 1, 2, 3]].copy()
    extra.loc[extra.index[0], "Selling_Price"] = -1.0
    extra.loc[extra.index[1], "Driven_kms"] = -500
    extra.loc[extra.index[2], "Year"] = 2030
    extra.loc[extra.index[3], "Selling_Price"] = extra.loc[extra.index[3], "Present_Price"] + 5.0
    dirty = pd.concat([dirty, extra], ignore_index=True)

    cleaned = clean_dataset(dirty, reference_year=REFERENCE_YEAR)
    assert len(cleaned) == 299
    assert int(cleaned.duplicated().sum()) == 0
    assert (cleaned["Selling_Price"] > 0).all()
    assert (cleaned["Driven_kms"] >= 0).all()
    assert (cleaned["Year"] <= REFERENCE_YEAR).all()
    assert (cleaned["Selling_Price"] <= cleaned["Present_Price"]).all()


def test_clean_dataset_preserves_feature_nans_for_pipeline_imputation():
    raw = load_dataset(DATASET_PATH).head(10).copy()
    raw.loc[raw.index[0], "Driven_kms"] = np.nan
    raw.loc[raw.index[1], "Fuel_Type"] = np.nan
    cleaned = clean_dataset(raw, reference_year=REFERENCE_YEAR)
    assert cleaned["Driven_kms"].isna().sum() == 1
    assert cleaned["Fuel_Type"].isna().sum() == 1


def test_create_features_uses_reference_year_2026():
    raw = load_dataset(DATASET_PATH)
    cleaned = clean_dataset(raw)
    featured = create_features(cleaned, current_year=REFERENCE_YEAR)
    assert "Car_Age" in featured.columns
    assert "Year" not in featured.columns
    assert REFERENCE_YEAR == 2026
    assert (featured["Car_Age"] == 2026 - cleaned["Year"]).all()


def test_split_features_target_prevents_leakage():
    cleaned = clean_dataset(load_dataset(DATASET_PATH))
    X_with, y_with = split_features_target(cleaned, include_present_price=True)
    assert TARGET_COLUMN not in X_with.columns
    assert "Present_Price" in X_with.columns
    assert len(X_with) == len(y_with)

    X_without, y_without = split_features_target(cleaned, include_present_price=False)
    assert TARGET_COLUMN not in X_without.columns
    assert "Present_Price" not in X_without.columns
    assert len(X_without) == len(y_without)


def test_audit_dataset_structure():
    raw = load_dataset(DATASET_PATH)
    audit = audit_dataset(raw, reference_year=REFERENCE_YEAR)
    assert audit["reference_year"] == 2026
    assert audit["original_records"] == 301
    assert audit["cleaned_records"] == 299
    assert audit["invalid_checks"]["duplicate_rows_raw"] == 2
    assert "outliers_iqr_1_5" in audit
    assert "Driven_kms" in audit["outliers_iqr_1_5"]


def test_feature_pipeline_handles_unseen_and_missing_values():
    cleaned = clean_dataset(load_dataset(DATASET_PATH))
    X, y = split_features_target(cleaned, include_present_price=True)
    for strategy in ["infrequent_ohe", "target"]:
        pipe = build_feature_pipeline(
            include_present_price=True,
            scaler="standard",
            car_name_strategy=strategy,
            add_model_family=True,
        )
        transformed = pipe.fit_transform(X, y)
        assert transformed.shape[0] == len(X)
        assert not np.isnan(transformed).any()

        # Unseen car model + messy whitespace + missing numeric value should not crash.
        sample = pd.DataFrame(
            [
                {
                    "Car_Name": "  FutureConcept   EV  ",
                    "Year": 2017,
                    "Present_Price": np.nan,
                    "Driven_kms": 22000,
                    "Fuel_Type": "Electric",
                    "Selling_type": "Dealer",
                    "Transmission": "Automatic",
                    "Owner": 0,
                }
            ]
        )
        sample_out = pipe.transform(sample)
        assert sample_out.shape == (1, transformed.shape[1])
        assert not np.isnan(sample_out).any()


def test_saved_model_artifacts_and_predictions():
    expected_models = [
        "best_model.joblib",
        "best_model_with_present_price.joblib",
        "best_model_without_present_price.joblib",
        "preprocessor.joblib",
        "preprocessor_without_present_price.joblib",
        "model_metrics.json",
        "training_metadata.json",
        "error_analysis.csv",
    ]
    for filename in expected_models:
        assert (MODELS_DIR / filename).exists(), f"Missing artifact: {filename}"

    metrics = json.loads((MODELS_DIR / "model_metrics.json").read_text(encoding="utf-8"))
    assert metrics["reference_year"] == 2026
    assert len(metrics["scenarios"]["with_present_price"]["results"]) == 6
    assert len(metrics["scenarios"]["without_present_price"]["results"]) == 6

    model_with = joblib.load(MODELS_DIR / "best_model_with_present_price.joblib")
    model_without = joblib.load(MODELS_DIR / "best_model_without_present_price.joblib")

    sample_with = pd.DataFrame(
        [
            {
                "Car_Name": "ciaz",
                "Year": 2016,
                "Present_Price": 9.85,
                "Driven_kms": 25000,
                "Fuel_Type": "Petrol",
                "Selling_type": "Dealer",
                "Transmission": "Manual",
                "Owner": 0,
            }
        ]
    )
    sample_without = sample_with.drop(columns=["Present_Price"])

    pred_with = float(model_with.predict(sample_with)[0])
    pred_without = float(model_without.predict(sample_without)[0])
    assert np.isfinite(pred_with) and pred_with > 0
    assert np.isfinite(pred_without) and pred_without > 0
    # Sanity: same car with identical inputs should yield broadly comparable predictions.
    assert abs(pred_with - pred_without) < 5.0


def test_explainability_images_generated():
    expected_images = [
        "eda_overview.png",
        "model_comparison.png",
        "scenario_comparison.png",
        "feature_importance.png",
        "actual_vs_predicted.png",
        "residual_distribution.png",
        "prediction_error_analysis.png",
    ]
    for filename in expected_images:
        img_path = IMAGES_DIR / filename
        assert img_path.exists(), f"Missing plot: {filename}"
        assert img_path.stat().st_size > 10_000, f"Plot appears empty: {filename}"
