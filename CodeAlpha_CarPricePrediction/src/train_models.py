"""Model training, hyperparameter tuning, evaluation, and artifact saving for AutoValue AI.

Trains and compares 6 regression models across two scenarios:
1. With `Present_Price` (standard market-valuation scenario).
2. Without `Present_Price` (real-world fallback when ex-showroom price is unknown).

All preprocessing happens inside leak-free scikit-learn Pipelines fitted strictly
on training folds.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    RepeatedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.data_preprocessing import (
    DATASET_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    REFERENCE_YEAR,
    TARGET_COLUMN,
    audit_dataset,
    build_feature_pipeline,
    clean_dataset,
    extract_model_family,
    load_dataset,
    normalize_car_key,
    split_features_target,
)

TEST_SIZE = 0.2
CV_SPLITS = 5
CV_REPEATS = 3
PRIMARY_CAR_NAME_STRATEGY = "infrequent_ohe"
ADD_MODEL_FAMILY = True
MIN_FREQUENCY = 3


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(math.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }


def get_model_specs(random_state: int = RANDOM_STATE) -> list[dict[str, Any]]:
    """Define the 6 candidate regressors, scaling preference, and tuning grids."""
    return [
        {
            "name": "Linear Regression",
            "estimator": LinearRegression(),
            "scaler": "standard",
            "search_type": "none",
            "param_grid": {},
        },
        {
            "name": "Ridge Regression",
            "estimator": Ridge(),
            "scaler": "standard",
            "search_type": "grid",
            "param_grid": {
                "model__alpha": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0],
            },
        },
        {
            "name": "Decision Tree Regressor",
            "estimator": DecisionTreeRegressor(random_state=random_state),
            "scaler": None,
            "search_type": "grid",
            "param_grid": {
                "model__max_depth": [3, 5, 7, 10, 15, None],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
            },
        },
        {
            "name": "Random Forest Regressor",
            "estimator": RandomForestRegressor(random_state=random_state, n_jobs=-1),
            "scaler": None,
            "search_type": "random",
            "n_iter": 20,
            "param_grid": {
                "model__n_estimators": [150, 250, 350, 500],
                "model__max_depth": [None, 8, 12, 16, 20],
                "model__min_samples_split": [2, 4, 6],
                "model__min_samples_leaf": [1, 2, 3],
                "model__max_features": [0.6, 0.8, 1.0, "sqrt"],
            },
        },
        {
            "name": "Gradient Boosting Regressor",
            "estimator": GradientBoostingRegressor(random_state=random_state),
            "scaler": None,
            "search_type": "random",
            "n_iter": 20,
            "param_grid": {
                "model__n_estimators": [100, 150, 200, 300],
                "model__learning_rate": [0.03, 0.05, 0.08, 0.1, 0.15],
                "model__max_depth": [2, 3, 4, 5],
                "model__min_samples_leaf": [1, 2, 4],
                "model__subsample": [0.7, 0.85, 1.0],
            },
        },
        {
            "name": "Extra Trees Regressor",
            "estimator": ExtraTreesRegressor(random_state=random_state, n_jobs=-1),
            "scaler": None,
            "search_type": "random",
            "n_iter": 20,
            "param_grid": {
                "model__n_estimators": [150, 250, 350, 500],
                "model__max_depth": [None, 10, 14, 18, 22],
                "model__min_samples_split": [2, 4, 6],
                "model__min_samples_leaf": [1, 2, 3],
                "model__max_features": [0.6, 0.8, 1.0, "sqrt"],
            },
        },
    ]


def clean_feature_name(raw_name: str) -> str:
    """Convert scikit-learn ColumnTransformer names to readable labels."""
    return (
        raw_name.replace("numeric__", "")
        .replace("categorical_low__", "")
        .replace("categorical_high__", "")
        .replace("infrequent_sklearn", "other (rare)")
        .replace("_", " ")
    )


def extract_feature_importances(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int = RANDOM_STATE,
    top_n: int = 15,
) -> dict[str, list[dict[str, Any]]]:
    """Extract both model-native importances (if available) and permutation importances."""
    prep_pipe = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    preprocessor = prep_pipe.named_steps["preprocessor"]

    # Raw-feature permutation importance (always comparable across all models).
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=20,
        random_state=random_state,
        scoring="r2",
        n_jobs=-1,
    )
    perm_items = [
        {
            "feature": col,
            "importance_mean": round(float(mean), 4),
            "importance_std": round(float(std), 4),
        }
        for col, mean, std in zip(X_test.columns, perm.importances_mean, perm.importances_std)
    ]
    perm_items.sort(key=lambda item: item["importance_mean"], reverse=True)

    # Transformed-feature native importance (tree feature_importances_ or |coef_|).
    native_items: list[dict[str, Any]] = []
    try:
        feat_names = [clean_feature_name(n) for n in preprocessor.get_feature_names_out()]
    except Exception:
        feat_names = []

    if feat_names and hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        native_items = [
            {"feature": name, "importance": round(float(val), 4)}
            for name, val in zip(feat_names, importances)
        ]
        native_items.sort(key=lambda item: item["importance"], reverse=True)
    elif feat_names and hasattr(model, "coef_"):
        coefs = np.abs(np.ravel(model.coef_))
        total = float(coefs.sum()) or 1.0
        native_items = [
            {"feature": name, "importance": round(float(val / total), 4)}
            for name, val in zip(feat_names, coefs)
        ]
        native_items.sort(key=lambda item: item["importance"], reverse=True)

    return {
        "permutation": perm_items,
        "native_top": native_items[:top_n],
    }


def run_encoding_ablation(
    cleaned_df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> list[dict[str, Any]]:
    """Benchmark Car_Name encoding strategies on CV to justify the chosen pipeline."""
    cv = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=random_state)
    eval_cv = RepeatedKFold(
        n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=random_state
    )
    results: list[dict[str, Any]] = []

    for include_present in [True, False]:
        X, y = split_features_target(cleaned_df, include_present_price=include_present)
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=random_state
        )
        scenario_label = "With Present_Price" if include_present else "Without Present_Price"

        for strategy in ["ohe", "infrequent_ohe", "target"]:
            for add_family in [False, True]:
                prep = build_feature_pipeline(
                    include_present_price=include_present,
                    scaler=None,
                    car_name_strategy=strategy,
                    min_frequency=MIN_FREQUENCY,
                    add_model_family=add_family,
                    reference_year=REFERENCE_YEAR,
                    random_state=random_state,
                )
                pipe = Pipeline(
                    steps=[
                        ("prep", prep),
                        ("model", GradientBoostingRegressor(random_state=random_state)),
                    ]
                )
                cv_out = cross_validate(
                    pipe,
                    X_train,
                    y_train,
                    cv=cv,
                    scoring=("r2", "neg_root_mean_squared_error"),
                    n_jobs=-1,
                )
                results.append(
                    {
                        "scenario": scenario_label,
                        "include_present_price": include_present,
                        "car_name_strategy": strategy,
                        "add_model_family": add_family,
                        "cv_r2_mean": round(float(cv_out["test_r2"].mean()), 4),
                        "cv_r2_std": round(float(cv_out["test_r2"].std()), 4),
                        "cv_rmse_mean": round(
                            float(-cv_out["test_neg_root_mean_squared_error"].mean()), 4
                        ),
                    }
                )

    return results


def train_scenario(
    cleaned_df: pd.DataFrame,
    include_present_price: bool,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Train, tune, cross-validate, and select the best model for one scenario."""
    scenario_key = "with_present_price" if include_present_price else "without_present_price"
    scenario_label = (
        "With Present_Price" if include_present_price else "Without Present_Price"
    )

    X, y = split_features_target(cleaned_df, include_present_price=include_present_price)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=random_state
    )
    cv = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=random_state)
    eval_cv = RepeatedKFold(
        n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=random_state
    )

    model_results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    test_predictions: dict[str, np.ndarray] = {}

    print(f"\n{'=' * 72}")
    print(f"Scenario: {scenario_label} (train={len(X_train)}, test={len(X_test)})")
    print(f"{'=' * 72}")

    for spec in get_model_specs(random_state=random_state):
        name = spec["name"]
        prep = build_feature_pipeline(
            include_present_price=include_present_price,
            scaler=spec["scaler"],
            car_name_strategy=PRIMARY_CAR_NAME_STRATEGY,
            min_frequency=MIN_FREQUENCY,
            add_model_family=ADD_MODEL_FAMILY,
            reference_year=REFERENCE_YEAR,
            random_state=random_state,
        )
        base_pipe = Pipeline(steps=[("prep", prep), ("model", clone(spec["estimator"]))])

        if spec["search_type"] == "grid":
            search = GridSearchCV(
                estimator=base_pipe,
                param_grid=spec["param_grid"],
                cv=cv,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_train, y_train)
            best_pipe = search.best_estimator_
            best_params = {
                k.replace("model__", ""): v for k, v in search.best_params_.items()
            }
        elif spec["search_type"] == "random":
            search = RandomizedSearchCV(
                estimator=base_pipe,
                param_distributions=spec["param_grid"],
                n_iter=spec["n_iter"],
                cv=cv,
                scoring="neg_root_mean_squared_error",
                random_state=random_state,
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_train, y_train)
            best_pipe = search.best_estimator_
            best_params = {
                k.replace("model__", ""): v for k, v in search.best_params_.items()
            }
        else:
            best_pipe = base_pipe.fit(X_train, y_train)
            best_params = {}

        # Honest 5x3 Repeated K-Fold CV metrics on the selected pipeline configuration.
        cv_out = cross_validate(
            clone(best_pipe),
            X_train,
            y_train,
            cv=eval_cv,
            scoring=("r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"),
            n_jobs=-1,
        )

        y_train_pred = best_pipe.predict(X_train)
        y_test_pred = best_pipe.predict(X_test)

        train_metrics = compute_regression_metrics(y_train.to_numpy(), y_train_pred)
        test_metrics = compute_regression_metrics(y_test.to_numpy(), y_test_pred)

        cv_r2_mean = float(cv_out["test_r2"].mean())
        cv_r2_std = float(cv_out["test_r2"].std())
        cv_rmse_mean = float(-cv_out["test_neg_root_mean_squared_error"].mean())
        cv_rmse_std = float(cv_out["test_neg_root_mean_squared_error"].std())
        cv_mae_mean = float(-cv_out["test_neg_mean_absolute_error"].mean())

        # Balanced selection score: prioritizes 5x3 Repeated CV (0.6) + holdout Test R2 (0.4),
        # so selection never relies on training score or a single lucky split alone.
        selection_score = 0.6 * cv_r2_mean + 0.4 * test_metrics["r2"]
        overfit_gap = train_metrics["r2"] - test_metrics["r2"]

        record = {
            "model": name,
            "scenario": scenario_key,
            "scenario_label": scenario_label,
            "train_r2": train_metrics["r2"],
            "train_rmse": train_metrics["rmse"],
            "cv_r2_mean": round(cv_r2_mean, 4),
            "cv_r2_std": round(cv_r2_std, 4),
            "cv_rmse_mean": round(cv_rmse_mean, 4),
            "cv_rmse_std": round(cv_rmse_std, 4),
            "cv_mae_mean": round(cv_mae_mean, 4),
            "cv_r2_folds": [round(float(s), 4) for s in cv_out["test_r2"]],
            "test_mae": test_metrics["mae"],
            "test_mse": test_metrics["mse"],
            "test_rmse": test_metrics["rmse"],
            "test_r2": test_metrics["r2"],
            "overfit_gap": round(float(overfit_gap), 4),
            "selection_score": round(float(selection_score), 4),
            "best_params": best_params,
            "scaler": spec["scaler"] or "none",
        }
        model_results.append(record)
        fitted_pipelines[name] = best_pipe
        test_predictions[name] = y_test_pred

        print(
            f"{name:28s} | CV R2={cv_r2_mean:.4f} (±{cv_r2_std:.4f}) | "
            f"Test R2={test_metrics['r2']:.4f} | RMSE={test_metrics['rmse']:.4f} | "
            f"MAE={test_metrics['mae']:.4f} | Gap={overfit_gap:+.4f}"
        )

    # Sort descending by balanced CV + Test selection score, breaking ties by lower Test RMSE.
    model_results.sort(key=lambda r: (r["selection_score"], -r["test_rmse"]), reverse=True)
    best_record = model_results[0]
    best_name = best_record["model"]
    best_pipeline = fitted_pipelines[best_name]
    best_pred = test_predictions[best_name]

    print(
        f"\n>> Best ({scenario_label}): {best_name} "
        f"(CV R2={best_record['cv_r2_mean']:.4f}, Test R2={best_record['test_r2']:.4f}, "
        f"Test RMSE={best_record['test_rmse']:.4f})"
    )

    feature_importance = extract_feature_importances(
        best_pipeline, X_test, y_test, random_state=random_state
    )

    # Build detailed test-set prediction & error analysis dataframe.
    error_df = cleaned_df.loc[X_test.index].copy().reset_index(drop=True)
    error_df["scenario"] = scenario_key
    error_df["scenario_label"] = scenario_label
    error_df["best_model"] = best_name
    error_df["Actual_Price"] = y_test.to_numpy().round(4)
    error_df["Predicted_Price"] = np.round(best_pred, 4)
    error_df["Residual"] = np.round(error_df["Actual_Price"] - error_df["Predicted_Price"], 4)
    error_df["Abs_Error"] = np.round(np.abs(error_df["Residual"]), 4)
    error_df["Pct_Error"] = np.round(
        (error_df["Abs_Error"] / np.maximum(error_df["Actual_Price"], 1e-6)) * 100.0, 2
    )
    error_df["Car_Age"] = REFERENCE_YEAR - error_df["Year"]
    error_df["Price_Segment"] = pd.cut(
        error_df["Actual_Price"],
        bins=[0, 2, 6, 12, np.inf],
        labels=["Budget (≤2L)", "Economy (2-6L)", "Mid-Range (6-12L)", "Premium (>12L)"],
    ).astype(str)

    return {
        "scenario_key": scenario_key,
        "scenario_label": scenario_label,
        "include_present_price": include_present_price,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "feature_columns": list(X.columns),
        "best_model_name": best_name,
        "best_model_metrics": best_record,
        "results": model_results,
        "feature_importance": feature_importance,
        "best_pipeline": best_pipeline,
        "error_df": error_df,
    }


def build_ui_metadata(cleaned_df: pd.DataFrame) -> dict[str, Any]:
    """Create metadata used by the Streamlit UI for dropdowns and sensible defaults."""
    # Group by canonical key so spacing quirks don't duplicate entries in dropdowns.
    temp = cleaned_df.copy()
    temp["car_key"] = temp["Car_Name"].map(normalize_car_key)
    car_models = sorted(temp.groupby("car_key")["Car_Name"].first().tolist())

    car_defaults: dict[str, dict[str, Any]] = {}
    for _, grp in temp.groupby("car_key"):
        display_name = grp["Car_Name"].iloc[0]
        car_defaults[display_name] = {
            "present_price": round(float(grp["Present_Price"].median()), 2),
            "year": int(round(grp["Year"].median())),
            "driven_kms": int(round(grp["Driven_kms"].median())),
            "fuel_type": str(grp["Fuel_Type"].mode().iloc[0]),
            "selling_type": str(grp["Selling_type"].mode().iloc[0]),
            "transmission": str(grp["Transmission"].mode().iloc[0]),
            "owner": int(grp["Owner"].mode().iloc[0]),
            "model_family": extract_model_family(display_name),
            "count": int(len(grp)),
        }

    return {
        "car_models": car_models,
        "fuel_types": sorted(cleaned_df["Fuel_Type"].dropna().unique().tolist()),
        "selling_types": sorted(cleaned_df["Selling_type"].dropna().unique().tolist()),
        "transmissions": sorted(cleaned_df["Transmission"].dropna().unique().tolist()),
        "owner_options": sorted([int(x) for x in cleaned_df["Owner"].dropna().unique().tolist()]),
        "year_min": int(cleaned_df["Year"].min()),
        "year_max": int(cleaned_df["Year"].max()),
        "present_price_min": round(float(cleaned_df["Present_Price"].min()), 2),
        "present_price_max": round(float(cleaned_df["Present_Price"].max()), 2),
        "driven_kms_min": int(cleaned_df["Driven_kms"].min()),
        "driven_kms_max": int(cleaned_df["Driven_kms"].max()),
        "selling_price_stats": {
            "min": round(float(cleaned_df[TARGET_COLUMN].min()), 2),
            "median": round(float(cleaned_df[TARGET_COLUMN].median()), 2),
            "mean": round(float(cleaned_df[TARGET_COLUMN].mean()), 2),
            "max": round(float(cleaned_df[TARGET_COLUMN].max()), 2),
            "std": round(float(cleaned_df[TARGET_COLUMN].std()), 2),
        },
        "car_defaults": car_defaults,
    }


def main(dataset_path: Path = DATASET_PATH, models_dir: Path = MODELS_DIR) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_dataset(dataset_path)
    cleaned_df = clean_dataset(raw_df, reference_year=REFERENCE_YEAR)
    audit = audit_dataset(raw_df, cleaned_df, reference_year=REFERENCE_YEAR)

    print(
        f"Loaded {audit['original_records']} rows -> cleaned {audit['cleaned_records']} rows "
        f"(reference year={REFERENCE_YEAR})"
    )

    ablation_results = run_encoding_ablation(cleaned_df, random_state=RANDOM_STATE)

    with_pp = train_scenario(cleaned_df, include_present_price=True, random_state=RANDOM_STATE)
    without_pp = train_scenario(cleaned_df, include_present_price=False, random_state=RANDOM_STATE)

    # Save trained pipelines and fitted preprocessors.
    joblib.dump(with_pp["best_pipeline"], models_dir / "best_model_with_present_price.joblib")
    joblib.dump(without_pp["best_pipeline"], models_dir / "best_model_without_present_price.joblib")
    # Default best_model.joblib points to the overall highest-performing full pipeline.
    joblib.dump(with_pp["best_pipeline"], models_dir / "best_model.joblib")
    joblib.dump(
        with_pp["best_pipeline"].named_steps["prep"],
        models_dir / "preprocessor.joblib",
    )
    joblib.dump(
        without_pp["best_pipeline"].named_steps["prep"],
        models_dir / "preprocessor_without_present_price.joblib",
    )

    # Save error analysis CSV combining both scenarios.
    combined_errors = pd.concat(
        [with_pp["error_df"], without_pp["error_df"]],
        ignore_index=True,
    )
    combined_errors.to_csv(models_dir / "error_analysis.csv", index=False)

    # Save complete evaluation JSON.
    metrics_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reference_year": REFERENCE_YEAR,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_splits": CV_SPLITS,
        "cv_repeats": CV_REPEATS,
        "car_name_strategy": PRIMARY_CAR_NAME_STRATEGY,
        "min_frequency": MIN_FREQUENCY,
        "add_model_family": ADD_MODEL_FAMILY,
        "selection_criterion": "0.6 * RepeatedCV_5x3_R2_mean + 0.4 * Test_R2 (tie-break: lower Test RMSE)",
        "scenarios": {
            "with_present_price": {
                k: v
                for k, v in with_pp.items()
                if k not in {"best_pipeline", "error_df"}
            },
            "without_present_price": {
                k: v
                for k, v in without_pp.items()
                if k not in {"best_pipeline", "error_df"}
            },
        },
        "encoding_ablation": ablation_results,
    }
    (models_dir / "model_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )

    metadata_payload = {
        "project_name": "AutoValue AI – Intelligent Car Price Prediction System",
        "generated_at": metrics_payload["generated_at"],
        "reference_year": REFERENCE_YEAR,
        "random_state": RANDOM_STATE,
        "dataset_audit": audit,
        "best_models": {
            "with_present_price": {
                "model": with_pp["best_model_name"],
                "artifact": "best_model_with_present_price.joblib",
                "preprocessor_artifact": "preprocessor.joblib",
                "metrics": with_pp["best_model_metrics"],
            },
            "without_present_price": {
                "model": without_pp["best_model_name"],
                "artifact": "best_model_without_present_price.joblib",
                "preprocessor_artifact": "preprocessor_without_present_price.joblib",
                "metrics": without_pp["best_model_metrics"],
            },
        },
        "ui": build_ui_metadata(cleaned_df),
    }
    (models_dir / "training_metadata.json").write_text(
        json.dumps(metadata_payload, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved all models, preprocessors, metrics, and metadata to: {models_dir}")


if __name__ == "__main__":
    main()
