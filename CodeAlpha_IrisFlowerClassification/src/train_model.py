"""Train, compare (CV-only selection), and save the best Iris classification pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data_preprocessing import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_PATH,
    SPECIES_NAMES,
    ensure_output_directories,
    load_dataset,
    split_train_test,
)


def build_models(random_state: int = 42) -> dict[str, Any]:
    """Create the four candidate classifiers using Pipelines to prevent leakage."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=200, random_state=random_state)),
            ]
        ),
        "K-Nearest Neighbors": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=random_state),
        "Support Vector Machine": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    CalibratedClassifierCV(
                        SVC(kernel="rbf", random_state=random_state),
                        ensemble=False,
                    ),
                ),
            ]
        ),
    }


def compute_roc_auc_ovr(model: Any, X: pd.DataFrame, y: pd.Series) -> float | None:
    """Compute multiclass One-vs-Rest macro ROC-AUC when probability scores exist."""
    if not hasattr(model, "predict_proba"):
        return None
    y_proba = model.predict_proba(X)
    return round(
        float(
            roc_auc_score(
                y,
                y_proba,
                multi_class="ovr",
                average="macro",
                labels=list(model.classes_),
            )
        ),
        4,
    )


def get_model_info(
    model: Any,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Return structured metadata describing a trained model or Pipeline."""
    path = Path(model_path)
    is_pipeline = isinstance(model, Pipeline)
    if is_pipeline:
        steps = [f"{name}: {type(step).__name__}" for name, step in model.steps]
        final_estimator = model.steps[-1][1]
    else:
        steps = [f"classifier: {type(model).__name__}"]
        final_estimator = model

    if isinstance(final_estimator, CalibratedClassifierCV):
        base_name = type(final_estimator.estimator).__name__
        estimator_label = f"CalibratedClassifierCV({base_name})"
        params = final_estimator.estimator.get_params()
    else:
        estimator_label = type(final_estimator).__name__
        params = final_estimator.get_params()

    key_params = {
        k: v
        for k, v in params.items()
        if k in ("C", "kernel", "max_iter", "n_neighbors", "weights", "max_depth", "criterion", "random_state")
    }
    file_size_kb = round(path.stat().st_size / 1024.0, 2) if path.exists() else None

    return {
        "is_pipeline": is_pipeline,
        "pipeline_steps": steps,
        "estimator_label": estimator_label,
        "key_params": key_params,
        "supports_proba": hasattr(model, "predict_proba"),
        "classes": [str(c) for c in getattr(model, "classes_", SPECIES_NAMES)],
        "model_file": str(path.name),
        "file_size_kb": file_size_kb,
    }


def select_best_model_name(results_df: pd.DataFrame) -> str:
    """Select the best model strictly using training cross-validation metrics."""
    ranked = results_df.sort_values(
        by=["CV Mean Accuracy", "CV Mean F1", "CV Std"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    return str(ranked.iloc[0]["Model"])


def compare_models(
    models: dict[str, Any],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv_splits: int = 5,
    random_state: int = 42,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Run training CV for model selection and compute final held-out test metrics.

    Important: Selection order uses ONLY training cross-validation metrics
    ('CV Mean Accuracy', 'CV Mean F1', lowest 'CV Std'). Test-set scores are
    recorded afterward purely for unbiased final reporting.
    """
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    trained_models: dict[str, Any] = {}
    predictions: dict[str, Any] = {}
    records: list[dict[str, Any]] = []

    for name, model in models.items():
        # Step 1: Cross-validation strictly on the training set
        cv_out = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring={"accuracy": "accuracy", "f1_weighted": "f1_weighted"},
        )
        cv_acc_scores = cv_out["test_accuracy"]
        cv_f1_scores = cv_out["test_f1_weighted"]

        # Step 2: Fit on full training set and evaluate on held-out test set
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        test_roc_auc = compute_roc_auc_ovr(model, X_test, y_test)

        trained_models[name] = model
        predictions[name] = y_pred
        records.append(
            {
                "Model": name,
                "CV Mean Accuracy": round(float(cv_acc_scores.mean()), 4),
                "CV Std": round(float(cv_acc_scores.std()), 4),
                "CV Mean F1": round(float(cv_f1_scores.mean()), 4),
                "Test Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "Precision (Weighted)": round(
                    float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
                    4,
                ),
                "Recall (Weighted)": round(
                    float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
                    4,
                ),
                "F1-Score (Weighted)": round(
                    float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
                    4,
                ),
                "Test ROC-AUC (OvR)": test_roc_auc,
            }
        )

    # Strictly rank using training cross-validation (never test metrics!)
    results_df = pd.DataFrame(records).sort_values(
        by=["CV Mean Accuracy", "CV Mean F1", "CV Std"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    return trained_models, results_df, predictions


def train_and_save_best_model(
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train all four models on dataset/Iris.csv and save the CV-selected pipeline."""
    ensure_output_directories()
    df = load_dataset(dataset_path)
    X_train, X_test, y_train, y_test = split_train_test(
        df, test_size=0.2, random_state=random_state
    )

    models = build_models(random_state=random_state)
    trained_models, results_df, predictions = compare_models(
        models=models,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        cv_splits=5,
        random_state=random_state,
    )

    best_model_name = select_best_model_name(results_df)
    best_model = trained_models[best_model_name]

    output_path = Path(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, output_path)

    return {
        "best_model_name": best_model_name,
        "best_model": best_model,
        "model_path": output_path,
        "model_info": get_model_info(best_model, output_path),
        "results_df": results_df,
        "trained_models": trained_models,
        "predictions": predictions,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


def main() -> None:
    """CLI entry point for training all four models with CV-only selection."""
    artifacts = train_and_save_best_model()
    print(f"\nDataset used: {DEFAULT_DATASET_PATH.resolve()}")
    print("Split: 80% Train (120 rows) / 20% Test (30 rows), stratified, random_state=42")
    print("Note: 'Id' column was excluded from features to prevent data leakage.")
    print(
        "\nSelection rule (CV-only, NO test leakage): Highest 5-Fold Training CV Mean Accuracy, "
        "then CV Mean F1, then lowest CV Std."
    )
    print("\n=== Model Comparison Table (CV Selection vs. Held-Out Test) ===")
    print(artifacts["results_df"].to_string(index=False))
    print(f"\nBest Model Selected (by Training CV): {artifacts['best_model_name']}")
    print(f"Saved complete pipeline to: {artifacts['model_path'].resolve()}")


if __name__ == "__main__":
    main()
