"""Evaluate the saved best model (CV vs. held-out test, confusion matrix, OvR ROC-AUC)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import label_binarize

from src.data_preprocessing import (
    DEFAULT_DATASET_PATH,
    DEFAULT_IMAGES_DIR,
    DEFAULT_MODEL_PATH,
    SPECIES_NAMES,
    ensure_output_directories,
    load_dataset,
    split_train_test,
)
from src.train_model import (
    build_models,
    compare_models,
    compute_roc_auc_ovr,
    get_model_info,
    select_best_model_name,
)


def compute_multiclass_roc_curves(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any] | None:
    """Compute One-vs-Rest ROC curve coordinates and AUC for each Iris species."""
    if not hasattr(model, "predict_proba"):
        return None

    classes = list(model.classes_)
    y_bin = label_binarize(y_test, classes=classes)
    y_score = model.predict_proba(X_test)

    per_class: dict[str, dict[str, Any]] = {}
    for idx, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, idx], y_score[:, idx])
        per_class[str(cls)] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "auc": round(float(auc(fpr, tpr)), 4),
        }

    macro_auc = compute_roc_auc_ovr(model, X_test, y_test)
    return {"per_class": per_class, "macro_auc": macro_auc}


def build_evaluation_report_text(eval_result: dict[str, Any]) -> str:
    """Build a clean plain-text evaluation summary suitable for download."""
    lines = [
        "CodeAlpha Iris Flower Classification - Model Evaluation Report",
        "=" * 64,
        f"Dataset: dataset/{DEFAULT_DATASET_PATH.name} (150 rows; Id excluded from ML features)",
        "Split: Stratified 80% Train (120) / 20% Test (30), random_state=42",
        "Selection Rule: 5-Fold Training CV ONLY (Mean Accuracy -> Mean F1 -> lowest Std)",
        "",
        f"Selected Best Model: {eval_result['best_model_name']}",
        "",
        "--- Training Cross-Validation Performance (5-Fold on Train Set) ---",
        f"CV Mean Accuracy : {eval_result['cv_metrics']['CV Mean Accuracy']:.4f}",
        f"CV Std           : {eval_result['cv_metrics']['CV Std']:.4f}",
        f"CV Mean F1       : {eval_result['cv_metrics']['CV Mean F1']:.4f}",
        "",
        "--- Final Held-Out Test Performance (n=30 Unseen Samples) ---",
        f"Test Accuracy         : {eval_result['test_metrics']['Accuracy']:.4f}",
        f"Precision (Weighted)  : {eval_result['test_metrics']['Precision (Weighted)']:.4f}",
        f"Recall (Weighted)     : {eval_result['test_metrics']['Recall (Weighted)']:.4f}",
        f"F1-Score (Weighted)   : {eval_result['test_metrics']['F1-Score (Weighted)']:.4f}",
    ]
    roc_val = eval_result["test_metrics"].get("ROC-AUC (OvR Macro)")
    if roc_val is not None:
        lines.append(f"ROC-AUC (OvR Macro)   : {roc_val:.4f}")

    lines.extend(
        [
            "",
            "--- Four-Model Comparison Table ---",
            eval_result["results_df"].to_string(index=False),
            "",
            "--- Classification Report (Test Set, n=30) ---",
            eval_result["classification_report"].strip(),
            "",
            "--- Confusion Matrix ---",
            pd.DataFrame(
                eval_result["confusion_matrix"],
                index=SPECIES_NAMES,
                columns=SPECIES_NAMES,
            ).to_string(),
        ]
    )
    return "\n".join(lines) + "\n"


def save_evaluation_charts(
    results_df: pd.DataFrame,
    cm: Any,
    model_label: str,
    images_dir: Path | str = DEFAULT_IMAGES_DIR,
) -> list[Path]:
    """Generate and save model comparison and confusion matrix charts."""
    out_dir = Path(images_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="Set2")
    saved_paths: list[Path] = []

    plot_df = results_df.melt(
        id_vars="Model",
        value_vars=["CV Mean Accuracy", "Test Accuracy"],
        var_name="Metric",
        value_name="Accuracy",
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=plot_df, x="Model", y="Accuracy", hue="Metric", palette="Set2", ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    ax.set_ylim(0.8, 1.05)
    ax.set_title("Model Accuracy Comparison (Training CV vs. Held-Out Test)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Classification Model")
    ax.set_ylabel("Accuracy Score")
    ax.legend(title="Evaluation Stage", loc="lower right")
    plt.setp(ax.get_xticklabels(), rotation=12, ha="right")
    fig.tight_layout()
    comparison_path = out_dir / "model_comparison.png"
    fig.savefig(comparison_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(comparison_path)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=SPECIES_NAMES,
        yticklabels=SPECIES_NAMES,
        cbar_kws={"label": "Number of Samples"},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix – {model_label}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Species")
    ax.set_ylabel("Actual Species")
    fig.tight_layout()
    cm_path = out_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(cm_path)

    return saved_paths


def evaluate_models(
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    images_dir: Path | str = DEFAULT_IMAGES_DIR,
    random_state: int = 42,
    save_charts: bool = True,
) -> dict[str, Any]:
    """Evaluate saved model with clear separation between training CV and test metrics."""
    ensure_output_directories()
    saved_path = Path(model_path)
    if not saved_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at '{saved_path}'. "
            "Please train models first (menu option 3 or 'python -m src.train_model')."
        )

    df = load_dataset(dataset_path)
    X_train, X_test, y_train, y_test = split_train_test(
        df, test_size=0.2, random_state=random_state
    )

    saved_model = joblib.load(saved_path)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_out = cross_validate(
        saved_model,
        X_train,
        y_train,
        cv=cv,
        scoring={"accuracy": "accuracy", "f1_weighted": "f1_weighted"},
    )
    cv_metrics = {
        "CV Mean Accuracy": round(float(cv_out["test_accuracy"].mean()), 4),
        "CV Std": round(float(cv_out["test_accuracy"].std()), 4),
        "CV Mean F1": round(float(cv_out["test_f1_weighted"].mean()), 4),
    }

    y_pred_saved = saved_model.predict(X_test)
    saved_cm = confusion_matrix(y_test, y_pred_saved, labels=SPECIES_NAMES)
    saved_report = classification_report(
        y_test,
        y_pred_saved,
        labels=SPECIES_NAMES,
        target_names=SPECIES_NAMES,
        zero_division=0,
    )
    roc_data = compute_multiclass_roc_curves(saved_model, X_test, y_test)
    test_metrics = {
        "Accuracy": round(float(accuracy_score(y_test, y_pred_saved)), 4),
        "Precision (Weighted)": round(
            float(precision_score(y_test, y_pred_saved, average="weighted", zero_division=0)),
            4,
        ),
        "Recall (Weighted)": round(
            float(recall_score(y_test, y_pred_saved, average="weighted", zero_division=0)),
            4,
        ),
        "F1-Score (Weighted)": round(
            float(f1_score(y_test, y_pred_saved, average="weighted", zero_division=0)),
            4,
        ),
        "ROC-AUC (OvR Macro)": roc_data["macro_auc"] if roc_data else None,
    }
    saved_metrics = {**test_metrics, **cv_metrics}

    _, results_df, _ = compare_models(
        models=build_models(random_state=random_state),
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        cv_splits=5,
        random_state=random_state,
    )
    best_model_name = select_best_model_name(results_df)

    saved_images: list[Path] = []
    if save_charts:
        saved_images = save_evaluation_charts(
            results_df=results_df,
            cm=saved_cm,
            model_label=best_model_name,
            images_dir=images_dir,
        )

    result = {
        "best_model_name": best_model_name,
        "results_df": results_df,
        "cv_metrics": cv_metrics,
        "test_metrics": test_metrics,
        "saved_metrics": saved_metrics,
        "roc_data": roc_data,
        "model_info": get_model_info(saved_model, saved_path),
        "classification_report": saved_report,
        "confusion_matrix": saved_cm,
        "saved_images": saved_images,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred_saved,
    }

    print(f"\n=== Four-Model Comparison Table (from {Path(dataset_path).name}) ===")
    print(results_df.to_string(index=False))

    print(f"\n=== Saved Best Model Evaluation ({saved_path.name}) ===")
    print(f"Best Model (selected via Training CV only): {best_model_name}")
    print("\nTraining Cross-Validation (5-Fold on Train Set):")
    for k, v in cv_metrics.items():
        print(f"  - {k}: {v:.4f}")
    print("\nFinal Held-Out Test Set (n=30 Unseen Samples):")
    for k, v in test_metrics.items():
        if v is not None:
            print(f"  - {k}: {v:.4f}")

    print("\n=== Classification Report (Test Set, n=30) ===")
    print(saved_report)

    print("=== Confusion Matrix ===")
    cm_df = pd.DataFrame(saved_cm, index=SPECIES_NAMES, columns=SPECIES_NAMES)
    print(cm_df.to_string())

    if saved_images:
        print(f"\nSaved {len(saved_images)} evaluation charts to: {Path(images_dir).resolve()}")
        for path in saved_images:
            print(f"  - {path.name}")

    return result


def main() -> None:
    """CLI entry point for model evaluation."""
    evaluate_models()


if __name__ == "__main__":
    main()
