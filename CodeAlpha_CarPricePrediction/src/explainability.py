"""Model explainability and diagnostic visualization generator for AutoValue AI.

Reads saved evaluation artifacts from `models/` and writes high-resolution
publication-ready figures to `images/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_preprocessing import (
    IMAGES_DIR,
    MODELS_DIR,
    REFERENCE_YEAR,
    clean_dataset,
    load_dataset,
)

# Cohesive modern visual palette.
PALETTE = {
    "primary": "#1D4ED8",      # royal blue
    "secondary": "#0F766E",    # deep teal
    "accent": "#D97706",       # amber
    "danger": "#DC2626",       # crimson
    "slate": "#475569",        # muted slate
    "light_bg": "#F8FAFC",
    "grid": "#E2E8F0",
    "dark": "#0F172A",
}


def configure_style() -> None:
    """Apply consistent matplotlib/seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": PALETTE["light_bg"],
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": PALETTE["dark"],
            "axes.titleweight": "bold",
            "axes.titlesize": 12.5,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "font.size": 10,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def load_artifacts(models_dir: Path = MODELS_DIR) -> tuple[dict[str, Any], pd.DataFrame]:
    """Load saved metrics JSON and error-analysis CSV."""
    metrics_path = models_dir / "model_metrics.json"
    errors_path = models_dir / "error_analysis.csv"
    if not metrics_path.exists() or not errors_path.exists():
        raise FileNotFoundError(
            "Missing model evaluation artifacts. Run `python -m src.train_models` first."
        )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    errors_df = pd.read_csv(errors_path)
    return metrics, errors_df


def plot_eda_overview(images_dir: Path) -> Path:
    """Generate exploratory overview of the cleaned dataset."""
    df = clean_dataset(load_dataset(), reference_year=REFERENCE_YEAR)
    df["Car_Age"] = REFERENCE_YEAR - df["Year"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle(
        f"AutoValue AI — Exploratory Dataset Overview (n={len(df)} unique records)",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # 1. Selling price distribution.
    sns.histplot(df["Selling_Price"], bins=28, kde=True, color=PALETTE["primary"], ax=axes[0, 0])
    median_p = df["Selling_Price"].median()
    mean_p = df["Selling_Price"].mean()
    axes[0, 0].axvline(median_p, color=PALETTE["secondary"], linestyle="--", linewidth=1.8, label=f"Median: ₹{median_p:.2f}L")
    axes[0, 0].axvline(mean_p, color=PALETTE["accent"], linestyle=":", linewidth=1.8, label=f"Mean: ₹{mean_p:.2f}L")
    axes[0, 0].set_title("Selling Price Distribution (₹ Lakhs)")
    axes[0, 0].set_xlabel("Selling Price (₹ Lakhs)")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].legend(frameon=True, facecolor="white")

    # 2. Selling price vs Present price by Fuel Type.
    sns.scatterplot(
        data=df,
        x="Present_Price",
        y="Selling_Price",
        hue="Fuel_Type",
        palette={"Petrol": PALETTE["primary"], "Diesel": PALETTE["secondary"], "CNG": PALETTE["accent"]},
        alpha=0.82,
        s=55,
        edgecolor="white",
        linewidth=0.5,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Selling Price vs Present Price by Fuel Type")
    axes[0, 1].set_xlabel("Present Price (₹ Lakhs)")
    axes[0, 1].set_ylabel("Selling Price (₹ Lakhs)")
    axes[0, 1].legend(title="Fuel Type", frameon=True, facecolor="white")

    # 3. Median selling price by Car_Age.
    age_grp = df.groupby("Car_Age")["Selling_Price"].agg(["median", "count"]).reset_index()
    sns.barplot(data=age_grp, x="Car_Age", y="median", color=PALETTE["secondary"], ax=axes[1, 0])
    axes[1, 0].set_title(f"Median Selling Price by Car Age (Ref. Year = {REFERENCE_YEAR})")
    axes[1, 0].set_xlabel("Car Age (Years)")
    axes[1, 0].set_ylabel("Median Selling Price (₹ Lakhs)")
    axes[1, 0].tick_params(axis="x", rotation=45)

    # 4. Selling price boxplot by Transmission & Selling_type.
    sns.boxplot(
        data=df,
        x="Selling_type",
        y="Selling_Price",
        hue="Transmission",
        palette={"Manual": PALETTE["primary"], "Automatic": PALETTE["accent"]},
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Selling Price by Selling Type & Transmission")
    axes[1, 1].set_xlabel("Selling Type")
    axes[1, 1].set_ylabel("Selling Price (₹ Lakhs)")
    axes[1, 1].legend(title="Transmission", frameon=True, facecolor="white")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = images_dir / "eda_overview.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_model_comparison(metrics: dict[str, Any], images_dir: Path) -> Path:
    """Compare all 6 models using CV R2, Test R2, and Test RMSE across both scenarios."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))
    fig.suptitle(
        "AutoValue AI — Model Comparison Across Both Scenarios (6 Regressors)",
        fontsize=15.5,
        fontweight="bold",
        y=0.985,
    )

    scenario_order = [
        ("with_present_price", "With Present_Price"),
        ("without_present_price", "Without Present_Price"),
    ]

    for row_idx, (key, title_label) in enumerate(scenario_order):
        rows = pd.DataFrame(metrics["scenarios"][key]["results"])
        rows = rows.sort_values("selection_score", ascending=True)
        y_pos = np.arange(len(rows))
        bar_h = 0.36

        # Left column: CV R2 vs Test R2.
        ax_r2 = axes[row_idx, 0]
        ax_r2.barh(
            y_pos - bar_h / 2,
            rows["cv_r2_mean"],
            height=bar_h,
            xerr=rows["cv_r2_std"],
            capsize=3,
            color=PALETTE["secondary"],
            alpha=0.9,
            label="5×3 Repeated CV R² (±1 std)",
        )
        ax_r2.barh(
            y_pos + bar_h / 2,
            rows["test_r2"],
            height=bar_h,
            color=PALETTE["primary"],
            alpha=0.95,
            label="Test R²",
        )
        for i, (_, r) in enumerate(rows.iterrows()):
            ax_r2.text(
                max(r["test_r2"], 0.02) + 0.015,
                i + bar_h / 2,
                f"{r['test_r2']:.3f}",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color=PALETTE["dark"],
            )
        ax_r2.set_yticks(y_pos)
        ax_r2.set_yticklabels(rows["model"])
        ax_r2.set_xlim(min(0.0, float(rows["cv_r2_mean"].min()) - 0.12), 1.12)
        ax_r2.set_xlabel("R² Score (higher is better)")
        ax_r2.set_title(f"{title_label} — CV vs Test R²", pad=22)
        ax_r2.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=2,
            frameon=True,
            facecolor="white",
            fontsize=8.2,
        )

        # Right column: Test RMSE & MAE.
        ax_err = axes[row_idx, 1]
        ax_err.barh(
            y_pos - bar_h / 2,
            rows["test_rmse"],
            height=bar_h,
            color=PALETTE["danger"],
            alpha=0.85,
            label="Test RMSE (₹ Lakhs)",
        )
        ax_err.barh(
            y_pos + bar_h / 2,
            rows["test_mae"],
            height=bar_h,
            color=PALETTE["accent"],
            alpha=0.9,
            label="Test MAE (₹ Lakhs)",
        )
        for i, (_, r) in enumerate(rows.iterrows()):
            ax_err.text(
                r["test_rmse"] + 0.06,
                i - bar_h / 2,
                f"{r['test_rmse']:.2f}",
                va="center",
                fontsize=8.5,
                color=PALETTE["dark"],
            )
        ax_err.set_yticks(y_pos)
        ax_err.set_yticklabels(rows["model"])
        ax_err.set_xlim(0, float(rows["test_rmse"].max()) * 1.16)
        ax_err.set_xlabel("Error (₹ Lakhs, lower is better)")
        ax_err.set_title(f"{title_label} — Test RMSE & MAE", pad=22)
        ax_err.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=2,
            frameon=True,
            facecolor="white",
            fontsize=8.2,
        )

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out = images_dir / "model_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_scenario_comparison(metrics: dict[str, Any], images_dir: Path) -> Path:
    """Compare With vs Without Present_Price and Car_Name encoding ablation."""
    with_rows = pd.DataFrame(metrics["scenarios"]["with_present_price"]["results"])
    without_rows = pd.DataFrame(metrics["scenarios"]["without_present_price"]["results"])
    ablation = pd.DataFrame(metrics.get("encoding_ablation", []))

    merged = with_rows[["model", "test_r2", "test_rmse"]].merge(
        without_rows[["model", "test_r2", "test_rmse"]],
        on="model",
        suffixes=("_with", "_without"),
    )
    merged = merged.sort_values("test_r2_with", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    fig.suptitle(
        "AutoValue AI — Impact of Present_Price & High-Cardinality Encoding Strategy",
        fontsize=14.5,
        fontweight="bold",
        y=0.99,
    )

    # Panel 1: Test R2 with vs without Present_Price.
    x = np.arange(len(merged))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, merged["test_r2_with"], width=w, color=PALETTE["primary"], label="With Present_Price")
    b2 = axes[0].bar(x + w / 2, merged["test_r2_without"], width=w, color=PALETTE["accent"], label="Without Present_Price")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m.replace(" Regressor", "").replace(" Regression", "") for m in merged["model"]], rotation=20, ha="right")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Test R² Score")
    axes[0].set_title("Test R²: With vs Without Present_Price")
    axes[0].legend(frameon=True, facecolor="white")

    # Panel 2: Encoding strategy ablation (GBR CV R2).
    if not ablation.empty:
        ablation["config"] = ablation["car_name_strategy"] + np.where(
            ablation["add_model_family"], "\n+Model_Family", "\n(no family)"
        )
        sns.barplot(
            data=ablation,
            x="config",
            y="cv_r2_mean",
            hue="scenario",
            palette={"With Present_Price": PALETTE["primary"], "Without Present_Price": PALETTE["accent"]},
            ax=axes[1],
        )
        axes[1].set_title("Car_Name Encoding Ablation (Gradient Boosting 5-Fold CV R²)")
        axes[1].set_xlabel("Encoding Strategy")
        axes[1].set_ylabel("Mean 5-Fold CV R²")
        axes[1].set_ylim(0, 1.05)
        axes[1].tick_params(axis="x", rotation=15)
        axes[1].legend(title="Scenario", frameon=True, facecolor="white")
    else:
        axes[1].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = images_dir / "scenario_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_feature_importance(metrics: dict[str, Any], images_dir: Path) -> Path:
    """Plot permutation and native feature importances for both scenarios."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        "AutoValue AI — Feature Importance Analysis (Best Model per Scenario)",
        fontsize=15,
        fontweight="bold",
        y=0.985,
    )

    scenario_order = [
        ("with_present_price", "With Present_Price"),
        ("without_present_price", "Without Present_Price"),
    ]

    for row_idx, (key, label) in enumerate(scenario_order):
        sc = metrics["scenarios"][key]
        best_name = sc["best_model_name"]
        perm_df = pd.DataFrame(sc["feature_importance"]["permutation"]).sort_values(
            "importance_mean", ascending=True
        )
        native_df = pd.DataFrame(sc["feature_importance"]["native_top"]).head(10).sort_values(
            "importance", ascending=True
        )

        # Left: Permutation importance.
        ax_p = axes[row_idx, 0]
        ax_p.barh(
            perm_df["feature"],
            perm_df["importance_mean"],
            xerr=perm_df["importance_std"],
            capsize=3,
            color=PALETTE["primary"],
            alpha=0.9,
        )
        ax_p.axvline(0, color=PALETTE["slate"], linewidth=1)
        ax_p.set_title(f"{label} ({best_name}) — Permutation Importance (ΔR²)")
        ax_p.set_xlabel("Mean Decrease in Test R² When Shuffled")

        # Right: Native model importance.
        ax_n = axes[row_idx, 1]
        if not native_df.empty:
            ax_n.barh(
                native_df["feature"],
                native_df["importance"],
                color=PALETTE["secondary"],
                alpha=0.9,
            )
            ax_n.set_title(f"{label} ({best_name}) — Top Native Feature Importances")
            ax_n.set_xlabel("Normalized Importance")
        else:
            ax_n.text(0.5, 0.5, "Native importances unavailable", ha="center", va="center")
            ax_n.set_axis_off()

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out = images_dir / "feature_importance.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_actual_vs_predicted(
    metrics: dict[str, Any],
    errors_df: pd.DataFrame,
    images_dir: Path,
) -> Path:
    """Plot Actual vs Predicted Selling Price for both scenarios."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    fig.suptitle(
        "AutoValue AI — Actual vs Predicted Selling Price (Holdout Test Set)",
        fontsize=15,
        fontweight="bold",
        y=0.99,
    )

    scenario_order = [
        ("with_present_price", "With Present_Price"),
        ("without_present_price", "Without Present_Price"),
    ]

    for ax, (key, label) in zip(axes, scenario_order):
        sub = errors_df[errors_df["scenario"] == key].copy()
        best_m = metrics["scenarios"][key]["best_model_metrics"]

        max_val = float(max(sub["Actual_Price"].max(), sub["Predicted_Price"].max())) * 1.08
        line_vals = np.linspace(0, max_val, 100)
        ax.plot(line_vals, line_vals, "--", color=PALETTE["danger"], linewidth=1.8, label="Perfect Prediction (y = x)")
        ax.fill_between(line_vals, np.maximum(line_vals - 2, 0), line_vals + 2, color=PALETTE["primary"], alpha=0.07, label="±₹2L Band")

        scatter = ax.scatter(
            sub["Actual_Price"],
            sub["Predicted_Price"],
            c=sub["Abs_Error"],
            cmap="viridis_r",
            s=65,
            alpha=0.9,
            edgecolor="white",
            linewidth=0.6,
        )
        cbar = fig.colorbar(scatter, ax=ax, shrink=0.82)
        cbar.set_label("Absolute Error (₹ Lakhs)")

        # Annotate top 2 worst errors (keep text safely inside plot bounds).
        worst = sub.nlargest(2, "Abs_Error")
        for _, row in worst.iterrows():
            near_right = row["Actual_Price"] > 0.68 * max_val
            offset = (-18, -18) if near_right else (8, -12)
            ha_align = "right" if near_right else "left"
            ax.annotate(
                f"{row['Car_Name']} ({int(row['Year'])})",
                xy=(row["Actual_Price"], row["Predicted_Price"]),
                xytext=offset,
                textcoords="offset points",
                ha=ha_align,
                fontsize=8,
                color=PALETTE["dark"],
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", alpha=0.9),
            )

        info_text = (
            f"Best: {best_m['model']}\n"
            f"Test R² = {best_m['test_r2']:.4f}\n"
            f"CV R²   = {best_m['cv_r2_mean']:.4f}\n"
            f"RMSE    = ₹{best_m['test_rmse']:.2f}L\n"
            f"MAE     = ₹{best_m['test_mae']:.2f}L"
        )
        ax.text(
            0.03,
            0.97,
            info_text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.8,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#CBD5E1", alpha=0.92),
        )
        ax.set_xlim(0, max_val)
        ax.set_ylim(min(0, float(sub["Predicted_Price"].min()) - 0.5), max_val)
        ax.set_xlabel("Actual Selling Price (₹ Lakhs)")
        ax.set_ylabel("Predicted Selling Price (₹ Lakhs)")
        ax.set_title(f"{label}")
        ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = images_dir / "actual_vs_predicted.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_residual_distribution(
    metrics: dict[str, Any],
    errors_df: pd.DataFrame,
    images_dir: Path,
) -> Path:
    """Plot residual histogram/KDE and residuals vs predicted for both scenarios."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8))
    fig.suptitle(
        "AutoValue AI — Residual Distribution & Diagnostic Plots",
        fontsize=15,
        fontweight="bold",
        y=0.985,
    )

    scenario_order = [
        ("with_present_price", "With Present_Price"),
        ("without_present_price", "Without Present_Price"),
    ]

    for row_idx, (key, label) in enumerate(scenario_order):
        sub = errors_df[errors_df["scenario"] == key]
        resid = sub["Residual"]
        best_name = metrics["scenarios"][key]["best_model_name"]

        # Histogram + KDE.
        ax_h = axes[row_idx, 0]
        sns.histplot(resid, bins=20, kde=True, color=PALETTE["primary"], ax=ax_h)
        ax_h.axvline(0, color=PALETTE["danger"], linestyle="--", linewidth=1.8, label="Zero Residual")
        ax_h.axvline(resid.mean(), color=PALETTE["accent"], linestyle=":", linewidth=1.8, label=f"Mean: {resid.mean():+.3f}L")
        ax_h.set_title(f"{label} ({best_name}) — Residual Distribution")
        ax_h.set_xlabel("Residual = Actual − Predicted (₹ Lakhs)")
        ax_h.set_ylabel("Count")
        ax_h.legend(frameon=True, facecolor="white", fontsize=8.5)

        # Residuals vs Predicted.
        ax_s = axes[row_idx, 1]
        ax_s.scatter(
            sub["Predicted_Price"],
            resid,
            color=PALETTE["secondary"],
            alpha=0.82,
            s=58,
            edgecolor="white",
            linewidth=0.5,
        )
        ax_s.axhline(0, color=PALETTE["danger"], linestyle="--", linewidth=1.8)
        ax_s.set_title(f"{label} ({best_name}) — Residuals vs Predicted")
        ax_s.set_xlabel("Predicted Selling Price (₹ Lakhs)")
        ax_s.set_ylabel("Residual (₹ Lakhs)")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out = images_dir / "residual_distribution.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_prediction_error_analysis(
    errors_df: pd.DataFrame,
    images_dir: Path,
) -> Path:
    """Analyze prediction errors by price segment, car age, and worst individual cases."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        "AutoValue AI — Prediction Error Analysis (Test Set Diagnostics)",
        fontsize=15,
        fontweight="bold",
        y=0.985,
    )

    seg_order = ["Budget (≤2L)", "Economy (2-6L)", "Mid-Range (6-12L)", "Premium (>12L)"]

    # 1. MAE by Price Segment (both scenarios).
    seg_mae = (
        errors_df.groupby(["Price_Segment", "scenario_label"])["Abs_Error"]
        .mean()
        .reset_index()
    )
    sns.barplot(
        data=seg_mae,
        x="Price_Segment",
        y="Abs_Error",
        hue="scenario_label",
        order=seg_order,
        palette={"With Present_Price": PALETTE["primary"], "Without Present_Price": PALETTE["accent"]},
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Mean Absolute Error (MAE) by Price Segment")
    axes[0, 0].set_xlabel("Actual Price Segment")
    axes[0, 0].set_ylabel("MAE (₹ Lakhs)")
    axes[0, 0].tick_params(axis="x", rotation=12)
    axes[0, 0].legend(title="Scenario", frameon=True, facecolor="white", fontsize=8.5)

    # 2. Absolute Error vs Car Age (both scenarios).
    sns.scatterplot(
        data=errors_df,
        x="Car_Age",
        y="Abs_Error",
        hue="scenario_label",
        style="scenario_label",
        palette={"With Present_Price": PALETTE["primary"], "Without Present_Price": PALETTE["accent"]},
        s=65,
        alpha=0.85,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title(f"Absolute Error vs Car Age (Ref. Year = {REFERENCE_YEAR})")
    axes[0, 1].set_xlabel("Car Age (Years)")
    axes[0, 1].set_ylabel("Absolute Error (₹ Lakhs)")
    axes[0, 1].legend(title="Scenario", frameon=True, facecolor="white", fontsize=8.5)

    # 3. Top 10 Largest Errors (With Present_Price).
    top_with = (
        errors_df[errors_df["scenario"] == "with_present_price"]
        .nlargest(10, "Abs_Error")
        .copy()
        .sort_values("Abs_Error", ascending=True)
    )
    top_with["label"] = (
        top_with["Car_Name"]
        + " ("
        + top_with["Year"].astype(int).astype(str)
        + ", Act: ₹"
        + top_with["Actual_Price"].round(1).astype(str)
        + "L)"
    )
    axes[1, 0].barh(top_with["label"], top_with["Abs_Error"], color=PALETTE["primary"], alpha=0.9)
    axes[1, 0].set_title("Top 10 Largest Errors — With Present_Price")
    axes[1, 0].set_xlabel("Absolute Error (₹ Lakhs)")
    axes[1, 0].tick_params(axis="y", labelsize=8.5)

    # 4. Top 10 Largest Errors (Without Present_Price).
    top_without = (
        errors_df[errors_df["scenario"] == "without_present_price"]
        .nlargest(10, "Abs_Error")
        .copy()
        .sort_values("Abs_Error", ascending=True)
    )
    top_without["label"] = (
        top_without["Car_Name"]
        + " ("
        + top_without["Year"].astype(int).astype(str)
        + ", Act: ₹"
        + top_without["Actual_Price"].round(1).astype(str)
        + "L)"
    )
    axes[1, 1].barh(top_without["label"], top_without["Abs_Error"], color=PALETTE["accent"], alpha=0.9)
    axes[1, 1].set_title("Top 10 Largest Errors — Without Present_Price")
    axes[1, 1].set_xlabel("Absolute Error (₹ Lakhs)")
    axes[1, 1].tick_params(axis="y", labelsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out = images_dir / "prediction_error_analysis.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def generate_all_plots(
    models_dir: Path = MODELS_DIR,
    images_dir: Path = IMAGES_DIR,
) -> list[Path]:
    """Generate and save all explainability visualizations to `images/`."""
    configure_style()
    images_dir.mkdir(parents=True, exist_ok=True)
    metrics, errors_df = load_artifacts(models_dir=models_dir)

    paths = [
        plot_eda_overview(images_dir),
        plot_model_comparison(metrics, images_dir),
        plot_scenario_comparison(metrics, images_dir),
        plot_feature_importance(metrics, images_dir),
        plot_actual_vs_predicted(metrics, errors_df, images_dir),
        plot_residual_distribution(metrics, errors_df, images_dir),
        plot_prediction_error_analysis(errors_df, images_dir),
    ]
    return paths


if __name__ == "__main__":
    saved = generate_all_plots()
    print(f"Generated {len(saved)} visualization(s):")
    for p in saved:
        print(f"  - {p}")
