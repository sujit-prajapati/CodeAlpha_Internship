"""Exploratory Data Analysis (EDA) and visualizations for dataset/Iris.csv."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_preprocessing import (
    DEFAULT_DATASET_PATH,
    DEFAULT_IMAGES_DIR,
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    SPECIES_NAMES,
    TARGET_COLUMN,
    ensure_output_directories,
    load_dataset,
    print_dataset_overview,
)

INDIVIDUAL_PLOT_FILES: dict[str, str] = {
    "SepalLengthCm": "sepal_length_comparison.png",
    "SepalWidthCm": "sepal_width_comparison.png",
    "PetalLengthCm": "petal_length_comparison.png",
    "PetalWidthCm": "petal_width_comparison.png",
}


def generate_eda_visualizations(
    df: pd.DataFrame,
    images_dir: Path | str = DEFAULT_IMAGES_DIR,
) -> list[Path]:
    """Generate and save all EDA charts inside the images/ directory."""
    out_dir = Path(images_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="Set2")
    saved_paths: list[Path] = []

    # 1. Species distribution chart
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.countplot(
        data=df,
        x=TARGET_COLUMN,
        order=SPECIES_NAMES,
        hue=TARGET_COLUMN,
        hue_order=SPECIES_NAMES,
        palette="Set2",
        legend=False,
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, padding=3)
    ax.set_title("Iris Species Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Species")
    ax.set_ylabel("Number of Records")
    ax.set_ylim(0, max(df[TARGET_COLUMN].value_counts()) * 1.15)
    fig.tight_layout()
    species_path = out_dir / "species_distribution.png"
    fig.savefig(species_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(species_path)

    # 2–5. Individual feature comparison charts across species
    for col, filename in INDIVIDUAL_PLOT_FILES.items():
        label = FEATURE_LABELS[col]
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        sns.boxplot(
            data=df,
            x=TARGET_COLUMN,
            y=col,
            order=SPECIES_NAMES,
            hue=TARGET_COLUMN,
            hue_order=SPECIES_NAMES,
            palette="Set2",
            legend=False,
            ax=ax,
        )
        sns.stripplot(
            data=df,
            x=TARGET_COLUMN,
            y=col,
            order=SPECIES_NAMES,
            color="#333333",
            alpha=0.45,
            size=4,
            jitter=0.18,
            ax=ax,
        )
        ax.set_title(f"{label} Comparison Across Species", fontsize=13, fontweight="bold")
        ax.set_xlabel("Species")
        ax.set_ylabel(label)
        fig.tight_layout()
        out_path = out_dir / filename
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_path)

    # 6. Combined feature boxplots (2x2 overview)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col in zip(axes.flat, FEATURE_COLUMNS):
        label = FEATURE_LABELS[col]
        sns.boxplot(
            data=df,
            x=TARGET_COLUMN,
            y=col,
            order=SPECIES_NAMES,
            hue=TARGET_COLUMN,
            hue_order=SPECIES_NAMES,
            palette="Set2",
            legend=False,
            ax=ax,
        )
        ax.set_title(f"{label} by Species", fontsize=11, fontweight="bold")
        ax.set_xlabel("Species")
        ax.set_ylabel(label)
    fig.suptitle("Iris Feature Boxplots by Species", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    box_path = out_dir / "feature_boxplots.png"
    fig.savefig(box_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(box_path)

    # 7. Feature distribution plots (histograms + KDE)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col in zip(axes.flat, FEATURE_COLUMNS):
        label = FEATURE_LABELS[col]
        sns.histplot(
            data=df,
            x=col,
            hue=TARGET_COLUMN,
            hue_order=SPECIES_NAMES,
            kde=True,
            element="step",
            ax=ax,
        )
        ax.set_title(f"Distribution of {label}", fontsize=11, fontweight="bold")
        ax.set_xlabel(label)
        ax.set_ylabel("Count")
    fig.suptitle("Iris Feature Distributions by Species", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    dist_path = out_dir / "feature_distributions.png"
    fig.savefig(dist_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(dist_path)

    # 8. Pair plot
    pair_df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].rename(columns=FEATURE_LABELS)
    pair = sns.pairplot(
        pair_df,
        hue=TARGET_COLUMN,
        hue_order=SPECIES_NAMES,
        diag_kind="kde",
        corner=True,
        palette="Set2",
    )
    pair.fig.suptitle("Pair Plot of Iris Flower Measurements", fontsize=14, fontweight="bold", y=1.02)
    pair_path = out_dir / "pairplot.png"
    pair.savefig(pair_path, dpi=150, bbox_inches="tight")
    plt.close(pair.fig)
    saved_paths.append(pair_path)

    # 9. Correlation heatmap
    corr = df[FEATURE_COLUMNS].corr()
    pretty_labels = [FEATURE_LABELS[col] for col in FEATURE_COLUMNS]
    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        xticklabels=pretty_labels,
        yticklabels=pretty_labels,
        cbar_kws={"label": "Pearson Correlation"},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Iris Measurements", fontsize=13, fontweight="bold")
    ax.set_xlabel("Measurement")
    ax.set_ylabel("Measurement")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    corr_path = out_dir / "correlation_heatmap.png"
    fig.savefig(corr_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(corr_path)

    return saved_paths


def run_eda(
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    images_dir: Path | str = DEFAULT_IMAGES_DIR,
) -> list[Path]:
    """Run complete EDA on dataset/Iris.csv and save all plots in images/."""
    ensure_output_directories()
    df = load_dataset(dataset_path)
    print(f"Using original dataset: {Path(dataset_path).resolve()}")
    print_dataset_overview(df)

    print("\n=== Feature Summary Grouped by Species ===")
    grouped = df.groupby(TARGET_COLUMN)[FEATURE_COLUMNS].agg(["mean", "std", "min", "max"]).round(2)
    print(grouped.to_string())

    print("\n=== Feature Correlation Matrix ===")
    corr = df[FEATURE_COLUMNS].corr().round(2)
    print(corr.to_string())

    saved_paths = generate_eda_visualizations(df, images_dir=images_dir)
    print(f"\nSaved {len(saved_paths)} EDA visualizations to: {Path(images_dir).resolve()}")
    for path in saved_paths:
        print(f"  - {path.name}")

    return saved_paths


def main() -> None:
    """CLI entry point for Exploratory Data Analysis."""
    run_eda()


if __name__ == "__main__":
    main()
