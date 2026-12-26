"""Terminal menu entry point for CodeAlpha Task 1: Iris Flower Classification."""

from __future__ import annotations

import argparse

from src.data_preprocessing import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_PATH,
    ensure_output_directories,
    load_dataset,
    print_dataset_overview,
)
from src.eda import run_eda
from src.evaluate_model import evaluate_models
from src.predict import interactive_predict, load_model, show_sample_predictions
from src.train_model import train_and_save_best_model


def print_menu() -> None:
    """Display the beginner-friendly 7-option main menu."""
    print("\n" + "=" * 56)
    print("  CodeAlpha Task 1: Iris Flower Classification")
    print("=" * 56)
    print("1. Load / Inspect Dataset (dataset/Iris.csv)")
    print("2. Perform Exploratory Data Analysis")
    print("3. Train Machine Learning Models")
    print("4. Evaluate Models")
    print("5. Predict Iris Flower Species")
    print("6. Run Complete Workflow")
    print("7. Exit")
    print("=" * 56)


def run_complete_workflow() -> None:
    """Run dataset loading, EDA, training, evaluation, and sample predictions."""
    ensure_output_directories()

    print("\n[Step 1/5] Loading Original Dataset...")
    df = load_dataset(DEFAULT_DATASET_PATH)
    print(f"Loaded: {DEFAULT_DATASET_PATH.resolve()} ({df.shape[0]} rows x {df.shape[1]} cols)")

    print("\n[Step 2/5] Performing Exploratory Data Analysis...")
    run_eda(DEFAULT_DATASET_PATH)

    print("\n[Step 3/5] Training Four Machine Learning Models...")
    artifacts = train_and_save_best_model(DEFAULT_DATASET_PATH, DEFAULT_MODEL_PATH)
    print(
        f"Best Model: {artifacts['best_model_name']} | "
        f"Saved to: {artifacts['model_path'].resolve()}"
    )

    print("\n[Step 4/5] Evaluating Models...")
    evaluate_models(DEFAULT_DATASET_PATH, DEFAULT_MODEL_PATH)

    print("\n[Step 5/5] Running Sample Predictions...")
    show_sample_predictions()
    print("\nComplete workflow finished successfully!")


def handle_prediction() -> None:
    """Check that the trained model exists before launching predictions."""
    if not DEFAULT_MODEL_PATH.exists():
        print(
            f"\nError: Trained model not found at '{DEFAULT_MODEL_PATH}'. "
            "Please select option 3 to train models first."
        )
        return

    model = load_model(DEFAULT_MODEL_PATH)
    print("\nPrediction options:")
    print("  a) Enter custom flower measurements")
    print("  b) View representative predictions for all 3 species")
    sub_choice = input("Choose (a/b): ").strip().lower()

    if sub_choice == "a":
        interactive_predict(model=model)
    elif sub_choice == "b":
        show_sample_predictions(model=model)
    else:
        print("Invalid selection. Please enter 'a' or 'b'.")


def main() -> None:
    """Launch the interactive terminal menu or run the full workflow with --run-all."""
    parser = argparse.ArgumentParser(
        description="CodeAlpha Task 1 – Iris Flower Classification CLI application."
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run the complete workflow non-interactively (menu option 6).",
    )
    args = parser.parse_args()

    ensure_output_directories()
    if args.run_all:
        run_complete_workflow()
        return

    while True:
        print_menu()
        choice = input("Enter your choice (1-7): ").strip()

        try:
            if choice == "1":
                df = load_dataset(DEFAULT_DATASET_PATH)
                print(f"\nLoaded original dataset: {DEFAULT_DATASET_PATH.resolve()}")
                print_dataset_overview(df)
            elif choice == "2":
                run_eda(DEFAULT_DATASET_PATH)
            elif choice == "3":
                artifacts = train_and_save_best_model(DEFAULT_DATASET_PATH, DEFAULT_MODEL_PATH)
                print("\nSuccess! All 4 models trained on dataset/Iris.csv.")
                print(artifacts["results_df"].to_string(index=False))
                print(f"\nBest Model Selected: {artifacts['best_model_name']}")
                print(f"Saved pipeline to: {artifacts['model_path'].resolve()}")
            elif choice == "4":
                if not DEFAULT_MODEL_PATH.exists():
                    print(
                        f"\nError: Trained model not found at '{DEFAULT_MODEL_PATH}'. "
                        "Please select option 3 to train models first."
                    )
                else:
                    evaluate_models(DEFAULT_DATASET_PATH, DEFAULT_MODEL_PATH)
            elif choice == "5":
                handle_prediction()
            elif choice == "6":
                run_complete_workflow()
            elif choice == "7":
                print("\nExiting Iris Flower Classification. Goodbye!")
                break
            else:
                print("\nInvalid choice. Please enter a number from 1 to 7.")
        except FileNotFoundError as exc:
            print(f"\nFile error: {exc}")
        except Exception as exc:
            print(f"\nAn error occurred: {exc}")


if __name__ == "__main__":
    main()
