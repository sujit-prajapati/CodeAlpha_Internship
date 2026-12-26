"""Load the saved Iris model pipeline and predict species with range warnings."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.data_preprocessing import (
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    check_out_of_range_warnings,
    validate_feature_dataframe,
    validate_flower_measurements,
)

SAMPLE_FLOWERS: list[dict[str, Any]] = [
    {
        "label": "Sample Iris-setosa",
        "SepalLengthCm": 5.0,
        "SepalWidthCm": 3.4,
        "PetalLengthCm": 1.5,
        "PetalWidthCm": 0.2,
    },
    {
        "label": "Sample Iris-versicolor",
        "SepalLengthCm": 6.0,
        "SepalWidthCm": 2.9,
        "PetalLengthCm": 4.5,
        "PetalWidthCm": 1.5,
    },
    {
        "label": "Sample Iris-virginica",
        "SepalLengthCm": 6.9,
        "SepalWidthCm": 3.1,
        "PetalLengthCm": 5.4,
        "PetalWidthCm": 2.1,
    },
]


def load_model(model_path: Path | str = DEFAULT_MODEL_PATH) -> Any:
    """Load the persisted preprocessing + classification pipeline."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Saved model not found at '{path}'. Run 'python -m src.train_model' first."
        )
    return joblib.load(path)


def predict_species(
    sepal_length: Any,
    sepal_width: Any,
    petal_length: Any,
    petal_width: Any,
    model: Any | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    feature_ranges: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Validate measurements, warn on out-of-range inputs, and predict Iris species."""
    input_df = validate_flower_measurements(
        sepal_length=sepal_length,
        sepal_width=sepal_width,
        petal_length=petal_length,
        petal_width=petal_width,
    )
    measurements = input_df.iloc[0].to_dict()
    range_warnings = check_out_of_range_warnings(measurements, feature_ranges=feature_ranges)

    estimator = model if model is not None else load_model(model_path)
    predicted_species = str(estimator.predict(input_df)[0])

    probabilities: dict[str, float] = {}
    if hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(input_df)[0]
        probabilities = {
            str(cls): round(float(prob), 4)
            for cls, prob in zip(estimator.classes_, probs)
        }

    return {
        "input_measurements": measurements,
        "predicted_species": predicted_species,
        "probabilities": probabilities,
        "range_warnings": range_warnings,
    }


def predict_batch(
    samples_df: pd.DataFrame,
    model: Any | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> pd.DataFrame:
    """Validate a batch DataFrame and return predicted species and probabilities."""
    validated_df = validate_feature_dataframe(samples_df)
    estimator = model if model is not None else load_model(model_path)

    result = validated_df.copy()
    result["predicted_species"] = [str(label) for label in estimator.predict(validated_df)]
    if hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(validated_df)
        for idx, cls in enumerate(estimator.classes_):
            result[f"prob_{cls}"] = probs[:, idx].round(4)

    return result


def show_sample_predictions(model: Any | None = None) -> None:
    """Display predictions for representative samples of all three Iris species."""
    estimator = model if model is not None else load_model()
    print("\n=== Representative Sample Predictions ===")
    for sample in SAMPLE_FLOWERS:
        result = predict_species(
            sepal_length=sample["SepalLengthCm"],
            sepal_width=sample["SepalWidthCm"],
            petal_length=sample["PetalLengthCm"],
            petal_width=sample["PetalWidthCm"],
            model=estimator,
        )
        confidence = result["probabilities"].get(result["predicted_species"])
        conf_text = f" (confidence: {confidence:.2%})" if confidence is not None else ""
        coords = ", ".join(f"{col}={sample[col]}" for col in FEATURE_COLUMNS)
        print(f"- {sample['label']} [{coords}] -> {result['predicted_species']}{conf_text}")


def _prompt_positive_float(prompt_text: str) -> float:
    """Prompt until the user enters a valid finite positive float."""
    while True:
        raw = input(prompt_text).strip()
        try:
            value = float(raw)
        except ValueError:
            print("Invalid input. Please enter a numeric value (for example: 5.1).")
            continue

        try:
            validate_flower_measurements(value, 1.0, 1.0, 1.0)
        except ValueError as exc:
            print(f"Invalid input: {exc}")
            continue

        return value


def interactive_predict(model: Any | None = None) -> dict[str, Any]:
    """Interactively read four flower measurements and display prediction + warnings."""
    estimator = model if model is not None else load_model()
    print("\n=== Iris Flower Species Predictor ===")
    print("Enter flower measurements in centimeters (positive numbers):")

    sepal_length = _prompt_positive_float(f"Enter {FEATURE_LABELS['SepalLengthCm']}: ")
    sepal_width = _prompt_positive_float(f"Enter {FEATURE_LABELS['SepalWidthCm']}: ")
    petal_length = _prompt_positive_float(f"Enter {FEATURE_LABELS['PetalLengthCm']}: ")
    petal_width = _prompt_positive_float(f"Enter {FEATURE_LABELS['PetalWidthCm']}: ")

    result = predict_species(
        sepal_length=sepal_length,
        sepal_width=sepal_width,
        petal_length=petal_length,
        petal_width=petal_width,
        model=estimator,
    )

    if result["range_warnings"]:
        print("\n[WARNING] Input outside observed dataset range:")
        for warning in result["range_warnings"]:
            print(f"  - {warning}")

    print(f"\nPredicted Iris Species: {result['predicted_species']}")
    if result["probabilities"]:
        prob_str = ", ".join(
            f"{species}: {prob:.2%}" for species, prob in result["probabilities"].items()
        )
        print(f"Prediction Probabilities: {prob_str}")
    return result


def parse_args() -> argparse.Namespace:
    """Parse optional CLI flags for non-interactive prediction."""
    parser = argparse.ArgumentParser(
        description="Predict Iris flower species from four numerical measurements (cm)."
    )
    parser.add_argument("--demo", action="store_true", help="Run predictions on 3 sample flowers.")
    parser.add_argument("--sepal-length", type=float, help="Sepal length in cm (> 0)")
    parser.add_argument("--sepal-width", type=float, help="Sepal width in cm (> 0)")
    parser.add_argument("--petal-length", type=float, help="Petal length in cm (> 0)")
    parser.add_argument("--petal-width", type=float, help="Petal width in cm (> 0)")
    return parser.parse_args()


def main() -> None:
    """CLI entry point supporting --demo, direct CLI measurements, or interactive input."""
    args = parse_args()
    provided = [args.sepal_length, args.sepal_width, args.petal_length, args.petal_width]
    model = load_model()

    if args.demo:
        show_sample_predictions(model=model)
        return

    if any(value is not None for value in provided):
        if not all(value is not None for value in provided):
            raise SystemExit(
                "Error: Provide all four measurements: "
                "--sepal-length, --sepal-width, --petal-length, --petal-width"
            )
        try:
            result = predict_species(
                sepal_length=args.sepal_length,
                sepal_width=args.sepal_width,
                petal_length=args.petal_length,
                petal_width=args.petal_width,
                model=model,
            )
        except ValueError as exc:
            raise SystemExit(f"Invalid input: {exc}") from exc

        for warning in result["range_warnings"]:
            print(f"[WARNING] {warning}")
        print(f"\nPredicted Iris Species: {result['predicted_species']}")
        if result["probabilities"]:
            print(f"Prediction Probabilities: {result['probabilities']}")
        return

    interactive_predict(model=model)


if __name__ == "__main__":
    main()
