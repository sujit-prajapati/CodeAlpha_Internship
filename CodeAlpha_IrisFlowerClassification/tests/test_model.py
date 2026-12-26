"""Pytest suite for dataset loading, preprocessing, training, predictions, and errors."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from src.data_preprocessing import (
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    ID_COLUMN,
    SPECIES_NAMES,
    TARGET_COLUMN,
    get_data_summary,
    load_dataset,
    split_features_and_target,
    split_train_test,
)
from src.predict import (
    DEFAULT_MODEL_PATH,
    SAMPLE_FLOWERS,
    load_model,
    predict_batch,
    predict_species,
)
from src.evaluate_model import (
    build_evaluation_report_text,
    compute_multiclass_roc_curves,
    evaluate_models,
)
from src.train_model import (
    get_model_info,
    select_best_model_name,
    train_and_save_best_model,
)


@pytest.fixture(scope="module")
def iris_df() -> pd.DataFrame:
    """Load the original CodeAlpha dataset/Iris.csv once for the test module."""
    return load_dataset(DEFAULT_DATASET_PATH)


@pytest.fixture(scope="module")
def model():
    """Load the persisted best model pipeline once for the test module."""
    return load_model(DEFAULT_MODEL_PATH)


def test_original_dataset_loaded_and_valid(iris_df: pd.DataFrame) -> None:
    """Verify dataset/Iris.csv exists with exact CodeAlpha schema and 150 rows."""
    assert DEFAULT_DATASET_PATH.exists()
    assert iris_df.shape == (150, 6)
    assert list(iris_df.columns) == [ID_COLUMN] + FEATURE_COLUMNS + [TARGET_COLUMN]
    assert int(iris_df.isnull().sum().sum()) == 0
    assert set(iris_df[TARGET_COLUMN].unique()) == set(SPECIES_NAMES)
    summary = get_data_summary(iris_df)
    assert summary["duplicate_count_all"] == 0
    assert summary["duplicate_count_features"] >= 0


def test_missing_dataset_raises_file_not_found_without_creating_file(tmp_path: Path) -> None:
    """Missing CSV must raise FileNotFoundError and never create replacement data."""
    missing_path = tmp_path / "MissingIris.csv"
    with pytest.raises(FileNotFoundError):
        load_dataset(missing_path)
    assert not missing_path.exists()


def test_preprocessing_excludes_id_and_stratifies_split(iris_df: pd.DataFrame) -> None:
    """Verify 'Id' is dropped from X and train/test split is stratified 80:20."""
    X, y = split_features_and_target(iris_df)
    assert list(X.columns) == FEATURE_COLUMNS
    assert ID_COLUMN not in X.columns
    assert y.name == TARGET_COLUMN

    X_train, X_test, y_train, y_test = split_train_test(iris_df, test_size=0.2, random_state=42)
    assert X_train.shape == (120, 4)
    assert X_test.shape == (30, 4)
    assert y_train.value_counts().to_dict() == {name: 40 for name in SPECIES_NAMES}
    assert y_test.value_counts().to_dict() == {name: 10 for name in SPECIES_NAMES}


def test_training_pipeline_saves_model(tmp_path: Path) -> None:
    """Verify all four models train and best pipeline saves cleanly to a temp path."""
    temp_model_path = tmp_path / "best_model.pkl"
    artifacts = train_and_save_best_model(
        dataset_path=DEFAULT_DATASET_PATH,
        model_path=temp_model_path,
        random_state=42,
    )
    assert temp_model_path.exists()
    assert len(artifacts["trained_models"]) == 4
    assert len(artifacts["results_df"]) == 4
    assert artifacts["best_model_name"] in artifacts["trained_models"]


def test_model_loading(model) -> None:
    """Verify models/best_model.pkl exists and exposes predict/predict_proba."""
    assert DEFAULT_MODEL_PATH.exists()
    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")


def test_prediction_output_and_valid_species(model) -> None:
    """Verify in-range prediction returns valid species, probabilities, and no warnings."""
    result = predict_species(5.1, 3.5, 1.4, 0.2, model=model)
    assert result["predicted_species"] in SPECIES_NAMES
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=0.01)
    assert result["range_warnings"] == []


def test_out_of_range_measurement_emits_warning(model) -> None:
    """Verify measurements outside observed dataset bounds produce clear warnings."""
    result = predict_species(12.0, 3.5, 1.4, 0.01, model=model)
    assert result["predicted_species"] in SPECIES_NAMES
    assert len(result["range_warnings"]) == 2
    assert any("Sepal Length" in msg for msg in result["range_warnings"])
    assert any("Petal Width" in msg for msg in result["range_warnings"])


def test_predicts_all_three_classes(model) -> None:
    """Verify model classifies representative samples of all three Iris species."""
    expected = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
    predicted = [
        predict_species(
            sample["SepalLengthCm"],
            sample["SepalWidthCm"],
            sample["PetalLengthCm"],
            sample["PetalWidthCm"],
            model=model,
        )["predicted_species"]
        for sample in SAMPLE_FLOWERS
    ]
    assert predicted == expected


def test_valid_batch_input_shape(model) -> None:
    """Verify batch prediction works on valid DataFrame inputs."""
    batch_df = pd.DataFrame(SAMPLE_FLOWERS)[FEATURE_COLUMNS]
    output = predict_batch(batch_df, model=model)
    assert len(output) == 3
    assert "predicted_species" in output.columns
    assert set(output["predicted_species"]).issubset(set(SPECIES_NAMES))


@pytest.mark.parametrize(
    "values",
    [
        (-5.0, 3.4, 1.5, 0.2),
        (5.0, 0.0, 1.5, 0.2),
        (5.0, 3.4, math.nan, 0.2),
        (5.0, 3.4, 1.5, math.inf),
        ("5.0", 3.4, 1.5, 0.2),
        (None, 3.4, 1.5, 0.2),
        (True, 3.4, 1.5, 0.2),
    ],
)
def test_invalid_single_inputs_raise_value_error(model, values) -> None:
    """Verify invalid numeric, non-finite, negative, zero, and wrong-type inputs fail."""
    with pytest.raises(ValueError):
        predict_species(*values, model=model)


def test_invalid_batch_shape_raises_value_error(model) -> None:
    """Verify wrong column sets and empty DataFrames are rejected."""
    wrong_cols = pd.DataFrame([[5.0, 3.4, 1.5]], columns=FEATURE_COLUMNS[:3])
    with pytest.raises(ValueError):
        predict_batch(wrong_cols, model=model)

    empty_df = pd.DataFrame(columns=FEATURE_COLUMNS)
    with pytest.raises(ValueError):
        predict_batch(empty_df, model=model)


def test_missing_model_file_raises_file_not_found() -> None:
    """Verify loading a missing model raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_model("models/does_not_exist.pkl")


def test_best_model_selection_uses_cv_only_not_test_data() -> None:
    """Best model selection must ignore Test Accuracy and rank strictly by training CV."""
    synthetic_table = pd.DataFrame(
        [
            {
                "Model": "Model A (Overfit Test)",
                "CV Mean Accuracy": 0.90,
                "CV Mean F1": 0.90,
                "CV Std": 0.05,
                "Test Accuracy": 1.00,
            },
            {
                "Model": "Model B (Strong CV)",
                "CV Mean Accuracy": 0.96,
                "CV Mean F1": 0.96,
                "CV Std": 0.02,
                "Test Accuracy": 0.92,
            },
        ]
    )
    assert select_best_model_name(synthetic_table) == "Model B (Strong CV)"


def test_evaluate_models_and_roc_curves(tmp_path: Path) -> None:
    """Verify evaluation separates CV vs. test metrics and computes multiclass ROC-AUC."""
    eval_res = evaluate_models(
        dataset_path=DEFAULT_DATASET_PATH,
        model_path=DEFAULT_MODEL_PATH,
        images_dir=tmp_path,
        save_charts=True,
    )
    assert "cv_metrics" in eval_res
    assert "test_metrics" in eval_res
    assert eval_res["test_metrics"]["ROC-AUC (OvR Macro)"] is not None
    assert 0.5 <= eval_res["test_metrics"]["ROC-AUC (OvR Macro)"] <= 1.0
    assert len(eval_res["roc_data"]["per_class"]) == 3
    report_txt = build_evaluation_report_text(eval_res)
    assert "Training Cross-Validation Performance" in report_txt
    assert "Final Held-Out Test Performance" in report_txt
    assert (tmp_path / "model_comparison.png").exists()
    assert (tmp_path / "confusion_matrix.png").exists()


def test_model_info_metadata(model) -> None:
    """Verify structured metadata is extracted accurately from saved pipeline."""
    info = get_model_info(model, DEFAULT_MODEL_PATH)
    assert info["is_pipeline"] is True
    assert info["supports_proba"] is True
    assert len(info["pipeline_steps"]) == 2
    assert info["classes"] == SPECIES_NAMES


def test_streamlit_app_boots_and_renders_pages() -> None:
    """Verify app.py renders all 7 pages, has no System Status, and supports predict/reset."""
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert not any("System Status" in m.value for m in at.sidebar.markdown)

    for page_name in (
        "Dataset Explorer",
        "Exploratory Data Analysis",
        "Model Training",
        "Model Evaluation",
        "Predict Iris",
        "About Project",
    ):
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception on page: {page_name}"

    # Verify prediction creates history entry and Reset clears last prediction
    at.sidebar.radio[0].set_value("Predict Iris").run()
    at.button[4].click().run()  # Predict Flower (form submit button after 3 presets + Reset)
    assert not at.exception
    assert len(at.session_state["prediction_history"]) == 1
    at.button[3].click().run()  # Reset button
    assert not at.exception
    assert "last_prediction" not in at.session_state
