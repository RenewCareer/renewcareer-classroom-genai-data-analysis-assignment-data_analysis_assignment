import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src import assignment as a

FEATURES = ["Pclass", "Sex", "Age", "Fare", "FamilySize"]


@pytest.mark.ml_preprocessing
def test_encode_categorical(clean_df):
    encoded = a.encode_categorical(clean_df)
    assert set(encoded["Sex"].unique()).issubset({0, 1})
    embarked_cols = [c for c in encoded.columns if c.startswith("Embarked_")]
    assert len(embarked_cols) >= 2
    assert "Embarked" not in encoded.columns


@pytest.mark.ml_preprocessing
def test_select_features_target(ml_ready_df):
    X, y = a.select_features_target(ml_ready_df, FEATURES, "Survived")
    assert list(X.columns) == FEATURES
    assert y.name == "Survived"
    assert len(X) == len(y) == len(ml_ready_df)


@pytest.mark.ml_preprocessing
def test_split_data(ml_ready_df):
    X = ml_ready_df[FEATURES]
    y = ml_ready_df["Survived"]
    X_train, X_test, y_train, y_test = a.split_data(X, y, test_size=0.2, random_state=42)
    assert len(X_train) + len(X_test) == len(X)
    assert abs(len(X_test) - len(X) * 0.2) <= 2

    X_train2, X_test2, y_train2, y_test2 = a.split_data(X, y, test_size=0.2, random_state=42)
    pd.testing.assert_frame_equal(X_train, X_train2)  # reproducible given same random_state


@pytest.mark.ml_train_evaluate
def test_train_and_evaluate_classifier(ml_ready_df):
    X, y = a.select_features_target(ml_ready_df, FEATURES, "Survived")
    X_train, X_test, y_train, y_test = a.split_data(X, y, test_size=0.2, random_state=42)

    model = a.train_classifier(X_train, y_train)
    assert isinstance(model, LogisticRegression)
    assert hasattr(model, "coef_")

    metrics = a.evaluate_classifier(model, X_test, y_test)
    for key in ["accuracy", "precision", "recall", "f1"]:
        assert key in metrics
        assert 0.0 <= metrics[key] <= 1.0
    assert metrics["accuracy"] > 0.6  # sanity check: clearly better than a coin flip
