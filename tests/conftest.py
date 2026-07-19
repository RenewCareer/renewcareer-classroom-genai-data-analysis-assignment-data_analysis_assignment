import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "titanic.csv")


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    """Raw Titanic data loaded directly with pandas (independent of student code)."""
    return pd.read_csv(DATA_PATH)


@pytest.fixture(scope="session")
def clean_df(raw_df) -> pd.DataFrame:
    """A cleaned Titanic DataFrame built with plain pandas, independent of the
    student's own cleaning functions, so later-stage tests (grouping, feature
    engineering, ML) don't cascade-fail because of an earlier bug.
    """
    df = raw_df.copy()
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
    df["Cabin"] = df["Cabin"].fillna("Unknown")
    df = df.drop_duplicates().reset_index(drop=True)
    df["Survived"] = df["Survived"].astype(int)
    df["Pclass"] = df["Pclass"].astype(int)
    df["Age"] = df["Age"].astype(float)
    df["Fare"] = df["Fare"].astype(float)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    return df


@pytest.fixture(scope="session")
def ml_ready_df(clean_df) -> pd.DataFrame:
    """A fully numeric-encoded DataFrame, independent of the student's own
    `encode_categorical`, used to test the ML pipeline functions in isolation.
    """
    df = clean_df.copy()
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    df = pd.get_dummies(df, columns=["Embarked"], prefix="Embarked")
    return df
