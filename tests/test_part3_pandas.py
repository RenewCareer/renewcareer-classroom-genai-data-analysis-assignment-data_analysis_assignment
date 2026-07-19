import os

import pandas as pd
import pytest

from src import assignment as a

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "titanic.csv")


# --- Part 3a: loading, understanding, cleaning --------------------------


@pytest.mark.pandas_understanding
def test_load_dataset():
    df = a.load_dataset(DATA_PATH)
    assert isinstance(df, pd.DataFrame)
    assert df.shape[0] == 891
    assert "Survived" in df.columns


@pytest.mark.pandas_understanding
def test_dataset_overview(raw_df):
    overview = a.dataset_overview(raw_df)
    assert overview["n_rows"] == raw_df.shape[0]
    assert overview["n_columns"] == raw_df.shape[1]
    assert overview["missing_counts"]["Age"] == int(raw_df["Age"].isna().sum())
    assert overview["missing_counts"]["Cabin"] == int(raw_df["Cabin"].isna().sum())
    assert "Age" in overview["dtypes"]


@pytest.mark.pandas_understanding
def test_descriptive_stats(raw_df):
    stats = a.descriptive_stats(raw_df, ["Age", "Fare"])
    assert "mean" in stats.index
    assert {"Age", "Fare"}.issubset(set(stats.columns))


@pytest.mark.pandas_understanding
def test_handle_missing_values(raw_df):
    cleaned = a.handle_missing_values(raw_df)
    assert cleaned["Age"].isna().sum() == 0
    assert cleaned["Embarked"].isna().sum() == 0
    assert cleaned["Cabin"].isna().sum() == 0
    assert (cleaned["Cabin"] == "Unknown").sum() == int(raw_df["Cabin"].isna().sum())
    assert raw_df["Age"].isna().sum() > 0  # original DataFrame must not be mutated


@pytest.mark.pandas_understanding
def test_remove_duplicate_rows():
    df = pd.DataFrame({"x": [1, 1, 2], "y": [1, 1, 2]})
    result = a.remove_duplicate_rows(df)
    assert result.shape[0] == 2


@pytest.mark.pandas_understanding
def test_fix_data_types(clean_df):
    fixed = a.fix_data_types(clean_df)
    assert str(fixed["Survived"].dtype).startswith("int")
    assert str(fixed["Pclass"].dtype).startswith("int")
    assert str(fixed["Age"].dtype).startswith("float")
    assert str(fixed["Fare"].dtype).startswith("float")


# --- Part 3b: filtering, grouping, feature engineering ------------------


@pytest.mark.pandas_manipulation
def test_filter_passengers(clean_df):
    result = a.filter_passengers(clean_df, sex="female", min_age=30)
    assert (result["Sex"] == "female").all()
    assert (result["Age"] >= 30).all()
    assert len(result) > 0


@pytest.mark.pandas_manipulation
def test_group_survival_rate(clean_df):
    result = a.group_survival_rate(clean_df, by="Sex")
    assert list(result.columns) == ["Sex", "survival_rate"]
    assert set(result["Sex"]) == {"female", "male"}
    female_rate = result.loc[result["Sex"] == "female", "survival_rate"].iloc[0]
    male_rate = result.loc[result["Sex"] == "male", "survival_rate"].iloc[0]
    assert female_rate > male_rate  # well documented historical fact


@pytest.mark.pandas_manipulation
def test_add_family_size_feature(clean_df):
    result = a.add_family_size_feature(clean_df)
    assert "FamilySize" in result.columns
    expected = clean_df["SibSp"] + clean_df["Parch"] + 1
    pd.testing.assert_series_equal(result["FamilySize"], expected, check_names=False)
