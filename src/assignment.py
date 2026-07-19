"""
Data Analysis & Machine Learning Foundations - Assignment
===========================================================

Implement every function below. Do NOT change any function name, its
parameters, or its return type - the autograder calls these functions
directly and relies on their exact signatures.

Read each docstring carefully: it tells you exactly what the function
must accept and what it must return. Replace every `raise
NotImplementedError` with your own working code.

You may add helper functions/imports if you need them, but the public
functions listed here must keep working as described.
"""

from __future__ import annotations

import csv
import os
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# ---------------------------------------------------------------------------
# PART 1 - PYTHON FUNDAMENTALS, DATA STRUCTURES, CONTROL FLOW, FUNCTIONS,
#          ERROR HANDLING, FILE HANDLING
# ---------------------------------------------------------------------------


def celsius_to_fahrenheit(celsius: float) -> float:
    """Convert a Celsius temperature to Fahrenheit.

    Formula: F = C * 9/5 + 32

    Args:
        celsius: temperature in degrees Celsius.

    Returns:
        The temperature converted to degrees Fahrenheit (float).
    """
    raise NotImplementedError


def classify_number(n: float) -> str:
    """Classify a number as "positive", "negative", or "zero".

    Args:
        n: any real number.

    Returns:
        One of the strings "positive", "negative", or "zero".
    """
    raise NotImplementedError


def sum_of_multiples(limit: int, multiples: tuple[int, ...] = (3, 5)) -> int:
    """Sum all numbers strictly below `limit` that are multiples of any
    value in `multiples`.

    Example: sum_of_multiples(10) -> 3+5+6+9 = 23  (multiples of 3 or 5 below 10)

    Args:
        limit: exclusive upper bound.
        multiples: tuple of divisors to check against.

    Returns:
        Sum of qualifying integers as an int.
    """
    raise NotImplementedError


def count_vowels(text: str) -> int:
    """Count how many vowels (a, e, i, o, u - case-insensitive) appear in `text`.

    Args:
        text: input string.

    Returns:
        Number of vowels found (int).
    """
    raise NotImplementedError


def unique_sorted(values: list) -> list:
    """Return the unique values from `values`, sorted in ascending order.

    Args:
        values: list of comparable items (e.g. ints or strings).

    Returns:
        A new sorted list with duplicates removed.
    """
    raise NotImplementedError


def word_frequency(text: str) -> dict[str, int]:
    """Count how many times each word appears in `text`.

    Words are split on whitespace and compared case-insensitively, with
    surrounding punctuation stripped (use `str.strip(string.punctuation)`
    or similar). For example "Cat, cat! dog" -> {"cat": 2, "dog": 1}.

    Args:
        text: input string, possibly with punctuation and mixed case.

    Returns:
        Dict mapping lowercase word -> occurrence count.
    """
    raise NotImplementedError


def merge_dicts(d1: dict, d2: dict) -> dict:
    """Merge two dictionaries. When a key exists in both, `d2`'s value wins.

    Neither input dictionary should be mutated.

    Args:
        d1: first dictionary.
        d2: second dictionary (takes precedence on key collisions).

    Returns:
        A new merged dictionary.
    """
    raise NotImplementedError


def safe_divide(a: float, b: float) -> tuple[float | None, str | None]:
    """Divide `a` by `b`, handling errors gracefully with try/except/else/finally.

    - If the division succeeds, return (result, None).
    - If `b` is 0, catch the ZeroDivisionError and return
      (None, "Cannot divide by zero").
    - If `a` or `b` is not numeric (int/float), catch the TypeError and
      return (None, "Inputs must be numeric").
    - Your implementation MUST use a try/except/else/finally block.

    Args:
        a: numerator.
        b: denominator.

    Returns:
        Tuple of (result_or_None, error_message_or_None).
    """
    raise NotImplementedError


def read_numbers_from_file(path: str) -> list[float]:
    """Read a text file containing one value per line and return the
    valid numbers found.

    Lines that cannot be parsed as a float must be skipped (do not let
    the whole function crash on bad input - handle the error per line).

    Args:
        path: path to a text file.

    Returns:
        List of successfully parsed floats, in file order.
    """
    raise NotImplementedError


def write_report(path: str, lines: list[str]) -> None:
    """Write `lines` to a text file at `path`, one line per entry.

    Create parent directories if they do not already exist.

    Args:
        path: destination file path.
        lines: list of strings to write, each on its own line.

    Returns:
        None.
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
# PART 2 - NUMPY
# ---------------------------------------------------------------------------


def make_array(start: float, stop: float, step: float) -> np.ndarray:
    """Create a 1-D NumPy array of values from `start` up to (but not
    including) `stop`, incrementing by `step`.

    Args:
        start: first value (inclusive).
        stop: upper bound (exclusive).
        step: increment between values.

    Returns:
        1-D np.ndarray.
    """
    raise NotImplementedError


def array_stats(arr: np.ndarray) -> dict[str, float]:
    """Compute basic descriptive statistics for a NumPy array.

    Args:
        arr: 1-D array of numbers.

    Returns:
        Dict with keys "mean", "median", "std", "min", "max" mapped to
        floats.
    """
    raise NotImplementedError


def normalize_array(arr: np.ndarray) -> np.ndarray:
    """Min-max normalize an array so all values fall within [0, 1].

    Formula: (x - min) / (max - min)

    Args:
        arr: 1-D array of numbers.

    Returns:
        New np.ndarray of the same shape, normalized to [0, 1].
    """
    raise NotImplementedError


def slice_matrix(matrix: np.ndarray, row_slice: slice, col_slice: slice) -> np.ndarray:
    """Return the sub-matrix selected by `row_slice` and `col_slice`.

    Args:
        matrix: 2-D np.ndarray.
        row_slice: a `slice` object for the row dimension.
        col_slice: a `slice` object for the column dimension.

    Returns:
        The sliced np.ndarray (a view or copy is both acceptable).
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
# PART 3 - PANDAS, UNDERSTANDING DATA, AND DATA CLEANING
# ---------------------------------------------------------------------------


def load_dataset(path: str) -> pd.DataFrame:
    """Load the Titanic CSV dataset into a DataFrame.

    Args:
        path: path to the CSV file.

    Returns:
        pd.DataFrame with the raw contents of the CSV.
    """
    raise NotImplementedError


def dataset_overview(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize the structure of a DataFrame.

    Args:
        df: any DataFrame.

    Returns:
        Dict with keys:
          - "n_rows": int, number of rows
          - "n_columns": int, number of columns
          - "dtypes": dict mapping column name -> dtype name as a string
          - "missing_counts": dict mapping column name -> number of missing
            (NaN) values in that column
    """
    raise NotImplementedError


def descriptive_stats(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Return descriptive statistics (count, mean, std, min, quartiles,
    max) for the given numeric columns.

    Args:
        df: source DataFrame.
        columns: list of numeric column names to describe.

    Returns:
        DataFrame as produced by `df[columns].describe()`.
    """
    raise NotImplementedError


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the Titanic DataFrame with missing values
    handled as follows (do not mutate the input):

    - "Age": fill missing values with the column median.
    - "Embarked": fill missing values with the column mode (most frequent
      value).
    - "Cabin": fill missing values with the string "Unknown".

    Args:
        df: raw Titanic DataFrame (may contain NaNs).

    Returns:
        A new DataFrame with the above columns cleaned. Other columns are
        left unchanged.
    """
    raise NotImplementedError


def remove_duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with fully duplicated rows removed, keeping
    the first occurrence.

    Args:
        df: source DataFrame.

    Returns:
        A new DataFrame with duplicate rows dropped.
    """
    raise NotImplementedError


def fix_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with corrected dtypes:

    - "Survived": int
    - "Pclass": int
    - "Age": float
    - "Fare": float

    Args:
        df: source DataFrame (assume these columns exist and contain no
            missing values - call this after `handle_missing_values`).

    Returns:
        A new DataFrame with the specified columns cast to the correct
        dtype.
    """
    raise NotImplementedError


def filter_passengers(df: pd.DataFrame, sex: str, min_age: float) -> pd.DataFrame:
    """Filter passengers matching a sex and a minimum age.

    Args:
        df: cleaned Titanic DataFrame.
        sex: "male" or "female".
        min_age: minimum age (inclusive) to keep.

    Returns:
        DataFrame containing only rows where Sex == sex and Age >= min_age.
    """
    raise NotImplementedError


def group_survival_rate(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Compute the mean survival rate grouped by a column.

    Args:
        df: cleaned Titanic DataFrame (must contain "Survived" and `by`).
        by: column name to group by (e.g. "Sex" or "Pclass").

    Returns:
        DataFrame with two columns: `by` and "survival_rate", sorted by
        `by` ascending. "survival_rate" is the mean of "Survived" within
        each group (a float between 0 and 1).
    """
    raise NotImplementedError


def add_family_size_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with a new "FamilySize" column equal to
    SibSp + Parch + 1 (the passenger themself).

    Args:
        df: cleaned Titanic DataFrame with "SibSp" and "Parch" columns.

    Returns:
        A new DataFrame including the "FamilySize" column.
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
# PART 4 - MACHINE LEARNING FOUNDATIONS AND EVALUATION
# ---------------------------------------------------------------------------


def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with categorical columns encoded numerically:

    - "Sex": map "male" -> 0, "female" -> 1 (new column, same name "Sex").
    - "Embarked": one-hot encode into new columns prefixed "Embarked_"
      (e.g. "Embarked_S", "Embarked_C", "Embarked_Q"), and drop the
      original "Embarked" column. Use `pd.get_dummies`.

    Args:
        df: cleaned Titanic DataFrame.

    Returns:
        A new DataFrame with numeric-only Sex/Embarked representations.
    """
    raise NotImplementedError


def select_features_target(
    df: pd.DataFrame, feature_cols: list[str], target_col: str
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a DataFrame into a feature matrix X and target vector y.

    Args:
        df: source DataFrame.
        feature_cols: list of column names to use as features.
        target_col: column name to use as the prediction target.

    Returns:
        Tuple (X, y) where X is a DataFrame of feature_cols and y is a
        Series of target_col.
    """
    raise NotImplementedError


def split_data(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42
):
    """Split X and y into training and testing sets.

    Use `sklearn.model_selection.train_test_split` with the given
    `test_size` and `random_state` so results are reproducible.

    Args:
        X: feature matrix.
        y: target vector.
        test_size: fraction of data to reserve for testing.
        random_state: seed for reproducibility.

    Returns:
        Tuple (X_train, X_test, y_train, y_test).
    """
    raise NotImplementedError


def train_classifier(X_train: pd.DataFrame, y_train: pd.Series) -> LogisticRegression:
    """Train a classification model on the training data.

    Use `sklearn.linear_model.LogisticRegression` with `max_iter=1000`.

    Args:
        X_train: training feature matrix.
        y_train: training target vector.

    Returns:
        The fitted LogisticRegression model.
    """
    raise NotImplementedError


def evaluate_classifier(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Evaluate a fitted classifier on held-out test data.

    Args:
        model: a fitted classifier exposing `.predict(X)`.
        X_test: test feature matrix.
        y_test: true test labels.

    Returns:
        Dict with keys "accuracy", "precision", "recall", "f1", each a
        float between 0 and 1 (use sklearn.metrics, zero_division=0).
    """
    raise NotImplementedError
