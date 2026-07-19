import math

import pytest

from src import assignment as a


# --- Part 1a: variables, operators, control flow -----------------------


@pytest.mark.fundamentals_a
def test_celsius_to_fahrenheit():
    assert math.isclose(a.celsius_to_fahrenheit(0), 32.0)
    assert math.isclose(a.celsius_to_fahrenheit(100), 212.0)
    assert math.isclose(a.celsius_to_fahrenheit(-40), -40.0)


@pytest.mark.fundamentals_a
def test_classify_number():
    assert a.classify_number(5) == "positive"
    assert a.classify_number(-3) == "negative"
    assert a.classify_number(0) == "zero"


@pytest.mark.fundamentals_a
def test_sum_of_multiples():
    assert a.sum_of_multiples(10) == 23
    expected = sum(x for x in range(20) if x % 7 == 0)
    assert a.sum_of_multiples(20, multiples=(7,)) == expected


@pytest.mark.fundamentals_a
def test_count_vowels():
    assert a.count_vowels("Hello World") == 3
    assert a.count_vowels("PYTHON") == 1
    assert a.count_vowels("") == 0


# --- Part 1b: data structures, error handling, file I/O ----------------


@pytest.mark.fundamentals_b
def test_unique_sorted():
    assert a.unique_sorted([3, 1, 2, 3, 1]) == [1, 2, 3]
    assert a.unique_sorted([]) == []


@pytest.mark.fundamentals_b
def test_word_frequency():
    result = a.word_frequency("Cat, cat! dog")
    assert result == {"cat": 2, "dog": 1}


@pytest.mark.fundamentals_b
def test_merge_dicts():
    d1 = {"a": 1, "b": 2}
    d2 = {"b": 3, "c": 4}
    merged = a.merge_dicts(d1, d2)
    assert merged == {"a": 1, "b": 3, "c": 4}
    assert d1 == {"a": 1, "b": 2}
    assert d2 == {"b": 3, "c": 4}


@pytest.mark.fundamentals_b
def test_safe_divide():
    result, err = a.safe_divide(10, 2)
    assert result == 5
    assert err is None

    result, err = a.safe_divide(10, 0)
    assert result is None
    assert err == "Cannot divide by zero"

    result, err = a.safe_divide("10", 2)
    assert result is None
    assert err == "Inputs must be numeric"


@pytest.mark.fundamentals_b
def test_read_numbers_from_file(tmp_path):
    file_path = tmp_path / "numbers.txt"
    file_path.write_text("1.5\nabc\n2.5\n\n3\n")
    numbers = a.read_numbers_from_file(str(file_path))
    assert numbers == [1.5, 2.5, 3.0]


@pytest.mark.fundamentals_b
def test_write_report(tmp_path):
    file_path = tmp_path / "nested" / "report.txt"
    a.write_report(str(file_path), ["line one", "line two"])
    assert file_path.exists()
    assert file_path.read_text().splitlines() == ["line one", "line two"]
